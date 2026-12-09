#include "glia128.h"

#include <asio.hpp>

#include <array>
#include <cstring>
#include <iostream>
#include <span>
#include <string>
#include <string_view>
#include <vector>

// Configure to match your local `ollama list` models
constexpr std::string_view CHAT_MODEL_A  = "gemma3:4b";
constexpr std::string_view CHAT_MODEL_B  = "gemma3:4b";
constexpr std::string_view EMBED_MODEL = "nomic-embed-text";
constexpr std::string_view OLLAMA_HOST = "127.0.0.1";

// 128-bit memory map inside glia128
constexpr glia128::uint128_t CONTROL_OFFSET = glia128::make_uint128(0, 0);
constexpr glia128::uint128_t VECTOR_OFFSET  = glia128::make_uint128(1, 0);
constexpr glia128::uint128_t INDEX_OFFSET   = glia128::make_uint128(2, 0);
constexpr glia128::uint128_t SCRATCH_OFFSET = glia128::make_uint128(0xFFFF, 0);

constexpr int TURNS = 3;

struct memory_record
{
	glia128::uint128_t text_offset;
	uint64_t text_length;
};

// Escape string for JSON payload
std::string json_escape(std::string_view p_input)
{
	std::string r_out;

	r_out.reserve(p_input.size() + 16);

	for (char c : p_input)
	{
		switch (c)
		{
			case '"':  r_out += "\\\""; break;
			case '\\': r_out += "\\\\"; break;
			case '\n': r_out += "\\n";  break;
			case '\r': r_out += "\\r";  break;
			case '\t': r_out += "\\t";  break;
			default:   r_out += c;      break;
		}
	}

	return r_out;
}

// Extract JSON string value for a given key (e.g. "response":"...")

std::string json_extract_string(std::string_view p_json, std::string_view p_key)
{
	std::string l_needle = "\"" + std::string(p_key) + "\":\"";

	size_t l_pos = p_json.find(l_needle);

	if (l_pos == std::string_view::npos)
	{
		return {};
	}

	l_pos += l_needle.size();

	std::string r_val;

	bool l_escape = false;

	for (size_t i = l_pos; i < p_json.size(); ++i)
	{
		char c = p_json[i];

		if (l_escape)
		{
			switch (c)
			{
				case 'n':  r_val += '\n'; break;
				case 'r':  r_val += '\r'; break;
				case 't':  r_val += '\t'; break;
				case '"':  r_val += '"';  break;
				case '\\': r_val += '\\'; break;
				default:   r_val += c;    break;
			}

			l_escape = false;
		}
		else if (c == '\\')
		{
			l_escape = true;
		}
		else if (c == '"')
		{
			break;
		}
		else
		{
			r_val += c;
		}
	}

	return r_val;
}

// Minimal HTTP/1.0 POST to Ollama (127.0.0.1:11434) using Standalone Asio

std::string ollama_post(std::string_view p_path, std::string_view p_json_body)
{
	asio::io_context l_io;
	asio::ip::tcp::socket l_socket(l_io);

	std::string_view l_ollama_host = OLLAMA_HOST;

	asio::error_code l_ec;

	l_socket.connect(asio::ip::tcp::endpoint(asio::ip::make_address(std::string(l_ollama_host)), 11434), l_ec);

	if (l_ec)
	{
		std::cerr << "Failed to connect to Ollama at " << l_ollama_host << ":11434 (" << l_ec.message() << ")\n";

		return {};
	}

	std::string l_req = "POST " + std::string(p_path) + " HTTP/1.0\r\n"
							"Host: " + std::string(l_ollama_host) + ":11434\r\n"
							"Content-Type: application/json\r\n"
							"Content-Length: " + std::to_string(p_json_body.size()) + "\r\n\r\n" +
							std::string(p_json_body);

	asio::write(l_socket, asio::buffer(l_req), l_ec);

	std::string l_raw_response;

	asio::read(l_socket, asio::dynamic_buffer(l_raw_response), l_ec);

	size_t l_body_pos = l_raw_response.find("\r\n\r\n");

	if (l_body_pos == std::string::npos)
	{
		return {};
	}

	return l_raw_response.substr(l_body_pos + 4);
}

// Call Ollama /api/generate with a persona system prompt

std::string ollama_generate(std::string_view p_model, std::string_view p_system, std::string_view p_prompt)
{
	std::string l_body = "{\"model\":\"" + std::string(p_model) + "\","
							"\"system\":\"" + json_escape(p_system) + "\","
							"\"prompt\":\"" + json_escape(p_prompt) + "\","
							"\"stream\":false}";

	std::string l_resp = ollama_post("/api/generate", l_body);

	return json_extract_string(l_resp, "response");
}

// Call Ollama /api/embed to get a float embedding vector

std::vector<float> ollama_embed(std::string_view p_text)
{
	std::string l_body = "{\"model\":\"" + std::string(EMBED_MODEL) + "\","
							"\"input\":\"" + json_escape(p_text) + "\"}";

	std::string l_resp = ollama_post("/api/embed", l_body);

	std::vector<float> r_vec;

	size_t l_start = l_resp.find("[[");
	size_t l_end   = l_resp.find("]]");

	if (l_start == std::string::npos || l_end == std::string::npos || l_end <= l_start + 2)
	{
		return r_vec;
	}

	std::string_view l_nums(l_resp.data() + l_start + 2, l_end - (l_start + 2));

	size_t l_pos = 0;

	while (l_pos < l_nums.size())
	{
		size_t l_comma = l_nums.find(',', l_pos);

		std::string_view l_token = (l_comma == std::string_view::npos)
			? l_nums.substr(l_pos)
			: l_nums.substr(l_pos, l_comma - l_pos);

		r_vec.push_back(std::stof(std::string(l_token)));

		if (l_comma == std::string_view::npos)
		{
			break;
		}

		l_pos = l_comma + 1;
	}

	return r_vec;
}

std::string read_memory_text(glia128::client& p_client, uint64_t p_index)
{
	memory_record l_rec{};

	p_client.read(INDEX_OFFSET + (p_index * sizeof(memory_record)),
				  std::span<uint8_t>(reinterpret_cast<uint8_t*>(&l_rec), sizeof(l_rec)));

	std::string r_text(l_rec.text_length, '\0');

	p_client.read(l_rec.text_offset,
				  std::span<uint8_t>(reinterpret_cast<uint8_t*>(r_text.data()), r_text.size()));

	return r_text;
}

int main()
{
	glia128::client l_client;

	if (!l_client.connect("127.0.0.1", glia128::PORT))
	{
		std::cerr << "Failed to connect to glia128 server\n";
		return 1;
	}

	uint64_t l_memory_count = 0;

	l_client.read(CONTROL_OFFSET, std::span<uint8_t>(reinterpret_cast<uint8_t*>(&l_memory_count), sizeof(l_memory_count)));

	std::cout << "Connected to glia128! Existing memories: " << l_memory_count << "\n";

	for (int l_turn = 1; l_turn <= TURNS; ++l_turn)
	{
		std::cout << "\n=== Swarm Turn " << l_turn << " ===\n";

		// 1. Bot A (Explorer) inspects latest memory (if any) and asks a new question

		std::string l_explorer_prompt = (l_memory_count == 0)
			? "Ask one short, specific technical question about Linux systems programming or electronics."
			: "We already know: \"" + read_memory_text(l_client, l_memory_count - 1) +
			  "\". Ask one short, deeper follow-up question exploring a related concept.";

		std::cout << "l_explorer_prompt:\n" << l_explorer_prompt << "\n";

		std::string l_question = ollama_generate(CHAT_MODEL_A, "You are Bot A, a curious systems engineer. Output ONLY a single concise question.", l_explorer_prompt);

		if (l_question.empty())
		{
			std::cerr << "Bot A returned empty response (check Ollama is running and CHAT_MODEL is pulled)\n";

			return 1;
		}

		std::cout << "[Bot A Question]: " << l_question << "\n";

		// 2. Embed question and recall top-2 relevant memories from glia128 via TOP_K

		std::vector<float> l_qvec = ollama_embed(l_question);

		if (l_qvec.empty())
		{
			std::cerr << "Embedding failed (check EMBED_MODEL is pulled in Ollama)\n";

			return 1;
		}

		const uint64_t l_vec_bytes = l_qvec.size() * sizeof(float);

		std::string l_context;

		if (l_memory_count > 0)
		{
			size_t l_k = std::min<size_t>(2, static_cast<size_t>(l_memory_count));

			std::vector<glia128::top_k_entry> l_hits(l_k);

			l_client.top_k(VECTOR_OFFSET, std::span<const float>(l_qvec), l_hits, l_memory_count);

			for (const auto& l_hit : l_hits)
			{
				const uint64_t l_index = l_hit.relative_offset / l_vec_bytes;

				l_context += "- " + read_memory_text(l_client, l_index) + "\n";
			}
		}

		// 3. Bot B (Synthesizer) answers using recalled glia128 knowledge
		std::string l_synth_prompt = l_context.empty()
										? "Question: " + l_question
										: "Relevant prior knowledge:\n" + l_context + "\nQuestion: " + l_question;

		std::string l_answer = ollama_generate(CHAT_MODEL_B, "You are Bot B, a concise technical expert. Answer in 1-2 crisp factual sentences.", l_synth_prompt);

		std::cout << "[Bot B Answer]:   " << l_answer << "\n";

		// 4. Deduplicate via server-side HASH_BLAKE3_128 and store in glia128

		std::string l_entry = "Q: " + l_question + " A: " + l_answer;

		std::vector<float> l_entry_vec = ollama_embed(l_entry);

		std::span<const uint8_t> l_bytes(reinterpret_cast<const uint8_t*>(l_entry.data()), l_entry.size());

		std::cout << "ollama_embed length: " << l_bytes.size() << "\n";

		l_client.write(SCRATCH_OFFSET, l_bytes);

		std::array<uint8_t, 16> l_digest{};
		l_client.hash_blake3<16>(SCRATCH_OFFSET, l_entry.size(), l_digest);

		uint64_t l_hi = 0, l_lo = 0;
		std::memcpy(&l_hi, &l_digest[0], 8);
		std::memcpy(&l_lo, &l_digest[8], 8);
		l_hi = (l_hi & 0x0000FFFFFFFFFFFFULL) | (3ULL << 48);

		glia128::uint128_t l_text_offset = glia128::make_uint128(l_hi, l_lo);

		// Presence-byte check at l_text_offset
		uint8_t l_flag = 0;
		l_client.read(l_text_offset, std::span<uint8_t>(&l_flag, 1));

		if (l_flag == 0 && l_entry_vec.size() == l_qvec.size())
		{
			uint8_t l_present = 1;

			l_client.write(l_text_offset, std::span<const uint8_t>(&l_present, 1));
			l_client.write(l_text_offset + 1, l_bytes);
			l_client.write(VECTOR_OFFSET + (l_memory_count * l_vec_bytes), std::span<const float>(l_entry_vec));

			memory_record l_rec{l_text_offset + 1, l_entry.size()};

			l_client.write(INDEX_OFFSET + (l_memory_count * sizeof(memory_record)),
						   std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(&l_rec), sizeof(l_rec)));

			++l_memory_count;

			l_client.write(CONTROL_OFFSET,
						   std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(&l_memory_count), sizeof(l_memory_count)));

			std::cout << "[glia128]: Stored memory #" << (l_memory_count - 1) << " (" << l_entry_vec.size() << "D float vector)\n";
		}
	}

	return 0;
}
