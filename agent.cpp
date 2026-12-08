#include "glia128.h"

#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <span>
#include <string>
#include <string_view>
#include <vector>

constexpr size_t EMBED_DIM = 8;

// 3 clean regions in the 128-bit address space

constexpr glia128::uint128_t CONTROL_OFFSET = glia128::make_uint128(0, 0);
constexpr glia128::uint128_t VECTOR_OFFSET  = glia128::make_uint128(1, 0);
constexpr glia128::uint128_t INDEX_OFFSET   = glia128::make_uint128(2, 0);

struct memory_record
{
	glia128::uint128_t text_offset;
	uint64_t text_length;
};

// Tiny deterministic text -> 8D normalized vector (stands in for a local embedding model)

std::array<float, EMBED_DIM> embed_text(std::string_view p_text)
{
	std::array<float, EMBED_DIM> r_vec{};

	for (size_t i = 0; i < p_text.size(); ++i)
	{
		unsigned char c = static_cast<unsigned char>(std::tolower(static_cast<unsigned char>(p_text[i])));
//		r_vec[i % EMBED_DIM] += static_cast<float>((c * 31u + i * 17u) % 97u) / 97.0f;
		r_vec[i % EMBED_DIM] += static_cast<float>((c * 31u + i * 17u) % 97u) / 97.0f * 0.05f;
	}

	// Also boost topic dimensions by simple keywords so semantic queries match naturally

	if (p_text.find("uring") != std::string_view::npos || p_text.find("epoll") != std::string_view::npos || p_text.find("linux") != std::string_view::npos || p_text.find("syscall") != std::string_view::npos) r_vec[0] += 3.0f;
	if (p_text.find("blake3") != std::string_view::npos || p_text.find("hash") != std::string_view::npos)  r_vec[1] += 3.0f;
	if (p_text.find("solder") != std::string_view::npos || p_text.find("circuit") != std::string_view::npos) r_vec[2] += 3.0f;
	if (p_text.find("top_k") != std::string_view::npos || p_text.find("vector") != std::string_view::npos) r_vec[3] += 3.0f;

	// L2-normalize so dot product == cosine similarity (-1.0 to +1.0)
	float l_norm = 0.0f;
	for (float v : r_vec) l_norm += v * v;
	l_norm = std::sqrt(l_norm);

	if (l_norm > 0.0f)
	{
		for (float& v : r_vec) v /= l_norm;
	}

	return r_vec;
}

// Store a memory (deduplicated via server-side HASH_BLAKE3_128)
void remember(glia128::client& p_client, uint64_t& p_memory_count, std::string_view p_text)
{
	// 1. Stage text temporarily at scratch offset (region 0xFFFF) so the server can BLAKE3-hash it
	constexpr glia128::uint128_t SCRATCH_OFFSET = glia128::make_uint128(0xFFFF, 0);
	std::span<const uint8_t> l_text_bytes(reinterpret_cast<const uint8_t*>(p_text.data()), p_text.size());

	p_client.write(SCRATCH_OFFSET, l_text_bytes);

	std::array<uint8_t, 16> l_digest{};
	p_client.hash_blake3<16>(SCRATCH_OFFSET, p_text.size(), l_digest);

	// Build content-addressed 128-bit offset inside region 3
	uint64_t l_hi = 0;
	uint64_t l_lo = 0;

	std::memcpy(&l_hi, &l_digest[0], 8);
	std::memcpy(&l_lo, &l_digest[8], 8);

	l_hi = (l_hi & 0x0000FFFFFFFFFFFFULL) | (3ULL << 48);

	glia128::uint128_t l_text_offset = glia128::make_uint128(l_hi, l_lo);

	{
		uint8_t l_probe = 0;

		p_client.read(l_text_offset, std::span<uint8_t>(&l_probe, 1));

		if (l_probe != 0)
		{
			return; // Already remembered—skip duplicate vector/index entry!
		}
	}

	// 2. Write text to its canonical content-addressed slot
	p_client.write(l_text_offset, l_text_bytes);

	// 3. Append embedding vector and directory record at p_memory_count
	auto l_vec = embed_text(p_text);
	p_client.write(VECTOR_OFFSET + (p_memory_count * sizeof(l_vec)), std::span<const float>(l_vec));

	memory_record l_rec{l_text_offset, p_text.size()};
	p_client.write(INDEX_OFFSET + (p_memory_count * sizeof(memory_record)),
				   std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(&l_rec), sizeof(l_rec)));

	++p_memory_count;
	p_client.write(CONTROL_OFFSET,
				   std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(&p_memory_count), sizeof(p_memory_count)));
}

// Recall top-K memories matching a query string

void recall(glia128::client& p_client, uint64_t p_memory_count, std::string_view p_query, size_t p_k)
{
	std::cout << "\nQuery: \"" << p_query << "\"\n";

	if (p_memory_count == 0)
	{
		std::cout << "  (no memories stored yet)\n";
		return;
	}

	size_t l_actual_k = std::min<size_t>(p_k, static_cast<size_t>(p_memory_count));

	std::vector<glia128::top_k_entry> l_hits(l_actual_k);

	auto l_qvec = embed_text(p_query);

	p_client.top_k(VECTOR_OFFSET, std::span<const float>(l_qvec), l_hits, p_memory_count);

	for (const auto& l_hit : l_hits)
	{
		memory_record l_rec{};

		const uint64_t l_index = l_hit.relative_offset / (EMBED_DIM * sizeof(float));

		p_client.read(INDEX_OFFSET + (l_index * sizeof(memory_record)),
        				std::span<uint8_t>(reinterpret_cast<uint8_t*>(&l_rec), sizeof(l_rec)));

		std::string l_text(l_rec.text_length, '\0');

		p_client.read(l_rec.text_offset,
					  std::span<uint8_t>(reinterpret_cast<uint8_t*>(l_text.data()), l_text.size()));

		std::cout << "  [score=" << l_hit.score << " | offset=" << l_hit.relative_offset << "] " << l_text << "\n";
	}
}

// Ruminate: gather top-K memories around a theme, synthesize a distilled rule, and store it back!
void ruminate(glia128::client& p_client, uint64_t& p_memory_count, std::string_view p_theme)
{
	std::cout << "\n[Ruminating on theme: \"" << p_theme << "\"]\n";

	size_t l_k = std::min<size_t>(2, static_cast<size_t>(p_memory_count));

	std::vector<glia128::top_k_entry> l_hits(l_k);

	auto l_qvec = embed_text(p_theme);

	p_client.top_k(VECTOR_OFFSET, std::span<const float>(l_qvec), l_hits, p_memory_count);

	std::string l_combined = "DISTILLED SKILL (" + std::string(p_theme) + "): ";

	for (size_t i = 0; i < l_hits.size(); ++i)
	{
		memory_record l_rec{};

		const uint64_t l_index = l_hits[i].relative_offset / (EMBED_DIM * sizeof(float));

		p_client.read(INDEX_OFFSET + (l_index * sizeof(memory_record)),
						std::span<uint8_t>(reinterpret_cast<uint8_t*>(&l_rec),
						sizeof(l_rec)));

		std::string l_text(l_rec.text_length, '\0');

		p_client.read(l_rec.text_offset,
						std::span<uint8_t>(reinterpret_cast<uint8_t*>(l_text.data()),
						l_text.size()));

		l_combined += l_text + (i + 1 < l_hits.size() ? " + " : "");
	}

	std::cout << "  -> Synthesized: " << l_combined << "\n";

	remember(p_client, p_memory_count, l_combined);
}

int main()
{
	glia128::client l_client;

	if (!l_client.connect("127.0.0.1", glia128::PORT))
	{
		std::cerr << "Failed to connect to glia128 server\n";
		return 1;
	}

	// Read persistent memory count from offset 0
	uint64_t l_memory_count = 0;
	l_client.read(CONTROL_OFFSET,
				  std::span<uint8_t>(reinterpret_cast<uint8_t*>(&l_memory_count), sizeof(l_memory_count)));

	std::cout << "Connected! Existing memories in glia128: " << l_memory_count << "\n";

	// Store 4 episodic experiences
	remember(l_client, l_memory_count, "io_uring reduces epoll syscall overhead on Linux servers.");
	remember(l_client, l_memory_count, "BLAKE3-128 gives collision-resistant 128-bit memory addresses.");
	remember(l_client, l_memory_count, "Flux and a chisel tip make SMD soldering much cleaner.");
	remember(l_client, l_memory_count, "TOP_K vector search returns only the best K matches over TCP.");

	// Recall top 2 relevant memories for different prompts
	recall(l_client, l_memory_count, "How do I speed up Linux networking syscalls?", 2);
	recall(l_client, l_memory_count, "Any tips for soldering surface mount electronics?", 2);

	ruminate(l_client, l_memory_count, "High-speed Linux vector server");
	recall(l_client, l_memory_count, "What have we learned about fast Linux vector servers?", 2);

	return 0;
}
