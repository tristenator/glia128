#ifndef GLIA128_H
#define GLIA128_H

#include <asio.hpp>
#include <blake3.h>

#include <thread>
#include <array>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <chrono>
#include <span>
#include <filesystem>
#include <string>
#include <list>
#include <unordered_map>
#include <string_view>
#include <format>
#include <charconv>
#include <algorithm>
#include <cstdlib>
#include <bit>
#include <iomanip>
#include <stdfloat>
#include <numeric>
#include <cmath>
#include <queue>

#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <csignal>

namespace glia128
{
	using asio::ip::tcp;
	using uint128_t = __uint128_t;
	using float16_t = std::float16_t;

	template <typename T>
	using dot_batch_hook_t = void(*)(std::span<const T> p_query,
										std::span<const uint8_t> p_candidates,
										std::span<uint8_t> p_scores);

	using storage_read_fn_t = void(*)(void* p_context, uint128_t p_offset, std::span<uint8_t> p_output);

	using hash_blake3_hook_t = void(*)(void* p_context,
										storage_read_fn_t p_read,
										uint128_t p_offset,
										uint64_t p_total_bytes,
										std::span<uint8_t> p_digest);

#include "glia128_configuration.h"

	static_assert(!glia128::FILESYSTEM_MOUNT_POINT.empty(), "FILESYSTEM_MOUNT_POINT cannot be empty");
	static_assert(glia128::PORT > 0, "PORT must be greater than 0");
	static_assert(glia128::MAXIMUM_PAGES > 0, "MAXIMUM_PAGES must be greater than 0");
	static_assert(glia128::PAGE_SIZE > 0, "PAGE_SIZE must be greater than 0");
	static_assert(glia128::NETWORK_TIMEOUT_SECONDS > 0, "NETWORK_TIMEOUT_SECONDS must be greater than 0");
	static_assert(glia128::MAXIMUM_PAYLOAD > 0, "MAXIMUM_PAYLOAD must be greater than 0");
	static_assert(glia128::MAXIMUM_IP_ENTRIES > 0, "MAXIMUM_IP_ENTRIES must be greater than 0");

	static_assert(static_cast<uint64_t>(glia128::NETWORK_TIMEOUT_SECONDS) * 1000ULL > glia128::MAXIMUM_MILLISECONDS, "NETWORK_TIMEOUT_SECONDS * 1000 must be greater than MAXIMUM_MILLISECONDS");

	static_assert(glia128::MAXIMUM_MILLISECONDS >= glia128::MILLISECONDS_NEW_PAGE, "MAXIMUM_MILLISECONDS must be >= MILLISECONDS_NEW_PAGE");
	static_assert(glia128::MAXIMUM_MILLISECONDS >= glia128::MILLISECONDS_COMPUTE, "MAXIMUM_MILLISECONDS must be >= MILLISECONDS_COMPUTE");

	static_assert(glia128::MAXIMUM_COMPUTE_BYTES == 0 || (glia128::MAXIMUM_PAYLOAD % sizeof(float) == 0), "MAXIMUM_PAYLOAD must be a multiple of 4 bytes");
	static_assert(glia128::MAXIMUM_COMPUTE_BYTES == 0 || glia128::MAXIMUM_COMPUTE_BYTES >= glia128::MAXIMUM_PAYLOAD, "MAXIMUM_COMPUTE_BYTES must be at least the same size as MAXIMUM_PAYLOAD");

	static_assert((glia128::MILLISECONDS_NEW_PAGE == 0 && glia128::MAXIMUM_MILLISECONDS == 0) ||
				  (glia128::MILLISECONDS_NEW_PAGE > 0 && glia128::MAXIMUM_MILLISECONDS >= glia128::MILLISECONDS_NEW_PAGE),
				  "Invalid MILLISECONDS_NEW_PAGE / MAXIMUM_MILLISECONDS combination");

	static_assert(glia128::FILESYSTEM_MOUNT_POINT.size() <= 4000, "FILESYSTEM_MOUNT_POINT.size() must be <= 4000 characters");

	static_assert(glia128::MAXIMUM_MILLISECONDS <= std::numeric_limits<uint32_t>::max(), "MAXIMUM_MILLISECONDS overflows uint32_t");


	constexpr size_t HEADER_SIZE			= 25;	// 1 byte cmd + 16 byte offset + 4 byte payload length + 4 byte parameter
	constexpr size_t MAXIMUM_RESPONSE_SIZE	= 24;	// 4 byte glia128::MAXIMUM_PAYLOAD, 8 byte glia128::MAXIMUM_COMPUTE_BYTES, 8 byte glia128::PAGE_SIZE, 4 byte glia128::MAXIMUM_MILLISECONDS
	constexpr size_t RESPONSE_SIZE			= 8;	// sub-size of response buffer (used for OPERATION_WRITE response)
	constexpr size_t TOP_K_ENTRY_WIRE_SIZE	= 12;

	constexpr uint128_t MAXIMUM_UINT128	= ~static_cast<uint128_t>(0);

	enum operations : uint8_t
	{
		OPERATION_SERVER_INFO = 0,
		OPERATION_READ = 1,
		OPERATION_WRITE = 2,
		OPERATION_DOT_BATCH_F32 = 3,
		OPERATION_DOT_BATCH_F16 = 4,
		OPERATION_DOT_BATCH_I8 = 5,
		OPERATION_TOP_K_F32 = 6,
		OPERATION_TOP_K_F16 = 7,
		OPERATION_TOP_K_I8 = 8,
		OPERATION_HASH_BLAKE3_128 = 9,
		OPERATION_HASH_BLAKE3_256 = 10
	};

	struct scanned_page
	{
		uint128_t page_index;
		std::filesystem::file_time_type last_modified;
	};

	struct page_entry
	{
		std::list<uint128_t>::iterator lru_it;
	    std::list<uint128_t>::iterator open_fd_lru_it{};

		std::chrono::steady_clock::time_point last_mtime_update{};

	    int fd = -1;
	};

	struct write_result
	{
		uint32_t bytes_written;
		uint32_t wait_ms;
		bool force_disconnect;
	};

	struct compute_result
	{
		uint32_t bytes_written;
		uint32_t wait_ms;
		bool force_disconnect;
	};

	struct client_write_result
	{
		uint32_t bytes_written;
		uint32_t wait_ms;
		bool status;
	};

	struct client_compute_result
	{
		uint32_t bytes_written;
		uint32_t wait_ms;
		bool status;
	};

	struct uint128_hash
	{
		size_t operator()(uint128_t p_value) const noexcept
		{
			uint64_t l_high	= static_cast<uint64_t>(p_value >> 64);
			uint64_t l_low	= static_cast<uint64_t>(p_value);

			return static_cast<size_t>(l_low ^ (l_high + 0x9e3779b97f4a7c15ULL + (l_low << 6) + (l_low >> 2)));
		}
	};

	struct divmod_result
	{
		uint128_t page_index; // offset / page_size
		uint64_t page_offset;  // offset % page_size
	};

	struct ip_record
	{
		std::chrono::steady_clock::time_point next_new_page_allowed_at{};
		uint32_t next_new_page_penalty_ms = 0;

		std::chrono::steady_clock::time_point next_compute_allowed_at{};
		uint32_t next_compute_penalty_ms = 0;

		std::list<asio::ip::address>::iterator lru_it;

		bool is_global_banned = false;
	};

	struct ip_check_result
	{
		bool allowed = true;
		bool should_disconnect = false;
		uint32_t wait_ms = 0;
	};

	struct page_path_buffer
	{
		// 39 bytes suffix: "/xx/yy/" (7) + 32 hex chars (32) + null terminator (1) = 40 bytes
		static constexpr size_t SUFFIX_LENGTH = 39;

		std::array<char, 4096> storage{};
		size_t length = 0;

		const char* c_str() const noexcept
		{
			return this->storage.data();
		}

		std::string_view view() const noexcept
		{
			return std::string_view(this->storage.data(), this->length);
		}
	};

	struct top_k_entry
	{
		uint64_t relative_offset;
		uint64_t index;

		float score;

		bool operator>(const glia128::top_k_entry& p_other) const noexcept
		{
			return this->score > p_other.score;
		}
	};

	inline void debug_hex(std::span<uint8_t> p_data)
	{
		for (uint8_t b : p_data)
		{
			std::cout << std::hex << std::setw(2) << std::setfill('0') << static_cast<int>(b) << ' ';
		}

		std::cout << "\n" << std::dec;
	}

	inline void debug_string(std::span<uint8_t> p_data)
	{
		for (uint8_t b : p_data)
		{
			std::cout << static_cast<char>(b) << "  ";
		}

		std::cout << "\n";
	}

	inline void sleep_milliseconds(uint32_t p_milliseconds)
	{
		if (p_milliseconds != 0)
		{
			std::this_thread::sleep_for(std::chrono::milliseconds(p_milliseconds));
		}
	}

	inline std::chrono::steady_clock::time_point get_current_time()
	{
		return std::chrono::steady_clock::now();
	}

	constexpr uint128_t make_uint128(uint64_t p_a, uint64_t p_b)
	{
		return (static_cast<uint128_t>(p_a) << 64) | p_b;
	}

	constexpr glia128::divmod_result divmod_uint128(uint128_t p_offset, uint64_t p_page_size)
	{
		uint128_t l_page_index = p_offset / p_page_size;
		uint64_t l_page_offset = static_cast<uint64_t>(p_offset % p_page_size);

		return
		{
			l_page_index,
			l_page_offset
		};
	}

	constexpr uint128_t parse_uint128(const uint8_t* p_value)
	{
		uint128_t r_value = 0;

		for (int i = 0; i < 16; ++i)
		{
			r_value = (r_value << 8) | p_value[i];
		}

		return r_value;
	}

	constexpr uint64_t parse_uint64(const uint8_t* p_value)
	{
		uint64_t r_value = 0;

		for (int i = 0; i < 8; ++i)
		{
			r_value = (r_value << 8) | p_value[i];
		}

		return r_value;
	}

	constexpr uint32_t parse_uint32(const uint8_t* p_value)
	{
		uint32_t r_value = 0;

		for (int i = 0; i < 4; ++i)
		{
			r_value = (r_value << 8) | p_value[i];
		}

		return r_value;
	}

	constexpr void pack_uint32(uint8_t* p_destination, uint32_t p_value)
	{
		p_destination[0] = static_cast<uint8_t>((p_value >> 24) & 0xFF);
		p_destination[1] = static_cast<uint8_t>((p_value >> 16) & 0xFF);
		p_destination[2] = static_cast<uint8_t>((p_value >> 8)  & 0xFF);
		p_destination[3] = static_cast<uint8_t>(p_value & 0xFF);
	}

	constexpr void pack_uint64(uint8_t* p_destination, uint64_t p_value)
	{
		p_destination[0] = static_cast<uint8_t>((p_value >> 56) & 0xFF);
		p_destination[1] = static_cast<uint8_t>((p_value >> 48) & 0xFF);
		p_destination[2] = static_cast<uint8_t>((p_value >> 40) & 0xFF);
		p_destination[3] = static_cast<uint8_t>((p_value >> 32) & 0xFF);
		p_destination[4] = static_cast<uint8_t>((p_value >> 24) & 0xFF);
		p_destination[5] = static_cast<uint8_t>((p_value >> 16) & 0xFF);
		p_destination[6] = static_cast<uint8_t>((p_value >> 8)  & 0xFF);
		p_destination[7] = static_cast<uint8_t>(p_value & 0xFF);
	}

	constexpr void pack_header(std::array<uint8_t, glia128::HEADER_SIZE>& p_header, uint8_t p_operation, const uint128_t& p_offset, uint32_t p_length, uint32_t p_parameter)
	{
		p_header[0] = p_operation;

		for (int i = 0; i < 16; ++i)
		{
			p_header[1 + i] = static_cast<uint8_t>((p_offset >> (120 - i * 8)) & 0xFF);
		}

		for (int i = 0; i < 4; ++i)
		{
			p_header[17 + i] = static_cast<uint8_t>((p_length >> (24 - i * 8)) & 0xFF);
		}

		for (int i = 0; i < 4; ++i)
		{
			p_header[21 + i] = static_cast<uint8_t>((p_parameter >> (24 - i * 8)) & 0xFF);
		}
	}

	constexpr void pack_top_k_header(std::array<uint8_t, glia128::HEADER_SIZE>& p_header, uint8_t p_operation, const uint128_t& p_offset, uint32_t p_length, uint16_t p_k, uint16_t p_n)
	{
		p_header[0] = p_operation;

		for (int i = 0; i < 16; ++i)
		{
			p_header[1 + i] = static_cast<uint8_t>((p_offset >> (120 - i * 8)) & 0xFF);
		}

		for (int i = 0; i < 4; ++i)
		{
			p_header[17 + i] = static_cast<uint8_t>((p_length >> (24 - i * 8)) & 0xFF);
		}

		for (int i = 0; i < 2; ++i)
		{
			p_header[21 + i] = static_cast<uint8_t>((p_k >> (8 - i * 8)) & 0xFF);
		}

		for (int i = 0; i < 2; ++i)
		{
			p_header[23 + i] = static_cast<uint8_t>((p_n >> (8 - i * 8)) & 0xFF);
		}
	}

	constexpr void pack_hash_blake3_header(std::array<uint8_t, glia128::HEADER_SIZE>& p_header, uint8_t p_operation, const uint128_t& p_offset, uint64_t p_parameter)
	{
		p_header[0] = p_operation;

		for (int i = 0; i < 16; ++i)
		{
			p_header[1 + i] = static_cast<uint8_t>((p_offset >> (120 - i * 8)) & 0xFF);
		}

		for (int i = 0; i < 8; ++i)
		{
			p_header[17 + i] = static_cast<uint8_t>((p_parameter >> (56 - i * 8)) & 0xFF);
		}
	}

	bool parse_hex_uint128(const std::string& p_hex, uint128_t& r_output)
	{
		if (p_hex.size() != 32)
		{
			return false;
		}

		uint64_t l_high	= 0;
		uint64_t l_low	= 0;

		const char* l_begin = p_hex.data();

		std::from_chars_result l_res_high	= std::from_chars(l_begin, l_begin + 16, l_high, 16);
		std::from_chars_result l_res_low	= std::from_chars(l_begin + 16, l_begin + 32, l_low, 16);

		// Ensure all 32 characters were valid hex digits

		if (l_res_high.ec != std::errc{} || l_res_high.ptr != l_begin + 16 ||
			l_res_low.ec != std::errc{} || l_res_low.ptr != l_begin + 32)
		{
			return false;
		}

		r_output = (static_cast<uint128_t>(l_high) << 64) | l_low;

		return true;
	}

	std::string resolve_directory_name(std::string_view p_path)
	{
		std::string r_result(p_path);

		if (r_result.starts_with("~"))
		{
			const char* l_home = std::getenv("HOME");

			if (l_home != nullptr && l_home[0] != '\0')
			{
				r_result.replace(0, 1, l_home);
			}
		}

		while (r_result.size() > 1 && r_result.back() == '/')
		{
			r_result.pop_back();
		}

		return r_result;
	}

	inline glia128::page_path_buffer make_page_path(std::string_view p_base_dir, uint128_t p_page_index) noexcept
	{
		glia128::page_path_buffer r_path{};

		const size_t l_base_len = std::min(p_base_dir.size(), r_path.storage.size() - glia128::page_path_buffer::SUFFIX_LENGTH - 1);

		std::memcpy(r_path.storage.data(), p_base_dir.data(), l_base_len);

		uint8_t l_dir1  = static_cast<uint8_t>(p_page_index & 0xFF);
		uint8_t l_dir2  = static_cast<uint8_t>((p_page_index >> 8) & 0xFF);
		uint64_t l_high = static_cast<uint64_t>(p_page_index >> 64);
		uint64_t l_low  = static_cast<uint64_t>(p_page_index);

		char* l_out = r_path.storage.data() + l_base_len;

		auto l_res = std::format_to_n(l_out,
										glia128::page_path_buffer::SUFFIX_LENGTH,
										"/{:02x}/{:02x}/{:016x}{:016x}",
										l_dir1,
										l_dir2,
										l_high,
										l_low);

		r_path.length = l_base_len + static_cast<size_t>(l_res.out - l_out);
		r_path.storage[r_path.length] = '\0';

		return r_path;
	}

	template <typename T>
	inline T load_little_endian(const uint8_t* p_source) noexcept
	{
		using l_bits_t = std::conditional_t<sizeof(T) == 8, uint64_t,
							std::conditional_t<sizeof(T) == 4, uint32_t,
							std::conditional_t<sizeof(T) == 2, uint16_t, uint8_t>>>;

		l_bits_t r_bits = 0;

		std::memcpy(&r_bits, p_source, sizeof(l_bits_t));

		if constexpr (sizeof(l_bits_t) > 1 && std::endian::native == std::endian::big)
		{
			r_bits = std::byteswap(r_bits);
		}

		return std::bit_cast<T>(r_bits);
	}

	template <typename T>
	inline void store_little_endian(uint8_t* p_destination, T p_value) noexcept
	{
		using l_bits_t = std::conditional_t<sizeof(T) == 8, uint64_t,
							std::conditional_t<sizeof(T) == 4, uint32_t,
							std::conditional_t<sizeof(T) == 2, uint16_t, uint8_t>>>;

		static_assert(sizeof(T) == sizeof(l_bits_t), "Unsupported type size for store_little_endian");

		l_bits_t l_bits = std::bit_cast<l_bits_t>(p_value);

		if constexpr (sizeof(l_bits_t) > 1 && std::endian::native == std::endian::big)
		{
			l_bits = std::byteswap(l_bits);
		}

		std::memcpy(p_destination, &l_bits, sizeof(l_bits_t));
	}

	inline void softmax(std::span<float> p_scores) noexcept
	{
		if (p_scores.empty())
		{
			return;
		}

		const float l_maximum = *std::max_element(p_scores.begin(), p_scores.end());

		float l_sum = 0.0f;

		for (float& l_value : p_scores)
		{
			l_value = std::exp(l_value - l_maximum);

			l_sum += l_value;
		}

		if (l_sum > 0.0f)
		{
			const float l_inverse_sum = 1.0f / l_sum;

			for (float& l_value : p_scores)
			{
				l_value *= l_inverse_sum;
			}
		}
	}

	template <typename T>
	inline float dot(std::span<const T> p_a, std::span<const T> p_b)
	{
		static_assert(std::is_same_v<T, float> || std::is_same_v<T, float16_t> || std::is_same_v<T, int8_t>, "glia128::dot supports float, float16_t, and int8_t only");

		if constexpr (std::is_same_v<T, int8_t>)
		{
			int32_t l_sum = std::transform_reduce(p_a.begin(), p_a.end(),
													p_b.begin(),
													int32_t{0},
													std::plus<>{},
													[](int8_t a, int8_t b) noexcept -> int32_t
													{
														return static_cast<int32_t>(a) * static_cast<int32_t>(b);
													});

			return static_cast<float>(l_sum);
		}
		else
		{
			return std::transform_reduce(p_a.begin(), p_a.end(),
										 p_b.begin(),
										 0.0f);
		}
	}

	template <typename T>
	inline size_t gemv(std::span<const T> p_weights,
					   std::span<const T> p_input,
					   std::span<const float> p_bias,
					   std::span<float> p_output) noexcept
	{
		if (p_input.empty() || p_output.empty())
		{
			return 0;
		}

		const size_t l_columns	= p_input.size();
		const size_t l_rows		= p_output.size();

		if (p_weights.size() < l_rows * l_columns || (!p_bias.empty() && p_bias.size() != l_rows))
		{
			return 0;
		}

		for (size_t i = 0; i < l_rows; ++i)
		{
			std::span<const T> l_row = p_weights.subspan(i * l_columns, l_columns);

			float l_score = glia128::dot<T>(p_input, l_row);

			if (!p_bias.empty())
			{
				l_score += p_bias[i];
			}

			p_output[i] = l_score;
		}

		return l_rows;
	}
//
// glia128::check_path is unused, but left in for reference/debugging
//
	inline void check_path(const std::string& p_path)
	{
		std::filesystem::path l_path(p_path);

		std::error_code l_error_code;

		std::filesystem::file_status l_status = std::filesystem::status(l_path, l_error_code);

		if (l_error_code)
		{
			std::cerr << "Filesystem error: " << l_error_code.message() << "\n";

			return;
		}

		bool l_exists		= std::filesystem::exists(l_status);
		bool l_is_directory	= std::filesystem::is_directory(l_status);

		if (!l_exists)
		{
			std::cout << "Path does not exist.\n";

			std::filesystem::create_directories(l_path, l_error_code);

			if (l_error_code)
			{
				std::cout << "could not create path";
			}
		}
		else if (l_is_directory)
		{
			std::cout << "Path exists and IS a directory.\n";
		}
		else
		{
			std::cout << "Path exists, but is NOT a directory (e.g. regular file).\n";
		}
	}

	class ip_engine
	{
		public:

		ip_engine()
		{
		}

		bool init()
		{
			if constexpr (glia128::MILLISECONDS_NEW_PAGE != 0 ||
							glia128::MILLISECONDS_COMPUTE != 0)
			{
				this->records.reserve(glia128::MAXIMUM_IP_ENTRIES);
			}

			this->global_next_new_page_allowed	= glia128::get_current_time();
			this->global_next_compute_allowed	= this->global_next_new_page_allowed;

			return true;
		}

		void set_global_next_new_page_allowed()
		{
			if constexpr (glia128::MILLISECONDS_NEW_PAGE != 0)
			{
				this->global_next_new_page_allowed = glia128::get_current_time() + std::chrono::milliseconds(glia128::MILLISECONDS_NEW_PAGE);
			}
			else
			{
				this->global_next_new_page_allowed = glia128::get_current_time();
			}
		}

		void set_global_next_compute_allowed()
		{
			if constexpr (glia128::MILLISECONDS_COMPUTE != 0)
			{
				this->global_next_compute_allowed = glia128::get_current_time() + std::chrono::milliseconds(glia128::MILLISECONDS_COMPUTE);
			}
			else
			{
				this->global_next_compute_allowed = glia128::get_current_time();
			}
		}

		std::chrono::steady_clock::time_point get_global_next_new_page_allowed()
		{
			if constexpr (glia128::MILLISECONDS_NEW_PAGE != 0)
			{
				return this->global_next_new_page_allowed;
			}
			else
			{
				return glia128::get_current_time();
			}
		}

		std::chrono::steady_clock::time_point get_global_next_compute_allowed()
		{
			if constexpr (glia128::MILLISECONDS_COMPUTE != 0)
			{
				return this->global_next_compute_allowed;
			}
			else
			{
				return glia128::get_current_time();
			}
		}

		uint32_t get_next_new_page_file_wait_milliseconds()
		{
			if constexpr (glia128::MILLISECONDS_NEW_PAGE == 0)
			{
				return 0;
			}

			auto l_now = glia128::get_current_time();

			if (l_now < this->global_next_new_page_allowed)
			{
				std::chrono::milliseconds l_wait = std::chrono::ceil<std::chrono::milliseconds>(this->global_next_new_page_allowed - l_now);

				uint32_t r_wait_ms = static_cast<uint32_t>(l_wait.count());

				return r_wait_ms;
			}
			else
			{
				return 0;
			}
		}

		uint32_t get_next_compute_wait_milliseconds()
		{
			if constexpr (glia128::MILLISECONDS_COMPUTE == 0)
			{
				return 0;
			}

			auto l_now = glia128::get_current_time();

			if (l_now < this->global_next_compute_allowed)
			{
				std::chrono::milliseconds l_wait = std::chrono::ceil<std::chrono::milliseconds>(this->global_next_compute_allowed - l_now);

				uint32_t r_wait_ms = static_cast<uint32_t>(l_wait.count());

				return r_wait_ms;
			}
			else
			{
				return 0;
			}
		}

		// before allocating a new page: verify the client respected their previous wait_ms

		glia128::ip_check_result check_next_new_page_permission(const asio::ip::address& p_ip_address)
		{
			if constexpr (glia128::MILLISECONDS_NEW_PAGE == 0)
			{
				return glia128::ip_check_result{true, false, 0};
			}

			glia128::ip_record& l_record = this->get_or_create_ip_record(p_ip_address);

			std::chrono::steady_clock::time_point l_now = glia128::get_current_time();

			if (l_now < l_record.next_new_page_allowed_at)
			{
				// Client jumped the gun! Escalate penalty exponentially.

				if (l_record.next_new_page_penalty_ms == 0)
				{
					l_record.next_new_page_penalty_ms = glia128::MILLISECONDS_NEW_PAGE;
				}
				else
				{
					uint32_t l_current_next_new_page_penalty_ms = l_record.next_new_page_penalty_ms;

					l_record.next_new_page_penalty_ms *= 2;

					if (l_record.next_new_page_penalty_ms < l_current_next_new_page_penalty_ms)
					{
						l_record.next_new_page_penalty_ms = l_current_next_new_page_penalty_ms;
					}
				}

				bool l_disconnect = false;

				if (l_record.next_new_page_penalty_ms > glia128::MAXIMUM_MILLISECONDS)
				{
					l_record.next_new_page_penalty_ms = static_cast<uint32_t>(glia128::MAXIMUM_MILLISECONDS);

					l_disconnect = true;

					this->set_ip_global_banned(p_ip_address, true);
				}

				l_record.next_new_page_allowed_at = l_now + std::chrono::milliseconds(l_record.next_new_page_penalty_ms);

				return glia128::ip_check_result{false, l_disconnect, l_record.next_new_page_penalty_ms};
			}

			return glia128::ip_check_result{true, false, 0};
		}

		// the client behaved with wait_ms, but lost a fair race against the global timer

		void set_polite_next_new_page_wait(const asio::ip::address& p_ip_address,
											std::chrono::steady_clock::time_point p_global_next_new_page_allowed)
		{
			if constexpr (glia128::MILLISECONDS_NEW_PAGE == 0)
			{
				return;
			}

			glia128::ip_record& l_record = this->get_or_create_ip_record(p_ip_address);

			l_record.next_new_page_allowed_at = p_global_next_new_page_allowed;
		}

		glia128::ip_check_result check_next_compute_permission(const asio::ip::address& p_ip_address)
		{
			if constexpr (glia128::MILLISECONDS_COMPUTE == 0)
			{
				return glia128::ip_check_result{true, false, 0};
			}

			glia128::ip_record& l_record = this->get_or_create_ip_record(p_ip_address);

			std::chrono::steady_clock::time_point l_now = glia128::get_current_time();

			if (l_now < l_record.next_compute_allowed_at)
			{
				// Client jumped the gun! Escalate penalty exponentially.

				if (l_record.next_compute_penalty_ms == 0)
				{
					l_record.next_compute_penalty_ms = glia128::MILLISECONDS_COMPUTE;
				}
				else
				{
					uint32_t l_current_next_compute_penalty_ms = l_record.next_compute_penalty_ms;

					l_record.next_compute_penalty_ms *= 2;

					if (l_record.next_compute_penalty_ms < l_current_next_compute_penalty_ms)
					{
						l_record.next_compute_penalty_ms = l_current_next_compute_penalty_ms;
					}
				}

				bool l_disconnect = false;

				if (l_record.next_compute_penalty_ms > glia128::MAXIMUM_MILLISECONDS)
				{
					l_record.next_compute_penalty_ms = static_cast<uint32_t>(glia128::MAXIMUM_MILLISECONDS);

					l_disconnect = true;

					this->set_ip_global_banned(p_ip_address, true);
				}

				l_record.next_compute_allowed_at = l_now + std::chrono::milliseconds(l_record.next_compute_penalty_ms);

				return glia128::ip_check_result{false, l_disconnect, l_record.next_compute_penalty_ms};
			}

			return glia128::ip_check_result{true, false, 0};
		}

		void set_polite_next_compute_wait(const asio::ip::address& p_ip_address,
											std::chrono::steady_clock::time_point p_global_next_compute_allowed)
		{
			if constexpr (glia128::MILLISECONDS_COMPUTE == 0)
			{
				return;
			}

			glia128::ip_record& l_record = this->get_or_create_ip_record(p_ip_address);

			l_record.next_compute_allowed_at = p_global_next_compute_allowed;
		}

		void set_ip_global_banned(const asio::ip::address& p_ip_address, bool p_is_global_banned)
		{
			if constexpr (glia128::MILLISECONDS_NEW_PAGE == 0 && glia128::MILLISECONDS_COMPUTE == 0)
			{
				return;
			}

			glia128::ip_record& l_record = this->get_or_create_ip_record(p_ip_address);

			l_record.is_global_banned = p_is_global_banned;

			if (l_record.is_global_banned)
			{
				l_record.next_new_page_allowed_at	= glia128::get_current_time() + std::chrono::milliseconds(glia128::MAXIMUM_MILLISECONDS);
				l_record.next_compute_allowed_at	= l_record.next_new_page_allowed_at;
			}
			else
			{
				l_record.next_new_page_allowed_at	= glia128::get_current_time();
				l_record.next_compute_allowed_at	= l_record.next_new_page_allowed_at;

				l_record.next_new_page_penalty_ms	= 0;
				l_record.next_compute_penalty_ms	= 0;
			}
		}

		bool get_ip_global_banned(const asio::ip::address& p_ip_address)
		{
			if constexpr (glia128::MILLISECONDS_NEW_PAGE == 0 && glia128::MILLISECONDS_COMPUTE == 0)
			{
				return false;
			}

			std::unordered_map<asio::ip::address, glia128::ip_record>::const_iterator i = this->records.find(p_ip_address);

			if (i != this->records.end())
			{
				return i->second.is_global_banned;
			}
			else
			{
				return false;
			}
		}

		bool get_ip_global_ban_expired(const asio::ip::address& p_ip_address)
		{
			if constexpr (glia128::MILLISECONDS_NEW_PAGE == 0 && glia128::MILLISECONDS_COMPUTE == 0)
			{
				return true;
			}

			glia128::ip_record& l_record = this->get_or_create_ip_record(p_ip_address);

			if (l_record.next_new_page_allowed_at <= glia128::get_current_time() &&
				l_record.next_compute_allowed_at <= glia128::get_current_time())
			{
				return true;
			}
			else
			{
				return false;
			}
		}

		void record_successful_write(const asio::ip::address& p_ip)
		{
			if constexpr (glia128::MILLISECONDS_NEW_PAGE == 0)
			{
				return;
			}

			glia128::ip_record& l_record = this->get_or_create_ip_record(p_ip);

			l_record.next_new_page_allowed_at = glia128::get_current_time();
			l_record.next_new_page_penalty_ms = 0;
		}

		void record_successful_compute(const asio::ip::address& p_ip)
		{
			if constexpr (glia128::MILLISECONDS_COMPUTE == 0)
			{
				return;
			}

			glia128::ip_record& l_record = this->get_or_create_ip_record(p_ip);

			l_record.next_compute_allowed_at = glia128::get_current_time();
			l_record.next_compute_penalty_ms = 0;
		}

		private:

		std::list<asio::ip::address> lru_list;
		std::unordered_map<asio::ip::address, glia128::ip_record> records;

		std::chrono::steady_clock::time_point global_next_new_page_allowed;
		std::chrono::steady_clock::time_point global_next_compute_allowed;

		glia128::ip_record& get_or_create_ip_record(const asio::ip::address& p_ip)
		{
			auto l_iterator = this->records.find(p_ip);

			if (l_iterator != this->records.end())
			{
				this->lru_list.splice(this->lru_list.begin(), this->lru_list, l_iterator->second.lru_it);

				return l_iterator->second;
			}

			if (this->records.size() >= glia128::MAXIMUM_IP_ENTRIES && !this->lru_list.empty())
			{
				asio::ip::address l_oldest_ip = this->lru_list.back();

				this->lru_list.pop_back();

				this->records.erase(l_oldest_ip);
			}

			this->lru_list.push_front(p_ip);

			auto [l_inserted_it, _] = this->records.emplace(p_ip, glia128::ip_record{std::chrono::steady_clock::time_point{}, 0, std::chrono::steady_clock::time_point{}, 0, this->lru_list.begin(), false});

			return l_inserted_it->second;
		}
	};

	class engine
	{
		public:

		engine(glia128::ip_engine* p_ip) : ip(p_ip)
		{
		}

		bool init()
		{
			this->filesystem_mount_point = glia128::resolve_directory_name(glia128::FILESYSTEM_MOUNT_POINT);

			this->ip->set_global_next_new_page_allowed();
			this->ip->set_global_next_compute_allowed();

			// existing page files oldest -> newest

			std::vector<glia128::scanned_page> l_scanned = this->scan_existing_pages();

			// if disk holds more pages than `max_pages`, delete the oldest surplus files first

			size_t l_surplus = (l_scanned.size() > glia128::MAXIMUM_PAGES)
								? (l_scanned.size() - glia128::MAXIMUM_PAGES)
								: 0;

			for (size_t i = 0; i < l_surplus; ++i)
			{
				glia128::page_path_buffer l_victim_path = glia128::make_page_path(this->filesystem_mount_point, l_scanned[i].page_index);

				::unlink(l_victim_path.c_str());
			}

			// reserve hash map buckets upfront to prevent rehashing

			size_t l_keep_count = l_scanned.size() - l_surplus;

			this->page_index_map.reserve(l_keep_count);

			// insert surviving pages oldest -> newest using `push_front`
			// Result: oldest surviving page sits at `lru_list.back()`, newest sits at `lru_list.front()`

			for (size_t i = l_surplus; i < l_scanned.size(); ++i)
			{
				uint128_t l_page_index = l_scanned[i].page_index;

				this->lru_list.push_front(l_page_index);
				this->page_index_map.emplace(l_page_index, glia128::page_entry{this->lru_list.begin(), {}});
			}

			return true;
		}

		glia128::write_result process_write(const asio::ip::address& p_ip_address, uint128_t p_offset, std::span<const uint8_t> p_data)
		{
			glia128::write_result r_write_result{0, 0, false};

			size_t l_remaining		= p_data.size();
			size_t l_data_position	= 0;

			if (l_remaining == 0)
			{
				return r_write_result;
			}

			uint128_t l_page_index = p_offset / glia128::PAGE_SIZE;
			uint64_t l_page_offset = static_cast<uint64_t>(p_offset % glia128::PAGE_SIZE);

			while (l_remaining > 0)
			{
				uint64_t l_space_in_page	= glia128::PAGE_SIZE - l_page_offset;
				size_t l_chunk_length		= static_cast<size_t>(std::min<uint64_t>(l_remaining, l_space_in_page));

				std::span<const uint8_t> l_chunk = p_data.subspan(l_data_position, l_chunk_length);

				bool l_is_new_page = this->is_new_page_file_required(l_page_index);

				if (l_is_new_page)
				{
					glia128::ip_check_result l_ip_check_result = this->ip->check_next_new_page_permission(p_ip_address);

					if (!l_ip_check_result.allowed)
					{
						if (l_ip_check_result.should_disconnect)
						{
							r_write_result.force_disconnect = true;
						}

						r_write_result.wait_ms = l_ip_check_result.wait_ms;

						return r_write_result;
					}

					uint32_t l_wait_ms = this->ip->get_next_new_page_file_wait_milliseconds();

					if (l_wait_ms != 0)
					{
						this->ip->set_polite_next_new_page_wait(p_ip_address, this->ip->get_global_next_new_page_allowed());

						r_write_result.wait_ms = l_wait_ms;

						return r_write_result;
					}
				}

				l_is_new_page = this->touch_or_allocate_page(l_page_index);

				// 2. Write `l_chunk` onto disk at `l_page_offset` inside `l_page_index`

				this->write_page_file(l_page_index, l_page_offset, l_chunk, l_is_new_page);

				this->ip->record_successful_write(p_ip_address);

				r_write_result.bytes_written += l_chunk_length;

				// 3. Advance to the start of the next page

				l_remaining		-= l_chunk_length;
				l_data_position	+= l_chunk_length;
				l_page_offset	= 0;

				++l_page_index;
			}

			return r_write_result;
		}

		void process_read(uint128_t p_offset, std::span<uint8_t> p_output)
		{
			size_t l_remaining		= p_output.size();
			size_t l_out_position	= 0;

			if (l_remaining == 0)
			{
				return;
			}

			uint128_t l_page_index = p_offset / glia128::PAGE_SIZE;
			uint64_t l_page_offset = static_cast<uint64_t>(p_offset % glia128::PAGE_SIZE);

			while (l_remaining > 0)
			{
				uint64_t l_space_in_page	= glia128::PAGE_SIZE - l_page_offset;
				size_t l_chunk_length		= static_cast<size_t>(std::min<uint64_t>(l_remaining, l_space_in_page));

				std::span<uint8_t> l_chunk = p_output.subspan(l_out_position, l_chunk_length);

				auto l_found = this->page_index_map.find(l_page_index);

				if (l_found != this->page_index_map.end())
				{
					this->lru_list.splice(this->lru_list.begin(), this->lru_list, l_found->second.lru_it);

					bool l_touch_mtime = false;

					if constexpr (glia128::PAGE_FILE_MTIME_UPDATE_SECONDS == 0)
					{
						l_touch_mtime = true;
					}
					else
					{
						auto l_now = glia128::get_current_time();

						if ((l_now - l_found->second.last_mtime_update) >= std::chrono::seconds(glia128::PAGE_FILE_MTIME_UPDATE_SECONDS))
						{
							l_found->second.last_mtime_update = l_now;

							l_touch_mtime = true;
						}
					}

					this->read_page_file(l_page_index, l_page_offset, l_chunk, l_touch_mtime);
				}
				else
				{
					std::fill(l_chunk.begin(), l_chunk.end(), 0);
				}

				l_remaining		-= l_chunk_length;
				l_out_position	+= l_chunk_length;
				l_page_offset	= 0;

				++l_page_index;
			}
		}

		template <typename T, bool t_internal>
		glia128::compute_result process_dot_batch(const asio::ip::address& p_ip_address,
													uint128_t p_offset,
													std::span<uint8_t> p_payload,
													uint32_t p_vector_length_in_bytes,
													uint64_t p_total_compute_bytes)
		{
			glia128::compute_result r_compute_result{0, 0, false};

			if constexpr (!t_internal)
			{
				glia128::ip_check_result l_ip_check_result = this->ip->check_next_compute_permission(p_ip_address);

				if (!l_ip_check_result.allowed)
				{
					if (l_ip_check_result.should_disconnect)
					{
						r_compute_result.force_disconnect = true;
					}

					r_compute_result.wait_ms = l_ip_check_result.wait_ms;

					return r_compute_result;
				}

				uint32_t l_wait_ms = this->ip->get_next_compute_wait_milliseconds();

				if (l_wait_ms != 0)
				{
					this->ip->set_polite_next_compute_wait(p_ip_address, this->ip->get_global_next_compute_allowed());

					r_compute_result.wait_ms = l_wait_ms;

					return r_compute_result;
				}
			}

			size_t l_vector_traits = p_vector_length_in_bytes / sizeof(T);

			T* l_dot_batch_pointer = nullptr;

			if constexpr (!t_internal)
			{
				l_dot_batch_pointer = std::start_lifetime_as_array<T>(this->dot_batch_scratch.data(), l_vector_traits);

				for (size_t i = 0; i < l_vector_traits; ++i)
				{
					l_dot_batch_pointer[i] = glia128::load_little_endian<T>(p_payload.data() + i * sizeof(T));
				}
			}
			else
			{
				l_dot_batch_pointer = std::launder(reinterpret_cast<T*>(this->dot_batch_scratch.data()));
			}

			size_t l_remaining_vectors	= static_cast<size_t>(p_total_compute_bytes) / p_vector_length_in_bytes;
			size_t l_vectors_per_chunk	= this->read_scratch.size() / p_vector_length_in_bytes;

			size_t l_score_index = 0;

			while (l_remaining_vectors > 0)
			{
				size_t l_vectors_to_read	= std::min<size_t>(l_remaining_vectors, l_vectors_per_chunk);
				size_t l_bytes_to_read		= l_vectors_to_read * p_vector_length_in_bytes;

				std::span<uint8_t> l_chunk(this->read_scratch.data(), l_bytes_to_read);

				this->process_read(p_offset, l_chunk);

				constexpr auto l_hook = []() constexpr
				{
					if constexpr (std::is_same_v<T, float>)
					{
						return glia128::DOT_BATCH_F32_HOOK;
					}
					else if constexpr (std::is_same_v<T, float16_t>)
					{
						return glia128::DOT_BATCH_F16_HOOK;
					}
					else
					{
						return glia128::DOT_BATCH_I8_HOOK;
					}
				}();

				if constexpr (l_hook != nullptr)
				{
					l_hook(std::span<const T>(l_dot_batch_pointer, l_vector_traits),
							l_chunk,
							p_payload.subspan(l_score_index * sizeof(float), l_vectors_to_read * sizeof(float)));

					l_score_index += l_vectors_to_read;
				}
				else
				{
					for (size_t i = 0; i < l_vectors_to_read; ++i)
					{
						const uint8_t* l_vector_bytes = l_chunk.data() + (i * p_vector_length_in_bytes);

						float l_score = 0.0f;

						if constexpr (std::is_same<T, float>())
						{
							for (size_t j = 0; j < l_vector_traits; ++j)
							{
								float l_value = glia128::load_little_endian<float>(l_vector_bytes + (j * sizeof(float)));

								l_score += l_dot_batch_pointer[j] * l_value;
							}
						}
						else if constexpr (std::is_same<T, float16_t>())
						{
							for (size_t j = 0; j < l_vector_traits; ++j)
							{
								float l_value = glia128::load_little_endian<float16_t>(l_vector_bytes + (j * sizeof(float16_t)));

								l_score += l_dot_batch_pointer[j] * l_value;
							}
						}
						else if constexpr (std::is_same<T, int8_t>())
						{
							int32_t l_sum = 0;

							for (size_t j = 0; j < l_vector_traits; ++j)
							{
								int8_t l_value = static_cast<int8_t>(l_vector_bytes[j]);

								l_sum += static_cast<int32_t>(l_dot_batch_pointer[j]) * static_cast<int32_t>(l_value);
							}

							l_score = static_cast<float>(l_sum);
						}

						glia128::store_little_endian<float>(p_payload.data() + (l_score_index * sizeof(float)), l_score);

						++l_score_index;
					}
				}

				l_remaining_vectors -= l_vectors_to_read;

				p_offset += l_bytes_to_read;
			}

			r_compute_result.bytes_written = static_cast<uint32_t>(l_score_index * sizeof(float));

			if constexpr (!t_internal)
			{
				this->ip->record_successful_compute(p_ip_address);
				this->ip->set_global_next_compute_allowed();

				{
					uint32_t l_wait_ms = this->ip->get_next_compute_wait_milliseconds();

					if (l_wait_ms != 0)
					{
						this->ip->set_polite_next_compute_wait(p_ip_address, this->ip->get_global_next_compute_allowed());

						r_compute_result.wait_ms = l_wait_ms;

						return r_compute_result;
					}
				}
			}

			return r_compute_result;
		}

		template <typename T>
		glia128::compute_result process_top_k(const asio::ip::address& p_ip_address,
												uint128_t p_offset,
												std::span<uint8_t> p_payload,
												uint32_t p_vector_length_in_bytes,
												uint16_t p_k,
												uint16_t p_n)
		{
			glia128::compute_result r_compute_result{0, 0, false};

			{
				glia128::ip_check_result l_ip_check_result = this->ip->check_next_compute_permission(p_ip_address);

				if (!l_ip_check_result.allowed)
				{
					if (l_ip_check_result.should_disconnect)
					{
						r_compute_result.force_disconnect = true;
					}

					r_compute_result.wait_ms = l_ip_check_result.wait_ms;

					return r_compute_result;
				}

				uint32_t l_wait_ms = this->ip->get_next_compute_wait_milliseconds();

				if (l_wait_ms != 0)
				{
					this->ip->set_polite_next_compute_wait(p_ip_address, this->ip->get_global_next_compute_allowed());

					r_compute_result.wait_ms = l_wait_ms;

					return r_compute_result;
				}
			}

			if (p_k == 0 || p_n == 0)
			{
				return r_compute_result;
			}

			std::vector<glia128::top_k_entry> l_heap_storage;

			l_heap_storage.reserve(p_k);

			std::priority_queue<glia128::top_k_entry, std::vector<glia128::top_k_entry>, std::greater<glia128::top_k_entry>> l_heap(std::greater<glia128::top_k_entry>{}, std::move(l_heap_storage));

			size_t l_vector_traits = p_vector_length_in_bytes / sizeof(T);

			T* l_dot_batch_pointer = std::start_lifetime_as_array<T>(this->dot_batch_scratch.data(), l_vector_traits);

			for (size_t i = 0; i < l_vector_traits; ++i)
			{
				l_dot_batch_pointer[i] = glia128::load_little_endian<T>(p_payload.data() + i * sizeof(T));
			}

			constexpr size_t l_maximum_scores_per_batch = glia128::MAXIMUM_PAYLOAD / sizeof(float);

			uint64_t l_base_offset	= 0;
			uint32_t l_remaining	= p_n;

			while (l_remaining > 0)
			{
				uint32_t l_batch_count = static_cast<uint32_t>(std::min<size_t>(l_remaining, l_maximum_scores_per_batch));
				uint64_t l_batch_bytes = static_cast<uint64_t>(l_batch_count) * p_vector_length_in_bytes;

				this->process_dot_batch<T, true>(p_ip_address, p_offset, p_payload, p_vector_length_in_bytes, l_batch_bytes);

				for (uint64_t i = 0; i < l_batch_count; ++i)
				{
					float l_score = glia128::load_little_endian<float>(p_payload.data() + (i * sizeof(float)));

					if (l_heap.size() < p_k)
					{
						l_heap.push(glia128::top_k_entry{l_base_offset + (i * p_vector_length_in_bytes), 0, l_score});
					}
					else if (l_score > l_heap.top().score)
					{
						l_heap.pop();
						l_heap.push(glia128::top_k_entry{l_base_offset + (i * p_vector_length_in_bytes), 0, l_score});
					}
				}

				l_remaining -= l_batch_count;

				l_base_offset	+= l_batch_bytes;
				p_offset		+= l_batch_bytes;
			}

			size_t l_total_winning_entries = l_heap.size();

			for (size_t i = l_heap.size(); i > 0; --i)
			{
				const glia128::top_k_entry l_entry = l_heap.top();

				l_heap.pop();

				uint8_t* l_destination = p_payload.data() + ((i - 1) * glia128::TOP_K_ENTRY_WIRE_SIZE);

				glia128::store_little_endian<uint64_t>(l_destination + 0, l_entry.relative_offset);
				glia128::store_little_endian<float>(l_destination + 8, l_entry.score);
			}

			r_compute_result.bytes_written = static_cast<uint32_t>(l_total_winning_entries) * glia128::TOP_K_ENTRY_WIRE_SIZE;

			this->ip->record_successful_compute(p_ip_address);
			this->ip->set_global_next_compute_allowed();

			{
				uint32_t l_wait_ms = this->ip->get_next_compute_wait_milliseconds();

				if (l_wait_ms != 0)
				{
					this->ip->set_polite_next_compute_wait(p_ip_address, this->ip->get_global_next_compute_allowed());

					r_compute_result.wait_ms = l_wait_ms;
				}
			}

			return r_compute_result;
		}

		template <size_t t_digest_bytes>
		glia128::compute_result process_hash_blake3(const asio::ip::address& p_ip_address,
														uint128_t p_offset,
														std::span<uint8_t> p_payload,
														uint64_t p_total_compute_bytes)
		{
			glia128::compute_result r_compute_result{0, 0, false};

			{
				glia128::ip_check_result l_ip_check_result = this->ip->check_next_compute_permission(p_ip_address);

				if (!l_ip_check_result.allowed)
				{
					if (l_ip_check_result.should_disconnect)
					{
						r_compute_result.force_disconnect = true;
					}

					r_compute_result.wait_ms = l_ip_check_result.wait_ms;

					return r_compute_result;
				}

				uint32_t l_wait_ms = this->ip->get_next_compute_wait_milliseconds();

				if (l_wait_ms != 0)
				{
					this->ip->set_polite_next_compute_wait(p_ip_address, this->ip->get_global_next_compute_allowed());

					r_compute_result.wait_ms = l_wait_ms;

					return r_compute_result;
				}
			}

			if constexpr (glia128::HASH_BLAKE3_HOOK != nullptr)
			{
				auto l_reader = [](void* p_ctx, uint128_t p_offset, std::span<uint8_t> p_output)
				{
					static_cast<glia128::engine*>(p_ctx)->process_read(p_offset, p_output);
				};

				glia128::HASH_BLAKE3_HOOK(this,
											l_reader,
											p_offset,
											p_total_compute_bytes,
											p_payload.subspan(0, t_digest_bytes));
			}
			else
			{
				blake3_hasher l_hasher;

				blake3_hasher_init(&l_hasher);

				size_t l_remaining_bytes = static_cast<size_t>(p_total_compute_bytes);

				while (l_remaining_bytes > 0)
				{
					size_t l_bytes_to_read = static_cast<size_t>(std::min<uint64_t>(l_remaining_bytes, this->read_scratch.size()));

					std::span<uint8_t> l_chunk(this->read_scratch.data(), l_bytes_to_read);

					this->process_read(p_offset, l_chunk);

					blake3_hasher_update(&l_hasher, l_chunk.data(), l_chunk.size());

					l_remaining_bytes	-= l_bytes_to_read;
					p_offset			+= l_bytes_to_read;
				}

				blake3_hasher_finalize(&l_hasher, p_payload.data(), t_digest_bytes);
			}

			r_compute_result.bytes_written = static_cast<uint32_t>(t_digest_bytes);

			this->ip->record_successful_compute(p_ip_address);
			this->ip->set_global_next_compute_allowed();

			{
				uint32_t l_wait_ms = this->ip->get_next_compute_wait_milliseconds();

				if (l_wait_ms != 0)
				{
					this->ip->set_polite_next_compute_wait(p_ip_address, this->ip->get_global_next_compute_allowed());

					r_compute_result.wait_ms = l_wait_ms;

					return r_compute_result;
				}
			}

			return r_compute_result;
		}

		private:

		glia128::ip_engine* ip;

		std::string filesystem_mount_point;

		std::list<uint128_t> lru_list;
		std::list<uint128_t> open_fd_lru_list;

		std::unordered_map<uint128_t, glia128::page_entry, glia128::uint128_hash> page_index_map;

		alignas(64) std::array<uint8_t, glia128::MAXIMUM_PAYLOAD> read_scratch{};
		alignas(64) std::array<uint8_t, glia128::MAXIMUM_PAYLOAD> dot_batch_scratch{};

		int get_or_open_page_fd(uint128_t p_page_index, glia128::page_entry& p_entry, bool p_is_new_page)
		{
			if (p_entry.fd >= 0)
			{
				if constexpr (glia128::MAXIMUM_OPEN_PAGE_FILES > 0)
				{
					this->open_fd_lru_list.splice(this->open_fd_lru_list.begin(), this->open_fd_lru_list, p_entry.open_fd_lru_it);
				}

				return p_entry.fd;
			}

			if constexpr (glia128::MAXIMUM_OPEN_PAGE_FILES > 0)
			{
				while (this->open_fd_lru_list.size() >= glia128::MAXIMUM_OPEN_PAGE_FILES)
				{
					uint128_t l_victim_index = this->open_fd_lru_list.back();

					this->open_fd_lru_list.pop_back();

					auto l_victim_it = this->page_index_map.find(l_victim_index);

					if (l_victim_it != this->page_index_map.end() && l_victim_it->second.fd >= 0)
					{
						::close(l_victim_it->second.fd);

						l_victim_it->second.fd = -1;
					}
				}
			}

			glia128::page_path_buffer l_path = glia128::make_page_path(this->filesystem_mount_point, p_page_index);

			auto l_ensure_parent_dirs = [&]()
			{
				const size_t l_dir_end	= l_path.length - 33;
				const char l_saved		= l_path.storage[l_dir_end];

				l_path.storage[l_dir_end] = '\0';

				std::error_code l_error_code;

				std::filesystem::create_directories(l_path.view(), l_error_code);

				l_path.storage[l_dir_end] = l_saved;
			};

			if (p_is_new_page)
			{
				l_ensure_parent_dirs();
			}

			int l_flags	= p_is_new_page ? (O_RDWR | O_CREAT | O_TRUNC) : O_RDWR;
			int l_fd	= ::open(l_path.c_str(), l_flags, 0644);

			if (l_fd < 0 && p_is_new_page)
			{
				return -1;
			}

			if (l_fd < 0 && !p_is_new_page)
			{
				l_ensure_parent_dirs();

				l_fd = ::open(l_path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);

				if (l_fd < 0)
				{
					return -1;
				}

				p_is_new_page = true;
			}

			if (p_is_new_page)
			{
				if (::ftruncate(l_fd, static_cast<off_t>(glia128::PAGE_SIZE)) != 0)
				{
					::close(l_fd);

					return -1;
				}
			}

			if constexpr (glia128::MAXIMUM_OPEN_PAGE_FILES > 0)
			{
				this->open_fd_lru_list.push_front(p_page_index);

				p_entry.fd				= l_fd;
				p_entry.open_fd_lru_it	= this->open_fd_lru_list.begin();
			}

			return l_fd;
		}

		bool is_new_page_file_required(uint128_t p_page_index)
		{
			auto l_iterator = this->page_index_map.find(p_page_index);

			return (l_iterator == this->page_index_map.end());
		}

// Returns `true` if a brand-new page slot was allocated on disk, `false` if it already existed

		bool touch_or_allocate_page(uint128_t p_page_index)
		{
			auto l_found = this->page_index_map.find(p_page_index);

			// Case A: Page already exists in memory/disk -> promote or refresh recency!

			if (l_found != this->page_index_map.end())
			{
				this->lru_list.splice(this->lru_list.begin(), this->lru_list, l_found->second.lru_it);

				l_found->second.last_mtime_update = glia128::get_current_time();

				return false;
			}
			else
			{
				if (this->page_index_map.size() >= glia128::MAXIMUM_PAGES)
				{
					this->evict_one_page();
				}

				this->lru_list.push_front(p_page_index);

				this->page_index_map.emplace(p_page_index, glia128::page_entry{this->lru_list.begin(), this->open_fd_lru_list.end(), glia128::get_current_time(), -1});

				return true;
			}
		}

		void evict_one_page()
		{
			if (this->lru_list.empty())
			{
				return;
			}

			uint128_t l_victim_page_index = this->lru_list.back();

			this->lru_list.pop_back();

			auto l_page_index_map_it = this->page_index_map.find(l_victim_page_index);

			if (l_page_index_map_it != this->page_index_map.end())
			{
				if constexpr (glia128::MAXIMUM_OPEN_PAGE_FILES > 0)
				{
					if (l_page_index_map_it->second.fd >= 0)
					{
						this->open_fd_lru_list.erase(l_page_index_map_it->second.open_fd_lru_it);

						::close(l_page_index_map_it->second.fd);
					}
				}

				this->page_index_map.erase(l_page_index_map_it);
			}

			{
				glia128::page_path_buffer l_victim_path = glia128::make_page_path(this->filesystem_mount_point, l_victim_page_index);

				::unlink(l_victim_path.c_str());
			}
		}

		void write_page_file(uint128_t p_page_index,
								uint64_t p_page_offset,
								std::span<const uint8_t> p_chunk,
								bool p_is_new_page)
		{
			if (p_is_new_page)
			{
				this->ip->set_global_next_new_page_allowed();
			}

			auto l_page_index_map_it = this->page_index_map.find(p_page_index);

			if (l_page_index_map_it == this->page_index_map.end())
			{
				return;
			}

			int l_fd = this->get_or_open_page_fd(p_page_index, l_page_index_map_it->second, p_is_new_page);

			if (l_fd < 0)
			{
				return;
			}

			size_t l_written_total = 0;

			while (l_written_total < p_chunk.size())
			{
				ssize_t l_n = ::pwrite(l_fd,
										p_chunk.data() + l_written_total,
										p_chunk.size() - l_written_total,
										static_cast<off_t>(p_page_offset + l_written_total));

				if (l_n <= 0)
				{
					break;
				}

				l_written_total += static_cast<size_t>(l_n);
			}

			if constexpr (glia128::MAXIMUM_OPEN_PAGE_FILES == 0)
			{
				::close(l_fd);
			}
		}

		void read_page_file(uint128_t p_page_index,
							uint64_t p_page_offset,
							std::span<uint8_t> p_chunk,
							bool p_touch_mtime)
		{
			auto l_page_index_map_it = this->page_index_map.find(p_page_index);

			if (l_page_index_map_it == this->page_index_map.end())
			{
				std::fill(p_chunk.begin(), p_chunk.end(), 0);

				return;
			}

			int l_fd = this->get_or_open_page_fd(p_page_index, l_page_index_map_it->second, false);

			if (l_fd < 0)
			{
				std::fill(p_chunk.begin(), p_chunk.end(), 0);

				return;
			}

			size_t l_read_total = 0;

			while (l_read_total < p_chunk.size())
			{
				ssize_t l_n = ::pread(l_fd,
										p_chunk.data() + l_read_total,
										p_chunk.size() - l_read_total,
										static_cast<off_t>(p_page_offset + l_read_total));

				if (l_n <= 0)
				{
					std::fill(p_chunk.begin() + l_read_total, p_chunk.end(), 0);

					break;
				}

				l_read_total += static_cast<size_t>(l_n);
			}

			if (p_touch_mtime)
			{
				struct timespec l_times[2] = {{0, UTIME_OMIT}, {0, UTIME_NOW}};

				::futimens(l_fd, l_times);
			}

			if constexpr (glia128::MAXIMUM_OPEN_PAGE_FILES == 0)
			{
				::close(l_fd);
			}
		}

		std::vector<glia128::scanned_page> scan_existing_pages()
		{
			std::vector<glia128::scanned_page> r_pages;

			std::error_code l_error_code;

			std::filesystem::recursive_directory_iterator l_iterator(this->filesystem_mount_point,
																		std::filesystem::directory_options::skip_permission_denied,
																		l_error_code);

			if (l_error_code)
			{
//				std::cerr << "Warning: failed to iterate '" << this->filesystem_mount_point << "': " << l_error_code.message() << "\n";

				return r_pages;
			}

			for (const std::filesystem::directory_entry& l_entry : l_iterator)
			{
				// directory_entry caches file type from readdir() on Linux/BSD, avoiding extra stat() calls!

				if (!l_entry.is_regular_file(l_error_code))
				{
					continue;
				}

				std::string l_filename = l_entry.path().filename().string();

				uint128_t l_page_index = 0;

				if (!glia128::parse_hex_uint128(l_filename, l_page_index))
				{
					continue; // Skip any stray non-page files
				}

				std::filesystem::file_time_type l_mtime = l_entry.last_write_time(l_error_code);

				if (l_error_code)
				{
					continue;
				}

				r_pages.push_back(glia128::scanned_page{l_page_index, l_mtime});
			}

			// Sort oldest -> newest

			std::sort(r_pages.begin(), r_pages.end(), [](const glia128::scanned_page& p_a, const glia128::scanned_page& p_b)
			{
				return p_a.last_modified < p_b.last_modified;
			});

			return r_pages;
		}
	};

// TCP Session

	class tcp_session : public std::enable_shared_from_this<tcp_session>
	{
		public:

		explicit tcp_session(tcp::socket p_socket, glia128::ip_engine* p_ip, glia128::engine* p_engine, asio::ip::address p_client_ip_address)
			: socket(std::move(p_socket)), ip(p_ip), engine(p_engine), client_ip_address(p_client_ip_address), timer(this->socket.get_executor())
		{
		}

		void start()
		{
			this->last_activity = glia128::get_current_time();

			this->start_watchdog();

			this->read_header();
		}

		private:

		tcp::socket socket;
		glia128::ip_engine* ip;
		glia128::engine* engine;
		asio::ip::address client_ip_address;
		asio::steady_timer timer;

		std::chrono::steady_clock::time_point last_activity{};

		std::array<uint8_t, glia128::HEADER_SIZE> request_header{};
		std::array<uint8_t, glia128::MAXIMUM_PAYLOAD> payload{};
		std::array<uint8_t, glia128::MAXIMUM_RESPONSE_SIZE> response_header{};

		void start_watchdog()
		{
			std::shared_ptr<tcp_session> l_self = shared_from_this();

			this->timer.expires_after(std::chrono::seconds(1));

			this->timer.async_wait([this, l_self](asio::error_code p_error_code)
			{
				if (p_error_code)
				{
					return;
				}

				if ((glia128::get_current_time() - this->last_activity) >= std::chrono::seconds(glia128::NETWORK_TIMEOUT_SECONDS))
				{
					this->close_session();

					return;
				}

				this->start_watchdog();
			});
		}

		void close_session()
		{
			asio::error_code l_error_code;

			this->timer.cancel();
			this->socket.close(l_error_code);
		}

		void read_header()
		{
			std::shared_ptr<tcp_session> l_self = shared_from_this();

			asio::async_read(this->socket, asio::buffer(this->request_header, this->request_header.size()), [this, l_self](asio::error_code p_error_code, size_t)
			{
				if (p_error_code)
				{
					this->close_session();

					return;
				}

				this->last_activity = glia128::get_current_time();

				uint8_t l_command		= this->request_header[0];
				uint128_t l_offset		= glia128::parse_uint128(&this->request_header[1]);
				uint32_t l_length		= glia128::parse_uint32(&this->request_header[17]);
				uint32_t l_parameter	= glia128::parse_uint32(&this->request_header[21]);

				if (l_command != glia128::OPERATION_SERVER_INFO)
				{
					if (l_command != glia128::OPERATION_HASH_BLAKE3_128 &&
						l_command != glia128::OPERATION_HASH_BLAKE3_256)
					{
						if (l_length == 0 || l_length > glia128::MAXIMUM_PAYLOAD)
						{
							this->ip->set_ip_global_banned(this->client_ip_address, true);

							this->close_session();

							return;
						}
					}
				}

				if (l_command == glia128::OPERATION_READ ||
					l_command == glia128::OPERATION_WRITE)
				{
					if (l_offset > glia128::MAXIMUM_UINT128 - (l_length - 1))
					{
						this->ip->set_ip_global_banned(this->client_ip_address, true);

						this->close_session();

						return;
					}
				}

				switch (l_command)
				{
					case glia128::OPERATION_SERVER_INFO:
					{
						std::fill(this->response_header.begin(), this->response_header.end(), 0);

						glia128::pack_uint32(&this->response_header[0], static_cast<uint32_t>(glia128::MAXIMUM_PAYLOAD));
						glia128::pack_uint64(&this->response_header[4], static_cast<uint64_t>(glia128::MAXIMUM_COMPUTE_BYTES));
						glia128::pack_uint64(&this->response_header[12], static_cast<uint64_t>(glia128::PAGE_SIZE));
						glia128::pack_uint32(&this->response_header[20], static_cast<uint32_t>(glia128::MAXIMUM_MILLISECONDS));

						asio::async_write(this->socket, asio::buffer(this->response_header.data(), glia128::MAXIMUM_RESPONSE_SIZE), [this, l_self](asio::error_code p_error_code, size_t)
						{
							if (p_error_code)
							{
								this->close_session();

								return;
							}

							this->last_activity = glia128::get_current_time();

							this->read_header();
						});

						break;
					}

					case glia128::OPERATION_READ:
					{
						std::span<uint8_t> l_payload(this->payload.data(), l_length);

						this->engine->process_read(l_offset, l_payload);

						asio::async_write(this->socket, asio::buffer(l_payload.data(), l_length), [this, l_self](asio::error_code p_error_code, size_t)
						{
							if (p_error_code)
							{
								this->close_session();

								return;
							}

							this->last_activity = glia128::get_current_time();

							this->read_header();
						});

						break;
					}

					case glia128::OPERATION_WRITE:
					{
						asio::async_read(this->socket, asio::buffer(this->payload.data(), l_length), [this, l_self, l_offset, l_length](asio::error_code p_error_code, size_t)
						{
							if (p_error_code)
							{
								this->close_session();

								return;
							}

							this->last_activity = glia128::get_current_time();

							std::span<const uint8_t> l_payload(this->payload.data(), l_length);

							glia128::write_result l_write_result = this->engine->process_write(this->client_ip_address, l_offset, l_payload);

							if (l_write_result.force_disconnect)
							{
								this->close_session();

								return;
							}

							std::fill(this->response_header.begin(), this->response_header.end(), 0);

							glia128::pack_uint32(&this->response_header[0], l_write_result.bytes_written);
							glia128::pack_uint32(&this->response_header[4], l_write_result.wait_ms);

							asio::async_write(this->socket, asio::buffer(this->response_header.data(), glia128::RESPONSE_SIZE), [this, l_self](asio::error_code p_error_code, size_t)
							{
								if (p_error_code)
								{
									this->close_session();

									return;
								}

								this->last_activity = glia128::get_current_time();

								this->read_header();
							});
						});

						break;
					}
//
// l_length is the size of the payload and is one vector
// l_total_compute_bytes is the size of the disk bytes necessary for comparison
// l_response_bytes is the size of the payload going back to the client.
//
					case glia128::OPERATION_DOT_BATCH_F32:
					{
						uint64_t l_total_compute_bytes	= static_cast<uint64_t>(l_parameter) * l_length;
						uint64_t l_response_bytes		= static_cast<uint64_t>(l_parameter) * sizeof(float);

						if (l_parameter == 0 ||
							glia128::MAXIMUM_COMPUTE_BYTES == 0 ||
							l_total_compute_bytes > glia128::MAXIMUM_COMPUTE_BYTES ||
							l_response_bytes > glia128::MAXIMUM_PAYLOAD ||
							(l_offset > glia128::MAXIMUM_UINT128 - (l_total_compute_bytes - 1)) ||
							l_length % sizeof(float) != 0)
						{
							this->ip->set_ip_global_banned(this->client_ip_address, true);

							this->close_session();

							return;
						}

						asio::async_read(this->socket, asio::buffer(this->payload.data(), l_length), [this, l_self, l_offset, l_length, l_total_compute_bytes](asio::error_code p_error_code, size_t)
						{
							if (p_error_code)
							{
								this->close_session();

								return;
							}

							this->last_activity = glia128::get_current_time();

							glia128::compute_result l_compute_result = this->engine->process_dot_batch<float, false>(this->client_ip_address, l_offset, this->payload, l_length, l_total_compute_bytes);

							if (l_compute_result.force_disconnect)
							{
								this->close_session();

								return;
							}

							std::fill(this->response_header.begin(), this->response_header.end(), 0);

							glia128::pack_uint32(&this->response_header[0], l_compute_result.bytes_written);
							glia128::pack_uint32(&this->response_header[4], l_compute_result.wait_ms);

							std::array<asio::const_buffer, 2> l_buffers =
							{
								asio::buffer(this->response_header.data(), glia128::RESPONSE_SIZE),
								asio::buffer(this->payload.data(), l_compute_result.bytes_written)
							};

							asio::async_write(this->socket, l_buffers, [this, l_self](asio::error_code p_error_code, size_t)
							{
								if (p_error_code)
								{
									this->close_session();

									return;
								}

								this->last_activity = glia128::get_current_time();

								this->read_header();
							});
						});

						break;
					}

					case glia128::OPERATION_DOT_BATCH_F16:
					{
						uint64_t l_total_compute_bytes	= static_cast<uint64_t>(l_parameter) * l_length;
						uint64_t l_response_bytes		= static_cast<uint64_t>(l_parameter) * sizeof(float);

						if (l_parameter == 0 ||
							glia128::MAXIMUM_COMPUTE_BYTES == 0 ||
							l_total_compute_bytes > glia128::MAXIMUM_COMPUTE_BYTES ||
							l_response_bytes > glia128::MAXIMUM_PAYLOAD ||
							(l_offset > glia128::MAXIMUM_UINT128 - (l_total_compute_bytes - 1)) ||
							l_length % sizeof(glia128::float16_t) != 0)
						{
							this->ip->set_ip_global_banned(this->client_ip_address, true);

							this->close_session();

							return;
						}

						asio::async_read(this->socket, asio::buffer(this->payload.data(), l_length), [this, l_self, l_offset, l_length, l_total_compute_bytes](asio::error_code p_error_code, size_t)
						{
							if (p_error_code)
							{
								this->close_session();

								return;
							}

							this->last_activity = glia128::get_current_time();

							glia128::compute_result l_compute_result = this->engine->process_dot_batch<float16_t, false>(this->client_ip_address, l_offset, this->payload, l_length, l_total_compute_bytes);

							if (l_compute_result.force_disconnect)
							{
								this->close_session();

								return;
							}

							std::fill(this->response_header.begin(), this->response_header.end(), 0);

							glia128::pack_uint32(&this->response_header[0], l_compute_result.bytes_written);
							glia128::pack_uint32(&this->response_header[4], l_compute_result.wait_ms);

							std::array<asio::const_buffer, 2> l_buffers =
							{
								asio::buffer(this->response_header.data(), glia128::RESPONSE_SIZE),
								asio::buffer(this->payload.data(), l_compute_result.bytes_written)
							};

							asio::async_write(this->socket, l_buffers, [this, l_self](asio::error_code p_error_code, size_t)
							{
								if (p_error_code)
								{
									this->close_session();

									return;
								}

								this->last_activity = glia128::get_current_time();

								this->read_header();
							});
						});

						break;
					}

					case glia128::OPERATION_DOT_BATCH_I8:
					{
						uint64_t l_total_compute_bytes	= static_cast<uint64_t>(l_parameter) * l_length;
						uint64_t l_outgoing_bytes		= static_cast<uint64_t>(l_parameter) * sizeof(float);

						if (l_parameter == 0 ||
							glia128::MAXIMUM_COMPUTE_BYTES == 0 ||
							l_total_compute_bytes > glia128::MAXIMUM_COMPUTE_BYTES ||
							l_outgoing_bytes > glia128::MAXIMUM_PAYLOAD ||
							(l_offset > glia128::MAXIMUM_UINT128 - (l_total_compute_bytes - 1)))
						{
							this->ip->set_ip_global_banned(this->client_ip_address, true);

							this->close_session();

							return;
						}

						asio::async_read(this->socket, asio::buffer(this->payload.data(), l_length), [this, l_self, l_offset, l_length, l_total_compute_bytes](asio::error_code p_error_code, size_t)
						{
							if (p_error_code)
							{
								this->close_session();

								return;
							}

							this->last_activity = glia128::get_current_time();

							glia128::compute_result l_compute_result = this->engine->process_dot_batch<int8_t, false>(this->client_ip_address, l_offset, this->payload, l_length, l_total_compute_bytes);

							if (l_compute_result.force_disconnect)
							{
								this->close_session();

								return;
							}

							std::fill(this->response_header.begin(), this->response_header.end(), 0);

							glia128::pack_uint32(&this->response_header[0], l_compute_result.bytes_written);
							glia128::pack_uint32(&this->response_header[4], l_compute_result.wait_ms);

							std::array<asio::const_buffer, 2> l_buffers =
							{
								asio::buffer(this->response_header.data(), glia128::RESPONSE_SIZE),
								asio::buffer(this->payload.data(), l_compute_result.bytes_written)
							};

							asio::async_write(this->socket, l_buffers, [this, l_self](asio::error_code p_error_code, size_t)
							{
								if (p_error_code)
								{
									this->close_session();

									return;
								}

								this->last_activity = glia128::get_current_time();

								this->read_header();
							});
						});

						break;
					}

					case glia128::OPERATION_TOP_K_F32:
					{
						uint16_t l_k = static_cast<uint16_t>((l_parameter >> 16) & 0xFFFF);
						uint16_t l_n = static_cast<uint16_t>(l_parameter & 0xFFFF);

						uint64_t l_total_compute_bytes	= static_cast<uint64_t>(l_n) * l_length;
						uint64_t l_outgoing_bytes		= static_cast<uint64_t>(l_k) * glia128::TOP_K_ENTRY_WIRE_SIZE;

						if (l_k == 0 ||
							l_n == 0 ||
							(l_length % sizeof(float)) != 0 ||
							glia128::MAXIMUM_COMPUTE_BYTES == 0 ||
							l_total_compute_bytes > glia128::MAXIMUM_COMPUTE_BYTES ||
							l_outgoing_bytes > glia128::MAXIMUM_PAYLOAD ||
							(l_offset > glia128::MAXIMUM_UINT128 - (l_total_compute_bytes - 1)))
						{
							this->ip->set_ip_global_banned(this->client_ip_address, true);

							this->close_session();

							return;
						}

						asio::async_read(this->socket, asio::buffer(this->payload.data(), l_length), [this, l_self, l_offset, l_length, l_k, l_n](asio::error_code p_error_code, size_t)
						{
							if (p_error_code)
							{
								this->close_session();

								return;
							}

							this->last_activity = glia128::get_current_time();

							glia128::compute_result l_compute_result = this->engine->process_top_k<float>(this->client_ip_address, l_offset, this->payload, l_length, l_k, l_n);

							if (l_compute_result.force_disconnect)
							{
								this->close_session();

								return;
							}

							std::fill(this->response_header.begin(), this->response_header.end(), 0);

							glia128::pack_uint32(&this->response_header[0], l_compute_result.bytes_written);
							glia128::pack_uint32(&this->response_header[4], l_compute_result.wait_ms);

							std::array<asio::const_buffer, 2> l_buffers =
							{
								asio::buffer(this->response_header.data(), glia128::RESPONSE_SIZE),
								asio::buffer(this->payload.data(), l_compute_result.bytes_written)
							};

							asio::async_write(this->socket, l_buffers, [this, l_self](asio::error_code p_error_code, size_t)
							{
								if (p_error_code)
								{
									this->close_session();

									return;
								}

								this->last_activity = glia128::get_current_time();

								this->read_header();
							});
						});

						break;
					}

					case glia128::OPERATION_TOP_K_F16:
					{
						uint16_t l_k = static_cast<uint16_t>((l_parameter >> 16) & 0xFFFF);
						uint16_t l_n = static_cast<uint16_t>(l_parameter & 0xFFFF);

						uint64_t l_total_compute_bytes	= static_cast<uint64_t>(l_n) * l_length;
						uint64_t l_outgoing_bytes		= static_cast<uint64_t>(l_k) * glia128::TOP_K_ENTRY_WIRE_SIZE;

						if (l_k == 0 ||
							l_n == 0 ||
							(l_length % sizeof(glia128::float16_t)) != 0 ||
							glia128::MAXIMUM_COMPUTE_BYTES == 0 ||
							l_total_compute_bytes > glia128::MAXIMUM_COMPUTE_BYTES ||
							l_outgoing_bytes > glia128::MAXIMUM_PAYLOAD ||
							(l_offset > glia128::MAXIMUM_UINT128 - (l_total_compute_bytes - 1)))
						{
							this->ip->set_ip_global_banned(this->client_ip_address, true);

							this->close_session();

							return;
						}

						asio::async_read(this->socket, asio::buffer(this->payload.data(), l_length), [this, l_self, l_offset, l_length, l_k, l_n](asio::error_code p_error_code, size_t)
						{
							if (p_error_code)
							{
								this->close_session();

								return;
							}

							this->last_activity = glia128::get_current_time();

							glia128::compute_result l_compute_result = this->engine->process_top_k<glia128::float16_t>(this->client_ip_address, l_offset, this->payload, l_length, l_k, l_n);

							if (l_compute_result.force_disconnect)
							{
								this->close_session();

								return;
							}

							std::fill(this->response_header.begin(), this->response_header.end(), 0);

							glia128::pack_uint32(&this->response_header[0], l_compute_result.bytes_written);
							glia128::pack_uint32(&this->response_header[4], l_compute_result.wait_ms);

							std::array<asio::const_buffer, 2> l_buffers =
							{
								asio::buffer(this->response_header.data(), glia128::RESPONSE_SIZE),
								asio::buffer(this->payload.data(), l_compute_result.bytes_written)
							};

							asio::async_write(this->socket, l_buffers, [this, l_self](asio::error_code p_error_code, size_t)
							{
								if (p_error_code)
								{
									this->close_session();

									return;
								}

								this->last_activity = glia128::get_current_time();

								this->read_header();
							});
						});

						break;
					}

					case glia128::OPERATION_TOP_K_I8:
					{
						uint16_t l_k = static_cast<uint16_t>((l_parameter >> 16) & 0xFFFF);
						uint16_t l_n = static_cast<uint16_t>(l_parameter & 0xFFFF);

						uint64_t l_total_compute_bytes	= static_cast<uint64_t>(l_n) * l_length;
						uint64_t l_outgoing_bytes		= static_cast<uint64_t>(l_k) * glia128::TOP_K_ENTRY_WIRE_SIZE;

						if (l_k == 0 ||
							l_n == 0 ||
							(l_length % sizeof(int8_t)) != 0 ||
							glia128::MAXIMUM_COMPUTE_BYTES == 0 ||
							l_total_compute_bytes > glia128::MAXIMUM_COMPUTE_BYTES ||
							l_outgoing_bytes > glia128::MAXIMUM_PAYLOAD ||
							(l_offset > glia128::MAXIMUM_UINT128 - (l_total_compute_bytes - 1)))
						{
							this->ip->set_ip_global_banned(this->client_ip_address, true);

							this->close_session();

							return;
						}

						asio::async_read(this->socket, asio::buffer(this->payload.data(), l_length), [this, l_self, l_offset, l_length, l_k, l_n](asio::error_code p_error_code, size_t)
						{
							if (p_error_code)
							{
								this->close_session();

								return;
							}

							this->last_activity = glia128::get_current_time();

							glia128::compute_result l_compute_result = this->engine->process_top_k<int8_t>(this->client_ip_address, l_offset, this->payload, l_length, l_k, l_n);

							if (l_compute_result.force_disconnect)
							{
								this->close_session();

								return;
							}

							std::fill(this->response_header.begin(), this->response_header.end(), 0);

							glia128::pack_uint32(&this->response_header[0], l_compute_result.bytes_written);
							glia128::pack_uint32(&this->response_header[4], l_compute_result.wait_ms);

							std::array<asio::const_buffer, 2> l_buffers =
							{
								asio::buffer(this->response_header.data(), glia128::RESPONSE_SIZE),
								asio::buffer(this->payload.data(), l_compute_result.bytes_written)
							};

							asio::async_write(this->socket, l_buffers, [this, l_self](asio::error_code p_error_code, size_t)
							{
								if (p_error_code)
								{
									this->close_session();

									return;
								}

								this->last_activity = glia128::get_current_time();

								this->read_header();
							});
						});

						break;
					}

					case glia128::OPERATION_HASH_BLAKE3_128:
					{
						uint64_t l_total_compute_bytes	= glia128::parse_uint64(&this->request_header[17]);
						uint64_t l_outgoing_bytes		= 16;

						if (glia128::MAXIMUM_COMPUTE_BYTES == 0 ||
							l_total_compute_bytes == 0 ||
							l_total_compute_bytes > glia128::MAXIMUM_COMPUTE_BYTES ||
							l_outgoing_bytes > glia128::MAXIMUM_PAYLOAD ||
							(l_offset > glia128::MAXIMUM_UINT128 - (l_total_compute_bytes - 1)))
						{
							this->ip->set_ip_global_banned(this->client_ip_address, true);

							this->close_session();

							return;
						}

						glia128::compute_result l_compute_result = this->engine->process_hash_blake3<16>(this->client_ip_address, l_offset, this->payload, l_total_compute_bytes);

						if (l_compute_result.force_disconnect)
						{
							this->close_session();

							return;
						}

						std::fill(this->response_header.begin(), this->response_header.end(), 0);

						glia128::pack_uint32(&this->response_header[0], l_compute_result.bytes_written);
						glia128::pack_uint32(&this->response_header[4], l_compute_result.wait_ms);

						std::array<asio::const_buffer, 2> l_buffers =
						{
							asio::buffer(this->response_header.data(), glia128::RESPONSE_SIZE),
							asio::buffer(this->payload.data(), l_compute_result.bytes_written)
						};

						asio::async_write(this->socket, l_buffers, [this, l_self](asio::error_code p_error_code, size_t)
						{
							if (p_error_code)
							{
								this->close_session();

								return;
							}

							this->last_activity = glia128::get_current_time();

							this->read_header();
						});

						break;
					}

					case glia128::OPERATION_HASH_BLAKE3_256:
					{
						uint64_t l_total_compute_bytes	= glia128::parse_uint64(&this->request_header[17]);
						uint64_t l_outgoing_bytes		= 32;

						if (glia128::MAXIMUM_COMPUTE_BYTES == 0 ||
							l_total_compute_bytes == 0 ||
							l_total_compute_bytes > glia128::MAXIMUM_COMPUTE_BYTES ||
							l_outgoing_bytes > glia128::MAXIMUM_PAYLOAD ||
							(l_offset > glia128::MAXIMUM_UINT128 - (l_total_compute_bytes - 1)))
						{
							this->ip->set_ip_global_banned(this->client_ip_address, true);

							this->close_session();

							return;
						}

						glia128::compute_result l_compute_result = this->engine->process_hash_blake3<32>(this->client_ip_address, l_offset, this->payload, l_total_compute_bytes);

						if (l_compute_result.force_disconnect)
						{
							this->close_session();

							return;
						}

						std::fill(this->response_header.begin(), this->response_header.end(), 0);

						glia128::pack_uint32(&this->response_header[0], l_compute_result.bytes_written);
						glia128::pack_uint32(&this->response_header[4], l_compute_result.wait_ms);

						std::array<asio::const_buffer, 2> l_buffers =
						{
							asio::buffer(this->response_header.data(), glia128::RESPONSE_SIZE),
							asio::buffer(this->payload.data(), l_compute_result.bytes_written)
						};

						asio::async_write(this->socket, l_buffers, [this, l_self](asio::error_code p_error_code, size_t)
						{
							if (p_error_code)
							{
								this->close_session();

								return;
							}

							this->last_activity = glia128::get_current_time();

							this->read_header();
						});

						break;
					}

					default:
					{
						this->ip->set_ip_global_banned(this->client_ip_address, true);

						this->close_session();

						return;
					}
				}
			});
		}
	};

	class tcp_server
	{
		public:

		tcp_server(asio::io_context& p_io, uint16_t p_port, glia128::ip_engine* p_ip, glia128::engine* p_engine)
			: acceptor(p_io), signals(p_io, SIGINT, SIGTERM), ip(p_ip), engine(p_engine)
		{
			::signal(SIGPIPE, SIG_IGN);

			this->signals.async_wait([&](asio::error_code p_error_code, int)
			{
				if (!p_error_code)
				{
					p_io.stop();
				}
			});

			tcp::endpoint l_endpoint(tcp::v6(), p_port);

			this->acceptor.open(l_endpoint.protocol());
			this->acceptor.set_option(asio::ip::v6_only(false)); // ipv4 and ipv6
			this->acceptor.set_option(tcp::acceptor::reuse_address(true));
			this->acceptor.bind(l_endpoint);
			this->acceptor.listen();

			this->process_accept();
		}

		private:

		tcp::acceptor acceptor;
		asio::signal_set signals;
		glia128::ip_engine* ip;
		glia128::engine* engine;

		void process_accept()
		{
			this->acceptor.async_accept([this](asio::error_code p_error_code, tcp::socket p_socket)
			{
				if (!p_error_code)
				{
					asio::error_code l_endpoint_error_code;

					tcp::endpoint l_remote_endpoint = p_socket.remote_endpoint(l_endpoint_error_code);

					if (!l_endpoint_error_code)
					{
						asio::ip::address l_client_ip_address = l_remote_endpoint.address();

						bool l_start_session = true;

						if (this->ip->get_ip_global_banned(l_client_ip_address))
						{
							if (this->ip->get_ip_global_ban_expired(l_client_ip_address))
							{
								this->ip->set_ip_global_banned(l_client_ip_address, false);
							}
							else
							{
								this->ip->set_ip_global_banned(l_client_ip_address, true);

								{
									asio::error_code l_error_code;

									p_socket.close(l_error_code);

									l_start_session = false;
								}
							}
						}

						if (l_start_session)
						{
							asio::error_code l_nodelay_error_code;

							p_socket.set_option(tcp::no_delay(true), l_nodelay_error_code);

							std::make_shared<tcp_session>(std::move(p_socket), this->ip, this->engine, l_client_ip_address)->start();
						}
					}
				}

				this->process_accept();
			});
		}
	};

#include "glia128_client.h"

}

#endif