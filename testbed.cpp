#include "glia128.h"

int main()
{
	try
	{
		glia128::client l_client;

		if (!l_client.connect("localhost", glia128::PORT))
		{
			std::cerr << "engram client: could not connect\n";

			return 1;
		}

		uint64_t l_page_size = l_client.get_page_size();

		if (l_page_size == 0)
		{
			std::cerr << "engram client: page_size is zero\n";

			return 1;
		}

		{
			std::cout << "test scenario 1\n";

			std::array<uint8_t, 16> l_storage{};

			std::span<uint8_t> l_buffer(l_storage);

			glia128::uint128_t l_offset = glia128::make_uint128(0xDEAD, 0xBEEF);

			size_t l_read = l_client.read(l_offset, l_buffer);

			std::cout << "read: " << l_read << "\n";

			glia128::debug_hex(l_buffer);
		}

		{
			std::cout << "test scenario 2\n";

			glia128::uint128_t l_offset = l_page_size - 3;

			l_client.write(l_offset, "Hello glia128 123x!");

			std::array<uint8_t, 20> l_storage{};

			std::span<uint8_t> l_buffer(l_storage);

			size_t l_read = l_client.read(l_offset, l_buffer);

			std::cout << "read: " << l_read << "\n";

			glia128::debug_hex(l_buffer);
			glia128::debug_string(l_buffer);
		}

		{
			std::cout << "test scenario 3\n";

			l_client.write(l_page_size + 3, "ABCDEFGH");

			std::array<uint8_t, 20> l_storage{};

			std::span<uint8_t> l_buffer(l_storage);

			glia128::uint128_t l_offset = l_page_size - 3;

			size_t l_read = l_client.read(l_offset, l_buffer);

			std::cout << "read: " << l_read << "\n";

			glia128::debug_hex(l_buffer);
			glia128::debug_string(l_buffer);
		}

		{
			std::cout << "test scenario 4\n";

			glia128::uint128_t l_offset = 1067;

			l_client.write(l_offset, "123456789*123456789*123456789*123456789*123456789*123456789*");

			std::array<uint8_t, 20> l_storage{};

			std::span<uint8_t> l_buffer(l_storage);

			size_t l_read = l_client.read(l_offset, l_buffer);

			std::cout << "read: " << l_read << "\n";

			glia128::debug_hex(l_buffer);
			glia128::debug_string(l_buffer);
		}

		{
			std::cout << "test scenario 5\n";

			l_client.write(0, "%");

			std::array<uint8_t, 1> l_storage{};

			std::span<uint8_t> l_buffer(l_storage);

			size_t l_read = l_client.read(0, l_buffer);

			std::cout << "read at 0: " << l_read << "\n";

			glia128::debug_hex(l_buffer);
			glia128::debug_string(l_buffer);

			l_client.write(glia128::MAXIMUM_UINT128, "*");

			l_read = l_client.read(glia128::MAXIMUM_UINT128, l_buffer);

			std::cout << "read at glia128::MAXIMUM_UINT128: " << l_read << "\n";

			glia128::debug_hex(l_buffer);
			glia128::debug_string(l_buffer);
		}

		{
			std::cout << "dot_batch_f32 scenario\n";

			glia128::uint128_t l_offset = l_page_size - 3;

			std::array<float, 12> l_values;
			std::array<float, 3> l_query;
			std::array<float, 4> l_scores;

			l_values[0] = 1; l_values[1] = 0; l_values[2] = 0;
			l_values[3] = 0; l_values[4] = 1; l_values[5] = 0;
			l_values[6] = 1; l_values[7] = 2; l_values[8] = 3;
			l_values[9] = -1; l_values[10] = -2; l_values[11] = -3;

			l_client.write(l_offset, l_values);

			l_query[0] = 2; l_query[1] = 3; l_query[2] = 4;

			l_client.dot_batch(l_offset, l_query, l_scores);

			std::cout << "query: " << l_query[0] << "," << l_query[1] << "," << l_query[2] << "\n";

			for (size_t i = 0; i < l_scores.size(); ++i)
			{
				std::cout << "score: " << l_scores[i] << "\n";
			}
		}

		{
			std::cout << "dot_batch_f16 scenario\n";

			glia128::uint128_t l_offset = l_page_size - 3;

			std::array<glia128::float16_t, 12> l_values;
			std::array<glia128::float16_t, 3> l_query;
			std::array<float, 4> l_scores;

			l_values[0] = 1; l_values[1] = 0; l_values[2] = 0;
			l_values[3] = 0; l_values[4] = 1; l_values[5] = 0;
			l_values[6] = 1; l_values[7] = 2; l_values[8] = 3;
			l_values[9] = -1; l_values[10] = -2; l_values[11] = -3;

			l_client.write(l_offset, l_values);

			l_query[0] = 5; l_query[1] = 6; l_query[2] = 7;

			l_client.dot_batch(l_offset, l_query, l_scores);

			std::cout << "query: " << l_query[0] << "," << l_query[1] << "," << l_query[2] << "\n";

			for (size_t i = 0; i < l_scores.size(); ++i)
			{
				std::cout << "score: " << l_scores[i] << "\n";
			}
		}

		{
			std::cout << "dot_batch_i8 scenario\n";

			glia128::uint128_t l_offset = l_page_size - 3;

			std::array<int8_t, 12> l_values;
			std::array<int8_t, 3> l_query;
			std::array<float, 4> l_scores;

			l_values[0] = 1; l_values[1] = 0; l_values[2] = 0;
			l_values[3] = 0; l_values[4] = 1; l_values[5] = 0;
			l_values[6] = 1; l_values[7] = 2; l_values[8] = 3;
			l_values[9] = -1; l_values[10] = -2; l_values[11] = -3;

			l_client.write(l_offset, l_values);

			l_query[0] = 6; l_query[1] = 7; l_query[2] = 8;

			l_client.dot_batch(l_offset, l_query, l_scores);

			std::cout << "query: " << l_query[0] * 1 << "," << l_query[1] * 1 << "," << l_query[2] * 1 << "\n";

			for (size_t i = 0; i < l_scores.size(); ++i)
			{
				std::cout << "score: " << l_scores[i] << "\n";
			}
		}

		{
			std::cout << "hash_blake3_128 scenario\n";

			glia128::uint128_t l_offset = l_page_size - 3;

			l_client.write(l_offset, "hello");

			std::array<uint8_t, 5> l_storage{};

			std::span<uint8_t> l_buffer(l_storage);

			size_t l_read = l_client.read(l_offset, l_buffer);

			std::cout << "read: " << l_read << "\n";

			glia128::debug_hex(l_buffer);
			glia128::debug_string(l_buffer);

			std::array<uint8_t, 16> l_hash_storage{};

			std::span<uint8_t> l_hash_buffer(l_hash_storage);

			l_client.hash_blake3<16>(l_offset, 5, l_hash_buffer);

			glia128::debug_hex(l_hash_buffer);
		}

		{
			std::cout << "hash_blake3_256 scenario\n";

			glia128::uint128_t l_offset = l_page_size - 3;

			l_client.write(l_offset, "hello");

			std::array<uint8_t, 5> l_storage{};

			std::span<uint8_t> l_buffer(l_storage);

			size_t l_read = l_client.read(l_offset, l_buffer);

			std::cout << "read: " << l_read << "\n";

			glia128::debug_hex(l_buffer);
			glia128::debug_string(l_buffer);

			std::array<uint8_t, 32> l_hash_storage{};

			std::span<uint8_t> l_hash_buffer(l_hash_storage);

			l_client.hash_blake3<32>(l_offset, 5, l_hash_buffer);

			glia128::debug_hex(l_hash_buffer);
		}

		{
			std::cout << "gemv_f32 scenario\n";

			glia128::uint128_t l_offset = l_page_size - 3;

			std::array<float, 12> l_weights =
			{
				 1.0f,  0.0f,  0.0f,
				 0.0f,  1.0f,  0.0f,
				 1.0f,  2.0f,  3.0f,
				-1.0f, -2.0f, -3.0f
			};

			std::array<float, 3> l_input = {2.0f, 3.0f, 4.0f};
			std::array<float, 4> l_bias  = {10.0f, -3.0f, 5.0f, 20.0f};

			l_client.write(l_offset, std::span<const float>(l_weights));

			// 1. Server-backed client::gemv

			std::array<float, 4> l_remote_output{};

			l_client.gemv(l_offset, std::span<const float>(l_input), std::span<const float>(l_bias), l_remote_output);

			// 2. Local helper glia128::gemv

			std::array<float, 4> l_local_output{};

			glia128::gemv(std::span<const float>(l_weights), std::span<const float>(l_input), std::span<const float>(l_bias), l_local_output);

			for (size_t i = 0; i < l_remote_output.size(); ++i)
			{
				std::cout << "remote: " << l_remote_output[i] << " | local: " << l_local_output[i] << "\n";
			}
		}

		{
			std::cout << "softmax scenario\n";

			glia128::uint128_t l_offset = l_page_size - 3;

			std::array<float, 12> l_weights =
			{
				 1.0f,  0.0f,  0.0f,
				 0.0f,  1.0f,  0.0f,
				 1.0f,  2.0f,  3.0f,
				-1.0f, -2.0f, -3.0f
			};

			std::array<float, 3> l_input = {2.0f, 3.0f, 4.0f};

			l_client.write(l_offset, std::span<const float>(l_weights));

			// 1. Server-backed client::gemv

			std::array<float, 4> l_remote_scores;
			std::array<float, 4> l_local_scores;

			l_client.softmax(l_offset, std::span<const float>(l_input), std::span<float>(l_remote_scores));
			l_client.dot_batch(l_offset, std::span<const float>(l_input), std::span<float>(l_local_scores));

			glia128::softmax(std::span<float>(l_local_scores));

			float l_remote_total = 0.0f;
			float l_local_total = 0.0f;

			for (size_t i = 0; i < l_remote_scores.size(); ++i)
			{
				l_remote_total	+= l_remote_scores[i];
				l_local_total	+= l_local_scores[i];

				std::cout << "remote: " << l_remote_scores[i] << " | local: " << l_local_scores[i] << "\n";
			}

			std::cout << "remote total: " << l_remote_total << "\n";
			std::cout << " local total: " << l_local_total << "\n";
		}

		{
			glia128::uint128_t l_offset = l_page_size - 3;

			constexpr size_t l_total_vectors	= 100000;
			constexpr size_t l_traits			= 16;

			std::cout << "top_k_f32 scenario (100,000 vectors)\n";
			std::cout << "top_k_f32 scenario (100,000 vectors, " << l_total_vectors * l_traits * sizeof(float) << " bytes)\n";

			std::vector<float> l_bank(l_total_vectors * l_traits, 0.1f);

			// Plant 3 known winners at scattered indices

			std::fill_n(&l_bank[7    * l_traits], l_traits, 2.5f);  // 3rd best: score = 40.0
			std::fill_n(&l_bank[4321 * l_traits], l_traits, 5.0f);  // 2nd best: score = 80.0
			std::fill_n(&l_bank[99999 * l_traits], l_traits, 10.0f); // 1st best: score = 160.0
//			std::fill_n(&l_bank[7    * l_traits], l_traits, 2.5f);  // 3rd best: score = 40.0
//			std::fill_n(&l_bank[4 * l_traits], l_traits, 5.0f);  // 2nd best: score = 80.0
//			std::fill_n(&l_bank[9 * l_traits], l_traits, 10.0f); // 1st best: score = 160.0

			l_client.write(l_offset, std::span<const float>(l_bank));

			std::array<float, l_traits> l_query{};

			l_query.fill(1.0f);

			std::array<glia128::top_k_entry, 3> l_results{};

			l_client.top_k(l_offset, std::span<const float>(l_query), l_results, l_total_vectors);

			for (const auto& l_entry : l_results)
			{
				std::cout << "offset: " << l_entry.relative_offset << " | score: " << l_entry.score << "\n";
			}
		}

		{
			glia128::uint128_t l_offset = l_page_size - 3;

			constexpr size_t l_total_vectors	= 100000;
			constexpr size_t l_traits			= 16;

			std::cout << "top_k_f16 scenario (100,000 vectors)\n";
			std::cout << "top_k_f16 scenario (100,000 vectors, " << l_total_vectors * l_traits * sizeof(glia128::float16_t) << " bytes)\n";

			std::vector<glia128::float16_t> l_bank(l_total_vectors * l_traits, static_cast<glia128::float16_t>(0.1f));

			std::fill_n(&l_bank[7    * l_traits], l_traits, static_cast<glia128::float16_t>(2.5f));  // score = 40.0
			std::fill_n(&l_bank[4321 * l_traits], l_traits, static_cast<glia128::float16_t>(5.0f));  // score = 80.0
			std::fill_n(&l_bank[99999 * l_traits], l_traits, static_cast<glia128::float16_t>(10.0f)); // score = 160.0

			l_client.write(l_offset, std::span<const glia128::float16_t>(l_bank));

			std::array<glia128::float16_t, l_traits> l_query{};

			l_query.fill(static_cast<glia128::float16_t>(1.0f));

			std::array<glia128::top_k_entry, 3> l_results{};

			l_client.top_k(l_offset, std::span<const glia128::float16_t>(l_query), l_results, l_total_vectors);

			for (const auto& l_entry : l_results)
			{
				std::cout << "offset: " << l_entry.relative_offset << " | score: " << l_entry.score << "\n";
			}
		}

		{
			glia128::uint128_t l_offset = l_page_size - 3;

			constexpr size_t l_total_vectors	= 100000;
			constexpr size_t l_traits			= 16;

			std::cout << "top_k_i8 scenario (100,000 vectors, " << l_total_vectors * l_traits << " bytes)\n";

			std::vector<int8_t> l_bank(l_total_vectors * l_traits, 1);

			std::fill_n(&l_bank[7    * l_traits], l_traits, 25);  // score = 400
			std::fill_n(&l_bank[4321 * l_traits], l_traits, 50);  // score = 800
			std::fill_n(&l_bank[99999 * l_traits], l_traits, 100); // score = 1600

			l_client.write(l_offset, std::span<const int8_t>(l_bank));

			std::array<int8_t, l_traits> l_query{};

			l_query.fill(1);

			std::array<glia128::top_k_entry, 3> l_results{};

			l_client.top_k(l_offset, std::span<const int8_t>(l_query), l_results, l_total_vectors);

			for (const auto& l_entry : l_results)
			{
				std::cout << "offset: " << l_entry.relative_offset << " | score: " << l_entry.score << "\n";
			}
		}

		{
			std::cout << "dot_batch / gemv / softmax float16_t scenario\n";

			glia128::uint128_t l_offset = l_page_size - 3;

			std::array<glia128::float16_t, 12> l_weights =
			{
				static_cast<glia128::float16_t>( 1.0f), static_cast<glia128::float16_t>( 0.0f), static_cast<glia128::float16_t>( 0.0f),
				static_cast<glia128::float16_t>( 0.0f), static_cast<glia128::float16_t>( 1.0f), static_cast<glia128::float16_t>( 0.0f),
				static_cast<glia128::float16_t>( 1.0f), static_cast<glia128::float16_t>( 2.0f), static_cast<glia128::float16_t>( 3.0f),
				static_cast<glia128::float16_t>(-1.0f), static_cast<glia128::float16_t>(-2.0f), static_cast<glia128::float16_t>(-3.0f)
			};

			std::array<glia128::float16_t, 3> l_input =
			{
				static_cast<glia128::float16_t>(2.0f),
				static_cast<glia128::float16_t>(3.0f),
				static_cast<glia128::float16_t>(4.0f)
			};

			std::array<float, 4> l_bias = {10.0f, -3.0f, 5.0f, 20.0f};

			l_client.write(l_offset, std::span<const glia128::float16_t>(l_weights));

			std::array<float, 4> l_scores{};
			l_client.dot_batch(l_offset, std::span<const glia128::float16_t>(l_input), l_scores);

			std::array<float, 4> l_gemv{};
			l_client.gemv(l_offset, std::span<const glia128::float16_t>(l_input), std::span<const float>(l_bias), l_gemv);

			std::array<float, 4> l_probs{};
			l_client.softmax(l_offset, std::span<const glia128::float16_t>(l_input), l_probs);

			std::cout << "scores: " << l_scores[0] << ", " << l_scores[1] << ", " << l_scores[2] << ", " << l_scores[3] << "\n";
			std::cout << "gemv:   " << l_gemv[0]   << ", " << l_gemv[1]   << ", " << l_gemv[2]   << ", " << l_gemv[3]   << "\n";
			std::cout << "prob sum: " << std::accumulate(l_probs.begin(), l_probs.end(), 0.0f) << "\n";
		}

		{
			std::cout << "dot_batch / gemv / softmax int8_t scenario\n";

			glia128::uint128_t l_offset = l_page_size - 3;

			std::array<int8_t, 12> l_weights =
			{
				 1,  0,  0,
				 0,  1,  0,
				 1,  2,  3,
				-1, -2, -3
			};

			std::array<int8_t, 3> l_input = {2, 3, 4};
			std::array<float, 4> l_bias   = {10.0f, -3.0f, 5.0f, 20.0f};

			l_client.write(l_offset, std::span<const int8_t>(l_weights));

			std::array<float, 4> l_scores{};
			l_client.dot_batch(l_offset, std::span<const int8_t>(l_input), l_scores);

			std::array<float, 4> l_gemv{};
			l_client.gemv(l_offset, std::span<const int8_t>(l_input), std::span<const float>(l_bias), l_gemv);

			std::array<float, 4> l_probs{};
			l_client.softmax(l_offset, std::span<const int8_t>(l_input), l_probs);

			std::cout << "scores: " << l_scores[0] << ", " << l_scores[1] << ", " << l_scores[2] << ", " << l_scores[3] << "\n";
			std::cout << "gemv:   " << l_gemv[0]   << ", " << l_gemv[1]   << ", " << l_gemv[2]   << ", " << l_gemv[3]   << "\n";
			std::cout << "prob sum: " << std::accumulate(l_probs.begin(), l_probs.end(), 0.0f) << "\n";
		}
	}
	catch (const std::exception& p_exception)
	{
		std::cerr << "glia128 testbed error: " << p_exception.what() << "\n";

		return 1;
	}

	return 0;
}
