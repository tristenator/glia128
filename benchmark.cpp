/*

mandatory to set:

glia128::MILLISECONDS_NEW_PAGE = 0;
glia128::MILLISECONDS_COMPUTE = 0;

otherwise all of these threads are from the same IP and will be banned.

and at least:

glia128::MAXIMUM_PAGES = 16384;

also consider:

- using /dev/shm/glia128 as a mountpoint whilst testing.
- changing the number of THREADS in main depending on what you're testing for.

*/

#include "glia128.h"

#include <atomic>
#include <chrono>
#include <numeric>
#include <thread>
#include <vector>

enum class bench_op
{
	write,
	read,
	dot_batch_f32,
	dot_batch_f16,
	dot_batch_i8,
	top_k_f32,
	top_k_f16,
	top_k_i8,
	blake3_128,
	blake3_256
};

struct bench_stats
{
	uint64_t ops = 0;
	uint64_t bytes = 0;
	std::vector<uint64_t> latencies_ns;
};

void run_phase(std::string_view p_name,
			   size_t p_threads,
			   size_t p_ops_per_thread,
			   size_t p_payload_size,
			   bench_op p_op,
			   glia128::uint128_t p_base_offset)
{
	constexpr size_t CANDIDATE_COUNT = 256; // vectors per batch for DOT_BATCH_*

	std::vector<bench_stats> l_results(p_threads);
	std::atomic<size_t> l_ready{0};
	std::atomic<bool> l_start{false};

	auto l_worker = [&](size_t p_tid)
	{
		glia128::client l_client;

		if (!l_client.connect("127.0.0.1", glia128::PORT))
		{
			std::cerr << "Worker " << p_tid << " failed to connect\n";
			return;
		}

		std::vector<uint8_t> l_buf(p_payload_size, static_cast<uint8_t>(0xAB));

		// Compute buffers
		std::vector<float> l_query_f32(p_payload_size / sizeof(float), 0.25f);
		std::vector<glia128::float16_t> l_query_f16(p_payload_size / sizeof(glia128::float16_t), static_cast<glia128::float16_t>(0.25f));
		std::vector<int8_t> l_query_i8(p_payload_size, 3);
		std::vector<float> l_scores(CANDIDATE_COUNT, 0.0f);
		std::array<glia128::client_top_k_entry, 8> l_top_k_results{};

		std::array<uint8_t, 16> l_digest_128{};
		std::array<uint8_t, 32> l_digest_256{};

		auto& l_stat = l_results[p_tid];
		l_stat.latencies_ns.reserve(p_ops_per_thread);

		l_ready.fetch_add(1, std::memory_order_release);
		while (!l_start.load(std::memory_order_acquire))
		{
			std::this_thread::yield();
		}

		for (size_t i = 0; i < p_ops_per_thread; ++i)
		{
			// Spread across 256 hot pages per worker so we hit OS page cache without thrashing LRU
			glia128::uint128_t l_offset = p_base_offset + ((p_tid * 256 + (i % 256)) * l_client.get_page_size());

			uint64_t l_bytes_processed = p_payload_size;

			auto l_t0 = std::chrono::steady_clock::now();

			switch (p_op)
			{
				case bench_op::write:
					l_client.write(l_offset, l_buf);
					break;

				case bench_op::read:
					l_client.read(l_offset, l_buf);
					break;

				case bench_op::dot_batch_f32:
					l_client.dot_batch(l_offset, l_query_f32, l_scores);
					l_bytes_processed = CANDIDATE_COUNT * p_payload_size;
					break;

				case bench_op::dot_batch_f16:
					l_client.dot_batch(l_offset, l_query_f16, l_scores);
					l_bytes_processed = CANDIDATE_COUNT * p_payload_size;
					break;

				case bench_op::dot_batch_i8:
					l_client.dot_batch(l_offset, l_query_i8, l_scores);
					l_bytes_processed = CANDIDATE_COUNT * p_payload_size;
					break;

				case bench_op::top_k_f32:
					l_client.top_k(l_offset, std::span<const float>(l_query_f32), l_top_k_results, CANDIDATE_COUNT);
					l_bytes_processed = CANDIDATE_COUNT * p_payload_size;
					break;

				case bench_op::top_k_f16:
					l_client.top_k(l_offset, std::span<const glia128::float16_t>(l_query_f16), l_top_k_results, CANDIDATE_COUNT);
					l_bytes_processed = CANDIDATE_COUNT * p_payload_size;
					break;

				case bench_op::top_k_i8:
					l_client.top_k(l_offset, std::span<const int8_t>(l_query_i8), l_top_k_results, CANDIDATE_COUNT);
					l_bytes_processed = CANDIDATE_COUNT * p_payload_size;
					break;

				case bench_op::blake3_128:
					l_client.hash_blake3<16>(l_offset, CANDIDATE_COUNT * p_payload_size, l_digest_128);
					l_bytes_processed = CANDIDATE_COUNT * p_payload_size;
					break;

				case bench_op::blake3_256:
					l_client.hash_blake3<32>(l_offset, CANDIDATE_COUNT * p_payload_size, l_digest_256);
					l_bytes_processed = CANDIDATE_COUNT * p_payload_size;
					break;
			}

			auto l_t1 = std::chrono::steady_clock::now();

			l_stat.latencies_ns.push_back(
				static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(l_t1 - l_t0).count()));
			l_stat.ops += 1;
			l_stat.bytes += l_bytes_processed;
		}
	};

	std::vector<std::jthread> l_pool;
	l_pool.reserve(p_threads);

	for (size_t t = 0; t < p_threads; ++t)
	{
		l_pool.emplace_back(l_worker, t);
	}

	while (l_ready.load(std::memory_order_acquire) < p_threads)
	{
		std::this_thread::yield();
	}

	auto l_wall_start = std::chrono::steady_clock::now();
	l_start.store(true, std::memory_order_release);

	l_pool.clear(); // joins all jthreads
	auto l_wall_end = std::chrono::steady_clock::now();

	double l_seconds = std::chrono::duration<double>(l_wall_end - l_wall_start).count();

	uint64_t l_total_ops = 0;
	uint64_t l_total_bytes = 0;
	std::vector<uint64_t> l_all_lat;

	for (auto& s : l_results)
	{
		l_total_ops += s.ops;
		l_total_bytes += s.bytes;
		l_all_lat.insert(l_all_lat.end(), s.latencies_ns.begin(), s.latencies_ns.end());
	}

	std::sort(l_all_lat.begin(), l_all_lat.end());

	auto l_pct = [&](double p) -> double
	{
		if (l_all_lat.empty()) return 0.0;
		size_t idx = static_cast<size_t>(p * (l_all_lat.size() - 1));
		return static_cast<double>(l_all_lat[idx]) / 1000.0; // microseconds
	};

	double l_ops_sec = static_cast<double>(l_total_ops) / l_seconds;
	double l_mb_sec = (static_cast<double>(l_total_bytes) / (1024.0 * 1024.0)) / l_seconds;

	std::cout << std::format("{:<18} | {:>10.0f} ops/s | {:>7.1f} MB/s | p50: {:>6.1f} us | p99: {:>6.1f} us\n",
							 p_name, l_ops_sec, l_mb_sec, l_pct(0.50), l_pct(0.99));
}

int main()
{
	constexpr size_t THREADS = 4;
	constexpr size_t OPS_PER_THREAD = 5000;
	constexpr size_t PAYLOAD_SIZE = 512;

	std::string l_target_engine = "EPOLL";

#ifdef ASIO_HAS_IO_URING
	l_target_engine = "IO_URING";
#endif

	std::cout << "Running glia128 benchmark (" << l_target_engine << ", " << THREADS << " concurrent clients, "
			  << PAYLOAD_SIZE << "B payload / 256x compute)...\n\n";

	// Storage phases

	run_phase("Write (alloc/warm)", THREADS, OPS_PER_THREAD, PAYLOAD_SIZE, bench_op::write, 0);
	run_phase("Write (hot)",        THREADS, OPS_PER_THREAD, PAYLOAD_SIZE, bench_op::write, 0);

	run_phase("Read (hot)",         THREADS, OPS_PER_THREAD, PAYLOAD_SIZE, bench_op::read,  0);
	run_phase("Read (sparse miss)", THREADS, OPS_PER_THREAD, PAYLOAD_SIZE, bench_op::read,  glia128::make_uint128(0x9999, 0));

	// Compute phases (each op scans 256 * 512B = 128 KB of hot pages on server)

	run_phase("DotBatch F32",       THREADS, 1000,           PAYLOAD_SIZE, bench_op::dot_batch_f32, 0);
	run_phase("DotBatch F16",       THREADS, 1000,           PAYLOAD_SIZE, bench_op::dot_batch_f16, 0);
	run_phase("DotBatch I8",        THREADS, 1000,           PAYLOAD_SIZE, bench_op::dot_batch_i8,  0);

	run_phase("TopK F32 (k=8)",    THREADS, 1000, PAYLOAD_SIZE, bench_op::top_k_f32, 0);
	run_phase("TopK F16 (k=8)",    THREADS, 1000, PAYLOAD_SIZE, bench_op::top_k_f16, 0);
	run_phase("TopK I8 (k=8)",     THREADS, 1000, PAYLOAD_SIZE, bench_op::top_k_i8,  0);

	run_phase("Blake3 128",         THREADS, 1000,           PAYLOAD_SIZE, bench_op::blake3_128,    0);
	run_phase("Blake3 256",         THREADS, 1000,           PAYLOAD_SIZE, bench_op::blake3_256,    0);

	return 0;
}
