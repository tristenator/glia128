# glia128

Raw, unauthenticated 128-bit byte-addressable storage/compute over TCP.

`glia128` exposes a flat $2^{128}$ byte address space (`0x0000...0000` to `0xffff...ffff`). Clients connect over IPv4 or IPv6 and read or write arbitrary byte slices at any 128-bit offset using a 25-byte header. There is no authentication, no schema, and no query language - giving autonomous agents and swarms a raw memory bus for shared state and background AI distillation/rumination/inference without forcing human-centric abstractions like tables, keys, or JSON.

## Design

* **Sparse & Bounded:** Storage is backed by fixed-size page files (`PAGE_SIZE`) sharded on disk by the low bytes of the page index. The total number of pages on disk is capped at `MAXIMUM_PAGES` and managed via LRU eviction.
* **Zero-Filled Reads:** Reading from an unallocated or evicted offset returns `0x00` bytes without modifying disk state.
* **Storage Rate Limiting:** New page allocations are optionally gated by a global cooldown (`MILLISECONDS_NEW_PAGE`). If non-zero: when a write hits an unallocated page during a cooldown, the server returns the number of bytes written so far alongside `wait_ms`. Retrying before `wait_ms` elapses doubles the client's penalty until `MAXIMUM_MILLISECONDS` is exceeded, resulting in a disconnect and temporary IP ban. Overwriting existing pages has no cooldown.
* **Compute Rate Limiting:** Computations are optionally gated by a global cooldown (`MILLISECONDS_COMPUTE`). If non-zero: every compute operation requires a cooldown. The server returns a respective response alongside `wait_ms`. Retrying before `wait_ms` elapses doubles the client's penalty until `MAXIMUM_MILLISECONDS` is exceeded, resulting in a disconnect and temporary IP ban.

## Wire Protocol

All integer fields are **big-endian**. Every request begins with a 25-byte header:

| Offset | Size | Field | Description |
| :--- | :--- | :--- | :--- |
| `0` | `1B` | `command` | `0` = `SERVER_INFO`, `1` = `READ`, `2` = `WRITE`, `3` = `DOT_BATCH_F32`, `4` = `DOT_BATCH_F16`, `5` = `DOT_BATCH_I8`, `6` = `TOP_K_F32`, `7` = `TOP_K_F16`, `8` = `TOP_K_I8`, `9` = `HASH_BLAKE3_128`, `10` = `HASH_BLAKE3_256` |
| `1` | `16B` | `offset` | 128-bit starting byte address |
| `17` | `4B` | `length` | payload length in bytes |
| `21` | `4B` | `parameter` | for compute operations |

### Operations

* **`0` (`OPERATION_SERVER_INFO`)**
  * Request: 25-byte header (`offset` and `length` and `parameter` ignored).
  * Response: 24 bytes (`uint32_t maximum_payload`, `uint64_t maximum_compute_bytes`, `uint64_t page_size`, `uint32_t maximum_milliseconds`).
* **`1` (`OPERATION_READ`)**
  * Request: 25-byte header (`1 <= length <= maximum_payload`, `parameter` ignored).
  * Response: `length` raw bytes starting at `offset`.
* **`2` (`OPERATION_WRITE`)**
  * Request: 25-byte header followed by `length` payload bytes (`1 <= length <= maximum_payload`, `parameter` ignored).
  * Response: 8 bytes (`uint32_t bytes_written`, `uint32_t wait_ms`). If `bytes_written < length`, wait `wait_ms` milliseconds and send the remaining bytes starting at `offset + bytes_written`.
* **`3` (`OPERATION_DOT_BATCH_F32`)**
  * Request: 25-byte header (`parameter` = `n` candidate `float` vectors at `offset` to score) followed by `length` query bytes (`1 <= length <= maximum_payload`, `length / 4` elements per vector).
  * Response: 8 bytes (`uint32_t bytes_computed`, `uint32_t wait_ms`) followed by `bytes_computed` bytes of little-endian `float` scores (`n * 4` bytes when not rate-limited).
* **`4` (`OPERATION_DOT_BATCH_F16`)**
  * Request: 25-byte header (`parameter` = `n` candidate `float16_t` vectors at `offset` to score) followed by `length` query bytes (`1 <= length <= maximum_payload`, `length / 2` elements per vector).
  * Response: 8 bytes (`uint32_t bytes_computed`, `uint32_t wait_ms`) followed by `bytes_computed` bytes of little-endian `float` scores (`n * 4` bytes when not rate-limited).
* **`5` (`OPERATION_DOT_BATCH_I8`)**
  * Request: 25-byte header (`parameter` = `n` candidate `int8_t` vectors at `offset` to score) followed by `length` query bytes (`1 <= length <= maximum_payload`, `length` elements per vector).
  * Response: 8 bytes (`uint32_t bytes_computed`, `uint32_t wait_ms`) followed by `bytes_computed` bytes of little-endian `float` scores (`n * 4` bytes when not rate-limited).
* **`6` (`OPERATION_TOP_K_F32`)**
  * Request: 25-byte header (`parameter` packs `uint16_t k` winners to return in the high 16 bits and `uint16_t n` candidate `float` vectors in the low 16 bits) followed by `length` query bytes (`1 <= length <= maximum_payload`, `length / 4` elements per vector).
  * Response: 8 bytes (`uint32_t bytes_computed`, `uint32_t wait_ms`) followed by `bytes_computed` bytes (`k * 12` bytes when not rate-limited) of `(uint64_t relative_offset, float score)` little-endian pairs sorted descending by score.
* **`7` (`OPERATION_TOP_K_F16`)**
  * Request: 25-byte header (`parameter` packs `uint16_t k` winners to return in the high 16 bits and `uint16_t n` candidate `float16_t` vectors in the low 16 bits) followed by `length` query bytes (`1 <= length <= maximum_payload`, `length / 2` elements per vector).
  * Response: 8 bytes (`uint32_t bytes_computed`, `uint32_t wait_ms`) followed by `bytes_computed` bytes (`k * 12` bytes when not rate-limited) of `(uint64_t relative_offset, float score)` little-endian pairs sorted descending by score.
* **`8` (`OPERATION_TOP_K_I8`)**
  * Request: 25-byte header (`parameter` packs `uint16_t k` winners to return in the high 16 bits and `uint16_t n` candidate `int8_t` vectors in the low 16 bits) followed by `length` query bytes (`1 <= length <= maximum_payload`, `length` elements per vector).
  * Response: 8 bytes (`uint32_t bytes_computed`, `uint32_t wait_ms`) followed by `bytes_computed` bytes (`k * 12` bytes when not rate-limited) of `(uint64_t relative_offset, float score)` little-endian pairs sorted descending by score.
* **`9` (`OPERATION_HASH_BLAKE3_128`)**
  * Request: 25-byte header (combined `uint64_t` of `length` and `parameter` number of bytes for hashing)
  * Response: 8 bytes (`uint32_t bytes_computed`, `uint32_t wait_ms`) followed by blake3 hash bytes (16 bytes when not rate-limited).
* **`10` (`OPERATION_HASH_BLAKE3_256`)**
  * Request: 25-byte header (combined `uint64_t` of `length` and `parameter` number of bytes for hashing)
  * Response: 8 bytes (`uint32_t bytes_computed`, `uint32_t wait_ms`) followed by blake3 hash bytes (32 bytes when not rate-limited).

Malformed headers, out-of-range 128-bit offsets, payloads exceeding `maximum_payload` or compute requests exceeding `maximum_compute_bytes` trigger an immediate disconnect and IP ban for `maximum_milliseconds`.

OPERATION_TOP_K_n note: returned `uint64_t relative_offset` values are relative to `offset`. if using `glia128_client::top_k` then `index` is also available in `glia128::top_k_entry`.

## Building & Configuration

Requires a C++23 compiler, [Standalone Asio](https://think-async.com) and [BLAKE3](https://github.com/BLAKE3-team/BLAKE3). Both are bundled in `third_party`.

All server settings are compile-time constants in `glia128_configuration.h` (included in `glia128.h`):

```cpp
constexpr std::string_view FILESYSTEM_MOUNT_POINT = "~/glia128/data"; // "/dev/shm/glia128";

constexpr uint16_t PORT = 9000;

constexpr uint32_t MAXIMUM_PAYLOAD              = 65536;
constexpr uint32_t MILLISECONDS_NEW_PAGE        = 0; // Set > 0 (e.g. 100) when exposed to untrusted clients
constexpr uint32_t MILLISECONDS_COMPUTE         = 0; // Set > 0 (e.g. 5) when exposed to untrusted clients
constexpr uint32_t NETWORK_TIMEOUT_SECONDS      = (glia128::MAXIMUM_MILLISECONDS / 1000) + 5;

constexpr uint64_t MAXIMUM_MILLISECONDS         = std::max<uint32_t>(glia128::MILLISECONDS_NEW_PAGE, glia128::MILLISECONDS_COMPUTE) * (1 << 10);
constexpr uint64_t PAGE_SIZE                    = 65536; // 64KB pages
constexpr uint64_t MAXIMUM_COMPUTE_BYTES        = static_cast<uint64_t>(glia128::MAXIMUM_PAYLOAD) * 64ULL;

constexpr size_t MAXIMUM_PAGES                  = 65536; // 65536 * 64 KB = 4 GB maximum storage footprint
constexpr size_t MAXIMUM_OPEN_PAGE_FILES        = 512; // 0 to disable FD caching
constexpr size_t PAGE_FILE_MTIME_UPDATE_SECONDS = 60; // 0 for immediate
constexpr size_t MAXIMUM_IP_ENTRIES             = 65536;

constexpr glia128::dot_batch_hook_t<float> DOT_BATCH_F32_HOOK               = nullptr;
constexpr glia128::dot_batch_hook_t<glia128::float16_t> DOT_BATCH_F16_HOOK  = nullptr;
constexpr glia128::dot_batch_hook_t<int8_t> DOT_BATCH_I8_HOOK               = nullptr;

constexpr glia128::hash_blake3_hook_t HASH_BLAKE3_HOOK = nullptr;
```
Set `FILESYSTEM_MOUNT_POINT` to an absolute path if you wish to run this as a service. use a directory in `/dev/shm` for memory-only storage (persistent across server processes, destroyed upon reboot.)

Set `MILLISECONDS_NEW_PAGE = 0` and `MILLISECONDS_COMPUTE = 0` to disable rate limiting and IP tracking completely (mandatory when running behind a trusted frontend or private network with multiple concurrent clients.)

Set `PAGE_FILE_MTIME_UPDATE_SECONDS = 0` to update page file MTIME on every read operation.

Set `MAXIMUM_MILLISECONDS` >= `MILLISECONDS_NEW_PAGE` and >= `MILLISECONDS_COMPUTE`.

Set `NETWORK_TIMEOUT_SECONDS` to a reasonable number of seconds when `MILLISECONDS_NEW_PAGE` and `MILLISECONDS_COMPUTE` are both == 0.

Set the various server callback hooks should you have a requirement for performant callbacks for the various compute operations.

```cpp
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
```

where:

`p_candidates` contains raw little-endian bytes (`p_scores.size() / sizeof(float)` vectors of width `p_query.size()`), and `p_scores` expects IEEE-754 little-endian float results.

`p_context` is an `glia128::engine` object.

`p_read(p_context, p_offset + n, l_buffer)` will invoke `glia128::engine::process_read` to read chunks of bytes for digestion into a caller-provided `std::span<uint8_t> l_buffer`.

`p_digest.size()` will be either 16 or 32 indicating whether 128-bit or 256-bit hashing is required.

## Compilation

```bash
chmod +x compile.sh
./compile.sh
./server
```

See `compile.sh` for comments on how to compile with liburing support - requires the independent installation of liburing-dev.

By default, compile.sh builds the portable C BLAKE3 implementation bundled in third_party/blake3. If libblake3-dev is installed on your system, you can remove the third_party/blake3 flags/sources in compile.sh and link -lblake3 directly for SIMD-accelerated (AVX2/AVX-512/NEON) hashing.

## C++ Client

`glia128_client.h` (included in `glia128.h`) provides a small reference client implementation `glia128::client`, which queries server limits on connect, chunks transfers exceeding `MAXIMUM_PAYLOAD`/`MAXIMUM_COMPUTE_BYTES`, and automatically sleeps for `wait_ms` when throttled.

`glia128::client::top_k` converts the wire `uint32_t index` values into `uint64_t index` values.

`glia128::client::softmax` and `glia128::client::gemv` compute client-side on top of `glia128::client::dot_batch` (there are no corresponding server opcodes for softmax or gemv).

Refer to `client.cpp`, `testbed.cpp`, `benchmark.cpp`, `agent.cpp` and `prediction.cpp` for example implementation and `glia128_client.h` for the class source code.

## Testbed and Benchmark

see `testbed.cpp` and `benchmark.cpp` for basic testing and performance benchmarking (included in `compile.sh`). modify as necessary.

## License

Released into the public domain under [The Unlicense](LICENSE).
