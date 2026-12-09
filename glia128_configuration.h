#ifndef GLIA128_CONFIGURATION_H
#define GLIA128_CONFIGURATION_H

	constexpr std::string_view FILESYSTEM_MOUNT_POINT = "~/glia128/data"; // "/dev/shm/glia128";

	constexpr uint16_t PORT = 9000;

	constexpr uint32_t MAXIMUM_PAYLOAD				= 65536;
	constexpr uint32_t MILLISECONDS_NEW_PAGE		= 0; // Set > 0 (e.g. 100) when exposed to untrusted clients
	constexpr uint32_t MILLISECONDS_COMPUTE			= 0; // Set > 0 (e.g. 5) when exposed to untrusted clients

	constexpr uint64_t MAXIMUM_MILLISECONDS			= std::max<uint32_t>(glia128::MILLISECONDS_NEW_PAGE, glia128::MILLISECONDS_COMPUTE) * (1 << 10);

	constexpr uint32_t NETWORK_TIMEOUT_SECONDS		= (glia128::MAXIMUM_MILLISECONDS / 1000) + 5;

	constexpr uint64_t PAGE_SIZE					= 65536; // 64KB pages
	constexpr uint64_t MAXIMUM_COMPUTE_BYTES		= static_cast<uint64_t>(glia128::MAXIMUM_PAYLOAD) * 64ULL;

	constexpr size_t MAXIMUM_PAGES					= 65536; // 65536 * 64 KB = 4 GB maximum storage footprint
	constexpr size_t MAXIMUM_OPEN_PAGE_FILES		= 512; // 0 to disable FD caching
	constexpr size_t PAGE_FILE_MTIME_UPDATE_SECONDS	= 60; // 0 for immediate
	constexpr size_t MAXIMUM_IP_ENTRIES				= 65536;

	constexpr glia128::dot_batch_hook_t<float> DOT_BATCH_F32_HOOK				= nullptr;
	constexpr glia128::dot_batch_hook_t<glia128::float16_t> DOT_BATCH_F16_HOOK	= nullptr;
	constexpr glia128::dot_batch_hook_t<int8_t> DOT_BATCH_I8_HOOK				= nullptr;

	constexpr glia128::hash_blake3_hook_t HASH_BLAKE3_HOOK = nullptr;

#endif