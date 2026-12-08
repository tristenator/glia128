#!/usr/bin/env bash
set -euo pipefail

CXX_FLAGS=(-std=c++23 -O3 -flto=auto -Wall -Wextra -Wpedantic -march=native -ffast-math)

#
# uncomment the second line for liburing support (requires liburing-dev)
#

ASIO_FLAGS=(-DASIO_STANDALONE -isystem third_party/asio)
#ASIO_FLAGS=(-DASIO_STANDALONE -DASIO_HAS_IO_URING -DASIO_DISABLE_EPOLL -isystem third_party/asio)

#
# this is for using BLAKE3 from the third_party folder *possibly slower*
#

BLAKE3_FLAGS=(-DBLAKE3_NO_SSE2 -DBLAKE3_NO_SSE41 -DBLAKE3_NO_AVX2 -DBLAKE3_NO_AVX512 -DBLAKE3_USE_NEON=0 -isystem third_party/blake3)
BLAKE3_SRCS=(third_party/blake3/blake3.c third_party/blake3/blake3_dispatch.c third_party/blake3/blake3_portable.c)

gcc -O3 -flto=auto "${BLAKE3_FLAGS[@]}" -c "${BLAKE3_SRCS[@]}"

for target in server client testbed benchmark agent swarm prediction; do
	g++ "${CXX_FLAGS[@]}" "${ASIO_FLAGS[@]}" "${BLAKE3_FLAGS[@]}" "${target}.cpp" blake3.o blake3_dispatch.o blake3_portable.o -o "${target}" -pthread
done

rm -f blake3.o blake3_dispatch.o blake3_portable.o

#
# this is for using a system-installed BLAKE3 *possibly faster*
#

#for target in server client testbed benchmark agent swarm prediction; do
#	g++ "${CXX_FLAGS[@]}" "${ASIO_FLAGS[@]}" "${target}.cpp" -o "${target}" -pthread -lblake3
#done
