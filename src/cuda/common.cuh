// What the CUDA sorters share
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <iostream>

#define CUDA_CHECK(call)                                                                                 \
	do                                                                                                   \
	{                                                                                                    \
		const cudaError_t cuda_check_error = (call);                                                     \
		if (cuda_check_error != cudaSuccess)                                                             \
		{                                                                                                \
			std::cerr << "CUDA error: " << cudaGetErrorString(cuda_check_error) << " (" << __FILE__ << ":" << __LINE__ << ")" << std::endl; \
			exit(EXIT_FAILURE);                                                                          \
		}                                                                                                \
	} while (0)

// A random permutation of [0, n), made with a Feistel network, which is a bijection however its round function looks,
// and cycle walking, which skips the outputs that are >= n
struct Permutation
{
	uint32_t n;
	int half_bits;
	uint32_t keys[4];
};

__device__ __forceinline__ uint32_t mix(uint32_t x)
{
	x ^= x >> 16;
	x *= 0x7feb352dU;
	x ^= x >> 15;
	x *= 0x846ca68bU;
	x ^= x >> 16;
	return x;
}

// The salt makes every tile get its own permutation, and is 0 for the global one
__device__ __forceinline__ uint32_t permute(Permutation perm, uint32_t i, uint32_t salt = 0)
{
	const uint32_t mask = (1u << perm.half_bits) - 1;

	do
	{
		uint32_t left = i >> perm.half_bits;
		uint32_t right = i & mask;

		for (int round = 0; round < 4; round++)
		{
			const uint32_t new_right = left ^ (mix(right ^ perm.keys[round] ^ mix(salt)) & mask);
			left = right;
			right = new_right;
		}

		i = (left << perm.half_bits) | right;
	} while (i >= perm.n);

	return i;
}
