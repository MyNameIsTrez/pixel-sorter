#pragma once

#include <cstdint>
#include <random>
#include <vector>

// Total is uint32_t or uint64_t
#ifndef NDEBUG
std::vector<uint64_t> get_neighbor_totals_slow_reference(const std::vector<uint16_t> &pixels, int width, int height, int kernel_radius, bool mirror);
#endif

// What decides whether a pair gets swapped, besides the colors
struct Acceptance
{
	int lightness_weight = 1;
	double temperature = 0;
	std::mt19937 rng;
};

// The threads of these two don't change their result
template <typename Total>
void get_mirrored_neighbor_totals(std::vector<Total> &neighbor_totals, const std::vector<uint16_t> &pixels, int width, int height, int kernel_radius, int threads = 1);

template <typename Total>
void get_neighbor_totals(std::vector<Total> &neighbor_totals, std::vector<Total> &neighbor_totals_copy, const std::vector<uint16_t> &pixels, int width, int height, int kernel_radius, int threads = 1);

// A permutation of [0, n), where half_bits is half the bits of the smallest power of four that is at least n
struct Permutation
{
	uint32_t n;
	int half_bits;
	uint32_t keys[4];
};

template <typename Total>
void sort_majority_threaded(std::vector<uint16_t> &pixels, const std::vector<Total> &neighbor_totals, const std::vector<float> &neighbor_counts, int width, int pair_count, uint64_t &swaps, uint64_t &attempted_swaps, const Permutation &perm, const Acceptance &acceptance, int threads);

template <typename Total>
void sort_minority(std::vector<uint16_t> &pixels, std::vector<Total> &neighbor_totals, const std::vector<float> &neighbor_counts, int width, int height, int pair_count, int kernel_radius, uint64_t &swaps, uint64_t &attempted_swaps, std::uniform_int_distribution<std::mt19937::result_type> &get_rand, std::mt19937 &rng, Acceptance &acceptance);

template <typename Total>
void sort_majority(std::vector<uint16_t> &pixels, std::vector<Total> &neighbor_totals, const std::vector<float> &neighbor_counts, int width, int pair_count, uint64_t &swaps, uint64_t &attempted_swaps, std::uniform_int_distribution<std::mt19937::result_type> &get_rand, std::mt19937 &rng, Acceptance &acceptance);
