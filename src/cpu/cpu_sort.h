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

template <typename Total>
void get_mirrored_neighbor_totals(std::vector<Total> &neighbor_totals, const std::vector<uint16_t> &pixels, int width, int height, int kernel_radius);

template <typename Total>
void get_neighbor_totals(std::vector<Total> &neighbor_totals, std::vector<Total> &neighbor_totals_copy, const std::vector<uint16_t> &pixels, int width, int height, int kernel_radius);

template <typename Total>
void sort_minority(std::vector<uint16_t> &pixels, std::vector<Total> &neighbor_totals, const std::vector<float> &neighbor_counts, int width, int height, int pair_count, int kernel_radius, uint64_t &swaps, uint64_t &attempted_swaps, std::uniform_int_distribution<std::mt19937::result_type> &get_rand, std::mt19937 &rng, Acceptance &acceptance);

template <typename Total>
void sort_majority(std::vector<uint16_t> &pixels, std::vector<Total> &neighbor_totals, const std::vector<float> &neighbor_counts, int width, int pair_count, uint64_t &swaps, uint64_t &attempted_swaps, std::uniform_int_distribution<std::mt19937::result_type> &get_rand, std::mt19937 &rng, Acceptance &acceptance);
