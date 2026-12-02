#pragma once

#include <cstdint>
#include <random>
#include <vector>

#ifndef NDEBUG
std::vector<uint64_t> get_neighbor_totals_slow_reference(const std::vector<uint16_t> &pixels, int width, int height, int kernel_radius);
#endif

void get_neighbor_totals(std::vector<uint64_t> &neighbor_totals, std::vector<uint64_t> &neighbor_totals_copy, const std::vector<uint16_t> &pixels, int width, int height, int kernel_radius);

void sort_minority(std::vector<uint16_t> &pixels, std::vector<uint64_t> &neighbor_totals, const std::vector<float> &neighbor_counts, const std::vector<int> &normal_to_opaque_index_lut, int width, int height, int pair_count, int kernel_radius, uint64_t &swaps, uint64_t &attempted_swaps, std::uniform_int_distribution<std::mt19937::result_type> &get_rand, std::mt19937 &rng, bool transparent);

void sort_majority(std::vector<uint16_t> &pixels, std::vector<uint64_t> &neighbor_totals, const std::vector<float> &neighbor_counts, const std::vector<int> &normal_to_opaque_index_lut, int width, int pair_count, uint64_t &swaps, uint64_t &attempted_swaps, std::uniform_int_distribution<std::mt19937::result_type> &get_rand, std::mt19937 &rng, bool transparent);
