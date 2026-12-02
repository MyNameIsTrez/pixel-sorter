#include "args.h"
#include "cnpy.h"
#include "common.h"
#include "cpu/cpu_sort.h"

#include <algorithm>
#include <cassert>
#include <csignal>
#include <iostream>
#include <random>

int main(int argc, char *argv[])
{
	Args args(argc, argv);

	std::cout << "Reading input_npy_path" << std::endl;
	cnpy::NpyArray arr = cnpy::npy_load(args.input_npy_path);
	// This won't ever turn into a dangling pointer, since the vector stays a constant size
	std::vector<uint16_t> pixels = arr.as_vec<uint16_t>();

	int height = arr.shape[0];
	int width = arr.shape[1];

	int kernel_radius = args.kernel_radius;
	// Clamp the kernel radius so it isn't uselessly larger than the width and height
	int max_kernel_radius = std::max(width, height) - 1;
	kernel_radius = std::min(kernel_radius, max_kernel_radius);

	int pixels_size = pixels.size();
	int opaque_pixel_count = get_opaque_pixel_count(pixels, pixels_size);
	int pair_count = opaque_pixel_count / 2;
	bool transparent = pixels_size / 4 != opaque_pixel_count;

	std::cout << "Calculating neighbor_totals" << std::endl;
	std::vector<uint64_t> neighbor_totals(pixels.size());
	std::vector<uint64_t> neighbor_totals_copy(neighbor_totals);

	get_neighbor_totals(neighbor_totals, neighbor_totals_copy, pixels, width, height, kernel_radius);
#ifndef NDEBUG
	assert(neighbor_totals == get_neighbor_totals_slow_reference(pixels, width, height, kernel_radius));
#endif

	std::cout << "Calculating neighbor_counts" << std::endl;
	const std::vector<float> neighbor_counts = get_neighbor_counts(kernel_radius, width, height);

	uint64_t swaps = 0;
	uint64_t prev_swaps = 0;

	uint64_t attempted_swaps = 0;
	uint64_t prev_attempted_swaps = 0;

	int saved_results = 0;

	std::cout << "Calculating normal_to_opaque_index_lut" << std::endl;
	std::vector<int> normal_to_opaque_index_lut = get_normal_to_opaque_index_lut(pixels, pixels_size);

	if (signal(SIGINT, sigint_handler_running) == SIG_ERR)
	{
		abort();
	}

	uint64_t loops = 0;

	bool majority = true;

	double prev_attempted_swaps_per_second = 0;
	double prev_attempted_swaps_per_swap = 0;

	// A seed for the random number generator
	std::random_device rd;
	const uint32_t seed = args.has_seed ? args.seed : rd();
	std::cout << "Seed: " << seed << std::endl;
	// mersenne_twister_engine seeded with the seed
	// TODO: Profile whether a faster RNG function should be used
	std::mt19937 rng(seed);
	// Range [0, opaque_pixel_count)
	std::uniform_int_distribution<std::mt19937::result_type> get_rand(0, opaque_pixel_count - 1);

	std::cout << "\nRunning sort_majority()" << std::endl;

	const auto start_time = std::chrono::steady_clock::now();
	auto prev_now = start_time;
	auto last_printed_time = start_time;
	auto last_saved_time = start_time;

	while (running && majority)
	{
		loops++;

		try_print(last_printed_time, args.seconds_between_prints, saved_results, prev_now, loops, swaps, prev_swaps, attempted_swaps, prev_attempted_swaps, prev_attempted_swaps_per_second, prev_attempted_swaps_per_swap, start_time);
		try_save(last_saved_time, args, saved_results, pixels, arr.shape, start_time, attempted_swaps);

		sort_majority(pixels, neighbor_totals, neighbor_counts, normal_to_opaque_index_lut, width, pair_count, swaps, attempted_swaps, get_rand, rng, transparent);

		get_neighbor_totals(neighbor_totals, neighbor_totals_copy, pixels, width, height, kernel_radius);
#ifndef NDEBUG
		assert(neighbor_totals == get_neighbor_totals_slow_reference(pixels, width, height, kernel_radius));
#endif

		// TODO: Profile whether this casting is slow
		if (attempted_swaps / static_cast<double>(swaps) > args.sort_minority_threshold)
		{
			majority = false;
		}
	}

	if (!majority)
	{
		std::cout << "\nRunning sort_minority()" << std::endl;
	}

	while (running)
	{
		loops++;

		try_print(last_printed_time, args.seconds_between_prints, saved_results, prev_now, loops, swaps, prev_swaps, attempted_swaps, prev_attempted_swaps, prev_attempted_swaps_per_second, prev_attempted_swaps_per_swap, start_time);
		try_save(last_saved_time, args, saved_results, pixels, arr.shape, start_time, attempted_swaps);

		sort_minority(pixels, neighbor_totals, neighbor_counts, normal_to_opaque_index_lut, width, height, pair_count, kernel_radius, swaps, attempted_swaps, get_rand, rng, transparent);
	}

	const std::filesystem::path output_npy_path = get_output_npy_path(
		args.output_npy_path,
		args.no_overwriting_output,
		args.saved_image_leading_zero_count,
		saved_results);
	save_result(pixels, arr.shape, output_npy_path);
	record_frame(args, saved_results, std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time).count(), attempted_swaps, output_npy_path);
	saved_results++;

	print_status(saved_results, prev_now, loops, swaps, prev_swaps, attempted_swaps, prev_attempted_swaps, prev_attempted_swaps_per_second, prev_attempted_swaps_per_swap, start_time);

	std::cout << "Gootbye" << std::endl;

	return EXIT_SUCCESS;
}
