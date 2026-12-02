#include "run.h"

#include "cnpy.h"
#include "common.h"

#include <algorithm>
#include <csignal>
#include <iostream>
#include <random>

int run(int argc, char *argv[], SorterFactory make_sorter)
{
	Args args(argc, argv);

	std::cout << "Reading input_npy_path" << std::endl;
	cnpy::NpyArray arr = cnpy::npy_load(args.input_npy_path);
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

	SortProblem problem{args, std::move(pixels), width, height, kernel_radius, opaque_pixel_count, pair_count, transparent};

	// A seed for the random number generator
	std::random_device rd;
	const uint32_t seed = args.has_seed ? args.seed : rd();
	std::cout << "Seed: " << seed << std::endl;

	std::unique_ptr<Sorter> sorter = make_sorter(problem, seed);

	if (signal(SIGINT, sigint_handler_running) == SIG_ERR)
	{
		abort();
	}

	uint64_t loops = 0;
	uint64_t prev_swaps = 0;
	uint64_t prev_attempted_swaps = 0;
	int saved_results = 0;

	double prev_attempted_swaps_per_second = 0;
	double prev_attempted_swaps_per_swap = 0;

	const auto start_time = std::chrono::steady_clock::now();
	auto prev_now = start_time;
	auto last_printed_time = start_time;
	auto last_saved_time = start_time;

	while (running && !sorter->done && (args.max_attempted_swaps == 0 || sorter->attempted_swaps < args.max_attempted_swaps))
	{
		loops++;

		try_print(last_printed_time, args.seconds_between_prints, saved_results, prev_now, loops, sorter->swaps, prev_swaps, sorter->attempted_swaps, prev_attempted_swaps, prev_attempted_swaps_per_second, prev_attempted_swaps_per_swap, start_time);
		try_save(last_saved_time, args, saved_results, [&]() -> const std::vector<uint16_t> & { return sorter->get_pixels(); }, arr.shape, start_time, sorter->attempted_swaps);

		sorter->step();
	}

	const std::filesystem::path output_npy_path = get_output_npy_path(
		args.output_npy_path,
		args.no_overwriting_output,
		args.saved_image_leading_zero_count,
		saved_results);
	save_result(sorter->get_pixels(), arr.shape, output_npy_path);
	record_frame(args, saved_results, std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time).count(), sorter->attempted_swaps, output_npy_path);
	saved_results++;

	print_status(saved_results, prev_now, loops, sorter->swaps, prev_swaps, sorter->attempted_swaps, prev_attempted_swaps, prev_attempted_swaps_per_second, prev_attempted_swaps_per_swap, start_time);

	std::cout << "Gootbye" << std::endl;

	return EXIT_SUCCESS;
}
