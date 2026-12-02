#include "cpu/cpu_sorter.h"

#include "common.h"
#include "cpu/cpu_sort.h"

#include <cassert>
#include <iostream>
#include <random>

class CpuSorter : public Sorter
{
public:
	CpuSorter(SortProblem &problem, uint32_t seed)
		: sort_minority_threshold(problem.args.sort_minority_threshold),
		  pixels(std::move(problem.pixels)),
		  width(problem.width),
		  height(problem.height),
		  kernel_radius(problem.kernel_radius),
		  pair_count(problem.pair_count),
		  transparent(problem.transparent),
		  // mersenne_twister_engine seeded with the seed
		  // TODO: Profile whether a faster RNG function should be used
		  rng(seed),
		  // Range [0, opaque_pixel_count)
		  get_rand(0, problem.opaque_pixel_count - 1)
	{
		std::cout << "Calculating neighbor_totals" << std::endl;
		neighbor_totals.resize(pixels.size());
		neighbor_totals_copy = neighbor_totals;

		get_neighbor_totals(neighbor_totals, neighbor_totals_copy, pixels, width, height, kernel_radius);
#ifndef NDEBUG
		assert(neighbor_totals == get_neighbor_totals_slow_reference(pixels, width, height, kernel_radius));
#endif

		std::cout << "Calculating neighbor_counts" << std::endl;
		neighbor_counts = get_neighbor_counts(kernel_radius, width, height);

		std::cout << "Calculating normal_to_opaque_index_lut" << std::endl;
		normal_to_opaque_index_lut = get_normal_to_opaque_index_lut(pixels, pixels.size());

		std::cout << "\nRunning sort_majority()" << std::endl;
	}

	void step() override
	{
		if (majority)
		{
			sort_majority(pixels, neighbor_totals, neighbor_counts, normal_to_opaque_index_lut, width, pair_count, swaps, attempted_swaps, get_rand, rng, transparent);

			get_neighbor_totals(neighbor_totals, neighbor_totals_copy, pixels, width, height, kernel_radius);
#ifndef NDEBUG
			assert(neighbor_totals == get_neighbor_totals_slow_reference(pixels, width, height, kernel_radius));
#endif

			// TODO: Profile whether this casting is slow
			if (attempted_swaps / static_cast<double>(swaps) > sort_minority_threshold)
			{
				majority = false;
				std::cout << "\nRunning sort_minority()" << std::endl;
			}
		}
		else
		{
			sort_minority(pixels, neighbor_totals, neighbor_counts, normal_to_opaque_index_lut, width, height, pair_count, kernel_radius, swaps, attempted_swaps, get_rand, rng, transparent);
		}
	}

	const std::vector<uint16_t> &get_pixels() override
	{
		return pixels;
	}

private:
	double sort_minority_threshold;
	std::vector<uint16_t> pixels;
	int width;
	int height;
	int kernel_radius;
	int pair_count;
	bool transparent;
	bool majority = true;

	std::mt19937 rng;
	std::uniform_int_distribution<std::mt19937::result_type> get_rand;

	std::vector<uint64_t> neighbor_totals;
	std::vector<uint64_t> neighbor_totals_copy;
	std::vector<float> neighbor_counts;
	std::vector<int> normal_to_opaque_index_lut;
};

std::unique_ptr<Sorter> make_cpu_sorter(SortProblem &problem, uint32_t seed)
{
	return std::make_unique<CpuSorter>(problem, seed);
}
