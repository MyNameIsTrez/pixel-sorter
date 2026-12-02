#include "cpu/cpu_sorter.h"

#include "common.h"
#include "cpu/cpu_sort.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <iostream>
#include <random>

template <typename Total>
class CpuSorter : public Sorter
{
public:
	CpuSorter(SortProblem &problem, uint32_t seed)
		: pixels(std::move(problem.pixels)),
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
		assert(matches_slow_reference());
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
			const bool probing = majority_steps + 1 == next_probe_step;
			const double energy_before = probing ? get_energy() : 0;
			const auto start = std::chrono::steady_clock::now();

			sort_majority(pixels, neighbor_totals, neighbor_counts, normal_to_opaque_index_lut, width, pair_count, swaps, attempted_swaps, get_rand, rng, transparent);

			get_neighbor_totals(neighbor_totals, neighbor_totals_copy, pixels, width, height, kernel_radius);
#ifndef NDEBUG
			assert(matches_slow_reference());
#endif

			majority_steps++;

			if (probing)
			{
				next_probe_step = majority_steps + std::min<uint64_t>(majority_steps, 128);
				const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
				probe_minority((energy_before - get_energy()) / seconds);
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
#ifndef NDEBUG
	bool matches_slow_reference() const
	{
		const std::vector<uint64_t> reference = get_neighbor_totals_slow_reference(pixels, width, height, kernel_radius);
		return std::equal(neighbor_totals.begin(), neighbor_totals.end(), reference.begin(), reference.end());
	}

#endif
	// sort_majority() recalculates all of the neighbor totals after every step, which costs the same no matter how few
	// swaps there were, while sort_minority() updates the totals once per swap, which gets cheaper the rarer swapping
	// becomes. sort_minority() also judges every swap against exact totals, so a swap of it is worth more than one of
	// sort_majority(), which is why comparing attempts per second would pick the wrong one. Which of the two makes the
	// energy drop faster depends on the image size, the kernel radius and the progress so far, so this measures that at
	// steps 1, 2, 4, 8, ..., 128, 256, 384, ..., by sorting a small batch with sort_minority(), and switches for good once it wins. The batch
	// isn't wasted, since it is real sorting, and the totals are exact after both modes.
	void probe_minority(double majority_energy_drop_per_second)
	{
		const double energy_before = get_energy();
		const auto start = std::chrono::steady_clock::now();

		sort_minority(pixels, neighbor_totals, neighbor_counts, normal_to_opaque_index_lut, width, height, std::min(pair_count, std::max(pair_count / 256, 4096)), kernel_radius, swaps, attempted_swaps, get_rand, rng, transparent);

		const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
		const double minority_energy_drop_per_second = (energy_before - get_energy()) / seconds;

		if (minority_energy_drop_per_second > majority_energy_drop_per_second)
		{
			majority = false;
			std::cout << "\nRunning sort_minority()" << std::endl;
		}
	}

	// The sum of the squared differences between every opaque pixel and the average of its neighbors, which is
	// what the judge measures, and which sorting lowers
	double get_energy() const
	{
		double energy = 0;

		for (size_t i = 0; i < neighbor_counts.size(); i++)
		{
			if (pixels[i * 4 + 3] == 0)
			{
				continue;
			}

			for (int channel = 0; channel < 3; channel++)
			{
				const double difference = pixels[i * 4 + channel] - neighbor_totals[i * 4 + channel] / static_cast<double>(neighbor_counts[i]);
				energy += difference * difference;
			}
		}

		return energy;
	}

	std::vector<uint16_t> pixels;
	int width;
	int height;
	int kernel_radius;
	int pair_count;
	bool transparent;
	bool majority = true;
	uint64_t majority_steps = 0;
	uint64_t next_probe_step = 1;

	std::mt19937 rng;
	std::uniform_int_distribution<std::mt19937::result_type> get_rand;

	std::vector<Total> neighbor_totals;
	std::vector<Total> neighbor_totals_copy;
	std::vector<float> neighbor_counts;
	std::vector<int> normal_to_opaque_index_lut;
};

std::unique_ptr<Sorter> make_cpu_sorter(SortProblem &problem, uint32_t seed)
{
	// Sorting keeps the channel values, so no window can ever sum to more than this
	const uint64_t window = static_cast<uint64_t>(std::min(problem.width, 2 * problem.kernel_radius + 1)) * std::min(problem.height, 2 * problem.kernel_radius + 1);
	const uint16_t max_value = *std::max_element(problem.pixels.begin(), problem.pixels.end());
	if (window * max_value <= UINT32_MAX)
	{
		return std::make_unique<CpuSorter<uint32_t>>(problem, seed);
	}
	return std::make_unique<CpuSorter<uint64_t>>(problem, seed);
}
