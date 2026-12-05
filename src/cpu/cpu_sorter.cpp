#include "cpu/cpu_sorter.h"

#include "common.h"
#include "cpu/cpu_sort.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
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
		  // mersenne_twister_engine seeded with the seed
		  // TODO: Profile whether a faster RNG function should be used
		  rng(seed),
		  permutation_rng(seed + 2),
		  // Range [0, pixel_count)
		  get_rand(0, problem.pixel_count - 1)
	{
		std::cout << "Calculating neighbor_totals" << std::endl;
		neighbor_totals.resize(pixels.size());
		neighbor_totals_copy = neighbor_totals;

		const Args &args = problem.args;
		mirror = args.mirror_borders;
		passes = args.passes;
		threads = args.threads;
		permutation.n = problem.pixel_count;
		permutation.half_bits = 1;
		while ((uint64_t(1) << (2 * permutation.half_bits)) < permutation.n)
		{
			permutation.half_bits++;
		}
		start_temperature = args.anneal_temperature;
		half_life = args.anneal_half_life;
		acceptance.lightness_weight = args.lightness_weight;
		acceptance.rng.seed(seed + 1);
		// sort_minority() can only keep the totals of a single clipped box current, and its probe expects a greedy sort
		can_use_minority = !mirror && passes == 1 && start_temperature == 0;

		std::cout << "Calculating neighbor_counts" << std::endl;
		const size_t full_window = static_cast<size_t>(2 * kernel_radius + 1) * (2 * kernel_radius + 1);
		neighbor_counts = mirror ? std::vector<float>(problem.pixel_count, full_window) : get_neighbor_counts(kernel_radius, width, height);

		calculate_neighbor_totals();

		std::cout << "\nRunning sort_majority()" << std::endl;
	}

	void step() override
	{
		if (start_temperature > 0)
		{
			acceptance.temperature = start_temperature * std::exp2(-(attempted_swaps / half_life));
		}

		if (majority)
		{
			const bool probing = can_use_minority && majority_steps + 1 == next_probe_step;
			const double energy_before = probing ? get_energy() : 0;
			const auto start = std::chrono::steady_clock::now();

			if (threads > 1)
			{
				for (uint32_t &key : permutation.keys)
				{
					key = permutation_rng();
				}
				sort_majority_threaded(pixels, neighbor_totals, neighbor_counts, width, pair_count, swaps, attempted_swaps, permutation, acceptance, threads);
			}
			else
			{
				sort_majority(pixels, neighbor_totals, neighbor_counts, width, pair_count, swaps, attempted_swaps, get_rand, rng, acceptance);
			}

			calculate_neighbor_totals();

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
			sort_minority(pixels, neighbor_totals, neighbor_counts, width, height, pair_count, kernel_radius, swaps, attempted_swaps, get_rand, rng, acceptance);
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
		const std::vector<uint64_t> reference = get_neighbor_totals_slow_reference(pixels, width, height, kernel_radius, mirror);
		return std::equal(neighbor_totals.begin(), neighbor_totals.end(), reference.begin(), reference.end());
	}

#endif
	void calculate_box_totals(const std::vector<uint16_t> &source)
	{
		if (mirror)
		{
			get_mirrored_neighbor_totals(neighbor_totals, source, width, height, kernel_radius, threads);
		}
		else
		{
			get_neighbor_totals(neighbor_totals, neighbor_totals_copy, source, width, height, kernel_radius, threads);
		}
	}

	// With more than one pass, each pass takes the box totals of the averages of the one before
	void calculate_neighbor_totals()
	{
		calculate_box_totals(pixels);
#ifndef NDEBUG
		assert(matches_slow_reference());
#endif
		for (int pass = 1; pass < passes; pass++)
		{
			averages.resize(pixels.size());
#pragma omp parallel for num_threads(threads)
			for (size_t i = 0; i < pixels.size(); i++)
			{
				averages[i] = static_cast<uint16_t>(neighbor_totals[i] / neighbor_counts[i / 4]);
			}
			calculate_box_totals(averages);
		}
	}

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

		sort_minority(pixels, neighbor_totals, neighbor_counts, width, height, std::min(pair_count, std::max(pair_count / 256, 4096)), kernel_radius, swaps, attempted_swaps, get_rand, rng, acceptance);

		const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
		const double minority_energy_drop_per_second = (energy_before - get_energy()) / seconds;

		if (minority_energy_drop_per_second > majority_energy_drop_per_second)
		{
			majority = false;
			std::cout << "\nRunning sort_minority()" << std::endl;
		}
	}

	// The sum of the squared differences between every pixel and the average of its neighbors, which is
	// what the judge measures, and which sorting lowers
	double get_energy() const
	{
		double energy = 0;

#pragma omp parallel for num_threads(threads) reduction(+ : energy)
		for (size_t i = 0; i < neighbor_counts.size(); i++)
		{
			for (int channel = 0; channel < 3; channel++)
			{
				const double difference = pixels[i * 4 + channel] - neighbor_totals[i * 4 + channel] / static_cast<double>(neighbor_counts[i]);
				energy += (channel == 0 ? acceptance.lightness_weight : 1) * difference * difference;
			}
		}

		return energy;
	}

	std::vector<uint16_t> pixels;
	int width;
	int height;
	int kernel_radius;
	int pair_count;
	bool majority = true;
	bool can_use_minority = true;
	bool mirror = false;
	int passes = 1;
	int threads = 1;
	Permutation permutation = {};
	double start_temperature = 0;
	double half_life = 0;
	Acceptance acceptance;
	std::vector<uint16_t> averages;
	uint64_t majority_steps = 0;
	uint64_t next_probe_step = 1;

	std::mt19937 rng;
	std::mt19937 permutation_rng;
	std::uniform_int_distribution<std::mt19937::result_type> get_rand;

	std::vector<Total> neighbor_totals;
	std::vector<Total> neighbor_totals_copy;
	std::vector<float> neighbor_counts;
};

static void check(bool valid, const char *message)
{
	if (!valid)
	{
		std::cerr << message << std::endl;
		exit(EXIT_FAILURE);
	}
}

std::unique_ptr<Sorter> make_cpu_sorter(SortProblem &problem, uint32_t seed)
{
	const Args &args = problem.args;
	check(args.lightness_weight >= 1 && args.lightness_weight <= 1024, "--lightness-weight needs a whole number from 1 to 1024");
	check(args.threads >= 1 && args.threads <= 1024, "--threads has to be from 1 to 1024");
	check(args.passes >= 1 && args.passes <= 16, "--passes has to be from 1 to 16");
	check(!args.mirror_borders || problem.kernel_radius < std::min(problem.width, problem.height), "--mirror-borders needs a kernel radius smaller than both sides of the image");
	check(args.anneal_temperature == 0 || args.anneal_half_life > 0, "--anneal-temperature needs --anneal-half-life");

	// Sorting keeps the channel values, so no window can ever sum to more than this
	const uint64_t window = problem.args.mirror_borders
		? static_cast<uint64_t>(2 * problem.kernel_radius + 1) * (2 * problem.kernel_radius + 1)
		: static_cast<uint64_t>(std::min(problem.width, 2 * problem.kernel_radius + 1)) * std::min(problem.height, 2 * problem.kernel_radius + 1);
	const uint16_t max_value = *std::max_element(problem.pixels.begin(), problem.pixels.end());
	if (window * max_value <= UINT32_MAX)
	{
		return std::make_unique<CpuSorter<uint32_t>>(problem, seed);
	}
	return std::make_unique<CpuSorter<uint64_t>>(problem, seed);
}
