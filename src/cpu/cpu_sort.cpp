#include "cpu/cpu_sort.h"

#include <algorithm>
#include <cassert>
#include <cmath>

struct xy
{
	int x;
	int y;

	xy operator+(const xy &other)
	{
		return {x + other.x,
				y + other.y};
	}
};

struct lab
{
	uint16_t l;
	uint16_t a;
	uint16_t b;

	lab operator+=(const lab &other)
	{
		l += other.l;
		a += other.a;
		b += other.b;

		return *this;
	}
};

static int get_index(xy pos, int width)
{
	return pos.x + pos.y * width;
}

static lab get_pixel(const std::vector<uint16_t> &pixels, xy pos, int width)
{
	int i = get_index(pos, width) * 4;

	uint16_t l = pixels[i + 0];
	uint16_t a = pixels[i + 1];
	uint16_t b = pixels[i + 2];

	return {l, a, b};
}

static void set_pixel(std::vector<uint16_t> &pixels, xy pos, int width, lab lab)
{
	int i = get_index(pos, width) * 4;

	pixels[i + 0] = lab.l;
	pixels[i + 1] = lab.a;
	pixels[i + 2] = lab.b;
}

template <typename Total>
static void update_neighbors(std::vector<Total> &neighbor_totals, xy center, lab old_pixel, lab new_pixel, int width, int height, int kernel_radius)
{
	// TODO: By padding the input image it should be possible to get rid of these bounds variables
	int dy_min = -std::min(center.y, kernel_radius);
	int dy_max = std::min(height - 1 - center.y, kernel_radius);

	int dx_min = -std::min(center.x, kernel_radius);
	int dx_max = std::min(width - 1 - center.x, kernel_radius);

	for (int dy = dy_min; dy <= dy_max; dy++)
	{
		for (int dx = dx_min; dx <= dx_max; dx++)
		{
			xy neighbor = {center.x + dx, center.y + dy};

			assert(neighbor_totals[get_index(neighbor, width) * 4 + 0] >= old_pixel.l);
			assert(neighbor_totals[get_index(neighbor, width) * 4 + 1] >= old_pixel.a);
			assert(neighbor_totals[get_index(neighbor, width) * 4 + 2] >= old_pixel.b);

			// Replace an old pixel with a new pixel in neighbor_totals
			neighbor_totals[get_index(neighbor, width) * 4 + 0] += -old_pixel.l + new_pixel.l;
			neighbor_totals[get_index(neighbor, width) * 4 + 1] += -old_pixel.a + new_pixel.a;
			neighbor_totals[get_index(neighbor, width) * 4 + 2] += -old_pixel.b + new_pixel.b;
		}
	}
}

static double get_color_difference(lab pixel, lab neighbor_pixel, int lightness_weight)
{
	double l_diff = pixel.l - neighbor_pixel.l;
	double a_diff = pixel.a - neighbor_pixel.a;
	double b_diff = pixel.b - neighbor_pixel.b;

	return (lightness_weight * l_diff * l_diff +
			a_diff * a_diff +
			b_diff * b_diff);
}

template <typename Total>
static lab get_neighbor_average(const std::vector<Total> &neighbor_totals, const std::vector<float> &neighbor_counts, xy pos, int width)
{
	int i = get_index(pos, width) * 4;

	Total l = neighbor_totals[i + 0];
	Total a = neighbor_totals[i + 1];
	Total b = neighbor_totals[i + 2];

	float c = neighbor_counts[get_index(pos, width)];

	// TODO: Profile whether it's worth it to cache this division result in a new vector
	return {static_cast<uint16_t>(l / c),
			static_cast<uint16_t>(a / c),
			static_cast<uint16_t>(b / c)};
}

// Annealing also takes some worsening swaps. It has its own generator, so that a greedy sort draws the same pairs.
// Kept out of line, since inlined it slowed down the greedy swap loop
[[gnu::noinline]] static bool anneal(double score_difference, Acceptance &acceptance)
{
	return std::uniform_real_distribution<double>(0, 1)(acceptance.rng) < std::exp(-score_difference / acceptance.temperature);
}

// How much swapping the two pixels would raise the sum of their differences to the averages around them
template <typename Total>
static double get_score_difference(const std::vector<Total> &neighbor_totals, const std::vector<float> &neighbor_counts, lab pixel1, lab pixel2, xy pos1, xy pos2, int width, int lightness_weight)
{
	lab i1_neighbor_average = get_neighbor_average(neighbor_totals, neighbor_counts, pos1, width);
	double i1_old_score = get_color_difference(pixel1, i1_neighbor_average, lightness_weight);
	double i1_new_score = get_color_difference(pixel2, i1_neighbor_average, lightness_weight);
	double i1_score_difference = -i1_old_score + i1_new_score;

	lab i2_neighbor_average = get_neighbor_average(neighbor_totals, neighbor_counts, pos2, width);
	double i2_old_score = get_color_difference(pixel2, i2_neighbor_average, lightness_weight);
	double i2_new_score = get_color_difference(pixel1, i2_neighbor_average, lightness_weight);
	double i2_score_difference = -i2_old_score + i2_new_score;

	return i1_score_difference + i2_score_difference;
}

template <typename Total>
static bool should_swap(const std::vector<Total> &neighbor_totals, const std::vector<float> &neighbor_counts, lab pixel1, lab pixel2, xy pos1, xy pos2, int width, Acceptance &acceptance)
{
	const double score_difference = get_score_difference(neighbor_totals, neighbor_counts, pixel1, pixel2, pos1, pos2, width, acceptance.lightness_weight);

	if (score_difference < 0)
	{
		return true;
	}
	return acceptance.temperature > 0 && anneal(score_difference, acceptance);
}

static xy get_pos(int i, int width)
{
	return {i % width, i / width};
}

#ifndef NDEBUG
std::vector<uint64_t> get_neighbor_totals_slow_reference(const std::vector<uint16_t> &pixels, int width, int height, int kernel_radius, bool mirror)
{
	std::vector<uint64_t> neighbor_totals(pixels.size(), 0);

	// For every pixel
	for (int py = 0; py < height; py++)
	{
		for (int px = 0; px < width; px++)
		{
			// TODO: By padding the input image it should be possible to get rid of these bounds variables
			int kdy_min = mirror ? -kernel_radius : -std::min(py, kernel_radius);
			int kdy_max = mirror ? kernel_radius : std::min(height - 1 - py, kernel_radius);

			int kdx_min = mirror ? -kernel_radius : -std::min(px, kernel_radius);
			int kdx_max = mirror ? kernel_radius : std::min(width - 1 - px, kernel_radius);

			// TODO:: Replace this with a little one-line calculus
			// Apply the kernel
			for (int kdy = kdy_min; kdy <= kdy_max; kdy++)
			{
				for (int kdx = kdx_min; kdx <= kdx_max; kdx++)
				{
					int x = px + kdx;
					int y = py + kdy;
					x = x < 0 ? -1 - x : x >= width ? 2 * width - 1 - x : x;
					y = y < 0 ? -1 - y : y >= height ? 2 * height - 1 - y : y;

					uint16_t l = pixels[(x + y * width) * 4 + 0];
					uint16_t a = pixels[(x + y * width) * 4 + 1];
					uint16_t b = pixels[(x + y * width) * 4 + 2];

					neighbor_totals[(px + py * width) * 4 + 0] += l;
					neighbor_totals[(px + py * width) * 4 + 1] += a;
					neighbor_totals[(px + py * width) * 4 + 2] += b;
				}
			}
		}
	}

	return neighbor_totals;
}
#endif

// Walks row by row with one running sum per column, since walking down a column jumps width * 32 bytes per pixel
template <typename Total>
static void vertical_pass(std::vector<Total> &neighbor_totals, const std::vector<Total> &row_totals, int width, int height, int kernel_radius, int left, int right)
{
	const size_t row_size = static_cast<size_t>(width) * 4;
	// This call only does the columns from left up to right
	const size_t first = static_cast<size_t>(left) * 4;
	const size_t size = static_cast<size_t>(right - left) * 4;
	std::vector<Total> window(size, 0);

	// The rows above the radius of the first row
	for (int y = 0; y < std::min(kernel_radius, height); y++)
	{
		for (size_t i = 0; i < size; i++)
		{
			window[i] += row_totals[y * row_size + first + i];
		}
	}

	for (int py = 0; py < height; py++)
	{
		if (py + kernel_radius < height)
		{
			const Total *added = &row_totals[(py + kernel_radius) * row_size + first];
			for (size_t i = 0; i < size; i++)
			{
				window[i] += added[i];
			}
		}
		if (py - kernel_radius - 1 >= 0)
		{
			const Total *subtracted = &row_totals[(py - kernel_radius - 1) * row_size + first];
			for (size_t i = 0; i < size; i++)
			{
				window[i] -= subtracted[i];
			}
		}
		std::copy(window.begin(), window.end(), neighbor_totals.begin() + py * row_size + first);
	}
}

template <typename Total>
static void horizontal_pass(std::vector<Total> &neighbor_totals, const std::vector<uint16_t> &pixels, int width, int height, int kernel_radius, [[maybe_unused]] int threads)
{
#pragma omp parallel for num_threads(threads)
	for (int py = 0; py < height; py++)
	{
		int pyi = py * width * 4;

		Total neighbor_total_l = 0;
		Total neighbor_total_a = 0;
		Total neighbor_total_b = 0;

		// Give the leftmost pixel its final neighbor total
		// Given a width of 10 and kernel_radius of 2, this adds [0, 2] and writes [0]
		// Given a width of 10 and kernel_radius of 5, this adds [0, 5] and writes [0]
		// Given a width of 10 and kernel_radius of 6, this adds [0, 6] and writes [0]
		// Given a width of 10 and kernel_radius of 7, this adds [0, 7] and writes [0]
		// Given a width of 10 and kernel_radius of 8, this adds [0, 8] and writes [0]
		// Given a width of 10 and kernel_radius of 9, this adds [0, 9] and writes [0]
		// Given a width of 10 and kernel_radius of 10, this adds [0, 9] and writes [0]
		for (int kdx = 0; kdx <= std::min(kernel_radius, width - 1); kdx++)
		{
			assert(kdx < width);

			int pi = kdx * 4 + pyi;

			neighbor_total_l += pixels[pi + 0];
			neighbor_total_a += pixels[pi + 1];
			neighbor_total_b += pixels[pi + 2];
		}
		neighbor_totals[pyi + 0] = neighbor_total_l;
		neighbor_totals[pyi + 1] = neighbor_total_a;
		neighbor_totals[pyi + 2] = neighbor_total_b;

		// Give the rest of the left edge pixels their final neighbor total
		// Given a width of 10 and kernel_radius of 2, this adds [3, 4] and writes [1, 2]
		// Given a width of 10 and kernel_radius of 5, this adds [6, 9] and writes [1, 4]
		// Given a width of 10 and kernel_radius of 6, this adds [7, 9] and writes [1, 3]
		// Given a width of 10 and kernel_radius of 7, this adds [8, 9] and writes [1, 2]
		// Given a width of 10 and kernel_radius of 8, this adds [9] and writes [1]
		// Given a width of 10 and kernel_radius of 9, this does nothing
		for (int px = 1 + kernel_radius; px <= std::min(kernel_radius * 2, width - 1); px++)
		{
			assert(px < width);

			int pi_added = px * 4 + pyi;
			neighbor_total_l += pixels[pi_added + 0];
			neighbor_total_a += pixels[pi_added + 1];
			neighbor_total_b += pixels[pi_added + 2];

			int pi = (px - kernel_radius) * 4 + pyi;
			neighbor_totals[pi + 0] = neighbor_total_l;
			neighbor_totals[pi + 1] = neighbor_total_a;
			neighbor_totals[pi + 2] = neighbor_total_b;
		}

		if (kernel_radius + 1 < width - kernel_radius)
		{
			// Give the center pixels (they are the majority) their final neighbor total
			// Given a width of 10 and kernel_radius of 2, this subtracts [0, 4] and adds [5, 9] and writes [3, 7]
			// Given a width of 10 and kernel_radius of 3, this subtracts [0, 2] and adds [7, 9] and writes [4, 6]
			// Given a width of 10 and kernel_radius of 4, this subtracts [0] and adds [9] and writes [5]
			// Given a width of 10 and kernel_radius of 5, this does nothing
			for (int px = kernel_radius + 1; px < width - kernel_radius; px++)
			{
				assert(px < width);

				int pi_subtracted = (px - kernel_radius - 1) * 4 + pyi;
				neighbor_total_l -= pixels[pi_subtracted + 0];
				neighbor_total_a -= pixels[pi_subtracted + 1];
				neighbor_total_b -= pixels[pi_subtracted + 2];

				int pi_added = (px + kernel_radius) * 4 + pyi;
				neighbor_total_l += pixels[pi_added + 0];
				neighbor_total_a += pixels[pi_added + 1];
				neighbor_total_b += pixels[pi_added + 2];

				int pi = px * 4 + pyi;
				neighbor_totals[pi + 0] = neighbor_total_l;
				neighbor_totals[pi + 1] = neighbor_total_a;
				neighbor_totals[pi + 2] = neighbor_total_b;
			}
		}
		else
		{
			// Give the center pixels the earlier neighbor total, if the kernel_radius is huge
			// Given a width of 10 and kernel_radius of 5, this writes [5]
			// Given a width of 10 and kernel_radius of 6, this writes [4, 6]
			// Given a width of 10 and kernel_radius of 7, this writes [3, 7]
			// Given a width of 10 and kernel_radius of 8, this writes [2, 8]
			// Given a width of 10 and kernel_radius of 9, this writes [1, 9]
			// Given a width of 10 and kernel_radius of 10, this writes [1, 9]
			for (int px = std::max(width - kernel_radius, 1); px <= std::min(kernel_radius, width - 1); px++)
			{
				assert(px >= 0);
				assert(px < width);

				int pi = px * 4 + pyi;
				neighbor_totals[pi + 0] = neighbor_total_l;
				neighbor_totals[pi + 1] = neighbor_total_a;
				neighbor_totals[pi + 2] = neighbor_total_b;
			}
		}

		// Give the rest of the right edge pixels their final neighbor total
		// Given a width of 10 and kernel_radius of 2, this subtracts [5, 6] and writes [8, 9]
		// Given a width of 10 and kernel_radius of 5, this subtracts [0, 3] and writes [6, 9]
		// Given a width of 10 and kernel_radius of 6, this subtracts [0, 2] and writes [7, 9]
		// Given a width of 10 and kernel_radius of 7, this subtracts [0, 1] and writes [8, 9]
		// Given a width of 10 and kernel_radius of 8, this subtracts [0] and writes [9]
		// Given a width of 10 and kernel_radius of 9, this does nothing
		for (int px = std::max(width - kernel_radius, kernel_radius + 1); px < width; px++)
		{
			assert(px >= 0);
			assert(px < width);

			int pi_subtracted = (px - kernel_radius - 1) * 4 + pyi;
			neighbor_total_l -= pixels[pi_subtracted + 0];
			neighbor_total_a -= pixels[pi_subtracted + 1];
			neighbor_total_b -= pixels[pi_subtracted + 2];

			int pi = px * 4 + pyi;
			neighbor_totals[pi + 0] = neighbor_total_l;
			neighbor_totals[pi + 1] = neighbor_total_a;
			neighbor_totals[pi + 2] = neighbor_total_b;
		}
	}
}

// This is a convolution function; see this example, where kernel_radius is 1:
// (x=0, y=0) aka 1 is the center, and the neighbor total is 1+2+4+5:
// [1 2] 3
// [4 5] 6
// (x=1, y=0) aka 2 is the center, and the neighbor total is 1+2+3+4+5+6:
// [1 2 3]
// [4 5 6]
// (x=2, y=0) aka 3 is the center, and the neighbor total is 2+3+5+6:
// 1 [2 3]
// 4 [5 6]
template <typename Total>
void get_neighbor_totals(std::vector<Total> &neighbor_totals, std::vector<Total> &neighbor_totals_copy, const std::vector<uint16_t> &pixels, int width, int height, int kernel_radius, int threads)
{
	// The vertical pass reads rows it has already overwritten, so the row sums need their own buffer
	horizontal_pass(neighbor_totals_copy, pixels, width, height, kernel_radius, threads);
	// Each thread takes a strip of columns
#pragma omp parallel for num_threads(threads)
	for (int strip = 0; strip < threads; strip++)
	{
		vertical_pass(neighbor_totals, neighbor_totals_copy, width, height, kernel_radius, static_cast<int64_t>(width) * strip / threads, static_cast<int64_t>(width) * (strip + 1) / threads);
	}
}

// Draws pairs of positions ahead of when they are used, and prefetches what judging them reads, since the random
// loads from memory are what the swap loops would otherwise wait for. The pairs and their order are the same as
// when drawing them one at a time.
template <typename Total, typename Function>
static void for_random_pairs(const std::vector<uint16_t> &pixels, const std::vector<Total> &neighbor_totals, const std::vector<float> &neighbor_counts, int pair_count, std::uniform_int_distribution<std::mt19937::result_type> &get_rand, std::mt19937 &rng, Function function)
{
	static const int LOOKAHEAD = 16;
	int upcoming[LOOKAHEAD][2];

	const int pairs = (pair_count + 1) / 2;
	for (int drawn = 0, used = 0; used < pairs; used++)
	{
		for (; drawn < pairs && drawn < used + LOOKAHEAD; drawn++)
		{
			for (int &index : upcoming[drawn % LOOKAHEAD])
			{
				index = get_rand(rng);
				__builtin_prefetch(&pixels[static_cast<size_t>(index) * 4], 1);
				__builtin_prefetch(&neighbor_totals[static_cast<size_t>(index) * 4]);
				__builtin_prefetch(&neighbor_counts[index]);
			}
		}

		function(upcoming[used % LOOKAHEAD][0], upcoming[used % LOOKAHEAD][1]);
	}
}

template <typename Total>
void sort_minority(std::vector<uint16_t> &pixels, std::vector<Total> &neighbor_totals, const std::vector<float> &neighbor_counts, int width, int height, int pair_count, int kernel_radius, uint64_t &swaps, uint64_t &attempted_swaps, std::uniform_int_distribution<std::mt19937::result_type> &get_rand, std::mt19937 &rng, Acceptance &acceptance)
{
	// TODO: Use a C++ parallel-loop here, to get it closer to sort.cl
	for_random_pairs(pixels, neighbor_totals, neighbor_counts, pair_count, get_rand, rng, [&](int rand_i1, int rand_i2)
	{
		xy pos1 = get_pos(rand_i1, width);
		xy pos2 = get_pos(rand_i2, width);

		lab pixel1 = get_pixel(pixels, pos1, width);
		lab pixel2 = get_pixel(pixels, pos2, width);

		if (should_swap(neighbor_totals, neighbor_counts, pixel1, pixel2, pos1, pos2, width, acceptance))
		{
			set_pixel(pixels, pos1, width, pixel2);
			update_neighbors(neighbor_totals, pos1, pixel1, pixel2, width, height, kernel_radius);

			set_pixel(pixels, pos2, width, pixel1);
			update_neighbors(neighbor_totals, pos2, pixel2, pixel1, width, height, kernel_radius);

			swaps++;
		}

		attempted_swaps++;
	});
}

template <typename Total>
void sort_majority(std::vector<uint16_t> &pixels, std::vector<Total> &neighbor_totals, const std::vector<float> &neighbor_counts, int width, int pair_count, uint64_t &swaps, uint64_t &attempted_swaps, std::uniform_int_distribution<std::mt19937::result_type> &get_rand, std::mt19937 &rng, Acceptance &acceptance)
{
	// TODO: Use a C++ parallel-loop here, to get it closer to sort.cl
	for_random_pairs(pixels, neighbor_totals, neighbor_counts, pair_count, get_rand, rng, [&](int rand_i1, int rand_i2)
	{
		xy pos1 = get_pos(rand_i1, width);
		xy pos2 = get_pos(rand_i2, width);

		lab pixel1 = get_pixel(pixels, pos1, width);
		lab pixel2 = get_pixel(pixels, pos2, width);

		if (should_swap(neighbor_totals, neighbor_counts, pixel1, pixel2, pos1, pos2, width, acceptance))
		{
			set_pixel(pixels, pos1, width, pixel2);
			set_pixel(pixels, pos2, width, pixel1);
			swaps++;
		}

		attempted_swaps++;
	});
}

static uint32_t mix(uint32_t x)
{
	x ^= x >> 16;
	x *= 0x7feb352dU;
	x ^= x >> 15;
	x *= 0x846ca68bU;
	x ^= x >> 16;
	return x;
}

// The same random permutation of [0, n) as the CUDA sorter's: a Feistel network, which is a bijection however its round
// function looks, and cycle walking, which skips the outputs that are >= n
static uint32_t permute(const Permutation &perm, uint32_t i)
{
	const uint32_t mask = (1u << perm.half_bits) - 1;

	do
	{
		uint32_t left = i >> perm.half_bits;
		uint32_t right = i & mask;

		for (int round = 0; round < 4; round++)
		{
			const uint32_t new_right = left ^ (mix(right ^ perm.keys[round]) & mask);
			left = right;
			right = new_right;
		}

		i = (left << perm.half_bits) | right;
	} while (i >= perm.n);

	return i;
}

// Like sort_majority(), but the pairs are the consecutive elements of a permutation, so no two of them share a pixel and
// the threads need no locks. Every random number comes from the pair's index, so the thread count doesn't change the output
template <typename Total>
void sort_majority_threaded(std::vector<uint16_t> &pixels, const std::vector<Total> &neighbor_totals, const std::vector<float> &neighbor_counts, int width, int pair_count, uint64_t &swaps, uint64_t &attempted_swaps, const Permutation &perm, const Acceptance &acceptance, [[maybe_unused]] int threads)
{
	static const int BATCH = 16;
	const int pairs = (pair_count + 1) / 2;
	uint64_t accepted = 0;

#pragma omp parallel for num_threads(threads) reduction(+ : accepted)
	for (int start = 0; start < pairs; start += BATCH)
	{
		const int size = std::min(BATCH, pairs - start);
		int indices[BATCH][2];

		// Prefetching a whole batch lets its loads overlap
		for (int j = 0; j < size; j++)
		{
			for (int side = 0; side < 2; side++)
			{
				const int index = permute(perm, 2 * (start + j) + side);
				indices[j][side] = index;
				__builtin_prefetch(&pixels[static_cast<size_t>(index) * 4], 1);
				__builtin_prefetch(&neighbor_totals[static_cast<size_t>(index) * 4]);
				__builtin_prefetch(&neighbor_counts[index]);
			}
		}

		for (int j = 0; j < size; j++)
		{
			const xy pos1 = get_pos(indices[j][0], width);
			const xy pos2 = get_pos(indices[j][1], width);

			const lab pixel1 = get_pixel(pixels, pos1, width);
			const lab pixel2 = get_pixel(pixels, pos2, width);

			const double score_difference = get_score_difference(neighbor_totals, neighbor_counts, pixel1, pixel2, pos1, pos2, width, acceptance.lightness_weight);

			bool swap = score_difference < 0;
			if (!swap && acceptance.temperature > 0)
			{
				const double u = (mix(perm.keys[3] ^ (static_cast<uint32_t>(start + j) * 0x9e3779b1U)) + 0.5) * (1.0 / 4294967296.0);
				swap = u < std::exp(-score_difference / acceptance.temperature);
			}

			if (swap)
			{
				set_pixel(pixels, pos1, width, pixel2);
				set_pixel(pixels, pos2, width, pixel1);
				accepted++;
			}
		}
	}

	swaps += accepted;
	attempted_swaps += pairs;
}

// Like get_neighbor_totals(), but every window is full, since the image is mirrored at its edges
template <typename Total>
void get_mirrored_neighbor_totals(std::vector<Total> &neighbor_totals, const std::vector<uint16_t> &pixels, int width, int height, int kernel_radius, int threads)
{
	const int padded_width = width + 2 * kernel_radius;
	const int padded_height = height + 2 * kernel_radius;
	const auto mirrored = [](int i, int size) { return i < 0 ? -1 - i : i >= size ? 2 * size - 1 - i : i; };

	// Kept between calls, since allocating and zeroing hundreds of MB every step took longer than the passes themselves
	static std::vector<uint16_t> padded;
	static std::vector<Total> totals;
	static std::vector<Total> scratch;
	padded.resize(static_cast<size_t>(padded_width) * padded_height * 4);
	totals.resize(padded.size());
	scratch.resize(padded.size());
	// The threads would otherwise each see their own empty buffers
	uint16_t *const to = padded.data();

#pragma omp parallel for num_threads(threads)
	for (int y = 0; y < padded_height; y++)
	{
		for (int x = 0; x < padded_width; x++)
		{
			const size_t from = static_cast<size_t>(mirrored(y - kernel_radius, height)) * width + mirrored(x - kernel_radius, width);
			std::copy_n(&pixels[from * 4], 4, &to[(static_cast<size_t>(y) * padded_width + x) * 4]);
		}
	}

	get_neighbor_totals(totals, scratch, padded, padded_width, padded_height, kernel_radius, threads);

	const Total *const computed = totals.data();
#pragma omp parallel for num_threads(threads)
	for (int y = 0; y < height; y++)
	{
		const size_t from = static_cast<size_t>(y + kernel_radius) * padded_width + kernel_radius;
		std::copy_n(&computed[from * 4], static_cast<size_t>(width) * 4, &neighbor_totals[static_cast<size_t>(y) * width * 4]);
	}
}

// The totals are 32 bit wherever they fit, which halves what the sorter reads and writes, and 64 bit otherwise
#define INSTANTIATE(Total)                                                                                                                                            \
	template void get_neighbor_totals(std::vector<Total> &, std::vector<Total> &, const std::vector<uint16_t> &, int, int, int, int);                                         \
	template void get_mirrored_neighbor_totals(std::vector<Total> &, const std::vector<uint16_t> &, int, int, int, int);                                                    \
	template void sort_minority(std::vector<uint16_t> &, std::vector<Total> &, const std::vector<float> &, int, int, int, int, uint64_t &, uint64_t &, std::uniform_int_distribution<std::mt19937::result_type> &, std::mt19937 &, Acceptance &); \
	template void sort_majority_threaded(std::vector<uint16_t> &, const std::vector<Total> &, const std::vector<float> &, int, int, uint64_t &, uint64_t &, const Permutation &, const Acceptance &, int); \
	template void sort_majority(std::vector<uint16_t> &, std::vector<Total> &, const std::vector<float> &, int, int, uint64_t &, uint64_t &, std::uniform_int_distribution<std::mt19937::result_type> &, std::mt19937 &, Acceptance &);

INSTANTIATE(uint32_t)
INSTANTIATE(uint64_t)
