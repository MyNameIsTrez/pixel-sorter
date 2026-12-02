#include "cpu/cpu_sort.h"

#include <algorithm>
#include <cassert>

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

static void update_neighbors(std::vector<uint64_t> &neighbor_totals, xy center, lab old_pixel, lab new_pixel, int width, int height, int kernel_radius)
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

static double get_color_difference(lab pixel, lab neighbor_pixel)
{
	double l_diff = pixel.l - neighbor_pixel.l;
	double a_diff = pixel.a - neighbor_pixel.a;
	double b_diff = pixel.b - neighbor_pixel.b;

	return (l_diff * l_diff +
			a_diff * a_diff +
			b_diff * b_diff);
}

static lab get_neighbor_average(const std::vector<uint64_t> &neighbor_totals, const std::vector<float> &neighbor_counts, xy pos, int width)
{
	int i = get_index(pos, width) * 4;

	uint64_t l = neighbor_totals[i + 0];
	uint64_t a = neighbor_totals[i + 1];
	uint64_t b = neighbor_totals[i + 2];

	float c = neighbor_counts[get_index(pos, width)];

	// TODO: Profile whether it's worth it to cache this division result in a new vector
	return {static_cast<uint16_t>(l / c),
			static_cast<uint16_t>(a / c),
			static_cast<uint16_t>(b / c)};
}

static bool should_swap(const std::vector<uint64_t> &neighbor_totals, const std::vector<float> &neighbor_counts, lab pixel1, lab pixel2, xy pos1, xy pos2, int width)
{
	lab i1_neighbor_average = get_neighbor_average(neighbor_totals, neighbor_counts, pos1, width);
	double i1_old_score = get_color_difference(pixel1, i1_neighbor_average);
	double i1_new_score = get_color_difference(pixel2, i1_neighbor_average);
	double i1_score_difference = -i1_old_score + i1_new_score;

	lab i2_neighbor_average = get_neighbor_average(neighbor_totals, neighbor_counts, pos2, width);
	double i2_old_score = get_color_difference(pixel2, i2_neighbor_average);
	double i2_new_score = get_color_difference(pixel1, i2_neighbor_average);
	double i2_score_difference = -i2_old_score + i2_new_score;

	double score_difference = i1_score_difference + i2_score_difference;

	return score_difference < 0;
}

static xy get_pos(int i, int width)
{
	return {i % width, i / width};
}

#ifndef NDEBUG
std::vector<uint64_t> get_neighbor_totals_slow_reference(const std::vector<uint16_t> &pixels, int width, int height, int kernel_radius)
{
	std::vector<uint64_t> neighbor_totals(pixels.size(), 0);

	// For every pixel
	for (int py = 0; py < height; py++)
	{
		for (int px = 0; px < width; px++)
		{
			// TODO: By padding the input image it should be possible to get rid of these bounds variables
			int kdy_min = -std::min(py, kernel_radius);
			int kdy_max = std::min(height - 1 - py, kernel_radius);

			int kdx_min = -std::min(px, kernel_radius);
			int kdx_max = std::min(width - 1 - px, kernel_radius);

			// TODO:: Replace this with a little one-line calculus
			// Apply the kernel
			for (int kdy = kdy_min; kdy <= kdy_max; kdy++)
			{
				for (int kdx = kdx_min; kdx <= kdx_max; kdx++)
				{
					int x = px + kdx;
					int y = py + kdy;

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

static void vertical_pass(std::vector<uint64_t> &neighbor_totals, std::vector<uint64_t> &neighbor_totals_copy, int width, int height, int kernel_radius)
{
	for (int px = 0; px < width; px++)
	{
		int pxi = px * 4;

		uint64_t neighbor_total_l = 0;
		uint64_t neighbor_total_a = 0;
		uint64_t neighbor_total_b = 0;

		// Give the topmost pixel its final neighbor total
		for (int kdy = 0; kdy <= std::min(kernel_radius, height - 1); kdy++)
		{
			assert(kdy < height);

			int pi = pxi + kdy * width * 4;

			neighbor_total_l += neighbor_totals_copy[pi + 0];
			neighbor_total_a += neighbor_totals_copy[pi + 1];
			neighbor_total_b += neighbor_totals_copy[pi + 2];
		}
		neighbor_totals[pxi + 0] = neighbor_total_l;
		neighbor_totals[pxi + 1] = neighbor_total_a;
		neighbor_totals[pxi + 2] = neighbor_total_b;

		// Give the rest of the top edge pixels their final neighbor total
		for (int py = 1 + kernel_radius; py <= std::min(kernel_radius * 2, height - 1); py++)
		{
			assert(py < height);

			int pi_added = pxi + py * width * 4;
			neighbor_total_l += neighbor_totals_copy[pi_added + 0];
			neighbor_total_a += neighbor_totals_copy[pi_added + 1];
			neighbor_total_b += neighbor_totals_copy[pi_added + 2];

			int pi = pxi + (py - kernel_radius) * width * 4;
			neighbor_totals[pi + 0] = neighbor_total_l;
			neighbor_totals[pi + 1] = neighbor_total_a;
			neighbor_totals[pi + 2] = neighbor_total_b;
		}

		if (kernel_radius + 1 < height - kernel_radius)
		{
			// Give the center pixels (they are the majority) their final neighbor total
			for (int py = kernel_radius + 1; py < height - kernel_radius; py++)
			{
				assert(py < height);

				int pi_subtracted = pxi + (py - kernel_radius - 1) * width * 4;
				neighbor_total_l -= neighbor_totals_copy[pi_subtracted + 0];
				neighbor_total_a -= neighbor_totals_copy[pi_subtracted + 1];
				neighbor_total_b -= neighbor_totals_copy[pi_subtracted + 2];

				int pi_added = pxi + (py + kernel_radius) * width * 4;
				neighbor_total_l += neighbor_totals_copy[pi_added + 0];
				neighbor_total_a += neighbor_totals_copy[pi_added + 1];
				neighbor_total_b += neighbor_totals_copy[pi_added + 2];

				int pi = pxi + py * width * 4;
				neighbor_totals[pi + 0] = neighbor_total_l;
				neighbor_totals[pi + 1] = neighbor_total_a;
				neighbor_totals[pi + 2] = neighbor_total_b;
			}
		}
		else
		{
			// Give the center pixels the earlier neighbor total, if the kernel_radius is huge
			for (int py = std::max(height - kernel_radius, 1); py <= std::min(kernel_radius, height - 1); py++)
			{
				assert(py >= 0);
				assert(py < height);

				int pi = pxi + py * width * 4;
				neighbor_totals[pi + 0] = neighbor_total_l;
				neighbor_totals[pi + 1] = neighbor_total_a;
				neighbor_totals[pi + 2] = neighbor_total_b;
			}
		}

		// Give the rest of the bottom edge pixels their final neighbor total
		for (int py = std::max(height - kernel_radius, kernel_radius + 1); py < height; py++)
		{
			assert(py >= 0);
			assert(py < height);

			int pi_subtracted = pxi + (py - kernel_radius - 1) * width * 4;
			neighbor_total_l -= neighbor_totals_copy[pi_subtracted + 0];
			neighbor_total_a -= neighbor_totals_copy[pi_subtracted + 1];
			neighbor_total_b -= neighbor_totals_copy[pi_subtracted + 2];

			int pi = pxi + py * width * 4;
			neighbor_totals[pi + 0] = neighbor_total_l;
			neighbor_totals[pi + 1] = neighbor_total_a;
			neighbor_totals[pi + 2] = neighbor_total_b;
		}
	}
}

static void horizontal_pass(std::vector<uint64_t> &neighbor_totals, const std::vector<uint16_t> &pixels, int width, int height, int kernel_radius)
{
	for (int py = 0; py < height; py++)
	{
		int pyi = py * width * 4;

		uint64_t neighbor_total_l = 0;
		uint64_t neighbor_total_a = 0;
		uint64_t neighbor_total_b = 0;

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
void get_neighbor_totals(std::vector<uint64_t> &neighbor_totals, std::vector<uint64_t> &neighbor_totals_copy, const std::vector<uint16_t> &pixels, int width, int height, int kernel_radius)
{
	std::fill(neighbor_totals.begin(), neighbor_totals.end(), 0);

	horizontal_pass(neighbor_totals, pixels, width, height, kernel_radius);

	// This is used in vertical_pass for subtracting old neighbor_totals that have shifted out of the kernel's radius
	// TODO: Check using the assembly whether this isn't doing useless bounds/resize checks
	neighbor_totals_copy = neighbor_totals;

	vertical_pass(neighbor_totals, neighbor_totals_copy, width, height, kernel_radius);
}

void sort_minority(std::vector<uint16_t> &pixels, std::vector<uint64_t> &neighbor_totals, const std::vector<float> &neighbor_counts, const std::vector<int> &normal_to_opaque_index_lut, int width, int height, int pair_count, int kernel_radius, uint64_t &swaps, uint64_t &attempted_swaps, std::uniform_int_distribution<std::mt19937::result_type> &get_rand, std::mt19937 &rng, bool transparent)
{
	// TODO: Use a C++ parallel-loop here, to get it closer to sort.cl
	for (int i = 0; i < pair_count; i += 2)
	{
		int rand_i1 = get_rand(rng);
		int rand_i2 = get_rand(rng);

		if (transparent)
		{
			rand_i1 = normal_to_opaque_index_lut[rand_i1];
			rand_i2 = normal_to_opaque_index_lut[rand_i2];
		}

		xy pos1 = get_pos(rand_i1, width);
		xy pos2 = get_pos(rand_i2, width);

		lab pixel1 = get_pixel(pixels, pos1, width);
		lab pixel2 = get_pixel(pixels, pos2, width);

		if (should_swap(neighbor_totals, neighbor_counts, pixel1, pixel2, pos1, pos2, width))
		{
			set_pixel(pixels, pos1, width, pixel2);
			update_neighbors(neighbor_totals, pos1, pixel1, pixel2, width, height, kernel_radius);

			set_pixel(pixels, pos2, width, pixel1);
			update_neighbors(neighbor_totals, pos2, pixel2, pixel1, width, height, kernel_radius);

			swaps++;
		}

		attempted_swaps++;
	}
}

void sort_majority(std::vector<uint16_t> &pixels, std::vector<uint64_t> &neighbor_totals, const std::vector<float> &neighbor_counts, const std::vector<int> &normal_to_opaque_index_lut, int width, int pair_count, uint64_t &swaps, uint64_t &attempted_swaps, std::uniform_int_distribution<std::mt19937::result_type> &get_rand, std::mt19937 &rng, bool transparent)
{
	// TODO: Use a C++ parallel-loop here, to get it closer to sort.cl
	for (int i = 0; i < pair_count; i += 2)
	{
		int rand_i1 = get_rand(rng);
		int rand_i2 = get_rand(rng);

		if (transparent)
		{
			rand_i1 = normal_to_opaque_index_lut[rand_i1];
			rand_i2 = normal_to_opaque_index_lut[rand_i2];
		}

		xy pos1 = get_pos(rand_i1, width);
		xy pos2 = get_pos(rand_i2, width);

		lab pixel1 = get_pixel(pixels, pos1, width);
		lab pixel2 = get_pixel(pixels, pos2, width);

		if (should_swap(neighbor_totals, neighbor_counts, pixel1, pixel2, pos1, pos2, width))
		{
			set_pixel(pixels, pos1, width, pixel2);
			set_pixel(pixels, pos2, width, pixel1);
			swaps++;
		}

		attempted_swaps++;
	}
}
