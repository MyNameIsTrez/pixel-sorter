#include "score.h"

#include "common.h"
#include "convert/lab_codec.h"
#include "cpu/cpu_sort.h"

#include <algorithm>
#include <cmath>

// An index outside of [0, size) is mirrored back into it, with the edge pixel repeated
static int mirror(int i, int size)
{
	i %= 2 * size;
	i += i < 0 ? 2 * size : 0;
	return i < size ? i : 2 * size - 1 - i;
}

// Blurs one plane along its rows and writes it transposed, so that calling it twice blurs in both directions
static std::vector<float> blur_rows_transposed(const std::vector<float> &plane, int width, int height, const std::vector<float> &weights)
{
	const int radius = weights.size() / 2;
	std::vector<float> result(plane.size());
	std::vector<float> row(width + 2 * radius);

	for (int y = 0; y < height; y++)
	{
		for (int x = -radius; x < width + radius; x++)
		{
			row[x + radius] = plane[y * static_cast<size_t>(width) + mirror(x, width)];
		}
		for (int x = 0; x < width; x++)
		{
			float sum = 0;
			for (int k = 0; k <= 2 * radius; k++)
			{
				sum += weights[k] * row[x + k];
			}
			result[x * static_cast<size_t>(height) + y] = sum;
		}
	}

	return result;
}

static std::vector<float> gaussian_blur(const std::vector<float> &plane, int width, int height, double sigma)
{
	const int radius = std::ceil(4 * sigma);
	std::vector<float> weights(2 * radius + 1);
	double total = 0;
	for (int k = -radius; k <= radius; k++)
	{
		total += std::exp(-0.5 * k * k / (sigma * sigma));
	}
	for (int k = -radius; k <= radius; k++)
	{
		weights[k + radius] = std::exp(-0.5 * k * k / (sigma * sigma)) / total;
	}

	return blur_rows_transposed(blur_rows_transposed(plane, width, height, weights), height, width, weights);
}

double get_blur_score(const std::vector<uint16_t> &pixels, int width, int height)
{
	const size_t count = static_cast<size_t>(width) * height;
	double total = 0;

	for (int channel = 0; channel < 3; channel++)
	{
		std::vector<float> plane(count);
		for (size_t i = 0; i < count; i++)
		{
			plane[i] = pixels[i * 4 + channel] / static_cast<float>(lab_codec::STORED_PER_SCORE_UNIT);
		}

		const std::vector<float> broad = gaussian_blur(plane, width, height, 16);
		for (size_t i = 0; i < count; i++)
		{
			plane[i] -= broad[i];
		}
		const std::vector<float> seen = gaussian_blur(plane, width, height, 3);

		for (size_t i = 0; i < count; i++)
		{
			total += 0.05 * plane[i] * plane[i] + static_cast<double>(seen[i]) * seen[i];
		}
	}

	return total / count;
}

double get_score(const std::vector<uint16_t> &pixels, int width, int height, int kernel_radius)
{
	// Clamp the kernel radius like the sorters do
	kernel_radius = std::min(kernel_radius, std::max(width, height) - 1);

	std::vector<uint64_t> neighbor_totals(pixels.size());
	std::vector<uint64_t> neighbor_totals_copy(pixels.size());
	get_neighbor_totals(neighbor_totals, neighbor_totals_copy, pixels, width, height, kernel_radius);

	const std::vector<float> neighbor_counts = get_neighbor_counts(kernel_radius, width, height);

	double total_difference = 0;
	uint64_t opaque_pixel_count = 0;

	for (int i = 0; i < width * height; i++)
	{
		if (pixels[i * 4 + 3] == 0)
		{
			continue;
		}

		const double count = neighbor_counts[i];

		for (int channel = 0; channel < 3; channel++)
		{
			const double average = neighbor_totals[i * 4 + channel] / count;
			const double difference = (pixels[i * 4 + channel] - average) / lab_codec::STORED_PER_SCORE_UNIT;
			total_difference += difference * difference;
		}

		opaque_pixel_count++;
	}

	return total_difference / opaque_pixel_count;
}
