#include "score.h"

#include "common.h"
#include "cpu/cpu_sort.h"

#include <algorithm>

// tools/rgb2lab.py stores CIELAB as unsigned integers: (value + 128) * 82
static const double PRECISION_COMPENSATION = 82.0;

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
			const double difference = (pixels[i * 4 + channel] - average) / PRECISION_COMPENSATION;
			total_difference += difference * difference;
		}

		opaque_pixel_count++;
	}

	return total_difference / opaque_pixel_count;
}
