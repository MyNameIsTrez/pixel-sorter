// Scores how well sorted images are, so that different sorters (CPU, CUDA) can be compared fairly.
//
// The score is the mean squared CIELAB difference between every opaque pixel and the average color of the
// pixels around it in a kernel of the given radius. This is the same quantity that the sorters minimize,
// but it is calculated independently of them, with exact (non-truncated) averages.
// A lower score is better, and a score of 0 would mean every pixel exactly matches its surroundings.

#include "cnpy.h"
#include "common.h"
#include "cpu/cpu_sort.h"

#include <algorithm>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>

// rgb2lab.py stores CIELAB as unsigned integers: (value + 128) * 82
static const double PRECISION_COMPENSATION = 82.0;

static double score(const std::filesystem::path &npy_path, int kernel_radius)
{
	cnpy::NpyArray arr = cnpy::npy_load(npy_path);
	const std::vector<uint16_t> pixels = arr.as_vec<uint16_t>();

	const int height = arr.shape[0];
	const int width = arr.shape[1];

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

int main(int argc, char *argv[])
{
	int kernel_radius = 100;
	int first_path = 1;

	if (argc >= 3 && std::string(argv[1]) == "--kernel-radius")
	{
		kernel_radius = std::stoi(argv[2]);
		first_path = 3;
	}

	if (first_path >= argc)
	{
		std::cerr << "Usage: " << argv[0] << " [--kernel-radius KERNEL_RADIUS] npy_path...\n\n"
				  << "Prints one 'npy_path,score' line per file; lower scores mean a better sorted image.\n"
				  << "Compare scores only when they were calculated with the same kernel radius (default: 100).\n";
		return EXIT_FAILURE;
	}

	std::cout << std::setprecision(10);
	for (int i = first_path; i < argc; i++)
	{
		std::cout << argv[i] << "," << score(argv[i], kernel_radius) << std::endl;
	}

	return EXIT_SUCCESS;
}
