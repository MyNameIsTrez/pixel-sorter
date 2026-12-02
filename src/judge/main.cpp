// Scores how well sorted images are, so that different sorters (CPU, CUDA) can be compared fairly.
//
// The score is the mean squared CIELAB difference between every opaque pixel and the average color of the
// pixels around it in a kernel of the given radius. This is the same quantity that the sorters minimize,
// but it is calculated independently of them, with exact (non-truncated) averages.
// A lower score is better, and a score of 0 would mean every pixel exactly matches its surroundings.
//
// With --reference, it first checks that every file contains exactly the same pixels as the reference, the same
// number of times (the histogram, e.g. as many blue pixels in the output as in the input), since sorting only
// moves pixels around. This catches sorters with undefined behavior or a wrong algorithm, which a better score
// alone wouldn't.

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

static std::vector<uint64_t> get_sorted_pixels(const cnpy::NpyArray &arr)
{
	const std::vector<uint16_t> pixels = arr.as_vec<uint16_t>();
	std::vector<uint64_t> packed(pixels.size() / 4);

	for (size_t i = 0; i < packed.size(); i++)
	{
		packed[i] = static_cast<uint64_t>(pixels[i * 4]) << 48 | static_cast<uint64_t>(pixels[i * 4 + 1]) << 32 | static_cast<uint64_t>(pixels[i * 4 + 2]) << 16 | pixels[i * 4 + 3];
	}

	std::sort(packed.begin(), packed.end());
	return packed;
}

static bool has_same_histogram(const std::vector<uint64_t> &reference_sorted_pixels, const std::filesystem::path &npy_path)
{
	return get_sorted_pixels(cnpy::npy_load(npy_path)) == reference_sorted_pixels;
}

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
	const char *reference_path = nullptr;
	std::vector<const char *> paths;

	for (int i = 1; i < argc; i++)
	{
		const std::string arg = argv[i];

		if (arg == "--kernel-radius" && i + 1 < argc)
		{
			kernel_radius = std::stoi(argv[++i]);
		}
		else if (arg == "--reference" && i + 1 < argc)
		{
			reference_path = argv[++i];
		}
		else
		{
			paths.push_back(argv[i]);
		}
	}

	if (paths.empty())
	{
		std::cerr << "Usage: " << argv[0] << " [--kernel-radius KERNEL_RADIUS] [--reference REFERENCE_NPY] npy_path...\n\n"
				  << "Prints one 'npy_path,score' line per file; lower scores mean a better sorted image.\n"
				  << "Compare scores only when they were calculated with the same kernel radius (default: 100).\n"
				  << "With --reference, it fails unless every file has exactly the pixels of the reference, the same number of times.\n";
		return EXIT_FAILURE;
	}

	std::vector<uint64_t> reference_sorted_pixels;
	if (reference_path)
	{
		reference_sorted_pixels = get_sorted_pixels(cnpy::npy_load(reference_path));
	}

	std::cout << std::setprecision(10);
	for (const char *path : paths)
	{
		if (reference_path && !has_same_histogram(reference_sorted_pixels, path))
		{
			std::cerr << path << " doesn't have the same pixels as " << reference_path << ", so it isn't a sorted version of it" << std::endl;
			return EXIT_FAILURE;
		}

		std::cout << path << "," << score(path, kernel_radius) << std::endl;
	}

	return EXIT_SUCCESS;
}
