// Scores how well sorted images are, so that different sorters (CPU, CUDA) can be compared fairly.
//
// The score is the mean squared Oklab difference between every opaque pixel and the average color of the
// pixels around it in a kernel of the given radius. This is the same quantity that the sorters minimize,
// but it is calculated independently of them, with exact (non-truncated) averages.
// With --blur it reports the blur score instead, described in score.h.
//
// A lower score is better, and a score of 0 would mean every pixel exactly matches its surroundings.
//
// With --reference, it first checks that every file contains exactly the same pixels as the reference, the same
// number of times (the histogram, e.g. as many blue pixels in the output as in the input), since sorting only
// moves pixels around. It also requires the reference's shape and the same alpha at every position, since a
// 1 pixel high image of the same pixels would score far better than any real sort. This catches sorters with undefined behavior or a wrong algorithm, which a better score
// alone wouldn't.

#include "cnpy.h"
#include "common.h"
#include "score.h"

#include <algorithm>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>

struct Image
{
	std::vector<size_t> shape;
	std::vector<uint16_t> alphas;
	std::vector<uint64_t> sorted_pixels;
};

static Image load_image(const std::filesystem::path &npy_path)
{
	const cnpy::NpyArray arr = cnpy::npy_load(npy_path);
	const std::vector<uint16_t> pixels = arr.as_vec<uint16_t>();
	Image image{arr.shape, std::vector<uint16_t>(pixels.size() / 4), std::vector<uint64_t>(pixels.size() / 4)};

	for (size_t i = 0; i < image.sorted_pixels.size(); i++)
	{
		image.alphas[i] = pixels[i * 4 + 3];
		image.sorted_pixels[i] = static_cast<uint64_t>(pixels[i * 4]) << 48 | static_cast<uint64_t>(pixels[i * 4 + 1]) << 32 | static_cast<uint64_t>(pixels[i * 4 + 2]) << 16 | pixels[i * 4 + 3];
	}

	std::sort(image.sorted_pixels.begin(), image.sorted_pixels.end());
	return image;
}

// Returns why the file isn't a sorted version of the reference, or nullptr if it is one
static const char *get_difference(const Image &reference, const std::filesystem::path &npy_path)
{
	const Image image = load_image(npy_path);
	if (image.shape != reference.shape)
	{
		return "shape";
	}
	if (image.alphas != reference.alphas)
	{
		return "alpha positions";
	}
	if (image.sorted_pixels != reference.sorted_pixels)
	{
		return "pixels";
	}
	return nullptr;
}

static double score(const std::filesystem::path &npy_path, int kernel_radius, bool blur)
{
	cnpy::NpyArray arr = cnpy::npy_load(npy_path);
	if (blur)
	{
		return get_blur_score(arr.as_vec<uint16_t>(), arr.shape[1], arr.shape[0]);
	}
	return get_score(arr.as_vec<uint16_t>(), arr.shape[1], arr.shape[0], kernel_radius);
}

int main(int argc, char *argv[])
{
	int kernel_radius = 128;
	bool blur = false;
	const char *reference_path = nullptr;
	std::vector<const char *> paths;

	for (int i = 1; i < argc; i++)
	{
		const std::string arg = argv[i];

		if (arg == "--kernel-radius" && i + 1 < argc)
		{
			kernel_radius = std::stoi(argv[++i]);
		}
		else if (arg == "--blur")
		{
			blur = true;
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
		std::cerr << "Usage: " << argv[0] << " [--kernel-radius KERNEL_RADIUS | --blur] [--reference REFERENCE_NPY] npy_path...\n\n"
				  << "Prints one 'npy_path,score' line per file; lower scores mean a better sorted image.\n"
				  << "Compare scores only when they were calculated with the same kernel radius (default: 128).\n"
				  << "With --blur, it prints the blur score instead (see score.h), which has no radius.\n"
				  << "With --reference, it fails unless every file has the reference's shape, alpha positions and pixels, the same number of times.\n";
		return EXIT_FAILURE;
	}

	Image reference;
	if (reference_path)
	{
		reference = load_image(reference_path);
	}

	std::cout << std::setprecision(10);
	for (const char *path : paths)
	{
		const char *difference = reference_path ? get_difference(reference, path) : nullptr;
		if (difference)
		{
			std::cerr << path << " doesn't have the same " << difference << " as " << reference_path << ", so it isn't a sorted version of it" << std::endl;
			return EXIT_FAILURE;
		}

		std::cout << path << "," << score(path, kernel_radius, blur) << std::endl;
	}

	return EXIT_SUCCESS;
}
