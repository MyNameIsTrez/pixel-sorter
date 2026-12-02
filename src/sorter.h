#pragma once

#include "args.h"

#include <cstdint>
#include <memory>
#include <vector>

// Everything a backend needs to know about the image it sorts
struct SortProblem
{
	const Args &args;
	// RGBA-like rows of l, a, b, alpha as uint16_t; a backend may move this out
	std::vector<uint16_t> pixels;
	int width;
	int height;
	// Already clamped so it isn't uselessly larger than the image
	int kernel_radius;
	int opaque_pixel_count;
	int pair_count;
	// Whether the image has pixels with an alpha of 0
	bool transparent;
};

// A sorting backend, such as the CPU one or the CUDA one
class Sorter
{
public:
	virtual ~Sorter() = default;

	// Does one batch of work, which is attempting to swap about opaque_pixel_count / 2 pairs of pixels
	virtual void step() = 0;

	// The current state of the image; a GPU backend copies it back to the host here
	virtual const std::vector<uint16_t> &get_pixels() = 0;

	// Set by a backend that has nothing left to do
	bool done = false;
	uint64_t swaps = 0;
	uint64_t attempted_swaps = 0;
};

using SorterFactory = std::unique_ptr<Sorter> (*)(SortProblem &problem, uint32_t seed);
