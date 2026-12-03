#pragma once

#include "sorter.h"

// Lowers the blur score (see score.h) instead of the one with a kernel radius
std::unique_ptr<Sorter> make_blur_sorter(SortProblem &problem, uint32_t seed);
