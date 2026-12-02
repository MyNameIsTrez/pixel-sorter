#pragma once

#include "sorter.h"

std::unique_ptr<Sorter> make_cuda_sorter(SortProblem &problem, uint32_t seed);
