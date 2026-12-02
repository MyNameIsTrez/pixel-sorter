#pragma once

#include "sorter.h"

// The program shared by all backends: it parses the arguments, loads the input, calls
// sorter->step() until Ctrl+C is pressed, and periodically prints and saves the result
int run(int argc, char *argv[], SorterFactory make_sorter);
