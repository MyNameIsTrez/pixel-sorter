#pragma once

#include <cstdint>
#include <vector>

// The mean squared Oklab difference (with lightness running from 0 to 100) between every opaque pixel and the exact average of the pixels around it in
// the kernel radius, which the judge and the demo report. Lower is better sorted.
double get_score(const std::vector<uint16_t> &pixels, int width, int height, int kernel_radius);
