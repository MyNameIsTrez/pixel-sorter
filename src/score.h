#pragma once

#include <cstdint>
#include <vector>

// The mean squared Oklab difference (with lightness running from 0 to 100) between every opaque pixel and the exact average of the pixels around it in
// the kernel radius, which the judge and the demo report. Lower is better sorted.
double get_score(const std::vector<uint16_t> &pixels, int width, int height, int kernel_radius);

// The "blur score", which rewards dithering. With G_s a Gaussian blur of standard deviation s (mirrored edges, cut off at 4 s) and H = identity - G_16,
// which removes broad gradients, it is the mean over all pixels of the squared Oklab lengths 0.05 |H I|^2 + |G_3 H I|^2. Alpha is ignored. Lower is better.
double get_blur_score(const std::vector<uint16_t> &pixels, int width, int height);
