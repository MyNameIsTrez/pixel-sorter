// The Oklab encoding of the .npy files: [L, a, b, 255] per pixel (the fourth value is ignored), as uint16 with (value + 0.5) * 30000 for L, a and b.
// See https://bottosson.github.io/posts/oklab/. It is lossless for all 2^24 RGB colors in double precision, which
// `pixel-convert --self-test` checks exhaustively (a multiplier of 20000 already loses 9 colors).

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace lab_codec
{

static const double OFFSET = 0.5;
static const double SCALE = 30000.0;
// Scores are in units of a hundredth of Oklab's lightness range, which is this many stored units
static const double STORED_PER_SCORE_UNIT = SCALE / 100.0;

inline const std::array<double, 256> &srgb_to_linear_table()
{
	static const std::array<double, 256> table = []
	{
		std::array<double, 256> t;
		for (int i = 0; i < 256; i++)
		{
			const double c = i / 255.0;
			t[i] = c > 0.04045 ? std::pow((c + 0.055) / 1.055, 2.4) : c / 12.92;
		}
		return t;
	}();
	return table;
}

inline uint16_t to_stored(double value)
{
	const double stored = std::round((value + OFFSET) * SCALE);
	return static_cast<uint16_t>(std::clamp(stored, 0.0, 65535.0));
}

inline double from_stored(uint16_t stored)
{
	return stored / SCALE - OFFSET;
}

// Writes l, a and b to out[0..2]
inline void encode(uint8_t r, uint8_t g, uint8_t b, uint16_t *out)
{
	const std::array<double, 256> &table = srgb_to_linear_table();
	const double lr = table[r];
	const double lg = table[g];
	const double lb = table[b];

	const double l = std::cbrt(0.4122214708 * lr + 0.5363325363 * lg + 0.0514459929 * lb);
	const double m = std::cbrt(0.2119034982 * lr + 0.6806995451 * lg + 0.1073969566 * lb);
	const double s = std::cbrt(0.0883024597 * lr + 0.2817188376 * lg + 0.6299787005 * lb);

	out[0] = to_stored(0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s);
	out[1] = to_stored(1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s);
	out[2] = to_stored(0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s);
}

inline double linear_to_srgb(double c)
{
	c = c > 0.0031308 ? 1.055 * std::pow(c, 1.0 / 2.4) - 0.055 : c * 12.92;
	return std::clamp(c, 0.0, 1.0);
}

// Writes r, g and b to out[0..2]
inline void decode(uint16_t stored_l, uint16_t stored_a, uint16_t stored_b, uint8_t *out)
{
	const double lightness = from_stored(stored_l);
	const double a = from_stored(stored_a);
	const double b = from_stored(stored_b);

	const double lc = lightness + 0.3963377774 * a + 0.2158037573 * b;
	const double mc = lightness - 0.1055613458 * a - 0.0638541728 * b;
	const double sc = lightness - 0.0894841775 * a - 1.2914855480 * b;
	const double l = lc * lc * lc;
	const double m = mc * mc * mc;
	const double s = sc * sc * sc;

	const double linear[3] = {
		4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
		-1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
		-0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s};
	for (int c = 0; c < 3; c++)
	{
		out[c] = static_cast<uint8_t>(std::round(linear_to_srgb(linear[c]) * 255.0));
	}
}

} // namespace lab_codec
