// The CIELAB encoding of the .npy files: [L, a, b, alpha] per pixel, as uint16 with (value + 128) * 82 for L, a and b.
// This follows scikit-image's rgb2lab and lab2rgb (sRGB, D65, 2 degrees) in double precision, and is lossless for
// all 2^24 RGB colors, which `pixel-convert --self-test` checks exhaustively.
// 82 is the lowest multiplier that makes the encoding lossless, see tools/lab_uint.py.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace lab_codec
{

static const int SIGNED_TO_UNSIGNED = 128;
static const int PRECISION_COMPENSATION = 82;

static const double XYZ_FROM_RGB[3][3] = {
	{0.412453, 0.357580, 0.180423},
	{0.212671, 0.715160, 0.072169},
	{0.019334, 0.119193, 0.950227}};
static const double WHITE[3] = {0.95047, 1.0, 1.08883};

// The inverse of XYZ_FROM_RGB, the same matrix that scikit-image calculates
inline const std::array<std::array<double, 3>, 3> &rgb_from_xyz()
{
	static const std::array<std::array<double, 3>, 3> inverse = []
	{
		const double(*m)[3] = XYZ_FROM_RGB;
		const double det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
		std::array<std::array<double, 3>, 3> r;
		r[0] = {(m[1][1] * m[2][2] - m[1][2] * m[2][1]) / det, (m[0][2] * m[2][1] - m[0][1] * m[2][2]) / det, (m[0][1] * m[1][2] - m[0][2] * m[1][1]) / det};
		r[1] = {(m[1][2] * m[2][0] - m[1][0] * m[2][2]) / det, (m[0][0] * m[2][2] - m[0][2] * m[2][0]) / det, (m[0][2] * m[1][0] - m[0][0] * m[1][2]) / det};
		r[2] = {(m[1][0] * m[2][1] - m[1][1] * m[2][0]) / det, (m[0][1] * m[2][0] - m[0][0] * m[2][1]) / det, (m[0][0] * m[1][1] - m[0][1] * m[1][0]) / det};
		return r;
	}();
	return inverse;
}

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

inline double lab_f(double t)
{
	return t > 0.008856 ? std::cbrt(t) : 7.787 * t + 16.0 / 116.0;
}

inline uint16_t to_stored(double value)
{
	const double stored = std::round((value + SIGNED_TO_UNSIGNED) * PRECISION_COMPENSATION);
	return static_cast<uint16_t>(std::clamp(stored, 0.0, 65535.0));
}

inline double from_stored(uint16_t stored)
{
	return static_cast<double>(stored) / PRECISION_COMPENSATION - SIGNED_TO_UNSIGNED;
}

// Writes l, a and b to out[0..2]
inline void encode(uint8_t r, uint8_t g, uint8_t b, uint16_t *out)
{
	const std::array<double, 256> &table = srgb_to_linear_table();
	const double lr = table[r];
	const double lg = table[g];
	const double lb = table[b];

	const double x = (XYZ_FROM_RGB[0][0] * lr + XYZ_FROM_RGB[0][1] * lg + XYZ_FROM_RGB[0][2] * lb) / WHITE[0];
	const double y = (XYZ_FROM_RGB[1][0] * lr + XYZ_FROM_RGB[1][1] * lg + XYZ_FROM_RGB[1][2] * lb) / WHITE[1];
	const double z = (XYZ_FROM_RGB[2][0] * lr + XYZ_FROM_RGB[2][1] * lg + XYZ_FROM_RGB[2][2] * lb) / WHITE[2];

	const double fx = lab_f(x);
	const double fy = lab_f(y);
	const double fz = lab_f(z);

	out[0] = to_stored(116.0 * fy - 16.0);
	out[1] = to_stored(500.0 * (fx - fy));
	out[2] = to_stored(200.0 * (fy - fz));
}

inline double inverse_lab_f(double f)
{
	return f > 0.2068966 ? f * f * f : (f - 16.0 / 116.0) / 7.787;
}

inline double linear_to_srgb(double c)
{
	c = c > 0.0031308 ? 1.055 * std::pow(c, 1.0 / 2.4) - 0.055 : c * 12.92;
	return std::clamp(c, 0.0, 1.0);
}

// Writes r, g and b to out[0..2]
inline void decode(uint16_t stored_l, uint16_t stored_a, uint16_t stored_b, uint8_t *out)
{
	const double fy = (from_stored(stored_l) + 16.0) / 116.0;
	const double fx = from_stored(stored_a) / 500.0 + fy;
	const double fz = fy - from_stored(stored_b) / 200.0;

	const double x = inverse_lab_f(fx) * WHITE[0];
	const double y = inverse_lab_f(fy) * WHITE[1];
	const double z = inverse_lab_f(fz) * WHITE[2];

	const std::array<std::array<double, 3>, 3> &m = rgb_from_xyz();
	for (int c = 0; c < 3; c++)
	{
		out[c] = static_cast<uint8_t>(std::round(linear_to_srgb(m[c][0] * x + m[c][1] * y + m[c][2] * z) * 255.0));
	}
}

} // namespace lab_codec
