// Converts between an image and the CIELAB .npy that the sorters read and write, much faster than the Python scripts:
//
//   pixel-convert input.png output.npy    (RGBA, 8 bits per channel is what is stored; 16 bit PNGs are reduced to 8)
//   pixel-convert input.npy output.png
//   pixel-convert --all-colors output.npy (the benchmark input: all 2^24 RGB colors once, shuffled, 4096x4096)
//   pixel-convert --colors W H output.npy (a smaller image with evenly thinned colors, power of two sizes)
//   pixel-convert --self-test             (checks that all 2^24 RGB colors survive the round trip)
//
// Pixels with an alpha of 0 get LAB values of 0, as the encoding says.

#include "cnpy.h"
#include "convert/lab_codec.h"

#include <png.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace
{

// Runs body(begin, end) on all hardware threads, with the range [0, count) split into equal parts
template <typename F>
void parallel_for(size_t count, F body)
{
	const size_t thread_count = std::max<size_t>(1, std::min<size_t>(std::thread::hardware_concurrency(), 8));
	std::vector<std::thread> threads;
	for (size_t t = 0; t < thread_count; t++)
	{
		threads.emplace_back([=]
							 { body(count * t / thread_count, count * (t + 1) / thread_count); });
	}
	for (std::thread &thread : threads)
	{
		thread.join();
	}
}

struct Image
{
	int width = 0;
	int height = 0;
	std::vector<uint8_t> rgba;
};

Image read_png(const std::string &path)
{
	FILE *file = std::fopen(path.c_str(), "rb");
	if (!file)
	{
		throw std::runtime_error("Can't open " + path);
	}

	png_structp png = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
	png_infop info = png_create_info_struct(png);
	Image image;

	if (setjmp(png_jmpbuf(png)))
	{
		png_destroy_read_struct(&png, &info, nullptr);
		std::fclose(file);
		throw std::runtime_error("Can't decode " + path + " as a PNG");
	}

	png_init_io(png, file);
	png_read_info(png, info);
	image.width = png_get_image_width(png, info);
	image.height = png_get_image_height(png, info);

	// Turn every kind of PNG into 8 bit RGBA
	png_set_expand(png);
	png_set_strip_16(png);
	png_set_gray_to_rgb(png);
	png_set_add_alpha(png, 0xFF, PNG_FILLER_AFTER);
	png_set_interlace_handling(png);
	png_read_update_info(png, info);

	image.rgba.resize(static_cast<size_t>(image.width) * image.height * 4);
	std::vector<png_bytep> rows(image.height);
	for (int y = 0; y < image.height; y++)
	{
		rows[y] = image.rgba.data() + static_cast<size_t>(y) * image.width * 4;
	}
	png_read_image(png, rows.data());
	png_read_end(png, nullptr);

	png_destroy_read_struct(&png, &info, nullptr);
	std::fclose(file);
	return image;
}

void write_png(const std::string &path, const Image &image)
{
	FILE *file = std::fopen(path.c_str(), "wb");
	if (!file)
	{
		throw std::runtime_error("Can't write " + path);
	}

	png_structp png = png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
	png_infop info = png_create_info_struct(png);

	if (setjmp(png_jmpbuf(png)))
	{
		png_destroy_write_struct(&png, &info);
		std::fclose(file);
		throw std::runtime_error("Can't encode " + path + " as a PNG");
	}

	png_init_io(png, file);
	png_set_IHDR(png, info, image.width, image.height, 8, PNG_COLOR_TYPE_RGBA, PNG_INTERLACE_NONE, PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
	png_set_compression_level(png, 3);
	png_write_info(png, info);

	for (int y = 0; y < image.height; y++)
	{
		png_write_row(png, const_cast<png_bytep>(image.rgba.data() + static_cast<size_t>(y) * image.width * 4));
	}
	png_write_end(png, nullptr);

	png_destroy_write_struct(&png, &info);
	std::fclose(file);
}

void make_parent_directory(const std::string &path)
{
	const std::filesystem::path parent = std::filesystem::path(path).parent_path();
	if (!parent.empty())
	{
		std::filesystem::create_directories(parent);
	}
}

void png_to_npy(const std::string &input, const std::string &output)
{
	const Image image = read_png(input);
	const size_t pixel_count = static_cast<size_t>(image.width) * image.height;
	std::vector<uint16_t> lab(pixel_count * 4);

	parallel_for(pixel_count, [&](size_t begin, size_t end)
				 {
		for (size_t i = begin; i < end; i++)
		{
			const uint8_t *rgba = &image.rgba[i * 4];
			uint16_t *out = &lab[i * 4];
			if (rgba[3] == 0)
			{
				out[0] = out[1] = out[2] = out[3] = 0;
				continue;
			}
			lab_codec::encode(rgba[0], rgba[1], rgba[2], out);
			out[3] = rgba[3];
		} });

	make_parent_directory(output);
	cnpy::npy_save(output, lab.data(), std::vector<size_t>{static_cast<size_t>(image.height), static_cast<size_t>(image.width), 4}, "w");
}

void npy_to_png(const std::string &input, const std::string &output)
{
	const cnpy::NpyArray array = cnpy::npy_load(input);
	if (array.shape.size() != 3 || array.shape[2] != 4 || array.word_size != sizeof(uint16_t))
	{
		throw std::runtime_error(input + " isn't a height x width x 4 uint16 array");
	}

	Image image;
	image.height = static_cast<int>(array.shape[0]);
	image.width = static_cast<int>(array.shape[1]);
	const size_t pixel_count = static_cast<size_t>(image.width) * image.height;
	image.rgba.resize(pixel_count * 4);
	const uint16_t *lab = array.data<uint16_t>();

	parallel_for(pixel_count, [&](size_t begin, size_t end)
				 {
		for (size_t i = begin; i < end; i++)
		{
			uint8_t *out = &image.rgba[i * 4];
			if (lab[i * 4 + 3] == 0)
			{
				out[0] = out[1] = out[2] = out[3] = 0;
				continue;
			}
			lab_codec::decode(lab[i * 4], lab[i * 4 + 1], lab[i * 4 + 2], out);
			out[3] = static_cast<uint8_t>(lab[i * 4 + 3]);
		} });

	make_parent_directory(output);
	write_png(output, image);
}

// An image with evenly spread RGB colors, each exactly once, in a random but always identical order. A 4096x4096 image
// holds all 2^24 colors. The dimensions must be powers of two, and smaller images drop the finest bits of green, red and
// blue in turn, with the remaining levels stretched to 0..255.
void write_colors(const std::string &output, uint32_t width, uint32_t height)
{
	if (width == 0 || height == 0 || (width & (width - 1)) != 0 || (height & (height - 1)) != 0 || static_cast<uint64_t>(width) * height > 1u << 24)
	{
		throw std::runtime_error("the width and height must be powers of two, with at most 2^24 pixels");
	}
	const int bits = __builtin_ctz(width) + __builtin_ctz(height);
	const uint32_t green_levels = 1u << ((bits + 2) / 3);
	const uint32_t red_levels = 1u << ((bits + 1) / 3);
	const uint32_t blue_levels = 1u << (bits / 3);
	const auto stretch = [](uint32_t level, uint32_t levels)
	{
		return levels == 1 ? 0u : (level * 255 + (levels - 1) / 2) / (levels - 1);
	};

	std::vector<uint32_t> colors;
	for (uint32_t red = 0; red < red_levels; red++)
	{
		for (uint32_t green = 0; green < green_levels; green++)
		{
			for (uint32_t blue = 0; blue < blue_levels; blue++)
			{
				colors.push_back(stretch(red, red_levels) << 16 | stretch(green, green_levels) << 8 | stretch(blue, blue_levels));
			}
		}
	}
	const uint32_t color_count = static_cast<uint32_t>(colors.size());

	// A Fisher-Yates shuffle written out, since std::shuffle differs between standard libraries
	std::mt19937_64 rng(1);
	for (uint32_t i = color_count - 1; i > 0; i--)
	{
		std::swap(colors[i], colors[rng() % (i + 1)]);
	}

	std::vector<uint16_t> lab(static_cast<size_t>(color_count) * 4);
	parallel_for(color_count, [&](size_t begin, size_t end)
				 {
		for (size_t i = begin; i < end; i++)
		{
			const uint32_t color = colors[i];
			lab_codec::encode(static_cast<uint8_t>(color >> 16), static_cast<uint8_t>(color >> 8), static_cast<uint8_t>(color), &lab[i * 4]);
			lab[i * 4 + 3] = 255;
		} });

	make_parent_directory(output);
	cnpy::npy_save(output, lab.data(), std::vector<size_t>{height, width, 4}, "w");
}

int self_test()
{
	std::atomic<uint64_t> mismatches{0};
	std::atomic<uint64_t> first_mismatch{UINT64_MAX};

	parallel_for(1u << 24, [&](size_t begin, size_t end)
				 {
		for (size_t color = begin; color < end; color++)
		{
			const uint8_t rgb[3] = {static_cast<uint8_t>(color >> 16), static_cast<uint8_t>(color >> 8), static_cast<uint8_t>(color)};
			uint16_t lab[3];
			uint8_t back[3];
			lab_codec::encode(rgb[0], rgb[1], rgb[2], lab);
			lab_codec::decode(lab[0], lab[1], lab[2], back);
			if (std::memcmp(rgb, back, 3) != 0)
			{
				mismatches++;
				uint64_t expected = UINT64_MAX;
				first_mismatch.compare_exchange_strong(expected, color);
			}
		} });

	if (mismatches == 0)
	{
		std::cout << "All 16777216 RGB colors survive the round trip" << std::endl;
		return 0;
	}

	const uint64_t c = first_mismatch;
	std::cout << mismatches << " of 16777216 RGB colors don't survive the round trip, for example (" << (c >> 16) << ", " << ((c >> 8) & 255) << ", " << (c & 255) << ")" << std::endl;
	return 1;
}

bool has_extension(const std::string &path, const std::string &extension)
{
	return std::filesystem::path(path).extension() == extension;
}

} // namespace

int main(int argc, char *argv[])
{
	try
	{
		if (argc == 2 && std::string(argv[1]) == "--self-test")
		{
			return self_test();
		}

		if (argc == 3 && std::string(argv[1]) == "--all-colors")
		{
			write_colors(argv[2], 4096, 4096);
			return 0;
		}

		if (argc == 5 && std::string(argv[1]) == "--colors")
		{
			write_colors(argv[4], static_cast<uint32_t>(std::stoul(argv[2])), static_cast<uint32_t>(std::stoul(argv[3])));
			return 0;
		}

		if (argc == 3 && has_extension(argv[1], ".png") && has_extension(argv[2], ".npy"))
		{
			png_to_npy(argv[1], argv[2]);
			return 0;
		}

		if (argc == 3 && has_extension(argv[1], ".npy") && has_extension(argv[2], ".png"))
		{
			npy_to_png(argv[1], argv[2]);
			return 0;
		}
	}
	catch (const std::exception &e)
	{
		std::cerr << "Error: " << e.what() << std::endl;
		return 1;
	}

	std::cerr << "Usage: pixel-convert input.png output.npy\n"
				 "       pixel-convert input.npy output.png\n"
				 "       pixel-convert --all-colors output.npy\n"
				 "       pixel-convert --colors width height output.npy\n"
				 "       pixel-convert --self-test\n";
	return 1;
}
