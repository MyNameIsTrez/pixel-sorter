#include "common.h"

#include "cnpy.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>

volatile sig_atomic_t running = true;
void sigint_handler_running(int signum)
{
	(void)signum;
	running = false;
}

static std::string humanize_number(double n)
{
	std::ostringstream ss;
	ss << std::fixed << std::setprecision(1);

	if (n > -1'000 && n < 1'000)
	{
		ss << n;
		return ss.str();
	}
	else if (n > -1'000'000 && n < 1'000'000)
	{
		double d = n / 1'000.0;
		ss << d;
		return ss.str() + " thousand";
	}
	else if (n > -1'000'000'000 && n < 1'000'000'000)
	{
		double d = n / 1'000'000.0;
		ss << d;
		return ss.str() + " million";
	}

	double d = n / 1'000'000'000.0;
	ss << d;
	return ss.str() + " billion";
}

static std::string humanize_seconds(double double_seconds)
{
	uint64_t uint64_seconds = double_seconds;

	std::string returned;

	if (uint64_seconds >= 60 * 60)
	{
		uint64_t hours = uint64_seconds / 60 / 60;
		std::ostringstream ss;
		ss << std::fixed << std::setprecision(0);
		ss << hours;
		returned += ss.str() + " hour" + (hours == 1 ? "" : "s") + " and ";
	}

	if (uint64_seconds >= 60)
	{
		uint64_t minutes = (uint64_seconds / 60) % 60;
		std::ostringstream ss;
		ss << std::fixed << std::setprecision(0);
		ss << minutes;
		returned += ss.str() + " minute" + (minutes == 1 ? "" : "s") + " and ";
	}

	double_seconds = std::fmod(double_seconds, 60);
	std::ostringstream ss;
	ss << std::fixed << std::setprecision(1);
	ss << double_seconds;
	returned += ss.str() + " second" + (double_seconds == 1 ? "" : "s");

	return returned;
}

void print_status(int saved_results, std::chrono::steady_clock::time_point &prev_now, uint64_t loops, uint64_t swaps, uint64_t prev_swaps, uint64_t attempted_swaps, uint64_t prev_attempted_swaps, double &prev_attempted_swaps_per_second, double &prev_attempted_swaps_per_swap, const std::chrono::steady_clock::time_point &start_time)
{
	const auto now = std::chrono::steady_clock::now();
	const double seconds = std::chrono::duration<double>(now - start_time).count();

	double attempted_swaps_per_second = attempted_swaps / seconds;
	double attempted_swaps_per_swap = attempted_swaps / static_cast<double>(swaps);

	std::cout
		<< "Frame " << saved_results
		<< ", " << humanize_seconds(seconds)
		<< " (+" << humanize_seconds(std::chrono::duration<double>(now - prev_now).count()) << ")"
		<< ", " << humanize_number(loops) << " loops"
		<< ", " << humanize_number(swaps) << " swaps"
		<< " (+" << humanize_number(swaps - prev_swaps) << ")"
		<< ", " << humanize_number(attempted_swaps) << " attempted swaps"
		<< " (+" << humanize_number(attempted_swaps - prev_attempted_swaps) << ")"
		<< ", " << humanize_number(attempted_swaps_per_second) << " attempted swaps/second"
		<< " (+" << humanize_number(attempted_swaps_per_second - prev_attempted_swaps_per_second) << ")"
		<< ", " << humanize_number(attempted_swaps_per_swap) << " attempted swaps/swap"
		<< " (+" << humanize_number(attempted_swaps_per_swap - prev_attempted_swaps_per_swap) << ")"
		<< std::endl;

	prev_now = now;
	prev_attempted_swaps_per_second = attempted_swaps_per_second;
	prev_attempted_swaps_per_swap = attempted_swaps_per_swap;
}

void save_result(const std::vector<uint16_t> &pixels, const std::vector<size_t> &shape, const std::filesystem::path &output_npy_path)
{
	if (output_npy_path.has_parent_path())
	{
		std::filesystem::create_directories(output_npy_path.parent_path());
	}
	cnpy::npy_save(output_npy_path, pixels.data(), shape, "w");
}

std::filesystem::path get_output_npy_path(
	const std::filesystem::path &output_npy_path,
	bool no_overwriting_output,
	int saved_image_leading_zero_count,
	int saved_results)
{
	if (no_overwriting_output)
	{
		// Create the string "_0000", assuming saved_results is 0 and saved_image_leading_zero_count is 4
		std::ostringstream ss;
		ss << std::setw(saved_image_leading_zero_count) << std::setfill('0') << saved_results;
		std::string saved_results_str(ss.str());

		// Append "_0000" to the output filename's stem
		std::filesystem::path saved_filename(output_npy_path.stem().string() + "_" + saved_results_str + output_npy_path.extension().string());

		// Stitch the parent directory path back to the front
		return output_npy_path.parent_path() / saved_filename;
	}
	else
	{
		return output_npy_path;
	}
}

void record_frame(const Args &args, int saved_results, double seconds, uint64_t attempted_swaps, const std::filesystem::path &npy_path)
{
	if (!args.no_overwriting_output)
	{
		return;
	}

	const std::filesystem::path csv_path = args.output_npy_path.parent_path() / (args.output_npy_path.stem().string() + "_frames.csv");

	// The first frame starts a new file, so that old runs don't pile up in it
	std::ofstream csv(csv_path, saved_results == 0 ? std::ios::trunc : std::ios::app);
	if (saved_results == 0)
	{
		csv << "frame,seconds,attempted_swaps,npy_path\n";
	}
	csv << saved_results << "," << seconds << "," << attempted_swaps << "," << npy_path.string() << "\n";
}

void try_save(std::chrono::steady_clock::time_point &last_saved_time, const Args &args, int &saved_results, const std::function<const std::vector<uint16_t> &()> &get_pixels, const std::vector<size_t> &shape, const std::chrono::steady_clock::time_point &start_time, uint64_t attempted_swaps)
{
	const auto now = std::chrono::steady_clock::now();

	if (now > last_saved_time + std::chrono::seconds(args.seconds_between_saves))
	{
		const std::filesystem::path output_npy_path = get_output_npy_path(
			args.output_npy_path,
			args.no_overwriting_output,
			args.saved_image_leading_zero_count,
			saved_results);

		save_result(get_pixels(), shape, output_npy_path);
		record_frame(args, saved_results, std::chrono::duration<double>(now - start_time).count(), attempted_swaps, output_npy_path);
		saved_results++;

		last_saved_time = std::chrono::steady_clock::now();
	}
}

void try_print(std::chrono::steady_clock::time_point &last_printed_time, int seconds_between_prints, int &saved_results, std::chrono::steady_clock::time_point &prev_now, uint64_t &loops, uint64_t &swaps, uint64_t &prev_swaps, uint64_t &attempted_swaps, uint64_t &prev_attempted_swaps, double &prev_attempted_swaps_per_second, double &prev_attempted_swaps_per_swap, const std::chrono::steady_clock::time_point &start_time)
{
	const auto now = std::chrono::steady_clock::now();

	if (now > last_printed_time + std::chrono::seconds(seconds_between_prints))
	{
		print_status(saved_results, prev_now, loops, swaps, prev_swaps, attempted_swaps, prev_attempted_swaps, prev_attempted_swaps_per_second, prev_attempted_swaps_per_swap, start_time);

		prev_swaps = swaps;
		prev_attempted_swaps = attempted_swaps;

		last_printed_time = std::chrono::steady_clock::now();
	}
}

std::vector<int> get_normal_to_opaque_index_lut(const std::vector<uint16_t> &pixels, int pixels_size)
{
	std::vector<int> normal_to_opaque_index_lut;

	int offset = 0;
	for (int i = 3; i < pixels_size; i += 4)
	{
		uint16_t alpha = pixels[i];

		// TODO: Check that this produces the same result as sort.py's version of this code
		if (alpha != 0)
		{
			normal_to_opaque_index_lut.push_back(offset);
		}

		offset++;
	}

	return normal_to_opaque_index_lut;
}

// TODO: Profile whether it's faster to just recalculate this on the fly, rather than looking in a vector that can cause a cache miss
// Returns a vector of floats instead of ints,
// since these values will be used for float division
std::vector<float> get_neighbor_counts(int kernel_radius, int width, int height)
{
	std::vector<float> neighbor_counts(width * height, 0);

	for (int py = 0; py < height; py++)
	{
		for (int px = 0; px < width; px++)
		{
			int kernel_x_count = std::min(px, kernel_radius) + std::min(width - 1 - px, kernel_radius) + 1;
			int kernel_y_count = std::min(py, kernel_radius) + std::min(height - 1 - py, kernel_radius) + 1;

			neighbor_counts[px + py * width] += kernel_x_count * kernel_y_count;
		}
	}

	return neighbor_counts;
}

int get_opaque_pixel_count(const std::vector<uint16_t> &pixels, int pixels_size)
{
	int opaque_pixel_count = 0;
	for (int i = 3; i < pixels_size; i += 4)
	{
		if (pixels[i] != 0)
		{
			opaque_pixel_count++;
		}
	}

	// TODO: Get rid of this limitation by introducing x and y start offsets,
	// and alternating them
	if (opaque_pixel_count % 2 != 0)
	{
		std::cerr << "The program currently doesn't support images with an odd number of pixels" << std::endl;
		exit(EXIT_FAILURE);
	}

	return opaque_pixel_count;
}
