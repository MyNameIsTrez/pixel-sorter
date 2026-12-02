#pragma once

#include "args.h"

#include <chrono>
#include <csignal>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <vector>

// Set to false by Ctrl+C, so the sorting loops can stop and save their result
extern volatile sig_atomic_t running;
void sigint_handler_running(int signum);

void print_status(int saved_results, std::chrono::steady_clock::time_point &prev_now, uint64_t loops, uint64_t swaps, uint64_t prev_swaps, uint64_t attempted_swaps, uint64_t prev_attempted_swaps, double &prev_attempted_swaps_per_second, double &prev_attempted_swaps_per_swap, const std::chrono::steady_clock::time_point &start_time);

void save_result(const std::vector<uint16_t> &pixels, const std::vector<size_t> &shape, const std::filesystem::path &output_npy_path);

std::filesystem::path get_output_npy_path(
	const std::filesystem::path &output_npy_path,
	bool no_overwriting_output,
	int saved_image_leading_zero_count,
	int saved_results);

// With --no-overwriting-output, appends a "frame,seconds,attempted_swaps,npy_path" line to "<output stem>_frames.csv",
// so that the saved frames can later be plotted against time or iterations
void record_frame(const Args &args, int saved_results, double seconds, uint64_t attempted_swaps, const std::filesystem::path &npy_path);

// get_pixels is only called when it is time to save, since a GPU backend has to copy the pixels back to the host for it
void try_save(std::chrono::steady_clock::time_point &last_saved_time, const Args &args, int &saved_results, const std::function<const std::vector<uint16_t> &()> &get_pixels, const std::vector<size_t> &shape, const std::chrono::steady_clock::time_point &start_time, uint64_t attempted_swaps);

void try_print(std::chrono::steady_clock::time_point &last_printed_time, int seconds_between_prints, int &saved_results, std::chrono::steady_clock::time_point &prev_now, uint64_t &loops, uint64_t &swaps, uint64_t &prev_swaps, uint64_t &attempted_swaps, uint64_t &prev_attempted_swaps, double &prev_attempted_swaps_per_second, double &prev_attempted_swaps_per_swap, const std::chrono::steady_clock::time_point &start_time);

std::vector<int> get_normal_to_opaque_index_lut(const std::vector<uint16_t> &pixels, int pixels_size);

std::vector<float> get_neighbor_counts(int kernel_radius, int width, int height);

int get_opaque_pixel_count(const std::vector<uint16_t> &pixels, int pixels_size);
