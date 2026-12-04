#pragma once

#include <cstdint>
#include <filesystem>
#include <string>

class Args
{
public:
	Args(int argc, char *argv[]);

	int seconds_between_prints;
	int seconds_between_saves;
	int kernel_radius;
	bool no_overwriting_output;
	int saved_image_leading_zero_count;
	bool has_seed;
	uint32_t seed;
	int cheat_tile_size;
	bool cuda_blur;
	double cuda_blur_fraction;
	double cuda_blur_fraction_end;
	std::string cuda_swap_schedule;
	int cuda_block_pairing;
	int cuda_lightness_weight;
	bool cuda_mirror_borders;
	int cuda_passes;
	std::string cuda_radius_schedule;
	double plateau_percent;
	double plateau_seconds;
	double cuda_anneal_temperature;
	double cuda_anneal_half_life;
	uint64_t max_attempted_swaps;
	std::filesystem::path input_npy_path;
	std::filesystem::path output_npy_path;

private:
	void print_help(char *program_name);
};
