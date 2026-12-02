#pragma once

#include <cstdint>
#include <filesystem>

class Args
{
public:
	Args(int argc, char *argv[]);

	int seconds_between_prints;
	int seconds_between_saves;
	int kernel_radius;
	bool no_overwriting_output;
	int saved_image_leading_zero_count;
	double sort_minority_threshold;
	bool has_seed;
	uint32_t seed;
	std::filesystem::path input_npy_path;
	std::filesystem::path output_npy_path;

private:
	void print_help(char *program_name);
};
