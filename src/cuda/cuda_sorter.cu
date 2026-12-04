// The CUDA backend. Every step does the following on the GPU:
//
// 1. Every thread takes a pair of pixels, and swaps them if that puts both of them closer to the average
//    color of their neighbors. The pairs are the consecutive elements of a random permutation of all of
//    the pixels, so no two threads ever touch the same pixel. The averages come from the previous step,
//    just like the CPU backend's sort_majority(), which has the same trade-off of being slightly stale.
// 2. The neighbor totals are recalculated with a horizontal and a vertical sliding-window pass.

#include "convert/lab_codec.h"
#include "cuda/blur_sorter.h"
#include "cuda/common.cuh"
#include "cuda/cuda_sorter.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cub/block/block_scan.cuh>
#include <cmath>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <random>
#include <sstream>
#include <string>

static const int BLOCK_SIZE = 256;
// Enough threads in the passes to keep the GPU busy, even on images with few rows or columns
static const int PASS_TARGET_THREADS = 1 << 16;
// Short chunks give small images more threads, but each chunk first adds up a whole window of 2 * radius + 1 rows
static const int PASS_MIN_CHUNK = 16;
static const int PASS_MIN_CHUNK_RADIUS_DIVISOR = 4;

// The default swap schedules (see --cuda-swap-schedule and RESEARCH.md). The first swaps decide the large scale layout of
// a greedy sort, so the neighbor totals have to be freshest then, and later staleness costs nothing. Annealing has to
// have cooled before staleness is free.
static const char *const GREEDY_SWAP_SCHEDULE = "0:0.0625,1:0.25,3:1,30:16";
static const char *const ANNEALING_SWAP_SCHEDULE = "0:1,30:1,6h:16";

// The index inside [0, size) whose pixel stands in for i, mirroring the image at its edges; i is at most size outside of it
__device__ __forceinline__ int mirrored_index(int i, int size)
{
	const int mirrored = i < 0 ? -1 - i : i >= size ? 2 * size - 1 - i : i;
	// The row pass also loads pixels further out, which only end up in sums that no output uses
	return max(0, min(size - 1, mirrored));
}

// With mirrored borders every window is full, otherwise it is clipped at the edges
__device__ __forceinline__ int neighbor_count(int x, int y, int width, int height, int kernel_radius, bool mirror)
{
	if (mirror)
	{
		return (2 * kernel_radius + 1) * (2 * kernel_radius + 1);
	}
	return (min(x, kernel_radius) + min(width - 1 - x, kernel_radius) + 1) * (min(y, kernel_radius) + min(height - 1 - y, kernel_radius) + 1);
}

struct Lab
{
	int l;
	int a;
	int b;
};

// The horizontal sums and the neighbor totals are stored in 64 bits instead of 128: three 21 bit fields, each the
// sum divided by 2^shift (rounded down), which loses a small fraction of a color unit once averaged over the neighbors
__device__ __forceinline__ uint2 pack_sums(uint32_t l, uint32_t a, uint32_t b, int shift)
{
	const unsigned long long packed = static_cast<unsigned long long>(l >> shift) | (static_cast<unsigned long long>(a >> shift) << 21) | (static_cast<unsigned long long>(b >> shift) << 42);
	return make_uint2(static_cast<uint32_t>(packed), static_cast<uint32_t>(packed >> 32));
}

__device__ __forceinline__ uint3 unpack_sums(uint2 packed)
{
	const unsigned long long p = static_cast<unsigned long long>(packed.x) | (static_cast<unsigned long long>(packed.y) << 32);
	const uint32_t mask = (1u << 21) - 1;
	return make_uint3(static_cast<uint32_t>(p) & mask, static_cast<uint32_t>(p >> 21) & mask, static_cast<uint32_t>(p >> 42) & mask);
}

__device__ __forceinline__ Lab get_neighbor_average(uint2 packed, int count, int shift)
{
	// The totals are the real ones divided by 2^shift, see pack_sums()
	const uint3 total = unpack_sums(packed);
	const float scale = static_cast<float>(1u << shift);
	const float c = static_cast<float>(count);
	return {static_cast<uint16_t>(static_cast<float>(total.x) * scale / c),
			static_cast<uint16_t>(static_cast<float>(total.y) * scale / c),
			static_cast<uint16_t>(static_cast<float>(total.z) * scale / c)};
}

// Integers are exact here, unlike floats, and make the same decisions as the CPU backend's doubles
__device__ __forceinline__ long long get_color_difference(ushort4 pixel, Lab other, int lightness_weight)
{
	const long long l = static_cast<int>(pixel.x) - other.l;
	const long long a = static_cast<int>(pixel.y) - other.a;
	const long long b = static_cast<int>(pixel.z) - other.b;
	return lightness_weight * l * l + a * a + b * b;
}

// The neighbor totals and the pixel of a position are in one 16 byte record, so the swap kernel needs one scattered
// load per pixel instead of two, and the vertical pass writes as few bytes as possible
struct __align__(16) Record
{
	uint2 totals;
	ushort4 pixel;
};

__global__ void swap_kernel(ushort4 *pixels, const Record *records, const int *normal_to_opaque_index_lut, Permutation perm, int pair_count, int width, int height, int kernel_radius, int shift, int tile_size, int block_pairing, int opaque_count, float temperature, int lightness_weight, bool mirror, Record *records_to_update, unsigned long long *swaps)
{
	const int thread = blockIdx.x * blockDim.x + threadIdx.x;
	bool swapped = false;

	bool valid = thread < pair_count;
	uint32_t i1 = 0;
	uint32_t i2 = 1;

	if (valid && tile_size > 0)
	{
		// The cheat mode: the pairs are the consecutive elements of a permutation of the tile they are in
		const int pairs_per_tile = tile_size * tile_size / 2;
		const int tile = thread / pairs_per_tile;
		const int tiles_x = (width + tile_size - 1) / tile_size;
		const uint32_t local1 = permute(perm, 2 * (thread % pairs_per_tile), tile);
		const uint32_t local2 = permute(perm, 2 * (thread % pairs_per_tile) + 1, tile);
		const int x1 = (tile % tiles_x) * tile_size + local1 % tile_size;
		const int y1 = (tile / tiles_x) * tile_size + local1 / tile_size;
		const int x2 = (tile % tiles_x) * tile_size + local2 % tile_size;
		const int y2 = (tile / tiles_x) * tile_size + local2 / tile_size;
		// The tiles on the right and bottom edges can stick out of the image
		valid = x1 < width && y1 < height && x2 < width && y2 < height;
		i1 = y1 * width + x1;
		i2 = y2 * width + x2;
	}
	else if (valid && block_pairing)
	{
		// Runs of block_pairing (a power of two) consecutive pixels are paired up through the permutation, and the
		// pixels of the second run are rotated by a random amount. Every pair of pixels in different runs is equally
		// likely, but the loads fill whole memory sectors instead of one pixel per sector.
		const uint32_t run = block_pairing;
		const uint32_t pair = thread / run;
		const uint32_t lane = thread % run;
		const uint32_t rotation = mix(perm.keys[0] ^ pair) & (run - 1);
		i1 = permute(perm, 2 * pair) * run + lane;
		i2 = permute(perm, 2 * pair + 1) * run + ((lane + rotation) & (run - 1));
		// The last run can stick out
		valid = i1 < static_cast<uint32_t>(opaque_count) && i2 < static_cast<uint32_t>(opaque_count);
		if (valid && normal_to_opaque_index_lut)
		{
			i1 = normal_to_opaque_index_lut[i1];
			i2 = normal_to_opaque_index_lut[i2];
		}
	}
	else if (valid)
	{
		i1 = permute(perm, 2 * thread);
		i2 = permute(perm, 2 * thread + 1);

		if (normal_to_opaque_index_lut)
		{
			i1 = normal_to_opaque_index_lut[i1];
			i2 = normal_to_opaque_index_lut[i2];
		}
	}

	if (valid)
	{

		const Record record1 = records[i1];
		const Record record2 = records[i2];
		const ushort4 pixel1 = record1.pixel;
		const ushort4 pixel2 = record2.pixel;

		const Lab average1 = get_neighbor_average(record1.totals, neighbor_count(i1 % width, i1 / width, width, height, kernel_radius, mirror), shift);
		const Lab average2 = get_neighbor_average(record2.totals, neighbor_count(i2 % width, i2 / width, width, height, kernel_radius, mirror), shift);

		const long long score_difference =
			-get_color_difference(pixel1, average1, lightness_weight) + get_color_difference(pixel2, average1, lightness_weight) +
			-get_color_difference(pixel2, average2, lightness_weight) + get_color_difference(pixel1, average2, lightness_weight);

		// With a temperature, a worse swap is accepted with probability exp(-difference / temperature)
		float threshold = 0.0f;
		if (temperature > 0.0f)
		{
			const float u = (mix(perm.keys[3] ^ (static_cast<uint32_t>(thread) * 0x9e3779b1U)) >> 8) * (1.0f / 16777216.0f) + (0.5f / 16777216.0f);
			threshold = -temperature * __logf(u);
		}
		if (static_cast<float>(score_difference) < threshold)
		{
			// Like on the CPU, the alpha stays with the position
			pixels[i1] = make_ushort4(pixel2.x, pixel2.y, pixel2.z, pixel1.w);
			pixels[i2] = make_ushort4(pixel1.x, pixel1.y, pixel1.z, pixel2.w);
			swapped = true;

			// Later passes read their colors from the records, which would otherwise duplicate and lose pixels
			if (records_to_update)
			{
				records_to_update[i1].pixel = make_ushort4(pixel2.x, pixel2.y, pixel2.z, pixel1.w);
				records_to_update[i2].pixel = make_ushort4(pixel1.x, pixel1.y, pixel1.z, pixel2.w);
			}
		}
	}

	// Count the swaps per warp, so there is one atomic per 32 threads
	const unsigned warp_swaps = __ballot_sync(0xffffffffu, swapped);
	if ((threadIdx.x & 31) == 0 && warp_swaps != 0)
	{
		atomicAdd(swaps, static_cast<unsigned long long>(__popc(warp_swaps)));
	}
}

// The sum over the opaque pixels of the squared color difference with the neighbor average, which is what the swaps
// lower; it is only used to notice when the sorter stopped improving
__global__ void score_kernel(const Record *records, int width, int height, int kernel_radius, int shift, int lightness_weight, bool mirror, unsigned long long *sum)
{
	const int threads = gridDim.x * blockDim.x;
	const int pixel_count = width * height;
	unsigned long long local = 0;
	for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < pixel_count; i += threads)
	{
		const Record record = records[i];
		if (record.pixel.w != 0)
		{
			local += get_color_difference(record.pixel, get_neighbor_average(record.totals, neighbor_count(i % width, i / width, width, height, kernel_radius, mirror), shift), lightness_weight);
		}
	}
	atomicAdd(sum, local);
}

// One block computes the window sums of a stretch of one row, from a prefix sum of the pixels it loads coalesced
// into shared memory. Every thread owns 8 consecutive pixels, and the shared memory is padded by one slot per 8 so
// that those accesses don't hit the same banks.
// Experiment: the averages as an image, so that a second pair of passes gives a tent shaped neighborhood
__global__ void average_kernel(const Record *records, ushort4 *out, int width, int height, int kernel_radius, int shift, bool mirror)
{
	const int pixel_count = width * height;
	for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < pixel_count; i += gridDim.x * blockDim.x)
	{
		const Lab average = get_neighbor_average(records[i].totals, neighbor_count(i % width, i / width, width, height, kernel_radius, mirror), shift);
		out[i] = make_ushort4(average.l, average.a, average.b, records[i].pixel.w);
	}
}

static const int SCAN_THREADS = 256;
static const int SCAN_ITEMS = 8;
static const int SCAN_WINDOW = SCAN_THREADS * SCAN_ITEMS;
static const int SCAN_SLOTS = SCAN_WINDOW + SCAN_WINDOW / SCAN_ITEMS;

__global__ void __launch_bounds__(SCAN_THREADS) horizontal_pass(const ushort4 *pixels, uint2 *out, int width, int kernel_radius, int shift, bool mirror)
{
	__shared__ union
	{
		ushort4 pixels[SCAN_SLOTS];
		struct
		{
			uint32_t l[SCAN_SLOTS];
			uint32_t a[SCAN_SLOTS];
			uint32_t b[SCAN_SLOTS];
		} prefix;
	} shared;
	__shared__ typename cub::BlockScan<uint32_t, SCAN_THREADS>::TempStorage scan_storage;

	const int row = blockIdx.y;
	const int outputs = SCAN_WINDOW - 2 * kernel_radius;
	const int first_output = blockIdx.x * outputs;
	const ushort4 *in_row = pixels + static_cast<size_t>(row) * width;

	// The window holds the pixels from kernel_radius before the first output to kernel_radius after the last one
	for (int j = threadIdx.x; j < SCAN_WINDOW; j += SCAN_THREADS)
	{
		const int x = first_output - kernel_radius + j;
		shared.pixels[j + j / SCAN_ITEMS] = mirror ? in_row[mirrored_index(x, width)] : (x >= 0 && x < width) ? in_row[x] : make_ushort4(0, 0, 0, 0);
	}
	__syncthreads();

	uint32_t l[SCAN_ITEMS];
	uint32_t a[SCAN_ITEMS];
	uint32_t b[SCAN_ITEMS];
	uint32_t total_l = 0;
	uint32_t total_a = 0;
	uint32_t total_b = 0;
	for (int i = 0; i < SCAN_ITEMS; i++)
	{
		const ushort4 p = shared.pixels[threadIdx.x * (SCAN_ITEMS + 1) + i];
		total_l += p.x;
		total_a += p.y;
		total_b += p.z;
		l[i] = total_l;
		a[i] = total_a;
		b[i] = total_b;
	}
	__syncthreads();

	uint32_t offset_l;
	uint32_t offset_a;
	uint32_t offset_b;
	cub::BlockScan<uint32_t, SCAN_THREADS>(scan_storage).ExclusiveSum(total_l, offset_l);
	__syncthreads();
	cub::BlockScan<uint32_t, SCAN_THREADS>(scan_storage).ExclusiveSum(total_a, offset_a);
	__syncthreads();
	cub::BlockScan<uint32_t, SCAN_THREADS>(scan_storage).ExclusiveSum(total_b, offset_b);

	for (int i = 0; i < SCAN_ITEMS; i++)
	{
		const int slot = threadIdx.x * (SCAN_ITEMS + 1) + i;
		shared.prefix.l[slot] = l[i] + offset_l;
		shared.prefix.a[slot] = a[i] + offset_a;
		shared.prefix.b[slot] = b[i] + offset_b;
	}
	__syncthreads();

	// The sum for output k is the prefix up to its last pixel minus the prefix before its first pixel
	for (int k = threadIdx.x; k < outputs; k += SCAN_THREADS)
	{
		const int x = first_output + k;
		if (x >= width)
		{
			break;
		}

		const int last = k + 2 * kernel_radius;
		const int last_slot = last + last / SCAN_ITEMS;
		const int before_slot = (k - 1) + (k - 1) / SCAN_ITEMS;
		const bool has_before = k > 0;
		out[static_cast<size_t>(row) * width + x] = pack_sums(
			shared.prefix.l[last_slot] - (has_before ? shared.prefix.l[before_slot] : 0),
			shared.prefix.a[last_slot] - (has_before ? shared.prefix.a[before_slot] : 0),
			shared.prefix.b[last_slot] - (has_before ? shared.prefix.b[before_slot] : 0), shift);
	}
}

// Every thread slides a window along a chunk of a column. Neighboring threads are on neighboring columns, so the loads are coalesced.
__global__ void vertical_pass(const uint2 *in, const ushort4 *pixels, Record *out, int width, int height, int kernel_radius, int chunk, int total_shift, bool mirror)
{
	const int thread = blockIdx.x * blockDim.x + threadIdx.x;
	const int chunks_per_column = (height + chunk - 1) / chunk;
	if (thread >= width * chunks_per_column)
	{
		return;
	}

	const int column = thread % width;
	const int y_start = (thread / width) * chunk;
	const int y_end = min(y_start + chunk, height);

	uint32_t l = 0;
	uint32_t a = 0;
	uint32_t b = 0;
	const int first = mirror ? y_start - kernel_radius : max(0, y_start - kernel_radius);
	const int last = mirror ? y_start + kernel_radius : min(height - 1, y_start + kernel_radius);
	for (int y = first; y <= last; y++)
	{
		const uint3 p = unpack_sums(in[static_cast<size_t>(mirrored_index(y, height)) * width + column]);
		l += p.x;
		a += p.y;
		b += p.z;
	}

	for (int y = y_start; y < y_end; y++)
	{
		Record record;
		record.totals = pack_sums(l, a, b, total_shift);
		record.pixel = pixels[static_cast<size_t>(y) * width + column];
		out[static_cast<size_t>(y) * width + column] = record;

		if (mirror || y + 1 + kernel_radius < height)
		{
			const uint3 p = unpack_sums(in[static_cast<size_t>(mirrored_index(y + 1 + kernel_radius, height)) * width + column]);
			l += p.x;
			a += p.y;
			b += p.z;
		}
		if (mirror || y - kernel_radius >= 0)
		{
			const uint3 p = unpack_sums(in[static_cast<size_t>(mirrored_index(y - kernel_radius, height)) * width + column]);
			l -= p.x;
			a -= p.y;
			b -= p.z;
		}
	}
}

static int get_chunk(int length, int lines, int kernel_radius)
{
	const int chunks_wanted = std::max(1, (PASS_TARGET_THREADS + lines - 1) / lines);
	const int min_chunk = std::max(PASS_MIN_CHUNK, kernel_radius / PASS_MIN_CHUNK_RADIUS_DIVISOR);
	return std::max(min_chunk, (length + chunks_wanted - 1) / chunks_wanted);
}

static int get_block_count(int thread_count)
{
	return (thread_count + BLOCK_SIZE - 1) / BLOCK_SIZE;
}

class CudaSorter : public Sorter
{
public:
	CudaSorter(SortProblem &problem, uint32_t seed)
		: anneal_temperature(problem.args.cuda_anneal_temperature),
		  anneal_half_life(problem.args.cuda_anneal_half_life),
		  host_pixels(std::move(problem.pixels)),
		  width(problem.width),
		  height(problem.height),
		  kernel_radius(problem.kernel_radius),
		  pair_count(problem.pair_count),
		  opaque_pixel_count(problem.opaque_pixel_count),
		  tile_size(problem.args.cheat_tile_size),
		  block_pairing(problem.args.cuda_block_pairing),
		  lightness_weight(problem.args.cuda_lightness_weight),
		  mirror_borders(problem.args.cuda_mirror_borders),
		  rng(seed)
	{
		// The schedule's radii replace the kernel radius
		std::stringstream radii(problem.args.cuda_radius_schedule);
		for (std::string radius; std::getline(radii, radius, ',');)
		{
			schedule.push_back(std::min(std::stoi(radius), std::max(width, height) - 1));
		}
		if (!schedule.empty())
		{
			// The largest one has to fit
			kernel_radius = *std::max_element(schedule.begin(), schedule.end());
		}
		plateau_percent = problem.args.plateau_percent;
		plateau_seconds = problem.args.plateau_seconds;
		check_totals_fit_in_32_bits();
		if (!schedule.empty())
		{
			kernel_radius = schedule.front();
		}

		if (lightness_weight < 1 || lightness_weight > 1024)
		{
			std::cerr << "--cuda-lightness-weight needs a whole number from 1 to 1024" << std::endl;
			exit(EXIT_FAILURE);
		}

		if (block_pairing && (block_pairing < 2 || block_pairing > 32 || (block_pairing & (block_pairing - 1)) != 0))
		{
			std::cerr << "--cuda-block-pairing needs 0 or a power of two from 2 to 32" << std::endl;
			exit(EXIT_FAILURE);
		}

		if (block_pairing)
		{
			// Whole runs of 32 pixels are paired, so an odd last run is left out of the step, which a different permutation includes the next time
			pair_count = ((opaque_pixel_count + block_pairing - 1) / block_pairing / 2) * block_pairing;
		}

		if (tile_size > 0)
		{
			if (problem.transparent || tile_size % 2 != 0)
			{
				std::cerr << "--cheat-tile-size needs an even size and an image without transparency" << std::endl;
				exit(EXIT_FAILURE);
			}
			const int tiles = ((width + tile_size - 1) / tile_size) * ((height + tile_size - 1) / tile_size);
			pair_count = tiles * (tile_size * tile_size / 2);
			std::cout << "CHEAT MODE: only swapping pixels within " << tile_size << "x" << tile_size << " tiles" << std::endl;
		}

		read_swap_schedule(problem.args.cuda_swap_schedule);

		const size_t pixel_count = static_cast<size_t>(width) * height;

		int device = 0;
		cudaDeviceProp properties;
		CUDA_CHECK(cudaGetDevice(&device));
		CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
		std::cout << "Using " << properties.name << std::endl;

		CUDA_CHECK(cudaMalloc(&d_pixels, pixel_count * sizeof(ushort4)));
		CUDA_CHECK(cudaMalloc(&d_neighbor_totals, pixel_count * sizeof(Record)));
		CUDA_CHECK(cudaMalloc(&d_totals_scratch, pixel_count * sizeof(uint2)));
		CUDA_CHECK(cudaMalloc(&d_averages, pixel_count * sizeof(ushort4)));
		CUDA_CHECK(cudaMalloc(&d_swaps, sizeof(unsigned long long)));
		CUDA_CHECK(cudaMemset(d_swaps, 0, sizeof(unsigned long long)));
		CUDA_CHECK(cudaMalloc(&d_score, sizeof(unsigned long long)));
		CUDA_CHECK(cudaMemcpy(d_pixels, host_pixels.data(), pixel_count * sizeof(ushort4), cudaMemcpyHostToDevice));

		if (problem.transparent)
		{
			std::cout << "Calculating normal_to_opaque_index_lut" << std::endl;
			std::vector<int> lut;
			for (size_t i = 0; i < pixel_count; i++)
			{
				if (host_pixels[i * 4 + 3] != 0)
				{
					lut.push_back(static_cast<int>(i));
				}
			}
			CUDA_CHECK(cudaMalloc(&d_normal_to_opaque_index_lut, lut.size() * sizeof(int)));
			CUDA_CHECK(cudaMemcpy(d_normal_to_opaque_index_lut, lut.data(), lut.size() * sizeof(int), cudaMemcpyHostToDevice));
		}

		std::cout << "Calculating neighbor_totals" << std::endl;
		calculate_neighbor_totals();
		if (std::getenv("TIMING"))
		{
			calculate_neighbor_totals();
			CUDA_CHECK(cudaDeviceSynchronize());
			const auto start = std::chrono::steady_clock::now();
			for (int n = 0; n < 500; n++)
			{
				calculate_neighbor_totals();
			}
			CUDA_CHECK(cudaDeviceSynchronize());
			std::cerr << "REFRESH_MS " << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() / 500 << std::endl;
		}
		CUDA_CHECK(cudaDeviceSynchronize());

		std::cout << "\nRunning the CUDA sorter" << std::endl;
	}

	~CudaSorter() override
	{
		cudaFree(d_pixels);
		cudaFree(d_neighbor_totals);
		cudaFree(d_totals_scratch);
		cudaFree(d_swaps);
		cudaFree(d_score);
		cudaFree(d_normal_to_opaque_index_lut);
	}

	// The temperature halves every cuda_anneal_half_life attempts, and 0 means greedy
	float current_temperature() const
	{
		if (anneal_temperature <= 0 || anneal_half_life <= 0)
		{
			return 0.0f;
		}
		return static_cast<float>(anneal_temperature * std::exp2(-static_cast<double>(attempted_swaps) / anneal_half_life));
	}

	void step() override
	{
		// Every pass has its own permutation, but they all judge swaps against the same neighbor totals
		while (swap_point + 1 < swap_schedule.size() && attempted_swaps >= swap_schedule[swap_point + 1].from)
		{
			swap_point++;
		}
		const double step_swaps = swap_schedule[swap_point].swaps;
		const int pairs = step_swaps < 1 ? std::max(1, static_cast<int>(pair_count * step_swaps)) : pair_count;
		const int passes = step_swaps < 1 ? 1 : static_cast<int>(step_swaps);

		for (int pass = 0; pass < passes; pass++)
		{
			Permutation perm;
			perm.n = tile_size > 0 ? tile_size * tile_size : block_pairing ? (opaque_pixel_count + block_pairing - 1) / block_pairing : opaque_pixel_count;
			int bits = 1;
			while ((1ull << bits) < perm.n)
			{
				bits++;
			}
			perm.half_bits = (bits + 1) / 2;
			for (uint32_t &key : perm.keys)
			{
				key = rng();
			}

			swap_kernel<<<get_block_count(pairs), BLOCK_SIZE>>>(d_pixels, d_neighbor_totals, d_normal_to_opaque_index_lut, perm, pairs, width, height, kernel_radius, sum_shift + total_shift, tile_size, block_pairing, opaque_pixel_count, current_temperature(), lightness_weight, mirror_borders, passes > 1 ? d_neighbor_totals : nullptr, d_swaps);
			CUDA_CHECK(cudaGetLastError());
		}

		calculate_neighbor_totals();

		attempted_swaps += static_cast<uint64_t>(pairs) * passes;

		// Reading the counter waits for the GPU, which leaves it idle until the next step is launched. Small images have
		// such short steps that this matters, so wait only once per this many attempts, which is every step at 4096x4096.
		// It is also how finely the demo can stop at its deadline: a million attempts are about 1.2 ms.
		unread_attempts += static_cast<uint64_t>(pairs) * passes;
		if (unread_attempts >= ATTEMPTS_PER_READ)
		{
			read_swaps();
		}

		if (!schedule.empty())
		{
			follow_schedule();
		}
	}

	const std::vector<uint16_t> &get_pixels() override
	{
		read_swaps();
		CUDA_CHECK(cudaMemcpy(host_pixels.data(), d_pixels, host_pixels.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
		return host_pixels;
	}

private:
	// Parses --cuda-swap-schedule, or the default one if it is empty
	void read_swap_schedule(std::string text)
	{
		const bool annealing = anneal_temperature > 0 && anneal_half_life > 0;
		const bool whole_pairs_only = tile_size > 0 || block_pairing;
		if (text.empty())
		{
			text = whole_pairs_only ? "1" : annealing ? ANNEALING_SWAP_SCHEDULE
													  : GREEDY_SWAP_SCHEDULE;
		}

		const auto fail = [&text]()
		{
			std::cerr << "Invalid --cuda-swap-schedule " << text << " (see --help)" << std::endl;
			exit(EXIT_FAILURE);
		};
		const auto number = [&fail](const std::string &part)
		{
			char *end = nullptr;
			const double value = std::strtod(part.c_str(), &end);
			if (part.empty() || *end != '\0' || !(value >= 0 && value <= 1e12))
			{
				fail();
			}
			return value;
		};

		std::stringstream points(text);
		for (std::string point; std::getline(points, point, ',');)
		{
			const size_t colon = point.find(':');
			std::string from = colon == std::string::npos ? "0" : point.substr(0, colon);
			const double swaps_per_step = number(colon == std::string::npos ? point : point.substr(colon + 1));
			double unit = opaque_pixel_count;
			if (!from.empty() && from.back() == 'h')
			{
				from.pop_back();
				unit = anneal_half_life;
				if (!annealing)
				{
					fail();
				}
			}
			const bool whole = swaps_per_step >= 1 && swaps_per_step <= 1024 && swaps_per_step == std::floor(swaps_per_step);
			const bool fraction = swaps_per_step > 0 && swaps_per_step < 1 && !whole_pairs_only;
			if ((!whole && !fraction) || (swap_schedule.empty() && number(from) != 0))
			{
				fail();
			}
			swap_schedule.push_back({number(from) * unit, swaps_per_step});
		}
		if (swap_schedule.empty())
		{
			fail();
		}
		std::cout << "Swap schedule: " << text << std::endl;
	}

	// Waits for the launched steps, and adds the swaps they made to swaps
	void read_swaps()
	{
		unsigned long long step_swaps = 0;
		CUDA_CHECK(cudaMemcpy(&step_swaps, d_swaps, sizeof(step_swaps), cudaMemcpyDeviceToHost));
		CUDA_CHECK(cudaMemset(d_swaps, 0, sizeof(unsigned long long)));
		swaps += step_swaps;
		unread_attempts = 0;
	}

	double score()
	{
		unsigned long long sum = 0;
		CUDA_CHECK(cudaMemset(d_score, 0, sizeof(sum)));
		score_kernel<<<256, BLOCK_SIZE>>>(d_neighbor_totals, width, height, kernel_radius, sum_shift + total_shift, lightness_weight, mirror_borders, d_score);
		CUDA_CHECK(cudaGetLastError());
		CUDA_CHECK(cudaMemcpy(&sum, d_score, sizeof(sum), cudaMemcpyDeviceToHost));
		// In the judge's units, see lab_codec.h
		return static_cast<double>(sum) / (lab_codec::STORED_PER_SCORE_UNIT * lab_codec::STORED_PER_SCORE_UNIT) / opaque_pixel_count;
	}

	// Measures the score once a second, and moves on to the next radius when it plateaued
	void follow_schedule()
	{
		const auto now = std::chrono::steady_clock::now();
		if (history.empty())
		{
			schedule_start = stage_start = now;
		}
		else if (std::chrono::duration<double>(now - stage_start).count() < history.back().first + 1)
		{
			return;
		}
		const double seconds = std::chrono::duration<double>(now - stage_start).count();
		const double current = score();
		history.emplace_back(seconds, current);

		// The newest measurement that is at least a plateau window old
		double before = -1;
		for (const auto &measurement : history)
		{
			if (measurement.first <= seconds - plateau_seconds)
			{
				before = measurement.second;
			}
		}
		// The score barely moves for a while after the radius changes, before structure of the new size forms, which isn't
		// a plateau. So a stage has to lower its score by a tenth first, unless it still hasn't after ten windows.
		const bool still_starting = current > 0.9 * history.front().second && seconds < 10 * plateau_seconds;
		if (before < 0 || still_starting || before - current >= before * plateau_percent / 100)
		{
			return;
		}

		std::cout << "STAGE radius " << kernel_radius << ": plateaued after " << seconds << " s (total "
				  << std::chrono::duration<double>(now - schedule_start).count() << " s, " << attempted_swaps
				  << " attempted swaps), score at this radius " << current << std::endl;
		history.clear();
		if (++stage == schedule.size())
		{
			done = true;
			return;
		}
		kernel_radius = schedule[stage];
		calculate_neighbor_totals();
		stage_start = std::chrono::steady_clock::now();
		history.emplace_back(0.0, score());
		std::cout << "STAGE radius " << kernel_radius << ": starts at score " << history.back().second << std::endl;
	}

	void check_totals_fit_in_32_bits()
	{
		const uint16_t max_value = *std::max_element(host_pixels.begin(), host_pixels.end());
		const unsigned long long max_row_count = std::min(width, 2 * kernel_radius + 1);

		// The row sums between the passes are 21 bits after dividing them by 2^sum_shift, with a shift of 2 or more for
		// large radii. The totals of up to 2047 such row sums then fit in 32 bits.

		// A stored total, the sum of up to 2 * radius + 1 row sums, is shifted further until it fits in 21 bits too
		total_shift = 0;
		while ((1 << total_shift) < 2 * kernel_radius + 1)
		{
			total_shift++;
		}
		sum_shift = 2;
		while ((max_row_count * max_value) >> sum_shift >= (1ull << 21))
		{
			sum_shift++;
		}

		if (mirror_borders && kernel_radius >= std::min(width, height))
		{
			std::cerr << "--cuda-mirror-borders needs a kernel radius smaller than both sides of the image" << std::endl;
			exit(EXIT_FAILURE);
		}

		if (2 * kernel_radius >= SCAN_WINDOW)
		{
			std::cerr << "The window of the row pass of the CUDA backend is 2048 wide, which a kernel radius of " << kernel_radius << " doesn't fit in; use a smaller one" << std::endl;
			exit(EXIT_FAILURE);
		}
	}

	void calculate_neighbor_totals()
	{
		box_passes(d_pixels);
		// PASSES box averages in a row: 2 is a tent, 4 is close to a Gaussian
		const char *passes = std::getenv("PASSES");
		for (int pass = 1; pass < (passes ? std::atoi(passes) : 1); pass++)
		{
			average_kernel<<<4096, BLOCK_SIZE>>>(d_neighbor_totals, d_averages, width, height, kernel_radius, sum_shift + total_shift, mirror_borders);
			CUDA_CHECK(cudaGetLastError());
			box_passes(d_averages);
		}
	}

	void box_passes(const ushort4 *source)
	{
		const int outputs_per_block = SCAN_WINDOW - 2 * kernel_radius;
		const dim3 horizontal_blocks((width + outputs_per_block - 1) / outputs_per_block, height);
		horizontal_pass<<<horizontal_blocks, SCAN_THREADS>>>(source, d_totals_scratch, width, kernel_radius, sum_shift, mirror_borders);
		CUDA_CHECK(cudaGetLastError());

		const int vertical_chunk = get_chunk(height, width, kernel_radius);
		const int vertical_threads = width * ((height + vertical_chunk - 1) / vertical_chunk);
		vertical_pass<<<get_block_count(vertical_threads), BLOCK_SIZE>>>(d_totals_scratch, d_pixels, d_neighbor_totals, width, height, kernel_radius, vertical_chunk, total_shift, mirror_borders);
		CUDA_CHECK(cudaGetLastError());
	}

	double anneal_temperature;
	double anneal_half_life;
	std::vector<int> schedule;
	size_t stage = 0;
	double plateau_percent = 1;
	double plateau_seconds = 10;
	// The seconds since the start of the stage and the score then
	std::vector<std::pair<double, double>> history;
	std::chrono::steady_clock::time_point schedule_start;
	std::chrono::steady_clock::time_point stage_start;
	std::vector<uint16_t> host_pixels;
	int width;
	int height;
	int kernel_radius;
	int sum_shift = 2;
	int total_shift = 0;
	int pair_count;
	int opaque_pixel_count;
	int tile_size;
	struct SwapPoint
	{
		// The attempted swaps at which this starts
		double from;
		double swaps;
	};
	std::vector<SwapPoint> swap_schedule;
	size_t swap_point = 0;
	int block_pairing;
	int lightness_weight;
	bool mirror_borders;
	std::mt19937 rng;

	ushort4 *d_pixels = nullptr;
	Record *d_neighbor_totals = nullptr;
	ushort4 *d_averages = nullptr;
	uint2 *d_totals_scratch = nullptr;
	int *d_normal_to_opaque_index_lut = nullptr;
	unsigned long long *d_swaps = nullptr;
	unsigned long long *d_score = nullptr;
	// Attempts launched since the swap counter was last read
	uint64_t unread_attempts = 0;
	static constexpr uint64_t ATTEMPTS_PER_READ = 1 << 20;
};

std::unique_ptr<Sorter> make_cuda_sorter(SortProblem &problem, uint32_t seed)
{
	if (problem.args.cuda_blur)
	{
		if (problem.args.cuda_lightness_weight != 1)
		{
			std::cerr << "--cuda-lightness-weight doesn't work with --cuda-blur" << std::endl;
			exit(EXIT_FAILURE);
		}
		if (problem.args.cuda_mirror_borders)
		{
			std::cerr << "--cuda-mirror-borders doesn't work with --cuda-blur" << std::endl;
			exit(EXIT_FAILURE);
		}
		return make_blur_sorter(problem, seed);
	}
	return std::make_unique<CudaSorter>(problem, seed);
}
