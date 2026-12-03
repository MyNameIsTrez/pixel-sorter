// The CUDA backend for the blur score (see score.h). With H the removal of broad gradients and G_3 the eye's blur,
// the score is <I, K I> for the symmetric linear filter K = H (0.05 + G_3 G_3) H, so swapping the pixels i and j,
// with d = I_j - I_i, changes its sum over the image by
//
//     2 d . ((K I)_i - (K I)_j) + |d|^2 (K_ii + K_jj - 2 K_ij)
//
// Every step computes K I with separable Gaussian blurs, and then tries to swap a random fraction of the pixels in
// disjoint pairs against it. The swaps of one step don't see each other, so the fraction has to be small for the
// score to go down, and shrinking it as the image gets better helps.

#include "convert/lab_codec.h"
#include "cuda/blur_sorter.h"
#include "cuda/common.cuh"

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

static const int BLOCK_SIZE = 256;
static const float UNIT = static_cast<float>(1.0 / lab_codec::STORED_PER_SCORE_UNIT);

__device__ __forceinline__ int mirror(int i, int size)
{
	// The radii are smaller than the image, so one reflection is enough
	return i < 0 ? -i - 1 : i >= size ? 2 * size - 1 - i : i;
}

__device__ __forceinline__ float4 load_color(const ushort4 *pixels, int i)
{
	const ushort4 p = pixels[i];
	return make_float4(p.x * UNIT, p.y * UNIT, p.z * UNIT, 0.0f);
}

// A Gaussian blur along one direction, with mirrored edges
template <bool VERTICAL>
__global__ void blur_pass(const float4 *in, float4 *out, const float *weights, int radius, int width, int height)
{
	const int x = blockIdx.x * blockDim.x + threadIdx.x;
	const int y = blockIdx.y * blockDim.y + threadIdx.y;
	if (x >= width || y >= height)
	{
		return;
	}

	float l = 0.0f;
	float a = 0.0f;
	float b = 0.0f;
	for (int k = -radius; k <= radius; k++)
	{
		const float4 v = VERTICAL ? in[static_cast<size_t>(mirror(y + k, height)) * width + x] : in[static_cast<size_t>(y) * width + mirror(x + k, width)];
		const float w = weights[k < 0 ? -k : k];
		l += w * v.x;
		a += w * v.y;
		b += w * v.z;
	}
	out[static_cast<size_t>(y) * width + x] = make_float4(l, a, b, 0.0f);
}

__global__ void load_pass(const ushort4 *pixels, float4 *out, int count)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < count)
	{
		out[i] = load_color(pixels, i);
	}
}

// out = scale * a - b
__global__ void combine_pass(const float4 *a, float scale, const float4 *b, float4 *out, int count)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < count)
	{
		out[i] = make_float4(scale * a[i].x - b[i].x, scale * a[i].y - b[i].y, scale * a[i].z - b[i].z, 0.0f);
	}
}

// out = 0.05 * a + b
__global__ void weigh_pass(const float4 *a, const float4 *b, float4 *out, int count)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < count)
	{
		out[i] = make_float4(0.05f * a[i].x + b[i].x, 0.05f * a[i].y + b[i].y, 0.05f * a[i].z + b[i].z, 0.0f);
	}
}

// K_ij for nearby i and j is left out of the change: random pairs are almost never close
__global__ void blur_swap_kernel(ushort4 *pixels, const float4 *filtered, Permutation perm, int pair_count, float self, float temperature, unsigned long long *swaps)
{
	const int thread = blockIdx.x * blockDim.x + threadIdx.x;
	bool swapped = false;

	if (thread < pair_count)
	{
		const uint32_t i = permute(perm, 2 * thread);
		const uint32_t j = permute(perm, 2 * thread + 1);
		const ushort4 p = pixels[i];
		const ushort4 q = pixels[j];
		const float4 ci = filtered[i];
		const float4 cj = filtered[j];
		const float dl = (static_cast<int>(q.x) - p.x) * UNIT;
		const float da = (static_cast<int>(q.y) - p.y) * UNIT;
		const float db = (static_cast<int>(q.z) - p.z) * UNIT;
		const float change = 2.0f * (dl * (ci.x - cj.x) + da * (ci.y - cj.y) + db * (ci.z - cj.z) + self * (dl * dl + da * da + db * db));

		float threshold = 0.0f;
		if (temperature > 0.0f)
		{
			const float u = (mix(perm.keys[3] ^ (static_cast<uint32_t>(thread) * 0x9e3779b1U)) >> 8) * (1.0f / 16777216.0f) + (0.5f / 16777216.0f);
			threshold = -temperature * __logf(u);
		}
		if (change < threshold)
		{
			pixels[i] = make_ushort4(q.x, q.y, q.z, p.w);
			pixels[j] = make_ushort4(p.x, p.y, p.z, q.w);
			swapped = true;
		}
	}

	const unsigned warp_swaps = __ballot_sync(0xffffffffu, swapped);
	if ((threadIdx.x & 31) == 0 && warp_swaps != 0)
	{
		atomicAdd(swaps, static_cast<unsigned long long>(__popc(warp_swaps)));
	}
}

// The weights of a Gaussian from its middle to its cut off at 4 standard deviations
static std::vector<float> gaussian(double sigma)
{
	const int radius = std::ceil(4 * sigma);
	std::vector<double> weights(radius + 1);
	double total = 0;
	for (int k = 0; k <= radius; k++)
	{
		weights[k] = std::exp(-0.5 * k * k / (sigma * sigma));
		total += (k == 0 ? 1 : 2) * weights[k];
	}
	std::vector<float> result(radius + 1);
	for (int k = 0; k <= radius; k++)
	{
		result[k] = weights[k] / total;
	}
	return result;
}

// K_ii away from the edges, from the 1D filters, since a 2D Gaussian's dot products are the squares of the 1D ones
static double self_response()
{
	const std::vector<float> broad = gaussian(16);
	const std::vector<float> eye = gaussian(3);
	const int broad_radius = broad.size() - 1;
	const int eye_radius = eye.size() - 1;
	const int radius = broad_radius + eye_radius;
	const auto at = [](const std::vector<float> &g, int k) { return std::abs(k) < static_cast<int>(g.size()) ? g[std::abs(k)] : 0.0f; };

	double broad_broad = 0;
	double eye_eye = 0;
	double eye_both = 0;
	double both_both = 0;
	for (int k = -radius; k <= radius; k++)
	{
		double both = 0;
		for (int m = -eye_radius; m <= eye_radius; m++)
		{
			both += at(eye, m) * at(broad, k - m);
		}
		broad_broad += at(broad, k) * at(broad, k);
		eye_eye += at(eye, k) * at(eye, k);
		eye_both += at(eye, k) * both;
		both_both += both * both;
	}

	const double high = 1 - 2 * at(broad, 0) * at(broad, 0) + broad_broad * broad_broad;
	const double seen = eye_eye * eye_eye - 2 * eye_both * eye_both + both_both * both_both;
	return 0.05 * high + seen;
}

class BlurSorter : public Sorter
{
public:
	BlurSorter(SortProblem &problem, uint32_t seed)
		: anneal_temperature(problem.args.cuda_anneal_temperature),
		  anneal_half_life(problem.args.cuda_anneal_half_life),
		  fraction_start(problem.args.cuda_blur_fraction),
		  fraction_end(problem.args.cuda_blur_fraction_end),
		  max_attempted_swaps(problem.args.max_attempted_swaps),
		  host_pixels(std::move(problem.pixels)),
		  width(problem.width),
		  height(problem.height),
		  count(problem.width * problem.height),
		  self(self_response()),
		  rng(seed)
	{
		// G_3 applied twice is a Gaussian of 3 * sqrt(2)
		const std::vector<float> weights[2] = {gaussian(16), gaussian(3 * std::sqrt(2.0))};
		for (int i = 0; i < 2; i++)
		{
			radius[i] = weights[i].size() - 1;
		}
		if (std::min(width, height) < radius[0])
		{
			std::cerr << "--cuda-blur needs an image of at least " << radius[0] << "x" << radius[0] << std::endl;
			exit(EXIT_FAILURE);
		}

		for (int i = 0; i < 2; i++)
		{
			CUDA_CHECK(cudaMalloc(&d_weights[i], weights[i].size() * sizeof(float)));
			CUDA_CHECK(cudaMemcpy(d_weights[i], weights[i].data(), weights[i].size() * sizeof(float), cudaMemcpyHostToDevice));
		}
		CUDA_CHECK(cudaMalloc(&d_pixels, count * sizeof(ushort4)));
		CUDA_CHECK(cudaMemcpy(d_pixels, host_pixels.data(), count * sizeof(ushort4), cudaMemcpyHostToDevice));
		for (float4 *&plane : d_planes)
		{
			CUDA_CHECK(cudaMalloc(&plane, count * sizeof(float4)));
		}
		CUDA_CHECK(cudaMalloc(&d_swaps, sizeof(unsigned long long)));
		CUDA_CHECK(cudaMemset(d_swaps, 0, sizeof(unsigned long long)));
		std::cout << "\nRunning the CUDA blur sorter" << std::endl;
	}

	~BlurSorter() override
	{
		cudaFree(d_weights[0]);
		cudaFree(d_weights[1]);
		cudaFree(d_pixels);
		for (float4 *plane : d_planes)
		{
			cudaFree(plane);
		}
		cudaFree(d_swaps);
	}

	void step() override
	{
		filter();

		double fraction = fraction_end;
		if (max_attempted_swaps > 0)
		{
			const double progress = std::min(1.0, static_cast<double>(attempted_swaps) / max_attempted_swaps);
			fraction = fraction_start * std::pow(fraction_end / fraction_start, progress);
		}
		const int pair_count = std::max(1, static_cast<int>(fraction * (count / 2)));

		Permutation perm;
		perm.n = count;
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

		float temperature = 0.0f;
		if (anneal_temperature > 0 && anneal_half_life > 0)
		{
			temperature = static_cast<float>(anneal_temperature * std::exp2(-static_cast<double>(attempted_swaps) / anneal_half_life));
		}

		blur_swap_kernel<<<(pair_count + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(d_pixels, d_planes[0], perm, pair_count, self, temperature, d_swaps);
		CUDA_CHECK(cudaGetLastError());
		attempted_swaps += pair_count;

		// Reading the counter waits for the GPU, so it isn't done every step
		if (++unread_steps == 64)
		{
			read_swaps();
		}
	}

	const std::vector<uint16_t> &get_pixels() override
	{
		read_swaps();
		CUDA_CHECK(cudaMemcpy(host_pixels.data(), d_pixels, host_pixels.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
		return host_pixels;
	}

private:
	void read_swaps()
	{
		unsigned long long step_swaps = 0;
		CUDA_CHECK(cudaMemcpy(&step_swaps, d_swaps, sizeof(step_swaps), cudaMemcpyDeviceToHost));
		CUDA_CHECK(cudaMemset(d_swaps, 0, sizeof(unsigned long long)));
		swaps += step_swaps;
		unread_steps = 0;
	}

	// out = in blurred with Gaussian i; scratch holds the result of the first direction
	void blur(int i, const float4 *in, float4 *out, float4 *scratch)
	{
		const dim3 block(64, 4);
		const dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);
		blur_pass<false><<<grid, block>>>(in, scratch, d_weights[i], radius[i], width, height);
		blur_pass<true><<<grid, block>>>(scratch, out, d_weights[i], radius[i], width, height);
		CUDA_CHECK(cudaGetLastError());
	}

	// Leaves K I in d_planes[0]
	void filter()
	{
		float4 *image = d_planes[0];
		float4 *high = d_planes[1];
		float4 *blurred = d_planes[2];
		float4 *scratch = d_planes[3];
		const int blocks = (count + BLOCK_SIZE - 1) / BLOCK_SIZE;

		load_pass<<<blocks, BLOCK_SIZE>>>(d_pixels, image, count);
		blur(0, image, blurred, scratch);
		combine_pass<<<blocks, BLOCK_SIZE>>>(image, 1.0f, blurred, high, count); // H I
		blur(1, high, blurred, scratch);
		weigh_pass<<<blocks, BLOCK_SIZE>>>(high, blurred, high, count); // (0.05 + G G) H I
		blur(0, high, blurred, scratch);
		combine_pass<<<blocks, BLOCK_SIZE>>>(high, 1.0f, blurred, image, count); // H again
		CUDA_CHECK(cudaGetLastError());
	}

	double anneal_temperature;
	double anneal_half_life;
	double fraction_start;
	double fraction_end;
	uint64_t max_attempted_swaps;
	std::vector<uint16_t> host_pixels;
	int width;
	int height;
	int count;
	float self;
	std::mt19937 rng;
	int radius[2] = {};
	int unread_steps = 0;

	float *d_weights[2] = {};
	ushort4 *d_pixels = nullptr;
	float4 *d_planes[4] = {};
	unsigned long long *d_swaps = nullptr;
};

std::unique_ptr<Sorter> make_blur_sorter(SortProblem &problem, uint32_t seed)
{
	return std::make_unique<BlurSorter>(problem, seed);
}
