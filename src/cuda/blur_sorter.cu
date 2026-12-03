// The CUDA backend for the blur score (see score.h). With H the removal of broad gradients and G_3 the eye's blur,
// the score is <I, K I> for the symmetric linear filter K = H (0.05 + G_3 G_3) H, so swapping the pixels i and j,
// with d = I_j - I_i, changes its sum over the image by
//
//     2 d . ((K I)_i - (K I)_j) + |d|^2 (K_ii + K_jj - 2 K_ij)
//
// Every step computes K I with FFTs of the image with mirrored borders at least as wide as K, and then tries to swap a random fraction of the pixels in
// disjoint pairs against it. The swaps of one step don't see each other, so the fraction has to be small for the
// score to go down, and shrinking it as the image gets better helps.

#include "convert/lab_codec.h"
#include "cuda/blur_sorter.h"
#include "cuda/common.cuh"

#include <cufft.h>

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

#define CUFFT_CHECK(call)                                                                       \
	do                                                                                          \
	{                                                                                           \
		const cufftResult cufft_check_error = (call);                                           \
		if (cufft_check_error != CUFFT_SUCCESS)                                                 \
		{                                                                                       \
			std::cerr << "cuFFT error " << cufft_check_error << " (" << __FILE__ << ":" << __LINE__ << ")" << std::endl; \
			exit(EXIT_FAILURE);                                                                 \
		}                                                                                       \
	} while (0)

// Copies the image into three planes of padded_width x padded_height, mirroring it into the padding
__global__ void load_pass(const ushort4 *pixels, float *planes, int width, int height, int pad, int padded_width, int padded_height)
{
	const int x = blockIdx.x * blockDim.x + threadIdx.x;
	const int y = blockIdx.y * blockDim.y + threadIdx.y;
	if (x >= padded_width || y >= padded_height)
	{
		return;
	}

	// The part of the padding past 2 * pad only rounds the size up for the FFT, and any value will do there
	const int image_x = min(max(mirror(x - pad, width), 0), width - 1);
	const int image_y = min(max(mirror(y - pad, height), 0), height - 1);
	const ushort4 p = pixels[static_cast<size_t>(image_y) * width + image_x];
	const size_t i = static_cast<size_t>(y) * padded_width + x;
	const size_t plane = static_cast<size_t>(padded_width) * padded_height;
	planes[i] = p.x * UNIT;
	planes[i + plane] = p.y * UNIT;
	planes[i + 2 * plane] = p.z * UNIT;
}

__global__ void multiply_pass(cufftComplex *spectra, const float *response, int count)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < count)
	{
		for (int channel = 0; channel < 3; channel++)
		{
			cufftComplex &value = spectra[i + static_cast<size_t>(channel) * count];
			value.x *= response[i];
			value.y *= response[i];
		}
	}
}

// K_ij for nearby i and j is left out of the change: random pairs are almost never close
__global__ void blur_swap_kernel(ushort4 *pixels, const float *filtered, Permutation perm, int width, int pad, int padded_width, size_t plane, int pair_count, float self, float temperature, unsigned long long *swaps)
{
	const int thread = blockIdx.x * blockDim.x + threadIdx.x;
	bool swapped = false;

	if (thread < pair_count)
	{
		const uint32_t i = permute(perm, 2 * thread);
		const uint32_t j = permute(perm, 2 * thread + 1);
		const ushort4 p = pixels[i];
		const ushort4 q = pixels[j];
		const size_t fi = static_cast<size_t>(i / width + pad) * padded_width + i % width + pad;
		const size_t fj = static_cast<size_t>(j / width + pad) * padded_width + j % width + pad;
		const float dl = (static_cast<int>(q.x) - p.x) * UNIT;
		const float da = (static_cast<int>(q.y) - p.y) * UNIT;
		const float db = (static_cast<int>(q.z) - p.z) * UNIT;
		const float change = 2.0f * (dl * (filtered[fi] - filtered[fj]) + da * (filtered[fi + plane] - filtered[fj + plane]) + db * (filtered[fi + 2 * plane] - filtered[fj + 2 * plane]) +
									 self * (dl * dl + da * da + db * db));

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

// The transfer function of a symmetric filter at a frequency in cycles per pixel
static double transfer(const std::vector<float> &weights, double frequency)
{
	double sum = weights[0];
	for (size_t k = 1; k < weights.size(); k++)
	{
		sum += 2 * weights[k] * std::cos(2 * M_PI * frequency * k);
	}
	return sum;
}

// The smallest size of at least n that the FFT is fast for
static int fft_size(int n)
{
	for (;; n++)
	{
		int rest = n;
		for (int factor : {2, 3, 5, 7})
		{
			while (rest % factor == 0)
			{
				rest /= factor;
			}
		}
		if (rest == 1)
		{
			return n;
		}
	}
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
		// K reaches further than this padding, but its far tails don't measurably change the score, and less padding makes much smaller FFTs
		const std::vector<float> broad = gaussian(16);
		const std::vector<float> eye_twice = gaussian(3 * std::sqrt(2.0));
		pad = broad.size() - 1;
		if (std::min(width, height) < pad)
		{
			std::cerr << "--cuda-blur needs an image of at least " << pad << "x" << pad << std::endl;
			exit(EXIT_FAILURE);
		}
		padded_width = fft_size(width + 2 * pad);
		padded_height = fft_size(height + 2 * pad);
		plane = static_cast<size_t>(padded_width) * padded_height;
		spectrum_count = padded_height * (padded_width / 2 + 1);

		// K's response to every frequency, divided by the size, which the unnormalized FFTs need
		std::vector<float> response(spectrum_count);
		std::vector<double> broad_x(padded_width / 2 + 1);
		std::vector<double> eye_x(padded_width / 2 + 1);
		for (int x = 0; x <= padded_width / 2; x++)
		{
			broad_x[x] = transfer(broad, static_cast<double>(x) / padded_width);
			eye_x[x] = transfer(eye_twice, static_cast<double>(x) / padded_width);
		}
		for (int y = 0; y < padded_height; y++)
		{
			const double broad_y = transfer(broad, static_cast<double>(y) / padded_height);
			const double eye_y = transfer(eye_twice, static_cast<double>(y) / padded_height);
			for (int x = 0; x <= padded_width / 2; x++)
			{
				const double high = 1 - broad_x[x] * broad_y;
				response[static_cast<size_t>(y) * (padded_width / 2 + 1) + x] = high * high * (0.05 + eye_x[x] * eye_y) / plane;
			}
		}

		CUDA_CHECK(cudaMalloc(&d_response, spectrum_count * sizeof(float)));
		CUDA_CHECK(cudaMemcpy(d_response, response.data(), spectrum_count * sizeof(float), cudaMemcpyHostToDevice));
		CUDA_CHECK(cudaMalloc(&d_planes, 3 * plane * sizeof(float)));
		CUDA_CHECK(cudaMalloc(&d_spectra, 3 * static_cast<size_t>(spectrum_count) * sizeof(cufftComplex)));
		int sizes[2] = {padded_height, padded_width};
		CUFFT_CHECK(cufftPlanMany(&forward, 2, sizes, nullptr, 1, 0, nullptr, 1, 0, CUFFT_R2C, 3));
		CUFFT_CHECK(cufftPlanMany(&backward, 2, sizes, nullptr, 1, 0, nullptr, 1, 0, CUFFT_C2R, 3));

		CUDA_CHECK(cudaMalloc(&d_pixels, count * sizeof(ushort4)));
		CUDA_CHECK(cudaMemcpy(d_pixels, host_pixels.data(), count * sizeof(ushort4), cudaMemcpyHostToDevice));
		CUDA_CHECK(cudaMalloc(&d_swaps, sizeof(unsigned long long)));
		CUDA_CHECK(cudaMemset(d_swaps, 0, sizeof(unsigned long long)));
		std::cout << "\nRunning the CUDA blur sorter" << std::endl;
	}

	~BlurSorter() override
	{
		cufftDestroy(forward);
		cufftDestroy(backward);
		cudaFree(d_response);
		cudaFree(d_spectra);
		cudaFree(d_pixels);
		cudaFree(d_planes);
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

		blur_swap_kernel<<<(pair_count + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(d_pixels, d_planes, perm, width, pad, padded_width, plane, pair_count, self, temperature, d_swaps);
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

	// Leaves K I of the image in the middle of d_planes
	void filter()
	{
		const dim3 block(64, 4);
		const dim3 grid((padded_width + block.x - 1) / block.x, (padded_height + block.y - 1) / block.y);
		load_pass<<<grid, block>>>(d_pixels, d_planes, width, height, pad, padded_width, padded_height);
		CUDA_CHECK(cudaGetLastError());
		CUFFT_CHECK(cufftExecR2C(forward, d_planes, d_spectra));
		multiply_pass<<<(spectrum_count + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(d_spectra, d_response, spectrum_count);
		CUDA_CHECK(cudaGetLastError());
		CUFFT_CHECK(cufftExecC2R(backward, d_spectra, d_planes));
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
	int pad = 0;
	int padded_width = 0;
	int padded_height = 0;
	size_t plane = 0;
	int spectrum_count = 0;
	cufftHandle forward = 0;
	cufftHandle backward = 0;
	int unread_steps = 0;

	float *d_response = nullptr;
	cufftComplex *d_spectra = nullptr;
	ushort4 *d_pixels = nullptr;
	float *d_planes = nullptr;
	unsigned long long *d_swaps = nullptr;
};

std::unique_ptr<Sorter> make_blur_sorter(SortProblem &problem, uint32_t seed)
{
	return std::make_unique<BlurSorter>(problem, seed);
}
