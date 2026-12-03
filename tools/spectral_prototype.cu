// Throwaway prototype: swaps pixels to lower sum_f price(f) |I(f)|^2 on a torus, with any price per spatial frequency.
// Usage: spectral in.raw out.raw steps w sigma_small sigma_large   (raw: 512*512*4 uint16 Oklab .npy payload)
#include <cufft.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static const int S = 512, N = S * S, F = S * (S / 2 + 1);

__global__ void multiply(cufftComplex *x, const float *price)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < 3 * F)
	{
		const float p = price[i % F] / N;
		x[i].x *= p;
		x[i].y *= p;
	}
}

__global__ void load(const ushort4 *pixels, float *planes, const float *target)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	planes[i] = pixels[i].x / 300.0f;
	planes[i + N] = pixels[i].y / 300.0f;
	planes[i + 2 * N] = pixels[i].z / 300.0f;
	if (target)
		for (int k = 0; k < 3; k++)
			planes[i + k * N] -= target[i + k * N];
}

__global__ void swap_pixels(ushort4 *pixels, const float *c, const float *a, int key, int shift, unsigned salt, unsigned limit)
{
	const int u = blockIdx.x * blockDim.x + threadIdx.x;
	if (u >= (u ^ key))
		return;
	unsigned h = (u + salt) * 0x9e3779b1u;
	h ^= h >> 15;
	h *= 0x85ebca6bu;
	if (h > limit)
		return;
	const int i = (u + shift) & (N - 1), j = ((u ^ key) + shift) & (N - 1);
	const ushort4 p = pixels[i], q = pixels[j];
	const float d[3] = {(q.x - p.x) / 300.0f, (q.y - p.y) / 300.0f, (q.z - p.z) / 300.0f};
	const int offset = ((i / S - j / S) & (S - 1)) * S + ((i % S - j % S) & (S - 1));
	float change = 0;
	for (int k = 0; k < 3; k++)
		change += 2 * d[k] * (c[i + k * N] - c[j + k * N]) + 2 * d[k] * d[k] * (a[0] - a[offset]);
	if (change < 0)
	{
		pixels[i] = q;
		pixels[j] = p;
	}
}

int main(int argc, char **argv)
{
	const int steps = atoi(argv[3]);
	const double w = atof(argv[4]), small = atof(argv[5]), large = atof(argv[6]);
	std::vector<ushort4> host(N);
	FILE *in = fopen(argv[1], "rb");
	if (!in || fread(host.data(), sizeof(ushort4), N, in) != N)
		return 1;
	fclose(in);

	std::vector<float> price(F), kernel(N);
	std::vector<cufftComplex> spectrum(F);
	for (int y = 0; y < S; y++)
		for (int x = 0; x <= S / 2; x++)
		{
			const double fy = (y <= S / 2 ? y : y - S) / double(S), fx = x / double(S);
			const double g = -2 * M_PI * M_PI * (fx * fx + fy * fy);
			const double high = large == 0 ? 1 : 1 - exp(g * large * large), fine = exp(g * small * small);
			price[y * (S / 2 + 1) + x] = high * high * (w + fine * fine);
			spectrum[y * (S / 2 + 1) + x] = {price[y * (S / 2 + 1) + x] / N, 0};
		}

	ushort4 *pixels;
	float *planes, *a, *d_price;
	cufftComplex *freq;
	cudaMalloc(&pixels, N * sizeof(ushort4));
	cudaMalloc(&planes, 3 * N * sizeof(float));
	cudaMalloc(&a, N * sizeof(float));
	cudaMalloc(&d_price, F * sizeof(float));
	cudaMalloc(&freq, 3 * F * sizeof(cufftComplex));
	cudaMemcpy(pixels, host.data(), N * sizeof(ushort4), cudaMemcpyHostToDevice);
	cudaMemcpy(d_price, price.data(), F * sizeof(float), cudaMemcpyHostToDevice);

	float *target = nullptr;
	if (argc > 7)
	{
		std::vector<ushort4> t(N);
		FILE *tf = fopen(argv[7], "rb");
		if (!tf || fread(t.data(), sizeof(ushort4), N, tf) != N)
			return 1;
		fclose(tf);
		std::vector<float> values(3 * N);
		for (int i = 0; i < N; i++)
		{
			values[i] = t[i].x / 300.0f;
			values[i + N] = t[i].y / 300.0f;
			values[i + 2 * N] = t[i].z / 300.0f;
		}
		cudaMalloc(&target, 3 * N * sizeof(float));
		cudaMemcpy(target, values.data(), 3 * N * sizeof(float), cudaMemcpyHostToDevice);
	}

	cufftHandle forward, backward, single;
	int dims[2] = {S, S};
	cufftPlanMany(&forward, 2, dims, nullptr, 1, 0, nullptr, 1, 0, CUFFT_R2C, 3);
	cufftPlanMany(&backward, 2, dims, nullptr, 1, 0, nullptr, 1, 0, CUFFT_C2R, 3);
	cufftPlan2d(&single, S, S, CUFFT_C2R);
	cudaMemcpy(freq, spectrum.data(), F * sizeof(cufftComplex), cudaMemcpyHostToDevice);
	cufftExecC2R(single, freq, a);

	std::mt19937 rng(1);
	double fraction = 0.25;
	for (int step = 0; step < steps; step++)
	{
		load<<<N / 256, 256>>>(pixels, planes, target);
		cufftExecR2C(forward, planes, freq);
		multiply<<<(3 * F + 255) / 256, 256>>>(freq, d_price);
		cufftExecC2R(backward, freq, planes);
		// Many swaps at once act on stale values, so fewer are tried as the run goes on
		fraction = 0.25 * pow(0.04, double(step) / steps);
		swap_pixels<<<N / 256, 256>>>(pixels, planes, a, 1 + rng() % (N - 1), rng() % N, rng(), unsigned(fraction * 4294967295.0));
	}

	cudaMemcpy(host.data(), pixels, N * sizeof(ushort4), cudaMemcpyDeviceToHost);
	if (cudaGetLastError() != cudaSuccess)
		return 1;
	// The energy, for checking that it went down
	load<<<N / 256, 256>>>(pixels, planes, target);
	cufftExecR2C(forward, planes, freq);
	std::vector<cufftComplex> result(3 * F);
	cudaMemcpy(result.data(), freq, 3 * F * sizeof(cufftComplex), cudaMemcpyDeviceToHost);
	double energy = 0;
	for (int i = 0; i < 3 * F; i++)
	{
		const int x = (i % F) % (S / 2 + 1);
		energy += (x == 0 || x == S / 2 ? 1 : 2) * price[i % F] * (double(result[i].x) * result[i].x + double(result[i].y) * result[i].y) / N / N;
	}
	printf("energy %.4f\n", energy);
	FILE *out = fopen(argv[2], "wb");
	fwrite(host.data(), sizeof(ushort4), N, out);
	fclose(out);
}
