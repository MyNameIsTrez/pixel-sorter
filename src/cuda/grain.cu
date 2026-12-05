// The loop of tools/dither_prototype.py on the GPU: pixels swap with nearby ones when that lowers
// |G(image - target)|^2 for a small Gaussian G. Python prepares the arrays and applies the result.
//
//   pixel-grain image.npy target.npy autocorrelation.npy moves.npy order.npy
//
// image and target are float32 (height, width, 3), autocorrelation is G convolved with itself, and moves holds one
// int32 (dy, dx, oy, ox, step) row per round. order[i] is the input position of the pixel that ends up at position i.
#include "cnpy.h"
#include "cuda/common.cuh"

#include <vector>

__device__ __forceinline__ int reflect(int i, int size)
{
	return i < 0 ? -i - 1 : (i >= size ? 2 * size - 1 - i : i);
}

// One direction of the separable filter that turns the error into R, half the gradient of the energy
__global__ void filter_kernel(const float4 *in, float4 *out, const float *weights, int radius, int width, int height, bool vertical)
{
	const int x = blockIdx.x * blockDim.x + threadIdx.x;
	const int y = blockIdx.y * blockDim.y + threadIdx.y;
	if (x >= width || y >= height)
	{
		return;
	}
	float4 sum = make_float4(0, 0, 0, 0);
	for (int k = -radius; k <= radius; k++)
	{
		const int sx = vertical ? x : reflect(x + k, width);
		const int sy = vertical ? reflect(y + k, height) : y;
		const float4 v = in[sy * width + sx];
		const float w = weights[k + radius];
		sum.x += w * v.x;
		sum.y += w * v.y;
		sum.z += w * v.z;
	}
	out[y * width + x] = sum;
}

// Tries the pairs of one round. They are further apart than their filters reach, so their changes add up.
__global__ void swap_kernel(float4 *image, const float4 *target, float4 *error, const float4 *r, uint32_t *order,
							int width, int height, int dy, int dx, int oy, int ox, int step, float self)
{
	const int y = oy + (blockIdx.y * blockDim.y + threadIdx.y) * step;
	const int x = ox + (blockIdx.x * blockDim.x + threadIdx.x) * step;
	if (y >= height || x >= width || y + dy < 0 || y + dy >= height || x + dx < 0 || x + dx >= width)
	{
		return;
	}
	const int p = y * width + x;
	const int q = (y + dy) * width + x + dx;
	const float4 a = image[p], b = image[q], ra = r[p], rb = r[q];
	const float vx = b.x - a.x, vy = b.y - a.y, vz = b.z - a.z;
	const float delta = 2 * (vx * (ra.x - rb.x) + vy * (ra.y - rb.y) + vz * (ra.z - rb.z)) + 2 * (vx * vx + vy * vy + vz * vz) * self;
	if (delta >= 0)
	{
		return;
	}
	image[p] = b;
	image[q] = a;
	const uint32_t index = order[p];
	order[p] = order[q];
	order[q] = index;
	const float4 tp = target[p], tq = target[q];
	error[p] = make_float4(b.x - tp.x, b.y - tp.y, b.z - tp.z, 0);
	error[q] = make_float4(a.x - tq.x, a.y - tq.y, a.z - tq.z, 0);
}

template <typename T>
static T *to_device(const T *data, size_t count)
{
	T *device = nullptr;
	CUDA_CHECK(cudaMalloc(&device, count * sizeof(T)));
	CUDA_CHECK(cudaMemcpy(device, data, count * sizeof(T), cudaMemcpyHostToDevice));
	return device;
}

int main(int argc, char *argv[])
{
	if (argc != 6)
	{
		std::cerr << "Usage: pixel-grain image.npy target.npy autocorrelation.npy moves.npy order.npy" << std::endl;
		return EXIT_FAILURE;
	}
	const cnpy::NpyArray image_array = cnpy::npy_load(argv[1]);
	const cnpy::NpyArray target_array = cnpy::npy_load(argv[2]);
	const cnpy::NpyArray auto_array = cnpy::npy_load(argv[3]);
	const cnpy::NpyArray moves_array = cnpy::npy_load(argv[4]);

	const int height = image_array.shape[0], width = image_array.shape[1];
	const size_t count = static_cast<size_t>(width) * height;
	const int radius = auto_array.shape[0] / 2;
	const float *weights_host = auto_array.data<float>();

	std::vector<float4> image_host(count), target_host(count), error_host(count);
	std::vector<uint32_t> order_host(count);
	for (size_t i = 0; i < count; i++)
	{
		const float *a = image_array.data<float>() + i * 3;
		const float *t = target_array.data<float>() + i * 3;
		image_host[i] = make_float4(a[0], a[1], a[2], 0);
		target_host[i] = make_float4(t[0], t[1], t[2], 0);
		error_host[i] = make_float4(a[0] - t[0], a[1] - t[1], a[2] - t[2], 0);
		order_host[i] = i;
	}

	float4 *image = to_device(image_host.data(), count);
	float4 *target = to_device(target_host.data(), count);
	float4 *error = to_device(error_host.data(), count);
	float4 *half = to_device(error_host.data(), count);
	float4 *r = to_device(error_host.data(), count);
	uint32_t *order = to_device(order_host.data(), count);
	float *weights = to_device(weights_host, auto_array.shape[0]);

	const dim3 block(32, 8);
	const dim3 whole((width + 31) / 32, (height + 7) / 8);
	const float self = weights_host[radius] * weights_host[radius];
	for (size_t round = 0; round < moves_array.shape[0]; round++)
	{
		const int32_t *move = moves_array.data<int32_t>() + round * 5;
		const int dy = move[0], dx = move[1], oy = move[2], ox = move[3], step = move[4];
		// The autocorrelation of a swapped pair at its offset
		const float cross = std::abs(dy) <= radius && std::abs(dx) <= radius ? weights_host[radius + dy] * weights_host[radius + dx] : 0.0f;

		filter_kernel<<<whole, block>>>(error, half, weights, radius, width, height, false);
		filter_kernel<<<whole, block>>>(half, r, weights, radius, width, height, true);
		const dim3 pairs(((width + step - 1) / step + 31) / 32, ((height + step - 1) / step + 7) / 8);
		swap_kernel<<<pairs, block>>>(image, target, error, r, order, width, height, dy, dx, oy, ox, step, self - cross);
	}
	CUDA_CHECK(cudaGetLastError());
	CUDA_CHECK(cudaMemcpy(order_host.data(), order, count * sizeof(uint32_t), cudaMemcpyDeviceToHost));

	cnpy::npy_save(argv[5], order_host.data(), {static_cast<size_t>(height), static_cast<size_t>(width)});
	return EXIT_SUCCESS;
}
