

#include "image_processing.h"

#include <cstdio>
#include <cstdlib>

__global__ void GaussianKernel(
    const unsigned char* input,
    unsigned char* output,
    int width,
    int height) {

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    const int kernel[3][3] = {
        {1, 2, 1},
        {2, 4, 2},
        {1, 2, 1}
    };

    int sum = 0;
    int weight_sum = 0;

    for (int ky = -1; ky <= 1; ky++) {
        for (int kx = -1; kx <= 1; kx++) {
            int px = x + kx;
            int py = y + ky;

            if (px >= 0 && px < width &&
                py >= 0 && py < height) {

                int pixel = input[py * width + px];
                int weight = kernel[ky + 1][kx + 1];

                sum += pixel * weight;
                weight_sum += weight;
            }
        }
    }

    output[y * width + x] =
        static_cast<unsigned char>(sum / weight_sum);
}

void ApplyGaussianBlur(
    const unsigned char* input,
    unsigned char* output,
    int width,
    int height) {

    if (input == nullptr || output == nullptr ||
        width <= 0 || height <= 0) {
        std::fprintf(stderr, "Invalid Gaussian input.\n");
        std::exit(EXIT_FAILURE);
    }

    size_t bytes = static_cast<size_t>(width) * height;

    unsigned char* device_input = nullptr;
    unsigned char* device_output = nullptr;

    cudaError_t error = cudaMalloc(&device_input, bytes);
    if (error != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(error));
        std::exit(EXIT_FAILURE);
    }

    error = cudaMalloc(&device_output, bytes);
    if (error != cudaSuccess) {
        cudaFree(device_input);
        std::fprintf(stderr, "%s\n", cudaGetErrorString(error));
        std::exit(EXIT_FAILURE);
    }

    error = cudaMemcpy(device_input, input, bytes,
                       cudaMemcpyHostToDevice);
    if (error != cudaSuccess) {
        cudaFree(device_input);
        cudaFree(device_output);
        std::fprintf(stderr, "%s\n", cudaGetErrorString(error));
        std::exit(EXIT_FAILURE);
    }

    dim3 block(16, 16);
    dim3 grid(
        (width + 15) / 16,
        (height + 15) / 16);

    GaussianKernel<<<grid, block>>>(
        device_input, device_output, width, height);

    error = cudaGetLastError();
    if (error == cudaSuccess) {
        error = cudaDeviceSynchronize();
    }

    if (error == cudaSuccess) {
        error = cudaMemcpy(output, device_output, bytes,
                           cudaMemcpyDeviceToHost);
    }

    cudaFree(device_input);
    cudaFree(device_output);

    if (error != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(error));
        std::exit(EXIT_FAILURE);
    }
}
