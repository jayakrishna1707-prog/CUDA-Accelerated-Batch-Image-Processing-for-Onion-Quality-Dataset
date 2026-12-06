

#include "image_processing.h"

#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(call)                                      \
    do {                                                      \
        cudaError_t error = (call);                           \
        if (error != cudaSuccess) {                           \
            std::fprintf(stderr, "CUDA Error: %s\n",          \
                         cudaGetErrorString(error));           \
            std::exit(EXIT_FAILURE);                           \
        }                                                     \
    } while (0)

__global__ void GrayscaleKernel(
    const unsigned char* input,
    unsigned char* output,
    int width,
    int height) {

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int rgb_index = (y * width + x) * 3;
        int gray_index = y * width + x;

        unsigned char r = input[rgb_index];
        unsigned char g = input[rgb_index + 1];
        unsigned char b = input[rgb_index + 2];

        output[gray_index] =
            static_cast<unsigned char>(
                0.299f * r + 0.587f * g + 0.114f * b);
    }
}

__global__ void SobelKernel(
    const unsigned char* input,
    unsigned char* output,
    int width,
    int height) {

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    int index = y * width + x;

    if (x == 0 || y == 0 || x == width - 1 ||
        y == height - 1) {
        output[index] = 0;
        return;
    }

    int gx =
        -input[(y - 1) * width + (x - 1)] +
         input[(y - 1) * width + (x + 1)] -
         2 * input[y * width + (x - 1)] +
         2 * input[y * width + (x + 1)] -
         input[(y + 1) * width + (x - 1)] +
         input[(y + 1) * width + (x + 1)];

    int gy =
        -input[(y - 1) * width + (x - 1)] -
         2 * input[(y - 1) * width + x] -
         input[(y - 1) * width + (x + 1)] +
         input[(y + 1) * width + (x - 1)] +
         2 * input[(y + 1) * width + x] +
         input[(y + 1) * width + (x + 1)];

    int magnitude = abs(gx) + abs(gy);
    output[index] = static_cast<unsigned char>(
        magnitude > 255 ? 255 : magnitude);
}

void ConvertToGrayscale(
    const unsigned char* input,
    unsigned char* output,
    int width,
    int height) {

    if (input == nullptr || output == nullptr ||
        width <= 0 || height <= 0) {
        std::fprintf(stderr, "Invalid grayscale input.\n");
        std::exit(EXIT_FAILURE);
    }

    size_t rgb_bytes =
        static_cast<size_t>(width) * height * 3;
    size_t gray_bytes =
        static_cast<size_t>(width) * height;

    unsigned char* device_input = nullptr;
    unsigned char* device_output = nullptr;

    CUDA_CHECK(cudaMalloc(&device_input, rgb_bytes));
    CUDA_CHECK(cudaMalloc(&device_output, gray_bytes));

    CUDA_CHECK(cudaMemcpy(
        device_input, input, rgb_bytes,
        cudaMemcpyHostToDevice));

    dim3 block(16, 16);
    dim3 grid(
        (width + block.x - 1) / block.x,
        (height + block.y - 1) / block.y);

    GrayscaleKernel<<<grid, block>>>(
        device_input, device_output, width, height);

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(
        output, device_output, gray_bytes,
        cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(device_input));
    CUDA_CHECK(cudaFree(device_output));
}

void ApplySobel(
    const unsigned char* input,
    unsigned char* output,
    int width,
    int height) {

    if (input == nullptr || output == nullptr ||
        width <= 0 || height <= 0) {
        std::fprintf(stderr, "Invalid Sobel input.\n");
        std::exit(EXIT_FAILURE);
    }

    size_t bytes = static_cast<size_t>(width) * height;

    unsigned char* device_input = nullptr;
    unsigned char* device_output = nullptr;

    CUDA_CHECK(cudaMalloc(&device_input, bytes));
    CUDA_CHECK(cudaMalloc(&device_output, bytes));

    CUDA_CHECK(cudaMemcpy(
        device_input, input, bytes,
        cudaMemcpyHostToDevice));

    dim3 block(16, 16);
    dim3 grid(
        (width + block.x - 1) / block.x,
        (height + block.y - 1) / block.y);

    SobelKernel<<<grid, block>>>(
        device_input, device_output, width, height);

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(
        output, device_output, bytes,
        cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(device_input));
    CUDA_CHECK(cudaFree(device_output));
}
