

#include <cuda_runtime.h>
#include <iostream>

__global__ void grayscaleKernel(
    const unsigned char* input,
    unsigned char* output,
    int width,
    int height) {

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int index = (y * width + x) * 3;

        unsigned char r = input[index];
        unsigned char g = input[index + 1];
        unsigned char b = input[index + 2];

        output[y * width + x] =
            static_cast<unsigned char>(
                0.299f * r + 0.587f * g + 0.114f * b
            );
    }
}

int main() {
    std::cout << "CUDA Image Processing Project" << std::endl;
    std::cout << "Grayscale CUDA kernel initialized." << std::endl;

    return 0;
}
