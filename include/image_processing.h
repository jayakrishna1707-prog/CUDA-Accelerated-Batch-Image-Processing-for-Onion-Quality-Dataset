

#ifndef IMAGE_PROCESSING_H_
#define IMAGE_PROCESSING_H_

#include <cuda_runtime.h>

struct Image {
    unsigned char* data;
    int width;
    int height;
    int channels;
};

void ConvertToGrayscale(
    const unsigned char* input,
    unsigned char* output,
    int width,
    int height);

void ApplySobel(
    const unsigned char* input,
    unsigned char* output,
    int width,
    int height);

#endif  // IMAGE_PROCESSING_H_
