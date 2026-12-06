
# CUDA-Accelerated Batch Image Processing

## Project Overview

This project demonstrates GPU-accelerated batch image processing using CUDA C++ and OpenCV.

It processes multiple onion images using parallel GPU computation.

## Features

- CUDA Grayscale Conversion
- CUDA Gaussian Blur
- CUDA Sobel Edge Detection
- Batch Image Processing
- Processing Time Measurement
- Output Image Generation

## Project Structure

    .
    ├── src/
    │   ├── main.cu
    │   ├── image_processing.cu
    │   └── gaussian.cu
    ├── include/
    │   └── image_processing.h
    ├── CMakeLists.txt
    ├── run.bat
    └── README.md

## Requirements

- Windows 10 or 11
- NVIDIA CUDA-compatible GPU
- NVIDIA CUDA Toolkit
- Visual Studio with C++ Desktop Development
- CMake 3.24 or newer
- OpenCV 4.x

## Build Instructions

Open the Developer Command Prompt for Visual Studio.

Configure the project:

    cmake -S . -B build

Build the project:

    cmake --build build --config Release

## Run Instructions

Place input images inside a folder named dataset.

Run:

    run.bat dataset output

The application generates:

- output/grayscale/
- output/gaussian/
- output/sobel/

## Command Line Arguments

    image_processor.exe --input INPUT_FOLDER --output OUTPUT_FOLDER

## GPU Processing

The project uses CUDA kernels for:

1. Grayscale conversion
2. Gaussian blur
3. Sobel edge detection

CUDA memory allocation and host-to-device and device-to-host transfers are used during processing.

## Performance Measurement

The application reports the processing time for each image and the average processing time for the batch.

## Author

Sri Jayakrishna E
