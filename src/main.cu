
#include "image_processing.h"

#include <opencv2/opencv.hpp>

#include <chrono>
#include <filesystem>
#include <iostream>
#include <string>

namespace fs = std::filesystem;

bool IsImageFile(const fs::path& path) {
    std::string extension = path.extension().string();

    for (char& character : extension) {
        character = static_cast<char>(
            std::tolower(static_cast<unsigned char>(character)));
    }

    return extension == ".jpg" ||
           extension == ".jpeg" ||
           extension == ".png" ||
           extension == ".bmp";
}

int main(int argc, char* argv[]) {
    if (argc != 5 ||
        std::string(argv[1]) != "--input" ||
        std::string(argv[3]) != "--output") {

        std::cout
            << "Usage: image_processor.exe "
            << "--input INPUT_FOLDER "
            << "--output OUTPUT_FOLDER\n";
        return 1;
    }

    fs::path input_directory = argv[2];
    fs::path output_directory = argv[4];

    if (!fs::exists(input_directory) ||
        !fs::is_directory(input_directory)) {
        std::cerr << "Input directory does not exist.\n";
        return 1;
    }

    fs::create_directories(output_directory / "grayscale");
    fs::create_directories(output_directory / "gaussian");
    fs::create_directories(output_directory / "sobel");

    int processed_count = 0;
    double total_gpu_time = 0.0;

    for (const auto& entry :
         fs::directory_iterator(input_directory)) {

        if (!entry.is_regular_file() ||
            !IsImageFile(entry.path())) {
            continue;
        }

        cv::Mat image = cv::imread(
            entry.path().string(), cv::IMREAD_COLOR);

        if (image.empty()) {
            std::cerr << "Cannot read: "
                      << entry.path().filename() << '\n';
            continue;
        }

        cv::Mat rgb_image;
        cv::cvtColor(image, rgb_image, cv::COLOR_BGR2RGB);

        int width = rgb_image.cols;
        int height = rgb_image.rows;

        cv::Mat grayscale(height, width, CV_8UC1);
        cv::Mat gaussian(height, width, CV_8UC1);
        cv::Mat sobel(height, width, CV_8UC1);

        auto start = std::chrono::high_resolution_clock::now();

        ConvertToGrayscale(
            rgb_image.data,
            grayscale.data,
            width,
            height);

        ApplyGaussianBlur(
            grayscale.data,
            gaussian.data,
            width,
            height);

        ApplySobel(
            gaussian.data,
            sobel.data,
            width,
            height);

        auto end = std::chrono::high_resolution_clock::now();

        double elapsed =
            std::chrono::duration<double, std::milli>(
                end - start).count();

        total_gpu_time += elapsed;

        std::string filename = entry.path().filename().string();

        cv::imwrite(
            (output_directory / "grayscale" / filename).string(),
            grayscale);

        cv::imwrite(
            (output_directory / "gaussian" / filename).string(),
            gaussian);

        cv::imwrite(
            (output_directory / "sobel" / filename).string(),
            sobel);

        processed_count++;

        std::cout << "Processed: " << filename
                  << " | GPU pipeline time: "
                  << elapsed << " ms\n";
    }

    std::cout << "\nBatch processing completed.\n";
    std::cout << "Total images processed: "
              << processed_count << '\n';

    if (processed_count > 0) {
        std::cout << "Average GPU pipeline time: "
                  << total_gpu_time / processed_count
                  << " ms\n";
    }

    return processed_count > 0 ? 0 : 1;
}
