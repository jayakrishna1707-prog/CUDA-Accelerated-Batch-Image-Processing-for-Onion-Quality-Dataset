

cmake_minimum_required(VERSION 3.24)

project(CUDA_Image_Processing LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)
find_package(OpenCV REQUIRED)

add_executable(image_processor
    src/main.cu
    src/image_processing.cu
    src/gaussian.cu
)

target_include_directories(image_processor PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(image_processor PRIVATE
    CUDA::cudart
    ${OpenCV_LIBS}
)

set_target_properties(image_processor PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
)
