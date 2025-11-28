cmake_minimum_required(VERSION 3.18)

project(kmeans_gpu LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(kmeans_gpu
    src/main.cu
    src/kmeans_gpu.cu
)

target_include_directories(kmeans_gpu
    PRIVATE
        ${CMAKE_SOURCE_DIR}/include
)
