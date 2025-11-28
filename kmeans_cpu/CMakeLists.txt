cmake_minimum_required(VERSION 3.18)
project(kmeans_cpu LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Warnings + optimization
add_compile_options(-Wall -Wextra -O2)

# Executable
add_executable(kmeans_cpu
    src/main.cpp
    src/kmeans_cpu.cpp
)

# Where to find headers like "kmeans.hpp"
target_include_directories(kmeans_cpu PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)