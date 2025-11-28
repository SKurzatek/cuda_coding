// include/kmeans.hpp
#pragma once
#include <vector>

void kmeans_gpu(const float* points,
    int method, int n_points, int dim,
    int k, int max_iters, float eps,
    int* assignments_out,
    float* centroids_out,
    std::vector<std::vector<float>>& c_history,
    std::vector<std::vector<int>>& p_history,
    int threads,
    int threads_k);

#ifdef __CUDACC__

__global__ void kmeans_iter_atomic(
    const float* points,
    int n_points, int dim, int k,
    int* assignments,
    float* centroids_in,
    float* centroids_out,
    int* counts);

__global__ void kmeans_iter_block(
    const float* points,
    int n_points, int dim, int k,
    int* assignments,
    const float* centroids_in,
    float* centroids_out,
    int* counts);

__global__ void kmeans_iter_atomic_cached(
    const float* points,
    int n_points, int dim, int k,
    int* assignments,
    const float* centroids_in,
    float* centroids_out,
    int* counts);

__global__ void kmeans_iter_block_cached(
    const float* points,
    int n_points, int dim, int k,
    int* assignments,
    const float* centroids_in,
    float* centroids_out,
    int* counts);

__global__ void normalize_centroids(
    int k, int dim,
    float* centroids,
    const int* counts);

#endif