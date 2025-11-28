#include "kmeans.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <iostream>

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err__ = (call);                                            \
        if (err__ != cudaSuccess) {                                            \
            std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__       \
                      << " - " << cudaGetErrorString(err__) << "\n";           \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

void kmeans_gpu(const float* points,
                int method, int n_points, int dim, 
                int k, int max_iters, float eps,
                int* assignments_out,
                float* centroids_out,
                std::vector<std::vector<float>>& c_history,
                std::vector<std::vector<int>>& p_history,
                int threads,
                int threads_k)
{
    // allocate cuda memory for points, assignments, centroids
    float* d_points;
    int* d_assignments;
    float* d_centroids;
    float* d_centroids_new;
    int* d_counts;

    CUDA_CHECK(cudaMalloc(&d_points,           n_points * dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_assignments,      n_points * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_centroids,        k * dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_centroids_new,    k * dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_counts,           k * sizeof(int)));
    
    // copy to cuda
    CUDA_CHECK(cudaMemcpy(d_points,    points,         n_points * dim * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_centroids, centroids_out,  k * dim * sizeof(float), cudaMemcpyHostToDevice));
    
    for(int i = 0; i < max_iters; i++){
        // each iteration done on cuda
        // after each one we copy back to CPU to gather metrics
        // and maybe save history for aniamtion
        
        // do 1 CUDA iteration with method using: 
        // const points, current assignments, current centroids already in cuda
        CUDA_CHECK(cudaMemset(d_centroids_new, 0, k * dim * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_counts,        0, k * sizeof(int)));
        
        // int threads = threads;
        int blocks = (n_points + threads - 1) / threads;
        // int threads_k = threads_k;
        int blocks_k  = (k + threads_k - 1) / threads_k;
        if (method==1){
            kmeans_iter_atomic<<<blocks, threads>>>(
                d_points,
                n_points, dim, k,
                d_assignments,
                d_centroids,
                d_centroids_new,
                d_counts
            );
            
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());

            normalize_centroids<<<blocks_k, threads_k>>>(
                k, dim,
                d_centroids_new,
                d_counts
            );
            
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
        }else if(method==2){
            size_t shmem_bytes = k * dim * sizeof(float) + k * sizeof(int);

            kmeans_iter_block<<<blocks, threads, shmem_bytes>>>(
                d_points,
                n_points, dim, k,
                d_assignments,
                d_centroids,
                d_centroids_new,
                d_counts
            );
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());

            normalize_centroids<<<blocks_k, threads_k>>>(
                k, dim,
                d_centroids_new,
                d_counts
            );
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
        }else if(method==3){
            size_t shmem_bytes = k * dim * sizeof(float);

            kmeans_iter_atomic_cached<<<blocks, threads, shmem_bytes>>>(
                d_points,
                n_points, dim, k,
                d_assignments,
                d_centroids,
                d_centroids_new,
                d_counts
            );
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());

            normalize_centroids<<<blocks_k, threads_k>>>(
                k, dim,
                d_centroids_new,
                d_counts
            );
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
        }else{
            size_t shmem_bytes = 2 * k * dim * sizeof(float) + k * sizeof(int);
            
            kmeans_iter_block_cached<<<blocks, threads, shmem_bytes>>>(
                d_points,
                n_points, dim, k,
                d_assignments,
                d_centroids,
                d_centroids_new,
                d_counts
            );
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());

            normalize_centroids<<<blocks_k, threads_k>>>(
                k, dim,
                d_centroids_new,
                d_counts
            );
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
        }
        
        // after iteration is done copy d_assignments, d_centroids_new to CPU for history 
        if (n_points <= 50000){
            CUDA_CHECK(cudaMemcpy(
                p_history[i].data(), 
                d_assignments,
                n_points * sizeof(int),
                cudaMemcpyDeviceToHost
            ));

            CUDA_CHECK(cudaMemcpy(
                c_history[i].data(), 
                d_centroids_new,
                k * dim * sizeof(float),
                cudaMemcpyDeviceToHost
            ));
        }
        
        // evaluate stop conditions like eps and max_iters

        std::swap(d_centroids, d_centroids_new);
        // continue using d_points, d_centroids
    }

    CUDA_CHECK(cudaMemcpy(
        assignments_out, 
        d_assignments,
        n_points * sizeof(int),
        cudaMemcpyDeviceToHost
    ));

    CUDA_CHECK(cudaMemcpy(
        centroids_out, 
        d_centroids,
        k * dim * sizeof(float),
        cudaMemcpyDeviceToHost
    ));

    // free points, assignments, centroids memory in cuda  
    CUDA_CHECK(cudaFree(d_points));
    CUDA_CHECK(cudaFree(d_assignments));
    CUDA_CHECK(cudaFree(d_centroids));
    CUDA_CHECK(cudaFree(d_centroids_new));
    CUDA_CHECK(cudaFree(d_counts));
}

__global__ void kmeans_iter_atomic(
    const float* points,
    int n_points, int dim, int k,
    int* assignments_place,
    float* centroids_in,
    float* centroids_out,
    int* counts)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_points) return;
    // calculate centroids <-> i-th point distances, based on points and centroid_in
    // attach point to the nearset centroid and save in assignments_place
    // increments counts
    int   best_c    = 0;
    float best_dist = 1e30f;

    int p_off = i * dim;
    for (int c = 0; c < k; ++c) {
        int c_off = c * dim;
        float dist = 0.0f;
        for (int d = 0; d < dim; ++d) {
            float diff = points[p_off + d] - centroids_in[c_off + d];
            dist += diff * diff;
        }
        if (dist < best_dist) {
            best_dist = dist;
            best_c    = c;
        }
    }
    assignments_place[i] = best_c;
    atomicAdd(&counts[best_c], 1);

    // in centroids_out
    // accumulate points assigned to each centroid
    int c_off = best_c * dim;
    for (int d = 0; d < dim; ++d) {
        atomicAdd(&centroids_out[c_off + d], points[p_off + d]);
    }
}

__global__ void kmeans_iter_block(
    const float* points,
    int n_points, int dim, int k,
    int* assignments,
    const float* centroids_in,
    float* centroids_out,
    int* counts)
{
    int tid = threadIdx.x;
    int i   = blockIdx.x * blockDim.x + tid;

    // shared memory for partials centroid sums
    extern __shared__ float s_centroids[];
    // counts at the end of shared memory
    int* s_counts = (int*)&s_centroids[k * dim];

    // init shared sums and counts to 0
    for (int idx = tid; idx < k * dim; idx += blockDim.x) {
        s_centroids[idx] = 0.0f;
    }
    for (int idx = tid; idx < k; idx += blockDim.x) {
        s_counts[idx] = 0;
    }
    __syncthreads();

    // thread processes one point
    if (i < n_points) {
        int   best_c    = 0;
        float best_dist = 1e30f;
        int p_off = i * dim;

        for (int c = 0; c < k; ++c) {
            int c_off = c * dim;
            float dist = 0.0f;
            for (int d = 0; d < dim; ++d) {
                float diff = points[p_off + d] - centroids_in[c_off + d];
                dist += diff * diff;
            }
            if (dist < best_dist) {
                best_dist = dist;
                best_c    = c;
            }
        }

        assignments[i] = best_c;

        // accumulate into shared memory (still need atomics, but in shared)
        int c_off = best_c * dim;
        for (int d = 0; d < dim; ++d) {
            atomicAdd(&s_centroids[c_off + d], points[p_off + d]);
        }
        atomicAdd(&s_counts[best_c], 1);
    }

    __syncthreads();

    // write shared partials to global
    for (int idx = tid; idx < k * dim; idx += blockDim.x) {
        atomicAdd(&centroids_out[idx], s_centroids[idx]);
    }
    for (int idx = tid; idx < k; idx += blockDim.x) {
        atomicAdd(&counts[idx], s_counts[idx]);
    }
}

__global__ void kmeans_iter_atomic_cached(
    const float* __restrict__ points,
    int n_points, int dim, int k,
    int* __restrict__ assignments,
    const float* __restrict__ centroids_in,
    float* __restrict__ centroids_out,
    int* __restrict__ counts)
{
    // cache of centroids
    extern __shared__ float s_centroids[];

    // load centroids into shared memory
    int tid = threadIdx.x;
    int total_cd = k * dim;
    for (int idx = tid; idx < total_cd; idx += blockDim.x) {
        s_centroids[idx] = centroids_in[idx];
    }

    // ensure centroids are fully loaded
    __syncthreads();

    int i = blockIdx.x * blockDim.x + tid;
    if (i >= n_points) return;

    int   best_c    = 0;
    float best_dist = 1e30f;

    int p_off = i * dim;

    // distance computation uses shared mem
    for (int c = 0; c < k; ++c) {
        int c_off = c * dim;
        float dist = 0.0f;
        for (int d = 0; d < dim; ++d) {
            float diff = points[p_off + d] - s_centroids[c_off + d];
            dist += diff * diff;
        }
        if (dist < best_dist) {
            best_dist = dist;
            best_c    = c;
        }
    }

    assignments[i] = best_c;

    // global atomics as method 1
    atomicAdd(&counts[best_c], 1);

    int c_off = best_c * dim;
    for (int d = 0; d < dim; ++d) {
        atomicAdd(&centroids_out[c_off + d], points[p_off + d]);
    }
}

__global__ void kmeans_iter_block_cached(
    const float* __restrict__ points,
    int n_points, int dim, int k,
    int* __restrict__ assignments,
    const float* __restrict__ centroids_in,
    float* __restrict__ centroids_out,
    int* __restrict__ counts)
{
    int tid = threadIdx.x;
    int i   = blockIdx.x * blockDim.x + tid;

    // Shared memory layout:
    // [ cached centroids | partial sums | counts ]
    extern __shared__ float smem[];
    float* s_centroids = smem;               // k * dim
    float* s_partial   = s_centroids + k * dim; // k * dim
    int*   s_counts    = (int*)(s_partial + k * dim); // k

    int total_cd = k * dim;

    // 1) Load centroids into shared memory (cache)
    for (int idx = tid; idx < total_cd; idx += blockDim.x) {
        s_centroids[idx] = centroids_in[idx];
    }

    // 2) Init partial sums and counts
    for (int idx = tid; idx < total_cd; idx += blockDim.x) {
        s_partial[idx] = 0.0f;
    }
    for (int idx = tid; idx < k; idx += blockDim.x) {
        s_counts[idx] = 0;
    }

    __syncthreads();

    // 3) Each thread processes one point
    if (i < n_points) {
        int   best_c    = 0;
        float best_dist = 1e30f;
        int p_off = i * dim;

        // distance computation using cached centroids in shared mem
        for (int c = 0; c < k; ++c) {
            int c_off = c * dim;
            float dist = 0.0f;
            for (int d = 0; d < dim; ++d) {
                float diff = points[p_off + d] - s_centroids[c_off + d];
                dist += diff * diff;
            }
            if (dist < best_dist) {
                best_dist = dist;
                best_c    = c;
            }
        }

        assignments[i] = best_c;

        // accumulate into shared partials (still atomics, but in shared)
        int c_off = best_c * dim;
        for (int d = 0; d < dim; ++d) {
            atomicAdd(&s_partial[c_off + d], points[p_off + d]);
        }
        atomicAdd(&s_counts[best_c], 1);
    }

    __syncthreads();

    // 4) Block-level reducer: write partials to global memory
    for (int idx = tid; idx < total_cd; idx += blockDim.x) {
        atomicAdd(&centroids_out[idx], s_partial[idx]);
    }
    for (int idx = tid; idx < k; idx += blockDim.x) {
        atomicAdd(&counts[idx], s_counts[idx]);
    }
}

__global__ void normalize_centroids(
    int k, int dim,
    float* centroids,
    const int* counts)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= k) return;

    int cnt = counts[c];
    if (cnt == 0) return;

    int base = c * dim;
    float inv = 1.0f / cnt;
    for (int d = 0; d < dim; ++d) {
        centroids[base + d] *= inv;
    }
}