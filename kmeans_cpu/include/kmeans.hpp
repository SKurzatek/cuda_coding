#pragma once

#include <vector>
#include <iostream>
#include <cstdlib>

// Simple params struct (optional but nice)
struct KMeansParams {
    int n_points;
    int dim;
    int k;
    int max_iters;
    float eps;
};

// CPU k-means interface
// points:    size n_points * dim (row-major: [p0_d0, p0_d1, ..., p1_d0, ...])
// centroids: size k * dim
// assignments: size n_points (cluster index for each point)
void kmeans_cpu(const float* points,
                int n_points,
                int dim,
                int k,
                int max_iters,
                float eps,
                int* assignments_out,
                float* centroids_out);

#define ASSERT_EQ(expected, actual)                                             \
    do {                                                                        \
        auto _e = (expected);                                                   \
        auto _a = (actual);                                                     \
        if (_e != _a) {                                                         \
            std::cerr << __FILE__ << ":" << __LINE__                            \
                      << " ASSERT_EQ failed: expected " << _e                   \
                      << " but got " << _a << std::endl;                        \
            std::exit(1);                                                       \
        }                                                                       \
    } while (0)

#define ASSERT_TRUE(cond)                                                       \
    do {                                                                        \
        if (!(cond)) {                                                          \
            std::cerr << __FILE__ << ":" << __LINE__                            \
                      << " ASSERT_TRUE failed: " << #cond << std::endl;         \
            std::exit(1);                                                       \
        }                                                                       \
    } while (0)