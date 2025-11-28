#include "kmeans.hpp"

#include <random>
#include <limits>
#include <cmath>
#include <cstring> // for std::memset

// squared distance between point i and centroid c
static float distance_sq(const float* points,
                         const float* centroids,
                         int i_point,
                         int i_centroid,
                         int dim)
{
    float dist = 0.0f;
    // index where coordinates of i-th point start
    int p_offset = i_point * dim;
    int c_offset = i_centroid * dim;
    for (int d = 0; d < dim; ++d) {
        float diff = points[p_offset + d] - centroids[c_offset + d];
        dist += diff * diff;
    }
    return dist;
}

// pick first k points as centroids
static void init_centroids(const float* points,
                           int n_points,
                           int dim,
                           int k,
                           float* centroids)
{
    int copy_n = std::min(n_points, k);
    for (int i = 0; i < copy_n; ++i) {
        std::memcpy(centroids + i * dim,
                    points + i * dim,
                    sizeof(float) * dim);
    }

    // If k > n_points, just duplicate last point
    for (int i = copy_n; i < k; ++i) {
        std::memcpy(centroids + i * dim,
                    points + (copy_n - 1) * dim,
                    sizeof(float) * dim);
    }
}

void kmeans_cpu(const float* points,
                int n_points,
                int dim,
                int k,
                int max_iters,
                float eps,
                int* assignments_out,
                float* centroids_out)
{
    if (n_points == 0 || k <= 0) {
        return;
    }

    // temporary buffers
    std::vector<int> assignments(n_points, -1);
    std::vector<float> centroids(k * dim, 0.0f);
    std::vector<float> new_centroids(k * dim, 0.0f);
    std::vector<int> counts(k, 0);

    // init
    init_centroids(points, n_points, dim, k, centroids.data());

    // k-means
    for (int iter = 0; iter < max_iters; ++iter) {
        bool any_changed = false;

        // point label to the nearest centroid
        for (int i = 0; i < n_points; ++i) {
            // not elegant
            float best_dist = std::numeric_limits<float>::max();
            int best_k = 0;

            for (int c = 0; c < k; ++c) {
                float dist = distance_sq(points, centroids.data(), i, c, dim);
                if (dist < best_dist) {
                    best_dist = dist;
                    best_k = c;
                }
            }

            if (assignments[i] != best_k) {
                assignments[i] = best_k;
                any_changed = true;
            }
        }

        // if no assignment changed, we converged
        // TD DO: if overall centroid change < params.eps
        if (!any_changed && iter > 0) {
            std::cout << "Assigning Condition. Converged at iteration " << iter << "\n";
            break;
        }

        // move the centroid to the center of mass of a cluster of points 
        // assigned to it
        std::fill(new_centroids.begin(), new_centroids.end(), 0.0f);
        std::fill(counts.begin(), counts.end(), 0);

        for (int i = 0; i < n_points; ++i) {
            int cluster = assignments[i];
            int p_offset = i * dim;
            int c_offset = cluster * dim;
            for (int d = 0; d < dim; ++d) {
                new_centroids[c_offset + d] += points[p_offset + d];
            }
            counts[cluster]++;
        }

        for (int c = 0; c < k; ++c) {
            int c_offset = c * dim;
            if (counts[c] > 0) {
                float inv = 1.0f / counts[c];
                for (int d = 0; d < dim; ++d) {
                    new_centroids[c_offset + d] *= inv;
                }
            } else {
                // If a cluster got no points, leave it as old centroid
                for (int d = 0; d < dim; ++d) {
                    new_centroids[c_offset + d] = centroids[c_offset + d];
                }
            }
        }

        float total_change = 0;
        for (int cc = 0; cc < dim * k; cc++) {
            total_change += (centroids[cc] - new_centroids[cc])*(centroids[cc] - new_centroids[cc]);
        }
        /*
        std::cout << centroids[0] << "\n";
        std::cout << new_centroids[0] << "\n";
        std::cout << centroids[0] - new_centroids[0] << "\n";
        std::cout << abs(0.2) << "\n";
        std::cout << abs(centroids[0] - new_centroids[0]) << "\n";
        std::cout << "total_change" << "\n";
        std::cout << total_change << "\n";
        std::cout << "eps" << "\n";
        std::cout << eps << "\n";
        */
        centroids.swap(new_centroids);
        if (total_change < eps) {
            std::cout << "Epsilon Condition. Converged at iteration " << iter << "\n";
            break;
        }

        
    }

    // copy results out
    if (assignments_out) {
        std::memcpy(assignments_out,
                    assignments.data(),
                    sizeof(int) * n_points);
    }
    if (centroids_out) {
        std::memcpy(centroids_out,
                    centroids.data(),
                    sizeof(float) * k * dim);
    }
}
