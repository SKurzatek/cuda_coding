#include <iostream>
#include <vector>
#include <random>
#include <chrono>
#include <fstream>
#include <cmath>
#include <algorithm>
#include <limits>
#include "kmeans.hpp"

void init_points_banana(std::vector<float>& points,
                        int n_points, int dim,
                        std::mt19937& rng)
{
    // "x" along the manifold
    std::normal_distribution<float> x_dist(0.0f, 4.0f);
    // noise added to curved direction
    std::normal_distribution<float> y_noise(0.0f, 2.5f);
    // extra noise for other dimensions
    std::normal_distribution<float> extra_noise(0.0f, 1.0f);

    // banana curvature strength (y ≈ a * x^2)
    const float a = 0.1f;

    for (int i = 0; i < n_points; ++i) {
        int off = i * dim;

        // 1) Draw x coordinate along the manifold
        float x = x_dist(rng);

        // 2) Curved "banana" in y: quadratic in x plus noise
        float y = a * x * x + y_noise(rng);

        if (dim >= 1) points[off + 0] = x;
        if (dim >= 2) points[off + 1] = y;

        // 3) For 3D, add a gentle sinusoidal "twist" along z
        if (dim >= 3) {
            float z = std::sin(x * 0.5f) * 2.0f + extra_noise(rng);
            points[off + 2] = z;
        }

        // 4) Any remaining dimensions: small independent noise
        for (int d = 3; d < dim; ++d) {
            points[off + d] = extra_noise(rng);
        }
    }
}

void init_centroids_above_manifold(std::vector<float>& centroids,
                                   int k, int dim,
                                   const std::vector<float>& points,
                                   int n_points,
                                   std::mt19937& rng)
{
    // Compute bounding box from points (only first 3 dims matter visually)
    float x_min = std::numeric_limits<float>::max();
    float x_max = std::numeric_limits<float>::lowest();
    float y_min = std::numeric_limits<float>::max();
    float y_max = std::numeric_limits<float>::lowest();
    float z_min = std::numeric_limits<float>::max();
    float z_max = std::numeric_limits<float>::lowest();

    for (int i = 0; i < n_points; ++i) {
        int off = i * dim;
        float x = points[off + 0];
        float y = (dim > 1) ? points[off + 1] : 0.0f;
        float z = (dim > 2) ? points[off + 2] : 0.0f;

        x_min = std::min(x_min, x);
        x_max = std::max(x_max, x);
        y_min = std::min(y_min, y);
        y_max = std::max(y_max, y);
        z_min = std::min(z_min, z);
        z_max = std::max(z_max, z);
    }

    float span_x = x_max - x_min;
    float span_y = y_max - y_min;
    float span_z = z_max - z_min;
    float span = std::max(span_x, std::max(span_y, span_z));
    float margin = 0.5f * span;

    // Sample x, z over the manifold extents
    std::uniform_real_distribution<float> x_unif(x_min, x_max);
    std::uniform_real_distribution<float> z_unif(z_min, z_max);
    // Put y clearly above the banana
    std::uniform_real_distribution<float> y_unif(y_max + margin, y_max + 2.0f * margin);
    // Small noise for extra dims
    std::normal_distribution<float> extra_noise(0.0f, 0.3f);

    for (int c = 0; c < k; ++c) {
        int off = c * dim;

        if (dim >= 1) centroids[off + 0] = x_unif(rng);
        if (dim >= 2) centroids[off + 1] = y_unif(rng);
        if (dim >= 3) centroids[off + 2] = z_unif(rng);

        for (int d = 3; d < dim; ++d) {
            centroids[off + d] = extra_noise(rng);
        }
    }
}

void save_points_history_csv(const std::string& filename,
                             const std::vector<float>& points,
                             int n_points, int dim,
                             const std::vector<std::vector<int>>& p_history,
                             int max_iters)
{
    if (dim != 2) return; // only 2D case
    std::ofstream out(filename);
    out << "iter,point,x,y,cluster\n";

    for (int it = 0; it < max_iters; ++it) {
        for (int i = 0; i < n_points; ++i) {
            int off = i * dim;
            float x = points[off + 0];
            float y = points[off + 1];
            int c = p_history[it][i];
            out << it << "," << i << "," << x << "," << y << "," << c << "\n";
        }
    }
}

void save_centroids_history_csv_with_init(
    const std::string& filename,
    const std::vector<float>& centroids_init,
    const std::vector<std::vector<float>>& c_history,
    int k, int dim, int max_iters)
{
    if (dim != 2) return;
    std::ofstream out(filename);
    out << "iter,cluster,x,y\n";

    // iter = 0 -> initial centroids
    for (int c = 0; c < k; ++c) {
        int off = c * dim;
        float x = centroids_init[off + 0];
        float y = centroids_init[off + 1];
        out << 0 << "," << c << "," << x << "," << y << "\n";
    }

    // iter = 1..max_iters -> history from GPU
    for (int it = 0; it < max_iters; ++it) {
        int iter_id = it + 1;
        for (int c = 0; c < k; ++c) {
            int off = c * dim;
            float x = c_history[it][off + 0];
            float y = c_history[it][off + 1];
            out << iter_id << "," << c << "," << x << "," << y << "\n";
        }
    }
}

void save_points_history_csv_3d(const std::string& filename,
                                const std::vector<float>& points,
                                int n_points, int dim,
                                const std::vector<std::vector<int>>& p_history,
                                int max_iters)
{
    if (dim != 3) return; // only 3D case
    std::ofstream out(filename);
    out << "iter,point,x,y,z,cluster\n";

    for (int it = 0; it < max_iters; ++it) {
        for (int i = 0; i < n_points; ++i) {
            int off = i * dim;
            float x = points[off + 0];
            float y = points[off + 1];
            float z = points[off + 2];
            int c   = p_history[it][i];
            out << it << "," << i << ","
                << x << "," << y << "," << z << ","
                << c << "\n";
        }
    }
}

void save_centroids_history_csv_3d_with_init(
    const std::string& filename,
    const std::vector<float>& centroids_init,
    const std::vector<std::vector<float>>& c_history,
    int k, int dim, int max_iters)
{
    if (dim != 3) return;
    std::ofstream out(filename);
    out << "iter,cluster,x,y,z\n";

    // iter = 0 -> initial centroids
    for (int c = 0; c < k; ++c) {
        int off = c * dim;
        float x = centroids_init[off + 0];
        float y = centroids_init[off + 1];
        float z = centroids_init[off + 2];
        out << 0 << "," << c << "," << x << "," << y << "," << z << "\n";
    }

    // iter = 1..max_iters -> history from GPU
    for (int it = 0; it < max_iters; ++it) {
        int iter_id = it + 1;
        const auto& centroids_it = c_history[it];
        for (int c = 0; c < k; ++c) {
            int off = c * dim;
            float x = centroids_it[off + 0];
            float y = centroids_it[off + 1];
            float z = centroids_it[off + 2];
            out << iter_id << "," << c << "," << x << "," << y << "," << z << "\n";
        }
    }
}

int main(int argc, char** argv) {
    int method      = 1;
    int n_points    = 10000;
    int dim         = 10;
    int k           = 10;
    int max_iters   = 20;
    float eps       = 0.001;
    int threads     = 256;
    int threads_k   = 128;

    if (argc > 1) method  = std::atoi(argv[1]);
    if (argc > 2) n_points  = std::atoi(argv[2]);
    if (argc > 3) dim       = std::atoi(argv[3]);
    if (argc > 4) k         = std::atoi(argv[4]);
    if (argc > 5) max_iters = std::atoi(argv[5]);
    if (argc > 6) eps       = std::atoi(argv[6]);
    if (argc > 7) threads   = std::atoi(argv[7]);
    if (argc > 8) threads_k = std::atoi(argv[8]);
    
    auto t0 = std::chrono::high_resolution_clock::now();
    // init
    std::vector<float> points(n_points * dim);
    std::mt19937 rng(42);
    // std::normal_distribution<float> dist(0.0f, 3.0f);
    /*
    for (int i = 0; i < n_points * dim; ++i) {
        points[i] = dist(rng);
    }
    */
    init_points_banana(points, n_points, dim, rng);
    std::vector<int> assignments(n_points);
    std::vector<float> centroids(k * dim);
    // with centroids clustered initially more interesting 
    // movement at the begining of the system
    // std::normal_distribution<float> dist2(0.0f, 3.0f);
    //std::normal_distribution<float> dist2(1.0f, 5.0f);
    //for (int i = 0; i < k * dim; ++i) {
    //    centroids[i] = dist2(rng);
    //}
    init_centroids_above_manifold(centroids, k, dim, points, n_points, rng);
    std::vector<float> centroids_init = centroids;
    auto t1 = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> ms = t1 - t0;
    std::vector<std::vector<float>> c_history(max_iters, std::vector<float>(k * dim));
    std::vector<std::vector<int>> p_history(max_iters, std::vector<int>(n_points));
    std::cout << "CPU init took: " << ms.count() << " ms\n";

    t0 = std::chrono::high_resolution_clock::now();

    kmeans_gpu(points.data(),
                method,
                n_points,
                dim,
                k,
                max_iters,
                eps,
                assignments.data(),
                centroids.data(),
                c_history,
                p_history,
                threads,
                threads_k);

    t1 = std::chrono::high_resolution_clock::now();
    ms = t1 - t0;
    std::cout << "GPU k-means took: " << ms.count() << " ms\n";

    std::cout << "p_history[0][0] = " << p_history[0][0] << "\n";
    std::cout << "c_history[0][0] = " << c_history[0][0] << "\n";
    
    std::cout << "\n";

    std::cout << "p_history[max_iters - 1][0] = " << p_history[max_iters - 1][0] << "\n";
    std::cout << "c_history[max_iters - 1][0] = " << c_history[max_iters - 1][0] << "\n";

    if (n_points <= 50000){
        save_points_history_csv("../data/points_history_3.csv",
        points, n_points, dim, p_history, max_iters);

        save_centroids_history_csv_with_init("../data/centroids_history_3.csv",
            centroids_init, c_history, k, dim, max_iters);

        save_points_history_csv_3d("../data/points_history_3d.csv",
            points, n_points, dim, p_history, max_iters);

        save_centroids_history_csv_3d_with_init("../data/centroids_history_3d.csv",
            centroids_init, c_history, k, dim, max_iters);
    }

    return 0;
}
