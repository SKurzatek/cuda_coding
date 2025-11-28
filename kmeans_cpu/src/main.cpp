#include "kmeans.hpp"

#include <random>
#include <chrono>

int main() {
    // problem setting
    KMeansParams params;
    params.n_points = 100000;
    params.dim      = 5;
    params.k        = 9;
    params.max_iters = 1000;
    params.eps = 0.0001;

    // allocate space for points
    std::vector<float> points(params.n_points * params.dim);
    // random generator with seed
    std::mt19937 rng(42);
    // normal distribution, \mu = 0, \sigma = 1
    std::normal_distribution<float> dist(0.0f, 1.0f);

    // fill allocated space with values from generator
    for (int i = 0; i < params.n_points * params.dim; ++i) {
        points[i] = dist(rng);
    }

    // point labels, centroid group belonging
    std::vector<int> assignments(params.n_points);
    // centroid coordiantes initialization
    std::vector<float> centroids(params.k * params.dim);

    // starting timestamp
    auto t0 = std::chrono::high_resolution_clock::now();

    // run algo
    kmeans_cpu(points.data(),           // pointer to data
               params.n_points,
               params.dim,
               params.k,
               params.max_iters,
               params.eps,
               assignments.data(),      // pointer to assignments array
               centroids.data());       // pointer to centroid coords

    // end timestamp 
    auto t1 = std::chrono::high_resolution_clock::now();
    // evaluate time
    std::chrono::duration<double, std::milli> ms = t1 - t0;

    std::cout << "CPU k-means finished in " << ms.count() << " ms\n";

    // print centroid coords
    std::cout << "Centroids:\n";
    for (int c = 0; c < params.k; ++c) {
        std::cout << "  C" << c << ": ";
        for (int d = 0; d < params.dim; ++d) {
            std::cout << centroids[c * params.dim + d] << " ";
        }
        std::cout << "\n";
    }

    // test check
    ASSERT_TRUE(params.n_points > 0);

    std::cout << "Done.\n";
    return 0;
}
