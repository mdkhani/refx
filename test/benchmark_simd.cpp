#include <chrono>
#include <iostream>
#include <iomanip>
#include <random>

#include <refx/geometry/vector.h>
#include <refx/frames/frames.h>

/**
 * @file benchmark_simd.cpp
 * @brief Simple benchmark for SIMD-optimized operations
 * @details This benchmark measures the performance of vector operations
 * with and without SIMD optimizations. It's a standalone executable that
 * can be run to see the performance improvements.
 */

using namespace refx;
using namespace std::chrono;

// Number of iterations for benchmarks
constexpr int ITERATIONS = 1000000;

// Random number generator
std::mt19937 rng(42);  // Fixed seed for reproducibility
std::uniform_real_distribution<float> dist_float(-10.0f, 10.0f);
std::uniform_real_distribution<double> dist_double(-10.0, 10.0);

/**
 * @brief Benchmark dot product operation
 */
template <typename T>
void benchmark_dot_product(const std::string& type_name) {
    Vector3D<ned, T> a(dist_float(rng), dist_float(rng), dist_float(rng));
    Vector3D<ned, T> b(dist_float(rng), dist_float(rng), dist_float(rng));

    auto start = high_resolution_clock::now();

    T sum = 0;
    for (int i = 0; i < ITERATIONS; ++i) {
        sum += dot(a, b);
    }

    auto end = high_resolution_clock::now();
    auto duration = duration_cast<microseconds>(end - start);

    std::cout << "  Dot Product (" << type_name << "): "
              << std::setw(10) << duration.count() << " µs"
              << " (sum: " << sum << ")" << std::endl;
}

/**
 * @brief Benchmark cross product operation
 */
template <typename T>
void benchmark_cross_product(const std::string& type_name) {
    Vector3D<ned, T> a(dist_float(rng), dist_float(rng), dist_float(rng));
    Vector3D<ned, T> b(dist_float(rng), dist_float(rng), dist_float(rng));

    auto start = high_resolution_clock::now();

    Vector3D<ned, T> result;
    for (int i = 0; i < ITERATIONS; ++i) {
        result = cross(a, b);
    }

    auto end = high_resolution_clock::now();
    auto duration = duration_cast<microseconds>(end - start);

    std::cout << "  Cross Product (" << type_name << "): "
              << std::setw(10) << duration.count() << " µs"
              << " (result.norm: " << result.norm() << ")" << std::endl;
}

/**
 * @brief Benchmark norm calculation
 */
template <typename T>
void benchmark_norm(const std::string& type_name) {
    Vector3D<ned, T> a(dist_float(rng), dist_float(rng), dist_float(rng));

    auto start = high_resolution_clock::now();

    T sum = 0;
    for (int i = 0; i < ITERATIONS; ++i) {
        sum += a.norm();
    }

    auto end = high_resolution_clock::now();
    auto duration = duration_cast<microseconds>(end - start);

    std::cout << "  Norm (" << type_name << "): "
              << std::setw(10) << duration.count() << " µs"
              << " (sum: " << sum << ")" << std::endl;
}

/**
 * @brief Benchmark vector addition
 */
template <typename T>
void benchmark_addition(const std::string& type_name) {
    Vector3D<ned, T> a(dist_float(rng), dist_float(rng), dist_float(rng));
    Vector3D<ned, T> b(dist_float(rng), dist_float(rng), dist_float(rng));

    auto start = high_resolution_clock::now();

    Vector3D<ned, T> result;
    for (int i = 0; i < ITERATIONS; ++i) {
        result = a + b;
    }

    auto end = high_resolution_clock::now();
    auto duration = duration_cast<microseconds>(end - start);

    std::cout << "  Addition (" << type_name << "): "
              << std::setw(10) << duration.count() << " µs"
              << " (result.norm: " << result.norm() << ")" << std::endl;
}

/**
 * @brief Benchmark scalar multiplication
 */
template <typename T>
void benchmark_scalar_mul(const std::string& type_name) {
    Vector3D<ned, T> a(dist_float(rng), dist_float(rng), dist_float(rng));
    T scalar = static_cast<T>(2.5);

    auto start = high_resolution_clock::now();

    Vector3D<ned, T> result;
    for (int i = 0; i < ITERATIONS; ++i) {
        result = a * scalar;
    }

    auto end = high_resolution_clock::now();
    auto duration = duration_cast<microseconds>(end - start);

    std::cout << "  Scalar Multiplication (" << type_name << "): "
              << std::setw(10) << duration.count() << " µs"
              << " (result.norm: " << result.norm() << ")" << std::endl;
}

/**
 * @brief Main benchmark runner
 */
int main() {
    std::cout << "\n";
    std::cout << "========================================\n";
    std::cout << "  refx SIMD Benchmark\n";
    std::cout << "========================================\n";
    std::cout << "Iterations per test: " << ITERATIONS << "\n";

#ifdef REFX_ENABLE_SIMD_SUPPORT
    std::cout << "SIMD Status: ENABLED\n";
    #if defined(REFX_HAVE_AVX)
        std::cout << "SIMD Type: AVX\n";
    #elif defined(REFX_HAVE_SSE41)
        std::cout << "SIMD Type: SSE4.1\n";
    #elif defined(REFX_HAVE_NEON)
        std::cout << "SIMD Type: NEON\n";
    #endif
#else
    std::cout << "SIMD Status: DISABLED (using scalar fallback)\n";
#endif

    std::cout << "========================================\n\n";

    std::cout << "Float Benchmarks:\n";
    benchmark_dot_product<float>("float");
    benchmark_cross_product<float>("float");
    benchmark_norm<float>("float");
    benchmark_addition<float>("float");
    benchmark_scalar_mul<float>("float");

    std::cout << "\nDouble Benchmarks:\n";
    benchmark_dot_product<double>("double");
    benchmark_cross_product<double>("double");
    benchmark_norm<double>("double");
    benchmark_addition<double>("double");
    benchmark_scalar_mul<double>("double");

    std::cout << "\n========================================\n";
    std::cout << "  Benchmark Complete\n";
    std::cout << "========================================\n\n";

    std::cout << "Note: To see SIMD performance gains:\n";
    std::cout << "  1. Build with SIMD enabled: cmake -DREFX_ENABLE_SIMD=ON ..\n";
    std::cout << "  2. Compare with SIMD disabled: cmake -DREFX_ENABLE_SIMD=OFF ..\n";
    std::cout << "  3. Expected improvement: 2-4x speedup for float operations\n\n";

    return 0;
}
