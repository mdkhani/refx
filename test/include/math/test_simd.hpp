#ifndef _REFX_TEST_SIMD_
#define _REFX_TEST_SIMD_

#include <gtest/gtest.h>
#include <refx/geometry/vector.h>
#include <refx/frames/frames.h>
#include <cmath>

/**
 * @file test_simd.hpp
 * @brief Tests for SIMD-optimized vector operations
 * @details These tests verify that SIMD optimizations produce the same results
 * as scalar operations, within acceptable floating-point error margins.
 */

namespace refx {
namespace test {

// Tolerance for floating-point comparisons
constexpr float FLOAT_TOLERANCE = 1e-6f;
constexpr double DOUBLE_TOLERANCE = 1e-12;

/**
 * @brief Test SIMD-optimized vector dot product (float)
 */
TEST(SimdOperations, DotProductFloat) {
    Vector3D<ned, float> a(1.0f, 2.0f, 3.0f);
    Vector3D<ned, float> b(4.0f, 5.0f, 6.0f);

    float result = dot(a, b);
    float expected = 1.0f * 4.0f + 2.0f * 5.0f + 3.0f * 6.0f;  // 32.0f

    EXPECT_NEAR(result, expected, FLOAT_TOLERANCE);
}

/**
 * @brief Test SIMD-optimized vector dot product (double)
 */
TEST(SimdOperations, DotProductDouble) {
    Vector3D<ned, double> a(1.0, 2.0, 3.0);
    Vector3D<ned, double> b(4.0, 5.0, 6.0);

    double result = dot(a, b);
    double expected = 1.0 * 4.0 + 2.0 * 5.0 + 3.0 * 6.0;  // 32.0

    EXPECT_NEAR(result, expected, DOUBLE_TOLERANCE);
}

/**
 * @brief Test SIMD-optimized vector cross product (float)
 */
TEST(SimdOperations, CrossProductFloat) {
    Vector3D<ned, float> a(1.0f, 0.0f, 0.0f);
    Vector3D<ned, float> b(0.0f, 1.0f, 0.0f);

    Vector3D<ned, float> result = cross(a, b);

    // Expected: (0, 0, 1)
    EXPECT_NEAR(result.north(), 0.0f, FLOAT_TOLERANCE);
    EXPECT_NEAR(result.east(), 0.0f, FLOAT_TOLERANCE);
    EXPECT_NEAR(result.down(), 1.0f, FLOAT_TOLERANCE);
}

/**
 * @brief Test SIMD-optimized vector cross product (double)
 */
TEST(SimdOperations, CrossProductDouble) {
    Vector3D<ned, double> a(1.0, 0.0, 0.0);
    Vector3D<ned, double> b(0.0, 1.0, 0.0);

    Vector3D<ned, double> result = cross(a, b);

    // Expected: (0, 0, 1)
    EXPECT_NEAR(result.north(), 0.0, DOUBLE_TOLERANCE);
    EXPECT_NEAR(result.east(), 0.0, DOUBLE_TOLERANCE);
    EXPECT_NEAR(result.down(), 1.0, DOUBLE_TOLERANCE);
}

/**
 * @brief Test SIMD-optimized vector norm (float)
 */
TEST(SimdOperations, NormFloat) {
    Vector3D<ned, float> a(3.0f, 4.0f, 0.0f);

    float result = a.norm();
    float expected = 5.0f;  // sqrt(3^2 + 4^2) = 5

    EXPECT_NEAR(result, expected, FLOAT_TOLERANCE);
}

/**
 * @brief Test SIMD-optimized vector norm (double)
 */
TEST(SimdOperations, NormDouble) {
    Vector3D<ned, double> a(3.0, 4.0, 0.0);

    double result = a.norm();
    double expected = 5.0;  // sqrt(3^2 + 4^2) = 5

    EXPECT_NEAR(result, expected, DOUBLE_TOLERANCE);
}

/**
 * @brief Test SIMD-optimized vector addition (float)
 */
TEST(SimdOperations, VectorAdditionFloat) {
    Vector3D<ned, float> a(1.0f, 2.0f, 3.0f);
    Vector3D<ned, float> b(4.0f, 5.0f, 6.0f);

    Vector3D<ned, float> result = a + b;

    EXPECT_NEAR(result.north(), 5.0f, FLOAT_TOLERANCE);
    EXPECT_NEAR(result.east(), 7.0f, FLOAT_TOLERANCE);
    EXPECT_NEAR(result.down(), 9.0f, FLOAT_TOLERANCE);
}

/**
 * @brief Test SIMD-optimized vector addition (double)
 */
TEST(SimdOperations, VectorAdditionDouble) {
    Vector3D<ned, double> a(1.0, 2.0, 3.0);
    Vector3D<ned, double> b(4.0, 5.0, 6.0);

    Vector3D<ned, double> result = a + b;

    EXPECT_NEAR(result.north(), 5.0, DOUBLE_TOLERANCE);
    EXPECT_NEAR(result.east(), 7.0, DOUBLE_TOLERANCE);
    EXPECT_NEAR(result.down(), 9.0, DOUBLE_TOLERANCE);
}

/**
 * @brief Test SIMD-optimized vector subtraction (float)
 */
TEST(SimdOperations, VectorSubtractionFloat) {
    Vector3D<ned, float> a(4.0f, 5.0f, 6.0f);
    Vector3D<ned, float> b(1.0f, 2.0f, 3.0f);

    Vector3D<ned, float> result = a - b;

    EXPECT_NEAR(result.north(), 3.0f, FLOAT_TOLERANCE);
    EXPECT_NEAR(result.east(), 3.0f, FLOAT_TOLERANCE);
    EXPECT_NEAR(result.down(), 3.0f, FLOAT_TOLERANCE);
}

/**
 * @brief Test SIMD-optimized vector subtraction (double)
 */
TEST(SimdOperations, VectorSubtractionDouble) {
    Vector3D<ned, double> a(4.0, 5.0, 6.0);
    Vector3D<ned, double> b(1.0, 2.0, 3.0);

    Vector3D<ned, double> result = a - b;

    EXPECT_NEAR(result.north(), 3.0, DOUBLE_TOLERANCE);
    EXPECT_NEAR(result.east(), 3.0, DOUBLE_TOLERANCE);
    EXPECT_NEAR(result.down(), 3.0, DOUBLE_TOLERANCE);
}

/**
 * @brief Test SIMD-optimized scalar multiplication (float)
 */
TEST(SimdOperations, ScalarMultiplicationFloat) {
    Vector3D<ned, float> a(1.0f, 2.0f, 3.0f);
    float scalar = 2.5f;

    Vector3D<ned, float> result = a * scalar;

    EXPECT_NEAR(result.north(), 2.5f, FLOAT_TOLERANCE);
    EXPECT_NEAR(result.east(), 5.0f, FLOAT_TOLERANCE);
    EXPECT_NEAR(result.down(), 7.5f, FLOAT_TOLERANCE);
}

/**
 * @brief Test SIMD-optimized scalar multiplication (double)
 */
TEST(SimdOperations, ScalarMultiplicationDouble) {
    Vector3D<ned, double> a(1.0, 2.0, 3.0);
    double scalar = 2.5;

    Vector3D<ned, double> result = a * scalar;

    EXPECT_NEAR(result.north(), 2.5, DOUBLE_TOLERANCE);
    EXPECT_NEAR(result.east(), 5.0, DOUBLE_TOLERANCE);
    EXPECT_NEAR(result.down(), 7.5, DOUBLE_TOLERANCE);
}

/**
 * @brief Test SIMD operations with different frame types
 */
TEST(SimdOperations, DifferentFrames) {
    Vector3D<enu, float> a(1.0f, 2.0f, 3.0f);
    Vector3D<enu, float> b(4.0f, 5.0f, 6.0f);

    float dot_result = dot(a, b);
    EXPECT_NEAR(dot_result, 32.0f, FLOAT_TOLERANCE);

    Vector3D<frd, double> c(1.0, 0.0, 0.0);
    Vector3D<frd, double> d(0.0, 1.0, 0.0);

    Vector3D<frd, double> cross_result = cross(c, d);
    EXPECT_NEAR(cross_result.forward(), 0.0, DOUBLE_TOLERANCE);
    EXPECT_NEAR(cross_result.right(), 0.0, DOUBLE_TOLERANCE);
    EXPECT_NEAR(cross_result.down(), 1.0, DOUBLE_TOLERANCE);
}

/**
 * @brief Test SIMD operations with edge cases
 */
TEST(SimdOperations, EdgeCases) {
    // Zero vectors
    Vector3D<ned, float> zero(0.0f, 0.0f, 0.0f);
    EXPECT_NEAR(zero.norm(), 0.0f, FLOAT_TOLERANCE);

    // Unit vectors
    Vector3D<ned, double> unit(1.0, 0.0, 0.0);
    EXPECT_NEAR(unit.norm(), 1.0, DOUBLE_TOLERANCE);

    // Negative values
    Vector3D<ned, float> neg(-1.0f, -2.0f, -3.0f);
    Vector3D<ned, float> pos(1.0f, 2.0f, 3.0f);
    Vector3D<ned, float> sum = neg + pos;

    EXPECT_NEAR(sum.north(), 0.0f, FLOAT_TOLERANCE);
    EXPECT_NEAR(sum.east(), 0.0f, FLOAT_TOLERANCE);
    EXPECT_NEAR(sum.down(), 0.0f, FLOAT_TOLERANCE);
}

/**
 * @brief Test complex SIMD operation combinations
 */
TEST(SimdOperations, ComplexOperations) {
    Vector3D<ned, double> a(1.0, 2.0, 3.0);
    Vector3D<ned, double> b(4.0, 5.0, 6.0);
    Vector3D<ned, double> c(7.0, 8.0, 9.0);

    // Test combination: (a + b) · c
    Vector3D<ned, double> sum = a + b;
    double result = dot(sum, c);
    double expected = (1.0 + 4.0) * 7.0 + (2.0 + 5.0) * 8.0 + (3.0 + 6.0) * 9.0;

    EXPECT_NEAR(result, expected, DOUBLE_TOLERANCE);

    // Test combination: (a × b) · c (scalar triple product)
    Vector3D<ned, double> cross_result = cross(a, b);
    double triple = dot(cross_result, c);

    // Scalar triple product should equal determinant of [a, b, c]
    // For these specific values, it should be 0 (coplanar vectors)
    EXPECT_NEAR(triple, 0.0, 1e-10);  // Larger tolerance due to accumulated error
}

/**
 * @brief Performance comparison test (informational)
 * @details This test doesn't assert anything but measures relative performance
 */
TEST(SimdOperations, PerformanceCheck) {
    constexpr int ITERATIONS = 10000;

    Vector3D<ned, float> a(1.0f, 2.0f, 3.0f);
    Vector3D<ned, float> b(4.0f, 5.0f, 6.0f);

    float sum = 0.0f;
    for (int i = 0; i < ITERATIONS; ++i) {
        sum += dot(a, b);
    }

    // Just verify the result is consistent
    EXPECT_NEAR(sum / ITERATIONS, 32.0f, FLOAT_TOLERANCE);

#ifdef REFX_ENABLE_SIMD_SUPPORT
    // If SIMD is enabled, print a message
    std::cout << "SIMD optimizations are ENABLED for this test run" << std::endl;
#else
    std::cout << "SIMD optimizations are DISABLED for this test run" << std::endl;
#endif
}

}  // namespace test
}  // namespace refx

#endif  /* _REFX_TEST_SIMD_ */
