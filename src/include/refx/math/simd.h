#ifndef _REFX_MATH_SIMD_
#define _REFX_MATH_SIMD_

#include <cmath>
#include <array>

/**
 * @file simd.h
 * @brief SIMD abstraction layer for vectorized operations
 * @details This file provides a unified interface for SIMD operations across
 * different architectures (SSE, AVX, NEON). It automatically selects the best
 * available instruction set at compile time.
 *
 * The SIMD operations are designed to work with 3D vectors by padding them to
 * 4 elements for proper alignment and performance.
 *
 * @note This is enabled automatically when REFX_ENABLE_SIMD_SUPPORT is defined
 * by the CMake build system.
 */

namespace refx {
namespace simd {

#ifdef REFX_ENABLE_SIMD_SUPPORT

// Platform-specific includes
#if defined(REFX_HAVE_AVX)
    #include <immintrin.h>
    #define REFX_SIMD_WIDTH 8
    using simd_float = __m256;
    using simd_double = __m256d;
#elif defined(REFX_HAVE_SSE41)
    #include <smmintrin.h>
    #define REFX_SIMD_WIDTH 4
    using simd_float = __m128;
    using simd_double = __m128d;
#elif defined(REFX_HAVE_NEON)
    #include <arm_neon.h>
    #define REFX_SIMD_WIDTH 4
    using simd_float = float32x4_t;
    using simd_double = float64x2_t;  // NEON double support is limited
#endif

/**
 * @brief SIMD vector type for 3D operations (padded to 4 elements)
 * @tparam T Scalar type (float or double)
 */
template <typename T>
struct alignas(16) Vec3 {
    T data[4];  // Padded to 4 for SIMD alignment

    Vec3() = default;
    Vec3(T x, T y, T z) : data{x, y, z, T(0)} {}
    Vec3(const std::array<T, 3>& arr) : data{arr[0], arr[1], arr[2], T(0)} {}

    T& x() { return data[0]; }
    T& y() { return data[1]; }
    T& z() { return data[2]; }

    T x() const { return data[0]; }
    T y() const { return data[1]; }
    T z() const { return data[2]; }
};

// ============================================================================
// Float SIMD Operations
// ============================================================================

/**
 * @brief Load 3D vector into SIMD register (float)
 */
inline simd_float load_vec3(const float* ptr) {
#if defined(REFX_HAVE_AVX)
    return _mm256_set_ps(0.0f, 0.0f, 0.0f, 0.0f, 0.0f, ptr[2], ptr[1], ptr[0]);
#elif defined(REFX_HAVE_SSE41)
    return _mm_set_ps(0.0f, ptr[2], ptr[1], ptr[0]);
#elif defined(REFX_HAVE_NEON)
    float temp[4] = {ptr[0], ptr[1], ptr[2], 0.0f};
    return vld1q_f32(temp);
#endif
}

/**
 * @brief Store SIMD register to 3D vector (float)
 */
inline void store_vec3(float* ptr, simd_float v) {
#if defined(REFX_HAVE_AVX)
    alignas(32) float temp[8];
    _mm256_store_ps(temp, v);
    ptr[0] = temp[0];
    ptr[1] = temp[1];
    ptr[2] = temp[2];
#elif defined(REFX_HAVE_SSE41)
    alignas(16) float temp[4];
    _mm_store_ps(temp, v);
    ptr[0] = temp[0];
    ptr[1] = temp[1];
    ptr[2] = temp[2];
#elif defined(REFX_HAVE_NEON)
    alignas(16) float temp[4];
    vst1q_f32(temp, v);
    ptr[0] = temp[0];
    ptr[1] = temp[1];
    ptr[2] = temp[2];
#endif
}

/**
 * @brief SIMD add operation (float)
 */
inline simd_float add(simd_float a, simd_float b) {
#if defined(REFX_HAVE_AVX)
    return _mm256_add_ps(a, b);
#elif defined(REFX_HAVE_SSE41)
    return _mm_add_ps(a, b);
#elif defined(REFX_HAVE_NEON)
    return vaddq_f32(a, b);
#endif
}

/**
 * @brief SIMD subtract operation (float)
 */
inline simd_float sub(simd_float a, simd_float b) {
#if defined(REFX_HAVE_AVX)
    return _mm256_sub_ps(a, b);
#elif defined(REFX_HAVE_SSE41)
    return _mm_sub_ps(a, b);
#elif defined(REFX_HAVE_NEON)
    return vsubq_f32(a, b);
#endif
}

/**
 * @brief SIMD multiply operation (float)
 */
inline simd_float mul(simd_float a, simd_float b) {
#if defined(REFX_HAVE_AVX)
    return _mm256_mul_ps(a, b);
#elif defined(REFX_HAVE_SSE41)
    return _mm_mul_ps(a, b);
#elif defined(REFX_HAVE_NEON)
    return vmulq_f32(a, b);
#endif
}

/**
 * @brief SIMD divide operation (float)
 */
inline simd_float div(simd_float a, simd_float b) {
#if defined(REFX_HAVE_AVX)
    return _mm256_div_ps(a, b);
#elif defined(REFX_HAVE_SSE41)
    return _mm_div_ps(a, b);
#elif defined(REFX_HAVE_NEON)
    // NEON doesn't have direct division, use reciprocal approximation
    float32x4_t reciprocal = vrecpeq_f32(b);
    reciprocal = vmulq_f32(vrecpsq_f32(b, reciprocal), reciprocal);
    return vmulq_f32(a, reciprocal);
#endif
}

/**
 * @brief SIMD scalar multiply (float)
 */
inline simd_float mul_scalar(simd_float a, float scalar) {
#if defined(REFX_HAVE_AVX)
    return _mm256_mul_ps(a, _mm256_set1_ps(scalar));
#elif defined(REFX_HAVE_SSE41)
    return _mm_mul_ps(a, _mm_set1_ps(scalar));
#elif defined(REFX_HAVE_NEON)
    return vmulq_n_f32(a, scalar);
#endif
}

/**
 * @brief SIMD dot product for 3D vectors (float)
 */
inline float dot3(simd_float a, simd_float b) {
#if defined(REFX_HAVE_AVX)
    simd_float prod = _mm256_mul_ps(a, b);
    alignas(32) float temp[8];
    _mm256_store_ps(temp, prod);
    return temp[0] + temp[1] + temp[2];
#elif defined(REFX_HAVE_SSE41)
    simd_float prod = _mm_mul_ps(a, b);
    alignas(16) float temp[4];
    _mm_store_ps(temp, temp);
    return temp[0] + temp[1] + temp[2];
#elif defined(REFX_HAVE_NEON)
    float32x4_t prod = vmulq_f32(a, b);
    // Sum first 3 elements
    float32x2_t sum = vpadd_f32(vget_low_f32(prod), vget_high_f32(prod));
    return vget_lane_f32(sum, 0) + vget_lane_f32(sum, 1);
#endif
}

/**
 * @brief SIMD squared norm for 3D vectors (float)
 */
inline float norm_squared3(simd_float a) {
    return dot3(a, a);
}

/**
 * @brief SIMD norm for 3D vectors (float)
 */
inline float norm3(simd_float a) {
    return std::sqrt(norm_squared3(a));
}

// ============================================================================
// Double SIMD Operations
// ============================================================================

/**
 * @brief Load 3D vector into SIMD register (double)
 */
inline simd_double load_vec3_d(const double* ptr) {
#if defined(REFX_HAVE_AVX)
    return _mm256_set_pd(0.0, ptr[2], ptr[1], ptr[0]);
#elif defined(REFX_HAVE_SSE41)
    return _mm_set_pd(ptr[1], ptr[0]);
#elif defined(REFX_HAVE_NEON)
    return vld1q_f64(ptr);
#endif
}

/**
 * @brief Store SIMD register to 3D vector (double)
 */
inline void store_vec3_d(double* ptr, simd_double v) {
#if defined(REFX_HAVE_AVX)
    alignas(32) double temp[4];
    _mm256_store_pd(temp, v);
    ptr[0] = temp[0];
    ptr[1] = temp[1];
    ptr[2] = temp[2];
#elif defined(REFX_HAVE_SSE41)
    alignas(16) double temp[2];
    _mm_store_pd(temp, v);
    ptr[0] = temp[0];
    ptr[1] = temp[1];
#elif defined(REFX_HAVE_NEON)
    vst1q_f64(ptr, v);
#endif
}

/**
 * @brief SIMD add operation (double)
 */
inline simd_double add_d(simd_double a, simd_double b) {
#if defined(REFX_HAVE_AVX)
    return _mm256_add_pd(a, b);
#elif defined(REFX_HAVE_SSE41)
    return _mm_add_pd(a, b);
#elif defined(REFX_HAVE_NEON)
    return vaddq_f64(a, b);
#endif
}

/**
 * @brief SIMD subtract operation (double)
 */
inline simd_double sub_d(simd_double a, simd_double b) {
#if defined(REFX_HAVE_AVX)
    return _mm256_sub_pd(a, b);
#elif defined(REFX_HAVE_SSE41)
    return _mm_sub_pd(a, b);
#elif defined(REFX_HAVE_NEON)
    return vsubq_f64(a, b);
#endif
}

/**
 * @brief SIMD multiply operation (double)
 */
inline simd_double mul_d(simd_double a, simd_double b) {
#if defined(REFX_HAVE_AVX)
    return _mm256_mul_pd(a, b);
#elif defined(REFX_HAVE_SSE41)
    return _mm_mul_pd(a, b);
#elif defined(REFX_HAVE_NEON)
    return vmulq_f64(a, b);
#endif
}

/**
 * @brief SIMD divide operation (double)
 */
inline simd_double div_d(simd_double a, simd_double b) {
#if defined(REFX_HAVE_AVX)
    return _mm256_div_pd(a, b);
#elif defined(REFX_HAVE_SSE41)
    return _mm_div_pd(a, b);
#elif defined(REFX_HAVE_NEON)
    return vdivq_f64(a, b);
#endif
}

/**
 * @brief SIMD scalar multiply (double)
 */
inline simd_double mul_scalar_d(simd_double a, double scalar) {
#if defined(REFX_HAVE_AVX)
    return _mm256_mul_pd(a, _mm256_set1_pd(scalar));
#elif defined(REFX_HAVE_SSE41)
    return _mm_mul_pd(a, _mm_set1_pd(scalar));
#elif defined(REFX_HAVE_NEON)
    return vmulq_n_f64(a, scalar);
#endif
}

/**
 * @brief SIMD dot product for 3D vectors (double)
 * @note For double precision, we may need multiple SIMD registers depending on the architecture
 */
inline double dot3_d(const double* a, const double* b) {
#if defined(REFX_HAVE_AVX)
    simd_double va = load_vec3_d(a);
    simd_double vb = load_vec3_d(b);
    simd_double prod = _mm256_mul_pd(va, vb);
    alignas(32) double temp[4];
    _mm256_store_pd(temp, prod);
    return temp[0] + temp[1] + temp[2];
#elif defined(REFX_HAVE_SSE41)
    // SSE can only hold 2 doubles, so we need to do this in two parts
    __m128d ab_low = _mm_load_pd(a);
    __m128d bb_low = _mm_load_pd(b);
    __m128d prod_low = _mm_mul_pd(ab_low, bb_low);

    double temp[2];
    _mm_store_pd(temp, prod_low);
    return temp[0] + temp[1] + (a[2] * b[2]);
#elif defined(REFX_HAVE_NEON)
    float64x2_t va_low = vld1q_f64(a);
    float64x2_t vb_low = vld1q_f64(b);
    float64x2_t prod = vmulq_f64(va_low, vb_low);
    return vgetq_lane_f64(prod, 0) + vgetq_lane_f64(prod, 1) + (a[2] * b[2]);
#endif
}

#else  // !REFX_ENABLE_SIMD_SUPPORT

// Scalar fallback implementations
template <typename T>
struct Vec3 {
    T data[3];

    Vec3() = default;
    Vec3(T x, T y, T z) : data{x, y, z} {}
    Vec3(const std::array<T, 3>& arr) : data{arr[0], arr[1], arr[2]} {}

    T& x() { return data[0]; }
    T& y() { return data[1]; }
    T& z() { return data[2]; }

    T x() const { return data[0]; }
    T y() const { return data[1]; }
    T z() const { return data[2]; }
};

#endif  // REFX_ENABLE_SIMD_SUPPORT

}  // namespace simd
}  // namespace refx

#endif  /* _REFX_MATH_SIMD_ */
