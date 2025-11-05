#ifndef _REFX_GEOMETRY_INTERNAL_SIMD_OPS_
#define _REFX_GEOMETRY_INTERNAL_SIMD_OPS_

#include "../../math/simd.h"
#include "vector_base.h"
#include <type_traits>

/**
 * @file simd_ops.h
 * @brief SIMD-optimized operations for geometry types
 * @details This file provides SIMD-accelerated implementations of common
 * vector operations. These functions automatically dispatch to SIMD or scalar
 * implementations based on compile-time feature detection.
 */

namespace refx {
namespace internal {

#ifdef REFX_ENABLE_SIMD_SUPPORT

/**
 * @brief SIMD-optimized 3D vector addition
 * @tparam T Scalar type (float or double)
 */
template <typename T>
inline std::enable_if_t<std::is_same_v<T, float>, std::array<T, 3>>
simd_vec3_add(const std::array<T, 3>& a, const std::array<T, 3>& b) {
    simd::simd_float va = simd::load_vec3(a.data());
    simd::simd_float vb = simd::load_vec3(b.data());
    simd::simd_float result = simd::add(va, vb);

    std::array<T, 3> output;
    simd::store_vec3(output.data(), result);
    return output;
}

template <typename T>
inline std::enable_if_t<std::is_same_v<T, double>, std::array<T, 3>>
simd_vec3_add(const std::array<T, 3>& a, const std::array<T, 3>& b) {
#if defined(REFX_HAVE_AVX)
    simd::simd_double va = simd::load_vec3_d(a.data());
    simd::simd_double vb = simd::load_vec3_d(b.data());
    simd::simd_double result = simd::add_d(va, vb);

    std::array<T, 3> output;
    simd::store_vec3_d(output.data(), result);
    return output;
#else
    // For SSE/NEON, double operations are less efficient, process in parts
    return {a[0] + b[0], a[1] + b[1], a[2] + b[2]};
#endif
}

/**
 * @brief SIMD-optimized 3D vector subtraction
 * @tparam T Scalar type (float or double)
 */
template <typename T>
inline std::enable_if_t<std::is_same_v<T, float>, std::array<T, 3>>
simd_vec3_sub(const std::array<T, 3>& a, const std::array<T, 3>& b) {
    simd::simd_float va = simd::load_vec3(a.data());
    simd::simd_float vb = simd::load_vec3(b.data());
    simd::simd_float result = simd::sub(va, vb);

    std::array<T, 3> output;
    simd::store_vec3(output.data(), result);
    return output;
}

template <typename T>
inline std::enable_if_t<std::is_same_v<T, double>, std::array<T, 3>>
simd_vec3_sub(const std::array<T, 3>& a, const std::array<T, 3>& b) {
#if defined(REFX_HAVE_AVX)
    simd::simd_double va = simd::load_vec3_d(a.data());
    simd::simd_double vb = simd::load_vec3_d(b.data());
    simd::simd_double result = simd::sub_d(va, vb);

    std::array<T, 3> output;
    simd::store_vec3_d(output.data(), result);
    return output;
#else
    return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
#endif
}

/**
 * @brief SIMD-optimized scalar multiplication
 * @tparam T Scalar type (float or double)
 */
template <typename T>
inline std::enable_if_t<std::is_same_v<T, float>, std::array<T, 3>>
simd_vec3_mul_scalar(const std::array<T, 3>& a, T scalar) {
    simd::simd_float va = simd::load_vec3(a.data());
    simd::simd_float result = simd::mul_scalar(va, scalar);

    std::array<T, 3> output;
    simd::store_vec3(output.data(), result);
    return output;
}

template <typename T>
inline std::enable_if_t<std::is_same_v<T, double>, std::array<T, 3>>
simd_vec3_mul_scalar(const std::array<T, 3>& a, T scalar) {
#if defined(REFX_HAVE_AVX)
    simd::simd_double va = simd::load_vec3_d(a.data());
    simd::simd_double result = simd::mul_scalar_d(va, scalar);

    std::array<T, 3> output;
    simd::store_vec3_d(output.data(), result);
    return output;
#else
    return {a[0] * scalar, a[1] * scalar, a[2] * scalar};
#endif
}

/**
 * @brief SIMD-optimized dot product
 * @tparam T Scalar type (float or double)
 */
template <typename T>
inline std::enable_if_t<std::is_same_v<T, float>, T>
simd_vec3_dot(const std::array<T, 3>& a, const std::array<T, 3>& b) {
    simd::simd_float va = simd::load_vec3(a.data());
    simd::simd_float vb = simd::load_vec3(b.data());
    return simd::dot3(va, vb);
}

template <typename T>
inline std::enable_if_t<std::is_same_v<T, double>, T>
simd_vec3_dot(const std::array<T, 3>& a, const std::array<T, 3>& b) {
    return simd::dot3_d(a.data(), b.data());
}

/**
 * @brief SIMD-optimized norm calculation
 * @tparam T Scalar type (float or double)
 */
template <typename T>
inline std::enable_if_t<std::is_same_v<T, float>, T>
simd_vec3_norm(const std::array<T, 3>& a) {
    simd::simd_float va = simd::load_vec3(a.data());
    return simd::norm3(va);
}

template <typename T>
inline std::enable_if_t<std::is_same_v<T, double>, T>
simd_vec3_norm(const std::array<T, 3>& a) {
    T dot = simd::dot3_d(a.data(), a.data());
    return std::sqrt(dot);
}

/**
 * @brief SIMD-optimized cross product
 * @tparam T Scalar type (float or double)
 * @details Cross product doesn't benefit as much from SIMD, but we provide
 * an implementation for completeness
 */
template <typename T>
inline std::array<T, 3> simd_vec3_cross(const std::array<T, 3>& a, const std::array<T, 3>& b) {
    // Cross product: (a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x)
    // This operation has data dependencies that limit SIMD benefits
    // We use a scalar implementation as it's often faster for this specific operation
    return {
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0]
    };
}

#else  // !REFX_ENABLE_SIMD_SUPPORT

// Scalar fallback implementations
template <typename T>
inline std::array<T, 3> simd_vec3_add(const std::array<T, 3>& a, const std::array<T, 3>& b) {
    return {a[0] + b[0], a[1] + b[1], a[2] + b[2]};
}

template <typename T>
inline std::array<T, 3> simd_vec3_sub(const std::array<T, 3>& a, const std::array<T, 3>& b) {
    return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}

template <typename T>
inline std::array<T, 3> simd_vec3_mul_scalar(const std::array<T, 3>& a, T scalar) {
    return {a[0] * scalar, a[1] * scalar, a[2] * scalar};
}

template <typename T>
inline T simd_vec3_dot(const std::array<T, 3>& a, const std::array<T, 3>& b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

template <typename T>
inline T simd_vec3_norm(const std::array<T, 3>& a) {
    return std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
}

template <typename T>
inline std::array<T, 3> simd_vec3_cross(const std::array<T, 3>& a, const std::array<T, 3>& b) {
    return {
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0]
    };
}

#endif  // REFX_ENABLE_SIMD_SUPPORT

}  // namespace internal
}  // namespace refx

#endif  /* _REFX_GEOMETRY_INTERNAL_SIMD_OPS_ */
