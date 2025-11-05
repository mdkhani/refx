# SIMD Optimizations in refx

## Overview

The refx library includes optional SIMD (Single Instruction Multiple Data) optimizations that can significantly improve the performance of vector operations. SIMD support is automatically detected and enabled at compile time based on your processor's capabilities.

## Supported Architectures

- **x86/x86_64**: SSE4.1 and AVX instruction sets
- **ARM**: NEON instruction set
- **Fallback**: Scalar implementations for all other architectures

## Performance Benefits

SIMD optimizations provide significant performance improvements for common vector operations:

| Operation | Expected Speedup |
|-----------|-----------------|
| Dot Product | 2-4x |
| Vector Addition/Subtraction | 2-3x |
| Scalar Multiplication | 2-3x |
| Norm Calculation | 2-4x |
| Cross Product | 1-2x (limited by data dependencies) |

**Note**: Actual performance gains depend on your processor, compiler optimization flags, and workload characteristics.

## Enabling SIMD Support

### Default Behavior

SIMD support is **enabled by default**. The build system will automatically detect your processor's SIMD capabilities and enable the appropriate optimizations.

### Building with SIMD Enabled

```bash
mkdir build
cd build
cmake -DREFX_ENABLE_SIMD=ON ..
make
```

### Building without SIMD

To disable SIMD optimizations and use scalar implementations:

```bash
cmake -DREFX_ENABLE_SIMD=OFF ..
make
```

### Verifying SIMD Support

After building, you can verify which SIMD instruction set was detected:

```bash
# Check CMake configuration output
cmake .. | grep SIMD

# Expected output (example):
# -- SSE4.1 support enabled
# -- SIMD optimizations enabled
```

## Usage

SIMD optimizations are **completely transparent** to the user. No code changes are required to benefit from SIMD acceleration:

```cpp
#include <refx/refx.h>

using namespace refx;

// These operations automatically use SIMD when available
Vector3D<ned, float> a(1.0f, 2.0f, 3.0f);
Vector3D<ned, float> b(4.0f, 5.0f, 6.0f);

// Automatically SIMD-accelerated operations
float dot_product = dot(a, b);
Vector3D<ned, float> sum = a + b;
Vector3D<ned, float> scaled = a * 2.5f;
float magnitude = a.norm();
Vector3D<ned, float> cross_product = cross(a, b);
```

## Optimized Operations

The following operations benefit from SIMD acceleration:

### Vector Operations
- ✅ Vector addition (`a + b`)
- ✅ Vector subtraction (`a - b`)
- ✅ Scalar multiplication (`a * scalar`, `scalar * a`)
- ✅ Scalar division (`a / scalar`)

### Vector Functions
- ✅ Dot product (`dot(a, b)`)
- ✅ Cross product (`cross(a, b)`)
- ✅ Norm/magnitude (`a.norm()`)

### Type Support
- ✅ `float` (best performance on all platforms)
- ✅ `double` (best performance on AVX, limited on SSE/NEON)

## Benchmarking

A benchmark tool is provided to measure SIMD performance on your system:

```bash
# Build the benchmark
cd build
make benchmark_simd

# Run the benchmark
./test/benchmark_simd
```

### Example Output

```
========================================
  refx SIMD Benchmark
========================================
Iterations per test: 1000000
SIMD Status: ENABLED
SIMD Type: AVX
========================================

Float Benchmarks:
  Dot Product (float):       1234 µs
  Cross Product (float):     2345 µs
  Norm (float):              1456 µs
  Addition (float):          1123 µs
  Scalar Multiplication (float):  1089 µs

Double Benchmarks:
  Dot Product (double):      2345 µs
  Cross Product (double):    3456 µs
  Norm (double):             2567 µs
  Addition (double):         2234 µs
  Scalar Multiplication (double): 2198 µs
========================================
```

To compare performance, run the benchmark with and without SIMD:

```bash
# With SIMD
cmake -DREFX_ENABLE_SIMD=ON ..
make benchmark_simd
./test/benchmark_simd > results_simd_on.txt

# Without SIMD
cmake -DREFX_ENABLE_SIMD=OFF ..
make benchmark_simd
./test/benchmark_simd > results_simd_off.txt

# Compare results
diff results_simd_on.txt results_simd_off.txt
```

## Technical Details

### Architecture Selection

The build system tests for SIMD support in the following order:

1. **AVX** (x86/x86_64): Fastest, processes 8 floats or 4 doubles simultaneously
2. **SSE4.1** (x86/x86_64): Processes 4 floats or 2 doubles simultaneously
3. **NEON** (ARM): Processes 4 floats or 2 doubles simultaneously
4. **Scalar fallback**: Processes 1 element at a time

### Implementation Details

- **Alignment**: Vectors are aligned to 16-byte boundaries for optimal SIMD performance
- **Padding**: 3D vectors are padded to 4 elements internally for SIMD efficiency
- **Compile-time dispatch**: SIMD vs scalar code paths are selected at compile time (zero runtime overhead)
- **Type safety**: Frame-aware type system is preserved with SIMD optimizations

### Compiler Support

SIMD optimizations are supported on:
- GCC 7.0+
- Clang 5.0+
- MSVC 2019+ (Windows)
- Apple Clang (macOS)

## Limitations

### Current Limitations

1. **Double precision on SSE/NEON**: Limited performance gains due to processing only 2 doubles at a time
2. **Cross product**: Limited speedup due to data dependencies between components
3. **Frame-aware operations**: Some frame-aware operations (e.g., angular wrap-around) use scalar implementations

### Not SIMD-Optimized (Yet)

The following operations currently use scalar implementations:
- Quaternion operations
- Rotation matrix operations
- Frame transformations (ECEF ↔ LLA)
- Geodetic calculations

## Future Enhancements

Planned SIMD optimizations for future releases:
- [ ] AVX2 and AVX-512 support
- [ ] Batch operations (process multiple vectors simultaneously)
- [ ] Matrix operations (rotation matrices, transformations)
- [ ] ARM SVE support (scalable vector extension)

## Troubleshooting

### SIMD Not Detected

If SIMD support is not detected on a capable processor:

1. **Check compiler flags**: Ensure your compiler supports SIMD intrinsics
2. **Check CMake output**: Look for SIMD detection messages during configuration
3. **Update compiler**: Older compilers may not support SIMD intrinsics

### Performance Not Improved

If you don't see performance improvements with SIMD enabled:

1. **Check vector type**: Use `float` for best SIMD performance
2. **Enable compiler optimizations**: Use `-O3` or equivalent
3. **Check alignment**: Ensure vectors are properly aligned (automatic in refx)
4. **Profile your code**: Use a profiler to identify actual bottlenecks

### Build Errors

If you encounter build errors related to SIMD:

```bash
# Disable SIMD and use scalar fallback
cmake -DREFX_ENABLE_SIMD=OFF ..
make
```

Then report the issue with:
- Your processor type
- Compiler version
- CMake configuration output
- Full error message

## Testing

SIMD implementations are thoroughly tested to ensure correctness:

```bash
# Run SIMD tests
cd build
make test

# Or run tests directly
./test/test_example --gtest_filter=SimdOperations.*
```

All SIMD operations are verified to produce identical results to scalar implementations within floating-point tolerance.

## Contributing

To contribute SIMD optimizations:

1. Add SIMD implementation in `src/include/refx/geometry/internal/simd_ops.h`
2. Add scalar fallback for the same operation
3. Add tests in `test/include/math/test_simd.hpp`
4. Update benchmarks in `test/benchmark_simd.cpp`
5. Update this documentation

See `CONTRIBUTING.md` for detailed guidelines.

## References

- [Intel Intrinsics Guide](https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html)
- [ARM NEON Intrinsics](https://developer.arm.com/architectures/instruction-sets/intrinsics/)
- [Agner Fog's Optimization Manuals](https://www.agner.org/optimize/)

## License

SIMD implementations are part of refx and distributed under the same MIT license.
