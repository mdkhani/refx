
add_library(refx INTERFACE)

if(NOT TARGET refx::refx)
    add_library(refx::refx ALIAS refx)
endif()

target_include_directories(refx
    INTERFACE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)

if(${REFX_ENABLE_EIGEN_DETECTION})
    # Check if eigen is installed and enable compatibility layer accordingly
    find_package(Eigen3 3.4 QUIET)

    if(Eigen3_FOUND)
        add_compile_definitions(REFX_ENABLE_EIGEN_SUPPORT)
        target_link_libraries(refx INTERFACE Eigen3::Eigen)

        message(STATUS "Found Eigen3 version ${EIGEN3_VERSION_STRING}, enabling Eigen support.")
    else()
        message(STATUS "Eigen3 not found. To enable optional Eigen interoperability, install Eigen3 or set Eigen3_DIR.")
    endif()
endif()

# SIMD Detection and Configuration
if(REFX_ENABLE_SIMD)
    include(CheckCXXSourceCompiles)
    include(CheckCXXCompilerFlag)

    # Detect architecture
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "(x86)|(X86)|(amd64)|(AMD64)")
        set(REFX_ARCH_X86 TRUE)
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "(aarch64)|(ARM64)")
        set(REFX_ARCH_ARM TRUE)
    endif()

    # Test for AVX support
    if(REFX_ARCH_X86)
        check_cxx_compiler_flag("-mavx" COMPILER_SUPPORTS_AVX)
        if(COMPILER_SUPPORTS_AVX)
            set(CMAKE_REQUIRED_FLAGS "-mavx")
            check_cxx_source_compiles("
                #include <immintrin.h>
                int main() {
                    __m256 a = _mm256_setzero_ps();
                    return 0;
                }" HAVE_AVX)
            set(CMAKE_REQUIRED_FLAGS "")

            if(HAVE_AVX)
                target_compile_options(refx INTERFACE $<$<COMPILE_LANGUAGE:CXX>:-mavx>)
                target_compile_definitions(refx INTERFACE REFX_HAVE_AVX)
                message(STATUS "AVX support enabled")
            endif()
        endif()

        # Test for SSE support (fallback)
        check_cxx_compiler_flag("-msse4.1" COMPILER_SUPPORTS_SSE41)
        if(COMPILER_SUPPORTS_SSE41)
            set(CMAKE_REQUIRED_FLAGS "-msse4.1")
            check_cxx_source_compiles("
                #include <smmintrin.h>
                int main() {
                    __m128 a = _mm_setzero_ps();
                    return 0;
                }" HAVE_SSE41)
            set(CMAKE_REQUIRED_FLAGS "")

            if(HAVE_SSE41)
                target_compile_options(refx INTERFACE $<$<COMPILE_LANGUAGE:CXX>:-msse4.1>)
                target_compile_definitions(refx INTERFACE REFX_HAVE_SSE41)
                message(STATUS "SSE4.1 support enabled")
            endif()
        endif()
    elseif(REFX_ARCH_ARM)
        # ARM NEON support
        check_cxx_source_compiles("
            #include <arm_neon.h>
            int main() {
                float32x4_t a = vdupq_n_f32(0.0f);
                return 0;
            }" HAVE_NEON)

        if(HAVE_NEON)
            target_compile_definitions(refx INTERFACE REFX_HAVE_NEON)
            message(STATUS "NEON support enabled")
        endif()
    endif()

    # Enable SIMD support if any SIMD instruction set was found
    if(HAVE_AVX OR HAVE_SSE41 OR HAVE_NEON)
        target_compile_definitions(refx INTERFACE REFX_ENABLE_SIMD_SUPPORT)
        message(STATUS "SIMD optimizations enabled")
    else()
        message(STATUS "No SIMD support detected, using scalar fallback")
    endif()
else()
    message(STATUS "SIMD optimizations disabled")
endif()


