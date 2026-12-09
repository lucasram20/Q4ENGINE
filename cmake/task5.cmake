add_library(q4_kernels_cpu STATIC
    src/kernels/cpu/quant_cpu.cpp
    src/kernels/cpu/quant_avx512.cpp
)
target_link_libraries(q4_kernels_cpu PUBLIC q4_core)

if(MSVC)
    set_source_files_properties(src/kernels/cpu/quant_avx512.cpp PROPERTIES
        COMPILE_OPTIONS "/arch:AVX512"
    )
endif()

add_executable(test_quant_cpu tests/test_quant_cpu.cpp)
target_link_libraries(test_quant_cpu PRIVATE q4_kernels_cpu)
add_test(NAME test_quant_cpu COMMAND test_quant_cpu)
