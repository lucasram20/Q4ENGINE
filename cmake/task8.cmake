add_library(q4_kernels_cuda STATIC
    src/kernels/cuda/quant_cuda.cu
)
target_link_libraries(q4_kernels_cuda PUBLIC q4_core CUDA::cudart)

if(TARGET q4_kernels_cpu)
    add_executable(test_quant_cuda tests/test_quant_cuda.cu)
    target_link_libraries(test_quant_cuda PRIVATE q4_kernels_cuda q4_kernels_cpu)
    add_test(NAME test_quant_cuda COMMAND test_quant_cuda)
endif()
