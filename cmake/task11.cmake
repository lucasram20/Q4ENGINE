if(TARGET q4_kernels_cuda AND TARGET q4_memory)
    add_library(q4_moe STATIC
        src/kernels/cuda/moe_cuda.cu
        src/kernels/cpu/moe_cpu.cpp
    )
    target_link_libraries(q4_moe PUBLIC
        q4_core
        q4_memory
        q4_kernels_cpu
        q4_kernels_cuda
        CUDA::cudart
    )

    add_executable(test_moe_hybrid tests/test_moe_hybrid.cpp)
    target_link_libraries(test_moe_hybrid PRIVATE q4_moe)
    add_test(NAME test_moe_hybrid COMMAND test_moe_hybrid)
endif()
