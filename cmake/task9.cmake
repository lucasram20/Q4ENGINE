if(TARGET q4_kernels_cuda)
    target_sources(q4_kernels_cuda PRIVATE
        src/kernels/cuda/hc_ple_cuda.cu
        src/kernels/cuda/deltanet_cuda.cu
        src/kernels/cuda/attention_cuda.cu
    )

    if(TARGET q4_gguf)
        add_executable(test_qwen4_ops tests/test_qwen4_ops.cu)
        target_link_libraries(test_qwen4_ops PRIVATE q4_kernels_cuda q4_gguf)
        add_test(NAME test_qwen4_ops COMMAND test_qwen4_ops)
    endif()
endif()
