if(TARGET q4_kernels_cuda AND TARGET q4_memory)
    add_library(q4_model STATIC
        src/model/kv_state.cpp
    )
    target_link_libraries(q4_model PUBLIC
        q4_core
        q4_gguf
        q4_memory
        q4_kernels_cpu
        q4_kernels_cuda
        CUDA::cudart
    )

    add_executable(test_kv_rollback tests/test_kv_rollback.cpp)
    target_link_libraries(test_kv_rollback PRIVATE q4_model)
    add_test(NAME test_kv_rollback COMMAND test_kv_rollback)
endif()
