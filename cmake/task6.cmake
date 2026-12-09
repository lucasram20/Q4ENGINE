if(TARGET q4_kernels_cpu)
    add_library(q4_memory STATIC
        src/memory/nvme_store.cpp
        src/memory/ple_cache.cpp
    )
    target_link_libraries(q4_memory PUBLIC q4_core q4_gguf q4_kernels_cpu)

    add_executable(test_nvme_ple tests/test_nvme_ple.cpp)
    target_link_libraries(test_nvme_ple PRIVATE q4_memory)
    if(WIN32)
        target_link_libraries(test_nvme_ple PRIVATE psapi)
    endif()
    add_test(NAME test_nvme_ple COMMAND test_nvme_ple)
endif()
