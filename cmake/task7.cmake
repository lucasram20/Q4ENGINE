if(TARGET q4_memory)
    target_sources(q4_memory PRIVATE
        src/memory/vram_budget.cpp
        src/memory/expert_cache.cpp
    )
    target_link_libraries(q4_memory PUBLIC CUDA::cudart)

    add_executable(test_expert_cache tests/test_expert_cache.cpp)
    target_link_libraries(test_expert_cache PRIVATE q4_memory)
    add_test(NAME test_expert_cache COMMAND test_expert_cache)
endif()
