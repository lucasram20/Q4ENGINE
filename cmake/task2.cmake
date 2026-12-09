target_sources(q4_core PRIVATE
    src/core/thread_pool.cpp
    src/core/profiler.cpp
    src/core/thermal.cpp
)

add_executable(test_thread_pool tests/test_thread_pool.cpp)
target_link_libraries(test_thread_pool PRIVATE q4_core)
add_test(NAME test_thread_pool COMMAND test_thread_pool)
