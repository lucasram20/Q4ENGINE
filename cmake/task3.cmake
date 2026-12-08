add_library(q4_gguf STATIC
    src/gguf/gguf_reader.cpp
    src/gguf/qwen4_config.cpp
)
target_link_libraries(q4_gguf PUBLIC q4_core)

add_executable(test_gguf tests/test_gguf.cpp)
target_link_libraries(test_gguf PRIVATE q4_gguf)
add_test(NAME test_gguf COMMAND test_gguf)
