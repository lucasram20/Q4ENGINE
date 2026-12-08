if(TARGET q4_gguf)
    target_sources(q4_gguf PRIVATE src/gguf/tokenizer.cpp)

    add_executable(test_tokenizer tests/test_tokenizer.cpp)
    target_link_libraries(test_tokenizer PRIVATE q4_gguf)
    add_test(NAME test_tokenizer COMMAND test_tokenizer)
endif()
