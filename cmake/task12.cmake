if(TARGET q4_model AND TARGET q4_moe)
    target_sources(q4_model PRIVATE
        src/model/qwen4_graph.cpp
    )
    target_link_libraries(q4_model PUBLIC
        q4_moe
        psapi
    )

    add_executable(test_forward_parity tests/test_forward_parity.cpp)
    target_link_libraries(test_forward_parity PRIVATE q4_model)
    add_test(NAME test_forward_parity COMMAND test_forward_parity)
endif()
