if(TARGET q4_model)
    target_sources(q4_model PRIVATE
        src/model/sampler.cpp
        src/model/mtp_drafter.cpp
    )

    if(TARGET q4_moe)
        target_link_libraries(q4_model PUBLIC q4_moe)
    endif()

    add_executable(test_mtp_sampler tests/test_mtp_sampler.cpp)
    target_link_libraries(test_mtp_sampler PRIVATE q4_model)
    add_test(NAME test_mtp_sampler COMMAND test_mtp_sampler)
endif()
