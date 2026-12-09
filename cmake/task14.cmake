if(TARGET q4_model)
    add_library(q4_app STATIC
        src/app/cli.cpp
        src/app/http_server.cpp
    )
    target_link_libraries(q4_app PUBLIC
        q4_model
        ws2_32
        psapi
    )

    add_executable(q4engine src/app/main.cpp)
    target_link_libraries(q4engine PRIVATE q4_app)

    add_executable(test_http_server tests/test_http_server.cpp)
    target_link_libraries(test_http_server PRIVATE q4_app)
    add_test(NAME test_http_server COMMAND test_http_server)

    add_executable(test_profiles_thermal tests/test_profiles_thermal.cpp)
    target_link_libraries(test_profiles_thermal PRIVATE q4_app)
    add_test(NAME test_profiles_thermal COMMAND test_profiles_thermal)
endif()
