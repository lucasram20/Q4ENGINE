cmake_minimum_required(VERSION 3.24)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 86 CACHE STRING "Target CUDA architectures")
endif()
project(q4engine LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)

add_library(q4_core STATIC
    src/core/types.h
    src/core/status.h
    src/core/iq_tables.h
)
set_target_properties(q4_core PROPERTIES LINKER_LANGUAGE CXX)
target_include_directories(q4_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
if(MSVC)
    target_compile_options(q4_core PUBLIC
        $<$<COMPILE_LANGUAGE:CXX>:/W4 /EHsc /utf-8 /DNOMINMAX /DWIN32_LEAN_AND_MEAN>
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Release>>:/O2>
        $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math -Xcompiler=/EHsc>
    )
endif()

enable_testing()
add_executable(test_types tests/test_types.cpp)
target_link_libraries(test_types PRIVATE q4_core)
add_test(NAME test_types COMMAND test_types)

option(Q4_ENABLE_TASK2 "Include Task 2 targets" ON)
option(Q4_ENABLE_TASK3 "Include Task 3 targets" ON)
option(Q4_ENABLE_TASK4 "Include Task 4 targets" ON)

if(Q4_ENABLE_TASK2)
    include(cmake/task2.cmake OPTIONAL)
endif()
if(Q4_ENABLE_TASK3)
    include(cmake/task3.cmake OPTIONAL)
endif()
if(Q4_ENABLE_TASK4)
    include(cmake/task4.cmake OPTIONAL)
endif()

# MSVC/MSBuild does not emit a .lib for a STATIC target with only headers;
# provide a build-dir-only link anchor until Task 2 adds .cpp sources to q4_core.
get_target_property(_q4_core_srcs q4_core SOURCES)
set(_q4_core_has_cpp FALSE)
foreach(_src IN LISTS _q4_core_srcs)
    if(_src MATCHES "\\.(c|cc|cpp|cxx)$")
        set(_q4_core_has_cpp TRUE)
    endif()
endforeach()
if(NOT _q4_core_has_cpp)
    set(_q4_stub "${CMAKE_CURRENT_BINARY_DIR}/q4_core_stub.cpp")
    file(WRITE "${_q4_stub}" "namespace q4 { int q4_core_link_anchor() { return 0; } }\n")
    target_sources(q4_core PRIVATE "${_q4_stub}")
endif()
