cmake_minimum_required(VERSION 3.10)

project(inference_engine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_executable(engine cpp/engine.cpp)

target_compile_options(engine PRIVATE -O3 -march=native -Wall -Wextra -Wpedantic)

find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    target_link_libraries(engine PRIVATE OpenMP::OpenMP_CXX)
endif()

set_target_properties(engine PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/cpp"
)

enable_testing()
add_test(NAME parity_check
         COMMAND $<TARGET_FILE:engine> model/model.txt model/ref)
set_tests_properties(parity_check PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
add_test(NAME bench
         COMMAND $<TARGET_FILE:engine> bench model/model.txt)
set_tests_properties(bench PROPERTIES
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    LABELS benchmark
    TIMEOUT 120)
