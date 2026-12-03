cmake_minimum_required(VERSION 3.10)

project(inference_engine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_executable(engine cpp/engine.cpp)

target_compile_options(engine PRIVATE -O2 -Wall -Wextra -Wpedantic)

set_target_properties(engine PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/cpp"
)

enable_testing()
add_test(NAME parity_check
         COMMAND $<TARGET_FILE:engine> model/model.txt model/ref)
set_tests_properties(parity_check PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
