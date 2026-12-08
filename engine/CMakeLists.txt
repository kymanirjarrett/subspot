cmake_minimum_required(VERSION 3.20)
project(subspot_engine VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(SUBSPOT_BUILD_TESTS "Build unit tests" ON)
option(SUBSPOT_BUILD_PYTHON "Build pybind11 module for the ML pipeline" OFF)
option(SUBSPOT_SANITIZE "Build with AddressSanitizer and UBSan" OFF)
option(SUBSPOT_BUILD_BENCHMARKS "Build Google Benchmark targets" OFF)
# Off by default so a newer compiler's new warnings never break someone else's build; CI turns it on.
option(SUBSPOT_WARNINGS_AS_ERRORS "Treat engine warnings as errors" OFF)

find_package(Threads REQUIRED)

add_library(subspot_engine src/match_sim.cpp src/random.cpp src/season_sim.cpp)
add_library(subspot::engine ALIAS subspot_engine)
target_include_directories(subspot_engine PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(subspot_engine PUBLIC Threads::Threads)
set_target_properties(subspot_engine PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(MSVC)
  target_compile_options(subspot_engine PRIVATE /W4 $<$<BOOL:${SUBSPOT_WARNINGS_AS_ERRORS}>:/WX>)
else()
  target_compile_options(subspot_engine PRIVATE -Wall -Wextra -Wpedantic -Wconversion
                         $<$<BOOL:${SUBSPOT_WARNINGS_AS_ERRORS}>:-Werror>)
endif()

if(SUBSPOT_SANITIZE AND NOT MSVC)
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
  add_link_options(-fsanitize=address,undefined)
  target_compile_options(subspot_engine PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
  target_link_options(subspot_engine PUBLIC -fsanitize=address,undefined)
endif()

if(SUBSPOT_BUILD_TESTS)
  include(FetchContent)
  FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG b514bdc898e2951020cbdca1304b75f5950d1f59 # v1.15.2
    GIT_SHALLOW TRUE)
  set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)

  enable_testing()
  add_executable(subspot_tests tests/test_game_state.cpp tests/test_match_sim.cpp tests/test_random.cpp
               tests/test_season_sim.cpp)
  target_link_libraries(subspot_tests PRIVATE subspot::engine GTest::gtest_main)
  include(GoogleTest)
  gtest_discover_tests(subspot_tests)
endif()

if(SUBSPOT_BUILD_BENCHMARKS)
  include(FetchContent)
  FetchContent_Declare(
    benchmark
    GIT_REPOSITORY https://github.com/google/benchmark.git
    GIT_TAG a6b4a9f00b36c19af9997d68a1cf6e0b5b3d032c # v1.10.0
    GIT_SHALLOW TRUE)
  set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
  set(BENCHMARK_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(benchmark)

  add_executable(subspot_bench bench/bench_season.cpp)
  target_link_libraries(subspot_bench PRIVATE subspot::engine benchmark::benchmark_main)
endif()

if(SUBSPOT_BUILD_PYTHON)
  find_package(pybind11 CONFIG REQUIRED)
  pybind11_add_module(subspot_engine_py bindings/python.cpp)
  set_target_properties(subspot_engine_py PROPERTIES OUTPUT_NAME _engine)
  target_link_libraries(subspot_engine_py PRIVATE subspot::engine)
endif()
