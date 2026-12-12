cmake_minimum_required(VERSION 3.10)
project(maptr2_postprocess LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Eigen3 3.3 REQUIRED NO_MODULE)

add_executable(maptr2_pp src/main.cpp)
target_include_directories(maptr2_pp PRIVATE include)
target_link_libraries(maptr2_pp PRIVATE Eigen3::Eigen)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(maptr2_pp PRIVATE -O2 -Wall)
endif()
