cmake_minimum_required(VERSION 3.20)

project(
  adaptive-llvm-rl
  VERSION 0.1.0
  DESCRIPTION "Adaptive multi-objective LLVM optimization"
  LANGUAGES C CXX
)

enable_testing()
add_subdirectory(llvm)
