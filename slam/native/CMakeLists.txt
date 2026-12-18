cmake_minimum_required(VERSION 3.16)
project(spf_cartographer LANGUAGES CXX)
if(NOT CARTOGRAPHER_SOURCE)
  message(FATAL_ERROR "Set CARTOGRAPHER_SOURCE to the pinned Cartographer core source directory")
endif()
add_subdirectory("${CARTOGRAPHER_SOURCE}" cartographer EXCLUDE_FROM_ALL)
# GCC 13 emits Eigen 3.4 false positives in Quaternion::FromTwoVectors and
# upstream's deliberately unused RangeData.origin. Keep the warning visible.
target_compile_options(cartographer PRIVATE -Wno-error=maybe-uninitialized)
add_executable(spf_cartographer main.cc)
target_compile_features(spf_cartographer PRIVATE cxx_std_17)
target_link_libraries(spf_cartographer PRIVATE cartographer)
