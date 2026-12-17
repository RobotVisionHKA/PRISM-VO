# PRISM-VO as an RVF external module — standalone build (rvf_module/README.md).
#
# Compiles PRISM-VO's core sources (cmake/PrismVoSources.cmake) a second time,
# position-independent and for a portable x86-64 baseline: the main build uses
# -march=native and a static non-PIC libPRISM-VO, neither of which can go into a
# dlopened plugin that runs on other machines. No Pangolin, no OpenCV.
#
# Build inside the RVF container (GCC 11 = RVF's libstdc++; see the RVF docs):
#   cmake -S rvf_module -B build-rvf -DCMAKE_BUILD_TYPE=Release
#   cmake --build build-rvf -j && rvf_module/make_bundle.sh build-rvf <dest>
cmake_minimum_required(VERSION 3.16)
project(prism_vo_rvf_module CXX)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# x86-64-v2 = SSE4.2/SSSE3/POPCNT: what DSO's SSE paths need, and any x86 CPU
# of the last decade. Override for a known machine (-DPRISM_VO_ARCH_FLAGS=-march=native).
# GCC < 11 (the Ubuntu 20.04 CI image) has no x86-64-v2 level: name its features.
include(CheckCXXCompilerFlag)
check_cxx_compiler_flag("-march=x86-64-v2" PRISM_VO_HAS_X86_64_V2)
if(PRISM_VO_HAS_X86_64_V2)
  set(PRISM_VO_DEFAULT_ARCH "-march=x86-64-v2")
else()
  set(PRISM_VO_DEFAULT_ARCH "-msse4.2;-mssse3;-mpopcnt;-mcx16;-msahf")
endif()
set(PRISM_VO_ARCH_FLAGS "${PRISM_VO_DEFAULT_ARCH}" CACHE STRING "Target CPU flags for the PRISM-VO plugin")
# Release defines NDEBUG: DSO's asserts must not abort the RVF process.
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")
add_compile_options(${PRISM_VO_ARCH_FLAGS} -g)
# DSO uses boost::bind's global _1.._4 (IndexThreadReduce.h) without including
# boost/bind.hpp; Boost >= 1.73 (the RVF image has 1.74) no longer pulls them
# in via boost/thread.hpp. Force-include them rather than patch PRISM-VO.
add_compile_definitions(ENABLE_SSE BOOST_BIND_GLOBAL_PLACEHOLDERS)
add_compile_options(-include boost/bind.hpp)

find_package(Eigen3 REQUIRED)
find_package(Boost REQUIRED COMPONENTS system thread)
find_package(Threads REQUIRED)
# FullSystemOptimize.cpp includes <opencv2/opencv.hpp> but uses nothing from
# it: headers only, OpenCV is not linked.
find_package(OpenCV REQUIRED COMPONENTS core)

include(${CMAKE_CURRENT_LIST_DIR}/../cmake/PrismVoSources.cmake)

add_library(rvf_module MODULE
  ${PRISM_VO_SOURCE_FILES}
  ${PRISM_VO_ROOT}/src/IOWrapper/ImageDisplay_dummy.cpp
  ${PRISM_VO_ROOT}/src/IOWrapper/ImageRW_dummy.cpp
  ${CMAKE_CURRENT_LIST_DIR}/rvf_module.cpp)
set_target_properties(rvf_module PROPERTIES
  PREFIX "lib"
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON
  BUILD_RPATH "$ORIGIN/lib"
  INSTALL_RPATH "$ORIGIN/lib")
target_include_directories(rvf_module PRIVATE
  ${CMAKE_CURRENT_LIST_DIR}
  ${PRISM_VO_ROOT}/src
  ${PRISM_VO_ROOT}/thirdparty/Sophus
  ${PRISM_VO_ROOT}/thirdparty/sse2neon
  ${EIGEN3_INCLUDE_DIR}
  ${OpenCV_INCLUDE_DIRS})
target_link_libraries(rvf_module PRIVATE Boost::system Boost::thread Threads::Threads)
# Unresolved symbols must fail HERE, not at RVF's dlopen.
target_link_options(rvf_module PRIVATE -Wl,--no-undefined)

# Replay tool: a recorded lf-depth sequence through the plugin ABI (README).
option(PRISM_VO_RVF_TOOLS "Build prism_vo_rvf_replay and prism_vo_lf_pipeline" ON)
if(PRISM_VO_RVF_TOOLS)
  find_package(OpenCV REQUIRED COMPONENTS core imgcodecs)
  add_executable(prism_vo_rvf_replay ${CMAKE_CURRENT_LIST_DIR}/tools/prism_vo_rvf_replay.cpp)
  target_include_directories(prism_vo_rvf_replay PRIVATE ${CMAKE_CURRENT_LIST_DIR}
                             ${EIGEN3_INCLUDE_DIR} ${OpenCV_INCLUDE_DIRS})
  target_link_libraries(prism_vo_rvf_replay PRIVATE ${OpenCV_LIBS} ${CMAKE_DL_LIBS})
  set_target_properties(prism_vo_rvf_replay PROPERTIES CXX_STANDARD 17)

  # Standalone: raw frames -> lf-depth bundle -> PRISM-VO bundle (README).
  find_package(OpenCV REQUIRED COMPONENTS core imgcodecs imgproc)
  add_executable(prism_vo_lf_pipeline ${CMAKE_CURRENT_LIST_DIR}/tools/prism_vo_lf_pipeline.cpp)
  target_include_directories(prism_vo_lf_pipeline PRIVATE ${CMAKE_CURRENT_LIST_DIR}
                             ${EIGEN3_INCLUDE_DIR} ${OpenCV_INCLUDE_DIRS})
  target_link_libraries(prism_vo_lf_pipeline PRIVATE ${OpenCV_LIBS} ${CMAKE_DL_LIBS})
endif()

# `cmake --install build-rvf` assembles the bundle straight into RVF's module dir
# (RVF_MODULE_PATH, default /opt/rvf-modules): <RVF_MODULE_DIR>/prism-vo.
set(RVF_MODULE_DIR "/opt/rvf-modules" CACHE PATH "RVF external-module directory (RVF_MODULE_PATH)")
install(CODE "
  set(bundle_dir \"\$ENV{DESTDIR}${RVF_MODULE_DIR}/prism-vo\")
  message(STATUS \"Installing RVF module bundle: \${bundle_dir}\")
  execute_process(
    COMMAND bash \"${CMAKE_CURRENT_LIST_DIR}/make_bundle.sh\" \"$<TARGET_FILE_DIR:rvf_module>\" \"\${bundle_dir}\"
    RESULT_VARIABLE bundle_result)
  if(NOT bundle_result EQUAL 0)
    message(FATAL_ERROR \"Assembling the RVF module bundle failed (\${bundle_result})\")
  endif()
")
