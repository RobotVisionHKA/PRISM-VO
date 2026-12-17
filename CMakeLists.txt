SET(PROJECT_NAME PRISM-VO)

PROJECT(${PROJECT_NAME})
CMAKE_MINIMUM_REQUIRED(VERSION 2.6)
#set(CMAKE_VERBOSE_MAKEFILE ON)


set(BUILD_TYPE Release)
#set(BUILD_TYPE RelWithDebInfo)

set(EXECUTABLE_OUTPUT_PATH bin)
set(LIBRARY_OUTPUT_PATH lib)
set(CMAKE_MODULE_PATH ${PROJECT_SOURCE_DIR}/cmake)

# required libraries
find_package(SuiteParse REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(Boost COMPONENTS system filesystem thread)

# optional libraries
find_package(LibZip QUIET)
find_package(Pangolin 0.2 QUIET)
find_package(OpenCV QUIET)

# flags
add_definitions("-DENABLE_SSE")
# PRISM-VO uses boost::bind's global _1.._4 (IndexThreadReduce.h) without including
# boost/bind.hpp; Boost >= 1.73 (Ubuntu 22.04) no longer pulls them in via
# boost/thread.hpp. Same fix in rvf_module/CMakeLists.txt.
if (Boost_VERSION VERSION_GREATER_EQUAL 1.73 OR Boost_VERSION VERSION_GREATER_EQUAL 107300)
	add_definitions("-DBOOST_BIND_GLOBAL_PLACEHOLDERS")
	add_compile_options(-include boost/bind.hpp)
endif ()
set(CMAKE_CXX_FLAGS
   "${SSE_FLAGS} -O3 -g -std=c++0x -march=native"
#   "${SSE_FLAGS} -O3 -g -std=c++0x -fno-omit-frame-pointer"
)

if (MSVC)
     set (CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /EHsc")
endif (MSVC)

# Sources files (shared with rvf_module/, which builds them position-independent)
include(${PROJECT_SOURCE_DIR}/cmake/PrismVoSources.cmake)



include_directories(
  ${PROJECT_SOURCE_DIR}/src
  ${PROJECT_SOURCE_DIR}/thirdparty/Sophus
  ${PROJECT_SOURCE_DIR}/thirdparty/sse2neon
  ${EIGEN3_INCLUDE_DIR}
) 


# decide if we have pangolin
if (Pangolin_FOUND)
	message("--- found PANGOLIN, compiling PRISM_VO_pangolin library.")
	include_directories( ${Pangolin_INCLUDE_DIRS} ) 
	set(PRISM_VO_pangolin_SOURCE_FILES
	  ${PROJECT_SOURCE_DIR}/src/IOWrapper/Pangolin/KeyFrameDisplay.cpp
			${PROJECT_SOURCE_DIR}/src/IOWrapper/Pangolin/PangolinPRISMVOViewer.cpp)
	set(HAS_PANGOLIN 1)
else ()
	message("--- could not find PANGOLIN, not compiling PRISM_VO_pangolin library.")
	message("    this means there will be no 3D display / GUI available for PRISM_VO_dataset.")
	set(PRISM_VO_pangolin_SOURCE_FILES )
	set(HAS_PANGOLIN 0)
endif ()

# decide if we have openCV
if (OpenCV_FOUND)
	message("--- found OpenCV, compiling PRISM_VO_opencv library.")
	include_directories( ${OpenCV_INCLUDE_DIRS} )
	set(PRISM_VO_opencv_SOURCE_FILES
	  ${PROJECT_SOURCE_DIR}/src/IOWrapper/OpenCV/ImageDisplay_OpenCV.cpp
	  ${PROJECT_SOURCE_DIR}/src/IOWrapper/OpenCV/ImageRW_OpenCV.cpp)
	set(HAS_OPENCV 1)
else ()
	message("--- could not find OpenCV, not compiling PRISM_VO_opencv library.")
	message("    this means there will be no image display, and image read / load functionality.")
	set(PRISM_VO_opencv_SOURCE_FILES
	  ${PROJECT_SOURCE_DIR}/src/IOWrapper/ImageDisplay_dummy.cpp
	  ${PROJECT_SOURCE_DIR}/src/IOWrapper/ImageRW_dummy.cpp)
	set(HAS_OPENCV 0)
endif ()

# decide if we have ziplib.
if (LIBZIP_LIBRARY)
	message("--- found ziplib (${LIBZIP_VERSION}), compiling with zip capability.")
	add_definitions(-DHAS_ZIPLIB=1)
	include_directories( ${LIBZIP_INCLUDE_DIR_ZIP} ${LIBZIP_INCLUDE_DIR_ZIPCONF} ) 
else()
	message("--- not found ziplib (${LIBZIP_LIBRARY}), compiling without zip capability.")
	set(LIBZIP_LIBRARY "")
endif()


# compile main library.
include_directories( ${CSPARSE_INCLUDE_DIR} ${CHOLMOD_INCLUDE_DIR}) 
add_library(PRISM-VO ${PRISM_VO_SOURCE_FILES} ${PRISM_VO_opencv_SOURCE_FILES} ${PRISM_VO_pangolin_SOURCE_FILES})

#set_property( TARGET PRISM-VO APPEND_STRING PROPERTY COMPILE_FLAGS -Wall )


if (${CMAKE_SYSTEM_NAME} MATCHES "Darwin") # OSX
    set(BOOST_THREAD_LIBRARY boost_thread-mt)
else()
    set(BOOST_THREAD_LIBRARY boost_thread)
endif()

# build main executable (only if we have both OpenCV and Pangolin)
if (OpenCV_FOUND AND Pangolin_FOUND)
	message("--- compiling PRISM_VO_dataset.")
	add_executable(PRISM_VO_dataset ${PROJECT_SOURCE_DIR}/src/main_prism_vo_pangolin.cpp)
	# raw= input (src/util/LfDepthReader.h): RVF's lf-depth bundle via the
	# external-module interface in rvf_module/, dlopened at run time.
	target_include_directories(PRISM_VO_dataset PRIVATE ${PROJECT_SOURCE_DIR}/rvf_module)
    target_link_libraries(PRISM_VO_dataset PRISM-VO boost_system cxsparse ${BOOST_THREAD_LIBRARY} ${Boost_LIBRARIES} ${LIBZIP_LIBRARY} ${Pangolin_LIBRARIES} ${OpenCV_LIBS} ${CMAKE_DL_LIBS})
else()
	message("--- not building PRISM_VO_dataset, since either don't have openCV or Pangolin.")
endif()

