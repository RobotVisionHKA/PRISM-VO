# Core PRISM-VO sources (no IO wrappers, no viewer). Included by the top-level
# CMakeLists.txt and by rvf_module/CMakeLists.txt.
get_filename_component(PRISM_VO_ROOT ${CMAKE_CURRENT_LIST_DIR}/.. ABSOLUTE)
set(PRISM_VO_SOURCE_FILES
  ${PRISM_VO_ROOT}/src/FullSystem/FullSystem.cpp
  ${PRISM_VO_ROOT}/src/FullSystem/FullSystemOptimize.cpp
  ${PRISM_VO_ROOT}/src/FullSystem/FullSystemOptPoint.cpp
  ${PRISM_VO_ROOT}/src/FullSystem/FullSystemDebugStuff.cpp
  ${PRISM_VO_ROOT}/src/FullSystem/FullSystemMarginalize.cpp
  ${PRISM_VO_ROOT}/src/FullSystem/Residuals.cpp
  ${PRISM_VO_ROOT}/src/FullSystem/CoarseTracker.cpp
  ${PRISM_VO_ROOT}/src/FullSystem/CameraPoses.cpp
  ${PRISM_VO_ROOT}/src/FullSystem/CoarseInitializer.cpp
  ${PRISM_VO_ROOT}/src/FullSystem/ImmaturePoint.cpp
  ${PRISM_VO_ROOT}/src/FullSystem/HessianBlocks.cpp
  ${PRISM_VO_ROOT}/src/FullSystem/PixelSelector2.cpp
  ${PRISM_VO_ROOT}/src/OptimizationBackend/EnergyFunctional.cpp
  ${PRISM_VO_ROOT}/src/OptimizationBackend/AccumulatedTopHessian.cpp
  ${PRISM_VO_ROOT}/src/OptimizationBackend/AccumulatedSCHessian.cpp
  ${PRISM_VO_ROOT}/src/OptimizationBackend/EnergyFunctionalStructs.cpp
  ${PRISM_VO_ROOT}/src/util/settings.cpp
  ${PRISM_VO_ROOT}/src/util/Undistort.cpp
  ${PRISM_VO_ROOT}/src/util/globalCalib.cpp
)
