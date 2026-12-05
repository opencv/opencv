# This file is part of OpenCV project.
# It is subject to the license terms in the LICENSE file found in the top-level directory
# of this distribution and at http://opencv.org/license.html.
# Copyright (C) 2026, BigVision LLC, all rights reserved.
# Third party copyrights are property of their respective owners.

# Detection and reporting. With HAVE_HIP, opencv_core builds the HIP backend of the non-CPU HAL
# (modules/core/CMakeLists.txt); nothing here may change flags or definitions for other targets.

# check_language() finds hipcc even when no GPU architecture was found and HIP was not enabled
get_property(_ocv_enabled_languages GLOBAL PROPERTY ENABLED_LANGUAGES)
if(OPENCV_ACCEL_GPU_AOT AND NOT "HIP" IN_LIST _ocv_enabled_languages)
  unset(_ocv_enabled_languages)
  message(STATUS "HIP: hipcc not enabled as a language, HIP support disabled.")
  return()
endif()
unset(_ocv_enabled_languages)

find_package(hip QUIET
  HINTS "${ROCM_PATH}" ENV ROCM_PATH ENV HIP_PATH PATHS /opt/rocm
  PATH_SUFFIXES lib/cmake/hip lib64/cmake/hip
  NO_DEFAULT_PATH)
if(NOT hip_FOUND)
  find_package(hip QUIET)
endif()
if(NOT hip_FOUND)
  message(STATUS "HIP: find_package(hip) failed, HIP support disabled.")
  return()
endif()

if(NOT OPENCV_ACCEL_GPU_AOT)
  find_path(OPENCV_HIPRTC_INCLUDE_DIR hip/hiprtc.h HINTS ${hip_INCLUDE_DIRS} ${HIP_INCLUDE_DIRS} "${hip_DIR}/../../../include" "${ROCM_PATH}/include" /opt/rocm/include)
  find_library(OPENCV_HIPRTC_LIBRARY hiprtc HINTS "${hip_LIB_INSTALL_DIR}" "${hip_DIR}/../.." "${ROCM_PATH}/lib" /opt/rocm/lib)
  if(NOT OPENCV_HIPRTC_INCLUDE_DIR OR NOT OPENCV_HIPRTC_LIBRARY)
    message(FATAL_ERROR "Non-CPU HAL JIT requires hiprtc. Use OPENCV_ACCEL_GPU_AOT=ON for AOT.")
  endif()
  mark_as_advanced(OPENCV_HIPRTC_INCLUDE_DIR OPENCV_HIPRTC_LIBRARY)
endif()

set(HAVE_HIP 1)

include("${OpenCV_SOURCE_DIR}/cmake/OpenCVDetectROCm.cmake")

if(OPENCV_ACCEL_GPU_AOT)
  set(_ocv_hip_kernels "AOT for ${CMAKE_HIP_ARCHITECTURES}")
else()
  set(_ocv_hip_kernels "JIT for the runtime device")
endif()
if(ROCM_FOUND)
  message(STATUS "HIP: ROCm ${ROCM_VERSION}, HIP ${hip_VERSION}, ${_ocv_hip_kernels}")
else()
  message(STATUS "HIP: ${hip_VERSION} (ROCm version unknown), ${_ocv_hip_kernels}")
endif()
unset(_ocv_hip_kernels)
