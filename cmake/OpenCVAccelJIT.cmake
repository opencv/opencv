# This file is part of OpenCV project.
# It is subject to the license terms in the LICENSE file found in the top-level directory
# of this distribution and at http://opencv.org/license.html.

# Non-CPU HAL: embed the shared device sources; installed builds need no source tree.
set(_accel_gpu "${OpenCV_SOURCE_DIR}/non_cpu_hal/gpu")
set(_accel_headers primitives.hpp core/src/flip.kernels.hpp core/src/transpose.kernels.hpp)
set(_accel_embedded "// Generated from non_cpu_hal/gpu; do not edit.\n")
foreach(_header IN LISTS _accel_headers)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_accel_gpu}/${_header}")
  file(READ "${_accel_gpu}/${_header}" _text)
  string(MAKE_C_IDENTIFIER "${_header}" _identifier)
  string(APPEND _accel_embedded "static const char ${_identifier}[] = R\"ocv_jit(${_text})ocv_jit\";\n")
endforeach()
file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/accel_jit_sources.hpp" CONTENT "${_accel_embedded}")

if(HAVE_CUDA)
  # FindCUDAToolkit also works with the legacy FindCUDA build path.
  if(CMAKE_VERSION VERSION_LESS "3.17")
    message(FATAL_ERROR "Non-CPU HAL CUDA JIT requires CMake 3.17 or newer. Use OPENCV_ACCEL_GPU_AOT=ON for AOT.")
  endif()
  find_package(CUDAToolkit REQUIRED)
  if(NOT TARGET CUDA::nvrtc OR NOT TARGET CUDA::cuda_driver)
    message(FATAL_ERROR "Non-CPU HAL JIT requires NVRTC and the CUDA driver library. Use OPENCV_ACCEL_GPU_AOT=ON for AOT.")
  endif()
  target_link_libraries(${the_module} PRIVATE CUDA::nvrtc CUDA::cuda_driver)
endif()
if(HAVE_HIP)
  find_path(OPENCV_HIPRTC_INCLUDE_DIR hip/hiprtc.h HINTS ${hip_INCLUDE_DIRS} ${HIP_INCLUDE_DIRS} "${hip_DIR}/../../../include" "${ROCM_PATH}/include" /opt/rocm/include)
  find_library(OPENCV_HIPRTC_LIBRARY hiprtc HINTS "${hip_LIB_INSTALL_DIR}" "${hip_DIR}/../.." "${ROCM_PATH}/lib" /opt/rocm/lib)
  if(NOT OPENCV_HIPRTC_INCLUDE_DIR OR NOT OPENCV_HIPRTC_LIBRARY)
    message(FATAL_ERROR "Non-CPU HAL JIT requires hiprtc. Use OPENCV_ACCEL_GPU_AOT=ON for AOT.")
  endif()
  target_include_directories(${the_module} PRIVATE "${OPENCV_HIPRTC_INCLUDE_DIR}")
  target_link_libraries(${the_module} PRIVATE "${OPENCV_HIPRTC_LIBRARY}")
  mark_as_advanced(OPENCV_HIPRTC_INCLUDE_DIR OPENCV_HIPRTC_LIBRARY)
endif()
