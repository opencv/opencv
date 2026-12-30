set(the_description "2D Features Framework")

ocv_add_dispatched_file(sift SSE4_1 AVX2 AVX512_SKX)

set(debug_modules "")
if(DEBUG_opencv_features2d)
  list(APPEND debug_modules opencv_highgui)
endif()
ocv_define_module(features2d opencv_imgproc ${debug_modules} OPTIONAL opencv_flann WRAP java objc python js)

if(TARGET opencv_test_features2d)
  target_compile_definitions(opencv_test_features2d PRIVATE OPENCV_FEATURES2D_TEST_HOOKS=1)
  target_include_directories(opencv_test_features2d PRIVATE "${CMAKE_CURRENT_LIST_DIR}/src")

  if(TARGET opencv_features2d)
    target_compile_definitions(opencv_features2d PRIVATE OPENCV_FEATURES2D_TEST_HOOKS=1)
  endif()
endif()

ocv_install_3rdparty_licenses(mscr "${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/mscr/chi_table_LICENSE.txt")
ocv_install_3rdparty_licenses(features2d "${CMAKE_CURRENT_SOURCE_DIR}/src/kaze/LICENSE.KAZE" "${CMAKE_CURRENT_SOURCE_DIR}/src/kaze/LICENSE.AKAZE")
