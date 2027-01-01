# Detect and enable g2o (vendored 3rdparty/g2o or external).
# Sets HAVE_G2O, G2O_LIBRARIES, G2O_INCLUDE_DIRS.
set(HAVE_G2O FALSE)

if(NOT WITH_G2O)
  return()
endif()

if(NOT HAVE_EIGEN)
  message(STATUS "G2O: skipped — Eigen3 is required but not found")
  return()
endif()

ocv_option(BUILD_G2O "Force to build g2o from vendored sources" ON)

if(BUILD_G2O)
  add_subdirectory("${OpenCV_SOURCE_DIR}/3rdparty/g2o")

  if(TARGET g2o)
    set(HAVE_G2O TRUE)
    message(STATUS "G2O: builtin/3rdparty static library ready")
  else()
    message(STATUS "G2O: build did not produce a library")
  endif()
else()
  # BUILD_G2O=OFF: use an external g2o installation. It can also be configured
  # manually via -DG2O_INCLUDE_DIRS=... -DG2O_LIBRARIES=...
  if(NOT G2O_INCLUDE_DIRS OR NOT G2O_LIBRARIES)
    find_package(g2o QUIET CONFIG)
  endif()

  if(TARGET g2o::core AND TARGET g2o::types_sba AND TARGET g2o::types_sim3)
    set(G2O_LIBRARIES g2o::core)
    foreach(_g2o_target g2o::stuff g2o::types_sba g2o::types_sim3 g2o::solver_eigen)
      if(TARGET ${_g2o_target})
        list(APPEND G2O_LIBRARIES ${_g2o_target})
      endif()
    endforeach()
    set(HAVE_G2O TRUE)
  elseif(G2O_LIBRARIES AND G2O_INCLUDE_DIRS)
    set(HAVE_G2O TRUE)
  endif()

  if(HAVE_G2O)
    message(STATUS "G2O: external package ready")
  else()
    message(STATUS "G2O: external g2o not found (set G2O_INCLUDE_DIRS/G2O_LIBRARIES or use -DBUILD_G2O=ON)")
  endif()
endif()
