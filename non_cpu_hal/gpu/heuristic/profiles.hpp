// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef OPENCV_NON_CPU_HAL_GPU_HEURISTIC_PROFILES_HPP
#define OPENCV_NON_CPU_HAL_GPU_HEURISTIC_PROFILES_HPP

// Non-CPU HAL: calibration rows for the HIP heuristic, generated at build time from profiles.csv.
// The checked-in coefficients are starting estimates. Empty trusted lists leave every kernel at its default.

#include "accel_calibration_profiles.hpp"

namespace cv { namespace accel { namespace CV_GPU_NS {

namespace {

//! the calibration of @p arch, else the HIP fallback
inline const Calibration& calibrationOf(const std::string& arch)
{
    for (const Calibration& c : CALIBRATIONS)
        if (arch == c.arch)
            return c;
    return CALIBRATIONS[0];
}

} // namespace

}}} // namespace cv::accel::CV_GPU_NS

#endif // OPENCV_NON_CPU_HAL_GPU_HEURISTIC_PROFILES_HPP
