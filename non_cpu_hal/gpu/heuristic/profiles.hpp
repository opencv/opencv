// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef OPENCV_NON_CPU_HAL_GPU_HEURISTIC_PROFILES_HPP
#define OPENCV_NON_CPU_HAL_GPU_HEURISTIC_PROFILES_HPP

// Non-CPU HAL: calibration rows for the HIP heuristic, generated at build time from profiles.csv.
// The checked-in coefficients are starting estimates. Empty trusted lists leave every kernel at its default.

namespace cv { namespace accel { namespace CV_GPU_NS {

namespace {

#include "accel_calibration_profiles.hpp"

/** @brief How a compiled variant runs on an architecture against the model's estimate, for what the model does not
see, such as the registers and the instruction-level parallelism of a larger patch: a factor on its predicted time,
keyed by stableKey() so a changed variant list drops it. */
struct VariantCalibration
{
    const char* arch;
    const char* variant;
    double factor;
};

// These launchers have no measured per-variant corrections yet. The calibration tool emits rows for measured keys.
const VariantCalibration VARIANT_CALIBRATIONS[] = {
    { "", "", 1.0 },
};

//! the factor of variant @p key on @p arch, 1 when none is calibrated
inline double variantFactor(const std::string& arch, const std::string& key)
{
    for (const VariantCalibration& v : VARIANT_CALIBRATIONS)
        if (arch == v.arch && key == v.variant)
            return v.factor;
    return 1;
}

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
