// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef OPENCV_NON_CPU_HAL_GPU_HEURISTIC_PROFILES_HPP
#define OPENCV_NON_CPU_HAL_GPU_HEURISTIC_PROFILES_HPP

// Non-CPU HAL, GPU: the calibrated efficiencies of the architectures the heuristic was fitted on (compiled with the
// GPU backend). An entry is per architecture, never per product: it scales the theoretical throughputs of any GPU of
// that architecture. calibration/ (README.md) measures, fits and writes these rows.

namespace cv { namespace accel { namespace CV_GPU_NS {

namespace {

// arch, dram, cache, memInstr, shared, fp, integer, launchUs, barrierCycles, blockCycles, workspaceUs, latencyCycles,
// cacheMB, latencyKB, issueWarps, tailWeight, overlap, trusted kernels. Coefficients from earlier measurements provide starting estimates.
// The current launchers require validation before their kernels can be listed as trusted.
const Calibration CALIBRATIONS[] = {
#ifdef CV_ACCEL_GPU_HIP
    { "hip",
      3.255, 3.599, 9.084, 9.085, 0.285, 0.5158, 2.037, 509.5, 81.6, 2.083, 1057, 63.28, 2, 49.53, 1.33, 1.359,
      "" },
    { "gfx1151",
      3.255, 3.599, 9.084, 9.085, 0.285, 0.5158, 2.037, 509.5, 81.6, 2.083, 1057, 63.28, 2, 49.53, 1.33, 1.359,
      "" },
#else
    { "cuda",
      1.035, 2.36, 0.513, 20.3, 0.1302, 0.5053, 1.408, 229, 40.5, 1.603, 200, 105.1, 2, 26.56, 1.293, 2.552,
      "" },
    { "sm_89",
      1.035, 2.36, 0.513, 20.3, 0.1302, 0.5053, 1.408, 229, 40.5, 1.603, 200, 105.1, 2, 26.56, 1.293, 2.552,
      "" },
#endif
};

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

//! the calibration of @p arch, else its runtime's guesses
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
