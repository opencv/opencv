// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef OPENCV_NON_CPU_HAL_GPU_CONSTANTS_HPP
#define OPENCV_NON_CPU_HAL_GPU_CONSTANTS_HPP
namespace cv { namespace accel { namespace CV_GPU_NS { namespace kernels {
const int BLOCK_X = 32, BLOCK_Y = 8;
const long long MAX_GRID_Y = 65535;

#ifndef CV_ACCEL_GPU_JIT_DEVICE
inline long long blocksFor(long long n, long long per)
{
    return n <= 0 || per <= 0 ? 1 : (n + per - 1) / per;
}
#endif

}}}}
#endif
