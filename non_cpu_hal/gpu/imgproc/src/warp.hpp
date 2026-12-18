// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef OPENCV_NON_CPU_HAL_GPU_IMGPROC_WARP_HPP
#define OPENCV_NON_CPU_HAL_GPU_IMGPROC_WARP_HPP

// Non-CPU HAL, GPU: warpPerspective with nearest and linear interpolation, in the CPU's float arithmetic: what its
// kernels and its operation share.

namespace cv { namespace accel { namespace CV_GPU_NS { namespace kernels {

/** @brief warpPerspective of the @p srows x @p scols image @p src into the @p drows x @p dcols image @p dst, of CV_8U,
CV_16U or CV_32F with 1, 3 or 4 channels: output pixel (x, y) is input ((M[0]x + M[1]y + M[2]) / w,
(M[3]x + M[4]y + M[5]) / w) with w = M[6]x + M[7]y + M[8], @p interpolation INTER_NEAREST or INTER_LINEAR, read
through @p border where it falls outside. @p bval is the BORDER_CONSTANT pixel, already in the range of @p depth. */
CV_GPU(Error_t) warpPerspective(const unsigned char* src, size_t sstep, int srows, int scols,
                                unsigned char* dst, size_t dstep, int drows, int dcols, int depth, int cn,
                                const float M[9], const float bval[4], int interpolation, int border,
                                CV_GPU(Stream_t) s, JitCache* jit = 0);

}}}} // namespace cv::accel::CV_GPU_NS::kernels

#endif // OPENCV_NON_CPU_HAL_GPU_IMGPROC_WARP_HPP
