// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef OPENCV_NON_CPU_HAL_GPU_CORE_NORMALIZE_HPP
#define OPENCV_NON_CPU_HAL_GPU_CORE_NORMALIZE_HPP

// Non-CPU HAL, GPU: normalize, a reduction then a scaled conversion with the scale computed on the device, so that
// nothing waits for the device: what its kernels and its operation share.

namespace cv { namespace accel { namespace CV_GPU_NS { namespace kernels {

//! the bytes of device memory normalize() needs for the results passed between its kernels
size_t normalizeWorkspaceSize();

/** @brief cv::normalize of the @p rows x @p cols image @p src of @p sdepth with @p cn channels into @p dst of
@p ddepth, both CV_8U, CV_8S, CV_16U, CV_16S, CV_32S or CV_32F: @p normType NORM_INF, NORM_L1 or NORM_L2 scales the
image to that norm @p a, NORM_MINMAX maps its range to [min(a, b), max(a, b)], with the scale and shift computed on
the device in cv::normalize's double arithmetic. With a single-channel @p mask (1-byte elements, NULL for none),
only its nonzero pixels count and are written; the others keep their values, or become 0 when @p clearUnmasked.
@p workspace is normalizeWorkspaceSize() bytes of device memory. */
CV_GPU(Error_t) normalize(const unsigned char* src, size_t sstep, int rows, int cols, int sdepth, int cn,
                          unsigned char* dst, size_t dstep, int ddepth, const unsigned char* mask, size_t mstep,
                          bool clearUnmasked, int normType, double a, double b, void* workspace,
                          CV_GPU(Stream_t) s, JitCache* jit = 0);

}}}} // namespace cv::accel::CV_GPU_NS::kernels

#endif // OPENCV_NON_CPU_HAL_GPU_CORE_NORMALIZE_HPP
