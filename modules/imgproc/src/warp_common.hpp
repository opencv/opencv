// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#ifndef __OPENCV_IMGPROC_WARP_COMMON_HPP__
#define __OPENCV_IMGPROC_WARP_COMMON_HPP__

#include "warp_common.vector.hpp"
#include "warp_common.scalar.hpp"

namespace cv {

typedef void (*ImgWarpFunc)(const float* x, const float* y, int len,
                            const void* src, size_t srcstep, Size size,
                            void* dst, const float* params,
                            int borderType, const void* borderVal);

ImgWarpFunc getImgWarpFunc(int type, int interpolation);

// Whether the linear kernel for 2 and 5+ channels takes the image. Float32 pixels of 32 and more
// channels from one source row or column are left to the generic path, which is faster for them
// and rounds the coordinates to fixed point, so their values differ from the 3-channel ones.
static inline bool hasWarpLinearGeneric(int type, int srcRows, int srcCols)
{
    const int depth = CV_MAT_DEPTH(type);
    if (depth == CV_32F && CV_MAT_CN(type) >= 32 && (srcRows == 1 || srcCols == 1))
        return false;
    return depth == CV_8U || depth == CV_16U || depth == CV_32F;
}

// Number of tasks for the row-parallel loop of the warp kernels. Counting pixels only (one task per
// 65536) leaves a 256x256 image with 5 or more channels on one thread, although a pixel of such an
// image costs several times as much. An image that already has a task per thread keeps that count;
// a smaller one with more than 4 channels is split by samples (pixels times channels) into up to two
// tasks per thread, never below 32768 samples a task. Images with 1 to 4 channels keep the pixel count.
static inline double warpStripes(size_t total, int cn)
{
    const double tasks = total/(double)(1<<16), threads = getNumThreads();
    if (tasks >= threads || cn <= 4)
        return tasks;
    return std::max(tasks, std::min(2.*threads, (double)total * cn / (double)(1<<15)));
}

}

#endif // __OPENCV_IMGPROC_WARP_COMMON_HPP__
