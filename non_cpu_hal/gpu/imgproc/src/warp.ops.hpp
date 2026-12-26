// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef OPENCV_NON_CPU_HAL_GPU_IMGPROC_WARP_OPS_HPP
#define OPENCV_NON_CPU_HAL_GPU_IMGPROC_WARP_OPS_HPP

// Non-CPU HAL, GPU: the operation of warpAffine, which launches its kernels (compiled with the GPU backend).

namespace cv { namespace accel { namespace CV_GPU_NS {

namespace {

//! warpAffine, one of the ImgprocOps the module mixes together (ops.hpp)
template<typename Base>
struct GpuWarpOps : Base
{
    bool warpAffine(const UMat& src, UMat& dst, const double M[6], int interpolation, int borderType,
                    const Scalar& borderValue, Stream& stream) CV_OVERRIDE;
};

// The GPU follows the CPU floating-point warp.
template<typename Base>
bool GpuWarpOps<Base>::warpAffine(const UMat& src, UMat& dst, const double M[6], int interpolation, int borderType,
                                  const Scalar& borderValue, Stream& stream)
{
    const int depth = src.depth(), cn = src.channels();
    if (!usableImage(src) || !usableImage(dst) || cn == 2 ||
        (depth != CV_8U && depth != CV_16U && depth != CV_32F) ||
        (interpolation != kernels::INTER_NEAREST && interpolation != kernels::INTER_LINEAR) ||
        borderType > BORDER_REFLECT_101)
        return false;
    float fM[6], bval[4];
    for (int i = 0; i < 6; i++)
        fM[i] = (float)M[i];
    for (int c = 0; c < 4; c++)
        bval[c] = depth == CV_8U ? saturate_cast<uchar>(borderValue[c])
                : depth == CV_16U ? saturate_cast<ushort>(borderValue[c]) : (float)borderValue[c];
    GpuStream& s = gpuStreamOf(stream);
    DeviceGuard g(s.device_);
    // For overlapping storage, warp into a temporary so a failed launch leaves the input intact.
    const bool aliases = src.u == dst.u;
    UMat tmp;
    if (aliases)
        tmp.createOn(getDevice(src), dst.size(), dst.type(), USAGE_ALLOCATE_DEVICE_MEMORY);
    UMat& out = aliases ? tmp : dst;
    const unsigned char* sp = (const unsigned char*)src.handle(ACCESS_READ) + src.offset;
    unsigned char* dp = (unsigned char*)out.handle(ACCESS_READ) + out.offset;
    const CV_GPU(Error_t) r = kernels::warpAffine(sp, src.step[0], src.rows, src.cols, dp, out.step[0], out.rows, out.cols,
                                                 depth, cn, fM, bval, interpolation, borderType, s.s_, s.jit_.get());
    if (noKernelImage(r))
    {
        (void)CV_GPU(GetLastError)();
        return false;   // no code for this GPU in the build: the warp was not queued, the CPU runs it
    }
    check(r, "warpAffine");
    unsigned char* dstPtr = (unsigned char*)dst.handle(ACCESS_WRITE) + dst.offset;
    CV_GPU(Error_t) copyResult = CV_GPU(Success);
    if (aliases)
        copyResult = copyRowsAsync(dstPtr, dst.step[0], dp, out.step[0], dst.cols * dst.elemSize(), dst.rows, s.s_);
    stream.retain({ src, dst, tmp });
    check(copyResult, "warpAffine copy");
    return true;
}

} // namespace

}}} // namespace cv::accel::CV_GPU_NS

#endif // OPENCV_NON_CPU_HAL_GPU_IMGPROC_WARP_OPS_HPP
