// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef OPENCV_NON_CPU_HAL_GPU_IMGPROC_SMOOTH_OPS_HPP
#define OPENCV_NON_CPU_HAL_GPU_IMGPROC_SMOOTH_OPS_HPP

// Non-CPU HAL, GPU: the operation of GaussianBlur, which launches its kernels (compiled with the GPU backend).

namespace cv { namespace accel { namespace CV_GPU_NS {

namespace {

//! A continuous kernel of the type and odd length accepted by the GPU.
bool validKernel(const Mat& k, int type)
{
    const size_t n = k.total();
    return k.type() == type && k.isContinuous() && n % 2 == 1 && n <= kernels::GAUSSIAN_MAX_TAPS;
}

//! the shared memory a block may take on @p device
size_t sharedBytesPerBlock(int device)
{
    int v = 0;
    check(CV_GPU(DeviceGetAttribute)(&v, CV_GPU_ATTR_MAX_SHARED_PER_BLOCK, device), "DeviceGetAttribute");
    return (size_t)v;
}

//! gaussianBlur, one of the ImgprocOps the module mixes together (ops.hpp)
template<typename Base>
struct GpuSmoothOps : Base
{
    bool gaussianBlur(const UMat& src, UMat& dst, const Mat& kx, const Mat& ky, int borderType,
                      Stream& stream) CV_OVERRIDE;
};

// one pass of tiles where the output is another buffer and a tile fits the shared memory of a block, else two passes
// through a row buffer, which let the output alias the input in any way; BORDER_WRAP is left to the CPU, whose
// floating-point filters reject it, and so is a region without BORDER_ISOLATED, which reads its parent beyond its edges
template<typename Base>
bool GpuSmoothOps<Base>::gaussianBlur(const UMat& src, UMat& dst, const Mat& kx, const Mat& ky, int borderType,
                                      Stream& stream)
{
    if (src.isSubmatrix() && !(borderType & BORDER_ISOLATED))
        return false;
    borderType &= ~BORDER_ISOLATED;
    const int depth = src.depth(), cn = src.channels();
    const int tapType = depth == CV_8U ? CV_16U : depth == CV_16U ? CV_32U : CV_32F;
    if (!usableImage(src) || !usableImage(dst) || borderType == BORDER_WRAP || borderType > BORDER_REFLECT_101 ||
        (depth != CV_8U && depth != CV_16U && depth != CV_16S && depth != CV_32F) ||
        !validKernel(kx, tapType) || !validKernel(ky, tapType))
        return false;
    GpuStream& s = gpuStreamOf(stream);
    DeviceGuard g(s.device_);
    kernels::GaussianBlurArgs a;
    a.rows = src.rows;
    a.cols = src.cols;
    a.depth = depth;
    a.cn = cn;
    a.kx = kx.ptr();
    a.kxn = (int)kx.total();
    a.ky = ky.ptr();
    a.kyn = (int)ky.total();
    a.border = borderType;
    a.buf = 0;
    a.bstep = 0;
    UMat buf;
    if (src.u == dst.u || kernels::gaussianBlurTileBytes(depth, cn, a.kyn) > sharedBytesPerBlock(s.device_))
    {
        // the row sums: 16 bits for CV_8U, else 32, in memory only the kernels touch
        buf.createOn(getDevice(src), src.size(), CV_MAKETYPE(depth == CV_8U ? CV_16U : CV_32F, cn),
                     USAGE_ALLOCATE_DEVICE_MEMORY);
        a.buf = (unsigned char*)buf.handle(ACCESS_WRITE);
        a.bstep = buf.step[0];
    }
    a.src = (const unsigned char*)src.handle(ACCESS_READ) + src.offset;
    a.sstep = src.step[0];
    a.dst = (unsigned char*)dst.handle(ACCESS_WRITE) + dst.offset;
    a.dstep = dst.step[0];
    const CV_GPU(Error_t) r = kernels::gaussianBlur(a, s.s_, s.jit_.get());
    stream.retain({ src, dst, buf });   // a failed column pass leaves the row pass queued
    if (noKernelImage(r))
    {
        (void)CV_GPU(GetLastError)();
        return false;   // no code for this GPU in the build: nothing was queued, the CPU runs it
    }
    check(r, "GaussianBlur");
    return true;
}

} // namespace

}}} // namespace cv::accel::CV_GPU_NS

#endif // OPENCV_NON_CPU_HAL_GPU_IMGPROC_SMOOTH_OPS_HPP
