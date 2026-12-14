// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef OPENCV_NON_CPU_HAL_GPU_CORE_NORMALIZE_OPS_HPP
#define OPENCV_NON_CPU_HAL_GPU_CORE_NORMALIZE_OPS_HPP

// Non-CPU HAL, GPU: the operation of normalize, which launches its kernels (compiled with the GPU backend).

namespace cv { namespace accel { namespace CV_GPU_NS {

namespace {

//! the depths normalize's kernels read and write
inline bool normalizeDepth(int depth)
{
    return depth == CV_8U || depth == CV_8S || depth == CV_16U || depth == CV_16S || depth == CV_32S ||
           depth == CV_32F;
}

//! normalize, one of the CoreOps the module mixes together (ops.hpp)
template<typename Base>
struct GpuNormalizeOps : Base
{
    bool normalize(const UMat& src, UMat& dst, double a, double b, int normType, const UMat& mask,
                   bool clearUnmasked, Stream& stream) CV_OVERRIDE;
};

// Masks of several channels, which only norms other than NORM_MINMAX take on the CPU, are left to the CPU. An input
// elsewhere in the output's buffer is copied first, as the conversion would overwrite it before reading it.
template<typename Base>
bool GpuNormalizeOps<Base>::normalize(const UMat& src, UMat& dst, double a, double b, int normType, const UMat& mask,
                                      bool clearUnmasked, Stream& stream)
{
    const int cn = src.channels();
    if (src.dims != 2 || dst.dims != 2 || dst.size() != src.size() || dst.channels() != cn || cn > 4 ||
        !normalizeDepth(src.depth()) || !normalizeDepth(dst.depth()) || (long long)src.cols * cn > INT_MAX / 2 ||
        (normType != NORM_INF && normType != NORM_L1 && normType != NORM_L2 && normType != NORM_MINMAX) ||
        src.u->refcount != 0 || dst.u->refcount != 0)
        return false;
    if (!mask.empty() && (cn != 1 || mask.dims != 2 || mask.size() != src.size() || mask.channels() != 1 ||
                          (mask.depth() != CV_8U && mask.depth() != CV_8S && mask.depth() != CV_Bool) ||
                          mask.u->refcount != 0 || mask.u == dst.u))
        return false;
    GpuStream& s = gpuStreamOf(stream);
    DeviceGuard g(s.device_);
    const Device device = getDevice(src);
    UMat in = src;
    if (src.u == dst.u && (src.offset != dst.offset || src.step[0] != dst.step[0] || src.elemSize() != dst.elemSize()))
    {
        in.createOn(device, src.size(), src.type(), USAGE_ALLOCATE_DEVICE_MEMORY);
        src.copyTo(in);
    }
    UMat workspace;
    workspace.createOn(device, Size((int)kernels::normalizeWorkspaceSize(), 1), CV_8U, USAGE_ALLOCATE_DEVICE_MEMORY);
    const unsigned char* sp = (const unsigned char*)in.handle(ACCESS_READ) + in.offset;
    unsigned char* dp = (unsigned char*)dst.handle(ACCESS_WRITE) + dst.offset;
    const unsigned char* mp = mask.empty() ? 0 : (const unsigned char*)mask.handle(ACCESS_READ) + mask.offset;
    const CV_GPU(Error_t) r = kernels::normalize(sp, in.step[0], in.rows, in.cols, in.depth(), cn, dp, dst.step[0],
                                                 dst.depth(), mp, mask.empty() ? 0 : mask.step[0], clearUnmasked,
                                                 normType, a, b, workspace.handle(ACCESS_RW), s.s_, s.jit_.get());
    stream.retain({ in, dst, mask, workspace });
    if (noKernelImage(r))
    {
        (void)CV_GPU(GetLastError)();
        return false;   // no code for this GPU in the build: nothing was queued after the input copy, the CPU runs it
    }
    check(r, "normalize");
    return true;
}

} // namespace

}}} // namespace cv::accel::CV_GPU_NS

#endif // OPENCV_NON_CPU_HAL_GPU_CORE_NORMALIZE_OPS_HPP
