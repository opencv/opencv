// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef OPENCV_NON_CPU_HAL_GPU_CORE_FLIP_OPS_HPP
#define OPENCV_NON_CPU_HAL_GPU_CORE_FLIP_OPS_HPP

// Non-CPU HAL, GPU: the operation of flip, which launches its kernels (compiled with the GPU backend).

namespace cv { namespace accel { namespace CV_GPU_NS {

namespace {

#ifdef CV_ACCEL_GPU_HIP
struct FlipVariant
{
    static kernels::VariantInfo info() { return { nullptr, 0 }; }
};

struct FlipLaunch
{
    typedef kernels::VariantList<FlipVariant> Variants;

    template<typename Config>
    static kernels::LaunchShape shape(const kernels::Workload& w, const kernels::LaunchConfig& launch)
    {
        kernels::LaunchShape s;
        s.block[0] = (unsigned)launch.blockX;
        s.block[1] = (unsigned)launch.blockY;
        s.grid[0] = (unsigned)kernels::blocksFor(w.cols, launch.blockX);
        s.grid[1] = (unsigned)std::min(kernels::blocksFor(w.rows, launch.blockY), kernels::MAX_GRID_Y);
        return s;
    }
};

bool flipBlockAccepted(const kernels::KernelChoice& c, const DeviceInfo&, const kernels::Workload&)
{
    // The existing kernels launch at most 256 threads and use only the x and y axes.
    return c.launch.blockZ == 1 &&
           (long long)c.launch.blockX * c.launch.blockY <= kernels::BLOCK_X * kernels::BLOCK_Y;
}

int flipCandidates(const DeviceInfo&, const kernels::Workload&, kernels::LaunchConfig* out, int capacity)
{
    const int blocks[][2] = { { 16, 16 }, { 64, 4 }, { 32, 4 }, { 64, 2 } };
    const int count = std::min(capacity, (int)(sizeof(blocks) / sizeof(blocks[0])));
    for (int i = 0; i < count; ++i)
    {
        out[i].blockX = blocks[i][0];
        out[i].blockY = blocks[i][1];
    }
    return count;
}

KernelCost flipCost(int, const kernels::Workload& w, const kernels::LaunchConfig& launch,
                    const kernels::LaunchShape&, const DeviceInfo& device)
{
    const double pixels = (double)w.rows * w.cols;
    const double bytes = CV_ELEM_SIZE(w.type);
    const double warp = std::max(device.warpSize, 1);
    KernelCost cost;
    cost.memInstructions = 2 * pixels;
    cost.dramBytes = cost.memInstructions * bytes;
    cost.cacheBytes = cost.memInstructions / warp * warpAccessBytes(warp, bytes, bytes, launch.blockX);
    return cost;
}

const TunableKernel& flipTunable()
{
    static const TunableKernel k = [] {
        TunableKernel result = tunableKernel<FlipLaunch>("flip", nullptr, 0, &flipBlockAccepted);
        result.cost = &flipCost;
        result.candidates = &flipCandidates;
        return result;
    }();
    return k;
}
#endif

//! flip, one of the CoreOps the module mixes together (ops.hpp)
template<typename Base>
struct GpuFlipOps : Base
{
    bool flip(const UMat& src, UMat& dst, int flipCode, Stream& stream) CV_OVERRIDE;
};

template<typename Base>
bool GpuFlipOps<Base>::flip(const UMat& src, UMat& dst, int flipCode, Stream& stream)
{
    if (!runnable(src, dst))
        return false;
    GpuStream& s = gpuStreamOf(stream);
    DeviceGuard g(s.device_);
#ifdef CV_ACCEL_GPU_HIP
    kernels::Workload w;
    w.rows = src.rows;
    w.cols = src.cols;
    w.type = src.type();
    const auto tuning = s.tuning_->snapshot();
    kernels::KernelChoice c;
    if (!s.tuning_->select(*tuning, flipTunable(), s.device_, w, c))
        return false;
    const dim3 block(c.launch.blockX, c.launch.blockY);
#else
    const dim3 block(kernels::BLOCK_X, kernels::BLOCK_Y);
#endif
    const unsigned char* sp = (const unsigned char*)src.handle(ACCESS_READ) + src.offset;
    unsigned char* dp = (unsigned char*)dst.handle(ACCESS_WRITE) + dst.offset;
    const int esz = (int)src.elemSize();
    const CV_GPU(Error_t) r = src.u == dst.u
          ? kernels::flipInplace(dp, dst.step[0], src.rows, src.cols, esz, flipCode, s.s_, s.jit_.get(), block)
          : kernels::flip(sp, src.step[0], dp, dst.step[0], src.rows, src.cols, esz, flipCode, s.s_, s.jit_.get(), block);
    if (noKernelImage(r))
    {
        (void)CV_GPU(GetLastError)();
        return false;   // no code for this GPU in the build: nothing was queued, the CPU runs it
    }
    check(r, "flip");
    stream.retain({ src, dst });
    return true;
}

} // namespace

}}} // namespace cv::accel::CV_GPU_NS

#endif // OPENCV_NON_CPU_HAL_GPU_CORE_FLIP_OPS_HPP
