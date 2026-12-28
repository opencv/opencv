// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include "math.hpp"
#include "vector_traits.hpp"
#include "execution.hpp"

#include "../cuda4dnn/csl/stream.hpp"
#include "../cuda4dnn/csl/span.hpp"
#include "../cuda4dnn/kernels/rms_norm.hpp"

#include <opencv2/core.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>

using namespace cv::dnn::cuda4dnn::csl;
using namespace cv::dnn::cuda4dnn::csl::device;

namespace cv { namespace dnn { namespace cuda4dnn { namespace kernels {

namespace rms_norm_detail {

    __device__ __forceinline__ float block_reduce_sum(float val, float* smem) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            val += WARP_SHFL_XOR(val, off);
        if (blockDim.x <= 32)
            return val;
        const int tid = threadIdx.x;
        const int lane = tid & 31;
        const int wid = tid >> 5;
        const int nwarps = blockDim.x >> 5;
        if (lane == 0) smem[wid] = val;
        __syncthreads();
        if (wid == 0) {
            float v = (lane < nwarps) ? smem[lane] : 0.f;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                v += WARP_SHFL_XOR(v, off);
            if (lane == 0) smem[0] = v;
        }
        __syncthreads();
        return smem[0];
    }

    constexpr int REG_BLOCK = 256;
    constexpr int TWO_PASS_BLOCK = 512;
    static_assert(REG_BLOCK > 0 && REG_BLOCK <= 1024 && (REG_BLOCK % 32) == 0,
                  "REG_BLOCK must be a positive multiple of warp size (<= 1024)");
    static_assert(TWO_PASS_BLOCK > 0 && TWO_PASS_BLOCK <= 1024 && (TWO_PASS_BLOCK % 32) == 0,
                  "TWO_PASS_BLOCK must be a positive multiple of warp size (<= 1024)");
    constexpr int MAX_REG_ITEMS_PER_THREAD = 16;
    constexpr std::size_t MAX_REG_NORM_SIZE =
        static_cast<std::size_t>(REG_BLOCK) * MAX_REG_ITEMS_PER_THREAD;

    // Single-pass register-cached RMSNorm (norm_size <= MAX_REG_NORM_SIZE).
    // V = 16/sizeof(T) for 16-byte-aligned rows, V = 1 for unaligned / odd-width rows.
    // Static unrolling over MAX_VECS x V keeps reg[][] in hardware registers with 0 local spills.
    template <class T, int V, int MAX_VECS>
    __global__ void fused_rmsnorm_reg_kernel(
        T* output, const T* input, const T* __restrict__ scale,
        std::int64_t loops, int nvec, float inv_n, float eps)
    {
        using vec_t = device::vector_type<T, V>;
        __shared__ float smem[32];
        const int tid = threadIdx.x;
        const auto* s_v = reinterpret_cast<const vec_t*>(scale);

        for (std::int64_t row = blockIdx.x; row < loops; row += gridDim.x) {
            if (row != blockIdx.x && blockDim.x > 32)
                __syncthreads();
            const auto* in_v = reinterpret_cast<const vec_t*>(input) + row * nvec;
            auto* out_v = reinterpret_cast<vec_t*>(output) + row * nvec;

            float reg[MAX_VECS][V];
            float sq = 0.f;
#pragma unroll
            for (int i = 0; i < MAX_VECS; ++i) {
                const int vc = tid + i * REG_BLOCK;
                if (vc < nvec) {
                    vec_t xv;
                    device::v_load(xv, in_v[vc]);
#pragma unroll
                    for (int j = 0; j < V; ++j) {
                        const float fx = static_cast<float>(xv.data[j]);
                        reg[i][j] = fx;
                        sq += fx * fx;
                    }
                }
            }
            const float inv_rms = rsqrtf(block_reduce_sum(sq, smem) * inv_n + eps);

#pragma unroll
            for (int i = 0; i < MAX_VECS; ++i) {
                const int vc = tid + i * REG_BLOCK;
                if (vc < nvec) {
                    vec_t sv, ov;
                    device::v_load(sv, s_v[vc]);
#pragma unroll
                    for (int j = 0; j < V; ++j)
                        ov.data[j] = static_cast<T>(reg[i][j] * inv_rms * static_cast<float>(sv.data[j]));
                    device::v_store(out_v[vc], ov);
                }
            }
        }
    }

    // Two-pass streaming RMSNorm for large rows (norm_size > MAX_REG_NORM_SIZE), zero workspace.
    template <class T, int V>
    __global__ void fused_rmsnorm_2pass_kernel(
        T* output, const T* input, const T* __restrict__ scale,
        std::int64_t loops, std::size_t nvec, float inv_n, float eps)
    {
        using vec_t = device::vector_type<T, V>;
        __shared__ float smem[32];
        const int tid = threadIdx.x;
        const auto* s_v = reinterpret_cast<const vec_t*>(scale);

        for (std::int64_t row = blockIdx.x; row < loops; row += gridDim.x) {
            if (row != blockIdx.x)
                __syncthreads();
            const auto* in_v = reinterpret_cast<const vec_t*>(input) + row * static_cast<std::int64_t>(nvec);
            auto* out_v = reinterpret_cast<vec_t*>(output) + row * static_cast<std::int64_t>(nvec);

            float sq = 0.f;
            for (std::size_t vc = tid; vc < nvec; vc += blockDim.x) {
                vec_t xv;
                device::v_load(xv, in_v[vc]);
#pragma unroll
                for (int j = 0; j < V; ++j) {
                    const float fx = static_cast<float>(xv.data[j]);
                    sq += fx * fx;
                }
            }
            const float inv_rms = rsqrtf(block_reduce_sum(sq, smem) * inv_n + eps);

            for (std::size_t vc = tid; vc < nvec; vc += blockDim.x) {
                vec_t xv, sv, ov;
                device::v_load(xv, in_v[vc]);
                device::v_load(sv, s_v[vc]);
#pragma unroll
                for (int j = 0; j < V; ++j)
                    ov.data[j] = static_cast<T>(static_cast<float>(xv.data[j]) * inv_rms * static_cast<float>(sv.data[j]));
                device::v_store(out_v[vc], ov);
            }
        }
    }

    template <class T, int V, int MaxV, bool Enabled>
    struct LaunchRegTier {
        static bool try_launch(const Stream&, unsigned int, T*, const T*, const T*,
                               std::int64_t, int, float, float) {
            return false;
        }
    };

    template <class T, int V, int MaxV>
    struct LaunchRegTier<T, V, MaxV, true> {
        static bool try_launch(const Stream& stream, unsigned int grid,
                               T* out_p, const T* in_p, const T* s_p,
                               std::int64_t n_rows, int nvec_i, float inv_n, float eps) {
            if (nvec_i > MaxV * REG_BLOCK)
                return false;
            auto policy = execution_policy(dim3(grid), dim3(REG_BLOCK), stream);
            auto kernel = fused_rmsnorm_reg_kernel<T, V, MaxV>;
            launch_kernel(kernel, policy, out_p, in_p, s_p, n_rows, nvec_i, inv_n, eps);
            return true;
        }
    };

    template <class T, int V>
    void launch_rmsnorm(const Stream& stream, T* out_p, const T* in_p, const T* s_p,
                        std::int64_t n_rows, std::size_t norm_size, float inv_n, float eps)
    {
        static_assert(MAX_REG_ITEMS_PER_THREAD % V == 0, "MAX_REG_ITEMS_PER_THREAD must be divisible by V");
        constexpr int FULL_VECS = MAX_REG_ITEMS_PER_THREAD / V;
        const unsigned int grid = static_cast<unsigned int>(std::min<std::int64_t>(n_rows, 65535LL));
        const std::size_t nvec = norm_size / V;

        if (norm_size <= MAX_REG_NORM_SIZE) {
            const int nvec_i = static_cast<int>(nvec);
            CV_Assert(nvec_i <= FULL_VECS * REG_BLOCK);
            if (nvec_i <= REG_BLOCK) {
                // Size block to warp multiple covering nvec so narrow rows don't waste warps.
                const unsigned int block = static_cast<unsigned int>(
                    std::min<int>(REG_BLOCK, std::max<int>(32, ((nvec_i + 31) / 32) * 32)));
                auto policy = execution_policy(dim3(grid), dim3(block), stream);
                auto kernel = fused_rmsnorm_reg_kernel<T, V, 1>;
                launch_kernel(kernel, policy, out_p, in_p, s_p, n_rows, nvec_i, inv_n, eps);
            } else if (LaunchRegTier<T, V, 2, (FULL_VECS > 2)>::try_launch(
                           stream, grid, out_p, in_p, s_p, n_rows, nvec_i, inv_n, eps)) {
            } else if (LaunchRegTier<T, V, 4, (FULL_VECS > 4)>::try_launch(
                           stream, grid, out_p, in_p, s_p, n_rows, nvec_i, inv_n, eps)) {
            } else if (LaunchRegTier<T, V, 8, (FULL_VECS > 8)>::try_launch(
                           stream, grid, out_p, in_p, s_p, n_rows, nvec_i, inv_n, eps)) {
            } else {
                auto policy = execution_policy(dim3(grid), dim3(REG_BLOCK), stream);
                auto kernel = fused_rmsnorm_reg_kernel<T, V, FULL_VECS>;
                launch_kernel(kernel, policy, out_p, in_p, s_p, n_rows, nvec_i, inv_n, eps);
            }
        } else {
            auto policy = execution_policy(dim3(grid), dim3(TWO_PASS_BLOCK), stream);
            auto kernel = fused_rmsnorm_2pass_kernel<T, V>;
            launch_kernel(kernel, policy, out_p, in_p, s_p, n_rows, nvec, inv_n, eps);
        }
    }

} // namespace rms_norm_detail

template <class T>
void fused_rmsnorm(const Stream& stream, Span<T> output, View<T> input,
                   View<T> scale, std::size_t loops, std::size_t norm_size, float eps)
{
    if (loops == 0 || norm_size == 0)
        return;

    CV_Assert(output.size() == input.size());
    CV_Assert(input.size() >= 0 && static_cast<std::size_t>(input.size()) == loops * norm_size);
    CV_Assert(scale.size() >= 0 && static_cast<std::size_t>(scale.size()) == norm_size);

    T* out_p = output.data().get();
    const T* in_p = input.data().get();
    const T* s_p = scale.data().get();
    const std::int64_t n_rows = static_cast<std::int64_t>(loops);
    const float inv_n = 1.f / static_cast<float>(norm_size);

    constexpr std::size_t V16 = 16 / sizeof(T);
    if (is_fully_aligned<T>(output, V16) && is_fully_aligned<T>(input, V16) && is_fully_aligned<T>(scale, V16)) {
        rms_norm_detail::launch_rmsnorm<T, static_cast<int>(V16)>(
            stream, out_p, in_p, s_p, n_rows, norm_size, inv_n, eps);
    } else {
        rms_norm_detail::launch_rmsnorm<T, 1>(
            stream, out_p, in_p, s_p, n_rows, norm_size, inv_n, eps);
    }
}

#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 530)
template void fused_rmsnorm(const Stream&, Span<__half>, View<__half>, View<__half>, std::size_t, std::size_t, float);
#endif
template void fused_rmsnorm(const Stream&, Span<float>, View<float>, View<float>, std::size_t, std::size_t, float);

}}}} // namespace cv::dnn::cuda4dnn::kernels
