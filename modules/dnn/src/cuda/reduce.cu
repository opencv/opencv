// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include "limits.hpp"
#include "math.hpp"

#include "../cuda4dnn/csl/stream.hpp"
#include "../cuda4dnn/csl/span.hpp"

#include "../cuda4dnn/kernels/reduce.hpp"

#include <opencv2/core.hpp>

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

using namespace cv::dnn::cuda4dnn::csl;

namespace cv { namespace dnn { namespace cuda4dnn { namespace kernels {

    namespace detail {
        constexpr int kMaxReduceRank = 16;

        template <class T>
        struct accumulation_type { using type = T; };
        template <>
        struct accumulation_type<__half> { using type = float; };

        struct ReduceSumNdMetadata {
            int output_segment_count{};
            int reduction_segment_count{};
            std::int64_t output_segment_sizes[kMaxReduceRank]{};
            std::int64_t output_segment_strides[kMaxReduceRank]{};
            std::int64_t reduction_segment_sizes[kMaxReduceRank]{};
            std::int64_t reduction_segment_strides[kMaxReduceRank]{};
            std::int64_t output_count{};
            std::int64_t reduction_count{};
        };

        // Host-side: collapses `dims` into runs of reduced / non-reduced axes to shorten the per-element index decode.
        static inline void build_reduce_metadata(const std::vector<std::int64_t>& dims,
                                                 const std::vector<std::int64_t>& axes,
                                                 ReduceSumNdMetadata& metadata) {
            const int rank = static_cast<int>(dims.size());
            std::array<std::int64_t, kMaxReduceRank> strides{};
            std::int64_t stride = 1;
            for (int axis = rank - 1; axis >= 0; --axis) {
                CV_Assert(dims[axis] > 0);
                strides[axis] = stride;
                stride *= dims[axis];
            }

            std::array<bool, kMaxReduceRank> reduced{};
            if (axes.empty()) {
                for (int axis = 0; axis < rank; ++axis) reduced[axis] = true;
            } else {
                for (std::int64_t axis : axes) {
                    if (axis < 0) axis += rank;
                    CV_Assert(axis >= 0 && axis < rank);
                    reduced[axis] = true;
                }
            }

            std::int64_t output_count = 1;
            std::int64_t reduction_count = 1;
            for (int axis = 0; axis < rank;) {
                const bool is_reduced = reduced[axis];
                std::int64_t segment_size = 1;
                int last_axis = axis;
                do {
                    segment_size *= dims[axis];
                    last_axis = axis++;
                } while (axis < rank && reduced[axis] == is_reduced);

                if (is_reduced) {
                    const int segment = metadata.reduction_segment_count++;
                    metadata.reduction_segment_sizes[segment] = segment_size;
                    metadata.reduction_segment_strides[segment] = strides[last_axis];
                    reduction_count *= segment_size;
                } else {
                    const int segment = metadata.output_segment_count++;
                    metadata.output_segment_sizes[segment] = segment_size;
                    metadata.output_segment_strides[segment] = strides[last_axis];
                    output_count *= segment_size;
                }
            }
            metadata.output_count = output_count;
            metadata.reduction_count = reduction_count;
        }

        static inline bool is_contiguous_inner(const ReduceSumNdMetadata& metadata) {
            return metadata.reduction_segment_count == 1 &&
                   metadata.reduction_segment_strides[0] == 1 &&
                   (metadata.output_segment_count == 0 ||
                    (metadata.output_segment_count == 1 &&
                     metadata.output_segment_strides[0] == metadata.reduction_count));
        }

        template <int GroupSize>
        __device__ __forceinline__ unsigned int subwarp_mask() {
            static_assert(GroupSize >= 1 && GroupSize <= csl::device::GPU_WARP_SIZE &&
                          (GroupSize & (GroupSize - 1)) == 0,
                          "GroupSize must be a power of two <= GPU_WARP_SIZE");
            constexpr unsigned int group_bits = static_cast<unsigned int>((1ull << GroupSize) - 1ull);
            const unsigned int lane_base =
                threadIdx.x & static_cast<unsigned int>(csl::device::GPU_WARP_SIZE - GroupSize);
            return group_bits << lane_base;
        }

        enum class InnerKernel { SUBWARP, WARP, BLOCK };

        // Picks the kernel of a contiguous reduction of `output_count` rows, `reduction_count` elements each.
        // The sum and min/max launchers share these cutoffs.
        static inline InnerKernel select_inner_kernel(std::int64_t output_count, std::int64_t reduction_count) {
            if (reduction_count <= 64)
                return InnerKernel::SUBWARP;
            // With few rows, a long one needs the 256 threads of a block. With many rows, a block per row is slower
            // on GPUs that cannot run all of these blocks at once.
            return output_count >= 1024 || reduction_count <= 256 ? InnerKernel::WARP : InnerKernel::BLOCK;
        }

        static inline int contiguous_inner_grid(std::int64_t output_count, int block_size,
                                                int group_size, int max_blocks) {
            const int groups_per_block = block_size / group_size;
            const std::int64_t blocks = (output_count + groups_per_block - 1) / groups_per_block;
            return static_cast<int>(std::min<std::int64_t>(max_blocks, blocks));
        }

        template <typename T>
        __device__ __forceinline__ T shfl_down_value(T v, unsigned delta,
                                                     int width = csl::device::GPU_WARP_SIZE,
                                                     unsigned int mask = 0xffffffffu) {
            return csl::device::WARP_SHFL_DOWN(v, delta, width, mask);
        }
        template <>
        __device__ __forceinline__ int8_t shfl_down_value<int8_t>(int8_t v, unsigned delta, int width, unsigned int mask) {
            return static_cast<int8_t>(csl::device::WARP_SHFL_DOWN(static_cast<int>(v), delta, width, mask));
        }
        template <>
        __device__ __forceinline__ uint8_t shfl_down_value<uint8_t>(uint8_t v, unsigned delta, int width, unsigned int mask) {
            return static_cast<uint8_t>(csl::device::WARP_SHFL_DOWN(static_cast<int>(v), delta, width, mask));
        }
        template <>
        __device__ __forceinline__ int64_t shfl_down_value<int64_t>(int64_t v, unsigned delta, int width, unsigned int mask) {
            return static_cast<int64_t>(csl::device::WARP_SHFL_DOWN(static_cast<long long>(v), delta, width, mask));
        }
        template <>
        __device__ __forceinline__ __half shfl_down_value<__half>(__half v, unsigned delta, int width, unsigned int mask) {
            return __ushort_as_half(static_cast<unsigned short>(
                csl::device::WARP_SHFL_DOWN(static_cast<unsigned int>(__half_as_ushort(v)), delta, width, mask)));
        }

        template <typename T>
        struct SumState {
            T sum{};

            __device__ __forceinline__ void Add(T value) { sum += value; }
            __device__ __forceinline__ T Result() const { return sum; }
        };

        template <typename T>
        struct MergeSumState {
            __device__ __forceinline__ SumState<T> operator()(SumState<T> lhs, const SumState<T>& rhs) const {
                lhs.Add(rhs.sum);
                return lhs;
            }
        };

        __device__ __forceinline__ std::int64_t reduce_output_base(const ReduceSumNdMetadata& metadata, std::int64_t output_index) {
            std::int64_t remaining = output_index;
            std::int64_t base = 0;
            for (int segment = metadata.output_segment_count - 1; segment >= 0; --segment) {
                const std::int64_t coordinate = segment == 0 ? remaining : remaining % metadata.output_segment_sizes[segment];
                if (segment != 0) remaining /= metadata.output_segment_sizes[segment];
                base += coordinate * metadata.output_segment_strides[segment];
            }
            return base;
        }

        __device__ __forceinline__ std::int64_t reduce_input_offset(const ReduceSumNdMetadata& metadata, std::int64_t input_base, std::int64_t reduction_index) {
            std::int64_t remaining = reduction_index;
            std::int64_t input_index = input_base;
            for (int segment = metadata.reduction_segment_count - 1; segment >= 0; --segment) {
                const std::int64_t coordinate = segment == 0 ? remaining : remaining % metadata.reduction_segment_sizes[segment];
                if (segment != 0) remaining /= metadata.reduction_segment_sizes[segment];
                input_index += coordinate * metadata.reduction_segment_strides[segment];
            }
            return input_index;
        }

        // raw bytes: a __shared__ variable cannot have a type with default member initializers
        template <typename T, int BlockSize>
        struct BlockReduceStorage {
            alignas(T) unsigned char bytes[BlockSize * sizeof(T)];
        };

        // shared-memory tree reduction over a block of BlockSize threads; every thread gets the result
        template <int BlockSize, typename T, typename Op>
        __device__ __forceinline__ T block_reduce(BlockReduceStorage<T, BlockSize>& storage, T value, Op op) {
            static_assert((BlockSize & (BlockSize - 1)) == 0, "BlockSize must be a power of two");
            T* shared = reinterpret_cast<T*>(storage.bytes);
            shared[threadIdx.x] = value;
            __syncthreads();
            for (int stride = BlockSize / 2; stride > 0; stride /= 2) {
                if (threadIdx.x < stride)
                    shared[threadIdx.x] = op(shared[threadIdx.x], shared[threadIdx.x + stride]);
                __syncthreads();
            }
            const T result = shared[0];
            __syncthreads();  // the storage can be reused right after
            return result;
        }

        // integers round half to even and saturate once, as cv::reduce's convertTo() does
        template <typename T, typename TAccum>
        __device__ __forceinline__ T CastReduceSumResult(TAccum value, std::true_type) {
            const double value_as_double = static_cast<double>(value);
            const double max_value = static_cast<double>(device::numeric_limits<T>::max());
            const double min_value = static_cast<double>(device::numeric_limits<T>::lowest());
            if (value_as_double >= max_value) return device::numeric_limits<T>::max();
            if (value_as_double <= min_value) return device::numeric_limits<T>::lowest();
            return static_cast<T>(rint(value_as_double));
        }

        template <typename T, typename TAccum>
        __device__ __forceinline__ T CastReduceSumResult(TAccum value, std::false_type) {
            return static_cast<T>(value);
        }

        template <typename T, typename TAccum>
        __device__ __forceinline__ T CastReduceSumResult(TAccum value) {
            return CastReduceSumResult<T>(value, std::is_integral<T>{});
        }

        template <typename T, typename TAccum>
        __device__ __forceinline__ T FinalizeReduceSum(TAccum sum, TAccum inv_norm, std::int64_t count, bool mean, std::true_type) {
            CV_UNUSED(inv_norm);
            return CastReduceSumResult<T>(mean ? sum / static_cast<TAccum>(count) : sum);
        }

        template <typename T, typename TAccum>
        __device__ __forceinline__ T FinalizeReduceSum(TAccum sum, TAccum inv_norm, std::int64_t, bool, std::false_type) {
            return static_cast<T>(sum * inv_norm);
        }

        template <typename T, int BlockSize>
        __global__ void reduce_sum_nd_kernel(const T* input, T* output, ReduceSumNdMetadata metadata,
                                             bool mean, double inv_norm_f64) {
            using TAccum = typename std::conditional<std::is_integral<T>::value, double, typename accumulation_type<T>::type>::type;
            const TAccum inv_norm = static_cast<TAccum>(inv_norm_f64);
            __shared__ BlockReduceStorage<SumState<TAccum>, BlockSize> reduce_storage;
            __shared__ std::int64_t input_base;

            for (std::int64_t output_index = blockIdx.x;
                 output_index < metadata.output_count;
                 output_index += gridDim.x) {
                if (threadIdx.x == 0)
                    input_base = reduce_output_base(metadata, output_index);
                __syncthreads();

                SumState<TAccum> thread_sum{};
                for (std::int64_t reduction_index = threadIdx.x; reduction_index < metadata.reduction_count;
                     reduction_index += BlockSize)
                    thread_sum.Add(static_cast<TAccum>(input[reduce_input_offset(metadata, input_base, reduction_index)]));

                const SumState<TAccum> block_sum = block_reduce<BlockSize>(reduce_storage, thread_sum, MergeSumState<TAccum>{});
                if (threadIdx.x == 0)
                    output[output_index] = FinalizeReduceSum<T>(block_sum.Result(), inv_norm, metadata.reduction_count, mean, std::is_integral<T>{});
                __syncthreads();
            }
        }

        template <typename T, typename TAccum, int VecWidth, typename IndexT>
        struct SumRowLoader {
            static __device__ __forceinline__ TAccum load(const T* row, IndexT count, int tid, int stride) {
                TAccum acc{};
                for (IndexT r = tid; r < count; r += stride)
                    acc += static_cast<TAccum>(row[r]);
                return acc;
            }
        };

        template <typename IndexT>
        struct SumRowLoader<float, float, 4, IndexT> {
            static __device__ __forceinline__ float load(const float* row, IndexT count, int tid, int stride) {
                const IndexT vec_count = count >> 2;
                const float4* row4 = reinterpret_cast<const float4*>(row);
                float acc = 0.0f;
                for (IndexT i = tid; i < vec_count; i += stride) {
                    const float4 v = row4[i];
                    acc += (v.x + v.y) + (v.z + v.w);
                }
                return acc;
            }
        };

#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 530)
        __device__ __forceinline__ __half2 unpack_half2(unsigned int raw) {
            return __halves2half2(
                __ushort_as_half(static_cast<unsigned short>(raw & 0xffffu)),
                __ushort_as_half(static_cast<unsigned short>(raw >> 16)));
        }

        template <typename IndexT>
        struct SumRowLoader<__half, float, 8, IndexT> {
            static __device__ __forceinline__ float load(const __half* row, IndexT count, int tid, int stride) {
                const IndexT vec_count = count >> 3;
                const uint4* row8 = reinterpret_cast<const uint4*>(row);
                float acc = 0.0f;
                for (IndexT i = tid; i < vec_count; i += stride) {
                    const uint4 raw = row8[i];
                    const float2 f0 = __half22float2(unpack_half2(raw.x));
                    const float2 f1 = __half22float2(unpack_half2(raw.y));
                    const float2 f2 = __half22float2(unpack_half2(raw.z));
                    const float2 f3 = __half22float2(unpack_half2(raw.w));
                    acc += ((f0.x + f0.y) + (f1.x + f1.y)) + ((f2.x + f2.y) + (f3.x + f3.y));
                }
                return acc;
            }
        };

        template <typename IndexT>
        struct SumRowLoader<__half, float, 4, IndexT> {
            static __device__ __forceinline__ float load(const __half* row, IndexT count, int tid, int stride) {
                const IndexT vec_count = count >> 2;
                const uint2* row4 = reinterpret_cast<const uint2*>(row);
                float acc = 0.0f;
                for (IndexT i = tid; i < vec_count; i += stride) {
                    const uint2 raw = row4[i];
                    const float2 f0 = __half22float2(unpack_half2(raw.x));
                    const float2 f1 = __half22float2(unpack_half2(raw.y));
                    acc += (f0.x + f0.y) + (f1.x + f1.y);
                }
                return acc;
            }
        };
#endif

        // Contiguous inner reduction of short rows: one sub-warp or warp (GroupSize lanes) per output plane,
        // zero barriers and zero shared memory.
        template <typename T, int GroupSize, int BlockSize, int VecWidth>
        __global__ void reduce_sum_inner_group_kernel(const T* input, T* output,
                                                      std::int64_t output_count, int reduction_count,
                                                      bool mean, double inv_norm_f64) {
            using TAccum = typename std::conditional<std::is_integral<T>::value, double, typename accumulation_type<T>::type>::type;
            const TAccum inv_norm = static_cast<TAccum>(inv_norm_f64);
            constexpr int kGroupsPerBlock = BlockSize / GroupSize;
            const int lane = threadIdx.x & (GroupSize - 1);
            const int group_in_block = threadIdx.x / GroupSize;
            const std::int64_t total_groups = static_cast<std::int64_t>(gridDim.x) * kGroupsPerBlock;
            const std::int64_t row_stride = static_cast<std::int64_t>(reduction_count);

            const unsigned int mask = subwarp_mask<GroupSize>();
            for (std::int64_t o = static_cast<std::int64_t>(blockIdx.x) * kGroupsPerBlock + group_in_block;
                 o < output_count; o += total_groups) {
                const T* row = input + o * row_stride;
                TAccum acc = SumRowLoader<T, TAccum, VecWidth, int>::load(row, reduction_count, lane, GroupSize);
                for (int delta = GroupSize >> 1; delta > 0; delta >>= 1)
                    acc += csl::device::WARP_SHFL_DOWN(acc, delta, GroupSize, mask);
                if (lane == 0)
                    output[o] = FinalizeReduceSum<T>(acc, inv_norm, row_stride, mean, std::is_integral<T>{});
            }
        }

        // Contiguous inner reduction of long rows: one block per output plane, vectorized loads,
        // 1 barrier via warp shuffle.
        template <typename T, int BlockSize, int VecWidth>
        __global__ void reduce_sum_inner_block_kernel(const T* input, T* output,
                                                      std::int64_t output_count, std::int64_t reduction_count,
                                                      bool mean, double inv_norm_f64) {
            using TAccum = typename std::conditional<std::is_integral<T>::value, double, typename accumulation_type<T>::type>::type;
            const TAccum inv_norm = static_cast<TAccum>(inv_norm_f64);
            constexpr int kNumWarps = BlockSize / csl::device::GPU_WARP_SIZE;
            __shared__ TAccum warp_sums[kNumWarps];

            const int lane = threadIdx.x & (csl::device::GPU_WARP_SIZE - 1);
            const int warp_id = threadIdx.x >> 5;

            for (std::int64_t o = blockIdx.x; o < output_count; o += gridDim.x) {
                const T* row = input + o * reduction_count;
                TAccum acc = SumRowLoader<T, TAccum, VecWidth, std::int64_t>::load(row, reduction_count, threadIdx.x, BlockSize);
                for (int delta = csl::device::GPU_WARP_SIZE >> 1; delta > 0; delta >>= 1)
                    acc += csl::device::WARP_SHFL_DOWN(acc, delta);
                if (lane == 0)
                    warp_sums[warp_id] = acc;
                __syncthreads();

                if (warp_id == 0) {
                    TAccum val = (lane < kNumWarps) ? warp_sums[lane] : TAccum{};
                    for (int delta = kNumWarps >> 1; delta > 0; delta >>= 1)
                        val += csl::device::WARP_SHFL_DOWN(val, delta);
                    if (lane == 0)
                        output[o] = FinalizeReduceSum<T>(val, inv_norm, reduction_count, mean, std::is_integral<T>{});
                }
                if (o + gridDim.x < output_count)
                    __syncthreads();
            }
        }

        template <class T, int VecWidth>
        static void launch_reduce_sum_inner(const Stream& stream, Span<T> output, View<T> input,
                                            std::int64_t output_count, std::int64_t reduction_count,
                                            bool mean, double inv_norm) {
            constexpr int block_size = 256;
            constexpr int max_blocks = 65535;
            const InnerKernel kernel = select_inner_kernel(output_count, reduction_count);
            if (kernel == InnerKernel::SUBWARP) {
                constexpr int group_size = 8;
                const int grid_size = contiguous_inner_grid(output_count, block_size, group_size, max_blocks);
                reduce_sum_inner_group_kernel<T, group_size, block_size, VecWidth><<<grid_size, block_size, 0, stream.get()>>>(
                    input.data().get(), output.data().get(), output_count, static_cast<int>(reduction_count), mean, inv_norm);
            } else if (kernel == InnerKernel::WARP) {
                constexpr int group_size = csl::device::GPU_WARP_SIZE;
                const int grid_size = contiguous_inner_grid(output_count, block_size, group_size, max_blocks);
                reduce_sum_inner_group_kernel<T, group_size, block_size, VecWidth><<<grid_size, block_size, 0, stream.get()>>>(
                    input.data().get(), output.data().get(), output_count, static_cast<int>(reduction_count), mean, inv_norm);
            } else {
                const int grid_size = static_cast<int>(std::min<std::int64_t>(max_blocks, output_count));
                reduce_sum_inner_block_kernel<T, block_size, VecWidth><<<grid_size, block_size, 0, stream.get()>>>(
                    input.data().get(), output.data().get(), output_count, reduction_count, mean, inv_norm);
            }
        }

        // Returns false if the type has no kernel for contiguous rows
        template <class T>
        struct ContiguousSumDispatcher {
            static bool run(const Stream& stream, Span<T> output, View<T> input,
                            std::int64_t output_count, std::int64_t reduction_count, bool mean, double inv_norm) {
                launch_reduce_sum_inner<T, 1>(stream, output, input, output_count, reduction_count, mean, inv_norm);
                return true;
            }
        };

        // INT64 is added up as double, so with values above 2^53 the result depends on the order of the additions.
        // Keep the order of reduce_sum_nd_kernel.
        template <>
        struct ContiguousSumDispatcher<std::int64_t> {
            static bool run(const Stream&, Span<std::int64_t>, View<std::int64_t>,
                            std::int64_t, std::int64_t, bool, double) {
                return false;
            }
        };

        template <>
        struct ContiguousSumDispatcher<float> {
            static bool run(const Stream& stream, Span<float> output, View<float> input,
                            std::int64_t output_count, std::int64_t reduction_count, bool mean, double inv_norm) {
                const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(input.data().get());
                if ((addr & 15u) == 0u && (reduction_count & 3) == 0)
                    launch_reduce_sum_inner<float, 4>(stream, output, input, output_count, reduction_count, mean, inv_norm);
                else
                    launch_reduce_sum_inner<float, 1>(stream, output, input, output_count, reduction_count, mean, inv_norm);
                return true;
            }
        };

#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 530)
        template <>
        struct ContiguousSumDispatcher<__half> {
            static bool run(const Stream& stream, Span<__half> output, View<__half> input,
                            std::int64_t output_count, std::int64_t reduction_count, bool mean, double inv_norm) {
                const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(input.data().get());
                if ((addr & 15u) == 0u && (reduction_count & 7) == 0)
                    launch_reduce_sum_inner<__half, 8>(stream, output, input, output_count, reduction_count, mean, inv_norm);
                else if ((addr & 7u) == 0u && (reduction_count & 3) == 0)
                    launch_reduce_sum_inner<__half, 4>(stream, output, input, output_count, reduction_count, mean, inv_norm);
                else
                    launch_reduce_sum_inner<__half, 1>(stream, output, input, output_count, reduction_count, mean, inv_norm);
                return true;
            }
        };
#endif

        template <class T>
        static void reduce_nd(const Stream& stream, Span<T> output, View<T> input,
                              const std::vector<std::int64_t>& dims, const std::vector<std::int64_t>& axes, bool mean) {
            CV_Assert(dims.size() <= kMaxReduceRank);

            ReduceSumNdMetadata metadata;
            build_reduce_metadata(dims, axes, metadata);
            const std::int64_t output_count = metadata.output_count;
            const std::int64_t reduction_count = metadata.reduction_count;

            if (output_count == 0 || reduction_count == 0)
                return;

            // Precompute reciprocal once on host to avoid per-plane FP64 division on GPU.
            const double inv_norm = mean ? (1.0 / static_cast<double>(reduction_count)) : 1.0;

            if (is_contiguous_inner(metadata) &&
                ContiguousSumDispatcher<T>::run(stream, output, input, output_count, reduction_count, mean, inv_norm))
                return;

            constexpr int block_size = 256;
            constexpr int max_blocks = 65535;
            const int grid_size = static_cast<int>(std::min<std::int64_t>(max_blocks, output_count));
            reduce_sum_nd_kernel<T, block_size><<<grid_size, block_size, 0, stream.get()>>>(
                input.data().get(), output.data().get(), metadata, mean, inv_norm);
        }
    }

    template <class T>
    void reduce_sum(const Stream& stream, Span<T> output, View<T> input,
                    const std::vector<std::int64_t>& dims, const std::vector<std::int64_t>& axes) {
        detail::reduce_nd<T>(stream, output, input, dims, axes, false);
    }

    template <class T>
    void reduce_mean(const Stream& stream, Span<T> output, View<T> input,
                     const std::vector<std::int64_t>& dims, const std::vector<std::int64_t>& axes) {
        detail::reduce_nd<T>(stream, output, input, dims, axes, true);
    }

    namespace detail {
        // The larger or the smaller of two values. float and __half have their own versions below, which propagate NaN.
        template <typename T, bool IsMax>
        __device__ __forceinline__ T minmax_combine(T acc, T v) {
            static_assert(std::is_integral<T>::value, "a floating-point type needs a version that propagates NaN");
            return (IsMax ? (v > acc) : (v < acc)) ? v : acc;
        }

        template <bool IsMax>
        __device__ __forceinline__ float minmax_combine_f32(float acc, float v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && (CUDART_VERSION >= 11000)
            float result;
            if (IsMax)
                asm("max.NaN.f32 %0, %1, %2;" : "=f"(result) : "f"(acc), "f"(v));
            else
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(result) : "f"(acc), "f"(v));
            return result;
#else
            return ((IsMax ? (v > acc) : (v < acc)) || isnan(v)) ? v : acc;
#endif
        }

        template <>
        __device__ __forceinline__ float minmax_combine<float, true>(float acc, float v) {
            return minmax_combine_f32<true>(acc, v);
        }

        template <>
        __device__ __forceinline__ float minmax_combine<float, false>(float acc, float v) {
            return minmax_combine_f32<false>(acc, v);
        }

#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 530)
        template <bool IsMax>
        __device__ __forceinline__ __half minmax_combine_f16(__half acc, __half v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && (CUDART_VERSION >= 11000)
            return IsMax ? __hmax_nan(acc, v) : __hmin_nan(acc, v);
#else
            const float fa = __half2float(acc);
            const float fv = __half2float(v);
            return ((IsMax ? (fv > fa) : (fv < fa)) || isnan(fv)) ? v : acc;
#endif
        }

        template <>
        __device__ __forceinline__ __half minmax_combine<__half, true>(__half acc, __half v) {
            return minmax_combine_f16<true>(acc, v);
        }

        template <>
        __device__ __forceinline__ __half minmax_combine<__half, false>(__half acc, __half v) {
            return minmax_combine_f16<false>(acc, v);
        }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && (CUDART_VERSION >= 11000)
        template <bool IsMax>
        __device__ __forceinline__ __half2 minmax_combine_f16x2(__half2 acc, __half2 v) {
            return IsMax ? __hmax2_nan(acc, v) : __hmin2_nan(acc, v);
        }
#endif
#endif

        // max/min accumulate no rounding error, so they keep T and track a running best value per thread.
        template <typename T, bool IsMax>
        struct MinMaxState {
            T value{};
            bool has_value{false};

            __device__ __forceinline__ void Add(T v) {
                if (!has_value) {
                    value = v;
                    has_value = true;
                } else {
                    value = minmax_combine<T, IsMax>(value, v);
                }
            }
            __device__ __forceinline__ T Result() const { return value; }
        };

        template <typename T, bool IsMax>
        __device__ __forceinline__ T warp_reduce_minmax(
            T val, int width, int lane, int valid_count,
            unsigned int mask = 0xffffffffu) {
            for (int delta = width >> 1; delta > 0; delta >>= 1) {
                const T other_val = shfl_down_value(val, delta, width, mask);
                if (lane + delta < valid_count)
                    val = minmax_combine<T, IsMax>(val, other_val);
            }
            return val;
        }

        template <typename T, bool IsMax, int VecWidth, typename IndexT>
        struct MinMaxRowLoader {
            static __device__ __forceinline__ T load(
                const T* row, IndexT count, int tid, int stride, int& valid_threads) {
                valid_threads = (count < static_cast<IndexT>(stride)) ? static_cast<int>(count) : stride;
                if (tid >= valid_threads)
                    return T{};
                T acc = row[tid];
                for (IndexT r = tid + stride; r < count; r += stride)
                    acc = minmax_combine<T, IsMax>(acc, row[r]);
                return acc;
            }
        };

        template <bool IsMax, typename IndexT>
        struct MinMaxRowLoader<float, IsMax, 4, IndexT> {
            static __device__ __forceinline__ float load(
                const float* row, IndexT count, int tid, int stride, int& valid_threads) {
                const IndexT vec_count = count >> 2;
                valid_threads = (vec_count < static_cast<IndexT>(stride)) ? static_cast<int>(vec_count) : stride;
                if (tid >= valid_threads)
                    return 0.0f;
                const float4* row4 = reinterpret_cast<const float4*>(row);
                const float4 first = row4[tid];
                float acc = minmax_combine_f32<IsMax>(
                    minmax_combine_f32<IsMax>(first.x, first.y),
                    minmax_combine_f32<IsMax>(first.z, first.w));
                for (IndexT i = tid + stride; i < vec_count; i += stride) {
                    const float4 v = row4[i];
                    const float v_best = minmax_combine_f32<IsMax>(
                        minmax_combine_f32<IsMax>(v.x, v.y),
                        minmax_combine_f32<IsMax>(v.z, v.w));
                    acc = minmax_combine_f32<IsMax>(acc, v_best);
                }
                return acc;
            }
        };

#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 530)
        template <bool IsMax, typename IndexT>
        struct MinMaxRowLoader<__half, IsMax, 8, IndexT> {
            static __device__ __forceinline__ __half load(
                const __half* row, IndexT count, int tid, int stride, int& valid_threads) {
                const IndexT vec_count = count >> 3;
                valid_threads = (vec_count < static_cast<IndexT>(stride)) ? static_cast<int>(vec_count) : stride;
                if (tid >= valid_threads)
                    return __half{};
                const uint4* row8 = reinterpret_cast<const uint4*>(row);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && (CUDART_VERSION >= 11000)
                const uint4 first = row8[tid];
                __half2 acc2 = minmax_combine_f16x2<IsMax>(
                    minmax_combine_f16x2<IsMax>(unpack_half2(first.x), unpack_half2(first.y)),
                    minmax_combine_f16x2<IsMax>(unpack_half2(first.z), unpack_half2(first.w)));
                for (IndexT i = tid + stride; i < vec_count; i += stride) {
                    const uint4 raw = row8[i];
                    const __half2 v2 = minmax_combine_f16x2<IsMax>(
                        minmax_combine_f16x2<IsMax>(unpack_half2(raw.x), unpack_half2(raw.y)),
                        minmax_combine_f16x2<IsMax>(unpack_half2(raw.z), unpack_half2(raw.w)));
                    acc2 = minmax_combine_f16x2<IsMax>(acc2, v2);
                }
                return minmax_combine_f16<IsMax>(__low2half(acc2), __high2half(acc2));
#else
                const uint4 first = row8[tid];
                const float2 a0 = __half22float2(unpack_half2(first.x));
                const float2 a1 = __half22float2(unpack_half2(first.y));
                const float2 a2 = __half22float2(unpack_half2(first.z));
                const float2 a3 = __half22float2(unpack_half2(first.w));
                float acc = minmax_combine_f32<IsMax>(
                    minmax_combine_f32<IsMax>(minmax_combine_f32<IsMax>(a0.x, a0.y), minmax_combine_f32<IsMax>(a1.x, a1.y)),
                    minmax_combine_f32<IsMax>(minmax_combine_f32<IsMax>(a2.x, a2.y), minmax_combine_f32<IsMax>(a3.x, a3.y)));
                for (IndexT i = tid + stride; i < vec_count; i += stride) {
                    const uint4 raw = row8[i];
                    const float2 f0 = __half22float2(unpack_half2(raw.x));
                    const float2 f1 = __half22float2(unpack_half2(raw.y));
                    const float2 f2 = __half22float2(unpack_half2(raw.z));
                    const float2 f3 = __half22float2(unpack_half2(raw.w));
                    const float v_best = minmax_combine_f32<IsMax>(
                        minmax_combine_f32<IsMax>(minmax_combine_f32<IsMax>(f0.x, f0.y), minmax_combine_f32<IsMax>(f1.x, f1.y)),
                        minmax_combine_f32<IsMax>(minmax_combine_f32<IsMax>(f2.x, f2.y), minmax_combine_f32<IsMax>(f3.x, f3.y)));
                    acc = minmax_combine_f32<IsMax>(acc, v_best);
                }
                return __float2half(acc);
#endif
            }
        };

        template <bool IsMax, typename IndexT>
        struct MinMaxRowLoader<__half, IsMax, 4, IndexT> {
            static __device__ __forceinline__ __half load(
                const __half* row, IndexT count, int tid, int stride, int& valid_threads) {
                const IndexT vec_count = count >> 2;
                valid_threads = (vec_count < static_cast<IndexT>(stride)) ? static_cast<int>(vec_count) : stride;
                if (tid >= valid_threads)
                    return __half{};
                const uint2* row4 = reinterpret_cast<const uint2*>(row);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && (CUDART_VERSION >= 11000)
                const uint2 first = row4[tid];
                __half2 acc2 = minmax_combine_f16x2<IsMax>(unpack_half2(first.x), unpack_half2(first.y));
                for (IndexT i = tid + stride; i < vec_count; i += stride) {
                    const uint2 raw = row4[i];
                    acc2 = minmax_combine_f16x2<IsMax>(
                        acc2, minmax_combine_f16x2<IsMax>(unpack_half2(raw.x), unpack_half2(raw.y)));
                }
                return minmax_combine_f16<IsMax>(__low2half(acc2), __high2half(acc2));
#else
                const uint2 first = row4[tid];
                const float2 a0 = __half22float2(unpack_half2(first.x));
                const float2 a1 = __half22float2(unpack_half2(first.y));
                float acc = minmax_combine_f32<IsMax>(
                    minmax_combine_f32<IsMax>(a0.x, a0.y),
                    minmax_combine_f32<IsMax>(a1.x, a1.y));
                for (IndexT i = tid + stride; i < vec_count; i += stride) {
                    const uint2 raw = row4[i];
                    const float2 f0 = __half22float2(unpack_half2(raw.x));
                    const float2 f1 = __half22float2(unpack_half2(raw.y));
                    const float v_best = minmax_combine_f32<IsMax>(
                        minmax_combine_f32<IsMax>(f0.x, f0.y),
                        minmax_combine_f32<IsMax>(f1.x, f1.y));
                    acc = minmax_combine_f32<IsMax>(acc, v_best);
                }
                return __float2half(acc);
#endif
            }
        };

        template <bool IsMax, typename IndexT>
        struct MinMaxRowLoader<__half, IsMax, 1, IndexT> {
            static __device__ __forceinline__ __half load(
                const __half* row, IndexT count, int tid, int stride, int& valid_threads) {
                valid_threads = (count < static_cast<IndexT>(stride)) ? static_cast<int>(count) : stride;
                if (tid >= valid_threads)
                    return __half{};
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && (CUDART_VERSION >= 11000)
                __half acc = row[tid];
                for (IndexT r = tid + stride; r < count; r += stride)
                    acc = minmax_combine_f16<IsMax>(acc, row[r]);
                return acc;
#else
                float acc = __half2float(row[tid]);
                for (IndexT r = tid + stride; r < count; r += stride)
                    acc = minmax_combine_f32<IsMax>(acc, __half2float(row[r]));
                return __float2half(acc);
#endif
            }
        };
#endif

        template <typename T, bool IsMax, int GroupSize, int BlockSize, int VecWidth>
        __global__ void reduce_minmax_inner_group_kernel(const T* input, T* output,
                                                         std::int64_t output_count, int reduction_count) {
            constexpr int kGroupsPerBlock = BlockSize / GroupSize;
            const int lane = threadIdx.x & (GroupSize - 1);
            const int group_in_block = threadIdx.x / GroupSize;
            const std::int64_t total_groups = static_cast<std::int64_t>(gridDim.x) * kGroupsPerBlock;
            const std::int64_t row_stride = static_cast<std::int64_t>(reduction_count);

            const unsigned int mask = subwarp_mask<GroupSize>();
            for (std::int64_t o = static_cast<std::int64_t>(blockIdx.x) * kGroupsPerBlock + group_in_block;
                 o < output_count; o += total_groups) {
                const T* row = input + o * row_stride;
                int valid_lanes = GroupSize;
                T val = MinMaxRowLoader<T, IsMax, VecWidth, int>::load(row, reduction_count, lane, GroupSize, valid_lanes);
                val = warp_reduce_minmax<T, IsMax>(val, GroupSize, lane, valid_lanes, mask);
                if (lane == 0)
                    output[o] = val;
            }
        }

        template <typename T, bool IsMax, int BlockSize, int VecWidth>
        __global__ void reduce_minmax_inner_block_kernel(const T* input, T* output,
                                                         std::int64_t output_count, std::int64_t reduction_count) {
            constexpr int kNumWarps = BlockSize / csl::device::GPU_WARP_SIZE;
            __shared__ BlockReduceStorage<T, kNumWarps> warp_storage;
            T* warp_vals = reinterpret_cast<T*>(warp_storage.bytes);

            const int lane = threadIdx.x & (csl::device::GPU_WARP_SIZE - 1);
            const int warp_id = threadIdx.x >> 5;
            const int warp_base = warp_id * csl::device::GPU_WARP_SIZE;

            for (std::int64_t o = blockIdx.x; o < output_count; o += gridDim.x) {
                const T* row = input + o * reduction_count;
                int valid_threads = BlockSize;
                T val = MinMaxRowLoader<T, IsMax, VecWidth, std::int64_t>::load(row, reduction_count, threadIdx.x, BlockSize, valid_threads);
                const int rem = valid_threads - warp_base;
                const int warp_valid = (rem <= 0) ? 0 : ((rem < csl::device::GPU_WARP_SIZE) ? rem : csl::device::GPU_WARP_SIZE);
                val = warp_reduce_minmax<T, IsMax>(val, csl::device::GPU_WARP_SIZE, lane, warp_valid);
                if (lane == 0 && warp_valid > 0)
                    warp_vals[warp_id] = val;
                __syncthreads();

                if (warp_id == 0) {
                    const int valid_warps = (valid_threads + csl::device::GPU_WARP_SIZE - 1) / csl::device::GPU_WARP_SIZE;
                    T wval = (lane < valid_warps) ? warp_vals[lane] : T{};
                    wval = warp_reduce_minmax<T, IsMax>(wval, kNumWarps, lane, valid_warps);
                    if (lane == 0)
                        output[o] = wval;
                }
                if (o + gridDim.x < output_count)
                    __syncthreads();
            }
        }

        template <typename T, bool IsMax>
        struct MergeMinMaxState {
            __device__ __forceinline__ MinMaxState<T, IsMax> operator()(MinMaxState<T, IsMax> lhs, const MinMaxState<T, IsMax>& rhs) const {
                if (rhs.has_value) lhs.Add(rhs.value);
                return lhs;
            }
        };

        template <typename T, bool IsMax, int BlockSize>
        __global__ void reduce_minmax_nd_kernel(const T* input, T* output, ReduceSumNdMetadata metadata) {
            using State = MinMaxState<T, IsMax>;
            __shared__ BlockReduceStorage<State, BlockSize> reduce_storage;
            __shared__ std::int64_t input_base;

            for (std::int64_t output_index = blockIdx.x;
                 output_index < metadata.output_count;
                 output_index += gridDim.x) {
                if (threadIdx.x == 0)
                    input_base = reduce_output_base(metadata, output_index);
                __syncthreads();

                State thread_state{};
                for (std::int64_t reduction_index = threadIdx.x; reduction_index < metadata.reduction_count;
                     reduction_index += BlockSize)
                    thread_state.Add(input[reduce_input_offset(metadata, input_base, reduction_index)]);

                const State block_state = block_reduce<BlockSize>(reduce_storage, thread_state, MergeMinMaxState<T, IsMax>{});
                if (threadIdx.x == 0) {
                    output[output_index] = block_state.Result();
                }
                __syncthreads();
            }
        }

        template <class T, bool IsMax, int VecWidth>
        static void launch_reduce_minmax_inner(const Stream& stream, Span<T> output, View<T> input,
                                               std::int64_t output_count, std::int64_t reduction_count) {
            constexpr int block_size = 256;
            constexpr int max_blocks = 65535;
            const InnerKernel kernel = select_inner_kernel(output_count, reduction_count);
            if (kernel == InnerKernel::SUBWARP) {
                constexpr int group_size = 8;
                const int grid_size = contiguous_inner_grid(output_count, block_size, group_size, max_blocks);
                reduce_minmax_inner_group_kernel<T, IsMax, group_size, block_size, VecWidth><<<grid_size, block_size, 0, stream.get()>>>(
                    input.data().get(), output.data().get(), output_count, static_cast<int>(reduction_count));
            } else if (kernel == InnerKernel::WARP) {
                constexpr int group_size = csl::device::GPU_WARP_SIZE;
                const int grid_size = contiguous_inner_grid(output_count, block_size, group_size, max_blocks);
                reduce_minmax_inner_group_kernel<T, IsMax, group_size, block_size, VecWidth><<<grid_size, block_size, 0, stream.get()>>>(
                    input.data().get(), output.data().get(), output_count, static_cast<int>(reduction_count));
            } else {
                const int grid_size = static_cast<int>(std::min<std::int64_t>(max_blocks, output_count));
                reduce_minmax_inner_block_kernel<T, IsMax, block_size, VecWidth><<<grid_size, block_size, 0, stream.get()>>>(
                    input.data().get(), output.data().get(), output_count, reduction_count);
            }
        }

        template <class T, bool IsMax>
        struct ContiguousMinMaxDispatcher {
            static void run(const Stream& stream, Span<T> output, View<T> input,
                            std::int64_t output_count, std::int64_t reduction_count) {
                launch_reduce_minmax_inner<T, IsMax, 1>(stream, output, input, output_count, reduction_count);
            }
        };

        template <bool IsMax>
        struct ContiguousMinMaxDispatcher<float, IsMax> {
            static void run(const Stream& stream, Span<float> output, View<float> input,
                            std::int64_t output_count, std::int64_t reduction_count) {
                const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(input.data().get());
                if ((addr & 15u) == 0u && (reduction_count & 3) == 0)
                    launch_reduce_minmax_inner<float, IsMax, 4>(stream, output, input, output_count, reduction_count);
                else
                    launch_reduce_minmax_inner<float, IsMax, 1>(stream, output, input, output_count, reduction_count);
            }
        };

#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 530)
        template <bool IsMax>
        struct ContiguousMinMaxDispatcher<__half, IsMax> {
            static void run(const Stream& stream, Span<__half> output, View<__half> input,
                            std::int64_t output_count, std::int64_t reduction_count) {
                const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(input.data().get());
                if ((addr & 15u) == 0u && (reduction_count & 7) == 0)
                    launch_reduce_minmax_inner<__half, IsMax, 8>(stream, output, input, output_count, reduction_count);
                else if ((addr & 7u) == 0u && (reduction_count & 3) == 0)
                    launch_reduce_minmax_inner<__half, IsMax, 4>(stream, output, input, output_count, reduction_count);
                else
                    launch_reduce_minmax_inner<__half, IsMax, 1>(stream, output, input, output_count, reduction_count);
            }
        };
#endif

        template <class T, bool IsMax>
        static void reduce_minmax_nd(const Stream& stream, Span<T> output, View<T> input,
                                     const std::vector<std::int64_t>& dims, const std::vector<std::int64_t>& axes) {
            CV_Assert(dims.size() <= kMaxReduceRank);

            ReduceSumNdMetadata metadata;
            build_reduce_metadata(dims, axes, metadata);
            const std::int64_t output_count = metadata.output_count;
            const std::int64_t reduction_count = metadata.reduction_count;

            if (output_count == 0 || reduction_count == 0)
                return;

            if (is_contiguous_inner(metadata)) {
                ContiguousMinMaxDispatcher<T, IsMax>::run(stream, output, input, output_count, reduction_count);
                return;
            }

            constexpr int block_size = 256;
            constexpr int max_blocks = 65535;
            const int grid_size = static_cast<int>(std::min<std::int64_t>(max_blocks, output_count));
            reduce_minmax_nd_kernel<T, IsMax, block_size><<<grid_size, block_size, 0, stream.get()>>>(
                input.data().get(), output.data().get(), metadata);
        }
    }

    template <class T>
    void reduce_max(const Stream& stream, Span<T> output, View<T> input,
                    const std::vector<std::int64_t>& dims, const std::vector<std::int64_t>& axes) {
        detail::reduce_minmax_nd<T, true>(stream, output, input, dims, axes);
    }

    template <class T>
    void reduce_min(const Stream& stream, Span<T> output, View<T> input,
                    const std::vector<std::int64_t>& dims, const std::vector<std::int64_t>& axes) {
        detail::reduce_minmax_nd<T, false>(stream, output, input, dims, axes);
    }

    namespace detail {
        // PROD/L1/L2/SUM_SQUARE/LOG_SUM/LOG_SUM_EXP differ only in transform, combine and finalisation,
        // so they share one kernel templated on the op.
        enum class GenericReduceOp { PROD, L1, L2, SUM_SQUARE, LOG_SUM, LOG_SUM_EXP };

        template <typename TAccum>
        struct ProdCombine {
            __device__ __forceinline__ TAccum operator()(const TAccum& lhs, const TAccum& rhs) const { return lhs * rhs; }
        };

        template <typename TAccum>
        struct SumCombine {
            __device__ __forceinline__ TAccum operator()(const TAccum& lhs, const TAccum& rhs) const { return lhs + rhs; }
        };

        template <typename TAccum>
        struct MaxCombine {
            __device__ __forceinline__ TAccum operator()(const TAccum& lhs, const TAccum& rhs) const { return lhs > rhs ? lhs : rhs; }
        };

        template <GenericReduceOp Op>
        struct GenericReduceStep;

        template <>
        struct GenericReduceStep<GenericReduceOp::PROD> {
            template <typename T, typename TAccum>
            static __device__ __forceinline__ void Accumulate(TAccum& acc, T, TAccum value, const TAccum&) { acc *= value; }
            template <typename TAccum>
            static __device__ __forceinline__ TAccum Finalize(TAccum acc, const TAccum&) { return acc; }
        };

        template <>
        struct GenericReduceStep<GenericReduceOp::L1> {
            template <typename T, typename TAccum>
            static __device__ __forceinline__ void Accumulate(TAccum& acc, T raw, TAccum value, const TAccum&) {
                AccumulateAbs(acc, raw, value, std::is_integral<TAccum>{});
            }
            template <typename TAccum>
            static __device__ __forceinline__ TAccum Finalize(TAccum acc, const TAccum&) { return acc; }

        private:
            template <typename T, typename TAccum>
            static __device__ __forceinline__ void AccumulateAbs(TAccum& acc, T raw, TAccum, std::true_type) { acc += static_cast<TAccum>(raw > 0 ? raw : -raw); }
            template <typename T, typename TAccum>
            static __device__ __forceinline__ void AccumulateAbs(TAccum& acc, T, TAccum value, std::false_type) { acc += fabs(value); }
        };

        template <>
        struct GenericReduceStep<GenericReduceOp::L2> {
            template <typename T, typename TAccum>
            static __device__ __forceinline__ void Accumulate(TAccum& acc, T, TAccum value, const TAccum&) { acc += value * value; }
            template <typename TAccum>
            static __device__ __forceinline__ TAccum Finalize(TAccum acc, const TAccum&) { return std::sqrt(acc); }
        };

        template <>
        struct GenericReduceStep<GenericReduceOp::SUM_SQUARE> {
            template <typename T, typename TAccum>
            static __device__ __forceinline__ void Accumulate(TAccum& acc, T, TAccum value, const TAccum&) { acc += value * value; }
            template <typename TAccum>
            static __device__ __forceinline__ TAccum Finalize(TAccum acc, const TAccum&) { return acc; }
        };

        template <>
        struct GenericReduceStep<GenericReduceOp::LOG_SUM> {
            template <typename T, typename TAccum>
            static __device__ __forceinline__ void Accumulate(TAccum& acc, T, TAccum value, const TAccum&) { acc += value; }
            template <typename TAccum>
            static __device__ __forceinline__ TAccum Finalize(TAccum acc, const TAccum&) { return std::log(acc); }
        };

        template <>
        struct GenericReduceStep<GenericReduceOp::LOG_SUM_EXP> {
            template <typename T, typename TAccum>
            static __device__ __forceinline__ void Accumulate(TAccum& acc, T, TAccum value, const TAccum& shared_max) { acc += std::exp(value - shared_max); }
            template <typename TAccum>
            static __device__ __forceinline__ TAccum Finalize(TAccum acc, const TAccum& shared_max) { return std::log(acc) + shared_max; }
        };

        template <typename T, GenericReduceOp Op, int BlockSize>
        __global__ void reduce_generic_nd_kernel(const T* input, T* output, ReduceSumNdMetadata metadata) {
            // integers accumulate in double, as cv::reduce does; a float product is accumulated in double
            // and rounded once, so the tree order adds no rounding error
            constexpr bool kDoubleAccum = std::is_integral<T>::value ||
                (Op == GenericReduceOp::PROD && std::is_same<T, float>::value);
            using TAccum = typename std::conditional<kDoubleAccum, double, typename accumulation_type<T>::type>::type;
            using Step = GenericReduceStep<Op>;
            __shared__ BlockReduceStorage<TAccum, BlockSize> reduce_storage;
            __shared__ std::int64_t input_base;
            __shared__ TAccum shared_max;

            for (std::int64_t output_index = blockIdx.x;
                 output_index < metadata.output_count;
                 output_index += gridDim.x) {
                if (threadIdx.x == 0)
                    input_base = reduce_output_base(metadata, output_index);
                __syncthreads();

                // exp(x) overflows well before the reduction is done, so LOG_SUM_EXP
                // walks the reduction twice: once for max(x), then for sum(exp(x - max)).
                if (Op == GenericReduceOp::LOG_SUM_EXP) {
                    TAccum thread_max = static_cast<TAccum>(-INFINITY);
                    for (std::int64_t reduction_index = threadIdx.x; reduction_index < metadata.reduction_count;
                         reduction_index += BlockSize) {
                        const TAccum value = static_cast<TAccum>(input[reduce_input_offset(metadata, input_base, reduction_index)]);
                        thread_max = value > thread_max ? value : thread_max;
                    }
                    const TAccum block_max = block_reduce<BlockSize>(reduce_storage, thread_max, MaxCombine<TAccum>{});
                    if (threadIdx.x == 0) shared_max = block_max;
                    __syncthreads();  // publishes shared_max and frees reduce_storage for the sum below
                }

                TAccum thread_acc = (Op == GenericReduceOp::PROD) ? TAccum(1) : TAccum(0);
                for (std::int64_t reduction_index = threadIdx.x; reduction_index < metadata.reduction_count;
                     reduction_index += BlockSize) {
                    const T raw = input[reduce_input_offset(metadata, input_base, reduction_index)];
                    const TAccum value = static_cast<TAccum>(raw);
                    Step::Accumulate(thread_acc, raw, value, shared_max);
                }

                TAccum block_acc;
                if (Op == GenericReduceOp::PROD)
                    block_acc = block_reduce<BlockSize>(reduce_storage, thread_acc, ProdCombine<TAccum>{});
                else
                    block_acc = block_reduce<BlockSize>(reduce_storage, thread_acc, SumCombine<TAccum>{});

                if (threadIdx.x == 0)
                    output[output_index] = CastReduceSumResult<T>(Step::Finalize(block_acc, shared_max));
                __syncthreads();
            }
        }

        template <class T, GenericReduceOp Op>
        static void reduce_generic_nd(const Stream& stream, Span<T> output, View<T> input,
                                      const std::vector<std::int64_t>& dims, const std::vector<std::int64_t>& axes) {
            CV_Assert(dims.size() <= kMaxReduceRank);

            ReduceSumNdMetadata metadata;
            build_reduce_metadata(dims, axes, metadata);

            if (metadata.output_count == 0 || metadata.reduction_count == 0)
                return;

            constexpr int block_size = 256;
            constexpr int max_blocks = 65535;
            const int grid_size = static_cast<int>(std::min<std::int64_t>(max_blocks, metadata.output_count));
            reduce_generic_nd_kernel<T, Op, block_size><<<grid_size, block_size, 0, stream.get()>>>(
                input.data().get(), output.data().get(), metadata);
        }
    }

    template <class T>
    void reduce_prod(const Stream& stream, Span<T> output, View<T> input,
                     const std::vector<std::int64_t>& dims, const std::vector<std::int64_t>& axes) {
        detail::reduce_generic_nd<T, detail::GenericReduceOp::PROD>(stream, output, input, dims, axes);
    }

    template <class T>
    void reduce_l1(const Stream& stream, Span<T> output, View<T> input,
                   const std::vector<std::int64_t>& dims, const std::vector<std::int64_t>& axes) {
        detail::reduce_generic_nd<T, detail::GenericReduceOp::L1>(stream, output, input, dims, axes);
    }

    template <class T>
    void reduce_l2(const Stream& stream, Span<T> output, View<T> input,
                   const std::vector<std::int64_t>& dims, const std::vector<std::int64_t>& axes) {
        detail::reduce_generic_nd<T, detail::GenericReduceOp::L2>(stream, output, input, dims, axes);
    }

    template <class T>
    void reduce_sum_square(const Stream& stream, Span<T> output, View<T> input,
                           const std::vector<std::int64_t>& dims, const std::vector<std::int64_t>& axes) {
        detail::reduce_generic_nd<T, detail::GenericReduceOp::SUM_SQUARE>(stream, output, input, dims, axes);
    }

    template <class T>
    void reduce_log_sum(const Stream& stream, Span<T> output, View<T> input,
                        const std::vector<std::int64_t>& dims, const std::vector<std::int64_t>& axes) {
        detail::reduce_generic_nd<T, detail::GenericReduceOp::LOG_SUM>(stream, output, input, dims, axes);
    }

    template <class T>
    void reduce_log_sum_exp(const Stream& stream, Span<T> output, View<T> input,
                            const std::vector<std::int64_t>& dims, const std::vector<std::int64_t>& axes) {
        detail::reduce_generic_nd<T, detail::GenericReduceOp::LOG_SUM_EXP>(stream, output, input, dims, axes);
    }

#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 530)
    template void reduce_sum(const Stream&, Span<__half>, View<__half>, const std::vector<std::int64_t>&, const std::vector<std::int64_t>&);
    template void reduce_mean(const Stream&, Span<__half>, View<__half>, const std::vector<std::int64_t>&, const std::vector<std::int64_t>&);
    template void reduce_max(const Stream&, Span<__half>, View<__half>, const std::vector<std::int64_t>&, const std::vector<std::int64_t>&);
    template void reduce_min(const Stream&, Span<__half>, View<__half>, const std::vector<std::int64_t>&, const std::vector<std::int64_t>&);
    template void reduce_prod(const Stream&, Span<__half>, View<__half>, const std::vector<std::int64_t>&, const std::vector<std::int64_t>&);
    template void reduce_l1(const Stream&, Span<__half>, View<__half>, const std::vector<std::int64_t>&, const std::vector<std::int64_t>&);
    template void reduce_l2(const Stream&, Span<__half>, View<__half>, const std::vector<std::int64_t>&, const std::vector<std::int64_t>&);
    template void reduce_sum_square(const Stream&, Span<__half>, View<__half>, const std::vector<std::int64_t>&, const std::vector<std::int64_t>&);
    template void reduce_log_sum(const Stream&, Span<__half>, View<__half>, const std::vector<std::int64_t>&, const std::vector<std::int64_t>&);
    template void reduce_log_sum_exp(const Stream&, Span<__half>, View<__half>, const std::vector<std::int64_t>&, const std::vector<std::int64_t>&);
#endif
    template void reduce_sum(const Stream&, Span<float>, View<float>, const std::vector<std::int64_t>&, const std::vector<std::int64_t>&);
    template void reduce_mean(const Stream&, Span<float>, View<float>, const std::vector<std::int64_t>&, const std::vector<std::int64_t>&);
    template void reduce_max(const Stream&, Span<float>, View<float>, const std::vector<std::int64_t>&, const std::vector<std::int64_t>&);
    template void reduce_min(const Stream&, Span<float>, View<float>, const std::vector<std::int64_t>&, const std::vector<std::int64_t>&);
    template void reduce_prod(const Stream&, Span<float>, View<float>, const std::vector<std::int64_t>&, const std::vector<std::int64_t>&);
    template void reduce_l1(const Stream&, Span<float>, View<float>, const std::vector<std::int64_t>&, const std::vector<std::int64_t>&);
    template void reduce_l2(const Stream&, Span<float>, View<float>, const std::vector<std::int64_t>&, const std::vector<std::int64_t>&);
    template void reduce_sum_square(const Stream&, Span<float>, View<float>, const std::vector<std::int64_t>&, const std::vector<std::int64_t>&);
    template void reduce_log_sum(const Stream&, Span<float>, View<float>, const std::vector<std::int64_t>&, const std::vector<std::int64_t>&);
    template void reduce_log_sum_exp(const Stream&, Span<float>, View<float>, const std::vector<std::int64_t>&, const std::vector<std::int64_t>&);
    template void reduce_sum(const Stream&, Span<int8_t>, View<int8_t>, const std::vector<std::int64_t>&, const std::vector<std::int64_t>&);
    template void reduce_mean(const Stream&, Span<int8_t>, View<int8_t>, const std::vector<std::int64_t>&, const std::vector<std::int64_t>&);
    template void reduce_max(const Stream&, Span<int8_t>, View<int8_t>, const std::vector<std::int64_t>&, const std::vector<std::int64_t>&);
    template void reduce_min(const Stream&, Span<int8_t>, View<int8_t>, const std::vector<std::int64_t>&, const std::vector<std::int64_t>&);
    template void reduce_prod(const Stream&, Span<int8_t>, View<int8_t>, const std::vector<std::int64_t>&, const std::vector<std::int64_t>&);
    template void reduce_l1(const Stream&, Span<int8_t>, View<int8_t>, const std::vector<std::int64_t>&, const std::vector<std::int64_t>&);
    template void reduce_l2(const Stream&, Span<int8_t>, View<int8_t>, const std::vector<std::int64_t>&, const std::vector<std::int64_t>&);
    template void reduce_sum_square(const Stream&, Span<int8_t>, View<int8_t>, const std::vector<std::int64_t>&, const std::vector<std::int64_t>&);
    template void reduce_log_sum(const Stream&, Span<int8_t>, View<int8_t>, const std::vector<std::int64_t>&, const std::vector<std::int64_t>&);
    template void reduce_log_sum_exp(const Stream&, Span<int8_t>, View<int8_t>, const std::vector<std::int64_t>&, const std::vector<std::int64_t>&);
    template void reduce_sum(const Stream&, Span<uint8_t>, View<uint8_t>, const std::vector<std::int64_t>&, const std::vector<std::int64_t>&);
    template void reduce_mean(const Stream&, Span<uint8_t>, View<uint8_t>, const std::vector<std::int64_t>&, const std::vector<std::int64_t>&);
    template void reduce_max(const Stream&, Span<uint8_t>, View<uint8_t>, const std::vector<std::int64_t>&, const std::vector<std::int64_t>&);
    template void reduce_min(const Stream&, Span<uint8_t>, View<uint8_t>, const std::vector<std::int64_t>&, const std::vector<std::int64_t>&);
    template void reduce_prod(const Stream&, Span<uint8_t>, View<uint8_t>, const std::vector<std::int64_t>&, const std::vector<std::int64_t>&);
    template void reduce_l1(const Stream&, Span<uint8_t>, View<uint8_t>, const std::vector<std::int64_t>&, const std::vector<std::int64_t>&);
    template void reduce_l2(const Stream&, Span<uint8_t>, View<uint8_t>, const std::vector<std::int64_t>&, const std::vector<std::int64_t>&);
    template void reduce_sum_square(const Stream&, Span<uint8_t>, View<uint8_t>, const std::vector<std::int64_t>&, const std::vector<std::int64_t>&);
    template void reduce_log_sum(const Stream&, Span<uint8_t>, View<uint8_t>, const std::vector<std::int64_t>&, const std::vector<std::int64_t>&);
    template void reduce_log_sum_exp(const Stream&, Span<uint8_t>, View<uint8_t>, const std::vector<std::int64_t>&, const std::vector<std::int64_t>&);
    template void reduce_sum(const Stream&, Span<int32_t>, View<int32_t>, const std::vector<std::int64_t>&, const std::vector<std::int64_t>&);
    template void reduce_mean(const Stream&, Span<int32_t>, View<int32_t>, const std::vector<std::int64_t>&, const std::vector<std::int64_t>&);
    template void reduce_max(const Stream&, Span<int32_t>, View<int32_t>, const std::vector<std::int64_t>&, const std::vector<std::int64_t>&);
    template void reduce_min(const Stream&, Span<int32_t>, View<int32_t>, const std::vector<std::int64_t>&, const std::vector<std::int64_t>&);
    template void reduce_prod(const Stream&, Span<int32_t>, View<int32_t>, const std::vector<std::int64_t>&, const std::vector<std::int64_t>&);
    template void reduce_l1(const Stream&, Span<int32_t>, View<int32_t>, const std::vector<std::int64_t>&, const std::vector<std::int64_t>&);
    template void reduce_l2(const Stream&, Span<int32_t>, View<int32_t>, const std::vector<std::int64_t>&, const std::vector<std::int64_t>&);
    template void reduce_sum_square(const Stream&, Span<int32_t>, View<int32_t>, const std::vector<std::int64_t>&, const std::vector<std::int64_t>&);
    template void reduce_log_sum(const Stream&, Span<int32_t>, View<int32_t>, const std::vector<std::int64_t>&, const std::vector<std::int64_t>&);
    template void reduce_log_sum_exp(const Stream&, Span<int32_t>, View<int32_t>, const std::vector<std::int64_t>&, const std::vector<std::int64_t>&);
    template void reduce_sum(const Stream&, Span<int64_t>, View<int64_t>, const std::vector<std::int64_t>&, const std::vector<std::int64_t>&);
    template void reduce_mean(const Stream&, Span<int64_t>, View<int64_t>, const std::vector<std::int64_t>&, const std::vector<std::int64_t>&);
    template void reduce_max(const Stream&, Span<int64_t>, View<int64_t>, const std::vector<std::int64_t>&, const std::vector<std::int64_t>&);
    template void reduce_min(const Stream&, Span<int64_t>, View<int64_t>, const std::vector<std::int64_t>&, const std::vector<std::int64_t>&);
    template void reduce_prod(const Stream&, Span<int64_t>, View<int64_t>, const std::vector<std::int64_t>&, const std::vector<std::int64_t>&);
    template void reduce_l1(const Stream&, Span<int64_t>, View<int64_t>, const std::vector<std::int64_t>&, const std::vector<std::int64_t>&);
    template void reduce_l2(const Stream&, Span<int64_t>, View<int64_t>, const std::vector<std::int64_t>&, const std::vector<std::int64_t>&);
    template void reduce_sum_square(const Stream&, Span<int64_t>, View<int64_t>, const std::vector<std::int64_t>&, const std::vector<std::int64_t>&);
    template void reduce_log_sum(const Stream&, Span<int64_t>, View<int64_t>, const std::vector<std::int64_t>&, const std::vector<std::int64_t>&);
    template void reduce_log_sum_exp(const Stream&, Span<int64_t>, View<int64_t>, const std::vector<std::int64_t>&, const std::vector<std::int64_t>&);

}}}} /* namespace cv::dnn::cuda4dnn::kernels */
