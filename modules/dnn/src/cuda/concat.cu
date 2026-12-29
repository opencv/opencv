// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include "array.hpp"
#include "types.hpp"
#include "vector_traits.hpp"
#include "grid_stride_range.hpp"
#include "execution.hpp"
#include "kernel_dispatcher.hpp"
#include "fast_divmod.hpp"

#include "../cuda4dnn/csl/stream.hpp"
#include "../cuda4dnn/csl/tensor.hpp"
#include "../cuda4dnn/csl/span.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

using namespace cv::dnn::cuda4dnn::csl;
using namespace cv::dnn::cuda4dnn::csl::device;

namespace cv { namespace dnn { namespace cuda4dnn { namespace kernels {

    namespace raw {
        template <class T>
        struct concat_input {
            DevicePtr<const T> data;
            std::uint32_t output_offset;
            int vector_size;        /* number of elements that are copied at once */
            fast_divmod row_size;   /* in vectors */
            std::uint32_t first_block, num_blocks;
        };

        template <class T, std::size_t N>
        __device__ void copy_rows(DevicePtr<T> output, std::uint32_t rows, std::uint32_t output_row_size, const concat_input<T>& input) {
            using vector_type = get_vector_type_t<T, N>;

            auto input_vPtr = vector_type::get_pointer(input.data);
            auto output_vPtr = vector_type::get_pointer(output + input.output_offset);
            const std::uint32_t size = rows * input.row_size.d_, stride = input.num_blocks * blockDim.x;
            for (std::uint32_t i = (blockIdx.x - input.first_block) * blockDim.x + threadIdx.x; i < size; i += stride) {
                int row, col;
                input.row_size.divmod(i, row, col);

                vector_type vec;
                v_load(vec, input_vPtr[i]);
                v_store(output_vPtr[row * (output_row_size / N) + col], vec);
            }
        }

        /* Each input has its own blocks, as many as its size needs, so a small input next to a large one leaves no block idle. */
        template <class T, std::size_t MaxInputs>
        __global__ void concat(DevicePtr<T> output, std::uint32_t rows, std::uint32_t output_row_size,
            array<concat_input<T>, MaxInputs> inputs, int num_inputs)
        {
            int p = 0;
            for (int end = num_inputs; end - p > 1; ) {
                const int mid = (p + end) / 2;
                if (inputs[mid].first_block <= blockIdx.x)
                    p = mid;
                else
                    end = mid;
            }

            const concat_input<T> input = inputs[p];
            if (input.vector_size == 4)
                copy_rows<T, 4>(output, rows, output_row_size, input);
            else if (input.vector_size == 2)
                copy_rows<T, 2>(output, rows, output_row_size, input);
            else
                copy_rows<T, 1>(output, rows, output_row_size, input);
        }
        template <class T, std::size_t Rank>
        __global__ void concat_with_offsets(
            Span<T> output, array<size_type, Rank> out_strides, array<index_type, Rank> out_offset,
            View<T> input, array<size_type, Rank> in_strides)
        {
            for (auto i : grid_stride_range(input.size())) {
                index_type in_index = i / in_strides[0];
                index_type out_index = out_offset[0] + in_index;
                index_type oidx = out_index * out_strides[0];
                for (int j = 1; j < Rank; j++) {
                    in_index = (i % in_strides[j - 1]) / in_strides[j];
                    out_index = out_offset[j] + in_index;
                    oidx += out_index * out_strides[j];
                }

                output[oidx] = input[i];
            }
        }
    }

    template <class T>
    void concat(const Stream& stream, TensorSpan<T> output, std::size_t axis, const std::vector<TensorView<T>>& inputs)
    {
        /* a row is what one input adds for one index of the axes before the concat axis; size_range() would multiply in int */
        std::size_t rows = 1, inner_size = 1;
        for (std::size_t i = 0; i < axis; i++)
            rows *= output.get_axis_size(i);
        for (std::size_t i = axis + 1; i < output.rank(); i++)
            inner_size *= output.get_axis_size(i);
        const std::size_t output_row_size = output.get_axis_size(axis) * inner_size;
        std::size_t output_offset = 0;

        if (rows * output_row_size > static_cast<std::size_t>(std::numeric_limits<index_type>::max()))
        {
            /* too large for the 32-bit indices of the kernel */
            CV_Assert(rows == 1);
            for (const TensorView<T>& input : inputs)
            {
                const std::size_t row_size = input.get_axis_size(axis) * inner_size;
                CV_Assert(output_offset + row_size <= output_row_size);
                memcpy<T>(output.get() + output_offset, input.get(), row_size, stream);
                output_offset += row_size;
            }
            return;
        }

        constexpr std::size_t max_inputs = 64;  /* 2.5 KB of the 4 KB for kernel arguments */
        constexpr std::size_t block_size = 256, max_blocks = 1024;
        for (std::size_t first = 0; first < inputs.size(); first += max_inputs)
        {
            const std::size_t num_inputs = std::min(inputs.size() - first, max_inputs);
            array<raw::concat_input<T>, max_inputs> args = {};
            std::size_t num_blocks = 0;
            for (std::size_t i = 0; i < num_inputs; i++)
            {
                const TensorView<T>& input = inputs[first + i];
                const std::size_t row_size = input.get_axis_size(axis) * inner_size;
                CV_Assert(output_offset + row_size <= output_row_size);

                const auto is_aligned = [&](std::size_t N) {
                    return row_size % N == 0 && output_offset % N == 0 && (rows == 1 || output_row_size % N == 0) &&
                        is_address_aligned<T>(output, N) && is_address_aligned<T>(input, N);
                };
                const std::size_t N = is_aligned(4) ? 4 : is_aligned(2) ? 2 : 1;
                args[i].data = input.get();
                args[i].output_offset = output_offset;
                args[i].vector_size = N;
                args[i].row_size = fast_divmod(static_cast<int>(row_size / N));
                args[i].first_block = num_blocks;
                args[i].num_blocks = std::min((rows * row_size / N + block_size - 1) / block_size, max_blocks);
                num_blocks += args[i].num_blocks;
                output_offset += row_size;
            }

            auto kernel = raw::concat<T, max_inputs>;
            auto policy = execution_policy(dim3(num_blocks), dim3(block_size), stream);
            launch_kernel(kernel, policy, output.get(), rows, output_row_size, args, num_inputs);
        }
    }

#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 530)
    template void concat(const Stream&, TensorSpan<__half>, std::size_t, const std::vector<TensorView<__half>>&);
#endif
    template void concat(const Stream&, TensorSpan<float>, std::size_t, const std::vector<TensorView<float>>&);
    template void concat(const Stream&, TensorSpan<int8_t>, std::size_t, const std::vector<TensorView<int8_t>>&);
    template void concat(const Stream&, TensorSpan<uint8_t>, std::size_t, const std::vector<TensorView<uint8_t>>&);
    template void concat(const Stream&, TensorSpan<int32_t>, std::size_t, const std::vector<TensorView<int32_t>>&);
    template void concat(const Stream&, TensorSpan<int64_t>, std::size_t, const std::vector<TensorView<int64_t>>&);
    template void concat(const Stream&, TensorSpan<bool>, std::size_t, const std::vector<TensorView<bool>>&);

    template <class T, std::size_t Rank> static
    void launch_concat_with_offsets(
        const Stream& stream,
        Span<T> output, const std::vector<std::size_t>& outStride, const std::vector<std::size_t>& outOffset,
        View<T> input, const std::vector<std::size_t>& inStride)
    {
        CV_Assert(outStride.size() == Rank);
        CV_Assert(outOffset.size() == Rank);
        CV_Assert(inStride.size() == Rank);

        array<size_type, Rank> outStride_k, inStride_k;
        outStride_k.assign(std::begin(outStride), std::end(outStride));
        inStride_k.assign(std::begin(inStride), std::end(inStride));

        array<index_type, Rank> outOffset_k;
        outOffset_k.assign(std::begin(outOffset), std::end(outOffset));

        auto kernel = raw::concat_with_offsets<T, Rank>;
        auto policy = make_policy(kernel, input.size(), 0, stream);
        launch_kernel(kernel, policy, output, outStride_k, outOffset_k, input, inStride_k);
    }

    GENERATE_KERNEL_DISPATCHER(concat_with_offsets_dispatcher, launch_concat_with_offsets);

    template <class T>
    void concat_with_offsets(
        const Stream& stream,
        TensorSpan<T> output, TensorView<T> input,
        std::vector<std::size_t> offsets)
    {
        CV_Assert(output.rank() == input.rank());
        CV_Assert(output.rank() == offsets.size());

        /* squeezable axes at the beginning of both tensors can be eliminated
         *
         * Reasoning:
         * ----------
         * Suppose an item's indices in the input tensor is [i1, i2, ...]. The indices in the output
         * tensor will be [i1 + off1, i2 + off2, ...]. The concat operation essentially copies items
         * from the input tensor to new locations in the output tensor.
         *
         * If the size of the first axis of the input and output tensor is unity, the input and output
         * indices for all the elements will be of the form be [0, i2, ...] and [0, i2 + off2, ...]
         * respectively. The first index does not contribute to the element's address calculation and
         * hence does nothing apart from eating up few cycles.
         */
        while (input.get_axis_size(0) == 1 && output.get_axis_size(0) == 1) {
            CV_Assert(offsets[0] == 0);

            input.squeeze(0);
            output.squeeze(0);
            offsets.erase(std::begin(offsets));

            CV_Assert(output.rank() == input.rank());
            CV_Assert(output.rank() == offsets.size());
        }

        auto inShape = input.shape_as_vector();
        auto outShape = output.shape_as_vector();

        /* contiguous axes that undergo full copy can be combined into one axis
         *
         * Reasoning:
         * ----------
         * Suppose an item's indices in the input tensor is [i1, i2, i3, ...]. Let the first two axes not undergo any
         * concatenation. The indices in the output tensor will be [i1, i2, i3 + off3, ...].
         *
         * Each axis in the contiguous axes sequence will add an offset of iN * strideN. In the above example,
         * the two axes add a total offset of `i1 * stride1 + i2 * stride2`. We can merge the two axes into one axis with
         * a size of `size1 * size2`. The new offset added will be i12 * stride2` as the kernel iterates through `i12`.
         * Note that `i12` is actually `(i1 * size2 + i2)` in the original tensor.
         */
        for (int i = 0; i < inShape.size(); i++) {
            /* check if axis `i` requires any slicing */
            if (offsets[i] == 0 && inShape[i] == outShape[i]) {
                /* loop invariant: `i` is the first axis in the contiguous unsliced axis sequence */

                int j = i + 1; /* `j` is the axis which we will attempt to merge */
                while (j < inShape.size() && offsets[j] == 0 && inShape[j] == outShape[j]) {
                    /* `j` axis is also copied fully; merge `i` and `j` */
                    auto new_size = inShape[i] * inShape[j];
                    inShape[i] = new_size;
                    outShape[i] = new_size;
                    offsets[i] = 0; /* redundant */

                    /* delete axis `j` */
                    inShape.erase(std::begin(inShape) + j);
                    outShape.erase(std::begin(outShape) + j);
                    offsets.erase(std::begin(offsets) + j);

                    /* optimizations should not break the invariants */
                    CV_Assert(inShape.size() == outShape.size());
                    CV_Assert(inShape.size() == offsets.size());
                    CV_Assert(inShape[i] == outShape[i]);
                    CV_Assert(offsets[i] == 0);
                }
            }
        }

        auto rank = inShape.size();

        std::vector<std::size_t> inStride(rank), outStride(rank);
        inStride.back() = 1;
        outStride.back() = 1;
        /* garbage, ..., garbage, 1 */

        std::copy(std::begin(inShape) + 1, std::end(inShape), std::begin(inStride));
        std::copy(std::begin(outShape) + 1, std::end(outShape), std::begin(outStride));
        /* dim[0], dim[1], ..., dim[-1], 1 */

        std::partial_sum(inStride.rbegin(), inStride.rend(), inStride.rbegin(), std::multiplies<int>());
        std::partial_sum(outStride.rbegin(), outStride.rend(), outStride.rbegin(), std::multiplies<int>());
        /* stride[0], stride[1], ..., stride[-2], 1 */

        CV_Assert(1 <= rank && rank <= CSL_MAX_TENSOR_RANK);
        concat_with_offsets_dispatcher<T, 1, CSL_MAX_TENSOR_RANK>(rank, stream, output, outStride, offsets, input, inStride);
    }

#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 530)
    template void concat_with_offsets(const Stream&, TensorSpan<__half>, TensorView<__half>, std::vector<std::size_t>);
#endif
    template void concat_with_offsets(const Stream&, TensorSpan<float>, TensorView<float>, std::vector<std::size_t>);
    template void concat_with_offsets(const Stream&, TensorSpan<int8_t>, TensorView<int8_t>, std::vector<std::size_t>);
    template void concat_with_offsets(const Stream&, TensorSpan<uint8_t>, TensorView<uint8_t>, std::vector<std::size_t>);
    template void concat_with_offsets(const Stream&, TensorSpan<int32_t>, TensorView<int32_t>, std::vector<std::size_t>);
    template void concat_with_offsets(const Stream&, TensorSpan<int64_t>, TensorView<int64_t>, std::vector<std::size_t>);
    template void concat_with_offsets(const Stream&, TensorSpan<bool>, TensorView<bool>, std::vector<std::size_t>);

}}}} /* namespace cv::dnn::cuda4dnn::kernels */
