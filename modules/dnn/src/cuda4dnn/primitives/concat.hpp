// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#ifndef OPENCV_DNN_SRC_CUDA4DNN_PRIMITIVES_CONCAT_HPP
#define OPENCV_DNN_SRC_CUDA4DNN_PRIMITIVES_CONCAT_HPP

#include "../../op_cuda.hpp"

#include "../csl/stream.hpp"
#include "../csl/pointer.hpp"

#include "../kernels/fill_copy.hpp"
#include "../kernels/concat.hpp"

#include <opencv2/core.hpp>

#include <cstddef>
#include <vector>
#include <utility>

namespace cv { namespace dnn { namespace cuda4dnn {

    template <class T>
    class ConcatOp final : public CUDABackendNode {
    public:
        using wrapper_type = GetCUDABackendWrapperType<T>;

        ConcatOp(csl::Stream stream_, std::size_t concat_axis, bool zero_padding)
            : stream(std::move(stream_)), concat_axis{ concat_axis }, zero_padding{ zero_padding }
        {
        }

        void forward(
            const std::vector<cv::Ptr<BackendWrapper>>& inputs,
            const std::vector<cv::Ptr<BackendWrapper>>& outputs,
            csl::Workspace& workspace) override
        {
            CV_UNUSED(workspace);
            CV_Assert(outputs.size() == 1);

            auto output_wrapper = outputs[0].dynamicCast<wrapper_type>();
            if (output_wrapper->getShape().total() == 0)
                return;

            auto output = output_wrapper->getSpan();

            if (zero_padding)
            {
                auto output_shape = output_wrapper->getShape();

                kernels::fill<T>(stream, output, 0.0);

                std::size_t output_concat_axis_offset = 0;
                for (std::size_t i = 0; i < inputs.size(); i++)
                {
                    auto input_wrapper = inputs[i].dynamicCast<wrapper_type>();
                    if (input_wrapper->getShape().total() == 0)
                        continue;

                    auto input = input_wrapper->getView();
                    auto input_shape = input_wrapper->getShape();

                    std::vector<std::size_t> offsets(input_shape.size());
                    for (std::size_t j = 0; j < offsets.size(); j++)
                        offsets[j] = (output_shape[j] - input_shape[j]) / 2;
                    offsets[concat_axis] = output_concat_axis_offset;

                    kernels::concat_with_offsets(stream, output, input, offsets);

                    output_concat_axis_offset += input.get_axis_size(concat_axis);
                }
            }
            else
            {
                std::vector<csl::TensorView<T>> views;
                views.reserve(inputs.size());
                for (std::size_t i = 0; i < inputs.size(); i++)
                {
                    auto input_wrapper = inputs[i].dynamicCast<wrapper_type>();
                    if (input_wrapper->getShape().total() == 0)
                        continue;

                    auto input = input_wrapper->getView();
                    if (!input.empty() && input.size() != 0)
                        views.push_back(input);
                }
                forwardUnpadded(output, views);
            }
        }

        void forward(
            const std::vector<UMat>& inputs,
            const std::vector<UMat>& outputs,
            csl::Workspace& workspace) override
        {
            CV_UNUSED(workspace);
            CV_Assert(outputs.size() == 1);

            if (outputs[0].empty() || outputs[0].total() == 0)
                return;

            auto output = csl::spanOf<T>(outputs[0]);

            if (!zero_padding)
            {
                // the engine leaves an empty input unallocated; it adds nothing to the concat
                std::vector<csl::TensorView<T>> views;
                views.reserve(inputs.size());
                for (const UMat& input : inputs)
                {
                    if (!input.empty() && input.total() != 0)
                        views.push_back(csl::viewOf<T>(input));
                }
                forwardUnpadded(output, views);
                return;
            }

            const MatShape output_shape = cv::dnn::shape(outputs[0]);
            kernels::fill<T>(stream, output, 0.0);

            std::size_t output_axis_offset = 0;
            for (size_t i = 0; i < inputs.size(); i++)
            {
                // the engine leaves an empty input unallocated; it adds nothing to the concat
                if (inputs[i].empty() || inputs[i].total() == 0)
                    continue;

                auto input = csl::viewOf<T>(inputs[i]);
                const MatShape input_shape = cv::dnn::shape(inputs[i]);
                std::vector<std::size_t> offsets(input_shape.dims);
                for (int j = 0; j < input_shape.dims; j++)
                    offsets[j] = (output_shape[j] - input_shape[j]) / 2;
                offsets[concat_axis] = output_axis_offset;
                kernels::concat_with_offsets(stream, output, input, offsets);
                output_axis_offset += input.get_axis_size(concat_axis);
            }
        }

    private:
        void forwardUnpadded(csl::TensorSpan<T> output, const std::vector<csl::TensorView<T>>& views)
        {
            if (views.size() == 1)
                kernels::concat(stream, output, 0, views[0], concat_axis);
            else if (!views.empty())
                kernels::concat_all<T>(stream, output, concat_axis, views);
        }

        csl::Stream stream;
        std::size_t concat_axis;
        bool zero_padding;
    };

}}} /* namespace cv::dnn::cuda4dnn */

#endif /* OPENCV_DNN_SRC_CUDA4DNN_PRIMITIVES_CONCAT_HPP */
