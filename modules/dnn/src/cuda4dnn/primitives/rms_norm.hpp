// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#ifndef OPENCV_DNN_SRC_CUDA4DNN_PRIMITIVES_RMS_NORM_HPP
#define OPENCV_DNN_SRC_CUDA4DNN_PRIMITIVES_RMS_NORM_HPP

#include "../../op_cuda.hpp"

#include "../csl/stream.hpp"
#include "../csl/span.hpp"
#include "../csl/tensor.hpp"
#include "../csl/workspace.hpp"

#include "../kernels/rms_norm.hpp"

#include <opencv2/core.hpp>

#include <cstddef>
#include <utility>
#include <vector>

namespace cv { namespace dnn { namespace cuda4dnn {

    template <class T>
    class RMSNormOp final : public CUDABackendNode {
    public:
        RMSNormOp(csl::Stream stream_, int axis_, float epsilon_)
            : stream(std::move(stream_)), axis(axis_), epsilon(epsilon_) {}

        void forward(const std::vector<UMat>& inputs,
                     const std::vector<UMat>& outputs,
                     csl::Workspace& workspace) override {
            CV_UNUSED(workspace);
            CV_Assert(inputs.size() == 2 && outputs.size() == 1);

            /* the kernel needs only these two sizes, so the input may have more than CSL_MAX_TENSOR_RANK axes */
            const MatShape shape = inputs[0].shape();
            const int norm_axis = normalize_axis(axis, shape.dims);
            const std::size_t loops = total(shape, 0, norm_axis);
            const std::size_t norm_size = total(shape, norm_axis);
            const MatShape rows{ static_cast<int>(loops), static_cast<int>(norm_size) };
            auto input = csl::viewOf<T>(inputs[0].reshape(1, rows));
            auto scale = csl::viewOf<T>(inputs[1].reshape(1, MatShape{ rows[1] }));
            auto output = csl::spanOf<T>(outputs[0].reshape(1, rows));
            kernels::fused_rmsnorm<T>(stream, output, input, scale, loops, norm_size, epsilon);
        }

        std::size_t get_workspace_memory_in_bytes() const noexcept override { return 0; }

    private:
        csl::Stream stream;
        int axis;
        float epsilon;
    };

}}} // namespace cv::dnn::cuda4dnn

#endif // OPENCV_DNN_SRC_CUDA4DNN_PRIMITIVES_RMS_NORM_HPP
