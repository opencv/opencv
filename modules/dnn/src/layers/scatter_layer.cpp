// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "../precomp.hpp"
#include "../op_inf_engine.hpp"
#include "../ie_ngraph.hpp"
#include "layers_common.hpp"
#include "../op_cuda.hpp"
#ifdef HAVE_CUDA
#include "../cuda4dnn/primitives/scatter_elements.hpp"
#endif

#include <algorithm> // for std::max & std::min
#include <atomic>

namespace cv { namespace dnn {

class ScatterLayerImpl CV_FINAL : public ScatterLayer
{
public:
    enum class REDUCTION
    {
        NONE = 1,
        ADD,
        MUL,
        MAX,
        MIN
    } reduction;

    ScatterLayerImpl(const LayerParams& params)
    {
        setParamsFrom(params);

        axis = params.get<int>("axis", 0);
        String reduction_name = toLowerCase(params.get<String>("reduction", "none"));
        if (reduction_name == "none")
            reduction = REDUCTION::NONE;
        else if (reduction_name == "add")
            reduction = REDUCTION::ADD;
        else if (reduction_name == "mul")
            reduction = REDUCTION::MUL;
        else if (reduction_name == "max")
            reduction = REDUCTION::MAX;
        else if (reduction_name == "min")
            reduction = REDUCTION::MIN;
        else
            CV_Error(cv::Error::StsBadArg, "Unknown reduction \"" + reduction_name + "\"");
    }

    virtual bool supportBackend(int backendId) CV_OVERRIDE
    {
#ifdef HAVE_CUDA
        // the CUDA kernel only overwrites, it has no reduction
        if (backendId == DNN_BACKEND_CUDA)
            return this->inputs.size() == 3 && reduction == REDUCTION::NONE;
#endif
        return backendId == DNN_BACKEND_OPENCV ||
               (backendId == DNN_BACKEND_INFERENCE_ENGINE_NGRAPH && reduction == REDUCTION::NONE);
    }

#ifdef HAVE_CUDA
    Ptr<BackendNode> initCUDA(void* context_,
                              InputArrayOfArrays inputs_arr,
                              InputArrayOfArrays) CV_OVERRIDE
    {
        auto context = reinterpret_cast<cuda4dnn::csl::CSLContext*>(context_);
        return make_cuda_node_with_type<cuda4dnn::ScatterElementsOp>(preferableTarget, inputs_arr.type(0),
                                                                     std::move(context->stream), axis);
    }
#endif

    virtual bool getMemoryShapes(const std::vector<MatShape> &inputs,
                                 const int requiredOutputs,
                                 std::vector<MatShape> &outputs,
                                 std::vector<MatShape> &internals) const CV_OVERRIDE
    {
        CV_CheckEQ(inputs.size(), 3ull, "Scatter: require three inputs.");
        CV_CheckEQ(inputs[0].size(), inputs[1].size(), "Scatter: input data should have the same ndim with indices.");
        CV_CheckEQ(inputs[0].size(), inputs[2].size(), "Scatter: input data should have the same ndim with updates.");
        const int ndims = static_cast<int>(inputs[0].size());
        CV_Check(axis, axis >= -ndims && axis < ndims, "Scatter: axis is out of range.");
        for (size_t i = 0; i < inputs[0].size(); i++)
        {
            CV_CheckGE(inputs[0][i], inputs[1][i], "Scatter: each dim of input data should be greater than (or equal to) indices'.");
            CV_CheckEQ(inputs[1][i], inputs[2][i], "Scatter: each dim of indices should be equal to updates'.");
        }
        outputs.assign(1, inputs[0]);
        return false;
    }

    virtual void getTypes(const std::vector<MatType>& inputs,
        const int requiredOutputs,
        const int requiredInternals,
        std::vector<MatType>& outputs,
        std::vector<MatType>& internals) const CV_OVERRIDE
    {
        CV_CheckEQ(inputs.size(), (size_t)3, "");
        CV_CheckType(inputs[0], inputs[0] == CV_32F || inputs[0] == CV_32S || inputs[0] == CV_64S || inputs[0] == CV_16F || inputs[0] == CV_8U || inputs[0] == CV_8S || inputs[0] == CV_Bool ||
                                inputs[0] == CV_64F || inputs[0] == CV_16U || inputs[0] == CV_16S || inputs[0] == CV_32U || inputs[0] == CV_64U, "");
        CV_CheckType(inputs[1], inputs[1] == CV_64S || inputs[1] == CV_32S, "");
        CV_CheckTypeEQ(inputs[2], inputs[0], "");
        outputs.assign(1, inputs[0]);
    }

    void forward(InputArrayOfArrays inputs_arr, OutputArrayOfArrays outputs_arr, OutputArrayOfArrays internals_arr) CV_OVERRIDE
    {
        CV_TRACE_FUNCTION();
        CV_TRACE_ARG_VALUE(name, "name", name.c_str());

        if (inputs_arr.depth() == CV_16F) {
            forward_fallback(inputs_arr, outputs_arr, internals_arr);
            return;
        }

        std::vector<Mat> inputs, outputs;
        inputs_arr.getMatVector(inputs);
        outputs_arr.getMatVector(outputs);

        const Mat& data = inputs[0];
        const Mat& indices = inputs[1];
        const Mat& updates = inputs[2];
        Mat& out = outputs[0];

        indexTypeDispatch(outputs[0].type(), indices.type(), data, indices, updates, out);
    }

    template<typename T, typename T_INDEX, typename Functor>
    void forward_impl(const Functor &reduce_operation, const Mat &input_mat, const Mat &indices_mat, const Mat &updates_mat, Mat &output_mat) {
        input_mat.copyTo(output_mat);

        const size_t total = indices_mat.total();
        if (total == 0)
            return;

        const int ndims = input_mat.dims;
        CV_Check(axis, axis >= -ndims && axis < ndims, "Scatter: axis is out of range.");
        const int norm_axis = axis < 0 ? axis + ndims : axis;

        const auto &input_mat_shape = shape(input_mat);
        const auto &indices_mat_shape = shape(indices_mat);

        std::vector<size_t> output_mat_step(ndims);
        std::vector<size_t> indices_mat_step(ndims);
        std::vector<size_t> updates_mat_step(ndims);

        for (int i = 0; i < ndims; i++) {
            output_mat_step[i] = static_cast<size_t>(output_mat.step.p[i] / sizeof(T));
            indices_mat_step[i] = static_cast<size_t>(indices_mat.step.p[i] / sizeof(T_INDEX));
            updates_mat_step[i] = static_cast<size_t>(updates_mat.step.p[i] / sizeof(T));
        }

        std::vector<int> outer_dims;
        outer_dims.reserve(ndims > 0 ? ndims - 1 : 0);
        size_t outer_total = 1;
        for (int j = 0; j < ndims; j++) {
            if (j != norm_axis) {
                outer_dims.push_back(j);
                outer_total *= static_cast<size_t>(indices_mat_shape[j]);
            }
        }

        const int axis_dim = input_mat_shape[norm_axis];
        const int indices_axis_len = indices_mat_shape[norm_axis];
        const size_t output_axis_step = output_mat_step[norm_axis];
        const size_t indices_axis_step = indices_mat_step[norm_axis];
        const size_t updates_axis_step = updates_mat_step[norm_axis];

        const T_INDEX* indices_base = indices_mat.ptr<const T_INDEX>();
        const T* updates_base = updates_mat.ptr<const T>();
        T* output_base = output_mat.ptr<T>();

        // Parallelize only over outer dimensions (j != norm_axis) so updates along
        // norm_axis execute sequentially per slice and never race on duplicate indices.
        std::atomic<bool> outOfRange(false);
        auto fn = [&](const Range &r) {
            if (outOfRange.load(std::memory_order_relaxed))
                return;
            bool localOutOfRange = false;
            for (int slice = r.start; slice < r.end && !localOutOfRange; slice++) {
                size_t out_offset = 0;
                size_t idx_offset = 0;
                size_t upd_offset = 0;
                size_t rem = static_cast<size_t>(slice);
                for (int d = static_cast<int>(outer_dims.size()) - 1; d >= 0; d--) {
                    const int dim_idx = outer_dims[d];
                    const size_t dim_len = static_cast<size_t>(indices_mat_shape[dim_idx]);
                    const size_t coord = rem % dim_len;
                    rem /= dim_len;
                    out_offset += coord * output_mat_step[dim_idx];
                    idx_offset += coord * indices_mat_step[dim_idx];
                    upd_offset += coord * updates_mat_step[dim_idx];
                }

                T* out_slice = output_base + out_offset;
                const T_INDEX* idx_slice = indices_base + idx_offset;
                const T* upd_slice = updates_base + upd_offset;

                for (int k = 0; k < indices_axis_len; k++) {
                    int64_t index = static_cast<int64_t>(idx_slice[static_cast<size_t>(k) * indices_axis_step]);
                    if (index < 0)
                        index += axis_dim;
                    if (index < 0 || index >= axis_dim) {
                        localOutOfRange = true;
                        break;
                    }
                    T& dst_val = out_slice[static_cast<size_t>(index) * output_axis_step];
                    dst_val = reduce_operation(dst_val, upd_slice[static_cast<size_t>(k) * updates_axis_step]);
                }
            }
            if (localOutOfRange)
                outOfRange.store(true, std::memory_order_relaxed);
        };

        CV_Assert(outer_total <= static_cast<size_t>(INT_MAX));
        double nstripes = static_cast<double>(total) * ndims * (1.0 / 1024.0);
        parallel_for_(Range(0, static_cast<int>(outer_total)), fn, nstripes);

        if (outOfRange.load(std::memory_order_relaxed))
            CV_Error(Error::StsOutOfRange, "Scatter: index out of range");
    }

    template<typename... Args>
    inline void indexTypeDispatch(const int type, const int index_type, Args&&... args)
    {
        switch (index_type)
        {
        case CV_32S:
            typeDispatch<int32_t>(type, std::forward<Args>(args)...);
            break;
        case CV_64S:
            typeDispatch<int64_t>(type, std::forward<Args>(args)...);
            break;
        default:
            CV_Error(cv::Error::BadDepth, "Unsupported type.");
        };
    }


    template<typename T_INDEX, typename... Args>
    inline void typeDispatch(const int type, Args&&... args)
    {
        switch (type)
        {
            case CV_Bool:
                reductionDispatch<bool, T_INDEX>(std::forward<Args>(args)...);
                break;
            case CV_8U:
                reductionDispatch<uint8_t, T_INDEX>(std::forward<Args>(args)...);
                break;
            case CV_8S:
                reductionDispatch<int8_t, T_INDEX>(std::forward<Args>(args)...);
                break;
            case CV_16U:
                reductionDispatch<uint16_t, T_INDEX>(std::forward<Args>(args)...);
                break;
            case CV_16S:
                reductionDispatch<int16_t, T_INDEX>(std::forward<Args>(args)...);
                break;
            case CV_32U:
                reductionDispatch<uint32_t, T_INDEX>(std::forward<Args>(args)...);
                break;
            case CV_32S:
                reductionDispatch<int32_t, T_INDEX>(std::forward<Args>(args)...);
                break;
            case CV_64U:
                reductionDispatch<uint64_t, T_INDEX>(std::forward<Args>(args)...);
                break;
            case CV_64S:
                reductionDispatch<int64_t, T_INDEX>(std::forward<Args>(args)...);
                break;
            case CV_32F:
                reductionDispatch<float, T_INDEX>(std::forward<Args>(args)...);
                break;
            case CV_64F:
                reductionDispatch<double, T_INDEX>(std::forward<Args>(args)...);
                break;
            default:
                CV_Error(cv::Error::BadDepth, "Unsupported type.");
        };
    }

    template<typename T, typename T_INDEX, typename... Args>
    inline void reductionDispatch(Args&&... args)
    {
        switch (reduction)
        {
            case REDUCTION::NONE:
            {
                auto rd = [](const T& a, const T& b) { return b; }; // a from input data, b from updates
                forward_impl<T, T_INDEX>(rd, std::forward<Args>(args)...);
                break;
            }
            case REDUCTION::ADD:
            {
                auto rd = [](const T& a, const T& b) { return a + b; };
                forward_impl<T, T_INDEX>(rd, std::forward<Args>(args)...);
                break;
            }
            case REDUCTION::MUL:
            {
                auto rd = [](const T& a, const T& b) { return a * b; };
                forward_impl<T, T_INDEX>(rd, std::forward<Args>(args)...);
                break;
            }
            case REDUCTION::MAX:
            {
                auto rd = [](const T& a, const T& b) { return std::max(a, b); };
                forward_impl<T, T_INDEX>(rd, std::forward<Args>(args)...);
                break;
            }
            case REDUCTION::MIN:
            {
                auto rd = [](const T& a, const T& b) { return std::min(a, b); };
                forward_impl<T, T_INDEX>(rd, std::forward<Args>(args)...);
                break;
            }
            default:
                CV_Error(Error::StsBadArg, "Unsupported reduction.");
        };
    }

#ifdef HAVE_DNN_NGRAPH
    virtual Ptr<BackendNode> initNgraph(const std::vector<Ptr<BackendWrapper> >& inputs,
                                        const std::vector<Ptr<BackendNode> >& nodes) CV_OVERRIDE
    {
        const auto& input_shape = nodes[0].dynamicCast<InfEngineNgraphNode>()->node.get_shape();
        const int ndims = static_cast<int>(input_shape.size());
        CV_Check(axis, axis >= -ndims && axis < ndims, "Scatter: axis is out of range.");
        const int32_t norm_axis = static_cast<int32_t>(axis < 0 ? axis + ndims : axis);
        int64_t indicesBoundInt64 = input_shape[norm_axis];
        int32_t indicesBoundInt32 = indicesBoundInt64;
        std::shared_ptr<ov::op::v0::Constant> indicesBound;

        if (nodes[1].dynamicCast<InfEngineNgraphNode>()->node.get_element_type() == ov::element::i32)
            indicesBound = std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{}, &indicesBoundInt32);
        else if (nodes[1].dynamicCast<InfEngineNgraphNode>()->node.get_element_type() == ov::element::i64)
            indicesBound = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{}, &indicesBoundInt64);
        else
            CV_Error(Error::StsNotImplemented, "");

        auto indicesNonNegative = std::make_shared<ov::op::v1::Mod>(
            std::make_shared<ov::op::v1::Add>(nodes[1].dynamicCast<InfEngineNgraphNode>()->node, indicesBound),
            indicesBound);

        auto axis_node = std::make_shared<ov::op::v0::Constant>(ov::element::i32, ov::Shape{}, &norm_axis);
        auto scatterElements = std::make_shared<ov::op::v3::ScatterElementsUpdate>(
            nodes[0].dynamicCast<InfEngineNgraphNode>()->node,
            indicesNonNegative,
            nodes[2].dynamicCast<InfEngineNgraphNode>()->node,
            axis_node);
        return Ptr<BackendNode>(new InfEngineNgraphNode(scatterElements));
    }
#endif  // HAVE_DNN_NGRAPH

private:
    // Attributes
    int axis;
};

Ptr<ScatterLayer> ScatterLayer::create(const LayerParams& params)
{
    return makePtr<ScatterLayerImpl>(params);
}

}} // namespace cv::dnn
