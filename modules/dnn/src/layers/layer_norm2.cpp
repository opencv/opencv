// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2025, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#include "../precomp.hpp"
#include "layers_common.hpp"
#include "../net_impl.hpp"
#include "../op_cuda.hpp"
#include "cpu_kernels/fast_norm.hpp"

#ifdef HAVE_CUDA
#include "../cuda4dnn/primitives/layer_norm.hpp"
#endif

namespace cv {
namespace dnn {

namespace {

static int normalizeLayerNormAxis(int axis0, int x_ndims)
{
    CV_CheckGE(x_ndims, 1, "LayerNorm2: input rank must be >= 1");
    CV_Check(axis0, axis0 >= -x_ndims && axis0 < x_ndims,
             "LayerNorm2: axis is out of range [-rank(X), rank(X))");
    return axis0 < 0 ? axis0 + x_ndims : axis0;
}

static inline int alignedDim(const MatShape& param_shape, int x_ndims, int d)
{
    const int offset = x_ndims - param_shape.dims;
    return d < offset ? 1 : param_shape[d - offset];
}

// Validates ONNX unidirectional broadcastability of param_shape to x_shape (right-aligned).
static void checkBroadcastableTo(const MatShape& param_shape, const MatShape& x_shape, const char* param_name)
{
    const int p_ndims = param_shape.dims;
    const int x_ndims = x_shape.dims;
    CV_CheckGE(p_ndims, 0, "LayerNorm2: invalid parameter shape");
    if (p_ndims > x_ndims)
    {
        CV_Error_(Error::StsBadSize,
                  ("LayerNorm2: %s rank (%d) exceeds input rank (%d)", param_name, p_ndims, x_ndims));
    }

    const int offset = x_ndims - p_ndims;
    for (int i = 0; i < p_ndims; ++i)
    {
        const int p_dim = param_shape[i];
        const int x_dim = x_shape[offset + i];
        if (p_dim != 1 && p_dim != x_dim)
        {
            CV_Error_(Error::StsBadSize,
                      ("LayerNorm2: %s dim %d (%d) is not broadcastable to input dim %d (%d)",
                       param_name, i, p_dim, offset + i, x_dim));
        }
    }
}

static bool isOuterBroadcastOnly(const MatShape& param_shape, int x_ndims, int axis_)
{
    for (int d = 0; d < axis_; ++d)
    {
        if (alignedDim(param_shape, x_ndims, d) != 1)
            return false;
    }
    return true;
}

static bool isInnerExactMatch(const MatShape& param_shape, const MatShape& x_shape, int axis_)
{
    const int x_ndims = x_shape.dims;
    for (int d = axis_; d < x_ndims; ++d)
    {
        if (alignedDim(param_shape, x_ndims, d) != x_shape[d])
            return false;
    }
    return true;
}

static bool isExactInnerMatch(const MatShape& param_shape, const MatShape& x_shape, int axis_)
{
    if (param_shape.dims < 0 || param_shape.dims > x_shape.dims)
        return false;
    return isOuterBroadcastOnly(param_shape, x_shape.dims, axis_) &&
           isInnerExactMatch(param_shape, x_shape, axis_);
}

static bool isInnerAllOnes(const MatShape& param_shape, int x_ndims, int axis_)
{
    for (int d = axis_; d < x_ndims; ++d)
    {
        if (alignedDim(param_shape, x_ndims, d) != 1)
            return false;
    }
    return true;
}

static std::vector<size_t> computeBroadcastStrides(const MatShape& param_shape, int x_ndims)
{
    std::vector<size_t> strides(static_cast<size_t>(x_ndims), 0);
    size_t running = 1;
    for (int d = x_ndims - 1; d >= 0; --d)
    {
        const int dim = alignedDim(param_shape, x_ndims, d);
        strides[static_cast<size_t>(d)] = (dim == 1) ? 0 : running;
        running *= static_cast<size_t>(std::max(dim, 1));
    }
    return strides;
}

template<typename T>
static Mat expandInnerParamImpl(const Mat& param, const MatShape& x_shape, int axis_)
{
    const int x_ndims = x_shape.dims;
    const int inner_ndims = x_ndims - axis_;
    MatShape norm_shape(x_shape.p + axis_, x_shape.p + x_ndims);
    const size_t norm_size = total(norm_shape);

    Mat expanded(norm_shape, param.type());
    if (norm_size == 0)
        return expanded;

    const T* src = param.ptr<const T>();
    T* dst = expanded.ptr<T>();
    if (param.total() == 1)
    {
        std::fill(dst, dst + norm_size, src[0]);
        return expanded;
    }

    const std::vector<size_t> strides = computeBroadcastStrides(shape(param), x_ndims);
    std::vector<int> coord(static_cast<size_t>(inner_ndims), 0);
    size_t src_off = 0;
    for (size_t j = 0; j < norm_size; ++j)
    {
        dst[j] = src[src_off];
        for (int k = inner_ndims - 1; k >= 0; --k)
        {
            const int dim = norm_shape[k];
            const size_t st = strides[static_cast<size_t>(axis_ + k)];
            if (++coord[static_cast<size_t>(k)] < dim)
            {
                src_off += st;
                break;
            }
            src_off -= static_cast<size_t>(dim - 1) * st;
            coord[static_cast<size_t>(k)] = 0;
        }
    }
    return expanded;
}

static Mat expandInnerParam(const Mat& param, const MatShape& x_shape, int axis_)
{
    if (param.type() == CV_64F)
        return expandInnerParamImpl<double>(param, x_shape, axis_);
    return expandInnerParamImpl<float>(param, x_shape, axis_);
}

template<typename T>
static void applyBroadcastAffineImpl(const Mat& input, const Mat& mean, const Mat& invStdDev,
                                     const Mat& scale, const Mat* bias, Mat& output, int axis_)
{
    const MatShape x_shape = shape(input);
    const int x_ndims = x_shape.dims;
    const int inner_ndims = x_ndims - axis_;
    const size_t loops = total(x_shape, 0, axis_);
    const size_t norm_size = total(x_shape, axis_);

    const MatShape scale_shape = shape(scale);
    const MatShape bias_shape = bias ? shape(*bias) : MatShape();
    const std::vector<size_t> scale_strides = computeBroadcastStrides(scale_shape, x_ndims);
    const std::vector<size_t> bias_strides = bias ? computeBroadcastStrides(bias_shape, x_ndims)
                                                  : std::vector<size_t>();

    const bool scale_inner_exact = isInnerExactMatch(scale_shape, x_shape, axis_);
    const bool scale_inner_const = isInnerAllOnes(scale_shape, x_ndims, axis_);
    const bool bias_inner_exact = bias && isInnerExactMatch(bias_shape, x_shape, axis_);
    const bool bias_inner_const = bias && isInnerAllOnes(bias_shape, x_ndims, axis_);
    const bool fast_inner = (scale_inner_exact || scale_inner_const) &&
                            (!bias || bias_inner_exact || bias_inner_const);

    const T* x_data = input.ptr<const T>();
    const T* mean_data = mean.ptr<const T>();
    const T* invstd_data = invStdDev.ptr<const T>();
    const T* scale_data = scale.ptr<const T>();
    const T* bias_data = bias ? bias->ptr<const T>() : nullptr;
    T* y_data = output.ptr<T>();

    auto fn = [&](const Range& r) {
        std::vector<int> coord;
        if (!fast_inner)
            coord.resize(static_cast<size_t>(inner_ndims));

        for (int row = r.start; row < r.end; ++row)
        {
            size_t s_base = 0;
            size_t b_base = 0;
            size_t rem = static_cast<size_t>(row);
            for (int d = axis_ - 1; d >= 0; --d)
            {
                const size_t dim = static_cast<size_t>(x_shape[d]);
                const size_t idx = rem % dim;
                rem /= dim;
                s_base += idx * scale_strides[static_cast<size_t>(d)];
                if (bias)
                    b_base += idx * bias_strides[static_cast<size_t>(d)];
            }

            const T* x = x_data + static_cast<size_t>(row) * norm_size;
            T* y = y_data + static_cast<size_t>(row) * norm_size;
            const T m = mean_data[row];
            const T inv_s = invstd_data[row];

            if (fast_inner)
            {
                const T* sp = scale_data + s_base;
                const T* bp = bias_data ? (bias_data + b_base) : nullptr;
                const size_t s_step = scale_inner_const ? 0 : 1;
                const size_t b_step = bias_inner_const ? 0 : 1;
                if (bp)
                {
                    for (size_t j = 0; j < norm_size; ++j)
                        y[j] = sp[j * s_step] * (x[j] - m) * inv_s + bp[j * b_step];
                }
                else
                {
                    for (size_t j = 0; j < norm_size; ++j)
                        y[j] = sp[j * s_step] * (x[j] - m) * inv_s;
                }
            }
            else
            {
                std::fill(coord.begin(), coord.end(), 0);
                size_t s_off = s_base;
                size_t b_off = b_base;
                for (size_t j = 0; j < norm_size; ++j)
                {
                    const T scaled = scale_data[s_off] * (x[j] - m) * inv_s;
                    y[j] = bias_data ? (scaled + bias_data[b_off]) : scaled;

                    for (int k = inner_ndims - 1; k >= 0; --k)
                    {
                        const int dim = x_shape[axis_ + k];
                        const size_t s_st = scale_strides[static_cast<size_t>(axis_ + k)];
                        const size_t b_st = bias ? bias_strides[static_cast<size_t>(axis_ + k)] : 0;
                        if (++coord[static_cast<size_t>(k)] < dim)
                        {
                            s_off += s_st;
                            b_off += b_st;
                            break;
                        }
                        s_off -= static_cast<size_t>(dim - 1) * s_st;
                        b_off -= static_cast<size_t>(dim - 1) * b_st;
                        coord[static_cast<size_t>(k)] = 0;
                    }
                }
            }
        }
    };

    const double nstripes = static_cast<double>(loops) * static_cast<double>(norm_size) * (1.0 / 1024.0);
    parallel_for_(Range(0, static_cast<int>(loops)), fn, nstripes);
}

static void applyBroadcastAffine(const Mat& input, const Mat& mean, const Mat& invStdDev,
                                 const Mat& scale, const Mat* bias, Mat& output, int axis_)
{
    if (input.type() == CV_64F)
        applyBroadcastAffineImpl<double>(input, mean, invStdDev, scale, bias, output, axis_);
    else
        applyBroadcastAffineImpl<float>(input, mean, invStdDev, scale, bias, output, axis_);
}

} // namespace

// ONNX LayerNormalization operator
// Spec: https://onnx.ai/onnx/operators/onnx__LayerNormalization.html
// Supported opsets: 17

class LayerNorm2LayerImpl CV_FINAL : public LayerNorm2Layer
{
public:
    int axis0;

    LayerNorm2LayerImpl(const LayerParams& params)
    {
        setParamsFrom(params);
        axis = axis0 = params.get<int>("axis", -1);
        epsilon = params.get<float>("epsilon", 1e-5f);
    }

    virtual bool supportBackend(int backendId) CV_OVERRIDE
    {
#ifdef HAVE_CUDA
        if (backendId == DNN_BACKEND_CUDA) {
            // LayerNormOp writes Y only; the optional Mean/InvStdDev outputs stay on CPU
            Net::Impl* netimpl_ = getNetImpl(this);
            if (!netimpl_ || inputs.empty() || outputs.size() != 1)
                return false;
            // weights are either all constant blobs or all runtime inputs
            const bool constWeights = inputs.size() == 1 && (blobs.size() == 1 || blobs.size() == 2);
            const bool inputWeights = blobs.empty() && (inputs.size() == 2 || inputs.size() == 3);
            if (!constWeights && !inputWeights)
                return false;
            // an intermediate arg has no type until the first forward; refuse only a known non-float one
            for (const Arg& a : inputs) {
                const int t = netimpl_->argData(a).type;
                if (t >= 0 && t != CV_32F)
                    return false;
            }
            for (const Mat& b : blobs)
                if (b.type() != CV_32F)
                    return false;
            // LayerNormOp indexes scale/bias flat over [0, norm_size); fall back to CPU when broadcasting is required
            const MatShape x_shape = netimpl_->argData(inputs[0]).shape;
            if (x_shape.dims > 0) {
                if (axis0 < -x_shape.dims || axis0 >= x_shape.dims)
                    return false;
                const int axis_ = axis0 < 0 ? axis0 + x_shape.dims : axis0;
                const MatShape w_shape = constWeights ? shape(blobs.front()) : netimpl_->argData(inputs[1]).shape;
                if (w_shape.dims >= 0 && !isExactInnerMatch(w_shape, x_shape, axis_))
                    return false;
                if (constWeights && blobs.size() >= 2) {
                    if (!isExactInnerMatch(shape(blobs.back()), x_shape, axis_))
                        return false;
                } else if (inputWeights && inputs.size() >= 3) {
                    const MatShape b_shape = netimpl_->argData(inputs[2]).shape;
                    if (b_shape.dims >= 0 && !isExactInnerMatch(b_shape, x_shape, axis_))
                        return false;
                }
            }
            return true;
        }
#endif
        return backendId == DNN_BACKEND_OPENCV;
    }

#ifdef HAVE_CUDA
    Ptr<BackendNode> initCUDA(void* context_,
                              InputArrayOfArrays inputs_arr,
                              InputArrayOfArrays) CV_OVERRIDE
    {
        auto context = reinterpret_cast<cuda4dnn::csl::CSLContext*>(context_);
        const MatShape inpShape = inputs_arr.shape(0);
        const int axis_ = normalizeLayerNormAxis(axis0, inpShape.dims);
        const size_t loops = static_cast<size_t>(total(inpShape, 0, axis_));

        // a single blob is the scale only; do not reuse it as the bias
        const Mat scale = blobs.empty() ? Mat() : blobs.front();
        const Mat bias = blobs.size() >= 2 ? blobs.back() : Mat();

        const MatShape w_shape = blobs.empty() ? inputs_arr.shape(1) : shape(scale);
        CV_CheckTrue(isExactInnerMatch(w_shape, inpShape, axis_),
                     "LayerNorm2/CUDA: broadcast scale is not supported on CUDA");
        if (blobs.size() >= 2)
        {
            CV_CheckTrue(isExactInnerMatch(shape(bias), inpShape, axis_),
                         "LayerNorm2/CUDA: broadcast bias is not supported on CUDA");
        }
        else if (blobs.empty() && inputs_arr.total() >= 3)
        {
            CV_CheckTrue(isExactInnerMatch(inputs_arr.shape(2), inpShape, axis_),
                         "LayerNorm2/CUDA: broadcast bias is not supported on CUDA");
        }

        return make_cuda_node<cuda4dnn::LayerNormOp>(preferableTarget, std::move(context->stream),
                                                     scale, bias, axis_, epsilon, loops);
    }
#endif

    virtual bool getMemoryShapes(const std::vector<MatShape> &inputs,
                                 const int requiredOutputs,
                                 std::vector<MatShape> &outputs,
                                 std::vector<MatShape> &internals) const CV_OVERRIDE
    {
        int noutputs = std::max(requiredOutputs > 0 ? requiredOutputs : (int)this->outputs.size(), 1);
        CV_Assert(noutputs >= 1 && noutputs <= 3);

        CV_CheckGE(inputs.size(), static_cast<size_t>(1), "LayerNorm2: missing input X");
        int num_inputs = static_cast<int>(inputs.size() + blobs.size());
        CV_Check(num_inputs, num_inputs >= 2 && num_inputs <= 3, "LayerNorm2: require two (x, weight) or three (x, weight, bias) inputs");

        const MatShape& x_shape = inputs[0];
        const int x_ndims = x_shape.dims;
        const int axis_ = normalizeLayerNormAxis(axis0, x_ndims);

        const MatShape w_shape = !blobs.empty() ? shape(blobs[0]) : inputs[1];
        checkBroadcastableTo(w_shape, x_shape, "weight");
        if (num_inputs >= 3)
        {
            const MatShape b_shape = blobs.size() >= 2 ? shape(blobs[1])
                                   : (blobs.size() == 1 ? inputs[1] : inputs[2]);
            checkBroadcastableTo(b_shape, x_shape, "bias");
        }

        outputs.resize(noutputs, inputs[0]);
        for (int i = 1; i < noutputs; i++) {
            for (int j = axis_; j < x_ndims; j++)
                outputs[i][j] = 1;
        }
        internals.clear();
        return false;
    }

    void forward(InputArrayOfArrays inputs_arr,
                 OutputArrayOfArrays outputs_arr,
                 OutputArrayOfArrays internals_arr) CV_OVERRIDE
    {
        CV_TRACE_FUNCTION();
        CV_TRACE_ARG_VALUE(name, "name", name.c_str());

        std::vector<Mat> inputs, outputs;
        inputs_arr.getMatVector(inputs);
        outputs_arr.getMatVector(outputs);

        CV_CheckGE(inputs.size(), static_cast<size_t>(1), "LayerNorm2: missing input X");
        const int num_inputs = static_cast<int>(inputs.size() + blobs.size());
        CV_Check(num_inputs, num_inputs >= 2 && num_inputs <= 3,
                 "LayerNorm2: require two (x, weight) or three (x, weight, bias) inputs");

        const Mat& input_raw = inputs[0];
        const Mat& scale_raw = !blobs.empty() ? blobs[0] : inputs[1];
        const bool has_bias = num_inputs >= 3;
        const Mat* bias_raw = has_bias
            ? (blobs.size() >= 2 ? &blobs[1] : (blobs.size() == 1 ? &inputs[1] : &inputs[2]))
            : nullptr;
        Mat& output = outputs[0];

        const MatShape x_shape = shape(input_raw);
        const int x_ndims = x_shape.dims;
        const int axis_ = normalizeLayerNormAxis(axis0, x_ndims);
        const MatShape w_shape = shape(scale_raw);
        checkBroadcastableTo(w_shape, x_shape, "weight");
        const MatShape b_shape = has_bias ? shape(*bias_raw) : MatShape();
        if (has_bias)
            checkBroadcastableTo(b_shape, x_shape, "bias");

        const size_t loops = total(x_shape, 0, axis_);
        const size_t norm_size = total(x_shape, axis_);
        if (loops == 0)
            return;
        CV_CheckGT(norm_size, static_cast<size_t>(0), "LayerNorm2: normalized size must be positive");

        const int type = input_raw.type();
        CV_CheckType(type, type == CV_32F || type == CV_64F, "LayerNorm2: unsupported type");
        CV_CheckTypeEQ(type, scale_raw.type(), "LayerNorm2: scale must match input type");
        CV_CheckTypeEQ(type, output.type(), "LayerNorm2: output must match input type");
        if (has_bias)
            CV_CheckTypeEQ(type, bias_raw->type(), "LayerNorm2: bias must match input type");

        Mat input = input_raw.isContinuous() ? input_raw : input_raw.clone();
        Mat scale = scale_raw.isContinuous() ? scale_raw : scale_raw.clone();
        Mat bias = (has_bias && !bias_raw->isContinuous()) ? bias_raw->clone()
                 : (has_bias ? *bias_raw : Mat());

        const bool need_stats_out = outputs.size() >= 2;
        Mat mean_buf, inv_std_buf;
        if (need_stats_out)
        {
            mean_buf = outputs[1];
            inv_std_buf = outputs.size() >= 3 ? outputs[2] : Mat(mean_buf.shape(), mean_buf.type());
            fastNormMeanInvStdDev(input, mean_buf, inv_std_buf, epsilon, static_cast<size_t>(axis_));
        }

        const bool outer_bcast_only = isOuterBroadcastOnly(w_shape, x_ndims, axis_) &&
                                      (!has_bias || isOuterBroadcastOnly(b_shape, x_ndims, axis_));
        if (outer_bcast_only)
        {
            Mat scale_inner = isExactInnerMatch(w_shape, x_shape, axis_)
                ? scale
                : expandInnerParam(scale, x_shape, axis_);
            if (has_bias)
            {
                Mat bias_inner = isExactInnerMatch(b_shape, x_shape, axis_)
                    ? bias
                    : expandInnerParam(bias, x_shape, axis_);
                fastNorm(input, scale_inner, bias_inner, output, epsilon, static_cast<size_t>(axis_));
            }
            else
            {
                fastNorm(input, scale_inner, output, epsilon, static_cast<size_t>(axis_));
            }
        }
        else
        {
            if (!need_stats_out)
            {
                MatShape stat_shape = x_shape;
                for (int d = axis_; d < x_ndims; ++d)
                    stat_shape[d] = 1;
                mean_buf.create(stat_shape, type);
                inv_std_buf.create(stat_shape, type);
                fastNormMeanInvStdDev(input, mean_buf, inv_std_buf, epsilon, static_cast<size_t>(axis_));
            }
            CV_Assert(output.isContinuous());
            applyBroadcastAffine(input, mean_buf, inv_std_buf, scale,
                                 has_bias ? &bias : nullptr, output, axis_);
        }
    }
};

Ptr<LayerNorm2Layer> LayerNorm2Layer::create(const LayerParams& params)
{
    return makePtr<LayerNorm2LayerImpl>(params);
}

}
}
