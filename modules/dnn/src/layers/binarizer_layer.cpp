// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "../precomp.hpp"
#include "layers_common.hpp"

namespace cv {
namespace dnn {

/*
    Binarizer layer, as defined in the ONNX-ML specification:
    https://onnx.ai/onnx/operators/onnx_aionnxml_Binarizer.html

    Opset 1 is covered. y = x > threshold ? 1 : 0, element-wise; the output has the type
    and the shape of the input. As in the ONNX reference implementation, the comparison
    is done in double, and NaN gives 0.
*/

// elements per parallel_for_ stripe
static const double PARALLEL_GRANULARITY = 65536;

template <typename T>
static void binarize(const T* src, T* dst, size_t count, double threshold)
{
    parallel_for_(Range(0, (int)count), [&](const Range& r) {
        for (int i = r.start; i < r.end; i++)
            dst[i] = (double)src[i] > threshold ? (T)1 : (T)0;
    }, (double)count / PARALLEL_GRANULARITY);
}

class BinarizerLayerImpl CV_FINAL : public BinarizerLayer
{
public:
    BinarizerLayerImpl(const LayerParams& params)
    {
        setParamsFrom(params);
        threshold = params.get<float>("threshold", 0.f);
    }

    bool supportBackend(int backendId) CV_OVERRIDE
    {
        return backendId == DNN_BACKEND_OPENCV;
    }

    bool getMemoryShapes(const std::vector<MatShape>& inputs, int,
                         std::vector<MatShape>& outputs,
                         std::vector<MatShape>&) const CV_OVERRIDE
    {
        CV_CheckEQ(inputs.size(), (size_t)1, "Binarizer: one input is required");
        outputs.assign(1, inputs[0]);
        return true;
    }

    void getTypes(const std::vector<MatType>& inputs, const int requiredOutputs,
                  const int requiredInternals, std::vector<MatType>& outputs,
                  std::vector<MatType>& internals) const CV_OVERRIDE
    {
        CV_CheckEQ(inputs.size(), (size_t)1, "Binarizer: one input is required");
        int t = inputs[0];
        CV_CheckType(t, t == CV_32F || t == CV_64F || t == CV_32S || t == CV_64S,
                     "Binarizer: the input must be float, double, int32 or int64");
        outputs.assign(requiredOutputs, t);
        internals.assign(requiredInternals, MatType(-1));
    }

    void forward(InputArrayOfArrays inputs_arr, OutputArrayOfArrays outputs_arr,
                 OutputArrayOfArrays) CV_OVERRIDE
    {
        CV_TRACE_FUNCTION();
        CV_TRACE_ARG_VALUE(name, "name", name.c_str());

        std::vector<Mat> inputs, outputs;
        inputs_arr.getMatVector(inputs);
        outputs_arr.getMatVector(outputs);
        CV_Assert(inputs.size() == 1 && outputs.size() == 1);

        const Mat& X = inputs[0];
        Mat& Y = outputs[0];
        CV_Assert(X.isContinuous() && Y.isContinuous());
        CV_Assert(Y.type() == X.type() && Y.total() == X.total());

        const size_t total = X.total();
        const double thr = threshold;
        switch (X.depth())
        {
            case CV_32F: binarize(X.ptr<float>(), Y.ptr<float>(), total, thr); break;
            case CV_64F: binarize(X.ptr<double>(), Y.ptr<double>(), total, thr); break;
            case CV_32S: binarize(X.ptr<int32_t>(), Y.ptr<int32_t>(), total, thr); break;
            case CV_64S: binarize(X.ptr<int64_t>(), Y.ptr<int64_t>(), total, thr); break;
            default: CV_Error_(Error::StsNotImplemented, ("Binarizer: unsupported type depth=%d", X.depth()));
        }
    }

private:
    float threshold;
};

Ptr<BinarizerLayer> BinarizerLayer::create(const LayerParams& params)
{
    return makePtr<BinarizerLayerImpl>(params);
}

}} // namespace cv::dnn
