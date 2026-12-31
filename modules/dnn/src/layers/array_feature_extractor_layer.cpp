// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "../precomp.hpp"
#include "layers_common.hpp"

namespace cv {
namespace dnn {

/*
    ArrayFeatureExtractor layer, as defined in the ONNX-ML specification:
    https://onnx.ai/onnx/operators/onnx_aionnxml_ArrayFeatureExtractor.html

    Opset 1 is covered. The indices (input 1, any shape) are flattened and select elements
    on the last axis of X (input 0). The output shape is the shape of X with the last axis
    replaced by the number of indices; a 1D X gives [1, number of indices]. This matches
    the ONNX reference implementation and ONNX Runtime. Negative indices count from the end,
    as in Gather.
*/

static MatShape getOutShape(const MatShape& xShape, int nindices)
{
    CV_CheckGE(xShape.dims, 1, "ArrayFeatureExtractor: X must have at least one dimension");
    if (xShape.dims == 1)
        return MatShape({1, nindices});
    MatShape outShape = xShape;
    outShape[outShape.dims - 1] = nindices;
    return outShape;
}

template <typename T, typename IndexT>
static void extract(const Mat& X, const Mat& ind, Mat& Y)
{
    // the length of the last axis and the number of rows before it
    const int64_t D = X.size[X.dims - 1];
    const size_t nrows = D > 0 ? X.total() / (size_t)D : 0;
    const int nindices = (int)ind.total();
    const IndexT* idx = ind.ptr<IndexT>();

    // check all indices before the copy, so that no output is written for a bad index
    for (int j = 0; j < nindices; j++)
    {
        const int64_t k = (int64_t)idx[j];
        if (k < -D || k >= D)
            CV_Error_(Error::StsOutOfRange, ("ArrayFeatureExtractor: index %lld is out of range for an axis of %lld elements",
                                             (long long)k, (long long)D));
    }

    const T* src = X.ptr<T>();
    T* dst = Y.ptr<T>();
    parallel_for_(Range(0, (int)nrows), [&](const Range& r) {
        for (int i = r.start; i < r.end; i++)
        {
            const T* srcrow = src + (size_t)i * (size_t)D;
            T* dstrow = dst + (size_t)i * nindices;
            for (int j = 0; j < nindices; j++)
            {
                const int64_t k = (int64_t)idx[j];
                dstrow[j] = srcrow[k < 0 ? k + D : k];
            }
        }
    }, (double)nrows * nindices / 65536);
}

// The copy does not depend on the element type, only on its size
template <typename IndexT>
static void extractByElemSize(const Mat& X, const Mat& ind, Mat& Y)
{
    switch (X.elemSize())
    {
    case 1: extract<uint8_t, IndexT>(X, ind, Y); break;
    case 2: extract<uint16_t, IndexT>(X, ind, Y); break;
    case 4: extract<uint32_t, IndexT>(X, ind, Y); break;
    case 8: extract<uint64_t, IndexT>(X, ind, Y); break;
    default: CV_Error_(Error::StsNotImplemented, ("ArrayFeatureExtractor: unsupported element size %d", (int)X.elemSize()));
    }
}

class ArrayFeatureExtractorLayerImpl CV_FINAL : public ArrayFeatureExtractorLayer
{
public:
    ArrayFeatureExtractorLayerImpl(const LayerParams& params)
    {
        setParamsFrom(params);
    }

    bool supportBackend(int backendId) CV_OVERRIDE
    {
        return backendId == DNN_BACKEND_OPENCV;
    }

    bool getMemoryShapes(const std::vector<MatShape>& inputs, int,
                         std::vector<MatShape>& outputs,
                         std::vector<MatShape>&) const CV_OVERRIDE
    {
        CV_CheckEQ(inputs.size(), (size_t)2, "ArrayFeatureExtractor: two inputs are required");
        outputs.assign(1, getOutShape(inputs[0], (int)inputs[1].total()));
        return false;
    }

    void getTypes(const std::vector<MatType>& inputs, const int requiredOutputs,
                  const int requiredInternals, std::vector<MatType>& outputs,
                  std::vector<MatType>& internals) const CV_OVERRIDE
    {
        CV_CheckEQ(inputs.size(), (size_t)2, "ArrayFeatureExtractor: two inputs are required");
        int indType = inputs[1];
        CV_CheckType(indType, indType == CV_32S || indType == CV_64S,
                     "ArrayFeatureExtractor: the indices must be int32 or int64");
        outputs.assign(requiredOutputs, inputs[0]);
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
        CV_Assert(inputs.size() == 2 && outputs.size() == 1);

        const Mat& X = inputs[0];
        const Mat& ind = inputs[1];
        Mat& Y = outputs[0];

        const int nindices = (int)ind.total();
        CV_Assert(Y.type() == X.type() && Y.shape() == getOutShape(X.shape(), nindices));
        if (nindices == 0)
            return;  // an empty selection gives an empty output, e.g. [2, 0] for a [2, 2] X
        CV_Assert(X.isContinuous() && ind.isContinuous() && Y.isContinuous());

        if (ind.depth() == CV_32S)
            extractByElemSize<int32_t>(X, ind, Y);
        else
            extractByElemSize<int64_t>(X, ind, Y);
    }
};

Ptr<ArrayFeatureExtractorLayer> ArrayFeatureExtractorLayer::create(const LayerParams& params)
{
    return makePtr<ArrayFeatureExtractorLayerImpl>(params);
}

}} // namespace cv::dnn
