// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "../precomp.hpp"
#include "layers_common.hpp"
#include "cpu_kernels/fast_gemm.hpp"
#include "cpu_kernels/recurrent_activations.hpp"
#include "cpu_kernels/softmax.hpp"

namespace cv {
namespace dnn {

/*
    LinearClassifier and LinearRegressor layers, as defined in the ONNX-ML specification:
    https://onnx.ai/onnx/operators/onnx_aionnxml_LinearClassifier.html
    https://onnx.ai/onnx/operators/onnx_aionnxml_LinearRegressor.html

    Opset 1 is covered. The input X is [N, C] (float, double, int32 or int64); a 1D X is one
    sample and gives the same output as [1, C], as in ONNX Runtime. Both layers
    compute scores = X * coefficients^T + intercepts in float, as ONNX Runtime does; the
    coefficients are stored as [E, C], one row per class or target.

    Cases where ONNX Runtime and the ONNX reference implementation give different results
    are rejected with an error:
    - LinearClassifier with one score per sample (binary classifiers stored as one row of
      coefficients); converters such as skl2onnx store binary classifiers as two rows;
    - post_transform PROBIT and SOFTMAX_ZERO for LinearClassifier;
    - any post_transform other than NONE for LinearRegressor (the reference supports only NONE).
*/

// elements per parallel_for_ stripe
static const double PARALLEL_GRANULARITY = 65536;

static const char* const ONE_ROW_ERROR =
    "LinearClassifier: one score per sample (one row of coefficients) is not supported";

// Reads an optional float array attribute; an absent attribute gives an empty vector
static std::vector<float> getFloats(const LayerParams& params, const std::string& name)
{
    std::vector<float> values;
    if (params.has(name))
    {
        const DictValue& v = params.get(name);
        values.resize(v.size());
        for (int i = 0; i < v.size(); i++)
            values[i] = (float)v.getRealValue(i);
    }
    return values;
}

// X is [N, C] or [C], which is one sample
static int getNumSamples(const MatShape& x)
{
    return x.dims == 1 ? 1 : x[0];
}

// The buffer for X converted to float. The input type is not known when the shapes are computed,
// so it is also requested for a float X. The engine does not accept empty internal buffers.
static void getInternalShapes(const MatShape& x, std::vector<MatShape>& internals)
{
    internals.clear();
    if (x.total() > 0)
        internals.push_back(x);
}

// scores = X * W^T, where X is [N, C] or [C] and W is [E, C]; a non-float X is converted to internals[0]
static void computeScores(const Mat& X, const std::vector<float>& coefficients, int E,
                          std::vector<Mat>& internals, Mat& scores)
{
    const int N = getNumSamples(X.shape()), C = X.size[X.dims - 1];
    Mat Xf = X;
    if (X.depth() != CV_32F)
    {
        CV_Assert(internals.size() == 1);
        X.convertTo(internals[0], CV_32F);
        Xf = internals[0];
    }
    FastGemmOpt opt;
    opt.init();
    fastGemm(false, true, N, C, E, C, 1.f, Xf.ptr<float>(), C, 1,
             coefficients.data(), C, 1, 0.f, scores.ptr<float>(), E, opt);
}

class LinearClassifierLayerImpl CV_FINAL : public LinearClassifierLayer
{
public:
    enum PostTransform { NONE, LOGISTIC, SOFTMAX };

    LinearClassifierLayerImpl(const LayerParams& params)
    {
        setParamsFrom(params);
        // string class labels are rejected by the ONNX importer, so only integer labels come here
        CV_Assert(params.has("classlabels_ints"));
        const DictValue& labels = params.get("classlabels_ints");
        for (int i = 0; i < labels.size(); i++)
            classLabels.push_back(labels.get<int64>(i));
        coefficients = getFloats(params, "coefficients");
        intercepts = getFloats(params, "intercepts");

        const int E = (int)classLabels.size();
        CV_CheckGE(E, 2, "LinearClassifier: at least two class labels are required");
        CV_CheckFalse(coefficients.empty(), "LinearClassifier: coefficients are required");
        // A binary classifier with one row of coefficients is valid but not supported. If its number of
        // features is even and it has no intercept, it is detected later, in getMemoryShapes()
        if (E == 2 && (intercepts.size() == 1 || coefficients.size() % 2 != 0))
            CV_Error(Error::StsNotImplemented, ONE_ROW_ERROR);
        CV_CheckEQ(coefficients.size() % E, (size_t)0, "LinearClassifier: the number of coefficients must be a multiple of the number of classes");
        numFeatures = (int)(coefficients.size() / E);
        if (intercepts.empty())
            intercepts.assign(E, 0.f);  // the attribute is optional
        CV_CheckEQ(intercepts.size(), (size_t)E, "LinearClassifier: there must be one intercept per class");

        const std::string pt = params.get<std::string>("post_transform", "NONE");
        if (pt == "NONE")
            postTransform = NONE;
        else if (pt == "LOGISTIC")
            postTransform = LOGISTIC;
        else if (pt == "SOFTMAX")
            postTransform = SOFTMAX;
        else
            CV_Error_(Error::StsNotImplemented, ("LinearClassifier: post_transform '%s' is not supported", pt.c_str()));
        // multi_class is ignored, as in ONNX Runtime and the ONNX reference implementation
    }

    bool supportBackend(int backendId) CV_OVERRIDE
    {
        return backendId == DNN_BACKEND_OPENCV;
    }

    bool getMemoryShapes(const std::vector<MatShape>& inputs, int,
                         std::vector<MatShape>& outputs,
                         std::vector<MatShape>& internals) const CV_OVERRIDE
    {
        CV_CheckEQ(inputs.size(), (size_t)1, "LinearClassifier: one input is required");
        const MatShape& x = inputs[0];
        CV_Check(x.dims, x.dims == 1 || x.dims == 2, "LinearClassifier: the input must be [N, C] or [C]");
        const int C = x[x.dims - 1];
        // a binary classifier with one row of coefficients gives one score per sample;
        // ONNX Runtime and the ONNX reference implementation compute its scores differently
        if ((int64_t)coefficients.size() == (int64_t)C)
            CV_Error(Error::StsNotImplemented, ONE_ROW_ERROR);
        CV_CheckEQ(C, numFeatures, "LinearClassifier: the number of input features does not match the coefficients");
        const int N = getNumSamples(x);
        outputs.assign(1, MatShape({N}));                                // Y: labels
        outputs.push_back(MatShape({N, (int)classLabels.size()}));       // Z: scores
        getInternalShapes(x, internals);
        return false;
    }

    void getTypes(const std::vector<MatType>& inputs, const int /*requiredOutputs*/,
                  const int requiredInternals, std::vector<MatType>& outputs,
                  std::vector<MatType>& internals) const CV_OVERRIDE
    {
        CV_CheckEQ(inputs.size(), (size_t)1, "LinearClassifier: one input is required");
        const int t = inputs[0];
        CV_CheckType(t, t == CV_32F || t == CV_64F || t == CV_32S || t == CV_64S,
                     "LinearClassifier: the input must be float, double, int32 or int64");
        outputs.assign(1, MatType(CV_64S));
        outputs.push_back(MatType(CV_32F));
        internals.assign(requiredInternals, MatType(CV_32F));
    }

    void forward(InputArrayOfArrays inputs_arr, OutputArrayOfArrays outputs_arr,
                 OutputArrayOfArrays internals_arr) CV_OVERRIDE
    {
        CV_TRACE_FUNCTION();
        CV_TRACE_ARG_VALUE(name, "name", name.c_str());

        std::vector<Mat> inputs, outputs, internals;
        inputs_arr.getMatVector(inputs);
        outputs_arr.getMatVector(outputs);
        internals_arr.getMatVector(internals);
        CV_Assert(inputs.size() == 1 && outputs.size() == 2);

        const Mat& X = inputs[0];
        Mat& Y = outputs[0];
        Mat& Z = outputs[1];
        const int N = getNumSamples(X.shape());
        const int E = (int)classLabels.size();
        CV_Assert(Y.type() == CV_64S && Y.total() == (size_t)N);
        CV_Assert(Z.type() == CV_32F && Z.dims == 2 && Z.size[0] == N && Z.size[1] == E);
        if (N == 0)
            return;
        CV_Assert(X.isContinuous() && Y.isContinuous() && Z.isContinuous());

        computeScores(X, coefficients, E, internals, Z);

        const float* b = intercepts.data();
        const int64* labels = classLabels.data();
        parallel_for_(Range(0, N), [&](const Range& r) {
            for (int i = r.start; i < r.end; i++)
            {
                float* z = Z.ptr<float>(i);
                // The label comes from the scores before the post transform and the first maximum
                // wins, as in ONNX Runtime
                int best = 0;
                for (int j = 0; j < E; j++)
                {
                    z[j] += b[j];
                    if (z[j] > z[best])
                        best = j;
                }
                Y.ptr<int64>()[i] = labels[best];
            }
        }, (double)N * E / PARALLEL_GRANULARITY);

        if (postTransform == LOGISTIC)
            recurrent::sigmoid(Z, Z);
        else if (postTransform == SOFTMAX)
            softmax(Z, Z, 1);
    }

private:
    std::vector<int64> classLabels;
    std::vector<float> coefficients;  // [E, C]
    std::vector<float> intercepts;    // [E]
    int numFeatures;
    PostTransform postTransform;
};

class LinearRegressorLayerImpl CV_FINAL : public LinearRegressorLayer
{
public:
    LinearRegressorLayerImpl(const LayerParams& params)
    {
        setParamsFrom(params);
        coefficients = getFloats(params, "coefficients");
        intercepts = getFloats(params, "intercepts");
        numTargets = params.get<int>("targets", 1);

        CV_CheckGE(numTargets, 1, "LinearRegressor: targets must be positive");
        CV_CheckFalse(coefficients.empty(), "LinearRegressor: coefficients are required");
        CV_CheckEQ(coefficients.size() % numTargets, (size_t)0, "LinearRegressor: the number of coefficients must be a multiple of targets");
        numFeatures = (int)(coefficients.size() / numTargets);
        if (intercepts.empty())
            intercepts.assign(numTargets, 0.f);  // the attribute is optional
        CV_CheckEQ(intercepts.size(), (size_t)numTargets, "LinearRegressor: there must be one intercept per target");

        const std::string pt = params.get<std::string>("post_transform", "NONE");
        if (pt != "NONE")
            CV_Error_(Error::StsNotImplemented, ("LinearRegressor: post_transform '%s' is not supported", pt.c_str()));
    }

    bool supportBackend(int backendId) CV_OVERRIDE
    {
        return backendId == DNN_BACKEND_OPENCV;
    }

    bool getMemoryShapes(const std::vector<MatShape>& inputs, int,
                         std::vector<MatShape>& outputs,
                         std::vector<MatShape>& internals) const CV_OVERRIDE
    {
        CV_CheckEQ(inputs.size(), (size_t)1, "LinearRegressor: one input is required");
        const MatShape& x = inputs[0];
        CV_Check(x.dims, x.dims == 1 || x.dims == 2, "LinearRegressor: the input must be [N, C] or [C]");
        CV_CheckEQ(x[x.dims - 1], numFeatures, "LinearRegressor: the number of input features does not match the coefficients");
        outputs.assign(1, MatShape({getNumSamples(x), numTargets}));
        getInternalShapes(x, internals);
        return false;
    }

    void getTypes(const std::vector<MatType>& inputs, const int requiredOutputs,
                  const int requiredInternals, std::vector<MatType>& outputs,
                  std::vector<MatType>& internals) const CV_OVERRIDE
    {
        CV_CheckEQ(inputs.size(), (size_t)1, "LinearRegressor: one input is required");
        const int t = inputs[0];
        CV_CheckType(t, t == CV_32F || t == CV_64F || t == CV_32S || t == CV_64S,
                     "LinearRegressor: the input must be float, double, int32 or int64");
        outputs.assign(requiredOutputs, MatType(CV_32F));
        internals.assign(requiredInternals, MatType(CV_32F));
    }

    void forward(InputArrayOfArrays inputs_arr, OutputArrayOfArrays outputs_arr,
                 OutputArrayOfArrays internals_arr) CV_OVERRIDE
    {
        CV_TRACE_FUNCTION();
        CV_TRACE_ARG_VALUE(name, "name", name.c_str());

        std::vector<Mat> inputs, outputs, internals;
        inputs_arr.getMatVector(inputs);
        outputs_arr.getMatVector(outputs);
        internals_arr.getMatVector(internals);
        CV_Assert(inputs.size() == 1 && outputs.size() == 1);

        const Mat& X = inputs[0];
        Mat& Y = outputs[0];
        const int N = getNumSamples(X.shape());
        CV_Assert(Y.type() == CV_32F && Y.dims == 2 && Y.size[0] == N && Y.size[1] == numTargets);
        if (N == 0)
            return;
        CV_Assert(X.isContinuous() && Y.isContinuous());

        computeScores(X, coefficients, numTargets, internals, Y);

        const float* b = intercepts.data();
        const int E = numTargets;
        parallel_for_(Range(0, N), [&](const Range& r) {
            for (int i = r.start; i < r.end; i++)
            {
                float* y = Y.ptr<float>(i);
                for (int j = 0; j < E; j++)
                    y[j] += b[j];
            }
        }, (double)N * E / PARALLEL_GRANULARITY);
    }

private:
    std::vector<float> coefficients;  // [targets, C]
    std::vector<float> intercepts;    // [targets]
    int numFeatures;
    int numTargets;
};

Ptr<LinearClassifierLayer> LinearClassifierLayer::create(const LayerParams& params)
{
    return makePtr<LinearClassifierLayerImpl>(params);
}

Ptr<LinearRegressorLayer> LinearRegressorLayer::create(const LayerParams& params)
{
    return makePtr<LinearRegressorLayerImpl>(params);
}

}} // namespace cv::dnn
