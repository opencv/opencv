// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "test_precomp.hpp"
#include <opencv2/dnn/all_layers.hpp>

namespace opencv_test { namespace {

// 3x3, pad 1 convolution of NCHWc8 data, one multiply-add at a time.
static Mat conv3x3Reference(const Mat& inp, const Mat& weights, const Mat& bias, int stride, const MatShape& outShape)
{
    const MatShape inShape = inp.shape();
    const int N = inShape[0], C1 = inShape[1], H = inShape[2], W = inShape[3], C0 = inShape[4];
    const int K1 = outShape[1], Ho = outShape[2], Wo = outShape[3];
    const int K = weights.size[0], C = weights.size[1];
    Mat out(outShape, CV_32F, Scalar::all(0));
    for (int n = 0; n < N; n++)
        for (int k = 0; k < K; k++)
            for (int y = 0; y < Ho; y++)
                for (int x = 0; x < Wo; x++)
                {
                    float sum = bias.at<float>(k);
                    for (int c = 0; c < C; c++)
                        for (int ky = 0; ky < 3; ky++)
                            for (int kx = 0; kx < 3; kx++)
                            {
                                const int iy = y * stride + ky - 1, ix = x * stride + kx - 1;
                                if (iy < 0 || iy >= H || ix < 0 || ix >= W)
                                    continue;
                                const int w[] = {k, c, ky, kx};
                                sum += weights.at<float>(w) *
                                       inp.ptr<float>()[((n * C1 + c / C0) * H * W + iy * W + ix) * C0 + c % C0];
                            }
                    out.ptr<float>()[((n * K1 + k / C0) * Ho * Wo + y * Wo + x) * C0 + k % C0] = sum;
                }
    return out;
}

// Bias and multipliers have one value per output channel, so the last 8-channel block
// has fewer than 8 of them when the number of channels is not a multiple of 8.
typedef testing::TestWithParam<tuple<int, int, int, bool> > Test_Conv2Int8_1D;
TEST_P(Test_Conv2Int8_1D, OutputBlocks)
{
    const int K = get<0>(GetParam()), ksize = get<1>(GetParam()), W = get<2>(GetParam());
    const bool depthwise = get<3>(GetParam());
    const int N = 2, C = depthwise ? K : 5, Cg = depthwise ? 1 : C, C0 = 8, outZp = 3;
    const int C1 = divUp(C, C0), K1 = divUp(K, C0), Wo = W - ksize + 1;

    Mat weights({K, Cg, ksize}, CV_8S), inp(MatShape({N, C1, W, C0}, DATA_LAYOUT_BLOCK, C), CV_8S);
    // Exactly K elements, without the padding of cv::fastMalloc(), so that ASan sees any read past the end.
    std::vector<int> bias(K);
    std::vector<float> multiplier(K);
    RNG& rng = theRNG();
    rng.fill(weights, RNG::UNIFORM, -128, 128);
    rng.fill(inp, RNG::UNIFORM, -128, 128);
    for (int k = 0; k < K; k++)
    {
        bias[k] = rng.uniform(-5000, 5000);
        multiplier[k] = 1.f / (128 << (k % 3));
    }

    cv::dnn::Conv2Int8Params params;
    params.ngroups = depthwise ? K : 1;
    params.output_zp = outZp;
    params.weights = weights;
    params.bias = Mat(1, K, CV_32S, bias.data());
    params.outputMultiplier = Mat(1, K, CV_32F, multiplier.data());
    Ptr<cv::dnn::Conv2Int8Layer> layer = cv::dnn::Conv2Int8Layer::create(params);
    std::vector<Mat> inputs(1, inp), outputs, internals;
    layer->forward(inputs, outputs, internals);
    ASSERT_EQ(outputs.size(), 1u);
    ASSERT_EQ(outputs[0].shape(), MatShape({N, K1, Wo, C0}, DATA_LAYOUT_BLOCK, K));

    for (int n = 0; n < N; n++)
        for (int k = 0; k < K; k++)
            for (int x = 0; x < Wo; x++)
            {
                int sum = bias[k];
                for (int c = 0; c < Cg; c++)
                    for (int i = 0; i < ksize; i++)
                    {
                        const int ic = depthwise ? k : c;
                        sum += weights.at<schar>(k, c, i) *
                               inp.ptr<schar>()[((n * C1 + ic / C0) * W + x + i) * C0 + ic % C0];
                    }
                EXPECT_EQ((int)saturate_cast<schar>(sum * multiplier[k] + outZp),
                          (int)outputs[0].ptr<schar>()[((n * K1 + k / C0) * Wo + x) * C0 + k % C0])
                    << "n=" << n << " k=" << k << " x=" << x;
            }
}
INSTANTIATE_TEST_CASE_P(/**/, Test_Conv2Int8_1D, Combine(
    Values(1, 3, 8, 12),
    Values(1, 3),
    Values(5, 23),
    testing::Bool()));

// Each case breaks one requirement: the type, the number of values or continuity.
TEST(Test_Conv2Int8, InvalidBiasOrMultiplier)
{
    const int K = 8;
    const Mat inp(MatShape({1, 1, 4, 8}, DATA_LAYOUT_BLOCK, 1), CV_8S, Scalar(1));
    const Mat bias(1, K, CV_32S, Scalar(0)), multiplier(1, K, CV_32F, Scalar(1));
    const struct { Mat bias, multiplier; const char* message; } cases[] = {
        {Mat(1, K, CV_32F, Scalar(0)), multiplier, "bias must be int32"},
        {bias.colRange(0, K - 1), multiplier, "bias must have a value for each output channel"},
        {Mat(K, 2, CV_32S, Scalar(0)).col(0), multiplier, "isContinuous()"},
        {bias, Mat(1, K, CV_32S, Scalar(1)), "output multiplier must be float32"},
        {bias, multiplier.colRange(0, K - 1), "output multiplier must have a value for each output channel"},
        {bias, Mat(K, 2, CV_32F, Scalar(1)).col(0), "isContinuous()"},
    };
    for (const auto& c : cases)
    {
        cv::dnn::Conv2Int8Params params;
        params.weights = Mat({K, 1, 1}, CV_8S, Scalar(1));
        params.bias = c.bias;
        params.outputMultiplier = c.multiplier;
        Ptr<cv::dnn::Conv2Int8Layer> layer = cv::dnn::Conv2Int8Layer::create(params);
        std::vector<Mat> inputs(1, inp), outputs, internals;
        CV_TEST_EXPECT_EXCEPTION_MESSAGE(layer->forward(inputs, outputs, internals), c.message);
    }
}

// Output channel counts give no, one or several pairs of 8-channel blocks,
// with and without an odd or a partial block left over.
typedef testing::TestWithParam<tuple<int, int, int> > Test_Conv2_3x3;
TEST_P(Test_Conv2_3x3, OutputBlocks)
{
    const int C = get<0>(GetParam()), K = get<1>(GetParam()), stride = get<2>(GetParam());
    const int N = 2, H = 9, W = 23, C0 = 8;
    const int C1 = divUp(C, C0), K1 = divUp(K, C0), Ho = (H - 1) / stride + 1, Wo = (W - 1) / stride + 1;

    LayerParams lp;
    const int strides[] = {stride, stride}, pads[] = {1, 1, 1, 1};
    lp.set("stride", DictValue::arrayInt(strides, 2));
    lp.set("pad", DictValue::arrayInt(pads, 4));
    Ptr<cv::dnn::Conv2Layer> layer = cv::dnn::Conv2Layer::create(lp);
    Net net;
    layer->netimpl = net.getImpl();

    Mat weights({K, C, 3, 3}, CV_32F), bias({K}, CV_32F);
    Mat inp(MatShape({N, C1, H, W, C0}, DATA_LAYOUT_BLOCK, C), CV_32F);
    RNG& rng = theRNG();
    rng.fill(weights, RNG::UNIFORM, -1.f, 1.f);
    rng.fill(bias, RNG::UNIFORM, -1.f, 1.f);
    rng.fill(inp, RNG::UNIFORM, -1.f, 1.f);
    // Lanes past the last channel are zero, as the layout transform leaves them.
    for (int c = C; c < C1 * C0; c++)
        for (int n = 0; n < N; n++)
            for (int p = 0; p < H * W; p++)
                inp.ptr<float>()[((n * C1 + c / C0) * H * W + p) * C0 + c % C0] = 0.f;
    layer->setWeights(weights, bias, C0, CV_32F);

    std::vector<Mat> inputs(1, inp), outputs, internals;
    layer->forward(inputs, outputs, internals);
    ASSERT_EQ(outputs.size(), 1u);
    const Mat ref = conv3x3Reference(inp, weights, bias, stride, MatShape({N, K1, Ho, Wo, C0}, DATA_LAYOUT_BLOCK, K));
    normAssert(ref, outputs[0], "", 1e-4, 1e-3);
}
INSTANTIATE_TEST_CASE_P(/**/, Test_Conv2_3x3, Combine(
    Values(3, 28),
    Values(6, 8, 16, 24, 28, 32, 56),
    Values(1, 2)));

}}  // namespace
