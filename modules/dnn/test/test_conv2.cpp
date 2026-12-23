// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "test_precomp.hpp"
#include <opencv2/dnn/all_layers.hpp>
#include "../src/adjacency_graph.hpp"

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

// Half activations through Conv2: the 1x1 stride-1 case runs the FP16 kernel on CPUs with NEON FP16,
// every other case, and every other CPU, widens to FP32 and narrows the result. Both agree with the
// FP32 layer fed the same half-rounded input and weights. The budget is the half rounding of the
// output (2^-11 relative, so up to 4e-3 at the |y| ~ 8..16 these sums reach) plus the half partial
// sums over up to 32 input channels. Measured on Neoverse-V2: mean 2.5e-3, max 1.8e-2.
typedef testing::TestWithParam<tuple<int, int, int, int> > Test_Conv2_Half;
TEST_P(Test_Conv2_Half, MatchesFloat)
{
    const int C = get<0>(GetParam()), K = get<1>(GetParam()), groups = get<2>(GetParam()), ksize = get<3>(GetParam());
    const int N = 2, H = 5, W = 13, C0 = 8, Cg = C / groups;
    const int C1 = divUp(C, C0), K1 = divUp(K, C0);

    LayerParams lp;
    const int pads[] = {ksize / 2, ksize / 2, ksize / 2, ksize / 2};
    lp.set("pad", DictValue::arrayInt(pads, 4));
    lp.set("group", groups);
    Ptr<cv::dnn::Conv2Layer> layer = cv::dnn::Conv2Layer::create(lp);
    Net net;
    layer->netimpl = net.getImpl();

    Mat weights({K, Cg, ksize, ksize}, CV_32F), bias({K}, CV_32F);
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
    // Round the data to half, so that the FP32 reference sees what the half kernel sees.
    Mat inpHalf, weightsHalf;
    // fit() first, so that the half tensor keeps the block layout
    inpHalf.fit(inp.shape(), CV_16F);
    inp.convertTo(inpHalf, CV_16F);
    inpHalf.convertTo(inp, CV_32F);
    weights.convertTo(weightsHalf, CV_16F);
    weightsHalf.convertTo(weights, CV_32F);
    layer->setWeights(weights, bias, C0, CV_32F);

    std::vector<Mat> inputs(1, inp), outputs, internals;
    layer->forward(inputs, outputs, internals);
    ASSERT_EQ(outputs.size(), 1u);
    const Mat ref = outputs[0].clone();

    inputs[0] = inpHalf;
    std::vector<Mat> halfOutputs;
    layer->forward(inputs, halfOutputs, internals);
    ASSERT_EQ(halfOutputs.size(), 1u);
    ASSERT_EQ(halfOutputs[0].type(), CV_16F);
    ASSERT_EQ(halfOutputs[0].total(), (size_t)N * K1 * H * W * C0);
    Mat out32;
    halfOutputs[0].convertTo(out32, CV_32F);
    normAssert(ref, out32, "", 4e-3, 5e-2);
}
INSTANTIATE_TEST_CASE_P(/**/, Test_Conv2_Half, Combine(
    Values(3, 16, 64, 130),
    Values(6, 8, 24, 40),
    Values(1),
    Values(1, 3)));
// Grouped 1x1, with a group that starts inside a channel block (Cg = 4) and one that spans blocks (Cg = 12).
INSTANTIATE_TEST_CASE_P(Grouped, Test_Conv2_Half, Values(
    make_tuple(16, 16, 4, 1),
    make_tuple(24, 24, 2, 1),
    make_tuple(16, 16, 2, 3)));

// The fallback to the FP32 kernel keeps its buffers between calls.
TEST(Test_Conv2_Half_Fallback, ShapeChanges)
{
    const int C = 16, K = 8, C0 = 8;
    LayerParams lp;
    Ptr<cv::dnn::Conv2Layer> layer = cv::dnn::Conv2Layer::create(lp);
    Net net;
    layer->netimpl = net.getImpl();

    Mat weights({K, C, 3, 3}, CV_32F), bias({K}, CV_32F);
    RNG& rng = theRNG();
    rng.fill(weights, RNG::UNIFORM, -0.1f, 0.1f);
    rng.fill(bias, RNG::UNIFORM, -1.f, 1.f);
    layer->setWeights(weights, bias, C0, CV_32F);

    const int sizes[] = {16, 5, 9, 21};
    for (int size : sizes)
    {
        SCOPED_TRACE(size);
        Mat inp(MatShape({1, C / C0, size, size, C0}, DATA_LAYOUT_BLOCK, C), CV_32F);
        rng.fill(inp, RNG::UNIFORM, -1.f, 1.f);
        Mat inpHalf;
        inpHalf.fit(inp.shape(), CV_16F);
        inp.convertTo(inpHalf, CV_16F);
        inpHalf.convertTo(inp, CV_32F);

        std::vector<Mat> inputs(1, inp), outputs, halfOutputs, internals;
        layer->forward(inputs, outputs, internals);
        inputs[0] = inpHalf;
        layer->forward(inputs, halfOutputs, internals);
        Mat out32;
        halfOutputs[0].convertTo(out32, CV_32F);
        normAssert(outputs[0], out32, "", 4e-3, 2e-2);
    }
}

// Large values that cancel: the FP32 result is small, but half products or partial sums overflow.
typedef testing::TestWithParam<float> Test_Conv2_Half_Overflow;
TEST_P(Test_Conv2_Half_Overflow, CancellingSums)
{
    const float value = GetParam();
    const int C = 40, K = 8, H = 5, W = 13, C0 = 8;

    LayerParams lp;
    Ptr<cv::dnn::Conv2Layer> layer = cv::dnn::Conv2Layer::create(lp);
    Net net;
    layer->netimpl = net.getImpl();

    // Per output channel: 16 products of value^2, 16 of -value^2, then 8 of 1.
    Mat weights({K, C, 1, 1}, CV_32F, Scalar(1.f / value)), bias({K}, CV_32F, Scalar(0));
    for (int k = 0; k < K; k++)
        for (int c = 0; c < 32; c++)
            weights.ptr<float>(k)[c] = c < 16 ? value : -value;
    Mat inp(MatShape({1, C / C0, H, W, C0}, DATA_LAYOUT_BLOCK, C), CV_32F, Scalar(value));
    Mat inpHalf;
    inpHalf.fit(inp.shape(), CV_16F);
    inp.convertTo(inpHalf, CV_16F);
    layer->setWeights(weights, bias, C0, CV_32F);

    std::vector<Mat> inputs(1, inpHalf), outputs, internals;
    layer->forward(inputs, outputs, internals);
    ASSERT_EQ(outputs.size(), 1u);
    ASSERT_EQ(outputs[0].type(), CV_16F);
    Mat out32;
    outputs[0].convertTo(out32, CV_32F);
    EXPECT_EQ(0, cvtest::norm(out32, Mat(out32.dims, out32.size.p, CV_32F, Scalar(8)), NORM_INF));
}
// 64: each product fits in half, the sum of 16 does not. 512: one product does not.
INSTANTIATE_TEST_CASE_P(/**/, Test_Conv2_Half_Overflow, Values(64.f, 512.f));

// Weights that are Inf in half must not reach the half kernel: the FP32 sum of the products is finite.
TEST(Test_Conv2_Half_Fallback, LargeWeights)
{
    const int C = 8, K = 8, H = 5, W = 13, C0 = 8;
    LayerParams lp;
    Ptr<cv::dnn::Conv2Layer> layer = cv::dnn::Conv2Layer::create(lp);
    Net net;
    layer->netimpl = net.getImpl();

    Mat weights({K, C, 1, 1}, CV_32F, Scalar(131072)), bias({K}, CV_32F, Scalar(0));
    Mat inp(MatShape({1, C / C0, H, W, C0}, DATA_LAYOUT_BLOCK, C), CV_32F, Scalar(1. / 1024));
    Mat inpHalf;
    inpHalf.fit(inp.shape(), CV_16F);
    inp.convertTo(inpHalf, CV_16F);
    layer->setWeights(weights, bias, C0, CV_32F);

    std::vector<Mat> inputs(1, inpHalf), outputs, internals;
    layer->forward(inputs, outputs, internals);
    ASSERT_EQ(outputs.size(), 1u);
    Mat out32;
    outputs[0].convertTo(out32, CV_32F);
    EXPECT_EQ(0, cvtest::norm(out32, Mat(out32.dims, out32.size.p, CV_32F, Scalar(1024)), NORM_INF));
}

// Scale, bias, residual and Clip fused into the layer: Clip(x*2 + 0.5 + residual, 0, 6).
typedef testing::TestWithParam<int> Test_Conv2_Half_Fused;
TEST_P(Test_Conv2_Half_Fused, ScaleResidualClip)
{
    using cv::dnn::FusionEltwiseOp;
    const int ksize = GetParam(), C = 16, K = 8, H = 5, W = 13, C0 = 8;

    LayerParams lp;
    const int pads[] = {ksize / 2, ksize / 2, ksize / 2, ksize / 2};
    lp.set("pad", DictValue::arrayInt(pads, 4));
    Ptr<cv::dnn::Conv2Layer> layer = cv::dnn::Conv2Layer::create(lp);
    Net net;
    layer->netimpl = net.getImpl();

    Mat weights({K, C, ksize, ksize}, CV_32F), bias({K}, CV_32F);
    RNG& rng = theRNG();
    rng.fill(weights, RNG::UNIFORM, -0.5f, 0.5f);
    rng.fill(bias, RNG::UNIFORM, -1.f, 1.f);
    layer->setWeights(weights, bias, C0, CV_32F);

    cv::dnn::AdjacencyGraphBuilder builder;
    const int in = builder.internNode(FusionEltwiseOp::INPUT, {});
    const int two = builder.internNode(FusionEltwiseOp::CONST, {}, 2.f);
    const int scaled = builder.internNode(FusionEltwiseOp::MUL, {in, two});
    const int half = builder.internNode(FusionEltwiseOp::CONST, {}, 0.5f);
    const int shifted = builder.internNode(FusionEltwiseOp::ADD, {scaled, half});
    const int residual = builder.internNode(FusionEltwiseOp::TENSOR, {}, 0.f, 0.f, 0);
    const int sum = builder.internNode(FusionEltwiseOp::ADD, {shifted, residual});
    const int clip = builder.internNode(FusionEltwiseOp::CLAMP, {sum}, 0.f, 6.f);
    Ptr<cv::dnn::AdjacencyGraph> expr = cv::dnn::fusion::extract(
        builder.graph(), clip, std::vector<Mat>(), std::vector<uchar>(), std::vector<cv::dnn::Arg>(1, cv::dnn::Arg(1)));
    ASSERT_TRUE(expr);
    const cv::dnn::FusionOps* ops = cv::dnn::fusionOpsFor(layer.get());
    ASSERT_TRUE(ops && ops->absorb);
    ASSERT_TRUE(ops->absorb(layer.get(), expr));

    Mat inp(MatShape({1, C / C0, H, W, C0}, DATA_LAYOUT_BLOCK, C), CV_32F);
    Mat res(MatShape({1, K / C0, H, W, C0}, DATA_LAYOUT_BLOCK, K), CV_32F);
    rng.fill(inp, RNG::UNIFORM, -1.f, 1.f);
    rng.fill(res, RNG::UNIFORM, -1.f, 1.f);
    std::vector<Mat> halves(2);
    Mat* tensors[] = {&inp, &res};
    for (int i = 0; i < 2; i++)
    {
        halves[i].fit(tensors[i]->shape(), CV_16F);
        tensors[i]->convertTo(halves[i], CV_16F);
        halves[i].convertTo(*tensors[i], CV_32F);
    }

    std::vector<Mat> inputs = {inp, res}, outputs, halfOutputs, internals;
    layer->forward(inputs, outputs, internals);
    layer->forward(halves, halfOutputs, internals);
    ASSERT_EQ(halfOutputs[0].type(), CV_16F);
    Mat out32;
    halfOutputs[0].convertTo(out32, CV_32F);
    normAssert(outputs[0], out32, "", 4e-3, 2e-2);
}
INSTANTIATE_TEST_CASE_P(/**/, Test_Conv2_Half_Fused, Values(1, 3));

}}  // namespace
