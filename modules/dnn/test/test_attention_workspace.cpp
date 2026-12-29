// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "test_precomp.hpp"
#include <opencv2/core/utils/configuration.private.hpp>
#include <opencv2/dnn/all_layers.hpp>
#include <opencv2/dnn/shape_utils.hpp>
#include "../src/cuda4dnn/primitives/attention_plan.hpp"
#include <cstring>

namespace opencv_test { namespace {

static LayerParams attentionWorkspaceParams(int valueHidden, bool rotary, Mat& weights, Mat& bias)
{
    const int channels = 32;
    int hidden[] = {channels, channels, valueHidden};
    LayerParams params;
    params.set("num_heads", 2);
    params.set("qkv_hidden_sizes", DictValue::arrayInt(hidden, 3));
    params.set("do_rotary", rotary);
    weights.create(channels, 2 * channels + valueHidden, CV_32F);
    bias.create(MatShape{2 * channels + valueHidden}, CV_32F);
    theRNG().fill(weights, RNG::UNIFORM, -.1f, .1f);
    theRNG().fill(bias, RNG::UNIFORM, -.1f, .1f);
    return params;
}

typedef testing::TestWithParam<tuple<bool, bool, bool> > Layer_AttentionWorkspace;

TEST_P(Layer_AttentionWorkspace, memoryPlan)
{
    const bool dynamicWeights = get<0>(GetParam()), hasMask = get<1>(GetParam()), rotary = get<2>(GetParam());
    Mat weights, bias;
    LayerParams params = attentionWorkspaceParams(48, rotary, weights, bias);
    if (!dynamicWeights)
        params.blobs = {weights, bias};
    Ptr<Layer> layer = AttentionLayer::create(params);
    size_t previous = 0;
    for (int seq : {1024, 2048})
    {
        std::vector<MatShape> inputs{MatShape{2, seq, 32}}, outputs, internals;
        if (dynamicWeights)
        {
            inputs.push_back(weights.shape());
            inputs.push_back(bias.shape());
        }
        if (hasMask)
            inputs.push_back(MatShape{seq, seq});
        layer->getMemoryShapes(inputs, 1, outputs, internals);
        ASSERT_EQ(size_t(rotary ? 4 : 3), internals.size());
        size_t elements = 0;
        for (const MatShape& shape : internals)
            elements += total(shape);
        // Linear workspace growth, including QKV and optional RoPE; the mask is applied tile by tile.
        EXPECT_LT(elements, size_t(2 * seq * 128));
        if (previous)
        {
            EXPECT_LE(elements, 2 * previous);
        }
        previous = elements;
    }
}

typedef testing::TestWithParam<bool> Layer_AttentionWorkspaceShapes;

// the same net runs inputs of different lengths one after another
TEST_P(Layer_AttentionWorkspaceShapes, changingInputShape)
{
    const bool rotary = GetParam();
    Mat weights, bias;
    LayerParams params = attentionWorkspaceParams(48, rotary, weights, bias);
    params.blobs = {weights, bias};
    Net net;
    net.addLayerToPrev("attention", "Attention", CV_32F, params);
    for (int seq : {17, 257, 1, 17})
    {
        SCOPED_TRACE(testing::Message() << "sequence=" << seq);
        Mat input(MatShape{2, seq, 32}, CV_32F);
        theRNG().fill(input, RNG::UNIFORM, -1.f, 1.f);
        std::vector<Mat> inputs{input};
        std::vector<Mat> expected;
        runLayer(AttentionLayer::create(params), inputs, expected);
        net.setInput(input);
        Mat actual = net.forward();
        ASSERT_EQ(expected[0].shape(), actual.shape());
        EXPECT_EQ(0, std::memcmp(expected[0].data, actual.data, expected[0].total() * expected[0].elemSize()));
    }
}

INSTANTIATE_TEST_CASE_P(/**/, Layer_AttentionWorkspace, testing::Combine(
    testing::Bool(), testing::Bool(), testing::Bool()));
INSTANTIATE_TEST_CASE_P(/**/, Layer_AttentionWorkspaceShapes, testing::Bool());

// The first parameter picks the mask
typedef testing::TestWithParam<tuple<int, tuple<Backend, Target> > > Layer_AttentionTiledCUDA_MultiTile;
TEST_P(Layer_AttentionTiledCUDA_MultiTile, Accuracy)
{
    const Backend backendId = get<0>(get<1>(GetParam()));
    const Target targetId = get<1>(get<1>(GetParam()));
    if (backendId != DNN_BACKEND_CUDA)
        throw SkipTestException("Tests the sequence-tiled CUDA AttentionOp");

    const bool fp16 = targetId == DNN_TARGET_CUDA_FP16;
    const double l1 = fp16 ? 2e-4 : 2e-5;
    const double lInf = fp16 ? 1e-3 : 2e-4;

    // The [B*H, S, S] scores, 81 MB in FP16 and 162 MB in FP32, exceed the 64 MiB budget of the CUDA AttentionOp,
    // so FP16 runs query tiles of 651 and 650 rows, and FP32 tiles of 434, 434 and 433 rows. Inputs this large give
    // each query its own attention weights, so a tile that computes the rows of another one fails both precisions.
    const int B = 2, S = 1301, H = 12, C = 192;
    Mat X({B, S, C}, CV_32F);
    theRNG().fill(X, RNG::UNIFORM, -2.f, 2.f);
    const std::pair<std::string, std::vector<int> > cases[] = {
        {"no mask", {}},
        {"mask 1x1x1xS", {1, 1, 1, S}},
        {"mask 1x1xSxS", {1, 1, S, S}},
        {"mask Bx1xSxS", {B, 1, S, S}},
        {"mask BxHxSxS", {B, H, S, S}},
    };
    const auto& c = cases[get<0>(GetParam())];
    const std::string model = findDataFile(c.second.empty() ? "dnn/onnx/models/attention_seq.onnx"
                                                            : "dnn/onnx/models/attention_seq_mask.onnx");
    Mat mask;
    if (!c.second.empty())
    {
        mask.create(c.second, CV_32F);
        theRNG().fill(mask, RNG::UNIFORM, -2.f, 0.f);
    }

    Net cpuNet = readNetFromONNX(model);
    cpuNet.setPreferableBackend(DNN_BACKEND_OPENCV);
    cpuNet.setPreferableTarget(DNN_TARGET_CPU);
    cpuNet.setInput(X, "X");
    if (!mask.empty())
        cpuNet.setInput(mask, "M");
    Mat ref = cpuNet.forward().clone();

    Net cudaNet = readNetFromONNX(model);
    cudaNet.setPreferableBackend(backendId);
    cudaNet.setPreferableTarget(targetId);
    cudaNet.setInput(X, "X");
    if (!mask.empty())
        cudaNet.setInput(mask, "M");
    normAssert(ref, cudaNet.forward(), c.first.c_str(), l1, lInf);
}
INSTANTIATE_TEST_CASE_P(/**/, Layer_AttentionTiledCUDA_MultiTile, testing::Combine(
    testing::Range(0, 5), dnnBackendsAndTargets()));

// The query tiles index the mask by its own axis sizes, so each must be 1 or the matching size of [B, H, S, S].
// The first parameter picks the mask axis that is too short
typedef testing::TestWithParam<tuple<int, tuple<Backend, Target> > > Layer_AttentionTiledCUDA_BadMask;
TEST_P(Layer_AttentionTiledCUDA_BadMask, NotBroadcastable)
{
    const Backend backendId = get<0>(get<1>(GetParam()));
    const Target targetId = get<1>(get<1>(GetParam()));
    if (backendId != DNN_BACKEND_CUDA)
        throw SkipTestException("Tests the sequence-tiled CUDA AttentionOp");

    // 12 heads and S = 300. Each bad axis of 2 is shorter than the axis it must match, so indexing the mask by it
    // would read past the end of the mask
    const int B = 3, S = 300, C = 192;
    const std::string model = findDataFile("dnn/onnx/models/attention_seq_mask.onnx");
    const Mat X({B, S, C}, CV_32F, Scalar(0.1f));
    const std::pair<std::string, std::vector<int> > masks[] = {
        {"batch", {2, 1, S, S}},
        {"head", {1, 2, S, S}},
        {"query", {1, 1, 2, S}},
        {"key", {1, 1, S, 2}},
    };
    const auto& m = masks[get<0>(GetParam())];
    Net net = readNetFromONNX(model);
    net.setPreferableBackend(backendId);
    net.setPreferableTarget(targetId);
    net.setInput(X, "X");
    net.setInput(Mat(m.second, CV_32F, Scalar(0.f)), "M");
    EXPECT_THROW(net.forward(), cv::Exception) << m.first << " axis";
}
INSTANTIATE_TEST_CASE_P(/**/, Layer_AttentionTiledCUDA_BadMask, testing::Combine(
    testing::Range(0, 4), dnnBackendsAndTargets()));

TEST(Layer_AttentionWorkspacePlan, Subquadratic)
{
    using cv::dnn::cuda4dnn::AttentionWorkspacePlan;

    const std::size_t B = 2, H = 12, C = 192;
    const std::vector<std::size_t> qkv = {C, C, C};
    for (std::size_t elemSize : {sizeof(float), std::size_t(2)})
    {
        SCOPED_TRACE(elemSize);
        const auto plan512 = AttentionWorkspacePlan::build(B, H, 512, qkv, elemSize, false, {});
        const auto plan1024 = AttentionWorkspacePlan::build(B, H, 1024, qkv, elemSize, false, {});
        const auto plan2048 = AttentionWorkspacePlan::build(B, H, 2048, qkv, elemSize, false, {});
        const auto plan4096 = AttentionWorkspacePlan::build(B, H, 4096, qkv, elemSize, false, {});

        EXPECT_EQ(std::size_t(512), plan512.q_tile);
        EXPECT_LE(plan1024.q_tile, std::size_t(1024));
        EXPECT_LT(plan2048.q_tile, std::size_t(2048));
        EXPECT_LT(plan2048.workspace_bytes, B * H * 2048 * 2048 * elemSize / 2);
        EXPECT_LT(plan4096.workspace_bytes, 2 * plan2048.workspace_bytes);

        // 0-D scalar mask (has_mask = true, empty mask_shape) broadcasts as [1, 1, 1, 1] without extra tile buffer.
        const auto scalarMask = AttentionWorkspacePlan::build(B, H, 2048, qkv, elemSize, true, {});
        EXPECT_TRUE(scalarMask.has_mask);
        EXPECT_FALSE(scalarMask.mask_as_scores);
        EXPECT_EQ(std::size_t(0), scalarMask.mask_rows_elems);
        for (int i = 0; i < 4; i++)
            EXPECT_EQ(std::size_t(1), scalarMask.mask_dims[i]);
        EXPECT_EQ(plan2048.workspace_bytes, scalarMask.workspace_bytes);

        const auto mask1S = AttentionWorkspacePlan::build(B, H, 2048, qkv, elemSize, true, {1, 1, 1, 2048});
        EXPECT_EQ(plan2048.workspace_bytes, mask1S.workspace_bytes);

        const auto maskB1SS = AttentionWorkspacePlan::build(B, H, 2048, qkv, elemSize, true, {B, 1, 2048, 2048});
        EXPECT_FALSE(maskB1SS.mask_as_scores);
        EXPECT_GT(maskB1SS.mask_rows_elems, std::size_t(0));
        EXPECT_LT(maskB1SS.workspace_bytes, B * H * 2048 * 2048 * elemSize / 2);

        const auto maskBHSS = AttentionWorkspacePlan::build(B, H, 2048, qkv, elemSize, true, {B, H, 2048, 2048});
        EXPECT_TRUE(maskBHSS.mask_as_scores);
        EXPECT_EQ(plan2048.workspace_bytes, maskBHSS.workspace_bytes);

        // Non-broadcastable mask axes must throw.
        EXPECT_THROW(AttentionWorkspacePlan::build(3, H, 300, qkv, elemSize, true, {2, 1, 300, 300}), cv::Exception);
        EXPECT_THROW(AttentionWorkspacePlan::build(3, H, 300, qkv, elemSize, true, {1, 2, 300, 300}), cv::Exception);
        EXPECT_THROW(AttentionWorkspacePlan::build(3, H, 300, qkv, elemSize, true, {1, 1, 2, 300}), cv::Exception);
        EXPECT_THROW(AttentionWorkspacePlan::build(3, H, 300, qkv, elemSize, true, {1, 1, 300, 2}), cv::Exception);
    }
}

static bool externalEngineForced()
{
    const int engine = (int)cv::utils::getConfigurationParameterSizeT("OPENCV_FORCE_DNN_ENGINE", cv::dnn::ENGINE_AUTO);
    return engine == cv::dnn::ENGINE_ORT || engine == cv::dnn::ENGINE_OPENVINO;
}

typedef testing::TestWithParam<tuple<Backend, Target> > Layer_AttentionTiledCUDA;
TEST_P(Layer_AttentionTiledCUDA, LongSequenceForward)
{
    const Backend backendId = get<0>(GetParam());
    const Target targetId = get<1>(GetParam());
    if (backendId != DNN_BACKEND_CUDA || externalEngineForced())
        throw SkipTestException("Tests sequence-tiled CUDA AttentionOp forward within planned workspace");

    const int B = 2, S = 2048, C = 192;
    const std::string model = findDataFile("dnn/onnx/models/attention_seq.onnx");
    const Mat X({B, S, C}, CV_32F, Scalar(0.01f));

    Net net = readNetFromONNX(model, ENGINE_OPENCV);
    net.setPreferableBackend(backendId);
    net.setPreferableTarget(targetId);
    net.setInput(X, "X");
    Mat out = net.forward();
    ASSERT_EQ(MatShape({B, S, C}), out.shape());
    EXPECT_TRUE(cv::checkRange(out));

    Ptr<Graph> g = net.getMainGraph();
    bool hasCudaAttention = false;
    for (int i = 0; i < (int)g->prog().size(); ++i)
    {
        if (g->prog()[i]->type == "Attention")
        {
            EXPECT_EQ(DNN_BACKEND_CUDA, g->opBackend(i));
            hasCudaAttention = true;
        }
    }
    EXPECT_TRUE(hasCudaAttention);
}

TEST_P(Layer_AttentionTiledCUDA, ScalarMask)
{
    const Backend backendId = get<0>(GetParam());
    const Target targetId = get<1>(GetParam());
    if (backendId != DNN_BACKEND_CUDA || externalEngineForced())
        throw SkipTestException("CUDA and OpenCV graph engine only");

    const int B = 2, S = 32, C = 32;
    const std::string model = findDataFile("dnn/onnx/models/attention_seq_mask.onnx");
    Mat weights, bias;
    LayerParams params = attentionWorkspaceParams(C, false, weights, bias);
    params.name = "attention";
    params.type = "Attention";
    params.blobs = {weights, bias};

    Mat X({B, S, C}, CV_32F);
    theRNG().fill(X, RNG::UNIFORM, -1.f, 1.f);
    Mat scalarMask(0, static_cast<const int*>(nullptr), CV_32F, Scalar(-0.5f));

    auto runGraph = [&](Backend b, Target t, bool checkCudaDispatch) -> Mat {
        Net net = readNetFromONNX(model, ENGINE_OPENCV);
        Ptr<Graph> g = net.getMainGraph();
        Ptr<LayerInfo> op = LayerFactory::createLayerInstance(params.type, params);
        op->inputs = g->inputs();
        op->netimpl = net.getImpl();
        g->setProg({});
        g->setOutputs({g->append(op, "Y")});
        net.setPreferableBackend(b);
        net.setPreferableTarget(t);
        net.setInput(X, "X");
        net.setInput(scalarMask, "M");
        Mat out = net.forward().clone();
        if (checkCudaDispatch)
        {
            EXPECT_EQ("Attention", g->prog()[0]->type);
            EXPECT_EQ(DNN_BACKEND_CUDA, g->opBackend(0));
        }
        return out;
    };

    const bool fp16 = targetId == DNN_TARGET_CUDA_FP16;
    const Mat ref = runGraph(DNN_BACKEND_OPENCV, DNN_TARGET_CPU, false);
    const Mat out = runGraph(backendId, targetId, true);
    normAssert(ref, out, "0-D scalar mask", fp16 ? 2e-4 : 2e-5, fp16 ? 1e-3 : 2e-4);
}
INSTANTIATE_TEST_CASE_P(/**/, Layer_AttentionTiledCUDA, dnnBackendsAndTargets());

}} // namespace
