// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "test_precomp.hpp"
#include <opencv2/dnn/all_layers.hpp>

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace opencv_test { namespace {

static Mat makeRandomTensor(const std::vector<int>& dims, int matType)
{
    Mat m(dims, matType);
    const size_t total = m.total();
    if (total == 0)
        return m;

    if (matType == CV_32F)
    {
        randu(m, -16.f, 16.f);
    }
    else if (matType == CV_8S)
    {
        randu(m, -100, 100);
    }
    else if (matType == CV_8U)
    {
        randu(m, 0, 250);
    }
    else if (matType == CV_32S)
    {
        randu(m, -5000, 5000);
    }
    else if (matType == CV_64S)
    {
        RNG& rng = theRNG();
        int64_t* ptr = m.ptr<int64_t>();
        for (size_t i = 0; i < total; ++i)
            ptr[i] = static_cast<int64_t>(rng.uniform(-5000, 5000)) * 1000003LL + static_cast<int64_t>(i);
    }
    else if (matType == CV_Bool)
    {
        RNG& rng = theRNG();
        bool* ptr = m.ptr<bool>();
        for (size_t i = 0; i < total; ++i)
            ptr[i] = (rng.uniform(0, 2) != 0);
    }
    else
    {
        CV_Error(cv::Error::StsBadArg, "Unsupported test tensor depth");
    }
    return m;
}

static Mat referenceConcat(const std::vector<Mat>& inputs, int axis)
{
    CV_Assert(!inputs.empty());
    const int dims = inputs[0].dims;
    const int matType = inputs[0].type();
    CV_Assert(axis >= 0 && axis < dims);

    std::vector<int> outDims(dims);
    for (int d = 0; d < dims; ++d)
        outDims[d] = inputs[0].size[d];
    outDims[axis] = 0;
    for (const Mat& inp : inputs)
    {
        CV_Assert(inp.dims == dims && inp.type() == matType);
        for (int d = 0; d < dims; ++d)
            if (d != axis)
                CV_Assert(inp.size[d] == outDims[d]);
        outDims[axis] += inp.size[axis];
    }

    Mat out(outDims, matType);
    if (out.total() == 0)
        return out;

    size_t outer = 1;
    for (int d = 0; d < axis; ++d)
        outer *= static_cast<size_t>(outDims[d]);
    size_t inner = 1;
    for (int d = axis + 1; d < dims; ++d)
        inner *= static_cast<size_t>(outDims[d]);

    const size_t elemBytes = out.elemSize();
    const size_t outBlockElems = static_cast<size_t>(outDims[axis]) * inner;
    uchar* dstBase = out.data;

    size_t axisOffset = 0;
    for (const Mat& inp : inputs)
    {
        const size_t inAxis = static_cast<size_t>(inp.size[axis]);
        const size_t pieceElems = inAxis * inner;
        if (pieceElems == 0)
            continue;
        const uchar* srcBase = inp.data;
        const size_t pieceOffsetElems = axisOffset * inner;
        for (size_t b = 0; b < outer; ++b)
        {
            std::memcpy(dstBase + (b * outBlockElems + pieceOffsetElems) * elemBytes,
                        srcBase + (b * pieceElems) * elemBytes,
                        pieceElems * elemBytes);
        }
        axisOffset += inAxis;
    }
    return out;
}

static void expectExactOrClose(const Mat& ref, const Mat& out, int matType,
                               double l1, double lInf, const std::string& msg)
{
    ASSERT_EQ(ref.dims, out.dims) << msg;
    ASSERT_EQ(ref.type(), out.type()) << msg;
    for (int d = 0; d < ref.dims; ++d)
        ASSERT_EQ(ref.size[d], out.size[d]) << msg << " dim=" << d;
    if (ref.total() == 0)
        return;

    if (matType == CV_32F)
    {
        normAssert(ref, out, msg.c_str(), l1, lInf);
    }
    else
    {
        ASSERT_TRUE(ref.isContinuous() && out.isContinuous()) << msg;
        EXPECT_EQ(0, std::memcmp(ref.data, out.data, ref.total() * ref.elemSize())) << msg;
    }
}

class Layer_Test_CUDA_Concat : public DNNTestLayer
{
protected:
    Mat runConcatNet(const std::vector<Mat>& inputs, int axis, Backend b, Target t, bool padding = false)
    {
        Net net;
        LayerParams lp;
        lp.type = "Concat";
        lp.name = "concat";
        lp.set("axis", axis);
        if (padding)
            lp.set("padding", true);

        const int id = net.addLayerToPrev(lp.name, lp.type, lp);
        for (size_t i = 1; i < inputs.size(); ++i)
            net.connect(0, static_cast<int>(i), id, static_cast<int>(i));

        std::vector<String> names(inputs.size());
        for (size_t i = 0; i < inputs.size(); ++i)
            names[i] = cv::format("in_%d", static_cast<int>(i));
        net.setInputsNames(names);
        for (size_t i = 0; i < inputs.size(); ++i)
            net.setInput(inputs[i], names[i]);

        // Disable layer fusion so Concat always executes (including 1-input outer==1 cases)
        net.enableFusion(false);
        net.setPreferableBackend(b);
        net.setPreferableTarget(t);
        Mat out = net.forward();
        if (b == DNN_BACKEND_CUDA)
            expectNoFallbacks(net);
        return out;
    }
};

TEST_P(Layer_Test_CUDA_Concat, InputCountsAndBatchSizes)
{
    const int counts[] = { 1, 2, 4, 64, 65, 130 };
    const int batches[] = { 1, 4 };
    for (int batch : batches)
    {
        for (int n : counts)
        {
            SCOPED_TRACE(cv::format("batch=%d n=%d", batch, n));
            std::vector<Mat> inputs;
            inputs.reserve(static_cast<size_t>(n));
            for (int i = 0; i < n; ++i)
            {
                const int c = (i % 4) + 1;
                inputs.push_back(makeRandomTensor({ batch, c, 2, 4 }, CV_32F));
            }
            const Mat ref = referenceConcat(inputs, 1);
            const Mat out = runConcatNet(inputs, 1, backend, target);
            expectExactOrClose(ref, out, CV_32F, default_l1, default_lInf,
                               cv::format("batch=%d n=%d", batch, n));
        }
    }
}

TEST_P(Layer_Test_CUDA_Concat, AllAxes)
{
    const int counts[] = { 1, 2, 4, 65 };
    for (int axis = 0; axis < 4; ++axis)
    {
        for (int n : counts)
        {
            SCOPED_TRACE(cv::format("axis=%d n=%d", axis, n));
            std::vector<Mat> inputs;
            inputs.reserve(static_cast<size_t>(n));
            for (int i = 0; i < n; ++i)
            {
                std::vector<int> dims = { 4, 3, 2, 5 };
                dims[axis] = (i % 3) + 1;
                inputs.push_back(makeRandomTensor(dims, CV_32F));
            }
            const Mat ref = referenceConcat(inputs, axis);
            const Mat out = runConcatNet(inputs, axis, backend, target);
            expectExactOrClose(ref, out, CV_32F, default_l1, default_lInf,
                               cv::format("axis=%d n=%d", axis, n));
        }
    }
}

TEST_P(Layer_Test_CUDA_Concat, VectorizationAlignments)
{
    struct AlignCase {
        const char* name;
        int h, w;
        std::vector<int> channels;
    };
    // A launch takes 64 inputs. The 1 and the 3 are always in the same launch, so the total stays a
    // multiple of 4 and the other launch keeps 4-element vectors.
    std::vector<int> batchBoundaryOddTail(67, 4);
    batchBoundaryOddTail[65] = 1;
    batchBoundaryOddTail[66] = 3;
    std::vector<int> batchBoundaryOddHead(66, 4);
    batchBoundaryOddHead[0] = 1;
    batchBoundaryOddHead[1] = 3;

    const std::vector<AlignCase> cases = {
        { "v4_aligned", 2, 4, { 4, 8, 4, 12 } },
        { "v2_aligned", 1, 2, { 3, 5, 1, 3 } },
        { "v1_odd_inner1", 1, 1, { 1, 3, 2, 5, 7 } },
        { "v1_odd_inner3", 1, 3, { 1, 2, 4, 3 } },
        { "v4_to_v1_boundary", 1, 1, batchBoundaryOddTail },
        { "v1_to_v4_boundary", 1, 1, batchBoundaryOddHead },
    };

    for (int batch : { 1, 4 })
    {
        for (const AlignCase& tc : cases)
        {
            SCOPED_TRACE(cv::format("%s batch=%d", tc.name, batch));
            std::vector<Mat> inputs;
            inputs.reserve(tc.channels.size());
            for (size_t i = 0; i < tc.channels.size(); ++i)
                inputs.push_back(makeRandomTensor({ batch, tc.channels[i], tc.h, tc.w }, CV_32F));
            const Mat ref = referenceConcat(inputs, 1);
            const Mat out = runConcatNet(inputs, 1, backend, target);
            expectExactOrClose(ref, out, CV_32F, default_l1, default_lInf,
                               cv::format("%s batch=%d", tc.name, batch));
        }
    }
}

// Inputs of one launch get different numbers of blocks: 1 for a small input and up to 1024 for a large one
TEST_P(Layer_Test_CUDA_Concat, UnevenInputs)
{
    const std::vector<std::vector<int>> cases = {
        { 1, 1, 64, 1, 3, 17, 1 },
        { 33, 1, 1, 2, 1 },
    };
    for (int batch : { 1, 3 })
    {
        for (const std::vector<int>& channels : cases)
        {
            SCOPED_TRACE(cv::format("batch=%d n=%d", batch, static_cast<int>(channels.size())));
            std::vector<Mat> inputs;
            for (int c : channels)
                inputs.push_back(makeRandomTensor({ batch, c, 128, 130 }, CV_32F));
            const Mat ref = referenceConcat(inputs, 1);
            const Mat out = runConcatNet(inputs, 1, backend, target);
            expectExactOrClose(ref, out, CV_32F, default_l1, default_lInf, "uneven inputs");
        }
    }
}

TEST_P(Layer_Test_CUDA_Concat, DataTypes)
{
    const bool supportsIntAndBool = (target == DNN_TARGET_CPU || target == DNN_TARGET_CUDA);
    std::vector<int> types = { CV_32F };
    if (supportsIntAndBool)
    {
        types.push_back(CV_8S);
        types.push_back(CV_8U);
        types.push_back(CV_32S);
        types.push_back(CV_64S);
        types.push_back(CV_Bool);
    }

    const int counts[] = { 1, 4, 65 };
    for (int matType : types)
    {
        for (int n : counts)
        {
            SCOPED_TRACE(cv::format("type=%d n=%d", matType, n));
            std::vector<Mat> inputs;
            inputs.reserve(static_cast<size_t>(n));
            for (int i = 0; i < n; ++i)
            {
                const int c = (i % 3) + 1;
                inputs.push_back(makeRandomTensor({ 2, c, 2, 3 }, matType));
            }
            const Mat ref = referenceConcat(inputs, 1);
            const Mat out = runConcatNet(inputs, 1, backend, target);
            expectExactOrClose(ref, out, matType, default_l1, default_lInf,
                               cv::format("type=%d n=%d", matType, n));
        }
    }
}

TEST_P(Layer_Test_CUDA_Concat, ZeroPaddingRegression)
{
    Mat a = makeRandomTensor({ 2, 3, 4, 4 }, CV_32F);
    Mat b = makeRandomTensor({ 2, 2, 2, 2 }, CV_32F);
    const Mat ref = runConcatNet({ a, b }, 1, DNN_BACKEND_OPENCV, DNN_TARGET_CPU, true);
    const Mat out = runConcatNet({ a, b }, 1, backend, target, true);
    expectExactOrClose(ref, out, CV_32F, default_l1, default_lInf, "zero_padding");
}

static void skipIfOtherEngineForced()
{
    const int engine = static_cast<int>(cv::utils::getConfigurationParameterSizeT("OPENCV_FORCE_DNN_ENGINE", ENGINE_AUTO));
    if (engine != ENGINE_AUTO && engine != ENGINE_OPENCV)
        throw SkipTestException("Test requires the OpenCV graph engine");
}

// expectNoFallbacks*() returns early on 5.x new-engine graphs; inspect Graph::opBackend directly
static void verifyConcatOnCuda(const Net& net)
{
    Ptr<Graph> mainGraph = net.getMainGraph();
    ASSERT_TRUE(mainGraph);
    const auto& prog = mainGraph->prog();
    int concatOps = 0;
    for (int i = 0; i < static_cast<int>(prog.size()); ++i)
    {
        if (prog[i] && (prog[i]->type == "Concat2" || prog[i]->type == "Concat"))
        {
            EXPECT_EQ(DNN_BACKEND_CUDA, mainGraph->opBackend(i))
                << prog[i]->type << " op " << i << " fell back from CUDA";
            ++concatOps;
        }
    }
    EXPECT_GT(concatOps, 0) << "Expected at least one Concat2 op in main graph";
}

// Drops all layers of a model with one input, so that a test can add its own with addGraphOp()
static Net emptyGraphNet()
{
    Net net = readNetFromONNX(findDataFile("dnn/onnx/models/split_block_layout.onnx"), ENGINE_OPENCV);
    CV_Assert(net.getMainGraph());
    net.getMainGraph()->setProg({});
    return net;
}

static Arg addGraphOp(Net& net, const std::string& type, LayerParams lp, const std::vector<Arg>& inputs)
{
    Ptr<Graph> graph = net.getMainGraph();
    lp.type = type;
    lp.name = cv::format("%s%d", type.c_str(), static_cast<int>(graph->prog().size()));
    Ptr<LayerInfo> op = LayerFactory::createLayerInstance(type, lp);
    CV_Assert(op);
    op->inputs = inputs;
    op->netimpl = net.getImpl();
    return graph->append(op, "out_" + lp.name);
}

// Slices of lengths 1, 0 and 7, then Concat2: the output is the input again. The empty input in the
// middle must be skipped without moving the next one.
TEST_P(Layer_Test_CUDA_Concat, Concat2EmptyMiddleInput)
{
    if (backend == DNN_BACKEND_OPENCV && target != DNN_TARGET_CPU)
        throw SkipTestException("New graph engine supports CPU and CUDA targets only");
    skipIfOtherEngineForced();

    Net net = emptyGraphNet();
    Ptr<Graph> graph = net.getMainGraph();
    const int axis = 1, bounds[] = { 0, 1, 1, 8 };
    std::vector<Arg> pieces;
    for (int i = 0; i < 3; ++i)
    {
        LayerParams lp;
        lp.set("axes", DictValue::arrayInt(&axis, 1));
        lp.set("starts", DictValue::arrayInt(&bounds[i], 1));
        lp.set("ends", DictValue::arrayInt(&bounds[i + 1], 1));
        pieces.push_back(addGraphOp(net, "Slice2", lp, { graph->inputs()[0] }));
    }
    LayerParams lp;
    lp.set("axis", axis);
    graph->setOutputs({ addGraphOp(net, "Concat2", lp, pieces) });

    net.setPreferableBackend(backend);
    net.setPreferableTarget(target);
    const Mat x = makeRandomTensor({ 2, 8, 10, 12 }, CV_32F);
    net.setInput(x);
    const Mat out = net.forward();
    if (backend == DNN_BACKEND_CUDA)
        verifyConcatOnCuda(net);
    ASSERT_EQ(x.shape(), out.shape());
    normAssert(x, out, "", default_l1, default_lInf);
}

// The joined tensor has 2^32 elements, more than the index type of the kernels can address. Each of its
// 16 channels holds one value, which Reduce2 reads back on the device.
TEST_P(Layer_Test_CUDA_Concat, Concat2Over2GElements)
{
    applyTestTag(CV_TEST_TAG_MEMORY_14GB);
    if (target != DNN_TARGET_CUDA)
        throw SkipTestException("CUDA-only test");
    skipIfOtherEngineForced();

    const int channels = 4, side = 1 << 14, copies = 4;
    Mat x(std::vector<int>{ 1, channels, side, side }, CV_8S);
    for (int c = 0; c < channels; ++c)
        Mat(side, side, CV_8S, x.ptr<schar>(0, c)).setTo(Scalar(c + 1));

    for (const char* reduce : { "MIN", "MAX" })
    {
        SCOPED_TRACE(reduce);
        Net net = emptyGraphNet();
        Ptr<Graph> graph = net.getMainGraph();
        const Arg input = graph->inputs()[0];
        const_cast<ArgData&>(net.argData(input)).type = CV_8S;
        LayerParams concat;
        concat.set("axis", 1);
        const Arg joined = addGraphOp(net, "Concat2", concat, std::vector<Arg>(copies, input));
        LayerParams reduction;
        const int axes[] = { 2, 3 };
        reduction.set("reduce", reduce);
        reduction.set("keepdims", false);
        reduction.set("axes", DictValue::arrayInt(axes, 2));
        graph->setOutputs({ addGraphOp(net, "Reduce2", reduction, { joined }) });

        net.setPreferableBackend(backend);
        net.setPreferableTarget(target);
        net.setInput(x);
        Mat out;
        net.forward().convertTo(out, CV_32S);
        verifyConcatOnCuda(net);
        ASSERT_EQ(static_cast<size_t>(copies * channels), out.total());
        for (int i = 0; i < copies * channels; ++i)
            EXPECT_EQ(i % channels + 1, out.ptr<int>()[i]) << "channel " << i;
    }
}

TEST_P(Layer_Test_CUDA_Concat, Concat2GraphEngineAndZeroBatch)
{
    if (backend == DNN_BACKEND_OPENCV && target != DNN_TARGET_CPU)
        throw SkipTestException("New graph engine supports CPU and CUDA targets only");
    skipIfOtherEngineForced();

    const std::string modelPath = findDataFile("dnn/onnx/models/split_block_layout.onnx", false);
    if (modelPath.empty())
        throw SkipTestException("split_block_layout.onnx test data not available");

    const std::vector<String> outNames = { "Y_aligned", "Y_unaligned", "Y_height", "Y_default" };

    // Non-empty batch exercises Concat2 -> ConcatOp::forward(vector<UMat>&) across 3 forwards
    // (eager, CUDA Graph record, and CUDA Graph replay with updated input).
    // Use [-1, 1] inputs so split_block_layout.onnx's Conv outputs stay in standard FP16 tolerance range.
    {
        Mat x1(std::vector<int>{ 2, 8, 10, 12 }, CV_32F);
        Mat x2(std::vector<int>{ 2, 8, 10, 12 }, CV_32F);
        randu(x1, -1.f, 1.f);
        randu(x2, -1.f, 1.f);
        Net refNet = readNetFromONNX(modelPath, ENGINE_OPENCV);
        refNet.setPreferableBackend(DNN_BACKEND_OPENCV);
        refNet.setPreferableTarget(DNN_TARGET_CPU);
        refNet.setInput(x1);
        std::vector<Mat> refOuts1, refOuts2;
        refNet.forward(refOuts1, outNames);
        for (Mat& m : refOuts1)
            m = m.clone();
        refNet.setInput(x2);
        refNet.forward(refOuts2, outNames);
        for (Mat& m : refOuts2)
            m = m.clone();

        Net net = readNetFromONNX(modelPath, ENGINE_OPENCV);
        ASSERT_TRUE(net.getMainGraph());
        net.setPreferableBackend(backend);
        net.setPreferableTarget(target);
        for (int iter = 1; iter <= 3; ++iter)
        {
            SCOPED_TRACE(cv::format("forward #%d", iter));
            net.setInput(iter < 3 ? x1 : x2);
            std::vector<Mat> outs;
            net.forward(outs, outNames);
            if (backend == DNN_BACKEND_CUDA && iter == 1)
                verifyConcatOnCuda(net);
            const std::vector<Mat>& refOuts = (iter < 3) ? refOuts1 : refOuts2;
            ASSERT_EQ(refOuts.size(), outs.size());
            for (size_t i = 0; i < refOuts.size(); ++i)
                normAssert(refOuts[i], outs[i], outNames[i].c_str(), default_l1, default_lInf);
        }
    }

    // Zero batch exercises empty-tensor handling in ConcatOp::forward(vector<UMat>&)
    {
        Net net = readNetFromONNX(modelPath, ENGINE_OPENCV);
        ASSERT_TRUE(net.getMainGraph());
        net.setPreferableBackend(backend);
        net.setPreferableTarget(target);
        net.setInput(Mat(std::vector<int>{ 0, 8, 10, 12 }, CV_32F));
        std::vector<Mat> outs;
        net.forward(outs, outNames);
        if (backend == DNN_BACKEND_CUDA)
            verifyConcatOnCuda(net);
        ASSERT_EQ(4u, outs.size());
        EXPECT_EQ(MatShape({ 0, 48, 10, 12 }), outs[0].shape());
        EXPECT_EQ(MatShape({ 0, 32, 10, 12 }), outs[1].shape());
        EXPECT_EQ(MatShape({ 0, 32, 5, 24 }), outs[2].shape());
        EXPECT_EQ(MatShape({ 0, 32, 10, 12 }), outs[3].shape());
    }
}

INSTANTIATE_TEST_CASE_P(/**/, Layer_Test_CUDA_Concat, dnnBackendsAndTargets(
    /*withInferenceEngine=*/false,
    /*obsolete_withHalide=*/false,
    /*withCpuOCV=*/true,
    /*withVkCom=*/false,
    /*withCUDA=*/true,
    /*withNgraph=*/false,
    /*withWebnn=*/false,
    /*withCann=*/false
));

}} // namespace opencv_test
