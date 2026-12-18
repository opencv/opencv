// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "test_precomp.hpp"
#include <opencv2/dnn/utils/debug_utils.hpp>

namespace opencv_test { namespace {

class Test_Graph_Simplifier : public ::testing::Test {
 public:
    bool required;

    Test_Graph_Simplifier() : required(true) {}

    void test_conformance(const std::string &basename, const std::string &expected_layer) {
        test(basename + std::string("/model"), std::vector<std::string>{expected_layer}, std::string("dnn/onnx/conformance/node/"));
    }

    void test(const std::string &basename, const std::string &expected_layer) {
        test(basename, std::vector<std::string>{expected_layer});
    }

    void test(const std::string &basename, const std::vector<std::string> &expected_layers, const std::string &model_path_prefix = std::string("dnn/onnx/models/")) {
        std::string model_path = findDataFile(model_path_prefix + basename + std::string(".onnx"), required);
        auto net = readNet(model_path);
        std::vector<std::string> layers;
        net.getLayerTypes(layers);

        // remove Const, Identity (output layer), __NetInputLayer__ (input layer)
        layers.erase(std::remove_if(layers.begin(), layers.end(), [] (const std::string l) { return l == "Const" || l == "Identity" || l == "__NetInputLayer__"; }), layers.end());

        EXPECT_EQ(layers, expected_layers);
    }
};

TEST_F(Test_Graph_Simplifier, GeluSubGraph) {
    test("gelu", "Gelu");
    test("bias_gelu", std::vector<std::string>{"Gelu", "NaryEltwise"});
}

TEST_F(Test_Graph_Simplifier, GeluApproximationSubGraph) {
    test("gelu_approximation", "GeluApproximation");
}

TEST_F(Test_Graph_Simplifier, LayerNormSubGraph) {
    test("layer_norm_expanded", "LayerNormalization");
    test("layer_norm_expanded_with_initializers", "LayerNormalization");
}

TEST_F(Test_Graph_Simplifier, LayerNormNoFusionSubGraph) {
    test("layer_norm_no_fusion", std::vector<std::string>{"NaryEltwise", "Reduce", "Sqrt"});
}

TEST_F(Test_Graph_Simplifier, ResizeSubgraph) {
    /* Test for 6 subgraphs:
        - GatherCastSubgraph
        - MulCastSubgraph
        - UpsampleSubgraph
        - ResizeSubgraph1
        - ResizeSubgraph2
        - ResizeSubgraph3
    */
    test("upsample_unfused_torch1.2", std::vector<std::string>{"BatchNorm", "Resize"});
    test("resize_nearest_unfused_opset11_torch1.3", std::vector<std::string>{"BatchNorm", "Convolution", "Resize"});
    test("resize_nearest_unfused_opset11_torch1.4", std::vector<std::string>{"BatchNorm", "Convolution", "Resize"});
    test("upsample_unfused_opset9_torch1.4", std::vector<std::string>{"BatchNorm", "Convolution", "Resize"});
    test("two_resizes_with_shared_subgraphs", std::vector<std::string>{"NaryEltwise", "Resize"});
}

TEST_F(Test_Graph_Simplifier, SoftmaxSubgraph) {
    /* Test for 3 subgraphs
        - SoftMaxSubgraph
        - SoftMaxSubgraph2 (conformance)
        - LogSoftMaxSubgraph (conformance)
    */
    test("softmax_unfused", "Softmax");
    test_conformance("test_softmax_example_expanded", "Softmax");
    test_conformance("test_softmax_axis_2_expanded", "Softmax");
    test_conformance("test_softmax_default_axis_expanded", "Softmax");
    test_conformance("test_softmax_axis_0_expanded", "Softmax");
    test_conformance("test_softmax_axis_1_expanded", "Softmax");
    test_conformance("test_softmax_large_number_expanded", "Softmax");
    test_conformance("test_softmax_negative_axis_expanded", "Softmax");
    test_conformance("test_logsoftmax_axis_2_expanded", "Softmax");
    test_conformance("test_logsoftmax_example_1_expanded", "Softmax");
    test_conformance("test_logsoftmax_negative_axis_expanded", "Softmax");
    test_conformance("test_logsoftmax_axis_0_expanded", "Softmax");
    test_conformance("test_logsoftmax_axis_1_expanded", "Softmax");
    test_conformance("test_logsoftmax_large_number_expanded", "Softmax");
    test_conformance("test_logsoftmax_default_axis_expanded", "Softmax");
}

TEST_F(Test_Graph_Simplifier, HardSwishSubgraph) {
    test_conformance("test_hardswish_expanded", "HardSwish");
}

TEST_F(Test_Graph_Simplifier, CeluSubgraph) {
    test_conformance("test_celu_expanded", "Celu");
}

TEST_F(Test_Graph_Simplifier, NormalizeSubgraph) {
    /* Test for 6 subgraphs
        - NormalizeSubgraph1
        - NormalizeSubgraph2
        - NormalizeSubgraph2_2
        - NormalizeSubgraph3
        - NormalizeSubgraph4
        - NormalizeSubgraph5
    */
    test("reduceL2_subgraph_2", "Normalize");
    test("reduceL2_subgraph", "Normalize");
    test("normalize_fusion", "Normalize");
}

TEST_F(Test_Graph_Simplifier, BatchNormalizationSubgraph) {
    /* Test for 2 subgraphs
        - BatchNormalizationSubgraph1
        - BatchNormalizationSubgraph2
    */
    test("frozenBatchNorm2d", "BatchNorm");
    test("batch_norm_subgraph", "BatchNorm");
}

TEST_F(Test_Graph_Simplifier, ExpandSubgraph) {
    test("expand_neg_batch", "Expand");
}

TEST_F(Test_Graph_Simplifier, MishSubgraph) {
    /* Test for 2 subgraphs
        - SoftplusSubgraph
        - MishSubgraph
    */
    test("mish_no_softplus", "Mish");
    test("mish", "Mish");
}

TEST_F(Test_Graph_Simplifier, AttentionSubgraph) {
    /* Test for 2 subgraphs
        - AttentionSubgraph
        - AttentionSingleHeadSubgraph
    */
    test("attention", "Attention");
    test("attention_single_head", "Attention");
}

TEST_F(Test_Graph_Simplifier, BiasedMatMulSubgraph) {
    /* Test for 1 subgraphs
        - BiasedMatMulSubgraph
    */
    test("biased_matmul", "MatMul");
}

// Minimal TensorFlow GraphDef wire helpers (GraphDef/NodeDef/AttrValue/TensorProto).
static std::string pbVarint(uint64_t v)
{
    std::string out;
    do
    {
        out.push_back((char)((v & 0x7fu) | (v >= 0x80u ? 0x80u : 0u)));
        v >>= 7;
    }
    while (v);
    return out;
}

static std::string pbBytes(int field, const std::string& data)
{
    return pbVarint(((uint64_t)field << 3) | 2u) + pbVarint(data.size()) + data;
}

static std::string pbAttrT(const std::string& key, int dt)
{
    return pbBytes(5, pbBytes(1, key) + pbBytes(2, pbVarint(6u << 3) + pbVarint((uint64_t)dt)));
}

static std::string pbT(int dt = 1)
{
    return pbAttrT("T", dt);
}

static std::string pbVal(int dt, const std::vector<int>& dims, const std::string& raw)
{
    std::string shape;
    for (int d : dims)
    {
        shape += pbBytes(2, pbVarint(1u << 3) + pbVarint((uint64_t)d));
    }
    const std::string tensor = pbVarint(1u << 3) + pbVarint((uint64_t)dt) +
                               pbBytes(2, shape) +
                               (raw.empty() ? std::string() : pbBytes(4, raw));
    return pbBytes(5, pbBytes(1, "value") + pbBytes(2, pbBytes(8, tensor)));
}

static std::string pbNode(const std::string& name, const std::string& op,
                          const std::vector<std::string>& inputs = {},
                          const std::string& attrs = "")
{
    std::string body = pbBytes(1, name) + pbBytes(2, op);
    for (const auto& in : inputs)
    {
        body += pbBytes(3, in);
    }
    return pbBytes(1, body + attrs);
}

static std::string pbPh(const std::string& name = "x", int dt = 1)
{
    return pbNode(name, "Placeholder", {}, pbAttrT("dtype", dt));
}

static std::string pbConst(const std::string& name, int dt,
                           const std::vector<int>& dims, const std::string& raw)
{
    return pbNode(name, "Const", {}, pbVal(dt, dims, raw));
}

template <typename T>
static std::string pbRaw(std::initializer_list<T> vals)
{
    std::vector<T> buf(vals);
    return std::string((const char*)buf.data(), buf.size() * sizeof(T));
}

static std::string pbSlice(const std::string& prefix, int begin, int end)
{
    const std::string b = prefix + "b";
    const std::string e = prefix + "e";
    const std::string s = prefix + "s";
    return pbConst(b, 3, {1}, pbRaw<int32_t>({begin})) +
           pbConst(e, 3, {1}, pbRaw<int32_t>({end})) +
           pbConst(s, 3, {1}, pbRaw<int32_t>({1})) +
           pbNode(prefix, "StridedSlice", {"shape", b, e, s}, pbT(3) + pbAttrT("Index", 3));
}

static Mat fMat(std::initializer_list<float> vals, const std::vector<int>& shape = {})
{
    Mat m(1, (int)vals.size(), CV_32F);
    std::copy(vals.begin(), vals.end(), m.ptr<float>());
    return shape.empty() ? m : m.reshape(1, shape);
}

static Mat runTf(const std::string& graph, const Mat& inp, const char* inName = "")
{
    Net net = readNetFromTensorflow(graph.data(), graph.size());
    net.setInput(inp, inName);
    return net.forward();
}

TEST_F(Test_Graph_Simplifier, TensorFlowIdentityAndControlInputs)
{
    const std::string chain = pbPh() +
                              pbNode("id1", "Identity", {"x"}, pbT()) +
                              pbNode("id2", "Identity", {"id1:0"}, pbT()) +
                              pbNode("nop", "NoOp", {"^id1:0"}) +
                              pbNode("y", "Relu", {"id2:0", "^id2:0"}, pbT());
    normAssert(fMat({0, 0, 3}), runTf(chain, fMat({-2, 0, 3})));

    for (const char* op : {"Identity", "Switch"})
    {
        for (const char* sfx : {"", ":0"})
        {
            SCOPED_TRACE(std::string(op) + sfx);
            const bool isSwitch = std::string(op) == "Switch";
            const std::vector<std::string> sInputs = isSwitch
                ? std::vector<std::string>{"x", "p"}
                : std::vector<std::string>{"x"};
            const std::string pre = pbPh() +
                                    (isSwitch ? pbPh("p", 10) : std::string()) +
                                    pbNode("s", op, sInputs, pbT());
            const Mat inp = fMat({-2, 3});
            const std::string ok = pre + pbNode("sum", "Add", {"x", std::string("s") + sfx}, pbT());
            normAssert(inp * 2.f, runTf(ok, inp, "x"));

            const std::string bad = pre + pbNode("sum", "Add", {"x", std::string("^s") + sfx}, pbT());
            EXPECT_THROW(readNetFromTensorflow(bad.data(), bad.size()), cv::Exception);
        }
    }
}

TEST_F(Test_Graph_Simplifier, TensorFlowTensorContentAndSubgraphConstants)
{
    const std::string f1 = pbRaw<float>({1.f});
    const std::string h1("\x00\x3c", 2);
    const std::string shp22 = pbRaw<int32_t>({2, 2});
    const std::string d22 = pbRaw<double>({2.0, 2.0});

    auto kerasReshape = [&](const std::string& in, const std::string& d0Attr) {
        return pbNode("shape", "Shape", {in}, pbT()) +
               pbSlice("ss", 0, 1) +
               pbNode("d0", "Const", {}, d0Attr) +
               pbConst("d1", 3, {}, pbRaw<int32_t>({2})) +
               pbConst("d2", 3, {}, pbRaw<int32_t>({3})) +
               pbNode("pack", "Pack", {"ss", "d0", "d1", "d2"}, pbT(3)) +
               pbNode("reshape", "Reshape", {in, "pack"}, pbT());
    };
    auto resizeDown = [&](const std::string& fAttr) {
        std::string g = pbPh() + pbNode("shape", "Shape", {"x"}, pbT());
        for (int i = 0; i < 2; ++i)
        {
            const std::string s = i ? "1" : "0";
            g += pbSlice("ss" + s, 1 + i, 2 + i) +
                 pbNode("f" + s, "Const", {}, fAttr) +
                 pbNode("c" + s, "Cast", {"ss" + s}) +
                 pbNode("d" + s, "RealDiv", {"c" + s, "f" + s}, pbT(2)) +
                 pbNode("r" + s, "Cast", {"d" + s});
        }
        return g +
               pbNode("sz", "Pack", {"r0", "r1"}, pbT(3)) +
               pbNode("rz", "ResizeBilinear", {"x", "sz"}, pbT());
    };
    auto biasG = [&](int dt, const std::string& raw) {
        return pbPh() + pbConst("b", dt, {1}, raw) + pbNode("y", "BiasAdd", {"x", "b"}, pbT());
    };
    auto reshapeG = [&](const std::string& raw) {
        return pbPh() + pbConst("s", 3, {2}, raw) + pbNode("y", "Reshape", {"x", "s"}, pbT());
    };

    const std::string okR = pbPh() +
                            pbNode("id", "Identity", {"x"}, pbT()) +
                            pbNode("relu", "Relu", {"x", "^id"}, pbT()) +
                            kerasReshape("relu", pbVal(3, {}, pbRaw<int32_t>({1})));
    Net rnet = readNetFromTensorflow(okR.data(), okR.size());
    EXPECT_EQ(rnet.getLayerId("pack"), -1);
    EXPECT_GT(rnet.getLayerId("reshape"), 0);
    rnet.setInput(fMat({-2, 3, 3, 3, 3, 3}, {1, 1, 2, 3}));
    normAssert(fMat({0, 3, 3, 3, 3, 3}, {1, 3, 1, 2}), rnet.forward());

    const Mat img4 = fMat({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}, {1, 1, 4, 4});
    normAssert(fMat({0, 2, 8, 10}, {1, 1, 2, 2}),
               runTf(resizeDown(pbVal(2, {}, d22.substr(0, 8))), img4));

    const Mat inp = fMat({-2, 0, 3, 7});
    for (const auto& g : {biasG(1, f1), biasG(19, h1)})
    {
        normAssert(inp + 1.f, runTf(g, inp));
    }
    normAssert(inp.reshape(1, 2), runTf(reshapeG(shp22), inp));

    struct BadCase
    {
        std::string g;
        const char* msg;
    };
    const BadCase bad[] = {
        {pbPh() + kerasReshape("x", pbAttrT("dtype", 3)), "find(\"value\")"},
        {pbPh() + kerasReshape("x", pbVal(3, {2}, shp22)), "'dimMat.total()' is 2"},
        {pbPh() + kerasReshape("x", pbVal(1, {}, f1)), "CV_32SC1"},
        {resizeDown(pbVal(2, {}, d22.substr(0, 7))), "content.size() % sizeof(double) == 0"},
        {resizeDown(pbVal(2, {}, d22.substr(0, 12))), "content.size() % sizeof(double) == 0"},
        {resizeDown(pbVal(2, {2}, d22)), "'factorMat.total()' is 2"},
        {resizeDown(pbVal(1, {}, pbRaw<float>({2.f}))), "CV_64FC1"},
        {resizeDown(pbAttrT("dtype", 2)), "find(\"value\")"},
        {biasG(1, f1.substr(0, 3)), "content.size() % sizeof(float) == 0"},
        {biasG(1, f1 + f1.substr(0, 2)), "content.size() % sizeof(float) == 0"},
        {biasG(19, h1 + h1.substr(0, 1)), "content.size() % kHalfSize == 0"},
        {reshapeG(shp22.substr(0, 7)), "content.size() % sizeof(int32_t) == 0"},
    };
    for (const auto& c : bad)
    {
        CV_TEST_EXPECT_EXCEPTION_MESSAGE(readNetFromTensorflow(c.g.data(), c.g.size()), c.msg);
    }
}

TEST_F(Test_Graph_Simplifier, TensorFlowReLU6KerasBounds)
{
    auto fAttr = [](float v) {
        return pbVal(1, {}, pbRaw<float>({v}));
    };
    auto mk = [&](const std::string& maxA, const std::string& clipA) {
        return pbPh() +
               pbNode("relu", "Relu", {"x"}, pbT()) +
               pbNode("max_v", "Const", {}, maxA) +
               pbNode("clip_v", "Const", {}, clipA) +
               pbNode("min", "Minimum", {"relu", "max_v"}, pbT()) +
               pbNode("max", "Maximum", {"min", "clip_v"}, pbT());
    };
    const Mat inp = fMat({-2, 0, 3, 7});
    struct BoundCase
    {
        float maxV;
        float clipV;
        bool fused;
        Mat exp;
    };
    const BoundCase cases[] = {
        {6.f, 0.f, true, fMat({0, 0, 3, 6})},
        {6.f, 1.f, false, fMat({1, 1, 3, 6})},
        {6.f, -1.f, false, fMat({0, 0, 3, 6})},
        {5.f, 0.f, false, fMat({0, 0, 3, 5})},
    };
    for (const auto& c : cases)
    {
        const std::string g = mk(fAttr(c.maxV), fAttr(c.clipV));
        Net n = readNetFromTensorflow(g.data(), g.size());
        EXPECT_EQ(n.getLayerId("relu") == -1, c.fused);
        n.setInput(inp);
        normAssert(c.exp, n.forward());
    }

    struct BadBoundCase
    {
        std::string g;
        const char* msg;
    };
    const BadBoundCase bad[] = {
        {mk(fAttr(6.f), pbAttrT("dtype", 1)), "Input [clip_v]"},
        {mk(pbAttrT("dtype", 1), fAttr(0.f)), "Input [max_v]"},
        {mk(pbVal(2, {}, pbRaw<double>({6.0})), fAttr(0.f)), "CV_32FC1"},
        {mk(pbVal(1, {2}, pbRaw<float>({6.f, 5.f})), fAttr(0.f)), "'maxValue.total()' is 2"},
    };
    for (const auto& c : bad)
    {
        CV_TEST_EXPECT_EXCEPTION_MESSAGE(readNetFromTensorflow(c.g.data(), c.g.size()), c.msg);
    }
}

TEST_F(Test_Graph_Simplifier, TensorFlowSortMergeAndNoOpControlInputs)
{
    struct SortCase
    {
        const char* op;
        std::vector<std::string> inputs;
        std::vector<std::string> nodes;
    };
    const SortCase cases[] = {
        {"Merge", {"a", "^c"}, {"a"}},
        {"Merge", {"a", "^c"}, {"a", "c"}},
        {"Merge", {"a", "b:0", "^c"}, {"a", "b", "c"}},
        {"Merge", {"a", "b:0", "^c", "^d"}, {"a", "b", "c", "d"}},
        {"Merge", {"a", "^a"}, {"a"}},
        {"Merge", {"^c"}, {"c"}},
        {"Merge", {"^c"}, {}},
        {"Merge", {"", "a"}, {"a"}},
        {"RefMerge", {"a", "b:0", "^c"}, {"a", "b", "c"}},
        {"NoOp", {"^a"}, {"a"}},
        {"NoOp", {"^a", "^b"}, {"a", "b"}},
        {"NoOp", {"^a", "^a"}, {"a"}},
    };
    for (const auto& base : cases)
    {
        std::vector<std::string> ord = base.nodes;
        std::sort(ord.begin(), ord.end());
        do
        {
            std::string g = pbNode("m", base.op, base.inputs);
            for (const auto& n : ord)
            {
                g += pbPh(n);
            }
            const std::string mp = cv::tempfile(".pb");
            const std::string tp = cv::tempfile(".pbtxt");
            std::ofstream(mp.c_str(), std::ios::binary).write(g.data(), (std::streamsize)g.size());
            EXPECT_NO_THROW(writeTextGraph(mp, tp));
            std::ifstream ifs(tp.c_str());
            const std::string txt((std::istreambuf_iterator<char>(ifs)),
                                  std::istreambuf_iterator<char>());
            std::remove(mp.c_str());
            std::remove(tp.c_str());

            const size_t mPos = txt.find("name: \"m\"");
            ASSERT_NE(mPos, std::string::npos);
            bool hasData = false;
            bool dataFirst = false;
            for (const auto& in : base.inputs)
            {
                const bool ctrl = !in.empty() && in[0] == '^';
                std::string nm = in.substr(ctrl ? 1 : 0);
                nm = nm.substr(0, nm.rfind(':'));
                if (std::find(ord.begin(), ord.end(), nm) == ord.end())
                {
                    continue;
                }
                const size_t p = txt.find("name: \"" + nm + "\"");
                ASSERT_NE(p, std::string::npos) << nm;
                if (ctrl)
                {
                    EXPECT_LT(p, mPos) << nm;
                }
                else
                {
                    hasData = true;
                    dataFirst = dataFirst || p < mPos;
                }
            }
            if (hasData)
            {
                EXPECT_TRUE(dataFirst);
            }
        }
        while (std::next_permutation(ord.begin(), ord.end()));
    }

    const std::string mdl = pbConst("c", 1, {1}, pbRaw<float>({1.f}));
    const std::string cfg =
        "node { name: \"a\" op: \"Placeholder\" attr { key: \"dtype\" value { type: DT_FLOAT } } }"
        "node { name: \"merge\" op: \"Merge\" input: \"a\" input: \"^c\" }"
        "node { name: \"noop\" op: \"NoOp\" input: \"^a\" }";
    struct DiagGuard
    {
        DiagGuard()
        {
            enableModelDiagnostics(true);
            skipModelImport(true);
        }
        ~DiagGuard()
        {
            enableModelDiagnostics(false);
            skipModelImport(false);
        }
    };
    DiagGuard guard;
    EXPECT_NO_THROW(readNetFromTensorflow(mdl.data(), mdl.size(), cfg.data(), cfg.size()));
}

}}
