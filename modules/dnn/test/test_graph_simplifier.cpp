// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "test_precomp.hpp"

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

        // remove Const, Identity (output layer), __NetInputLayer__ (input layer),
        // TransformLayout (inserted by the block layout pass)
        layers.erase(std::remove_if(layers.begin(), layers.end(), [] (const std::string l) { return l == "Const" || l == "Identity" || l == "__NetInputLayer__" || l == "TransformLayout"; }), layers.end());
        // Instead of 'Tile', 'Expand' etc. we may now have 'Tile2', 'Expand2' etc.
        // We should correctly match them with the respective patterns
        for (auto& l: layers) {
            if (!l.empty() && l[l.size()-1] == '2')
                l = l.substr(0, l.size()-1);
        }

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
    /* Test for 4 subgraphs:
        - UpsampleSubgraph
        - ResizeSubgraph1
        - ResizeSubgraph2
        - ResizeSubgraph3
    */
    test("upsample_unfused_torch1.2", std::vector<std::string>{"BatchNorm", "Cast", "Concat", "Floor", "Gather", "NaryEltwise", "Resize", "Shape", "Slice", "Unsqueeze"});
    // In the models below the BatchNorm is folded into the preceding convolution by fuseBN().
    test("resize_nearest_unfused_opset11_torch1.3", std::vector<std::string>{"Cast", "Concat", "Conv", "Floor", "Gather", "NaryEltwise", "Resize", "Shape", "Unsqueeze"});
    test("resize_nearest_unfused_opset11_torch1.4", std::vector<std::string>{"Cast", "Concat", "Conv", "Floor", "Gather", "NaryEltwise", "Resize", "Shape", "Slice", "Unsqueeze"});
    test("upsample_unfused_opset9_torch1.4", std::vector<std::string>{"Cast", "Concat", "Conv", "Floor", "Gather", "NaryEltwise", "Resize", "Shape", "Slice", "Unsqueeze"});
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

// ONNX opset 17: c * HardSigmoid(x) is not HardSwish(x).
// Two outputs of a Split are also distinct tensors, despite sharing a producer.
TEST_F(Test_Graph_Simplifier, HardSwishRequiresSameTensor)
{
    const std::vector<uchar> model = {
        0x08, 0x08, 0x3a, 0xdf, 0x03, 0x0a, 0x34, 0x0a, 0x01, 0x78, 0x12, 0x01, 0x68, 0x22, 0x0b, 0x48,
        0x61, 0x72, 0x64, 0x53, 0x69, 0x67, 0x6d, 0x6f, 0x69, 0x64, 0x2a, 0x0f, 0x0a, 0x05, 0x61, 0x6c,
        0x70, 0x68, 0x61, 0x15, 0xab, 0xaa, 0x2a, 0x3e, 0xa0, 0x01, 0x01, 0x2a, 0x0e, 0x0a, 0x04, 0x62,
        0x65, 0x74, 0x61, 0x15, 0x00, 0x00, 0x00, 0x3f, 0xa0, 0x01, 0x01, 0x0a, 0x16, 0x0a, 0x01, 0x63,
        0x0a, 0x01, 0x68, 0x12, 0x09, 0x64, 0x69, 0x66, 0x66, 0x65, 0x72, 0x65, 0x6e, 0x74, 0x22, 0x03,
        0x4d, 0x75, 0x6c, 0x0a, 0x11, 0x0a, 0x01, 0x68, 0x0a, 0x01, 0x78, 0x12, 0x04, 0x73, 0x61, 0x6d,
        0x65, 0x22, 0x03, 0x4d, 0x75, 0x6c, 0x0a, 0x2b, 0x0a, 0x04, 0x70, 0x61, 0x69, 0x72, 0x0a, 0x02,
        0x73, 0x70, 0x12, 0x04, 0x6c, 0x65, 0x66, 0x74, 0x12, 0x05, 0x72, 0x69, 0x67, 0x68, 0x74, 0x22,
        0x05, 0x53, 0x70, 0x6c, 0x69, 0x74, 0x2a, 0x0b, 0x0a, 0x04, 0x61, 0x78, 0x69, 0x73, 0x18, 0x01,
        0xa0, 0x01, 0x02, 0x0a, 0x38, 0x0a, 0x04, 0x6c, 0x65, 0x66, 0x74, 0x12, 0x02, 0x73, 0x68, 0x22,
        0x0b, 0x48, 0x61, 0x72, 0x64, 0x53, 0x69, 0x67, 0x6d, 0x6f, 0x69, 0x64, 0x2a, 0x0f, 0x0a, 0x05,
        0x61, 0x6c, 0x70, 0x68, 0x61, 0x15, 0xab, 0xaa, 0x2a, 0x3e, 0xa0, 0x01, 0x01, 0x2a, 0x0e, 0x0a,
        0x04, 0x62, 0x65, 0x74, 0x61, 0x15, 0x00, 0x00, 0x00, 0x3f, 0xa0, 0x01, 0x01, 0x0a, 0x21, 0x0a,
        0x02, 0x73, 0x68, 0x0a, 0x05, 0x72, 0x69, 0x67, 0x68, 0x74, 0x12, 0x0f, 0x73, 0x70, 0x6c, 0x69,
        0x74, 0x5f, 0x64, 0x69, 0x66, 0x66, 0x65, 0x72, 0x65, 0x6e, 0x74, 0x22, 0x03, 0x4d, 0x75, 0x6c,
        0x0a, 0x1b, 0x0a, 0x04, 0x6c, 0x65, 0x66, 0x74, 0x0a, 0x02, 0x73, 0x68, 0x12, 0x0a, 0x73, 0x70,
        0x6c, 0x69, 0x74, 0x5f, 0x73, 0x61, 0x6d, 0x65, 0x22, 0x03, 0x4d, 0x75, 0x6c, 0x12, 0x01, 0x67,
        0x2a, 0x1a, 0x08, 0x02, 0x10, 0x07, 0x42, 0x02, 0x73, 0x70, 0x4a, 0x10, 0x04, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x5a, 0x13, 0x0a, 0x01,
        0x78, 0x12, 0x0e, 0x0a, 0x0c, 0x08, 0x01, 0x12, 0x08, 0x0a, 0x02, 0x08, 0x01, 0x0a, 0x02, 0x08,
        0x04, 0x5a, 0x13, 0x0a, 0x01, 0x63, 0x12, 0x0e, 0x0a, 0x0c, 0x08, 0x01, 0x12, 0x08, 0x0a, 0x02,
        0x08, 0x01, 0x0a, 0x02, 0x08, 0x04, 0x5a, 0x16, 0x0a, 0x04, 0x70, 0x61, 0x69, 0x72, 0x12, 0x0e,
        0x0a, 0x0c, 0x08, 0x01, 0x12, 0x08, 0x0a, 0x02, 0x08, 0x01, 0x0a, 0x02, 0x08, 0x08, 0x62, 0x1b,
        0x0a, 0x09, 0x64, 0x69, 0x66, 0x66, 0x65, 0x72, 0x65, 0x6e, 0x74, 0x12, 0x0e, 0x0a, 0x0c, 0x08,
        0x01, 0x12, 0x08, 0x0a, 0x02, 0x08, 0x01, 0x0a, 0x02, 0x08, 0x04, 0x62, 0x16, 0x0a, 0x04, 0x73,
        0x61, 0x6d, 0x65, 0x12, 0x0e, 0x0a, 0x0c, 0x08, 0x01, 0x12, 0x08, 0x0a, 0x02, 0x08, 0x01, 0x0a,
        0x02, 0x08, 0x04, 0x62, 0x21, 0x0a, 0x0f, 0x73, 0x70, 0x6c, 0x69, 0x74, 0x5f, 0x64, 0x69, 0x66,
        0x66, 0x65, 0x72, 0x65, 0x6e, 0x74, 0x12, 0x0e, 0x0a, 0x0c, 0x08, 0x01, 0x12, 0x08, 0x0a, 0x02,
        0x08, 0x01, 0x0a, 0x02, 0x08, 0x04, 0x62, 0x1c, 0x0a, 0x0a, 0x73, 0x70, 0x6c, 0x69, 0x74, 0x5f,
        0x73, 0x61, 0x6d, 0x65, 0x12, 0x0e, 0x0a, 0x0c, 0x08, 0x01, 0x12, 0x08, 0x0a, 0x02, 0x08, 0x01,
        0x0a, 0x02, 0x08, 0x04, 0x42, 0x04, 0x0a, 0x00, 0x10, 0x11,
    };
    Net net = readNetFromONNX(model, ENGINE_OPENCV);
    float xData[] = {-3.f, -1.f, 0.f, 2.f};
    float cData[] = {10.f, 8.f, 6.f, -4.f};
    float pairData[] = {-3.f, -1.f, 0.f, 2.f, 10.f, 8.f, 6.f, -4.f};
    const Mat x(1, 4, CV_32F, xData);
    const Mat c(1, 4, CV_32F, cData);
    const Mat pair(1, 8, CV_32F, pairData);
    net.setInput(x, "x");
    net.setInput(c, "c");
    net.setInput(pair, "pair");

    const std::vector<std::string> names = {"different", "same", "split_different", "split_same"};
    std::vector<Mat> outputs;
    net.forward(outputs, names);
    ASSERT_EQ(outputs.size(), names.size());
    float gateData[] = {0.f, 1.f / 3.f, 0.5f, 5.f / 6.f};
    const Mat gate(1, 4, CV_32F, gateData);
    const Mat different = c.mul(gate);
    const Mat same = x.mul(gate);
    EXPECT_LE(cv::norm(outputs[0], different, NORM_INF), 1e-5);
    EXPECT_LE(cv::norm(outputs[1], same, NORM_INF), 1e-5);
    EXPECT_LE(cv::norm(outputs[2], different, NORM_INF), 1e-5);
    EXPECT_LE(cv::norm(outputs[3], same, NORM_INF), 1e-5);

    std::vector<std::string> layers;
    net.getLayerTypes(layers);
    EXPECT_NE(std::find(layers.begin(), layers.end(), "HardSwish"), layers.end());
    EXPECT_NE(std::find(layers.begin(), layers.end(), "HardSigmoid"), layers.end());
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
    const std::string expected = "Gemm";
    test("biased_matmul", expected);
}

}}
