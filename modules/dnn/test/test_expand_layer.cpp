// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "test_precomp.hpp"
#include <opencv2/dnn/shape_utils.hpp>

namespace opencv_test { namespace {

static Ptr<Layer> createExpandLayer(const std::vector<int>& targetShape, bool constInput1d)
{
    LayerParams params;
    params.type = "Expand";
    params.name = "expand";
    params.set("shape", DictValue::arrayInt(targetShape.data(), (int)targetShape.size()));
    params.set("const_input_1d", constInput1d);
    return LayerFactory::createLayerInstance(params.type, params);
}

// Runs the layer the way the ONNX importer folds a constant Expand:
// getMemoryShapes(), finalize() and forward() on the same input.
static Mat runExpand(const std::vector<int>& targetShape, bool constInput1d, const Mat& input)
{
    Ptr<Layer> layer = createExpandLayer(targetShape, constInput1d);
    EXPECT_FALSE(layer.empty());
    std::vector<MatShape> outShapes, internalShapes;
    layer->getMemoryShapes(std::vector<MatShape>(1, shape(input)), 0, outShapes, internalShapes);
    EXPECT_EQ(outShapes.size(), 1u);
    std::vector<Mat> inputs(1, input), outputs(1), internals;
    outputs[0].create(outShapes[0], input.type());
    layer->finalize(inputs, outputs);
    layer->forward(inputs, outputs, internals);
    return outputs[0];
}

static std::string forwardError(const Ptr<Layer>& layer, const std::vector<Mat>& inputs, std::vector<Mat>& outputs)
{
    std::vector<Mat> internals;
    try
    {
        layer->forward(inputs, outputs, internals);
    }
    catch (const cv::Exception& e)
    {
        return e.what();
    }
    return std::string();
}

// Byte-exact comparison of two continuous Mats of the same type and element count.
static void expectSameValues(const Mat& out, const Mat& expected)
{
    ASSERT_EQ(out.type(), expected.type());
    ASSERT_EQ(out.total(), expected.total());
    ASSERT_TRUE(out.isContinuous() && expected.isContinuous());
    EXPECT_EQ(0, std::memcmp(out.data, expected.data, out.total() * out.elemSize()));
}

// A 1D shape [n] is held as an [n, 1] Mat, so only the element count is compared for it.
static void expectShape(const Mat& out, const MatShape& expectedShape)
{
    if (expectedShape.size() == 1)
        ASSERT_EQ(out.total(), (size_t)expectedShape[0]);
    else
        ASSERT_EQ(shape(out), expectedShape);
}

static void expectAllEqual(const Mat& out, const MatShape& expectedShape, float value)
{
    expectShape(out, expectedShape);
    ASSERT_EQ(out.type(), CV_32F);
    const float* data = out.ptr<float>();
    for (size_t i = 0; i < out.total(); i++)
        ASSERT_EQ(data[i], value) << "element " << i;
}

// A constant rank-1 tensor with a single element is broadcast to every element of the
// output. The copy must not read more than the one element that the input holds.
TEST(Layer_Expand, ConstantUnitRank1Broadcast)
{
    const int sizes[] = {1, 3, 16, 4096};
    for (size_t k = 0; k < sizeof(sizes) / sizeof(sizes[0]); k++)
    {
        const int n = sizes[k];
        SCOPED_TRACE(cv::format("last dimension %d", n));
        Mat unit(1, 1, CV_32F, Scalar(7.5f));  // a constant [1] tensor is held as a [1, 1] Mat
        expectAllEqual(runExpand({1, n}, true, unit), MatShape({1, n}), 7.5f);
        expectAllEqual(runExpand({2, n}, true, unit), MatShape({2, n}), 7.5f);
        expectAllEqual(runExpand({n}, true, unit), MatShape({n}), 7.5f);
    }
}

// Valid expansions that must keep their result: the input already has the last dimension
// of the target, or the target has a last dimension of 1.
TEST(Layer_Expand, ConstantRank1Broadcast)
{
    Mat vec = (Mat_<float>(3, 1) << 1.f, 2.f, 3.f);

    Mat out = runExpand({2, 3}, true, vec);
    ASSERT_EQ(shape(out), MatShape({2, 3}));
    Mat expected = (Mat_<float>(2, 3) << 1.f, 2.f, 3.f, 1.f, 2.f, 3.f);
    expectSameValues(out, expected);

    out = runExpand({2, 1}, true, vec);
    ASSERT_EQ(shape(out), MatShape({2, 3}));
    expectSameValues(out, expected);

    // the target has the same number of elements as the input
    out = runExpand({3}, true, vec);
    expectShape(out, MatShape({3}));
    expectSameValues(out, vec);

    // other element types go through the same byte copy
    Mat ivec = (Mat_<int>(3, 1) << 10, 20, 30);
    Mat iout = runExpand({2, 3}, true, ivec);
    ASSERT_EQ(shape(iout), MatShape({2, 3}));
    const int* idata = iout.ptr<int>();
    for (int i = 0; i < 6; i++)
        EXPECT_EQ(idata[i], 10 * (i % 3 + 1));

    // inputs that are not constant rank-1 tensors keep going through cv::broadcast
    Mat row = (Mat_<float>(1, 3) << 1.f, 2.f, 3.f);
    out = runExpand({2, 3}, false, row);
    ASSERT_EQ(shape(out), MatShape({2, 3}));
    expectSameValues(out, expected);

    Mat unit(1, 1, CV_32F, Scalar(7.5f));
    expectAllEqual(runExpand({2, 3}, false, unit), MatShape({2, 3}), 7.5f);
}

// An initializer without a payload reaches the layer as an empty Mat without dimensions, and
// a constant rank-1 input reads its first dimension.
TEST(Layer_Expand, ConstantRank1EmptyInput)
{
    Ptr<Layer> layer = createExpandLayer({2, 3}, true);
    ASSERT_FALSE(layer.empty());
    std::vector<MatShape> outShapes, internalShapes;
    std::vector<Mat> internals;

    EXPECT_THROW(layer->getMemoryShapes(std::vector<MatShape>(1, MatShape()), 0, outShapes, internalShapes),
                 cv::Exception);
    EXPECT_THROW(layer->getMemoryShapes(std::vector<MatShape>(1, MatShape({0, 1})), 0, outShapes, internalShapes),
                 cv::Exception);

    // a target whose last dimension is 1 would otherwise broadcast the zero dimension away
    Ptr<Layer> toOne = createExpandLayer({1}, true);
    ASSERT_FALSE(toOne.empty());
    EXPECT_THROW(toOne->getMemoryShapes(std::vector<MatShape>(1, MatShape({0, 1})), 0, outShapes, internalShapes),
                 cv::Exception);

    std::vector<Mat> outputs(1, Mat(2, 3, CV_32F));
    EXPECT_THROW(layer->finalize(std::vector<Mat>(1, Mat()), outputs), cv::Exception);
    EXPECT_THROW(layer->finalize(std::vector<Mat>(1, Mat(0, 1, CV_32F)), outputs), cv::Exception);

    // forward() on a zero-element input must not read from it either
    std::vector<Mat> good(1, Mat(3, 1, CV_32F, Scalar(1.f)));
    layer->finalize(good, outputs);
    EXPECT_THROW(layer->forward(std::vector<Mat>(1, Mat(0, 1, CV_32F)), outputs, internals), cv::Exception);
}

// The output size is computed in size_t, and the copy is bounded by the output Mat.
TEST(Layer_Expand, OutputSizeMismatchAndOverflow)
{
    const int big = std::numeric_limits<int>::max();
    Ptr<Layer> huge = createExpandLayer({big, big, big}, false);
    ASSERT_FALSE(huge.empty());
    std::vector<Mat> hugeInputs(1, Mat(1, 1, CV_32F, Scalar(1.f))), hugeOutputs(1, Mat(1, 1, CV_32F));
    huge->finalize(hugeInputs, hugeOutputs);
    EXPECT_NE(forwardError(huge, hugeInputs, hugeOutputs).find("DNN/Expand: output size overflow"), std::string::npos);

    // an output Mat that is smaller than the expanded shape
    Ptr<Layer> layer = createExpandLayer({2, 3}, true);
    ASSERT_FALSE(layer.empty());
    std::vector<Mat> inputs(1, Mat(3, 1, CV_32F, Scalar(1.f)));
    std::vector<Mat> shortOutputs(1, Mat(1, 3, CV_32F, Scalar(0.f)));
    layer->finalize(inputs, shortOutputs);
    EXPECT_NE(forwardError(layer, inputs, shortOutputs).find("DNN/Expand: output size does not match"), std::string::npos);

    // a negative dimension that survives finalize() is rejected instead of becoming a huge size
    Ptr<Layer> negative = createExpandLayer({-1, 1, 2}, false);
    ASSERT_FALSE(negative.empty());
    std::vector<Mat> negInputs(1, Mat(1, 2, CV_32F, Scalar(1.f))), negOutputs(1, Mat(1, 2, CV_32F));
    negative->finalize(negInputs, negOutputs);
    EXPECT_NE(forwardError(negative, negInputs, negOutputs).find("DNN/Expand: shape dimension must not be negative"),
              std::string::npos);

    // an output Mat whose element size differs from the input's
    std::vector<Mat> wideOutputs(1, Mat(2, 3, CV_64F, Scalar(0.)));
    layer->finalize(inputs, wideOutputs);
    EXPECT_NE(forwardError(layer, inputs, wideOutputs).find("DNN/Expand: input and output element size must match"),
              std::string::npos);

    // a constant rank-1 input that does not fit the last dimension
    std::vector<Mat> badInputs(1, Mat(2, 1, CV_32F, Scalar(1.f)));
    std::vector<Mat> outputs(1, Mat(2, 3, CV_32F, Scalar(0.f)));
    layer->finalize(inputs, outputs);
    EXPECT_NE(forwardError(layer, badInputs, outputs).find("DNN/Expand: constant 1D input does not match"), std::string::npos);
}

// OpenCV 5.x imports Expand through a different code path, these tests cover the 4.x importer.
#if CV_VERSION_MAJOR < 5

// Minimal protobuf encoding of ONNX models. Field numbers follow ONNX ModelProto, GraphProto,
// NodeProto, TensorProto and ValueInfoProto.
static std::string pbVarint(uint64_t value)
{
    std::string out;
    while (value > 127)
    {
        out.push_back((char)((value & 0x7f) | 0x80));
        value >>= 7;
    }
    out.push_back((char)value);
    return out;
}

static std::string pbInt(int number, int64_t value)
{
    return pbVarint((uint64_t)number << 3) + pbVarint((uint64_t)value);
}

static std::string pbBytes(int number, const std::string& value)
{
    return pbVarint(((uint64_t)number << 3) | 2) + pbVarint(value.size()) + value;
}

static std::string onnxTensor(const std::string& name, const std::vector<int>& dims, int type, const std::string& raw)
{
    std::string out;
    for (size_t i = 0; i < dims.size(); i++)
        out += pbInt(1, dims[i]);
    out += pbInt(2, type) + pbBytes(8, name);
    if (!raw.empty())
        out += pbBytes(9, raw);
    return out;
}

static std::string onnxValueInfo(const std::string& name, const std::vector<int>& dims)
{
    // A negative entry in dims is written as a dynamic (dim_param) dimension.
    std::string shapeProto;
    for (size_t i = 0; i < dims.size(); i++)
        shapeProto += pbBytes(1, dims[i] < 0 ? pbBytes(2, cv::format("d%d", (int)i)) : pbInt(1, dims[i]));
    return pbBytes(1, name) + pbBytes(2, pbBytes(1, pbInt(1, 1 /*FLOAT*/) + pbBytes(2, shapeProto)));
}

static std::string onnxNode(const std::vector<std::string>& inputs, const std::string& output, const std::string& opType)
{
    std::string out;
    for (size_t i = 0; i < inputs.size(); i++)
        out += pbBytes(1, inputs[i]);
    return out + pbBytes(2, output) + pbBytes(3, opType + "_node") + pbBytes(4, opType);
}

static std::string rawFloats(const std::vector<float>& values)
{
    std::string raw;  // raw_data is little-endian
    for (size_t i = 0; i < values.size(); i++)
    {
        uint32_t bits;
        std::memcpy(&bits, &values[i], sizeof(bits));
        for (int b = 0; b < 4; b++)
            raw.push_back((char)((bits >> (8 * b)) & 0xff));
    }
    return raw;
}

static std::string rawInt64s(const std::vector<int>& values)
{
    std::string raw;
    for (size_t i = 0; i < values.size(); i++)
    {
        uint64_t bits = (uint64_t)(int64_t)values[i];
        for (int b = 0; b < 8; b++)
            raw.push_back((char)((bits >> (8 * b)) & 0xff));
    }
    return raw;
}

// y = Expand(x, shape); z = Add(y, w), where x and shape are initializers and w is the graph input.
// Expand has two constant inputs, so the importer folds it into a constant.
// outShape is the shape of y, and w and z have the same shape.
static std::string constantExpandModel(const std::vector<int>& dataDims, const std::vector<float>& data,
                                       const std::vector<int>& shape, const std::vector<int>& outShape)
{
    std::string graph = pbBytes(1, onnxNode({"x", "shape"}, "y", "Expand"));
    graph += pbBytes(1, onnxNode({"y", "w"}, "z", "Add"));
    graph += pbBytes(2, "expand_constant");
    graph += pbBytes(5, onnxTensor("x", dataDims, 1 /*FLOAT*/, rawFloats(data)));
    graph += pbBytes(5, onnxTensor("shape", std::vector<int>(1, (int)shape.size()), 7 /*INT64*/, rawInt64s(shape)));
    graph += pbBytes(11, onnxValueInfo("w", outShape));
    graph += pbBytes(12, onnxValueInfo("z", outShape));
    return pbInt(1, 8) + pbBytes(7, graph) + pbBytes(8, pbInt(2, 13));
}

// y = Expand(x, shape), where x is the graph input and shape is an initializer.
static std::string runtimeExpandModel(const std::vector<int>& inputDims, const std::vector<int>& shape,
                                      const std::vector<int>& outShape)
{
    std::string graph = pbBytes(1, onnxNode({"x", "shape"}, "y", "Expand"));
    graph += pbBytes(2, "expand_runtime");
    graph += pbBytes(5, onnxTensor("shape", std::vector<int>(1, (int)shape.size()), 7 /*INT64*/, rawInt64s(shape)));
    graph += pbBytes(11, onnxValueInfo("x", inputDims));
    graph += pbBytes(12, onnxValueInfo("y", outShape));
    return pbInt(1, 8) + pbBytes(7, graph) + pbBytes(8, pbInt(2, 13));
}

static Mat forwardNet(const std::string& model, const Mat& input)
{
    Net net = readNetFromONNX(model.data(), model.size());
    net.setPreferableBackend(DNN_BACKEND_OPENCV);
    net.setInput(input);
    return net.forward();
}

TEST(Test_ONNX_Expand, ConstantUnitRank1)
{
    // x = {7.5} with shape [1] is expanded to [1, n]. All n outputs are x[0].
    const int sizes[] = {3, 16, 4096};
    for (size_t k = 0; k < sizeof(sizes) / sizeof(sizes[0]); k++)
    {
        const int n = sizes[k];
        SCOPED_TRACE(cv::format("last dimension %d", n));
        const std::string model = constantExpandModel({1}, {7.5f}, {1, n}, {1, n});
        Mat out = forwardNet(model, Mat::zeros(1, n, CV_32F));
        expectAllEqual(out, MatShape({1, n}), 7.5f);
    }
}

TEST(Test_ONNX_Expand, ConstantRank1Controls)
{
    {
        const std::string model = constantExpandModel({3}, {1.f, 2.f, 3.f}, {2, 3}, {2, 3});
        Mat out = forwardNet(model, Mat::zeros(2, 3, CV_32F));
        Mat expected = (Mat_<float>(2, 3) << 1.f, 2.f, 3.f, 1.f, 2.f, 3.f);
        ASSERT_EQ(shape(out), shape(expected));
        expectSameValues(out, expected);
    }
    {
        // a scalar initializer
        const std::string model = constantExpandModel(std::vector<int>(), {7.5f}, {2, 3}, {2, 3});
        expectAllEqual(forwardNet(model, Mat::zeros(2, 3, CV_32F)), MatShape({2, 3}), 7.5f);
    }
}

TEST(Test_ONNX_Expand, ConstantEmptyRank1Initializer)
{
    // A zero-element initializer (dims = [0]) has no payload, and the importer holds it as an
    // empty Mat. Loading the model must fail with an exception.
    const std::string model = constantExpandModel({0}, std::vector<float>(), {1}, {1});
    EXPECT_THROW(readNetFromONNX(model.data(), model.size()), cv::Exception);

    // A malformed model with zero dimensions and a payload for one element is rejected as well.
    const std::string malformed = constantExpandModel({0}, {1.f}, {1}, {1});
    EXPECT_THROW(readNetFromONNX(malformed.data(), malformed.size()), cv::Exception);
}

TEST(Test_ONNX_Expand, RuntimeInputs)
{
    // Expand of a graph input is not folded, and graph inputs with a dynamic dimension reach
    // shape inference with a placeholder shape. These keep working.
    {
        const std::string model = runtimeExpandModel({2, 1}, {2, 3}, {2, 3});
        Mat inp = (Mat_<float>(2, 1) << 3.f, 5.f);
        Mat out = forwardNet(model, inp);
        Mat expected = (Mat_<float>(2, 3) << 3.f, 3.f, 3.f, 5.f, 5.f, 5.f);
        ASSERT_EQ(shape(out), shape(expected));
        expectSameValues(out, expected);
    }
    {
        const std::string model = runtimeExpandModel({-1, 1}, {1, 3}, {-1, 3});
        Mat inp = (Mat_<float>(2, 1) << 3.f, 5.f);
        Mat out = forwardNet(model, inp);
        Mat expected = (Mat_<float>(2, 3) << 3.f, 3.f, 3.f, 5.f, 5.f, 5.f);
        ASSERT_EQ(shape(out), shape(expected));
        expectSameValues(out, expected);
    }
    {
        const std::string model = runtimeExpandModel(std::vector<int>(), {2, 3}, {2, 3});
        Mat out = forwardNet(model, Mat(1, 1, CV_32F, Scalar(2.5f)));
        expectAllEqual(out, MatShape({2, 3}), 2.5f);
    }
}
#endif

}}  // namespace
