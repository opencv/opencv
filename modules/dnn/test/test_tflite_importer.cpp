// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

/*
Test for TFLite models loading
*/

#include "test_precomp.hpp"
#include "npy_blob.hpp"

#include <opencv2/dnn/layer.details.hpp>  // CV_DNN_REGISTER_LAYER_CLASS
#include <opencv2/dnn/utils/debug_utils.hpp>
#include <opencv2/dnn/shape_utils.hpp>

#ifdef OPENCV_TEST_DNN_TFLITE

#include "schema_generated.h"

namespace opencv_test { namespace {

using namespace cv;
using namespace cv::dnn;

class Test_TFLite : public DNNTestLayer {
public:
    void testModel(Net& net, const std::string& modelName, const Mat& input, double l1 = 0, double lInf = 0);
    void testModel(const std::string& modelName, const Mat& input, double l1 = 0, double lInf = 0);
    void testModel(const std::string& modelName, const Size& inpSize, double l1 = 0, double lInf = 0);
    void testLayer(const std::string& modelName, double l1 = 0, double lInf = 0);
};

void testInputShapes(const Net& net, const std::vector<Mat>& inps) {
    std::vector<MatShape> inLayerShapes;
    std::vector<MatShape> outLayerShapes;
    net.getLayerShapes(MatShape(), 0, inLayerShapes, outLayerShapes);
    ASSERT_EQ(inLayerShapes.size(), inps.size());

    for (int i = 0; i < inps.size(); ++i) {
        ASSERT_EQ(inLayerShapes[i], shape(inps[i]));
    }
}

void Test_TFLite::testModel(Net& net, const std::string& modelName, const Mat& input, double l1, double lInf)
{
    l1 = l1 ? l1 : default_l1;
    lInf = lInf ? lInf : default_lInf;

    net.setPreferableBackend(backend);
    net.setPreferableTarget(target);

    testInputShapes(net, {input});
    net.setInput(input);

    std::vector<String> outNames = net.getUnconnectedOutLayersNames();

    std::vector<Mat> outs;
    net.forward(outs, outNames);

    ASSERT_EQ(outs.size(), outNames.size());
    for (int i = 0; i < outNames.size(); ++i) {
        std::replace(outNames[i].begin(), outNames[i].end(), ':', '_');
        Mat ref = blobFromNPY(findDataFile(format("dnn/tflite/%s_out_%s.npy", modelName.c_str(), outNames[i].c_str())));
        // A workaround solution for the following cases due to inconsistent shape definitions.
        // The details please see: https://github.com/opencv/opencv/pull/25297#issuecomment-2039081369
        if (modelName == "face_landmark" || modelName == "selfie_segmentation") {
            ref = ref.reshape(1, 1);
            outs[i] = outs[i].reshape(1, 1);
        }
        normAssert(ref, outs[i], outNames[i].c_str(), l1, lInf);
    }
}

void Test_TFLite::testModel(const std::string& modelName, const Mat& input, double l1, double lInf)
{
    Net net = readNet(findDataFile("dnn/tflite/" + modelName + ".tflite", false));
    testModel(net, modelName, input, l1, lInf);
}

void Test_TFLite::testModel(const std::string& modelName, const Size& inpSize, double l1, double lInf)
{
    Mat input = imread(findDataFile("cv/shared/lena.png"));
    input = blobFromImage(input, 1.0 / 255, inpSize, 0, true);
    testModel(modelName, input, l1, lInf);
}

void Test_TFLite::testLayer(const std::string& modelName, double l1, double lInf)
{
    Mat inp = blobFromNPY(findDataFile("dnn/tflite/" + modelName + "_inp.npy"));
    Net net = readNet(findDataFile("dnn/tflite/" + modelName + ".tflite"));
    testModel(net, modelName, inp, l1, lInf);
}

// https://google.github.io/mediapipe/solutions/face_mesh
TEST_P(Test_TFLite, face_landmark)
{
    if (backend == DNN_BACKEND_CUDA && target == DNN_TARGET_CUDA_FP16)
        applyTestTag(CV_TEST_TAG_DNN_SKIP_CUDA_FP16);
    double l1 = 0.066, lInf = 0.21;
    if (target == DNN_TARGET_CPU_FP16 || target == DNN_TARGET_CUDA_FP16 || target == DNN_TARGET_OPENCL_FP16 || target == DNN_TARGET_MYRIAD ||
        (backend == DNN_BACKEND_INFERENCE_ENGINE_NGRAPH && target == DNN_TARGET_OPENCL))
    {
        l1 = 0.15;
        lInf = 0.82;
    }
    testModel("face_landmark", Size(192, 192), l1, lInf);
}

// https://google.github.io/mediapipe/solutions/face_detection
TEST_P(Test_TFLite, face_detection_short_range)
{
    double l1 = 0, lInf = 2e-4;
    if (target == DNN_TARGET_CPU_FP16 || target == DNN_TARGET_CUDA_FP16 || target == DNN_TARGET_OPENCL_FP16 || target == DNN_TARGET_MYRIAD ||
        (backend == DNN_BACKEND_INFERENCE_ENGINE_NGRAPH && target == DNN_TARGET_OPENCL))
    {
        l1 = 0.04;
        lInf = 0.8;
    }
    testModel("face_detection_short_range", Size(128, 128), l1, lInf);
}

// https://google.github.io/mediapipe/solutions/selfie_segmentation
TEST_P(Test_TFLite, selfie_segmentation)
{
    double l1 = 0.002, lInf = 0.24;
    if (target == DNN_TARGET_CPU_FP16 || target == DNN_TARGET_CUDA_FP16 || target == DNN_TARGET_OPENCL_FP16 || target == DNN_TARGET_MYRIAD ||
        (backend == DNN_BACKEND_INFERENCE_ENGINE_NGRAPH && target == DNN_TARGET_OPENCL))
    {
        l1 = 0.01;
        lInf = 0.48;
    }
    testModel("selfie_segmentation", Size(256, 256), l1, lInf);
}

TEST_P(Test_TFLite, max_unpooling)
{
    if (backend == DNN_BACKEND_CUDA)
        applyTestTag(CV_TEST_TAG_DNN_SKIP_CUDA);

#if defined(INF_ENGINE_RELEASE) && INF_ENGINE_VER_MAJOR_LT(2022010000)
        if (backend == DNN_BACKEND_INFERENCE_ENGINE_NGRAPH)
            applyTestTag(CV_TEST_TAG_DNN_SKIP_IE_NGRAPH, CV_TEST_TAG_DNN_SKIP_IE_VERSION);
#endif

    if (backend == DNN_BACKEND_INFERENCE_ENGINE_NGRAPH && target != DNN_TARGET_CPU) {
        if (target == DNN_TARGET_OPENCL_FP16) applyTestTag(CV_TEST_TAG_DNN_SKIP_IE_OPENCL_FP16, CV_TEST_TAG_DNN_SKIP_IE_NGRAPH);
        if (target == DNN_TARGET_OPENCL)      applyTestTag(CV_TEST_TAG_DNN_SKIP_IE_OPENCL, CV_TEST_TAG_DNN_SKIP_IE_NGRAPH);
        if (target == DNN_TARGET_MYRIAD)      applyTestTag(CV_TEST_TAG_DNN_SKIP_IE_MYRIAD, CV_TEST_TAG_DNN_SKIP_IE_NGRAPH);
    }

    if (backend == DNN_BACKEND_OPENCV && target == DNN_TARGET_OPENCL_FP16)
        applyTestTag(CV_TEST_TAG_DNN_SKIP_OPENCL_FP16);

    // Due Max Unpoling is a numerically unstable operation and small difference between frameworks
    // might lead to positional difference of maximal elements in the tensor, this test checks
    // behavior of Max Unpooling layer only.
    Net net = readNet(findDataFile("dnn/tflite/hair_segmentation.tflite", false));
    net.setPreferableBackend(backend);
    net.setPreferableTarget(target);

    Mat input = imread(findDataFile("cv/shared/lena.png"));
    cvtColor(input, input, COLOR_BGR2RGBA);
    input = input.mul(Scalar(1, 1, 1, 0));
    input = blobFromImage(input, 1.0 / 255);
    testInputShapes(net, {input});
    net.setInput(input);

    std::vector<std::vector<Mat> > outs;
    net.forward(outs, {"p_re_lu_1", "max_pooling_with_argmax2d", "conv2d_86", "max_unpooling2d_2"});

    ASSERT_EQ(outs.size(), 4);
    ASSERT_EQ(outs[0].size(), 1);
    ASSERT_EQ(outs[1].size(), 2);
    ASSERT_EQ(outs[2].size(), 1);
    ASSERT_EQ(outs[3].size(), 1);
    Mat poolInp = outs[0][0];
    Mat poolOut = outs[1][0];
    Mat poolIds = outs[1][1];
    Mat unpoolInp = outs[2][0];
    Mat unpoolOut = outs[3][0];

    ASSERT_EQ(poolInp.size, unpoolOut.size);
    ASSERT_EQ(poolOut.size, poolIds.size);
    ASSERT_EQ(poolOut.size, unpoolInp.size);

    ASSERT_EQ(countNonZero(poolInp), poolInp.total());

    for (int c = 0; c < 32; ++c) {
        float *poolInpData = poolInp.ptr<float>(0, c);
        float *poolOutData = poolOut.ptr<float>(0, c);
        float *poolIdsData = poolIds.ptr<float>(0, c);
        float *unpoolInpData = unpoolInp.ptr<float>(0, c);
        float *unpoolOutData = unpoolOut.ptr<float>(0, c);
        for (int y = 0; y < 64; ++y) {
            for (int x = 0; x < 64; ++x) {
                int maxIdx = (y * 128 + x) * 2;
                std::vector<int> indices{maxIdx + 1, maxIdx + 128, maxIdx + 129};
                std::string errMsg = format("Channel %d, y: %d, x: %d", c, y, x);
                for (int idx : indices) {
                    if (poolInpData[idx] > poolInpData[maxIdx]) {
                        EXPECT_EQ(unpoolOutData[maxIdx], 0.0f) << errMsg;
                        maxIdx = idx;
                    }
                }
                EXPECT_EQ(poolInpData[maxIdx], poolOutData[y * 64 + x]) << errMsg;
                if (backend != DNN_BACKEND_INFERENCE_ENGINE_NGRAPH) {
                    EXPECT_EQ(poolIdsData[y * 64 + x], (float)maxIdx) << errMsg;
                }
                EXPECT_EQ(unpoolOutData[maxIdx], unpoolInpData[y * 64 + x]) << errMsg;
            }
        }
    }
}

TEST_P(Test_TFLite, EfficientDet_int8) {
    if (target != DNN_TARGET_CPU || (backend != DNN_BACKEND_OPENCV &&
        backend != DNN_BACKEND_TIMVX && backend != DNN_BACKEND_INFERENCE_ENGINE_NGRAPH)) {
        throw SkipTestException("Only OpenCV, TimVX and OpenVINO targets support INT8 on CPU");
    }
    Net net = readNet(findDataFile("dnn/tflite/coco_efficientdet_lite0_v1_1.0_quant_2021_09_06.tflite", false));
    net.setPreferableBackend(backend);
    net.setPreferableTarget(target);

    Mat img = imread(findDataFile("dnn/dog416.png"));
    Mat blob = blobFromImage(img, 1.0, Size(320, 320));

    net.setInput(blob);
    Mat out = net.forward();
    Mat_<float> ref({3, 7}, {
        0, 7, 0.62890625, 0.6014542579650879, 0.13300055265426636, 0.8977657556533813, 0.292389452457428,
        0, 17, 0.56640625, 0.15983937680721283, 0.35905322432518005, 0.5155506730079651, 0.9409466981887817,
        0, 1, 0.5, 0.14357104897499084, 0.2240825891494751, 0.7183101177215576, 0.9140362739562988
    });
    normAssertDetections(ref, out, "", 0.5, 0.05, 0.1);
}

TEST_P(Test_TFLite, replicate_by_pack) {
    double l1 = 0, lInf = 0;
    if (backend == DNN_BACKEND_INFERENCE_ENGINE_NGRAPH && target == DNN_TARGET_OPENCL)
    {
        l1 = 4e-4;
        lInf = 2e-3;
    }
    testLayer("replicate_by_pack", l1, lInf);
}

TEST_P(Test_TFLite, split) {
    testLayer("split");
}

TEST_P(Test_TFLite, fully_connected) {
    if (backend == DNN_BACKEND_VKCOM)
        applyTestTag(CV_TEST_TAG_DNN_SKIP_VULKAN);
    testLayer("fully_connected");
}

TEST_P(Test_TFLite, permute) {
    testLayer("permutation_3d");
    // Temporarily disabled as TFLiteConverter produces a incorrect graph in this case
    //testLayer("permutation_4d_0123");
    testLayer("permutation_4d_0132");
    testLayer("permutation_4d_0213");
    testLayer("permutation_4d_0231");
}

TEST_P(Test_TFLite, global_average_pooling_2d) {
    testLayer("global_average_pooling_2d");
}

TEST_P(Test_TFLite, global_max_pooling_2d) {
    testLayer("global_max_pooling_2d");
}

TEST_P(Test_TFLite, leakyRelu) {
    testLayer("leakyRelu");
}

TEST_P(Test_TFLite, StridedSlice) {
    testLayer("strided_slice");
}

TEST_P(Test_TFLite, face_blendshapes)
{
    Mat inp = blobFromNPY(findDataFile("dnn/tflite/face_blendshapes_inp.npy"));
    testModel("face_blendshapes", inp);
}

TEST_P(Test_TFLite, maximum)
{
    Net net = readNetFromTFLite(findDataFile("dnn/tflite/maximum.tflite"));

    net.setPreferableBackend(backend);
    net.setPreferableTarget(target);

    Mat input_x = blobFromNPY(findDataFile("dnn/tflite/maximum_input_x.npy"));
    Mat input_y = blobFromNPY(findDataFile("dnn/tflite/maximum_input_y.npy"));

    net.setInput(input_x, "x");
    net.setInput(input_y, "y");

    Mat out = net.forward();
    Mat ref = blobFromNPY(findDataFile("dnn/tflite/maximum_output.npy"));

    double l1 = 1e-5;
    double lInf = 1e-4;

    if (target == DNN_TARGET_CUDA_FP16 || target == DNN_TARGET_OPENCL_FP16)
    {
        l1 = 1e-3;
        lInf = 1e-3;
    }

    normAssert(ref, out, "", l1, lInf);
}

TEST_P(Test_TFLite, minimum)
{
    Net net = readNetFromTFLite(findDataFile("dnn/tflite/minimum.tflite"));

    net.setPreferableBackend(backend);
    net.setPreferableTarget(target);

    Mat input_x = blobFromNPY(findDataFile("dnn/tflite/minimum_input_x.npy"));
    Mat input_y = blobFromNPY(findDataFile("dnn/tflite/minimum_input_y.npy"));

    net.setInput(input_x, "x");
    net.setInput(input_y, "y");

    Mat out = net.forward();
    Mat ref = blobFromNPY(findDataFile("dnn/tflite/minimum_output.npy"));

    double l1 = 1e-5;
    double lInf = 1e-4;

    if (target == DNN_TARGET_CUDA_FP16 || target == DNN_TARGET_OPENCL_FP16)
    {
        l1 = 1e-3;
        lInf = 1e-3;
    }

    normAssert(ref, out, "", l1, lInf);
}

static std::string tfliteBoundsModel(const char* name)
{
    return findDataFile(std::string("dnn/tflite/") + name + ".tflite");
}

static void expectTFLiteRejected(const char* model, const char* reason)
{
    try
    {
        (void)readNetFromTFLite(tfliteBoundsModel(model));
        FAIL() << "Malformed TFLite tensor was accepted";
    }
    catch (const cv::Exception& e)
    {
        EXPECT_NE(std::string(e.what()).find(reason), std::string::npos);
    }
}

TEST(Test_TFLite_Importer, ControlPadding)
{
    EXPECT_NO_THROW(readNetFromTFLite(tfliteBoundsModel("tfliteControl")));
}

TEST(Test_TFLite_Importer, ShortInt32Buffer)
{
    expectTFLiteRejected("tfliteShortBuffer", "tensor requires");
}

TEST(Test_TFLite_Importer, ShortInt32ElementWidth)
{
    expectTFLiteRejected("tfliteShortElementWidth", "tensor requires 32 bytes but its buffer has 16 bytes");
}

TEST(Test_TFLite_Importer, NegativeShape)
{
    expectTFLiteRejected("tfliteNegativeShape", "negative dimension");
}

TEST(Test_TFLite_Importer, OverflowShape)
{
    expectTFLiteRejected("tfliteOverflowShape", "overflows size_t");
}

TEST(Test_TFLite_Importer, BufferIndexEqualCount)
{
    expectTFLiteRejected("tfliteInvalidBufferIndex", "tensor buffer index is out of range");
}

TEST(Test_TFLite_Importer, BufferIndexUintMax)
{
    expectTFLiteRejected("tfliteHugeBufferIndex", "tensor buffer index is out of range");
}

TEST(Test_TFLite_Importer, Int8Control)
{
    EXPECT_NO_THROW(readNetFromTFLite(tfliteBoundsModel("tfliteInt8Control")));
}

TEST(Test_TFLite_Importer, ShortInt8Buffer)
{
    expectTFLiteRejected("tfliteShortInt8Buffer", "tensor requires 8 bytes but its buffer has 4 bytes");
}

TEST(Test_TFLite_Importer, ScalarControl)
{
    EXPECT_NO_THROW(readNetFromTFLite(tfliteBoundsModel("tfliteScalarControl")));
}

TEST(Test_TFLite_Importer, ZeroElementControl)
{
    EXPECT_NO_THROW(readNetFromTFLite(tfliteBoundsModel("tfliteZeroElementControl")));
}

TEST(Test_TFLite_Importer, EmptyDataControl)
{
    EXPECT_NO_THROW(readNetFromTFLite(tfliteBoundsModel("tfliteEmptyDataControl")));
}

TEST(Test_TFLite_Importer, ZeroFirstOverflow)
{
    expectTFLiteRejected("tfliteZeroFirstOverflow", "overflows size_t");
}

TEST(Test_TFLite_Importer, ZeroLastOverflow)
{
    expectTFLiteRejected("tfliteZeroLastOverflow", "overflows size_t");
}

TEST(Test_TFLite_Importer, SparseTensor)
{
    expectTFLiteRejected("tfliteSparseTensor", "sparse tensors are not supported");
}

INSTANTIATE_TEST_CASE_P(/**/, Test_TFLite, dnnBackendsAndTargets());

// The models below are assembled in memory with the generated TFLite schema API, so these tests
// need no external model files.
namespace tflite_fixture {

using flatbuffers::FlatBufferBuilder;
using flatbuffers::Offset;
using namespace opencv_tflite;

template <typename T>
static std::vector<uint8_t> rawBytes(const std::vector<T>& values)
{
    std::vector<uint8_t> bytes(values.size() * sizeof(T));
    if (!bytes.empty())
        std::memcpy(bytes.data(), values.data(), bytes.size());
    return bytes;
}

static std::vector<uint8_t> int32Bytes(const std::vector<int32_t>& values)
{
    return rawBytes<int32_t>(values);
}

static std::vector<uint8_t> floatBytes(const std::vector<float>& values)
{
    return rawBytes<float>(values);
}

static std::vector<uint8_t> firstBytes(const std::vector<uint8_t>& bytes, size_t count)
{
    return std::vector<uint8_t>(bytes.begin(), bytes.begin() + count);
}

// TfLitePoolParams fields up to and including `activation`, as MediaPipe serializes them.
static std::vector<uint8_t> poolParams(int strideW = 2, int strideH = 2, int filterW = 2, int filterH = 2)
{
    return int32Bytes({1 /*padding SAME*/, strideW, strideH, filterW, filterH, 0 /*activation*/});
}

static std::vector<uint8_t> transposeConvParams(int strideW = 2, int strideH = 2)
{
    return int32Bytes({1 /*padding SAME*/, strideW, strideH});
}

// The builtin options attached to an operator. OPT_POOL2D takes the stride and filter sizes of
// Case, OPT_RESHAPE its newShape and OPT_PACK the number of inputs.
enum Options
{
    OPT_NONE = 0,
    OPT_POOL2D,
    OPT_CONV2D,  // Conv2DOptions(1, 1), which is the wrong type for a pooling operator
    OPT_FULLY_CONNECTED,
    OPT_DW_CONV2D,
    OPT_ADD,
    OPT_RESHAPE,
    OPT_CONCAT,
    OPT_PACK,
    OPT_RESIZE_BILINEAR,
    OPT_REDUCER,
    OPT_SPLIT,
    OPT_STRIDED_SLICE
};

// Quantization parameters of one tensor: present == false omits the table, hasScale and
// hasZeroPoint omit the corresponding vector.
struct Quantization
{
    bool present = true;
    bool hasScale = true;
    std::vector<float> scale{0.5f};
    bool hasZeroPoint = true;
    std::vector<int64_t> zeroPoint{0};
};

struct Case
{
    // operator code
    int8_t deprecatedCode = BuiltinOperator_MAX_POOL_2D;
    const char* customCode = nullptr;
    // operator
    uint32_t opcodeIndex = 0;
    std::vector<int32_t> inputs{0};
    std::vector<int32_t> outputs{1};
    Options options = OPT_POOL2D;
    int strideW = 2, strideH = 2, filterW = 2, filterH = 2;
    std::vector<int32_t> newShape;
    bool hasCustomOptions = false;
    std::vector<uint8_t> customOptions;
    // tensors; every tensor but an optional unnamed one gets a name and a shape, and is FLOAT32
    // without quantization beyond the end of types and quants
    std::vector<std::vector<int32_t> > shapes{{1, 4, 4, 1}, {1, 2, 2, 1}};
    int unnamedTensor = -1;
    int shapelessTensor = -1;
    std::vector<TensorType> types;
    std::vector<Quantization> quants;
    std::vector<std::vector<uint8_t> > buffers{std::vector<uint8_t>()};
    std::vector<uint32_t> tensorBuffers{0, 0};
    std::vector<int32_t> graphInputs{0}, graphOutputs{1};
    // optional second operator with operator code 1: a custom operator, or a builtin one
    const char* secondCustomCode = nullptr;
    int8_t secondDeprecatedCode = BuiltinOperator_CUSTOM;
    Options secondOptions = OPT_NONE;
    std::vector<uint8_t> secondCustomOptions;
    std::vector<int32_t> secondInputs, secondOutputs;

    bool hasSecondOp() const { return secondCustomCode || secondOptions != OPT_NONE; }
};

static Case maxPool()
{
    return Case();
}

static Case customOp(const char* code, std::vector<uint8_t> optionBytes, bool present = true)
{
    Case c;
    c.deprecatedCode = BuiltinOperator_CUSTOM;
    c.customCode = code;
    c.options = OPT_NONE;
    c.hasCustomOptions = present;
    c.customOptions = optionBytes;
    return c;
}

static Case argmaxPool(std::vector<uint8_t> options, bool present = true)
{
    Case c = customOp("MaxPoolingWithArgmax2D", options, present);
    c.shapes = {{1, 4, 4, 1}, {1, 2, 2, 1}, {1, 2, 2, 1}};
    c.tensorBuffers = {0, 0, 0};
    c.outputs = {1, 2};
    c.graphOutputs = {1, 2};
    return c;
}

static Case unpooling(std::vector<uint8_t> options, bool present = true)
{
    Case c = customOp("MaxUnpooling2D", options, present);
    c.shapes = {{1, 2, 2, 1}, {1, 2, 2, 1}, {1, 4, 4, 1}};
    c.tensorBuffers = {0, 0, 0};
    c.inputs = {0, 1};
    c.outputs = {2};
    c.graphInputs = {0, 1};
    c.graphOutputs = {2};
    return c;
}

static Case transposeConv(std::vector<uint8_t> options, bool present = true)
{
    Case c = customOp("Convolution2DTransposeBias", options, present);
    c.shapes = {{1, 2, 2, 1}, {1, 2, 2, 1}, {1}, {1, 4, 4, 1}};
    c.tensorBuffers = {0, 1, 2, 0};
    c.buffers = {std::vector<uint8_t>(),
                 std::vector<uint8_t>(4 * sizeof(float), 0),
                 std::vector<uint8_t>(sizeof(float), 0)};
    c.inputs = {0, 1, 2};
    c.outputs = {3};
    return c;
}

// MaxPoolingWithArgmax2D feeding both of its outputs to MaxUnpooling2D.
static Case argmaxPoolThenUnpooling()
{
    Case c = argmaxPool(poolParams());
    c.shapes = {{1, 4, 4, 1}, {1, 2, 2, 1}, {1, 2, 2, 1}, {1, 4, 4, 1}};
    c.tensorBuffers = {0, 0, 0, 0};
    c.graphOutputs = {3};
    c.secondCustomCode = "MaxUnpooling2D";
    c.secondCustomOptions = poolParams();
    c.secondInputs = {1, 2};
    c.secondOutputs = {3};
    return c;
}

// A fully connected operator whose optional bias input is omitted (-1).
static Case fullyConnectedWithoutBias()
{
    Case c;
    c.deprecatedCode = BuiltinOperator_FULLY_CONNECTED;
    c.options = OPT_FULLY_CONNECTED;
    c.shapes = {{1, 4}, {2, 4}, {1, 2}};
    c.tensorBuffers = {0, 1, 0};
    c.buffers = {std::vector<uint8_t>(), std::vector<uint8_t>(8 * sizeof(float), 0)};
    c.inputs = {0, 1, -1};
    c.outputs = {2};
    c.graphOutputs = {2};
    return c;
}

static Case dequantize()
{
    Case c;
    c.deprecatedCode = BuiltinOperator_DEQUANTIZE;
    c.options = OPT_NONE;
    return c;
}

// ADD over two graph inputs of shape [1, 4], FP32 or quantized INT8.
static Case binaryAdd(bool int8Mode = false)
{
    Case c;
    c.deprecatedCode = BuiltinOperator_ADD;
    c.options = OPT_ADD;
    c.shapes = {{1, 4}, {1, 4}, {1, 4}};
    c.tensorBuffers = {0, 0, 0};
    c.inputs = {0, 1};
    c.outputs = {2};
    c.graphInputs = {0, 1};
    c.graphOutputs = {2};
    if (int8Mode)
    {
        c.types = std::vector<TensorType>(3, TensorType_INT8);
        c.quants = std::vector<Quantization>(3);
    }
    return c;
}

// CONV_2D or DEPTHWISE_CONV_2D over a [1, 2, 2, 1] input with a [1, 1, 1, 1] filter, with or
// without a bias input; without one, the optional bias slot holds -1.
static Case convolution(BuiltinOperator op, bool int8Mode = false, bool withBias = false)
{
    Case c;
    c.deprecatedCode = op;
    c.options = op == BuiltinOperator_CONV_2D ? OPT_CONV2D : OPT_DW_CONV2D;
    if (withBias)
    {
        // Tensors: 0=input, 1=filter, 2=bias, 3=output
        c.shapes = {{1, 2, 2, 1}, {1, 1, 1, 1}, {1}, {1, 2, 2, 1}};
        c.tensorBuffers = {0, 1, 2, 0};
        c.inputs = {0, 1, 2};
        c.outputs = {3};
        c.graphOutputs = {3};
        if (int8Mode)
        {
            c.types = {TensorType_INT8, TensorType_INT8, TensorType_INT32, TensorType_INT8};
            c.buffers = {std::vector<uint8_t>(), std::vector<uint8_t>{1}, int32Bytes({0})};
            c.quants = std::vector<Quantization>(4);
        }
        else
        {
            c.buffers = {std::vector<uint8_t>(), floatBytes({2.0f}), floatBytes({0.0f})};
        }
        return c;
    }

    c.shapes = {{1, 2, 2, 1}, {1, 1, 1, 1}, {1, 2, 2, 1}};
    c.tensorBuffers = {0, 1, 0};
    c.inputs = {0, 1, -1};
    c.outputs = {2};
    c.graphOutputs = {2};
    if (int8Mode)
    {
        c.types = std::vector<TensorType>(3, TensorType_INT8);
        c.buffers = {std::vector<uint8_t>(), std::vector<uint8_t>{1}};
        c.quants = std::vector<Quantization>(3);
    }
    else
    {
        c.buffers = {std::vector<uint8_t>(), floatBytes({2.0f})};
    }
    return c;
}

static Offset<void> makeBuiltinOptions(FlatBufferBuilder& fbb, const Case& c, Options kind,
                                       size_t numInputs, BuiltinOptions& builtinType)
{
    builtinType = BuiltinOptions_NONE;
    switch (kind)
    {
    case OPT_POOL2D:
        builtinType = BuiltinOptions_Pool2DOptions;
        return CreatePool2DOptions(fbb, Padding_SAME, c.strideW, c.strideH, c.filterW, c.filterH,
                                   ActivationFunctionType_NONE).Union();
    case OPT_CONV2D:
        builtinType = BuiltinOptions_Conv2DOptions;
        return CreateConv2DOptions(fbb, Padding_SAME, 1, 1, ActivationFunctionType_NONE).Union();
    case OPT_FULLY_CONNECTED:
        builtinType = BuiltinOptions_FullyConnectedOptions;
        return CreateFullyConnectedOptions(fbb, ActivationFunctionType_NONE).Union();
    case OPT_DW_CONV2D:
        builtinType = BuiltinOptions_DepthwiseConv2DOptions;
        return CreateDepthwiseConv2DOptions(fbb, Padding_SAME, 1, 1, 1, ActivationFunctionType_NONE).Union();
    case OPT_ADD:
        builtinType = BuiltinOptions_AddOptions;
        return CreateAddOptions(fbb, ActivationFunctionType_NONE).Union();
    case OPT_RESHAPE:
        builtinType = BuiltinOptions_ReshapeOptions;
        return CreateReshapeOptionsDirect(fbb, c.newShape.empty() ? nullptr : &c.newShape).Union();
    case OPT_CONCAT:
        builtinType = BuiltinOptions_ConcatenationOptions;
        return CreateConcatenationOptions(fbb, 1, ActivationFunctionType_NONE).Union();
    case OPT_PACK:
        builtinType = BuiltinOptions_PackOptions;
        return CreatePackOptions(fbb, static_cast<int32_t>(numInputs), 0).Union();
    case OPT_RESIZE_BILINEAR:
        builtinType = BuiltinOptions_ResizeBilinearOptions;
        return CreateResizeBilinearOptions(fbb, false, false).Union();
    case OPT_REDUCER:
        builtinType = BuiltinOptions_ReducerOptions;
        return CreateReducerOptions(fbb, false).Union();
    case OPT_SPLIT:
        builtinType = BuiltinOptions_SplitOptions;
        return CreateSplitOptions(fbb, 1).Union();
    case OPT_STRIDED_SLICE:
        builtinType = BuiltinOptions_StridedSliceOptions;
        return CreateStridedSliceOptions(fbb, 0, 0, 0, 0, 0).Union();
    case OPT_NONE:
    default:
        return 0;
    }
}

static std::vector<char> build(const Case& c)
{
    FlatBufferBuilder fbb;

    std::vector<Offset<OperatorCode> > codes;
    codes.push_back(CreateOperatorCodeDirect(fbb, c.deprecatedCode, c.customCode, 1,
                                             (BuiltinOperator)c.deprecatedCode));
    if (c.hasSecondOp())
        codes.push_back(CreateOperatorCodeDirect(fbb, c.secondDeprecatedCode, c.secondCustomCode, 1,
                                                 (BuiltinOperator)c.secondDeprecatedCode));

    std::vector<Offset<Tensor> > tensors;
    for (size_t i = 0; i < c.shapes.size(); ++i)
    {
        const std::string name = i == 0 ? "input" : cv::format("tensor%d", (int)i);
        const TensorType type = i < c.types.size() ? c.types[i] : TensorType_FLOAT32;
        Offset<QuantizationParameters> quant = 0;
        if (i < c.quants.size() && c.quants[i].present)
        {
            const Quantization& q = c.quants[i];
            quant = CreateQuantizationParametersDirect(fbb, nullptr, nullptr,
                                                       q.hasScale ? &q.scale : nullptr,
                                                       q.hasZeroPoint ? &q.zeroPoint : nullptr);
        }
        tensors.push_back(CreateTensorDirect(fbb,
                                             (int)i == c.shapelessTensor ? nullptr : &c.shapes[i],
                                             type, c.tensorBuffers[i],
                                             (int)i == c.unnamedTensor ? nullptr : name.c_str(),
                                             quant, false, 0, nullptr, true));
    }

    BuiltinOptions builtinType = BuiltinOptions_NONE;
    Offset<void> builtin = makeBuiltinOptions(fbb, c, c.options, c.inputs.size(), builtinType);

    std::vector<Offset<Operator> > operators;
    operators.push_back(CreateOperatorDirect(fbb, c.opcodeIndex, &c.inputs, &c.outputs, builtinType, builtin,
                                             c.hasCustomOptions ? &c.customOptions : nullptr));
    if (c.hasSecondOp())
    {
        BuiltinOptions secondType = BuiltinOptions_NONE;
        Offset<void> secondBuiltin = makeBuiltinOptions(fbb, c, c.secondOptions, c.secondInputs.size(), secondType);
        operators.push_back(CreateOperatorDirect(fbb, 1, &c.secondInputs, &c.secondOutputs, secondType, secondBuiltin,
                                                 c.secondCustomCode ? &c.secondCustomOptions : nullptr));
    }

    std::vector<Offset<SubGraph> > subgraphs;
    subgraphs.push_back(CreateSubGraphDirect(fbb, &tensors, &c.graphInputs, &c.graphOutputs, &operators, "main"));

    std::vector<Offset<Buffer> > buffers;
    for (size_t i = 0; i < c.buffers.size(); ++i)
        buffers.push_back(c.buffers[i].empty() ? CreateBuffer(fbb) : CreateBufferDirect(fbb, &c.buffers[i]));

    FinishModelBuffer(fbb, CreateModelDirect(fbb, 3, &codes, &subgraphs, "fixture", &buffers));
    return std::vector<char>(fbb.GetBufferPointer(), fbb.GetBufferPointer() + fbb.GetSize());
}

}  // namespace tflite_fixture

static Net expectTFLiteAccepted(const tflite_fixture::Case& c)
{
    const std::vector<char> model = tflite_fixture::build(c);
    Net net;
    EXPECT_NO_THROW(net = readNetFromTFLite(model.data(), model.size()));
    return net;
}

static void expectTFLiteRejected(const tflite_fixture::Case& c, const char* reason)
{
    SCOPED_TRACE(reason);
    const std::vector<char> model = tflite_fixture::build(c);
    try
    {
        (void)readNetFromTFLite(model.data(), model.size());
        FAIL() << "Invalid TFLite model was accepted";
    }
    catch (const cv::Exception& e)
    {
        EXPECT_NE(std::string(e.what()).find(reason), std::string::npos) << e.what();
    }
}

TEST(Test_TFLite_Importer, OperatorOutputsAndOpcode)
{
    using namespace tflite_fixture;
    expectTFLiteAccepted(maxPool());

    Case noOutputs = maxPool();
    noOutputs.outputs = {};
    expectTFLiteRejected(noOutputs, "operator has no outputs");

    Case negativeOutput = maxPool();
    negativeOutput.outputs = {-1};
    expectTFLiteRejected(negativeOutput, "output tensor index must be non-negative");

    Case outputOutOfRange = maxPool();
    outputOutOfRange.outputs = {2};
    expectTFLiteRejected(outputOutOfRange, "output tensor index out of range");

    // A flatbuffer vector element is addressed by offset and never resolves to a null pointer,
    // so the null-tensor and null-operator-code assertions have no malformed-model witness.
    Case unnamedOutput = maxPool();
    unnamedOutput.unnamedTensor = 1;
    expectTFLiteRejected(unnamedOutput, "outputName");

    Case opcodeOutOfRange = maxPool();
    opcodeOutOfRange.opcodeIndex = 3;
    expectTFLiteRejected(opcodeOutOfRange, "opcode_index out of range");

    Case customWithoutCode = customOp(nullptr, poolParams());
    expectTFLiteRejected(customWithoutCode, "customCode");
}

TEST(Test_TFLite_Importer, OperatorTensorIndexes)
{
    using namespace tflite_fixture;
    expectTFLiteAccepted(argmaxPoolThenUnpooling());
    expectTFLiteAccepted(fullyConnectedWithoutBias());

    // The second output of the first operator is out of range and the second operator consumes it.
    Case laterOutputOutOfRange = argmaxPoolThenUnpooling();
    laterOutputOutOfRange.outputs = {1, 7};
    laterOutputOutOfRange.secondInputs = {1, 7};
    expectTFLiteRejected(laterOutputOutOfRange, "output tensor index out of range");

    Case laterOutputNegative = argmaxPool(poolParams());
    laterOutputNegative.outputs = {1, -2};
    expectTFLiteRejected(laterOutputNegative, "output tensor index must be non-negative");

    Case inputOutOfRange = maxPool();
    inputOutOfRange.inputs = {2};
    expectTFLiteRejected(inputOutOfRange, "input tensor index out of range");

    Case inputNegative = maxPool();
    inputNegative.inputs = {-2};
    expectTFLiteRejected(inputNegative, "input tensor index must be non-negative or -1");

    Case optionalInputOutOfRange = fullyConnectedWithoutBias();
    optionalInputOutOfRange.inputs = {0, 1, 3};
    expectTFLiteRejected(optionalInputOutOfRange, "input tensor index out of range");
}

TEST(Test_TFLite_Importer, SubgraphInputs)
{
    using namespace tflite_fixture;
    expectTFLiteAccepted(maxPool());

    Case inputOutOfRange = maxPool();
    inputOutOfRange.graphInputs = {2};
    expectTFLiteRejected(inputOutOfRange, "subgraph input tensor index out of range");

    Case inputNegative = maxPool();
    inputNegative.graphInputs = {-1};
    expectTFLiteRejected(inputNegative, "subgraph input tensor index must be non-negative");

    Case unnamedInput = maxPool();
    unnamedInput.unnamedTensor = 0;
    expectTFLiteRejected(unnamedInput, "inputName");
}

TEST(Test_TFLite_Importer, DequantizeInputs)
{
    using namespace tflite_fixture;
    expectTFLiteAccepted(dequantize());

    Case noInputs = dequantize();
    noInputs.inputs = {};
    expectTFLiteRejected(noInputs, "DEQUANTIZE operator requires at least 1 input(s)");

    Case omittedInput = dequantize();
    omittedInput.inputs = {-1};
    expectTFLiteRejected(omittedInput, "DEQUANTIZE input 0 must not be omitted");
}

TEST(Test_TFLite_Importer, PoolingOptions)
{
    using namespace tflite_fixture;

    Case noOptions = maxPool();
    noOptions.options = OPT_NONE;
    expectTFLiteRejected(noOptions, "options");

    Case wrongOptions = maxPool();
    wrongOptions.options = OPT_CONV2D;
    expectTFLiteRejected(wrongOptions, "options");

    Case zeroStrideW = maxPool();
    zeroStrideW.strideW = 0;
    expectTFLiteRejected(zeroStrideW, "stride_w must be positive");

    Case zeroStrideH = maxPool();
    zeroStrideH.strideH = 0;
    expectTFLiteRejected(zeroStrideH, "stride_h must be positive");

    Case zeroFilterW = maxPool();
    zeroFilterW.filterW = 0;
    expectTFLiteRejected(zeroFilterW, "filter_w must be positive");

    Case zeroFilterH = maxPool();
    zeroFilterH.filterH = 0;
    expectTFLiteRejected(zeroFilterH, "filter_h must be positive");
}

TEST(Test_TFLite_Importer, MaxPoolingWithArgmaxOptions)
{
    using namespace tflite_fixture;
    expectTFLiteAccepted(argmaxPool(poolParams()));
    expectTFLiteRejected(argmaxPool(std::vector<uint8_t>(), false), "custom_options() != nullptr");
    expectTFLiteRejected(argmaxPool(firstBytes(poolParams(), 4)),
                         "custom_options too small");
    expectTFLiteRejected(argmaxPool(poolParams(0, 2, 2, 2)), "stride_w must be positive");
    expectTFLiteRejected(argmaxPool(poolParams(2, 0, 2, 2)), "stride_h must be positive");
    expectTFLiteRejected(argmaxPool(poolParams(2, 2, 0, 2)), "filter_w must be positive");
    expectTFLiteRejected(argmaxPool(poolParams(2, 2, 2, 0)), "filter_h must be positive");
}

TEST(Test_TFLite_Importer, MaxUnpoolingOptions)
{
    using namespace tflite_fixture;
    expectTFLiteAccepted(unpooling(poolParams()));
    expectTFLiteRejected(unpooling(std::vector<uint8_t>(), false), "custom_options() != nullptr");
    expectTFLiteRejected(unpooling(firstBytes(poolParams(), 4)),
                         "custom_options too small");
    expectTFLiteRejected(unpooling(poolParams(0, 2, 2, 2)), "stride_w must be positive");
    expectTFLiteRejected(unpooling(poolParams(2, 0, 2, 2)), "stride_h must be positive");
    expectTFLiteRejected(unpooling(poolParams(2, 2, 0, 2)), "filter_w must be positive");
    expectTFLiteRejected(unpooling(poolParams(2, 2, 2, 0)), "filter_h must be positive");
}

TEST(Test_TFLite_Importer, TransposeConvolutionOptions)
{
    using namespace tflite_fixture;
    expectTFLiteAccepted(transposeConv(transposeConvParams()));
    expectTFLiteRejected(transposeConv(std::vector<uint8_t>(), false), "custom_options() != nullptr");
    expectTFLiteRejected(transposeConv(firstBytes(transposeConvParams(), 4)),
                         "custom_options too small");
    expectTFLiteRejected(transposeConv(transposeConvParams(0, 2)), "stride_w must be positive");
    expectTFLiteRejected(transposeConv(transposeConvParams(2, 0)), "stride_h must be positive");
}

TEST(Test_TFLite_Importer, EltwiseOmittedAndUnderArityInputs)
{
    using namespace tflite_fixture;

    // Benign two-input FP32 ADD control with forward verification.
    {
        Case ok = binaryAdd(false);
        Net net = expectTFLiteAccepted(ok);
        net.setPreferableBackend(DNN_BACKEND_OPENCV);
        net.setPreferableTarget(DNN_TARGET_CPU);
        Mat a = (Mat_<float>(1, 4) << 1.0f, 2.0f, 3.0f, 4.0f);
        Mat b = (Mat_<float>(1, 4) << 10.0f, 20.0f, 30.0f, 40.0f);
        net.setInput(a, "input");
        net.setInput(b, "tensor1");
        Mat out = net.forward();
        Mat ref = (Mat_<float>(1, 4) << 11.0f, 22.0f, 33.0f, 44.0f);
        normAssert(ref, out);
    }

    // Trailing omitted optional input (-1) and under-arity input lists in ADD.
    {
        Case trailingMinus1 = binaryAdd(false);
        trailingMinus1.inputs = {0, 1, -1};
        expectTFLiteRejected(trailingMinus1, "ADD input 2 must not be omitted");

        Case secondMinus1 = binaryAdd(false);
        secondMinus1.inputs = {0, -1};
        expectTFLiteRejected(secondMinus1, "ADD input 1 must not be omitted");

        Case firstMinus1 = binaryAdd(false);
        firstMinus1.inputs = {-1, 0};
        expectTFLiteRejected(firstMinus1, "ADD input 0 must not be omitted");

        Case oneInput = binaryAdd(false);
        oneInput.inputs = {0};
        expectTFLiteRejected(oneInput, "ADD operator requires at least 2 input(s)");

        Case zeroInputs = binaryAdd(false);
        zeroInputs.inputs = {};
        expectTFLiteRejected(zeroInputs, "ADD operator requires at least 2 input(s)");

        // Absent AddOptions falls back to ActivationFunctionType_NONE safely.
        Case noOpts = binaryAdd(false);
        noOpts.options = OPT_NONE;
        expectTFLiteAccepted(noOpts);
    }

    // Benign FP32 ADD with a constant second tensor, plus unnamed constant rejection.
    {
        Case constAdd = binaryAdd(false);
        constAdd.graphInputs = {0};
        constAdd.tensorBuffers = {0, 1, 0};
        constAdd.buffers = {std::vector<uint8_t>(), floatBytes({0.5f, 1.5f, 2.5f, 3.5f})};
        Net net = expectTFLiteAccepted(constAdd);
        net.setPreferableBackend(DNN_BACKEND_OPENCV);
        net.setPreferableTarget(DNN_TARGET_CPU);
        Mat a = (Mat_<float>(1, 4) << 1.0f, 2.0f, 3.0f, 4.0f);
        net.setInput(a, "input");
        Mat out = net.forward();
        Mat ref = (Mat_<float>(1, 4) << 1.5f, 3.5f, 5.5f, 7.5f);
        normAssert(ref, out);

        Case unnamedConst = constAdd;
        unnamedConst.unnamedTensor = 1;
        expectTFLiteRejected(unnamedConst, "tensorName");
    }

    // Unary Eltwise (NEG): valid 1-input control and negative arity / -1 cases.
    {
        Case neg;
        neg.deprecatedCode = BuiltinOperator_NEG;
        neg.options = OPT_NONE;
        neg.shapes = {{1, 4}, {1, 4}};
        neg.tensorBuffers = {0, 0};
        neg.inputs = {0};
        neg.outputs = {1};
        neg.graphInputs = {0};
        neg.graphOutputs = {1};
        expectTFLiteAccepted(neg);

        Case negEmpty = neg;
        negEmpty.inputs = {};
        expectTFLiteRejected(negEmpty, "NEG operator requires at least 1 input(s)");

        Case negOmitted = neg;
        negOmitted.inputs = {-1};
        expectTFLiteRejected(negOmitted, "NEG input 0 must not be omitted");

        Case negTrailingOmitted = neg;
        negTrailingOmitted.inputs = {0, -1};
        expectTFLiteRejected(negTrailingOmitted, "NEG input 1 must not be omitted");
    }

    // INT8 ADD: valid control, omitted -1 rejection, and every scalar quantization invariant conjunct.
    {
        Case int8Add = binaryAdd(true);
        expectTFLiteAccepted(int8Add);

        Case int8Omitted = int8Add;
        int8Omitted.inputs = {0, -1};
        expectTFLiteRejected(int8Omitted, "ADD input 1 must not be omitted");

        // Output tensor quantization conjuncts (tensor index 2).
        {
            Case noQuant = int8Add;
            noQuant.quants[2].present = false;
            expectTFLiteRejected(noQuant, "ADD output tensor is missing quantization parameters");

            Case noScale = int8Add;
            noScale.quants[2].hasScale = false;
            expectTFLiteRejected(noScale, "ADD output tensor is missing quantization scale");

            Case emptyScale = int8Add;
            emptyScale.quants[2].scale.clear();
            expectTFLiteRejected(emptyScale, "ADD output tensor quantization scale must have 1 element");

            Case multiScale = int8Add;
            multiScale.quants[2].scale = {0.5f, 0.25f};
            expectTFLiteRejected(multiScale, "ADD output tensor quantization scale must have 1 element");

            Case noZero = int8Add;
            noZero.quants[2].hasZeroPoint = false;
            expectTFLiteRejected(noZero, "ADD output tensor is missing quantization zero_point");

            Case emptyZero = int8Add;
            emptyZero.quants[2].zeroPoint.clear();
            expectTFLiteRejected(emptyZero, "ADD output tensor quantization zero_point must have 1 element");

            Case multiZero = int8Add;
            multiZero.quants[2].zeroPoint = {0, 1};
            expectTFLiteRejected(multiZero, "ADD output tensor quantization zero_point must have 1 element");

            Case zeroScale = int8Add;
            zeroScale.quants[2].scale = {0.0f};
            expectTFLiteRejected(zeroScale, "ADD output quantization scale must be non-zero");

            Case overflowZero = int8Add;
            overflowZero.quants[2].zeroPoint = {std::numeric_limits<int64_t>::max()};
            expectTFLiteRejected(overflowZero, "ADD output tensor quantization zero_point out of int range");
        }

        // Input tensor quantization conjuncts (tensor indices 0 and 1).
        {
            Case noQuant = int8Add;
            noQuant.quants[1].present = false;
            expectTFLiteRejected(noQuant, "ADD input tensor is missing quantization parameters");

            Case noScale = int8Add;
            noScale.quants[0].hasScale = false;
            expectTFLiteRejected(noScale, "ADD input tensor is missing quantization scale");

            Case emptyScale = int8Add;
            emptyScale.quants[1].scale.clear();
            expectTFLiteRejected(emptyScale, "ADD input tensor quantization scale must have 1 element");

            Case multiScale = int8Add;
            multiScale.quants[1].scale = {0.5f, 0.25f};
            expectTFLiteRejected(multiScale, "ADD input tensor quantization scale must have 1 element");

            Case noZero = int8Add;
            noZero.quants[1].hasZeroPoint = false;
            expectTFLiteRejected(noZero, "ADD input tensor is missing quantization zero_point");

            Case emptyZero = int8Add;
            emptyZero.quants[1].zeroPoint.clear();
            expectTFLiteRejected(emptyZero, "ADD input tensor quantization zero_point must have 1 element");

            Case multiZero = int8Add;
            multiZero.quants[0].zeroPoint = {0, 1};
            expectTFLiteRejected(multiZero, "ADD input tensor quantization zero_point must have 1 element");

            Case underflowZero = int8Add;
            underflowZero.quants[1].zeroPoint = {std::numeric_limits<int64_t>::min()};
            expectTFLiteRejected(underflowZero, "ADD input tensor quantization zero_point out of int range");
        }
    }
}

TEST(Test_TFLite_Importer, ConvAndReshapeOptionalInputs)
{
    using namespace tflite_fixture;

    // FP32 CONV_2D with omitted optional bias (-1) stays accepted and runs forward cleanly.
    {
        Case conv = convolution(BuiltinOperator_CONV_2D, false);
        Net net = expectTFLiteAccepted(conv);
        net.setPreferableBackend(DNN_BACKEND_OPENCV);
        net.setPreferableTarget(DNN_TARGET_CPU);
        Mat inp(std::vector<int>{1, 1, 2, 2}, CV_32F, Scalar(1.0f));
        net.setInput(inp, "input");
        Mat out = net.forward();
        normAssert(Mat(std::vector<int>{1, 1, 2, 2}, CV_32F, Scalar(2.0f)), out);

        Case omitInp = conv;
        omitInp.inputs = {-1, 1};
        expectTFLiteRejected(omitInp, "CONV_2D required input 0 must not be omitted");

        Case omitFilter = conv;
        omitFilter.inputs = {0, -1};
        expectTFLiteRejected(omitFilter, "CONV_2D required input 1 must not be omitted");

        Case underArity = conv;
        underArity.inputs = {0};
        expectTFLiteRejected(underArity, "CONV_2D operator requires at least 2 input(s)");

        Case extraOmitted = conv;
        extraOmitted.inputs = {0, 1, -1, -1};
        expectTFLiteRejected(extraOmitted, "CONV_2D input 3 must not be omitted");

        Case non4dFilter = conv;
        non4dFilter.shapes[1] = {1, 1};
        expectTFLiteRejected(non4dFilter, "convolution filter must be a non-empty 4D constant tensor");

        Case empty4dFilter = conv;
        empty4dFilter.shapes[1] = {0, 1, 1, 1};
        expectTFLiteRejected(empty4dFilter, "convolution filter must be a non-empty 4D constant tensor");

        Case int8ConvNoBias = convolution(BuiltinOperator_CONV_2D, true, false);
        expectTFLiteRejected(int8ConvNoBias, "INT8 convolution requires a bias tensor");

        Case int8ConvValid = convolution(BuiltinOperator_CONV_2D, true, true);
        expectTFLiteAccepted(int8ConvValid);

        Case int8ConvNoFilterQuant = int8ConvValid;
        int8ConvNoFilterQuant.quants[1].present = false;
        expectTFLiteRejected(int8ConvNoFilterQuant, "INT8 convolution filter is missing quantization parameters");

        Case int8ConvNoFilterScale = int8ConvValid;
        int8ConvNoFilterScale.quants[1].hasScale = false;
        expectTFLiteRejected(int8ConvNoFilterScale, "INT8 convolution filter is missing quantization scale");
    }

    // FP32 DEPTHWISE_CONV_2D with omitted optional bias (-1) stays accepted; required slots and INT8 quant guarded.
    {
        Case dw = convolution(BuiltinOperator_DEPTHWISE_CONV_2D, false);
        Net net = expectTFLiteAccepted(dw);
        net.setPreferableBackend(DNN_BACKEND_OPENCV);
        net.setPreferableTarget(DNN_TARGET_CPU);
        Mat inp(std::vector<int>{1, 1, 2, 2}, CV_32F, Scalar(1.0f));
        net.setInput(inp, "input");
        Mat out = net.forward();
        normAssert(Mat(std::vector<int>{1, 1, 2, 2}, CV_32F, Scalar(2.0f)), out);

        Case omitInp = dw;
        omitInp.inputs = {-1, 1};
        expectTFLiteRejected(omitInp, "DEPTHWISE_CONV_2D required input 0 must not be omitted");

        Case omitFilter = dw;
        omitFilter.inputs = {0, -1};
        expectTFLiteRejected(omitFilter, "DEPTHWISE_CONV_2D required input 1 must not be omitted");

        Case underArity = dw;
        underArity.inputs = {0};
        expectTFLiteRejected(underArity, "DEPTHWISE_CONV_2D operator requires at least 2 input(s)");

        Case extraOmitted = dw;
        extraOmitted.inputs = {0, 1, -1, -1};
        expectTFLiteRejected(extraOmitted, "DEPTHWISE_CONV_2D input 3 must not be omitted");

        Case non4dFilter = dw;
        non4dFilter.shapes[1] = {1, 1};
        expectTFLiteRejected(non4dFilter, "depthwise convolution filter must be a non-empty 4D constant tensor");

        Case int8DwNoBias = convolution(BuiltinOperator_DEPTHWISE_CONV_2D, true, false);
        expectTFLiteRejected(int8DwNoBias, "INT8 depthwise convolution requires a bias tensor");

        Case int8DwValid = convolution(BuiltinOperator_DEPTHWISE_CONV_2D, true, true);
        expectTFLiteAccepted(int8DwValid);

        Case int8DwNoFilterQuant = int8DwValid;
        int8DwNoFilterQuant.quants[1].present = false;
        expectTFLiteRejected(int8DwNoFilterQuant, "INT8 depthwise convolution filter is missing quantization parameters");

        Case int8DwNoFilterScale = int8DwValid;
        int8DwNoFilterScale.quants[1].hasScale = false;
        expectTFLiteRejected(int8DwNoFilterScale, "INT8 depthwise convolution filter is missing quantization scale");
    }

    // FULLY_CONNECTED: omitted optional bias (-1) runs forward cleanly; required inputs 0/1 and extra -1 guarded.
    {
        Case fc = fullyConnectedWithoutBias();
        fc.shapes = {{1, 2}, {2, 2}, {1, 2}};
        fc.buffers = {std::vector<uint8_t>(), floatBytes({1.0f, 0.0f, 0.0f, 2.0f})};
        Net net = expectTFLiteAccepted(fc);
        net.setPreferableBackend(DNN_BACKEND_OPENCV);
        net.setPreferableTarget(DNN_TARGET_CPU);
        Mat inp = (Mat_<float>(1, 2) << 3.0f, 4.0f);
        net.setInput(inp, "input");
        Mat out = net.forward();
        Mat ref = (Mat_<float>(1, 2) << 3.0f, 8.0f);
        normAssert(ref, out);

        Case omitInp = fc;
        omitInp.inputs = {-1, 1};
        expectTFLiteRejected(omitInp, "FULLY_CONNECTED required input 0 must not be omitted");

        Case omitWeights = fc;
        omitWeights.inputs = {0, -1};
        expectTFLiteRejected(omitWeights, "FULLY_CONNECTED required input 1 must not be omitted");

        Case underArity = fc;
        underArity.inputs = {0};
        expectTFLiteRejected(underArity, "FULLY_CONNECTED operator requires at least 2 input(s)");

        Case extraOmitted = fc;
        extraOmitted.inputs = {0, 1, -1, -1};
        expectTFLiteRejected(extraOmitted, "FULLY_CONNECTED input 3 must not be omitted");
    }

    // Convolution2DTransposeBias: required inputs 0/1, extra -1, and 4D filter guarded.
    {
        Case deconv = transposeConv(transposeConvParams());
        deconv.graphOutputs = {3};

        Case omitInp = deconv;
        omitInp.inputs = {-1, 1, 2};
        expectTFLiteRejected(omitInp, "Convolution2DTransposeBias required input 0 must not be omitted");

        Case omitFilter = deconv;
        omitFilter.inputs = {0, -1, 2};
        expectTFLiteRejected(omitFilter, "Convolution2DTransposeBias required input 1 must not be omitted");

        Case underArity = deconv;
        underArity.inputs = {0};
        expectTFLiteRejected(underArity, "Convolution2DTransposeBias operator requires at least 2 input(s)");

        Case extraOmitted = deconv;
        extraOmitted.inputs = {0, 1, 2, -1};
        expectTFLiteRejected(extraOmitted, "Convolution2DTransposeBias input 3 must not be omitted");

        Case non4dFilter = deconv;
        non4dFilter.shapes[1] = {2, 2};
        expectTFLiteRejected(non4dFilter, "deconvolution filter must be a non-empty 4D constant tensor");
    }

    // RESHAPE: omitted optional shape tensor (-1) falls back to ReshapeOptions; input 0 and options guarded.
    {
        Case reshape;
        reshape.deprecatedCode = BuiltinOperator_RESHAPE;
        reshape.options = OPT_RESHAPE;
        reshape.newShape = {1, 4};
        reshape.shapes = {{1, 2, 2}, {1, 4}};
        reshape.tensorBuffers = {0, 0};
        reshape.inputs = {0, -1};
        reshape.outputs = {1};
        reshape.graphInputs = {0};
        reshape.graphOutputs = {1};
        Net net = expectTFLiteAccepted(reshape);
        net.setPreferableBackend(DNN_BACKEND_OPENCV);
        net.setPreferableTarget(DNN_TARGET_CPU);
        Mat inp(std::vector<int>{1, 2, 2}, CV_32F, Scalar(1.0f));
        net.setInput(inp, "input");
        Mat out = net.forward();
        EXPECT_EQ(shape(out), MatShape({1, 4}));

        Case omitInp = reshape;
        omitInp.inputs = {-1};
        expectTFLiteRejected(omitInp, "RESHAPE required input 0 must not be omitted");

        Case zeroInps = reshape;
        zeroInps.inputs = {};
        expectTFLiteRejected(zeroInps, "RESHAPE operator requires at least 1 input(s)");

        Case extraOmitted = reshape;
        extraOmitted.inputs = {0, -1, -1};
        expectTFLiteRejected(extraOmitted, "RESHAPE input 2 must not be omitted");

        Case missingOpts = reshape;
        missingOpts.options = OPT_NONE;
        expectTFLiteRejected(missingOpts, "options");

        Case missingNewShape = reshape;
        missingNewShape.newShape.clear();
        expectTFLiteRejected(missingNewShape, "options->new_shape()");

        // A constant shape tensor in the optional slot is used as is.
        Case constantShape;
        constantShape.deprecatedCode = BuiltinOperator_RESHAPE;
        constantShape.options = OPT_RESHAPE;
        constantShape.shapes = {{1, 2, 2}, {2}, {1, 4}};
        constantShape.types = {TensorType_FLOAT32, TensorType_INT32, TensorType_FLOAT32};
        constantShape.tensorBuffers = {0, 1, 0};
        constantShape.buffers = {std::vector<uint8_t>(), int32Bytes({1, 4})};
        constantShape.inputs = {0, 1};
        constantShape.outputs = {2};
        constantShape.graphOutputs = {2};
        Net constantShapeNet = expectTFLiteAccepted(constantShape);
        constantShapeNet.setPreferableBackend(DNN_BACKEND_OPENCV);
        constantShapeNet.setPreferableTarget(DNN_TARGET_CPU);
        constantShapeNet.setInput(Mat(std::vector<int>{1, 2, 2}, CV_32F, Scalar(1.0f)), "input");
        EXPECT_EQ(shape(constantShapeNet.forward()), MatShape({1, 4}));
    }
}

TEST(Test_TFLite_Importer, SiblingOperatorsInputBounds)
{
    using namespace tflite_fixture;

    // CONCATENATION: valid 2-input control, omitted -1, empty inputs, and unnamed const tensor.
    {
        Case concat;
        concat.deprecatedCode = BuiltinOperator_CONCATENATION;
        concat.options = OPT_CONCAT;
        concat.shapes = {{1, 2}, {1, 2}, {1, 4}};
        concat.tensorBuffers = {0, 1, 0};
        concat.buffers = {std::vector<uint8_t>(), floatBytes({1.0f, 2.0f})};
        concat.inputs = {0, 1};
        concat.outputs = {2};
        concat.graphInputs = {0};
        concat.graphOutputs = {2};
        expectTFLiteAccepted(concat);

        Case omitSecond = concat;
        omitSecond.inputs = {0, -1};
        expectTFLiteRejected(omitSecond, "CONCATENATION input 1 must not be omitted");

        Case omitFirst = concat;
        omitFirst.inputs = {-1, 0};
        expectTFLiteRejected(omitFirst, "CONCATENATION input 0 must not be omitted");

        Case empty = concat;
        empty.inputs = {};
        expectTFLiteRejected(empty, "CONCATENATION operator requires at least 1 input(s)");

        Case unnamed = concat;
        unnamed.unnamedTensor = 1;
        expectTFLiteRejected(unnamed, "tensorName");
    }

    // PACK: valid control, omitted -1, empty inputs, unnamed input tensor, and shapeless input tensor.
    {
        Case pack;
        pack.deprecatedCode = BuiltinOperator_PACK;
        pack.options = OPT_PACK;
        pack.shapes = {{1, 2}, {1, 2}, {2, 1, 2}};
        pack.tensorBuffers = {0, 0, 0};
        pack.inputs = {0, 1};
        pack.outputs = {2};
        pack.graphInputs = {0, 1};
        pack.graphOutputs = {2};
        expectTFLiteAccepted(pack);

        Case unnamed = pack;
        unnamed.unnamedTensor = 1;
        unnamed.graphInputs = {0};
        expectTFLiteRejected(unnamed, "inpName");

        Case shapeless = pack;
        shapeless.shapelessTensor = 1;
        shapeless.graphInputs = {0};
        expectTFLiteRejected(shapeless, "inpShape");

        Case omitSecond = pack;
        omitSecond.inputs = {0, -1};
        expectTFLiteRejected(omitSecond, "PACK input 1 must not be omitted");

        Case omitFirst = pack;
        omitFirst.inputs = {-1, 0};
        expectTFLiteRejected(omitFirst, "PACK input 0 must not be omitted");

        Case empty = pack;
        empty.inputs = {};
        expectTFLiteRejected(empty, "PACK operator requires at least 1 input(s)");
    }

    // PAD, RESIZE_BILINEAR, TRANSPOSE, MEAN (parseReduce), SPLIT, PRELU: 2 required inputs, no -1.
    auto checkBinaryOp = [](BuiltinOperator op, Options optKind, const char* opName) {
        Case s;
        s.deprecatedCode = op;
        s.options = optKind;
        s.shapes = {{1, 2, 2, 1}, {2}, {1, 2, 2, 1}};
        s.types = {TensorType_FLOAT32, TensorType_INT32, TensorType_FLOAT32};
        s.tensorBuffers = {0, 0, 0};
        s.outputs = {2};
        s.graphInputs = {0};
        s.graphOutputs = {2};

        s.inputs = {0, -1};
        expectTFLiteRejected(s, cv::format("%s input 1 must not be omitted", opName).c_str());
        s.inputs = {-1, 1};
        expectTFLiteRejected(s, cv::format("%s input 0 must not be omitted", opName).c_str());
        s.inputs = {0};
        expectTFLiteRejected(s, cv::format("%s operator requires at least 2 input(s)", opName).c_str());
    };
    checkBinaryOp(BuiltinOperator_PAD, OPT_NONE, "PAD");
    checkBinaryOp(BuiltinOperator_RESIZE_BILINEAR, OPT_RESIZE_BILINEAR, "RESIZE_BILINEAR");
    checkBinaryOp(BuiltinOperator_TRANSPOSE, OPT_NONE, "TRANSPOSE");
    checkBinaryOp(BuiltinOperator_MEAN, OPT_REDUCER, "MEAN");
    checkBinaryOp(BuiltinOperator_SPLIT, OPT_SPLIT, "SPLIT");
    checkBinaryOp(BuiltinOperator_PRELU, OPT_NONE, "PRELU");

    // STRIDED_SLICE: 4 required inputs, no -1.
    {
        Case ss;
        ss.deprecatedCode = BuiltinOperator_STRIDED_SLICE;
        ss.options = OPT_STRIDED_SLICE;
        ss.shapes = {{1, 4}, {2}, {2}, {2}, {1, 4}};
        ss.tensorBuffers = {0, 0, 0, 0, 0};
        ss.outputs = {4};
        ss.graphInputs = {0};
        ss.graphOutputs = {4};

        ss.inputs = {0, 1, 2, -1};
        expectTFLiteRejected(ss, "STRIDED_SLICE input 3 must not be omitted");
        ss.inputs = {-1, 1, 2, 3};
        expectTFLiteRejected(ss, "STRIDED_SLICE input 0 must not be omitted");
        ss.inputs = {0, 1, 2};
        expectTFLiteRejected(ss, "STRIDED_SLICE operator requires at least 4 input(s)");
    }

    // TFLite_Detection_PostProcess: 3 required inputs, no -1.
    {
        Case det;
        det.deprecatedCode = BuiltinOperator_CUSTOM;
        det.customCode = "TFLite_Detection_PostProcess";
        det.options = OPT_NONE;
        det.shapes = {{1, 1, 4}, {1, 1, 2}, {1, 4}, {1, 1, 4}};
        det.tensorBuffers = {0, 0, 0, 0};
        det.outputs = {3};
        det.graphInputs = {0, 1};
        det.graphOutputs = {3};

        det.inputs = {0, -1, 2};
        expectTFLiteRejected(det, "TFLite_Detection_PostProcess input 1 must not be omitted");
        det.inputs = {0, 1};
        expectTFLiteRejected(det, "TFLite_Detection_PostProcess operator requires at least 3 input(s)");
    }

    // Unary / pooling / activation / quant operators: reject empty or -1 inputs.
    auto checkUnaryOp = [](BuiltinOperator op, Options optKind, const char* customCode,
                           const char* opName, bool int8Mode = false) {
        Case s;
        s.deprecatedCode = op;
        s.customCode = customCode;
        s.options = optKind;
        s.shapes = {{1, 4, 4, 1}, {1, 2, 2, 1}};
        if (int8Mode)
        {
            s.types = {TensorType_INT8, TensorType_INT8};
            s.quants = std::vector<Quantization>(2);
        }
        s.tensorBuffers = {0, 0};
        s.outputs = {1};
        s.graphInputs = {0};
        s.graphOutputs = {1};
        if (customCode)
        {
            s.hasCustomOptions = true;
            s.customOptions = poolParams();
        }

        s.inputs = {-1};
        expectTFLiteRejected(s, cv::format("%s input 0 must not be omitted", opName).c_str());
        s.inputs = {};
        expectTFLiteRejected(s, cv::format("%s operator requires at least 1 input(s)", opName).c_str());
    };
    checkUnaryOp(BuiltinOperator_MAX_POOL_2D, OPT_POOL2D, nullptr, "MAX_POOL_2D");
    checkUnaryOp(BuiltinOperator_CUSTOM, OPT_NONE, "MaxPoolingWithArgmax2D", "MaxPoolingWithArgmax2D");
    checkUnaryOp(BuiltinOperator_QUANTIZE, OPT_NONE, nullptr, "QUANTIZE");
    checkUnaryOp(BuiltinOperator_SOFTMAX, OPT_NONE, nullptr, "SOFTMAX");
    checkUnaryOp(BuiltinOperator_SOFTMAX, OPT_NONE, nullptr, "SOFTMAX", true);
    checkUnaryOp(BuiltinOperator_CAST, OPT_NONE, nullptr, "CAST");
    checkUnaryOp(BuiltinOperator_RELU, OPT_NONE, nullptr, "RELU");

    // MaxUnpooling2D: 2 required inputs, no -1.
    {
        Case unpool = unpooling(poolParams());
        unpool.inputs = {0, -1};
        expectTFLiteRejected(unpool, "MaxUnpooling2D input 1 must not be omitted");
        unpool.inputs = {0};
        expectTFLiteRejected(unpool, "MaxUnpooling2D operator requires at least 2 input(s)");
    }

    // DEQUANTIZE: reject trailing omitted input (-1) on both empty-buffer and constant-buffer fast paths.
    {
        Case deqEmpty = dequantize();
        deqEmpty.shapes = {{1, 4}, {1, 4}};
        deqEmpty.inputs = {0, -1};
        expectTFLiteRejected(deqEmpty, "DEQUANTIZE input 1 must not be omitted");

        // Constant FP16 tensor [1.0, 2.0, 3.0, 4.0] converted on the populateNet fast path, then added to graph input.
        Case deqConst = dequantize();
        deqConst.shapes = {{1, 4}, {1, 4}, {1, 4}, {1, 4}};
        deqConst.types = {TensorType_FLOAT32, TensorType_FLOAT16, TensorType_FLOAT32, TensorType_FLOAT32};
        deqConst.tensorBuffers = {0, 1, 0, 0};
        deqConst.buffers = {std::vector<uint8_t>(), rawBytes<uint16_t>({0x3c00, 0x4000, 0x4200, 0x4400})};
        deqConst.inputs = {1};
        deqConst.outputs = {2};
        deqConst.secondDeprecatedCode = BuiltinOperator_ADD;
        deqConst.secondOptions = OPT_ADD;
        deqConst.secondInputs = {0, 2};
        deqConst.secondOutputs = {3};
        deqConst.graphInputs = {0};
        deqConst.graphOutputs = {3};

        Net net = expectTFLiteAccepted(deqConst);
        net.setPreferableBackend(DNN_BACKEND_OPENCV);
        net.setPreferableTarget(DNN_TARGET_CPU);
        Mat inp = (Mat_<float>(1, 4) << 10.0f, 20.0f, 30.0f, 40.0f);
        net.setInput(inp, "input");
        Mat out = net.forward();
        Mat ref = (Mat_<float>(1, 4) << 11.0f, 22.0f, 33.0f, 44.0f);
        normAssert(ref, out);

        // Same non-empty constant buffer with trailing -1 must be rejected before the early-continue fast path.
        Case deqConstTrailingMinus1 = deqConst;
        deqConstTrailingMinus1.inputs = {1, -1};
        expectTFLiteRejected(deqConstTrailingMinus1, "DEQUANTIZE input 1 must not be omitted");
    }
}

TEST(Test_TFLite_Importer, FixedArityPerOperator)
{
    using namespace tflite_fixture;

    // Every dispatched operator with its minimum number of inputs and its optional input slot,
    // if any. An input list one entry short must be rejected before the operator parser reads
    // past the end of it, and only the optional slot may be omitted with -1.
    struct Arity
    {
        BuiltinOperator op;
        const char* customCode;
        int minInputs;
        int optionalSlot;  // -1 if every input is required
    };
    const Arity operators[] = {
        {BuiltinOperator_CONV_2D, nullptr, 2, 2},
        {BuiltinOperator_DEPTHWISE_CONV_2D, nullptr, 2, 2},
        {BuiltinOperator_FULLY_CONNECTED, nullptr, 2, 2},
        {BuiltinOperator_CUSTOM, "Convolution2DTransposeBias", 2, 2},
        {BuiltinOperator_ADD, nullptr, 2, -1},
        {BuiltinOperator_MUL, nullptr, 2, -1},
        {BuiltinOperator_SUB, nullptr, 2, -1},
        {BuiltinOperator_DIV, nullptr, 2, -1},
        {BuiltinOperator_SQUARED_DIFFERENCE, nullptr, 2, -1},
        {BuiltinOperator_MAXIMUM, nullptr, 2, -1},
        {BuiltinOperator_MINIMUM, nullptr, 2, -1},
        {BuiltinOperator_PAD, nullptr, 2, -1},
        {BuiltinOperator_CUSTOM, "MaxUnpooling2D", 2, -1},
        {BuiltinOperator_RESIZE_BILINEAR, nullptr, 2, -1},
        {BuiltinOperator_RESIZE_NEAREST_NEIGHBOR, nullptr, 2, -1},
        {BuiltinOperator_TRANSPOSE, nullptr, 2, -1},
        {BuiltinOperator_REDUCE_MAX, nullptr, 2, -1},
        {BuiltinOperator_MEAN, nullptr, 2, -1},
        {BuiltinOperator_SUM, nullptr, 2, -1},
        {BuiltinOperator_SPLIT, nullptr, 2, -1},
        {BuiltinOperator_PRELU, nullptr, 2, -1},
        {BuiltinOperator_CUSTOM, "TFLite_Detection_PostProcess", 3, -1},
        {BuiltinOperator_STRIDED_SLICE, nullptr, 4, -1},
        {BuiltinOperator_RESHAPE, nullptr, 1, 1},
        {BuiltinOperator_SQRT, nullptr, 1, -1},
        {BuiltinOperator_RSQRT, nullptr, 1, -1},
        {BuiltinOperator_NEG, nullptr, 1, -1},
        {BuiltinOperator_RELU, nullptr, 1, -1},
        {BuiltinOperator_HARD_SWISH, nullptr, 1, -1},
        {BuiltinOperator_LOGISTIC, nullptr, 1, -1},
        {BuiltinOperator_LEAKY_RELU, nullptr, 1, -1},
        {BuiltinOperator_MAX_POOL_2D, nullptr, 1, -1},
        {BuiltinOperator_AVERAGE_POOL_2D, nullptr, 1, -1},
        {BuiltinOperator_CUSTOM, "MaxPoolingWithArgmax2D", 1, -1},
        {BuiltinOperator_CONCATENATION, nullptr, 1, -1},
        {BuiltinOperator_PACK, nullptr, 1, -1},
        {BuiltinOperator_QUANTIZE, nullptr, 1, -1},
        {BuiltinOperator_DEQUANTIZE, nullptr, 1, -1},
        {BuiltinOperator_SOFTMAX, nullptr, 1, -1},
        {BuiltinOperator_CAST, nullptr, 1, -1},
    };
    for (const Arity& a : operators)
    {
        const std::string name = a.customCode ? a.customCode : EnumNameBuiltinOperator(a.op);
        SCOPED_TRACE(name);
        Case s;
        s.deprecatedCode = a.op;
        s.customCode = a.customCode;
        s.options = OPT_NONE;
        s.inputs.clear();
        s.shapes = {{1, 4}, {1, 4}, {1, 4}, {1, 4}, {1, 4}};
        s.tensorBuffers = {0, 0, 0, 0, 0};
        for (int i = 0; i < a.minInputs - 1; ++i)
            s.inputs.push_back(i);
        s.outputs = {4};
        s.graphInputs = {0};
        s.graphOutputs = {4};
        const std::string reason =
            cv::format("%s operator requires at least %d input(s)", name.c_str(), a.minInputs);
        expectTFLiteRejected(s, reason.c_str());
    }

    // Omitting the last required input with -1 is rejected for every operator.
    for (const Arity& a : operators)
    {
        const std::string name = a.customCode ? a.customCode : EnumNameBuiltinOperator(a.op);
        SCOPED_TRACE(name);
        Case s;
        s.deprecatedCode = a.op;
        s.customCode = a.customCode;
        s.options = OPT_NONE;
        s.inputs.clear();
        s.shapes = {{1, 4}, {1, 4}, {1, 4}, {1, 4}, {1, 4}};
        s.tensorBuffers = {0, 0, 0, 0, 0};
        for (int i = 0; i < a.minInputs - 1; ++i)
            s.inputs.push_back(i);
        s.inputs.push_back(-1);
        s.outputs = {4};
        s.graphInputs = {0};
        s.graphOutputs = {4};
        expectTFLiteRejected(s, cv::format("%s %sinput %d must not be omitted", name.c_str(),
                                     a.optionalSlot >= 0 ? "required " : "", a.minInputs - 1).c_str());
    }

    // An omitted input right after the required ones is rejected unless the operator declares
    // that slot optional. (The optional slots themselves are exercised, with valid options, by
    // ConvAndReshapeOptionalInputs.)
    for (const Arity& a : operators)
    {
        const std::string name = a.customCode ? a.customCode : EnumNameBuiltinOperator(a.op);
        SCOPED_TRACE(name);
        ASSERT_TRUE(a.optionalSlot < 0 || a.optionalSlot == a.minInputs);
        if (a.optionalSlot >= 0)
            continue;
        Case s;
        s.deprecatedCode = a.op;
        s.customCode = a.customCode;
        s.options = OPT_NONE;
        s.inputs.clear();
        s.shapes = {{1, 4}, {1, 4}, {1, 4}, {1, 4}, {1, 4}};
        s.tensorBuffers = {0, 0, 0, 0, 0};
        for (int i = 0; i < a.minInputs; ++i)
            s.inputs.push_back(i);
        s.inputs.push_back(-1);
        s.outputs = {4};
        s.graphInputs = {0};
        s.graphOutputs = {4};
        expectTFLiteRejected(s, cv::format("%s input %d must not be omitted", name.c_str(),
                                     a.minInputs).c_str());
    }
}

}}  // namespace

#endif  // OPENCV_TEST_DNN_TFLITE
