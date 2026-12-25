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

namespace opencv_test { namespace {

using namespace cv;
using namespace cv::dnn;

class Test_TFLite : public DNNTestLayer {
public:
    void testModel(Net& net, const std::string& modelName, const Mat& input, double l1 = 0, double lInf = 0);
    void testModel(const std::string& modelName, const Mat& input, double l1 = 0, double lInf = 0);
    void testModel(const std::string& modelName, const Size& inpSize, double l1 = 0, double lInf = 0, int interpolation = cv::INTER_LINEAR);
    void testLayer(const std::string& modelName, double l1 = 0, double lInf = 0);
};

void testInputShapes(const Net& net, const std::vector<Mat>& inps) {
    std::vector<MatShape> inLayerShapes;
    std::vector<MatShape> outLayerShapes;
    net.getLayerShapes(MatShape(), CV_32F, 0, inLayerShapes, outLayerShapes);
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

void Test_TFLite::testModel(const std::string& modelName, const Size& inpSize, double l1, double lInf, int interpolation)
{
    Mat input = imread(findDataFile("cv/shared/lena.png"));
    input = blobFromImage(input, 1.0 / 255, inpSize, 0, true, true, CV_32F, interpolation);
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
    double l1 = 0.069, lInf = 0.29;
    if (target == DNN_TARGET_CPU_FP16 || target == DNN_TARGET_CUDA_FP16 || target == DNN_TARGET_OPENCL_FP16 || target == DNN_TARGET_MYRIAD ||
        (backend == DNN_BACKEND_INFERENCE_ENGINE_NGRAPH && target == DNN_TARGET_OPENCL))
    {
        l1 = 0.15;
        lInf = 0.82;
    }
    testModel("face_landmark", Size(192, 192), l1, lInf, cv::INTER_LINEAR_EXACT);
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
        int64_t *poolIdsData = poolIds.ptr<int64_t>(0, c);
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
                    EXPECT_EQ(poolIdsData[y * 64 + x], (int64_t)maxIdx) << errMsg;
                }
                EXPECT_EQ(unpoolOutData[maxIdx], unpoolInpData[y * 64 + x]) << errMsg;
            }
        }
    }
}

TEST_P(Test_TFLite, EfficientDet_int8) {
    if (backend == DNN_BACKEND_INFERENCE_ENGINE_NGRAPH)
        applyTestTag(CV_TEST_TAG_DNN_SKIP_IE_NGRAPH); // TODO: fix this test for OpenVINO

    if (target != DNN_TARGET_CPU || (backend != DNN_BACKEND_OPENCV &&
        backend != DNN_BACKEND_TIMVX && backend != DNN_BACKEND_INFERENCE_ENGINE_NGRAPH)) {
        throw SkipTestException("Only OpenCV and OpenVINO targets support INT8 on CPU");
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
    normAssertDetections(ref, out, "", 0.65, 0.05, 0.1);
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

// shrink_axis_mask: single and multiple shrunk axes.
TEST_P(Test_TFLite, StridedSliceShrink) {
    testLayer("strided_slice_shrink_1");
    testLayer("strided_slice_shrink_2");
}

TEST_P(Test_TFLite, Slice) {
    testLayer("slice");
}

TEST_P(Test_TFLite, Sign) {
    testLayer("sign");
}

TEST_P(Test_TFLite, BatchMatMul) {
    // CUDA_FP16 runs the GEMM on half storage; it gets the default FP16 bound
    if (target == DNN_TARGET_CUDA_FP16)
        testLayer("batch_matmul");
    else
        testLayer("batch_matmul", 1e-5, 1e-4);
}

TEST_P(Test_TFLite, Select) {
    testLayer("select");
}

TEST_P(Test_TFLite, TopK) {
    testLayer("top_k");
}

TEST_P(Test_TFLite, Less) {
    testLayer("less");
}

TEST_P(Test_TFLite, NotEqual) {
    testLayer("not_equal");
}

TEST_P(Test_TFLite, LogicalAnd) {
    testLayer("logical_and");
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

// A multi-output model must keep all declared outputs, not just the last operator's.
TEST_P(Test_TFLite, multi_output_names)
{
    Net net = readNetFromTFLite(findDataFile("dnn/tflite/face_detection_short_range.tflite", false));

    net.setPreferableBackend(backend);
    net.setPreferableTarget(target);

    std::vector<String> outNames = net.getUnconnectedOutLayersNames();
    std::sort(outNames.begin(), outNames.end());
    ASSERT_EQ(outNames, (std::vector<String>{"classificators", "regressors"}));
}

// end2end head [1,300,C] rows -> Nx7 [batch,cls,conf,x1,y1,x2,y2] for normAssertDetections
static Mat decodeYoloEnd2End(const Mat& out, float confThr = 0.25f)
{
    int n = out.size[out.dims - 2];
    Mat d = out.reshape(1, n);
    std::vector<float> rows;
    for (int i = 0; i < n; ++i)
    {
        const float* r = d.ptr<float>(i);
        if (r[4] < confThr)
            continue;
        float v[7] = {0.f, r[5], r[4], r[0], r[1], r[2], r[3]};
        rows.insert(rows.end(), v, v + 7);
    }
    return Mat((int)(rows.size() / 7), 7, CV_32F, rows.data()).clone();
}

// classic head [1, 4+numClasses, numAnchors] -> Nx7 [batch,cls,conf,x1,y1,x2,y2] after NMS
static Mat decodeYoloClassic(const Mat& out, float confThr = 0.25f, float nmsThr = 0.45f)
{
    Mat t;
    cv::transpose(out.reshape(1, out.size[1]), t);   // [numAnchors, 4+numClasses]
    int nc = t.cols - 4;
    std::vector<Rect2d> boxes;
    std::vector<float> scores;
    std::vector<int> ids;
    for (int i = 0; i < t.rows; ++i)
    {
        const float* r = t.ptr<float>(i);
        Point maxLoc;
        double conf;
        minMaxLoc(Mat(1, nc, CV_32F, (void*)(r + 4)), 0, &conf, 0, &maxLoc);
        if (conf < confThr)
            continue;
        boxes.push_back(Rect2d(r[0] - r[2] / 2, r[1] - r[3] / 2, r[2], r[3]));
        scores.push_back((float)conf);
        ids.push_back(maxLoc.x);
    }
    std::vector<int> keep;
    cv::dnn::NMSBoxes(boxes, scores, confThr, nmsThr, keep);
    std::vector<float> rows;
    for (int j : keep)
    {
        const Rect2d& b = boxes[j];
        float v[7] = {0.f, (float)ids[j], scores[j], (float)b.x, (float)b.y,
                      (float)(b.x + b.width), (float)(b.y + b.height)};
        rows.insert(rows.end(), v, v + 7);
    }
    return Mat((int)(rows.size() / 7), 7, CV_32F, rows.data()).clone();
}

TEST_P(Test_TFLite, yolov8n)
{
    Net net = readNet(findDataFile("dnn/tflite/yolov8n.tflite", false));
    net.setPreferableBackend(backend);
    net.setPreferableTarget(target);
    Mat input = blobFromImage(imread(findDataFile("dnn/dog416.png")), 1.0 / 255, Size(640, 640), Scalar(), true, false);
    testInputShapes(net, {input});
    net.setInput(input);
    Mat out = net.forward();
    // reference detections from the real TFLite runtime
    float refData[] = {
        0, 16, 0.829000f, 0.171249f, 0.385993f, 0.403052f, 0.938615f,
        0, 1,  0.806363f, 0.161169f, 0.236250f, 0.738703f, 0.730268f,
        0, 7,  0.576536f, 0.607749f, 0.130276f, 0.900613f, 0.297468f,
    };
    normAssertDetections(Mat(3, 7, CV_32F, refData), decodeYoloClassic(out), "", 0.25, 0.01, 0.02);
}

TEST_P(Test_TFLite, yolov5nu)
{
    Net net = readNet(findDataFile("dnn/tflite/yolov5nu.tflite", false));
    net.setPreferableBackend(backend);
    net.setPreferableTarget(target);
    Mat input = blobFromImage(imread(findDataFile("dnn/dog416.png")), 1.0 / 255, Size(640, 640), Scalar(), true, false);
    testInputShapes(net, {input});
    net.setInput(input);
    Mat out = net.forward();
    float refData[] = {
        0, 16, 0.840335f, 0.171856f, 0.382436f, 0.406565f, 0.921805f,
        0, 7,  0.647125f, 0.607092f, 0.128508f, 0.902305f, 0.299463f,
        0, 1,  0.494057f, 0.160287f, 0.242356f, 0.740009f, 0.736629f,
    };
    normAssertDetections(Mat(3, 7, CV_32F, refData), decodeYoloClassic(out), "", 0.25, 0.01, 0.02);
}

TEST_P(Test_TFLite, yolo26n)
{
    Net net = readNet(findDataFile("dnn/tflite/yolo26n.tflite", false));
    net.setPreferableBackend(backend);
    net.setPreferableTarget(target);
    Mat input = blobFromImage(imread(findDataFile("dnn/dog416.png")), 1.0 / 255, Size(640, 640), Scalar(), true, false);
    testInputShapes(net, {input});
    net.setInput(input);
    Mat out = net.forward();
    Mat ref = blobFromNPY(findDataFile("dnn/tflite/yolo26n_out_serving_default_output_0_output.npy"));
    normAssertDetections(decodeYoloEnd2End(ref), decodeYoloEnd2End(out), "", 0.5, 0.01, 0.02);
}

TEST_P(Test_TFLite, yolo26n_seg)
{
    Net net = readNet(findDataFile("dnn/tflite/yolo26n-seg.tflite", false));
    net.setPreferableBackend(backend);
    net.setPreferableTarget(target);
    Mat input = blobFromImage(imread(findDataFile("dnn/street.png")), 1.0 / 255, Size(640, 640), Scalar(), true, false);
    testInputShapes(net, {input});
    net.setInput(input);
    // the mask-proto output has no reference; validate the detection head only
    Mat out = net.forward("serving_default_output_0_output");
    Mat ref = blobFromNPY(findDataFile("dnn/tflite/yolo26n-seg_out_serving_default_output_0_output.npy"));
    normAssertDetections(decodeYoloEnd2End(ref), decodeYoloEnd2End(out), "", 0.5, 0.01, 0.02);
}

TEST_P(Test_TFLite, resnet18)
{
    Net net = readNet(findDataFile("dnn/tflite/resnet18.tflite", false));
    Mat input = blobFromImage(imread(findDataFile("dnn/space_shuttle.jpg")), 1.0 / 255, Size(224, 224), Scalar(), true, false);
    testModel(net, "resnet18", input, 0.05, 0.2);
}

TEST_P(Test_TFLite, mobilenet_v2)
{
    Net net = readNet(findDataFile("dnn/tflite/mobilenet_v2.tflite", false));
    Mat input = blobFromImage(imread(findDataFile("dnn/space_shuttle.jpg")), 1.0 / 255, Size(224, 224), Scalar(), true, false);
    testModel(net, "mobilenet_v2", input, 0.05, 0.15);
}

TEST_P(Test_TFLite, squeezenet1_1)
{
    Net net = readNet(findDataFile("dnn/tflite/squeezenet1_1.tflite", false));
    Mat input = blobFromImage(imread(findDataFile("dnn/space_shuttle.jpg")), 1.0 / 255, Size(224, 224), Scalar(), true, false);
    testModel(net, "squeezenet1_1", input, 0.05, 0.15);
}

TEST_P(Test_TFLite, yunet)
{
    Net net = readNet(findDataFile("dnn/tflite/yunet_float32.tflite", false));
    Mat input = blobFromImage(imread(findDataFile("cv/shared/lena.png")), 1.0 / 255, Size(160, 120), Scalar(), true, false);
    testModel(net, "yunet_float32", input, 1e-4, 1e-2);
}

TEST_P(Test_TFLite, hand_landmark)
{
    Net net = readNet(findDataFile("dnn/tflite/hand_landmark_lite.tflite", false));
    Mat hand = imread(findDataFile("dnn/pose.png"))(Rect(0, 138, 140, 140));
    Mat input = blobFromImage(hand, 1.0 / 255, Size(224, 224), Scalar(), true, false, CV_32F, /*interpolation*/cv::INTER_LINEAR_EXACT);
    // NOTE: reference coordinates were generated with INTER_LINEAR resize and a bit different from what we get with cv::INTER_LINEAR_EXACT
    // cv::INTER_LINEAR_EXACT is used to get stable inference independently on platform optimizations and HAL for resize.
    testModel(net, "hand_landmark_lite", input, 0.21, 0.5);
}

TEST_P(Test_TFLite, pose_landmark)
{
    Net net = readNet(findDataFile("dnn/tflite/pose_landmark_lite.tflite", false));
    net.setPreferableBackend(backend);
    net.setPreferableTarget(target);
    Mat input = blobFromImage(imread(findDataFile("dnn/pose.png")), 1.0 / 255, Size(256, 256), Scalar(), true, false);
    testInputShapes(net, {input});
    net.setInput(input);
    std::vector<String> outNames = net.getUnconnectedOutLayersNames();
    std::vector<Mat> outs;
    net.forward(outs, outNames);
    ASSERT_EQ(outs.size(), 5);
    // The reference stores 4D outputs as NHWC; compare the 2D outputs only.
    for (size_t i = 0; i < outNames.size(); ++i)
    {
        if (outs[i].dims > 2)
            continue;
        std::replace(outNames[i].begin(), outNames[i].end(), ':', '_');
        Mat ref = blobFromNPY(findDataFile("dnn/tflite/pose_landmark_lite_out_" + outNames[i] + ".npy"));
        normAssert(ref, outs[i], outNames[i].c_str(), 0.15, 1.5);
    }
}

// x -> RELU -> y, where the operator's outputs[0] tensor index is out of range.
// The subgraph has 2 tensors, so 2 is the first out-of-range index.
TEST(Test_TFLite_Importer, reject_out_of_range_tensor_index)
{
    for (int idx : {2, 1000})
    {
        std::string model = findDataFile(format("dnn/tflite/invalid_tensor_index_%d.tflite", idx));
        EXPECT_THROW(readNetFromTFLite(model), cv::Exception) << "output tensor index " << idx;
    }
}

// Minimal FlatBuffers writer for tiny in-memory TFLite models (opencv_test_dnn has no FlatBuffers headers).
// The buffer is built back to front, like flatbuffers::FlatBufferBuilder. Objects are referred to by
// their distance from the end of the buffer. Every table field takes a 4-byte slot. This is valid for
// the byte, int, uint and offset fields used below.
class TFLiteModelWriter
{
public:
    struct Field
    {
        enum Kind { NONE, SCALAR, REF } kind;
        uint32_t value;
    };
    static Field none() { return Field{Field::NONE, 0}; }
    static Field scalar(int64_t v) { return Field{Field::SCALAR, (uint32_t)v}; }
    static Field ref(uint32_t r) { return Field{Field::REF, r}; }

    uint32_t ints(const std::vector<int>& v)
    {
        alignFor(4 * v.size());
        for (size_t i = v.size(); i > 0; --i)
            put32((uint32_t)v[i - 1]);
        put32((uint32_t)v.size());
        return size();
    }

    uint32_t bytes(const std::vector<uchar>& v)
    {
        alignFor(v.size());
        buf.insert(buf.begin(), v.begin(), v.end());
        put32((uint32_t)v.size());
        return size();
    }

    uint32_t string(const std::string& s)
    {
        alignFor(s.size() + 1);
        buf.insert(buf.begin(), (uchar)0);
        buf.insert(buf.begin(), s.begin(), s.end());
        put32((uint32_t)s.size());
        return size();
    }

    uint32_t refs(const std::vector<uint32_t>& v)
    {
        alignFor(4 * v.size());
        for (size_t i = v.size(); i > 0; --i)
            put32(size() + 4 - v[i - 1]);
        put32((uint32_t)v.size());
        return size();
    }

    uint32_t table(const std::vector<Field>& fields)
    {
        alignFor(0);
        std::vector<uint16_t> offsets(fields.size() + fields.size() % 2, 0);  // keep vtable 4-byte aligned
        uint16_t inlineSize = 4;
        for (size_t i = 0; i < fields.size(); ++i)
        {
            if (fields[i].kind != Field::NONE)
            {
                offsets[i] = inlineSize;
                inlineSize += 4;
            }
        }
        for (size_t i = fields.size(); i > 0; --i)
        {
            const Field& f = fields[i - 1];
            if (f.kind == Field::SCALAR)
                put32(f.value);
            else if (f.kind == Field::REF)
                put32(size() + 4 - f.value);
        }
        const uint16_t vtableSize = (uint16_t)(4 + 2 * offsets.size());
        put32(vtableSize);  // soffset from the table to its vtable, which directly precedes it
        const uint32_t tableRef = size();
        for (size_t i = offsets.size(); i > 0; --i)
            put16(offsets[i - 1]);
        put16(inlineSize);
        put16(vtableSize);
        return tableRef;
    }

    std::vector<uchar> finish(uint32_t root, const char identifier[4])
    {
        alignFor(0);
        buf.insert(buf.begin(), identifier, identifier + 4);
        put32(size() + 4 - root);
        return buf;
    }

private:
    std::vector<uchar> buf;

    uint32_t size() const { return (uint32_t)buf.size(); }
    // Pad so that the next n bytes written in front end up 4-byte aligned.
    void alignFor(size_t n) { buf.insert(buf.begin(), (4 - (buf.size() + n) % 4) % 4, (uchar)0); }
    void put16(uint16_t v)
    {
        const uchar b[] = {(uchar)v, (uchar)(v >> 8)};
        buf.insert(buf.begin(), b, b + 2);
    }
    void put32(uint32_t v)
    {
        const uchar b[] = {(uchar)v, (uchar)(v >> 8), (uchar)(v >> 16), (uchar)(v >> 24)};
        buf.insert(buf.begin(), b, b + 4);
    }
};

struct TFLiteTensorDesc
{
    std::string name;
    std::vector<int> shape;
    int type;                   // TFLite TensorType
    std::vector<int> data;      // non-empty for constant INT32 tensors
};

enum { TFLITE_FLOAT32 = 0, TFLITE_INT32 = 2 };       // TensorType
enum { TFLITE_RELU = 19, TFLITE_TRANSPOSE = 39 };    // BuiltinOperator

// Model with one subgraph, one operator code and one operator. Graph input is tensor 0,
// graph outputs are the operator outputs.
static std::vector<uchar> makeSingleOpTFLiteModel(const std::vector<TFLiteTensorDesc>& tensors, int builtinCode,
                                                  uint32_t opcodeIndex, const std::vector<int>& opInputs,
                                                  const std::vector<int>& opOutputs)
{
    typedef TFLiteModelWriter W;
    W w;
    std::vector<uint32_t> buffers(1, w.table({}));  // buffer 0 is the empty buffer of non-constant tensors
    std::vector<uint32_t> tensorRefs;
    for (const TFLiteTensorDesc& t : tensors)
    {
        uint32_t bufferIdx = 0;
        if (!t.data.empty())
        {
            std::vector<uchar> data;
            for (int v : t.data)
                for (int s = 0; s < 32; s += 8)
                    data.push_back((uchar)((uint32_t)v >> s));
            const uint32_t dataRef = w.bytes(data);
            bufferIdx = (uint32_t)buffers.size();
            buffers.push_back(w.table({W::ref(dataRef)}));  // Buffer.data
        }
        const uint32_t shape = w.ints(t.shape);
        const uint32_t name = w.string(t.name);
        // Tensor: shape, type, buffer, name
        tensorRefs.push_back(w.table({W::ref(shape), W::scalar(t.type), W::scalar(bufferIdx), W::ref(name)}));
    }
    // Operator: opcode_index, inputs, outputs
    const uint32_t opIns = w.ints(opInputs), opOuts = w.ints(opOutputs);
    const uint32_t op = w.table({W::scalar(opcodeIndex), W::ref(opIns), W::ref(opOuts)});
    // SubGraph: tensors, inputs, outputs, operators, name
    const uint32_t sgTensors = w.refs(tensorRefs), sgInputs = w.ints({0}), sgOutputs = w.ints(opOutputs);
    const uint32_t sgOps = w.refs({op}), sgName = w.string("main");
    const uint32_t subgraph = w.table({W::ref(sgTensors), W::ref(sgInputs), W::ref(sgOutputs),
                                       W::ref(sgOps), W::ref(sgName)});
    // OperatorCode: deprecated_builtin_code, custom_code, version, builtin_code
    const uint32_t opCode = w.table({W::scalar(builtinCode), W::none(), W::scalar(1), W::scalar(builtinCode)});
    // Model: version, operator_codes, subgraphs, description, buffers
    const uint32_t opCodes = w.refs({opCode}), subgraphs = w.refs({subgraph}), modelBuffers = w.refs(buffers);
    const uint32_t model = w.table({W::scalar(3), W::ref(opCodes), W::ref(subgraphs), W::none(), W::ref(modelBuffers)});
    return w.finish(model, "TFL3");
}

// x -> TRANSPOSE(perm) -> y, with x declared as [1, 2, 3, 4].
// perm [0, 2, 3, 1] is the pattern that marks the graph input as NCHW.
static std::vector<uchar> makeTransposeTFLiteModel(uint32_t opcodeIndex = 0, int permIdx = 1)
{
    return makeSingleOpTFLiteModel({
            {"x", {1, 2, 3, 4}, TFLITE_FLOAT32, {}},
            {"perm", {4}, TFLITE_INT32, {0, 2, 3, 1}},
            {"y", {1, 3, 4, 2}, TFLITE_FLOAT32, {}}},
        TFLITE_TRANSPOSE, opcodeIndex, {0, permIdx}, {2});
}

static Mat makeRangeInput(const std::vector<int>& shape)
{
    Mat input(shape, CV_32F);
    for (size_t i = 0; i < input.total(); ++i)
        input.ptr<float>()[i] = (float)i - 12.f;
    return input;
}

// The model must pass the FlatBuffers verifier and be rejected by the importer's index validation.
static void expectIndexRejected(const std::vector<uchar>& model, const std::string& message)
{
    try
    {
        readNetFromTFLite(model);
        ADD_FAILURE() << "model was not rejected";
    }
    catch (const cv::Exception& e)
    {
        EXPECT_NE(std::string::npos, e.err.find(message)) << e.err;
    }
}

// Layout detection must still run after index validation and keep an NCHW input as is.
TEST(Test_TFLite_Importer, nchw_input_from_transpose)
{
    Net net = readNetFromTFLite(makeTransposeTFLiteModel());
    Mat input = makeRangeInput({1, 2, 3, 4});
    testInputShapes(net, {input});  // input is not converted from NHWC
    net.setInput(input);
    Mat out = net.forward();
    // The NCHW->NHWC transpose only retags the layout, so the output matches the input.
    ASSERT_EQ(shape(out), shape(input));
    EXPECT_EQ(0, cvtest::norm(out, input, NORM_INF));
}

// Control: an input whose first consumer is not a TRANSPOSE stays NHWC.
TEST(Test_TFLite_Importer, nhwc_input_control)
{
    Net net = readNetFromTFLite(makeSingleOpTFLiteModel({
            {"x", {1, 3, 4, 2}, TFLITE_FLOAT32, {}},
            {"y", {1, 3, 4, 2}, TFLITE_FLOAT32, {}}},
        TFLITE_RELU, 0, {0}, {1}));
    Mat input = makeRangeInput({1, 2, 3, 4});
    testInputShapes(net, {input});  // NHWC [1, 3, 4, 2] is exposed as NCHW [1, 2, 3, 4]
    net.setInput(input);
    Mat out = net.forward();
    Mat ref = max(input, 0);
    ASSERT_EQ(shape(out), shape(ref));
    EXPECT_EQ(0, cvtest::norm(out, ref, NORM_INF));
}

// The first consumer of the graph input has an out-of-range opcode_index. Layout detection reads
// operator_codes[opcode_index], so validation must reject the model before that.
// Far out-of-range values crash the import if layout detection runs first.
TEST(Test_TFLite_Importer, reject_out_of_range_opcode_index)
{
    for (uint32_t idx : {1u, 1000u, 0x40000000u, 0xFFFFFFFFu})
    {
        SCOPED_TRACE(cv::format("opcode index %u", idx));
        expectIndexRejected(makeTransposeTFLiteModel(idx, 1), "operator code index is out of range");
    }
}

// TRANSPOSE on the graph input with an out-of-range permutation tensor index, which layout detection reads.
TEST(Test_TFLite_Importer, reject_out_of_range_transpose_perm_index)
{
    for (int idx : {3, 1000, 0x40000000, -2, std::numeric_limits<int>::min()})
    {
        SCOPED_TRACE(cv::format("permutation index %d", idx));
        expectIndexRejected(makeTransposeTFLiteModel(0, idx), "operator input tensor index is out of range");
    }
}

// -1 (omitted optional input) passes index validation but must not be used to look up the permutation
// tensor. Layout detection then just treats the input as NHWC; the import may still fail later.
TEST(Test_TFLite_Importer, transpose_omitted_perm_index)
{
    try
    {
        readNetFromTFLite(makeTransposeTFLiteModel(0, -1));
    }
    catch (const cv::Exception&)
    {
        // a regular import error is fine, only out-of-bounds access is not
    }
}

INSTANTIATE_TEST_CASE_P(/**/, Test_TFLite, dnnBackendsAndTargets());

}}  // namespace

#endif  // OPENCV_TEST_DNN_TFLITE
