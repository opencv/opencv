#include "test_precomp.hpp"
#include <opencv2/dnn/layer.hpp>

namespace opencv_test {

TEST(DNN_Reduce, LogSumExpOverflow)
{
    cv::dnn::LayerParams params;
    params.set("reduce", "log_sum_exp");
    params.set("keepdims", true);

    const int axis = 1;
    params.set("axes", cv::dnn::DictValue::arrayInt(&axis, 1));

    cv::Ptr<cv::dnn::Layer> layer =
        cv::dnn::LayerFactory::createLayerInstance("Reduce", params);

    ASSERT_FALSE(layer.empty());

    const float values[] = {100.f, -1000.f, 0.f};

    for (float x : values)
    {
        cv::Mat input(1, 2, CV_32F);
        input.at<float>(0, 0) = x;
        input.at<float>(0, 1) = x + 1.f;
        cv::dnn::Net net;
        int id = net.addLayer("reduce", "Reduce", params);
        net.connect(0, 0, id, 0);
        net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
        net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
        net.setInput(input);

        cv::Mat output = net.forward("reduce");
        ASSERT_FALSE(output.empty());

        const float expected = x + 1.f + std::log1p(std::exp(-1.f));

        EXPECT_NEAR(expected, output.at<float>(0, 0), 1e-4f);
    }
}

} // namespace opencv_test
