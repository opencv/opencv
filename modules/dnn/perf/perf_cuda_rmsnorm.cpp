// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "perf_precomp.hpp"
#include <algorithm>
#include <cmath>

namespace opencv_test {

#ifdef HAVE_CUDA

typedef tuple<int, int, int, int, Target> RMSNormPerfParams;
typedef TestBaseWithParam<RMSNormPerfParams> Layer_RMSNormCUDA_Perf;

PERF_TEST_P_(Layer_RMSNormCUDA_Perf, Chain)
{
    const int depth = get<0>(GetParam());
    const int B = get<1>(GetParam());
    const int S = get<2>(GetParam());
    const int C = get<3>(GetParam());
    const Target target = get<4>(GetParam());

    const auto targets = getAvailableTargets(DNN_BACKEND_CUDA);
    if (std::find(targets.begin(), targets.end(), target) == targets.end())
        throw SkipTestException("Requested CUDA DNN target is not available");

    // 16-layer short chains expose the PCIe transfer vs CPU L3 crossover; 64-layer chains match
    // a 32-layer Transformer's norm count so device kernel work dominates.
    const std::string modelPath = findDataFile(
        cv::format("dnn/onnx/models/rms_norm_chain_%d.onnx", depth), true);
    Mat X(MatShape{B, S, C}, CV_32F), scale(MatShape{C}, CV_32F);
    randu(X, -1.f, 1.f);
    randu(scale, 0.99f, 1.01f);

    Net net = readNetFromONNX(modelPath, ENGINE_OPENCV);
    net.setPreferableBackend(DNN_BACKEND_CUDA);
    net.setPreferableTarget(target);
    net.setInput(X, "X");
    net.setInput(scale, "S");
    net.forward(); // eager warmup
    net.forward(); // capture CUDA graph

    TEST_CYCLE()
    {
        Mat out = net.forward();
    }
    SANITY_CHECK_NOTHING();
}

INSTANTIATE_TEST_CASE_P(/**/, Layer_RMSNormCUDA_Perf, testing::Values(
    make_tuple(16, 4, 512, 768, Target(DNN_TARGET_CUDA)),
    make_tuple(16, 4, 512, 768, Target(DNN_TARGET_CUDA_FP16)),
    make_tuple(16, 2, 512, 4096, Target(DNN_TARGET_CUDA)),
    make_tuple(16, 2, 512, 4096, Target(DNN_TARGET_CUDA_FP16)),
    make_tuple(64, 4, 512, 768, Target(DNN_TARGET_CUDA)),
    make_tuple(64, 4, 512, 768, Target(DNN_TARGET_CUDA_FP16)),
    make_tuple(64, 2, 512, 4096, Target(DNN_TARGET_CUDA)),
    make_tuple(64, 2, 512, 4096, Target(DNN_TARGET_CUDA_FP16)),
    make_tuple(64, 2, 512, 5120, Target(DNN_TARGET_CUDA)),
    make_tuple(64, 2, 512, 5120, Target(DNN_TARGET_CUDA_FP16))
));

typedef tuple<int, int, int, int, Target> RMSNormFFNPerfParams;
typedef TestBaseWithParam<RMSNormFFNPerfParams> Layer_RMSNormCUDA_PreNormFFN_Perf;

PERF_TEST_P_(Layer_RMSNormCUDA_PreNormFFN_Perf, Block)
{
    const int B = get<0>(GetParam());
    const int S = get<1>(GetParam());
    const int C = get<2>(GetParam());
    const int F = get<3>(GetParam());
    const Target target = get<4>(GetParam());

    const auto targets = getAvailableTargets(DNN_BACKEND_CUDA);
    if (std::find(targets.begin(), targets.end(), target) == targets.end())
        throw SkipTestException("Requested CUDA DNN target is not available");

    const std::string modelPath = findDataFile("dnn/onnx/models/rms_norm_prenorm_ffn.onnx", true);
    Mat X(MatShape{B, S, C}, CV_32F), scale(MatShape{C}, CV_32F);
    Mat W1(MatShape{C, F}, CV_32F), W2(MatShape{F, C}, CV_32F);
    randu(X, -1.f, 1.f);
    randu(scale, 0.5f, 1.5f);
    const float s1 = 1.f / std::sqrt(static_cast<float>(C));
    const float s2 = 1.f / std::sqrt(static_cast<float>(F));
    randu(W1, -s1, s1);
    randu(W2, -s2, s2);

    Net net = readNetFromONNX(modelPath, ENGINE_OPENCV);
    net.setPreferableBackend(DNN_BACKEND_CUDA);
    net.setPreferableTarget(target);
    net.setInput(X, "X");
    net.setInput(scale, "S");
    net.setInput(W1, "W1");
    net.setInput(W2, "W2");
    net.forward(); // eager warmup
    net.forward(); // capture CUDA graph

    TEST_CYCLE()
    {
        Mat out = net.forward();
    }
    SANITY_CHECK_NOTHING();
}

INSTANTIATE_TEST_CASE_P(/**/, Layer_RMSNormCUDA_PreNormFFN_Perf, testing::Values(
    make_tuple(4, 512, 768, 3072, Target(DNN_TARGET_CUDA)),
    make_tuple(4, 512, 768, 3072, Target(DNN_TARGET_CUDA_FP16)),
    make_tuple(2, 512, 1024, 4096, Target(DNN_TARGET_CUDA)),
    make_tuple(2, 512, 1024, 4096, Target(DNN_TARGET_CUDA_FP16))
));
#endif

} // namespace opencv_test
