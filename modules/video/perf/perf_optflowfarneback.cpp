// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
#include "perf_precomp.hpp"

namespace opencv_test { namespace {

const int SEQUENCE_LENGTH = 10;

static std::vector<Mat> makeSequence(Size size)
{
    Mat base(size.height * 2, size.width * 2, CV_8U);
    RNG(0x5eed).fill(base, RNG::UNIFORM, 0, 256);
    GaussianBlur(base, base, Size(9, 9), 3, 3);

    std::vector<Mat> frames;
    for( int i = 0; i < SEQUENCE_LENGTH; i++ )
    {
        Mat shift = Mat::eye(2, 3, CV_64F);
        shift.at<double>(0, 2) = 1.7 * i;
        shift.at<double>(1, 2) = -1.1 * i;
        Mat warped;
        warpAffine(base, warped, shift, base.size(), INTER_LINEAR);
        frames.push_back(warped(Rect(size.width / 2, size.height / 2,
                                     size.width, size.height)).clone());
    }
    return frames;
}

typedef tuple<Size, bool> FarnebackParams;
typedef TestBaseWithParam<FarnebackParams> DenseOpticalFlow_Farneback;

PERF_TEST_P(DenseOpticalFlow_Farneback, perf,
            Combine(Values(szVGA, sz720p), testing::Bool()))
{
    const Size size = get<0>(GetParam());
    const bool reuseExpansion = get<1>(GetParam());

    const std::vector<Mat> frames = makeSequence(size);
    Mat flow;

    Ptr<FarnebackOpticalFlow> algo = FarnebackOpticalFlow::create();
    algo->setFlags(reuseExpansion ? OPTFLOW_FARNEBACK_REUSE_EXPANSION : 0);

    TEST_CYCLE()
    {
        for( int i = 0; i + 1 < SEQUENCE_LENGTH; i++ )
            algo->calc(frames[i], frames[i + 1], flow);
    }

    SANITY_CHECK_NOTHING();
}

static void makeFramePair(Size sz, Mat& frame1, Mat& frame2)
{
    // Synthetic frame pair: random low-frequency texture + small displacement field.
    int src_scale = 3;
    Mat tmp(Size(sz.width >> src_scale, sz.height >> src_scale), CV_8U);
    randu(tmp, 0, 255);
    resize(tmp, frame1, sz, 0, 0, INTER_LINEAR);

    // Build a smooth displacement field and remap to create frame2.
    Mat disp(Size(sz.width >> 4, sz.height >> 4), CV_32FC2);
    randn(disp, 0.0, 3.0);
    resize(disp, disp, sz, 0, 0, INTER_CUBIC);
    for (int i = 0; i < disp.rows; i++)
        for (int j = 0; j < disp.cols; j++)
            disp.at<Vec2f>(i, j) += Vec2f((float)j, (float)i);

    Mat frame1f;
    frame1.convertTo(frame1f, CV_32F);
    Mat frame2f;
    remap(frame1f, frame2f, disp, Mat(), INTER_LINEAR, BORDER_REPLICATE);
    frame2f.convertTo(frame2, CV_8U);
}

CV_ENUM(FarnebackFlags, 0, OPTFLOW_FARNEBACK_GAUSSIAN)

typedef tuple<Size, int, FarnebackFlags> FarnebackCalcParams;
typedef TestBaseWithParam<FarnebackCalcParams> DenseOpticalFlow_FarnebackCalc;

PERF_TEST_P(DenseOpticalFlow_FarnebackCalc, calcOpticalFlowFarneback,
            Combine(
                Values(szVGA, sz720p),
                Values(5, 7),         // polyN
                FarnebackFlags::all()
            ))
{
    Size sz    = get<0>(GetParam());
    int polyN  = get<1>(GetParam());
    int flags  = get<2>(GetParam());

    double polySigma = polyN == 5 ? 1.1 : 1.5;

    Mat frame1(sz, CV_8U);
    Mat frame2(sz, CV_8U);
    makeFramePair(sz, frame1, frame2);

    Mat flow;

    TEST_CYCLE()
    {
        calcOpticalFlowFarneback(frame1, frame2, flow,
                                 0.5,  // pyr_scale
                                 3,    // levels
                                 15,   // winsize
                                 3,    // iterations
                                 polyN, polySigma, flags);
    }

    SANITY_CHECK_NOTHING();
}

}} // namespace
