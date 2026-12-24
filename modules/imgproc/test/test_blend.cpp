// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "test_precomp.hpp"
#include <string>

namespace opencv_test { namespace {

typedef testing::TestWithParam<int> Imgproc_BlendLinear_Channels;

static std::string blendLinearChannelName(const testing::TestParamInfo<int>& info)
{
    return cv::format("C%d", info.param);
}

TEST_P(Imgproc_BlendLinear_Channels, UInt8)
{
    const int cn = GetParam();
    const int rows = 2;
    const int cols = 67;

    Mat src1(rows, cols, CV_MAKETYPE(CV_8U, cn));
    Mat src2(rows, cols, CV_MAKETYPE(CV_8U, cn));
    Mat weights1(rows, cols, CV_32FC1);
    Mat weights2(rows, cols, CV_32FC1);
    Mat dst;

    for (int y = 0; y < rows; ++y)
    {
        for (int x = 0; x < cols; ++x)
        {
            weights1.at<float>(y, x) = 0.25f;
            weights2.at<float>(y, x) = 0.75f;
            for (int c = 0; c < cn; ++c)
            {
                src1.ptr<uchar>(y)[x * cn + c] = static_cast<uchar>((x + y + c) % 251);
                src2.ptr<uchar>(y)[x * cn + c] = static_cast<uchar>((3 * x + 2 * y + c) % 251);
            }
        }
    }

    blendLinear(src1, src2, weights1, weights2, dst);

    for (int y = 0; y < rows; ++y)
    {
        for (int x = 0; x < cols; ++x)
        {
            const float den = 0.25f + 0.75f + 1e-5f;
            for (int c = 0; c < cn; ++c)
            {
                const int offset = x * cn + c;
                const float num = src1.ptr<uchar>(y)[offset] * 0.25f + src2.ptr<uchar>(y)[offset] * 0.75f;
                EXPECT_EQ(saturate_cast<uchar>(num / den), dst.ptr<uchar>(y)[offset])
                    << "cn=" << cn << ", y=" << y << ", x=" << x << ", c=" << c;
            }
        }
    }
}

TEST_P(Imgproc_BlendLinear_Channels, Float32)
{
    const int cn = GetParam();
    const int rows = 2;
    const int cols = 7;

    Mat src1(rows, cols, CV_MAKETYPE(CV_32F, cn));
    Mat src2(rows, cols, CV_MAKETYPE(CV_32F, cn));
    Mat weights1(rows, cols, CV_32FC1, Scalar(0.25f));
    Mat weights2(rows, cols, CV_32FC1, Scalar(0.75f));
    Mat dst;

    for (int y = 0; y < rows; ++y)
    {
        for (int x = 0; x < cols; ++x)
        {
            for (int c = 0; c < cn; ++c)
            {
                src1.ptr<float>(y)[x * cn + c] = static_cast<float>(x + y + c) / 10.0f;
                src2.ptr<float>(y)[x * cn + c] = static_cast<float>(3 * x + 2 * y + c) / 10.0f;
            }
        }
    }

    blendLinear(src1, src2, weights1, weights2, dst);

    for (int y = 0; y < rows; ++y)
    {
        for (int x = 0; x < cols; ++x)
        {
            const float den = 0.25f + 0.75f + 1e-5f;
            for (int c = 0; c < cn; ++c)
            {
                const int offset = x * cn + c;
                const float num = src1.ptr<float>(y)[offset] * 0.25f + src2.ptr<float>(y)[offset] * 0.75f;
                EXPECT_NEAR(num / den, dst.ptr<float>(y)[offset], 1e-6f)
                    << "cn=" << cn << ", y=" << y << ", x=" << x << ", c=" << c;
            }
        }
    }
}

INSTANTIATE_TEST_CASE_P(Imgproc, Imgproc_BlendLinear_Channels,
                        testing::Values(1, 2, 3, 4, 5, 128), blendLinearChannelName);

TEST(Imgproc_BlendLinear, LargeRowInPlace)
{
    applyTestTag(CV_TEST_TAG_MEMORY_6GB);
    const int cols = INT_MAX / 128 + 1, cn = 128;
    Mat src1(1, cols, CV_8UC(cn));
    Mat src2(1, cols, CV_8UC(cn));

    for (size_t i = 0; i < src1.total() * src1.elemSize(); ++i)
        src1.data[i] = 20;
    for (size_t i = 0; i < src2.total() * src2.elemSize(); ++i)
        src2.data[i] = 100;
    Mat weights1(1, cols, CV_32FC1, Scalar(0.25f));
    Mat weights2(1, cols, CV_32FC1, Scalar(0.75f));

    cv::blendLinear(src1, src2, weights1, weights2, src1);

    const uchar expected = saturate_cast<uchar>((20 * 0.25f + 100 * 0.75f) / (0.25f + 0.75f + 1e-5f));
    EXPECT_EQ(expected, src1.ptr<uchar>()[0]);
    EXPECT_EQ(expected, src1.ptr<uchar>()[static_cast<size_t>(cols) * cn - 1]);
}
}} // namespace opencv_test
