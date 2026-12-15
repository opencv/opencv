// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "test_precomp.hpp"
#include "../src/blend_linear.impl.hpp"
#include <string>

namespace opencv_test { namespace {

typedef testing::TestWithParam<int> Imgproc_BlendLinear_Channels;

static std::string blendLinearChannelName(const testing::TestParamInfo<int>& info)
{
    return cv::format("C%d", info.param);
}

struct BlendLinearChunkRecorder
{
    explicit BlendLinearChunkRecorder(std::vector<std::pair<int, int> >& _chunks) : chunks(&_chunks) {}

    void operator()(int pixelOffset, int pixelCount) const
    {
        chunks->push_back(std::make_pair(pixelOffset, pixelCount));
    }

    std::vector<std::pair<int, int> >* chunks;
};

TEST_P(Imgproc_BlendLinear_Channels, UInt8)
{
    const int cn = GetParam();
    const int rows = 2;
    const int cols = 7;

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

TEST(Imgproc_BlendLinear, MultipleChunksUInt8)
{
    const int cols = 13, cn = 4, chunkPixels = 5;
    Mat src1(1, cols, CV_8UC(cn)), src2(1, cols, CV_8UC(cn));
    Mat weights1(1, cols, CV_32FC1), weights2(1, cols, CV_32FC1);
    Mat dst(1, cols, CV_8UC(cn), Scalar::all(0));

    for (int x = 0; x < cols; ++x)
    {
        weights1.at<float>(0, x) = 0.1f + x * 0.03f;
        weights2.at<float>(0, x) = 0.9f - x * 0.02f;
        for (int c = 0; c < cn; ++c)
        {
            src1.ptr<uchar>()[x * cn + c] = static_cast<uchar>(x * 13 + c * 7);
            src2.ptr<uchar>()[x * cn + c] = static_cast<uchar>(220 - x * 9 - c * 5);
        }
    }

    std::vector<std::pair<int, int> > chunks;
    cv::blend_linear_impl::BlendLinearInvoker<uchar, BlendLinearChunkRecorder> invoker(
        src1, src2, weights1, weights2, dst, chunkPixels, BlendLinearChunkRecorder(chunks));
    invoker(Range(0, 1));

    ASSERT_EQ(3u, chunks.size());
    EXPECT_EQ(0, chunks[0].first);
    EXPECT_EQ(5, chunks[0].second);
    EXPECT_EQ(5, chunks[1].first);
    EXPECT_EQ(5, chunks[1].second);
    EXPECT_EQ(10, chunks[2].first);
    EXPECT_EQ(3, chunks[2].second);

    for (int x = 0; x < cols; ++x)
    {
        const float w1 = weights1.at<float>(0, x), w2 = weights2.at<float>(0, x);
        for (int c = 0; c < cn; ++c)
        {
            const int offset = x * cn + c;
            const float expected = (src1.ptr<uchar>()[offset] * w1 + src2.ptr<uchar>()[offset] * w2) / (w1 + w2 + 1e-5f);
            EXPECT_EQ(saturate_cast<uchar>(expected), dst.ptr<uchar>()[offset]) << "x=" << x << ", c=" << c;
        }
    }
}

TEST(Imgproc_BlendLinear, MultipleChunksFloat32)
{
    const int cols = 13, cn = 3, chunkPixels = 5;
    Mat src1(1, cols, CV_32FC(cn)), src2(1, cols, CV_32FC(cn));
    Mat weights1(1, cols, CV_32FC1), weights2(1, cols, CV_32FC1);
    Mat dst(1, cols, CV_32FC(cn), Scalar::all(0));

    for (int x = 0; x < cols; ++x)
    {
        weights1.at<float>(0, x) = 0.1f + x * 0.03f;
        weights2.at<float>(0, x) = 0.9f - x * 0.02f;
        for (int c = 0; c < cn; ++c)
        {
            src1.ptr<float>()[x * cn + c] = static_cast<float>(x * 13 + c * 7) / 10.0f;
            src2.ptr<float>()[x * cn + c] = static_cast<float>(220 - x * 9 - c * 5) / 10.0f;
        }
    }

    std::vector<std::pair<int, int> > chunks;
    cv::blend_linear_impl::BlendLinearInvoker<float, BlendLinearChunkRecorder> invoker(
        src1, src2, weights1, weights2, dst, chunkPixels, BlendLinearChunkRecorder(chunks));
    invoker(Range(0, 1));

    ASSERT_EQ(3u, chunks.size());
    EXPECT_EQ(0, chunks[0].first);
    EXPECT_EQ(5, chunks[0].second);
    EXPECT_EQ(5, chunks[1].first);
    EXPECT_EQ(5, chunks[1].second);
    EXPECT_EQ(10, chunks[2].first);
    EXPECT_EQ(3, chunks[2].second);

    for (int x = 0; x < cols; ++x)
    {
        const float w1 = weights1.at<float>(0, x), w2 = weights2.at<float>(0, x);
        for (int c = 0; c < cn; ++c)
        {
            const int offset = x * cn + c;
            const float expected = (src1.ptr<float>()[offset] * w1 + src2.ptr<float>()[offset] * w2) / (w1 + w2 + 1e-5f);
            EXPECT_NEAR(expected, dst.ptr<float>()[offset], 1e-6f) << "x=" << x << ", c=" << c;
        }
    }
}

}} // namespace opencv_test
