// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "test_precomp.hpp"
#include "../src/blend.hpp"

#include <limits>

namespace opencv_test { namespace {

TEST(Imgproc_BlendLinear, Channels)
{
    const int channelCounts[] = {1, 2, 3, 4, 5, 128};
    const int rows = 2;
    const int cols = 7;

    for (size_t i = 0; i < sizeof(channelCounts) / sizeof(channelCounts[0]); ++i)
    {
        const int cn = channelCounts[i];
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
}

TEST(Imgproc_BlendLinear, FloatChannels)
{
    const int channelCounts[] = {1, 3, 5};
    const int rows = 2;
    const int cols = 7;

    for (size_t i = 0; i < sizeof(channelCounts) / sizeof(channelCounts[0]); ++i)
    {
        const int cn = channelCounts[i];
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
}

TEST(Imgproc_BlendLinear, ChunkWidthArithmetic)
{
    const int maxInt = std::numeric_limits<int>::max();

    EXPECT_EQ(maxInt, cv::detail::blendLinearGetMaxChunkPixels(1));
    EXPECT_EQ(maxInt / 4, cv::detail::blendLinearGetMaxChunkPixels(4));
    const int maxChunkPixels = cv::detail::blendLinearGetMaxChunkPixels(128);
    EXPECT_EQ(maxInt / 128, maxChunkPixels);
    EXPECT_EQ(127, maxInt - maxChunkPixels * 128);
    EXPECT_LE(maxChunkPixels * 128, maxInt);
}

TEST(Imgproc_BlendLinear, ChunkEnumeration)
{
    const int cols = 17;
    const int cn = 128;
    const int artificialChunkLimit = 7;
    int pixelOffset = 0;
    int coveredPixels = 0;
    int chunkCount = 0;
    int lastChunkPixels = 0;
    std::vector<int> pixelCoverage(cols, 0);
    cv::detail::BlendLinearChunk chunk;

    while (cv::detail::blendLinearGetNextChunk(cols, cn, artificialChunkLimit, pixelOffset, chunk))
    {
        EXPECT_EQ(coveredPixels, chunk.pixelOffset);
        EXPECT_GT(chunk.pixelCount, 0);
        EXPECT_LE(chunk.pixelCount, artificialChunkLimit);
        EXPECT_EQ(chunk.pixelCount * cn, chunk.width);
        EXPECT_LE(chunk.width, std::numeric_limits<int>::max());
        EXPECT_EQ(static_cast<size_t>(chunk.pixelOffset) * cn, chunk.elementOffset);

        for (int x = chunk.pixelOffset; x < chunk.pixelOffset + chunk.pixelCount; ++x)
            ++pixelCoverage[x];

        coveredPixels += chunk.pixelCount;
        lastChunkPixels = chunk.pixelCount;
        ++chunkCount;
    }

    EXPECT_EQ(cols, pixelOffset);
    EXPECT_EQ(cols, coveredPixels);
    EXPECT_EQ(3, chunkCount);
    EXPECT_EQ(3, lastChunkPixels);
    for (int x = 0; x < cols; ++x)
        EXPECT_EQ(1, pixelCoverage[x]) << "pixel=" << x;
}

}} // namespace opencv_test
