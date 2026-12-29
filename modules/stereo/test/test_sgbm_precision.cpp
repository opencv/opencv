// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution.

#include "test_precomp.hpp"

namespace opencv_test {
namespace {

TEST(StereoSGBM, wideColorMatchingCosts)
{
    constexpr int shift = 7;
    const int scale = cv::StereoMatcher::DISP_SCALE;
    cv::Mat left(37, 133, CV_8UC3), right(left.size(), left.type());
    cv::RNG rng(0x9c217fa5);
    rng.fill(left, cv::RNG::UNIFORM, 0, 116);
    rng.fill(right, cv::RNG::UNIFORM, 0, 256);
    // The brightness offset makes even correct matching costs nonzero.
    left.colRange(shift, left.cols).convertTo(right.colRange(0, left.cols - shift),
                                             CV_8UC3, 1, 132);
    const cv::Rect roi(48, 13, 64, 11);
    // At cap 63 the RGB cost bound is 567 per pixel. Windows 115 and 117
    // select ushort and int horizontal sums, respectively.
    const struct { int blockSize, p2; } cases[] = {
        {25, 32767}, {25, 32768}, {25, 60000}, {115, 60000}, {117, 60000}
    };
    for (const auto& c : cases)
    {
        SCOPED_TRACE(cv::format("blockSize=%d P2=%d", c.blockSize, c.p2));
        cv::Mat disparity;
        cv::StereoSGBM::create(0, 32, c.blockSize, 15000, c.p2, 1, 63, 10)->compute(left, right, disparity);
        ASSERT_EQ(CV_16SC1, disparity.type());
        ASSERT_EQ(left.size(), disparity.size());
        cv::Mat expected(roi.size(), CV_16SC1, cv::Scalar(shift * scale));
        EXPECT_LE(cv::norm(disparity(roi), expected, cv::NORM_INF), 1);
    }
}

TEST(StereoSGBM, saturatedDirectionalTotals)
{
    cv::Mat left(21, 128, CV_8UC1, cv::Scalar(5)), right(left.size(), left.type(), cv::Scalar(251));
    right.colRange(38, 54).setTo(225);
    // One path fits signed 16 bits, while five paths can saturate even at the winner.
    cv::Mat disparity;
    auto matcher = cv::StereoSGBM::create(0, 16, 11, 8, 300, 1, 63, 10);
    matcher->compute(left, right, disparity);
    EXPECT_EQ(-16, disparity.at<short>(10, 64));
    EXPECT_EQ(-16, disparity.at<short>(10, 88));
    matcher->setUniquenessRatio(0);
    matcher->compute(left, right, disparity);
    EXPECT_EQ(240, disparity.at<short>(10, 32));
    EXPECT_EQ(240, disparity.at<short>(10, 64));
    EXPECT_EQ(0, disparity.at<short>(10, 88));
}

} // namespace
} // namespace opencv_test
