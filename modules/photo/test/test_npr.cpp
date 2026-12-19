/*M///////////////////////////////////////////////////////////////////////////////////////
//
//  IMPORTANT: READ BEFORE DOWNLOADING, COPYING, INSTALLING OR USING.
//
//  By downloading, copying, installing or using the software you agree to this license.
//  If you do not agree to this license, do not download, install,
//  copy or use the software.
//
//
//                           License Agreement
//                For Open Source Computer Vision Library
//
// Copyright (C) 2013, OpenCV Foundation, all rights reserved.
// Third party copyrights are property of their respective owners.
//
// Redistribution and use in source and binary forms, with or without modification,
// are permitted provided that the following conditions are met:
//
//   * Redistribution's of source code must retain the above copyright notice,
//     this list of conditions and the following disclaimer.
//
//   * Redistribution's in binary form must reproduce the above copyright notice,
//     this list of conditions and the following disclaimer in the documentation
//     and/or other materials provided with the distribution.
//
//   * The name of the copyright holders may not be used to endorse or promote products
//     derived from this software without specific prior written permission.
//
// This software is provided by the copyright holders and contributors "as is" and
// any express or implied warranties, including, but not limited to, the implied
// warranties of merchantability and fitness for a particular purpose are disclaimed.
// In no event shall the Intel Corporation or contributors be liable for any direct,
// indirect, incidental, special, exemplary, or consequential damages
// (including, but not limited to, procurement of substitute goods or services;
// loss of use, data, or profits; or business interruption) however caused
// and on any theory of liability, whether in contract, strict liability,
// or tort (including negligence or otherwise) arising in any way out of
// the use of this software, even if advised of the possibility of such damage.
//
//M*/

#include "test_precomp.hpp"

namespace opencv_test { namespace {

static const double numerical_precision = 100.;

TEST(Photo_NPR_EdgePreserveSmoothing_RecursiveFilter, regression)
{
    string folder = string(cvtest::TS::ptr()->get_data_path()) + "npr/";
    string original_path = folder + "test1.png";

    Mat source = imread(original_path, IMREAD_COLOR);

    ASSERT_FALSE(source.empty()) << "Could not load input image " << original_path;

    Mat result;
    edgePreservingFilter(source,result,1);

    Mat reference = imread(folder + "smoothened_RF_reference.png");

    double psnr = cvtest::PSNR(reference, result);
    EXPECT_GT(psnr, 60.0);
}

TEST(Photo_NPR_EdgePreserveSmoothing_NormConvFilter, regression)
{
    string folder = string(cvtest::TS::ptr()->get_data_path()) + "npr/";
    string original_path = folder + "test1.png";

    Mat source = imread(original_path, IMREAD_COLOR);

    ASSERT_FALSE(source.empty()) << "Could not load input image " << original_path;

    Mat result;
    edgePreservingFilter(source,result,2);

    Mat reference = imread(folder + "smoothened_NCF_reference.png");

    double psnr = cvtest::PSNR(reference, result);
    EXPECT_GT(psnr, 60.0);
}

TEST(Photo_NPR_DetailEnhance, regression)
{
    string folder = string(cvtest::TS::ptr()->get_data_path()) + "npr/";
    string original_path = folder + "test1.png";

    Mat source = imread(original_path, IMREAD_COLOR);

    ASSERT_FALSE(source.empty()) << "Could not load input image " << original_path;

    Mat result;
    detailEnhance(source,result);

    Mat reference = imread(folder + "detail_enhanced_reference.png");
    double psnr = cvtest::PSNR(reference, result);
    EXPECT_GT(psnr, 60.0);
}

TEST(Photo_NPR_PencilSketch, regression)
{
    string folder = string(cvtest::TS::ptr()->get_data_path()) + "npr/";
    string original_path = folder + "test1.png";

    Mat source = imread(original_path, IMREAD_COLOR);

    ASSERT_FALSE(source.empty()) << "Could not load input image " << original_path;

    Mat pencil_result, color_pencil_result;
    pencilSketch(source,pencil_result, color_pencil_result, 10, 0.1f, 0.03f);

    Mat pencil_reference = imread(folder + "pencil_sketch_reference.png", 0 /* == grayscale*/);
    double pencil_error = cvtest::norm(pencil_reference, pencil_result, NORM_L1);
    EXPECT_LE(pencil_error, numerical_precision);

    Mat color_pencil_reference = imread(folder + "color_pencil_sketch_reference.png");
    double color_pencil_error = cvtest::norm(color_pencil_reference, color_pencil_result, NORM_L1);
    EXPECT_LE(color_pencil_error, numerical_precision);
}

typedef testing::TestWithParam<Size> Photo_NPR_SmallFlatImage;

TEST_P(Photo_NPR_SmallFlatImage, regression)
{
    const Size sz = GetParam();
    RNG& rng = theRNG();
    Scalar color(rng.uniform(16, 240), rng.uniform(16, 240), rng.uniform(16, 240));
    Mat src(sz, CV_8UC3, color), result;

    edgePreservingFilter(src, result, NORMCONV_FILTER);
    ASSERT_EQ(result.size(), src.size());
    ASSERT_EQ(result.type(), src.type());
    EXPECT_LE(cvtest::norm(result, src, NORM_INF), 1) << "edgePreservingFilter";

    stylization(src, result);
    ASSERT_EQ(result.size(), src.size());
    ASSERT_EQ(result.type(), src.type());
    EXPECT_LE(cvtest::norm(result, src, NORM_INF), 1) << "stylization";

    if (sz.width <= 91 && sz.height <= 91)
    {
        Mat sketch, colorSketch;
        pencilSketch(src, sketch, colorSketch);
        ASSERT_EQ(sketch.size(), src.size());
        ASSERT_EQ(colorSketch.size(), src.size());
        const int expectedShade = saturate_cast<uchar>((sz.width + sz.height) * 0.02f * 255.0f);
        EXPECT_LE(cvtest::norm(sketch, Mat(sz, CV_8UC1, Scalar(expectedShade)), NORM_INF), 1) << "pencilSketch";
    }
}

INSTANTIATE_TEST_CASE_P(/*nothing*/, Photo_NPR_SmallFlatImage, Values(
    Size(1, 1), Size(1, 5), Size(5, 1), Size(3, 3),
    Size(64, 64), Size(40, 200), Size(200, 40), Size(91, 91)));

TEST(Photo_NPR_EdgePreserveSmoothing_NormConvFilter, single_row_and_column)
{
    RNG& rng = theRNG();
    Mat colSrc(16, 1, CV_8UC3), colRes, wideRes;
    rng.fill(colSrc, RNG::UNIFORM, 32, 224);
    edgePreservingFilter(colSrc, colRes, NORMCONV_FILTER);
    edgePreservingFilter(repeat(colSrc, 1, 96), wideRes, NORMCONV_FILTER);
    ASSERT_EQ(colRes.size(), colSrc.size());
    EXPECT_LE(cvtest::norm(colRes, wideRes.col(0), NORM_INF), 1);

    Mat rowSrc = colSrc.t(), rowRes, tallRes;
    edgePreservingFilter(rowSrc, rowRes, NORMCONV_FILTER);
    edgePreservingFilter(repeat(rowSrc, 96, 1), tallRes, NORMCONV_FILTER);
    ASSERT_EQ(rowRes.size(), rowSrc.size());
    EXPECT_LE(cvtest::norm(rowRes, tallRes.row(0), NORM_INF), 1);
}

TEST(Photo_NPR_Stylization, regression)
{
    string folder = string(cvtest::TS::ptr()->get_data_path()) + "npr/";
    string original_path = folder + "test1.png";

    Mat source = imread(original_path, IMREAD_COLOR);

    ASSERT_FALSE(source.empty()) << "Could not load input image " << original_path;

    Mat result;
    stylization(source,result);

    Mat stylized_reference = imread(folder + "stylized_reference.png");
    double stylized_error = cvtest::norm(stylized_reference, result, NORM_L1);
    EXPECT_LE(stylized_error, numerical_precision);

}

// See https://github.com/opencv/opencv/issues/29614
TEST(Photo_NPR_Stylization, degenerate_dimension_29614)
{
    Mat colSrc(5, 1, CV_8UC3, Scalar(100, 150, 200));
    Mat rowSrc(1, 5, CV_8UC3, Scalar(100, 150, 200));

    Mat colResult, rowResult;
    ASSERT_NO_THROW(stylization(colSrc, colResult, 100.0f, 0.5f));
    ASSERT_NO_THROW(stylization(rowSrc, rowResult, 100.0f, 0.5f));
    EXPECT_EQ(colResult.size(), colSrc.size());
    EXPECT_EQ(rowResult.size(), rowSrc.size());
}

TEST(Photo_NPR_EdgePreserveSmoothing_NormConvFilter, degenerate_dimension_29614)
{
    Mat colSrc(5, 1, CV_8UC3, Scalar(100, 150, 200));
    Mat rowSrc(1, 5, CV_8UC3, Scalar(100, 150, 200));

    Mat colResult, rowResult;
    ASSERT_NO_THROW(edgePreservingFilter(colSrc, colResult, 2 /* NORMCONV_FILTER */));
    ASSERT_NO_THROW(edgePreservingFilter(rowSrc, rowResult, 2 /* NORMCONV_FILTER */));
    EXPECT_EQ(colResult.size(), colSrc.size());
    EXPECT_EQ(rowResult.size(), rowSrc.size());
}

// The filters work on 3-channel images. More channels used to overflow a heap buffer.
typedef testing::TestWithParam<int> Photo_NPR_MoreThanThreeChannels;

TEST_P(Photo_NPR_MoreThanThreeChannels, throws)
{
    Mat src = Mat::zeros(24, 24, CV_8UC(GetParam())), dst1, dst2;
    EXPECT_THROW(edgePreservingFilter(src, dst1, RECURS_FILTER), cv::Exception);
    EXPECT_THROW(edgePreservingFilter(src, dst1, NORMCONV_FILTER), cv::Exception);
    EXPECT_THROW(pencilSketch(src, dst1, dst2), cv::Exception);
    EXPECT_THROW(stylization(src, dst1), cv::Exception);
}

INSTANTIATE_TEST_CASE_P(/**/, Photo_NPR_MoreThanThreeChannels, testing::Values(4, 6, 8));

// An image with a zero width or height crashed.
typedef testing::TestWithParam<Size> Photo_NPR_EmptyInput;

TEST_P(Photo_NPR_EmptyInput, throws)
{
    Mat src(GetParam(), CV_8UC3), dst1, dst2;
    EXPECT_THROW(edgePreservingFilter(src, dst1), cv::Exception);
    EXPECT_THROW(pencilSketch(src, dst1, dst2), cv::Exception);
    EXPECT_THROW(stylization(src, dst1), cv::Exception);
}

INSTANTIATE_TEST_CASE_P(/**/, Photo_NPR_EmptyInput, testing::Values(Size(0, 0), Size(0, 5), Size(5, 0)));

TEST(Photo_NPR, three_channel_input_still_works)
{
    Mat src(24, 24, CV_8UC3), dst1, dst2;
    theRNG().fill(src, RNG::UNIFORM, 0, 256);

    EXPECT_NO_THROW(edgePreservingFilter(src, dst1));
    EXPECT_EQ(src.size(), dst1.size());
    EXPECT_NO_THROW(pencilSketch(src, dst1, dst2));
    EXPECT_EQ(src.size(), dst1.size());
    EXPECT_EQ(src.size(), dst2.size());
    EXPECT_NO_THROW(stylization(src, dst1));
    EXPECT_EQ(src.size(), dst1.size());
    EXPECT_EQ(CV_8UC3, dst1.type());
}

TEST(Photo_NPR, edge_preserving_filter_gray_input_still_works)
{
    Mat src(24, 24, CV_8UC1), dst;
    theRNG().fill(src, RNG::UNIFORM, 0, 256);
    EXPECT_NO_THROW(edgePreservingFilter(src, dst));
    EXPECT_EQ(src.size(), dst.size());
}

// The normalized convolution filter is written for exactly 3 channels and reads past the end of
// a row for narrow 1 and 2 channel images, so it needs 3 channels. The recursive filter does not.
typedef testing::TestWithParam<tuple<int, Size> > Photo_NPR_NormConvChannels;

TEST_P(Photo_NPR_NormConvChannels, requires_three_channels)
{
    Mat src = Mat::zeros(get<1>(GetParam()), CV_8UC(get<0>(GetParam()))), dst;
    EXPECT_THROW(edgePreservingFilter(src, dst, NORMCONV_FILTER), cv::Exception);
    EXPECT_NO_THROW(edgePreservingFilter(src, dst, RECURS_FILTER));
}

INSTANTIATE_TEST_CASE_P(/**/, Photo_NPR_NormConvChannels,
    testing::Combine(testing::Values(1, 2), testing::Values(Size(24, 24), Size(1, 24), Size(2, 24), Size(24, 1))));

}} // namespace
