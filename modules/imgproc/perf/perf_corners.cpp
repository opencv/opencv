// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, Intel Corporation, all rights reserved.
#include "perf_precomp.hpp"

namespace opencv_test {

CV_ENUM(BorderType, BORDER_REPLICATE, BORDER_CONSTANT, BORDER_REFLECT, BORDER_REFLECT_101)

typedef tuple<string, int, int, double, BorderType> Img_BlockSize_ApertureSize_k_BorderType_t;
typedef perf::TestBaseWithParam<Img_BlockSize_ApertureSize_k_BorderType_t> Img_BlockSize_ApertureSize_k_BorderType;

PERF_TEST_P(Img_BlockSize_ApertureSize_k_BorderType, cornerHarris,
            testing::Combine(
                testing::Values( "stitching/a1.png", "cv/shared/pic5.png"),
                testing::Values( 3, 5 ),
                testing::Values( -1, 3, 5 ),          // -1 = Scharr aperture
                testing::Values( 0.04, 0.1 ),
                BorderType::all()
                )
          )
{
    string filename = getDataPath(get<0>(GetParam()));
    int blockSize = get<1>(GetParam());
    int apertureSize = get<2>(GetParam());
    double k = get<3>(GetParam());
    BorderType borderType = get<4>(GetParam());

    Mat src = imread(filename, IMREAD_GRAYSCALE);
    ASSERT_FALSE(src.empty()) << "Unable to load source image: " << filename;

    Mat dst;

    TEST_CYCLE() cornerHarris(src, dst, blockSize, apertureSize, k, borderType);

    SANITY_CHECK(dst, 2e-5, ERROR_RELATIVE);
}

PERF_TEST_P(Img_BlockSize_ApertureSize_k_BorderType, cornerHarris_32f,
            testing::Combine(
                testing::Values( "stitching/a1.png", "cv/shared/pic5.png"),
                testing::Values( 3, 5 ),
                testing::Values( -1, 3, 5 ),
                testing::Values( 0.04, 0.1 ),
                BorderType::all()
                )
          )
{
    string filename = getDataPath(get<0>(GetParam()));
    int blockSize = get<1>(GetParam());
    int apertureSize = get<2>(GetParam());
    double k = get<3>(GetParam());
    BorderType borderType = get<4>(GetParam());

    Mat src8u = imread(filename, IMREAD_GRAYSCALE);
    ASSERT_FALSE(src8u.empty()) << "Unable to load source image: " << filename;
    Mat src;
    src8u.convertTo(src, CV_32F, 1.0 / 255);

    Mat dst;

    TEST_CYCLE() cornerHarris(src, dst, blockSize, apertureSize, k, borderType);

    SANITY_CHECK_NOTHING();
}

// boat2 as 8UC1, or as 32FC1 scaled to [0, 1], resized to 1080p.
static Mat loadCorner1080p(const string& filename, int type)
{
    Mat img = imread(filename, IMREAD_GRAYSCALE);
    if (img.empty())
        return img;
    if (type != img.type())
        img.convertTo(img, type, 1.0 / 255);
    if (img.size() != sz1080p)
    {
        Mat resized;
        resize(img, resized, sz1080p, 0, 0, INTER_LINEAR);
        img = resized;
    }
    return img;
}

typedef tuple<string, MatType, int, int, double> Img_SrcType_BlockSize_ApertureSize_k_t;
typedef perf::TestBaseWithParam<Img_SrcType_BlockSize_ApertureSize_k_t> Img_SrcType_BlockSize_ApertureSize_k;

PERF_TEST_P(Img_SrcType_BlockSize_ApertureSize_k, cornerHarris_1080p,
            testing::Combine(
                testing::Values( "stitching/boat2.jpg" ),
                testing::Values( CV_8UC1, CV_32FC1 ),
                testing::Values( 3, 5 ),
                testing::Values( -1, 3, 5 ),
                testing::Values( 0.04, 0.1 )
                )
          )
{
    string filename = getDataPath(get<0>(GetParam()));
    int srcType = get<1>(GetParam());
    int blockSize = get<2>(GetParam());
    int apertureSize = get<3>(GetParam());
    double k = get<4>(GetParam());

    Mat src = loadCorner1080p(filename, srcType);
    ASSERT_FALSE(src.empty()) << "Unable to load source image: " << filename;

    Mat dst;

    TEST_CYCLE() cornerHarris(src, dst, blockSize, apertureSize, k, BORDER_DEFAULT);

    SANITY_CHECK_NOTHING();
}

typedef tuple<string, int, int, BorderType> Img_BlockSize_ApertureSize_BorderType_t;
typedef perf::TestBaseWithParam<Img_BlockSize_ApertureSize_BorderType_t> Img_BlockSize_ApertureSize_BorderType;

PERF_TEST_P(Img_BlockSize_ApertureSize_BorderType, cornerEigenValsAndVecs,
            testing::Combine(
                testing::Values( "stitching/a1.png", "cv/shared/pic5.png"),
                testing::Values( 3, 5 ),
                testing::Values( 3, 5 ),
                BorderType::all()
            )
          )
{
    string filename = getDataPath(get<0>(GetParam()));
    int blockSize = get<1>(GetParam());
    int apertureSize = get<2>(GetParam());
    BorderType borderType = get<3>(GetParam());

    Mat src = imread(filename, IMREAD_GRAYSCALE);
    ASSERT_FALSE(src.empty()) << "Unable to load source image: " << filename;

    Mat dst;

    TEST_CYCLE() cornerEigenValsAndVecs(src, dst, blockSize, apertureSize, borderType);

    Mat l1;
    extractChannel(dst, l1, 0);

    SANITY_CHECK(l1, 2e-5, ERROR_RELATIVE);
}

PERF_TEST_P(Img_BlockSize_ApertureSize_BorderType, cornerMinEigenVal,
            testing::Combine(
                testing::Values( "stitching/a1.png", "cv/shared/pic5.png"),
                testing::Values( 3, 5 ),
                testing::Values( -1, 3, 5 ),          // -1 = Scharr aperture
                BorderType::all()
            )
          )
{
    string filename = getDataPath(get<0>(GetParam()));
    int blockSize = get<1>(GetParam());
    int apertureSize = get<2>(GetParam());
    BorderType borderType = get<3>(GetParam());

    Mat src = imread(filename, IMREAD_GRAYSCALE);
    ASSERT_FALSE(src.empty()) << "Unable to load source image: " << filename;

    Mat dst;

    TEST_CYCLE() cornerMinEigenVal(src, dst, blockSize, apertureSize, borderType);

    SANITY_CHECK(dst, 2e-5, ERROR_RELATIVE);
}

PERF_TEST_P(Img_BlockSize_ApertureSize_BorderType, cornerMinEigenVal_32f,
            testing::Combine(
                testing::Values( "stitching/a1.png", "cv/shared/pic5.png"),
                testing::Values( 3, 5 ),
                testing::Values( -1, 3, 5 ),
                BorderType::all()
            )
          )
{
    string filename = getDataPath(get<0>(GetParam()));
    int blockSize = get<1>(GetParam());
    int apertureSize = get<2>(GetParam());
    BorderType borderType = get<3>(GetParam());

    Mat src8u = imread(filename, IMREAD_GRAYSCALE);
    ASSERT_FALSE(src8u.empty()) << "Unable to load source image: " << filename;
    Mat src;
    src8u.convertTo(src, CV_32F, 1.0 / 255);

    Mat dst;

    TEST_CYCLE() cornerMinEigenVal(src, dst, blockSize, apertureSize, borderType);

    SANITY_CHECK_NOTHING();
}

typedef tuple<string, MatType, int, int> Img_SrcType_BlockSize_ApertureSize_t;
typedef perf::TestBaseWithParam<Img_SrcType_BlockSize_ApertureSize_t> Img_SrcType_BlockSize_ApertureSize;

PERF_TEST_P(Img_SrcType_BlockSize_ApertureSize, cornerMinEigenVal_1080p,
            testing::Combine(
                testing::Values( "stitching/boat2.jpg" ),
                testing::Values( CV_8UC1, CV_32FC1 ),
                testing::Values( 3, 5 ),
                testing::Values( -1, 3, 5 )
            )
          )
{
    string filename = getDataPath(get<0>(GetParam()));
    int srcType = get<1>(GetParam());
    int blockSize = get<2>(GetParam());
    int apertureSize = get<3>(GetParam());

    Mat src = loadCorner1080p(filename, srcType);
    ASSERT_FALSE(src.empty()) << "Unable to load source image: " << filename;

    Mat dst;

    TEST_CYCLE() cornerMinEigenVal(src, dst, blockSize, apertureSize, BORDER_DEFAULT);

    SANITY_CHECK_NOTHING();
}

} // namespace
