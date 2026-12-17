// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, Intel Corporation, all rights reserved.
#include "perf_precomp.hpp"

namespace opencv_test {

#define FILTER_SRC_SIZES szODD, szQVGA, szVGA

CV_ENUM(BorderType3x3, BORDER_REPLICATE, BORDER_CONSTANT)
CV_ENUM(BorderType3x3ROI, BORDER_DEFAULT, BORDER_REPLICATE|BORDER_ISOLATED, BORDER_CONSTANT|BORDER_ISOLATED)

CV_ENUM(BorderType, BORDER_REPLICATE, BORDER_CONSTANT, BORDER_REFLECT, BORDER_REFLECT101)
CV_ENUM(BorderTypeROI, BORDER_DEFAULT, BORDER_REPLICATE|BORDER_ISOLATED, BORDER_CONSTANT|BORDER_ISOLATED, BORDER_REFLECT|BORDER_ISOLATED, BORDER_REFLECT101|BORDER_ISOLATED)

typedef tuple<Size, MatType, tuple<int, int>, BorderType3x3> Size_MatType_dx_dy_Border3x3_t;
typedef perf::TestBaseWithParam<Size_MatType_dx_dy_Border3x3_t> Size_MatType_dx_dy_Border3x3;

typedef tuple<Size, MatType, tuple<int, int>, BorderType3x3ROI> Size_MatType_dx_dy_Border3x3ROI_t;
typedef perf::TestBaseWithParam<Size_MatType_dx_dy_Border3x3ROI_t> Size_MatType_dx_dy_Border3x3ROI;

typedef tuple<Size, MatType, tuple<int, int>, BorderType> Size_MatType_dx_dy_Border5x5_t;
typedef perf::TestBaseWithParam<Size_MatType_dx_dy_Border5x5_t> Size_MatType_dx_dy_Border5x5;

typedef tuple<Size, MatType, tuple<int, int>, BorderTypeROI> Size_MatType_dx_dy_Border5x5ROI_t;
typedef perf::TestBaseWithParam<Size_MatType_dx_dy_Border5x5ROI_t> Size_MatType_dx_dy_Border5x5ROI;


/**************** Sobel ********************/

PERF_TEST_P(Size_MatType_dx_dy_Border3x3, sobelFilter,
            testing::Combine(
                testing::Values(FILTER_SRC_SIZES),
                testing::Values(CV_16S, CV_32F),
                testing::Values(make_tuple(0, 1), make_tuple(1, 0), make_tuple(1, 1), make_tuple(0, 2), make_tuple(2, 0), make_tuple(2, 2)),
                BorderType3x3::all()
            )
          )
{
    Size size = get<0>(GetParam());
    int ddepth = get<1>(GetParam());
    int dx = get<0>(get<2>(GetParam()));
    int dy = get<1>(get<2>(GetParam()));
    BorderType3x3 border = get<3>(GetParam());

    Mat src(size, CV_8U);
    Mat dst(size, ddepth);

    declare.in(src, WARMUP_RNG).out(dst);

    TEST_CYCLE() Sobel(src, dst, ddepth, dx, dy, 3, 1, 0, border);

    SANITY_CHECK(dst);
}

PERF_TEST_P(Size_MatType_dx_dy_Border3x3ROI, sobelFilter,
            testing::Combine(
                testing::Values(FILTER_SRC_SIZES),
                testing::Values(CV_16S, CV_32F),
                testing::Values(make_tuple(0, 1), make_tuple(1, 0), make_tuple(1, 1), make_tuple(0, 2), make_tuple(2, 0), make_tuple(2, 2)),
                BorderType3x3ROI::all()
            )
          )
{
    Size size = get<0>(GetParam());
    int ddepth = get<1>(GetParam());
    int dx = get<0>(get<2>(GetParam()));
    int dy = get<1>(get<2>(GetParam()));
    BorderType3x3ROI border = get<3>(GetParam());

    Mat src(size.height + 10, size.width + 10, CV_8U);
    Mat dst(size, ddepth);

    warmup(src, WARMUP_RNG);
    src = src(Range(5, 5 + size.height), Range(5, 5 + size.width));

    declare.in(src).out(dst);

    TEST_CYCLE() Sobel(src, dst, ddepth, dx, dy, 3, 1, 0, border);

    SANITY_CHECK(dst);
}

PERF_TEST_P(Size_MatType_dx_dy_Border5x5, sobelFilter,
            testing::Combine(
                testing::Values(FILTER_SRC_SIZES),
                testing::Values(CV_16S, CV_32F),
                testing::Values(make_tuple(0, 1), make_tuple(1, 0), make_tuple(1, 1), make_tuple(0, 2), make_tuple(2, 0)),
                BorderType::all()
            )
          )
{
    Size size = get<0>(GetParam());
    int ddepth = get<1>(GetParam());
    int dx = get<0>(get<2>(GetParam()));
    int dy = get<1>(get<2>(GetParam()));
    BorderType border = get<3>(GetParam());

    Mat src(size, CV_8U);
    Mat dst(size, ddepth);

    declare.in(src, WARMUP_RNG).out(dst);

    TEST_CYCLE() Sobel(src, dst, ddepth, dx, dy, 5, 1, 0, border);

    SANITY_CHECK(dst);
}

PERF_TEST_P(Size_MatType_dx_dy_Border5x5ROI, sobelFilter,
            testing::Combine(
                testing::Values(FILTER_SRC_SIZES),
                testing::Values(CV_16S, CV_32F),
                testing::Values(make_tuple(0, 1), make_tuple(1, 0), make_tuple(1, 1), make_tuple(0, 2), make_tuple(2, 0)),
                BorderTypeROI::all()
            )
          )
{
    Size size = get<0>(GetParam());
    int ddepth = get<1>(GetParam());
    int dx = get<0>(get<2>(GetParam()));
    int dy = get<1>(get<2>(GetParam()));
    BorderTypeROI border = get<3>(GetParam());

    Mat src(size.height + 10, size.width + 10, CV_8U);
    Mat dst(size, ddepth);

    warmup(src, WARMUP_RNG);
    src = src(Range(5, 5 + size.height), Range(5, 5 + size.width));

    declare.in(src).out(dst);

    TEST_CYCLE() Sobel(src, dst, ddepth, dx, dy, 5, 1, 0, border);

    SANITY_CHECK(dst);
}

/**************** Scharr ********************/

PERF_TEST_P(Size_MatType_dx_dy_Border3x3, scharrFilter,
            testing::Combine(
                testing::Values(FILTER_SRC_SIZES),
                testing::Values(CV_16S, CV_32F),
                testing::Values(make_tuple(0, 1), make_tuple(1, 0)),
                BorderType3x3::all()
            )
          )
{
    Size size = get<0>(GetParam());
    int ddepth = get<1>(GetParam());
    int dx = get<0>(get<2>(GetParam()));
    int dy = get<1>(get<2>(GetParam()));
    BorderType3x3 border = get<3>(GetParam());

    Mat src(size, CV_8U);
    Mat dst(size, ddepth);

    declare.in(src, WARMUP_RNG).out(dst);

    TEST_CYCLE() Scharr(src, dst, ddepth, dx, dy, 1, 0, border);

    SANITY_CHECK(dst);
}

PERF_TEST_P(Size_MatType_dx_dy_Border3x3ROI, scharrFilter,
            testing::Combine(
                testing::Values(FILTER_SRC_SIZES),
                testing::Values(CV_16S, CV_32F),
                testing::Values(make_tuple(0, 1), make_tuple(1, 0)),
                BorderType3x3ROI::all()
            )
          )
{
    Size size = get<0>(GetParam());
    int ddepth = get<1>(GetParam());
    int dx = get<0>(get<2>(GetParam()));
    int dy = get<1>(get<2>(GetParam()));
    BorderType3x3ROI border = get<3>(GetParam());

    Mat src(size.height + 10, size.width + 10, CV_8U);
    Mat dst(size, ddepth);

    warmup(src, WARMUP_RNG);
    src = src(Range(5, 5 + size.height), Range(5, 5 + size.width));

    declare.in(src).out(dst);

    TEST_CYCLE() Scharr(src, dst, ddepth, dx, dy, 1, 0, border);

    SANITY_CHECK(dst);
}

PERF_TEST_P(Size_MatType_dx_dy_Border3x3, scharrViaSobelFilter,
            testing::Combine(
                testing::Values(FILTER_SRC_SIZES),
                testing::Values(CV_16S, CV_32F),
                testing::Values(make_tuple(0, 1), make_tuple(1, 0)),
                BorderType3x3::all()
            )
          )
{
    Size size = get<0>(GetParam());
    int ddepth = get<1>(GetParam());
    int dx = get<0>(get<2>(GetParam()));
    int dy = get<1>(get<2>(GetParam()));
    BorderType3x3 border = get<3>(GetParam());

    Mat src(size, CV_8U);
    Mat dst(size, ddepth);

    declare.in(src, WARMUP_RNG).out(dst);

    TEST_CYCLE() Sobel(src, dst, ddepth, dx, dy, -1, 1, 0, border);

    SANITY_CHECK(dst);
}

PERF_TEST_P(Size_MatType_dx_dy_Border3x3ROI, scharrViaSobelFilter,
            testing::Combine(
                testing::Values(FILTER_SRC_SIZES),
                testing::Values(CV_16S, CV_32F),
                testing::Values(make_tuple(0, 1), make_tuple(1, 0)),
                BorderType3x3ROI::all()
            )
          )
{
    Size size = get<0>(GetParam());
    int ddepth = get<1>(GetParam());
    int dx = get<0>(get<2>(GetParam()));
    int dy = get<1>(get<2>(GetParam()));
    BorderType3x3ROI border = get<3>(GetParam());

    Mat src(size.height + 10, size.width + 10, CV_8U);
    Mat dst(size, ddepth);

    warmup(src, WARMUP_RNG);
    src = src(Range(5, 5 + size.height), Range(5, 5 + size.width));

    declare.in(src).out(dst);

    TEST_CYCLE() Sobel(src, dst, ddepth, dx, dy, -1, 1, 0, border);

    SANITY_CHECK(dst);
}

/**************** Sobel / Scharr: source/destination depth pairs and scale ********************/

// BORDER_DEFAULT (== BORDER_REFLECT_101) is the border used by opencv-src ippSobel/ippScharr.
CV_ENUM(BorderTypeDeriv, BORDER_REPLICATE, BORDER_CONSTANT, BORDER_DEFAULT)

typedef tuple<MatType, MatType> SrcDstDepth;   // source depth, destination depth

// All source -> destination pairs of opencv-src ippSobel/ippScharr (destination depth >= source depth).
#define DERIV_IPP_SRC_DST_DEPTHS SrcDstDepth(CV_8U, CV_8U),  SrcDstDepth(CV_8U, CV_16S),  SrcDstDepth(CV_8U, CV_32F), \
                                 SrcDstDepth(CV_16S, CV_16S), SrcDstDepth(CV_16S, CV_32F), SrcDstDepth(CV_32F, CV_32F)

typedef tuple<Size, SrcDstDepth, tuple<int, int>, BorderTypeDeriv, bool, int> Size_SrcDst_dx_dy_Border_scale_ksize_t;
typedef perf::TestBaseWithParam<Size_SrcDst_dx_dy_Border_scale_ksize_t> Size_SrcDst_dx_dy_Border_scale_ksize;

// Scharr's kernel is fixed 3x3, so it has no ksize slot.
typedef tuple<Size, SrcDstDepth, tuple<int, int>, BorderTypeDeriv, bool> Size_SrcDst_dx_dy_Border_scale_t;
typedef perf::TestBaseWithParam<Size_SrcDst_dx_dy_Border_scale_t> Size_SrcDst_dx_dy_Border_scale;

PERF_TEST_P_(Size_SrcDst_dx_dy_Border_scale_ksize, sobelFilter_srcType)
{
    Size size = get<0>(GetParam());
    int sdepth = get<0>(get<1>(GetParam()));
    int ddepth = get<1>(get<1>(GetParam()));
    int dx = get<0>(get<2>(GetParam()));
    int dy = get<1>(get<2>(GetParam()));
    int border = get<3>(GetParam());
    bool scaled = get<4>(GetParam());   // false: scale 1, delta 0; true: scale 1.333, delta 2
    int ksize = get<5>(GetParam());
    double scale = scaled ? 1.333 : 1.0;
    double delta = scaled ? 2.0 : 0.0;

    Mat src(size, sdepth);
    Mat dst(size, ddepth);

    declare.in(src, WARMUP_RNG).out(dst);

    TEST_CYCLE() cv::Sobel(src, dst, ddepth, dx, dy, ksize, scale, delta, border);

    SANITY_CHECK_NOTHING();
}

// 16S and 32F sources (destination = source depth) at small sizes.
// (2,2) is not swept: its row/column passes are the ones of (2,0)/(0,2); IPP has no mixed derivatives.
INSTANTIATE_TEST_CASE_P(/*nothing*/, Size_SrcDst_dx_dy_Border_scale_ksize,
    testing::Combine(
        testing::Values(FILTER_SRC_SIZES),
        testing::Values(SrcDstDepth(CV_16S, CV_16S), SrcDstDepth(CV_32F, CV_32F)),
        testing::Values(make_tuple(0, 1), make_tuple(1, 0), make_tuple(1, 1), make_tuple(0, 2), make_tuple(2, 0)),
        testing::Values((int)BORDER_REPLICATE, (int)BORDER_CONSTANT),
        testing::Bool(),
        testing::Values(3, 5)
    )
);

// Cases of opencv-src ippSobel (default mode): sz1080p, BORDER_DEFAULT, all source/destination pairs.
INSTANTIATE_TEST_CASE_P(IppSuite, Size_SrcDst_dx_dy_Border_scale_ksize,
    testing::Combine(
        testing::Values(sz1080p),
        testing::Values(DERIV_IPP_SRC_DST_DEPTHS),
        testing::Values(make_tuple(1, 0), make_tuple(2, 0), make_tuple(0, 1), make_tuple(0, 2)),
        testing::Values((int)BORDER_DEFAULT),
        testing::Bool(),
        testing::Values(3, 5)
    )
);

PERF_TEST_P_(Size_SrcDst_dx_dy_Border_scale, scharrFilter_srcType)
{
    Size size = get<0>(GetParam());
    int sdepth = get<0>(get<1>(GetParam()));
    int ddepth = get<1>(get<1>(GetParam()));
    int dx = get<0>(get<2>(GetParam()));
    int dy = get<1>(get<2>(GetParam()));
    int border = get<3>(GetParam());
    bool scaled = get<4>(GetParam());   // false: scale 1, delta 0; true: scale 1.333, delta 2
    double scale = scaled ? 1.333 : 1.0;
    double delta = scaled ? 2.0 : 0.0;

    Mat src(size, sdepth);
    Mat dst(size, ddepth);

    declare.in(src, WARMUP_RNG).out(dst);

    TEST_CYCLE() cv::Scharr(src, dst, ddepth, dx, dy, scale, delta, border);

    SANITY_CHECK_NOTHING();
}

// 16S and 32F sources (destination = source depth) at small sizes.
INSTANTIATE_TEST_CASE_P(/*nothing*/, Size_SrcDst_dx_dy_Border_scale,
    testing::Combine(
        testing::Values(FILTER_SRC_SIZES),
        testing::Values(SrcDstDepth(CV_16S, CV_16S), SrcDstDepth(CV_32F, CV_32F)),
        testing::Values(make_tuple(0, 1), make_tuple(1, 0)),
        testing::Values((int)BORDER_REPLICATE, (int)BORDER_CONSTANT),
        testing::Bool()
    )
);

// Cases of opencv-src ippScharr (default mode): sz1080p, BORDER_DEFAULT, all source/destination pairs.
INSTANTIATE_TEST_CASE_P(IppSuite, Size_SrcDst_dx_dy_Border_scale,
    testing::Combine(
        testing::Values(sz1080p),
        testing::Values(DERIV_IPP_SRC_DST_DEPTHS),
        testing::Values(make_tuple(1, 0), make_tuple(0, 1)),
        testing::Values((int)BORDER_DEFAULT),
        testing::Bool()
    )
);

} // namespace
