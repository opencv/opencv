// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, Intel Corporation, all rights reserved.
#include "perf_precomp.hpp"

namespace opencv_test {

#define TYPICAL_MAT_TYPES_MORPH  CV_8UC1, CV_8UC3, CV_8UC4, CV_16UC1, CV_16SC1, CV_32FC1, CV_32FC3, CV_32FC4
#define TYPICAL_MATS_MORPH       testing::Combine(SZ_ALL_GA, testing::Values(TYPICAL_MAT_TYPES_MORPH))
// The kernel/iteration morphology tests below are heavy (types × kernel ×
// iterations). Keep a small 2-size sweep (small + large) for size-scaling
// insight without the full SZ_ALL_GA cost.
#define MORPH_KERNEL_SIZES       testing::Values(::perf::szVGA, ::perf::szXGA)

PERF_TEST_P(Size_MatType, erode, TYPICAL_MATS_MORPH)
{
    Size sz = get<0>(GetParam());
    int type = get<1>(GetParam());

    Mat src(sz, type);
    Mat dst(sz, type);

    declare.in(src, WARMUP_RNG).out(dst);

    int runs = (sz.width <= 320) ? 15 : 1;
    TEST_CYCLE_MULTIRUN(runs) erode(src, dst, noArray());

    SANITY_CHECK(dst);
}

PERF_TEST_P(Size_MatType, dilate, TYPICAL_MATS_MORPH)
{
    Size sz = get<0>(GetParam());
    int type = get<1>(GetParam());

    Mat src(sz, type);
    Mat dst(sz, type);

    declare.in(src, WARMUP_RNG).out(dst);

    TEST_CYCLE() dilate(src, dst, noArray());

    SANITY_CHECK(dst);
}

typedef tuple<Size, MatType, int, int> Size_MatType_kSize_iter_t;
typedef perf::TestBaseWithParam<Size_MatType_kSize_iter_t> Size_MatType_kSize_iter;

PERF_TEST_P(Size_MatType_kSize_iter, erode_kernel,
            testing::Combine(
                MORPH_KERNEL_SIZES,
                testing::Values(TYPICAL_MAT_TYPES_MORPH),
                testing::Values(3, 5, 7),
                testing::Values(1, 3)
                ))
{
    Size sz    = get<0>(GetParam());
    int  type  = get<1>(GetParam());
    int  ksize = get<2>(GetParam());
    int  iters = get<3>(GetParam());

    Mat src(sz, type);
    Mat dst(sz, type);
    Mat kernel = getStructuringElement(MORPH_RECT, Size(ksize, ksize));

    declare.in(src, WARMUP_RNG).out(dst);

    TEST_CYCLE() cv::erode(src, dst, kernel, Point(-1, -1), iters);

    SANITY_CHECK_NOTHING();
}

PERF_TEST_P(Size_MatType_kSize_iter, dilate_kernel,
            testing::Combine(
                MORPH_KERNEL_SIZES,
                testing::Values(TYPICAL_MAT_TYPES_MORPH),
                testing::Values(3, 5, 7),
                testing::Values(1, 3)
                ))
{
    Size sz    = get<0>(GetParam());
    int  type  = get<1>(GetParam());
    int  ksize = get<2>(GetParam());
    int  iters = get<3>(GetParam());

    Mat src(sz, type);
    Mat dst(sz, type);
    Mat kernel = getStructuringElement(MORPH_RECT, Size(ksize, ksize));

    declare.in(src, WARMUP_RNG).out(dst);

    TEST_CYCLE() cv::dilate(src, dst, kernel, Point(-1, -1), iters);

    SANITY_CHECK_NOTHING();
}

// Rectangular or fixed pseudo-random kernels (the first ksize*ksize values of the pattern below).
// erode/dilate fold iterations of a full rectangle into one bigger rectangle; a non-rectangular
// kernel really iterates.
enum { MASK_RECT, MASK_RAND };
CV_ENUM(MorphMask, MASK_RECT, MASK_RAND)

static const uchar morphMask_7x7[] = {
    0, 1, 1, 0, 1, 0, 0,
    1, 0, 1, 0, 1, 1, 0,
    0, 1, 0, 1, 0, 1, 0,
    1, 1, 0, 0, 1, 0, 1,
    0, 1, 0, 1, 1, 0, 1,
    1, 0, 1, 1, 0, 1, 0,
    0, 1, 1, 0, 1, 0, 1
};

static Mat getMorphKernel(int ksize, int maskType)
{
    if (maskType == MASK_RECT)
        return getStructuringElement(MORPH_RECT, Size(ksize, ksize));
    CV_Assert(ksize <= 7);
    return Mat(Size(ksize, ksize), CV_8U, const_cast<uchar*>(morphMask_7x7), ksize).clone();
}

typedef tuple<Size, MatType, int, MorphMask, int> Size_MatType_kSize_Mask_iter_t;
typedef perf::TestBaseWithParam<Size_MatType_kSize_Mask_iter_t> Size_MatType_kSize_Mask_iter;

PERF_TEST_P(Size_MatType_kSize_Mask_iter, erode_mask,
            testing::Combine(
                testing::Values(sz1080p),
                testing::Values(TYPICAL_MAT_TYPES_MORPH),
                testing::Values(3, 5, 7),
                MorphMask::all(),
                testing::Values(1, 3)
                ))
{
    Size sz    = get<0>(GetParam());
    int  type  = get<1>(GetParam());
    int  ksize = get<2>(GetParam());
    int  mask  = get<3>(GetParam());
    int  iters = get<4>(GetParam());

    Mat src(sz, type);
    Mat dst(sz, type);
    Mat kernel = getMorphKernel(ksize, mask);

    declare.in(src, WARMUP_RNG).out(dst);

    TEST_CYCLE() cv::erode(src, dst, kernel, Point(-1, -1), iters);

    SANITY_CHECK_NOTHING();
}

PERF_TEST_P(Size_MatType_kSize_Mask_iter, dilate_mask,
            testing::Combine(
                testing::Values(sz1080p),
                testing::Values(TYPICAL_MAT_TYPES_MORPH),
                testing::Values(3, 5, 7),
                MorphMask::all(),
                testing::Values(1, 3)
                ))
{
    Size sz    = get<0>(GetParam());
    int  type  = get<1>(GetParam());
    int  ksize = get<2>(GetParam());
    int  mask  = get<3>(GetParam());
    int  iters = get<4>(GetParam());

    Mat src(sz, type);
    Mat dst(sz, type);
    Mat kernel = getMorphKernel(ksize, mask);

    declare.in(src, WARMUP_RNG).out(dst);

    TEST_CYCLE() cv::dilate(src, dst, kernel, Point(-1, -1), iters);

    SANITY_CHECK_NOTHING();
}

CV_ENUM(MorphExOp, MORPH_OPEN, MORPH_CLOSE, MORPH_GRADIENT, MORPH_TOPHAT, MORPH_BLACKHAT)
typedef tuple<Size, MatType, MorphExOp, int, MorphMask, int> Size_MatType_MorphExOp_kSize_Mask_iter_t;
typedef perf::TestBaseWithParam<Size_MatType_MorphExOp_kSize_Mask_iter_t> Size_MatType_MorphExOp_kSize_Mask_iter;

PERF_TEST_P(Size_MatType_MorphExOp_kSize_Mask_iter, morphologyEx_mask,
            testing::Combine(
                testing::Values(sz1080p),
                testing::Values(TYPICAL_MAT_TYPES_MORPH),
                MorphExOp::all(),
                testing::Values(3, 5, 7),
                MorphMask::all(),
                testing::Values(1, 3)
                ))
{
    Size sz    = get<0>(GetParam());
    int  type  = get<1>(GetParam());
    int  op    = get<2>(GetParam());
    int  ksize = get<3>(GetParam());
    int  mask  = get<4>(GetParam());
    int  iters = get<5>(GetParam());

    Mat src(sz, type);
    Mat dst(sz, type);
    Mat kernel = getMorphKernel(ksize, mask);

    declare.in(src, WARMUP_RNG).out(dst);
    // Multi-threaded runs of the ops with a full-image subtraction (gradient, top-hat, black-hat) are noisy
    // and would otherwise run up to the default sample limit.
    declare.iterations(20);

    TEST_CYCLE() cv::morphologyEx(src, dst, op, kernel, Point(-1, -1), iters);

    SANITY_CHECK_NOTHING();
}

} // namespace
