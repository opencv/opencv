// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
#include "perf_precomp.hpp"

namespace opencv_test {

#define TYPICAL_MAT_TYPES_MORPH  CV_8UC1, CV_8UC3, CV_8UC4, CV_16UC1, CV_16SC1, CV_32FC1, CV_32FC3, CV_32FC4
#define TYPICAL_MATS_MORPH       testing::Combine(SZ_ALL_GA, testing::Values(TYPICAL_MAT_TYPES_MORPH))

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

typedef perf::TestBaseWithParam<tuple<Size, MatType, int> > Size_MatType_Op16f;

PERF_TEST_P(Size_MatType_Op16f, morphology16f,
            testing::Combine(testing::Values(szVGA, sz1080p),
                             testing::Values(CV_16FC1, CV_16FC3),
                             testing::Values((int)MORPH_ERODE, (int)MORPH_DILATE, (int)MORPH_GRADIENT)))
{
    const Size sz = get<0>(GetParam());
    const int type = get<1>(GetParam());
    const int op = get<2>(GetParam());

    Mat wide(sz, CV_MAKETYPE(CV_32F, CV_MAT_CN(type))), src, dst;
    randu(wide, -100, 100);
    wide.convertTo(src, CV_16F);
    const Mat kernel = getStructuringElement(MORPH_RECT, Size(3, 3));

    declare.in(src).out(dst);

    TEST_CYCLE() morphologyEx(src, dst, op, kernel);

    SANITY_CHECK_NOTHING();
}

} // namespace
