// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "perf_precomp.hpp"

namespace opencv_test { namespace {
using namespace perf;

enum { UNIFORM_DIST = RNG::UNIFORM, NORMAL_DIST = RNG::NORMAL };
CV_ENUM(RandDist, UNIFORM_DIST, NORMAL_DIST)

typedef tuple<Size, MatType, RandDist> Size_MatType_Dist_t;
typedef perf::TestBaseWithParam<Size_MatType_Dist_t> Size_MatType_Dist;

#define RAND_SIZES Size(64, 64), Size(256, 256), szVGA, sz1080p
#define RAND_TYPES CV_8UC3, CV_32FC3

PERF_TEST_P(Size_MatType_Dist, RNG_fill,
            testing::Combine(testing::Values(RAND_SIZES), testing::Values(RAND_TYPES), RandDist::all()))
{
    const Size sz = get<0>(GetParam());
    const int type = get<1>(GetParam());
    const int dist = get<2>(GetParam());
    if (dist == RNG::NORMAL && CV_MAT_DEPTH(type) != CV_32F)
        throw PerfSkipTestException();

    Mat dst(sz, type);
    RNG rng(1);
    const double a = 0, b = dist == RNG::UNIFORM ? 255 : 1;
    declare.out(dst);

    TEST_CYCLE() rng.fill(dst, dist, a, b);

    SANITY_CHECK_NOTHING();
}

PERF_TEST_P(Size_MatType_Dist, RNGFast_fill,
            testing::Combine(testing::Values(RAND_SIZES), testing::Values(RAND_TYPES), RandDist::all()))
{
    const Size sz = get<0>(GetParam());
    const int type = get<1>(GetParam());
    const int dist = get<2>(GetParam());
    if (dist == RNG::NORMAL && CV_MAT_DEPTH(type) != CV_32F)
        throw PerfSkipTestException();

    Mat dst(sz, type);
    RNGFast rng(1);
    const double a = 0, b = dist == RNG::UNIFORM ? 255 : 1;
    declare.out(dst);

    TEST_CYCLE() rng.fill(dst, dist, a, b);

    SANITY_CHECK_NOTHING();
}

}} // namespace
