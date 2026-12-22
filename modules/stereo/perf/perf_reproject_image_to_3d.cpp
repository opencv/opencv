// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html
#include "perf_precomp.hpp"

namespace opencv_test
{
using namespace perf;

typedef tuple<Size, MatType> Size_MatType_t;
typedef perf::TestBaseWithParam<Size_MatType_t> Size_MatType_ReprojectImageTo3D;

PERF_TEST_P(Size_MatType_ReprojectImageTo3D, reprojectImageTo3D,
            testing::Combine(
                testing::Values(szQVGA, szVGA, sz720p, sz1080p),
                testing::Values(CV_8UC1, CV_16SC1, CV_32SC1, CV_32FC1)
                ))
{
    Size sz  = get<0>(GetParam());
    int type = get<1>(GetParam());

    Mat disparity(sz, type);
    Mat dst(sz, CV_32FC3);
    Matx44d Q(1, 0, 0, -sz.width * 0.5,
              0, 1, 0, -sz.height * 0.5,
              0, 0, 0, 700,
              0, 0, 1, 0);
    declare.in(disparity, WARMUP_RNG).out(dst);

    TEST_CYCLE() cv::reprojectImageTo3D(disparity, dst, Q, true);

    SANITY_CHECK_NOTHING();
}

} // namespace
