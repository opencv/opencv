// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.

#include "perf_precomp.hpp"
#include "opencv2/core/accel.hpp"

namespace opencv_test { namespace {
using namespace perf;

#define ACCEL_SIZES sz1080p, sz2160p
#define ACCEL_TYPES CV_8UC1, CV_8UC3, CV_8UC4, CV_32FC1, CV_32FC4

typedef perf::TestBaseWithParam<tuple<Size, MatType> > Accel_Size_MatType;

// the first device of the built-in CUDA backend, else of the HIP one; the tests are skipped without one
static accel::Device gpu()
{
    accel::Device d = accel::Device::find("cuda");
    if (d.empty())
        d = accel::Device::find("hip");
    if (d.empty())
        throw SkipTestException("no CUDA or HIP device");
    return d;
}

static UMat onDevice(const accel::Device& d, Size sz, int type)
{
    Mat h(sz, type);
    randu(h, 0, 255);
    return h.upload(d);
}

PERF_TEST_P(Accel_Size_MatType, flip, testing::Combine(testing::Values(ACCEL_SIZES), testing::Values(ACCEL_TYPES)))
{
    const accel::Device d = gpu();
    UMat src = onDevice(d, get<0>(GetParam()), get<1>(GetParam())), dst;
    cv::flip(src, dst, 1);

    TEST_CYCLE()
    {
        cv::flip(src, dst, 1);
        accel::synchronize(d);
    }

    SANITY_CHECK_NOTHING();
}

PERF_TEST_P(Accel_Size_MatType, transpose, testing::Combine(testing::Values(ACCEL_SIZES), testing::Values(ACCEL_TYPES)))
{
    const accel::Device d = gpu();
    UMat src = onDevice(d, get<0>(GetParam()), get<1>(GetParam())), dst;
    cv::transpose(src, dst);

    TEST_CYCLE()
    {
        cv::transpose(src, dst);
        accel::synchronize(d);
    }

    SANITY_CHECK_NOTHING();
}

CV_ENUM(AccelNorm, NORM_INF, NORM_L1, NORM_L2, NORM_MINMAX)
typedef perf::TestBaseWithParam<tuple<Size, MatType, AccelNorm> > Accel_Size_MatType_Norm;

//! whether the device wrote @p m, so the CPU did not run the function measured
static bool writtenByDevice(const UMat& m)
{
    return m.u && m.u->hostCopyObsolete();
}

// normalize has HIP kernels only
PERF_TEST_P(Accel_Size_MatType_Norm, normalize,
            testing::Combine(testing::Values(ACCEL_SIZES), testing::Values(CV_8UC1, CV_8UC3, CV_32FC1),
                             AccelNorm::all()))
{
    const accel::Device d = accel::Device::find("hip");
    if (d.empty())
        throw SkipTestException("no HIP device");
    const int normType = get<2>(GetParam());
    UMat src = onDevice(d, get<0>(GetParam()), get<1>(GetParam())), dst;
    cv::normalize(src, dst, 0, 255, normType, CV_8U);
    accel::synchronize(d);
    ASSERT_TRUE(writtenByDevice(dst)) << "the CPU ran it, not the device";

    TEST_CYCLE()
    {
        cv::normalize(src, dst, 0, 255, normType, CV_8U);
        accel::synchronize(d);
    }

    SANITY_CHECK_NOTHING();
}

}}  // namespace opencv_test
