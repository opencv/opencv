// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.

#include "perf_precomp.hpp"
#include "opencv2/core/accel.hpp"
#include "opencv2/core/private/accel_backend.hpp"

namespace opencv_test { namespace {
using namespace perf;

CV_ENUM(AccelInter, INTER_NEAREST, INTER_LINEAR)
CV_ENUM(AccelBorder, BORDER_CONSTANT, BORDER_REPLICATE)

typedef perf::TestBaseWithParam<tuple<Size, MatType, AccelInter, AccelBorder> > Accel_warpPerspective;
typedef perf::TestBaseWithParam<Size> Accel_Size_Pipeline;

// the first accelerator device whose backend has imgproc operations (hip:0); the tests are skipped without one
static accel::Device firstDevice()
{
    for (const accel::Device& d : accel::Device::enumerate())
        if (d.ops<accel::ImgprocOps>("imgproc"))
            return d;
    throw SkipTestException("no accelerator device with imgproc operations");
}

static UMat onDevice(const accel::Device& d, Size sz, int type)
{
    Mat h(sz, type);
    randu(h, 0, 255);
    return h.upload(d);
}

//! whether the device wrote @p m, so the CPU did not run the function measured
static bool writtenByDevice(const UMat& m)
{
    return m.u && m.u->hostCopyObsolete();
}

//! a keystone about the centre of @p size: most of the output inside the input
static Mat perspectiveMatrix(Size size)
{
    const double cx = size.width * 0.5, cy = size.height * 0.5, tilt = 0.3;
    const Matx33d P(1, 0.1, 0, 0.05, 1, 0, tilt / size.width, 0.7 * tilt / size.height, 1);
    const Matx33d T(1, 0, cx, 0, 1, cy, 0, 0, 1), Tinv(1, 0, -cx, 0, 1, -cy, 0, 0, 1);
    return Mat(T * P * Tinv);
}

PERF_TEST_P(Accel_warpPerspective, warpPerspective,
            testing::Combine(testing::Values(sz1080p, sz2160p), testing::Values(CV_8UC1, CV_8UC3, CV_8UC4, CV_32FC1),
                             AccelInter::all(), AccelBorder::all()))
{
    const accel::Device d = firstDevice();
    const Size sz = get<0>(GetParam());
    const int inter = get<2>(GetParam()), border = get<3>(GetParam());
    const Mat M = perspectiveMatrix(sz);
    UMat src = onDevice(d, sz, get<1>(GetParam())), dst;
    cv::warpPerspective(src, dst, M, sz, inter, border);
    accel::synchronize(d);
    ASSERT_TRUE(writtenByDevice(dst)) << "the CPU ran it, not the device";

    TEST_CYCLE()
    {
        cv::warpPerspective(src, dst, M, sz, inter, border);
        accel::synchronize(d);
    }

    SANITY_CHECK_NOTHING();
}

// the host's cost of one call: a tiny image, so dispatch and launch dominate
PERF_TEST(Accel_Dispatch, warpPerspective_16x16)
{
    const accel::Device d = firstDevice();
    const Mat M = perspectiveMatrix(Size(16, 16));
    UMat src = onDevice(d, Size(16, 16), CV_8UC1), dst;
    cv::warpPerspective(src, dst, M, Size(16, 16));
    accel::synchronize(d);
    ASSERT_TRUE(writtenByDevice(dst)) << "the CPU ran it, not the device";

    TEST_CYCLE()
    {
        cv::warpPerspective(src, dst, M, Size(16, 16));
        accel::synchronize(d);
    }

    SANITY_CHECK_NOTHING();
}

// operations in a row on the device, waited for once: queueing overlaps the work before it
PERF_TEST_P(Accel_Size_Pipeline, warpPerspective_normalize, testing::Values(sz1080p, sz2160p))
{
    const accel::Device d = firstDevice();
    const Size sz = GetParam();
    const Mat M = perspectiveMatrix(sz);
    UMat src = onDevice(d, sz, CV_8UC3), warped, normalized;
    cv::warpPerspective(src, warped, M, sz);
    cv::normalize(warped, normalized, 0, 1, NORM_MINMAX, CV_32F);
    accel::synchronize(d);
    ASSERT_TRUE(writtenByDevice(warped) && writtenByDevice(normalized)) << "the CPU ran it, not the device";

    TEST_CYCLE()
    {
        cv::warpPerspective(src, warped, M, sz);
        cv::normalize(warped, normalized, 0, 1, NORM_MINMAX, CV_32F);
        accel::synchronize(d);
    }

    SANITY_CHECK_NOTHING();
}

}} // namespace
