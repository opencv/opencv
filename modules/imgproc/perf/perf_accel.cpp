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
CV_ENUM(AccelResizeInter, INTER_NEAREST, INTER_LINEAR, INTER_CUBIC, INTER_AREA)

typedef perf::TestBaseWithParam<tuple<Size, MatType, int> > Accel_GaussianBlur;
typedef perf::TestBaseWithParam<tuple<Size, MatType, AccelInter> > Accel_WarpAffine;
typedef perf::TestBaseWithParam<tuple<Size, MatType, int> > Accel_BoxFilter;
typedef perf::TestBaseWithParam<tuple<Size, MatType, int> > Accel_BilateralFilter;
typedef perf::TestBaseWithParam<tuple<Size, Size, MatType, AccelResizeInter> > Accel_Resize;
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

PERF_TEST_P(Accel_GaussianBlur, GaussianBlur,
            testing::Combine(testing::Values(szQVGA, sz1080p, sz2160p), testing::Values(CV_8UC1, CV_8UC4, CV_32FC1),
                             testing::Values(3, 5, 11)))
{
    const accel::Device d = firstDevice();
    const Size ksize(get<2>(GetParam()), get<2>(GetParam()));
    UMat src = onDevice(d, get<0>(GetParam()), get<1>(GetParam())), dst;
    cv::GaussianBlur(src, dst, ksize, 0);
    accel::synchronize(d);
    ASSERT_TRUE(writtenByDevice(dst)) << "the CPU ran it, not the device";

    TEST_CYCLE()
    {
        cv::GaussianBlur(src, dst, ksize, 0);
        accel::synchronize(d);
    }

    SANITY_CHECK_NOTHING();
}

PERF_TEST_P(Accel_WarpAffine, warpAffine,
            testing::Combine(testing::Values(szQVGA, sz1080p, sz2160p), testing::Values(CV_8UC1, CV_8UC4, CV_32FC1),
                             AccelInter::all()))
{
    const accel::Device d = firstDevice();
    const Size sz = get<0>(GetParam());
    const int inter = get<2>(GetParam());
    const Mat M = getRotationMatrix2D(Point2f(sz.width / 2.f, sz.height / 2.f), 30., 0.9);
    UMat src = onDevice(d, sz, get<1>(GetParam())), dst;
    cv::warpAffine(src, dst, M, sz, inter);
    accel::synchronize(d);
    ASSERT_TRUE(writtenByDevice(dst)) << "the CPU ran it, not the device";

    TEST_CYCLE()
    {
        cv::warpAffine(src, dst, M, sz, inter);
        accel::synchronize(d);
    }

    SANITY_CHECK_NOTHING();
}

// the host's cost of one call: a tiny image, so dispatch, selection and launch dominate
PERF_TEST(Accel_Dispatch, GaussianBlur_16x16)
{
    const accel::Device d = firstDevice();
    UMat src = onDevice(d, Size(16, 16), CV_8UC1), dst;
    cv::GaussianBlur(src, dst, Size(3, 3), 0);
    accel::synchronize(d);
    ASSERT_TRUE(writtenByDevice(dst)) << "the CPU ran it, not the device";

    TEST_CYCLE()
    {
        cv::GaussianBlur(src, dst, Size(3, 3), 0);
        accel::synchronize(d);
    }

    SANITY_CHECK_NOTHING();
}

PERF_TEST(Accel_Dispatch, warpAffine_16x16)
{
    const accel::Device d = firstDevice();
    const Mat M = getRotationMatrix2D(Point2f(8.f, 8.f), 30., 0.9);
    UMat src = onDevice(d, Size(16, 16), CV_8UC1), dst;
    cv::warpAffine(src, dst, M, src.size());
    accel::synchronize(d);
    ASSERT_TRUE(writtenByDevice(dst)) << "the CPU ran it, not the device";

    TEST_CYCLE()
    {
        cv::warpAffine(src, dst, M, src.size());
        accel::synchronize(d);
    }

    SANITY_CHECK_NOTHING();
}

// operations in a row on the device, waited for once: queueing overlaps the work before it
PERF_TEST_P(Accel_Size_Pipeline, blur_warp_blur, testing::Values(sz1080p, sz2160p))
{
    const accel::Device d = firstDevice();
    const Size sz = GetParam();
    const Mat M = getRotationMatrix2D(Point2f(sz.width / 2.f, sz.height / 2.f), 30., 0.9);
    UMat src = onDevice(d, sz, CV_8UC1), a, b, c;
    cv::GaussianBlur(src, a, Size(5, 5), 0);
    cv::warpAffine(a, b, M, sz);
    cv::GaussianBlur(b, c, Size(5, 5), 0);
    accel::synchronize(d);
    ASSERT_TRUE(writtenByDevice(c)) << "the CPU ran it, not the device";

    TEST_CYCLE()
    {
        cv::GaussianBlur(src, a, Size(5, 5), 0);
        cv::warpAffine(a, b, M, sz);
        cv::GaussianBlur(b, c, Size(5, 5), 0);
        accel::synchronize(d);
    }

    SANITY_CHECK_NOTHING();
}

PERF_TEST_P(Accel_BoxFilter, boxFilter,
            testing::Combine(testing::Values(szQVGA, sz1080p, sz2160p), testing::Values(CV_8UC1, CV_8UC4, CV_32FC1),
                             testing::Values(3, 5, 15)))
{
    const accel::Device d = firstDevice();
    const Size ksize(get<2>(GetParam()), get<2>(GetParam()));
    UMat src = onDevice(d, get<0>(GetParam()), get<1>(GetParam())), dst;
    cv::boxFilter(src, dst, -1, ksize);
    accel::synchronize(d);
    ASSERT_TRUE(writtenByDevice(dst)) << "the CPU ran it, not the device";

    TEST_CYCLE()
    {
        cv::boxFilter(src, dst, -1, ksize);
        accel::synchronize(d);
    }

    SANITY_CHECK_NOTHING();
}

PERF_TEST_P(Accel_BilateralFilter, bilateralFilter,
            testing::Combine(testing::Values(szQVGA, sz1080p, sz2160p), testing::Values(CV_8UC1, CV_8UC3, CV_32FC1),
                             testing::Values(5, 9)))
{
    const accel::Device d = firstDevice();
    const int diameter = get<2>(GetParam());
    UMat src = onDevice(d, get<0>(GetParam()), get<1>(GetParam())), dst;
    cv::bilateralFilter(src, dst, diameter, 50, 50);
    accel::synchronize(d);
    ASSERT_TRUE(writtenByDevice(dst)) << "the CPU ran it, not the device";

    TEST_CYCLE()
    {
        cv::bilateralFilter(src, dst, diameter, 50, 50);
        accel::synchronize(d);
    }

    SANITY_CHECK_NOTHING();
}

// the host's cost of one call: a tiny image, so dispatch, selection and launch dominate
PERF_TEST(Accel_Dispatch, boxFilter_16x16)
{
    const accel::Device d = firstDevice();
    UMat src = onDevice(d, Size(16, 16), CV_8UC1), dst;
    cv::boxFilter(src, dst, -1, Size(3, 3));
    accel::synchronize(d);
    ASSERT_TRUE(writtenByDevice(dst)) << "the CPU ran it, not the device";

    TEST_CYCLE()
    {
        cv::boxFilter(src, dst, -1, Size(3, 3));
        accel::synchronize(d);
    }

    SANITY_CHECK_NOTHING();
}

PERF_TEST(Accel_Dispatch, bilateralFilter_16x16)
{
    const accel::Device d = firstDevice();
    UMat src = onDevice(d, Size(16, 16), CV_8UC1), dst;
    cv::bilateralFilter(src, dst, 5, 50, 50);
    accel::synchronize(d);
    ASSERT_TRUE(writtenByDevice(dst)) << "the CPU ran it, not the device";

    TEST_CYCLE()
    {
        cv::bilateralFilter(src, dst, 5, 50, 50);
        accel::synchronize(d);
    }

    SANITY_CHECK_NOTHING();
}

// operations in a row on the device, waited for once: queueing overlaps the work before it
PERF_TEST_P(Accel_Size_Pipeline, box_bilateral_box, testing::Values(sz1080p, sz2160p))
{
    const accel::Device d = firstDevice();
    UMat src = onDevice(d, GetParam(), CV_8UC3), a, b, c;
    cv::boxFilter(src, a, -1, Size(3, 3));
    cv::bilateralFilter(a, b, 5, 50, 50);
    cv::boxFilter(b, c, -1, Size(3, 3));
    accel::synchronize(d);
    ASSERT_TRUE(writtenByDevice(c)) << "the CPU ran it, not the device";

    TEST_CYCLE()
    {
        cv::boxFilter(src, a, -1, Size(3, 3));
        cv::bilateralFilter(a, b, 5, 50, 50);
        cv::boxFilter(b, c, -1, Size(3, 3));
        accel::synchronize(d);
    }

    SANITY_CHECK_NOTHING();
}

// shrinking by 1.5, 2 and 3, and enlarging twice
PERF_TEST_P(Accel_Resize, resize,
            testing::Combine(testing::Values(sz1080p, sz2160p), testing::Values(Size(1280, 720), sz1080p, sz2160p),
                             testing::Values(CV_8UC1, CV_8UC3, CV_32FC1), AccelResizeInter::all()))
{
    const accel::Device d = firstDevice();
    const Size ssize = get<0>(GetParam()), dsize = get<1>(GetParam());
    const int inter = get<3>(GetParam());
    if (ssize == dsize)
        throw SkipTestException("the same size is a copy");
    if (inter == INTER_AREA && ssize == sz1080p && dsize.width < ssize.width)
        throw SkipTestException("INTER_AREA shrinking by 1.5 runs on the CPU");
    UMat src = onDevice(d, ssize, get<2>(GetParam())), dst;
    cv::resize(src, dst, dsize, 0, 0, inter);
    accel::synchronize(d);
    ASSERT_TRUE(writtenByDevice(dst)) << "the CPU ran it, not the device";

    TEST_CYCLE()
    {
        cv::resize(src, dst, dsize, 0, 0, inter);
        accel::synchronize(d);
    }

    SANITY_CHECK_NOTHING();
}

// the host's cost of one call: a tiny image, so dispatch, selection and launch dominate
PERF_TEST(Accel_Dispatch, resize_16x16)
{
    const accel::Device d = firstDevice();
    UMat src = onDevice(d, Size(16, 16), CV_8UC1), dst;
    cv::resize(src, dst, Size(24, 24));
    accel::synchronize(d);
    ASSERT_TRUE(writtenByDevice(dst)) << "the CPU ran it, not the device";

    TEST_CYCLE()
    {
        cv::resize(src, dst, Size(24, 24));
        accel::synchronize(d);
    }

    SANITY_CHECK_NOTHING();
}

// operations in a row on the device, waited for once: queueing overlaps the work before it
PERF_TEST_P(Accel_Size_Pipeline, resize_down_up, testing::Values(sz1080p, sz2160p))
{
    const accel::Device d = firstDevice();
    const Size sz = GetParam(), half(sz.width / 2, sz.height / 2);
    UMat src = onDevice(d, sz, CV_8UC3), a, b;
    cv::resize(src, a, half, 0, 0, INTER_AREA);
    cv::resize(a, b, sz, 0, 0, INTER_LINEAR);
    accel::synchronize(d);
    ASSERT_TRUE(writtenByDevice(b)) << "the CPU ran it, not the device";

    TEST_CYCLE()
    {
        cv::resize(src, a, half, 0, 0, INTER_AREA);
        cv::resize(a, b, sz, 0, 0, INTER_LINEAR);
        accel::synchronize(d);
    }

    SANITY_CHECK_NOTHING();
}

}} // namespace
