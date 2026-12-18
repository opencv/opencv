// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

// Non-CPU HAL: imgproc functions on the accelerator devices whose backend has imgproc operations (HIP), against
// the CPU.

#include "test_precomp.hpp"
#include "opencv2/core/accel.hpp"
#include "opencv2/core/private/accel_backend.hpp"

#include <atomic>
#include <thread>

namespace opencv_test { namespace {

std::vector<accel::Device> devices()
{
    std::vector<accel::Device> d;
    for (const accel::Device& device : accel::Device::enumerate())
        if (device.ops<accel::ImgprocOps>("imgproc"))
            d.push_back(device);
    if (d.empty())
        throw SkipTestException("no accelerator device with imgproc operations");
    return d;
}

//! a kernel wrote @p m (UMat::handle(ACCESS_WRITE)); the CPU path leaves the host copy current
bool writtenByDevice(const UMat& m)
{
    return m.u->hostCopyObsolete();
}

Mat toHost(const UMat& u)
{
    Mat m;
    u.copyTo(m);
    return m;
}

Mat randomImage(Size size, int type)
{
    Mat m(size, type);
    const int depth = CV_MAT_DEPTH(type);
    randu(m, depth == CV_16S ? -32768 : 0, depth == CV_16U ? 65536 : depth == CV_16S ? 32768 : 256);
    return m;
}

//! the CPU's own warpPerspective, which the kernels follow; IPP, which the CPU runs for INTER_LINEAR, rounds differently
Mat warpOnCpu(const Mat& src, const Mat& M, Size dsize, int flags, int border = BORDER_CONSTANT,
              const Scalar& bval = Scalar())
{
    const bool useIPP = cv::ipp::useIPP();
    cv::ipp::setUseIPP(false);
    Mat dst;
    cv::warpPerspective(src, dst, M, dsize, flags, border, bval);
    cv::ipp::setUseIPP(useIPP);
    return dst;
}

/* The GPU computes coordinates as the CPU's SIMD body does, but the CPU's scalar tail rounds them differently: a
   coordinate one ulp away moves a linear result a little and may flip a nearest one. */
double warpMismatches(const Mat& expected, const Mat& actual)
{
    const int depth = expected.depth();
    Mat diff;
    absdiff(expected, actual, diff);
    diff = diff.reshape(1);
    return (double)countNonZero(diff > (depth == CV_8U ? 1 : depth == CV_16U ? 8 : 0.05)) / diff.total();
}

//! a keystone about the centre of @p size, w changing by @p tilt across it: 0.3 keeps most of the output inside the
//! input, 3 puts the horizon, where w is 0, in it
Mat perspectiveMatrix(Size size, double tilt = 0.3)
{
    const double cx = size.width * 0.5, cy = size.height * 0.5;
    const Matx33d P(1, 0.1, 0, 0.05, 1, 0, tilt / size.width, 0.7 * tilt / size.height, 1);
    const Matx33d T(1, 0, cx, 0, 1, cy, 0, 0, 1), Tinv(1, 0, -cx, 0, 1, -cy, 0, 0, 1);
    return Mat(T * P * Tinv);
}

TEST(Imgproc_Accel, warpPerspective_matches_cpu)
{
    const int types[] = { CV_8UC1, CV_8UC3, CV_8UC4, CV_16UC1, CV_16UC4, CV_32FC1, CV_32FC3 };
    const int inters[] = { INTER_NEAREST, INTER_LINEAR, INTER_AREA };
    const int borders[] = { BORDER_CONSTANT, BORDER_REPLICATE, BORDER_REFLECT, BORDER_WRAP, BORDER_REFLECT_101 };
    // 496 columns, a multiple of the CPU's vector width: its scalar tail rounds coordinates differently, which near
    // the horizon picks other pixels for most of the tail with the periodic borders
    const Size ssize(641, 481), dsize(496, 401);
    const Mat matrices[] = { perspectiveMatrix(ssize), perspectiveMatrix(ssize, 3) };
    for (const accel::Device& d : devices())
        for (int type : types)
        {
            const Mat src = randomImage(ssize, type);
            const UMat u = src.upload(d);
            for (size_t m = 0; m < sizeof(matrices) / sizeof(matrices[0]); m++)
                for (int inter : inters)
                    for (int border : borders)
                        for (int inverse : { 0, (int)WARP_INVERSE_MAP })
                        {
                            const Scalar bval(10, 50, 100, 200);
                            UMat dst;
                            cv::warpPerspective(u, dst, matrices[m], dsize, inter | inverse, border, bval);
                            EXPECT_EQ(d, accel::getDevice(dst));
                            EXPECT_TRUE(writtenByDevice(dst));
                            const Mat expected = warpOnCpu(src, matrices[m], dsize, inter | inverse, border, bval);
                            EXPECT_LE(warpMismatches(expected, toHost(dst)), 1e-3)
                                << d.name() << " " << typeToString(type) << " matrix " << m << " inter " << inter
                                << " border " << border << " inverse " << inverse;
                        }
        }
}

TEST(Imgproc_Accel, warpPerspective_every_type)
{
    const int types[] = { CV_8UC1, CV_8UC3, CV_8UC4, CV_16UC1, CV_16UC3, CV_16UC4, CV_32FC1, CV_32FC3, CV_32FC4 };
    const Size size(203, 131);
    const Mat M = perspectiveMatrix(size);
    for (const accel::Device& d : devices())
        for (int type : types)
            for (int inter : { INTER_NEAREST, INTER_LINEAR })
            {
                const Mat src = randomImage(size, type);
                UMat dst;
                cv::warpPerspective(src.upload(d), dst, M, size, inter, BORDER_REFLECT);
                EXPECT_TRUE(writtenByDevice(dst));
                EXPECT_LE(warpMismatches(warpOnCpu(src, M, size, inter, BORDER_REFLECT), toHost(dst)), 1e-3)
                    << d.name() << " " << typeToString(type) << " inter " << inter;
            }
}

TEST(Imgproc_Accel, warpPerspective_small_images)
{
    // one row or column reads its border as BORDER_REPLICATE, as the CPU does; 16 columns are all in the CPU's
    // vector loop
    const Size sizes[] = { Size(1, 1), Size(2, 1), Size(1, 3), Size(3, 2) };
    const double m[] = { 0.9, 0.1, -3.3, -0.05, 1.1, -1.2, 0.01, 0.02, 1 };
    const Mat M(3, 3, CV_64F, (void*)m);
    for (const accel::Device& d : devices())
        for (Size size : sizes)
            for (int border : { BORDER_CONSTANT, BORDER_REPLICATE, BORDER_REFLECT, BORDER_WRAP, BORDER_REFLECT_101 })
                for (int inter : { INTER_NEAREST, INTER_LINEAR })
                {
                    const Mat src = randomImage(size, CV_8UC3);
                    UMat dst;
                    cv::warpPerspective(src.upload(d), dst, M, Size(16, 5), inter, border, Scalar(1, 2, 3));
                    EXPECT_TRUE(writtenByDevice(dst));
                    EXPECT_LE(warpMismatches(warpOnCpu(src, M, Size(16, 5), inter, border, Scalar(1, 2, 3)),
                                             toHost(dst)), 1e-3)
                        << d.name() << " " << size << " border " << border << " inter " << inter;
                }
}

TEST(Imgproc_Accel, warpPerspective_in_place)
{
    for (const accel::Device& d : devices())
    {
        const Mat src = randomImage(Size(320, 240), CV_8UC3);
        const Mat M = perspectiveMatrix(src.size());

        // the same size: warped from a copy of the input
        UMat u = src.upload(d);
        cv::warpPerspective(u, u, M, u.size());
        EXPECT_TRUE(writtenByDevice(u));
        EXPECT_LE(warpMismatches(warpOnCpu(src, M, src.size(), INTER_LINEAR), toHost(u)), 1e-3) << d.name();

        // another size: a new buffer
        UMat v = src.upload(d);
        cv::warpPerspective(v, v, M, Size(200, 300));
        EXPECT_EQ(d, accel::getDevice(v));
        EXPECT_TRUE(writtenByDevice(v));
        EXPECT_LE(warpMismatches(warpOnCpu(src, M, Size(200, 300), INTER_LINEAR), toHost(v)), 1e-3) << d.name();
    }
}

TEST(Imgproc_Accel, warpPerspective_regions_and_fallbacks)
{
    for (const accel::Device& d : devices())
    {
        const Mat src = randomImage(Size(320, 240), CV_8UC3);
        const Mat M = perspectiveMatrix(Size(200, 150));
        const Rect r(17, 9, 200, 150);
        const UMat whole = src.upload(d);

        // a region reads only its own pixels, whatever its parent holds around it
        UMat dst;
        cv::warpPerspective(whole(r), dst, M, r.size(), INTER_LINEAR, BORDER_REFLECT);
        EXPECT_TRUE(writtenByDevice(dst));
        EXPECT_LE(warpMismatches(warpOnCpu(src(r), M, r.size(), INTER_LINEAR, BORDER_REFLECT), toHost(dst)), 1e-3)
            << d.name() << " input region";

        // the output a region of another image: written through its parent's step, the rest left alone
        UMat canvas = Mat(src.size(), src.type(), Scalar::all(7)).upload(d), out = canvas(Rect(5, 6, 160, 120));
        cv::warpPerspective(whole, out, M, out.size());
        EXPECT_TRUE(writtenByDevice(canvas));
        Mat expectedCanvas(src.size(), src.type(), Scalar::all(7));
        warpOnCpu(src, M, Size(160, 120), INTER_LINEAR).copyTo(expectedCanvas(Rect(5, 6, 160, 120)));
        EXPECT_LE(warpMismatches(expectedCanvas, toHost(canvas)), 1e-3) << d.name() << " into a region";

        // a region of the input's own buffer: warped from a copy of the input
        UMat shared = src.upload(d), inside = shared(Rect(0, 0, 160, 120));
        cv::warpPerspective(shared(r), inside, M, inside.size());
        EXPECT_TRUE(writtenByDevice(shared));
        Mat expectedShared = src.clone();
        warpOnCpu(src(r), M, Size(160, 120), INTER_LINEAR).copyTo(expectedShared(Rect(0, 0, 160, 120)));
        EXPECT_LE(warpMismatches(expectedShared, toHost(shared)), 1e-3) << d.name() << " overlapping region";

        // what the kernels leave to the CPU: the output is still on the device
        struct Fallback { int type, flags, border; const char* what; };
        const Fallback fallbacks[] = { { CV_8UC3, INTER_CUBIC, BORDER_CONSTANT, "cubic" },
                                       { CV_8UC3, INTER_LANCZOS4, BORDER_CONSTANT, "lanczos" },
                                       { CV_8UC2, INTER_LINEAR, BORDER_CONSTANT, "2 channels" },
                                       { CV_16SC1, INTER_LINEAR, BORDER_CONSTANT, "16S" } };
        for (const Fallback& f : fallbacks)
        {
            const Mat img = randomImage(Size(120, 90), f.type);
            UMat cpu;
            cv::warpPerspective(img.upload(d), cpu, M, img.size(), f.flags, f.border);
            EXPECT_EQ(d, accel::getDevice(cpu)) << f.what;
            EXPECT_FALSE(writtenByDevice(cpu)) << d.name() << " " << f.what;
            Mat expected;
            cv::warpPerspective(img, expected, M, img.size(), f.flags, f.border);
            EXPECT_EQ(0, cvtest::norm(expected, toHost(cpu), NORM_INF)) << d.name() << " " << f.what;
        }

        // BORDER_TRANSPARENT keeps the output's pixels where the input does not reach: left to the CPU
        UMat transparent = src.upload(d);
        Mat keep = src.clone();
        cv::warpPerspective(whole, transparent, M, src.size(), INTER_LINEAR, BORDER_TRANSPARENT);
        cv::warpPerspective(src, keep, M, src.size(), INTER_LINEAR, BORDER_TRANSPARENT);
        EXPECT_EQ(0, cvtest::norm(keep, toHost(transparent), NORM_INF)) << d.name() << " transparent";
    }
}

TEST(Imgproc_Accel, kernels_are_launched)
{
    // The operations' own result is true only once their kernels are queued. The flags of a UMat cannot tell that from
    // a CPU fallback where the CPU addresses the device's memory in place.
    for (const accel::Device& d : devices())
    {
        accel::ImgprocOps* ops = d.ops<accel::ImgprocOps>("imgproc");
        ASSERT_TRUE(ops != 0) << d.name();
        const Mat src = randomImage(Size(97, 129), CV_8UC4);
        const Mat M = perspectiveMatrix(src.size());
        UMat input = src.upload(d), nearest, linear;
        nearest.createOn(d, Size(80, 60), src.type());
        linear.createOn(d, Size(80, 60), src.type());
        ASSERT_TRUE(ops->warpPerspective(input, nearest, M, INTER_NEAREST, BORDER_REPLICATE, Scalar(),
                                         d.threadStream())) << d.name();
        ASSERT_TRUE(ops->warpPerspective(input, linear, M, INTER_LINEAR | WARP_INVERSE_MAP, BORDER_CONSTANT,
                                         Scalar(1, 2, 3, 4), d.threadStream())) << d.name();
        accel::synchronize(d);
        EXPECT_LE(warpMismatches(warpOnCpu(src, M, Size(80, 60), INTER_NEAREST, BORDER_REPLICATE), toHost(nearest)),
                  1e-3) << d.name();
        EXPECT_LE(warpMismatches(warpOnCpu(src, M, Size(80, 60), INTER_LINEAR | WARP_INVERSE_MAP, BORDER_CONSTANT,
                                           Scalar(1, 2, 3, 4)), toHost(linear)), 1e-3) << d.name();
    }
}

TEST(Imgproc_Accel, tall_images)
{
    // taller than one launch covers without its loop over y: 65535 blocks of 32 rows
    for (const accel::Device& d : devices())
    {
        const Mat src = randomImage(Size(3, 65535 * 32 + 13), CV_8UC1);
        const double shift[] = { 1, 0, 0.25, 0, 1, -0.5, 0, 0, 1 };
        const Mat M(3, 3, CV_64F, (void*)shift);
        UMat dst;
        cv::warpPerspective(src.upload(d), dst, M, src.size(), INTER_LINEAR, BORDER_REFLECT);
        EXPECT_TRUE(writtenByDevice(dst));
        EXPECT_LE(warpMismatches(warpOnCpu(src, M, src.size(), INTER_LINEAR, BORDER_REFLECT), toHost(dst)), 1e-3)
            << d.name();
    }
}

//! warps images on @p d and counts the results unlike the CPU's, or that fail, in @p mismatches
void warpOnDevice(accel::Device d, std::atomic<int>* mismatches)
{
    for (int i = 0; i < 20; i++)
    {
        try
        {
            const Mat src = randomImage(Size(127 + i, 101), i % 2 ? CV_8UC3 : CV_32FC1);
            const Mat M = perspectiveMatrix(src.size());
            UMat warped, inPlace = src.upload(d);
            cv::warpPerspective(src.upload(d), warped, M, src.size());
            cv::warpPerspective(inPlace, inPlace, M, src.size(), INTER_NEAREST, BORDER_REFLECT_101);
            if (warpMismatches(warpOnCpu(src, M, src.size(), INTER_LINEAR), toHost(warped)) > 1e-3 ||
                warpMismatches(warpOnCpu(src, M, src.size(), INTER_NEAREST, BORDER_REFLECT_101), toHost(inPlace)) >
                    1e-3)
                (*mismatches)++;
        }
        catch (const cv::Exception&)
        {
            (*mismatches)++;
        }
    }
}

TEST(Imgproc_Accel, concurrent_calls)
{
    for (const accel::Device& d : devices())
    {
        std::atomic<int> mismatches(0);
        std::vector<std::thread> threads;
        for (int t = 0; t < 4; t++)
            threads.push_back(std::thread(warpOnDevice, d, &mismatches));
        for (size_t t = 0; t < threads.size(); t++)
            threads[t].join();
        EXPECT_EQ(0, mismatches.load()) << d.name();
    }
}

}} // namespace
