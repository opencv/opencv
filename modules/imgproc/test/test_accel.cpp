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

//! 8U and 16U are bit-exact; the floating-point ones round differently
double blurTolerance(int depth)
{
    return depth == CV_8U || depth == CV_16U ? 0 : depth == CV_16S ? 1 : 1e-3;
}

/* GaussianBlur of @p src on @p d matches the CPU's, out of place, which runs in one pass of tiles where a tile fits,
   and in place, which runs in two passes */
void expectBlurMatchesCpu(const accel::Device& d, const Mat& src, Size ksize, double sigmaX, double sigmaY, int border)
{
    Mat expected;
    cv::GaussianBlur(src, expected, ksize, sigmaX, sigmaY, border);
    const double tolerance = blurTolerance(src.depth());
    UMat u = src.upload(d), dst;
    cv::GaussianBlur(u, dst, ksize, sigmaX, sigmaY, border);
    EXPECT_EQ(d, accel::getDevice(dst));
    EXPECT_TRUE(writtenByDevice(dst));
    EXPECT_LE(cvtest::norm(expected, toHost(dst), NORM_INF), tolerance)
        << d.name() << " " << typeToString(src.type()) << " " << src.size() << " ksize " << ksize << " border " << border;
    cv::GaussianBlur(u, u, ksize, sigmaX, sigmaY, border);
    EXPECT_TRUE(writtenByDevice(u));
    EXPECT_LE(cvtest::norm(expected, toHost(u), NORM_INF), tolerance)
        << d.name() << " " << typeToString(src.type()) << " " << src.size() << " ksize " << ksize << " border " << border
        << " in place";
}

struct BlurCase { Size ksize; double sigmaX, sigmaY; };

const int BLUR_BORDERS[] = { BORDER_CONSTANT, BORDER_REPLICATE, BORDER_REFLECT, BORDER_REFLECT_101 };

TEST(Imgproc_Accel, GaussianBlur_matches_cpu)
{
    // 61 taps on CV_32FC4: the largest tile, 62 KB of shared memory
    const int types[] = { CV_8UC1, CV_8UC3, CV_8UC4, CV_16UC1, CV_16UC2, CV_16SC1, CV_32FC1, CV_32FC3, CV_32FC4 };
    const BlurCase cases[] = { { Size(3, 3), 0, 0 }, { Size(5, 5), 0, 0 }, { Size(7, 7), 1.6, 0 },
                               { Size(7, 3), 1.3, 0.8 }, { Size(1, 9), 0, 2 }, { Size(0, 0), 2.5, 0 },
                               { Size(61, 61), 9, 0 } };
    for (const accel::Device& d : devices())
        for (int type : types)
        {
            const Mat src = randomImage(Size(641, 361), type);
            for (const BlurCase& c : cases)
                for (int border : BLUR_BORDERS)
                    expectBlurMatchesCpu(d, src, c.ksize, c.sigmaX, c.sigmaY, border);
        }
}

TEST(Imgproc_Accel, GaussianBlur_every_type_and_kernel_height)
{
    // kernel heights that end a patch's loop over its taps in different ways
    const Size ksizes[] = { Size(7, 5), Size(5, 1), Size(3, 9) };
    for (const accel::Device& d : devices())
        for (int depth : { CV_8U, CV_16U, CV_16S, CV_32F })
            for (int cn = 1; cn <= 4; cn++)
            {
                const Mat src = randomImage(Size(203, 131), CV_MAKETYPE(depth, cn));
                for (Size ksize : ksizes)
                    for (int border : { BORDER_CONSTANT, BORDER_REFLECT_101 })
                        expectBlurMatchesCpu(d, src, ksize, 1.7, 1.1, border);
            }
}

TEST(Imgproc_Accel, GaussianBlur_8UC1_rows_aligned_to_4_bytes)
{
    // 3, 5 and 7 taps on such rows run four bytes per thread; 637 columns end inside a word, and sigma 0.1 makes a
    // center tap of 256, too wide for a byte, so blurTiled runs that one
    const BlurCase cases[] = { { Size(3, 3), 0, 0 }, { Size(5, 5), 1.1, 0 }, { Size(7, 7), 1.6, 0 },
                               { Size(3, 3), 0.1, 0 } };
    for (const accel::Device& d : devices())
    {
        const Mat src = randomImage(Size(640, 361), CV_8UC1);
        const UMat u = src.upload(d);
        for (int cols : { 640, 637 })
        {
            const Rect r(0, 0, cols, src.rows);
            for (const BlurCase& c : cases)
                for (int border : BLUR_BORDERS)
                {
                    UMat canvas = Mat(src.size(), CV_8UC1, Scalar::all(7)).upload(d), out = canvas(r);
                    cv::GaussianBlur(u(r), out, c.ksize, c.sigmaX, c.sigmaY, border | BORDER_ISOLATED);
                    EXPECT_TRUE(writtenByDevice(canvas));
                    Mat expected(src.size(), CV_8UC1, Scalar::all(7));
                    cv::GaussianBlur(src(r), expected(r), c.ksize, c.sigmaX, c.sigmaY, border | BORDER_ISOLATED);
                    EXPECT_EQ(0, cvtest::norm(expected, toHost(canvas), NORM_INF))
                        << d.name() << " cols " << cols << " ksize " << c.ksize << " sigma " << c.sigmaX << " border "
                        << border;
                }
        }
    }
}

TEST(Imgproc_Accel, GaussianBlur_images_smaller_than_the_kernel)
{
    const Size sizes[] = { Size(1, 1), Size(7, 1), Size(1, 7), Size(3, 2), Size(2, 5) };
    for (const accel::Device& d : devices())
        for (int type : { CV_8UC1, CV_32FC1 })
            for (Size sz : sizes)
                for (int border : BLUR_BORDERS)
                    expectBlurMatchesCpu(d, randomImage(sz, type), Size(5, 7), 0, 0, border);
}

TEST(Imgproc_Accel, GaussianBlur_identity_keeps_output_on_device)
{
    for (const accel::Device& d : devices())
    {
        const Mat src = randomImage(Size(17, 19), CV_8UC3);
        const UMat input = src.upload(d);
        UMat dst;
        cv::GaussianBlur(input, dst, Size(1, 1), 0);
        EXPECT_EQ(d, accel::getDevice(dst));
        EXPECT_EQ(0, cvtest::norm(src, toHost(dst), NORM_INF));
    }
}

TEST(Imgproc_Accel, GaussianBlur_long_kernels_run_on_the_cpu)
{
    for (const accel::Device& d : devices())
    {
        const Mat src = randomImage(Size(160, 120), CV_32FC1);
        UMat dst;
        cv::GaussianBlur(src.upload(d), dst, Size(0, 0), 12);    // 97 taps, more than the kernels take
        EXPECT_EQ(d, accel::getDevice(dst));
        EXPECT_FALSE(writtenByDevice(dst));
        Mat expected;
        cv::GaussianBlur(src, expected, Size(0, 0), 12);
        EXPECT_EQ(0, cvtest::norm(expected, toHost(dst), NORM_INF)) << d.name();
    }
}

TEST(Imgproc_Accel, GaussianBlur_regions)
{
    for (const accel::Device& d : devices())
    {
        const Mat src = randomImage(Size(320, 240), CV_8UC3);
        const Rect r(17, 9, 200, 150);
        Mat expected;

        // an isolated region is the whole input; otherwise the CPU reads its parent beyond its edges
        const UMat whole = src.upload(d);
        for (int isolated : { (int)BORDER_ISOLATED, 0 })
        {
            UMat dst;
            cv::GaussianBlur(whole(r), dst, Size(7, 7), 0, 0, BORDER_REFLECT_101 | isolated);
            EXPECT_EQ(d, accel::getDevice(dst));
            EXPECT_EQ(isolated != 0, writtenByDevice(dst));
            cv::GaussianBlur(src(r), expected, Size(7, 7), 0, 0, BORDER_REFLECT_101 | isolated);
            EXPECT_EQ(0, cvtest::norm(expected, toHost(dst), NORM_INF)) << d.name() << " isolated " << isolated;
        }

        // the output a region of another image: written through its parent's step, the rest left alone
        UMat canvas = Mat(src.size(), src.type(), Scalar::all(7)).upload(d), out = canvas(r);
        cv::GaussianBlur(whole(r), out, Size(7, 7), 0, 0, BORDER_REFLECT_101 | BORDER_ISOLATED);
        EXPECT_TRUE(writtenByDevice(canvas));
        Mat expectedCanvas(src.size(), src.type(), Scalar::all(7));
        cv::GaussianBlur(src(r), expectedCanvas(r), Size(7, 7), 0, 0, BORDER_REFLECT_101 | BORDER_ISOLATED);
        EXPECT_EQ(0, cvtest::norm(expectedCanvas, toHost(canvas), NORM_INF)) << d.name() << " into a region";

        // a region of the input's own buffer: two passes, which let the output overlap the input
        UMat shared = src.upload(d), inside = shared(r);
        cv::GaussianBlur(shared(r + Point(3, 2)), inside, Size(5, 5), 0, 0, BORDER_REFLECT_101 | BORDER_ISOLATED);
        EXPECT_TRUE(writtenByDevice(shared));
        Mat expectedShared = src.clone(), shifted;
        cv::GaussianBlur(src(r + Point(3, 2)), shifted, Size(5, 5), 0, 0, BORDER_REFLECT_101 | BORDER_ISOLATED);
        shifted.copyTo(expectedShared(r));
        EXPECT_EQ(0, cvtest::norm(expectedShared, toHost(shared), NORM_INF)) << d.name() << " overlapping region";
    }
}

/* The GPU computes coordinates as the CPU's SIMD body does, but the CPU's scalar tail, IPP and
   compilers that fuse y*M1 + M2 round them differently: a coordinate one ulp away moves a linear
   result a little and may flip a nearest one. */
double warpMismatches(const Mat& expected, const Mat& actual)
{
    const int depth = expected.depth();
    Mat diff;
    absdiff(expected, actual, diff);
    diff = diff.reshape(1);
    return (double)countNonZero(diff > (depth == CV_8U ? 1 : depth == CV_16U ? 8 : 0.05)) / diff.total();
}

TEST(Imgproc_Accel, warpAffine_matches_cpu)
{
    const int types[] = { CV_8UC1, CV_8UC3, CV_8UC4, CV_16UC1, CV_16UC4, CV_32FC1, CV_32FC3 };
    const int inters[] = { INTER_NEAREST, INTER_LINEAR, INTER_AREA };
    const int borders[] = { BORDER_CONSTANT, BORDER_REPLICATE, BORDER_REFLECT, BORDER_WRAP, BORDER_REFLECT_101 };
    const Size ssize(641, 481), dsize(500, 401);
    Mat M = getRotationMatrix2D(Point2f(320.f, 240.f), 33., 0.83);
    M.at<double>(0, 2) += 41.5;
    M.at<double>(1, 2) -= 23.25;
    for (const accel::Device& d : devices())
        for (int type : types)
        {
            const Mat src = randomImage(ssize, type);
            const UMat u = src.upload(d);
            for (int inter : inters)
                for (int border : borders)
                    for (int inverse : { 0, (int)WARP_INVERSE_MAP })
                    {
                        const Scalar bval(10, 50, 100, 200);
                        UMat dst;
                        cv::warpAffine(u, dst, M, dsize, inter | inverse, border, bval);
                        EXPECT_EQ(d, accel::getDevice(dst));
                        EXPECT_TRUE(writtenByDevice(dst));
                        Mat expected, actual = toHost(dst);
                        cv::warpAffine(src, expected, M, dsize, inter | inverse, border, bval);
                        EXPECT_LE(warpMismatches(expected, actual), 1e-3)
                            << d.name() << " " << typeToString(type) << " inter " << inter << " border " << border
                            << " inverse " << inverse;
                    }
        }
}

TEST(Imgproc_Accel, warpAffine_every_type)
{
    const int types[] = { CV_8UC1, CV_8UC3, CV_8UC4, CV_16UC1, CV_16UC3, CV_16UC4, CV_32FC1, CV_32FC3, CV_32FC4 };
    const Size size(203, 131);
    const Mat M = getRotationMatrix2D(Point2f(100.f, 65.f), 25., 0.9);
    for (const accel::Device& d : devices())
        for (int type : types)
            for (int inter : { INTER_NEAREST, INTER_LINEAR })
            {
                const Mat src = randomImage(size, type);
                UMat dst;
                cv::warpAffine(src.upload(d), dst, M, size, inter, BORDER_REFLECT);
                EXPECT_TRUE(writtenByDevice(dst));
                Mat expected;
                cv::warpAffine(src, expected, M, size, inter, BORDER_REFLECT);
                EXPECT_LE(warpMismatches(expected, toHost(dst)), 1e-3)
                    << d.name() << " " << typeToString(type) << " inter " << inter;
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
        const Mat kx(Vec<uint16_t, 5>(16, 64, 96, 64, 16));
        const Mat ky(Vec<uint16_t, 3>(64, 128, 64));
        const Mat M = getRotationMatrix2D(Point2f(48.f, 64.f), 30., 0.9);
        Mat inverse;
        invertAffineTransform(M, inverse);
        UMat input = src.upload(d), inPlace = src.upload(d), blurred, warped;
        blurred.createOn(d, src.size(), src.type());
        warped.createOn(d, src.size(), src.type());
        ASSERT_TRUE(ops->gaussianBlur(input, blurred, kx, ky, BORDER_REFLECT_101, d.threadStream())) << d.name();
        ASSERT_TRUE(ops->gaussianBlur(inPlace, inPlace, kx, ky, BORDER_REFLECT_101, d.threadStream())) << d.name();
        ASSERT_TRUE(ops->warpAffine(input, warped, inverse.ptr<double>(), INTER_LINEAR, BORDER_CONSTANT, Scalar(), d.threadStream()))
            << d.name();
        accel::synchronize(d);
        Mat blurredOnCpu, warpedOnCpu;
        cv::GaussianBlur(src, blurredOnCpu, Size(5, 3), 0, 0, BORDER_REFLECT_101);
        cv::warpAffine(src, warpedOnCpu, M, src.size(), INTER_LINEAR, BORDER_CONSTANT);
        EXPECT_EQ(0, cvtest::norm(blurredOnCpu, toHost(blurred), NORM_INF)) << d.name();
        EXPECT_EQ(0, cvtest::norm(blurredOnCpu, toHost(inPlace), NORM_INF)) << d.name();
        EXPECT_LE(warpMismatches(warpedOnCpu, toHost(warped)), 1e-3) << d.name();
    }
}

TEST(Imgproc_Accel, tall_images)
{
    // taller than one launch covers without its loop over y: 65535 tiles of 64 rows, 65535 blocks of 8 rows
    for (const accel::Device& d : devices())
    {
        expectBlurMatchesCpu(d, randomImage(Size(3, 65535 * 64 + 13), CV_8UC1), Size(3, 5), 0, 0, BORDER_REFLECT_101);
        const Mat src = randomImage(Size(3, 65535 * 8 + 13), CV_8UC1);
        const double shift[] = { 1, 0, 0.25, 0, 1, -0.5 };
        const Mat M(2, 3, CV_64F, (void*)shift);
        UMat dst;
        cv::warpAffine(src.upload(d), dst, M, src.size(), INTER_LINEAR, BORDER_REFLECT);
        EXPECT_TRUE(writtenByDevice(dst));
        Mat expected;
        cv::warpAffine(src, expected, M, src.size(), INTER_LINEAR, BORDER_REFLECT);
        EXPECT_LE(warpMismatches(expected, toHost(dst)), 1e-3) << d.name();
    }
}

//! blurs and warps images on @p d and counts the results unlike the CPU's, or that fail, in @p mismatches
void blurAndWarpOnDevice(accel::Device d, std::atomic<int>* mismatches)
{
    const Mat M = getRotationMatrix2D(Point2f(60.f, 50.f), 15., 0.95);
    for (int i = 0; i < 20; i++)
    {
        try
        {
            const Mat src = randomImage(Size(127 + i, 101), i % 2 ? CV_8UC3 : CV_32FC1);
            UMat blurred, warped, inPlace = src.upload(d);
            cv::GaussianBlur(src.upload(d), blurred, Size(5, 5), 0);
            cv::GaussianBlur(inPlace, inPlace, Size(5, 5), 0);
            cv::warpAffine(src.upload(d), warped, M, src.size());
            Mat blurredOnCpu, warpedOnCpu;
            cv::GaussianBlur(src, blurredOnCpu, Size(5, 5), 0);
            cv::warpAffine(src, warpedOnCpu, M, src.size());
            if (cvtest::norm(blurredOnCpu, toHost(blurred), NORM_INF) > blurTolerance(src.depth()) ||
                cvtest::norm(blurredOnCpu, toHost(inPlace), NORM_INF) > blurTolerance(src.depth()) ||
                warpMismatches(warpedOnCpu, toHost(warped)) > 1e-3)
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
            threads.push_back(std::thread(blurAndWarpOnDevice, d, &mismatches));
        for (size_t t = 0; t < threads.size(); t++)
            threads[t].join();
        EXPECT_EQ(0, mismatches.load()) << d.name();
    }
}

TEST(Imgproc_Accel, warpAffine_in_place_to_a_new_size)
{
    const Mat M = getRotationMatrix2D(Point2f(100.f, 80.f), -20., 1.1);
    const Size dsize(120, 90);
    for (const accel::Device& d : devices())
    {
        const Mat src = randomImage(Size(200, 160), CV_8UC3);
        Mat expected;
        cv::warpAffine(src, expected, M, dsize);
        UMat u = src.upload(d);
        cv::warpAffine(u, u, M, dsize);
        EXPECT_EQ(d, accel::getDevice(u));
        EXPECT_TRUE(writtenByDevice(u));
        EXPECT_LE(warpMismatches(expected, toHost(u)), 1e-3) << d.name();
    }
}

TEST(Imgproc_Accel, warpAffine_in_place_region_and_fallbacks)
{
    const Mat M = getRotationMatrix2D(Point2f(100.f, 80.f), -20., 1.1);
    for (const accel::Device& d : devices())
    {
        const Mat src = randomImage(Size(200, 160), CV_8UC3);
        Mat expected;
        cv::warpAffine(src, expected, M, src.size());

        UMat u = src.upload(d);
        cv::warpAffine(u, u, M, u.size());
        EXPECT_TRUE(writtenByDevice(u));
        EXPECT_LE(warpMismatches(expected, toHost(u)), 1e-3) << d.name() << " in place";

        // a region of an output on the device is written there
        UMat big = Mat(Mat::zeros(300, 400, CV_8UC3)).upload(d);
        cv::warpAffine(src.upload(d), big(Rect(50, 70, 200, 160)), M, src.size());
        Mat bigExpected = Mat::zeros(300, 400, CV_8UC3);
        expected.copyTo(bigExpected(Rect(50, 70, 200, 160)));
        EXPECT_LE(warpMismatches(bigExpected, toHost(big)), 1e-3) << d.name() << " region";

        Mat parent = randomImage(Size(220, 180), CV_8UC3);
        const Rect srcRect(3, 5, 200, 160), dstRect(11, 13, 197, 157);
        Mat parentExpected = parent.clone();
        cv::warpAffine(parent(srcRect), parentExpected(dstRect), M, dstRect.size());
        UMat parentOnDevice = parent.upload(d);
        cv::warpAffine(parentOnDevice(srcRect), parentOnDevice(dstRect), M, dstRect.size());
        EXPECT_TRUE(writtenByDevice(parentOnDevice));
        EXPECT_LE(warpMismatches(parentExpected, toHost(parentOnDevice)), 1e-3) << d.name() << " overlapping regions";

        // no kernel for cubic interpolation: the CPU runs it, the output is still on the device
        UMat cubic;
        cv::warpAffine(src.upload(d), cubic, M, src.size(), INTER_CUBIC);
        EXPECT_EQ(d, accel::getDevice(cubic));
        EXPECT_FALSE(writtenByDevice(cubic));
        cv::warpAffine(src, expected, M, src.size(), INTER_CUBIC);
        EXPECT_EQ(0, cvtest::norm(expected, toHost(cubic), NORM_INF)) << d.name() << " cubic";

        const Mat twoChannelSrc = randomImage(src.size(), CV_8UC2);
        UMat twoChannelDst;
        cv::warpAffine(twoChannelSrc.upload(d), twoChannelDst, M, twoChannelSrc.size());
        EXPECT_EQ(d, accel::getDevice(twoChannelDst));
        EXPECT_FALSE(writtenByDevice(twoChannelDst));
        cv::warpAffine(twoChannelSrc, expected, M, twoChannelSrc.size());
        EXPECT_EQ(0, cvtest::norm(expected, toHost(twoChannelDst), NORM_INF)) << d.name() << " two channels";

        // BORDER_TRANSPARENT keeps what the output held, wherever it is
        Mat keep(src.size(), CV_8UC3, Scalar(1, 2, 3));
        UMat transparent;
        keep.copyTo(transparent);
        cv::warpAffine(src.upload(d), transparent, M, src.size(), INTER_LINEAR, BORDER_TRANSPARENT);
        cv::warpAffine(src, keep, M, src.size(), INTER_LINEAR, BORDER_TRANSPARENT);
        EXPECT_EQ(0, cvtest::norm(keep, toHost(transparent), NORM_INF)) << d.name() << " transparent";
    }
}

/* The integer sums are the CPU's, and so is the division of 8-bit windows of up to 256 pixels. Other normalized
   integer windows are scaled in float, as the CPU's vector loops do, while its scalar tail scales in double, which
   can round a sum one apart. Floats sum in float where the CPU sums in double. Returns how far @p actual is beyond
   that, 0 when it matches. */
double boxError(const Mat& expected, const Mat& actual, Size ksize, bool normalize)
{
    if (expected.depth() == CV_32F)
        return std::max(cvtest::norm(expected, actual, NORM_INF | NORM_RELATIVE) - 1e-5, 0.);
    const int area = ksize.area();
    const double allowed = normalize && area > 1 && !(expected.depth() == CV_8U && area <= 256) ? 1 : 0;
    return std::max(cvtest::norm(expected, actual, NORM_INF) - allowed, 0.);
}

/* boxFilter of @p src on @p d matches the CPU's, out of place and in place, where the input is copied first */
void expectBoxMatchesCpu(const accel::Device& d, const Mat& src, int ddepth, Size ksize, Point anchor, bool normalize,
                         int border)
{
    Mat expected;
    cv::boxFilter(src, expected, ddepth, ksize, anchor, normalize, border);
    UMat u = src.upload(d), dst;
    cv::boxFilter(u, dst, ddepth, ksize, anchor, normalize, border);
    EXPECT_EQ(d, accel::getDevice(dst));
    EXPECT_TRUE(writtenByDevice(dst));
    EXPECT_EQ(0, boxError(expected, toHost(dst), ksize, normalize))
        << d.name() << " " << typeToString(src.type()) << " " << src.size() << " ksize " << ksize << " anchor "
        << anchor << " normalize " << normalize << " border " << border;
    cv::boxFilter(u, u, ddepth, ksize, anchor, normalize, border);
    EXPECT_TRUE(writtenByDevice(u));
    EXPECT_EQ(0, boxError(expected, toHost(u), ksize, normalize))
        << d.name() << " " << typeToString(src.type()) << " " << src.size() << " ksize " << ksize << " anchor "
        << anchor << " normalize " << normalize << " border " << border << " in place";
}

TEST(Imgproc_Accel, boxFilter_matches_cpu)
{
    // 16 x 16 is the largest window of 8-bit sums divided in fixed point, 17 x 17 the smallest scaled in float
    const int types[] = { CV_8UC1, CV_8UC3, CV_8UC4, CV_16UC1, CV_16UC2, CV_16SC1, CV_32FC1, CV_32FC3, CV_32FC4 };
    const Size ksizes[] = { Size(3, 3), Size(5, 5), Size(4, 6), Size(1, 9), Size(17, 1), Size(16, 16), Size(17, 17),
                            Size(31, 31) };
    for (const accel::Device& d : devices())
        for (int type : types)
        {
            const Mat src = randomImage(Size(641, 361), type);
            for (Size ksize : ksizes)
                for (int border : BLUR_BORDERS)
                    for (bool normalize : { true, false })
                        expectBoxMatchesCpu(d, src, -1, ksize, Point(-1, -1), normalize, border);
        }
}

TEST(Imgproc_Accel, boxFilter_every_type_and_anchor)
{
    const Point anchors[] = { Point(-1, -1), Point(0, 0), Point(4, 6), Point(1, 5) };
    for (const accel::Device& d : devices())
        for (int depth : { CV_8U, CV_16U, CV_16S, CV_32F })
            for (int cn = 1; cn <= 4; cn++)
            {
                const Mat src = randomImage(Size(203, 131), CV_MAKETYPE(depth, cn));
                for (Point anchor : anchors)
                    for (int border : { BORDER_CONSTANT, BORDER_REFLECT_101 })
                        expectBoxMatchesCpu(d, src, -1, Size(5, 7), anchor, true, border);
            }
}

TEST(Imgproc_Accel, boxFilter_16bit_window_limits)
{
    // The replicated border keeps every window at the same extreme while the kernel slides down rows.
    const struct { int type; int value; Size window; } cases[] = {
        { CV_16SC1, std::numeric_limits<short>::min(), Size(256, 256) },
        { CV_16UC1, std::numeric_limits<ushort>::max(), Size(256, 128) },
    };
    for (const accel::Device& d : devices())
        for (const auto& c : cases)
        {
            const Mat src(Size(17, 19), c.type, Scalar(c.value));
            const UMat input = src.upload(d);
            UMat dst;
            dst.createOn(d, src.size(), src.type());
            accel::ImgprocOps* ops = d.ops<accel::ImgprocOps>("imgproc");
            ASSERT_TRUE(ops->boxFilter(input, dst, c.window, Point(-1, -1), true, BORDER_REPLICATE, d.threadStream()))
                << d.name() << " " << typeToString(c.type);
            EXPECT_EQ(0, cvtest::norm(src, toHost(dst), NORM_INF)) << d.name() << " " << typeToString(c.type);
        }
}

TEST(Imgproc_Accel, boxFilter_images_smaller_than_the_window)
{
    const Size sizes[] = { Size(1, 1), Size(7, 1), Size(1, 7), Size(3, 2), Size(2, 5) };
    for (const accel::Device& d : devices())
        for (int type : { CV_8UC1, CV_16SC3, CV_32FC1 })
            for (Size sz : sizes)
                for (int border : BLUR_BORDERS)
                    for (int isolated : { 0, (int)BORDER_ISOLATED })
                        expectBoxMatchesCpu(d, randomImage(sz, type), -1, Size(5, 7), Point(-1, -1), true,
                                            border | isolated);
}

TEST(Imgproc_Accel, blur_runs_on_the_device)
{
    for (const accel::Device& d : devices())
    {
        const Mat src = randomImage(Size(320, 240), CV_8UC3);
        UMat dst;
        cv::blur(src.upload(d), dst, Size(9, 9));
        EXPECT_TRUE(writtenByDevice(dst));
        Mat expected;
        cv::blur(src, expected, Size(9, 9));
        EXPECT_EQ(0, cvtest::norm(expected, toHost(dst), NORM_INF)) << d.name();
    }
}

TEST(Imgproc_Accel, boxFilter_fallbacks)
{
    for (const accel::Device& d : devices())
    {
        const Mat src = randomImage(Size(160, 120), CV_8UC1);
        const UMat u = src.upload(d);
        Mat expected;

        // another output depth: the CPU runs it, the output is still on the device
        UMat other;
        cv::boxFilter(u, other, CV_32F, Size(5, 5));
        EXPECT_EQ(d, accel::getDevice(other));
        EXPECT_FALSE(writtenByDevice(other));
        cv::boxFilter(src, expected, CV_32F, Size(5, 5));
        EXPECT_EQ(0, cvtest::norm(expected, toHost(other), NORM_INF)) << d.name() << " CV_8U to CV_32F";

        // This tile needs 332 KiB of shared memory per block.
        const Mat wide = randomImage(Size(32, 24), CV_32FC4);
        const Size tallWindow(3, 601);
        UMat tall;
        cv::boxFilter(wide.upload(d), tall, -1, tallWindow);
        EXPECT_FALSE(writtenByDevice(tall));
        cv::boxFilter(wide, expected, -1, tallWindow);
        EXPECT_EQ(0, cvtest::norm(expected, toHost(tall), NORM_INF)) << d.name() << " tall window";

        UMat invalid;
        EXPECT_THROW(cv::boxFilter(u, invalid, -1, Size(5, 5), Point(-1, -1), true, -1), cv::Exception)
            << d.name();
    }
}

TEST(Imgproc_Accel, boxFilter_regions)
{
    for (const accel::Device& d : devices())
    {
        const Mat src = randomImage(Size(320, 240), CV_8UC3);
        const Rect r(17, 9, 200, 150);
        Mat expected;

        // an isolated region is the whole input; otherwise the CPU reads its parent beyond its edges
        const UMat whole = src.upload(d);
        for (int isolated : { (int)BORDER_ISOLATED, 0 })
        {
            UMat dst;
            cv::boxFilter(whole(r), dst, -1, Size(7, 7), Point(-1, -1), true, BORDER_REFLECT_101 | isolated);
            EXPECT_EQ(d, accel::getDevice(dst));
            EXPECT_EQ(isolated != 0, writtenByDevice(dst));
            cv::boxFilter(src(r), expected, -1, Size(7, 7), Point(-1, -1), true, BORDER_REFLECT_101 | isolated);
            EXPECT_EQ(0, cvtest::norm(expected, toHost(dst), NORM_INF)) << d.name() << " isolated " << isolated;
        }

        // the output a region of another image: written through its parent's step, the rest left alone
        UMat canvas = Mat(src.size(), src.type(), Scalar::all(7)).upload(d), out = canvas(r);
        cv::boxFilter(whole(r), out, -1, Size(7, 7), Point(-1, -1), true, BORDER_REFLECT_101 | BORDER_ISOLATED);
        EXPECT_TRUE(writtenByDevice(canvas));
        Mat expectedCanvas(src.size(), src.type(), Scalar::all(7));
        cv::boxFilter(src(r), expectedCanvas(r), -1, Size(7, 7), Point(-1, -1), true,
                      BORDER_REFLECT_101 | BORDER_ISOLATED);
        EXPECT_EQ(0, cvtest::norm(expectedCanvas, toHost(canvas), NORM_INF)) << d.name() << " into a region";

        // a region of the input's own buffer, overlapping it: filtered from a copy of the input
        UMat shared = src.upload(d), inside = shared(r);
        cv::boxFilter(shared(r + Point(3, 2)), inside, -1, Size(5, 5), Point(-1, -1), true,
                      BORDER_REFLECT_101 | BORDER_ISOLATED);
        EXPECT_TRUE(writtenByDevice(shared));
        Mat expectedShared = src.clone(), shifted;
        cv::boxFilter(src(r + Point(3, 2)), shifted, -1, Size(5, 5), Point(-1, -1), true,
                      BORDER_REFLECT_101 | BORDER_ISOLATED);
        shifted.copyTo(expectedShared(r));
        EXPECT_EQ(0, cvtest::norm(expectedShared, toHost(shared), NORM_INF)) << d.name() << " overlapping region";
    }
}

//! the CPU's own bilateralFilter, as the kernels follow it; IPP's, which the CPU may run instead, rounds differently
Mat bilateralOnCpu(const Mat& src, int d, double sigmaColor, double sigmaSpace, int border)
{
    const bool useIPP = cv::ipp::useIPP();
    cv::ipp::setUseIPP(false);
    Mat dst;
    cv::bilateralFilter(src, dst, d, sigmaColor, sigmaSpace, border);
    cv::ipp::setUseIPP(useIPP);
    return dst;
}

/* CV_8U sums in the CPU's order with an fma per weighted value, as its vector loop does; its scalar tail and its
   reordered 5 x 5 loop round some sums apart, and its color table may differ in the last bit of a weight, so a
   rounded result may be one apart. CV_32F computes the color weight the CPU interpolates in a table. Pixels that are
   NaN must be NaN in both. */
::testing::AssertionResult bilateralMatches(const Mat& expected, const Mat& actual)
{
    Mat e = expected.clone(), a = actual.clone();
    if (e.depth() == CV_32F)
    {
        Mat nanE, nanA;
        cv::compare(e, e, nanE, CMP_NE);
        cv::compare(a, a, nanA, CMP_NE);
        if (cvtest::norm(nanE, nanA, NORM_INF) != 0)
            return ::testing::AssertionFailure() << "NaN at other pixels";
        patchNaNs(e, 0);
        patchNaNs(a, 0);
        const double err = cvtest::norm(e, a, NORM_INF | NORM_RELATIVE);
        if (err > 1e-4)
            return ::testing::AssertionFailure() << "relative error " << err;
        return ::testing::AssertionSuccess();
    }
    Mat diff;
    absdiff(e, a, diff);
    diff = diff.reshape(1);
    const double maxDiff = cvtest::norm(diff, NORM_INF);
    const int apart = countNonZero(diff);
    if (maxDiff > 1 || apart > std::max(2., 1e-3 * diff.total()))
        return ::testing::AssertionFailure() << "max difference " << maxDiff << ", " << apart << " of " << diff.total()
                                             << " values apart";
    return ::testing::AssertionSuccess();
}

void expectBilateralMatchesCpu(const accel::Device& d, const Mat& src, int diameter, double sigmaColor,
                               double sigmaSpace, int border)
{
    const Mat expected = bilateralOnCpu(src, diameter, sigmaColor, sigmaSpace, border);
    UMat dst;
    cv::bilateralFilter(src.upload(d), dst, diameter, sigmaColor, sigmaSpace, border);
    EXPECT_EQ(d, accel::getDevice(dst));
    EXPECT_TRUE(writtenByDevice(dst));
    EXPECT_TRUE(bilateralMatches(expected, toHost(dst)))
        << d.name() << " " << typeToString(src.type()) << " " << src.size() << " d " << diameter << " sigmaColor "
        << sigmaColor << " sigmaSpace " << sigmaSpace << " border " << border;
}

TEST(Imgproc_Accel, bilateralFilter_matches_cpu)
{
    struct Case { int d; double sigmaColor, sigmaSpace; };
    // diameters 3 and 5 take the CPU's loops for 5 and 13 neighbours; -1 derives the radius from sigmaSpace
    const Case cases[] = { { 3, 30, 10 }, { 5, 30, 10 }, { 9, 75, 75 }, { -1, 20, 3 }, { 15, 10, 4 } };
    const int borders[] = { BORDER_CONSTANT, BORDER_REPLICATE, BORDER_REFLECT, BORDER_WRAP, BORDER_REFLECT_101 };
    for (const accel::Device& d : devices())
        for (int type : { CV_8UC1, CV_8UC3, CV_32FC1, CV_32FC3 })
        {
            const Mat src = randomImage(Size(321, 241), type);
            for (const Case& c : cases)
                for (int border : borders)
                    if (src.depth() != CV_32F || border != BORDER_CONSTANT)
                        expectBilateralMatchesCpu(d, src, c.d, c.sigmaColor, c.sigmaSpace, border);
        }
}

TEST(Imgproc_Accel, bilateralFilter_float_NaN_and_small_images)
{
    for (const accel::Device& d : devices())
    {
        for (int type : { CV_32FC1, CV_32FC3 })
        {
            Mat src = randomImage(Size(97, 61), type);
            const float nan = std::numeric_limits<float>::quiet_NaN();
            src.ptr<float>(30)[40 * src.channels()] = nan;
            src.ptr<float>(0)[0] = nan;
            src.ptr<float>(60)[96 * src.channels() + src.channels() - 1] = nan;
            expectBilateralMatchesCpu(d, src, 7, 40, 5, BORDER_REFLECT_101);
        }
        for (Size sz : { Size(1, 1), Size(7, 1), Size(1, 7), Size(3, 2) })
            for (int type : { CV_8UC1, CV_32FC3 })
                for (int border : BLUR_BORDERS)
                    if (CV_MAT_DEPTH(type) != CV_32F || border != BORDER_CONSTANT)
                        expectBilateralMatchesCpu(d, randomImage(sz, type), 5, 30, 10, border);
    }
}

TEST(Imgproc_Accel, bilateralFilter_identity_keeps_output_on_device)
{
    const double eps = 1e-6;
    for (const accel::Device& d : devices())
    {
        const Mat src = randomImage(Size(17, 19), CV_8UC3);
        const UMat input = src.upload(d);
        for (const auto& sigmas : { Vec2d(eps, 10), Vec2d(30, eps) })
        {
            UMat dst;
            cv::bilateralFilter(input, dst, 5, sigmas[0], sigmas[1]);
            EXPECT_EQ(d, accel::getDevice(dst)) << d.name() << " sigmas " << sigmas;
            EXPECT_EQ(0, cvtest::norm(src, toHost(dst), NORM_INF)) << d.name() << " sigmas " << sigmas;
        }
    }
}

TEST(Imgproc_Accel, bilateralFilter_float_constant_border_uses_cpu)
{
    const Mat flat(8, 8, CV_32FC1, Scalar(5));
    Mat narrowRange(8, 8, CV_32FC3);
    randu(narrowRange, Scalar::all(5), Scalar::all(6));
    for (const accel::Device& d : devices())
        for (const Mat& src : { flat, narrowRange })
        {
            Mat expected;
            UMat dst;
            cv::bilateralFilter(src, expected, 5, 50, 50, BORDER_CONSTANT);
            cv::bilateralFilter(src.upload(d), dst, 5, 50, 50, BORDER_CONSTANT);
            EXPECT_EQ(d, accel::getDevice(dst)) << d.name();
            EXPECT_FALSE(writtenByDevice(dst)) << d.name();
            EXPECT_EQ(0, cvtest::norm(expected, toHost(dst), NORM_INF)) << d.name();
        }
}

TEST(Imgproc_Accel, bilateralFilter_regions_and_fallbacks)
{
    for (const accel::Device& d : devices())
    {
        const Mat src = randomImage(Size(320, 240), CV_8UC3);
        const Rect r(17, 9, 200, 150);
        const UMat whole = src.upload(d);

        // an isolated region is the whole input; otherwise the CPU reads its parent beyond its edges
        for (int isolated : { (int)BORDER_ISOLATED, 0 })
        {
            UMat dst;
            cv::bilateralFilter(whole(r), dst, 5, 30, 10, BORDER_REFLECT_101 | isolated);
            EXPECT_EQ(d, accel::getDevice(dst));
            EXPECT_EQ(isolated != 0, writtenByDevice(dst));
            EXPECT_TRUE(bilateralMatches(bilateralOnCpu(src(r), 5, 30, 10, BORDER_REFLECT_101 | isolated),
                                         toHost(dst))) << d.name() << " isolated " << isolated;
        }

        // a region of the input's own buffer, overlapping it: filtered from a copy of the input
        UMat shared = src.upload(d), inside = shared(r);
        cv::bilateralFilter(shared(r + Point(3, 2)), inside, 5, 30, 10, BORDER_REFLECT_101 | BORDER_ISOLATED);
        EXPECT_TRUE(writtenByDevice(shared));
        Mat expectedShared = src.clone();
        bilateralOnCpu(src(r + Point(3, 2)), 5, 30, 10, BORDER_REFLECT_101 | BORDER_ISOLATED)
            .copyTo(expectedShared(r));
        EXPECT_TRUE(bilateralMatches(expectedShared, toHost(shared))) << d.name() << " overlapping region";

        // the output the input itself: the device leaves it to the CPU, which refuses it unless a HAL (IPP) takes it
        UMat inPlace = src.upload(d);
        Mat inPlaceOnCpu = src.clone();
        bool cpuThrew = false, deviceThrew = false;
        try { cv::bilateralFilter(inPlaceOnCpu, inPlaceOnCpu, 5, 30, 10); }
        catch (const cv::Exception&) { cpuThrew = true; }
        try { cv::bilateralFilter(inPlace, inPlace, 5, 30, 10); }
        catch (const cv::Exception&) { deviceThrew = true; }
        EXPECT_EQ(cpuThrew, deviceThrew) << d.name() << " in place";

        // Radius 260 needs about 265 KiB of shared memory per block for its weight tables.
        const Mat small = randomImage(Size(8, 6), CV_8UC1);
        const int diameter = 521;
        UMat far;
        cv::bilateralFilter(small.upload(d), far, diameter, 30, 100);
        EXPECT_EQ(d, accel::getDevice(far));
        EXPECT_FALSE(writtenByDevice(far));
        Mat expected;
        cv::bilateralFilter(small, expected, diameter, 30, 100);
        EXPECT_EQ(0, cvtest::norm(expected, toHost(far), NORM_INF)) << d.name() << " large radius";

        // types the CPU does not filter: it reports them
        UMat ushorts = randomImage(Size(40, 30), CV_16UC1).upload(d), out;
        EXPECT_THROW(cv::bilateralFilter(ushorts, out, 5, 30, 10), cv::Exception) << d.name();
        EXPECT_THROW(cv::bilateralFilter(whole, out, 5, 30, 10, -1), cv::Exception) << d.name();
    }
}

TEST(Imgproc_Accel, box_and_bilateral_kernels_are_launched)
{
    // The operations' own result is true only once their kernels are queued. The flags of a UMat cannot tell that from
    // a CPU fallback where the CPU addresses the device's memory in place.
    for (const accel::Device& d : devices())
    {
        accel::ImgprocOps* ops = d.ops<accel::ImgprocOps>("imgproc");
        ASSERT_TRUE(ops != 0) << d.name();
        const Mat src = randomImage(Size(97, 129), CV_8UC3);
        UMat input = src.upload(d), inPlace = src.upload(d), boxed, bilateral;
        boxed.createOn(d, src.size(), src.type());
        bilateral.createOn(d, src.size(), src.type());
        ASSERT_TRUE(ops->boxFilter(input, boxed, Size(5, 3), Point(-1, -1), true, BORDER_REFLECT_101,
                                   d.threadStream())) << d.name();
        ASSERT_TRUE(ops->boxFilter(inPlace, inPlace, Size(5, 3), Point(-1, -1), true, BORDER_REFLECT_101,
                                   d.threadStream())) << d.name();
        ASSERT_TRUE(ops->bilateralFilter(input, bilateral, 5, 30, 10, BORDER_REFLECT_101, d.threadStream()))
            << d.name();
        accel::synchronize(d);
        Mat boxedOnCpu;
        cv::boxFilter(src, boxedOnCpu, -1, Size(5, 3), Point(-1, -1), true, BORDER_REFLECT_101);
        EXPECT_EQ(0, cvtest::norm(boxedOnCpu, toHost(boxed), NORM_INF)) << d.name();
        EXPECT_EQ(0, cvtest::norm(boxedOnCpu, toHost(inPlace), NORM_INF)) << d.name();
        EXPECT_TRUE(bilateralMatches(bilateralOnCpu(src, 5, 30, 10, BORDER_REFLECT_101), toHost(bilateral)))
            << d.name();
    }
}

TEST(Imgproc_Accel, box_and_bilateral_tall_images)
{
    // taller than one launch covers without its loop over y: 65535 tiles of 64 rows, 65535 blocks of 8 rows
    for (const accel::Device& d : devices())
    {
        expectBoxMatchesCpu(d, randomImage(Size(3, 65535 * 64 + 13), CV_8UC1), -1, Size(3, 5), Point(-1, -1), true,
                            BORDER_REFLECT_101);
        expectBilateralMatchesCpu(d, randomImage(Size(3, 65535 * 8 + 13), CV_8UC1), 3, 30, 10, BORDER_REFLECT_101);
    }
}

//! filters images on @p d and counts the results unlike the CPU's, or that fail, in @p mismatches
void filterOnDevice(accel::Device d, std::atomic<int>* mismatches)
{
    for (int i = 0; i < 20; i++)
    {
        try
        {
            const Mat src = randomImage(Size(127 + i, 101), i % 2 ? CV_8UC3 : CV_32FC1);
            UMat boxed, inPlace = src.upload(d), bilateral;
            cv::boxFilter(src.upload(d), boxed, -1, Size(5, 5));
            cv::boxFilter(inPlace, inPlace, -1, Size(5, 5));
            cv::bilateralFilter(src.upload(d), bilateral, 5, 30, 10);
            Mat boxedOnCpu;
            cv::boxFilter(src, boxedOnCpu, -1, Size(5, 5));
            if (boxError(boxedOnCpu, toHost(boxed), Size(5, 5), true) != 0 ||
                boxError(boxedOnCpu, toHost(inPlace), Size(5, 5), true) != 0 ||
                !bilateralMatches(bilateralOnCpu(src, 5, 30, 10, BORDER_DEFAULT), toHost(bilateral)))
                (*mismatches)++;
        }
        catch (const cv::Exception&)
        {
            (*mismatches)++;
        }
    }
}

TEST(Imgproc_Accel, box_and_bilateral_concurrent_calls)
{
    for (const accel::Device& d : devices())
    {
        std::atomic<int> mismatches(0);
        std::vector<std::thread> threads;
        for (int t = 0; t < 4; t++)
            threads.push_back(std::thread(filterOnDevice, d, &mismatches));
        for (size_t t = 0; t < threads.size(); t++)
            threads[t].join();
        EXPECT_EQ(0, mismatches.load()) << d.name();
    }
}

//! the CPU's own resize, which the kernels follow; IPP, which the CPU runs for some types, rounds differently
Mat resizeOnCpu(const Mat& src, Size dsize, double fx, double fy, int interpolation)
{
    const bool useIPP = cv::ipp::useIPP();
    cv::ipp::setUseIPP(false);
    Mat dst;
    cv::resize(src, dst, dsize, fx, fy, interpolation);
    cv::ipp::setUseIPP(useIPP);
    return dst;
}

/* INTER_NEAREST copies, and CV_8U INTER_LINEAR and INTER_AREA are the CPU's integer arithmetic: those are exact. For
   the others the kernels take an fma per tap, which the CPU fuses only on an FMA baseline, and its scalar tails round
   differently again, so an integer result may be one apart and a float one a little. */
::testing::AssertionResult resizeMatches(const Mat& expected, const Mat& actual, int interpolation)
{
    if (expected.size() != actual.size() || expected.type() != actual.type())
        return ::testing::AssertionFailure() << "size or type differ";
    const int depth = expected.depth();
    if (depth == CV_32F)
    {
        const double err = cvtest::norm(expected, actual, NORM_INF | NORM_RELATIVE);
        if (err > 1e-5)
            return ::testing::AssertionFailure() << "relative error " << err;
        return ::testing::AssertionSuccess();
    }
    const double maxDiff = cvtest::norm(expected, actual, NORM_INF);
    const bool exact = interpolation == INTER_NEAREST ||
                       (depth == CV_8U && (interpolation == INTER_LINEAR || interpolation == INTER_AREA));
    if (maxDiff > (exact ? 0 : 1))
        return ::testing::AssertionFailure() << "max difference " << maxDiff;
    return ::testing::AssertionSuccess();
}

/* resize of @p src on @p d matches the CPU's own, and so does one whose output is the input itself */
void expectResizeMatchesCpu(const accel::Device& d, const Mat& src, Size dsize, double fx, double fy, int interpolation)
{
    const Mat expected = resizeOnCpu(src, dsize, fx, fy, interpolation);
    UMat u = src.upload(d), dst;
    cv::resize(u, dst, dsize, fx, fy, interpolation);
    EXPECT_EQ(d, accel::getDevice(dst));
    EXPECT_TRUE(writtenByDevice(dst));
    EXPECT_TRUE(resizeMatches(expected, toHost(dst), interpolation))
        << d.name() << " " << typeToString(src.type()) << " " << src.size() << " to " << expected.size() << " inter "
        << interpolation;
    cv::resize(u, u, dsize, fx, fy, interpolation);
    EXPECT_TRUE(writtenByDevice(u));
    EXPECT_TRUE(resizeMatches(expected, toHost(u), interpolation))
        << d.name() << " " << typeToString(src.type()) << " " << src.size() << " to " << expected.size() << " inter "
        << interpolation << " in place";
}

const int RESIZE_INTERS[] = { INTER_NEAREST, INTER_LINEAR, INTER_CUBIC, INTER_AREA };

TEST(Imgproc_Accel, resize_matches_cpu)
{
    // enlarging x and shrinking y, which INTER_AREA does with its own coordinates; enlarging twice, the CPU's own 8-bit
    // INTER_LINEAR kernel; shrinking by 2, 3 and 4, where INTER_AREA (and INTER_LINEAR at 2) averages blocks, the last
    // ones cut by the edge, and 4 x 4 is the CPU's own 8-bit kernel
    const struct { Size dsize; double f; } cases[] = { { Size(311, 97), 0 }, { Size(406, 262), 0 }, { Size(), 0.5 },
                                                       { Size(), 1. / 3 }, { Size(), 0.25 } };
    for (const accel::Device& d : devices())
        for (int depth : { CV_8U, CV_16U, CV_16S, CV_32F })
            for (int cn = 1; cn <= 4; cn++)
            {
                const Mat src = randomImage(Size(203, 131), CV_MAKETYPE(depth, cn));
                for (const auto& c : cases)
                    for (int inter : RESIZE_INTERS)
                        expectResizeMatchesCpu(d, src, c.dsize, c.f, c.f, inter);
            }
}

TEST(Imgproc_Accel, resize_small_images)
{
    const Size sizes[] = { Size(1, 1), Size(2, 1), Size(1, 3), Size(3, 2) };
    for (const accel::Device& d : devices())
        for (int type : { CV_8UC1, CV_16SC3, CV_32FC1 })
            for (Size ssize : sizes)
                for (int inter : RESIZE_INTERS)
                {
                    const Mat src = randomImage(ssize, type);
                    expectResizeMatchesCpu(d, src, Size(5, 4), 0, 0, inter);
                    if (inter != INTER_AREA)
                        expectResizeMatchesCpu(d, randomImage(Size(9, 7), type), ssize, 0, 0, inter);
                }
}

TEST(Imgproc_Accel, resize_regions_and_fallbacks)
{
    for (const accel::Device& d : devices())
    {
        const Mat src = randomImage(Size(320, 240), CV_8UC1);
        const Rect r(17, 9, 200, 150);
        const UMat whole = src.upload(d);

        // a region into a region of another image whose rows do not start on a 32-bit word, through both parents'
        // steps, the rest left alone: the separable kernel (101 columns keep INTER_LINEAR off the area kernel) then
        // stores pixel by pixel, and the area kernel always does
        for (int inter : { (int)INTER_LINEAR, (int)INTER_AREA })
        {
            const Rect o(1, 2, inter == INTER_AREA ? 100 : 101, 75);
            UMat canvas = Mat(src.size(), src.type(), Scalar::all(7)).upload(d), out = canvas(o);
            cv::resize(whole(r), out, o.size(), 0, 0, inter);
            EXPECT_TRUE(writtenByDevice(canvas));
            Mat expected(src.size(), src.type(), Scalar::all(7));
            resizeOnCpu(src(r), o.size(), 0, 0, inter).copyTo(expected(o));
            EXPECT_EQ(0, cvtest::norm(expected, toHost(canvas), NORM_INF)) << d.name() << " inter " << inter;
        }

        // a region of the input's own buffer: resized from a copy of the input
        UMat shared = src.upload(d), inside = shared(Rect(0, 0, 160, 120));
        cv::resize(shared(r), inside, inside.size(), 0, 0, INTER_LINEAR);
        EXPECT_TRUE(writtenByDevice(shared));
        Mat expectedShared = src.clone();
        resizeOnCpu(src(r), Size(160, 120), 0, 0, INTER_LINEAR).copyTo(expectedShared(Rect(0, 0, 160, 120)));
        EXPECT_EQ(0, cvtest::norm(expectedShared, toHost(shared), NORM_INF)) << d.name() << " overlapping region";

        // the same size: a copy on the device
        UMat same;
        cv::resize(whole, same, src.size(), 0, 0, INTER_CUBIC);
        EXPECT_EQ(d, accel::getDevice(same));
        EXPECT_EQ(0, cvtest::norm(src, toHost(same), NORM_INF)) << d.name() << " same size";

        // what the kernels leave to the CPU: the output is still on the device
        for (int inter : { (int)INTER_LANCZOS4, (int)INTER_LINEAR_EXACT, (int)INTER_NEAREST_EXACT, (int)INTER_AREA })
        {
            const Size dsize = inter == INTER_AREA ? Size(130, 100) : Size(130, 170);
            UMat cpu;
            cv::resize(whole, cpu, dsize, 0, 0, inter);
            EXPECT_EQ(d, accel::getDevice(cpu));
            EXPECT_FALSE(writtenByDevice(cpu)) << d.name() << " inter " << inter;
            Mat expected;
            cv::resize(src, expected, dsize, 0, 0, inter);
            EXPECT_EQ(0, cvtest::norm(expected, toHost(cpu), NORM_INF)) << d.name() << " inter " << inter;
        }
    }
}

TEST(Imgproc_Accel, resize_kernels_are_launched)
{
    // The operations' own result is true only once their kernels are queued. The flags of a UMat cannot tell that from
    // a CPU fallback where the CPU addresses the device's memory in place.
    for (const accel::Device& d : devices())
    {
        accel::ImgprocOps* ops = d.ops<accel::ImgprocOps>("imgproc");
        ASSERT_TRUE(ops != 0) << d.name();
        const Mat src = randomImage(Size(97, 129), CV_8UC3);
        UMat input = src.upload(d), linear, area;
        linear.createOn(d, Size(150, 70), src.type());
        area.createOn(d, Size(48, 64), src.type());
        ASSERT_TRUE(ops->resize(input, linear, 150. / 97, 70. / 129, INTER_LINEAR, d.threadStream())) << d.name();
        ASSERT_TRUE(ops->resize(input, area, 0.5, 0.5, INTER_AREA, d.threadStream())) << d.name();
        accel::synchronize(d);
        EXPECT_EQ(0, cvtest::norm(resizeOnCpu(src, Size(150, 70), 0, 0, INTER_LINEAR), toHost(linear), NORM_INF))
            << d.name();
        EXPECT_EQ(0, cvtest::norm(resizeOnCpu(src, Size(), 0.5, 0.5, INTER_AREA), toHost(area), NORM_INF))
            << d.name();
    }
}

TEST(Imgproc_Accel, resize_tall_images)
{
    // taller than one launch covers without its loop over y: 65535 blocks of 32 rows, 8 for the area kernel
    for (const accel::Device& d : devices())
    {
        const Mat src = randomImage(Size(5, 65535 * 16 + 13), CV_8UC1);
        expectResizeMatchesCpu(d, src, Size(3, 65535 * 32 + 31), 0, 0, INTER_LINEAR);
        expectResizeMatchesCpu(d, src, Size(9, 65535 * 32 + 31), 0, 0, INTER_NEAREST);
        expectResizeMatchesCpu(d, randomImage(Size(4, 65535 * 16 + 40), CV_8UC1), Size(), 0.5, 0.5, INTER_AREA);
    }
}

}} // namespace
