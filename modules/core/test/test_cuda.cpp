// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#if defined(HAVE_CUDA)

#include "test_precomp.hpp"
#include <cuda_runtime.h>
#include "opencv2/core/cuda.hpp"

namespace opencv_test { namespace {

TEST(CUDA_Stream, construct_cudaFlags)
{
    cv::cuda::Stream stream(cudaStreamNonBlocking);
    EXPECT_NE(stream.cudaPtr(), nullptr);
}

typedef testing::TestWithParam< tuple<perf::MatType, perf::MatType> > GpuMat;
TEST_P(GpuMat, convertTo)
{
    int sdepth = get<0>(GetParam());
    int ddepth = get<1>(GetParam());
    if (sdepth == CV_16F || sdepth == CV_Bool || sdepth == CV_16BF || (sdepth >= CV_8F_E4M3FN && sdepth <= CV_8F_E4M3FNUZ))
        throw SkipTestException("Unsupported src type");
    if (ddepth == CV_16F || ddepth == CV_Bool || ddepth == CV_16BF || (ddepth >= CV_8F_E4M3FN && ddepth <= CV_8F_E4M3FNUZ))
        throw SkipTestException("Unsupported dst type");

    Mat ref(16, 20, CV_8U), testMat;
    randu(ref, 0, 128);
    ref.convertTo(ref, sdepth);

    cv::cuda::GpuMat src, dst;
    src.upload(ref);
    EXPECT_EQ(sdepth, src.depth());
    src.convertTo(dst, ddepth);
    EXPECT_EQ(ddepth, dst.depth());
    dst.download(testMat);

    Mat expected;
    ref.convertTo(expected, ddepth);
    EXPECT_EQ(ddepth, testMat.depth());
    ASSERT_EQ(0, cvtest::norm(expected, testMat, NORM_INF));
}

TEST_P(GpuMat, convertToScale)
{
    int sdepth = get<0>(GetParam());
    int ddepth = get<1>(GetParam());
    if (sdepth == CV_16F || sdepth == CV_Bool || sdepth == CV_16BF || (sdepth >= CV_8F_E4M3FN && sdepth <= CV_8F_E4M3FNUZ))
        throw SkipTestException("Unsupported src type");
    if (ddepth == CV_16F || ddepth == CV_Bool || ddepth == CV_16BF || (ddepth >= CV_8F_E4M3FN && ddepth <= CV_8F_E4M3FNUZ))
        throw SkipTestException("Unsupported dst type");

    Mat ref(16, 20, CV_8U), testMat;
    randu(ref, 10, 50);
    ref.convertTo(ref, sdepth);

    cv::cuda::GpuMat src, dst;
    src.upload(ref);
    EXPECT_EQ(sdepth, src.depth());
    src.convertTo(dst, ddepth, 2, -1);
    EXPECT_EQ(ddepth, dst.depth());
    dst.download(testMat);

    Mat expected;
    ref.convertTo(expected, ddepth, 2, -1);
    EXPECT_EQ(ddepth, testMat.depth());
    ASSERT_EQ(0, cvtest::norm(expected, testMat, NORM_INF));
}

INSTANTIATE_TEST_CASE_P(/*nothing*/, GpuMat, testing::Combine(
    testing::Range(perf::MatType(CV_8U), perf::MatType(CV_DEPTH_CURR_MAX)),
    testing::Range(perf::MatType(CV_8U), perf::MatType(CV_DEPTH_CURR_MAX))
));

static void skipIfNoCudaDevice()
{
    if (cv::cuda::getCudaEnabledDeviceCount() <= 0)
        throw SkipTestException("No CUDA device available");
}

static UMat makeCudaUMat()
{
    UMat u;
    u.allocator = cv::cuda::getCudaAllocator();
    return u;
}

TEST(CUDA_GpuMat, UploadDownloadCudaUMat_Full)
{
    skipIfNoCudaDevice();

    const int types[] = { CV_8UC4, CV_32FC1 };
    for (int t : types)
    {
        SCOPED_TRACE(cv::format("type=%d", t));
        Mat src(48, 64, t);
        randu(src, 0, 100);

        UMat u = makeCudaUMat();
        src.copyTo(u);
        ASSERT_TRUE(u.u != nullptr);
        ASSERT_TRUE(u.u->handle != nullptr);
        EXPECT_TRUE(u.u->data == nullptr);

        // Sync upload
        cv::cuda::GpuMat gSync;
        gSync.upload(u);
        EXPECT_TRUE(u.u->data == nullptr);
        EXPECT_TRUE(u.u->hostCopyObsolete());

        Mat got;
        gSync.download(got);
        EXPECT_EQ(0.0, cvtest::norm(src, got, NORM_INF));

        // Async Stream upload
        cv::cuda::Stream stream(cudaStreamNonBlocking);
        cv::cuda::GpuMat gAsync;
        gAsync.upload(u, stream);
        stream.waitForCompletion();
        EXPECT_TRUE(u.u->data == nullptr);

        Mat gotAsync;
        gAsync.download(gotAsync);
        EXPECT_EQ(0.0, cvtest::norm(src, gotAsync, NORM_INF));

        // Symmetric sync download into fresh CUDA UMat
        UMat uDstSync = makeCudaUMat();
        gSync.download(uDstSync);
        ASSERT_TRUE(uDstSync.u != nullptr);
        EXPECT_TRUE(uDstSync.u->data == nullptr);
        EXPECT_TRUE(uDstSync.u->hostCopyObsolete());
        EXPECT_FALSE(uDstSync.u->deviceCopyObsolete());

        Mat gotDstSync;
        uDstSync.copyTo(gotDstSync);
        EXPECT_EQ(0.0, cvtest::norm(src, gotDstSync, NORM_INF));

        // Symmetric async Stream download into fresh CUDA UMat
        UMat uDstAsync = makeCudaUMat();
        gSync.download(uDstAsync, stream);
        stream.waitForCompletion();
        ASSERT_TRUE(uDstAsync.u != nullptr);
        EXPECT_TRUE(uDstAsync.u->data == nullptr);
        EXPECT_TRUE(uDstAsync.u->hostCopyObsolete());
        EXPECT_FALSE(uDstAsync.u->deviceCopyObsolete());

        Mat gotDstAsync;
        uDstAsync.copyTo(gotDstAsync);
        EXPECT_EQ(0.0, cvtest::norm(src, gotDstAsync, NORM_INF));
    }
}

TEST(CUDA_GpuMat, UploadDownloadCudaUMat_ROI)
{
    skipIfNoCudaDevice();

    Mat fullHost(80, 96, CV_32FC1);
    randu(fullHost, 0, 100);
    const Rect roi(11, 9, 43, 37);

    UMat uFull = makeCudaUMat();
    fullHost.copyTo(uFull);
    UMat uRoi = uFull(roi);
    ASSERT_GT(uRoi.offset, (size_t)0);
    ASSERT_FALSE(uRoi.isContinuous());
    EXPECT_TRUE(uFull.u->data == nullptr);

    // Sync ROI upload
    cv::cuda::GpuMat gSync;
    gSync.upload(uRoi);
    EXPECT_TRUE(uFull.u->data == nullptr);

    Mat gotSync;
    gSync.download(gotSync);
    EXPECT_EQ(0.0, cvtest::norm(fullHost(roi), gotSync, NORM_INF));

    // Async ROI upload
    cv::cuda::Stream stream(cudaStreamNonBlocking);
    cv::cuda::GpuMat gAsync;
    gAsync.upload(uRoi, stream);
    stream.waitForCompletion();
    EXPECT_TRUE(uFull.u->data == nullptr);

    Mat gotAsync;
    gAsync.download(gotAsync);
    EXPECT_EQ(0.0, cvtest::norm(fullHost(roi), gotAsync, NORM_INF));

    // Symmetric sync & async download into CUDA UMat ROI (preserving outside pixels)
    for (int useAsync = 0; useAsync < 2; ++useAsync)
    {
        SCOPED_TRACE(cv::format("async=%d", useAsync));
        Mat bgHost(80, 96, CV_32FC1, Scalar(-5.0f));
        UMat uDstParent = makeCudaUMat();
        bgHost.copyTo(uDstParent);
        EXPECT_TRUE(uDstParent.u->data == nullptr);

        UMat uDstRoi = uDstParent(roi);
        if (useAsync)
        {
            gSync.download(uDstRoi, stream);
            stream.waitForCompletion();
        }
        else
        {
            gSync.download(uDstRoi);
        }
        EXPECT_TRUE(uDstParent.u->data == nullptr);
        EXPECT_TRUE(uDstParent.u->hostCopyObsolete());
        EXPECT_FALSE(uDstParent.u->deviceCopyObsolete());

        Mat expected = bgHost.clone();
        fullHost(roi).copyTo(expected(roi));

        Mat gotParent;
        uDstParent.copyTo(gotParent);
        EXPECT_EQ(0.0, cvtest::norm(expected, gotParent, NORM_INF));
    }
}

TEST(CUDA_GpuMat, UploadDownloadCudaUMat_OneRowAnd1D)
{
    skipIfNoCudaDevice();
    cv::cuda::Stream stream(cudaStreamNonBlocking);

    // 1-row 2D CUDA UMat
    {
        Mat rowHost(1, 64, CV_32FC1);
        randu(rowHost, 0, 50);

        UMat uRow = makeCudaUMat();
        rowHost.copyTo(uRow);
        EXPECT_TRUE(uRow.u->data == nullptr);

        cv::cuda::GpuMat gSync, gAsync;
        gSync.upload(uRow);
        gAsync.upload(uRow, stream);
        stream.waitForCompletion();
        EXPECT_TRUE(uRow.u->data == nullptr);

        Mat gotSync, gotAsync;
        gSync.download(gotSync);
        gAsync.download(gotAsync);
        EXPECT_EQ(0.0, cvtest::norm(rowHost, gotSync, NORM_INF));
        EXPECT_EQ(0.0, cvtest::norm(rowHost, gotAsync, NORM_INF));

        UMat uDst = makeCudaUMat();
        gSync.download(uDst);
        EXPECT_TRUE(uDst.u->data == nullptr);
        Mat gotDst;
        uDst.copyTo(gotDst);
        EXPECT_EQ(0.0, cvtest::norm(rowHost, gotDst, NORM_INF));
    }

    // True 1D (dims == 1) CUDA UMat and 1D subrange (offset > 0)
    {
        const int sz1d[1] = { 64 };
        Mat host1d(1, sz1d, CV_32FC1);
        randu(host1d, 0, 50);

        UMat u1d = makeCudaUMat();
        host1d.copyTo(u1d);
        ASSERT_EQ(u1d.dims, 1);
        ASSERT_EQ(u1d.rows, 1);
        ASSERT_EQ(u1d.cols, 64);
        EXPECT_TRUE(u1d.u->data == nullptr);

        cv::cuda::GpuMat g1dSync, g1dAsync;
        g1dSync.upload(u1d);
        g1dAsync.upload(u1d, stream);
        stream.waitForCompletion();
        EXPECT_TRUE(u1d.u->data == nullptr);

        Mat refRow = host1d.reshape(1, 1);
        Mat gotSync, gotAsync;
        g1dSync.download(gotSync);
        g1dAsync.download(gotAsync);
        EXPECT_EQ(0.0, cvtest::norm(refRow, gotSync, NORM_INF));
        EXPECT_EQ(0.0, cvtest::norm(refRow, gotAsync, NORM_INF));

        // 1D subrange with non-zero offset
        Range r(12, 44);
        UMat uSub = u1d(&r);
        ASSERT_EQ(uSub.dims, 1);
        ASSERT_GT(uSub.offset, (size_t)0);
        cv::cuda::GpuMat gSub;
        gSub.upload(uSub);
        EXPECT_TRUE(u1d.u->data == nullptr);

        Mat gotSub;
        gSub.download(gotSub);
        EXPECT_EQ(0.0, cvtest::norm(refRow.colRange(12, 44), gotSub, NORM_INF));

        // Download into pre-allocated 1D (dims == 1) CUDA UMat: _dst.create(Size) yields a 2D (1 x N) UMat
        UMat uDst1dSync = makeCudaUMat();
        uDst1dSync.create(1, sz1d, CV_32FC1);
        ASSERT_EQ(uDst1dSync.dims, 1);
        ASSERT_TRUE(uDst1dSync.u->data == nullptr);
        g1dSync.download(uDst1dSync);
        EXPECT_EQ(2, uDst1dSync.dims);
        EXPECT_EQ(Size(64, 1), uDst1dSync.size());
        EXPECT_TRUE(uDst1dSync.u->data == nullptr);
        EXPECT_TRUE(uDst1dSync.u->hostCopyObsolete());
        EXPECT_FALSE(uDst1dSync.u->deviceCopyObsolete());
        Mat gotDst1dSync;
        uDst1dSync.copyTo(gotDst1dSync);
        EXPECT_EQ(0.0, cvtest::norm(refRow, gotDst1dSync, NORM_INF));

        UMat uDst1dAsync = makeCudaUMat();
        uDst1dAsync.create(1, sz1d, CV_32FC1);
        ASSERT_EQ(uDst1dAsync.dims, 1);
        ASSERT_TRUE(uDst1dAsync.u->data == nullptr);
        g1dSync.download(uDst1dAsync, stream);
        stream.waitForCompletion();
        EXPECT_EQ(2, uDst1dAsync.dims);
        EXPECT_EQ(Size(64, 1), uDst1dAsync.size());
        EXPECT_TRUE(uDst1dAsync.u->data == nullptr);
        EXPECT_TRUE(uDst1dAsync.u->hostCopyObsolete());
        EXPECT_FALSE(uDst1dAsync.u->deviceCopyObsolete());
        Mat gotDst1dAsync;
        uDst1dAsync.copyTo(gotDst1dAsync);
        EXPECT_EQ(0.0, cvtest::norm(refRow, gotDst1dAsync, NORM_INF));

        // 1D host Mat fallback (verifies mat.step pitch guard on rows == 1)
        cv::cuda::GpuMat gHost1dSync, gHost1dAsync;
        gHost1dSync.upload(host1d);
        gHost1dAsync.upload(host1d, stream);
        stream.waitForCompletion();

        Mat dstHost1dSync(1, sz1d, CV_32FC1, Scalar(0));
        Mat dstHost1dAsync(1, sz1d, CV_32FC1, Scalar(0));
        gHost1dSync.download(dstHost1dSync);
        gHost1dAsync.download(dstHost1dAsync, stream);
        stream.waitForCompletion();
        EXPECT_EQ(0.0, cvtest::norm(refRow, dstHost1dSync.reshape(1, 1), NORM_INF));
        EXPECT_EQ(0.0, cvtest::norm(refRow, dstHost1dAsync.reshape(1, 1), NORM_INF));
    }
}

TEST(CUDA_GpuMat, UploadCudaUMat_HostDirtyAndActiveMaps)
{
    skipIfNoCudaDevice();
    cv::cuda::Stream stream(cudaStreamNonBlocking);

    Mat initial(24, 32, CV_32FC1, Scalar(1.0f));
    UMat u = makeCudaUMat();
    initial.copyTo(u);

    // Live ACCESS_READ view: getMat() maps the data read-write, so upload takes the host path
    {
        Mat readView = u.getMat(ACCESS_READ);
        ASSERT_FALSE(readView.empty());

        cv::cuda::GpuMat gSync, gAsync;
        gSync.upload(u);
        gAsync.upload(u, stream);
        stream.waitForCompletion();

        Mat gotSync, gotAsync;
        gSync.download(gotSync);
        gAsync.download(gotAsync);
        EXPECT_EQ(0.0, cvtest::norm(initial, gotSync, NORM_INF));
        EXPECT_EQ(0.0, cvtest::norm(initial, gotAsync, NORM_INF));
    }

    // Active ACCESS_WRITE map: host-dirty (deviceCopyObsolete() == true) -> must fall back to host
    Mat updated(24, 32, CV_32FC1, Scalar(42.0f));
    {
        Mat writeView = u.getMat(ACCESS_WRITE);
        writeView.setTo(Scalar(42.0f));
        ASSERT_TRUE(u.u->deviceCopyObsolete());

        cv::cuda::GpuMat gSync, gAsync;
        gSync.upload(u);
        gAsync.upload(u, stream);
        stream.waitForCompletion();

        Mat gotSync, gotAsync;
        gSync.download(gotSync);
        gAsync.download(gotAsync);
        EXPECT_EQ(0.0, cvtest::norm(updated, gotSync, NORM_INF));
        EXPECT_EQ(0.0, cvtest::norm(updated, gotAsync, NORM_INF));
    }

    // After unmap: deviceCopyObsolete() is cleared and device holds updated values
    ASSERT_FALSE(u.u->deviceCopyObsolete());
    cv::cuda::GpuMat gAfter;
    gAfter.upload(u);
    Mat gotAfter;
    gAfter.download(gotAfter);
    EXPECT_EQ(0.0, cvtest::norm(updated, gotAfter, NORM_INF));
}

TEST(CUDA_GpuMat, UploadDownload_NonCudaUMat)
{
    skipIfNoCudaDevice();
    cv::cuda::Stream stream(cudaStreamNonBlocking);

    Mat src(32, 48, CV_8UC4);
    randu(src, 0, 255);

    UMat uStd;
    src.copyTo(uStd);
    ASSERT_TRUE(uStd.u->currAllocator != cv::cuda::getCudaAllocator());

    cv::cuda::GpuMat gSync, gAsync;
    gSync.upload(uStd);
    gAsync.upload(uStd, stream);
    stream.waitForCompletion();

    Mat gotSync, gotAsync;
    gSync.download(gotSync);
    gAsync.download(gotAsync);
    EXPECT_EQ(0.0, cvtest::norm(src, gotSync, NORM_INF));
    EXPECT_EQ(0.0, cvtest::norm(src, gotAsync, NORM_INF));

    UMat uDstSync, uDstAsync;
    gSync.download(uDstSync);
    gSync.download(uDstAsync, stream);
    stream.waitForCompletion();
    EXPECT_EQ(0.0, cvtest::norm(src, uDstSync.getMat(ACCESS_READ), NORM_INF));
    EXPECT_EQ(0.0, cvtest::norm(src, uDstAsync.getMat(ACCESS_READ), NORM_INF));
}

TEST(CUDA_GpuMat, UploadDownloadCudaUMat_SelfCopyAndPartialOverlap)
{
    skipIfNoCudaDevice();
    cv::cuda::Stream stream(cudaStreamNonBlocking);

    Mat src(16, 32, CV_32FC1);
    for (int r = 0; r < src.rows; ++r)
        for (int c = 0; c < src.cols; ++c)
            src.at<float>(r, c) = static_cast<float>(r * src.cols + c);

    // Exact self-copy no-op (upload and download, sync and stream)
    {
        UMat u = makeCudaUMat();
        src.copyTo(u);
        ASSERT_TRUE(u.u->data == nullptr);

        cv::cuda::GpuMat alias(u.rows, u.cols, u.type(), u.u->handle, u.step.p[0]);
        alias.upload(u);
        alias.upload(u, stream);
        alias.download(u);
        alias.download(u, stream);
        stream.waitForCompletion();
        EXPECT_TRUE(u.u->data == nullptr);

        Mat got;
        u.copyTo(got);
        EXPECT_EQ(0.0, cvtest::norm(src, got, NORM_INF));
    }

    // Partial byte-range overlap on upload (must fall back safely without UB)
    for (int useAsync = 0; useAsync < 2; ++useAsync)
    {
        SCOPED_TRACE(cv::format("upload overlap async=%d", useAsync));
        UMat u = makeCudaUMat();
        src.copyTo(u);

        const Rect leftRect(0, 0, 20, 16);
        const Rect rightRect(8, 0, 20, 16);
        UMat uLeft = u(leftRect);
        UMat uRight = u(rightRect);

        cv::cuda::GpuMat gpuRight(rightRect.height, rightRect.width, u.type(),
                                  static_cast<uchar*>(u.u->handle) + uRight.offset, u.step.p[0]);
        if (useAsync)
        {
            gpuRight.upload(uLeft, stream);
            stream.waitForCompletion();
        }
        else
        {
            gpuRight.upload(uLeft);
        }

        Mat gotRight;
        gpuRight.download(gotRight);
        EXPECT_EQ(0.0, cvtest::norm(src(leftRect), gotRight, NORM_INF));
    }

    // Partial byte-range overlap on download (must fall back safely without UB)
    for (int useAsync = 0; useAsync < 2; ++useAsync)
    {
        SCOPED_TRACE(cv::format("download overlap async=%d", useAsync));
        UMat u = makeCudaUMat();
        src.copyTo(u);

        const Rect leftRect(0, 0, 20, 16);
        const Rect rightRect(8, 0, 20, 16);
        UMat uLeft = u(leftRect);
        UMat uRight = u(rightRect);

        cv::cuda::GpuMat gpuLeft(leftRect.height, leftRect.width, u.type(),
                                 static_cast<uchar*>(u.u->handle) + uLeft.offset, u.step.p[0]);
        if (useAsync)
        {
            gpuLeft.download(uRight, stream);
            stream.waitForCompletion();
        }
        else
        {
            gpuLeft.download(uRight);
        }

        Mat expected = src.clone();
        src(leftRect).copyTo(expected(rightRect));
        Mat gotFull;
        u.copyTo(gotFull);
        EXPECT_EQ(0.0, cvtest::norm(expected, gotFull, NORM_INF));
    }
}

TEST(CUDA_GpuMat, DownloadCudaUMat_MapcountAndHostDirtyRoiGuards)
{
    skipIfNoCudaDevice();
    cv::cuda::Stream stream(cudaStreamNonBlocking);

    // 1. A live host view (refcount > 0) must see the downloaded data
    for (int useAsync = 0; useAsync < 2; ++useAsync)
    {
        SCOPED_TRACE(cv::format("activeView async=%d", useAsync));
        Mat initHost(24, 32, CV_32FC1, Scalar(1.0f));
        Mat newHost(24, 32, CV_32FC1, Scalar(17.0f));

        UMat uDst = makeCudaUMat();
        initHost.copyTo(uDst);

        cv::cuda::GpuMat gSrc;
        gSrc.upload(newHost);
        // host fallback below runs on a non-blocking stream without ordering after the pageable upload on stream 0
        cv::cuda::Stream::Null().waitForCompletion();

        {
            Mat activeView = uDst.getMat(ACCESS_READ);
            ASSERT_GT(uDst.u->refcount, 0);

            if (useAsync)
            {
                gSrc.download(uDst, stream);
                stream.waitForCompletion();
            }
            else
            {
                gSrc.download(uDst);
            }
            EXPECT_EQ(0.0, cvtest::norm(newHost, activeView, NORM_INF));
        }

        Mat got;
        uDst.copyTo(got);
        EXPECT_EQ(0.0, cvtest::norm(newHost, got, NORM_INF));
    }

    // 2. Host-dirty submatrix (deviceCopyObsolete() == true && isSubmatrix(), refcount == 0)
    //    must preserve host-dirty pixels outside the downloaded ROI
    for (int useAsync = 0; useAsync < 2; ++useAsync)
    {
        SCOPED_TRACE(cv::format("hostDirtyRoi async=%d", useAsync));
        Mat staleDev(32, 32, CV_32FC1, Scalar(1.0f));
        UMat uParent = makeCudaUMat();
        staleDev.copyTo(uParent);

        // Allocate host backing buffer, then release the view so refcount == 0
        {
            Mat tmp = uParent.getMat(ACCESS_READ);
            ASSERT_FALSE(tmp.empty());
        }
        ASSERT_EQ(uParent.u->refcount, 0);
        ASSERT_TRUE(uParent.u->data != nullptr);

        // Make host authoritative (5.0f) while device still holds stale 1.0f
        Mat hostBuf(uParent.rows, uParent.cols, uParent.type(), uParent.u->data, uParent.step.p[0]);
        hostBuf.setTo(Scalar(5.0f));
        uParent.u->markDeviceCopyObsolete(true);
        uParent.u->markHostCopyObsolete(false);

        const Rect patchRect(6, 8, 12, 10);
        Mat patchHost(patchRect.size(), CV_32FC1, Scalar(9.0f));
        cv::cuda::GpuMat gPatch;
        gPatch.upload(patchHost);
        // a pageable upload can still be in flight, and the non-blocking stream is not ordered after it
        cv::cuda::Stream::Null().waitForCompletion();

        UMat uRoi = uParent(patchRect);
        ASSERT_TRUE(uRoi.isSubmatrix());
        if (useAsync)
        {
            gPatch.download(uRoi, stream);
            stream.waitForCompletion();
        }
        else
        {
            gPatch.download(uRoi);
        }

        Mat expected(32, 32, CV_32FC1, Scalar(5.0f));
        patchHost.copyTo(expected(patchRect));

        Mat gotParent;
        uParent.copyTo(gotParent);
        EXPECT_EQ(0.0, cvtest::norm(expected, gotParent, NORM_INF));
    }
}

TEST(CUDA_GpuMat, DownloadCudaUMat_UserAllocatedAndMatGetUMat)
{
    skipIfNoCudaDevice();
    cv::cuda::Stream stream(cudaStreamNonBlocking);

    // USER_ALLOCATED / Mat::getUMat() destinations must write through to the backing host Mat
    for (int useAsync = 0; useAsync < 2; ++useAsync)
    {
        SCOPED_TRACE(cv::format("userAlloc async=%d", useAsync));
        Mat srcHost(24, 32, CV_32FC1);
        randu(srcHost, 10, 50);
        cv::cuda::GpuMat gSrc(srcHost);
        cv::cuda::Stream::Null().waitForCompletion();

        // Owned Mat::getUMat() (originalUMatData != nullptr && USER_ALLOCATED)
        Mat ownedHost(24, 32, CV_32FC1, Scalar(-1.0f));
        ownedHost.allocator = cv::cuda::getCudaAllocator();
        {
            UMat uView = ownedHost.getUMat(ACCESS_RW);
            ASSERT_EQ(cv::cuda::getCudaAllocator(), uView.u->currAllocator);
            ASSERT_EQ(0, uView.u->refcount);
            ASSERT_TRUE((uView.u->flags & UMatData::USER_ALLOCATED) != 0);
            ASSERT_NE(nullptr, uView.u->originalUMatData);
            if (useAsync)
            {
                gSrc.download(uView, stream);
                stream.waitForCompletion();
            }
            else
            {
                gSrc.download(uView);
            }
        }
        EXPECT_EQ(0.0, cvtest::norm(srcHost, ownedHost, NORM_INF));

        // External-buffer Mat::getUMat() (originalUMatData == nullptr && USER_ALLOCATED)
        std::vector<float> extBuf(24 * 32, -2.0f);
        Mat extHost(24, 32, CV_32FC1, extBuf.data());
        extHost.allocator = cv::cuda::getCudaAllocator();
        {
            UMat uView = extHost.getUMat(ACCESS_RW);
            ASSERT_EQ(cv::cuda::getCudaAllocator(), uView.u->currAllocator);
            ASSERT_EQ(0, uView.u->refcount);
            ASSERT_TRUE((uView.u->flags & UMatData::USER_ALLOCATED) != 0);
            ASSERT_EQ(nullptr, uView.u->originalUMatData);
            if (useAsync)
            {
                gSrc.download(uView, stream);
                stream.waitForCompletion();
            }
            else
            {
                gSrc.download(uView);
            }
        }
        EXPECT_EQ(0.0, cvtest::norm(srcHost, extHost, NORM_INF));
    }
}

TEST(CUDA_GpuMat, DownloadCudaUMat_HostDirtyPartialViews)
{
    skipIfNoCudaDevice();
    cv::cuda::Stream stream(cudaStreamNonBlocking);

    // Host-dirty full-width partial views (adjustROI does not set SUBMATRIX_FLAG)
    // must preserve host-dirty rows outside the downloaded slice, including when offset == 0
    for (int mode = 0; mode < 3; ++mode)
    {
        for (int useAsync = 0; useAsync < 2; ++useAsync)
        {
            Mat staleDev(32, 32, CV_32FC1, Scalar(1.0f));
            UMat uParent = makeCudaUMat();
            staleDev.copyTo(uParent);
            {
                Mat tmp = uParent.getMat(ACCESS_READ);
                ASSERT_FALSE(tmp.empty());
            }
            ASSERT_EQ(0, uParent.u->refcount);
            ASSERT_TRUE(uParent.u->data != nullptr);

            Mat hostBuf(uParent.rows, uParent.cols, uParent.type(), uParent.u->data, uParent.step.p[0]);
            hostBuf.setTo(Scalar(5.0f));
            uParent.u->markDeviceCopyObsolete(true);
            uParent.u->markHostCopyObsolete(false);

            const int startRow = (mode == 2) ? 0 : 8;
            const int endRow = (mode == 2) ? 12 : 20;
            UMat uSlice;
            if (mode == 0)
            {
                uSlice = uParent.rowRange(startRow, endRow);
                ASSERT_TRUE(uSlice.isSubmatrix());
            }
            else
            {
                uSlice = uParent;
                uSlice.adjustROI(-startRow, -(32 - endRow), 0, 0);
                ASSERT_FALSE(uSlice.isSubmatrix());
            }
            ASSERT_TRUE(uSlice.isContinuous());

            Mat patchHost(endRow - startRow, 32, CV_32FC1, Scalar(9.0f));
            cv::cuda::GpuMat gPatch(patchHost);
            cv::cuda::Stream::Null().waitForCompletion();

            if (useAsync)
            {
                gPatch.download(uSlice, stream);
                stream.waitForCompletion();
            }
            else
            {
                gPatch.download(uSlice);
            }

            Mat expected(32, 32, CV_32FC1, Scalar(5.0f));
            patchHost.copyTo(expected.rowRange(startRow, endRow));

            Mat gotParent;
            uParent.copyTo(gotParent);
            EXPECT_EQ(0.0, cvtest::norm(expected, gotParent, NORM_INF)) << "mode=" << mode << " async=" << useAsync;
        }
    }
}

TEST(CUDA_GpuMat, UploadDownloadCudaUMat_OverlapOneRow)
{
    skipIfNoCudaDevice();
    cv::cuda::Stream stream(cudaStreamNonBlocking);

    Mat src(1, 64, CV_32FC1);
    for (int c = 0; c < src.cols; ++c)
        src.at<float>(0, c) = static_cast<float>(c + 1);

    for (int useAsync = 0; useAsync < 2; ++useAsync)
    {
        SCOPED_TRACE(cv::format("overlapOneRow async=%d", useAsync));
        UMat u = makeCudaUMat();
        src.copyTo(u);

        UMat uLeft = u.colRange(0, 40);
        UMat uRight = u.colRange(16, 56);
        cv::cuda::GpuMat gpuRight(1, 40, CV_32FC1, static_cast<uchar*>(u.u->handle) + uRight.offset);
        if (useAsync)
        {
            gpuRight.upload(uLeft, stream);
            stream.waitForCompletion();
        }
        else
        {
            gpuRight.upload(uLeft);
        }

        Mat expected = src.clone();
        src.colRange(0, 40).copyTo(expected.colRange(16, 56));
        Mat got;
        u.copyTo(got);
        EXPECT_EQ(0.0, cvtest::norm(expected, got, NORM_INF));
    }
}

}} // namespace

#endif
