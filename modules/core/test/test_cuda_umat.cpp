// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#include "test_precomp.hpp"

#ifdef HAVE_CUDA

#include <cuda_runtime.h>
#include <opencv2/core/cuda.hpp>
#include <opencv2/core/ocl.hpp>

namespace opencv_test { namespace {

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

TEST(Core_CudaUMat, roundtrip_contiguous)
{
    skipIfNoCudaDevice();
    ASSERT_TRUE(cv::cuda::getCudaAllocator() != NULL);

    Mat src(64, 48, CV_32FC1);
    randu(src, 0, 1);

    UMat u = makeCudaUMat();
    src.copyTo(u);
    ASSERT_TRUE(u.u != NULL && u.u->handle != NULL);

    Mat dst;
    u.copyTo(dst);

    EXPECT_EQ(src.size(), dst.size());
    EXPECT_EQ(src.type(), dst.type());
    EXPECT_EQ(0.0, cvtest::norm(src, dst, NORM_INF));
}

TEST(Core_CudaUMat, roundtrip_multichannel)
{
    skipIfNoCudaDevice();

    Mat src(37, 53, CV_8UC3);
    randu(src, 0, 255);

    UMat u = makeCudaUMat();
    src.copyTo(u);

    Mat dst;
    u.copyTo(dst);
    EXPECT_EQ(0.0, cvtest::norm(src, dst, NORM_INF));
}

TEST(Core_CudaUMat, roundtrip_roi_source)
{
    skipIfNoCudaDevice();

    Mat full(100, 100, CV_32FC1);
    randu(full, 0, 1);
    Mat roi = full(Rect(10, 12, 50, 40));
    ASSERT_FALSE(roi.isContinuous());

    UMat u = makeCudaUMat();
    roi.copyTo(u);

    Mat dst;
    u.copyTo(dst);
    EXPECT_EQ(roi.size(), dst.size());
    EXPECT_EQ(0.0, cvtest::norm(roi, dst, NORM_INF));
}

TEST(Core_CudaUMat, download_into_roi)
{
    skipIfNoCudaDevice();

    Mat src(40, 50, CV_32FC1);
    randu(src, 0, 1);

    UMat u = makeCudaUMat();
    src.copyTo(u);

    Mat canvas(80, 90, CV_32FC1, Scalar(0));
    Mat dstRoi = canvas(Rect(5, 7, 50, 40));
    ASSERT_FALSE(dstRoi.isContinuous());
    u.copyTo(dstRoi);

    EXPECT_EQ(0.0, cvtest::norm(src, dstRoi, NORM_INF));
}

TEST(Core_CudaUMat, device_to_device_copy)
{
    skipIfNoCudaDevice();

    Mat src(70, 90, CV_32FC1);
    randu(src, 0, 1);

    UMat a = makeCudaUMat();
    src.copyTo(a);

    UMat b = makeCudaUMat();
    a.copyTo(b);

    Mat dst;
    b.copyTo(dst);
    EXPECT_EQ(0.0, cvtest::norm(src, dst, NORM_INF));
}

// Proves the allocator's handle is a real, kernel-usable CUDA buffer via GpuMat interop.
TEST(Core_CudaUMat, kernel_interop_via_gpumat)
{
    skipIfNoCudaDevice();

    Mat src(32, 40, CV_32FC1, Scalar(1.0f));

    UMat u = makeCudaUMat();
    src.copyTo(u);
    ASSERT_TRUE(u.u != NULL && u.u->handle != NULL);

    cv::cuda::GpuMat g(u.rows, u.cols, u.type(), u.u->handle,
                       (size_t)u.cols * CV_ELEM_SIZE(u.type()));

    Mat viaGpu;
    g.download(viaGpu);
    EXPECT_EQ(0.0, cvtest::norm(src, viaGpu, NORM_INF));

    g.setTo(Scalar(7.0f));
    u.u->markHostCopyObsolete(true);          // device was mutated behind UMat's back
    Mat afterKernel;
    u.copyTo(afterKernel);
    EXPECT_EQ(0.0, cvtest::norm(Mat(src.size(), src.type(), Scalar(7.0f)), afterKernel, NORM_INF));
}

// P1 gives a UMat storage on CUDA, not GPU execution. With OpenCL on, cv:: ops feed the
// CUDA pointer to the driver as a cl_mem and segfault; the tests below force OpenCL off so
// ops resolve through the host getMat() fallback, and pin why the OpenCL path is unusable.

struct NoOpenCL
{
    bool prev;
    NoOpenCL() : prev(cv::ocl::useOpenCL()) { cv::ocl::setUseOpenCL(false); }
    ~NoOpenCL() { cv::ocl::setUseOpenCL(prev); }
};

// A CUDA UMat fails the OpenCL kernel path's isCLBuffer precondition (carries the CUDA allocator).
TEST(Core_CudaUMat, is_not_opencl_buffer)
{
    skipIfNoCudaDevice();
    UMat u = makeCudaUMat();
    Mat(8, 8, CV_32FC1, Scalar(1)).copyTo(u);
    ASSERT_TRUE(u.u != NULL);
    EXPECT_EQ(cv::cuda::getCudaAllocator(), u.u->currAllocator);
#ifdef HAVE_OPENCL
    EXPECT_NE((MatAllocator*)cv::ocl::getOpenCLAllocator(), u.u->currAllocator);
#endif
}

TEST(Core_CudaUMat, op_arithmetic_host_fallback)
{
    skipIfNoCudaDevice();
    NoOpenCL guard;

    Mat a(50, 40, CV_32FC1), b(50, 40, CV_32FC1);
    randu(a, 0, 10); randu(b, 0, 10);

    UMat ua = makeCudaUMat(), ub = makeCudaUMat();
    a.copyTo(ua); b.copyTo(ub);

    UMat usum = makeCudaUMat(), udiff = makeCudaUMat(), uprod = makeCudaUMat();
    cv::add(ua, ub, usum);
    cv::subtract(ua, ub, udiff);
    cv::multiply(ua, ub, uprod);

    Mat sum, diff, prod;
    usum.copyTo(sum); udiff.copyTo(diff); uprod.copyTo(prod);
    EXPECT_LE(cvtest::norm(sum,  a + b,       NORM_INF), 1e-5);
    EXPECT_LE(cvtest::norm(diff, a - b,       NORM_INF), 1e-5);
    EXPECT_LE(cvtest::norm(prod, a.mul(b),    NORM_INF), 1e-4);
}

TEST(Core_CudaUMat, op_convertTo_host_fallback)
{
    skipIfNoCudaDevice();
    NoOpenCL guard;

    Mat a(30, 45, CV_32FC1);
    randu(a, 0, 100);

    UMat ua = makeCudaUMat();
    a.copyTo(ua);
    UMat u8 = makeCudaUMat();
    ua.convertTo(u8, CV_8U, 2.0, 1.0);

    Mat got, expected;
    u8.copyTo(got);
    a.convertTo(expected, CV_8U, 2.0, 1.0);
    EXPECT_EQ(0.0, cvtest::norm(got, expected, NORM_INF));
}

TEST(Core_CudaUMat, op_addWeighted_host_fallback)
{
    skipIfNoCudaDevice();
    NoOpenCL guard;

    Mat a(40, 40, CV_32FC1), b(40, 40, CV_32FC1);
    randu(a, 0, 5); randu(b, 0, 5);

    UMat ua = makeCudaUMat(), ub = makeCudaUMat();
    a.copyTo(ua); b.copyTo(ub);

    UMat ur = makeCudaUMat();
    cv::addWeighted(ua, 2.0, ub, 1.0, 0.0, ur);

    Mat got, expected;
    ur.copyTo(got);
    cv::addWeighted(a, 2.0, b, 1.0, 0.0, expected);
    EXPECT_LE(cvtest::norm(got, expected, NORM_INF), 1e-4);
}

#ifdef HAVE_OPENCL
// turns OpenCL on for one test and restores the previous state afterwards
struct WithOpenCL
{
    bool prev;
    WithOpenCL() : prev(cv::ocl::useOpenCL()) { cv::ocl::setUseOpenCL(true); }
    ~WithOpenCL() { cv::ocl::setUseOpenCL(prev); }
};

// with OpenCL on, the OpenCL kernel path declines CUDA UMats and the op finishes on the CPU
TEST(Core_CudaUMat, op_opencl_on_falls_back)
{
    skipIfNoCudaDevice();
    WithOpenCL guard;
    if (!cv::ocl::useOpenCL())
        throw SkipTestException("OpenCL is not available");

    Mat a(50, 40, CV_32FC1), b(50, 40, CV_32FC1);
    randu(a, 0, 10); randu(b, 0, 10);

    UMat ua = makeCudaUMat(), ub = makeCudaUMat(), usum = makeCudaUMat();
    a.copyTo(ua); b.copyTo(ub);
    cv::add(ua, ub, usum);

    Mat sum;
    usum.copyTo(sum);
    EXPECT_LE(cvtest::norm(sum, a + b, NORM_INF), 1e-5);
}

// device to device across allocators (CUDA -> OpenCL -> CUDA) goes through a host copy
TEST(Core_CudaUMat, copy_cuda_opencl_cuda)
{
    skipIfNoCudaDevice();
    WithOpenCL guard;
    if (!cv::ocl::useOpenCL())
        throw SkipTestException("OpenCL is not available");

    Mat src(30, 20, CV_32FC1);
    randu(src, 0, 10);

    UMat cu = makeCudaUMat(), cl, cu2 = makeCudaUMat();
    src.copyTo(cu);
    cu.copyTo(cl);
    EXPECT_EQ(cv::ocl::getOpenCLAllocator(), cl.u->currAllocator);
    cl.copyTo(cu2);

    Mat back;
    cu2.copyTo(back);
    EXPECT_EQ(0.0, cvtest::norm(src, back, NORM_INF));
}
#endif // HAVE_OPENCL


TEST(Core_CudaUMat, UploadDownloadCudaUMat_Full)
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

TEST(Core_CudaUMat, UploadDownloadCudaUMat_ROI)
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

TEST(Core_CudaUMat, UploadDownloadCudaUMat_OneRowAnd1D)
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

TEST(Core_CudaUMat, UploadCudaUMat_HostDirtyAndActiveMaps)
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

TEST(Core_CudaUMat, UploadDownload_NonCudaUMat)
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

TEST(Core_CudaUMat, UploadDownloadCudaUMat_SelfCopyAndPartialOverlap)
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

TEST(Core_CudaUMat, DownloadCudaUMat_MapcountAndHostDirtyRoiGuards)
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

TEST(Core_CudaUMat, DownloadCudaUMat_UserAllocatedAndMatGetUMat)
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

TEST(Core_CudaUMat, DownloadCudaUMat_HostDirtyPartialViews)
{
    skipIfNoCudaDevice();
    cv::cuda::Stream stream(cudaStreamNonBlocking);

    // Host-dirty full-width partial views (adjustROI does not set SUBMATRIX_FLAG)
    // must preserve host-dirty rows outside the downloaded slice, including when offset == 0
    for (int mode = 0; mode < 3; ++mode)
    {
        for (int useAsync = 0; useAsync < 2; ++useAsync)
        {
            SCOPED_TRACE(cv::format("mode=%d async=%d", mode, useAsync));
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

TEST(Core_CudaUMat, UploadDownloadCudaUMat_OverlapOneRow)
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

#endif // HAVE_CUDA
