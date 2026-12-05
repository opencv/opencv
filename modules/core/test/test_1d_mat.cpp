// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

// Regression tests: 1D Mats must stay 1D through output-producing operations.
// The defect class was confirmed by issues #30703/#30705/#30713/#30777 and the
// merged fix "core: keep 1D Mat 1D in cv::flip" (#30778); these tests extend
// the same contract to transpose, repeat and reduce on the 5.x branch.
#include "test_precomp.hpp"
#include "opencv2/core/ocl.hpp"

namespace opencv_test { namespace {

using namespace cv;

// Mat(1, &n, type) is a genuine 1D Mat (ndims == 1).
static Mat make1D(int n)
{
    Mat m(1, &n, CV_32F);
    for (int i = 0; i < n; i++)
        m.at<float>(i) = float(i + 1);
    return m;
}

static UMat make1DUMat(int n)
{
    UMat m(1, &n, CV_32F);
    Mat h = m.getMat(ACCESS_WRITE);
    for (int i = 0; i < n; i++)
        h.at<float>(i) = float(i + 1);
    return m;
}

TEST(Core_1DMat, transposeKeeps1D)
{
    Mat src = make1D(6);
    ASSERT_EQ(1, src.dims);

    Mat dst;
    cv::transpose(src, dst);
    EXPECT_EQ(1, dst.dims);
    EXPECT_EQ(size_t(6), dst.total());
    // Transposing a 1D array is the identity on data.
    for (int i = 0; i < 6; i++)
        EXPECT_EQ(float(i + 1), dst.at<float>(i));
}

TEST(Core_1DMat, transposeKeeps1DUMat)
{
    if (!cv::ocl::useOpenCL())
        throw SkipTestException("OpenCL is not available");

    UMat src = make1DUMat(6);
    ASSERT_EQ(1, src.dims);

    UMat dst;
    cv::transpose(src, dst);
    EXPECT_EQ(1, dst.dims);
    Mat h = dst.getMat(ACCESS_READ);
    EXPECT_EQ(size_t(6), h.total());
    for (int i = 0; i < 6; i++)
        EXPECT_EQ(float(i + 1), h.at<float>(i));
}

TEST(Core_1DMat, transposeEmptyKeeps1D)
{
    int zero = 0;
    Mat src(1, &zero, CV_32F);
    ASSERT_EQ(1, src.dims);
    ASSERT_TRUE(src.empty());

    Mat dst;
    cv::transpose(src, dst);
    EXPECT_EQ(1, dst.dims);
    EXPECT_EQ(size_t(0), dst.total());
}

TEST(Core_1DMat, repeatHorizontallyKeeps1D)
{
    Mat src = make1D(3);
    ASSERT_EQ(1, src.dims);

    Mat dst;
    cv::repeat(src, 1, 3, dst);
    EXPECT_EQ(1, dst.dims);
    EXPECT_EQ(size_t(9), dst.total());
    // nx concatenated copies of [1, 2, 3].
    const float expected[] = {1, 2, 3, 1, 2, 3, 1, 2, 3};
    for (int i = 0; i < 9; i++)
        EXPECT_EQ(expected[i], dst.at<float>(i)) << "at index " << i;
}

TEST(Core_1DMat, repeatVerticallyKeepsRows)
{
    Mat src = make1D(3);

    Mat dst;
    cv::repeat(src, 2, 3, dst);
    // ny > 1 introduces a second axis: two rows, each holding nx copies.
    EXPECT_EQ(2, dst.dims);
    EXPECT_EQ(2, dst.rows);
    EXPECT_EQ(9, dst.cols);
    const float expected[] = {1, 2, 3, 1, 2, 3, 1, 2, 3};
    for (int y = 0; y < 2; y++)
        for (int x = 0; x < 9; x++)
            EXPECT_EQ(expected[x], dst.at<float>(y, x)) << "at (" << y << ", " << x << ")";
}

TEST(Core_1DMat, reduceKeeps1D)
{
    Mat src = make1D(4);
    ASSERT_EQ(1, src.dims);

    Mat dst;
    cv::reduce(src, dst, 0, REDUCE_SUM, CV_32F);
    EXPECT_EQ(1, dst.dims);
    EXPECT_EQ(size_t(1), dst.total());
    EXPECT_EQ(10.f, dst.at<float>(0));
}

TEST(Core_1DMat, reduceKeeps1DUMat)
{
    if (!cv::ocl::useOpenCL())
        throw SkipTestException("OpenCL is not available");

    UMat src = make1DUMat(4);
    ASSERT_EQ(1, src.dims);

    UMat dst;
    cv::reduce(src, dst, 0, REDUCE_SUM, CV_32F);
    EXPECT_EQ(1, dst.dims);
    Mat h = dst.getMat(ACCESS_READ);
    EXPECT_EQ(size_t(1), h.total());
    EXPECT_EQ(10.f, h.at<float>(0));
}

TEST(Core_1DMat, reduceKeeps1DNonSum)
{
    Mat src = make1D(4);
    Mat dst;
    cv::reduce(src, dst, 0, REDUCE_MAX, CV_32F);
    EXPECT_EQ(1, dst.dims);
    EXPECT_EQ(4.f, dst.at<float>(0));
}

TEST(Core_1DMat, repeatMatches2DContentSemantics)
{
    // The 1D result of repeat(1D, 1, nx) must hold the same values as the
    // 2D result of repeat on the equivalent 1-row Mat.
    Mat src1d = make1D(3);
    Mat src2d(1, 3, CV_32F);
    for (int i = 0; i < 3; i++)
        src2d.at<float>(i) = float(i + 1);

    Mat d1, d2;
    cv::repeat(src1d, 1, 3, d1);
    cv::repeat(src2d, 1, 3, d2);
    ASSERT_EQ(1, d1.dims);
    ASSERT_EQ(2, d2.dims);
    ASSERT_EQ(d2.total(), d1.total());
    int total = (int)d1.total();
    for (int i = 0; i < total; i++)
        EXPECT_EQ(d2.at<float>(i), d1.at<float>(i)) << "at index " << i;
}

}} // namespace opencv_test::
