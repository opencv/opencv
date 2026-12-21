// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "test_precomp.hpp"

namespace opencv_test { namespace {

typedef testing::TestWithParam<int> Pyramid_HalfFloat;

// the FP32 run on the widened input is the same filter in float, so it is the
// reference for the whole image, borders and odd sizes included
TEST_P(Pyramid_HalfFloat, vs_fp32)
{
    const int depth = GetParam();
    const double tol = depth == CV_16F ? 1e-3 : 8e-3;
    const Size sizes[] = { Size(64, 48), Size(37, 23) };
    cv::RNG& rng = cv::theRNG();

    for (const Size& size : sizes)
        for (int cn = 1; cn <= 4; cn++)
        {
            SCOPED_TRACE(cv::format("depth=%d cn=%d size=%dx%d",
                                    depth, cn, size.width, size.height));
            Mat src32(size, CV_MAKETYPE(CV_32F, cn)), src, widened;
            rng.fill(src32, cv::RNG::UNIFORM, Scalar::all(0), Scalar::all(1));
            src32.convertTo(src, depth);
            src.convertTo(widened, CV_32F);
            const Size upSize(size.width*2 + size.width % 2, size.height*2 + size.height % 2);

            Mat down, up, down32, up32, refDown, refUp;
            ASSERT_NO_THROW(cv::pyrDown(src, down));
            ASSERT_NO_THROW(cv::pyrUp(src, up, upSize));
            ASSERT_EQ(depth, down.depth());
            ASSERT_EQ(depth, up.depth());
            cv::pyrDown(widened, refDown);
            cv::pyrUp(widened, refUp, upSize);
            down.convertTo(down32, CV_32F);
            up.convertTo(up32, CV_32F);
            EXPECT_LE(cvtest::norm(down32, refDown, NORM_INF), tol);
            EXPECT_LE(cvtest::norm(up32, refUp, NORM_INF), tol);
        }
}

// weights sum to 1, so a constant survives both directions exactly
TEST_P(Pyramid_HalfFloat, constant_is_exact)
{
    const int depth = GetParam();

    for (int cn = 1; cn <= 4; cn++)
    {
        SCOPED_TRACE(cv::format("depth=%d cn=%d", depth, cn));
        Mat src(Size(64, 48), CV_MAKETYPE(depth, cn));
        Mat c32(Size(64, 48), CV_MAKETYPE(CV_32F, cn), Scalar::all(0.5));
        c32.convertTo(src, CV_MAKETYPE(depth, cn));

        Mat down, up, down32, up32;
        ASSERT_NO_THROW(cv::pyrDown(src, down));
        ASSERT_NO_THROW(cv::pyrUp(src, up));
        ASSERT_EQ(depth, down.depth());
        ASSERT_EQ(depth, up.depth());
        ASSERT_EQ(Size(128, 96), up.size());

        down.convertTo(down32, CV_MAKETYPE(CV_32F, cn));
        up.convertTo(up32, CV_MAKETYPE(CV_32F, cn));

        Mat wantDown(down.size(), CV_MAKETYPE(CV_32F, cn), Scalar::all(0.5));
        Mat wantUp(up.size(), CV_MAKETYPE(CV_32F, cn), Scalar::all(0.5));
        EXPECT_EQ(0, cvtest::norm(down32, wantDown, NORM_INF));
        EXPECT_EQ(0, cvtest::norm(up32, wantUp, NORM_INF));
    }
}

TEST_P(Pyramid_HalfFloat, buildPyramid_levels)
{
    const int depth = GetParam();
    Mat src(Size(64, 64), CV_MAKETYPE(depth, 1));
    Mat c32(Size(64, 64), CV_MAKETYPE(CV_32F, 1), Scalar::all(0.25));
    c32.convertTo(src, depth);

    std::vector<Mat> pyr;
    ASSERT_NO_THROW(cv::buildPyramid(src, pyr, 3));
    ASSERT_EQ(4u, pyr.size());
    for (size_t i = 0; i < pyr.size(); i++)
    {
        SCOPED_TRACE(cv::format("level %d", (int)i));
        EXPECT_EQ(depth, pyr[i].depth());
        EXPECT_EQ(Size(64 >> i, 64 >> i), pyr[i].size());
    }
}

INSTANTIATE_TEST_CASE_P(Imgproc, Pyramid_HalfFloat, testing::Values(CV_16F, CV_16BF));

TEST(Imgproc_PyrUp, pyrUp_regression_22184)
{
    Mat src(100,100,CV_16UC3,Scalar(255,255,255));
    Mat dst(100 * 2 + 1, 100 * 2 + 1, CV_16UC3, Scalar(0,0,0));
    pyrUp(src, dst, Size(dst.cols, dst.rows));
    double min_val = 0;
    minMaxLoc(dst, &min_val);
    ASSERT_GT(cvRound(min_val), 0);
}

TEST(Imgproc_PyrUp, pyrUp_regression_22194)
{
    Mat src(13, 13,CV_16UC3,Scalar(0,0,0));
    {
        int swidth = src.cols;
        int sheight = src.rows;
        int cn = src.channels();
        int count = 0;
        for (int y = 0; y < sheight; y++)
        {
            ushort *src_c = src.ptr<ushort>(y);
            for (int x = 0; x < swidth * cn; x++)
            {
                src_c[x] = (count++) % 10;
            }
        }
    }
    Mat dst(src.cols * 2 - 1, src.rows * 2 - 1, CV_16UC3, Scalar(0,0,0));
    pyrUp(src, dst, Size(dst.cols, dst.rows));

    {
        ushort *dst_c = dst.ptr<ushort>(dst.rows - 1);
        ASSERT_EQ(dst_c[0], 6);
        ASSERT_EQ(dst_c[1], 6);
        ASSERT_EQ(dst_c[2], 1);
    }
}

static Mat pyrDownReference(const Mat& src, Size dsize, int borderType)
{
    static const int k[5] = { 1, 4, 6, 4, 1 };
    const int cn = src.channels();
    const int depth = src.depth();
    const int borderTypeNI = borderType & ~BORDER_ISOLATED;

    Mat padded, padded64;
    cv::copyMakeBorder(src, padded, 2, 4, 2, 4, borderTypeNI);
    padded.convertTo(padded64, CV_64F);

    Mat horiz(padded64.rows, dsize.width, CV_64FC(cn), Scalar::all(0));
    for (int y = 0; y < padded64.rows; ++y)
    {
        const double* srow = padded64.ptr<double>(y);
        double* hrow = horiz.ptr<double>(y);
        for (int dx = 0; dx < dsize.width; ++dx)
        {
            const int sx_base = dx * 2;
            for (int c = 0; c < cn; ++c)
            {
                double sum = 0.0;
                for (int t = 0; t < 5; ++t)
                    sum += k[t] * srow[(sx_base + t) * cn + c];
                hrow[dx * cn + c] = sum;
            }
        }
    }

    Mat dst(dsize, src.type());
    for (int dy = 0; dy < dsize.height; ++dy)
    {
        const int sy_base = dy * 2;
        const int cols_cn = dsize.width * cn;
        for (int x = 0; x < cols_cn; ++x)
        {
            double sum = 0.0;
            for (int t = 0; t < 5; ++t)
                sum += k[t] * horiz.ptr<double>(sy_base + t)[x];

            if (depth == CV_8U)
                dst.ptr<uchar>(dy)[x] = saturate_cast<uchar>((cvRound(sum) + 128) >> 8);
            else if (depth == CV_16U)
                dst.ptr<ushort>(dy)[x] = saturate_cast<ushort>((cvRound(sum) + 128) >> 8);
            else if (depth == CV_16S)
                dst.ptr<short>(dy)[x] = saturate_cast<short>((cvRound(sum) + 128) >> 8);
            else if (depth == CV_32F)
                dst.ptr<float>(dy)[x] = static_cast<float>(sum / 256.0);
            else
                dst.ptr<double>(dy)[x] = sum / 256.0;
        }
    }
    return dst;
}

TEST(Imgproc_PyrDown, right_border_tail_32f)
{
    float srcData[] = { 0.f, 1.f, 2.f, 3.f };
    Mat src(1, 4, CV_32FC1, srcData);
    Mat dst;
    pyrDown(src, dst, Size(3, 1), BORDER_REPLICATE);

    float expectedData[] = { 0.375f, 1.9375f, 2.9375f };
    Mat expected(1, 3, CV_32FC1, expectedData);
    EXPECT_LE(cvtest::norm(dst, expected, NORM_INF), 1e-6);
}

typedef testing::TestWithParam<tuple<Size, perf::MatType, int> > Imgproc_PyrDown_right_border;

TEST_P(Imgproc_PyrDown_right_border, even_half_plus_one)
{
    const Size ssize = get<0>(GetParam());
    const int type = get<1>(GetParam());
    const int border = get<2>(GetParam());
    const Size dsize(ssize.width / 2 + 1, ssize.height / 2 + 1);

    Mat src(ssize, type);
    theRNG().fill(src, RNG::UNIFORM, Scalar::all(0), Scalar::all(200));

    Mat dst;
    pyrDown(src, dst, dsize, border);
    Mat expected = pyrDownReference(src, dsize, border);
    const double tol = (CV_MAT_DEPTH(type) >= CV_32F) ? 1e-4 : 0.0;
    EXPECT_LE(cvtest::norm(dst, expected, NORM_INF), tol);
}

INSTANTIATE_TEST_CASE_P(/*nothing*/, Imgproc_PyrDown_right_border, testing::Combine(
    testing::Values(Size(4, 4), Size(10, 10), Size(14, 14), Size(16, 16)),
    testing::Values(CV_8UC1, CV_8UC3, CV_16UC3, CV_32FC1, CV_32FC3, CV_64FC1),
    testing::Values(static_cast<int>(BORDER_REFLECT_101), static_cast<int>(BORDER_REPLICATE), static_cast<int>(BORDER_REFLECT))
));

TEST(Imgproc_PyrDown, border_isolated)
{
    Mat parent(24, 24, CV_16UC3, Scalar::all(100));
    const Rect roi(2, 3, 14, 14);
    theRNG().fill(parent(roi), RNG::UNIFORM, Scalar::all(0), Scalar::all(50));

    Mat isolated_clone = parent(roi).clone();
    const Size dsize(isolated_clone.cols / 2 + 1, isolated_clone.rows / 2 + 1);

    Mat dst_clone, dst_submat;
    pyrDown(isolated_clone, dst_clone, dsize, BORDER_DEFAULT);
    pyrDown(parent(roi), dst_submat, dsize, BORDER_DEFAULT | BORDER_ISOLATED);
    EXPECT_EQ(0.0, cvtest::norm(dst_submat, dst_clone, NORM_INF));

    UMat u_parent, u_isolated_clone, u_dst_clone, u_dst_submat;
    parent.copyTo(u_parent);
    isolated_clone.copyTo(u_isolated_clone);
    pyrDown(u_isolated_clone, u_dst_clone, dsize, BORDER_DEFAULT);
    pyrDown(u_parent(roi), u_dst_submat, dsize, BORDER_DEFAULT | BORDER_ISOLATED);
    EXPECT_EQ(0.0, cvtest::norm(u_dst_submat.getMat(ACCESS_READ), u_dst_clone.getMat(ACCESS_READ), NORM_INF));
    EXPECT_LE(cvtest::norm(u_dst_clone.getMat(ACCESS_READ), dst_clone, NORM_INF), 1.0);

    pyrDown(isolated_clone, dst_clone, dsize, BORDER_REPLICATE);
    pyrDown(parent(roi), dst_submat, dsize, BORDER_REPLICATE | BORDER_ISOLATED);
    EXPECT_EQ(0.0, cvtest::norm(dst_submat, dst_clone, NORM_INF));

    pyrDown(u_isolated_clone, u_dst_clone, dsize, BORDER_REPLICATE);
    pyrDown(u_parent(roi), u_dst_submat, dsize, BORDER_REPLICATE | BORDER_ISOLATED);
    EXPECT_EQ(0.0, cvtest::norm(u_dst_submat.getMat(ACCESS_READ), u_dst_clone.getMat(ACCESS_READ), NORM_INF));

    Mat tmp;
    EXPECT_THROW(pyrDown(isolated_clone, tmp, dsize, BORDER_CONSTANT | BORDER_ISOLATED), cv::Exception);
}

}
}
