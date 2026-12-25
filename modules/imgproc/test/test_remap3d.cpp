// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "test_precomp.hpp"
#include <limits>

namespace opencv_test { namespace {

static double saturateToDepth(double v, int depth)
{
    switch (depth)
    {
    case CV_8U:  return saturate_cast<uchar>(v);
    case CV_16U: return saturate_cast<ushort>(v);
    case CV_16S: return saturate_cast<short>(v);
    case CV_32S: return saturate_cast<int>(v);
    case CV_32F: return saturate_cast<float>(v);
    default:     return v;
    }
}

TEST(Imgproc_Remap3D, linear_ramp_and_depth_displacement)
{
    const int size[] = {4, 5, 6}, outSize[] = {2, 3, 4};
    Mat src(3, size, CV_32F), map(3, outSize, CV_32FC3), dst;
    for (int z = 0; z < size[0]; ++z)
        for (int y = 0; y < size[1]; ++y)
            for (int x = 0; x < size[2]; ++x)
                src.at<float>(z, y, x) = float(100 * z + 10 * y + x);
    for (int z = 0; z < outSize[0]; ++z)
        for (int y = 0; y < outSize[1]; ++y)
            for (int x = 0; x < outSize[2]; ++x)
                map.at<Vec3f>(z, y, x) = Vec3f(x + 0.23f, y + 0.37f, z + x * 0.19f);
    cv::remap3D(src, dst, map, INTER_LINEAR);
    ASSERT_EQ(3, dst.dims);
    ASSERT_EQ(map.size, dst.size);
    for (int z = 0; z < outSize[0]; ++z)
        for (int y = 0; y < outSize[1]; ++y)
            for (int x = 0; x < outSize[2]; ++x)
            {
                Vec3f p = map.at<Vec3f>(z, y, x);
                EXPECT_NEAR(p[0] + 10 * p[1] + 100 * p[2], dst.at<float>(z, y, x), 5e-5);
            }
}

typedef testing::TestWithParam<testing::tuple<int, int, int, int> > Remap3DTest;

TEST_P(Remap3DTest, reference_and_strides)
{
    const int depth = testing::get<0>(GetParam()), cn = testing::get<1>(GetParam());
    const int interpolation = testing::get<2>(GetParam()), border = testing::get<3>(GetParam());
    const int type = CV_MAKETYPE(depth, cn), storageSize[] = {5, 6, 8};
    const Range roi[] = {Range(1, 4), Range(1, 5), Range(1, 7)};
    Mat storage(3, storageSize, type), mapStorage(3, storageSize, CV_32FC3);
    Mat dstStorage(3, storageSize, type, Scalar::all(0));
    Mat src = storage(roi), map = mapStorage(roi), dst = dstStorage(roi);
    uchar* dstData = dst.data;
    RNG& rng = theRNG();
    const bool isSigned = depth != CV_8U && depth != CV_16U;
    rng.fill(storage, RNG::UNIFORM, isSigned ? -200 : 0, 200);
    for (int z = 0; z < map.size[0]; ++z)
        for (int y = 0; y < map.size[1]; ++y)
            for (int x = 0; x < map.size[2]; ++x)
                map.at<Vec3f>(z, y, x) = Vec3f(rng.uniform(-2.f, 7.f),
                                               rng.uniform(-2.f, 5.f), rng.uniform(-2.f, 4.f));
    const Scalar borderValue(11, 23, 37, 49);
    cv::remap3D(src, dst, map, interpolation, border, borderValue);
    EXPECT_EQ(dstData, dst.data);
    Mat source64, actual64;
    src.convertTo(source64, CV_64F);
    dst.convertTo(actual64, CV_64F);
    // Independent reference: sum the separable tent kernels at the surrounding lattice points.
    for (int z = 0; z < map.size[0]; ++z)
        for (int y = 0; y < map.size[1]; ++y)
            for (int x = 0; x < map.size[2]; ++x)
            {
                const Vec3f p = map.at<Vec3f>(z, y, x);
                const int ix = cvFloor(p[0] + (interpolation == INTER_NEAREST ? 0.5 : 0.0));
                const int iy = cvFloor(p[1] + (interpolation == INTER_NEAREST ? 0.5 : 0.0));
                const int iz = cvFloor(p[2] + (interpolation == INTER_NEAREST ? 0.5 : 0.0));
                for (int c = 0; c < cn; ++c)
                {
                    double expected = 0;
                    const int n = interpolation == INTER_NEAREST ? 1 : 2;
                    for (int k = iz; k < iz + n; ++k)
                        for (int j = iy; j < iy + n; ++j)
                            for (int i = ix; i < ix + n; ++i)
                            {
                                double w = n == 1 ? 1.0 : (1.0 - std::abs(p[0] - double(i))) *
                                    (1.0 - std::abs(p[1] - double(j))) * (1.0 - std::abs(p[2] - double(k)));
                                int sx = cv::borderInterpolate(i, src.size[2], border);
                                int sy = cv::borderInterpolate(j, src.size[1], border);
                                int sz = cv::borderInterpolate(k, src.size[0], border);
                                double v = sx < 0 || sy < 0 || sz < 0 ? borderValue[c] :
                                    source64.ptr<double>(sz, sy)[sx * cn + c];
                                expected += w * v;
                            }
                    // Integer depths must round exactly like saturate_cast.
                    const double tolerance = depth == CV_32F ? 2e-5 : depth == CV_64F ? 1e-9 : 0;
                    EXPECT_NEAR(saturateToDepth(expected, depth), actual64.ptr<double>(z, y)[x * cn + c], tolerance);
                }
            }
}

INSTANTIATE_TEST_CASE_P(Imgproc, Remap3DTest, testing::Combine(
    testing::Values(CV_8U, CV_16U, CV_16S, CV_32S, CV_32F, CV_64F), testing::Values(1, 2, 3, 4),
    testing::Values(INTER_NEAREST, INTER_LINEAR), testing::Values(BORDER_CONSTANT, BORDER_REPLICATE)));

TEST(Imgproc_Remap3D, singleton_borders_and_extreme_coordinates)
{
    const int size[] = {1, 1, 1}, mapSize[] = {1, 1, 5};
    Mat src(3, size, CV_32F, Scalar(80)), map(3, mapSize, CV_32FC3), dst;
    map.at<Vec3f>(0, 0, 0) = Vec3f(0, 0, 0);
    map.at<Vec3f>(0, 0, 1) = Vec3f(-0.5f, -0.5f, -0.5f);
    map.at<Vec3f>(0, 0, 2) = Vec3f(0.5f, 0.5f, 0.5f);
    map.at<Vec3f>(0, 0, 3) = Vec3f(std::numeric_limits<float>::max(), 0, 0);
    map.at<Vec3f>(0, 0, 4) = Vec3f(0, -std::numeric_limits<float>::max(), 0);
    cv::remap3D(src, dst, map, INTER_LINEAR, BORDER_CONSTANT, Scalar(8));
    const float expected[] = {80, 17, 17, 8, 8};
    for (int i = 0; i < 5; ++i)
        EXPECT_EQ(expected[i], dst.at<float>(0, 0, i));
    cv::remap3D(src, dst, map, INTER_NEAREST, BORDER_CONSTANT, Scalar(8));
    const float nearest[] = {80, 80, 8, 8, 8};
    for (int i = 0; i < 5; ++i)
        EXPECT_EQ(nearest[i], dst.at<float>(0, 0, i));
    for (int interpolation = INTER_NEAREST; interpolation <= INTER_LINEAR; ++interpolation)
    {
        cv::remap3D(src, dst, map, interpolation, BORDER_REPLICATE);
        for (int i = 0; i < 5; ++i)
            EXPECT_EQ(80, dst.at<float>(0, 0, i));
    }
}

TEST(Imgproc_Remap3D, invalid_arguments)
{
    const int size[] = {2, 3, 4};
    Mat src(3, size, CV_8U, Scalar(1)), map(3, size, CV_32FC3, Scalar(0)), dst;
    EXPECT_THROW(cv::remap3D(Mat(), dst, map, INTER_LINEAR), cv::Exception);
    EXPECT_THROW(cv::remap3D(Mat(3, 4, CV_8U), dst, map, INTER_LINEAR), cv::Exception);
    EXPECT_THROW(cv::remap3D(Mat(3, size, CV_8S), dst, map, INTER_LINEAR), cv::Exception);
    EXPECT_THROW(cv::remap3D(Mat(3, size, CV_16F), dst, map, INTER_LINEAR), cv::Exception);
    EXPECT_THROW(cv::remap3D(Mat(3, size, CV_8UC(5)), dst, map, INTER_LINEAR), cv::Exception);
    EXPECT_THROW(cv::remap3D(src, dst, Mat(), INTER_LINEAR), cv::Exception);
    EXPECT_THROW(cv::remap3D(src, dst, Mat(3, 4, CV_32FC3), INTER_LINEAR), cv::Exception);
    EXPECT_THROW(cv::remap3D(src, dst, Mat(3, size, CV_32FC2), INTER_LINEAR), cv::Exception);
    EXPECT_THROW(cv::remap3D(src, dst, Mat(3, size, CV_64FC3), INTER_LINEAR), cv::Exception);
    EXPECT_THROW(cv::remap3D(src, dst, map, INTER_CUBIC), cv::Exception);
    EXPECT_THROW(cv::remap3D(src, dst, map, INTER_LINEAR, BORDER_REFLECT), cv::Exception);
}

TEST(Imgproc_Remap3D, non_finite_coordinates)
{
    const int size[] = {2, 2, 2}, mapSize[] = {1, 1, 6};
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    Mat src(3, size, CV_32F, Scalar(80)), map(3, mapSize, CV_32FC3), dst;
    map.at<Vec3f>(0, 0, 0) = Vec3f(nan, 0, 0);
    map.at<Vec3f>(0, 0, 1) = Vec3f(0, nan, 0);
    map.at<Vec3f>(0, 0, 2) = Vec3f(0, 0, nan);
    map.at<Vec3f>(0, 0, 3) = Vec3f(inf, 0, 0);
    map.at<Vec3f>(0, 0, 4) = Vec3f(0, -inf, 0);
    map.at<Vec3f>(0, 0, 5) = Vec3f(0.5f, 0.5f, 0.5f);
    for (int interpolation = INTER_NEAREST; interpolation <= INTER_LINEAR; ++interpolation)
    {
        // NaN gives borderValue in both modes; infinity is out of range (constant)
        // or clamped to the edge (replicate).
        const float constant[] = {8, 8, 8, 8, 8, 80};
        const float replicate[] = {8, 8, 8, 80, 80, 80};
        ASSERT_NO_THROW(cv::remap3D(src, dst, map, interpolation, BORDER_CONSTANT, Scalar(8)));
        for (int i = 0; i < 6; ++i)
            EXPECT_EQ(constant[i], dst.at<float>(0, 0, i)) << "interpolation=" << interpolation << " i=" << i;
        ASSERT_NO_THROW(cv::remap3D(src, dst, map, interpolation, BORDER_REPLICATE, Scalar(8)));
        for (int i = 0; i < 6; ++i)
            EXPECT_EQ(replicate[i], dst.at<float>(0, 0, i)) << "interpolation=" << interpolation << " i=" << i;
    }
}

TEST(Imgproc_Remap3D, dst_shares_storage_with_input)
{
    const int size[] = {3, 4, 5};
    Mat src(3, size, CV_32F), map(3, size, CV_32FC3);
    RNG& rng = theRNG();
    rng.fill(src, RNG::UNIFORM, 0, 200);
    for (int z = 0; z < size[0]; ++z)
        for (int y = 0; y < size[1]; ++y)
            for (int x = 0; x < size[2]; ++x)
                map.at<Vec3f>(z, y, x) = Vec3f(size[2] - 1 - x + 0.25f, y + 0.5f, z * 0.75f);

    // dst is src
    Mat expected, inplace = src.clone();
    cv::remap3D(src, expected, map, INTER_LINEAR, BORDER_REPLICATE);
    cv::remap3D(inplace, inplace, map, INTER_LINEAR, BORDER_REPLICATE);
    EXPECT_EQ(0, cvtest::norm(expected, inplace, NORM_INF));

    // dst is map
    Mat src3(3, size, CV_32FC3), map3 = map.clone();
    rng.fill(src3, RNG::UNIFORM, 0, 200);
    cv::remap3D(src3, expected, map, INTER_LINEAR, BORDER_REPLICATE);
    cv::remap3D(src3, map3, map3, INTER_LINEAR, BORDER_REPLICATE);
    EXPECT_EQ(0, cvtest::norm(expected, map3, NORM_INF));

    // dst and src are overlapping views of one buffer
    const int storageSize[] = {3, 4, 6};
    Mat storage(3, storageSize, CV_32F);
    rng.fill(storage, RNG::UNIFORM, 0, 200);
    const Range all = Range::all();
    const Range srcRoi[] = {all, all, Range(0, 5)}, dstRoi[] = {all, all, Range(1, 6)};
    Mat srcView = storage(srcRoi), dstView = storage(dstRoi);
    uchar* dstData = dstView.data;
    cv::remap3D(srcView.clone(), expected, map, INTER_LINEAR, BORDER_REPLICATE);
    cv::remap3D(srcView, dstView, map, INTER_LINEAR, BORDER_REPLICATE);
    EXPECT_EQ(dstData, dstView.data);
    EXPECT_EQ(0, cvtest::norm(expected, dstView, NORM_INF));
}

TEST(Imgproc_Remap3D, dst_overlaps_input_in_user_buffer)
{
    // Separate headers over one caller-owned buffer have different datastart pointers.
    const int size[] = {1, 1, 8};
    Mat map(3, size, CV_32FC3);
    for (int x = 0; x < size[2]; ++x)
        map.at<Vec3f>(0, 0, x) = Vec3f(float(x), 0, 0);
    for (int shift = -1; shift <= 1; shift += 2)
    {
        for (int interpolation = INTER_NEAREST; interpolation <= INTER_LINEAR; ++interpolation)
        {
            std::vector<float> buffer(size[2] + 2, -1.f);
            float* srcData = &buffer[1];
            for (int x = 0; x < size[2]; ++x)
                srcData[x] = float(x + 1);
            Mat src(3, size, CV_32F, srcData), dst(3, size, CV_32F, srcData + shift);
            ASSERT_NE(src.datastart, dst.datastart);
            const Mat expected = src.clone();
            cv::remap3D(src, dst, map, interpolation);
            EXPECT_EQ(srcData + shift, dst.ptr<float>());
            EXPECT_EQ(0, cvtest::norm(expected, dst, NORM_INF))
                << "shift=" << shift << " interpolation=" << interpolation;
        }
    }

    // dst overlapping the map through separate headers.
    const int volSize[] = {1, 1, 4};
    Mat src(3, volSize, CV_32FC3);
    for (int x = 0; x < volSize[2]; ++x)
        src.at<Vec3f>(0, 0, x) = Vec3f(float(10 * x), float(10 * x + 1), float(10 * x + 2));
    std::vector<float> buffer(3 * (volSize[2] + 1), 0.f);
    Mat map3(3, volSize, CV_32FC3, &buffer[0]), dst3(3, volSize, CV_32FC3, &buffer[3]);
    for (int x = 0; x < volSize[2]; ++x)
        map3.at<Vec3f>(0, 0, x) = Vec3f(float(volSize[2] - 1 - x), 0, 0);
    Mat expected;
    cv::remap3D(src, expected, map3.clone(), INTER_NEAREST);
    cv::remap3D(src, dst3, map3, INTER_NEAREST);
    EXPECT_EQ(&buffer[3], dst3.ptr<float>());
    EXPECT_EQ(0, cvtest::norm(expected, dst3, NORM_INF));
}

TEST(Imgproc_Remap3D, constant_border_conversion)
{
    const int size[] = {1, 1, 1};
    Mat src(3, size, CV_8UC3, Scalar(100, 100, 100));
    Mat map(3, size, CV_32FC3, Scalar(-0.5, 0, 0)), dst;
    cv::remap3D(src, dst, map, INTER_LINEAR, BORDER_CONSTANT, Scalar(-100, 400, 40));
    const Vec3b result = dst.at<Vec3b>(0, 0, 0);
    EXPECT_EQ(50, result[0]);
    EXPECT_EQ(saturate_cast<uchar>(177.5), result[1]);
    EXPECT_EQ(70, result[2]);
}

TEST(Imgproc_Remap3D, dst_alias_with_shape_change)
{
    const int size[] = {2, 3, 4}, mapSize[] = {3, 2, 5};
    Mat map(3, mapSize, CV_32FC3);
    RNG& rng = theRNG();
    for (int z = 0; z < mapSize[0]; ++z)
        for (int y = 0; y < mapSize[1]; ++y)
            for (int x = 0; x < mapSize[2]; ++x)
                map.at<Vec3f>(z, y, x) = Vec3f(rng.uniform(0.f, 3.f), rng.uniform(0.f, 2.f),
                                               rng.uniform(0.f, 1.f));

    // dst is src and gets reallocated to the map's shape
    Mat vol(3, size, CV_32F), expected;
    rng.fill(vol, RNG::UNIFORM, 0, 200);
    cv::remap3D(vol.clone(), expected, map, INTER_LINEAR, BORDER_REPLICATE);
    cv::remap3D(vol, vol, map, INTER_LINEAR, BORDER_REPLICATE);
    EXPECT_EQ(0, cvtest::norm(expected, vol, NORM_INF));

    // dst is map and gets retyped from CV_32FC3 to CV_32FC1
    Mat src(3, size, CV_32F), map2 = map.clone();
    rng.fill(src, RNG::UNIFORM, 0, 200);
    cv::remap3D(src, expected, map, INTER_LINEAR, BORDER_REPLICATE);
    cv::remap3D(src, map2, map2, INTER_LINEAR, BORDER_REPLICATE);
    EXPECT_EQ(0, cvtest::norm(expected, map2, NORM_INF));
}

TEST(Imgproc_Remap3D, input_borrows_dst_storage_with_shape_change)
{
    // The inputs are non-owning headers over dst's buffer, so only remap3D
    // can keep that buffer alive while dst is reallocated.
    const int size[] = {2, 3, 4}, mapSize[] = {4, 3, 2};
    Mat map(3, mapSize, CV_32FC3);
    RNG& rng = theRNG();
    for (int z = 0; z < mapSize[0]; ++z)
        for (int y = 0; y < mapSize[1]; ++y)
            for (int x = 0; x < mapSize[2]; ++x)
                map.at<Vec3f>(z, y, x) = Vec3f(rng.uniform(0.f, 3.f), rng.uniform(0.f, 2.f),
                                               rng.uniform(0.f, 1.f));

    // src borrows dst, and dst is reallocated to the map's shape
    Mat dst(3, size, CV_32F), expected;
    rng.fill(dst, RNG::UNIFORM, 0, 200);
    Mat src(3, size, CV_32F, dst.data);
    cv::remap3D(src.clone(), expected, map, INTER_LINEAR, BORDER_REPLICATE);
    cv::remap3D(src, dst, map, INTER_LINEAR, BORDER_REPLICATE);
    EXPECT_EQ(0, cvtest::norm(expected, dst, NORM_INF));

    // map borrows dst, and dst is retyped from CV_32FC3 to CV_32FC1
    Mat vol(3, size, CV_32F), dst2 = map.clone();
    rng.fill(vol, RNG::UNIFORM, 0, 200);
    Mat borrowedMap(3, mapSize, CV_32FC3, dst2.data);
    cv::remap3D(vol, expected, map, INTER_LINEAR, BORDER_REPLICATE);
    cv::remap3D(vol, dst2, borrowedMap, INTER_LINEAR, BORDER_REPLICATE);
    EXPECT_EQ(0, cvtest::norm(expected, dst2, NORM_INF));
}

TEST(Imgproc_Remap3D, extreme_border_value)
{
    const int size[] = {1, 1, 1};
    Mat src(3, size, CV_8UC2, Scalar(100, 100));
    Mat map(3, size, CV_32FC3, Scalar(-5, 0, 0)), dst;
    cv::remap3D(src, dst, map, INTER_LINEAR, BORDER_CONSTANT, Scalar(1e12, -1e12));
    EXPECT_EQ(255, dst.at<Vec2b>(0, 0, 0)[0]);
    EXPECT_EQ(0, dst.at<Vec2b>(0, 0, 0)[1]);
    Mat src16(3, size, CV_16SC1, Scalar(1)), dst16;
    cv::remap3D(src16, dst16, map, INTER_NEAREST, BORDER_CONSTANT, Scalar(1e12));
    EXPECT_EQ(SHRT_MAX, dst16.at<short>(0, 0, 0));
}

TEST(Imgproc_Remap3D, extreme_double_values)
{
    const double big = std::numeric_limits<double>::max();
    const int size[] = {2, 2, 2}, mapSize[] = {1, 1, 1};
    Mat map(3, mapSize, CV_32FC3, Scalar(0.1f, 0.3f, 0.7f)), dst;
    Mat src(3, size, CV_64FC1, Scalar(big));
    cv::remap3D(src, dst, map, INTER_LINEAR);
    EXPECT_EQ(big, dst.at<double>(0, 0, 0));
    src.setTo(Scalar(-big));
    cv::remap3D(src, dst, map, INTER_LINEAR);
    EXPECT_EQ(-big, dst.at<double>(0, 0, 0));
    // The constant border takes part in the overflow-safe sum too.
    Mat src1(3, mapSize, CV_64FC1, Scalar(big));
    Mat map1(3, mapSize, CV_32FC3, Scalar(0.5f, 0, 0));
    cv::remap3D(src1, dst, map1, INTER_LINEAR, BORDER_CONSTANT, Scalar(big));
    EXPECT_EQ(big, dst.at<double>(0, 0, 0));
}

TEST(Imgproc_Remap3D, integer_coordinate_ignores_zero_weight_neighbors)
{
    const int size[] = {2, 2, 2}, mapSize[] = {1, 1, 1};
    Mat src(3, size, CV_32F, Scalar(std::numeric_limits<float>::quiet_NaN()));
    src.at<float>(0, 0, 0) = 42;
    Mat map(3, mapSize, CV_32FC3, Scalar(0)), dst;
    cv::remap3D(src, dst, map, INTER_LINEAR);
    EXPECT_EQ(42, dst.at<float>(0, 0, 0));
}

}} // namespace
