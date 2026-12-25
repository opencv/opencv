/*M///////////////////////////////////////////////////////////////////////////////////////
//
//  IMPORTANT: READ BEFORE DOWNLOADING, COPYING, INSTALLING OR USING.
//
//  By downloading, copying, installing or using the software you agree to this license.
//  If you do not agree to this license, do not download, install,
//  copy or use the software.
//
//
//                           License Agreement
//                For Open Source Computer Vision Library
//
// Copyright (C) 2000-2008, Intel Corporation, all rights reserved.
// Copyright (C) 2009, Willow Garage Inc., all rights reserved.
// Third party copyrights are property of their respective owners.
//
// Redistribution and use in source and binary forms, with or without modification,
// are permitted provided that the following conditions are met:
//
//   * Redistribution's of source code must retain the above copyright notice,
//     this list of conditions and the following disclaimer.
//
//   * Redistribution's in binary form must reproduce the above copyright notice,
//     this list of conditions and the following disclaimer in the documentation
//     and/or other materials provided with the distribution.
//
//   * The name of the copyright holders may not be used to endorse or promote products
//     derived from this software without specific prior written permission.
//
// This software is provided by the copyright holders and contributors "as is" and
// any express or implied warranties, including, but not limited to, the implied
// warranties of merchantability and fitness for a particular purpose are disclaimed.
// In no event shall the Intel Corporation or contributors be liable for any direct,
// indirect, incidental, special, exemplary, or consequential damages
// (including, but not limited to, procurement of substitute goods or services;
// loss of use, data, or profits; or business interruption) however caused
// and on any theory of liability, whether in contract, strict liability,
// or tort (including negligence or otherwise) arising in any way out of
// the use of this software, even if advised of the possibility of such damage.
//
//M*/

#include "test_precomp.hpp"

#include <set>
#include <tuple>

namespace opencv_test { namespace {

// Seeds are eroded copies of the stored reference regions, so watershed has to re-grow the
// boundaries. The neighbouring watershed/comp.xml is not used: it is an
// "opencv-sequence-tree" holding CvSeq contours and needs the removed C API to read.
TEST(Imgproc_Watershed, regression)
{
    const string folder = string(cvtest::TS::ptr()->get_data_path());
    const string expPath = folder + "watershed/wshed_exp.png";

    Mat image = imread(folder + "inpaint/orig.png", IMREAD_COLOR);
    Mat expLabels8 = imread(expPath, IMREAD_GRAYSCALE);
    ASSERT_FALSE(image.empty()) << "Could not read " << folder << "inpaint/orig.png";
    ASSERT_FALSE(expLabels8.empty()) << "Could not read " << expPath;
    ASSERT_EQ(image.size(), expLabels8.size());

    // wshed_exp.png stores the expected labels offset by +1, so that the -1 used for
    // watershed boundaries survives being written to an 8-bit PNG.
    Mat expected;
    expLabels8.convertTo(expected, CV_32S);
    expected -= 1;                       // -1 = boundary, 1..nLabels = regions

    double maxLabel = 0;
    minMaxLoc(expected, 0, &maxLabel);
    const int nLabels = cvRound(maxLabel);
    ASSERT_GT(nLabels, 1) << "reference image does not contain several regions";

    Mat markers = Mat::zeros(expected.size(), CV_32S);
    Mat kernel = getStructuringElement(MORPH_ELLIPSE, Size(15, 15));
    for (int label = 1; label <= nLabels; label++)
    {
        Mat seed;
        erode(expected == label, seed, kernel);
        ASSERT_GT(countNonZero(seed), 0) << "region " << label << " vanished when eroded";
        markers.setTo(label, seed);
    }

    Mat result = markers.clone();
    watershed(image, result);

    ASSERT_EQ(expected.size(), result.size());
    ASSERT_EQ(CV_32S, result.type());

    EXPECT_EQ(0, countNonZero(result == 0)) << "watershed left pixels unlabelled";

    double minVal = 0, maxVal = 0;
    minMaxLoc(result, &minVal, &maxVal);
    EXPECT_GE(minVal, -1);
    EXPECT_LE(maxVal, nLabels) << "watershed produced a label that was never seeded";

    // Measured: ~99.6% for a correct implementation, ~78.7% if watershed does nothing.
    Mat interior = expected > 0;
    const int totalPx = countNonZero(interior);
    ASSERT_GT(totalPx, 0);
    Mat agreeMask;
    bitwise_and(result == expected, interior, agreeMask);
    const double agreement = (double)countNonZero(agreeMask) / totalPx;
    EXPECT_GT(agreement, 0.95)
        << "only " << agreement * 100 << "% of interior pixels match " << expPath;

    Mat again = markers.clone();
    watershed(image, again);
    EXPECT_EQ(0, countNonZero(again != result)) << "watershed is not deterministic";
}


// ---- watershedND ----

// Independent reference: ordered set keyed by (value, age), neighbours found from coordinates.
static std::vector<std::vector<int> > cubeNeighbours(int dims, int connectivity)
{
    std::vector<std::vector<int> > result;
    std::vector<int> step(dims, -1);
    for (;;)
    {
        const int nz = (int)std::count_if(step.begin(), step.end(), [](int v) { return v != 0; });
        if (nz > 0 && nz <= connectivity)
            result.push_back(step);
        int d = dims - 1;
        for (; d >= 0; d--) { if (++step[d] <= 1) break; step[d] = -1; }
        if (d < 0) break;
    }
    return result;
}

static Mat refWatershedND(const Mat& topo, const Mat& markers, const Mat& mask, const std::vector<std::vector<int> >& steps)
{
    const int dims = topo.dims;
    std::vector<int> sz(topo.size.p, topo.size.p + dims);
    Mat out(dims, sz.data(), CV_32S, Scalar(0));
    const size_t total = topo.total();
    Mat t = topo.reshape(1, 1), m = markers.reshape(1, 1), out1 = out.reshape(1, 1);
    Mat mk = mask.empty() ? Mat() : mask.reshape(1, 1);
    Mat tf; t.convertTo(tf, CV_64F);
    auto coords = [&](size_t i) { std::vector<int> c(dims); for (int d = dims - 1; d >= 0; d--) { c[d] = (int)(i % sz[d]); i /= sz[d]; } return c; };
    auto linear = [&](const std::vector<int>& c) { size_t i = 0; for (int d = 0; d < dims; d++) i = i * sz[d] + c[d]; return i; };
    std::set<std::tuple<double, size_t, size_t> > queue;
    size_t age = 0;
    for (size_t i = 0; i < total; i++)
        if (m.at<int>((int)i) > 0 && (mk.empty() || mk.at<uchar>((int)i)))
        {
            out1.at<int>((int)i) = m.at<int>((int)i);
            queue.insert(std::make_tuple(tf.at<double>((int)i), age++, i));
        }
    while (!queue.empty())
    {
        const double curValue = std::get<0>(*queue.begin());
        const size_t cur = std::get<2>(*queue.begin());
        queue.erase(queue.begin());
        const std::vector<int> c = coords(cur);
        for (const std::vector<int>& step : steps)
        {
            std::vector<int> n(c);
            bool inside = true;
            for (int d = 0; d < dims && inside; d++)
            {
                n[d] += step[d];
                inside = n[d] >= 0 && n[d] < sz[d];
            }
            if (inside)
            {
                const size_t j = linear(n);
                if (out1.at<int>((int)j) == 0 && (mk.empty() || mk.at<uchar>((int)j)))
                {
                    out1.at<int>((int)j) = out1.at<int>((int)cur);
                    queue.insert(std::make_tuple(std::max(tf.at<double>((int)j), curValue), age++, j));
                }
            }
        }
    }
    return out;
}

TEST(Imgproc_WatershedND, hand_made_1d_ridge)
{
    // Row of 7: two basins separated by a ridge at index 3; the tie on the ridge goes to
    // the label that reaches it first (FIFO, seed 1 was queued first).
    const uchar v[] = {0, 1, 5, 9, 5, 1, 0};
    Mat topo(1, 7, CV_8U, (void*)v);
    Mat markers = Mat::zeros(1, 7, CV_32S);
    markers.at<int>(0) = 1;
    markers.at<int>(6) = 2;
    Mat labels;
    watershedND(topo, markers, labels);
    const int expected[] = {1, 1, 1, 1, 2, 2, 2};
    EXPECT_EQ(0, cvtest::norm(labels, Mat(1, 7, CV_32S, (void*)expected), NORM_INF));
}

TEST(Imgproc_WatershedND, mask_is_respected_3d)
{
    int sz[] = {3, 3, 5};
    Mat topo = Mat::zeros(3, sz, CV_8U), markers = Mat::zeros(3, sz, CV_32S), mask(3, sz, CV_8U, Scalar(255));
    // A wall of masked-out voxels at x == 2 splits the volume completely.
    for (int z = 0; z < 3; z++) for (int y = 0; y < 3; y++) mask.at<uchar>(z, y, 2) = 0;
    markers.at<int>(1, 1, 0) = 7;
    Mat labels;
    watershedND(topo, markers, labels, mask, 3);
    for (int z = 0; z < 3; z++) for (int y = 0; y < 3; y++)
    {
        EXPECT_EQ(7, labels.at<int>(z, y, 0));
        EXPECT_EQ(7, labels.at<int>(z, y, 1));
        EXPECT_EQ(0, labels.at<int>(z, y, 2));
        EXPECT_EQ(0, labels.at<int>(z, y, 3)) << "flooded across the mask";
        EXPECT_EQ(0, labels.at<int>(z, y, 4));
    }
}

TEST(Imgproc_WatershedND, connectivity_3d_reach)
{
    // A seed at the origin and one more masked voxel that differs from it along k axes can only
    // be reached when connectivity >= k. Without the intermediate voxels no other path exists.
    int sz[] = {3, 3, 3};
    const Point3i targets[3] = {Point3i(0, 0, 1), Point3i(0, 1, 1), Point3i(1, 1, 1)};
    for (int k = 1; k <= 3; k++)
        for (int c = 1; c <= 3; c++)
        {
            Mat topo = Mat::zeros(3, sz, CV_8U), markers = Mat::zeros(3, sz, CV_32S), mask = Mat::zeros(3, sz, CV_8U), labels;
            markers.at<int>(0, 0, 0) = 1;
            mask.at<uchar>(0, 0, 0) = 1;
            mask.at<uchar>(targets[k - 1].x, targets[k - 1].y, targets[k - 1].z) = 1;
            watershedND(topo, markers, labels, mask, c);
            EXPECT_EQ(c >= k ? 2 : 1, countNonZero(labels)) << "k=" << k << " connectivity=" << c;
        }
}

TEST(Imgproc_WatershedND, rejects_bad_input)
{
    Mat topo(4, 4, CV_8U, Scalar(0)), markers(4, 4, CV_32S, Scalar(0)), labels;
    EXPECT_THROW(watershedND(Mat(4, 4, CV_8UC3), markers, labels), cv::Exception);
    EXPECT_THROW(watershedND(topo, Mat(4, 4, CV_8U), labels), cv::Exception);
    EXPECT_THROW(watershedND(topo, Mat(4, 5, CV_32S), labels), cv::Exception);
    EXPECT_THROW(watershedND(topo, markers, labels, Mat(4, 5, CV_8U)), cv::Exception);
    EXPECT_THROW(watershedND(topo, markers, labels, noArray(), 0), cv::Exception);
    EXPECT_THROW(watershedND(topo, markers, labels, noArray(), 3), cv::Exception);
    Mat neg = markers.clone(); neg.at<int>(1, 1) = -1;
    EXPECT_THROW(watershedND(topo, neg, labels), cv::Exception);
    Mat topoF(4, 4, CV_32F, Scalar(0)); topoF.at<float>(2, 2) = std::numeric_limits<float>::quiet_NaN();
    EXPECT_THROW(watershedND(topoF, markers, labels), cv::Exception);
}

typedef testing::TestWithParam<tuple<int, int, int> > Imgproc_WatershedND_Random;  // depth, dims, connectivity

TEST_P(Imgproc_WatershedND_Random, matches_reference)
{
    const int depth = get<0>(GetParam()), dims = get<1>(GetParam()), conn = get<2>(GetParam());
    if (conn > dims) throw SkipTestException("connectivity exceeds dims");
    RNG& rng = theRNG();
    std::vector<int> sz(dims);
    for (int d = 0; d < dims; d++) sz[d] = rng.uniform(2, dims == 4 ? 6 : 9);
    Mat topo(dims, sz.data(), depth), markers(dims, sz.data(), CV_32S, Scalar(0)), mask(dims, sz.data(), CV_8U);
    // few distinct values on purpose: plateaus exercise the FIFO tie-breaking
    rng.fill(topo, RNG::UNIFORM, 0, 6);
    rng.fill(mask, RNG::UNIFORM, 0, 5);
    mask = mask > 0;
    Mat flatMarkers = markers.reshape(1, 1);
    const int nSeeds = rng.uniform(1, 5);
    for (int i = 0; i < nSeeds; i++)
        flatMarkers.at<int>(rng.uniform(0, (int)markers.total())) = i + 1;
    for (int useMask = 0; useMask < 2; useMask++)
    {
        Mat labels;
        watershedND(topo, markers, labels, useMask ? mask : noArray(), conn);
        Mat expected = refWatershedND(topo, markers, useMask ? mask : Mat(), cubeNeighbours(dims, conn));
        ASSERT_EQ(CV_32S, labels.type());
        EXPECT_EQ(0, cvtest::norm(labels, expected, NORM_INF)) << "useMask=" << useMask;
        Mat again;
        watershedND(topo, markers, again, useMask ? mask : noArray(), conn);
        EXPECT_EQ(0, cvtest::norm(labels, again, NORM_INF)) << "not deterministic";
    }
}

INSTANTIATE_TEST_CASE_P(/**/, Imgproc_WatershedND_Random, testing::Combine(
    testing::Values(CV_8U, CV_8S, CV_16U, CV_16S, CV_32S, CV_32F, CV_64F),
    testing::Values(2, 3, 4),
    testing::Values(1, 2, 3)));

TEST(Imgproc_WatershedND, non_continuous_roi_and_inplace)
{
    RNG& rng = theRNG();
    Mat bigT(10, 12, CV_8U), bigM = Mat::zeros(10, 12, CV_32S);
    rng.fill(bigT, RNG::UNIFORM, 0, 255);
    Mat topo = bigT(Rect(2, 1, 7, 6)), markers = bigM(Rect(2, 1, 7, 6));
    markers.at<int>(0, 0) = 1; markers.at<int>(5, 6) = 2;
    Mat l1, l2;
    watershedND(topo, markers, l1);
    watershedND(topo.clone(), markers.clone(), l2);
    EXPECT_EQ(0, cvtest::norm(l1, l2, NORM_INF));
    Mat m = markers.clone();
    watershedND(topo, m, m);
    EXPECT_EQ(0, cvtest::norm(l1, m, NORM_INF));
}


static Mat offsetMatrix(const std::vector<std::vector<int> >& steps)
{
    Mat m((int)steps.size(), (int)steps[0].size(), CV_32S);
    for (int r = 0; r < m.rows; r++)
        for (int c = 0; c < m.cols; c++)
            m.at<int>(r, c) = steps[r][c];
    return m;
}

typedef testing::TestWithParam<tuple<int, int> > Imgproc_WatershedND_Offsets;  // depth, dims

TEST_P(Imgproc_WatershedND_Offsets, matrix_matches_reference_and_int_connectivity)
{
    const int depth = get<0>(GetParam()), dims = get<1>(GetParam());
    RNG& rng = theRNG();
    std::vector<int> sz(dims);
    for (int d = 0; d < dims; d++) sz[d] = rng.uniform(3, dims == 4 ? 6 : 10);
    Mat topo(dims, sz.data(), depth), markers(dims, sz.data(), CV_32S, Scalar(0)), mask(dims, sz.data(), CV_8U);
    rng.fill(topo, RNG::UNIFORM, 0, 6);
    rng.fill(mask, RNG::UNIFORM, 0, 5);
    mask = mask > 0;
    Mat flatMarkers = markers.reshape(1, 1);
    for (int i = 0; i < 3; i++)
        flatMarkers.at<int>(rng.uniform(0, (int)markers.total())) = i + 1;

    // the cube neighbours given as a matrix are the int connectivity
    for (int conn = 1; conn <= dims; conn++)
    {
        Mat byInt, byMatrix;
        watershedND(topo, markers, byInt, mask, conn);
        watershedND(topo, markers, byMatrix, mask, offsetMatrix(cubeNeighbours(dims, conn)));
        EXPECT_EQ(0, cvtest::norm(byInt, byMatrix, NORM_INF)) << "connectivity=" << conn;
    }

    // far, one-way and repeated offsets against the reference
    std::vector<std::vector<int> > steps(3, std::vector<int>(dims, 0));
    steps[0][0] = 2;
    steps[1][dims - 1] = -1;
    steps[2][0] = -1; steps[2][dims - 1] = 3;
    steps.push_back(steps[1]);
    Mat labels;
    watershedND(topo, markers, labels, mask, offsetMatrix(steps));
    steps.pop_back();
    EXPECT_EQ(0, cvtest::norm(labels, refWatershedND(topo, markers, mask, steps), NORM_INF));
}

INSTANTIATE_TEST_CASE_P(/**/, Imgproc_WatershedND_Offsets, testing::Combine(
    testing::Values(CV_8U, CV_16S, CV_32F),
    testing::Values(2, 3, 4)));

TEST(Imgproc_WatershedND, rejects_bad_offsets)
{
    Mat topo(4, 4, CV_8U, Scalar(0)), markers(4, 4, CV_32S, Scalar(0)), labels;
    EXPECT_THROW(watershedND(topo, markers, labels, noArray(), Mat(1, 2, CV_8U, Scalar(1))), cv::Exception);
    EXPECT_THROW(watershedND(topo, markers, labels, noArray(), Mat(1, 3, CV_32S, Scalar(1))), cv::Exception);
    EXPECT_THROW(watershedND(topo, markers, labels, noArray(), Mat(0, 2, CV_32S)), cv::Exception);
    EXPECT_THROW(watershedND(topo, markers, labels, noArray(), Mat(1, 2, CV_32S, Scalar(0))), cv::Exception);
    EXPECT_THROW(watershedND(topo, markers, labels, noArray(), Mat(1, 2, CV_32S, Scalar(100000))), cv::Exception);
}

TEST(Imgproc_WatershedND, one_dimensional_and_umat_output)
{
    const int n = 9;
    Mat topo(1, &n, CV_16U), markers = Mat::zeros(1, &n, CV_32S);
    for (int i = 0; i < n; i++) topo.at<ushort>(i) = (ushort)(i < 5 ? i : 8 - i + 1);
    markers.at<int>(0) = 1;
    markers.at<int>(8) = 2;
    Mat expected;
    watershedND(topo, markers, expected);
    ASSERT_EQ(1, expected.dims);
    ASSERT_EQ(n, expected.size[0]);
    EXPECT_EQ(1, expected.at<int>(1));
    EXPECT_EQ(2, expected.at<int>(7));

    UMat u;
    watershedND(topo, markers, u);
    EXPECT_EQ(0, cvtest::norm(u.getMat(ACCESS_READ), expected, NORM_INF));
}

typedef testing::TestWithParam<int> Imgproc_WatershedND_Output;  // topography depth

TEST_P(Imgproc_WatershedND_Output, strided_roi_destination)
{
    RNG& rng = theRNG();
    const int sz[] = {4, 5, 6}, bigSz[] = {6, 7, 8};
    Mat topo(3, sz, GetParam()), markers = Mat::zeros(3, sz, CV_32S);
    rng.fill(topo, RNG::UNIFORM, 0, 6);
    markers.at<int>(0, 0, 0) = 1;
    markers.at<int>(3, 4, 5) = 2;
    Mat expected;
    watershedND(topo, markers, expected, noArray(), 2);

    Mat big(3, bigSz, CV_32S, Scalar(-7));
    const Range roi[] = {Range(1, 5), Range(1, 6), Range(1, 7)};
    Mat dst = big(roi);
    ASSERT_FALSE(dst.isContinuous());
    const uchar* data = dst.data;
    watershedND(topo, markers, dst, noArray(), 2);
    EXPECT_EQ(data, dst.data) << "a correctly sized destination must be reused";
    EXPECT_EQ(0, cvtest::norm(dst, expected, NORM_INF));
    Mat reference(3, bigSz, CV_32S, Scalar(-7));
    expected.copyTo(reference(roi));
    EXPECT_EQ(0, cvtest::norm(big, reference, NORM_INF)) << "voxels outside the destination ROI were written";
}

INSTANTIATE_TEST_CASE_P(/**/, Imgproc_WatershedND_Output, testing::Values(CV_8U, CV_32F));

TEST(Imgproc_WatershedND, umat_alias_changes_type)
{
    const int sz[] = {3, 4, 5};
    Mat topo(3, sz, CV_8U), markers = Mat::zeros(3, sz, CV_32S);
    theRNG().fill(topo, RNG::UNIFORM, 0, 255);
    markers.at<int>(0, 0, 0) = 1;
    markers.at<int>(2, 3, 4) = 2;
    Mat expected;
    watershedND(topo, markers, expected);

    UMat u;
    topo.copyTo(u);
    watershedND(u, markers, u);  // the output reallocates the input's storage as CV_32S
    ASSERT_EQ(CV_32S, u.type());
    EXPECT_EQ(0, cvtest::norm(u.getMat(ACCESS_READ), expected, NORM_INF));
}

static std::string offsetError(const Mat& topo, const Mat& markers, const Mat& offsets)
{
    Mat labels;
    try
    {
        watershedND(topo, markers, labels, noArray(), offsets);
    }
    catch (const cv::Exception& e)
    {
        return e.err;
    }
    return std::string();
}

TEST(Imgproc_WatershedND, rejects_out_of_range_offsets_with_range_message)
{
    Mat topo(4, 4, CV_8U, Scalar(0)), markers(4, 4, CV_32S, Scalar(0));
    Mat offsets(1, 2, CV_32S, Scalar(0));
    const int bad[] = {std::numeric_limits<int>::min(), -1025, 1025, std::numeric_limits<int>::max()};
    for (int v : bad)
    {
        offsets.at<int>(0, 1) = v;
        EXPECT_NE(std::string::npos, offsetError(topo, markers, offsets).find("within [-1024, 1024]")) << "offset=" << v;
    }
}

TEST(Imgproc_WatershedND, rejects_oversized_padding)
{
    // pad 1024 on 4 axes of length 1: 2049^4 elements
    const int sz[] = {1, 1, 1, 1};
    Mat topo(4, sz, CV_8U, Scalar(0)), markers(4, sz, CV_32S, Scalar(0)), labels;
    EXPECT_THROW(watershedND(topo, markers, labels, noArray(), Mat(1, 4, CV_32S, Scalar(1024))), cv::Exception);
}

}} // namespace
