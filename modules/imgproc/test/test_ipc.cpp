// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "test_precomp.hpp"
#include <vector>

namespace opencv_test { namespace {

Mat CropMid(InputArray src, int w, int h)
{
    Mat mat = src.getMat();
    return mat(Rect(mat.cols / 2 - w / 2, mat.rows / 2 - h / 2, w, h));
}

Mat GenerateTestImage(Size size)
{
    Mat image = Mat::zeros(size.height * 2, size.width * 2, CV_32F);
    rectangle(image,
              Point(static_cast<int>(size.width * 0.1), static_cast<int>(size.height * 0.1)),
              Point(static_cast<int>(size.width * 0.9), static_cast<int>(size.height * 0.9)),
              Scalar(1),
              -1);
    return image;
}

void TestPhaseCorrelationIterative(const Size& size, const double maxShift)
{
    const auto iters = std::max(201., maxShift * 10 + 1);
    const Point2d shiftOffset(-maxShift * 0.5, -maxShift * 0.5);
    Mat image1 = GenerateTestImage(size);
    Mat crop1 = CropMid(image1, size.width, size.height);
    Mat image2 = image1.clone();

    std::vector<double> pcErrors;
    std::vector<double> ipcErrors;

    for (int i = 0; i < iters; ++i)
    {
        const auto shift =
            Point2d(maxShift * i / (iters - 1), maxShift * i / (iters - 1)) + shiftOffset;
        const Mat Tmat = Mat_<double>({2, 3}, {1., 0., shift.x, 0., 1., shift.y});
        warpAffine(image1, image2, Tmat, image2.size());
        Mat crop2 = CropMid(image2, size.width, size.height);
        const auto ipcshift = phaseCorrelateIterative(crop1, crop2);
        const auto pcshift = phaseCorrelate(crop1, crop2);

        pcErrors.push_back(
            0.5 * std::abs(pcshift.x - shift.y) + 0.5 * std::abs(pcshift.y - shift.x));
        ipcErrors.push_back(
            0.5 * std::abs(ipcshift.x - shift.y) + 0.5 * std::abs(ipcshift.y - shift.x));

        // error should be low
        EXPECT_NEAR(ipcshift.x - shift.x, 0.0, 0.1);
        EXPECT_NEAR(ipcshift.y - shift.y, 0.0, 0.1);
    }

    cv::Scalar pcMean, pcStddev, ipcMean, ipcStddev;
    meanStdDev(ipcErrors, ipcMean, ipcStddev);
    meanStdDev(pcErrors, pcMean, pcStddev);

    // average error should be low
    ASSERT_LT(ipcMean[0], 0.03);
    // average error should be less than non-iterative average error
    ASSERT_LT(ipcMean[0], pcMean[0]);
    // error stddev should be less than non-iterative error stddev
    ASSERT_LT(ipcStddev[0], pcStddev[0]);
}


TEST(Imgproc_PhaseCorrelationIterative, 256x128_accuracy)
{
    TestPhaseCorrelationIterative(Size(256, 128), 1);
}

TEST(Imgproc_PhaseCorrelationIterative, 64x64_accuracy_shift_1)
{
    TestPhaseCorrelationIterative(Size(64, 64), 1);
}

TEST(Imgproc_PhaseCorrelationIterative, 64x64_accuracy_shift_16)
{
    TestPhaseCorrelationIterative(Size(64, 64), 16);
}

TEST(Imgproc_PhaseCorrelationIterative, 64x64_float32_accuracy)
{
    // regression: smooth float32 inputs can produce frequency bins with exactly zero
    // magnitude in the cross power spectrum, NaN results reported in issue #29849
    Mat image(64, 64, CV_32FC1);
    for (int y = 0; y < image.rows; ++y)
    {
        for (int x = 0; x < image.cols; ++x)
        {
            const double dx = x - 30., dy = y - 28.;
            image.at<float>(y, x) = static_cast<float>(std::exp(-(dx * dx + dy * dy) / 32.));
        }
    }

    const int xShift = -3;
    const int yShift = 2;
    Mat shifted = Mat::zeros(image.size(), CV_32FC1);
    for (int y = 0; y < image.rows; ++y)
        for (int x = 0; x < image.cols; ++x)
        {
            const int sx = x - xShift, sy = y - yShift;
            if (sx >= 0 && sx < image.cols && sy >= 0 && sy < image.rows)
                shifted.at<float>(y, x) = image.at<float>(sy, sx);
        }

    const Point2d ipcShift = phaseCorrelateIterative(image, shifted);
    // iterative refinement is approximate on smooth Gaussian data (observed
    // y error ~0.13 in CI); 0.2 keeps NaN regression coverage without
    // over-constraining accuracy (cf. accuracy_real_img tol 1.0 below)
    EXPECT_NEAR(ipcShift.x, xShift, 0.2);
    EXPECT_NEAR(ipcShift.y, yShift, 0.2);
}

TEST(Imgproc_PhaseCorrelationIterative, 0x0_image)
{
    ASSERT_ANY_THROW(TestPhaseCorrelationIterative(Size(0, 0), 1));
}

TEST(Imgproc_PhaseCorrelationIterative, 1x1_image)
{
    ASSERT_ANY_THROW(TestPhaseCorrelationIterative(Size(1, 1), 1));
}

TEST(Imgproc_PhaseCorrelationIterative, accuracy_real_img)
{
    Mat img = imread(cvtest::TS::ptr()->get_data_path() + "shared/airplane.png", IMREAD_GRAYSCALE);
    if (img.empty())
        return;
    img.convertTo(img, CV_64FC1);

    const int xLen = 256;
    const int yLen = 256;
    const int xShift = 40;
    const int yShift = 14;

    Mat roi1 = img(Rect(xShift, yShift, xLen, yLen));
    Mat roi2 = img(Rect(0, 0, xLen, yLen));

    const Point2d ipcShift = phaseCorrelateIterative(roi1, roi2);

    ASSERT_NEAR(ipcShift.x, (double)xShift, 1.);
    ASSERT_NEAR(ipcShift.y, (double)yShift, 1.);
}

TEST(Imgproc_PhaseCorrelationIterative, degenerate_zero_and_constant_images)
{
    Mat zeros = Mat::zeros(64, 64, CV_32FC1);
    Point2d shiftZero = phaseCorrelateIterative(zeros, zeros);
    EXPECT_TRUE(std::isfinite(shiftZero.x) && std::isfinite(shiftZero.y));
    EXPECT_NEAR(shiftZero.x, 0.0, 1e-6);
    EXPECT_NEAR(shiftZero.y, 0.0, 1e-6);

    Mat oneZero = Mat::zeros(64, 64, CV_32FC1);
    Mat oneConst = Mat::ones(64, 64, CV_32FC1);
    Point2d shiftMixed = phaseCorrelateIterative(oneConst, oneZero);
    EXPECT_TRUE(std::isfinite(shiftMixed.x) && std::isfinite(shiftMixed.y));
    EXPECT_NEAR(shiftMixed.x, 0.0, 1e-6);
    EXPECT_NEAR(shiftMixed.y, 0.0, 1e-6);

    Mat zeros64 = Mat::zeros(64, 64, CV_64FC1);
    Point2d shiftZero64 = phaseCorrelateIterative(zeros64, zeros64);
    EXPECT_TRUE(std::isfinite(shiftZero64.x) && std::isfinite(shiftZero64.y));
    EXPECT_NEAR(shiftZero64.x, 0.0, 1e-6);
    EXPECT_NEAR(shiftZero64.y, 0.0, 1e-6);

    Mat infImg = Mat::ones(64, 64, CV_32FC1) * std::numeric_limits<float>::infinity();
    Point2d shiftInf = phaseCorrelateIterative(infImg, infImg);
    EXPECT_TRUE(std::isfinite(shiftInf.x) && std::isfinite(shiftInf.y));

    Mat anti = -oneConst;
    Point2d shiftAnti = phaseCorrelateIterative(oneConst, anti);
    EXPECT_TRUE(std::isfinite(shiftAnti.x) && std::isfinite(shiftAnti.y));
}

TEST(Imgproc_PhaseCorrelationIterative, degenerate_zero_sum_sidelobe_and_invalid_params)
{
    Mat img1(64, 64, CV_32FC1);
    Mat img2(64, 64, CV_32FC1);
    for (int y = 0; y < 64; ++y)
    {
        for (int x = 0; x < 64; ++x)
        {
            img1.at<float>(y, x) = std::sin(2.0f * static_cast<float>(CV_PI) * 4.0f * x / 64.0f);
            img2.at<float>(y, x) = std::sin(2.0f * static_cast<float>(CV_PI) * 4.0f * y / 64.0f);
        }
    }
    Point2d shiftOrtho = phaseCorrelateIterative(img1, img2);
    EXPECT_TRUE(std::isfinite(shiftOrtho.x) && std::isfinite(shiftOrtho.y));

    Mat negImg1 = -img1;
    Point2d shiftInverted = phaseCorrelateIterative(img1, negImg1);
    EXPECT_TRUE(std::isfinite(shiftInverted.x) && std::isfinite(shiftInverted.y));

    EXPECT_THROW(phaseCorrelateIterative(img1, img1, 0, 10), cv::Exception);
    EXPECT_THROW(phaseCorrelateIterative(img1, img1, -3, 10), cv::Exception);
    EXPECT_THROW(phaseCorrelateIterative(img1, img1, 7, 0), cv::Exception);
    EXPECT_THROW(phaseCorrelateIterative(img1, img1, 7, -1), cv::Exception);
}

}}  // namespace opencv_test
