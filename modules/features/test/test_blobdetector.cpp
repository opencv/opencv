// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "test_precomp.hpp"

namespace opencv_test { namespace {
TEST(Features2d_BlobDetector, bug_6667)
{
    cv::Mat image = cv::Mat(cv::Size(100, 100), CV_8UC1, cv::Scalar(255, 255, 255));
    cv::circle(image, Point(50, 50), 20, cv::Scalar(0), -1);
    SimpleBlobDetector::Params params;
    params.minThreshold = 250;
    params.maxThreshold = 260;
    params.minRepeatability = 1;  // https://github.com/opencv/opencv/issues/6667
    std::vector<KeyPoint> keypoints;

    Ptr<SimpleBlobDetector> detector = SimpleBlobDetector::create(params);
    detector->detect(image, keypoints);
    ASSERT_NE((int) keypoints.size(), 0);
}

TEST(Features2d_BlobDetector, withContours)
{
    cv::Mat image = cv::Mat(cv::Size(100, 100), CV_8UC1, cv::Scalar(255, 255, 255));
    cv::circle(image, Point(50, 50), 20, cv::Scalar(0), -1);
    SimpleBlobDetector::Params params;
    params.minThreshold = 250;
    params.maxThreshold = 260;
    params.minRepeatability = 1; // https://github.com/opencv/opencv/issues/6667
    params.collectContours = true;
    std::vector<KeyPoint> keypoints;

    Ptr<SimpleBlobDetector> detector = SimpleBlobDetector::create(params);
    detector->detect(image, keypoints);
    ASSERT_NE((int)keypoints.size(), 0);

    ASSERT_GT((int)detector->getBlobContours().size(), 0);
    std::vector<Point> contour = detector->getBlobContours()[0];
    ASSERT_TRUE(std::any_of(contour.begin(), contour.end(),
                            [](Point p)
                            {
                                return abs(p.x - 30) < 2 && abs(p.y - 50) < 2;
                            }));
}

TEST(Features2d_BlobDetector, collectContoursMinRepeatability)
{
    cv::Mat image(100, 200, CV_8UC1, cv::Scalar(255));
    // Appears only at thresh=150 (repeatability=1 < 2 -> rejected).
    cv::circle(image, Point(50, 50), 15, cv::Scalar(125), -1);
    // Appears at thresh=100 and thresh=150 (repeatability=2 >= 2 -> kept).
    cv::circle(image, Point(150, 50), 15, cv::Scalar(50), -1);

    SimpleBlobDetector::Params params;
    params.minThreshold = 100;
    params.maxThreshold = 200;
    params.thresholdStep = 50;
    params.minRepeatability = 2;
    params.collectContours = true;

    Ptr<SimpleBlobDetector> detector = SimpleBlobDetector::create(params);

    std::vector<KeyPoint> keypoints;
    detector->detect(image, keypoints);
    ASSERT_EQ(keypoints.size(), 1u);
    ASSERT_EQ(detector->getBlobContours().size(), 1u);
    EXPECT_NEAR(keypoints[0].pt.x, 150.0f, 2.0f);
    EXPECT_NEAR(keypoints[0].pt.y, 50.0f, 2.0f);
    const std::vector<Point>& contour = detector->getBlobContours()[0];
    ASSERT_FALSE(contour.empty());
    EXPECT_TRUE(std::all_of(contour.begin(), contour.end(),
                            [](const Point& p) { return p.x > 100; }));

    cv::Mat mask(image.size(), CV_8UC1, cv::Scalar(255));
    detector->detect(image, keypoints, mask);
    ASSERT_EQ(keypoints.size(), 1u);
    ASSERT_EQ(detector->getBlobContours().size(), 1u);
    EXPECT_NEAR(keypoints[0].pt.x, 150.0f, 2.0f);
    EXPECT_NEAR(keypoints[0].pt.y, 50.0f, 2.0f);
    const std::vector<Point>& maskedContour = detector->getBlobContours()[0];
    ASSERT_FALSE(maskedContour.empty());
    EXPECT_TRUE(std::all_of(maskedContour.begin(), maskedContour.end(),
                            [](const Point& p) { return p.x > 100; }));
}

TEST(Features2d_BlobDetector, collectContoursAllRejectedWithMask)
{
    cv::Mat image(100, 100, CV_8UC1, cv::Scalar(255));
    // Appears only at thresh=150 (repeatability=1 < 2 -> all blobs rejected).
    cv::circle(image, Point(50, 50), 15, cv::Scalar(125), -1);

    SimpleBlobDetector::Params params;
    params.minThreshold = 100;
    params.maxThreshold = 200;
    params.thresholdStep = 50;
    params.minRepeatability = 2;
    params.collectContours = true;

    Ptr<SimpleBlobDetector> detector = SimpleBlobDetector::create(params);
    cv::Mat mask(image.size(), CV_8UC1, cv::Scalar(255));
    std::vector<KeyPoint> keypoints;
    detector->detect(image, keypoints, mask);
    EXPECT_TRUE(keypoints.empty());
    EXPECT_TRUE(detector->getBlobContours().empty());
}

TEST(Features2d_BlobDetector, collectContoursRejectedBlobFirst)
{
    cv::Mat image(120, 220, CV_8UC1, cv::Scalar(255));
    // Index 0 in centers: detected at thresh=100 (inner circle, area ~314), then merged
    // into the 80x80 square (area 6400 > maxArea=5000) at thresh=150 and 200 -> rejected (repeatability=1).
    cv::rectangle(image, Rect(10, 20, 80, 80), cv::Scalar(125), FILLED);
    cv::circle(image, Point(50, 60), 10, cv::Scalar(50), FILLED);
    // Index 1 in centers: absent at thresh=100, detected at thresh=150 and 200 -> kept (repeatability=2).
    cv::circle(image, Point(160, 60), 12, cv::Scalar(125), FILLED);

    SimpleBlobDetector::Params params;
    params.minThreshold = 100;
    params.maxThreshold = 250;
    params.thresholdStep = 50;
    params.minRepeatability = 2;
    params.filterByArea = true;
    params.minArea = 25;
    params.maxArea = 5000;
    params.collectContours = true;

    Ptr<SimpleBlobDetector> detector = SimpleBlobDetector::create(params);

    std::vector<KeyPoint> keypoints;
    detector->detect(image, keypoints);
    ASSERT_EQ(keypoints.size(), 1u);
    ASSERT_EQ(detector->getBlobContours().size(), 1u);
    EXPECT_NEAR(keypoints[0].pt.x, 160.0f, 2.0f);
    EXPECT_NEAR(keypoints[0].pt.y, 60.0f, 2.0f);
    const std::vector<Point>& contour = detector->getBlobContours()[0];
    ASSERT_FALSE(contour.empty());
    EXPECT_TRUE(std::all_of(contour.begin(), contour.end(),
                            [](const Point& p) { return p.x > 100; }));

    cv::Mat mask(image.size(), CV_8UC1, cv::Scalar(255));
    detector->detect(image, keypoints, mask);
    ASSERT_EQ(keypoints.size(), 1u);
    ASSERT_EQ(detector->getBlobContours().size(), 1u);
    EXPECT_NEAR(keypoints[0].pt.x, 160.0f, 2.0f);
    EXPECT_NEAR(keypoints[0].pt.y, 60.0f, 2.0f);
    const std::vector<Point>& maskedContour = detector->getBlobContours()[0];
    ASSERT_FALSE(maskedContour.empty());
    EXPECT_TRUE(std::all_of(maskedContour.begin(), maskedContour.end(),
                            [](const Point& p) { return p.x > 100; }));
}
}} // namespace
