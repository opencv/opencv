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

// https://github.com/opencv/opencv/issues/24388
// A dark blob must have the same center as the inverted image searched for light blobs.
// Sizes are not compared: a dark blob is measured on the contour around it, a light blob on its own pixels.
TEST(Features2d_BlobDetector, bug_24388)
{
    for (int imageSize : {80, 100, 150, 240})
    {
        SCOPED_TRACE(cv::format("imageSize=%d", imageSize));
        cv::Mat light(cv::Size(imageSize, imageSize), CV_8UC1, cv::Scalar(0));
        cv::circle(light, Point(imageSize / 2 + 3, imageSize / 2 + 2), 20, cv::Scalar(255), -1);
        cv::Mat dark = 255 - light;

        SimpleBlobDetector::Params params;
        params.filterByArea = false;
        std::vector<KeyPoint> lightBlobs, darkBlobs;
        params.blobColor = 255;
        SimpleBlobDetector::create(params)->detect(light, lightBlobs);
        params.blobColor = 0;
        SimpleBlobDetector::create(params)->detect(dark, darkBlobs);

        ASSERT_EQ(1u, lightBlobs.size());
        ASSERT_EQ(1u, darkBlobs.size());
        EXPECT_NEAR(lightBlobs[0].pt.x, darkBlobs[0].pt.x, 1e-3);
        EXPECT_NEAR(lightBlobs[0].pt.y, darkBlobs[0].pt.y, 1e-3);
    }
}

// With default parameters maxArea hides the image border only on images larger than ~71x71.
TEST(Features2d_BlobDetector, bug_24388_default_params_small_image)
{
    cv::Mat image = cv::Mat(cv::Size(60, 60), CV_8UC1, cv::Scalar(255));
    cv::circle(image, Point(33, 32), 12, cv::Scalar(0), -1);
    std::vector<KeyPoint> keypoints;

    SimpleBlobDetector::create()->detect(image, keypoints);
    ASSERT_EQ(1u, keypoints.size());
    EXPECT_NEAR(33.0, keypoints[0].pt.x, 1e-3);
    EXPECT_NEAR(32.0, keypoints[0].pt.y, 1e-3);
}
}} // namespace
