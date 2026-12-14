// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "test_precomp.hpp"
#include "opencv2/video/background_segm.hpp"

namespace opencv_test { namespace {

using namespace cv;

///////////////////////// MOG2 //////////////////////////////
TEST(BackgroundSubtractorMOG2, KnownForegroundMaskShadowsTrue)
{
    Ptr<BackgroundSubtractorMOG2> mog2 = createBackgroundSubtractorMOG2(500, 16, true);

    //Black Frame
    Mat input = Mat::zeros(480,640 , CV_8UC3);

    //White Rectangle
    Mat knownFG = Mat::zeros(input.size(), CV_8U);

    rectangle(knownFG, Rect(3,3,5,5), Scalar(255,255,255), -1);

    Mat output;
    mog2->apply(input, knownFG, output);

    for(int y = 3; y < 8; y++)
    {
        for (int x = 3; x < 8; x++){
            EXPECT_EQ(255,output.at<uchar>(y,x)) << "Expected foreground at (" << x << "," << y << ")";
        }
    }
}

TEST(BackgroundSubtractorMOG2, KnownForegroundMaskShadowsFalse)
{
    Ptr<BackgroundSubtractorMOG2> mog2 = createBackgroundSubtractorMOG2(500, 16, false);

    //Black Frame
    Mat input = Mat::zeros(480,640 , CV_8UC3);

    //White Rectangle
    Mat knownFG = Mat::zeros(input.size(), CV_8U);

    rectangle(knownFG, Rect(3,3,5,5), Scalar(255,255,255), FILLED);

    Mat output;
    mog2->apply(input, knownFG, output);

    for(int y = 3; y < 8; y++)
    {
        for (int x = 3; x < 8; x++){
            EXPECT_EQ(255,output.at<uchar>(y,x)) << "Expected foreground at (" << x << "," << y << ")";
        }
    }
}

///////////////////////// KNN //////////////////////////////

TEST(BackgroundSubtractorKNN, KnownForegroundMaskShadowsTrue)
{
    Ptr<BackgroundSubtractorKNN> knn = createBackgroundSubtractorKNN(500, 400.0, true);

    //Black Frame
    Mat input = Mat::zeros(480,640 , CV_8UC3);

    //White Rectangle
    Mat knownFG = Mat::zeros(input.size(), CV_8U);

    rectangle(knownFG, Rect(3,3,5,5), Scalar(255,255,255), FILLED);

    Mat output;
    knn->apply(input, knownFG, output);

    for(int y = 3; y < 8; y++)
    {
        for (int x = 3; x < 8; x++){
            EXPECT_EQ(255,output.at<uchar>(y,x)) << "Expected foreground at (" << x << "," << y << ")";
        }
    }
}

TEST(BackgroundSubtractorKNN, KnownForegroundMaskShadowsFalse)
{
    Ptr<BackgroundSubtractorKNN> knn = createBackgroundSubtractorKNN(500, 400.0, false);

    //Black Frame
    Mat input = Mat::zeros(480,640 , CV_8UC3);

    //White Rectangle
    Mat knownFG = Mat::zeros(input.size(), CV_8U);

    rectangle(knownFG, Rect(3,3,5,5), Scalar(255,255,255), FILLED);

    Mat output;
    knn->apply(input, knownFG, output);

    for(int y = 3; y < 8; y++)
    {
        for (int x = 3; x < 8; x++){
            EXPECT_EQ(255,output.at<uchar>(y,x)) << "Expected foreground at (" << x << "," << y << ")";
        }
    }
}

TEST(BackgroundSubtractorKNN, KnownForegroundMaskDoesNotUpdateModel)
{
    const Size sz(16, 16);
    const Rect fgRect(4, 4, 8, 8);
    const Vec3b bgColor(50, 50, 50);
    const Vec3b fgColor(200, 200, 200);

    Mat bgFrame(sz, CV_8UC3, Scalar(bgColor[0], bgColor[1], bgColor[2]));
    Mat fgFrame = bgFrame.clone();
    fgFrame(fgRect).setTo(Scalar(fgColor[0], fgColor[1], fgColor[2]));

    Mat knownFG = Mat::zeros(sz, CV_8UC1);
    knownFG(fgRect).setTo(255);

    Ptr<BackgroundSubtractorKNN> knn = createBackgroundSubtractorKNN(20, 400.0, false);
    Mat fgmask;
    for (int i = 0; i < 15; ++i)
        knn->apply(bgFrame, fgmask);

    for (int i = 0; i < 30; ++i)
        knn->apply(fgFrame, knownFG, fgmask, 0.2);

    Mat bgImg;
    knn->getBackgroundImage(bgImg);
    EXPECT_EQ(bgImg.at<Vec3b>(8, 8), bgColor);
    EXPECT_EQ(bgImg.at<Vec3b>(0, 0), bgColor);

    // Without knownFG and with learningRate=0, masked region must still be detected as foreground.
    knn->apply(fgFrame, fgmask, 0.0);
    EXPECT_EQ(countNonZero(fgmask(fgRect)), fgRect.area());
    EXPECT_EQ(fgmask.at<uchar>(0, 0), 0);
}

template <typename Subtractor>
static void verifyKnownForegroundMaskUMat(const Ptr<Subtractor>& bgsub)
{
    const Size sz(16, 16);
    const Rect fgRect(4, 4, 8, 8);
    const Vec3b bgColor(50, 50, 50);
    const Vec3b fgColor(200, 200, 200);

    Mat bgFrame(sz, CV_8UC3, Scalar(bgColor[0], bgColor[1], bgColor[2]));
    Mat fgFrame = bgFrame.clone();
    fgFrame(fgRect).setTo(Scalar(fgColor[0], fgColor[1], fgColor[2]));

    Mat knownFG = Mat::zeros(sz, CV_8UC1);
    knownFG(fgRect).setTo(255);

    UMat fgmaskUMat;
    for (int i = 0; i < 15; ++i)
        bgsub->apply(bgFrame, fgmaskUMat);

    for (int i = 0; i < 30; ++i)
    {
        bgsub->apply(fgFrame, knownFG, fgmaskUMat, 0.2);
        Mat fgmaskMat = fgmaskUMat.getMat(ACCESS_READ);
        ASSERT_EQ(countNonZero(fgmaskMat(fgRect)), fgRect.area());
        ASSERT_EQ(fgmaskMat.at<uchar>(0, 0), 0);
    }

    Mat bgImg;
    bgsub->getBackgroundImage(bgImg);
    EXPECT_EQ(bgImg.at<Vec3b>(8, 8), bgColor);
    EXPECT_EQ(bgImg.at<Vec3b>(0, 0), bgColor);

    // Without knownFG and with learningRate=0, masked region must still be detected as foreground.
    bgsub->apply(fgFrame, fgmaskUMat, 0.0);
    {
        Mat fgmaskMat = fgmaskUMat.getMat(ACCESS_READ);
        EXPECT_EQ(countNonZero(fgmaskMat(fgRect)), fgRect.area());
        EXPECT_EQ(fgmaskMat.at<uchar>(0, 0), 0);
    }

    // Enabling shadows must update the masked kernel cleanly without resetting the model.
    bgsub->setDetectShadows(true);
    bgsub->apply(fgFrame, knownFG, fgmaskUMat, 0.0);
    {
        Mat fgmaskMat = fgmaskUMat.getMat(ACCESS_READ);
        EXPECT_EQ(countNonZero(fgmaskMat(fgRect)), fgRect.area());
        EXPECT_EQ(fgmaskMat.at<uchar>(0, 0), 0);
    }
}

TEST(BackgroundSubtractorKNN, KnownForegroundMaskUMat)
{
    verifyKnownForegroundMaskUMat(createBackgroundSubtractorKNN(20, 400.0, false));
}

TEST(BackgroundSubtractorMOG2, KnownForegroundMaskUMat)
{
    verifyKnownForegroundMaskUMat(createBackgroundSubtractorMOG2(20, 16.0, false));
}

}} // namespace
/* End of file. */
