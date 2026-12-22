// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "test_precomp.hpp"
#include "test_solvepnp_utils.hpp"

namespace opencv_test { namespace {

typedef testing::TestWithParam<bool> Calib3d_SolvePnP_IterativeFarOrigin;

TEST_P(Calib3d_SolvePnP_IterativeFarOrigin, accuracy)
{
    const bool useGuess = GetParam();
    const Matx33d K(800, 0, 320, 0, 800, 240, 0, 0, 1);
    const Point3d off(3e5, 9e5, 8e5);
    const std::vector<Point3d> obj = pnpTestCube(20.0, off);
    const Vec3d rGT(1.2, -0.4, 0.3);
    Matx33d R;
    cv::Rodrigues(rGT, R);
    const Vec3d tGT = Vec3d(0.5, -0.3, 80.0) - R * Vec3d(off);
    std::vector<Point2d> img, proj;
    projectPoints(obj, rGT, tGT, K, noArray(), img);

    Mat rvec, tvec;
    if (useGuess)
    {
        // a guess 0.2 degree off that keeps the object centroid in place (image-consistent)
        Matx33d dR;
        cv::Rodrigues(Vec3d(0.0035, 0, 0), dR);
        const Matx33d Rg = R * dR;
        Point3d c(0, 0, 0);
        for (const Point3d& p : obj) c += p;
        c *= 1.0 / obj.size();
        Vec3d rg;
        cv::Rodrigues(Rg, rg);
        const Vec3d tg = tGT + R * Vec3d(c) - Rg * Vec3d(c) + Vec3d(0.05, 0.05, 0.05);
        rvec = Mat(rg).clone();
        tvec = Mat(tg).clone();
    }

    ASSERT_TRUE(solvePnP(obj, img, K, noArray(), rvec, tvec, useGuess, SOLVEPNP_ITERATIVE));
    EXPECT_LE(rotationDistanceInf(rvec, rGT), 1e-6);
    projectPoints(obj, rvec, tvec, K, noArray(), proj);
    EXPECT_LE(cvtest::norm(proj, img, NORM_L2) / std::sqrt((double)proj.size()), 1e-3);
}

INSTANTIATE_TEST_CASE_P(/**/, Calib3d_SolvePnP_IterativeFarOrigin, testing::Bool());

}} // namespace
