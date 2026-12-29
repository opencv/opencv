// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "test_precomp.hpp"

namespace opencv_test { namespace {

// Example 5.3 of Lehavi-Osserman (arXiv:2501.13058), where the depths are known exactly.
static void example53(std::vector<Point3d>& P, std::vector<Point2d>& p, double depths[4])
{
    P = { Point3d(0, 0, 0), Point3d(1, 0, 0), Point3d(1, 1, 0), Point3d(0, 0, 3) };
    const Vec3d L[4] = { Vec3d(2, 1, 1), Vec3d(17, 9, 13), Vec3d(11, 12, 15), Vec3d(8, -11, 16) };
    const double zA[4] = { 1, 5.0 / 3, 4.0 / 3, 3 };  // depths with point 3 on the optical axis
    const Vec3d q3(L[3][0] / L[3][2], L[3][1] / L[3][2], 1);
    p.resize(4);
    for (int i = 0; i < 4; i++)
    {
        p[i] = Point2d(L[i][0] / L[i][2], L[i][1] / L[i][2]);
        depths[i] = cv::norm(q3) / Vec3d(p[i].x, p[i].y, 1).dot(q3) * zA[i];  // Proposition 4.3
    }
}

static Matx33d cameraMatrix800() { return Matx33d(800, 0, 320, 0, 800, 240, 0, 0, 1); }

// Random pose looking at a point cloud around the origin, which stays in front of the camera.
static void randomPose(RNG& rng, Vec3d& rvec, Vec3d& tvec)
{
    Vec3d axis(rng.gaussian(1), rng.gaussian(1), rng.gaussian(1));
    rvec = axis * (rng.uniform(0.0, CV_PI) / cv::norm(axis));
    tvec = Vec3d(rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5), rng.uniform(4.0, 8.0));
}

static double rotationErrorDeg(const Vec3d& r1, const Vec3d& r2)
{
    Matx33d R1, R2;
    cv::Rodrigues(r1, R1);
    cv::Rodrigues(r2, R2);
    const Matx33d M = R1.t() * R2;
    const double c = (M(0, 0) + M(1, 1) + M(2, 2) - 1) / 2;
    return std::acos(std::max(-1.0, std::min(1.0, c))) * 180 / CV_PI;
}

TEST(Calib3d_SolveLOP4P, example_5_3)
{
    std::vector<Point3d> P;
    std::vector<Point2d> p;
    double expected[4];
    example53(P, p, expected);

    Mat rvec, tvec, depths;
    const double err = solveLOP4P(P, p, Matx33d::eye(), noArray(), rvec, tvec, depths);
    EXPECT_LT(err, 1e-9);
    ASSERT_EQ(depths.total(), 4u);
    for (int i = 0; i < 4; i++)
        EXPECT_NEAR(depths.at<double>(i), expected[i], 1e-9 * expected[i]) << "point " << i;

    // the pose brings each object point onto its ray, at the expected depth
    Matx33d R;
    cv::Rodrigues(rvec, R);
    for (int i = 0; i < 4; i++)
    {
        const Vec3d X = R * Vec3d(P[i].x, P[i].y, P[i].z) + Vec3d(tvec);
        EXPECT_LT(cv::norm(X - Vec3d(p[i].x, p[i].y, 1) * expected[i]), 1e-9) << "point " << i;
    }
}

TEST(Calib3d_SolveLOP4P, float_and_double_input)
{
    std::vector<Point3d> P;
    std::vector<Point2d> p;
    double expected[4];
    example53(P, p, expected);
    std::vector<Point3f> Pf(P.begin(), P.end());
    std::vector<Point2f> pf(p.begin(), p.end());

    Mat rvec, tvec, rvecF, tvecF;
    EXPECT_LT(solveLOP4P(P, p, Matx33d::eye(), noArray(), rvec, tvec), 1e-9);
    EXPECT_LT(solveLOP4P(Pf, pf, Matx33f::eye(), noArray(), rvecF, tvecF), 1e-5);
    EXPECT_LE(cvtest::norm(rvec, rvecF, NORM_INF), 1e-5);
    EXPECT_LE(cvtest::norm(tvec, tvecF, NORM_INF), 1e-5);
}

TEST(Calib3d_SolveLOP4P, wrong_number_of_points)
{
    std::vector<Point3d> P(5, Point3d(0, 0, 1));
    std::vector<Point2d> p(5, Point2d(0, 0));
    Mat rvec, tvec;
    EXPECT_THROW(solveLOP4P(P, p, Matx33d::eye(), noArray(), rvec, tvec), cv::Exception);
    EXPECT_THROW(solvePnP(P, p, Matx33d::eye(), noArray(), rvec, tvec, false, SOLVEPNP_LOP4P), cv::Exception);
}

// Object points with no determined pose are reported as a failure, not as a wrong pose.
TEST(Calib3d_SolveLOP4P, degenerate_object_points)
{
    const Matx33d K = cameraMatrix800();
    const Vec3d rgt(0.3, -0.2, 0.5), tgt(0.1, -0.2, 6.0);
    const std::vector<std::vector<Point3d> > cases = {
        { Point3d(0.5, 0.2, 0.1), Point3d(0.5, 0.2, 0.1), Point3d(0.5, 0.2, 0.1), Point3d(0.5, 0.2, 0.1) },  // one point
        { Point3d(0, 0, 0), Point3d(1, 0, 0), Point3d(1, 0, 0), Point3d(0, 1, 0.5) },                        // two coincide
        { Point3d(0, 0, 0), Point3d(1, 0, 0), Point3d(2, 0, 0), Point3d(3, 0, 0) },                          // on a line
        { Point3d(0.1, 0.2, 0.3), Point3d(0.4, 0.1, 0.9), Point3d(0.7, 0.0, 1.5), Point3d(-0.2, 0.3, -0.3) } // on a line
    };
    for (size_t c = 0; c < cases.size(); c++)
        for (int useFloat = 0; useFloat < 2; useFloat++)
        {
            std::vector<Point2d> p;
            projectPoints(cases[c], rgt, tgt, K, noArray(), p);
            Mat P = Mat(cases[c]).clone(), rvec, tvec;
            if (useFloat)
                P.convertTo(P, CV_32F);
            EXPECT_TRUE(cvIsInf(solveLOP4P(P, p, K, noArray(), rvec, tvec))) << "case " << c << ", float " << useFloat;
            EXPECT_TRUE(rvec.empty()) << "case " << c << ", float " << useFloat;
            EXPECT_FALSE(solvePnP(P, p, K, noArray(), rvec, tvec, false, SOLVEPNP_LOP4P)) << "case " << c;
            std::vector<Mat> rvecs, tvecs;
            EXPECT_EQ(solvePnPGeneric(P, p, K, noArray(), rvecs, tvecs, false, SOLVEPNP_LOP4P), 0) << "case " << c;
        }
}

// Noiseless random scenes, with lens distortion.
TEST(Calib3d_SolveLOP4P, random_poses)
{
    RNG rng(0x5eed);
    const Matx33d K = cameraMatrix800();
    const Vec<double, 5> dist(-0.1, 0.01, 0.001, -0.001, 0);
    const int N = 2000;
    int failed = 0, imprecise = 0;
    for (int iter = 0; iter < N; iter++)
    {
        std::vector<Point3d> P(4);
        for (auto& X : P)
            X = Point3d(rng.uniform(-1., 1.), rng.uniform(-1., 1.), rng.uniform(-1., 1.));
        Vec3d rgt, tgt;
        randomPose(rng, rgt, tgt);
        std::vector<Point2d> p;
        projectPoints(P, rgt, tgt, K, dist, p);

        Mat rvec, tvec;
        const double measure = solveLOP4P(P, p, K, dist, rvec, tvec);   // in pixels; the data are exact
        if (!(measure < 1e-3))
        {
            failed++;
            continue;
        }
        const double eR = rotationErrorDeg(Vec3d(rvec), rgt), et = cv::norm(Vec3d(tvec) - tgt);
        EXPECT_LT(eR, 1e-2);
        EXPECT_LT(et, 1e-3);
        imprecise += eR > 1e-4 || et > 1e-5;
    }
    // on x86-64 (AVX2 and SSE2 paths) no sample fails and none is imprecise
    EXPECT_LE(failed, N / 200);
    EXPECT_LE(imprecise, N / 200);
}

// Configurations that are degenerate for some other solvers.
TEST(Calib3d_SolveLOP4P, coplanar_and_three_collinear)
{
    RNG rng(0x2bad);
    const Matx33d K = cameraMatrix800();
    for (int kind = 0; kind < 2; kind++)
    {
        const int N = 1000;
        int good = 0;
        for (int iter = 0; iter < N; iter++)
        {
            std::vector<Point3d> P(4);
            if (kind == 0)
                for (auto& X : P)
                {
                    const double a = rng.uniform(0., 2 * CV_PI);
                    X = Point3d(std::cos(a), std::sin(a), 0);
                }
            else
            {
                P[0] = Point3d(1, 0, 0); P[1] = Point3d(-1, 0, 0);
                P[2] = Point3d(rng.uniform(-0.8, 0.8), 0, 0);
                P[3] = Point3d(rng.uniform(-1., 1.), rng.uniform(-1., 1.), rng.uniform(-1., 1.));
            }
            Vec3d rgt, tgt;
            randomPose(rng, rgt, tgt);
            std::vector<Point2d> p;
            projectPoints(P, rgt, tgt, K, noArray(), p);
            Mat rvec, tvec;
            if (cvIsInf(solveLOP4P(P, p, K, noArray(), rvec, tvec)) == 0 &&
                rotationErrorDeg(Vec3d(rvec), rgt) < 1e-3 && cv::norm(Vec3d(tvec) - tgt) < 1e-4)
                good++;
        }
        // on x86-64: 964 or 965 coplanar samples and all three-collinear samples, depending on the SIMD path;
        // the remaining coplanar ones are close to degenerate and come out imprecise
        EXPECT_GE(good, N * (kind == 0 ? 94 : 99) / 100) << (kind == 0 ? "coplanar" : "three collinear");
    }
}

// The returned measure is in pixels: a few times the image noise for correct correspondences, and
// much larger when one correspondence is wrong, at any distance of the object. solvePnPRansac
// rejects a sample when the measure is more than 3 times the inlier threshold.
TEST(Calib3d_SolveLOP4P, measure_separates_correct_from_mismatched)
{
    RNG rng(0xbad5eed);
    const Matx33d K = cameraMatrix800();
    const double sigma = 0.5, inlierThreshold = 3 * sigma;
    for (double distance : { 4.0, 16.0 })
    {
        const int N = 1000;
        int correctKept = 0, wrongRejected = 0;
        std::vector<double> correct;
        for (int iter = 0; iter < 2 * N; iter++)
        {
            const bool wrong = iter >= N;
            std::vector<Point3d> P(4);
            for (auto& X : P)
                X = Point3d(rng.uniform(-1., 1.), rng.uniform(-1., 1.), rng.uniform(-1., 1.));
            Vec3d rgt, tgt;
            randomPose(rng, rgt, tgt);
            tgt[2] = distance;
            std::vector<Point2d> p;
            projectPoints(P, rgt, tgt, K, noArray(), p);
            for (auto& x : p)
                x += Point2d(rng.gaussian(sigma), rng.gaussian(sigma));
            if (wrong)
                p[rng.uniform(0, 4)] = Point2d(rng.uniform(0., 640.), rng.uniform(0., 480.));
            Mat rvec, tvec;
            const double measure = solveLOP4P(P, p, K, noArray(), rvec, tvec);
            const bool reject = !(measure <= 3 * inlierThreshold);
            if (wrong) wrongRejected += reject; else { correctKept += !reject; correct.push_back(measure); }
        }
        std::sort(correct.begin(), correct.end());
        // on x86-64: 81-82% of correct samples kept, 99% of wrong samples rejected; the median measure of
        // correct samples is 3.0 (near) and 1.9 (far) times the noise
        EXPECT_GE(correctKept, N * 75 / 100) << "distance " << distance;
        EXPECT_GE(wrongRejected, N * 97 / 100) << "distance " << distance;
        EXPECT_GT(correct[N / 2], 1.0 * sigma) << "distance " << distance;
        EXPECT_LT(correct[N / 2], 5.0 * sigma) << "distance " << distance;
    }
}

TEST(Calib3d_SolveLOP4P, solvePnP_flag)
{
    RNG rng(0x1234);
    const Matx33d K = cameraMatrix800();
    std::vector<Point3f> P(4);
    for (auto& X : P)
        X = Point3f(rng.uniform(-1.f, 1.f), rng.uniform(-1.f, 1.f), rng.uniform(-1.f, 1.f));
    Vec3d rgt, tgt;
    randomPose(rng, rgt, tgt);
    std::vector<Point2f> p;
    projectPoints(P, rgt, tgt, K, noArray(), p);

    Mat rvec0, tvec0, rvec, tvec;
    const double measure = solveLOP4P(P, p, K, noArray(), rvec0, tvec0);
    ASSERT_LT(measure, 1e-2);  // pixels; the image points are float
    ASSERT_TRUE(solvePnP(P, p, K, noArray(), rvec, tvec, false, SOLVEPNP_LOP4P));
    EXPECT_LE(cvtest::norm(rvec, rvec0, NORM_INF), 1e-12);
    EXPECT_LE(cvtest::norm(tvec, tvec0, NORM_INF), 1e-12);

    std::vector<Mat> rvecs, tvecs;
    std::vector<double> reprojErr;
    EXPECT_EQ(solvePnPGeneric(P, p, K, noArray(), rvecs, tvecs, false, SOLVEPNP_LOP4P,
                              noArray(), noArray(), reprojErr), 1);
    ASSERT_EQ(reprojErr.size(), 1u);
    EXPECT_LT(reprojErr[0], 1e-2);  // pixels; the image points are float

    // exactly 4 points in solvePnPRansac: solved directly
    std::vector<int> inliers;
    ASSERT_TRUE(solvePnPRansac(P, p, K, noArray(), rvec, tvec, false, 100, 1.f, 0.99, inliers, SOLVEPNP_LOP4P));
    EXPECT_EQ(inliers.size(), 4u);
    EXPECT_LE(cvtest::norm(rvec, rvec0, NORM_INF), 1e-12);
}

TEST(Calib3d_SolveLOP4P, solvePnPRansac_with_outliers)
{
    RNG rng(0xfeed);
    const Matx33d K = cameraMatrix800();
    const Matx33f Kf = K;
    for (int trial = 0; trial < 10; trial++)
    {
        const int n = 300, nOutliers = n * 3 / 10;
        std::vector<Point3f> P(n);
        for (auto& X : P)
            X = Point3f(rng.uniform(-1.f, 1.f), rng.uniform(-1.f, 1.f), rng.uniform(-1.f, 1.f));
        Vec3d rgt, tgt;
        randomPose(rng, rgt, tgt);
        std::vector<Point2f> p;
        projectPoints(P, rgt, tgt, K, noArray(), p);
        for (int i = 0; i < n; i++)
        {
            if (i < nOutliers)
                p[i] = Point2f(rng.uniform(0.f, 640.f), rng.uniform(0.f, 480.f));
            else
                p[i] += Point2f((float)rng.gaussian(0.3), (float)rng.gaussian(0.3));
        }

        Mat rvec, tvec;
        std::vector<int> inliers;
        // single and double precision camera matrices, in turn
        ASSERT_TRUE(solvePnPRansac(P, p, trial % 2 ? Mat(Kf) : Mat(K), noArray(), rvec, tvec, false, 1000, 2.f,
                                   0.999, inliers, SOLVEPNP_LOP4P)) << "trial " << trial;
        int trueInliers = 0;
        for (int i : inliers)
            trueInliers += i >= nOutliers;
        // on x86-64: all 210 true inliers and no false one; rotation error up to 0.19 degrees without the
        // final polish (builds without LAPACK and Eigen), up to 0.04 with it
        EXPECT_LT(rotationErrorDeg(Vec3d(rvec), rgt), 0.5) << "trial " << trial;
        EXPECT_LT(cv::norm(Vec3d(tvec) - tgt), 0.05) << "trial " << trial;
        EXPECT_GE(trueInliers, (n - nOutliers) * 95 / 100) << "trial " << trial;
        EXPECT_LE((int)inliers.size() - trueInliers, 5) << "trial " << trial;
    }
}

}} // namespace
