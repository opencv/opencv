// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "test_precomp.hpp"
#include "opencv2/geometry.hpp"
#include "opencv2/stitching/detail/autocalib.hpp"
#include <cmath>
#include <limits>

namespace opencv_test { namespace {

static void addSymmetricPair(int n, int i, int j, int N, const Mat& H_ij,
                             std::vector<detail::MatchesInfo>& matches)
{
    detail::MatchesInfo& m = matches[i * n + j];
    m.src_img_idx = i;
    m.dst_img_idx = j;
    m.num_inliers = N;
    m.confidence = 2.0;
    m.inliers_mask.assign(N, 1);
    m.matches.clear();
    m.matches.reserve(N);
    for (int k = 0; k < N; ++k)
        m.matches.emplace_back(k, k, 0.0f);
    m.H = H_ij.clone();

    detail::MatchesInfo& md = matches[j * n + i];
    md = m;
    md.src_img_idx = j;
    md.dst_img_idx = i;
    if (!m.H.empty())
        md.H = m.H.inv();
    for (auto& dm : md.matches)
        std::swap(dm.queryIdx, dm.trainIdx);
}

static void buildMatchesGrid(int n, int N, const std::vector<detail::ImageFeatures>& features,
                             bool compute_homography, Size img_size,
                             std::vector<detail::MatchesInfo>& matches)
{
    matches.assign(n * n, detail::MatchesInfo());
    for (int i = 0; i < n; ++i)
    {
        for (int j = i + 1; j < n; ++j)
        {
            Mat H;
            if (compute_homography)
            {
                std::vector<Point2f> p1(N), p2(N);
                for (int k = 0; k < N; ++k)
                {
                    p1[k] = features[i].keypoints[k].pt - Point2f(img_size.width * 0.5f, img_size.height * 0.5f);
                    p2[k] = features[j].keypoints[k].pt - Point2f(img_size.width * 0.5f, img_size.height * 0.5f);
                }
                H = findHomography(p1, p2, 0);
            }
            else
            {
                H = Mat::eye(3, 3, CV_64F);
            }
            addSymmetricPair(n, i, j, N, H, matches);
        }
    }
}

static void buildPureRotationData(int n, double focal_true, double noise_sigma, double angle_step,
                                  unsigned seed, std::vector<detail::ImageFeatures>& features,
                                  std::vector<detail::MatchesInfo>& matches)
{
    features.assign(n, detail::ImageFeatures());
    RNG rng(seed);
    const int N = 50;
    const Size sz(640, 480);
    std::vector<Point3d> pts3d(N);
    for (int k = 0; k < N; ++k)
    {
        double az = rng.uniform(-0.8, 0.8);
        double el = rng.uniform(-0.4, 0.4);
        pts3d[k] = Point3d(std::sin(az) * std::cos(el), std::sin(el), std::cos(az) * std::cos(el));
    }

    for (int i = 0; i < n; ++i)
    {
        features[i].img_idx = i;
        features[i].img_size = sz;
        double angle = (i - (n - 1) * 0.5) * angle_step;
        Matx33d R(std::cos(angle), 0, std::sin(angle),
                  0, 1, 0,
                  -std::sin(angle), 0, std::cos(angle));
        for (int k = 0; k < N; ++k)
        {
            Point3d pc(R(0, 0) * pts3d[k].x + R(0, 1) * pts3d[k].y + R(0, 2) * pts3d[k].z,
                       R(1, 0) * pts3d[k].x + R(1, 1) * pts3d[k].y + R(1, 2) * pts3d[k].z,
                       R(2, 0) * pts3d[k].x + R(2, 1) * pts3d[k].y + R(2, 2) * pts3d[k].z);
            double u = focal_true * (pc.x / pc.z) + sz.width * 0.5 + (noise_sigma > 0 ? rng.gaussian(noise_sigma) : 0.0);
            double v = focal_true * (pc.y / pc.z) + sz.height * 0.5 + (noise_sigma > 0 ? rng.gaussian(noise_sigma) : 0.0);
            features[i].keypoints.emplace_back(Point2f(static_cast<float>(u), static_cast<float>(v)), 1.0f);
        }
    }

    buildMatchesGrid(n, N, features, true, sz, matches);
}

static void buildPerturbedNearIdenticalData(int n, unsigned seed,
                                            std::vector<detail::ImageFeatures>& features,
                                            std::vector<detail::MatchesInfo>& matches)
{
    features.assign(n, detail::ImageFeatures());
    RNG rng(seed);
    const int N = 30;
    const Size sz(640, 480);
    for (int i = 0; i < n; ++i)
    {
        features[i].img_idx = i;
        features[i].img_size = sz;
        for (int k = 0; k < N; ++k)
        {
            double x = rng.uniform(50.0, 590.0);
            double y = rng.uniform(50.0, 430.0);
            if (i > 0)
            {
                x += (k % 2 == 0) ? rng.gaussian(12.0) : rng.gaussian(0.5);
                y += (k % 2 == 0) ? rng.gaussian(12.0) : rng.gaussian(0.5);
            }
            features[i].keypoints.emplace_back(Point2f(static_cast<float>(x), static_cast<float>(y)), 1.0f);
        }
    }

    buildMatchesGrid(n, N, features, true, sz, matches);
}

static Mat makeRichSyntheticTexture(Size sz, unsigned seed)
{
    Mat img(sz, CV_8UC3, Scalar(40, 40, 40));
    RNG rng(seed);
    for (int i = 0; i < 600; ++i)
    {
        Point c(rng.uniform(0, sz.width), rng.uniform(0, sz.height));
        int r = rng.uniform(6, 40);
        Scalar col(rng.uniform(20, 255), rng.uniform(20, 255), rng.uniform(20, 255));
        if (i % 3 == 0)
            circle(img, c, r, col, -1);
        else if (i % 3 == 1)
            rectangle(img, Rect(c.x - r / 2, c.y - r / 2, r, r), col, -1);
        else
            line(img, c, Point(c.x + rng.uniform(-30, 30), c.y + rng.uniform(-30, 30)), col, 2);
    }
    return img;
}

static void buildZeroOriginRotationData(int n, double focal_true, double noise_sigma_px,
                                        double angle_step, unsigned seed,
                                        std::vector<detail::ImageFeatures>& features,
                                        std::vector<detail::MatchesInfo>& matches)
{
    features.assign(n, detail::ImageFeatures());
    RNG rng(seed);
    const int N = 30;
    std::vector<Point3d> pts3d(N);
    for (int k = 0; k < N; ++k)
    {
        double az = rng.uniform(-0.5, 0.5);
        double el = rng.uniform(-0.35, 0.35);
        pts3d[k] = Point3d(std::sin(az) * std::cos(el), std::sin(el), std::cos(az) * std::cos(el));
    }

    for (int i = 0; i < n; ++i)
    {
        features[i].img_idx = i;
        features[i].img_size = Size(0, 0);
        double angle = (i - (n - 1) * 0.5) * angle_step;
        Matx33d R(std::cos(angle), 0, std::sin(angle),
                  0, 1, 0,
                  -std::sin(angle), 0, std::cos(angle));
        for (int k = 0; k < N; ++k)
        {
            Point3d pc(R(0, 0) * pts3d[k].x + R(0, 2) * pts3d[k].z,
                       pts3d[k].y,
                       R(2, 0) * pts3d[k].x + R(2, 2) * pts3d[k].z);
            double nx = (noise_sigma_px > 0.0) ? rng.gaussian(noise_sigma_px * (focal_true / 600.0)) : 0.0;
            double ny = (noise_sigma_px > 0.0) ? rng.gaussian(noise_sigma_px * (focal_true / 600.0)) : 0.0;
            features[i].keypoints.emplace_back(
                Point2f(static_cast<float>(focal_true * (pc.x / pc.z) + nx),
                        static_cast<float>(focal_true * (pc.y / pc.z) + ny)), 1.0f);
        }
    }

    buildMatchesGrid(n, N, features, false, Size(0, 0), matches);
}

static void expectMatExact(const Mat& before, const Mat& after)
{
    ASSERT_EQ(before.type(), after.type());
    ASSERT_EQ(before.size(), after.size());
    if (before.empty())
        return;
    for (int r = 0; r < before.rows; ++r)
    {
        for (int c = 0; c < before.cols; ++c)
        {
            if (before.type() == CV_32F)
            {
                const float va = before.at<float>(r, c);
                const float vb = after.at<float>(r, c);
                if (std::isnan(va))
                    EXPECT_TRUE(std::isnan(vb));
                else
                    EXPECT_FLOAT_EQ(va, vb);
            }
            else if (before.type() == CV_64F)
            {
                const double va = before.at<double>(r, c);
                const double vb = after.at<double>(r, c);
                if (std::isnan(va))
                    EXPECT_TRUE(std::isnan(vb));
                else
                    EXPECT_DOUBLE_EQ(va, vb);
            }
            else
            {
                EXPECT_DOUBLE_EQ(0.0, cv::norm(before, after, NORM_INF));
                return;
            }
        }
    }
}

static std::vector<detail::CameraParams> cloneCameras(const std::vector<detail::CameraParams>& cameras)
{
    std::vector<detail::CameraParams> copy(cameras.size());
    for (size_t i = 0; i < cameras.size(); ++i)
    {
        copy[i] = cameras[i];
        copy[i].R = cameras[i].R.clone();
        copy[i].t = cameras[i].t.clone();
    }
    return copy;
}

static void expectCamerasUnchanged(const std::vector<detail::CameraParams>& before,
                                   const std::vector<detail::CameraParams>& after)
{
    ASSERT_EQ(before.size(), after.size());
    for (size_t i = 0; i < before.size(); ++i)
    {
        if (std::isnan(before[i].focal))
            EXPECT_TRUE(std::isnan(after[i].focal));
        else
            EXPECT_DOUBLE_EQ(before[i].focal, after[i].focal);
        expectMatExact(before[i].R, after[i].R);
        expectMatExact(before[i].t, after[i].t);
    }
}

TEST(BundleAdjusterRay, RejectsNegativeFocal)
{
    for (int n : {2, 8})
    {
        std::vector<detail::ImageFeatures> features;
        std::vector<detail::MatchesInfo> matches;
        buildPureRotationData(n, 600.0, 0.0, 0.12, 42, features, matches);

        for (int rtype : {CV_32F, CV_64F})
        {
            for (bool all_negative : {false, true})
            {
                std::vector<detail::CameraParams> cameras(n);
                for (int i = 0; i < n; ++i)
                {
                    cameras[i].focal = (all_negative || i == 0) ? -500.0 : 500.0;
                    cameras[i].ppx = 320.0;
                    cameras[i].ppy = 240.0;
                    cameras[i].R = Mat::eye(3, 3, rtype);
                    cameras[i].t = Mat::ones(3, 1, rtype) * (i + 1.0);
                }
                auto before = cloneCameras(cameras);

                detail::BundleAdjusterRay ba;
                ba.setConfThresh(1.0);
                EXPECT_FALSE(ba(features, matches, cameras));
                expectCamerasUnchanged(before, cameras);
            }
        }
    }
}

TEST(BundleAdjusterRay, RejectsZeroFocal)
{
    for (int n : {2, 8})
    {
        std::vector<detail::ImageFeatures> features;
        std::vector<detail::MatchesInfo> matches;
        buildPureRotationData(n, 600.0, 0.0, 0.12, 43, features, matches);

        for (int rtype : {CV_32F, CV_64F})
        {
            for (bool all_zero : {false, true})
            {
                std::vector<detail::CameraParams> cameras(n);
                for (int i = 0; i < n; ++i)
                {
                    cameras[i].focal = (all_zero || i == 0) ? 0.0 : 500.0;
                    cameras[i].ppx = 320.0;
                    cameras[i].ppy = 240.0;
                    cameras[i].R = Mat::eye(3, 3, rtype);
                    cameras[i].t = Mat::ones(3, 1, rtype) * (i + 1.0);
                }
                auto before = cloneCameras(cameras);

                detail::BundleAdjusterRay ba;
                ba.setConfThresh(1.0);
                EXPECT_FALSE(ba(features, matches, cameras));
                expectCamerasUnchanged(before, cameras);
            }
        }
    }
}

TEST(BundleAdjusterRay, RejectsNaNAndInfFocal)
{
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double pinf = std::numeric_limits<double>::infinity();
    const double ninf = -std::numeric_limits<double>::infinity();

    for (int n : {2, 8})
    {
        std::vector<detail::ImageFeatures> features;
        std::vector<detail::MatchesInfo> matches;
        buildPureRotationData(n, 600.0, 0.0, 0.12, 44, features, matches);

        for (int rtype : {CV_32F, CV_64F})
        {
            for (double bad_f : {qnan, pinf, ninf})
            {
                for (bool all_invalid : {false, true})
                {
                    std::vector<detail::CameraParams> cameras(n);
                    for (int i = 0; i < n; ++i)
                    {
                        cameras[i].focal = (all_invalid || i == 0) ? bad_f : 500.0;
                        cameras[i].ppx = 320.0;
                        cameras[i].ppy = 240.0;
                        cameras[i].R = Mat::eye(3, 3, rtype);
                        cameras[i].t = Mat::ones(3, 1, rtype) * (i + 1.0);
                    }
                    auto before = cloneCameras(cameras);

                    detail::BundleAdjusterRay ba;
                    ba.setConfThresh(1.0);
                    EXPECT_FALSE(ba(features, matches, cameras));
                    expectCamerasUnchanged(before, cameras);
                }
            }
        }
    }
}

TEST(BundleAdjusterRay, NormalPureRotationZeroNoise)
{
    for (int n : {2, 8})
    {
        std::vector<detail::ImageFeatures> features;
        std::vector<detail::MatchesInfo> matches;
        buildPureRotationData(n, 600.0, 0.0, 0.12, 100 + n, features, matches);

        std::vector<detail::CameraParams> cameras;
        detail::HomographyBasedEstimator estimator;
        ASSERT_TRUE(estimator(features, matches, cameras));
        for (auto& cam : cameras)
        {
            Mat R;
            cam.R.convertTo(R, CV_32F);
            cam.R = R;
        }

        detail::BundleAdjusterRay ba;
        ba.setConfThresh(1.0);
        ASSERT_TRUE(ba(features, matches, cameras));
        for (const auto& cam : cameras)
        {
            EXPECT_TRUE(std::isfinite(cam.focal));
            EXPECT_NEAR(cam.focal, 600.0, 0.1);
        }
    }
}

TEST(BundleAdjusterRay, NormalPureRotationLowNoise)
{
    std::vector<detail::ImageFeatures> features;
    std::vector<detail::MatchesInfo> matches;
    buildPureRotationData(8, 600.0, 0.3, 0.12, 108, features, matches);

    std::vector<detail::CameraParams> cameras;
    detail::HomographyBasedEstimator estimator;
    ASSERT_TRUE(estimator(features, matches, cameras));
    for (auto& cam : cameras)
    {
        Mat R;
        cam.R.convertTo(R, CV_32F);
        cam.R = R;
    }

    detail::BundleAdjusterRay ba;
    ba.setConfThresh(1.0);
    ASSERT_TRUE(ba(features, matches, cameras));
    for (const auto& cam : cameras)
    {
        EXPECT_TRUE(std::isfinite(cam.focal));
        EXPECT_GT(cam.focal, 0.0);
        EXPECT_NEAR(cam.focal, 600.0, 2.0);
    }
}

TEST(Autocalib, FocalsFromHomographyRejectsDegenerateAndInf)
{
    // Pure translation: zero perspective terms (d1 = 0, d2 = 0)
    {
        Mat H(Matx33d(1, 0, 50, 0, 1, 10, 0, 0, 1));
        double f0 = -1.0, f1 = -1.0;
        bool f0_ok = true, f1_ok = true;
        detail::focalsFromHomography(H, f0, f1, f0_ok, f1_ok);
        EXPECT_FALSE(f0_ok);
        EXPECT_FALSE(f1_ok);
    }

    // v1 = 0/0 (NaN) on f0 while v2 = 500^2 > 0 is valid
    {
        Mat H(Matx33d(2.0, 0.0, 0.0, 0.0, 1.0, std::sqrt(3.0) * 500.0, 0.0, 1e-3, 1.0));
        double f0 = -1.0, f1 = -1.0;
        bool f0_ok = false, f1_ok = false;
        detail::focalsFromHomography(H, f0, f1, f0_ok, f1_ok);
        EXPECT_TRUE(f0_ok);
        EXPECT_TRUE(std::isfinite(f0) && f0 > 0.0);
        EXPECT_NEAR(500.0, f0, 1e-6);
        EXPECT_TRUE(f1_ok);
        EXPECT_TRUE(std::isfinite(f1) && f1 > 0.0);
    }

    // Orthogonal columns in upper-left 2x2: previously produced f0_ok=true, f0=+Inf
    {
        Mat H(Matx33d(0.9, 0.1, 10, -0.1, 0.9, 20, 0, 1e-6, 1));
        double f0 = -1.0, f1 = -1.0;
        bool f0_ok = true, f1_ok = true;
        detail::focalsFromHomography(H, f0, f1, f0_ok, f1_ok);
        EXPECT_FALSE(f0_ok);
        EXPECT_FALSE(f1_ok);

        std::vector<detail::ImageFeatures> features(2);
        features[0].img_idx = 0;
        features[0].img_size = Size(640, 480);
        features[1].img_idx = 1;
        features[1].img_size = Size(640, 480);
        std::vector<detail::MatchesInfo> matches(4);
        matches[1].src_img_idx = 0;
        matches[1].dst_img_idx = 1;
        matches[1].H = H;

        std::vector<double> focals;
        detail::estimateFocal(features, matches, focals);
        ASSERT_EQ(focals.size(), 2u);
        for (double f : focals)
        {
            EXPECT_TRUE(std::isfinite(f));
            EXPECT_GT(f, 0.0);
            EXPECT_DOUBLE_EQ(1120.0, f); // width(640) + height(480) naive fallback
        }
    }

    // One-valid-candidate combinations (v1 = +Inf or negative while v2 > 0 is finite, and vice versa)
    {
        // f0: d1=0, d2=1 -> v1 = +Inf (invalid), v2 = 400^2 - 10^2 (valid) -> f0_ok=true
        // f1: d1=0, d2=1 -> v1 = NaN (invalid), v2 = -1 (invalid) -> f1_ok=false
        Mat H(Matx33d(0.0, 1.0, -10.0,
                      0.0, 0.0, 400.0,
                      0.0, 1.0, 1.0));
        double f0 = -1.0, f1 = -1.0;
        bool f0_ok = false, f1_ok = true;
        detail::focalsFromHomography(H, f0, f1, f0_ok, f1_ok);
        EXPECT_TRUE(f0_ok);
        EXPECT_TRUE(std::isfinite(f0) && f0 > 0.0);
        EXPECT_NEAR(std::sqrt(159900.0), f0, 1e-6);
        EXPECT_FALSE(f1_ok);
    }

    // estimateFocal near DBL_MAX: f0 ~ 1.3379e154, f1 ~ 1.3396e154 (f0*f1 close to DBL_MAX)
    {
        Mat H(Matx33d(1.1, 0.0, 0.0,
                      0.0, 0.7, 1.135e154,
                      0.0, 1.0e-154, 1.0));
        double f0 = -1.0, f1 = -1.0;
        bool f0_ok = false, f1_ok = false;
        detail::focalsFromHomography(H, f0, f1, f0_ok, f1_ok);
        EXPECT_TRUE(f0_ok);
        EXPECT_TRUE(f1_ok);
        EXPECT_TRUE(std::isfinite(f0) && f0 > 1e153);
        EXPECT_TRUE(std::isfinite(f1) && f1 > 1e153);

        std::vector<detail::ImageFeatures> features(2);
        features[0].img_idx = 0;
        features[0].img_size = Size(640, 480);
        features[1].img_idx = 1;
        features[1].img_size = Size(640, 480);
        std::vector<detail::MatchesInfo> matches(4);
        matches[1].src_img_idx = 0;
        matches[1].dst_img_idx = 1;
        matches[1].H = H;

        std::vector<double> focals;
        detail::estimateFocal(features, matches, focals);
        ASSERT_EQ(2u, focals.size());
        for (double f : focals)
        {
            EXPECT_TRUE(std::isfinite(f));
            EXPECT_GT(f, 1e153);
        }
    }
}

TEST(StitcherModes, SyntheticPanoramaAndScans)
{
    Mat tex = makeRichSyntheticTexture(Size(1600, 900), 2026);
    const double f = 700.0;
    const Size view_sz(640, 480);
    Matx33d K(f, 0, view_sz.width * 0.5,
              0, f, view_sz.height * 0.5,
              0, 0, 1);
    Matx33d K_src(f, 0, tex.cols * 0.5,
                  0, f, tex.rows * 0.5,
                  0, 0, 1);

    std::vector<Mat> views;
    for (int i = -1; i <= 1; ++i)
    {
        double angle = i * 0.25;
        Matx33d R(std::cos(angle), 0, std::sin(angle),
                  0, 1, 0,
                  -std::sin(angle), 0, std::cos(angle));
        Matx33d H = K * R * K_src.inv();
        Mat view;
        warpPerspective(tex, view, Mat(H), view_sz, INTER_LINEAR, BORDER_CONSTANT);
        views.push_back(view);
    }

    {
        Ptr<Stitcher> stitcher = Stitcher::create(Stitcher::PANORAMA);
        Mat pano;
        ASSERT_EQ(Stitcher::OK, stitcher->stitch(views, pano));
        EXPECT_FALSE(pano.empty());
        for (const auto& cam : stitcher->cameras())
        {
            EXPECT_TRUE(std::isfinite(cam.focal));
            EXPECT_GT(cam.focal, 0.0);
        }
    }

    {
        std::vector<Mat> scans;
        for (int i = 0; i < 3; ++i)
            scans.push_back(tex(Rect(200 + i * 150, 150, 640, 480)).clone());
        Ptr<Stitcher> stitcher = Stitcher::create(Stitcher::SCANS);
        Mat pano;
        ASSERT_EQ(Stitcher::OK, stitcher->stitch(scans, pano));
        EXPECT_FALSE(pano.empty());
        for (const auto& cam : stitcher->cameras())
            EXPECT_DOUBLE_EQ(1.0, cam.focal);
    }

    // Negative end-to-end PANORAMA check: piecewise shifted pair rejects cleanly instead of crashing or emitting [1x1]
    {
        Mat v0 = tex(Rect(300, 200, 640, 480)).clone();
        Mat v1 = v0.clone();
        Mat top = v1(Rect(0, 0, 640, 240));
        warpAffine(v0(Rect(0, 0, 640, 240)), top, Mat(Matx23d(1, 0, 15, 0, 1, 0)), top.size());
        Ptr<Stitcher> stitcher = Stitcher::create(Stitcher::PANORAMA);
        Mat pano;
        EXPECT_EQ(Stitcher::ERR_CAMERA_PARAMS_ADJUST_FAIL, stitcher->stitch(std::vector<Mat>{v0, v1}, pano));
        EXPECT_TRUE(pano.empty());
    }
}

static void buildSceneData(int n, double focal_true, double noise_sigma, double parallax_tx,
                           double depth_min, double depth_max, double angle_step,
                           unsigned seed, std::vector<detail::ImageFeatures>& features,
                           std::vector<detail::MatchesInfo>& matches)
{
    features.assign(n, detail::ImageFeatures());
    RNG rng(seed);
    const int N = 50;
    const Size sz(640, 480);
    std::vector<Point3d> pts3d(N);
    for (int k = 0; k < N; ++k)
    {
        double az = rng.uniform(-0.6, 0.6);
        double el = rng.uniform(-0.4, 0.4);
        double d = (depth_max > depth_min) ? rng.uniform(depth_min, depth_max) : depth_min;
        pts3d[k] = Point3d(d * std::sin(az) * std::cos(el), d * std::sin(el), d * std::cos(az) * std::cos(el));
    }

    for (int i = 0; i < n; ++i)
    {
        features[i].img_idx = i;
        features[i].img_size = sz;
        double angle = (i - (n - 1) * 0.5) * angle_step;
        Matx33d R(std::cos(angle), 0, std::sin(angle),
                  0, 1, 0,
                  -std::sin(angle), 0, std::cos(angle));
        Point3d C((i - (n - 1) * 0.5) * parallax_tx, 0.0, 0.0);
        for (int k = 0; k < N; ++k)
        {
            Point3d pw = pts3d[k] - C;
            Point3d pc(R(0, 0) * pw.x + R(0, 1) * pw.y + R(0, 2) * pw.z,
                       R(1, 0) * pw.x + R(1, 1) * pw.y + R(1, 2) * pw.z,
                       R(2, 0) * pw.x + R(2, 1) * pw.y + R(2, 2) * pw.z);
            double u = focal_true * (pc.x / pc.z) + sz.width * 0.5 + (noise_sigma > 0 ? rng.gaussian(noise_sigma) : 0.0);
            double v = focal_true * (pc.y / pc.z) + sz.height * 0.5 + (noise_sigma > 0 ? rng.gaussian(noise_sigma) : 0.0);
            features[i].keypoints.emplace_back(Point2f(static_cast<float>(u), static_cast<float>(v)), 1.0f);
        }
    }

    buildMatchesGrid(n, N, features, true, sz, matches);
}

TEST(BundleAdjusterRay, PreservesInputCamerasOnTrialFailure)
{
    for (const auto& c : {std::make_pair(2, 7u), std::make_pair(8, 16u)})
    {
        std::vector<detail::ImageFeatures> features;
        std::vector<detail::MatchesInfo> matches;
        buildPerturbedNearIdenticalData(c.first, c.second, features, matches);

        for (int rtype : {CV_32F, CV_64F})
        {
            for (double focal_offset : {0.0, 1.25})
            {
                std::vector<detail::CameraParams> cameras;
                detail::HomographyBasedEstimator estimator;
                ASSERT_TRUE(estimator(features, matches, cameras));
                for (size_t i = 0; i < cameras.size(); ++i)
                {
                    Mat R;
                    cameras[i].R.convertTo(R, rtype);
                    cameras[i].R = R;
                    cameras[i].t = Mat::ones(3, 1, rtype) * (i + 1.0);
                    cameras[i].focal += static_cast<double>(i) * focal_offset;
                    ASSERT_TRUE(std::isfinite(cameras[i].focal));
                    ASSERT_GT(cameras[i].focal, 0.0);
                }

                auto cameras_before = cloneCameras(cameras);

                detail::BundleAdjusterRay ba;
                ba.setConfThresh(1.0);
                EXPECT_FALSE(ba(features, matches, cameras));
                expectCamerasUnchanged(cameras_before, cameras);
            }
        }
    }
}

TEST(BundleAdjusterRay, ExtremelySmallAndLargeFiniteFocals)
{
    for (int n : {2, 8})
    {
        std::vector<detail::ImageFeatures> features;
        std::vector<detail::MatchesInfo> matches;
        buildPureRotationData(n, 600.0, 0.0, 0.08, 200 + n, features, matches);

        // Contradictory scale mismatch (f_true = 600 keypoints vs tiny camera focals) crosses zero and rolls back
        for (double tiny_f : {1e-4, 1e-12, 1e-15, 1e-200, std::numeric_limits<double>::min()})
        {
            for (int rtype : {CV_32F, CV_64F})
            {
                std::vector<detail::CameraParams> cameras(n);
                for (int i = 0; i < n; ++i)
                {
                    cameras[i].focal = tiny_f;
                    cameras[i].ppx = 320.0;
                    cameras[i].ppy = 240.0;
                    cameras[i].R = Mat::eye(3, 3, rtype);
                    cameras[i].t = Mat::ones(3, 1, rtype) * (i + 1.0);
                }
                auto before = cloneCameras(cameras);
                detail::BundleAdjusterRay ba;
                ba.setConfThresh(1.0);
                EXPECT_FALSE(ba(features, matches, cameras));
                expectCamerasUnchanged(before, cameras);
            }
        }

        // Large focals where squared residual energy / J^T*J overflows double must reject cleanly
        for (double huge_f : {1e154, 1e200, 1e307, std::numeric_limits<double>::max()})
        {
            for (int rtype : {CV_32F, CV_64F})
            {
                std::vector<detail::CameraParams> cameras(n);
                for (int i = 0; i < n; ++i)
                {
                    double angle = (i - (n - 1) * 0.5) * 0.08;
                    Mat R64(Matx33d(std::cos(angle), 0.0, std::sin(angle),
                                    0.0, 1.0, 0.0,
                                    -std::sin(angle), 0.0, std::cos(angle)));
                    R64.convertTo(cameras[i].R, rtype);
                    cameras[i].t = Mat::ones(3, 1, rtype) * (i + 1.0);
                    cameras[i].focal = huge_f;
                    cameras[i].ppx = 320.0;
                    cameras[i].ppy = 240.0;
                }
                auto before = cloneCameras(cameras);
                detail::BundleAdjusterRay ba;
                ba.setConfThresh(1.0);
                EXPECT_FALSE(ba(features, matches, cameras));
                expectCamerasUnchanged(before, cameras);
            }
        }
    }

    // Isolate Jacobian Frobenius overflow with identically zero residuals (all cameras aligned at R=I)
    {
        const int n = 8;
        std::vector<detail::ImageFeatures> features(n);
        const Size sz(640, 480);
        const int N = 40;
        RNG rng(777);
        for (int k = 0; k < N; ++k)
        {
            Point2f pt(rng.uniform(100.f, 540.f), rng.uniform(100.f, 380.f));
            for (int i = 0; i < n; ++i)
            {
                features[i].img_idx = i;
                features[i].img_size = sz;
                features[i].keypoints.emplace_back(pt, 1.0f);
            }
        }
        std::vector<detail::MatchesInfo> matches;
        buildMatchesGrid(n, N, features, false, Size(0, 0), matches);
        std::vector<detail::CameraParams> cameras(n);
        for (int i = 0; i < n; ++i)
        {
            cameras[i].focal = 1e155;
            cameras[i].ppx = 320.0;
            cameras[i].ppy = 240.0;
            cameras[i].R = Mat::eye(3, 3, CV_32F);
            cameras[i].t = Mat::ones(3, 1, CV_32F) * static_cast<float>(i + 1);
        }
        auto before = cloneCameras(cameras);
        detail::BundleAdjusterRay ba;
        ba.setConfThresh(1.0);
        EXPECT_FALSE(ba(features, matches, cameras));
        expectCamerasUnchanged(before, cameras);
    }

    // Normalized / small-focal camera optimization (validates continuous relative-step Jacobian)
    for (double f_true : {1.0, 0.02})
    {
        const int n = 3;
        const int N = 50;
        std::vector<detail::ImageFeatures> features(n);
        RNG rng(888);
        std::vector<Point3d> pts3d(N);
        for (int k = 0; k < N; ++k)
        {
            double az = rng.uniform(-0.6, 0.6);
            double el = rng.uniform(-0.4, 0.4);
            pts3d[k] = Point3d(std::sin(az) * std::cos(el), std::sin(el), std::cos(az) * std::cos(el));
        }
        for (int i = 0; i < n; ++i)
        {
            features[i].img_idx = i;
            features[i].img_size = Size(0, 0);
            double angle = (i - 1) * 0.12;
            Matx33d R(std::cos(angle), 0, std::sin(angle),
                      0, 1, 0,
                      -std::sin(angle), 0, std::cos(angle));
            for (int k = 0; k < N; ++k)
            {
                Point3d pc(R(0, 0) * pts3d[k].x + R(0, 2) * pts3d[k].z,
                           pts3d[k].y,
                           R(2, 0) * pts3d[k].x + R(2, 2) * pts3d[k].z);
                features[i].keypoints.emplace_back(
                    Point2f(static_cast<float>(f_true * (pc.x / pc.z)),
                            static_cast<float>(f_true * (pc.y / pc.z))), 1.0f);
            }
        }
        std::vector<detail::MatchesInfo> matches;
        buildMatchesGrid(n, N, features, false, Size(0, 0), matches);
        std::vector<detail::CameraParams> cameras(n);
        for (int i = 0; i < n; ++i)
        {
            double angle = (i - 1) * 0.12;
            Matx33f R(static_cast<float>(std::cos(angle)), 0.f, static_cast<float>(std::sin(angle)),
                      0.f, 1.f, 0.f,
                      static_cast<float>(-std::sin(angle)), 0.f, static_cast<float>(std::cos(angle)));
            cameras[i].focal = f_true * 0.8;
            cameras[i].R = Mat(R);
        }
        detail::BundleAdjusterRay ba;
        ba.setConfThresh(1.0);
        ASSERT_TRUE(ba(features, matches, cameras));
        for (const auto& cam : cameras)
            EXPECT_NEAR(f_true, cam.focal, f_true * 1e-3);
    }
}

TEST(BundleAdjusterRay, RejectsInvalidInputsRotationsAndEmptyEdges)
{
    std::vector<detail::ImageFeatures> features;
    std::vector<detail::MatchesInfo> matches;
    buildPureRotationData(3, 600.0, 0.0, 0.1, 303, features, matches);

    detail::BundleAdjusterRay ba;
    ba.setConfThresh(1.0);

    // Empty and mismatched inputs
    {
        std::vector<detail::CameraParams> empty_cams;
        std::vector<detail::ImageFeatures> empty_feats;
        std::vector<detail::MatchesInfo> empty_matches;
        EXPECT_FALSE(ba(empty_feats, empty_matches, empty_cams));

        std::vector<detail::CameraParams> two_cams(2);
        EXPECT_FALSE(ba(features, matches, two_cams));

        std::vector<detail::CameraParams> three_cams(3);
        std::vector<detail::MatchesInfo> short_matches(4);
        EXPECT_FALSE(ba(features, short_matches, three_cams));
    }

    // Invalid rotation matrices
    {
        for (int rtype : {CV_32F, CV_64F})
        {
            std::vector<detail::CameraParams> base(3);
            for (int i = 0; i < 3; ++i)
            {
                base[i].focal = 600.0;
                base[i].ppx = 320.0;
                base[i].ppy = 240.0;
                base[i].R = Mat::eye(3, 3, rtype);
                base[i].t = Mat::ones(3, 1, rtype) * (i + 1.0);
            }

            auto cams_nan = cloneCameras(base);
            if (rtype == CV_32F)
                cams_nan[1].R.at<float>(0, 0) = std::numeric_limits<float>::quiet_NaN();
            else
                cams_nan[1].R.at<double>(0, 0) = std::numeric_limits<double>::quiet_NaN();
            auto before_nan = cloneCameras(cams_nan);
            EXPECT_FALSE(ba(features, matches, cams_nan));
            expectCamerasUnchanged(before_nan, cams_nan);

            auto cams_inf = cloneCameras(base);
            if (rtype == CV_32F)
                cams_inf[1].R.at<float>(0, 0) = std::numeric_limits<float>::infinity();
            else
                cams_inf[1].R.at<double>(0, 0) = std::numeric_limits<double>::infinity();
            auto before_inf = cloneCameras(cams_inf);
            EXPECT_FALSE(ba(features, matches, cams_inf));
            expectCamerasUnchanged(before_inf, cams_inf);

            auto cams_empty = cloneCameras(base);
            cams_empty[1].R = Mat();
            auto before_empty = cloneCameras(cams_empty);
            EXPECT_FALSE(ba(features, matches, cams_empty));
            expectCamerasUnchanged(before_empty, cams_empty);

            auto cams_type = cloneCameras(base);
            cams_type[1].R = Mat::eye(3, 3, CV_8U);
            auto before_type = cloneCameras(cams_type);
            EXPECT_FALSE(ba(features, matches, cams_type));
            expectCamerasUnchanged(before_type, cams_type);
        }
    }

    // High confidence threshold filtering out all edges (0 correspondences)
    {
        for (int rtype : {CV_32F, CV_64F})
        {
            std::vector<detail::CameraParams> cameras(3);
            for (int i = 0; i < 3; ++i)
            {
                cameras[i].focal = 600.0;
                cameras[i].ppx = 320.0;
                cameras[i].ppy = 240.0;
                cameras[i].R = Mat::eye(3, 3, rtype);
                cameras[i].t = Mat::ones(3, 1, rtype) * (i + 1.0);
            }
            auto before = cloneCameras(cameras);
            detail::BundleAdjusterRay ba_high;
            ba_high.setConfThresh(10.0);
            EXPECT_FALSE(ba_high(features, matches, cameras));
            expectCamerasUnchanged(before, cameras);
        }
    }
}

TEST(BundleAdjusterRay, HighParallaxAndMultiCameraConfigurations)
{
    for (int n : {3, 5, 8})
    {
        // Moderate translation parallax (tx = 0.15, depth 4..8) remains well-posed across multi-camera configs
        std::vector<detail::ImageFeatures> features_p;
        std::vector<detail::MatchesInfo> matches_p;
        buildSceneData(n, 600.0, 0.0, 0.15, 4.0, 8.0, 0.08, 400 + n, features_p, matches_p);

        std::vector<detail::CameraParams> cams_p(n);
        for (int i = 0; i < n; ++i)
        {
            double angle = (i - (n - 1) * 0.5) * 0.08;
            Matx33f R(static_cast<float>(std::cos(angle)), 0.f, static_cast<float>(std::sin(angle)),
                      0.f, 1.f, 0.f,
                      static_cast<float>(-std::sin(angle)), 0.f, static_cast<float>(std::cos(angle)));
            cams_p[i].focal = 600.0;
            cams_p[i].ppx = 320.0;
            cams_p[i].ppy = 240.0;
            cams_p[i].R = Mat(R);
        }
        detail::BundleAdjusterRay ba_p;
        ba_p.setConfThresh(1.0);
        ASSERT_TRUE(ba_p(features_p, matches_p, cams_p));
        for (const auto& cam : cams_p)
        {
            EXPECT_TRUE(std::isfinite(cam.focal));
            EXPECT_GT(cam.focal, 400.0);
            EXPECT_LT(cam.focal, 650.0);
            EXPECT_EQ(CV_32F, cam.R.type());
            EXPECT_TRUE(checkRange(cam.R, true));
        }

        // Noisy panorama with realistic HomographyBasedEstimator initialization
        std::vector<detail::ImageFeatures> features_n;
        std::vector<detail::MatchesInfo> matches_n;
        buildSceneData(n, 600.0, 1.0, 0.0, 5.0, 5.0, 0.1, 500 + n, features_n, matches_n);

        std::vector<detail::CameraParams> cams_n;
        detail::HomographyBasedEstimator estimator;
        ASSERT_TRUE(estimator(features_n, matches_n, cams_n));
        for (auto& cam : cams_n)
        {
            Mat R;
            cam.R.convertTo(R, CV_32F);
            cam.R = R;
        }
        detail::BundleAdjusterRay ba_n;
        ba_n.setConfThresh(1.0);
        ASSERT_TRUE(ba_n(features_n, matches_n, cams_n));
        for (const auto& cam : cams_n)
        {
            EXPECT_TRUE(std::isfinite(cam.focal));
            EXPECT_GT(cam.focal, 0.0);
            EXPECT_NEAR(cam.focal, 600.0, 5.0);
        }
    }

    // Extreme baseline parallax (8 cameras spanning baseline 5.6 > depth_min 2.0) breaks pure-rotation ray model and rolls back atomically
    {
        const int n = 8;
        std::vector<detail::ImageFeatures> features_x;
        std::vector<detail::MatchesInfo> matches_x;
        buildSceneData(n, 600.0, 0.0, 0.8, 2.0, 4.0, 0.08, 408, features_x, matches_x);

        std::vector<detail::CameraParams> cams_x(n);
        for (int i = 0; i < n; ++i)
        {
            double angle = (i - (n - 1) * 0.5) * 0.08;
            Matx33f R(static_cast<float>(std::cos(angle)), 0.f, static_cast<float>(std::sin(angle)),
                      0.f, 1.f, 0.f,
                      static_cast<float>(-std::sin(angle)), 0.f, static_cast<float>(std::cos(angle)));
            cams_x[i].focal = 600.0;
            cams_x[i].ppx = 320.0;
            cams_x[i].ppy = 240.0;
            cams_x[i].R = Mat(R);
            cams_x[i].t = Mat::ones(3, 1, CV_32F) * static_cast<float>(i + 1);
        }
        auto before_x = cloneCameras(cams_x);
        detail::BundleAdjusterRay ba_x;
        ba_x.setConfThresh(1.0);
        EXPECT_FALSE(ba_x(features_x, matches_x, cams_x));
        expectCamerasUnchanged(before_x, cams_x);
    }
}

TEST(BundleAdjusterSiblings, ReprojAffineAndAffinePartialPreserved)
{
    std::vector<detail::ImageFeatures> features;
    std::vector<detail::MatchesInfo> matches;
    buildPureRotationData(3, 600.0, 0.0, 0.1, 601, features, matches);

    {
        std::vector<detail::CameraParams> cameras;
        detail::HomographyBasedEstimator estimator;
        ASSERT_TRUE(estimator(features, matches, cameras));
        for (auto& cam : cameras)
        {
            Mat R;
            cam.R.convertTo(R, CV_32F);
            cam.R = R;
        }
        detail::BundleAdjusterReproj ba;
        ba.setConfThresh(1.0);
        ASSERT_TRUE(ba(features, matches, cameras));
        for (const auto& cam : cameras)
            EXPECT_NEAR(cam.focal, 600.0, 1.0);
    }

    // Pure 2D translation features for Affine and AffinePartial
    std::vector<detail::ImageFeatures> aff_feats(3);
    const Size sz(640, 480);
    const int N = 30;
    RNG rng(602);
    for (int k = 0; k < N; ++k)
    {
        float x = rng.uniform(120.f, 420.f);
        float y = rng.uniform(100.f, 380.f);
        for (int i = 0; i < 3; ++i)
        {
            aff_feats[i].img_idx = i;
            aff_feats[i].img_size = sz;
            aff_feats[i].keypoints.emplace_back(Point2f(x - i * 20.f, y - i * 5.f), 1.0f);
        }
    }
    std::vector<detail::MatchesInfo> aff_matches(9);
    for (int i = 0; i < 3; ++i)
    {
        for (int j = i + 1; j < 3; ++j)
        {
            Mat H(Matx33d(1.0, 0.0, (j - i) * 20.0,
                          0.0, 1.0, (j - i) * 5.0,
                          0.0, 0.0, 1.0));
            addSymmetricPair(3, i, j, N, H, aff_matches);
        }
    }

    for (bool partial : {false, true})
    {
        std::vector<detail::CameraParams> cameras(3);
        for (int i = 0; i < 3; ++i)
        {
            cameras[i].R = Mat(Matx33f(1.f, 0.f, i * 20.f,
                                        0.f, 1.f, i * 5.f,
                                        0.f, 0.f, 1.f));
        }
        Ptr<detail::BundleAdjusterBase> ba = partial
            ? Ptr<detail::BundleAdjusterBase>(makePtr<detail::BundleAdjusterAffinePartial>())
            : Ptr<detail::BundleAdjusterBase>(makePtr<detail::BundleAdjusterAffine>());
        ba->setConfThresh(1.0);
        ASSERT_TRUE((*ba)(aff_feats, aff_matches, cameras));
        for (const auto& cam : cameras)
        {
            EXPECT_EQ(Size(3, 3), cam.R.size());
            EXPECT_TRUE(checkRange(cam.R, true));
        }
    }
}

TEST(BundleAdjusterRay, DerivedSubclassEstimateRemainsProtected)
{
    std::vector<detail::ImageFeatures> features;
    std::vector<detail::MatchesInfo> matches;
    buildPureRotationData(3, 600.0, 0.0, 0.1, 601, features, matches);

    struct DerivedRay : public detail::BundleAdjusterRay
    {
        bool runProtected(const std::vector<detail::ImageFeatures>& f,
                          const std::vector<detail::MatchesInfo>& m,
                          std::vector<detail::CameraParams>& c)
        {
            return estimate(f, m, c);
        }
    };
    std::vector<detail::CameraParams> ray_cams(3);
    for (auto& c : ray_cams)
        c.focal = 500.0;
    DerivedRay d_ray;
    d_ray.setConfThresh(1.0);
    ASSERT_TRUE(d_ray.runProtected(features, matches, ray_cams));
    for (const auto& c : ray_cams)
        EXPECT_NEAR(600.0, c.focal, 1.0);
}

TEST(BundleAdjusterRay, SupportsCV64FRotationsAndAtomicRollback)
{
    // 1. Valid CV_64F default-constructed CameraParams::R succeeds and updates cameras
    {
        std::vector<detail::ImageFeatures> features;
        std::vector<detail::MatchesInfo> matches;
        buildPureRotationData(3, 600.0, 0.0, 0.12, 701, features, matches);

        std::vector<detail::CameraParams> cameras(3); // R defaults to CV_64F identity
        for (int i = 0; i < 3; ++i)
        {
            ASSERT_EQ(CV_64F, cameras[i].R.type());
            cameras[i].focal = 500.0;
            cameras[i].ppx = 320.0;
            cameras[i].ppy = 240.0;
        }

        detail::BundleAdjusterRay ba;
        ba.setConfThresh(1.0);
        ASSERT_TRUE(ba(features, matches, cameras));
        for (int i = 0; i < 3; ++i)
        {
            EXPECT_NEAR(600.0, cameras[i].focal, 0.5);
            EXPECT_EQ(CV_32F, cameras[i].R.type());
            EXPECT_TRUE(checkRange(cameras[i].R, true));
        }
        // Verify relative rotation between camera 0 and 1 was updated from I toward +-0.12 rad
        EXPECT_GT(cv::norm(cameras[1].R, Mat::eye(3, 3, CV_32F), NORM_INF), 0.05);
    }

    // 2. Rollback with both CV_64F and CV_32F rotations after mid-optimization failure (takes >0 steps before crossing zero)
    for (int depth : {CV_64F, CV_32F})
    {
        std::vector<detail::ImageFeatures> features;
        std::vector<detail::MatchesInfo> matches;
        buildSceneData(3, 600.0, 1.5, 0.0, 5.0, 5.0, 0.08, 123, features, matches);

        std::vector<detail::CameraParams> cameras(3);
        for (int i = 0; i < 3; ++i)
        {
            double angle = (i - 1) * 0.08;
            Mat R64 = Mat(Matx33d(std::cos(angle), 0.0, std::sin(angle),
                                  0.0, 1.0, 0.0,
                                  -std::sin(angle), 0.0, std::cos(angle)));
            R64.convertTo(cameras[i].R, depth);
            cameras[i].t = (depth == CV_64F) ? Mat::ones(3, 1, CV_64F) * (i + 1.0)
                                             : Mat::ones(3, 1, CV_32F) * static_cast<float>(i + 1);
            cameras[i].focal = 120.0;
            cameras[i].aspect = 1.0;
            cameras[i].ppx = 320.0;
            cameras[i].ppy = 240.0;
        }
        auto before = cloneCameras(cameras);

        detail::BundleAdjusterRay ba;
        ba.setConfThresh(1.0);
        EXPECT_FALSE(ba(features, matches, cameras));
        expectCamerasUnchanged(before, cameras);
    }
}

TEST(BundleAdjusterRay, NormalizesExtremeFiniteAndRejectsNonFiniteKeypoints)
{
    // Extreme finite coordinates (large dx/dy and large finite focal) remain overflow-free in normalizeRay
    {
        const int n = 2;
        const int N = 20;
        const double scale = 1e5;
        std::vector<detail::ImageFeatures> features(n);
        RNG rng(901);
        std::vector<Point3d> pts3d(N);
        for (int k = 0; k < N; ++k)
        {
            double az = rng.uniform(-0.5, 0.5), el = rng.uniform(-0.4, 0.4);
            pts3d[k] = Point3d(std::sin(az) * std::cos(el), std::sin(el), std::cos(az) * std::cos(el));
        }
        for (int i = 0; i < n; ++i)
        {
            features[i].img_idx = i;
            features[i].img_size = Size(0, 0);
            double angle = (i == 0 ? 0.0 : 0.25);
            Matx33d R(std::cos(angle), 0, std::sin(angle),
                      0, 1, 0,
                      -std::sin(angle), 0, std::cos(angle));
            for (int k = 0; k < N; ++k)
            {
                Point3d pc(R(0, 0) * pts3d[k].x + R(0, 2) * pts3d[k].z,
                           pts3d[k].y,
                           R(2, 0) * pts3d[k].x + R(2, 2) * pts3d[k].z);
                features[i].keypoints.emplace_back(
                    Point2f(static_cast<float>(scale * (pc.x / pc.z)),
                            static_cast<float>(scale * (pc.y / pc.z))), 1.0f);
            }
        }
        std::vector<detail::MatchesInfo> matches;
        buildMatchesGrid(n, N, features, false, Size(0, 0), matches);

        std::vector<detail::CameraParams> cameras(n);
        cameras[0].focal = scale * 0.9;
        cameras[0].R = Mat::eye(3, 3, CV_32F);
        cameras[1].focal = scale * 0.9;
        cameras[1].R = Mat(Matx33f(static_cast<float>(std::cos(0.25)), 0.f, static_cast<float>(std::sin(0.25)),
                                   0.f, 1.f, 0.f,
                                   static_cast<float>(-std::sin(0.25)), 0.f, static_cast<float>(std::cos(0.25))));
        detail::BundleAdjusterRay ba;
        ba.setConfThresh(1.0);
        ASSERT_TRUE(ba(features, matches, cameras));
        for (const auto& cam : cameras)
        {
            EXPECT_TRUE(std::isfinite(cam.focal));
            EXPECT_NEAR(scale, cam.focal, scale * 1e-2);
        }

        // Rotation refinement at scale 1e25 (requires normalizeRay input pre-scaling to avoid x^2+y^2+z^2 overflow)
        for (auto& feat : features)
            for (auto& kp : feat.keypoints)
                kp.pt *= 1e20f;
        cameras[0].focal = 1e25;
        cameras[0].R = Mat::eye(3, 3, CV_32F);
        cameras[1].focal = 1e25;
        cameras[1].R = Mat(Matx33f(static_cast<float>(std::cos(0.22)), 0.f, static_cast<float>(std::sin(0.22)),
                                   0.f, 1.f, 0.f,
                                   static_cast<float>(-std::sin(0.22)), 0.f, static_cast<float>(std::cos(0.22))));
        ASSERT_TRUE(ba(features, matches, cameras));
        for (const auto& cam : cameras)
        {
            EXPECT_TRUE(std::isfinite(cam.focal));
            EXPECT_GT(cam.focal, 0.0);
            EXPECT_TRUE(checkRange(cam.R, true));
        }
        EXPECT_NEAR(std::sin(0.25), std::abs(cameras[1].R.at<float>(0, 2)), 1e-3);
    }

    // Non-finite keypoint coordinates are rejected without modifying cameras
    {
        std::vector<detail::ImageFeatures> features;
        std::vector<detail::MatchesInfo> matches;
        buildPureRotationData(2, 600.0, 0.0, 0.12, 902, features, matches);
        features[0].keypoints[0].pt.x = std::numeric_limits<float>::quiet_NaN();

        std::vector<detail::CameraParams> cameras(2);
        cameras[0].focal = 600.0; cameras[0].ppx = 320.0; cameras[0].ppy = 240.0;
        cameras[0].R = Mat::eye(3, 3, CV_32F);
        cameras[0].t = Mat::ones(3, 1, CV_32F);
        cameras[1].focal = 600.0; cameras[1].ppx = 320.0; cameras[1].ppy = 240.0;
        cameras[1].R = Mat::eye(3, 3, CV_32F);
        cameras[1].t = Mat::ones(3, 1, CV_32F) * 2.0f;
        auto before = cloneCameras(cameras);

        detail::BundleAdjusterRay ba;
        ba.setConfThresh(1.0);
        EXPECT_FALSE(ba(features, matches, cameras));
        expectCamerasUnchanged(before, cameras);
    }
}

namespace {
struct BundleAdjusterAccessor : public detail::BundleAdjusterBase
{
    static void initState(detail::BundleAdjusterBase& ba,
                          const std::vector<detail::ImageFeatures>& features,
                          const std::vector<detail::MatchesInfo>& pairwise_matches,
                          const std::vector<detail::CameraParams>& cameras)
    {
        ba.*(&BundleAdjusterAccessor::num_images_) = static_cast<int>(features.size());
        ba.*(&BundleAdjusterAccessor::features_) = features.data();
        ba.*(&BundleAdjusterAccessor::pairwise_matches_) = pairwise_matches.data();
        (ba.*(&BundleAdjusterAccessor::setUpInitialCameraParams))(cameras);
        auto& edges = ba.*(&BundleAdjusterAccessor::edges_);
        const int n = ba.*(&BundleAdjusterAccessor::num_images_);
        const double thresh = ba.*(&BundleAdjusterAccessor::conf_thresh_);
        edges.clear();
        for (int i = 0; i < n - 1; ++i)
            for (int j = i + 1; j < n; ++j)
                if (pairwise_matches[i * n + j].confidence > thresh)
                    edges.emplace_back(i, j);
        int& total = ba.*(&BundleAdjusterAccessor::total_num_matches_);
        total = 0;
        for (const auto& e : edges)
            total += pairwise_matches[e.first * n + e.second].num_inliers;
    }
    static Mat& camParams(detail::BundleAdjusterBase& ba) { return ba.*(&BundleAdjusterAccessor::cam_params_); }
    static void callError(detail::BundleAdjusterBase& ba, Mat& err) { (ba.*(&BundleAdjusterAccessor::calcError))(err); }
    static void callJacobian(detail::BundleAdjusterBase& ba, Mat& jac) { (ba.*(&BundleAdjusterAccessor::calcJacobian))(jac); }
};
} // namespace

TEST(BundleAdjusterRay, JacobianAccuracyAndParamRestoration)
{
    std::vector<detail::ImageFeatures> features;
    std::vector<detail::MatchesInfo> matches;
    buildPureRotationData(2, 600.0, 0.0, 0.15, 950, features, matches);

    for (double f0 : {1e-155, 1e-100, 1e-15, 1e-12, 1e-9, 1e-6, 1e-3, 0.02, 0.5, 1.0, 10.0})
    {
        detail::BundleAdjusterRay ba;
        ba.setConfThresh(1.0);
        std::vector<detail::CameraParams> cameras(2);
        Matx33f R0(static_cast<float>(std::cos(0.05)), 0.f, static_cast<float>(std::sin(0.05)),
                   0.f, 1.f, 0.f,
                   static_cast<float>(-std::sin(0.05)), 0.f, static_cast<float>(std::cos(0.05)));
        Matx33f R1(static_cast<float>(std::cos(0.10)), 0.f, static_cast<float>(std::sin(0.10)),
                   0.f, 1.f, 0.f,
                   static_cast<float>(-std::sin(0.10)), 0.f, static_cast<float>(std::cos(0.10)));
        cameras[0].focal = f0; cameras[0].R = Mat(R0);
        cameras[1].focal = 600.0; cameras[1].R = Mat(R1);

        BundleAdjusterAccessor::initState(ba, features, matches, cameras);
        Mat before = BundleAdjusterAccessor::camParams(ba).clone();
        Mat jac;
        BundleAdjusterAccessor::callJacobian(ba, jac);
        EXPECT_DOUBLE_EQ(0.0, cv::norm(before, BundleAdjusterAccessor::camParams(ba), NORM_INF));
        ASSERT_TRUE(checkRange(jac, true));

        const double mult = std::sqrt(f0) * std::sqrt(600.0);
        Mat& cp = BundleAdjusterAccessor::camParams(ba);
        for (int col = 0; col < 4; ++col)
        {
            const double v = cp.at<double>(col, 0);
            const double h_ref = (col == 0) ? (1e-6 * v) : 1e-6;
            Mat e1, e2;
            cp.at<double>(col, 0) = v - h_ref;
            BundleAdjusterAccessor::callError(ba, e1);
            cp.at<double>(col, 0) = v + h_ref;
            BundleAdjusterAccessor::callError(ba, e2);
            cp.at<double>(col, 0) = v;
            ASSERT_TRUE(checkRange(e1, true) && checkRange(e2, true));

            double max_rel_f = 0.0;
            for (int r = 0; r < jac.rows; ++r)
            {
                const double d_ref = (e2.at<double>(r, 0) - e1.at<double>(r, 0)) / (2.0 * h_ref);
                const double abs_err = std::abs(jac.at<double>(r, col) - d_ref);
                if (col == 0 && std::abs(d_ref) > 1e-9 * mult)
                    max_rel_f = std::max(max_rel_f, abs_err / std::abs(d_ref));
                EXPECT_LE(abs_err, 1e-4 * std::abs(d_ref) + 1e-5 * mult);
            }
            if (col == 0)
                EXPECT_LT(max_rel_f, 1e-4);
        }
    }
}

TEST(BundleAdjusterRay, ExactZeroResidualOptimumTinyFocals)
{
    for (double f : {1e-155, 1e-200, 1e-300, std::numeric_limits<double>::min()})
    {
        std::vector<detail::ImageFeatures> features(2);
        std::vector<detail::CameraParams> cameras(2);
        for (int i = 0; i < 2; ++i)
        {
            features[i].img_size = Size(640, 480);
            for (int k = 0; k < 4; ++k)
                features[i].keypoints.emplace_back(Point2f(static_cast<float>(k), static_cast<float>(k)), 1.0f);
            cameras[i].focal = f;
            cameras[i].R = Mat::eye(3, 3, CV_64F);
        }
        std::vector<detail::MatchesInfo> matches;
        buildMatchesGrid(2, 4, features, false, Size(0, 0), matches);

        detail::BundleAdjusterRay ba;
        ba.setConfThresh(1.0);
        EXPECT_TRUE(ba(features, matches, cameras));
        for (const auto& cam : cameras)
        {
            EXPECT_DOUBLE_EQ(f, cam.focal);
            EXPECT_EQ(CV_32F, cam.R.type());
            EXPECT_DOUBLE_EQ(0.0, cv::norm(cam.R, Mat::eye(3, 3, CV_32F), NORM_INF));
        }
    }
}

TEST(BundleAdjusterRay, ScaleConsistentTinyFocalOptimization)
{
    for (double noise_px : {0.0, 0.25})
    {
        for (double f : {1e-2, 1e-4, 1e-8, 1e-12, 1e-15, 1e-20, 1e-40})
        {
            std::vector<detail::ImageFeatures> features;
            std::vector<detail::MatchesInfo> matches;
            buildZeroOriginRotationData(2, f, noise_px, 0.12, 2026, features, matches);

            std::vector<detail::CameraParams> cameras(2);
            cameras[0].focal = 0.9 * f;
            cameras[0].R = Mat::eye(3, 3, CV_32F);
            cameras[1].focal = 0.9 * f;
            cameras[1].R = Mat::eye(3, 3, CV_32F);

            detail::BundleAdjusterRay ba;
            ba.setConfThresh(1.0);
            ASSERT_TRUE(ba(features, matches, cameras));
            Mat Rrel = cameras[0].R.t() * cameras[1].R;
            EXPECT_NEAR(std::sin(0.12), std::abs(Rrel.at<float>(0, 2)), noise_px == 0.0 ? 1e-4 : 3e-3);
            for (const auto& cam : cameras)
            {
                EXPECT_TRUE(std::isfinite(cam.focal));
                EXPECT_NEAR(1.0, cam.focal / f, noise_px == 0.0 ? 1e-3 : 2e-2);
            }
        }
    }
}

TEST(BundleAdjusterRay, RejectsNonZeroResidualAndSolverUnderflow)
{
    for (double f : {1e-90, 1e-100, 1e-150, 1e-154, 1e-155, 1e-160, std::numeric_limits<double>::min()})
    {
        std::vector<detail::ImageFeatures> features(2);
        for (int i = 0; i < 2; ++i)
        {
            features[i].img_size = Size(0, 0);
            features[i].keypoints.emplace_back(Point2f(0.f, 0.f), 1.0f);
            features[i].keypoints.emplace_back(Point2f(0.f, 0.f), 1.0f);
        }
        std::vector<detail::CameraParams> cameras(2);
        cameras[0].focal = f;
        cameras[0].R = Mat::eye(3, 3, CV_64F);
        cameras[0].t = Mat::ones(3, 1, CV_64F);
        cameras[1].focal = f;
        cameras[1].R = Mat::eye(3, 3, CV_64F);
        cameras[1].R.at<double>(0, 0) = std::cos(0.12);
        cameras[1].R.at<double>(0, 2) = std::sin(0.12);
        cameras[1].R.at<double>(2, 0) = -std::sin(0.12);
        cameras[1].R.at<double>(2, 2) = std::cos(0.12);
        cameras[1].t = Mat::ones(3, 1, CV_64F) * 2.0;

        auto before = cloneCameras(cameras);

        std::vector<detail::MatchesInfo> matches;
        buildMatchesGrid(2, 2, features, false, Size(0, 0), matches);

        detail::BundleAdjusterRay ba;
        ba.setConfThresh(1.0);
        EXPECT_FALSE(ba(features, matches, cameras));
        expectCamerasUnchanged(before, cameras);
    }

    // Extreme sub-unit focal ratio (f0=0.5, f1=1e-290) hits !clampDiagonal Jacobian L2 cap and rolls back
    {
        std::vector<detail::ImageFeatures> features(2);
        RNG rng(456);
        for (int i = 0; i < 2; ++i)
        {
            features[i].img_size = Size(640, 480);
            for (int k = 0; k < 20; ++k)
                features[i].keypoints.emplace_back(Point2f(rng.uniform(50.f, 590.f), rng.uniform(50.f, 430.f)), 1.0f);
        }
        std::vector<detail::CameraParams> cameras(2);
        cameras[0].focal = 0.5;
        cameras[0].R = Mat::eye(3, 3, CV_64F);
        cameras[0].t = Mat::ones(3, 1, CV_64F);
        cameras[1].focal = 1e-290;
        cameras[1].R = Mat::eye(3, 3, CV_64F);
        cameras[1].t = Mat::ones(3, 1, CV_64F) * 2.0;
        auto before = cloneCameras(cameras);
        std::vector<detail::MatchesInfo> matches;
        buildMatchesGrid(2, 20, features, false, Size(0, 0), matches);

        detail::BundleAdjusterRay ba;
        ba.setConfThresh(1.0);
        EXPECT_FALSE(ba(features, matches, cameras));
        expectCamerasUnchanged(before, cameras);
    }
}

TEST(BundleAdjusterRay, SparseConnectedGraphAndRollback)
{
    const int n = 4;
    std::vector<detail::ImageFeatures> features;
    std::vector<detail::MatchesInfo> dense_matches;
    buildPureRotationData(n, 600.0, 0.0, 0.10, 709, features, dense_matches);

    // Keep only chain edges (0,1), (1,2), (2,3); leave non-adjacent pairs empty
    std::vector<detail::MatchesInfo> sparse_matches(n * n);
    for (int i = 0; i < n - 1; ++i)
        addSymmetricPair(n, i, i + 1, 50, dense_matches[i * n + (i + 1)].H, sparse_matches);

    {
        std::vector<detail::CameraParams> cameras(n);
        for (int i = 0; i < n; ++i)
        {
            double angle = (i - (n - 1) * 0.5) * 0.10;
            Matx33f R(static_cast<float>(std::cos(angle)), 0.f, static_cast<float>(std::sin(angle)),
                      0.f, 1.f, 0.f,
                      static_cast<float>(-std::sin(angle)), 0.f, static_cast<float>(std::cos(angle)));
            cameras[i].focal = 520.0;
            cameras[i].ppx = 320.0;
            cameras[i].ppy = 240.0;
            cameras[i].R = Mat(R);
        }
        detail::BundleAdjusterRay ba;
        ba.setConfThresh(1.0);
        ASSERT_TRUE(ba(features, sparse_matches, cameras));
        for (const auto& cam : cameras)
        {
            EXPECT_TRUE(std::isfinite(cam.focal));
            EXPECT_NEAR(600.0, cam.focal, 0.5);
            EXPECT_EQ(CV_32F, cam.R.type());
            EXPECT_TRUE(checkRange(cam.R, true));
        }
    }

    // Rollback on sparse connected graph when contradictory tiny focal drives zero crossing
    for (int rtype : {CV_32F, CV_64F})
    {
        std::vector<detail::CameraParams> cameras(n);
        for (int i = 0; i < n; ++i)
        {
            cameras[i].focal = 1e-4;
            cameras[i].ppx = 320.0;
            cameras[i].ppy = 240.0;
            cameras[i].R = Mat::eye(3, 3, rtype);
            cameras[i].t = Mat::ones(3, 1, rtype) * (i + 1.0);
        }
        auto before = cloneCameras(cameras);
        detail::BundleAdjusterRay ba;
        ba.setConfThresh(1.0);
        EXPECT_FALSE(ba(features, sparse_matches, cameras));
        expectCamerasUnchanged(before, cameras);
    }
}

TEST(BundleAdjusterRay, ConvergedNoisyCV64FRotationsSucceed)
{
    for (double f_true : {600.0, 1200.0})
    {
        const int n = 5;
        std::vector<detail::ImageFeatures> features;
        std::vector<detail::MatchesInfo> matches;
        buildSceneData(n, f_true, 2.0 * (f_true / 600.0), 0.0, 5.0, 5.0, 0.12, 300, features, matches);

        std::vector<detail::CameraParams> cameras(n);
        for (int i = 0; i < n; ++i)
        {
            double angle = (i - (n - 1) * 0.5) * 0.12;
            Matx33d R(std::cos(angle), 0.0, std::sin(angle),
                      0.0, 1.0, 0.0,
                      -std::sin(angle), 0.0, std::cos(angle));
            cameras[i].focal = f_true;
            cameras[i].ppx = 320.0;
            cameras[i].ppy = 240.0;
            cameras[i].R = Mat(R);
        }

        detail::BundleAdjusterRay ba;
        ba.setConfThresh(1.0);
        BundleAdjusterAccessor::initState(ba, features, matches, cameras);
        Mat& cp = BundleAdjusterAccessor::camParams(ba);
        const double f_scale = f_true;
        Mat opt = cp.clone();
        for (int i = 0; i < n; ++i)
            opt.at<double>(i * 4, 0) /= f_scale;

        const int nerrs = (n * (n - 1) / 2) * 50 * 3;
        auto cb = [&](InputOutputArray param, OutputArray err, OutputArray jac) -> bool {
            param.getMat().copyTo(cp);
            for (int i = 0; i < n; ++i)
                cp.at<double>(i * 4, 0) *= f_scale;
            if (jac.needed())
            {
                Mat jm = jac.getMat();
                BundleAdjusterAccessor::callJacobian(ba, jm);
                for (int i = 0; i < n; ++i)
                    jm.col(i * 4) *= f_scale;
            }
            if (err.needed())
            {
                Mat em = err.getMat();
                BundleAdjusterAccessor::callError(ba, em);
            }
            return true;
        };

        LevMarq::Settings settings = LevMarq::Settings()
            .setMaxIterations(2000)
            .setStepNormTolerance(1e-15)
            .setRelEnergyDeltaTolerance(0.0)
            .setMinGradientTolerance(1e-15)
            .setGeodesic(true);
        LevMarq solver(opt, cb, settings, noArray(), MatrixType::AUTO, VariableType::LINEAR, nerrs);
        LevMarq::Report rep = solver.optimize();
        ASSERT_TRUE(rep.found);

        opt.copyTo(cp);
        for (int i = 0; i < n; ++i)
        {
            cameras[i].focal = cp.at<double>(i * 4, 0) * f_scale;
            Mat rvec(3, 1, CV_64F);
            rvec.at<double>(0, 0) = cp.at<double>(i * 4 + 1, 0);
            rvec.at<double>(1, 0) = cp.at<double>(i * 4 + 2, 0);
            rvec.at<double>(2, 0) = cp.at<double>(i * 4 + 3, 0);
            Rodrigues(rvec, cameras[i].R);
            ASSERT_EQ(CV_64F, cameras[i].R.type());
        }

        auto converged_before = cloneCameras(cameras);
        ASSERT_TRUE(ba(features, matches, cameras));
        for (int i = 0; i < n; ++i)
        {
            EXPECT_TRUE(std::isfinite(cameras[i].focal));
            EXPECT_NEAR(converged_before[i].focal, cameras[i].focal, f_true * 1e-6);
            EXPECT_EQ(CV_32F, cameras[i].R.type());
            EXPECT_TRUE(checkRange(cameras[i].R, true));
        }
    }
}

TEST(BundleAdjusterRay, ExtremeFocalJacobianConvergenceAndDBLMaxFallback)
{
    // 1. Direct focal Jacobian accuracy at scale-consistent 1e12, 1e14, and 1e25
    for (double scale : {1e12, 1e14, 1e25})
    {
        std::vector<detail::ImageFeatures> features;
        std::vector<detail::MatchesInfo> matches;
        buildZeroOriginRotationData(2, scale, 0.0, 0.15, 955, features, matches);

        detail::BundleAdjusterRay ba;
        ba.setConfThresh(1.0);
        std::vector<detail::CameraParams> cameras(2);
        cameras[0].focal = 0.85 * scale;
        cameras[0].R = Mat::eye(3, 3, CV_32F);
        cameras[1].focal = 0.85 * scale;
        cameras[1].R = Mat(Matx33f(static_cast<float>(std::cos(0.18)), 0.f, static_cast<float>(std::sin(0.18)),
                                   0.f, 1.f, 0.f,
                                   static_cast<float>(-std::sin(0.18)), 0.f, static_cast<float>(std::cos(0.18))));

        BundleAdjusterAccessor::initState(ba, features, matches, cameras);
        Mat before = BundleAdjusterAccessor::camParams(ba).clone();
        Mat jac;
        BundleAdjusterAccessor::callJacobian(ba, jac);
        EXPECT_DOUBLE_EQ(0.0, cv::norm(before, BundleAdjusterAccessor::camParams(ba), NORM_INF));
        ASSERT_TRUE(checkRange(jac, true));

        Mat& cp = BundleAdjusterAccessor::camParams(ba);
        const double v = cp.at<double>(0, 0);
        const double h_ref = 1e-6 * v;
        Mat e1, e2;
        cp.at<double>(0, 0) = v - h_ref;
        BundleAdjusterAccessor::callError(ba, e1);
        cp.at<double>(0, 0) = v + h_ref;
        BundleAdjusterAccessor::callError(ba, e2);
        cp.at<double>(0, 0) = v;
        ASSERT_TRUE(checkRange(e1, true) && checkRange(e2, true));

        int active_rows = 0;
        double max_rel = 0.0;
        double col_norm = cv::norm(jac.col(0), NORM_INF);
        EXPECT_GT(col_norm, 1e-2);
        for (int r = 0; r < jac.rows; ++r)
        {
            const double d_ref = (e2.at<double>(r, 0) - e1.at<double>(r, 0)) / (2.0 * h_ref);
            const double abs_err = std::abs(jac.at<double>(r, 0) - d_ref);
            EXPECT_LE(abs_err, 1e-5 * std::abs(d_ref) + 1e-8);
            if (std::abs(d_ref) > 1e-6)
            {
                active_rows++;
                max_rel = std::max(max_rel, abs_err / std::abs(d_ref));
            }
        }
        EXPECT_GT(active_rows, 0);
        EXPECT_LT(max_rel, 1e-5);
    }

    // 2. Off-truth focal and rotation convergence at 1e14 and 1e25 (from 0.85 * f_true)
    for (double f_true : {1e14, 1e25})
    {
        const int n = 3;
        std::vector<detail::ImageFeatures> features;
        std::vector<detail::MatchesInfo> matches;
        buildZeroOriginRotationData(n, f_true, 0.0, 0.15, 889, features, matches);

        std::vector<detail::CameraParams> cameras(n);
        for (int i = 0; i < n; ++i)
        {
            double ang = (i - 1) * 0.15 + (i == 1 ? 0.03 : 0.0);
            Matx33f R(static_cast<float>(std::cos(ang)), 0.f, static_cast<float>(std::sin(ang)),
                      0.f, 1.f, 0.f,
                      static_cast<float>(-std::sin(ang)), 0.f, static_cast<float>(std::cos(ang)));
            cameras[i].focal = 0.85 * f_true;
            cameras[i].R = Mat(R);
        }

        detail::BundleAdjusterRay ba;
        ba.setConfThresh(1.0);
        ASSERT_TRUE(ba(features, matches, cameras));
        for (const auto& cam : cameras)
        {
            EXPECT_TRUE(std::isfinite(cam.focal));
            EXPECT_NEAR(f_true, cam.focal, f_true * 1e-5);
            EXPECT_TRUE(checkRange(cam.R, true));
        }
        Mat Rrel = cameras[0].R.t() * cameras[1].R;
        EXPECT_NEAR(std::sin(0.15), std::abs(Rrel.at<float>(0, 2)), 1e-5);
    }

    // 3. Near-DBL_MAX overflow backward-difference fallback and parameter restoration
    for (double f1 : {1.0, std::numeric_limits<double>::max()})
    {
        const double f0 = std::numeric_limits<double>::max();
        std::vector<detail::ImageFeatures> features(2);
        for (int i = 0; i < 2; ++i)
        {
            features[i].img_size = Size(0, 0);
            features[i].keypoints.emplace_back(Point2f(0.f, 0.f), 1.0f);
            features[i].keypoints.emplace_back(Point2f(10.f, -5.f), 1.0f);
        }
        std::vector<detail::MatchesInfo> matches;
        buildMatchesGrid(2, 2, features, false, Size(0, 0), matches);

        detail::BundleAdjusterRay ba;
        ba.setConfThresh(1.0);
        std::vector<detail::CameraParams> cameras(2);
        cameras[0].focal = f0;
        cameras[0].R = Mat::eye(3, 3, CV_64F);
        cameras[1].focal = f1;
        cameras[1].R = Mat(Matx33d(std::cos(0.15), 0.0, std::sin(0.15),
                                   0.0, 1.0, 0.0,
                                   -std::sin(0.15), 0.0, std::cos(0.15)));

        BundleAdjusterAccessor::initState(ba, features, matches, cameras);
        Mat before = BundleAdjusterAccessor::camParams(ba).clone();
        Mat jac;
        BundleAdjusterAccessor::callJacobian(ba, jac);
        EXPECT_DOUBLE_EQ(0.0, cv::norm(before, BundleAdjusterAccessor::camParams(ba), NORM_INF));
        ASSERT_TRUE(checkRange(jac, true));

        Mat& cp = BundleAdjusterAccessor::camParams(ba);
        const double h = std::max(1e-3, std::sqrt(std::numeric_limits<double>::epsilon()) * f0);
        ASSERT_FALSE(std::isfinite(f0 + h));
        ASSERT_LT(f0 - h, f0);
        Mat e_val, e_minus;
        cp.at<double>(0, 0) = f0;
        BundleAdjusterAccessor::callError(ba, e_val);
        cp.at<double>(0, 0) = f0 - h;
        BundleAdjusterAccessor::callError(ba, e_minus);
        cp.at<double>(0, 0) = f0;
        ASSERT_TRUE(checkRange(e_val, true) && checkRange(e_minus, true));

        EXPECT_GT(cv::norm(jac.col(0), NORM_INF), 0.0);
        for (int r = 0; r < jac.rows; ++r)
        {
            const double expected = (e_val.at<double>(r, 0) - e_minus.at<double>(r, 0)) / h;
            EXPECT_DOUBLE_EQ(expected, jac.at<double>(r, 0));
        }
    }
}

}} // namespace opencv_test
