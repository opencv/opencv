// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#include "test_precomp.hpp"

#include "../src/slam/loop/sim3_solver.hpp"
#include "../src/slam/optimizer/optimizer.hpp"
#include "../src/slam/odometry/vo_impl.hpp"

#include <cmath>
#include <cstring>
#include <limits>

namespace opencv_test { namespace {

using namespace cv::slam;

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

static Mat makeK(double f = 500.0, double cx = 320.0, double cy = 240.0)
{
    Mat K = Mat::eye(3, 3, CV_64F);
    K.at<double>(0, 0) = f;
    K.at<double>(1, 1) = f;
    K.at<double>(0, 2) = cx;
    K.at<double>(1, 2) = cy;
    return K;
}

static Point2f projectPixel(const Mat& K, const Vec3d& Xc)
{
    const double fx = K.at<double>(0, 0), fy = K.at<double>(1, 1);
    const double cx = K.at<double>(0, 2), cy = K.at<double>(1, 2);
    return Point2f((float)(fx * Xc[0] / Xc[2] + cx),
                   (float)(fy * Xc[1] / Xc[2] + cy));
}

static Vec3d transformPoint(const Matx44d& T, const Vec3d& p)
{
    return Vec3d(T(0, 0) * p[0] + T(0, 1) * p[1] + T(0, 2) * p[2] + T(0, 3),
                 T(1, 0) * p[0] + T(1, 1) * p[1] + T(1, 2) * p[2] + T(1, 3),
                 T(2, 0) * p[0] + T(2, 1) * p[1] + T(2, 2) * p[2] + T(2, 3));
}

static Matx44d makePoseAtX(double x)
{
    Matx44d T = Matx44d::eye();
    T(0, 3) = -x;   // world -> camera: t = -C_w for R = I
    return T;
}

static double maxAbsDiff(const Matx44d& A, const Matx44d& B)
{
    double m = 0.0;
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            m = std::max(m, std::abs(A(r, c) - B(r, c)));
    return m;
}

static double frobDiff(const Matx33d& A, const Matx33d& B)
{
    double s = 0.0;
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
        {
            const double d = A(r, c) - B(r, c);
            s += d * d;
        }
    return std::sqrt(s);
}

static bool sameBits(double a, double b)
{
    return std::memcmp(&a, &b, sizeof(double)) == 0;
}

static Matx33d rotationFromAxisAngle(const Vec3d& axis, double angle)
{
    Mat R;
    Rodrigues(axis * angle, R);
    Matx33d out;
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            out(r, c) = R.at<double>(r, c);
    return out;
}

// ---------------------------------------------------------------------------
// Sim(3) algebra + estimation
// ---------------------------------------------------------------------------

TEST(SLAM_Sim3, algebra_compose_inverse_map_and_pose_roundtrip)
{
    const Matx33d R = rotationFromAxisAngle(Vec3d(0.2, -0.8, 0.5), 0.7);
    Sim3 S;
    S.R = R;
    S.t = Vec3d(0.5, -1.2, 0.3);
    S.s = 1.7;

    const Vec3d p(0.9, -0.5, 3.0);
    const Vec3d mapped = sim3Map(S, p);
    EXPECT_LT(cv::norm(sim3Map(sim3Inverse(S), mapped) - p), 1e-12);

    Sim3 T;
    T.R = rotationFromAxisAngle(Vec3d(0.9, 0.1, -0.4), -0.4);
    T.t = Vec3d(-0.8, 0.4, 2.0);
    T.s = 0.6;
    EXPECT_LT(cv::norm(sim3Map(sim3Compose(S, T), p) - sim3Map(S, sim3Map(T, p))), 1e-12);
    EXPECT_NEAR(sim3Compose(S, T).s, S.s * T.s, 1e-12);

    const Matx44d pose = sim3ToPoseCW(S);
    const Sim3 back = sim3FromPoseCW(pose, S.s);
    EXPECT_LT(frobDiff(back.R, S.R), 1e-12);
    EXPECT_NEAR(back.s, S.s, 1e-12);
    EXPECT_LT(cv::norm(transformPoint(pose, p) * S.s - mapped), 1e-12);
}

struct Sim3PairScene
{
    KeyFrame kc, km;
    std::vector<MapPoint> cMps, mMps;
    std::vector<DMatch> matches;
};

static void buildSim3PairScene(Sim3PairScene& sc, const Mat& K,
                               const Sim3& Scm, int nInliers, int nOutliers)
{
    const int N = nInliers + nOutliers;
    sc.kc.poseCw = Matx44d::eye();
    sc.km.poseCw = Matx44d::eye();
    sc.cMps.resize(N);
    sc.mMps.resize(N);
    sc.kc.mapPoints.assign(N, nullptr);
    sc.km.mapPoints.assign(N, nullptr);
    sc.kc.undistKpts.resize(N);
    sc.km.undistKpts.resize(N);
    sc.matches.clear();
    sc.matches.reserve(N);

    const Sim3 inv = sim3Inverse(Scm);
    RNG rng(0x5EED1234);

    for (int i = 0; i < N; ++i)
    {
        Vec3d Xc, Xm;
        for (int tries = 0; tries < 100; ++tries)
        {
            Xc = Vec3d(rng.uniform(-1.5, 1.5),
                       rng.uniform(-1.0, 1.0),
                       rng.uniform(4.0, 8.0));
            Xm = sim3Map(inv, Xc);
            if (Xm[2] > 1.0)
                break;
        }

        if (i >= nInliers)
        {
            // Corrupt the correspondence on the current-keyframe side so the
            // pair is inconsistent with Scm and must be rejected as an outlier.
            Xc[0] += 1.5;
            Xc[1] -= 1.0;
        }

        sc.cMps[i].pos = Point3d(Xc[0], Xc[1], Xc[2]);
        sc.cMps[i].refKf = &sc.kc;
        sc.mMps[i].pos = Point3d(Xm[0], Xm[1], Xm[2]);
        sc.mMps[i].refKf = &sc.km;
        sc.kc.mapPoints[i] = &sc.cMps[i];
        sc.km.mapPoints[i] = &sc.mMps[i];

        sc.kc.undistKpts[i] = projectPixel(K, Xc);
        sc.km.undistKpts[i] = projectPixel(K, Xm);
        sc.matches.push_back(DMatch(i, i, 0.0f));
    }
}

TEST(SLAM_Sim3, estimate_recovers_similarity_and_rejects_outliers)
{
    const Mat K = makeK();
    Sim3 gt;
    gt.R = rotationFromAxisAngle(Vec3d(0.3, -0.6, 0.74), 0.25);
    gt.t = Vec3d(0.5, -0.2, 1.0);
    gt.s = 2.5;

    const int nInliers = 30;
    const int nOutliers = 6;
    Sim3PairScene sc;
    buildSim3PairScene(sc, K, gt, nInliers, nOutliers);

    const Sim3Result r = estimateSim3(&sc.kc, &sc.km, sc.matches, K,
                                      /*fixScale*/ false, /*ransacIters*/ 500,
                                      /*minInliers*/ nInliers - 2,
                                      /*maxReprojErr2*/ 4.0);

    ASSERT_TRUE(r.ok);
    EXPECT_EQ(r.nPairs, nInliers + nOutliers);
    EXPECT_EQ(r.nInliers, nInliers);
    EXPECT_NEAR(r.Scm.s, gt.s, 1e-5);
    EXPECT_LT(frobDiff(r.Scm.R, gt.R), 1e-4);
    EXPECT_LT(cv::norm(r.Scm.t - gt.t), 1e-4);
}

TEST(SLAM_Sim3, estimate_fix_scale_keeps_scale_at_one)
{
    const Mat K = makeK();
    Sim3 gt;
    gt.R = rotationFromAxisAngle(Vec3d(0.1, 0.7, -0.3), -0.2);
    gt.t = Vec3d(-0.3, 0.4, 0.7);
    gt.s = 1.0;

    Sim3PairScene sc;
    buildSim3PairScene(sc, K, gt, 24, 0);

    const Sim3Result r = estimateSim3(&sc.kc, &sc.km, sc.matches, K,
                                      /*fixScale*/ true, 300, 20, 4.0);
    ASSERT_TRUE(r.ok);
    EXPECT_DOUBLE_EQ(r.Scm.s, 1.0);
    EXPECT_LT(frobDiff(r.Scm.R, gt.R), 1e-4);
    EXPECT_LT(cv::norm(r.Scm.t - gt.t), 1e-4);
}

TEST(SLAM_Sim3, estimate_rejects_insufficient_and_invalid_pairs)
{
    const Mat K = makeK();
    Sim3 gt;
    gt.s = 1.0;

    Sim3PairScene sc;
    buildSim3PairScene(sc, K, gt, 6, 0);

    // Fewer valid pairs than the requested minimum.
    EXPECT_FALSE(estimateSim3(&sc.kc, &sc.km, sc.matches, K, false, 100, 20, 4.0).ok);
    // Empty match list.
    const std::vector<DMatch> none;
    EXPECT_FALSE(estimateSim3(&sc.kc, &sc.km, none, K, false, 100, 3, 4.0).ok);
    // Invalid inputs.
    EXPECT_FALSE(estimateSim3(nullptr, &sc.km, sc.matches, K, false, 100, 3, 4.0).ok);
    EXPECT_FALSE(estimateSim3(&sc.kc, &sc.km, sc.matches, Mat(), false, 100, 3, 4.0).ok);

    // All map points marked bad -> no usable correspondences.
    for (MapPoint& mp : sc.cMps)
        mp.bad = true;
    const Sim3Result r = estimateSim3(&sc.kc, &sc.km, sc.matches, K, false, 100, 3, 4.0);
    EXPECT_FALSE(r.ok);
    EXPECT_EQ(r.nPairs, 0);
}

// ---------------------------------------------------------------------------
// Essential graph optimization
// ---------------------------------------------------------------------------

static KeyFrame* addKeyframe(Map& map, const Matx44d& pose)
{
    KeyFrame* kf = new KeyFrame();
    kf->poseCw = pose;
    kf->imageSize = Size(640, 480);
    return map.addKeyframe(kf);
}

#ifdef HAVE_G2O

TEST(SLAM_EssentialGraph, distributes_loop_correction_and_fixes_gauge)
{
    Map map;
    KeyFrame* kfs[4];
    for (int i = 0; i < 4; ++i)
        kfs[i] = addKeyframe(map, makePoseAtX(0.9 * i));
    kfs[1]->parent = kfs[0];
    kfs[2]->parent = kfs[1];
    kfs[3]->parent = kfs[2];

    // Structural measurements (nonCorrectedScw) carry a 0.9 scale drift.
    std::map<KeyFrame*, Sim3> nonCorrected, corrected;
    for (int i = 0; i < 4; ++i)
        nonCorrected[kfs[i]] = sim3FromPoseCW(kfs[i]->poseCw, 1.0);

    // The current keyframe was pre-corrected by loop closure to x = 3.3.
    corrected[kfs[3]] = sim3FromPoseCW(makePoseAtX(3.3), 1.0);

    std::map<KeyFrame*, std::set<KeyFrame*>> loopConnections;
    loopConnections[kfs[3]].insert(kfs[0]);

    MapPoint* mp = new MapPoint();
    mp->pos = Point3d(2.0, 0.5, 5.0);
    mp->refKf = kfs[3];
    map.addMapPoint(mp);
    kfs[3]->mapPoints.push_back(mp);

    const Matx44d k3Before = kfs[3]->poseCw;
    double chi2 = -1.0;
    const bool ok = Optimizer::optimizeEssentialGraph(
        map, kfs[0], kfs[3], nonCorrected, corrected, loopConnections,
        /*fixScale*/ false, /*iterations*/ 20, /*minCovisWeight*/ 100, &chi2);

    ASSERT_TRUE(ok);
    EXPECT_TRUE(std::isfinite(chi2));
    EXPECT_GE(chi2, 0.0);

    // Gauge (lowest-id) keyframe stays fixed.
    EXPECT_LT(cv::norm(kfs[0]->poseCw - makePoseAtX(0.0)), 1e-12);

    // Non-gauge poses are updated and remain valid rigid transforms.
    EXPECT_GT(maxAbsDiff(kfs[3]->poseCw, k3Before), 1e-6);
    for (int i = 0; i < 4; ++i)
    {
        const Matx33d R = kfs[i]->poseCw.get_minor<3, 3>(0, 0);
        EXPECT_LT(frobDiff(R * R.t(), Matx33d::eye()), 1e-9);
        EXPECT_NEAR(cv::determinant(R), 1.0, 1e-9);
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c)
                EXPECT_TRUE(std::isfinite(kfs[i]->poseCw(r, c)));
    }
    EXPECT_TRUE(std::isfinite(mp->pos.x));
    EXPECT_TRUE(std::isfinite(mp->pos.y));
    EXPECT_TRUE(std::isfinite(mp->pos.z));
}

TEST(SLAM_EssentialGraph, fixed_scale_writes_back_corrected_map_points)
{
    Map map;
    KeyFrame* kfs[4];
    for (int i = 0; i < 4; ++i)
        kfs[i] = addKeyframe(map, makePoseAtX(0.9 * i));
    kfs[1]->parent = kfs[0];
    kfs[2]->parent = kfs[1];
    kfs[3]->parent = kfs[2];

    std::map<KeyFrame*, Sim3> nonCorrected, corrected;
    for (int i = 0; i < 4; ++i)
        nonCorrected[kfs[i]] = sim3FromPoseCW(kfs[i]->poseCw, 1.0);
    corrected[kfs[3]] = sim3FromPoseCW(makePoseAtX(3.3), 1.0);

    std::map<KeyFrame*, std::set<KeyFrame*>> loopConnections;
    loopConnections[kfs[3]].insert(kfs[0]);

    MapPoint* mp = new MapPoint();
    mp->pos = Point3d(2.0, 0.5, 5.0);
    mp->refKf = kfs[3];
    map.addMapPoint(mp);
    kfs[3]->mapPoints.push_back(mp);

    const Vec3d oldPos(mp->pos.x, mp->pos.y, mp->pos.z);
    const Sim3 initRef = corrected[kfs[3]];
    double chi2 = -1.0;
    ASSERT_TRUE(Optimizer::optimizeEssentialGraph(
        map, kfs[0], kfs[3], nonCorrected, corrected, loopConnections,
        /*fixScale*/ true, 20, 100, &chi2));
    EXPECT_TRUE(std::isfinite(chi2));

    // With fixScale=true the final Sim(3) scale is one, so the keyframe's
    // corrected pose fully determines the expected map-point correction.
    const Sim3 finalRef = sim3FromPoseCW(kfs[3]->poseCw, 1.0);
    const Vec3d expected = sim3Map(sim3Inverse(finalRef), sim3Map(initRef, oldPos));
    EXPECT_LT(cv::norm(Vec3d(mp->pos.x, mp->pos.y, mp->pos.z) - expected), 1e-6);
}

#endif // HAVE_G2O

// ---------------------------------------------------------------------------
// Loop closure / rollback
// ---------------------------------------------------------------------------

struct LoopScene
{
    Ptr<VisualOdometryImpl> vo;
    KeyFrame* km = nullptr;
    KeyFrame* kc = nullptr;
    KeyFrame* bad = nullptr;
    std::vector<DMatch> matches;
    std::vector<MapPoint*> loopMps;
};

static void buildLoopScene(LoopScene& sc, const Mat& K, bool driftedCurrent,
                           bool addBadNeighbor)
{
    OdometryParams params;
    params.loopCloseEnable = true;
    params.sim3RansacIters = 200;
    params.sim3MinInliers = 5;
    params.sim3MaxReprojErr2 = 4.0;
    params.essentialGraphIters = 10;
    params.essentialMinCovisWeight = 100;

    sc.vo = makePtr<VisualOdometryImpl>(
        Ptr<Feature2D>(), Ptr<DescriptorMatcher>(), K, Mat(), params);

    const int N = 8;
    Matx44d Tm = Matx44d::eye();
    Matx44d Tc = Matx44d::eye();
    if (driftedCurrent)
    {
        Tc(0, 3) = 0.35;
        Tc(1, 3) = -0.15;
    }

    sc.km = new KeyFrame();
    sc.km->poseCw = Tm;
    sc.km->imageSize = Size(640, 480);
    sc.km->mapPoints.assign(N, nullptr);
    sc.km->undistKpts.resize(N);
    sc.km->keypoints.resize(N);
    sc.km = sc.vo->map.addKeyframe(sc.km);

    sc.kc = new KeyFrame();
    sc.kc->poseCw = Tc;
    sc.kc->imageSize = Size(640, 480);
    sc.kc->mapPoints.assign(N, nullptr);
    sc.kc->undistKpts.resize(N);
    sc.kc->keypoints.resize(N);
    sc.kc = sc.vo->map.addKeyframe(sc.kc);
    sc.kc->parent = sc.km;

    const Matx44d TcInv = Tc.inv();
    RNG rng(0x5EED4321);
    for (int i = 0; i < N; ++i)
    {
        // Loop closure sees the same camera-frame landmark X in both keyframes.
        const Vec3d X(rng.uniform(-1.0, 1.0),
                      rng.uniform(-0.8, 0.8),
                      rng.uniform(4.0, 8.0));
        const Point2f obs = projectPixel(K, X);

        // World positions consistent with each keyframe's pose.
        const Vec3d pCurr = transformPoint(TcInv, X);
        const Vec3d pLoop = transformPoint(Tm.inv(), X);

        sc.kc->undistKpts[i] = obs;
        sc.km->undistKpts[i] = obs;

        MapPoint* curMp = new MapPoint();
        curMp->pos = Point3d(pCurr[0], pCurr[1], pCurr[2]);
        curMp->refKf = sc.kc;
        sc.vo->map.addMapPoint(curMp);
        sc.vo->map.addObservation(sc.kc, (size_t)i, curMp);

        MapPoint* loopMp = new MapPoint();
        loopMp->pos = Point3d(pLoop[0], pLoop[1], pLoop[2]);
        loopMp->refKf = sc.km;
        sc.vo->map.addMapPoint(loopMp);
        sc.vo->map.addObservation(sc.km, (size_t)i, loopMp);
        sc.loopMps.push_back(loopMp);

        sc.matches.push_back(DMatch(i, i, 0.0f));
    }

    if (addBadNeighbor)
    {
        // A covisible neighbour with a non-finite pose makes the g2o graph
        // diverge (non-finite final chi2), exercising closeLoop's rollback.
        sc.bad = new KeyFrame();
        sc.bad->poseCw = Matx44d::eye();
        sc.bad->poseCw(0, 3) = std::numeric_limits<double>::quiet_NaN();
        sc.bad->imageSize = Size(640, 480);
        sc.bad->mapPoints.assign(1, nullptr);
        sc.bad->undistKpts.resize(1);
        sc.bad->keypoints.resize(1);
        sc.bad->parent = sc.kc;   // ensure the bad pose participates in an edge
        sc.bad = sc.vo->map.addKeyframe(sc.bad);

        MapPoint* badMp = new MapPoint();
        badMp->pos = Point3d(1.0, 2.0, 5.0);
        badMp->refKf = sc.bad;
        sc.vo->map.addMapPoint(badMp);
        sc.vo->map.addObservation(sc.bad, 0, badMp);

        // closeLoop builds its correction window from orderedCovisibility.
        sc.kc->orderedCovisibility.push_back({sc.bad, 50});
    }
}

TEST(SLAM_LoopClose, closes_loop_fuses_points_and_registers_edge)
{
#ifdef HAVE_G2O
    LoopScene sc;
    buildLoopScene(sc, makeK(), /*driftedCurrent*/ false, /*addBadNeighbor*/ false);
    const int N = (int)sc.matches.size();
    ASSERT_EQ(sc.vo->map.numMapPoints(), 2 * N);

    const bool ok = sc.vo->closeLoop(sc.kc, sc.km, sc.matches);
    EXPECT_TRUE(ok);
    EXPECT_NE(sc.vo->lastEvent.find("loop-close: CLOSED"), String::npos) << sc.vo->lastEvent;
    EXPECT_EQ(sc.vo->lastClosedKfId, sc.kc->id);

    // Loop edge registered symmetrically.
    EXPECT_EQ(sc.kc->loopEdges.count(sc.km), 1u);
    EXPECT_EQ(sc.km->loopEdges.count(sc.kc), 1u);

    // Matched current-side map points are replaced by the loop-side points.
    EXPECT_EQ(sc.vo->map.numMapPoints(), N);
    for (int i = 0; i < N; ++i)
    {
        EXPECT_EQ(sc.kc->mapPoints[i], sc.loopMps[i]);
        EXPECT_EQ(sc.loopMps[i]->observations.count(sc.kc), 1u);
        EXPECT_EQ(sc.loopMps[i]->observations.count(sc.km), 1u);
    }
    // Covisibility is refreshed after fusion.
    EXPECT_EQ(sc.kc->covisibility[sc.km], N);
    EXPECT_EQ(sc.km->covisibility[sc.kc], N);

    EXPECT_FALSE(sc.vo->hasVelocity);
    EXPECT_LT(cv::norm(sc.vo->lastPoseCw - sc.kc->poseCw), 1e-12);
#else
    GTEST_SKIP() << "g2o backend not available";
#endif
}

TEST(SLAM_LoopClose, rejects_unverifiable_loop_without_mutating_state)
{
    LoopScene sc;
    buildLoopScene(sc, makeK(), /*driftedCurrent*/ false, /*addBadNeighbor*/ false);

    // Too few matches to verify a Sim(3).
    std::vector<DMatch> tooFew(sc.matches.begin(), sc.matches.begin() + 2);
    const int nKfBefore = sc.vo->map.numKeyframes();
    const int nMpBefore = sc.vo->map.numMapPoints();
    const Matx44d kcPoseBefore = sc.kc->poseCw;
    const Matx44d kmPoseBefore = sc.km->poseCw;

    EXPECT_FALSE(sc.vo->closeLoop(sc.kc, sc.km, tooFew));
    EXPECT_NE(sc.vo->lastEvent.find("rejected"), String::npos) << sc.vo->lastEvent;
    EXPECT_NE(sc.vo->lastEvent.find("sim3"), String::npos) << sc.vo->lastEvent;
    EXPECT_EQ(sc.vo->map.numKeyframes(), nKfBefore);
    EXPECT_EQ(sc.vo->map.numMapPoints(), nMpBefore);
    EXPECT_EQ(maxAbsDiff(sc.kc->poseCw, kcPoseBefore), 0.0);
    EXPECT_EQ(maxAbsDiff(sc.km->poseCw, kmPoseBefore), 0.0);
    EXPECT_TRUE(sc.kc->loopEdges.empty());
    EXPECT_TRUE(sc.km->loopEdges.empty());
    EXPECT_EQ(sc.vo->lastClosedKfId, -1);
}

TEST(SLAM_LoopClose, rollback_restores_all_poses_and_points_on_graph_failure)
{
#ifdef HAVE_G2O
    LoopScene sc;
    // driftedCurrent makes the pre-optimisation window correction non-trivial;
    // the bad neighbour forces optimizeEssentialGraph() to fail.
    buildLoopScene(sc, makeK(), /*driftedCurrent*/ true, /*addBadNeighbor*/ true);

    std::map<KeyFrame*, Matx44d> savedPose;
    for (KeyFrame* kf : sc.vo->map.keyframes())
        savedPose[kf] = kf->poseCw;
    std::map<MapPoint*, std::pair<Point3d, KeyFrame*>> savedPoint;
    for (MapPoint* mp : sc.vo->map.mapPoints())
        savedPoint[mp] = { mp->pos, mp->refKf };

    // Sanity: the scene's pre-optimisation correction actually changes things.
    ASSERT_GT(cv::norm(sc.kc->poseCw - sc.km->poseCw), 0.1);

    const bool ok = sc.vo->closeLoop(sc.kc, sc.km, sc.matches);

    EXPECT_FALSE(ok);
    EXPECT_NE(sc.vo->lastEvent.find("graph diverged"), String::npos) << sc.vo->lastEvent;
    EXPECT_EQ(sc.vo->lastClosedKfId, -1);
    EXPECT_EQ(sc.vo->map.numKeyframes(), (int)savedPose.size());
    EXPECT_EQ(sc.vo->map.numMapPoints(), (int)savedPoint.size());
    EXPECT_TRUE(sc.kc->loopEdges.empty());
    EXPECT_TRUE(sc.km->loopEdges.empty());

    // Every keyframe pose (including the NaN-pose neighbour) is restored bit-exactly.
    for (const auto& [kf, pose] : savedPose)
    {
        SCOPED_TRACE(cv::format("keyframe id=%d", kf->id));
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c)
            {
                EXPECT_TRUE(sameBits(kf->poseCw(r, c), pose(r, c)))
                    << "pose(" << r << "," << c << ")";
            }
    }

    // Every map point position and reference keyframe is restored bit-exactly.
    for (const auto& [mp, st] : savedPoint)
    {
        SCOPED_TRACE(cv::format("map point id=%d", mp->id));
        const Point3d& p = st.first;
        EXPECT_TRUE(sameBits(mp->pos.x, p.x));
        EXPECT_TRUE(sameBits(mp->pos.y, p.y));
        EXPECT_TRUE(sameBits(mp->pos.z, p.z));
        EXPECT_EQ(mp->refKf, st.second);
        EXPECT_FALSE(mp->bad);
    }
#else
    GTEST_SKIP() << "g2o backend not available";
#endif
}

// ---------------------------------------------------------------------------
// Corrected trajectory updates
// ---------------------------------------------------------------------------

TEST(SLAM_Trajectory, corrected_trajectory_follows_ref_keyframe_corrections)
{
    const Mat K = makeK();
    OdometryParams params;
    Ptr<VisualOdometryImpl> vo = makePtr<VisualOdometryImpl>(
        Ptr<Feature2D>(), Ptr<DescriptorMatcher>(), K, Mat(), params);

    KeyFrame* kf0 = addKeyframe(vo->map, makePoseAtX(0.0));
    KeyFrame* kf1 = addKeyframe(vo->map, makePoseAtX(1.0));

    // Two raw frames: frame 0 relative to kf0, frame 1 relative to kf1,
    // plus a third frame with a null reference keyframe (fallback to raw).
    Matx44d raw[3], rel[3];
    raw[0] = makePoseAtX(0.2);
    raw[1] = makePoseAtX(1.2);
    raw[2] = makePoseAtX(1.5);
    rel[0] = Matx44d::eye();
    rel[1] = Matx44d::eye();
    rel[1](0, 3) = 0.2;   // example non-identity relative pose
    rel[2] = Matx44d::eye();
    for (int i = 0; i < 3; ++i)
        vo->map.appendPose(raw[i]);
    vo->frameRecords.push_back({ rel[0], kf0 });
    vo->frameRecords.push_back({ rel[1], kf1 });
    vo->frameRecords.push_back({ rel[2], nullptr });

    // Raw trajectory is untouched and aligned in size.
    ASSERT_EQ(vo->getTrajectory().size(), 3u);
    std::vector<Matx44d> correctedBefore = vo->getCorrectedTrajectory();
    ASSERT_EQ(correctedBefore.size(), 3u);

    auto expectCorrected = [&](const std::vector<Matx44d>& corr)
    {
        ASSERT_EQ(corr.size(), 3u);
        EXPECT_LT(cv::norm(corr[0] - rel[0] * kf0->poseCw), 1e-12);
        EXPECT_LT(cv::norm(corr[1] - rel[1] * kf1->poseCw), 1e-12);
        EXPECT_LT(cv::norm(corr[2] - raw[2]), 1e-12);   // null refKf fallback
    };
    expectCorrected(correctedBefore);

    // Simulate BA/loop closure correcting the keyframe poses.
    kf1->poseCw = makePoseAtX(1.25);
    kf0->poseCw = makePoseAtX(-0.05);
    std::vector<Matx44d> correctedAfter = vo->getCorrectedTrajectory();
    expectCorrected(correctedAfter);
    // The corrected trajectory changed for frames whose ref keyframe moved...
    EXPECT_GT(cv::norm(correctedAfter[0] - correctedBefore[0]), 1e-6);
    EXPECT_GT(cv::norm(correctedAfter[1] - correctedBefore[1]), 1e-6);
    // ...while the raw trajectory remained exactly as tracked.
    for (int i = 0; i < 3; ++i)
        EXPECT_EQ(maxAbsDiff(vo->getTrajectory()[i], raw[i]), 0.0);

    // A culled (bad) reference keyframe falls back to the raw pose.
    kf1->bad = true;
    std::vector<Matx44d> correctedCulled = vo->getCorrectedTrajectory();
    EXPECT_LT(cv::norm(correctedCulled[1] - raw[1]), 1e-12);
    EXPECT_LT(cv::norm(correctedCulled[0] - rel[0] * kf0->poseCw), 1e-12);
    kf1->bad = false;

    // Size mismatch between map trajectory and frameRecords is detected.
    vo->map.appendPose(raw[0]);
    EXPECT_THROW(vo->getCorrectedTrajectory(), cv::Exception);
}

}} // namespace opencv_test
