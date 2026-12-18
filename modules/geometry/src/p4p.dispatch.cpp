// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "precomp.hpp"
#include "p4p.hpp"

#include "p4p.simd.hpp"
#include "p4p.simd_declarations.hpp" // defines CV_CPU_DISPATCH_MODES_ALL=AVX2,...,BASELINE based on CMakeLists.txt content

namespace cv {
namespace p4p {

double solveScales(const Vec3d objectPoints[4], const Vec3d rays[4], double scales[4])
{
    CV_CPU_DISPATCH(solveScales, (objectPoints, rays, scales), CV_CPU_DISPATCH_MODES_ALL);
}

double meanSquaredRayDistance(const Vec3d rays[4])
{
    Vec3d u[4];
    for (int i = 0; i < 4; i++)
        u[i] = rays[i] * (1.0 / std::sqrt(rays[i].dot(rays[i])));
    double s2 = 0;
    for (int i = 0; i < 4; i++)
        for (int j = i + 1; j < 4; j++)
            s2 += 2 - 2 * u[i].dot(u[j]);   // |u_i - u_j|^2 for unit vectors
    return s2 / 6;
}

void refineScales(const Vec3d objectPoints[4], const Vec3d rays[4], double scales[4], int iterations)
{
    for (int iter = 0; iter < iterations; iter++)
    {
        // residual of pair (i, j): |s_i q_i - s_j q_j|^2 - |P_i - P_j|^2
        Matx<double, 6, 4> J = Matx<double, 6, 4>::zeros();
        Vec<double, 6> r;
        for (int i = 0, k = 0; i < 4; i++)
            for (int j = i + 1; j < 4; j++, k++)
            {
                const Vec3d e = rays[i] * scales[i] - rays[j] * scales[j];
                const Vec3d d = objectPoints[i] - objectPoints[j];
                r[k] = e.dot(e) - d.dot(d);
                J(k, i) = 2 * e.dot(rays[i]);
                J(k, j) = -2 * e.dot(rays[j]);
            }
        Vec4d step;
        if (!solve(J.t() * J, J.t() * r, step, DECOMP_CHOLESKY))
            return;
        double next[4];
        for (int i = 0; i < 4; i++)
        {
            next[i] = scales[i] - step[i];
            if (!std::isfinite(next[i]))
                return;
        }
        for (int i = 0; i < 4; i++)
            scales[i] = next[i];
    }
}

void poseFromScales(const Vec3d objectPoints[4], const Vec3d rays[4], const double scales[4],
                    Matx33d& R, Vec3d& t)
{
    Vec3d A[4], B[4], ca(0, 0, 0), cb(0, 0, 0);
    for (int i = 0; i < 4; i++)
    {
        A[i] = objectPoints[i];
        B[i] = rays[i] * scales[i];
        ca += A[i] * 0.25;
        cb += B[i] * 0.25;
    }
    Matx33d H = Matx33d::zeros();
    for (int i = 0; i < 4; i++)
        H += (A[i] - ca) * (B[i] - cb).t();
    Matx33d U, Vt;
    Vec3d w;
    SVD::compute(H, w, U, Vt);
    const Matx33d V = Vt.t();
    const double det = determinant(V * U.t());
    R = V * Matx33d::diag(Vec3d(1, 1, det < 0 ? -1 : 1)) * U.t();
    t = cb - R * ca;
}

} // namespace p4p

double solveLOP4P(InputArray _objectPoints, InputArray _imagePoints,
                InputArray _cameraMatrix, InputArray _distCoeffs,
                OutputArray _rvec, OutputArray _tvec, OutputArray _depths)
{
    CV_INSTRUMENT_REGION();

    Mat opoints = _objectPoints.getMat(), ipoints = _imagePoints.getMat();
    const int npoints = std::max(opoints.checkVector(3, CV_32F), opoints.checkVector(3, CV_64F));
    CV_CheckEQ(npoints, 4, "solveLOP4P needs exactly 4 object points");
    CV_CheckEQ(std::max(ipoints.checkVector(2, CV_32F), ipoints.checkVector(2, CV_64F)), 4,
               "solveLOP4P needs exactly 4 image points");

    Mat undistorted, opoints64, ipoints64;
    undistortPoints(ipoints.reshape(2, npoints), undistorted, _cameraMatrix, _distCoeffs);
    undistorted.reshape(1, npoints).convertTo(ipoints64, CV_64F);
    opoints.reshape(1, npoints).convertTo(opoints64, CV_64F);

    Vec3d obj[4], rays[4];
    for (int i = 0; i < 4; i++)
    {
        obj[i] = Vec3d(opoints64.at<double>(i, 0), opoints64.at<double>(i, 1), opoints64.at<double>(i, 2));
        rays[i] = Vec3d(ipoints64.at<double>(i, 0), ipoints64.at<double>(i, 1), 1.0);
    }

    double depths[4];
    const double m = p4p::solveScales(obj, rays, depths);

    if (!std::isfinite(m))
    {
        const double err = std::numeric_limits<double>::infinity();
        if (_depths.needed())
            Mat(4, 1, CV_64F, depths).copyTo(_depths);
        if (_rvec.needed())
            _rvec.release();
        if (_tvec.needed())
            _tvec.release();
        return err;
    }
    // the measure in pixels (see the documentation of solveLOP4P)
    Mat K;
    _cameraMatrix.getMat().convertTo(K, CV_64F);
    const double focal = 0.5 * (K.at<double>(0, 0) + K.at<double>(1, 1));
    const double err = m * p4p::meanSquaredRayDistance(rays) * focal;
    p4p::refineScales(obj, rays, depths);
    if (_depths.needed())
        Mat(4, 1, CV_64F, depths).copyTo(_depths);
    Matx33d R;
    Vec3d t;
    p4p::poseFromScales(obj, rays, depths, R, t);
    Vec3d rvec;
    Rodrigues(R, rvec);
    if (_rvec.needed())
        Mat(rvec).copyTo(_rvec);
    if (_tvec.needed())
        Mat(t).copyTo(_tvec);
    return err;
}

} // namespace cv
