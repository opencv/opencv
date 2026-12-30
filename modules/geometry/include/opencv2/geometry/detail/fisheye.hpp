// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#ifndef OPENCV_GEOMETRY_DETAIL_FISHEYE_HPP
#define OPENCV_GEOMETRY_DETAIL_FISHEYE_HPP

#include "opencv2/core.hpp"

//! @cond IGNORED
namespace cv { namespace fisheye { namespace detail {

constexpr double undistortionFailureCoordinate = -1000000.0;

// Compensate distortion iteratively using Newton's method. The vectorized loop in
// undistortPoints() mirrors this solver.
// theta_d = theta * (1 + k1 * theta^2 + k2 * theta^4 + k3 * theta^6 + k4 * theta^8) =>
// f(theta) := theta * (1 + k1 * theta^2 + k2 * theta^4 + k3 * theta^6 + k4 * theta^8) - theta_d = 0
// Newton's method: new_theta = theta - theta_fix, theta_fix := f(theta) / f'(theta)
// f'(theta) = 1 + 3 * k1 * theta^2 + 5 * k2 * theta^4 + 7 * k3 * theta^6 + 9 * k4 * theta^8
inline double solveThetaFromThetaD(double theta_d, const Vec4d& k, int maxCount,
                                   bool isEps, double epsilon, bool& converged)
{
    double theta = theta_d;
    converged = false;

    for (int j = 0; j < maxCount; j++)
    {
        double theta2 = theta*theta, theta4 = theta2*theta2, theta6 = theta4*theta2, theta8 = theta6*theta2;
        double k0_theta2 = k[0] * theta2, k1_theta4 = k[1] * theta4, k2_theta6 = k[2] * theta6, k3_theta8 = k[3] * theta8;
        double theta_fix = (theta * (1 + k0_theta2 + k1_theta4 + k2_theta6 + k3_theta8) - theta_d) /
                           (1 + 3*k0_theta2 + 5*k1_theta4 + 7*k2_theta6 + 9*k3_theta8);
        theta = theta - theta_fix;

        if (isEps && (std::abs(theta_fix) < epsilon))
        {
            converged = true;
            break;
        }
    }

    return theta;
}

}}} // namespace cv::fisheye::detail
//! @endcond

#endif
