// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#ifndef OPENCV_GEOMETRY_P4P_HPP
#define OPENCV_GEOMETRY_P4P_HPP

#include "opencv2/core/matx.hpp"

namespace cv {
namespace p4p {

/* Four-point solver of D. Lehavi and B. Osserman, "A polynomial formula for the perspective four
 * points problem", IJCV (arXiv:2501.13058).
 *
 * rays[i] is any nonzero vector along the viewing ray of point i, pointing in front of the camera:
 * (x, y, 1) on the normalized canvas, or a unit vector. Finds scales[i] such that the points
 * scales[i] * rays[i] have the same pairwise distances as objectPoints[i].
 *
 * Returns the method's error measure m: the mismatch of the six squared distances, normalized for
 * scale. m alone is not comparable between samples: for correct correspondences it grows in
 * proportion to the angular image noise and about as 1/s^2, where s^2 = meanSquaredRayDistance(rays).
 * m * s^2 * f (f: focal length in pixels) is comparable with a reprojection threshold in pixels; see
 * misc/p4p/README.md for its distribution.
 *
 * Returns +infinity, and NaN scales, when there is no solution: the polynomials give none, two
 * object points coincide, or all four object points lie on one line.
 *
 * Requirement: rays[i] . rays[3] != 0 and rays[i] . rays[0] != 0, true for any field of view
 * below 180 degrees. Dispatched at run time to the best SIMD build (see p4p.simd.hpp).
 */
double solveScales(const Vec3d objectPoints[4], const Vec3d rays[4], double scales[4]);

/* The angular size of a sample: the mean squared distance between the unit vectors along the four
 * rays, (1/6) * sum over pairs of |u_i - u_j|^2. */
double meanSquaredRayDistance(const Vec3d rays[4]);

/* A few Gauss-Newton steps on the scales, minimizing the mismatch of the six squared distances.
 * Removes most of the inaccuracy of the closed form near degenerate configurations (coplanar
 * points seen at a distance) and under noise. Single 4-point solves, f = 800 px, objects of side 2 at a
 * distance of 4 to 8, samples with m below 0.1 (misc/p4p/README.md): on exact coplanar data, poses more
 * than 1e-3 degrees off went from 290 to 18 of 1969 with 3 steps; at 0.5 px noise the mean rotation
 * error went from 3.9 to 2.5 degrees. More steps help only slightly (exact coplanar: 12 bad at 5 steps,
 * 7 at 10; under noise about 0.1 degree) and cost about 0.5 us each, so 3 is the default. Leaves the
 * scales unchanged if a step fails. */
void refineScales(const Vec3d objectPoints[4], const Vec3d rays[4], double scales[4],
                  int iterations = 3);

/* Absolute orientation: R and t minimizing sum |R objectPoints[i] + t - scales[i] rays[i]|^2
 * (Kabsch's method, which gives the same result as Horn's closed form). */
void poseFromScales(const Vec3d objectPoints[4], const Vec3d rays[4], const double scales[4],
                    Matx33d& R, Vec3d& t);

}} // namespace cv::p4p

#endif // OPENCV_GEOMETRY_P4P_HPP
