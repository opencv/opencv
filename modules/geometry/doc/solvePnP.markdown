# Perspective-n-Point (PnP) pose computation {#calib3d_solvePnP}

## Pose computation overview

The pose computation problem @cite Marchand16 consists in solving for the rotation and translation that minimizes the reprojection error from 3D-2D point correspondences.

The `solvePnP` and related functions estimate the object pose given a set of object points, their corresponding image projections, as well as the camera intrinsic matrix and the distortion coefficients, see the figure below (more precisely, the convention in the computer vision field is to have the X-axis of the camera frame pointing to the right, the Y-axis downward and the Z-axis forward).

![Top: the 6 dof pose computed from a list of 3D-2D point correspondences. Bottom: the considered perspective projection model.](pnp.jpg)

Points expressed in the world frame \f$ \bf{X}_w \f$ are projected into the image plane \f$ \left[ u, v \right] \f$
using the perspective projection model \f$ \Pi \f$ and the camera intrinsic parameters matrix \f$ \bf{A} \f$ (also denoted \f$ \bf{K} \f$ in the literature):

\f[
  \begin{align*}
  \begin{bmatrix}
  u \\
  v \\
  1
  \end{bmatrix} &=
  \bf{A} \hspace{0.1em} \Pi \hspace{0.2em} ^{c}\bf{T}_w
  \begin{bmatrix}
  X_{w} \\
  Y_{w} \\
  Z_{w} \\
  1
  \end{bmatrix} \\
  \begin{bmatrix}
  u \\
  v \\
  1
  \end{bmatrix} &=
  \begin{bmatrix}
  f_x & 0 & c_x \\
  0 & f_y & c_y \\
  0 & 0 & 1
  \end{bmatrix}
  \begin{bmatrix}
  1 & 0 & 0 & 0 \\
  0 & 1 & 0 & 0 \\
  0 & 0 & 1 & 0
  \end{bmatrix}
  \begin{bmatrix}
  r_{11} & r_{12} & r_{13} & t_x \\
  r_{21} & r_{22} & r_{23} & t_y \\
  r_{31} & r_{32} & r_{33} & t_z \\
  0 & 0 & 0 & 1
  \end{bmatrix}
  \begin{bmatrix}
  X_{w} \\
  Y_{w} \\
  Z_{w} \\
  1
  \end{bmatrix}
  \end{align*}
\f]

The estimated pose is thus the rotation (`rvec`) and the translation (`tvec`) vectors that allow transforming
a 3D point expressed in the world frame into the camera frame:

\f[
  \begin{align*}
  \begin{bmatrix}
  X_c \\
  Y_c \\
  Z_c \\
  1
  \end{bmatrix} &=
  \hspace{0.2em} ^{c}\bf{T}_w
  \begin{bmatrix}
  X_{w} \\
  Y_{w} \\
  Z_{w} \\
  1
  \end{bmatrix} \\
  \begin{bmatrix}
  X_c \\
  Y_c \\
  Z_c \\
  1
  \end{bmatrix} &=
  \begin{bmatrix}
  r_{11} & r_{12} & r_{13} & t_x \\
  r_{21} & r_{22} & r_{23} & t_y \\
  r_{31} & r_{32} & r_{33} & t_z \\
  0 & 0 & 0 & 1
  \end{bmatrix}
  \begin{bmatrix}
  X_{w} \\
  Y_{w} \\
  Z_{w} \\
  1
  \end{bmatrix}
  \end{align*}
\f]

## Pose computation methods
@anchor calib3d_solvePnP_flags

Refer to the cv::SolvePnPMethod enum documentation for the list of possible values. Some details about each method are described below:

-   cv::SOLVEPNP_ITERATIVE Iterative method is based on a Levenberg-Marquardt optimization. In
this case the function finds such a pose that minimizes reprojection error, that is the sum
of squared distances between the observed projections "imagePoints" and the projected (using
cv::projectPoints ) "objectPoints". Initial solution for non-planar "objectPoints" needs at least 6 points and uses the DLT algorithm.
Initial solution for planar "objectPoints" needs at least 4 points and uses pose from homography decomposition.
-   cv::SOLVEPNP_P3P Method is based on the paper of Ding, Y., Yang, J., Larsson, V., Olsson, C., & Åstrom, K.
"Revisiting the P3P Problem" (@cite ding2023revisiting).
In this case the function requires exactly four object and image points.
-   cv::SOLVEPNP_AP3P Method is based on the paper of T. Ke, S. Roumeliotis
"An Efficient Algebraic Solution to the Perspective-Three-Point Problem" (@cite Ke17).
In this case the function requires exactly four object and image points.
-   cv::SOLVEPNP_EPNP Method has been introduced by F. Moreno-Noguer, V. Lepetit and P. Fua in the
paper "EPnP: Efficient Perspective-n-Point Camera Pose Estimation" (@cite lepetit2009epnp).
-   cv::SOLVEPNP_IPPE Method is based on the paper of T. Collins and A. Bartoli.
"Infinitesimal Plane-Based Pose Estimation" (@cite Collins14). This method requires coplanar object points.
-   cv::SOLVEPNP_IPPE_SQUARE Method is based on the paper of Toby Collins and Adrien Bartoli.
"Infinitesimal Plane-Based Pose Estimation" (@cite Collins14). This method is suitable for marker pose estimation.
It requires 4 coplanar object points defined in the following order:
  - point 0: [-squareLength / 2,  squareLength / 2, 0]
  - point 1: [ squareLength / 2,  squareLength / 2, 0]
  - point 2: [ squareLength / 2, -squareLength / 2, 0]
  - point 3: [-squareLength / 2, -squareLength / 2, 0]
-   cv::SOLVEPNP_SQPNP Method is based on the paper "A Consistently Fast and Globally Optimal Solution to the
Perspective-n-Point Problem" by G. Terzakis and M.Lourakis (@cite Terzakis2020SQPnP). It requires 3 or more points.
-   cv::SOLVEPNP_LOP4P Method is based on the paper of D. Lehavi and B. Osserman "A polynomial formula for the
perspective four points problem" (@cite lehavi2026p4p). It finds the depths of the four points by explicit
polynomial formulas, then the pose by absolute orientation. It requires exactly four points, in any configuration
(coplanar and three collinear points included), and also yields a consistency measure (see cv::solveLOP4P()).

## P3P

The cv::solveP3P() computes an object pose from exactly 3 3D-2D point correspondences. A P3P problem has up to 4 solutions.

@note The solutions are sorted by reprojection errors (lowest to highest).

## LOP4P

The cv::solveLOP4P() computes an object pose from exactly 4 3D-2D point correspondences, and returns a measure, in
pixels, of how consistent the four correspondences are with each other. The measure comes from the first part of the
computation, which takes less than a tenth of the time of the whole pose. This makes the method suited to RANSAC:
samples containing a mismatched point can be rejected cheaply.

For correct correspondences the measure is a few times the image noise, and it is usually far larger when one
correspondence is wrong; cv::solveLOP4P() describes its distribution. No pose is found when two object points
coincide or all four lie on one line.

As a single solve on four noisy points, the method typically gives a more accurate pose than cv::SOLVEPNP_P3P, and
gives a grossly wrong pose more often (most of these are mirror images of the object, which have the same distances
between the points); cv::solveLOP4P() has the numbers. For one pose from four points cv::SOLVEPNP_P3P and
cv::SOLVEPNP_AP3P are the safer choice. The method is meant for cv::solvePnPRansac(), where its result matches
that of P3P in less time (see below).

## PnP

The cv::solvePnP() returns the rotation and the translation vectors that transform a 3D point expressed in the object
coordinate frame to the camera coordinate frame, using different methods:
- P3P methods (cv::SOLVEPNP_P3P, cv::SOLVEPNP_AP3P): need 4 input points to return a unique solution.
- cv::SOLVEPNP_LOP4P Number of input points must be 4.
- cv::SOLVEPNP_IPPE Input points must be >= 4 and object points must be coplanar.
- cv::SOLVEPNP_IPPE_SQUARE Special case suitable for marker pose estimation.
Number of input points must be 4. Object points must be defined in the following order:
  - point 0: [-squareLength / 2,  squareLength / 2, 0]
  - point 1: [ squareLength / 2,  squareLength / 2, 0]
  - point 2: [ squareLength / 2, -squareLength / 2, 0]
  - point 3: [-squareLength / 2, -squareLength / 2, 0]
- for all the other flags, number of input points must be >= 4 and object points can be in any configuration.

## Generic PnP

The cv::solvePnPGeneric() allows retrieving all the possible solutions.

Currently, only cv::SOLVEPNP_P3P, cv::SOLVEPNP_AP3P, cv::SOLVEPNP_IPPE, cv::SOLVEPNP_IPPE_SQUARE, cv::SOLVEPNP_SQPNP can return multiple solutions.

## RANSAC PnP

The cv::solvePnPRansac() computes the object pose wrt. the camera frame using a RANSAC scheme to deal with outliers.

With cv::SOLVEPNP_LOP4P and more than 4 points, cv::solvePnPRansac() runs the USAC framework with samples of 4 points
and cv::solveLOP4P() as the minimal solver:
- A sample is rejected before a pose is computed when its consistency measure is more than 3 times
  `reprojectionError`. The factor 3 is fixed; `reprojectionError`, `iterationsCount` and `confidence` are the
  parameters users control.
- The search runs without USAC's local optimization, and the best pose is polished on all its inliers at the end.
- In tests on 69,120 synthetic scenes (500 points in a cube, on a square, on two skew lines or on two planes, each
  about 2 units across, focal lengths of 400 to 3200 pixels, distances of 3 to 24, 30% to 70% outliers, noise of
  0.5 or 2 pixels, `reprojectionError` three times the noise) a call took 1.3 ms on average, against 8.0 ms for
  cv::USAC_DEFAULT (P3P with local optimization), and 6 to 7 times less on each shape.
  The rotation error had the same median (0.1 degrees) and the same mean (0.9 degrees) with both, and was below
  3.0 degrees in 95% of the scenes, against 2.8 degrees for cv::USAC_DEFAULT. The mean is far above the median
  because the pose is more than 5 degrees off in about 3% of the scenes, with either method; these are scenes in
  which the object is small in the image.
- The difference at 95% is the effect of local optimization, which took 75% of the time of a call with
  cv::USAC_DEFAULT. P3P without local optimization had the same errors as cv::SOLVEPNP_LOP4P, on each of the
  four shapes, and took 1.6 times as long.
- The final polish needs OpenCV built with LAPACK or Eigen. Without them the result is the best pose of a 4-point
  sample, which is less accurate (in the tests: a median rotation error of 0.6 degrees, against 0.1 with the polish).
- The camera matrix is required, and `useExtrinsicGuess` is ignored.

More information can be found in @cite Zuliani2014RANSACFD

## Pose refinement

Pose refinement consists in estimating the rotation and translation that minimizes the reprojection error using a non-linear minimization method and starting from an initial estimate of the solution. OpenCV proposes cv::solvePnPRefineLM() and cv::solvePnPRefineVVS() for this problem.

cv::solvePnPRefineLM() uses a non-linear Levenberg-Marquardt minimization scheme @cite Madsen04 @cite Eade13 and the current implementation computes the rotation update as a perturbation and not on SO(3).

cv::solvePnPRefineVVS() uses a Gauss-Newton non-linear minimization scheme @cite Marchand16 and with an update of the rotation part computed using the exponential map.

@note at least three 3D-2D point correspondences are necessary.
