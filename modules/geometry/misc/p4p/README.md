# LOP4P: notes on the implementation and its tuning

Implementation of the four-point method of D. Lehavi and B. Osserman, "A polynomial formula for the
perspective four points problem", International Journal of Computer Vision 134, 133 (2026),
https://doi.org/10.1007/s11263-025-02660-8, as `cv::solveLOP4P` and `cv::SOLVEPNP_LOP4P`.
Source: `src/p4p.hpp`, `src/p4p.simd.hpp`, `src/p4p.dispatch.cpp`, `src/p4p_q0_coeffs.inl`, and the
USAC solver in `src/usac/pnp_solver.cpp`.

## How the numbers below are stated

All measurements are on synthetic data, on one core of an Intel Core i7-8665U (1.9 GHz, AVX2), with OpenCV
built with Eigen unless a table says otherwise. The same programs on an Intel Xeon (2.1 GHz, AVX-512), on
the cube and square scenes, gave practically the same errors on the same scenes (the scenes more than
5 degrees off differed by one) and the same time ratios. The programs
that produced them are in https://github.com/dlehavi/lop4p_opencv/tree/pr-v1/calibration.

* Rotation error: the angle between the estimated and the true rotation, in degrees.
* Translation error: the distance between the estimated and the true translation, in percent of the
  true distance of the object.
* Each error is given as **median / mean / 95%**. Half of the cases are below the median, 19 of 20
  are below the 95% value, and the mean is the plain average. The mean is far above the median in
  every table, because a small share of the poses is grossly wrong (tens of degrees) and dominates it.
* The statistics are over all cases of a table; none are left out. In the `solvePnPRansac` tables a
  call without a pose would count as 180 degrees; this did not occur.
* RANSAC scenes: 500 points on one of four shapes, each about 2 units across: in a cube, on a square, on
  two skew lines, or on two planes meeting at an edge (angle 45 to 135 degrees). Focal length 400, 800, 1600 or
  3200 px, the object 3, 6, 12 or 24 units from the camera, 30%, 50% or 70% wrong matches (image points
  replaced by random points of the image), Gaussian noise of sigma = 0.5 or 2 px on the others. The
  inlier threshold (`reprojectionError`) is 3 sigma, or OpenCV's default of 8 px where stated.

The settings that are compared in the `solvePnPRansac` tables:

* `USAC_DEFAULT`: P3P samples; search, local optimization and final polish. What OpenCV users get today.
* `SOLVEPNP_LOP4P`: four-point samples with early rejection; search and final polish. What this change adds.
* "Same settings": both solvers under the same USAC stages, to separate the effect of the solver from
  the effect of the stages (section "USAC settings").
* A single solve: one `solvePnP` call on exactly four points, no RANSAC.

## Generated code

`src/p4p_q0_coeffs.inl` holds straight-line code for the three coefficients of the quadratic Q0
(Appendix B of the paper). Regenerate it with

    python3 gen_p4p_q0.py ../../src/p4p_q0_coeffs.inl

Before writing the file, the script makes two checks in exact rational arithmetic:

* its evaluation graph against the polynomials, at random points;
* the formulas against geometry: for random rational object points, poses and image points, the true
  squared depths are roots of the four quadratics the solver evaluates (see the next section).

## Design choices

### One formula in four SIMD lanes

The paper gives Q1 and Q2 by relabeling points 0, 1, 2 in Q0, and a separate formula for Q3. Here lanes
0-2 relabel, and lane 3 moves the optical axis from point 3 to point 0, so that Q0 itself yields the
depth of point 3 (multiplied by b0 to return to the first frame).

The quadratic of lane 3 is not the paper's Q3. For consistent data both have the true squared depth
of point 3 as a root (the generator checks this exactly), and their other roots differ. Under noise
they therefore give slightly different depths for point 3, and a different measure for a given
sample; over many samples the results are the same. On 20,000 correct and 20,000 wrong samples per
line (f = 800 px, noise 0.5 px; each pair is lane 3 as here / the paper's Q3):

| object, distance | median measure of correct samples | correct samples kept by the rule | wrong samples rejected | median depth error of kept samples |
|---|---|---|---|---|
| cube, 4 | 1.45 / 1.46 px | 81.3 / 81.2 % | 99.0 / 99.0 % | 0.94 / 0.94 % |
| cube, 16 | 1.10 / 1.08 px | 79.5 / 79.2 % | 99.6 / 99.6 % | 3.20 / 3.18 % |
| square, 4 | 1.04 / 1.04 px | 83.9 / 83.8 % | 98.3 / 98.4 % | 1.30 / 1.30 % |
| square, 16 | 0.80 / 0.80 px | 80.1 / 80.2 % | 99.4 / 99.4 % | 3.90 / 3.89 % |

*Why one sample per call.* The other way to use SIMD is to put a different sample in each lane and
solve many samples per call. That layout is faster per sample: with the same generated code, a
stand-alone copy of the solver
(https://github.com/dlehavi/lop4p_opencv/tree/pr-v1/standalone) takes, per sample, for the polynomial part:

| machine | one sample per call (as here) | one sample per lane |
|---|---|---|
| Intel Xeon, AVX2 / AVX-512 | 207 / 210 ns | 124 / 93 ns |
| Intel Core i7-8665U, AVX2 | 179 ns | 120 ns |
| Apple M5 Pro, NEON | 82 ns | 66 ns |

It is faster because every step runs in the lanes and wider registers hold more samples. USAC asks its minimal
solver for one sample at a time, so the solver here uses the four lanes for the four quadratics of
that sample.

### Three refinement steps

After the closed form, `p4p::refineScales` takes Gauss-Newton steps on the four depths, minimizing the
mismatch of the six squared distances. Single 4-point solves (f = 800 px, objects 4-8 units away,
2000 samples each; the samples are those with a raw measure m below 0.1):

| steps | exact coplanar data: poses more than 1e-3 deg off | 0.5 px noise, general position: mean rotation error |
|---|---|---|
| 0 (closed form) | 290 of 1969 | 3.9 deg |
| 1 | 91 | 2.8 deg |
| 3 (used) | 18 | 2.5 deg |
| 10 | 7 | 2.5 deg |

Each step costs about 0.5 us.

### Degenerate object points

`p4p::solveScales` reports no solution when two object points coincide or all four lie on one line
(tolerance: 1e-6 of the size of the object). Before this check, two coincident points gave a wrong
pose with a moderate measure.

### The returned measure

The paper's measure m (the mismatch of the six squared distances, normalized for scale, before
refinement) is not comparable between samples: for correct samples it grows in proportion to the
angular noise (pixel noise / focal length) and about as 1/s^2, where s^2 is the mean squared distance
between the four unit viewing rays. Its median grew 11 to 14 times when the object was 4 times
farther away. `cv::solveLOP4P` therefore returns m * s^2 * f, in pixels (f: mean focal length).

On 1,024,000 synthetic samples (focal length 400-3200 px, objects 3-24 units away, the four shapes
above, noise sigma 0.25-2 px per coordinate; a wrong sample has one image point replaced by a random
point of the image), in units of sigma:

| shape | samples | 1% | 5% | 25% | median | 75% | 90% | 99% |
|---|---|---|---|---|---|---|---|---|
| cube or square | correct | | | | 2.4 | 6.8 | 22 | 243 |
| | one wrong correspondence | 4.8 | 20 | 154 | 716 | | | |
| two planes | correct | | | | 3.1 | 8.8 | 27 | 267 |
| | one wrong correspondence | 5.0 | 19 | 139 | 610 | | | |
| two lines | correct | | | | 8.1 | 67 | no pose | no pose |
| | one wrong correspondence | 2.8 | 16 | 200 | 1278 | | | |

For the cube and the square, the median of correct samples by setting (128 combinations) was 1.5 to 3.4
where the object was at least 100 sigma across in the image (108 settings) and up to 7.7 for smaller
objects. Points on two lines are the hard case: half of the 4-point samples have three points on one
line and an eighth have all four (no pose), and the median by setting was 4.4 to 25. Samples in
the tail give less accurate poses: above the 90th percentile, the sample's own pose was within 2
degrees of the truth in 31% of cases, against 62% below it.

### A single solve on four points

`solvePnP` with exactly four points, every method on the same points (f = 800 px, 20,000 samples per
line; "cube": four points in a cube of side 2; "square": four points in a square of side 2).

| scene | method | no pose | rotation error, degrees: median / mean / 95% | translation error, %: median / mean / 95% |
|---|---|---|---|---|
| cube, distance 4-8, noise 0.5 px | P3P | 0.04 % | 0.65 / 1.6 / 4.6 | 0.4 / 0.74 / 2.24 |
|  | LOP4P | none | 0.42 / 5.6 / 24.5 | 0.26 / 1.8 / 5.41 |
| cube, distance 4-8, noise 2 px | P3P | 0.1 % | 2.6 / 5.7 / 18.6 | 1.6 / 2.7 / 8.39 |
|  | LOP4P | none | 1.9 / 18.3 / 132 | 1.2 / 8 / 18.7 |
| cube, distance 12-24, noise 0.5 px | P3P | 0.03 % | 1.9 / 4.3 / 11.6 | 1.1 / 1.9 / 5.75 |
|  | LOP4P | none | 1.8 / 28.1 / 152 | 1.1 / 4.4 / 14.4 |
| square, distance 4-8, noise 0.5 px | P3P | 1.7 % | 1.6 / 8.9 / 42.8 | 0.71 / 2.2 / 9.01 |
|  | LOP4P | none | 1 / 11.3 / 77.9 | 0.45 / 4.5 / 12.2 |
| square, distance 12-24, noise 0.5 px | P3P | 1.1 % | 8 / 34 / 152 | 2 / 4.7 / 17.4 |
|  | LOP4P | none | 11 / 36.7 / 153 | 1.7 / 8.9 / 33.6 |

AP3P gave the same numbers as P3P on the cube and nearly the same on the square (within 0.1 degree).

The samples that pass the rule of `solvePnPRansac` for an inlier threshold of 3 sigma (measure at most
9 sigma), and P3P on the same samples (rotation error, degrees: median / mean / 95%):

| scene | samples kept | LOP4P, kept samples | P3P, the same samples |
|---|---|---|---|
| cube, distance 4-8, noise 0.5 px | 83 % | 0.42 / 3 / 2.69 | 0.65 / 1.5 / 4.22 |
| cube, distance 4-8, noise 2 px | 86 % | 1.8 / 14.7 / 112 | 2.6 / 5.4 / 17.5 |
| cube, distance 12-24, noise 0.5 px | 78 % | 1.5 / 23.1 / 143 | 1.8 / 3.9 / 10.1 |
| square, distance 4-8, noise 0.5 px | 85 % | 0.98 / 7.9 / 45.5 | 1.6 / 8.1 / 36.6 |
| square, distance 12-24, noise 0.5 px | 79 % | 7.9 / 31.4 / 146 | 7.6 / 30.4 / 146 |

On two planes the numbers are close to those of the cube (distance 4-8, noise 0.5 px: LOP4P 0.49 / 7.4 /
55, P3P 0.79 / 3.2 / 10.7). On two lines every method is worse, and P3P finds no pose for 25% of the
samples, LOP4P for 12% (those with all four points on one line); at distance 4-8 and 0.5 px noise, LOP4P
0.69 / 21.2 / 144 and P3P 0.97 / 14.1 / 126.

LOP4P has the lower median error in most settings and the higher mean and 95% error: its typical pose
is more accurate than that of P3P, and it returns a grossly wrong pose more often. For the cube at a
distance of 4-8 with 0.5 px noise, 5.7% of its poses were more than 10 degrees off, and 80% of
those came from a mirror-image solution (63% to 82% over all shapes and settings): the four points reconstructed from the depths have the opposite
handedness to the object. The method chooses among the roots of its quadratics by the mismatch of the
distances between the points, and distances are the same for an object and its mirror image; from far
away the two also project to almost the same image points. P3P chooses among its solutions by the
reprojection of the fourth point, which tells the two apart more often.

The measure filters these cases only partly (second table). With little noise and a near object, the
kept samples have a lower 95% error than P3P on the same samples; in the other settings their 95% error
is as high as that of P3P or higher.

Consequences. For one pose from four points, `SOLVEPNP_P3P` and `SOLVEPNP_AP3P` are the safer choice, and
the documentation says so. In `solvePnPRansac` a wrong pose from one sample costs one model evaluation,
and the results are the same as with P3P (sections below). A handedness test in the choice of the roots
would remove most mirror-image solutions for objects that are not flat; it would change the measure and
so the rejection rule, and is not part of this change.

### Early rejection in RANSAC

`solvePnPRansac(..., SOLVEPNP_LOP4P)` runs USAC with the `LOP4PSolver` minimal solver. It rejects a
sample before computing its pose when

    m * s^2 * f > 3 * t

with t the inlier threshold (`reprojectionError`) in pixels. Rejecting a sample costs about 0.2 us;
accepting it costs about 4 us (refinement 1.9, pose 1.2, USAC's model matrix 0.8), plus the check of
the model against all points.

With t = 3 sigma, for the cube and the square, the rule rejected 98% of the wrong samples above (78% to
100% by setting) and 20% of the correct ones (10% to 47% by setting; 10% to 29% where the object was at
least 100 sigma across). The rejected correct samples are less accurate than the kept ones: their own
pose was within 2 degrees in 44% of cases, against 63%. On two planes it rejected 25% of the correct
samples and on two lines 48%; on both it still rejected 97% of the wrong ones. RANSAC draws other samples
instead, and its results on these shapes are the same as with P3P under the same settings (below).

*Why the factor 3.* `solvePnPRansac` on 11,520 scenes per inlier threshold (all four shapes), with USAC's settings as in
this change (no local optimization, final polish; next section). "Speed" is the mean time of P3P under
the same settings divided by the mean time of the line.

Inlier threshold 3 sigma:

| factor | mean time | speed | rotation error, degrees: median / mean / 95% | scenes above 5 degrees |
|---|---|---|---|---|
| 1 | 1.23 ms | 1.62 | 0.100 / 1.00 / 3.05 | 3.1 % |
| 2 | 1.24 ms | 1.61 | 0.099 / 0.98 / 3.03 | 3.0 % |
| 3 (used) | 1.26 ms | 1.57 | 0.099 / 0.99 / 3.01 | 3.0 % |
| 5 | 1.33 ms | 1.49 | 0.099 / 0.95 / 2.98 | 2.9 % |
| 10 | 1.50 ms | 1.32 | 0.099 / 0.96 / 2.95 | 2.9 % |
| no rejection | 3.78 ms | 0.53 | 0.099 / 0.94 / 2.96 | 2.9 % |
| P3P, same settings | 1.99 ms | 1.00 | 0.100 / 0.90 / 3.04 | 3.0 % |

Inlier threshold 8 px:

| factor | mean time | speed | rotation error, degrees: median / mean / 95% | scenes above 5 degrees |
|---|---|---|---|---|
| 1 | 0.82 ms | 1.71 | 0.100 / 1.04 / 3.13 | 3.3 % |
| 2 | 0.86 ms | 1.63 | 0.100 / 1.02 / 3.08 | 3.2 % |
| 3 (used) | 0.91 ms | 1.53 | 0.100 / 1.00 / 3.05 | 3.2 % |
| 5 | 1.03 ms | 1.36 | 0.101 / 1.00 / 3.04 | 3.2 % |
| 10 | 1.27 ms | 1.10 | 0.101 / 1.01 / 3.03 | 3.1 % |
| no rejection | 2.67 ms | 0.52 | 0.101 / 0.98 / 3.05 | 3.2 % |
| P3P, same settings | 1.40 ms | 1.00 | 0.100 / 1.00 / 3.38 | 3.2 % |

The errors do not differ between the lines beyond sampling noise (0.1 percentage point is 12 scenes),
and the same holds on each shape. Rejection is what makes the solver faster than P3P: without it, it
takes 1.9 times as long. The factor 3
keeps most of the speed and is not at the edge of the range.

### USAC settings: no local optimization, final polish

USAC's default (`USAC_DEFAULT`) adds two things to the search. Local optimization: each time a better
pose is found, it solves up to 10 times on random groups of 12 inliers with the non-minimal solver
(DLS). Final polish: after the search, it solves on all the inliers of the best pose (3 rounds for
PnP). Both need OpenCV built with LAPACK or Eigen; otherwise the DLS solver returns nothing.

Each cell: mean time per call; rotation error median / mean / 95%; share of scenes above 5 degrees.

Inlier threshold 3 sigma, 23,040 scenes (all four shapes):

| USAC stages | P3P | LOP4P | time of P3P / time of LOP4P |
|---|---|---|---|
| search only | 1.00 ms; 0.667 / 2.91 / 8.84 deg; 9.7 % | 0.30 ms; 0.556 / 2.94 / 8.59 deg; 8.7 % | 3.31 |
| search + final polish, 1 round | 1.49 ms; 0.153 / 1.06 / 3.56 deg; 3.5 % | 0.80 ms; 0.130 / 1.09 / 3.32 deg; 3.3 % | 1.88 |
| search + final polish, 3 rounds (as `SOLVEPNP_LOP4P` runs) | 2.00 ms; 0.099 / 0.93 / 3.10 deg; 3.1 % | 1.27 ms; 0.099 / 1.00 / 3.03 deg; 3.0 % | 1.58 |
| search + final polish, 7 rounds | 2.00 ms; 0.099 / 0.93 / 3.10 deg; 3.1 % | 1.27 ms; 0.099 / 1.00 / 3.02 deg; 3.0 % | 1.58 |
| search + local optimization | 7.34 ms; 0.312 / 1.64 / 5.00 deg; 5.0 % | 6.05 ms; 0.391 / 1.99 / 5.40 deg; 5.5 % | 1.21 |
| search + local optimization + final polish (as `USAC_DEFAULT` runs) | 8.09 ms; 0.099 / 0.90 / 2.88 deg; 2.8 % | 6.88 ms; 0.099 / 0.93 / 2.86 deg; 2.8 % | 1.18 |

Inlier threshold 8 px, 11,520 scenes (all four shapes):

| USAC stages | P3P | LOP4P | time of P3P / time of LOP4P |
|---|---|---|---|
| search only | 0.78 ms; 0.782 / 3.42 / 10.8 deg; 11.9 % | 0.33 ms; 0.590 / 3.53 / 11.2 deg; 10.8 % | 2.36 |
| search + final polish, 1 round | 1.27 ms; 0.108 / 1.06 / 3.61 deg; 3.4 % | 0.82 ms; 0.103 / 1.05 / 3.22 deg; 3.3 % | 1.54 |
| search + final polish, 3 rounds (as `SOLVEPNP_LOP4P` runs) | 1.41 ms; 0.100 / 1.00 / 3.38 deg; 3.2 % | 0.92 ms; 0.100 / 1.00 / 3.05 deg; 3.2 % | 1.53 |
| search + final polish, 7 rounds | 1.40 ms; 0.100 / 1.00 / 3.38 deg; 3.2 % | 0.92 ms; 0.100 / 1.00 / 3.05 deg; 3.2 % | 1.53 |
| search + local optimization | 6.41 ms; 0.443 / 2.15 / 6.48 deg; 6.7 % | 5.49 ms; 0.455 / 2.51 / 6.92 deg; 6.8 % | 1.17 |
| search + local optimization + final polish (as `USAC_DEFAULT` runs) | 6.96 ms; 0.100 / 0.94 / 3.04 deg; 3.1 % | 6.04 ms; 0.100 / 0.99 / 2.84 deg; 2.9 % | 1.15 |

Local optimization takes 6.1 ms per call with P3P (75% of the time of `USAC_DEFAULT`) and 5.6 ms
with LOP4P. With the final polish on, it lowers the 95% value of the rotation error from 3.10 to 2.88
degrees (P3P, threshold 3 sigma) and the share of scenes above 5 degrees from 3.1% to 2.8%; the median and
the mean stay the same within sampling noise. Local optimization without the final polish is worse than
the final polish alone. LOP4P therefore runs with "search + final polish, 3 rounds" (`setParameters` in
`src/usac/ransac_solvers.cpp`); 7 rounds give the same errors.

Under these settings LOP4P is 1.6 times faster than P3P at 3 sigma and 1.5 times at 8 px, with the same
errors: at 3 sigma the difference of the mean rotation errors, LOP4P minus P3P, is +0.06 degrees (95%
interval -0.02 to +0.15), and that of the 95% values -0.06 (-0.19 to +0.01). The translation error
leads to the same conclusion, and under these settings LOP4P is slightly better: LOP4P minus P3P, mean
-0.015 percentage points (95% interval -0.028 to -0.002), 95% value -0.09 (-0.17 to -0.02). On each shape separately
the share of scenes above 5 degrees does not differ either (LOP4P minus P3P, percentage points: cube
-0.24, square -0.24, two lines +0.16, two planes -0.17; every 95% interval contains 0). With the search
alone the factor is 3.3, and with all of USAC's default stages 1.2: the more the refinement stages
cost, the less the solver matters. The same settings would make P3P 4 times faster than under
`USAC_DEFAULT`; that is outside this change.

### `SOLVEPNP_LOP4P` against `USAC_DEFAULT`

The code as it is, on 69,120 scenes per threshold (all four shapes).

Inlier threshold 3 sigma:

| | `USAC_DEFAULT` (P3P) | `SOLVEPNP_LOP4P` |
|---|---|---|
| time per call, ms: median / mean / 95% | 6.62 / 8.04 / 14.8 | 1.15 / 1.26 / 1.94 |
| rotation error, degrees: median / mean / 95% | 0.0995 / 0.93 / 2.79 | 0.100 / 0.95 / 2.98 |
| translation error, %: median / mean / 95% | 0.0513 / 0.398 / 1.90 | 0.0507 / 0.415 / 1.95 |
| scenes with rotation error above 5 degrees | 2.67 % | 2.94 % |
| scenes without a pose | none | none |

Inlier threshold 8 px (OpenCV's default):

| | `USAC_DEFAULT` (P3P) | `SOLVEPNP_LOP4P` |
|---|---|---|
| time per call, ms: median / mean / 95% | 6.19 / 7.04 / 12.1 | 0.748 / 0.928 / 1.74 |
| rotation error, degrees: median / mean / 95% | 0.100 / 0.99 / 3.01 | 0.100 / 1.05 / 3.24 |
| translation error, %: median / mean / 95% | 0.0510 / 0.437 / 2.06 | 0.0508 / 0.457 / 2.14 |
| scenes with rotation error above 5 degrees | 3.01 % | 3.21 % |
| scenes without a pose | none | none |

* Time: 6.4 times shorter in the mean at 3 sigma, 7.6 times at 8 px; 6.0 to 6.8 times on each shape
  at 3 sigma.
* The median and the mean of the rotation error are the same for both methods. The difference of the
  means, LOP4P minus P3P, is +0.02 degrees at 3 sigma (95% interval -0.02 to +0.07) and +0.06 at 8 px
  (+0.01 to +0.10).
* The 95% value is higher with LOP4P, by 0.19 degrees at 3 sigma (interval 0.13 to 0.25) and 0.22 at 8 px
  (0.16 to 0.29), and so is the share of scenes above 5 degrees, by 0.27 percentage points at 3 sigma
  (0.18 to 0.35) and 0.20 at 8 px (0.11 to 0.29). The largest part is on two lines (+0.6 points). This
  is the price of running without local optimization: under the same stages the two solvers do not
  differ on any shape (previous section).

Where the errors come from (threshold 3 sigma; rotation error median / mean / 95%, and the share of
scenes above 5 degrees):

| width of the object in the image | scenes | `USAC_DEFAULT` (P3P) | `SOLVEPNP_LOP4P` |
|---|---|---|---|
| below 100 sigma | 15,120 | 0.95 / 3.67 / 10.2; 11.8 % | 0.983 / 3.79 / 11.3; 13.1 % |
| 100 sigma to 400 sigma | 25,920 | 0.146 / 0.293 / 0.848; 0.2 % | 0.147 / 0.277 / 0.884; 0.2 % |
| above 400 sigma | 28,080 | 0.0265 / 0.0425 / 0.114; 0.0 % | 0.0263 / 0.0432 / 0.116; 0.0 % |

| object | distance | `USAC_DEFAULT` (P3P) | `SOLVEPNP_LOP4P` |
|---|---|---|---|
| cube | 3 | 0.0255 / 0.0591 / 0.218; 0.0 % | 0.0255 / 0.0588 / 0.216; 0.0 % |
| cube | 6 | 0.0516 / 0.145 / 0.611; 0.0 % | 0.0518 / 0.147 / 0.603; 0.0 % |
| cube | 12 | 0.117 / 0.373 / 1.61; 0.6 % | 0.118 / 0.387 / 1.68; 0.7 % |
| cube | 24 | 0.262 / 1.05 / 5.04; 5.0 % | 0.264 / 1.12 / 5.51; 5.6 % |
| square | 3 | 0.0419 / 0.124 / 0.447; 0.1 % | 0.0416 / 0.123 / 0.455; 0.0 % |
| square | 6 | 0.0992 / 0.36 / 1.42; 0.7 % | 0.1 / 0.355 / 1.41; 0.7 % |
| square | 12 | 0.237 / 1.23 / 3.77; 3.4 % | 0.235 / 1.51 / 3.86; 3.6 % |
| square | 24 | 0.578 / 6.92 / 33.2; 14.7 % | 0.589 / 6.44 / 27.5; 14.7 % |
| two lines | 3 | 0.0345 / 0.0979 / 0.366; 0.0 % | 0.0344 / 0.0969 / 0.378; 0.0 % |
| two lines | 6 | 0.073 / 0.234 / 1; 0.1 % | 0.0727 / 0.237 / 1.02; 0.1 % |
| two lines | 12 | 0.162 / 0.646 / 3.03; 2.4 % | 0.162 / 0.691 / 3.32; 2.9 % |
| two lines | 24 | 0.419 / 1.88 / 8.58; 9.7 % | 0.423 / 2.16 / 10.8; 11.6 % |
| two planes | 3 | 0.0261 / 0.0682 / 0.253; 0.0 % | 0.0261 / 0.0683 / 0.253; 0.0 % |
| two planes | 6 | 0.0538 / 0.165 / 0.632; 0.1 % | 0.0541 / 0.166 / 0.65; 0.1 % |
| two planes | 12 | 0.121 / 0.403 / 1.74; 0.7 % | 0.122 / 0.422 / 1.79; 0.9 % |
| two planes | 24 | 0.285 / 1.13 / 5.18; 5.3 % | 0.287 / 1.21 / 5.94; 6.2 % |

The width of the object in the image is 2 f / distance. The mean error is about 9 times the median
because of the scenes with a small object, above all a flat one: such an object has a second pose that
fits the image almost as well, and with noise that pose can be the better fit. Both methods are more
than 5 degrees off on mostly the same scenes: 1,470 with both, 378 only with P3P, 561 only with LOP4P.

Without LAPACK and Eigen neither refinement does anything, for both solvers, and the result is the
best pose of a minimal sample:

| | `USAC_DEFAULT` (P3P), 3 sigma | `SOLVEPNP_LOP4P`, 3 sigma | `USAC_DEFAULT` (P3P), 8 px | `SOLVEPNP_LOP4P`, 8 px |
|---|---|---|---|---|
| time per call, ms: median / mean / 95% | 0.594 / 1.01 / 2.5 | 0.158 / 0.287 / 0.853 | 0.505 / 0.804 / 1.88 | 0.167 / 0.324 / 1.04 |
| rotation error, degrees: median / mean / 95% | 0.664 / 2.89 / 8.68 | 0.554 / 2.94 / 8.37 | 0.789 / 3.42 / 10.8 | 0.59 / 3.42 / 10.5 |
| translation error, %: median / mean / 95% | 0.354 / 1.08 / 4.59 | 0.299 / 0.989 / 4.17 | 0.418 / 1.31 / 5.61 | 0.315 / 1.13 / 4.84 |
| scenes with rotation error above 5 degrees | 9.35 % | 8.79 % | 11.84 % | 10.45 % |
| scenes without a pose | none | none | none | none |

### SPRT timing constant

USAC's SPRT uses the time of one estimation relative to checking one point. A rejected sample costs
about 50 point checks and an accepted one about 1200; the constant 300 matches an acceptance rate of
about a quarter. Values of 150, 300 and 1000 gave identical results in a test on 11,520 scenes, made before the
USAC settings above were chosen.

## What users control

The factor 3, the timing constant and the USAC settings are fixed. Users control the rejection through
`reprojectionError`, which sets both the inlier test and, through the rule above, the rejection
threshold, and the search through `iterationsCount` and `confidence`. A different rule needs a custom
RANSAC loop around `cv::solveLOP4P`, which returns the measure.
