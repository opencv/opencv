// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

// Four-point solver of Lehavi and Osserman (IJCV, arXiv:2501.13058); see p4p.hpp.
//
// Outline for one sample:
//  1. Coordinates that do not depend on the pose: the squared distances between the 3D points
//     and the dot products between the rays (section 4 of the paper).
//  2. Four lanes of input for one formula, Q0 of the paper (Appendix B):
//       lanes 0, 1, 2: point 3 on the optical axis, points 0, 1, 2 relabeled cyclically, so that
//                      lane i yields z_i^2 (this is how the paper defines Q1 and Q2);
//       lane 3:        point 0 on the optical axis and point 3 in the slot of point 0. The root
//                      is the squared depth of point 3 along the ray of point 0; multiplying it
//                      by b0 gives z_3^2 in the frame of lanes 0-2.
//     So the paper's separate formula Q3 is not needed.
//  3. One evaluation of the coefficients of Q0 (generated straight-line code, 303 nodes) on all
//     four lanes, then both roots of the four quadratics, still in the lanes.
//  4. Choice among the 16 root combinations by the error in the six distance equations (3) of
//     the paper, and conversion to scales along the input rays (Proposition 4.3).

#include "precomp.hpp"
#include "opencv2/core/hal/intrin.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace cv {
namespace p4p {
CV_CPU_OPTIMIZATION_NAMESPACE_BEGIN

double solveScales(const Vec3d objectPoints[4], const Vec3d rays[4], double scales[4]);

#ifndef CV_CPU_OPTIMIZATION_DECLARATIONS_ONLY

namespace {

// Four double-precision lanes: one 256-bit register in AVX2 builds, two 128-bit registers in
// SSE2 / NEON (AArch64) builds, plain C++ otherwise.
#if CV_SIMD256_64F

struct Lanes { v_float64x4 v; };
static inline Lanes p4p_add(const Lanes& a, const Lanes& b) { return { v_add(a.v, b.v) }; }
static inline Lanes p4p_sub(const Lanes& a, const Lanes& b) { return { v_sub(a.v, b.v) }; }
static inline Lanes p4p_mul(const Lanes& a, const Lanes& b) { return { v_mul(a.v, b.v) }; }
static inline Lanes p4p_div(const Lanes& a, const Lanes& b) { return { v_div(a.v, b.v) }; }
static inline Lanes p4p_neg(const Lanes& a) { return { v_sub(v256_setzero_f64(), a.v) }; }
static inline Lanes p4p_mad(const Lanes& a, const Lanes& b, const Lanes& c) { return { v_fma(a.v, b.v, c.v) }; }
static inline Lanes p4p_sqrt(const Lanes& a) { return { v_sqrt(a.v) }; }
// x < 0 ? 0 : x, keeping NaN as NaN (unlike max(x, 0)), so that failures are not hidden
static inline Lanes p4p_clamp_negative(const Lanes& a)
{
    const v_float64x4 z = v256_setzero_f64();
    return { v_select(v_lt(a.v, z), z, a.v) };
}
static inline Lanes p4p_load(const double* p) { return { v256_load(p) }; }
static inline void p4p_store(double* p, const Lanes& a) { v_store(p, a.v); }
static inline Lanes p4p_splat(double k) { return { v256_setall_f64(k) }; }

#elif CV_SIMD128_64F

struct Lanes { v_float64x2 lo, hi; };
static inline Lanes p4p_add(const Lanes& a, const Lanes& b) { return { v_add(a.lo, b.lo), v_add(a.hi, b.hi) }; }
static inline Lanes p4p_sub(const Lanes& a, const Lanes& b) { return { v_sub(a.lo, b.lo), v_sub(a.hi, b.hi) }; }
static inline Lanes p4p_mul(const Lanes& a, const Lanes& b) { return { v_mul(a.lo, b.lo), v_mul(a.hi, b.hi) }; }
static inline Lanes p4p_div(const Lanes& a, const Lanes& b) { return { v_div(a.lo, b.lo), v_div(a.hi, b.hi) }; }
static inline Lanes p4p_neg(const Lanes& a)
{
    const v_float64x2 z = v_setzero_f64();
    return { v_sub(z, a.lo), v_sub(z, a.hi) };
}
static inline Lanes p4p_mad(const Lanes& a, const Lanes& b, const Lanes& c)
{
    return { v_fma(a.lo, b.lo, c.lo), v_fma(a.hi, b.hi, c.hi) };
}
static inline Lanes p4p_sqrt(const Lanes& a) { return { v_sqrt(a.lo), v_sqrt(a.hi) }; }
static inline Lanes p4p_clamp_negative(const Lanes& a)
{
    const v_float64x2 z = v_setzero_f64();
    return { v_select(v_lt(a.lo, z), z, a.lo), v_select(v_lt(a.hi, z), z, a.hi) };
}
static inline Lanes p4p_load(const double* p) { return { v_load(p), v_load(p + 2) }; }
static inline void p4p_store(double* p, const Lanes& a) { v_store(p, a.lo); v_store(p + 2, a.hi); }
static inline Lanes p4p_splat(double k) { const v_float64x2 s = v_setall_f64(k); return { s, s }; }

#else

struct Lanes { double v[4]; };
#define CV_P4P_LANEWISE(expr) Lanes r; for (int i = 0; i < 4; i++) r.v[i] = (expr); return r
static inline Lanes p4p_add(const Lanes& a, const Lanes& b) { CV_P4P_LANEWISE(a.v[i] + b.v[i]); }
static inline Lanes p4p_sub(const Lanes& a, const Lanes& b) { CV_P4P_LANEWISE(a.v[i] - b.v[i]); }
static inline Lanes p4p_mul(const Lanes& a, const Lanes& b) { CV_P4P_LANEWISE(a.v[i] * b.v[i]); }
static inline Lanes p4p_div(const Lanes& a, const Lanes& b) { CV_P4P_LANEWISE(a.v[i] / b.v[i]); }
static inline Lanes p4p_neg(const Lanes& a) { CV_P4P_LANEWISE(-a.v[i]); }
static inline Lanes p4p_mad(const Lanes& a, const Lanes& b, const Lanes& c) { CV_P4P_LANEWISE(a.v[i] * b.v[i] + c.v[i]); }
static inline Lanes p4p_sqrt(const Lanes& a) { CV_P4P_LANEWISE(std::sqrt(a.v[i])); }
static inline Lanes p4p_clamp_negative(const Lanes& a) { CV_P4P_LANEWISE(a.v[i] < 0 ? 0.0 : a.v[i]); }
static inline Lanes p4p_load(const double* p) { CV_P4P_LANEWISE(p[i]); }
static inline void p4p_store(double* p, const Lanes& a) { for (int i = 0; i < 4; i++) p[i] = a.v[i]; }
#undef CV_P4P_LANEWISE
static inline Lanes p4p_splat(double k) { return { { k, k, k, k } }; }

#endif

// p4pEvalQ0Coeffs(in, x0, x1, x2): coefficients of Q0, generated
#include "p4p_q0_coeffs.inl"

} // namespace

double solveScales(const Vec3d P[4], const Vec3d q[4], double scales[4])
{
    // 1. Dot products of the rays and squared distances of the 3D points.
    double G[4][4], D[4][4];
    for (int i = 0; i < 4; i++)
    {
        D[i][i] = 0;
        for (int j = i; j < 4; j++)
            G[i][j] = G[j][i] = q[i].dot(q[j]);
        for (int j = i + 1; j < 4; j++)
        {
            const Vec3d e = P[i] - P[j];
            D[i][j] = D[j][i] = e.dot(e);
        }
    }
    // Degenerate object points have no solution: two points that coincide (three points allow up to
    // four poses), or all four on one line (the rotation about the line is not determined). The
    // tolerance, 1e-6 of the size of the object, is above the rounding of single precision input.
    {
        const double tol2 = 1e-12;
        double maxD = 0, minD = std::numeric_limits<double>::infinity();
        for (int i = 0; i < 4; i++)
            for (int j = i + 1; j < 4; j++)
            {
                maxD = std::max(maxD, D[i][j]);
                minD = std::min(minD, D[i][j]);
            }
        bool degenerate = !(minD > tol2 * maxD);   // also true for NaN
        if (!degenerate)
        {
            const Vec3d e = P[1] - P[0], c2 = e.cross(P[2] - P[0]), c3 = e.cross(P[3] - P[0]);
            degenerate = c2.dot(c2) <= tol2 * D[0][1] * D[0][2] && c3.dot(c3) <= tol2 * D[0][1] * D[0][3];
        }
        if (degenerate)
        {
            for (int i = 0; i < 4; i++)
                scales[i] = std::numeric_limits<double>::quiet_NaN();
            return std::numeric_limits<double>::infinity();
        }
    }

    // Overall scale, for conditioning: the squared edges among points 0, 1, 2 sum to 1.
    const double scale = D[0][1] + D[0][2] + D[1][2];
    const double invScale = 1.0 / scale;

    // 2a. Frame A: point 3 on the optical axis (section 3 of the paper), cyclic indices.
    double a[3], b[3], c[3], d[3], r3[3];
    for (int i = 0; i < 3; i++)
        r3[i] = 1.0 / G[i][3];
    for (int i = 0; i < 3; i++)
    {
        const int j = (i + 1) % 3, k = (i + 2) % 3;
        a[i] = D[j][k] * invScale;
        c[i] = D[i][3] * invScale;
        b[i] = G[i][i] * G[3][3] * r3[i] * r3[i];
        d[i] = G[j][k] * G[3][3] * r3[j] * r3[k];
    }

    // 2b. Frame B: point 0 on the optical axis; slots 0, 1, 2 hold points 3, 1, 2.
    double a3[3], b3[3], c3[3], d3[3], r0[4];
    for (int i = 1; i < 4; i++)
        r0[i] = 1.0 / G[i][0];
    {
        const int s[3] = { 3, 1, 2 };
        for (int k = 0; k < 3; k++)
        {
            const int u = s[k], v = s[(k + 1) % 3], w = s[(k + 2) % 3];
            a3[k] = D[v][w] * invScale;
            c3[k] = D[u][0] * invScale;
            b3[k] = G[u][u] * G[0][0] * r0[u] * r0[u];
            d3[k] = G[v][w] * G[0][0] * r0[v] * r0[w];
        }
    }

    // Lane-major input: in[variable][lane], with variables a0..2 c0..2 b0..2 d0..2.
    CV_DECL_ALIGNED(32) double in[12][4];
    for (int lane = 0; lane < 3; lane++)
        for (int k = 0; k < 3; k++)
        {
            const int o = (lane + k) % 3;
            in[k][lane] = a[o]; in[3 + k][lane] = c[o]; in[6 + k][lane] = b[o]; in[9 + k][lane] = d[o];
        }
    for (int k = 0; k < 3; k++)
    {
        in[k][3] = a3[k]; in[3 + k][3] = c3[k]; in[6 + k][3] = b3[k]; in[9 + k][3] = d3[k];
    }

    // 3. Coefficients and roots of the four quadratics, in all four lanes at once.
    Lanes x[12];
    for (int v = 0; v < 12; v++)
        x[v] = p4p_load(in[v]);
    Lanes q0, q1, q2;
    p4pEvalQ0Coeffs(x, q0, q1, q2);

    CV_DECL_ALIGNED(32) const double laneFactor[4] = { 1.0, 1.0, 1.0, b[0] };  // lane 3: to frame A
    CV_DECL_ALIGNED(32) const double laneSign[4] = { G[0][3] > 0 ? 1.0 : -1.0, G[1][3] > 0 ? 1.0 : -1.0,
                                                     G[2][3] > 0 ? 1.0 : -1.0, 1.0 };
    const Lanes inv2 = p4p_div(p4p_splat(1.0), q2);
    const Lanes halfLinear = p4p_mul(p4p_mul(q1, inv2), p4p_splat(0.5));
    const Lanes delta = p4p_sqrt(p4p_clamp_negative(
        p4p_sub(p4p_mul(halfLinear, halfLinear), p4p_mul(q0, inv2))));
    const Lanes factor = p4p_load(laneFactor), sign = p4p_load(laneSign);
    const Lanes zz0 = p4p_mul(p4p_clamp_negative(p4p_sub(delta, halfLinear)), factor);
    const Lanes zz1 = p4p_mul(p4p_clamp_negative(p4p_neg(p4p_add(halfLinear, delta))), factor);
    CV_DECL_ALIGNED(32) double zz[2][4], z[2][4];   // [root][point]: z_i^2 and signed z_i, frame A
    p4p_store(zz[0], zz0);
    p4p_store(zz[1], zz1);
    p4p_store(z[0], p4p_mul(p4p_sqrt(zz0), sign));
    p4p_store(z[1], p4p_mul(p4p_sqrt(zz1), sign));

    // 4. Error of each of the six equations (3) for each pair of root choices it involves:
    //      a_i = b_j z_j^2 + b_k z_k^2 - 2 d_i z_j z_k,   c_i = z_3^2 + b_i z_i^2 - 2 z_i z_3.
    double eA[3][2][2], eC[3][2][2];
    for (int i = 0; i < 3; i++)
    {
        const int j = (i + 1) % 3, k = (i + 2) % 3;
        for (int s = 0; s < 2; s++)
            for (int t = 0; t < 2; t++)
            {
                eA[i][s][t] = std::abs((b[j] * zz[s][j] + b[k] * zz[t][k] - a[i]) -
                                       2.0 * d[i] * z[s][j] * z[t][k]);
                eC[i][s][t] = std::abs((zz[t][3] + b[i] * zz[s][i] - c[i]) -
                                       2.0 * z[s][i] * z[t][3]);
            }
    }
    double best = std::numeric_limits<double>::infinity();
    int bestChoice = -1;
    for (int choice = 0; choice < 16; choice++)   // bit i: which root for point i
    {
        const int s0 = choice & 1, s1 = (choice >> 1) & 1, s2 = (choice >> 2) & 1, s3 = choice >> 3;
        const double err = eA[0][s1][s2] + eC[0][s0][s3] + eA[1][s2][s0] + eC[1][s1][s3] +
                           eA[2][s0][s1] + eC[2][s2][s3];
        if (err < best)   // false for NaN
        {
            best = err;
            bestChoice = choice;
        }
    }
    if (bestChoice < 0)
    {
        for (int i = 0; i < 4; i++)
            scales[i] = std::numeric_limits<double>::quiet_NaN();
        return std::numeric_limits<double>::infinity();
    }

    // Scales along the input rays (Proposition 4.3), undoing the normalization of distances.
    const double norm3 = std::sqrt(G[3][3]), sqrtScale = std::sqrt(scale);
    for (int i = 0; i < 3; i++)
        scales[i] = z[(bestChoice >> i) & 1][i] * sqrtScale * norm3 * r3[i];
    scales[3] = z[bestChoice >> 3][3] * sqrtScale / norm3;
    return best / (1.0 + c[0] + c[1] + c[2]);
}

#endif // CV_CPU_OPTIMIZATION_DECLARATIONS_ONLY

CV_CPU_OPTIMIZATION_NAMESPACE_END
}} // namespace cv::p4p
