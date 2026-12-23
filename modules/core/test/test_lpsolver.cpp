/*M///////////////////////////////////////////////////////////////////////////////////////
//
//  IMPORTANT: READ BEFORE DOWNLOADING, COPYING, INSTALLING OR USING.
//
//  By downloading, copying, installing or using the software you agree to this license.
//  If you do not agree to this license, do not download, install,
//  copy or use the software.
//
//
//                           License Agreement
//                For Open Source Computer Vision Library
//
// Copyright (C) 2013, OpenCV Foundation, all rights reserved.
// Third party copyrights are property of their respective owners.
//
// Redistribution and use in source and binary forms, with or without modification,
// are permitted provided that the following conditions are met:
//
//   * Redistribution's of source code must retain the above copyright notice,
//     this list of conditions and the following disclaimer.
//
//   * Redistribution's in binary form must reproduce the above copyright notice,
//     this list of conditions and the following disclaimer in the documentation
//     and/or other materials provided with the distribution.
//
//   * The name of the copyright holders may not be used to endorse or promote products
//     derived from this software without specific prior written permission.
//
// This software is provided by the copyright holders and contributors "as is" and
// any express or implied warranties, including, but not limited to, the implied
// warranties of merchantability and fitness for a particular purpose are disclaimed.
// In no event shall the OpenCV Foundation or contributors be liable for any direct,
// indirect, incidental, special, exemplary, or consequential damages
// (including, but not limited to, procurement of substitute goods or services;
// loss of use, data, or profits; or business interruption) however caused
// and on any theory of liability, whether in contract, strict liability,
// or tort (including negligence or otherwise) arising in any way out of
// the use of this software, even if advised of the possibility of such damage.
//
//M*/
#include "test_precomp.hpp"

namespace opencv_test { namespace {

TEST(Core_LPSolver, regression_basic){
    cv::Mat A,B,z,etalon_z;

#if 1
    //cormen's example #1
    A=cv::Mat_<double>({3, 1}, {3,1,2});
    B=cv::Mat_<double>({3, 4}, {1,1,3,30,2,2,5,24,4,1,2,36});
    std::cout<<"here A goes\n"<<A<<"\n";
    cv::solveLP(A,B,z);
    std::cout<<"here z goes\n"<<z<<"\n";
    etalon_z=cv::Mat_<double>({3, 1}, {8,4,0});
    ASSERT_LT(cvtest::norm(z, etalon_z, cv::NORM_L1), 1e-12);
#endif

#if 1
    //cormen's example #2
    A=cv::Mat_<double>({1, 2}, {18,12.5});
    B=cv::Mat_<double>({3, 3}, {1,1,20,1,0,20,0,1,16});
    std::cout<<"here A goes\n"<<A<<"\n";
    cv::solveLP(A,B,z);
    std::cout<<"here z goes\n"<<z<<"\n";
    etalon_z=cv::Mat_<double>({2, 1}, {20,0});
    ASSERT_LT(cvtest::norm(z, etalon_z, cv::NORM_L1), 1e-12);
#endif

#if 1
    //cormen's example #3
    A=cv::Mat_<double>({1,2},{5,-3});
    B=cv::Mat_<double>({2,3},{1,-1,1,2,1,2});
    std::cout<<"here A goes\n"<<A<<"\n";
    cv::solveLP(A,B,z);
    std::cout<<"here z goes\n"<<z<<"\n";
    etalon_z=cv::Mat_<double>({2, 1}, {1,0});
    ASSERT_LT(cvtest::norm(z, etalon_z, cv::NORM_L1), 1e-12);
#endif
}

TEST(Core_LPSolver, regression_init_unfeasible){
    cv::Mat A,B,z,etalon_z;

#if 1
    //cormen's example #4 - unfeasible
    A=cv::Mat_<double>({1,3},{-1,-1,-1});
    B=cv::Mat_<double>({2,4},{-2,-7.5,-3,-10000,-20,-5,-10,-30000});
    std::cout<<"here A goes\n"<<A<<"\n";
    cv::solveLP(A,B,z);
    std::cout<<"here z goes\n"<<z<<"\n";
    etalon_z=cv::Mat_<double>({3, 1}, {1250,1000,0});
    ASSERT_LT(cvtest::norm(z, etalon_z, cv::NORM_L1), 1e-12);
#endif
}

TEST(DISABLED_Core_LPSolver, regression_absolutely_unfeasible){
    cv::Mat A,B,z,etalon_z;

#if 1
    //trivial absolutely unfeasible example
    A=cv::Mat_<double>({1,1},{1});
    B=cv::Mat_<double>({2,2},{1,-1});
    std::cout<<"here A goes\n"<<A<<"\n";
    int res=cv::solveLP(A,B,z);
    ASSERT_EQ(res,-1);
#endif
}

TEST(Core_LPSolver, regression_multiple_solutions){
    cv::Mat A,B,z,etalon_z;

#if 1
    //trivial example with multiple solutions
    A=cv::Mat_<double>({2,1},{1,1});
    B=cv::Mat_<double>({1,3},{1,1,1});
    std::cout<<"here A goes\n"<<A<<"\n";
    int res=cv::solveLP(A,B,z);
    printf("res=%d\n",res);
    printf("scalar %g\n",z.dot(A));
    std::cout<<"here z goes\n"<<z<<"\n";
    ASSERT_EQ(res,1);
    ASSERT_LT(fabs(z.dot(A) - 1), DBL_EPSILON);
#endif
}

TEST(Core_LPSolver, regression_cycling){
    cv::Mat A,B,z,etalon_z;

#if 1
    //example with cycling from http://people.orie.cornell.edu/miketodd/or630/SimplexCyclingExample.pdf
    A=cv::Mat_<double>({4,1},{10,-57,-9,-24});
    B=cv::Mat_<double>({3,5},{0.5,-5.5,-2.5,9,0,0.5,-1.5,-0.5,1,0,1,0,0,0,1});
    std::cout<<"here A goes\n"<<A<<"\n";
    int res=cv::solveLP(A,B,z);
    printf("res=%d\n",res);
    printf("scalar %g\n",z.dot(A));
    std::cout<<"here z goes\n"<<z<<"\n";
    ASSERT_LT(fabs(z.dot(A) - 1), DBL_EPSILON);
    //ASSERT_EQ(res,1);
#endif
}

TEST(Core_LPSolver, issue_12337)
{
    Mat A=cv::Mat_<double>({3,1},{3,1,2});
    Mat B=cv::Mat_<double>({3,4},{1,1,3,30,2,2,5,24,4,1,2,36});
    Mat1f z_float; cv::solveLP(A, B, z_float);
    Mat1d z_double; cv::solveLP(A, B, z_double);
    Mat1i z_int; cv::solveLP(A, B, z_int);
    EXPECT_ANY_THROW(Mat1b z_8u; cv::solveLP(A, B, z_8u));
}

// Degenerate problem: the first ratio test is a three-way tie.
// The optimum is unique: z = (16, 15, 0, 24) / 37, objective 189 / 37.
TEST(Core_LPSolver, issue_12343)
{
    Mat A = cv::Mat_<double>({4, 1}, {3., 3., 3., 4.});
    Mat B = cv::Mat_<double>({4, 5}, {
            0., 1., 4., 4., 3.,
            3., 1., 2., 2., 3.,
            4., 4., 0., 1., 4.,
            4., 0., 4., 1., 4.
    });
    Mat z;
    ASSERT_EQ(SOLVELP_SINGLE, cv::solveLP(A, B, z));
    Mat etalon_z = cv::Mat_<double>({4, 1}, {16. / 37, 15. / 37, 0., 24. / 37});
    ASSERT_LT(cvtest::norm(z, etalon_z, cv::NORM_L1), 1e-12);
}

// Cormen's example #1 from regression_basic with the right-hand side scaled by 1e-14.
// The solution scales with the data: nothing may be treated as zero because it is small.
TEST(Core_LPSolver, small_magnitude_data)
{
    const double scale = 1e-14;
    Mat A = cv::Mat_<double>({3, 1}, {3, 1, 2});
    Mat B = cv::Mat_<double>({3, 4}, {1, 1, 3, 30 * scale,
                                      2, 2, 5, 24 * scale,
                                      4, 1, 2, 36 * scale});
    Mat z;
    ASSERT_EQ(SOLVELP_SINGLE, cv::solveLP(A, B, z));
    Mat etalon_z = cv::Mat_<double>({3, 1}, {8 * scale, 4 * scale, 0});
    ASSERT_LT(cvtest::norm(z, etalon_z, cv::NORM_L1), 1e-12 * scale);
}

// A negative right-hand side makes solveLP start with Phase I. The objective is parallel to
// the first constraint, so the optimal points are z = (t, 3 - 3t) for 0 <= t <= 0.9.
TEST(Core_LPSolver, negative_rhs_restore_cancellation)
{
    Mat A = cv::Mat_<double>({2, 1}, {-3., -1.});
    Mat B = cv::Mat_<double>({3, 3}, {
        -3., -1., -3.,
        -2., -4., -3.,
         1.,  2.,  6.
    });
    Mat z;
    ASSERT_EQ(SOLVELP_MULTI, cv::solveLP(A, B, z));
    ASSERT_EQ(2, z.rows);
    const double t = z.at<double>(0);
    EXPECT_GE(t, -1e-12);
    EXPECT_LE(t, 0.9 + 1e-12);
    EXPECT_NEAR(3 - 3 * t, z.at<double>(1), 1e-12);
}

// x1 must be 0 and x2 >= 2/3, so the optimum is unique: z = (0, 2/3), objective -8/3.
// Phase I ends with its auxiliary variable basic at 0 and a 0 in the first column of its row.
TEST(Core_LPSolver, phase1_auxiliary_basic_at_zero)
{
    Mat A = cv::Mat_<double>({2, 1}, {1., -4.});
    Mat B = cv::Mat_<double>({2, 3}, {
        -4., -3., -2.,
         2.,  0.,  0.
    });
    Mat z;
    ASSERT_EQ(SOLVELP_SINGLE, cv::solveLP(A, B, z));
    Mat etalon_z = cv::Mat_<double>({2, 1}, {0., 2. / 3});
    ASSERT_LT(cvtest::norm(z, etalon_z, cv::NORM_L1), 1e-12);
}

// x + y <= inf is no limit at all, and it must stay so after the first pivot.
TEST(Core_LPSolver, infinite_rhs)
{
    Mat A = cv::Mat_<double>({2, 1}, {1., 1.});
    Mat B = cv::Mat_<double>({3, 3}, {
        1., 0., 5.,
        0., 1., 7.,
        1., 1., std::numeric_limits<double>::infinity()
    });
    Mat z;
    ASSERT_EQ(SOLVELP_SINGLE, cv::solveLP(A, B, z));
    Mat etalon_z = cv::Mat_<double>({2, 1}, {5., 7.});
    ASSERT_LT(cvtest::norm(z, etalon_z, cv::NORM_L1), 1e-12);
}

// The rows below are nearly parallel. The pivot leaves a small difference between them that is exact,
// not rounding noise, and the answer depends on it.
TEST(Core_LPSolver, near_parallel_objective_unbounded)
{
    const double M = 1 << 20;
    Mat A = cv::Mat_<double>({2, 1}, {M + 1, -M - 2});
    Mat B = cv::Mat_<double>({1, 3}, {M, -M - 1, 0.});
    Mat z;
    EXPECT_EQ(SOLVELP_UNBOUNDED, cv::solveLP(A, B, z));
}

TEST(Core_LPSolver, near_parallel_constraints_large_coefficients)
{
    const double M = 1 << 20;
    Mat A = cv::Mat_<double>({2, 1}, {1., 0.});
    Mat B = cv::Mat_<double>({2, 3}, {
            M, 1 - M, 0.,
        -M - 1,     M, 1.
    });
    Mat z;
    ASSERT_EQ(SOLVELP_SINGLE, cv::solveLP(A, B, z));
    Mat etalon_z = cv::Mat_<double>({2, 1}, {M - 1, M});
    ASSERT_LT(cvtest::norm(z, etalon_z, cv::NORM_L1), 1e-6);
}

typedef testing::TestWithParam<int> Core_LPSolver_NearParallelUnit;

TEST_P(Core_LPSolver_NearParallelUnit, exact_bound_preserved)
{
    const double K = std::ldexp(1., GetParam());
    Mat A = cv::Mat_<double>({2, 1}, {1., 1.});
    Mat B = cv::Mat_<double>({2, 3}, {
         1.,       -1., 1.,
        -1., 1 + 1 / K, 0.
    });
    Mat z;
    ASSERT_EQ(SOLVELP_SINGLE, cv::solveLP(A, B, z));
    Mat etalon_z = cv::Mat_<double>({2, 1}, {K + 1, K});
    ASSERT_LT(cvtest::norm(z, etalon_z, cv::NORM_L1), 1.);
}

INSTANTIATE_TEST_CASE_P(/**/, Core_LPSolver_NearParallelUnit, testing::Values(42, 49, 51, 52));

// Even after an inexact division (-1/3), the accumulated rounding error is ~0.5*DBL_EPSILON,
// strictly smaller than the genuine 2^-49 bound, and the optimum (2^49 + 1, 3*2^49) is exact.
// Allow 5% relative error in case a compiler contracts b(i,j) - coef*b(l,j) with FMA: the
// 2^-54 / 3 rounding of -1/3 (2^-54 after multiplying by -3) shifts the 2^-49 residual by 1/32
// (~3.03% change in z), while a fixed 16*DBL_EPSILON threshold returns SOLVELP_UNBOUNDED.
TEST(Core_LPSolver, near_parallel_constraints_inexact_pivot)
{
    const double K = std::ldexp(1., 49);
    Mat A = cv::Mat_<double>({2, 1}, {1., 1.});
    Mat B = cv::Mat_<double>({2, 3}, {
         3.,       -1., 3.,
        -3., 1 + 1 / K, 0.
    });
    Mat z;
    ASSERT_EQ(SOLVELP_SINGLE, cv::solveLP(A, B, z));
    Mat etalon_z = cv::Mat_<double>({2, 1}, {K + 1, 3 * K});
    ASSERT_LT(cvtest::norm(z, etalon_z, cv::NORM_L1), 0.05 * cvtest::norm(etalon_z, cv::NORM_L1));
}

// Exact operations scaled down to DBL_MIN stay exact (err == 0) and keep a 2^-52 bound intact.
TEST(Core_LPSolver, near_parallel_constraints_dbl_min_scaled)
{
    const double K = std::ldexp(1., 52);
    Mat A = cv::Mat_<double>({2, 1}, {1., 1.});
    Mat B = cv::Mat_<double>({2, 3}, {
        DBL_MIN, -DBL_MIN, DBL_MIN,
            -1., 1 + 1 / K, 0.
    });
    Mat z;
    ASSERT_EQ(SOLVELP_SINGLE, cv::solveLP(A, B, z));
    Mat etalon_z = cv::Mat_<double>({2, 1}, {K + 1, K});
    ASSERT_LT(cvtest::norm(z, etalon_z, cv::NORM_L1), 1.);
}

// A cancellation landing on exact 0.0 resets its error bound just like 0 < |x| <= lim, so a
// later large pivot does not inflate stale error into the exact 2^-49 bound of another row.
TEST(Core_LPSolver, exact_bound_after_exact_zero_cancellation)
{
    const double K = std::ldexp(1., 49);
    const double S = std::ldexp(1., 50);
    Mat A = cv::Mat_<double>({4, 1}, {1., 1., 1., 1.});
    Mat B = cv::Mat_<double>({4, 5}, {
         3.,  0.,       -1.,        0., 0.,
        -3.,  1.,        1.,        0., 0.,
         0., -S,         1.,       -1., 1.,
         0.,  0.,       -1., 1 + 1 / K, 0.
    });
    Mat z;
    ASSERT_EQ(SOLVELP_SINGLE, cv::solveLP(A, B, z));
    EXPECT_NEAR(K + 1, z.at<double>(2), 1.);
    EXPECT_NEAR(K, z.at<double>(3), 1.);
}

// When an ill-conditioned pivot saturates err to +inf, snapping clamps smoothly to 16*DBL_EPSILON*scale
// instead of disabling snapping and turning a bounded SOLVELP_MULTI problem into SOLVELP_UNBOUNDED.
// The auxiliary column t separates 0 - (-3)*fl(-1/3) so the rounding path is FMA-invariant.
TEST(Core_LPSolver, bounded_multi_after_saturated_err)
{
    const double eps47 = std::ldexp(1., -47);
    Mat A = cv::Mat_<double>({5, 1}, {3., 3., 2997., -2976., -14336.});
    Mat B = cv::Mat_<double>({4, 6}, {
         3.,  0.,       -1.,             0.,  0., 0.,
        -3.,  1.,        0.,             0.,  0., 0.,
         0., -1., 1 + eps47,         -eps47,  0., 0.,
         0.,  0.,        1., -(1 - 25. / 2048), -7., 1.
    });
    Mat z;
    ASSERT_EQ(SOLVELP_MULTI, cv::solveLP(A, B, z));
}

}} // namespace
