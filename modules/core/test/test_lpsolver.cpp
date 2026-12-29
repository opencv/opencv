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

// Solves a problem and checks the status and the maximum.
static void checkLP(const Mat& A, const Mat& B, int code, double maximum = 0)
{
    Mat z;
    ASSERT_EQ(code, cv::solveLP(A, B, z)) << B;
    if (code >= 0)
    {
        EXPECT_NEAR(maximum, A.dot(z), 1e-12 * std::abs(maximum)) << B;
    }
}

TEST(Core_LPSolver, issue_12343)
{
    Mat A = cv::Mat_<double>({4, 1}, {3., 3., 3., 4.});
    Mat B = cv::Mat_<double>({4, 5}, {
            0., 1., 4., 4., 3.,
            3., 1., 2., 2., 3.,
            4., 4., 0., 1., 4.,
            4., 0., 4., 1., 4.
    });
    checkLP(A, B, SOLVELP_SINGLE, 189. / 37);
}

// The solver must not take a rounding error for a small number.
TEST(Core_LPSolver, rounding_errors)
{
    // The objective is parallel to a constraint.
    checkLP(Mat1d({2, 1}, {0.3, -0.7}), Mat1d({1, 3}, {0.3, -0.7, 0.1}), SOLVELP_MULTI, 0.1);
    checkLP(Mat1d({2, 1}, {6., 5.}), Mat1d({2, 3}, {0.6, 0.5, 1., 3., 2.5, 5.}), SOLVELP_MULTI, 10.);
    checkLP(Mat1d({2, 1}, {-3., -1.}), Mat1d({3, 3}, {-3., -1., -3., -2., -4., -3., 1., 2., 6.}), SOLVELP_MULTI, -3.);
    // Two constraints set 6x - 7y to -12.
    checkLP(Mat1d({2, 1}, {12., -14.}), Mat1d({5, 3}, {-9., 10., -3., -15., -35., -50., 6., -7., -12., -18., 21., 36., -3., -7., -10.}), SOLVELP_MULTI, -24.);
    // The last row is 1.1 times the second one.
    checkLP(Mat1d({3, 1}, {0., 0., 1.}), Mat1d({3, 4}, {9., 0., 8., 6., 3., -7., -7., -1., 3.3, -7.7, -7.7, -1.1}), SOLVELP_MULTI, 0.75);
    // Transport from two warehouses to two shops.
    checkLP(Mat1d({4, 1}, {-1., -2., -2., -1.}), Mat1d({4, 5}, {1., 1., 0., 0., 1., 0., 0., 1., 1., 2., -1., 0., -1., 0., -2., 0., -1., 0., -1., -1.}), SOLVELP_SINGLE, -4.);
    // The limits are large, so rounding the solution to double changes the left sides by more than constr_eps.
    checkLP(Mat1d({2, 1}, {1., 1.}), Mat1d({2, 3}, {1., 3., 50000., 9., 1., 40000.}), SOLVELP_SINGLE, 240000. / 13);
    // The helper variable of phase 1 stays in the basis with the value 0.
    checkLP(Mat1d({2, 1}, {1., -4.}), Mat1d({2, 3}, {-4., -3., -2., 2., 0., 0.}), SOLVELP_SINGLE, -8. / 3);
}

// Here the small difference between two rows is real and decides the answer.
TEST(Core_LPSolver, nearly_parallel_rows)
{
    const double M = 1 << 20;
    checkLP(Mat1d({2, 1}, {M + 1, -M - 2}), Mat1d({1, 3}, {M, -M - 1, 0.}), SOLVELP_UNBOUNDED);
    checkLP(Mat1d({2, 1}, {1., 0.}), Mat1d({2, 3}, {M, 1 - M, 0., -M - 1, M, 1.}), SOLVELP_SINGLE, M - 1);
    checkLP(Mat1d({3, 1}, {2., 9., 1.}), Mat1d({2, 4}, {std::nextafter(36., 37.), -15., 3., 0., -12., 5., -1., 6.}), SOLVELP_UNBOUNDED);
    // ax - by <= 1 and -ax + (b + 1/y0)y <= 0 limit y to y0.
    const double abk[][3] = {{1, 1, 42}, {1, 1, 49}, {3, 13, 49}, {1, 1, 52}};
    for (const auto& t : abk)
    {
        const double a = t[0], b = t[1], y0 = std::ldexp(1., (int)t[2]);
        checkLP(Mat1d({2, 1}, {1., 1.}), Mat1d({2, 3}, {a, -b, 1., -a, b + 1 / y0, 0.}), SOLVELP_SINGLE, (1 + b * y0) / a + y0);
    }
}

TEST(Core_LPSolver, infinite_rhs)
{
    const double inf = std::numeric_limits<double>::infinity();
    checkLP(Mat1d({2, 1}, {1., 1.}), Mat1d({3, 3}, {1., 0., 5., 0., 1., 7., 1., 1., inf}), SOLVELP_SINGLE, 12.);
    checkLP(Mat1d({2, 1}, {1., 1.}), Mat1d({4, 3}, {-1., -1., -1., 1., 0., 2., 0., 1., 2., 1., 2., inf}), SOLVELP_SINGLE, 4.);
    checkLP(Mat1d({1, 1}, {1.}), Mat1d({2, 2}, {1., 5., -1., -inf}), SOLVELP_UNFEASIBLE);
    // Intermediate ratio overflow (-1e200 / 1e-200) must report SOLVELP_LOST, not a suboptimal SOLVELP_SINGLE.
    checkLP(Mat1d({2, 1}, {1., 1.}),
            Mat1d({3, 3}, {1e-200, -1e200, 1e100, 0., 1., 5., 1., 0., 2e300}), SOLVELP_LOST);
}

TEST(Core_LPSolver, constr_eps)
{
    // x is at most 7 / 100 and at least 0.07, which is rounded up.
    checkLP(Mat1d({1, 1}, {1.}), Mat1d({2, 2}, {100., 7., -1., -0.07}), SOLVELP_SINGLE, 0.07);

    const Mat A = Mat1d({1, 1}, {1.}), B = Mat1d({2, 2}, {1., 1., -1., -1. - 1e-11});
    Mat z;
    EXPECT_EQ(SOLVELP_UNFEASIBLE, cv::solveLP(A, B, z));
    EXPECT_EQ(SOLVELP_SINGLE, cv::solveLP(A, B, z, 1e-10));
    ASSERT_EQ(SOLVELP_SINGLE, cv::solveLP(A, Mat1d({2, 2}, {1., -9e-13, -2., 0.}), z));
    EXPECT_EQ(0., z.at<double>(0)); // not a small negative number
}

TEST(Core_LPSolver, single_precision_constraints)
{
    checkLP(Mat1d({3, 1}, {3., 1., 2.}), Mat1f({3, 4}, {1, 1, 3, 30, 2, 2, 5, 24, 4, 1, 2, 36}), SOLVELP_SINGLE, 28.);
}

// x solves this problem and y its dual problem, so the maximum is the value of x.
TEST(Core_LPSolver, large_covering_problem)
{
    const int n = 100;
    Mat1i r(n, n + 2);
    randu(r, -9, 10);
    const Mat1d R(r), C = min(R.colRange(0, n), 0), p = R.col(n), q = R.col(n + 1);
    const Mat1d x = max(p, 0), y = max(q, 0), A = C.t() * y + min(p, 0), b = C * x - min(q, 0);
    Mat B, z;
    hconcat(C, b, B);
    ASSERT_GE(cv::solveLP(A, B, z), 0);
    EXPECT_NEAR(1., A.dot(z) / A.dot(x), 1e-12);
}

}} // namespace
