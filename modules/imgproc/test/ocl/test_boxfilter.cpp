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
// Copyright (C) 2010-2012, Institute Of Software Chinese Academy Of Science, all rights reserved.
// Copyright (C) 2010-2012, Advanced Micro Devices, Inc., all rights reserved.
// Copyright (C) 2010-2012, Multicoreware, Inc., all rights reserved.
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
// In no event shall the Intel Corporation or contributors be liable for any direct,
// indirect, incidental, special, exemplary, or consequential damages
// (including, but not limited to, procurement of substitute goods or services;
// loss of use, data, or profits; or business interruption) however caused
// and on any theory of liability, whether in contract, strict liability,
// or tort (including negligence or otherwise) arising in any way out of
// the use of this software, even if advised of the possibility of such damage.
//
//M*/

#include "../test_precomp.hpp"
#include "opencv2/ts/ocl_test.hpp"

#ifdef HAVE_OPENCL

namespace opencv_test {
namespace ocl {

////////////////////////////////////////// boxFilter ///////////////////////////////////////////////////////

PARAM_TEST_CASE(BoxFilterBase, MatDepth, Channels, BorderType, bool, bool)
{
    static const int kernelMinSize = 2;
    static const int kernelMaxSize = 10;

    int depth, cn, borderType;
    Size ksize, dsize;
    Point anchor;
    bool normalize, useRoi;

    TEST_DECLARE_INPUT_PARAMETER(src);
    TEST_DECLARE_OUTPUT_PARAMETER(dst);

    virtual void SetUp()
    {
        depth = GET_PARAM(0);
        cn = GET_PARAM(1);
        borderType = GET_PARAM(2); // only not isolated border tested, because CPU module doesn't support isolated border case.
        normalize = GET_PARAM(3);
        useRoi = GET_PARAM(4);
    }

    void random_roi()
    {
        int type = CV_MAKE_TYPE(depth, cn);
        ksize = randomSize(kernelMinSize, kernelMaxSize);

        Size roiSize = randomSize(ksize.width, MAX_VALUE, ksize.height, MAX_VALUE);
        Border srcBorder = randomBorder(0, useRoi ? MAX_VALUE : 0);
        randomSubMat(src, src_roi, roiSize, srcBorder, type, -MAX_VALUE, MAX_VALUE);

        Border dstBorder = randomBorder(0, useRoi ? MAX_VALUE : 0);
        randomSubMat(dst, dst_roi, roiSize, dstBorder, type, -MAX_VALUE, MAX_VALUE);

        anchor.x = randomInt(-1, ksize.width);
        anchor.y = randomInt(-1, ksize.height);

        UMAT_UPLOAD_INPUT_PARAMETER(src);
        UMAT_UPLOAD_OUTPUT_PARAMETER(dst);
    }

    void Near(double threshold = 0.0)
    {
        OCL_EXPECT_MATS_NEAR(dst, threshold);
    }
};

typedef BoxFilterBase BoxFilter;

OCL_TEST_P(BoxFilter, Mat)
{
    for (int j = 0; j < test_loop_times; j++)
    {
        random_roi();

        OCL_OFF(cv::boxFilter(src_roi, dst_roi, -1, ksize, anchor, normalize, borderType));
        OCL_ON(cv::boxFilter(usrc_roi, udst_roi, -1, ksize, anchor, normalize, borderType));

        Near(depth <= CV_32S ? 1 : 3e-3);
    }
}

typedef BoxFilterBase SqrBoxFilter;

OCL_TEST_P(SqrBoxFilter, Mat)
{
    for (int j = 0; j < test_loop_times; j++)
    {
        random_roi();

        int ddepth = depth == CV_8U ? CV_32S : CV_64F;

        OCL_OFF(cv::sqrBoxFilter(src_roi, dst_roi, ddepth, ksize, anchor, normalize, borderType));
        OCL_ON(cv::sqrBoxFilter(usrc_roi, udst_roi, ddepth, ksize, anchor, normalize, borderType));

        Near(depth <= CV_32S ? 1 : 7e-2);
    }
}

OCL_INSTANTIATE_TEST_CASE_P(ImageProc, BoxFilter,
                            Combine(
                                Values(CV_8U, CV_16U, CV_16S, CV_32S, CV_32F),
                                OCL_ALL_CHANNELS,
                                Values((BorderType)BORDER_CONSTANT,
                                       (BorderType)BORDER_REPLICATE,
                                       (BorderType)BORDER_REFLECT,
                                       (BorderType)BORDER_REFLECT_101),
                                Bool(),
                                Bool()  // ROI
                                )
                           );

OCL_INSTANTIATE_TEST_CASE_P(ImageProc, SqrBoxFilter,
                            Combine(
                                Values(CV_8U, CV_16U, CV_16S, CV_32F, CV_64F),
                                OCL_ALL_CHANNELS,
                                Values((BorderType)BORDER_CONSTANT,
                                       (BorderType)BORDER_REPLICATE,
                                       (BorderType)BORDER_REFLECT,
                                       (BorderType)BORDER_REFLECT_101),
                                Bool(),
                                Bool()  // ROI
                                )
                           );


PARAM_TEST_CASE(BoxFilter3x3_cols16_rows2_Base, MatDepth, Channels, BorderType, bool, bool)
{
    int depth, cn, borderType;
    Size ksize, dsize;
    Point anchor;
    bool normalize, useRoi;

    TEST_DECLARE_INPUT_PARAMETER(src);
    TEST_DECLARE_OUTPUT_PARAMETER(dst);

    virtual void SetUp()
    {
        depth = GET_PARAM(0);
        cn = GET_PARAM(1);
        borderType = GET_PARAM(2); // only not isolated border tested, because CPU module doesn't support isolated border case.
        normalize = GET_PARAM(3);
        useRoi = GET_PARAM(4);
    }

    void random_roi()
    {
        int type = CV_MAKE_TYPE(depth, cn);
        ksize = Size(3,3);

        Size roiSize = randomSize(ksize.width, MAX_VALUE, ksize.height, MAX_VALUE);
        roiSize.width = std::max(ksize.width + 13, roiSize.width & (~0xf));
        roiSize.height = std::max(ksize.height + 1, roiSize.height & (~0x1));
        Border srcBorder = {0, 0, 0, 0};
        randomSubMat(src, src_roi, roiSize, srcBorder, type, -MAX_VALUE, MAX_VALUE);

        Border dstBorder = {0, 0, 0, 0};
        randomSubMat(dst, dst_roi, roiSize, dstBorder, type, -MAX_VALUE, MAX_VALUE);

        anchor.x = -1;
        anchor.y = -1;

        UMAT_UPLOAD_INPUT_PARAMETER(src);
        UMAT_UPLOAD_OUTPUT_PARAMETER(dst);
    }

    void Near(double threshold = 0.0)
    {
        OCL_EXPECT_MATS_NEAR(dst, threshold);
    }
};

typedef BoxFilter3x3_cols16_rows2_Base BoxFilter3x3_cols16_rows2;

OCL_TEST_P(BoxFilter3x3_cols16_rows2, Mat)
{
    for (int j = 0; j < test_loop_times; j++)
    {
        random_roi();

        OCL_OFF(cv::boxFilter(src_roi, dst_roi, -1, ksize, anchor, normalize, borderType));
        OCL_ON(cv::boxFilter(usrc_roi, udst_roi, -1, ksize, anchor, normalize, borderType));

        Near(depth <= CV_32S ? 1 : 3e-3);
    }
}

OCL_INSTANTIATE_TEST_CASE_P(ImageProc, BoxFilter3x3_cols16_rows2,
                            Combine(
                                Values((MatDepth)CV_8U),
                                Values((Channels)1),
                                Values((BorderType)BORDER_CONSTANT,
                                       (BorderType)BORDER_REPLICATE,
                                       (BorderType)BORDER_REFLECT,
                                       (BorderType)BORDER_REFLECT_101),
                                Bool(),
                                Values(false) // ROI
                                )
                           );

OCL_TEST(BoxFilter, BorderWrap)
{
    Mat src32f(32, 32, CV_32FC1);
    theRNG().fill(src32f, RNG::UNIFORM, 0.0, 255.0);
    UMat usrc32f;
    src32f.copyTo(usrc32f);

    const int borders[] = { BORDER_WRAP, BORDER_WRAP | BORDER_ISOLATED };
    for (int border : borders)
    {
        Mat dst;
        UMat udst;
        OCL_OFF(cv::boxFilter(src32f, dst, -1, Size(3, 3), Point(-1, -1), true, border));
        OCL_ON(cv::boxFilter(usrc32f, udst, -1, Size(3, 3), Point(-1, -1), true, border));
        EXPECT_LE(cv::norm(udst, dst, NORM_INF), 1e-5);
    }

    Mat src8u(32, 32, CV_8UC1);
    theRNG().fill(src8u, RNG::UNIFORM, 0, 256);
    UMat usrc8u, udst8u;
    src8u.copyTo(usrc8u);
    EXPECT_THROW(OCL_ON(cv::boxFilter(usrc8u, udst8u, -1, Size(3, 3), Point(-1, -1), true, BORDER_WRAP)), cv::Exception);
}

OCL_TEST(BoxFilter, InplaceAndSubmatrix)
{
    Mat parent(32, 32, CV_8UC1);
    theRNG().fill(parent, RNG::UNIFORM, 0, 256);

    const int ksizes[] = { 3, 5 };
    const int borders[] = { BORDER_DEFAULT, BORDER_DEFAULT | BORDER_ISOLATED };
    const Rect roi(8, 8, 16, 16);
    Mat srcRoi = parent(roi);

    for (int k : ksizes)
    {
        Mat dstRef;
        OCL_OFF(cv::boxFilter(parent, dstRef, -1, Size(k, k), Point(-1, -1), true, BORDER_DEFAULT));
        UMat usrcInplace;
        parent.copyTo(usrcInplace);
        OCL_ON(cv::boxFilter(usrcInplace, usrcInplace, -1, Size(k, k), Point(-1, -1), true, BORDER_DEFAULT));
        EXPECT_LE(cv::norm(usrcInplace, dstRef, NORM_INF), 1.0);

        for (int border : borders)
        {
            Mat dstRoiRef;
            OCL_OFF(cv::boxFilter(srcRoi, dstRoiRef, -1, Size(k, k), Point(-1, -1), true, border));
            UMat uparentInplace;
            parent.copyTo(uparentInplace);
            UMat uInplaceRoi = uparentInplace(roi);
            OCL_ON(cv::boxFilter(uInplaceRoi, uInplaceRoi, -1, Size(k, k), Point(-1, -1), true, border));
            EXPECT_LE(cv::norm(uInplaceRoi, dstRoiRef, NORM_INF), 1.0);
        }
    }
}

} } // namespace opencv_test::ocl

#endif // HAVE_OPENCL
