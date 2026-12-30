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
// Copyright (C) 2010-2012, Multicoreware, Inc., all rights reserved.
// Copyright (C) 2010-2012, Advanced Micro Devices, Inc., all rights reserved.
// Third party copyrights are property of their respective owners.
//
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
// This software is provided by the copyright holders and contributors as is and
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

///////////////////////////////////////////// matchTemplate //////////////////////////////////////////////////////////

CV_ENUM(MatchTemplType, cv::TM_CCORR, cv::TM_CCORR_NORMED, cv::TM_SQDIFF, cv::TM_SQDIFF_NORMED, cv::TM_CCOEFF, cv::TM_CCOEFF_NORMED)

PARAM_TEST_CASE(MatchTemplate, MatDepth, Channels, MatchTemplType, bool)
{
    int type;
    int depth;
    int method;
    bool use_roi;

    TEST_DECLARE_INPUT_PARAMETER(image);
    TEST_DECLARE_INPUT_PARAMETER(templ);
    TEST_DECLARE_OUTPUT_PARAMETER(result);

    virtual void SetUp()
    {
        type = CV_MAKE_TYPE(GET_PARAM(0), GET_PARAM(1));
        depth = GET_PARAM(0);
        method = GET_PARAM(2);
        use_roi = GET_PARAM(3);
    }

    void generateTestData()
    {
        Size image_roiSize = randomSize(2, 100);
        Size templ_roiSize = Size(randomInt(1, image_roiSize.width), randomInt(1, image_roiSize.height));
        Size result_roiSize = Size(image_roiSize.width - templ_roiSize.width + 1,
                                   image_roiSize.height - templ_roiSize.height + 1);

        const double upValue = 256;

        Border imageBorder = randomBorder(0, use_roi ? MAX_VALUE : 0);
        randomSubMat(image, image_roi, image_roiSize, imageBorder, type, -upValue, upValue);

        Border templBorder = randomBorder(0, use_roi ? MAX_VALUE : 0);
        randomSubMat(templ, templ_roi, templ_roiSize, templBorder, type, -upValue, upValue);

        Border resultBorder = randomBorder(0, use_roi ? MAX_VALUE : 0);
        randomSubMat(result, result_roi, result_roiSize, resultBorder, CV_32FC1, -upValue, upValue);

        UMAT_UPLOAD_INPUT_PARAMETER(image);
        UMAT_UPLOAD_INPUT_PARAMETER(templ);
        UMAT_UPLOAD_OUTPUT_PARAMETER(result);
    }

    void Near()
    {
        bool isNormed =
        method == TM_CCORR_NORMED ||
        method == TM_SQDIFF_NORMED ||
        method == TM_CCOEFF_NORMED;

        if (isNormed)
            OCL_EXPECT_MATS_NEAR(result, 3e-2);
        else
            OCL_EXPECT_MATS_NEAR_RELATIVE_SPARSE(result, 1.5e-2);
    }
};

OCL_TEST_P(MatchTemplate, Mat)
{
    for (int j = 0; j < test_loop_times; j++)
    {
        generateTestData();

        OCL_OFF(cv::matchTemplate(image_roi, templ_roi, result_roi, method));
        OCL_ON(cv::matchTemplate(uimage_roi, utempl_roi, uresult_roi, method));

        Near();
    }
}

OCL_INSTANTIATE_TEST_CASE_P(ImageProc, MatchTemplate, Combine(
                                Values(CV_8U, CV_32F),
                                Values(1, 2, 3, 4),
                                MatchTemplType::all(),
                                Bool())
                           );

TEST(MatchTemplate, ccoeff_normed_large_low_contrast_image_21788)
{
    if (!cv::ocl::haveOpenCL())
        throw SkipTestException("OpenCL is not available");
    // The kernel only accumulates in double (the actual fix) when the device supports it;
    // devices without double support keep the original, still not fully precise CV_32F
    // kernel by design (see PR discussion on #21788), so this accuracy guarantee does not
    // hold there yet.
    if (cv::ocl::Device::getDefault().doubleFPConfig() <= 0)
        throw SkipTestException("OpenCL device has no double-precision support");

    Mat image(1080, 1920, CV_8UC1);
    cv::theRNG().fill(image, RNG::UNIFORM, 178, 183);

    Mat templ = image(Rect(5, 5, 32, 32)).clone();

    bool useOCL = cv::ocl::useOpenCL();
    Mat cpuResult;
    cv::ocl::setUseOpenCL(false);
    cv::matchTemplate(image, templ, cpuResult, TM_CCOEFF_NORMED);

    UMat gpuResultU;
    cv::ocl::setUseOpenCL(true);
    cv::matchTemplate(image.getUMat(ACCESS_READ), templ.getUMat(ACCESS_READ), gpuResultU, TM_CCOEFF_NORMED);
    cv::ocl::setUseOpenCL(useOCL);
    Mat gpuResult = gpuResultU.getMat(ACCESS_READ);

    ASSERT_EQ(cpuResult.size(), gpuResult.size());

    double minCpu = 0, maxCpu = 0, minGpu = 0, maxGpu = 0;
    cv::minMaxLoc(cpuResult, &minCpu, &maxCpu);
    cv::minMaxLoc(gpuResult, &minGpu, &maxGpu);

    EXPECT_NEAR(minCpu, minGpu, 5e-2) << "CPU minVal=" << minCpu << " GPU minVal=" << minGpu;
    EXPECT_NEAR(maxCpu, maxGpu, 5e-2) << "CPU maxVal=" << maxCpu << " GPU maxVal=" << maxGpu;
    EXPECT_LE(cv::norm(cpuResult, gpuResult, NORM_INF), 5e-2);
}

PARAM_TEST_CASE(MatchTemplate_Aliasing, MatType, MatchTemplType)
{
    int type;
    int method;
    bool isNormed;

    virtual void SetUp()
    {
        type = GET_PARAM(0);
        method = GET_PARAM(1);
        isNormed = (method == TM_SQDIFF_NORMED || method == TM_CCORR_NORMED || method == TM_CCOEFF_NORMED);
    }
};

OCL_TEST_P(MatchTemplate_Aliasing, SubmatrixResultAliasingImage)
{
    Mat parent(24, 24, type);
    theRNG().fill(parent, RNG::UNIFORM, 0, 100);
    Mat templ(5, 5, type);
    theRNG().fill(templ, RNG::UNIFORM, 0, 100);

    UMat uParent, uTempl;
    parent.copyTo(uParent);
    templ.copyTo(uTempl);
    UMat uRes = uParent(Rect(0, 0, 20, 20));
    if (type == CV_32FC1)
    {
        EXPECT_EQ(uParent.u, uRes.u);
    }

    Mat ref;
    OCL_OFF(cv::matchTemplate(parent, templ, ref, method));
    OCL_ON(cv::matchTemplate(uParent, uTempl, uRes, method));

    if (isNormed)
    {
        EXPECT_MAT_NEAR(ref, uRes, 3e-2);
    }
    else
    {
        EXPECT_MAT_NEAR_RELATIVE(ref, uRes, 1.5e-2);
    }
}

OCL_TEST_P(MatchTemplate_Aliasing, SubmatrixResultAliasingTempl)
{
    Mat img(24, 24, type);
    theRNG().fill(img, RNG::UNIFORM, 1, 100);
    Mat parent(20, 20, type);
    theRNG().fill(parent, RNG::UNIFORM, 1, 100);
    Mat templ = parent(Rect(2, 2, 5, 5));

    UMat uImg, uParent;
    img.copyTo(uImg);
    parent.copyTo(uParent);
    UMat uTempl = uParent(Rect(2, 2, 5, 5));
    UMat uRes = uParent(Rect(0, 0, 20, 20));
    if (type == CV_32FC1)
    {
        EXPECT_EQ(uTempl.u, uRes.u);
    }

    Mat ref;
    OCL_OFF(cv::matchTemplate(img, templ, ref, method));
    OCL_ON(cv::matchTemplate(uImg, uTempl, uRes, method));

    if (isNormed)
    {
        EXPECT_MAT_NEAR(ref, uRes, 3e-2);
    }
    else
    {
        EXPECT_MAT_NEAR_RELATIVE(ref, uRes, 1.5e-2);
    }
}

OCL_TEST_P(MatchTemplate_Aliasing, Inplace1x1Template)
{
    Mat img(24, 24, type);
    theRNG().fill(img, RNG::UNIFORM, 1, 100);
    Mat templ(1, 1, type, Scalar(2));

    UMat uImg, uTempl;
    img.copyTo(uImg);
    templ.copyTo(uTempl);

    Mat ref;
    OCL_OFF(cv::matchTemplate(img, templ, ref, method));
    OCL_ON(cv::matchTemplate(uImg, uTempl, uImg, method));

    EXPECT_MAT_NEAR(ref, uImg, isNormed ? 3e-2 : 1e-2);
}

OCL_INSTANTIATE_TEST_CASE_P(ImageProc, MatchTemplate_Aliasing, Combine(
                                Values((MatType)CV_8UC1, (MatType)CV_32FC1),
                                MatchTemplType::all()));

} } // namespace opencv_test::ocl

#endif
