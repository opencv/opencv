// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "test_precomp.hpp"

namespace opencv_test
{
namespace
{

Mat s = Mat_<Vec3d>({24, 1}, {
        Vec3d(214.11, 98.67, 37.97),
        Vec3d(231.94, 153.1, 85.27),
        Vec3d(204.08, 143.71, 78.46),
        Vec3d(190.58, 122.99, 30.84),
        Vec3d(230.93, 148.46, 100.84),
        Vec3d(228.64, 206.97, 97.5),
        Vec3d(229.09, 137.07, 55.29),
        Vec3d(189.21, 111.22, 92.66),
        Vec3d(223.5, 96.42, 75.45),
        Vec3d(201.82, 69.71, 50.9),
        Vec3d(240.52, 196.47, 59.3),
        Vec3d(235.73, 172.13, 54.),
        Vec3d(131.6, 75.04, 68.86),
        Vec3d(189.04, 170.43, 42.05),
        Vec3d(222.23, 74., 71.95),
        Vec3d(241.01, 199.1, 61.15),
        Vec3d(224.99, 101.4, 100.24),
        Vec3d(174.58, 152.63, 91.52),
        Vec3d(248.06, 227.69, 140.5),
        Vec3d(241.15, 201.38, 115.58),
        Vec3d(236.49, 175.87, 88.86),
        Vec3d(212.19, 133.49, 54.79),
        Vec3d(181.17, 102.94, 36.18),
        Vec3d(115.1, 53.77, 15.23)
});

TEST(Photo_ColorCorrection, test_model)
{
    cv::ccm::ColorCorrectionModel model(s / 255, cv::ccm::COLORCHECKER_MACBETH);
    Mat colorCorrectionMat = model.compute();
    Mat srcRgbl = Mat_<Vec3d>({24, 1}, {
            Vec3d(0.68078957, 0.12382801, 0.01514889),
            Vec3d(0.81177942, 0.32550452, 0.089818),
            Vec3d(0.61259378, 0.2831933, 0.07478902),
            Vec3d(0.52696493, 0.20105976, 0.00958657),
            Vec3d(0.80402284, 0.30419523, 0.12989841),
            Vec3d(0.78658646, 0.63184111, 0.12062068),
            Vec3d(0.78999637, 0.25520249, 0.03462853),
            Vec3d(0.51866697, 0.16114393, 0.1078387),
            Vec3d(0.74820768, 0.11770076, 0.06862177),
            Vec3d(0.59776825, 0.05765816, 0.02886627),
            Vec3d(0.8793145, 0.56346033, 0.0403954),
            Vec3d(0.84124847, 0.42120746, 0.03287592),
            Vec3d(0.23333214, 0.06780408, 0.05612276),
            Vec3d(0.5176423, 0.41210976, 0.01896255),
            Vec3d(0.73888613, 0.06575388, 0.06181293),
            Vec3d(0.88326036, 0.58018751, 0.04321991),
            Vec3d(0.75922531, 0.13149072, 0.1282041),
            Vec3d(0.4345097, 0.32331019, 0.10494139),
            Vec3d(0.94110142, 0.77941419, 0.26946323),
            Vec3d(0.88438952, 0.5949049 , 0.17536928),
            Vec3d(0.84722687, 0.44160449, 0.09834799),
            Vec3d(0.66743106, 0.24076803, 0.03394333),
            Vec3d(0.47141286, 0.13592419, 0.01362205),
            Vec3d(0.17377101, 0.03256864, 0.00203026)
    });
    EXPECT_MAT_NEAR(srcRgbl, model.getSrcLinearRGB(), 1e-4);

    Mat dstRgbl = Mat_<Vec3d>({24, 1}, {
            Vec3d(0.17303173, 0.08211037, 0.05672686),
            Vec3d(0.56832031, 0.29269488, 0.21835529),
            Vec3d(0.10365019, 0.19588357, 0.33140475),
            Vec3d(0.10159676, 0.14892193, 0.05188294),
            Vec3d(0.22159627, 0.21584476, 0.43461196),
            Vec3d(0.10806379, 0.51437196, 0.41264213),
            Vec3d(0.74736423, 0.20062878, 0.02807988),
            Vec3d(0.05757947, 0.10516793, 0.40296109),
            Vec3d(0.56676218, 0.08424805, 0.11969461),
            Vec3d(0.11099515, 0.04230796, 0.14292554),
            Vec3d(0.34546869, 0.50872001, 0.04944204),
            Vec3d(0.79461323, 0.35942459, 0.02051968),
            Vec3d(0.01710416, 0.05022043, 0.29220674),
            Vec3d(0.05598012, 0.30021149, 0.06871162),
            Vec3d(0.45585457, 0.03033727, 0.04085654),
            Vec3d(0.85737614, 0.56757335, 0.0068503),
            Vec3d(0.53348585, 0.08861148, 0.30750446),
            Vec3d(-0.0374061, 0.24699498, 0.40041217),
            Vec3d(0.91262695, 0.91493909, 0.89367049),
            Vec3d(0.57981916, 0.59200418, 0.59328881),
            Vec3d(0.35490581, 0.36544831, 0.36755375),
            Vec3d(0.19007357, 0.19186587, 0.19308397),
            Vec3d(0.08529188, 0.08887994, 0.09257601),
            Vec3d(0.0303193, 0.03113818, 0.03274845)
    });
    EXPECT_MAT_NEAR(dstRgbl, model.getRefLinearRGB(), 1e-4);

    Mat mask = Mat::ones(24, 1, CV_8U);
    EXPECT_MAT_NEAR(model.getMask(), mask, 0.0);

    Mat refColorMat = Mat_<double>({3, 3}, {
            0.37406520, 0.02066507, 0.05804047,
            0.12719672, 0.77389268, -0.01569404,
            -0.27627010, 0.00603427, 2.74272981
    });
    EXPECT_MAT_NEAR(colorCorrectionMat, refColorMat, 1e-4);
}

TEST(Photo_ColorCorrection, test_model_with_color_patches_mask)
{
    Mat dstData = Mat_<Vec3d>({24, 1}, {
            Vec3d(37.986, 13.555, 14.059),
            Vec3d(65.711, 18.13, 17.81),
            Vec3d(49.927, -4.88, -21.925),
            Vec3d(43.139, -13.095, 21.905),
            Vec3d(55.112, 8.843999999999999, -25.399),
            Vec3d(70.71899999999999, -33.397, -0.199),
            Vec3d(62.661, 36.067, 57.096),
            Vec3d(40.02, 10.41, -45.964),
            Vec3d(51.124, 48.239, 16.248),
            Vec3d(30.325, 22.976, -21.587),
            Vec3d(72.532, -23.709, 57.255),
            Vec3d(71.941, 19.363, 67.857),
            Vec3d(28.778, 14.179, -50.297),
            Vec3d(55.261, -38.342, 31.37),
            Vec3d(42.101, 53.378, 28.19),
            Vec3d(81.733, 4.039, 79.819),
            Vec3d(51.935, 49.986, -14.574),
            Vec3d(51.038, -28.631, -28.638),
            Vec3d(96.539, -0.425, 1.186),
            Vec3d(81.25700000000001, -0.638, -0.335),
            Vec3d(66.76600000000001, -0.734, -0.504),
            Vec3d(50.867, -0.153, -0.27),
            Vec3d(35.656, -0.421, -1.231),
            Vec3d(20.461, -0.079, -0.973)
    });

    Mat coloredMask = Mat_<uchar>({24, 1}, {
            1, 1, 1, 1, 1, 1,
            1, 1, 1, 1, 1, 1,
            1, 1, 1, 1, 1, 1,
            0, 0, 0, 0, 0, 0
    });

    cv::ccm::ColorCorrectionModel model(s/255, dstData, cv::ccm::COLOR_SPACE_LAB_D50_2, coloredMask);
    Mat colorCorrectionMat = model.compute();

    Mat refColorMat = Mat_<double>({3, 3}, {
            0.37406520, 0.02066507, 0.05804047,
            0.12719672, 0.77389268, -0.01569404,
            -0.27627010, 0.00603427, 2.74272981
    });
    EXPECT_MAT_NEAR(colorCorrectionMat, refColorMat, 1e-4);
}

TEST(Photo_ColorCorrection, test_masks_weights_1)
{
    Mat weightsList_ = Mat_<double>({24, 1}, {
            1.1, 0, 0, 1.2, 0, 0,
            1.3, 0, 0, 1.4, 0, 0,
            0.5, 0, 0, 0.6, 0, 0,
            0.7, 0, 0, 0.8, 0, 0
    });
    cv::ccm::ColorCorrectionModel model1(s / 255,cv::ccm::COLORCHECKER_MACBETH);
    model1.setColorSpace(cv::ccm::COLOR_SPACE_SRGB);
    model1.setCcmType(cv::ccm::CCM_LINEAR);
    model1.setDistance(cv::ccm::DISTANCE_CIE2000);
    model1.setLinearization(cv::ccm::LINEARIZATION_GAMMA);
    model1.setLinearizationGamma(2.2);
    model1.setLinearizationDegree(3);
    model1.setSaturatedThreshold(0, 0.98);
    model1.setWeightsList(weightsList_);
    model1.setWeightCoeff(1.5);
    Mat colorCorrectionMat = model1.compute();
    Mat weights = Mat_<double>({8, 1}, {
            1.15789474, 1.26315789, 1.36842105, 1.47368421,
            0.52631579, 0.63157895, 0.73684211, 0.84210526
    });
    EXPECT_MAT_NEAR(model1.getWeights(), weights, 1e-4);

    Mat mask = Mat_<uchar>({24, 1}, {
            true, false, false, true, false, false,
            true, false, false, true, false, false,
            true, false, false, true, false, false,
            true, false, false, true, false, false
    });
    EXPECT_MAT_NEAR(model1.getMask(), mask, 0.0);
}

TEST(Photo_ColorCorrection, test_masks_weights_2)
{
    cv::ccm::ColorCorrectionModel model2(s / 255, cv::ccm::COLORCHECKER_MACBETH);
    model2.setCcmType(cv::ccm::CCM_LINEAR);
    model2.setDistance(cv::ccm::DISTANCE_CIE2000);
    model2.setLinearization(cv::ccm::LINEARIZATION_GAMMA);
    model2.setLinearizationGamma(2.2);
    model2.setLinearizationDegree(3);
    model2.setSaturatedThreshold(0.05, 0.93);
    model2.setWeightsList(Mat());
    model2.setWeightCoeff(1.5);
    Mat colorCorrectionMat = model2.compute();
    Mat weights = Mat_<double>({20, 1}, {
            0.65554256, 1.49454705, 1.00499244, 0.79735434, 1.16327759,
            1.68623868, 1.37973155, 0.73213388, 1.0169629, 0.47430246,
            1.70312161, 0.45414218, 1.15910007, 0.7540434, 1.05049802,
            1.04551645, 1.54082353, 1.02453421, 0.6015915, 0.26154558
    });
    EXPECT_MAT_NEAR(model2.getWeights(), weights, 1e-4);

    Mat mask = Mat_<uchar>({24, 1}, {
            true, true, true, true, true, true,
            true, true, true, true, false, true,
            true, true, true, false, true, true,
            false, false, true, true, true, true
    });
    EXPECT_MAT_NEAR(model2.getMask(), mask, 0.0);
}

TEST(Photo_ColorCorrection, compute_color_correction_matrix)
{
    // read gold chartsRGB
    string path = cvtest::findDataFile("mcc/mcc_ccm_test.yml");
    FileStorage fs(path, FileStorage::READ);
    Mat chartsRGB;
    FileNode node = fs["chartsRGB"];
    node >> chartsRGB;
    ASSERT_FALSE(chartsRGB.empty()) << "chartsRGB is empty after loading from: " << path;

    // compute CCM
    cv::ccm::ColorCorrectionModel model(chartsRGB.col(1).clone().reshape(3, chartsRGB.rows/3) / 255., cv::ccm::COLORCHECKER_MACBETH);
    Mat colorCorrectionMat = model.compute();

    // read gold CCM
    node = fs["ccm"];
    ASSERT_FALSE(node.empty());
    Mat gold_ccm;
    node >> gold_ccm;
    fs.release();

    // check CCM
    EXPECT_MAT_NEAR(gold_ccm, colorCorrectionMat, 1e-8);

    const double gold_loss = 4.6386569120323129;
    // check loss
    const double loss = model.getLoss();
    EXPECT_NEAR(gold_loss, loss, 1e-8);
}

TEST(Photo_ColorCorrection, correct_image)
{
    string path = cvtest::findDataFile("mcc/mcc_ccm_test.jpg");
    Mat img = imread(path, IMREAD_COLOR);
    // read gold calibrate img
    path = cvtest::findDataFile("mcc/mcc_ccm_test_res.png");
    Mat gold_img = imread(path);

    // read gold chartsRGB
    path = cvtest::findDataFile("mcc/mcc_ccm_test.yml");
    FileStorage fs(path, FileStorage::READ);
    Mat chartsRGB;
    FileNode node = fs["chartsRGB"];
    node >> chartsRGB;
    fs.release();
    ASSERT_FALSE(chartsRGB.empty()) << "chartsRGB is empty after loading from: " << path;

    // compute CCM
    cv::ccm::ColorCorrectionModel model(chartsRGB.col(1).clone().reshape(3, chartsRGB.rows/3) / 255., cv::ccm::COLORCHECKER_MACBETH);
    Mat colorCorrectionMat = model.compute();

    // compute calibrate image
    Mat calibratedImage;
    model.correctImage(img, calibratedImage);
    // check calibrated image
    EXPECT_MAT_NEAR(gold_img, calibratedImage, 0.1);
}

TEST(Photo_ColorCorrection, serialization)
{
    auto path = cvtest::findDataFile("mcc/mcc_ccm_test.yml");
    FileStorage fs(path, FileStorage::READ);
    Mat chartsRGB;
    FileNode node = fs["chartsRGB"];
    node >> chartsRGB;
    fs.release();
    ASSERT_FALSE(chartsRGB.empty()) << "chartsRGB is empty after loading from: " << path;

    // compute CCM
    cv::ccm::ColorCorrectionModel model(chartsRGB.col(1).clone().reshape(3, chartsRGB.rows/3) / 255., cv::ccm::COLORCHECKER_MACBETH);
    Mat colorCorrectionMat = model.compute();

    //--- 1. write model to memory -------------------------------------------
    FileStorage fs1("", FileStorage::WRITE | FileStorage::MEMORY);
    model.write(fs1);
    std::string yaml1 = fs1.releaseAndGetString();

    //--- 2. read model back from memory -------------------------------------
    cv::ccm::ColorCorrectionModel model1;
    FileStorage fs2(yaml1, FileStorage::READ | FileStorage::MEMORY);
    model1.read(fs2["ColorCorrectionModel"]);
    fs2.release();

    //--- 3. write the re-loaded model again to memory -----------------------
    FileStorage fs3("", FileStorage::WRITE | FileStorage::MEMORY);
    model1.write(fs3);
    std::string yaml2 = fs3.releaseAndGetString();

    //--- 4. compare the two YAML strings ------------------------------------
    EXPECT_EQ(yaml1, yaml2);
}

static void writePolyfit(FileStorage& fs, const char* name, bool isLog, int deg, const Mat& p)
{
    fs << name << "{" << "deg" << deg;
    if (isLog)
        writePolyfit(fs, "p", false, deg, p);
    else
        fs << "p" << p;
    fs << "}";
}

static std::string makeModelWithPolyfit(int linearType, int deg, const Mat& p, bool omitPolyfit = false)
{
    const bool isLog = linearType == cv::ccm::LINEARIZATION_GRAYLOGPOLYFIT ||
                       linearType == cv::ccm::LINEARIZATION_COLORLOGPOLYFIT;
    const bool isColor = linearType == cv::ccm::LINEARIZATION_COLORPOLYFIT ||
                         linearType == cv::ccm::LINEARIZATION_COLORLOGPOLYFIT;
    FileStorage fs("", FileStorage::WRITE | FileStorage::MEMORY);
    fs << "ColorCorrectionModel" << "{"
       << "ccm" << Mat::eye(3, 3, CV_64F)
       << "loss" << 0.
       << "csEnum" << (int)cv::ccm::COLOR_SPACE_SRGB
       << "ccm_type" << (int)cv::ccm::CCM_LINEAR
       << "shape" << 9
       << "linear" << "{" << "deg" << deg;
    if (!omitPolyfit)
    {
        for (const char* name : isColor ? std::vector<const char*>{"pr", "pg", "pb"} : std::vector<const char*>{"p"})
            writePolyfit(fs, name, isLog, deg, p);
    }
    fs << "}"
       << "distance" << (int)cv::ccm::DISTANCE_CIE2000
       << "linear_type" << linearType
       << "gamma" << 2.2
       << "deg" << deg
       << "saturated_threshold" << std::vector<double>{0, 0.98}
       << "}";
    return fs.releaseAndGetString();
}

CV_ENUM(PolyfitLinearization, ccm::LINEARIZATION_GRAYPOLYFIT, ccm::LINEARIZATION_COLORPOLYFIT,
        ccm::LINEARIZATION_GRAYLOGPOLYFIT, ccm::LINEARIZATION_COLORLOGPOLYFIT)

typedef testing::TestWithParam<PolyfitLinearization> Photo_ColorCorrection_Polyfit;

TEST_P(Photo_ColorCorrection_Polyfit, read_rejects_inconsistent_polyfit)
{
    const int type = GetParam();
    const Mat img(4, 4, CV_8UC3, Scalar(10, 100, 200));
    const Mat good = Mat_<double>({4, 1}, {0., 1., 0., 0.});

    {
        cv::ccm::ColorCorrectionModel model;
        FileStorage fs(makeModelWithPolyfit(type, 3, good), FileStorage::READ | FileStorage::MEMORY);
        ASSERT_NO_THROW(model.read(fs["ColorCorrectionModel"]));
        Mat out;
        ASSERT_NO_THROW(model.correctImage(img, out));
        EXPECT_EQ(img.size(), out.size());
    }

    const Mat bad[] = {
        Mat(1, 1, CV_64F, Scalar(0.5)),                     // fewer coefficients than deg + 1
        Mat(4, 1, CV_32F, Scalar(0.5)),                     // coefficients are not double
        Mat(1, 4, CV_64F, Scalar(0.5)),                     // row vector, fromEW indexes (d, 0)
        Mat(4, 2, CV_64F, Scalar(0.5)),                     // deg + 1 rows but more than one column
        Mat(std::vector<int>{1, 1, 4}, CV_64F, Scalar(0.5)), // N-D layout with the right total
        Mat()                                               // empty coefficient Mat
    };
    for (const Mat& p : bad)
    {
        cv::ccm::ColorCorrectionModel model;
        FileStorage fs(makeModelWithPolyfit(type, 3, p), FileStorage::READ | FileStorage::MEMORY);
        EXPECT_THROW(model.read(fs["ColorCorrectionModel"]), cv::Exception) << "dims=" << p.dims << " rows=" << p.rows << " cols=" << p.cols << " type=" << p.type();
    }
    {
        cv::ccm::ColorCorrectionModel model;
        FileStorage fs(makeModelWithPolyfit(type, -1, good), FileStorage::READ | FileStorage::MEMORY);
        EXPECT_THROW(model.read(fs["ColorCorrectionModel"]), cv::Exception);
    }
    {
        // missing polyfit node: read() falls back to the default Polyfit, correctImage must throw instead of crashing
        cv::ccm::ColorCorrectionModel model;
        FileStorage fs(makeModelWithPolyfit(type, 3, good, true), FileStorage::READ | FileStorage::MEMORY);
        Mat out;
        EXPECT_THROW({ model.read(fs["ColorCorrectionModel"]); model.correctImage(img, out); }, cv::Exception);
    }
}

INSTANTIATE_TEST_CASE_P(/**/, Photo_ColorCorrection_Polyfit, PolyfitLinearization::all());

TEST(Photo_ColorCorrection, setColorSpaceDoesNotCorruptSingletonAndSerializes)
{
    cv::ccm::ColorCorrectionModel srgbBefore(s / 255, cv::ccm::COLORCHECKER_MACBETH);
    Mat ccmBefore = srgbBefore.compute();
    Mat refBefore = srgbBefore.getRefLinearRGB().clone();

    cv::ccm::ColorCorrectionModel adobeModel(s / 255, cv::ccm::COLORCHECKER_MACBETH);
    adobeModel.setColorSpace(cv::ccm::COLOR_SPACE_ADOBE_RGB);
    Mat ccmAdobe = adobeModel.compute();
    EXPECT_GT(cv::norm(ccmAdobe, ccmBefore, NORM_INF), 1e-2);

    // Default sRGB singleton must remain unmodified after another model switches color space.
    cv::ccm::ColorCorrectionModel srgbAfter(s / 255, cv::ccm::COLORCHECKER_MACBETH);
    Mat ccmAfter = srgbAfter.compute();
    EXPECT_MAT_NEAR(ccmBefore, ccmAfter, 1e-12);
    EXPECT_MAT_NEAR(refBefore, srgbAfter.getRefLinearRGB(), 1e-12);

    // Serialization must preserve the non-default color space enum and image correction output.
    FileStorage fsWrite("", FileStorage::WRITE | FileStorage::MEMORY);
    adobeModel.write(fsWrite);
    std::string yaml = fsWrite.releaseAndGetString();

    FileStorage fsRead(yaml, FileStorage::READ | FileStorage::MEMORY);
    int savedCsEnum = -1;
    fsRead["ColorCorrectionModel"]["csEnum"] >> savedCsEnum;
    EXPECT_EQ(savedCsEnum, (int)cv::ccm::COLOR_SPACE_ADOBE_RGB);

    cv::ccm::ColorCorrectionModel loadedModel;
    loadedModel.read(fsRead["ColorCorrectionModel"]);
    fsRead.release();

    const Mat img(4, 4, CV_8UC3, Scalar(40, 120, 200));
    Mat outOrig, outLoaded;
    adobeModel.correctImage(img, outOrig);
    loadedModel.correctImage(img, outLoaded);
    EXPECT_MAT_NEAR(outOrig, outLoaded, 0.0);
}

TEST(Photo_ColorCorrection, affineWithWeightCoeff)
{
    cv::ccm::ColorCorrectionModel unweighted(s / 255, cv::ccm::COLORCHECKER_MACBETH);
    unweighted.setCcmType(cv::ccm::CCM_AFFINE);
    unweighted.setDistance(cv::ccm::DISTANCE_RGBL);
    Mat ccmUnweighted = unweighted.compute();

    cv::ccm::ColorCorrectionModel weighted(s / 255, cv::ccm::COLORCHECKER_MACBETH);
    weighted.setCcmType(cv::ccm::CCM_AFFINE);
    weighted.setDistance(cv::ccm::DISTANCE_RGBL);
    weighted.setWeightCoeff(1.5);
    Mat ccmWeighted = weighted.compute();

    EXPECT_EQ(ccmWeighted.rows, 4);
    EXPECT_EQ(ccmWeighted.cols, 3);
    EXPECT_EQ(ccmWeighted.type(), CV_64F);
    EXPECT_TRUE(std::isfinite(weighted.getLoss()));
    EXPECT_GT(cv::norm(ccmWeighted, ccmUnweighted, NORM_INF), 1e-2);

    // Weighted fit starts from the SVD solution and optimizes the weighted loss, so its weighted
    // residual norm must match solve() closely and be well below the unweighted fit's weighted loss.
    Mat w = weighted.getWeights();
    Mat sqrtW;
    cv::pow(w, 0.5, sqrtW);
    Mat srcLin = weighted.getSrcLinearRGB().reshape(1, w.rows);
    Mat dstLin = weighted.getRefLinearRGB().reshape(1, w.rows);
    Mat A = srcLin.clone();
    Mat B = dstLin.clone();
    for (int r = 0; r < w.rows; ++r)
    {
        const double scale = sqrtW.at<double>(r, 0);
        A.row(r) *= scale;
        B.row(r) *= scale;
    }
    Mat svdCcm;
    cv::solve(A, B, svdCcm, DECOMP_SVD);
    Mat optRes = A * svdCcm - B;
    Mat fitRes = A * ccmWeighted - B;
    Mat unwtRes = A * ccmUnweighted - B;
    const double optLoss = std::sqrt(optRes.dot(optRes) / w.rows);
    const double fitLoss = std::sqrt(fitRes.dot(fitRes) / w.rows);
    const double unwtLoss = std::sqrt(unwtRes.dot(unwtRes) / w.rows);
    EXPECT_NEAR(weighted.getLoss(), fitLoss, 1e-6);
    EXPECT_LE(fitLoss, optLoss + 1e-3);
    EXPECT_LT(fitLoss, unwtLoss);

    // Also verify default non-linear (CIE2000) fitting with CCM_AFFINE + WeightCoeff differs from unweighted.
    cv::ccm::ColorCorrectionModel cieUnweighted(s / 255, cv::ccm::COLORCHECKER_MACBETH);
    cieUnweighted.setCcmType(cv::ccm::CCM_AFFINE);
    Mat ccmCieUnweighted = cieUnweighted.compute();

    cv::ccm::ColorCorrectionModel cieWeighted(s / 255, cv::ccm::COLORCHECKER_MACBETH);
    cieWeighted.setCcmType(cv::ccm::CCM_AFFINE);
    cieWeighted.setWeightCoeff(1.5);
    Mat ccmCieWeighted = cieWeighted.compute();
    EXPECT_MAT_NEAR(cieWeighted.getWeights(), w, 1e-6);
    EXPECT_GT(cv::norm(ccmCieWeighted, ccmCieUnweighted, NORM_INF), 1e-2);
}

TEST(Photo_ColorCorrection, affineWithWeightsList)
{
    // Synthetic linear RGB patches with known affine mapping M_true on 20 patches,
    // 2 perturbed low-weight patches (positive weight > 0), and 2 masked-out patches (weight = 0).
    Mat trueCcm = Mat_<double>({4, 3}, {
        1.10, -0.05,  0.02,
        0.04,  0.95, -0.03,
       -0.02,  0.06,  1.05,
        0.05, -0.04,  0.03
    });

    Mat srcPatches(24, 1, CV_64FC3);
    Mat dstPatches(24, 1, CV_64FC3);
    Mat weightsList = Mat::ones(24, 1, CV_64F);
    Mat expectedMask = Mat::ones(24, 1, CV_8U);

    for (int i = 0; i < 24; ++i)
    {
        const double r = 0.06 + 0.13 * (i % 7);
        const double g = 0.08 + 0.13 * ((i * 3) % 7);
        const double b = 0.10 + 0.12 * ((i * 5) % 7);
        srcPatches.at<Vec3d>(i, 0) = Vec3d(r, g, b);
        Vec3d y(
            r * trueCcm.at<double>(0, 0) + g * trueCcm.at<double>(1, 0) + b * trueCcm.at<double>(2, 0) + trueCcm.at<double>(3, 0),
            r * trueCcm.at<double>(0, 1) + g * trueCcm.at<double>(1, 1) + b * trueCcm.at<double>(2, 1) + trueCcm.at<double>(3, 1),
            r * trueCcm.at<double>(0, 2) + g * trueCcm.at<double>(1, 2) + b * trueCcm.at<double>(2, 2) + trueCcm.at<double>(3, 2));
        if (i < 2)
        {
            // Zero weight: excluded by weight_mask.
            y += Vec3d(0.4, -0.3, 0.2);
            weightsList.at<double>(i, 0) = 0.0;
            expectedMask.at<uchar>(i, 0) = 0;
        }
        else if (i < 4)
        {
            // Small positive weight with outlier target: kept in mask, down-weighted in fit.
            y += Vec3d(0.35, -0.25, 0.30);
            weightsList.at<double>(i, 0) = 1e-4;
        }
        else
        {
            weightsList.at<double>(i, 0) = 100.0;
        }
        dstPatches.at<Vec3d>(i, 0) = y;
    }

    // Equal positive weights across rows 2..23 allow outliers (rows 2..3) to corrupt the fit.
    Mat equalWeights = weightsList.clone();
    equalWeights.rowRange(2, 24).setTo(1.0);
    cv::ccm::ColorCorrectionModel equalModel(srcPatches, dstPatches, cv::ccm::COLOR_SPACE_SRGBL);
    equalModel.setColorSpace(cv::ccm::COLOR_SPACE_SRGB);
    equalModel.setLinearization(cv::ccm::LINEARIZATION_IDENTITY);
    equalModel.setCcmType(cv::ccm::CCM_AFFINE);
    equalModel.setDistance(cv::ccm::DISTANCE_RGBL);
    equalModel.setWeightsList(equalWeights);
    Mat equalCcm = equalModel.compute();

    cv::ccm::ColorCorrectionModel weightedModel(srcPatches, dstPatches, cv::ccm::COLOR_SPACE_SRGBL);
    weightedModel.setColorSpace(cv::ccm::COLOR_SPACE_SRGB);
    weightedModel.setLinearization(cv::ccm::LINEARIZATION_IDENTITY);
    weightedModel.setCcmType(cv::ccm::CCM_AFFINE);
    weightedModel.setDistance(cv::ccm::DISTANCE_RGBL);
    weightedModel.setWeightsList(weightsList);
    Mat weightedCcm = weightedModel.compute();

    EXPECT_MAT_NEAR(weightedModel.getMask(), expectedMask, 0.0);
    EXPECT_EQ(weightedModel.getWeights().rows, 22);
    EXPECT_NEAR(weightedModel.getWeights().at<double>(0, 0), 1e-4 * 22.0 / (20 * 100.0 + 2 * 1e-4), 1e-7);

    // Weighted fit recovers trueCcm closely while equal-weighted fit is skewed by outliers.
    EXPECT_MAT_NEAR(weightedCcm, trueCcm, 2e-2);
    EXPECT_LT(cv::norm(weightedCcm, trueCcm, NORM_INF), 0.25 * cv::norm(equalCcm, trueCcm, NORM_INF));
    EXPECT_LT(weightedModel.getLoss(), 1e-2);
    EXPECT_LT(weightedModel.getLoss(), equalModel.getLoss());
}

TEST(Photo_ColorCorrection, correctImageLinear)
{
    cv::ccm::ColorCorrectionModel model(s / 255, cv::ccm::COLORCHECKER_MACBETH);
    Mat ccm = model.compute();

    // Test BGR (rgb=true, default) and RGB (rgb=false): both must keep src's channel order.
    const Vec3b bgrPx(40, 120, 200);
    const Mat bgrImg(4, 4, CV_8UC3, Scalar(bgrPx[0], bgrPx[1], bgrPx[2]));
    Mat outLinearBgr, outNonLinearBgr;
    model.correctImage(bgrImg, outLinearBgr, true);
    model.correctImage(bgrImg, outNonLinearBgr, false);

    EXPECT_EQ(outLinearBgr.size(), bgrImg.size());
    EXPECT_EQ(outLinearBgr.type(), CV_64FC3);
    EXPECT_EQ(outNonLinearBgr.size(), bgrImg.size());
    EXPECT_EQ(outNonLinearBgr.type(), CV_8UC3);

    Mat linRgb = Mat_<double>({1, 3}, {
        std::pow(bgrPx[2] / 255.0, 2.2),
        std::pow(bgrPx[1] / 255.0, 2.2),
        std::pow(bgrPx[0] / 255.0, 2.2)
    });
    Mat expectedRgbMat = linRgb * ccm;
    const Vec3d expectedRgb(
        expectedRgbMat.at<double>(0, 0),
        expectedRgbMat.at<double>(0, 1),
        expectedRgbMat.at<double>(0, 2));
    // With rgb=true, dst must be in BGR order (same as bgrImg and outNonLinearBgr).
    const Vec3d actualBgr = outLinearBgr.at<Vec3d>(0, 0);
    EXPECT_NEAR(actualBgr[0], expectedRgb[2], 1e-6);
    EXPECT_NEAR(actualBgr[1], expectedRgb[1], 1e-6);
    EXPECT_NEAR(actualBgr[2], expectedRgb[0], 1e-6);

    // Apply standard sRGB OETF to outLinearBgr and verify it matches outNonLinearBgr channel-by-channel.
    auto toSrgbByte = [](double v) -> int {
        const double gammaEncoded = (v <= 0.0031308) ? (12.92 * v) : (1.055 * std::pow(v, 1.0 / 2.4) - 0.055);
        return cvRound(std::max(0.0, std::min(1.0, gammaEncoded)) * 255.0);
    };
    const Vec3b nonLinBgrPx = outNonLinearBgr.at<Vec3b>(0, 0);
    EXPECT_NEAR(nonLinBgrPx[0], toSrgbByte(actualBgr[0]), 1.0);
    EXPECT_NEAR(nonLinBgrPx[1], toSrgbByte(actualBgr[1]), 1.0);
    EXPECT_NEAR(nonLinBgrPx[2], toSrgbByte(actualBgr[2]), 1.0);

    // With rgb=false, src is RGB and dst must stay in RGB order for both islinear=true and false.
    model.setRGB(false);
    const Mat rgbImg(4, 4, CV_8UC3, Scalar(bgrPx[2], bgrPx[1], bgrPx[0]));
    Mat outLinearRgb, outNonLinearRgb;
    model.correctImage(rgbImg, outLinearRgb, true);
    model.correctImage(rgbImg, outNonLinearRgb, false);

    EXPECT_EQ(outLinearRgb.type(), CV_64FC3);
    const Vec3d actualRgb = outLinearRgb.at<Vec3d>(0, 0);
    EXPECT_NEAR(actualRgb[0], expectedRgb[0], 1e-6);
    EXPECT_NEAR(actualRgb[1], expectedRgb[1], 1e-6);
    EXPECT_NEAR(actualRgb[2], expectedRgb[2], 1e-6);
    const Vec3b nonLinRgbPx = outNonLinearRgb.at<Vec3b>(0, 0);
    EXPECT_NEAR(nonLinRgbPx[0], toSrgbByte(actualRgb[0]), 1.0);
    EXPECT_NEAR(nonLinRgbPx[1], toSrgbByte(actualRgb[1]), 1.0);
    EXPECT_NEAR(nonLinRgbPx[2], toSrgbByte(actualRgb[2]), 1.0);
}

} // namespace
} // namespace opencv_test