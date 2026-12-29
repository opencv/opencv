// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
#include "test_precomp.hpp"

namespace opencv_test { namespace {

typedef testing::TestWithParam< tuple<int, int> > Imgproc_Integral;

// Widths from 256 up select the vectorized implementations
TEST_P(Imgproc_Integral, submatrix_dst)
{
    const int depth = get<0>(GetParam());
    const int cn    = get<1>(GetParam());
    const int sdepth = depth == CV_8U ? CV_32S : CV_64F;

    for (int width : { 5, 256, 299 })
    {
        SCOPED_TRACE(testing::Message() << "width=" << width);
        // integer values keep all the sums exact
        Mat values(9, width, CV_8UC(cn)), src;
        randu(values, 0, 256);
        values.convertTo(src, depth);

        // the outputs are parts of larger matrices, which must not be changed around them
        const Rect roi(7, 1, width + 1, src.rows + 1);
        const Size parentSize(roi.width + 14, roi.height + 2);
        Mat ref(parentSize, CV_64FC(cn)), sqref(parentSize, CV_64FC(cn));
        ref.reshape(1).setTo(77);
        sqref.reshape(1).setTo(77);
        Mat sum, sqsum = sqref.clone();
        ref.convertTo(sum, sdepth);

        Mat r = ref(roi), sqr = sqref(roi);
        r.reshape(1).setTo(0);
        sqr.reshape(1).setTo(0);
        for (int y = 0; y < src.rows; y++)
            for (int c = 0; c < cn; c++)
            {
                double s = 0, sq = 0;
                for (int x = 0; x < width; x++)
                {
                    const double v = values.ptr<uchar>(y)[x * cn + c];
                    const int i = (x + 1) * cn + c;
                    s += v;
                    sq += v * v;
                    r.ptr<double>(y + 1)[i] = r.ptr<double>(y)[i] + s;
                    sqr.ptr<double>(y + 1)[i] = sqr.ptr<double>(y)[i] + sq;
                }
            }

        Mat sumRoi = sum(roi), sqsumRoi = sqsum(roi);
        cv::integral(src, sumRoi, sqsumRoi, sdepth, CV_64F);
        sum.convertTo(sum, CV_64F);
        EXPECT_EQ(0, cvtest::norm(ref, sum, NORM_INF));
        EXPECT_EQ(0, cvtest::norm(sqref, sqsum, NORM_INF));
    }
}

INSTANTIATE_TEST_CASE_P(/**/, Imgproc_Integral, testing::Combine(
    testing::Values(CV_8U, CV_16U, CV_16S, CV_32F, CV_64F),
    testing::Range(1, 10)));

}} // namespace
