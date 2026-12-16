// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "test_precomp.hpp"
#include <climits>
#include "opencv2/core/cuda/detail/border_interpolate_detail.hpp"

namespace opencv_test { namespace {

using cv::cuda::device::brdReflect101Index;
using cv::cuda::device::brdReflectIndex;
using cv::cuda::device::brdWrapIndex;

TEST(Core_CudaBorderInterpolate, ReflectReflect101AndWrapParity)
{
    const int lengths[] = { 1, 2, 3, 5, 7, 16, 1000, INT_MAX };
    for (int len : lengths)
    {
        for (int i = -100; i <= 100; ++i)
        {
            EXPECT_EQ(cv::borderInterpolate(i, len, BORDER_REFLECT_101), brdReflect101Index(i, len))
                << "BORDER_REFLECT_101 len=" << len << " i=" << i;
            EXPECT_EQ(cv::borderInterpolate(i, len, BORDER_REFLECT), brdReflectIndex(i, len))
                << "BORDER_REFLECT len=" << len << " i=" << i;
            EXPECT_EQ(cv::borderInterpolate(i, len, BORDER_WRAP), brdWrapIndex(i, len))
                << "BORDER_WRAP len=" << len << " i=" << i;
        }

        const int extremeIndices[] = {
            INT_MIN, INT_MIN + 1, INT_MIN + 2,
            -1000000, -1001, -1000, -999,
            999, 1000, 1001, 1000000,
            INT_MAX - 2, INT_MAX - 1, INT_MAX
        };
        for (int i : extremeIndices)
        {
            EXPECT_EQ(cv::borderInterpolate(i, len, BORDER_REFLECT_101), brdReflect101Index(i, len))
                << "BORDER_REFLECT_101 extreme len=" << len << " i=" << i;
            EXPECT_EQ(cv::borderInterpolate(i, len, BORDER_REFLECT), brdReflectIndex(i, len))
                << "BORDER_REFLECT extreme len=" << len << " i=" << i;
            EXPECT_EQ(cv::borderInterpolate(i, len, BORDER_WRAP), brdWrapIndex(i, len))
                << "BORDER_WRAP extreme len=" << len << " i=" << i;
        }
    }
}

TEST(Core_CudaBorderInterpolate, NonPositiveLength)
{
    const int degenerateLengths[] = { -5, -1, 0, 1 };
    const int testIndices[] = { INT_MIN, -100, -10, -1, 0, 1, 10, 100, INT_MAX };
    for (int len : degenerateLengths)
    {
        for (int i : testIndices)
        {
            EXPECT_EQ(0, brdReflect101Index(i, len))
                << "BORDER_REFLECT_101 degenerate len=" << len << " i=" << i;
            EXPECT_EQ(0, brdReflectIndex(i, len))
                << "BORDER_REFLECT degenerate len=" << len << " i=" << i;
            EXPECT_EQ(0, brdWrapIndex(i, len))
                << "BORDER_WRAP degenerate len=" << len << " i=" << i;
        }
    }
}

}} // namespace opencv_test
