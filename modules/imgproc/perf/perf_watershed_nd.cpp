// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "perf_precomp.hpp"

namespace opencv_test {

typedef tuple<MatDepth, int, bool, bool> WatershedNDParams;  // depth, connectivity, masked, smooth
typedef perf::TestBaseWithParam<WatershedNDParams> WatershedND;

PERF_TEST_P(WatershedND, volume_128x256x256_two_markers,
            testing::Combine(testing::Values(CV_8U, CV_16U, CV_32F),
                             testing::Values(1, 3),
                             testing::Bool(), testing::Bool()))
{
    const int depth = get<0>(GetParam()), connectivity = get<1>(GetParam());
    const bool useMask = get<2>(GetParam()), smooth = get<3>(GetParam());

    const int sz[] = {128, 256, 256};
    Mat topo(3, sz, depth), markers = Mat::zeros(3, sz, CV_32S), mask(3, sz, CV_8U), labels;
    const double range = depth == CV_8U ? 255 : 1000;
    if (smooth)
    {
        // distance to the centre of the volume: one large basin, long smooth slopes
        Mat flat = Mat(3, sz, CV_32F);
        for (int z = 0; z < sz[0]; z++)
            for (int y = 0; y < sz[1]; y++)
                for (int x = 0; x < sz[2]; x++)
                    flat.at<float>(z, y, x) = (float)std::sqrt(double((z - 64) * (z - 64) + (y - 128) * (y - 128) + (x - 128) * (x - 128)));
        flat.convertTo(topo, depth, range / 180.0);
    }
    else
    {
        randu(topo, 0, range + 1);
    }
    randu(mask, 0, 100);
    mask = mask > 5;
    markers.at<int>(10, 10, 10) = 1;
    markers.at<int>(100, 200, 200) = 2;
    mask.at<uchar>(10, 10, 10) = 1;
    mask.at<uchar>(100, 200, 200) = 1;

    TEST_CYCLE() watershedND(topo, markers, labels, useMask ? mask : noArray(), connectivity);

    SANITY_CHECK_NOTHING();
}

} // namespace
