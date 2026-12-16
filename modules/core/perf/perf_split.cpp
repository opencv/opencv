#include "perf_precomp.hpp"

namespace opencv_test
{
using namespace perf;

typedef tuple<Size, MatType, int> Size_Depth_Channels_t;
typedef perf::TestBaseWithParam<Size_Depth_Channels_t> Size_Depth_Channels;

PERF_TEST_P( Size_Depth_Channels, split,
             testing::Combine
             (
                 testing::Values(TYPICAL_MAT_SIZES),
                 testing::Values(CV_8U, CV_16S, CV_32F, CV_64F),
                 testing::Values(2, 3, 4)
             )
           )
{
    Size sz = get<0>(GetParam());
    int depth = get<1>(GetParam());
    int channels = get<2>(GetParam());

    Mat m(sz, CV_MAKETYPE(depth, channels));
    randu(m, 0, 255);

    vector<Mat> mv;
    int runs = (sz.width <= 640) ? 8 : 1;
    TEST_CYCLE_MULTIRUN(runs) split(m, (vector<Mat>&)mv);

    SANITY_CHECK(mv, 2e-5);
}

PERF_TEST_P( Size_Depth_Channels, splitRoi,
             testing::Combine
             (
                 testing::Values(Size(224, 224), szVGA, sz1080p),
                 testing::Values(CV_8U, CV_16U, CV_32F),
                 testing::Values(2, 3, 4)
             )
           )
{
    Size sz = get<0>(GetParam());
    int depth = get<1>(GetParam());
    int channels = get<2>(GetParam());

    Mat parent(sz.height, sz.width + 2, CV_MAKETYPE(depth, channels));
    randu(parent, 0, 255);
    Mat src = parent(Rect(1, 0, sz.width, sz.height));

    // ROI planes, so that they do not start on the cache line boundaries that newly allocated matrices have.
    vector<Mat> mv;
    for (int i = 0; i < channels; ++i)
    {
        Mat plane(sz.height, sz.width + 2, depth);
        mv.push_back(plane(Rect(1, 0, sz.width, sz.height)));
    }
    int runs = (sz.width <= 640) ? 8 : 1;
    TEST_CYCLE_MULTIRUN(runs) split(src, mv);

    SANITY_CHECK_NOTHING();
}

} // namespace
