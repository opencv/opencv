/*M///////////////////////////////////////////////////////////////////////////////////////
// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
//M*/
#include "test_precomp.hpp"

namespace opencv_test { namespace {
TEST(Imgproc_Subdiv2D_getTriangleList, regression_5788)
{
    const float points[65][2] = {
        { 390,  802}, { 397,  883}, { 414,  963 }, { 439, 1042 }, { 472, 1113},
        { 521, 1181}, { 591, 1238}, { 678, 1284 }, { 771, 1292 }, { 853, 1281},
        { 921, 1243}, { 982, 1191}, {1030, 1121 }, {1059, 1038 }, {1072,  945},
        {1081,  849}, {1082,  749}, { 459,  734 }, { 502,  704 }, { 554,  696},
        { 609,  698}, { 660,  707}, { 818,  688 }, { 874,  661 }, { 929,  646},
        { 982,  653}, {1026,  682}, { 740,  771 }, { 748,  834 }, { 756,  897},
        { 762,  960}, { 700,  998}, { 733, 1006 }, { 766, 1011 }, { 797,  999},
        { 825,  987}, { 528,  796}, { 566,  766 }, { 617,  763 }, { 659,  794},
        { 619,  808}, { 569,  812}, { 834,  777 }, { 870,  735 }, { 918,  729},
        { 958,  750}, { 929,  773}, { 882,  780 }, { 652, 1102 }, { 701, 1079},
        { 743, 1063}, { 774, 1068}, { 807, 1057 }, { 852, 1065 }, { 896, 1077},
        { 860, 1117}, { 820, 1135}, { 783, 1141 }, { 751, 1140 }, { 706, 1130},
        { 675, 1102}, { 743, 1094}, { 774, 1094 }, { 809, 1088 }, { 878, 1082}
    };
    std::vector<cv::Point2f> pts;
    cv::Rect rect(0, 0, 1500, 2000);
    cv::Subdiv2D subdiv(rect);
    for( int i = 0; i < 65; i++ )
    {
        cv::Point2f pt(points[i][0], points[i][1]);
        pts.push_back(pt);
    }

    subdiv.insert(pts);

    std::vector<cv::Vec6f> triangles;
    subdiv.getTriangleList(triangles);

    int trig_cnt = 0;
    for( std::vector<cv::Vec6f>::const_iterator it = triangles.begin(); it != triangles.end(); it++, trig_cnt++ )
    {
        EXPECT_TRUE( (0 <= triangles.at(trig_cnt).val[0] && triangles.at(trig_cnt).val[0] < 1500) &&
                     (0 <= triangles.at(trig_cnt).val[1] && triangles.at(trig_cnt).val[1] < 2000) &&
                     (0 <= triangles.at(trig_cnt).val[2] && triangles.at(trig_cnt).val[2] < 1500) &&
                     (0 <= triangles.at(trig_cnt).val[3] && triangles.at(trig_cnt).val[3] < 2000) &&
                     (0 <= triangles.at(trig_cnt).val[4] && triangles.at(trig_cnt).val[4] < 1500) &&
                     (0 <= triangles.at(trig_cnt).val[5] && triangles.at(trig_cnt).val[5] < 2000) );
    }
    EXPECT_EQ(trig_cnt, 105);
}

TEST(Imgproc_Subdiv2D, issue_25696) {
    std::vector<cv::Point2f> points{
        {0, 0}, {40, 40}, {84, 104}, {86, 108}
    };

    cv::Rect subdivRect{cv::Point{-10, -10}, cv::Point{96, 118}};
    cv::Subdiv2D subdiv{subdivRect};
    subdiv.insert(points);

    std::vector<cv::Vec6f> triangles;
    subdiv.getTriangleList(triangles);

    ASSERT_EQ(static_cast<size_t>(2), triangles.size());
}

// Initialization test
TEST(Imgproc_Subdiv2D, rect2f_constructor_and_init)
{
    cv::Rect2f rect_f(0.5f, 1.5f, 100.7f, 200.3f);
    cv::Subdiv2D subdiv_f(rect_f);

    cv::Point2f pt1(50.2f, 80.1f);
    cv::Point2f pt2(75.8f, 120.9f);
    cv::Point2f pt3(25.5f, 150.3f);

    EXPECT_NO_THROW(subdiv_f.insert(pt1));
    EXPECT_NO_THROW(subdiv_f.insert(pt2));
    EXPECT_NO_THROW(subdiv_f.insert(pt3));

    cv::Subdiv2D subdiv_init;

    EXPECT_NO_THROW(subdiv_init.initDelaunay(rect_f));
    EXPECT_NO_THROW(subdiv_init.insert(pt1));
    EXPECT_NO_THROW(subdiv_init.insert(pt2));
    EXPECT_NO_THROW(subdiv_init.insert(pt3));

    std::vector<cv::Vec6f> triangles;

    EXPECT_NO_THROW(subdiv_f.getTriangleList(triangles));
    EXPECT_GT(triangles.size(), 0u);
}

// test with small coordinates
TEST(Imgproc_Subdiv2D, rect2f_edge_cases)
{
    cv::Rect2f small_rect(0.0f, 0.0f, 0.1f, 0.1f);
    cv::Subdiv2D subdiv_small(small_rect);

    cv::Point2f small_pt(0.05f, 0.05f);
    EXPECT_NO_THROW(subdiv_small.insert(small_pt));
    cv::Rect2f float_rect(10.25f, 20.75f, 50.5f, 30.25f);

    cv::Subdiv2D subdiv_float(float_rect);

    cv::Point2f float_pt1(35.125f, 35.875f);
    cv::Point2f float_pt2(45.375f, 25.625f);
    cv::Point2f float_pt3(55.750f, 45.125f);

    EXPECT_NO_THROW(subdiv_float.insert(float_pt1));
    EXPECT_NO_THROW(subdiv_float.insert(float_pt2));
    EXPECT_NO_THROW(subdiv_float.insert(float_pt3));

    std::vector<cv::Vec6f> triangles;

    subdiv_float.getTriangleList(triangles);
    EXPECT_GT(triangles.size(), 0u);
}

// #16763: the outer triangle must not cut off triangles on the convex hull.
// 0: uniform points, 1: points by the right edge, 2: points at the top, far from the queries.
typedef testing::TestWithParam<int> Imgproc_Subdiv2D_Hull;
TEST_P(Imgproc_Subdiv2D_Hull, triangles_nearest_facets)
{
    const int mode = GetParam();
    RNG& rng = theRNG();
    for (int iter = 0; iter < 100; iter++)
    {
        const int w = rng.uniform(100, 1000), h = rng.uniform(100, 1000);
        std::vector<Point2f> pts;
        for (int i = rng.uniform(3, 15); i > 0; i--)
        {
            const int x = mode == 1 ? w - 1 - rng.uniform(0, 3) : rng.uniform(0, w);
            const int y = mode == 2 ? rng.uniform(0, h / 4) : rng.uniform(0, h);
            pts.push_back(Point2f((float)x, (float)y));
        }
        Subdiv2D subdiv(Rect(0, 0, w, h));
        subdiv.insert(pts);

        std::vector<Vec6f> triangles;
        subdiv.getTriangleList(triangles);
        double area = 0;
        for (const Vec6f& t : triangles)
            area += std::abs(((double)t[2] - t[0]) * ((double)t[5] - t[1]) - ((double)t[3] - t[1]) * ((double)t[4] - t[0])) / 2;
        std::vector<Point2f> hull;
        convexHull(pts, hull);
        ASSERT_EQ(contourArea(hull), area) << "iter " << iter;

        for (int q = 0; q < 10; q++)
        {
            const Point2f query((float)rng.uniform(0, w), (float)rng.uniform(h / 2, h));
            const Point2f nearest = subdiv.getVertex(subdiv.findNearest(query));
            double best = DBL_MAX;
            for (const Point2f& p : pts)
                best = std::min(best, cv::norm(p - query));
            ASSERT_NEAR(best, cv::norm(nearest - query), 1e-3) << "iter " << iter << ", query " << query;
        }

        // a facet vertex is not closer to another site, and the facet of the nearest site contains the query
        std::vector<std::vector<Point2f> > facets;
        std::vector<Point2f> centers;
        subdiv.getVoronoiFacetList(std::vector<int>(), facets, centers);
        for (size_t i = 0; i < facets.size(); i++)
            for (const Point2f& v : facets[i])
                for (const Point2f& c : centers)
                    ASSERT_LE(cv::norm(v - centers[i]), cv::norm(v - c) * (1 + 1e-3))
                        << "iter " << iter << ", facet of " << centers[i] << ", vertex " << v;
        for (int q = 0; q < 10; q++)
        {
            const Point2f query((float)rng.uniform(-w, 2 * w), (float)rng.uniform(-h, 2 * h));
            size_t best = 0;
            for (size_t i = 1; i < centers.size(); i++)
                if (cv::norm(centers[i] - query) < cv::norm(centers[best] - query))
                    best = i;
            ASSERT_GE(pointPolygonTest(facets[best], query, true), -1e-2) << "iter " << iter << ", query " << query;
        }
    }
}
INSTANTIATE_TEST_CASE_P(/**/, Imgproc_Subdiv2D_Hull, testing::Values(0, 1, 2));

TEST(Imgproc_Subdiv2D, voronoi_empty)
{
    Subdiv2D subdiv;
    std::vector<std::vector<Point2f> > facets;
    std::vector<Point2f> centers;
    subdiv.getVoronoiFacetList(std::vector<int>(), facets, centers);
    EXPECT_TRUE(facets.empty());
    EXPECT_TRUE(centers.empty());
}

TEST(Imgproc_Subdiv2D, findNearest_outside_hull)
{
    Subdiv2D subdiv(Rect(0, 0, 482, 263));
    subdiv.insert(std::vector<Point2f>{ {264, 15}, {190, 9}, {474, 47} });
    EXPECT_EQ(Point2f(264, 15), subdiv.getVertex(subdiv.findNearest(Point2f(213, 225))));
}
}}
