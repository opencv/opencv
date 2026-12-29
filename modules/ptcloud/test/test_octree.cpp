// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "test_precomp.hpp"

namespace opencv_test { namespace {

using namespace cv;

class OctreeTest: public testing::Test
{
protected:
    void SetUp() override
    {
        pointCloudSize = 1000;
        resolution = 0.0001;
        int scale;
        Point3i pmin, pmax;
        scale = 1 << 20;
        pmin = Point3i(-scale, -scale, -scale);
        pmax = Point3i(scale, scale, scale);

        // SetUp() runs before cvtest::testSetUp() reseeds theRNG()
        theRNG().state = cvtest::param_seed;
        RNG& rng_Point = theRNG();

        // Generate 3D PointCloud
        for(size_t i = 0; i < pointCloudSize; i++)
        {
            float _x = 10 * (float)rng_Point.uniform(pmin.x, pmax.x)/scale;
            float _y = 10 * (float)rng_Point.uniform(pmin.y, pmax.y)/scale;
            float _z = 10 * (float)rng_Point.uniform(pmin.z, pmax.z)/scale;
            pointCloud.push_back(Point3f(_x, _y, _z));
        }

        // Generate Octree From PointCloud
        treeTest = Octree::createWithResolution(resolution, pointCloud);

        // Randomly generate another 3D point.
        float _x = 10 * (float)rng_Point.uniform(pmin.x, pmax.x)/scale;
        float _y = 10 * (float)rng_Point.uniform(pmin.y, pmax.y)/scale;
        float _z = 10 * (float)rng_Point.uniform(pmin.z, pmax.z)/scale;
        restPoint = Point3f(_x, _y, _z);
    }

public:
    //Origin point cloud data
    std::vector<Point3f> pointCloud;

    //Point cloud data from octree
    std::vector<Point3f> restorePointCloudData;

    //Color attribute of pointCloud from octree
    std::vector<Point3f> restorePointCloudColor;

    size_t pointCloudSize;
    Point3f restPoint;
    Ptr<Octree> treeTest;
    double resolution;
};

TEST_F(OctreeTest, BasicFunctionTest)
{
    // Check if the point in Bound.
    EXPECT_TRUE(treeTest->isPointInBound(restPoint));
    EXPECT_FALSE(treeTest->isPointInBound(restPoint + Point3f(60, 60, 60)));

    // insert, delete Test.
    EXPECT_FALSE(treeTest->deletePoint(restPoint));
    EXPECT_FALSE(treeTest->insertPoint(restPoint + Point3f(60, 60, 60)));
    EXPECT_TRUE(treeTest->insertPoint(restPoint));
    EXPECT_TRUE(treeTest->deletePoint(restPoint));

    EXPECT_FALSE(treeTest->empty());
    EXPECT_NO_THROW(treeTest->clear());
    EXPECT_TRUE(treeTest->empty());
}

TEST(Octree, DeleteToEmptyAndEmptySearchTest)
{
    const std::vector<Point3f> pts = {{0.1f, 0.2f, 0.3f}, {1.5f, 1.5f, 1.5f}};
    const Point3f outOfBound(10.0f, 10.0f, 10.0f);
    Ptr<Octree> tree = Octree::createWithResolution(0.25, pts);
    EXPECT_FALSE(tree->empty());

    // Ordinary partial deletion preserves remaining points
    EXPECT_TRUE(tree->deletePoint(pts[0]));
    EXPECT_FALSE(tree->empty());
    EXPECT_FALSE(tree->deletePoint(pts[0]));

    std::vector<Point3f> knnPts, radPts, restoredPts, restoredColors;
    std::vector<float> knnDists, radDists;
    EXPECT_NO_THROW(tree->KNNSearch(pts[1], 1, knnPts, knnDists));
    ASSERT_EQ(1u, knnPts.size());
    EXPECT_EQ(pts[1], knnPts[0]);
    EXPECT_EQ(1, tree->radiusNNSearch(pts[1], 1.0f, radPts, radDists));
    ASSERT_EQ(1u, radPts.size());
    EXPECT_EQ(pts[1], radPts[0]);
    EXPECT_TRUE(tree->isPointInBound(pts[1]));
    EXPECT_FALSE(tree->isPointInBound(outOfBound));
    EXPECT_NO_THROW(tree->getPointCloudByOctree(restoredPts, restoredColors));
    EXPECT_EQ(1u, restoredPts.size());

    // Delete final point -> empty() becomes true, configured bounds stay valid, and empty searches return empty
    EXPECT_TRUE(tree->deletePoint(pts[1]));
    EXPECT_TRUE(tree->empty());
    EXPECT_TRUE(tree->isPointInBound(pts[0]));
    EXPECT_TRUE(tree->isPointInBound(pts[1]));
    EXPECT_FALSE(tree->isPointInBound(outOfBound));
    restoredColors.assign(1, Point3f(1.0f, 1.0f, 1.0f));
    EXPECT_NO_THROW(tree->getPointCloudByOctree(restoredPts, restoredColors));
    EXPECT_TRUE(restoredPts.empty());
    EXPECT_TRUE(restoredColors.empty());
    EXPECT_NO_THROW(tree->KNNSearch(pts[1], 1, knnPts, knnDists));
    EXPECT_TRUE(knnPts.empty());
    EXPECT_TRUE(knnDists.empty());
    EXPECT_EQ(0, tree->radiusNNSearch(pts[1], 1.0f, radPts, radDists));
    EXPECT_TRUE(radPts.empty());
    EXPECT_TRUE(radDists.empty());

    // Out-of-bound insertion into an empty tree must be rejected without creating an empty root
    EXPECT_FALSE(tree->insertPoint(outOfBound));
    EXPECT_TRUE(tree->empty());
    EXPECT_FALSE(tree->isPointInBound(outOfBound));

    // Subsequent valid insertion into emptied tree succeeds and point is searchable
    EXPECT_TRUE(tree->insertPoint(pts[0]));
    EXPECT_FALSE(tree->empty());
    EXPECT_TRUE(tree->isPointInBound(pts[0]));
    EXPECT_NO_THROW(tree->KNNSearch(pts[0], 1, knnPts, knnDists));
    ASSERT_EQ(1u, knnPts.size());
    EXPECT_EQ(pts[0], knnPts[0]);
    EXPECT_TRUE(tree->deletePoint(pts[0]));
    EXPECT_TRUE(tree->empty());
    EXPECT_TRUE(tree->isPointInBound(pts[0]));
    EXPECT_NO_THROW(tree->getPointCloudByOctree(restoredPts));
    EXPECT_TRUE(restoredPts.empty());
    EXPECT_NO_THROW(tree->KNNSearch(pts[0], 1, knnPts, knnDists));
    EXPECT_TRUE(knnPts.empty());
    EXPECT_EQ(0, tree->radiusNNSearch(pts[0], 1.0f, radPts, radDists));
    EXPECT_TRUE(radPts.empty());

    // clear() resets bounds as well as nodes
    tree->clear();
    EXPECT_TRUE(tree->empty());
    EXPECT_FALSE(tree->isPointInBound(pts[0]));
    EXPECT_FALSE(tree->insertPoint(pts[0]));
    EXPECT_FALSE(tree->deletePoint(pts[0]));
    EXPECT_TRUE(tree->empty());
}

TEST(Octree, DeletePointColorAlignmentTest)
{
    const std::vector<Point3f> pts = {
        {0.1f, 0.1f, 0.1f},
        {0.2f, 0.1f, 0.1f},
        {0.3f, 0.1f, 0.1f},
        {0.4f, 0.1f, 0.1f},
        {1.5f, 1.5f, 1.5f}
    };
    const std::vector<Point3f> cols = {
        {1.0f, 0.0f, 0.0f},
        {0.0f, 1.0f, 0.0f},
        {0.0f, 0.0f, 1.0f},
        {1.0f, 1.0f, 0.0f},
        {0.5f, 0.5f, 0.5f}
    };
    Ptr<Octree> tree = Octree::createWithResolution(1.0, pts, cols);

    auto expectRemainingColors = [&](const Ptr<Octree>& t, const std::vector<size_t>& expectedIndices,
                                     const std::vector<Point3f>& activeCols)
    {
        std::vector<Point3f> knnPts, knnCols, radPts, radCols;
        std::vector<float> sqDists;
        t->KNNSearch(Point3f(0.0f, 0.0f, 0.0f), (int)pts.size(), knnPts, knnCols, sqDists);
        ASSERT_EQ(expectedIndices.size(), knnPts.size());
        ASSERT_EQ(expectedIndices.size(), knnCols.size());
        for (size_t k = 0; k < expectedIndices.size(); ++k)
        {
            EXPECT_EQ(pts[expectedIndices[k]], knnPts[k]);
            EXPECT_EQ(activeCols[expectedIndices[k]], knnCols[k]);
        }

        EXPECT_EQ((int)expectedIndices.size(),
                  t->radiusNNSearch(Point3f(0.0f, 0.0f, 0.0f), 5.0f, radPts, radCols, sqDists));
        ASSERT_EQ(expectedIndices.size(), radCols.size());
        for (size_t k = 0; k < expectedIndices.size(); ++k)
        {
            auto it = std::find(radPts.begin(), radPts.end(), pts[expectedIndices[k]]);
            ASSERT_NE(radPts.end(), it);
            EXPECT_EQ(activeCols[expectedIndices[k]], radCols[it - radPts.begin()]);
        }
    };

    auto expectLeaf0RestoredAvg = [&](const Ptr<Octree>& t, const Point3f& expectedLeaf0Avg)
    {
        std::vector<Point3f> restoredPts, restoredCols;
        t->getPointCloudByOctree(restoredPts, restoredCols);
        ASSERT_EQ(2u, restoredPts.size());
        ASSERT_EQ(2u, restoredCols.size());
        for (size_t i = 0; i < restoredPts.size(); ++i)
        {
            if (restoredPts[i].x < 1.0f)
                EXPECT_EQ(expectedLeaf0Avg, restoredCols[i]);
            else
                EXPECT_EQ(cols[4], restoredCols[i]);
        }
    };

    // Delete first point in leaf -> {1, 2, 3, 4}
    EXPECT_TRUE(tree->deletePoint(pts[0]));
    expectRemainingColors(tree, {1, 2, 3, 4}, cols);
    expectLeaf0RestoredAvg(tree, (cols[1] + cols[2] + cols[3]) * (1.0f / 3.0f));

    // Delete middle point in leaf -> {1, 3, 4}
    EXPECT_TRUE(tree->deletePoint(pts[2]));
    expectRemainingColors(tree, {1, 3, 4}, cols);

    // Repeated deletion does not affect remaining colors
    EXPECT_FALSE(tree->deletePoint(pts[2]));
    expectRemainingColors(tree, {1, 3, 4}, cols);

    // Delete last point in leaf -> {1, 4}
    EXPECT_TRUE(tree->deletePoint(pts[3]));
    expectRemainingColors(tree, {1, 4}, cols);

    // Delete final remaining point of leaf 0 -> {4}
    EXPECT_TRUE(tree->deletePoint(pts[1]));
    expectRemainingColors(tree, {4}, cols);

    // Mixed colored and default-black (omitted color) insertions in the same leaf preserve alignment
    Ptr<Octree> mixed = Octree::createWithResolution(1.0, pts, cols);
    EXPECT_TRUE(mixed->deletePoint(pts[1]));
    EXPECT_TRUE(mixed->deletePoint(pts[2]));
    EXPECT_TRUE(mixed->deletePoint(pts[3]));
    EXPECT_TRUE(mixed->insertPoint(pts[1]));
    EXPECT_TRUE(mixed->insertPoint(pts[2], cols[2]));
    EXPECT_TRUE(mixed->insertPoint(pts[3]));
    EXPECT_TRUE(mixed->deletePoint(pts[1]));
    EXPECT_TRUE(mixed->deletePoint(pts[0]));
    std::vector<Point3f> mixedCols = cols;
    mixedCols[3] = Point3f();
    expectRemainingColors(mixed, {2, 3, 4}, mixedCols);
    expectLeaf0RestoredAvg(mixed, (cols[2] + Point3f()) * 0.5f);

    // Uncolored tree behavior after deletions
    Ptr<Octree> uncolored = Octree::createWithResolution(1.0, pts);
    EXPECT_TRUE(uncolored->deletePoint(pts[0]));
    EXPECT_TRUE(uncolored->deletePoint(pts[2]));
    std::vector<Point3f> outPts, outCols;
    std::vector<float> outDists;
    EXPECT_NO_THROW(uncolored->KNNSearch(Point3f(0.0f, 0.0f, 0.0f), 3, outPts, outDists));
    ASSERT_EQ(3u, outPts.size());
    EXPECT_EQ(pts[1], outPts[0]);
    EXPECT_EQ(pts[3], outPts[1]);
    EXPECT_EQ(pts[4], outPts[2]);
    EXPECT_EQ(3, uncolored->radiusNNSearch(Point3f(0.0f, 0.0f, 0.0f), 5.0f, outPts, outDists));
    EXPECT_THROW(uncolored->KNNSearch(Point3f(0.0f, 0.0f, 0.0f), 1, outPts, outCols, outDists), cv::Exception);
}

TEST_F(OctreeTest, RadiusSearchTest)
{
    float radius = 2.0f;
    std::vector<Point3f> outputPoints;
    std::vector<float> outputSquareDist;
    EXPECT_NO_THROW(treeTest->radiusNNSearch(restPoint, radius, outputPoints, outputSquareDist));
    EXPECT_EQ(outputPoints.size(),(unsigned int)5);

    // The output is unsorted, so let's sort it before checking
    std::map<float, Point3f> sortResults;
    for (int i = 0; i < (int)outputPoints.size(); i++)
    {
        sortResults[outputSquareDist[i]] = outputPoints[i];
    }

    std::vector<Point3f> goldVals = {
        {-8.1184864044189f, -0.528564453125f, 0.f},
        {-8.405818939208f,  -2.991247177124f, 0.f},
        {-8.88461112976f,   -1.881799697875f, 0.f},
        {-6.551313400268f,  -0.708484649658f, 0.f}
    };

    auto it = sortResults.begin();
    for (int i = 0; i < (int)goldVals.size(); i++, it++)
    {
        Point3f p = it->second;
        EXPECT_FLOAT_EQ(goldVals[i].x, p.x);
        EXPECT_FLOAT_EQ(goldVals[i].y, p.y);
    }
}

TEST_F(OctreeTest, KNNSearchTest)
{
    int K = 10;
    std::vector<Point3f> outputPoints;
    std::vector<float> outputSquareDist;
    EXPECT_NO_THROW(treeTest->KNNSearch(restPoint, K, outputPoints, outputSquareDist));

    // The output is unsorted, so let's sort it before checking
    std::map<float, Point3f> sortResults;
    for (int i = 0; i < (int)outputPoints.size(); i++)
    {
        sortResults[outputSquareDist[i]] = outputPoints[i];
    }

    std::vector<Point3f> goldVals = {
        { -8.118486404418f, -0.528564453125f, 0.f },
        { -8.405818939208f, -2.991247177124f, 0.f },
        { -8.884611129760f, -1.881799697875f, 0.f },
        { -6.551313400268f, -0.708484649658f, 0.f }
    };

    auto it = sortResults.begin();
    for (int i = 0; i < (int)goldVals.size(); i++, it++)
    {
        Point3f p = it->second;
        EXPECT_FLOAT_EQ(goldVals[i].x, p.x);
        EXPECT_FLOAT_EQ(goldVals[i].y, p.y);
    }
}

TEST_F(OctreeTest, restoreTest) {
    //restore the pointCloud data from octree.
    EXPECT_NO_THROW(treeTest->getPointCloudByOctree(restorePointCloudData,restorePointCloudColor));

    //The points in same leaf node will be seen as the same point. So if the resolution is small,
    //it will work as a downSampling function.
    EXPECT_LE(restorePointCloudData.size(),pointCloudSize);

    //The distance between the restore point cloud data and origin data should less than resolution.
    std::vector<Point3f> outputPoints;
    std::vector<float> outputSquareDist;
    EXPECT_NO_THROW(treeTest->getPointCloudByOctree(restorePointCloudData,restorePointCloudColor));
    EXPECT_NO_THROW(treeTest->KNNSearch(restorePointCloudData[0], 1, outputPoints, outputSquareDist));
    EXPECT_LE(abs(outputPoints[0].x - restorePointCloudData[0].x), resolution);
    EXPECT_LE(abs(outputPoints[0].y - restorePointCloudData[0].y), resolution);
    EXPECT_LE(abs(outputPoints[0].z - restorePointCloudData[0].z), resolution);
}

} // namespace
} // opencv_test