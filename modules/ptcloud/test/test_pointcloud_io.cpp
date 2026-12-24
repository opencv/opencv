// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include <opencv2/core.hpp>
#include <vector>
#include <cstdio>
#include <fstream>

#include "test_precomp.hpp"
#include "opencv2/ts.hpp"

namespace opencv_test { namespace {

struct OriginalObjGoldValues
{
    OriginalObjGoldValues()
    {
        std::array<float, 6> vals = { -5.93915f, -0.13257f, 2.55837f, 1.86743f, -1.16339f, 0.399941f };
        points =
        {
            { vals[0], vals[1], vals[2] },
            { vals[0], vals[3], vals[2] },
            { vals[0], vals[1], vals[4] },
            { vals[0], vals[3], vals[4] },
            { vals[5], vals[1], vals[2] },
            { vals[5], vals[3], vals[2] },
            { vals[5], vals[1], vals[4] },
            { vals[5], vals[3], vals[4] },
        };

        normals =
        {
            {-1.0f,  0.0f,  0.0f},
            { 0.0f,  0.0f, -1.0f},
            { 1.0f,  0.0f,  0.0f},
            { 0.0f,  0.0f,  1.0f},
            { 0.0f, -1.0f,  0.0f},
            { 0.0f,  1.0f,  0.0f}
        };

        rgb =
        {
            {0.0756f, 0.5651f, 0.5829f},
            {0.8596f, 0.1105f, 0.8455f},
            {0.8534f, 0.6143f, 0.3950f},
            {0.0438f, 0.6308f, 0.3065f},
            {0.9716f, 0.7170f, 0.8378f},
            {0.2472f, 0.7701f, 0.0234f},
            {0.6472f, 0.7467f, 0.5981f},
            {0.3502f, 0.7954f, 0.0443f}
        };

        std::vector<std::pair<int, int>> tcvals =
        {
            { 3, 0 },
            { 5, 0 },
            { 5, 2 },
            { 3, 2 },
            { 5, 4 },
            { 3, 4 },
            { 5, 6 },
            { 3, 6 },
            { 5, 8 },
            { 3, 8 },
            { 1, 4 },
            { 1, 6 },
            { 7, 4 },
            { 7, 6 },
        };

        for (const auto& p : tcvals)
        {
            texCoords.push_back({p.first * 0.125f, p.second * 0.125f});
        }

        // mesh data is duplicated for each face
        std::vector<std::array<int, 9>> fileIndices =
        {
            { 1,  1,  1, /**/ 2,  2,  1, /**/ 4,  3,  1 },
            { 3,  4,  2, /**/ 4,  3,  2, /**/ 8,  5,  2 },
            { 7,  6,  3, /**/ 8,  5,  3, /**/ 6,  7,  3 },
            { 5,  8,  4, /**/ 6,  7,  4, /**/ 2,  9,  4 },
            { 3, 11,  5, /**/ 7,  6,  5, /**/ 5,  8,  5 },
            { 8,  5,  6, /**/ 4, 13,  6, /**/ 2, 14,  6 },
        };

        for (const auto& fi : fileIndices)
        {
            pointsMesh.push_back(points.at(fi[0] - 1));
            pointsMesh.push_back(points.at(fi[3] - 1));
            pointsMesh.push_back(points.at(fi[6] - 1));
            rgbMesh.push_back(rgb.at(fi[0] - 1));
            rgbMesh.push_back(rgb.at(fi[3] - 1));
            rgbMesh.push_back(rgb.at(fi[6] - 1));

            texCoordsMesh.push_back(texCoords.at(fi[1] - 1));
            texCoordsMesh.push_back(texCoords.at(fi[4] - 1));
            texCoordsMesh.push_back(texCoords.at(fi[7] - 1));

            normalsMesh.push_back(normals.at(fi[2] - 1));
            normalsMesh.push_back(normals.at(fi[5] - 1));
            normalsMesh.push_back(normals.at(fi[8] - 1));
        }

        indices =
        {
            { 0,  1,  2},
            { 3,  4,  5},
            { 6,  7,  8},
            { 9, 10, 11},
            {12, 13, 14},
            {15, 16, 17},
        };
    }

    std::vector<Point3f> points, pointsMesh, normals, normalsMesh, rgb, rgbMesh;
    std::vector<Point2f> texCoords, texCoordsMesh;
    std::vector<std::vector<int32_t>> indices;
};

OriginalObjGoldValues origGold;

TEST(PointCloud, LoadPointCloudObj)
{
    std::vector<cv::Point3f> points, normals, rgb;

    auto folder = cvtest::TS::ptr()->get_data_path();
    cv::loadPointCloud(folder + "pointcloudio/orig.obj", points, normals, rgb);

    EXPECT_EQ(origGold.points, points);
    EXPECT_EQ(origGold.rgb, rgb);
    EXPECT_EQ(origGold.normals, normals);
}

TEST(PointCloud, LoadObjNoNormals)
{
    std::vector<cv::Point3f> points, normals;

    auto folder = cvtest::TS::ptr()->get_data_path();
    cv::loadPointCloud(folder + "pointcloudio/orig_no_norms.obj", points, normals);

    EXPECT_EQ(origGold.points, points);
    EXPECT_TRUE(normals.empty());
}

TEST(PointCloud, SaveObj)
{
    std::vector<cv::Point3f> points_gold, normals_gold, rgb_gold;

    auto folder = cvtest::TS::ptr()->get_data_path();
    auto new_path = tempfile("new.obj");

    cv::loadPointCloud(folder + "pointcloudio/orig.obj", points_gold, normals_gold, rgb_gold);
    cv::savePointCloud(new_path, points_gold, normals_gold, rgb_gold);

    std::vector<cv::Point3f> points, normals, rgb;

    cv::loadPointCloud(new_path, points, normals, rgb);

    EXPECT_EQ(normals, normals_gold);
    EXPECT_EQ(points, points_gold);
    EXPECT_EQ(rgb, rgb_gold);
    std::remove(new_path.c_str());
}

TEST(PointCloud, LoadSavePly)
{
    std::vector<cv::Point3f> points, normals, rgb;

    auto folder = cvtest::TS::ptr()->get_data_path();
    std::string new_path = tempfile("new.ply");

    cv::loadPointCloud(folder + "pointcloudio/orig.ply", points, normals, rgb);
    cv::savePointCloud(new_path, points, normals, rgb);

    std::vector<cv::Point3f> points_gold, normals_gold, rgb_gold;

    cv::loadPointCloud(new_path, points_gold, normals_gold, rgb_gold);

    EXPECT_EQ(normals_gold, normals);
    EXPECT_EQ(points_gold, points);
    EXPECT_EQ(rgb_gold, rgb);
    std::remove(new_path.c_str());
}

TEST(PointCloud, LoadSaveMeshObj)
{
    std::vector<cv::Point3f> points, normals, colors;
    std::vector<cv::Point2f> texCoords;
    std::vector<std::vector<int32_t>> indices;

    auto folder = cvtest::TS::ptr()->get_data_path();
    std::string new_path = tempfile("new_mesh.obj");

    cv::loadMesh(folder + "pointcloudio/orig.obj", points, indices, normals, colors, texCoords);
    EXPECT_EQ(origGold.pointsMesh, points);
    EXPECT_EQ(origGold.indices, indices);
    EXPECT_EQ(origGold.normalsMesh, normals);
    EXPECT_EQ(origGold.rgbMesh, colors);
    EXPECT_EQ(origGold.texCoordsMesh, texCoords);
    cv::saveMesh(new_path, points, indices, normals, colors, texCoords);

    std::vector<cv::Point3f> points_gold, normals_gold, colors_gold;
    std::vector<cv::Point2f> texCoords_gold;
    std::vector<std::vector<int32_t>> indices_gold;

    cv::loadMesh(new_path, points_gold, indices_gold, normals_gold, colors_gold, texCoords_gold);
    EXPECT_FALSE(points_gold.empty());
    EXPECT_FALSE(indices_gold.empty());
    EXPECT_FALSE(normals_gold.empty());
    EXPECT_FALSE(colors_gold.empty());
    EXPECT_FALSE(texCoords_gold.empty());

    EXPECT_EQ(normals_gold, normals);
    EXPECT_EQ(points_gold, points);
    EXPECT_EQ(indices_gold, indices);
    EXPECT_TRUE(!indices.empty());
    std::remove(new_path.c_str());
}

typedef std::string PlyTestParamsType;
typedef testing::TestWithParam<PlyTestParamsType> PlyTest;

TEST_P(PlyTest, LoadSaveMesh)
{
    std::string fname = GetParam();

    std::vector<cv::Point3f> points_gold, normals_gold, colors_gold;
    std::vector<cv::Vec3i> indices_gold;

    auto folder = cvtest::TS::ptr()->get_data_path();
    std::string new_path = tempfile("new_mesh.ply");

    cv::loadMesh(folder + fname, points_gold, indices_gold, normals_gold, colors_gold);
    size_t truePts, trueFaces;
    if (fname.find("/dragon.ply") != fname.npos)
    {
        truePts = 50000; trueFaces = 100000;
    }
    else
    {
        truePts = 8; trueFaces = 12;
    }
    EXPECT_EQ(points_gold.size(), truePts);
    EXPECT_EQ(indices_gold.size(), trueFaces);

    cv::saveMesh(new_path, points_gold, indices_gold, normals_gold, colors_gold);

    std::vector<cv::Point3f> points, normals, colors;
    std::vector<cv::Vec3i> indices;
    cv::loadMesh(new_path, points, indices, normals, colors);

    if (!normals.empty())
    {
        EXPECT_LE(cv::norm(normals_gold, normals, NORM_INF), 0);
    }
    EXPECT_LE(cv::norm(points_gold, points, NORM_INF), 0);
    EXPECT_LE(cv::norm(colors_gold, colors, NORM_INF), 0);
    EXPECT_EQ(indices_gold, indices);
    std::remove(new_path.c_str());
}


INSTANTIATE_TEST_CASE_P(PointCloud, PlyTest,
    ::testing::Values("pointcloudio/orig.ply", "pointcloudio/orig_ascii_fidx.ply", "pointcloudio/orig_bin_fidx.ply",
                      "pointcloudio/orig_ascii_vidx.ply", "pointcloudio/orig_bin.ply", "viz/dragon.ply"));

TEST(PointCloud, NonexistentFile)
{
    std::vector<cv::Point3f> points;
    std::vector<cv::Point3f> normals;

    auto folder = cvtest::TS::ptr()->get_data_path();
    cv::loadPointCloud(folder + "pointcloudio/fake.obj", points, normals);
    EXPECT_TRUE(points.empty());
    EXPECT_TRUE(normals.empty());
}

TEST(PointCloud, LoadBadExtension)
{
    std::vector<cv::Point3f> points;
    std::vector<cv::Point3f> normals;

    auto folder = cvtest::TS::ptr()->get_data_path();
    cv::loadPointCloud(folder + "pointcloudio/fake.fake", points, normals);
    EXPECT_TRUE(points.empty());
    EXPECT_TRUE(normals.empty());
}

TEST(PointCloud, SaveBadExtension)
{
    std::vector<cv::Point3f> points { cv::Point3f(1.f, 2.f, 3.f) };
    std::vector<cv::Point3f> normals;

    std::string new_path = tempfile("new.fake");

    cv::savePointCloud(new_path, points, normals);

    std::ifstream f(new_path.c_str());
    EXPECT_FALSE(f.good())
        << "savePointCloud() created a file for an unsupported extension: " << new_path;
    f.close();
    std::remove(new_path.c_str());
}

TEST(PointCloud, SaveEmptyVertices)
{
    std::vector<cv::Point3f> points;
    std::vector<cv::Point3f> normals;

    std::string new_path = tempfile("new_empty.ply");

    cv::savePointCloud(new_path, points, normals);

    std::ifstream f(new_path.c_str());
    EXPECT_FALSE(f.good())
        << "savePointCloud() created a file for an empty vertex set: " << new_path;
    f.close();
    std::remove(new_path.c_str());
}

TEST(PointCloud, LoadPlyEmptyFormatLine)
{
    std::string path = tempfile("empty_format.ply");
    std::ofstream file(path, std::ios::binary);
    file << "ply\n\n";
    file.close();

    std::vector<cv::Point3f> points, normals, rgb;
    cv::loadPointCloud(path, points, normals, rgb);
    EXPECT_TRUE(points.empty());
    std::remove(path.c_str());
}

TEST(PointCloud, LoadPlyFormatLineNoSeparator)
{
    std::string path = tempfile("no_separator_format.ply");
    std::ofstream file(path, std::ios::binary);
    file << "ply\nformat\r\r\r\r\r\r\r\r\r\r\r\r\n";
    file.close();

    std::vector<cv::Point3f> points, normals, rgb;
    cv::loadPointCloud(path, points, normals, rgb);
    EXPECT_TRUE(points.empty());
    std::remove(path.c_str());
}

TEST(PointCloud, LoadPlyMalformedElementLine)
{
    std::string path = tempfile("malformed_element.ply");
    std::ofstream file(path, std::ios::binary);
    file << "ply\nformat ascii 1.0\nelement\nend_header\n";
    file.close();

    std::vector<cv::Point3f> points, normals, rgb;
    cv::loadPointCloud(path, points, normals, rgb);
    EXPECT_TRUE(points.empty());
    std::remove(path.c_str());
}

TEST(PointCloud, LoadPlyTruncatedBody)
{
    const std::string xyz = "property float x\nproperty float y\nproperty float z\n";
    const std::string face = "property list uchar int vertex_indices\n";
    const std::string vertices = "0 0 0\n1 0 0\n0 1 0\n";
    const std::string ascii = "ply\nformat ascii 1.0\n", binary = "ply\nformat binary_little_endian 1.0\n";

    // the header promises more elements than the file holds
    const std::vector<std::string> contents =
    {
        ascii + "element vertex 4\n" + xyz + "end_header\n" + vertices,
        ascii + "element vertex 3\n" + xyz + "end_header\n0 0 0\n1 0 0\n0 1",
        ascii + "element vertex 9000000000000000000\n" + xyz + "end_header\n" + vertices,
        binary + "element vertex 2\n" + xyz + "end_header\n" + std::string(12, '\0'),
        binary + "element vertex 9000000000000000000\n" + xyz + "end_header\n",
        ascii + "element vertex 3\n" + xyz + "element face 2\n" + face + "end_header\n" + vertices + "3 0 1 2\n",
        ascii + "element vertex 3\n" + xyz + "element face 1\n" + face + "end_header\n" + vertices + "3 0 1",
        ascii + "element vertex 3\n" + xyz + "element face 9000000000000000000\n" + face + "end_header\n" + vertices + "3 0 1 2\n",
    };

    const std::string path = tempfile("truncated_body.ply");
    for (size_t i = 0; i < contents.size(); i++)
    {
        SCOPED_TRACE(i);
        std::ofstream file(path, std::ios::binary);
        file << contents[i];
        file.close();

        std::vector<cv::Point3f> points, meshPoints;
        std::vector<std::vector<int32_t>> indices;
        EXPECT_NO_THROW(cv::loadPointCloud(path, points));
        EXPECT_TRUE(points.empty());
        EXPECT_NO_THROW(cv::loadMesh(path, meshPoints, indices));
        EXPECT_TRUE(meshPoints.empty());
        EXPECT_TRUE(indices.empty());
    }
    std::remove(path.c_str());
}

TEST(PointCloud, LoadPlyCompleteBody)
{
    const std::string header = "ply\nformat ascii 1.0\nelement vertex 3\n"
                               "property float x\nproperty float y\nproperty float z\n";
    const std::string path = tempfile("complete_body.ply");
    std::vector<cv::Point3f> points;
    std::vector<std::vector<int32_t>> indices;

    // the last value may be followed directly by the end of the file
    {
        std::ofstream file(path, std::ios::binary);
        file << header << "element face 1\nproperty list uchar int vertex_indices\nend_header\n"
             << "0 0 0\n1 0 0\n0 1 0\n3 0 1 2";
    }
    cv::loadMesh(path, points, indices);
    EXPECT_EQ(size_t(3), points.size());
    ASSERT_EQ(size_t(1), indices.size());
    EXPECT_EQ((std::vector<int32_t>{0, 1, 2}), indices[0]);

    // faces that declare no properties have nothing to read
    {
        std::ofstream file(path, std::ios::binary);
        file << header << "element face 9000000000000000000\nend_header\n0 0 0\n1 0 0\n0 1 0\n";
    }
    points.clear();
    indices.clear();
    EXPECT_NO_THROW(cv::loadMesh(path, points, indices));
    EXPECT_EQ(size_t(3), points.size());
    EXPECT_TRUE(indices.empty());
    std::remove(path.c_str());
}

TEST(PointCloud, LoadObjFaceExtraSlashFields)
{
    std::string path = tempfile("extra_slash_face.obj");
    std::ofstream file(path, std::ios::binary);
    file << "v 0 0 0\nv 1 0 0\nv 0 1 0\n";
    // a face vertex reference should hold at most v/vt/vn; the extra fields
    // used to run past the 3-element index array on the stack
    file << "f 1/1/1/9/9/9/9/9/9/9/9/9/9/9/9/9/9/9/9/9\n";
    file.close();

    std::vector<cv::Point3f> points, normals, rgb;
    EXPECT_NO_THROW(cv::loadPointCloud(path, points, normals, rgb));
    EXPECT_EQ(points.size(), size_t(3));
    std::remove(path.c_str());
}

TEST(PointCloud, LoadObjRelativeFaceIndices)
{
    // negative OBJ indices count back from the last element of the same kind read so far;
    // v, vt and vn have different counts here, and new elements come between the faces
    const std::string absPath = tempfile("absolute_faces.obj"), relPath = tempfile("relative_faces.obj");
    {
        std::ofstream file(absPath, std::ios::binary);
        file << "v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvn 0 0 1\n"
                "f 1/1/1 2/2/1 3/1/1\n"
                "v 1 1 0\nv 2 1 0\nvt 0 1\nvn 0 0 -1\n"
                "f 3/2/1 4/3/2 5/3/2\n";
    }
    {
        std::ofstream file(relPath, std::ios::binary);
        file << "v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvn 0 0 1\n"
                "f -3/-2/-1 -2/-1/-1 -1/-2/-1\n"
                "v 1 1 0\nv 2 1 0\nvt 0 1\nvn 0 0 -1\n"
                "f -3/-2/-2 -2/-1/-1 -1/-1/-1\n";
    }

    std::vector<cv::Point3f> points, normals, colors, pointsRel, normalsRel, colorsRel;
    std::vector<cv::Point2f> texCoords, texCoordsRel;
    std::vector<std::vector<int32_t>> indices, indicesRel;
    cv::loadMesh(absPath, points, indices, normals, colors, texCoords);
    ASSERT_NO_THROW(cv::loadMesh(relPath, pointsRel, indicesRel, normalsRel, colorsRel, texCoordsRel));
    ASSERT_EQ(size_t(2), indices.size());
    EXPECT_EQ(indices, indicesRel);
    EXPECT_EQ(points, pointsRel);
    EXPECT_EQ(normals, normalsRel);
    EXPECT_EQ(texCoords, texCoordsRel);

    // a texture coordinate index that points before the first one is rejected
    {
        std::ofstream file(relPath, std::ios::binary);
        file << "v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nf 1/-2 2/1 3/1\n";
    }
    indicesRel.clear();
    EXPECT_NO_THROW(cv::loadMesh(relPath, pointsRel, indicesRel, normalsRel, colorsRel, texCoordsRel));
    EXPECT_TRUE(indicesRel.empty());

    std::remove(absPath.c_str());
    std::remove(relPath.c_str());
}

TEST(PointCloud, LoadObjAttributeCountMismatch)
{
    // OBJ keeps "vn" and per-vertex colors independent of "v"
    std::string path = tempfile("attr_mismatch.obj");
    std::ofstream file(path, std::ios::binary);
    file << "v 0 0 0 1 0 0\nv 1 0 0\nv 0 1 0\nv 1 1 0\nvn 0 0 1\n";
    file.close();

    std::vector<cv::Point3f> points, normals, rgb;
    cv::loadPointCloud(path, points, normals, rgb);
    EXPECT_EQ(points.size(), size_t(4));
    EXPECT_EQ(normals.size(), size_t(1));
    EXPECT_EQ(rgb.size(), size_t(1));
    std::remove(path.c_str());
}

TEST(PointCloud, SavePlyAttributeCountMismatch)
{
    // PLY needs one normal and one color per vertex
    std::vector<cv::Point3f> points(4), normals(1), rgb(1), no_normals;
    std::string path = tempfile("attr_mismatch.ply");
    EXPECT_THROW(cv::savePointCloud(path, points, normals), cv::Exception);
    EXPECT_THROW(cv::savePointCloud(path, points, no_normals, rgb), cv::Exception);
    std::remove(path.c_str());
}

}} /* namespace opencv_test */
