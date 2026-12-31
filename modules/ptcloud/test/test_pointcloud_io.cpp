// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include <opencv2/core.hpp>
#include <vector>
#include <cstdio>
#include <fstream>
#include <thread>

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

TEST(PointCloud, LoadObjInParallel)
{
    // every OBJ file with a material uses keys the reader does not support,
    // so this used to change the same container from several threads
    const int nFiles = 8, nKeys = 200;
    std::vector<std::string> paths(nFiles);
    for (int i = 0; i < nFiles; i++)
    {
        paths[i] = tempfile("parallel.obj");
        std::ofstream file(paths[i], std::ios::binary);
        file << "mtllib a.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nusemtl m\nf 1 2 3\n";
        for (int k = 0; k < nKeys; k++)
            file << "key_" << i << "_" << k << " 0\n";
    }

    std::vector<std::vector<cv::Point3f>> points(nFiles);
    std::vector<std::thread> threads;
    for (int i = 0; i < nFiles; i++)
        threads.emplace_back([&, i]() { cv::loadPointCloud(paths[i], points[i]); });
    for (auto& t : threads)
        t.join();

    for (int i = 0; i < nFiles; i++)
    {
        EXPECT_EQ(size_t(3), points[i].size());
        std::remove(paths[i].c_str());
    }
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

static std::string writeTempObj(const char* name, const char* content)
{
    std::string path = tempfile(name);
    std::ofstream file(path, std::ios::binary);
    file << content;
    return path;
}

struct ObjMeshOutputs
{
    std::vector<cv::Point3f> v, n, c;
    std::vector<cv::Point2f> t;
    std::vector<std::vector<int32_t>> i;
};

static void loadTempMesh(const char* name, const char* content, ObjMeshOutputs& out)
{
    std::string path = writeTempObj(name, content);
    EXPECT_NO_THROW(cv::loadMesh(path, out.v, out.i, out.n, out.c, out.t));
    std::remove(path.c_str());
}

TEST(PointCloud, LoadObjMeshOptionalAndMixedAttributes)
{
    // Missing vt (f v//vn)
    {
        std::string path = writeTempObj("mesh_missing_vt.obj",
            "v 0 0 0\nv 1 0 0\nv 0 1 0\n"
            "vn 0 0 1\nvn 0 1 0\nvn 1 0 0\n"
            "f 1//2 2//1 3//3\n");
        std::vector<cv::Point3f> v, n, c;
        cv::Mat tc;
        std::vector<std::vector<int32_t>> idx;
        EXPECT_NO_THROW(cv::loadMesh(path, v, idx, n, c, tc));
        EXPECT_EQ(v, (std::vector<cv::Point3f>{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}));
        EXPECT_EQ(idx, (std::vector<std::vector<int32_t>>{{0, 1, 2}}));
        EXPECT_EQ(n, (std::vector<cv::Point3f>{{0, 1, 0}, {0, 0, 1}, {1, 0, 0}}));
        EXPECT_TRUE(tc.empty());
        EXPECT_TRUE(c.empty());
        std::remove(path.c_str());
    }

    // Missing vn (f v/vt)
    {
        ObjMeshOutputs out;
        loadTempMesh("mesh_missing_vn.obj",
            "v 0 0 0\nv 1 0 0\nv 0 1 0\n"
            "vt 0 0\nvt 1 0\nvt 0 1\n"
            "f 1/2 2/1 3/3\n", out);
        EXPECT_EQ(out.v, (std::vector<cv::Point3f>{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}));
        EXPECT_EQ(out.i, (std::vector<std::vector<int32_t>>{{0, 1, 2}}));
        EXPECT_EQ(out.t, (std::vector<cv::Point2f>{{1, 0}, {0, 0}, {0, 1}}));
        EXPECT_TRUE(out.n.empty());
    }

    // Mixed faces omitting vt on some corners (with pre-populated texCoords): normals load, texCoords cleared
    {
        ObjMeshOutputs out;
        out.t.assign(4, cv::Point2f(9.f, 9.f));
        loadTempMesh("mesh_mixed_vt.obj",
            "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 1 1 0\n"
            "vt 0.1 0.2\nvt 0.3 0.4\nvt 0.5 0.6\n"
            "vn 0 0 1\nvn 0 1 0\nvn 1 0 0\n"
            "f 2//1 4//2 3//3\n"
            "f 1/2/1 2/1/2 3/3/3\n", out);
        EXPECT_EQ(out.v, (std::vector<cv::Point3f>{
            {1, 0, 0}, {1, 1, 0}, {0, 1, 0},
            {0, 0, 0}, {1, 0, 0}, {0, 1, 0}
        }));
        EXPECT_EQ(out.i, (std::vector<std::vector<int32_t>>{{0, 1, 2}, {3, 4, 5}}));
        EXPECT_EQ(out.n, (std::vector<cv::Point3f>{
            {0, 0, 1}, {0, 1, 0}, {1, 0, 0},
            {0, 0, 1}, {0, 1, 0}, {1, 0, 0}
        }));
        EXPECT_TRUE(out.t.empty());
    }

    // Mixed faces omitting vn on some corners (with pre-populated normals): texCoords load, normals cleared; loadPointCloud preserved
    {
        std::string path = writeTempObj("mesh_mixed_vn.obj",
            "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 1 1 0\n"
            "vt 0.1 0.2\nvt 0.3 0.4\nvt 0.5 0.6\n"
            "vn 0 0 1\nvn 0 1 0\nvn 1 0 0\n"
            "f 1/2/1 2/1 3/3/3\n"
            "f 2/1/2 4/2/3 3/3/1\n");
        ObjMeshOutputs out;
        out.n.assign(5, cv::Point3f(1.f, 2.f, 3.f));
        EXPECT_NO_THROW(cv::loadMesh(path, out.v, out.i, out.n, out.c, out.t));
        EXPECT_EQ(out.v, (std::vector<cv::Point3f>{
            {0, 0, 0}, {1, 0, 0}, {0, 1, 0},
            {1, 0, 0}, {1, 1, 0}, {0, 1, 0}
        }));
        EXPECT_EQ(out.i, (std::vector<std::vector<int32_t>>{{0, 1, 2}, {3, 4, 5}}));
        EXPECT_EQ(out.t, (std::vector<cv::Point2f>{
            {0.3f, 0.4f}, {0.1f, 0.2f}, {0.5f, 0.6f},
            {0.1f, 0.2f}, {0.3f, 0.4f}, {0.5f, 0.6f}
        }));
        EXPECT_TRUE(out.n.empty());

        std::vector<cv::Point3f> pcPoints, pcNormals, pcRgb;
        EXPECT_NO_THROW(cv::loadPointCloud(path, pcPoints, pcNormals, pcRgb));
        EXPECT_EQ(pcPoints.size(), size_t(4));
        EXPECT_EQ(pcNormals, (std::vector<cv::Point3f>{{0, 0, 1}, {0, 1, 0}, {1, 0, 0}}));
        std::remove(path.c_str());
    }

    // Full attributes with distinct indices (regression guard)
    {
        ObjMeshOutputs out;
        loadTempMesh("mesh_full_attrs.obj",
            "v 0 0 0\nv 1 0 0\nv 0 1 0\n"
            "vt 0 0\nvt 1 0\nvt 0 1\n"
            "vn 0 0 1\nvn 0 1 0\nvn 1 0 0\n"
            "f 1/2/3 2/3/1 3/1/2\n", out);
        EXPECT_EQ(out.v, (std::vector<cv::Point3f>{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}));
        EXPECT_EQ(out.i, (std::vector<std::vector<int32_t>>{{0, 1, 2}}));
        EXPECT_EQ(out.n, (std::vector<cv::Point3f>{{1, 0, 0}, {0, 0, 1}, {0, 1, 0}}));
        EXPECT_EQ(out.t, (std::vector<cv::Point2f>{{1, 0}, {0, 1}, {0, 0}}));
    }

    // Unused vt definitions when all faces omit vt: valid geometry/normals, empty texCoords
    {
        ObjMeshOutputs out;
        loadTempMesh("mesh_unused_vt.obj",
            "v 0 0 0\nv 1 0 0\nv 0 1 0\n"
            "vt 0.25 0.75\n"
            "vn 0 0 1\nvn 0 1 0\nvn 1 0 0\n"
            "f 1//2 2//1 3//3\n", out);
        EXPECT_EQ(out.v, (std::vector<cv::Point3f>{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}));
        EXPECT_EQ(out.i, (std::vector<std::vector<int32_t>>{{0, 1, 2}}));
        EXPECT_EQ(out.n, (std::vector<cv::Point3f>{{0, 1, 0}, {0, 0, 1}, {1, 0, 0}}));
        EXPECT_TRUE(out.t.empty());
    }

    // Discarding incomplete texture coordinates should preserve shared vertices even when
    // the texture indices on the first face differ from the vertex indices.
    {
        ObjMeshOutputs out;
        loadTempMesh("mesh_mixed_no_dup.obj",
            "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 1 1 0\n"
            "vt 0 0\nvt 1 0\nvt 0 1\n"
            "vn 0 0 1\nvn 0 1 0\nvn 1 0 0\nvn 0 0 -1\n"
            "f 1/2/1 2/1/2 3/3/3\n"
            "f 2//2 4//4 3//3\n", out);
        EXPECT_EQ(out.v, (std::vector<cv::Point3f>{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0}}));
        EXPECT_EQ(out.i, (std::vector<std::vector<int32_t>>{{0, 1, 2}, {1, 3, 2}}));
        EXPECT_EQ(out.n, (std::vector<cv::Point3f>{{0, 0, 1}, {0, 1, 0}, {1, 0, 0}, {0, 0, -1}}));
        EXPECT_TRUE(out.t.empty());
    }

    // Aligned face indices with extra unused vn entry still produce vertex-sized normals
    {
        ObjMeshOutputs out;
        loadTempMesh("mesh_aligned_extra_vn.obj",
            "v 0 0 0\nv 1 0 0\nv 0 1 0\n"
            "vn 0 0 1\nvn 0 1 0\nvn 1 0 0\nvn 0 0 -1\n"
            "f 1//1 2//2 3//3\n", out);
        EXPECT_EQ(out.v, (std::vector<cv::Point3f>{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}));
        EXPECT_EQ(out.n, (std::vector<cv::Point3f>{{0, 0, 1}, {0, 1, 0}, {1, 0, 0}}));
        EXPECT_EQ(out.i, (std::vector<std::vector<int32_t>>{{0, 1, 2}}));
    }
}

struct MalformedObjCase
{
    const char* name;
    const char* content;
};

static std::ostream& operator<<(std::ostream& os, const MalformedObjCase& c)
{
    return os << c.name;
}

typedef testing::TestWithParam<MalformedObjCase> LoadObjMeshMalformed;

TEST_P(LoadObjMeshMalformed, RejectsInvalidIndices)
{
    const MalformedObjCase& tcCase = GetParam();
    ObjMeshOutputs out;
    loadTempMesh((std::string("mesh_invalid_") + tcCase.name + ".obj").c_str(), tcCase.content, out);
    EXPECT_TRUE(out.v.empty());
    EXPECT_TRUE(out.i.empty());
    EXPECT_TRUE(out.n.empty());
    EXPECT_TRUE(out.c.empty());
    EXPECT_TRUE(out.t.empty());
}

INSTANTIATE_TEST_CASE_P(PointCloud, LoadObjMeshMalformed,
    ::testing::Values(
        MalformedObjCase{"ZeroTexCoordIndex",
            "v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvn 0 0 1\nf 1/0/1 2/1/1 3/1/1\n"},
        MalformedObjCase{"ZeroNormalIndex",
            "v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvn 0 0 1\nf 1/1/0 2/1/1 3/1/1\n"},
        MalformedObjCase{"MissingTexCoordTable",
            "v 0 0 0\nv 1 0 0\nv 0 1 0\nvn 0 0 1\nf 1/2/1 2/1/1 3/1/1\n"},
        MalformedObjCase{"OutOfRangeVertexIndex",
            "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 99 1 2\n"},
        MalformedObjCase{"OutOfRangeTexCoordIndex",
            "v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvn 0 0 1\nf 1/99/1 2/1/1 3/1/1\n"},
        MalformedObjCase{"OutOfRangeNormalIndex",
            "v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvn 0 0 1\nf 1/1/99 2/1/1 3/1/1\n"}
    ),
    [](const testing::TestParamInfo<MalformedObjCase>& info) { return info.param.name; });

TEST(PointCloud, LoadObjMeshVertexColors)
{
    const char* colorFaceVariants[] = {
        "f 1 2 3\n",
        "f 1/1/1 2/2/2 3/3/3\n",
        "f 2/3/1 3/1/2 1/2/3\n"
    };
    const std::vector<cv::Point3f> expectedPts[] = {
        {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}},
        {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}},
        {{1, 0, 0}, {0, 1, 0}, {0, 0, 0}}
    };
    const std::vector<cv::Point3f> expectedColors[] = {
        {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}},
        {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}},
        {{0, 1, 0}, {0, 0, 1}, {1, 0, 0}}
    };

    // Complete per-vertex colors load consistently across bare, aligned, and duplicated faces
    for (size_t k = 0; k < sizeof(colorFaceVariants) / sizeof(colorFaceVariants[0]); k++)
    {
        std::string obj =
            "v 0 0 0 1 0 0\nv 1 0 0 0 1 0\nv 0 1 0 0 0 1\n"
            "vt 0 0\nvt 1 0\nvt 0 1\n"
            "vn 0 0 1\nvn 0 1 0\nvn 1 0 0\n";
        obj += colorFaceVariants[k];
        ObjMeshOutputs out;
        loadTempMesh(("mesh_complete_rgb_" + std::to_string(k) + ".obj").c_str(), obj.c_str(), out);
        EXPECT_EQ(out.v, expectedPts[k]);
        EXPECT_EQ(out.c, expectedColors[k]);
    }

    // Missing and incomplete per-vertex colors clear pre-populated colors in both non-duplicate and duplicate paths
    const char* incompleteVertexBlocks[] = {
        "v 0 0 0\nv 1 0 0\nv 0 1 0\n",
        "v 0 0 0 1 0 0\nv 1 0 0\nv 0 1 0\n",
        "v 0 0 0\nv 1 0 0 0 1 0\nv 0 1 0 0 0 1\n"
    };
    for (size_t b = 0; b < sizeof(incompleteVertexBlocks) / sizeof(incompleteVertexBlocks[0]); b++)
    {
        for (size_t k = 0; k < sizeof(colorFaceVariants) / sizeof(colorFaceVariants[0]); k++)
        {
            std::string obj = incompleteVertexBlocks[b];
            obj += "vt 0 0\nvt 1 0\nvt 0 1\n"
                   "vn 0 0 1\nvn 0 1 0\nvn 1 0 0\n";
            obj += colorFaceVariants[k];
            ObjMeshOutputs out;
            out.c.assign(4, cv::Point3f(1.f, 0.f, 0.f));
            std::string fname = "mesh_missing_or_partial_rgb_" + std::to_string(b) + "_" + std::to_string(k) + ".obj";
            loadTempMesh(fname.c_str(), obj.c_str(), out);
            EXPECT_EQ(out.v, expectedPts[k]);
            EXPECT_TRUE(out.c.empty());
        }
    }
}

TEST(PointCloud, SaveLoadMeshObjRoundTrip)
{
    const std::vector<cv::Point3f> vertices = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}};
    const std::vector<std::vector<int32_t>> indices = {{0, 1, 2}};
    const std::vector<cv::Point3f> normals = {{0, 0, 1}, {0, 1, 0}, {1, 0, 0}};
    const std::vector<cv::Point3f> colors = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    const std::vector<cv::Point2f> texCoords = {{0.1f, 0.2f}, {0.3f, 0.4f}, {0.5f, 0.6f}};

    auto checkFileContains = [](const std::string& path, const std::string& needle)
    {
        std::ifstream f(path, std::ios::binary);
        std::string content((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        EXPECT_NE(content.find(needle), std::string::npos) << "Missing '" << needle << "' in:\n" << content;
    };

    // Full attributes: v + rgb, vn, vt, f k/k/k
    {
        std::string path = tempfile("roundtrip_full.obj");
        cv::saveMesh(path, vertices, indices, normals, colors, texCoords);
        checkFileContains(path, "f 1/1/1 2/2/2 3/3/3");

        ObjMeshOutputs out;
        EXPECT_NO_THROW(cv::loadMesh(path, out.v, out.i, out.n, out.c, out.t));
        EXPECT_EQ(out.v, vertices);
        EXPECT_EQ(out.i, indices);
        EXPECT_EQ(out.n, normals);
        EXPECT_EQ(out.c, colors);
        EXPECT_EQ(out.t, texCoords);
        std::remove(path.c_str());
    }

    // Normals only: f k//k
    {
        std::string path = tempfile("roundtrip_normals.obj");
        cv::saveMesh(path, vertices, indices, normals);
        checkFileContains(path, "f 1//1 2//2 3//3");

        ObjMeshOutputs out;
        EXPECT_NO_THROW(cv::loadMesh(path, out.v, out.i, out.n, out.c, out.t));
        EXPECT_EQ(out.v, vertices);
        EXPECT_EQ(out.i, indices);
        EXPECT_EQ(out.n, normals);
        EXPECT_TRUE(out.c.empty());
        EXPECT_TRUE(out.t.empty());
        std::remove(path.c_str());
    }

    // 2D texture coordinates only: f k/k
    {
        std::string path = tempfile("roundtrip_texcoords.obj");
        cv::saveMesh(path, vertices, indices, noArray(), noArray(), texCoords);
        checkFileContains(path, "f 1/1 2/2 3/3");

        ObjMeshOutputs out;
        EXPECT_NO_THROW(cv::loadMesh(path, out.v, out.i, out.n, out.c, out.t));
        EXPECT_EQ(out.v, vertices);
        EXPECT_EQ(out.i, indices);
        EXPECT_TRUE(out.n.empty());
        EXPECT_TRUE(out.c.empty());
        EXPECT_EQ(out.t, texCoords);
        std::remove(path.c_str());
    }
}

TEST(PointCloud, LoadObjHeaderlessAndBareFaceAttributes)
{
    // Headerless OBJ with complete explicit per-vertex attributes loads all arrays identically
    {
        ObjMeshOutputs out;
        loadTempMesh("headerless_explicit_attrs.obj",
            "v 0 0 0 1 0 0\n"
            "v 1 0 0 0 1 0\n"
            "v 0 1 0 0 0 1\n"
            "vn 0 0 1\nvn 0 1 0\nvn 1 0 0\n"
            "vt 0.1 0.2\nvt 0.3 0.4\nvt 0.5 0.6\n"
            "f 1/1/1 2/2/2 3/3/3\n", out);
        EXPECT_EQ(out.v, (std::vector<cv::Point3f>{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}));
        EXPECT_EQ(out.i, (std::vector<std::vector<int32_t>>{{0, 1, 2}}));
        EXPECT_EQ(out.n, (std::vector<cv::Point3f>{{0, 0, 1}, {0, 1, 0}, {1, 0, 0}}));
        EXPECT_EQ(out.c, (std::vector<cv::Point3f>{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}));
        EXPECT_EQ(out.t, (std::vector<cv::Point2f>{{0.1f, 0.2f}, {0.3f, 0.4f}, {0.5f, 0.6f}}));
    }

    // Bare-face OBJ (with or without OpenCV header) does not guess vn/vt alignment from matching counts
    // or header comments in loadMesh, while loadPointCloud (READ_AS_IS_FLAG) preserves raw arrays
    const char* bareFaceVariants[] = {
        "# OBJ file writer\n"
        "o Point_Cloud\n"
        "v 0 0 0 1 0 0\n"
        "v 1 0 0 0 1 0\n"
        "v 0 1 0 0 0 1\n"
        "vn 0 0 1\nvn 0 1 0\nvn 1 0 0\n"
        "vt 0.1 0.2\nvt 0.3 0.4\nvt 0.5 0.6\n"
        "f 1 2 3 \n",
        "v 0 0 0 1 0 0\n"
        "v 1 0 0 0 1 0\n"
        "v 0 1 0 0 0 1\n"
        "vt 0.1 0.2\nvt 0.3 0.4\nvt 0.5 0.6\n"
        "vn 0 0 1\nvn 0 1 0\nvn 1 0 0\n"
        "f 1 2 3\n"
    };
    for (size_t k = 0; k < sizeof(bareFaceVariants) / sizeof(bareFaceVariants[0]); k++)
    {
        std::string path = writeTempObj(("bare_face_variant_" + std::to_string(k) + ".obj").c_str(), bareFaceVariants[k]);
        ObjMeshOutputs out;
        EXPECT_NO_THROW(cv::loadMesh(path, out.v, out.i, out.n, out.c, out.t));
        EXPECT_EQ(out.v, (std::vector<cv::Point3f>{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}));
        EXPECT_EQ(out.i, (std::vector<std::vector<int32_t>>{{0, 1, 2}}));
        EXPECT_EQ(out.c, (std::vector<cv::Point3f>{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}));
        EXPECT_TRUE(out.n.empty());
        EXPECT_TRUE(out.t.empty());

        std::vector<cv::Point3f> pcPoints, pcNormals, pcRgb;
        EXPECT_NO_THROW(cv::loadPointCloud(path, pcPoints, pcNormals, pcRgb));
        EXPECT_EQ(pcPoints, (std::vector<cv::Point3f>{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}));
        EXPECT_EQ(pcNormals, (std::vector<cv::Point3f>{{0, 0, 1}, {0, 1, 0}, {1, 0, 0}}));
        EXPECT_EQ(pcRgb, (std::vector<cv::Point3f>{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}));
        std::remove(path.c_str());
    }

    // Explicit v//vn does not emit unused matching-count vt
    {
        ObjMeshOutputs out;
        loadTempMesh("unused_vt_matching_count.obj",
            "v 0 0 0\nv 1 0 0\nv 0 1 0\n"
            "vt 0.1 0.2\nvt 0.3 0.4\nvt 0.5 0.6\n"
            "vn 0 0 1\nvn 0 1 0\nvn 1 0 0\n"
            "f 1//2 2//1 3//3\n", out);
        EXPECT_EQ(out.n, (std::vector<cv::Point3f>{{0, 1, 0}, {0, 0, 1}, {1, 0, 0}}));
        EXPECT_TRUE(out.t.empty());
    }
}

}} /* namespace opencv_test */
