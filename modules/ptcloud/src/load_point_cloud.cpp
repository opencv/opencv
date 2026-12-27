// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "precomp.hpp"

#include "io_base.hpp"
#include "io_obj.hpp"
#include "io_ply.hpp"
#include "io_splat.hpp"
#include "utils.hpp"
#include "opencv2/core/utils/filesystem.private.hpp"
#include <opencv2/core/utils/logger.hpp>

#include <memory>

namespace cv {

#if OPENCV_HAVE_FILESYSTEM_SUPPORT

static PointCloudDecoder findDecoder(const String &filename)
{
    auto file_ext = getExtension(filename);
    if (file_ext == "obj" || file_ext == "OBJ")
    {
        return std::unique_ptr<ObjDecoder>(new ObjDecoder());
    }
    if (file_ext == "ply" || file_ext == "PLY")
    {
        return std::unique_ptr<PlyDecoder>(new PlyDecoder());
    }

    return nullptr;
}

static PointCloudEncoder findEncoder(const String &filename)
{
    auto file_ext = getExtension(filename);
    if (file_ext == "obj" || file_ext == "OBJ")
    {
        return std::unique_ptr<ObjEncoder>(new ObjEncoder());
    }
    if (file_ext == "ply" || file_ext == "PLY")
    {
        return std::unique_ptr<PlyEncoder>(new PlyEncoder());
    }

    return nullptr;
}

#endif

void loadPointCloud(const String &filename, OutputArray vertices, OutputArray normals, OutputArray rgb)
{
#if OPENCV_HAVE_FILESYSTEM_SUPPORT
    auto decoder = findDecoder(filename);
    if (!decoder) {
        String file_ext = getExtension(filename);
        CV_LOG_ERROR(NULL, "File extension '" << file_ext << "' is not supported");
        return;
    }

    decoder->setSource(filename);

    std::vector<Point3f> vec_vertices, vec_normals, vec_rgb;

    decoder->readData(vec_vertices, vec_normals, vec_rgb);

    if (!vec_vertices.empty())
        Mat(static_cast<int>(vec_vertices.size()), 1, CV_32FC3, vec_vertices.data()).copyTo(vertices);

    if (!vec_normals.empty() && normals.needed())
        Mat(static_cast<int>(vec_normals.size()), 1, CV_32FC3, vec_normals.data()).copyTo(normals);

    if (!vec_rgb.empty() && rgb.needed())
        Mat(static_cast<int>(vec_rgb.size()), 1, CV_32FC3, vec_rgb.data()).copyTo(rgb);

#else // OPENCV_HAVE_FILESYSTEM_SUPPORT
    CV_UNUSED(filename);
    CV_UNUSED(vertices);
    CV_UNUSED(normals);
    CV_UNUSED(rgb);
    CV_LOG_WARNING(NULL, "File system support is disabled in this OpenCV build!");
#endif
}

void loadGaussianSplats(const String &filename, OutputArray splats,
                        const std::vector<String> &ply_properties)
{
    splats.release();

#if OPENCV_HAVE_FILESYSTEM_SUPPORT
    String file_ext = getExtension(filename);
    Mat decoded;

    if (file_ext == "splat" || file_ext == "SPLAT")
    {
        if (!readSplatFile(filename, decoded))
            return;
    }
    else if (file_ext == "ply" || file_ext == "PLY")
    {
        PlyDecoder decoder;
        decoder.setSource(filename);

        const std::vector<String> names =
            ply_properties.empty() ? getGaussianSplatPlyPropNames() : ply_properties;

        Mat raw;
        if (!decoder.readNamedProperties(names, raw))
        {
            CV_LOG_ERROR(NULL, "'" << filename << "' is not a 3D Gaussian Splatting PLY file");
            return;
        }

        decodeGaussianSplats(raw, decoded);
    }
    else
    {
        CV_LOG_ERROR(NULL, "Gaussian splats can only be loaded from PLY or SPLAT files, got '" << file_ext << "'");
        return;
    }

    splats.move(decoded);

#else // OPENCV_HAVE_FILESYSTEM_SUPPORT
    CV_UNUSED(filename);
    CV_UNUSED(splats);
    CV_UNUSED(ply_properties);
    CV_LOG_WARNING(NULL, "File system support is disabled in this OpenCV build!");
#endif
}

void savePointCloud(const String &filename, InputArray vertices, InputArray normals, InputArray rgb)
{
#if OPENCV_HAVE_FILESYSTEM_SUPPORT
    if (vertices.empty()) {
        CV_LOG_WARNING(NULL, "Have no vertices to save");
        return;
    };

    auto encoder = findEncoder(filename);
    if (!encoder) {
        String file_ext = getExtension(filename);
        CV_LOG_ERROR(NULL, "File extension '" << file_ext << "' is not supported");
        return;
    }

    encoder->setDestination(filename);

    std::vector<Point3f> vec_vertices(vertices.getMat()), vec_normals, vec_rgb;

    if (!normals.empty())
    {
        vec_normals = normals.getMat();
    }

    if (!rgb.empty())
    {
        vec_rgb = rgb.getMat();
    }
    encoder->writeData(vec_vertices, vec_normals, vec_rgb);

#else // OPENCV_HAVE_FILESYSTEM_SUPPORT
    CV_UNUSED(filename);
    CV_UNUSED(vertices);
    CV_UNUSED(normals);
    CV_UNUSED(rgb);
    CV_LOG_WARNING(NULL, "File system support is disabled in this OpenCV build!");
#endif
}

void loadMesh(const String &filename, OutputArray vertices, OutputArrayOfArrays indices,
              OutputArray normals, OutputArray colors, OutputArray texCoords)
{
#if OPENCV_HAVE_FILESYSTEM_SUPPORT
    CV_Assert(vertices.needed());
    CV_Assert(indices.needed());

    PointCloudDecoder decoder = findDecoder(filename);
    String file_ext = getExtension(filename);
    if (!decoder) {
        CV_LOG_ERROR(NULL, "File extension '" << file_ext << "' is not supported");
        return;
    }

    decoder->setSource(filename);

    std::vector<Point3f> vec_vertices, vec_normals, vec_rgb;
    std::vector<std::vector<int32_t>> vec_indices;

    std::vector<Point3f> vec_texCoords;
    int nTexCoords = 0;

    decoder->readData(vec_vertices, vec_normals, vec_rgb, vec_texCoords, nTexCoords, vec_indices, 0);

    if (!vec_vertices.empty())
    {
        Mat(1, static_cast<int>(vec_vertices.size()), CV_32FC3, vec_vertices.data()).copyTo(vertices);
    }

    if (normals.needed() && !vec_normals.empty())
    {
        Mat(1, static_cast<int>(vec_normals.size()), CV_32FC3, vec_normals.data()).copyTo(normals);
    }

    if (colors.needed() && !vec_rgb.empty())
    {
        Mat(1, static_cast<int>(vec_rgb.size()), CV_32FC3, vec_rgb.data()).copyTo(colors);
    }

    if (!vec_indices.empty())
    {
        _InputArray::KindFlag kind = indices.kind();
        int vecsz = (int)vec_indices.size();
        if (kind == _InputArray::KindFlag::STD_VECTOR_VECTOR)
        {
            CV_Assert(indices.depth() == CV_32S);
            std::vector<std::vector<int32_t>>& vec = *(std::vector<std::vector<int32_t>>*)indices.getObj();
            vec.resize(vecsz);
            for (int i = 0; i < vecsz; ++i)
            {
                Mat(1, static_cast<int>(vec_indices[i].size()), CV_32SC1, vec_indices[i].data()).copyTo(vec[i]);
            }
        }
        // std::array<Mat> has fixed size, unsupported
        else if (kind == _InputArray::KindFlag::STD_VECTOR_MAT)
        {
            indices.create(vecsz, 1, CV_32S);
            for (int i = 0; i < vecsz; i++)
            {
                std::vector<int> vi = vec_indices[i];
                indices.create(1, (int)vi.size(), CV_32S, i);
                Mat(vi).copyTo(indices.getMat(i));
            }
        }
        else
        {
            std::vector<Vec3i> vec(vec_indices.size());
            for (int i = 0; i < vecsz; ++i)
            {
                Vec3i tri;
                size_t sz = vec_indices[i].size();
                if (sz != 3)
                {
                    CV_Error(Error::StsBadArg, "Face contains " + std::to_string(sz) + " vertices, can not put it into 3-channel indices array");
                }
                else
                {
                    for (int j = 0; j < 3; j++)
                    {
                        tri[j] = vec_indices[i][j];
                    }
                }
                vec[i] = tri;
            }
            indices.create(1, (int)vec_indices.size(), CV_32SC3);
            Mat(1, static_cast<int>(vec_indices.size()), CV_32SC3, vec.data()).copyTo(indices);
        }
    }

    if (texCoords.needed())
    {
        // a decoder that stops on an error can leave nTexCoords set without any texture coordinates
        if (nTexCoords && !vec_texCoords.empty())
        {
            CV_Assert(!texCoords.fixedType() || (texCoords.type() == CV_MAKE_TYPE(CV_32F, nTexCoords)));

            Mat tex3(vec_texCoords);

            if (nTexCoords == 3)
            {
                tex3.copyTo(texCoords);
            }
            else if (nTexCoords == 2)
            {
                // if texCoords is empty then channels() can be any number
                bool has3ch = texCoords.channels() == 3;
                int ch = has3ch ? 3 : 2;
                std::vector<int> permut = has3ch ? std::vector<int>{ 0, 0, 1, 1, -1, 2 } : std::vector<int>{ 0, 0, 1, 1 };
                texCoords.createSameSize(vec_texCoords, CV_MAKE_TYPE(CV_32F, ch));
                Mat out = texCoords.getMat();
                cv::mixChannels(tex3, out, permut);
            }
        }
        else
        {
            texCoords.clear();
        }
    }

#else // OPENCV_HAVE_FILESYSTEM_SUPPORT
    CV_UNUSED(filename);
    CV_UNUSED(vertices);
    CV_UNUSED(normals);
    CV_UNUSED(colors);
    CV_UNUSED(indices);
    CV_UNUSED(texCoords);
    CV_LOG_WARNING(NULL, "File system support is disabled in this OpenCV build!");
#endif
}

void saveMesh(const String &filename, InputArray vertices, InputArrayOfArrays indices,
              InputArray normals, InputArray colors, InputArray texCoords)
{
#if OPENCV_HAVE_FILESYSTEM_SUPPORT
    if (vertices.empty()) {
        CV_LOG_WARNING(NULL, "Have no vertices to save");
        return;
    }

    auto encoder = findEncoder(filename);
    String file_ext = getExtension(filename);
    if (!encoder) {
        CV_LOG_ERROR(NULL, "File extension '" << file_ext << "' is not supported");
        return;
    }

    encoder->setDestination(filename);

    std::vector<Point3f> vec_vertices(vertices.getMat()), vec_normals, vec_rgb;
    if (!normals.empty())
    {
        vec_normals = normals.getMat();
    }

    if (!colors.empty())
    {
        vec_rgb = colors.getMat();
    }

    std::vector<std::vector<int32_t>> vec_indices;
    if (!indices.empty())
    {
        _InputArray::KindFlag kind = indices.kind();
        if (kind == _InputArray::KindFlag::STD_VECTOR_VECTOR ||
            kind == _InputArray::KindFlag::STD_VECTOR_MAT)
        {
            std::vector<Mat> mat_indices;
            indices.getMatVector(mat_indices);
            vec_indices.resize(mat_indices.size());
            for (size_t i = 0; i < mat_indices.size(); ++i)
            {
                if (mat_indices[i].empty())
                    continue;
                CV_Assert(mat_indices[i].depth() == CV_32S);
                Mat mi = mat_indices[i].isContinuous() ? mat_indices[i] : mat_indices[i].clone();
                const int* ptr = mi.ptr<int>();
                vec_indices[i].assign(ptr, ptr + mi.total() * mi.channels());
            }
        }
        else
        {
            Mat mat_indices = indices.getMat();
            CV_Assert(mat_indices.depth() == CV_32S);
            if (mat_indices.channels() == 3)
            {
                if (!mat_indices.isContinuous())
                    mat_indices = mat_indices.clone();
                Mat flat = mat_indices.reshape(3, 1);
                const int nfaces = flat.cols;
                vec_indices.resize(nfaces);
                const Vec3i* ptr = flat.ptr<Vec3i>();
                for (int i = 0; i < nfaces; ++i)
                {
                    vec_indices[i] = { ptr[i][0], ptr[i][1], ptr[i][2] };
                }
            }
            else if (mat_indices.channels() == 1 && mat_indices.dims == 2 && mat_indices.cols >= 3)
            {
                vec_indices.resize(mat_indices.rows);
                for (int i = 0; i < mat_indices.rows; ++i)
                {
                    const int* row = mat_indices.ptr<int>(i);
                    vec_indices[i].assign(row, row + mat_indices.cols);
                }
            }
            else
            {
                CV_Error(Error::StsBadArg, "Unsupported indices format: expected CV_32SC3, 2D MxK CV_32SC1 (K >= 3), or vector of index arrays");
            }
        }
    }

    std::vector<Point3f> vec_texCoords;
    int nTexCoords = 0;
    if (!texCoords.empty())
    {
        nTexCoords = texCoords.channels();
        CV_Assert(texCoords.depth() == CV_32F && (nTexCoords == 2 || nTexCoords == 3));
        Mat tc = texCoords.getMat();
        if (!tc.isContinuous())
            tc = tc.clone();
        const int ntc = static_cast<int>(tc.total());
        if (nTexCoords == 2)
        {
            // extend by 3rd zero channel
            const Point2f* src = tc.ptr<Point2f>();
            vec_texCoords.resize(ntc);
            for (int i = 0; i < ntc; ++i)
            {
                vec_texCoords[i] = Point3f(src[i].x, src[i].y, 0.f);
            }
        }
        else if (nTexCoords == 3)
        {
            const Point3f* src = tc.ptr<Point3f>();
            vec_texCoords.assign(src, src + ntc);
        }
    }

    encoder->writeData(vec_vertices, vec_normals, vec_rgb, vec_texCoords, nTexCoords, vec_indices);

#else // OPENCV_HAVE_FILESYSTEM_SUPPORT
    CV_UNUSED(filename);
    CV_UNUSED(vertices);
    CV_UNUSED(colors);
    CV_UNUSED(normals);
    CV_UNUSED(indices);
    CV_UNUSED(texCoords);
    CV_LOG_WARNING(NULL, "File system support is disabled in this OpenCV build!");
#endif

}

}/* namespace cv */
