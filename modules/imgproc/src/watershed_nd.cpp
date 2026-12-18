// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "precomp.hpp"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>

namespace cv
{
namespace
{

const int WS_BLOCKED = -1;  // outside the mask or in the padding frame

// Everything below works on arrays padded by `pad` voxels on every side, `pad` being the largest
// neighbour offset along any axis. The padding carries
// WS_BLOCKED, so a neighbour test is one load of the label and needs no bounds check.
struct PaddedGeometry
{
    int dims;
    std::vector<int> size;
    std::vector<int> pstep;  // strides of the padded array, in elements
    int pad;
    int total;               // padded element count

    PaddedGeometry(const Mat& m, int pad_) : dims(m.dims), size(m.size.p, m.size.p + m.dims), pstep(m.dims), pad(pad_)
    {
        int64 stride = 1;
        for (int d = dims - 1; d >= 0; d--)
        {
            pstep[d] = (int)stride;
            stride *= size[d] + 2 * (int64)pad;
            if (stride > INT_MAX)
                CV_Error(Error::StsOutOfRange, "watershedND: the volume, padded by the largest connectivity offset on every side, must have at most INT_MAX elements");
        }
        total = (int)stride;
    }

    int baseOffset() const
    {
        int ofs = 0;
        for (int d = 0; d < dims; d++)
            ofs += pad * pstep[d];
        return ofs;
    }

    // Calls f(unpaddedRowStart, paddedRowStart) for every run along the last axis.
    template<typename F> void forEachRow(F f) const
    {
        const int rowLen = size[dims - 1];
        int64 rows = 1;
        for (int d = 0; d < dims - 1; d++)
            rows *= size[d];
        std::vector<int> idx(dims - 1, 0);
        int64 src = 0;
        int dst = baseOffset();
        for (int64 r = 0; r < rows; r++, src += rowLen)
        {
            f(src, dst);
            for (int d = dims - 2; d >= 0; d--)
            {
                dst += pstep[d];
                if (++idx[d] < size[d])
                    break;
                dst -= size[d] * pstep[d];
                idx[d] = 0;
            }
        }
    }
};

// A neighbour is a vector of per-axis steps. The `connectivity` form is every neighbour of the
// unit cube that differs from the centre along at most `connectivity` axes.
typedef std::vector<std::vector<int> > Steps;

// Appends, in lexicographic order of the step vectors (axis 0 first, -1 before 0 before +1), the steps
// that differ from the centre along at least one and at most `connectivity` axes. Prefixes that already
// use up the budget are only continued with zeros, so nothing outside the requested set is visited.
static void cubeStepsFrom(int axis, int used, int connectivity, std::vector<int>& step, Steps& result)
{
    if (axis == (int)step.size())
    {
        if (used > 0)
            result.push_back(step);
        return;
    }
    for (int v = -1; v <= 1; v++)
    {
        const int nowUsed = used + (v != 0);
        if (nowUsed > connectivity)
            continue;
        step[axis] = v;
        cubeStepsFrom(axis + 1, nowUsed, connectivity, step, result);
    }
    step[axis] = 0;
}

static Steps cubeSteps(int dims, int connectivity)
{
    Steps result;
    std::vector<int> step(dims, 0);
    cubeStepsFrom(0, 0, connectivity, step, result);
    return result;
}

static Steps matrixSteps(const Mat& offsets, int dims)
{
    CV_Check(offsets.type(), offsets.type() == CV_32SC1 && offsets.dims == 2,
             "watershedND: connectivity offsets must be a 2D CV_32SC1 matrix, one row per neighbour");
    CV_CheckEQ(offsets.cols, dims, "watershedND: connectivity offsets need one column per dimension of topography");
    CV_CheckGT(offsets.rows, 0, "watershedND: connectivity offsets must contain at least one neighbour");
    Steps result;
    for (int r = 0; r < offsets.rows; r++)
    {
        const int* row = offsets.ptr<int>(r);
        std::vector<int> step(row, row + dims);
        CV_Check(r, std::any_of(step.begin(), step.end(), [](int v) { return v != 0; }),
                 "watershedND: a connectivity offset must not be all zeros");
        for (int v : step)
            CV_Check(v, v >= -1024 && v <= 1024, "watershedND: connectivity offsets must be within [-1024, 1024]");
        if (std::find(result.begin(), result.end(), step) == result.end())  // keep the first of duplicates
            result.push_back(step);
    }
    return result;
}

static int maxOffset(const Steps& steps)
{
    int pad = 0;
    for (const std::vector<int>& step : steps)
        for (int v : step)
            pad = std::max(pad, std::abs(v));
    return pad;
}

static std::vector<int> flatOffsets(const PaddedGeometry& g, const Steps& steps)
{
    std::vector<int> result;
    for (const std::vector<int>& step : steps)
    {
        int ofs = 0;
        for (int d = 0; d < g.dims; d++)
            ofs += step[d] * g.pstep[d];
        result.push_back(ofs);
    }
    return result;
}

// Flood over dense integer levels, lowest first. A voxel is queued at its own level, or at the level
// being flooded when it is lower, so the level only ever increases and one sweep over the levels
// serves every voxel. Each level owns a first-in first-out list threaded through `next`; every voxel
// is queued at most once, so nothing is allocated per voxel.
template<typename Level> static void floodLevels(const Level* level, int nLevels, int* lab,
                                                 const PaddedGeometry& g, const std::vector<int>& nb)
{
    std::vector<int> next(g.total), head(nLevels, -1), tail(nLevels, -1);
    int cur = 0;

    auto push = [&](int p)
    {
        const int lv = std::max((int)level[p], cur);
        next[p] = -1;
        if (head[lv] < 0)
            head[lv] = p;
        else
            next[tail[lv]] = p;
        tail[lv] = p;
    };

    const int width = g.size[g.dims - 1];
    g.forEachRow([&](int64, int row)
    {
        for (int x = 0; x < width; x++)
            if (lab[row + x] > 0)
                push(row + x);
    });

    const int* ofs = nb.data();
    const int nnb = (int)nb.size();
    for (; cur < nLevels; cur++)
    {
        while (head[cur] >= 0)
        {
            const int p0 = head[cur];
            head[cur] = next[p0];
            const int label = lab[p0];
            for (int k = 0; k < nnb; k++)
            {
                const int p = p0 + ofs[k];
                if (lab[p] == 0)
                {
                    lab[p] = label;
                    push(p);
                }
            }
        }
    }
}

// Maps an element to an unsigned key that orders like the element and gives equal values equal keys.
static inline uint32_t sortKey(int v) { return (uint32_t)v ^ 0x80000000u; }
static inline uint32_t sortKey(float v)
{
    if (v == 0.f)
        return 0x80000000u;  // -0 and +0 are one level
    uint32_t u;
    std::memcpy(&u, &v, 4);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
static inline uint64_t sortKey(double v)
{
    if (v == 0.)
        return uint64_t(1) << 63;
    uint64_t u;
    std::memcpy(&u, &v, 8);
    return (u >> 63) ? ~u : (u | (uint64_t(1) << 63));
}

// Replaces the values of the voxels inside the mask by their dense rank (equal values share a rank)
// with a stable LSD radix sort; returns the number of distinct values.
template<typename T, typename Key> static int rankLevels(const Mat& topography, const int* lab,
                                                         const PaddedGeometry& g, uint32_t* level)
{
    const T* src = topography.ptr<T>();
    const int width = g.size[g.dims - 1];
    std::vector<Key> keys;
    std::vector<int> idx;
    g.forEachRow([&](int64 srcOfs, int row)
    {
        for (int x = 0; x < width; x++)
            if (lab[row + x] != WS_BLOCKED)
            {
                keys.push_back(sortKey(src[srcOfs + x]));
                idx.push_back(row + x);
            }
    });
    const size_t n = keys.size();
    std::vector<Key> keys2(n);
    std::vector<int> idx2(n);
    const int bits = 11, buckets = 1 << bits;
    std::vector<size_t> count(buckets);
    for (int shift = 0; shift < (int)(8 * sizeof(Key)); shift += bits)
    {
        std::fill(count.begin(), count.end(), 0);
        for (size_t i = 0; i < n; i++)
            count[(keys[i] >> shift) & (buckets - 1)]++;
        if (n && count[(keys[0] >> shift) & (buckets - 1)] == n)
            continue;  // every key has the same digit
        size_t sum = 0;
        for (int b = 0; b < buckets; b++)
        {
            const size_t c = count[b];
            count[b] = sum;
            sum += c;
        }
        for (size_t i = 0; i < n; i++)
        {
            const size_t d = count[(keys[i] >> shift) & (buckets - 1)]++;
            keys2[d] = keys[i];
            idx2[d] = idx[i];
        }
        keys.swap(keys2);
        idx.swap(idx2);
    }
    int rank = -1;
    for (size_t i = 0; i < n; i++)
    {
        if (i == 0 || keys[i] != keys[i - 1])
            rank++;
        level[idx[i]] = (uint32_t)rank;
    }
    return rank + 1;
}

// Flood with one first-in first-out queue per level for 8-bit input.
template<typename T> static void floodBytes(const Mat& topography, int* lab, const PaddedGeometry& g,
                                            const std::vector<int>& nb)
{
    const int levels = 256;
    const int bias = std::numeric_limits<T>::min() < 0 ? 128 : 0;
    std::vector<int> queue[levels];
    const T* src = topography.ptr<T>();
    const int width = g.size[g.dims - 1];

    std::vector<uchar> level(g.total);
    g.forEachRow([&](int64 srcOfs, int row)
    {
        for (int x = 0; x < width; x++)
            level[row + x] = (uchar)((int)src[srcOfs + x] + bias);
    });

    int cur = 0;
    auto push = [&](int p)
    {
        queue[std::max((int)level[p], cur)].push_back(p);
    };
    g.forEachRow([&](int64, int row)
    {
        for (int x = 0; x < width; x++)
            if (lab[row + x] > 0)
                push(row + x);
    });

    const int* ofs = nb.data();
    const int nnb = (int)nb.size();
    for (; cur < levels; cur++)
    {
        std::vector<int>& q = queue[cur];
        for (size_t i = 0; i < q.size(); i++)  // q grows while it is served
        {
            const int p0 = q[i];
            const int label = lab[p0];
            for (int k = 0; k < nnb; k++)
            {
                const int p = p0 + ofs[k];
                if (lab[p] == 0)
                {
                    lab[p] = label;
                    push(p);
                }
            }
        }
        std::vector<int>().swap(q);
    }
}

// 16-bit input: the 65536 values are the levels, no sorting needed.
template<typename T> static void flood16(const Mat& topography, int* lab, const PaddedGeometry& g,
                                         const std::vector<int>& nb)
{
    const int bias = std::numeric_limits<T>::min() < 0 ? 32768 : 0;
    const T* src = topography.ptr<T>();
    const int width = g.size[g.dims - 1];
    std::vector<ushort> level(g.total);
    g.forEachRow([&](int64 srcOfs, int row)
    {
        for (int x = 0; x < width; x++)
            level[row + x] = (ushort)((int)src[srcOfs + x] + bias);
    });
    floodLevels<ushort>(level.data(), 65536, lab, g, nb);
}

template<typename T, typename Key> static void floodRanked(const Mat& topography, int* lab,
                                                           const PaddedGeometry& g, const std::vector<int>& nb)
{
    if (std::is_floating_point<T>::value)
    {
        const T* src = topography.ptr<T>();
        const int width = g.size[g.dims - 1];
        g.forEachRow([&](int64 srcOfs, int row)
        {
            for (int x = 0; x < width; x++)
            {
                const T v = src[srcOfs + x];
                CV_Check(v, lab[row + x] == WS_BLOCKED || v == v,
                         "watershedND: topography must not contain NaN inside the mask");
            }
        });
    }
    std::vector<uint32_t> level(g.total);
    const int nLevels = rankLevels<T, Key>(topography, lab, g, level.data());
    if (nLevels > 0)
        floodLevels<uint32_t>(level.data(), nLevels, lab, g, nb);
}

static void watershedNDImpl(InputArray _topography, InputArray _markers, OutputArray _labels,
                            InputArray _mask, InputArray _connectivity, int connectivity)
{
    CV_Assert(!_topography.empty());
    Mat topography = _topography.getMat();
    Mat markers = _markers.getMat();
    Mat mask = _mask.getMat();

    CV_Check(topography.channels(), topography.channels() == 1,
             "watershedND: topography must be single-channel");
    const int depth = topography.depth();
    CV_Check(depth, depth == CV_8U || depth == CV_8S || depth == CV_16U || depth == CV_16S ||
                    depth == CV_32S || depth == CV_32F || depth == CV_64F,
             "watershedND: topography depth must be 8U, 8S, 16U, 16S, 32S, 32F or 64F");
    CV_Check(markers.type(), markers.type() == CV_32SC1, "watershedND: markers must be CV_32SC1");
    CV_CheckEQ(markers.dims, topography.dims, "watershedND: markers and topography must have the same number of dimensions");
    CV_Assert(std::equal(markers.size.p, markers.size.p + markers.dims, topography.size.p));
    if (!mask.empty())
    {
        CV_Check(mask.type(), mask.type() == CV_8UC1 || mask.type() == CV_8SC1 || mask.type() == CV_BoolC1,
                 "watershedND: mask must be a single-channel 8-bit or bool array (non-zero = inside)");
        CV_CheckEQ(mask.dims, topography.dims, "watershedND: mask and topography must have the same number of dimensions");
        CV_Assert(std::equal(mask.size.p, mask.size.p + mask.dims, topography.size.p));
    }
    const bool byMatrix = !_connectivity.empty();
    Steps steps;
    int pad = 1;  // the cube neighbours reach one voxel
    if (byMatrix)
    {
        steps = matrixSteps(_connectivity.getMat(), topography.dims);
        pad = maxOffset(steps);
    }
    else
        CV_CheckLE(connectivity, topography.dims, "watershedND: connectivity must be in [1, dims]");

    const PaddedGeometry g(topography, pad);  // rejects an oversized volume before any neighbour is built
    if (!byMatrix)
        steps = cubeSteps(topography.dims, connectivity);

    if (!topography.isContinuous()) topography = topography.clone();
    if (!markers.isContinuous()) markers = markers.clone();
    if (!mask.empty() && !mask.isContinuous()) mask = mask.clone();

    std::vector<int> lab(g.total, WS_BLOCKED);
    {
        const int* m = markers.ptr<int>();
        const uchar* mk = mask.empty() ? nullptr : mask.ptr<uchar>();
        const int width = g.size[g.dims - 1];
        g.forEachRow([&](int64 src, int row)
        {
            for (int x = 0; x < width; x++)
            {
                const int v = m[src + x];
                CV_Check(v, v >= 0, "watershedND: markers must be non-negative (0 = unlabelled)");
                if (!mk || mk[src + x])
                    lab[row + x] = v;
            }
        });
    }

    const std::vector<int> nb = flatOffsets(g, steps);
    switch (depth)
    {
    case CV_8U:  floodBytes<uchar>(topography, lab.data(), g, nb); break;
    case CV_8S:  floodBytes<schar>(topography, lab.data(), g, nb); break;
    case CV_16U: flood16<ushort>(topography, lab.data(), g, nb); break;
    case CV_16S: flood16<short>(topography, lab.data(), g, nb); break;
    case CV_32S: floodRanked<int, uint32_t>(topography, lab.data(), g, nb); break;
    case CV_32F: floodRanked<float, uint32_t>(topography, lab.data(), g, nb); break;
    default:     floodRanked<double, uint64_t>(topography, lab.data(), g, nb); break;
    }

    // The input headers may map the same UMat as the output; release them before the output is created.
    const int dims = topography.dims;
    const std::vector<int> shape(topography.size.p, topography.size.p + dims);
    topography.release();
    markers.release();
    mask.release();

    // an OutputArray of another kind (UMat, ...) or a strided ROI receives the result by copy
    Mat labels;
    if (_labels.kind() == _InputArray::MAT)
    {
        _labels.create(dims, shape.data(), CV_32S);
        labels = _labels.getMat();
    }
    const bool direct = !labels.empty() && labels.isContinuous();
    Mat packed;
    if (!direct)
        packed.create(dims, shape.data(), CV_32S);
    int* out = direct ? labels.ptr<int>() : packed.ptr<int>();
    const int width = g.size[g.dims - 1];
    g.forEachRow([&](int64 dst, int row)
    {
        for (int x = 0; x < width; x++)
            out[dst + x] = std::max(lab[row + x], 0);
    });
    if (!direct)
        packed.copyTo(_labels);
}

} // namespace
} // namespace cv

void cv::watershedND(InputArray topography, InputArray markers, OutputArray labels,
                     InputArray mask, int connectivity)
{
    CV_INSTRUMENT_REGION();
    CV_CheckGE(connectivity, 1, "watershedND: connectivity must be in [1, dims]");
    cv::watershedNDImpl(topography, markers, labels, mask, noArray(), connectivity);
}

void cv::watershedND(InputArray topography, InputArray markers, OutputArray labels,
                     InputArray mask, InputArray connectivity)
{
    CV_INSTRUMENT_REGION();
    CV_Assert(!connectivity.empty());
    cv::watershedNDImpl(topography, markers, labels, mask, connectivity, 0);
}
