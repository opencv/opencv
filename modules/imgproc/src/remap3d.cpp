// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "precomp.hpp"
#include <cmath>
#include <functional>
#include <limits>

namespace cv {
namespace {

// saturate_cast to an integer type rounds to int first, which overflows for
// values such as 1e12, so clamp to the destination range before converting.
template<typename T> static T convertBorderValue(double v)
{
    if (std::numeric_limits<T>::is_integer)
        v = std::min(std::max(v, double(std::numeric_limits<T>::lowest())),
                     double(std::numeric_limits<T>::max()));
    return saturate_cast<T>(v);
}

// A weighted sum of extreme finite doubles can overflow even though the
// interpolated value lies between the samples. Sum halved samples instead and
// clamp the result to the sample range.
static double interpolateHalved(const double* const* samples, const double* weights,
                                int count, int c)
{
    double lo = samples[0][c], hi = lo, half = 0;
    for (int i = 0; i < count; ++i)
    {
        const double s = samples[i][c];
        lo = std::min(lo, s);
        hi = std::max(hi, s);
        half += weights[i] * (s * 0.5);
    }
    return std::min(std::max(half * 2, lo), hi);
}

template<typename T> class Remap3DInvoker : public ParallelLoopBody
{
public:
    Remap3DInvoker(const Mat& src, Mat& dst, const Mat& map, int interpolation,
                   int borderMode, const Scalar& borderValue)
        : src_(src), dst_(dst), map_(map), interpolation_(interpolation), borderMode_(borderMode)
    {
        for (int c = 0; c < 4; ++c)
            border_[c] = convertBorderValue<T>(borderValue[c]);
    }

    void operator()(const Range& range) const CV_OVERRIDE
    {
        const int cn = src_.channels();
        const int bounds[] = {src_.size[2], src_.size[1], src_.size[0]};
        for (int row = range.start; row < range.end; ++row)
        {
            const int z = row / dst_.size[1], y = row % dst_.size[1];
            const Vec3f* mapRow = map_.ptr<Vec3f>(z, y);
            T* out = dst_.ptr<T>(z, y);
            for (int x = 0; x < dst_.size[2]; ++x, out += cn)
            {
                double p[3];
                bool outside = false;
                for (int axis = 0; axis < 3; ++axis)
                {
                    p[axis] = mapRow[x][axis];
                    // NaN is not clamped: it fails the range check below and gets borderValue.
                    if (borderMode_ == BORDER_REPLICATE && !cvIsNaN(p[axis]))
                        p[axis] = std::max(0.0, std::min(p[axis], double(bounds[axis] - 1)));
                    if (interpolation_ == INTER_NEAREST)
                        p[axis] = std::floor(p[axis] + 0.5);
                    // Check in floating point before converting potentially huge coordinates.
                    outside |= !(p[axis] > -1.0 && p[axis] < bounds[axis]);
                }
                if (outside)
                {
                    for (int c = 0; c < cn; ++c)
                        out[c] = border_[c];
                    continue;
                }
                if (interpolation_ == INTER_NEAREST)
                {
                    const T* in = src_.ptr<T>(int(p[2]), int(p[1])) + size_t(p[0]) * cn;
                    for (int c = 0; c < cn; ++c)
                        out[c] = in[c];
                    continue;
                }

                int index[3][2];
                double weight[3][2];
                for (int axis = 0; axis < 3; ++axis)
                {
                    const int base = cvFloor(p[axis]);
                    weight[axis][1] = p[axis] - base;
                    weight[axis][0] = 1.0 - weight[axis][1];
                    for (int i = 0; i < 2; ++i)
                        index[axis][i] = borderMode_ == BORDER_REPLICATE
                            ? std::min(base + i, bounds[axis] - 1) : base + i;
                }
                double value[4] = {}, weights[8];
                const T* samples[8];
                int count = 0;
                for (int dz = 0; dz < 2; ++dz)
                    for (int dy = 0; dy < 2; ++dy)
                        for (int dx = 0; dx < 2; ++dx)
                        {
                            const double w = weight[0][dx] * weight[1][dy] * weight[2][dz];
                            if (w == 0.0)
                                continue;
                            const int sx = index[0][dx], sy = index[1][dy], sz = index[2][dz];
                            const bool valid = (unsigned)sx < (unsigned)bounds[0] &&
                                               (unsigned)sy < (unsigned)bounds[1] &&
                                               (unsigned)sz < (unsigned)bounds[2];
                            const T* in = valid ? src_.ptr<T>(sz, sy) + size_t(sx) * cn : border_;
                            for (int c = 0; c < cn; ++c)
                                value[c] += w * in[c];
                            samples[count] = in;
                            weights[count++] = w;
                        }
                for (int c = 0; c < cn; ++c)
                {
                    if constexpr (std::is_same<T, double>::value)
                        if (!std::isfinite(value[c]))
                            value[c] = interpolateHalved(samples, weights, count, c);
                    out[c] = saturate_cast<T>(value[c]);
                }
            }
        }
    }

private:
    const Mat& src_;
    Mat& dst_;
    const Mat& map_;
    int interpolation_, borderMode_;
    T border_[4];
};

// Separate Mat headers can view one caller-owned buffer with different datastart
// pointers, so compare the address ranges rather than the allocation starts.
static bool overlaps(const Mat& a, const Mat& b)
{
    std::less<const uchar*> less;
    return less(a.datastart, b.dataend) && less(b.datastart, a.dataend);
}

} // namespace

void remap3D(InputArray _src, OutputArray _dst, InputArray _map,
             int interpolation, int borderMode, const Scalar& borderValue)
{
    CV_INSTRUMENT_REGION();
    Mat src = _src.getMat(), map = _map.getMat();
    const int depth = src.depth();
    CV_Assert(!src.empty() && src.dims == 3);
    CV_Assert((depth == CV_8U || depth == CV_16U || depth == CV_16S || depth == CV_32S ||
               depth == CV_32F || depth == CV_64F) && src.channels() <= 4);
    CV_Assert(!map.empty() && map.dims == 3 && map.type() == CV_32FC3);
    CV_Assert(interpolation == INTER_NEAREST || interpolation == INTER_LINEAR);
    CV_Assert(borderMode == BORDER_CONSTANT || borderMode == BORDER_REPLICATE);
    CV_Assert(map.size[0] <= INT_MAX / map.size[1]);

    // An input may be a header over dst's buffer that does not own a
    // reference to it. Keep that buffer alive while create() reallocates dst,
    // so the input stays readable until all source reads complete.
    Mat dstKeepAlive;
    if (_dst.isMat())
    {
        Mat oldDst = _dst.getMat();
        if (overlaps(oldDst, src) || overlaps(oldDst, map))
            dstKeepAlive = oldDst;
    }

    _dst.create(map.size, src.type());
    Mat dst = _dst.getMat();
    // Support dst overlapping an input in memory by reading from a copy.
    if (overlaps(dst, src))
        src = src.clone();
    if (overlaps(dst, map))
        map = map.clone();

    const Range rows(0, map.size[0] * map.size[1]);
    switch (depth)
    {
    case CV_8U:
        parallel_for_(rows, Remap3DInvoker<uchar>(src, dst, map, interpolation, borderMode, borderValue));
        break;
    case CV_16U:
        parallel_for_(rows, Remap3DInvoker<ushort>(src, dst, map, interpolation, borderMode, borderValue));
        break;
    case CV_16S:
        parallel_for_(rows, Remap3DInvoker<short>(src, dst, map, interpolation, borderMode, borderValue));
        break;
    case CV_32S:
        parallel_for_(rows, Remap3DInvoker<int>(src, dst, map, interpolation, borderMode, borderValue));
        break;
    case CV_32F:
        parallel_for_(rows, Remap3DInvoker<float>(src, dst, map, interpolation, borderMode, borderValue));
        break;
    default: // CV_64F
        parallel_for_(rows, Remap3DInvoker<double>(src, dst, map, interpolation, borderMode, borderValue));
        break;
    }
}

} // namespace cv
