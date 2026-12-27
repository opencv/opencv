// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution.

// This file is included within namespace cv after the narrow SGBM kernel.
namespace {

constexpr int WIDE_COST_LIMIT = (INT_MAX - 1) / 5;

static size_t sgbmWideElements(size_t count, size_t stride, size_t limit)
{
    CV_Assert(stride > 0 && count <= limit / stride);
    return count * stride;
}

struct SgbmCostBounds
{
    int p1, p2, radius, uniqueness, horizontal;
    bool narrow, shortPath;

    SgbmCostBounds(const StereoSGBMParams& params, int channels)
    {
        CV_Assert(channels == 1 || channels == 3);
        // Beyond a clip cap of 127 the existing uchar lookup can wrap.
        // The resulting feature values still lie in [0, 255].
        const int cap = std::max(params.preFilterCap, 15) | 1;
        const int pixel = channels * (int(std::min(2LL * cap, 255LL)) + 63);
        const int64_t p1Wide = params.P1 > 0 ? params.P1 : 2;
        const int64_t p2Wide = std::max(p1Wide + 1, int64_t(params.P2 > 0 ? params.P2 : 5));
        radius = params.calcSADWindowSize().width / 2;
        const int64_t side = 2LL * radius + 1;
        // Divide before multiplying: a caller can provide an arbitrary int block size.
        CV_Assert(p2Wide <= WIDE_COST_LIMIT &&
                  side <= (WIDE_COST_LIMIT - p2Wide) / pixel / side);
        horizontal = int(side * pixel);
        const int block = int(side * horizontal);
        p1 = int(p1Wide);
        p2 = int(p2Wide);
        uniqueness = params.uniquenessRatio < 0 ? 10 : params.uniquenessRatio;
        // Keep strict headroom for the short sentinel. Also bound the legacy
        // leftmost vertical update, which adds its new row before subtracting.
        shortPath = block + 2 * p2 < SHRT_MAX && block + horizontal + p2 < SHRT_MAX &&
                    uniqueness <= 100 && cap <= INT_MAX - 1279;
        narrow = shortPath && 5 * (block + p2) < SHRT_MAX;
    }
};

#if (CV_SIMD || CV_SIMD_SCALABLE)
template<typename T> struct WideHorizontal;

template<> struct WideHorizontal<ushort>
{
    using Vec = v_uint16;
    static Vec load(const short* p) { return v_reinterpret_as_u16(vx_load(p)); }
    static Vec scale(int n) { return vx_setall_u16(ushort(n)); }
};

template<> struct WideHorizontal<int>
{
    using Vec = v_int32;
    static Vec load(const short* p) { return vx_load_expand(p); }
    static Vec scale(int n) { return vx_setall_s32(n); }
};

static inline v_int32 sgbmLoadSum(const ushort* p)
{
    return v_reinterpret_as_s32(vx_load_expand(p));
}
static inline v_int32 sgbmLoadSum(const int* p) { return vx_load(p); }
#endif

template<typename Sum> class SgbmWideCosts
{
public:
    SgbmWideCosts(const Mat& left_, const Mat& right_, const StereoSGBMParams& params,
                  const SgbmCostBounds& bounds, int width_)
        : left(left_), right(right_), minD(params.minDisparity), count(params.numDisparities),
          radius(bounds.radius), width(width_), stride(int(alignSize(count, VTraits<v_int16>::vlanes()))),
          cells(sgbmWideElements(width, stride, std::vector<int>().max_size())), ringRows(std::min(size_t(left.rows), size_t(2) * radius + 2)),
          ring(sgbmWideElements(ringRows, cells, std::vector<Sum>().max_size())), block(cells),
          temporary(sgbmWideElements(left.cols, 4 * left.channels() + 2, std::vector<uchar>().max_size())),
          clip(256 + 2048)
    {
        pixelArea.allocate(pixels, cells, CV_SIMD_WIDTH);
        pixelArea.commit();
        const int cap = std::max(params.preFilterCap, 15) | 1;
        for (size_t i = 0; i < clip.size(); ++i)
            clip[i] = uchar(int64_t(std::clamp(int(i) - 1024, -cap, cap)) + cap);
    }

    const int* next(int y)
    {
        if (y == 0)
        {
            for (int k = 0; k <= std::min(radius, left.rows - 1); ++k)
                horizontal(k);
            for (int k = -radius; k <= radius; ++k)
                update(row(std::clamp(k, 0, left.rows - 1)), nullptr);
        }
        else
        {
            const int entering = int(std::min(int64_t(y) + radius, int64_t(left.rows - 1)));
            if (int64_t(y) + radius < left.rows)
                horizontal(entering);
            update(row(entering), row(std::max(y - radius - 1, 0)));
        }
        return block.data();
    }

    const Mat& left;
    const Mat& right;
    const int minD, count, radius, width, stride;

private:
    const size_t cells, ringRows;
    utils::BufferArea pixelArea;
    short* pixels = nullptr;
    std::vector<Sum> ring;
    std::vector<int> block;
    std::vector<uchar> temporary, clip;

    Sum* row(int y) { return ring.data() + (size_t(y) % ringRows) * cells; }

    void horizontal(int y)
    {
        calcPixelCostBT(left, right, y, minD, minD + count, pixels,
                        temporary.data(), clip.data() + 1024);
        Sum* out = row(y);
        const int end = std::min(radius, width - 1);
        int d = 0;
#if (CV_SIMD || CV_SIMD_SCALABLE)
        using Simd = WideHorizontal<Sum>;
        using Vec = typename Simd::Vec;
        const int lanes = VTraits<Vec>::vlanes();
        for (; d <= stride - lanes; d += lanes)
        {
            Vec acc = v_mul(Simd::load(pixels + d), Simd::scale(radius + 1));
            for (int i = 1; i <= end; ++i)
                acc = v_add(acc, Simd::load(pixels + size_t(i) * stride + d));
            if (radius > end)
                acc = v_add(acc, v_mul(Simd::load(pixels + size_t(end) * stride + d),
                                       Simd::scale(radius - end)));
            v_store(out + d, acc);
        }
#endif
        for (; d < stride; ++d)
        {
            int acc = pixels[d] * (radius + 1);
            for (int i = 1; i <= end; ++i)
                acc += pixels[size_t(i) * stride + d];
            acc += pixels[size_t(end) * stride + d] * (radius - end);
            out[d] = Sum(acc);
        }
        for (int x = 1; x < width; ++x)
        {
            const short* add = pixels + size_t(std::min(x + radius, width - 1)) * stride;
            const short* sub = pixels + size_t(std::max(x - radius - 1, 0)) * stride;
            out += stride;
            d = 0;
#if (CV_SIMD || CV_SIMD_SCALABLE)
            for (; d <= stride - lanes; d += lanes)
            {
                const Vec retained = v_sub(vx_load(out + d - stride), Simd::load(sub + d));
                v_store(out + d, v_add(retained, Simd::load(add + d)));
            }
#endif
            for (; d < stride; ++d)
                out[d] = Sum(out[d - stride] - sub[d] + add[d]);
        }
    }

    void update(const Sum* add, const Sum* sub)
    {
        size_t i = 0;
#if (CV_SIMD || CV_SIMD_SCALABLE)
        const size_t lanes = VTraits<v_int32>::vlanes();
        for (; i + lanes <= cells; i += lanes)
        {
            v_int32 acc = vx_load(block.data() + i);
            if (sub)
                acc = v_sub(acc, sgbmLoadSum(sub + i));
            v_store(block.data() + i, v_add(acc, sgbmLoadSum(add + i)));
        }
#endif
        for (; i < cells; ++i)
            block[i] += int(add[i]) - (sub ? int(sub[i]) : 0);
    }
};

struct SgbmWidePath
{
    SgbmWidePath(int width, int count, int sentinel)
        : pitch(size_t(count) + 2), values(sgbmWideElements(size_t(width) + 2, pitch, std::vector<int>().max_size())),
          mins(size_t(width) + 2)
    {
        for (int x = 0; x <= width + 1; ++x)
            at(x)[-1] = at(x)[count] = sentinel;
    }

    int* at(int x) { return values.data() + size_t(x) * pitch + 1; }

    size_t pitch;
    std::vector<int> values, mins;
};

struct SgbmWideStep
{
    const int* prev;
    int* out;
    int base, ceiling, minimum = INT_MAX;

    int scalar(int d, int cost, int p1)
    {
        const int next = cost + (std::min({prev[d], prev[d - 1] + p1,
                                         prev[d + 1] + p1, ceiling}) - base);
        out[d] = next;
        minimum = std::min(minimum, next);
        return next;
    }
#if (CV_SIMD || CV_SIMD_SCALABLE)
    static v_int32 vector(const int* prev, int* out, int d, v_int32 cost,
                          v_int32 p1, v_int32 base, v_int32 ceiling)
    {
        const v_int32 neighbors = v_min(vx_load(prev + d - 1), vx_load(prev + d + 1));
        const v_int32 best = v_min(vx_load(prev + d), v_min(v_add(neighbors, p1), ceiling));
        const v_int32 next = v_add(cost, v_sub(best, base));
        v_store(out + d, next);
        return next;
    }
#endif
};

template<size_t Directions>
static int sgbmWideAggregate(SgbmWideStep (&steps)[Directions], const int* cost,
                             int* sum, int count, int p1)
{
    int minimum = INT_MAX, d = 0;
#if (CV_SIMD || CV_SIMD_SCALABLE)
    // Universal vector types can be sizeless on scalable SIMD targets.
    const v_int32 vP1 = vx_setall_s32(p1);
    v_int32 vSumMin = vx_setall_s32(INT_MAX);
    v_int32 min0 = vSumMin, min1 = vSumMin, min2 = vSumMin, min3 = vSumMin;
    const v_int32 base0 = vx_setall_s32(steps[0].base), ceil0 = vx_setall_s32(steps[0].ceiling);
    const int lanes = VTraits<v_int32>::vlanes();
    for (; d <= count - lanes; d += lanes)
    {
        const v_int32 c = vx_load(cost + d);
        const v_int32 l0 = SgbmWideStep::vector(steps[0].prev, steps[0].out, d, c, vP1, base0, ceil0);
        min0 = v_min(min0, l0);
        v_int32 total;
        if constexpr (Directions == 1)
            total = v_add(vx_load(sum + d), l0);
        else
        {
            const v_int32 l1 = SgbmWideStep::vector(steps[1].prev, steps[1].out, d, c, vP1,
                vx_setall_s32(steps[1].base), vx_setall_s32(steps[1].ceiling));
            const v_int32 l2 = SgbmWideStep::vector(steps[2].prev, steps[2].out, d, c, vP1,
                vx_setall_s32(steps[2].base), vx_setall_s32(steps[2].ceiling));
            const v_int32 l3 = SgbmWideStep::vector(steps[3].prev, steps[3].out, d, c, vP1,
                vx_setall_s32(steps[3].base), vx_setall_s32(steps[3].ceiling));
            min1 = v_min(min1, l1);
            min2 = v_min(min2, l2);
            min3 = v_min(min3, l3);
            total = v_add(v_add(l0, l1), v_add(l2, l3));
        }
        v_store(sum + d, total);
        if constexpr (Directions == 1)
            vSumMin = v_min(vSumMin, total);
    }
    steps[0].minimum = v_reduce_min(min0);
    if constexpr (Directions == 4)
    {
        steps[1].minimum = v_reduce_min(min1);
        steps[2].minimum = v_reduce_min(min2);
        steps[3].minimum = v_reduce_min(min3);
    }
    else
        minimum = v_reduce_min(vSumMin);
#endif
    for (; d < count; ++d)
    {
        int total = Directions == 1 ? sum[d] : 0;
        for (SgbmWideStep& step : steps)
            total += step.scalar(d, cost[d], p1);
        sum[d] = total;
        minimum = std::min(minimum, total);
    }
    return minimum;
}

static int sgbmWideWinner(const int* costs, int count, int minimum)
{
    int d = 0;
#if (CV_SIMD || CV_SIMD_SCALABLE)
    const v_int32 target = vx_setall_s32(minimum);
    const int lanes = VTraits<v_int32>::vlanes();
    for (; d <= count - lanes; d += lanes)
    {
        const v_int32 mask = v_eq(vx_load(costs + d), target);
        if (v_check_any(mask))
            return d + v_scan_forward(mask);
    }
#endif
    while (d < count && costs[d] != minimum)
        ++d;
    return d;
}

static bool sgbmWideAnyBelow(const int* begin, const int* end, int threshold)
{
#if (CV_SIMD || CV_SIMD_SCALABLE)
    const v_int32 limit = vx_setall_s32(threshold);
    const int lanes = VTraits<v_int32>::vlanes();
    for (; end - begin >= lanes; begin += lanes)
        if (v_check_any(v_lt(vx_load(begin), limit)))
            return true;
#endif
    return std::any_of(begin, end, [threshold](int cost) { return cost < threshold; });
}

static bool sgbmWideUnique(const int* costs, int count, int best, int minimum, int uniqueness)
{
    const int64_t target = int64_t(minimum) * 100;
    const int factor = 100 - uniqueness;
    const int firstEnd = std::max(0, best - 1), secondBegin = std::min(count, best + 2);
    if (factor <= 0)
    {
        for (int d = 0; d < count; ++d)
            if ((d < firstEnd || d >= secondBegin) && int64_t(costs[d]) * factor < target)
                return false;
        return true;
    }
    const int64_t threshold = (target + factor - 1) / factor;
    if (threshold > INT_MAX)
        return firstEnd == 0 && secondBegin == count;
    return !sgbmWideAnyBelow(costs, costs + firstEnd, int(threshold)) &&
           !sgbmWideAnyBelow(costs + secondBegin, costs + count, int(threshold));
}

template<typename Sum>
static void computeDisparitySGBMWide(const Mat& left, const Mat& right, Mat& disp,
                                    const StereoSGBMParams& params, const SgbmCostBounds& bounds)
{
    const int minD = params.minDisparity, count = params.numDisparities, maxD = minD + count;
    const int firstX = std::max(maxD, 0), lastX = left.cols + std::min(minD, 0);
    const int width = lastX - firstX, invalid = (minD - 1) * StereoMatcher::DISP_SCALE;
    const int scale = StereoMatcher::DISP_SCALE;
    const int maxDiff = params.disp12MaxDiff > 0 ? params.disp12MaxDiff : 1;
    CV_Assert(int64_t(left.cols) - maxD > bounds.radius);
    if (width <= 0)
    {
        disp = Scalar::all(invalid);
        return;
    }
    SgbmWideCosts<Sum> costs(left, right, params, bounds, width);
    const int sentinel = INT_MAX - bounds.p1;
    SgbmWidePath horizontal(width, count, sentinel);
    std::vector<SgbmWidePath> previous, current;
    for (int i = 0; i < 3; ++i)
    {
        previous.emplace_back(width, count, sentinel);
        current.emplace_back(width, count, sentinel);
    }
    std::vector<int> aggregate(sgbmWideElements(width, count, std::vector<int>().max_size()));
    std::vector<int> rightCost(left.cols), rightDisp(left.cols);
    for (int y = 0; y < left.rows; ++y)
    {
        const int* block = costs.next(y);
        for (int x = 1; x <= width; ++x)
        {
            SgbmWideStep steps[4] = {
                {horizontal.at(x - 1), horizontal.at(x), horizontal.mins[x - 1], horizontal.mins[x - 1] + bounds.p2},
                {previous[0].at(x - 1), current[0].at(x), previous[0].mins[x - 1], previous[0].mins[x - 1] + bounds.p2},
                {previous[1].at(x), current[1].at(x), previous[1].mins[x], previous[1].mins[x] + bounds.p2},
                {previous[2].at(x + 1), current[2].at(x), previous[2].mins[x + 1], previous[2].mins[x + 1] + bounds.p2}
            };
            sgbmWideAggregate(steps, block + size_t(x - 1) * costs.stride,
                              aggregate.data() + size_t(x - 1) * count, count, bounds.p1);
            horizontal.mins[x] = steps[0].minimum;
            for (int i = 0; i < 3; ++i)
                current[i].mins[x] = steps[i + 1].minimum;
        }
        previous.swap(current);

        short* output = disp.ptr<short>(y);
        std::fill_n(output, left.cols, short(invalid));
        std::fill(rightCost.begin(), rightCost.end(), INT_MAX);
        // Preserve the reverse consistency check of the short kernel, including its hole value.
        std::fill(rightDisp.begin(), rightDisp.end(), invalid);
        for (int x = width; x >= 1; --x)
        {
            const int base = horizontal.mins[x + 1];
            SgbmWideStep step[1] = {{horizontal.at(x + 1), horizontal.at(x), base, base + bounds.p2}};
            int* sum = aggregate.data() + size_t(x - 1) * count;
            const int minimum = sgbmWideAggregate(step, block + size_t(x - 1) * costs.stride,
                                                  sum, count, bounds.p1);
            horizontal.mins[x] = step[0].minimum;
            const int best = sgbmWideWinner(sum, count, minimum);
            if (!sgbmWideUnique(sum, count, best, minimum, bounds.uniqueness))
                continue;
            const int x1 = firstX + x - 1, x2 = x1 - best - minD;
            if (minimum < rightCost[x2])
            {
                rightCost[x2] = minimum;
                rightDisp[x2] = best + minD;
            }
            int fixed = (best + minD) * scale;
            if (best > 0 && best + 1 < count)
            {
                const int64_t l = sum[best - 1], r = sum[best + 1];
                const int64_t curve = std::max(int64_t(1), l + r - int64_t(2) * minimum);
                fixed += int(((l - r) * scale + curve) / (2 * curve));
            }
            output[x1] = short(fixed);
        }

        for (int x = firstX; x < lastX; ++x)
        {
            if (output[x] == invalid)
                continue;
            const int low = output[x] >> StereoMatcher::DISP_SHIFT;
            const int high = (output[x] + scale - 1) >> StereoMatcher::DISP_SHIFT;
            const int l = x - low, h = x - high;
            if (0 <= l && l < left.cols && rightDisp[l] >= minD && std::abs(rightDisp[l] - low) > maxDiff &&
                0 <= h && h < left.cols && rightDisp[h] >= minD && std::abs(rightDisp[h] - high) > maxDiff)
                output[x] = short(invalid);
        }
    }
}

static void dispatchSGBM(const Mat& left, const Mat& right, Mat& disp, const StereoSGBMParams& params)
{
    const int scale = StereoMatcher::DISP_SCALE;
    const int64_t maxD = int64_t(params.minDisparity) + params.numDisparities;
    CV_Assert(params.numDisparities > 0 && (int64_t(params.minDisparity) - 1) * scale >= SHRT_MIN &&
              (maxD - 1) * scale <= SHRT_MAX);
    const SgbmCostBounds bounds(params, left.channels());
    const int64_t width = left.cols + std::min(int64_t(params.minDisparity), int64_t(0)) -
                          std::max(maxD, int64_t(0));
    const int lanes = VTraits<v_int16>::vlanes();
    const int64_t stride = int64_t(alignSize(params.numDisparities, lanes));
    // The BT kernel uses int for row steps, feature offsets and cost indices.
    CV_Assert(left.step[0] <= INT_MAX && right.step[0] <= INT_MAX &&
              int64_t(left.cols) * (4 * left.channels() + 2) <= INT_MAX &&
              int64_t(left.cols) * stride + std::max(params.minDisparity, 0) <= INT_MAX &&
              int64_t(left.rows) + bounds.radius + 2 <= INT_MAX);
    // getLr() addresses four paths per x using signed int intermediates.
    if (bounds.shortPath && width > bounds.radius &&
        (width + 2) * 4 * (stride + lanes) <= INT_MAX)
    {
        if (bounds.narrow)
            computeDisparitySGBM(left, right, disp, params);
        else
            computeDisparitySGBM<true>(left, right, disp, params);
    }
    else if (bounds.horizontal <= USHRT_MAX)
        computeDisparitySGBMWide<ushort>(left, right, disp, params, bounds);
    else
        computeDisparitySGBMWide<int>(left, right, disp, params, bounds);
}

} // namespace
