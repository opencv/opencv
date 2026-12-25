// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "precomp.hpp"
#include "nms.inl.hpp"

namespace cv { namespace dnn {
CV__DNN_INLINE_NS_BEGIN

namespace {

static float integerRectOverlap(const Rect& a, const Rect& b)
{
    const int width = std::min(a.x + a.width, b.x + b.width) - std::max(a.x, b.x);
    if (width <= 0)
        return 0.f;
    const int height = std::min(a.y + a.height, b.y + b.height) - std::max(a.y, b.y);
    if (height <= 0)
        return 0.f;
    const int sum = a.area() + b.area();
    const double intersection = width * height;
    // Match rectOverlap's float rounding at the suppression threshold.
    return 1.f - static_cast<float>(1.0 - intersection / (sum - intersection));
}

// For IoU > 0.5, the candidate contains the retained box's center.
class RetainedCenters
{
    enum { buckets = 256 };
    int heads[buckets];
    int depth[buckets] = {};
    AutoBuffer<int, buckets> next;
    int xshift, yshift;

    static int shift(int extent)
    {
        int bits = 0;
        while ((2 << bits) <= extent)
            ++bits;
        return bits;
    }

    static unsigned cell(int coord, int bits)
    {
        return static_cast<unsigned>(coord + (1 << 29)) >> bits;
    }

    static unsigned bucket(unsigned x, unsigned y)
    {
        return (x * 73u + y * 151u) % buckets;
    }

public:
    static bool eligible(const Rect& r)
    {
        // Keep endpoints, area sums and coordinate differences representable.
        return r.width > 0 && r.height > 0 && r.width <= 32767 && r.height <= 32767 &&
               r.x >= -(1 << 29) && r.x <= (1 << 29) &&
               r.y >= -(1 << 29) && r.y <= (1 << 29);
    }

    void build(const std::vector<Rect>& boxes, const std::vector<int>& kept)
    {
        int width = 0, height = 0, maxWidth = 0, maxHeight = 0;
        for (int index : kept)
        {
            const Rect& r = boxes[index];
            width += r.width;
            height += r.height;
            maxWidth = std::max(maxWidth, r.width);
            maxHeight = std::max(maxHeight, r.height);
        }
        // Ignore the largest extent on each axis to limit the effect of outliers.
        const int count = static_cast<int>(kept.size()) - 1;
        xshift = shift((width - maxWidth) / count);
        yshift = shift((height - maxHeight) / count);
        std::fill(heads, heads + buckets, -1);
        for (int index : kept)
            insert(boxes[index]);
    }

    void insert(const Rect& r)
    {
        unsigned h = bucket(cell(r.x + r.width / 2, xshift), cell(r.y + r.height / 2, yshift));
        ++depth[h];
        next.push_back(heads[h]);
        heads[h] = static_cast<int>(next.size()) - 1;
    }

    int suppressor(const Rect& r, const std::vector<Rect>& boxes, const std::vector<int>& kept,
                   float threshold, int nineCellHits, bool& nineCells) const
    {
        unsigned x0 = cell(r.x, xshift), x1 = cell(r.x + r.width - 1, xshift);
        unsigned y0 = cell(r.y, yshift), y1 = cell(r.y + r.height - 1, yshift);
        const uint64_t cells = uint64_t(x1 - x0 + 1) * (y1 - y0 + 1);
        nineCells = cells == 9;
        // Repeated hits favor checking the highest scores first.
        if (cells <= 8 || (nineCells && nineCellHits < 4))
        {
            const int depthLimit = std::max(8, static_cast<int>(kept.size()) / 16);
            for (unsigned y = y0; y <= y1; ++y)
                for (unsigned x = x0; x <= x1; ++x)
                {
                    const unsigned h = bucket(x, y);
                    if (depth[h] >= depthLimit)
                        return scan(r, boxes, kept, threshold);
                    for (int j = heads[h]; j >= 0; j = next[j])
                        if (integerRectOverlap(r, boxes[kept[j]]) > threshold)
                            return j;
                }
            return -1;
        }
        return scan(r, boxes, kept, threshold);
    }

    static int scan(const Rect& r, const std::vector<Rect>& boxes, const std::vector<int>& kept,
                    float threshold)
    {
        for (int j = 0; j < static_cast<int>(kept.size()); ++j)
            if (integerRectOverlap(r, boxes[kept[j]]) > threshold)
                return j;
        return -1;
    }
};

} // namespace

void suppressIntegerBoxes(const std::vector<Rect>& boxes, const std::vector<float>& scores,
                          float scoreThreshold, float threshold, int topK,
                          std::vector<int>& indices)
{
    std::vector<std::pair<float, int> > ranked;
    // The caller guarantees at least 64 scores.
    if (scores[0] > scoreThreshold && scores[1] > scoreThreshold)
        ranked.reserve(std::min(scores.size(), size_t(512)));
    GetMaxScoreIndex(scores, scoreThreshold, topK, ranked);
    indices.clear();
    const bool bounded = std::all_of(ranked.begin(), ranked.end(), [&](const std::pair<float, int>& p) {
        return RetainedCenters::eligible(boxes[p.second]);
    });
    size_t i = 0;
    for (; i < ranked.size(); ++i)
    {
        const int index = ranked[i].second;
        if (std::any_of(indices.begin(), indices.end(), [&](int kept) {
                const float overlap = bounded ? integerRectOverlap(boxes[index], boxes[kept])
                                              : rectOverlap(boxes[index], boxes[kept]);
                return !(overlap <= threshold);
            }))
            continue;
        indices.push_back(index);
        if (indices.size() == 16 && ranked.size() - i > 48 && bounded)
        {
            ++i;
            break;
        }
    }
    if (i == ranked.size())
        return;
    RetainedCenters grid;
    grid.build(boxes, indices);
    int nineCellHits = 0;
    while (i < ranked.size())
    {
        const int index = ranked[i++].second;
        bool nineCells;
        const int match = grid.suppressor(boxes[index], boxes, indices, threshold,
                                          nineCellHits, nineCells);
        if (nineCells)
            nineCellHits = match < 0 ? 0 : nineCellHits + 1;
        if (match < 0)
        {
            indices.push_back(index);
            grid.insert(boxes[index]);
            continue;
        }
        const int prefix = 4;
        if (match < prefix)
        {
            while (i < ranked.size() &&
                   std::any_of(indices.begin(), indices.begin() + prefix, [&](int kept) {
                       return integerRectOverlap(boxes[ranked[i].second], boxes[kept]) > threshold;
                   }))
                ++i;
        }
    }
}

CV__DNN_INLINE_NS_END
}} // namespace cv::dnn
