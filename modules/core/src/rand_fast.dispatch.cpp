// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html

#include "precomp.hpp"
#include "rand_fast.hpp"

#include "rand_fast.simd.hpp"
#include "rand_fast.simd_declarations.hpp" // defines CV_CPU_DISPATCH_MODES_ALL=AVX2,...,BASELINE based on CMakeLists.txt content

namespace cv {

static FillFastFunc getFillFast()
{
    CV_CPU_DISPATCH(getFillFastFunc, (),
        CV_CPU_DISPATCH_MODES_ALL);
}

RNGFast::RNGFast() { seed(0xFFFFFFFFULL); }

RNGFast::RNGFast(uint64 seed_) { seed(seed_); }

void RNGFast::seed(uint64 seed_)
{
    static_assert(sizeof(state_) / sizeof(unsigned) == rngfast::STATE_WORDS, "RNGFast state size mismatch");
    rngfast::seedState(state_, seed_);
}

unsigned RNGFast::next()
{
    unsigned* st = state_;
    if (st[rngfast::OFF_POS] >= (unsigned)rngfast::BUF_WORDS)
    {
        rngfast::stepScalar(st, st + rngfast::OFF_BUF);
        rngfast::stepScalar(st, st + rngfast::OFF_BUF + rngfast::LANES);
        st[rngfast::OFF_POS] = 0;
    }
    return st[rngfast::OFF_BUF + st[rngfast::OFF_POS]++];
}

void RNGFast::fill(InputOutputArray _dst, int distType, double a, double b)
{
    CV_INSTRUMENT_REGION();

    CV_Check(distType, distType == RNG::UNIFORM || distType == RNG::NORMAL, "RNGFast::fill: unknown distribution type");
    Mat dst = _dst.getMat();
    if (dst.empty())
        return;
    const int depth = dst.depth();
    if (!dst.isContinuous() && (depth == CV_8U || depth == CV_8S))
    {
        // An 8-bit element is a fraction of a stream word and every plane ends on a word boundary,
        // so planes filled one by one would drop the unused bytes. Fill the whole array as one
        // contiguous run instead, which makes the values independent of the strides.
        Mat tmp(dst.dims, dst.size.p, dst.type());
        fill(tmp, distType, a, b);
        tmp.copyTo(dst);
        return;
    }
    FillFastFunc func = getFillFast();
    const Mat* arrays[] = { &dst, 0 };
    uchar* ptrs[1];
    NAryMatIterator it(arrays, ptrs);
    for (size_t i = 0; i < it.nplanes; i++, ++it)
        func(state_, ptrs[0], it.size * dst.channels(), depth, distType, a, b);
}

} // namespace cv
