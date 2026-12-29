// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html

#include "precomp.hpp"

namespace cv {
CV_CPU_OPTIMIZATION_NAMESPACE_BEGIN

typedef void (*ReduceSumFunc)(const Mat& src, Mat& dst);
ReduceSumFunc getReduceRNarrow8uKernel(int op, int ddepth, int ncols);

#ifndef CV_CPU_OPTIMIZATION_DECLARATIONS_ONLY

// Kept apart from reduce.simd.hpp so the generic reduce kernels there compile exactly as before.
// =====================================================================
//  Row reduce (dim=0) of a continuous 8-bit matrix that is only 2..4 values wide
//  (per-channel statistics of a flattened image). The generic kernels split the few
//  columns between tasks and walk the matrix with a stride; here the interleaved
//  bytes are deinterleaved into one vector per column and reduced in a single pass.
// =====================================================================

#if (CV_SIMD || CV_SIMD_SCALABLE)

// The vectors are plain variables rather than arrays: scalable vector types cannot be array elements.
// Only the first cn of v0..v3 are used; the others stay zero.
template<int cn>
static inline void reduceNarrowLoad(const uchar* p, v_uint8& v0, v_uint8& v1, v_uint8& v2, v_uint8& v3)
{
    if (cn == 2)
        v_load_deinterleave(p, v0, v1);
    else if (cn == 3)
        v_load_deinterleave(p, v0, v1, v2);
    else
        v_load_deinterleave(p, v0, v1, v2, v3);
}

static inline void reduceNarrowAdd(const v_uint8& v, v_uint16& lo, v_uint16& hi)
{
    v_uint16 a, b;
    v_expand(v, a, b);
    lo = v_add(lo, a);
    hi = v_add(hi, b);
}

static inline uint64 reduceNarrowFlush(v_uint16& lo, v_uint16& hi)
{
    v_uint32 a, b, d, e;
    v_expand(lo, a, b);
    v_expand(hi, d, e);
    lo = vx_setzero_u16();
    hi = vx_setzero_u16();
    return v_reduce_sum(v_add(v_add(a, b), v_add(d, e)));
}

// Sums npix pixels of cn bytes into exact per-column totals. The u16 lane sums are
// widened every 256 vectors (256*255 < 65536).
template<int cn>
static void reduceNarrowSum8u(const uchar* src, size_t npix, uint64* total)
{
    const size_t vl = VTraits<v_uint8>::vlanes();
    v_uint16 lo0 = vx_setzero_u16(), hi0 = vx_setzero_u16(), lo1 = vx_setzero_u16(), hi1 = vx_setzero_u16();
    v_uint16 lo2 = vx_setzero_u16(), hi2 = vx_setzero_u16(), lo3 = vx_setzero_u16(), hi3 = vx_setzero_u16();
    uint64 t[4] = {0, 0, 0, 0};

    size_t i = 0;
    int pending = 0;
    for (; i + vl <= npix; i += vl)
    {
        v_uint8 v0 = vx_setzero_u8(), v1 = vx_setzero_u8(), v2 = vx_setzero_u8(), v3 = vx_setzero_u8();
        reduceNarrowLoad<cn>(src + i * cn, v0, v1, v2, v3);
        reduceNarrowAdd(v0, lo0, hi0);
        reduceNarrowAdd(v1, lo1, hi1);
        if (cn > 2)
            reduceNarrowAdd(v2, lo2, hi2);
        if (cn > 3)
            reduceNarrowAdd(v3, lo3, hi3);
        if (++pending == 256)
        {
            t[0] += reduceNarrowFlush(lo0, hi0);
            t[1] += reduceNarrowFlush(lo1, hi1);
            if (cn > 2)
                t[2] += reduceNarrowFlush(lo2, hi2);
            if (cn > 3)
                t[3] += reduceNarrowFlush(lo3, hi3);
            pending = 0;
        }
    }
    t[0] += reduceNarrowFlush(lo0, hi0);
    t[1] += reduceNarrowFlush(lo1, hi1);
    if (cn > 2)
        t[2] += reduceNarrowFlush(lo2, hi2);
    if (cn > 3)
        t[3] += reduceNarrowFlush(lo3, hi3);
    for (src += i * cn; i < npix; i++, src += cn)
        for (int c = 0; c < cn; c++)
            t[c] += src[c];
    for (int c = 0; c < cn; c++)
        total[c] = t[c];
}

template<bool isMax>
static inline v_uint8 reduceNarrowExtremum(const v_uint8& a, const v_uint8& b)
{
    return isMax ? v_max(a, b) : v_min(a, b);
}

template<int cn, bool isMax>
static void reduceNarrowMinMax8u(const uchar* src, size_t npix, uchar* result)
{
    const size_t vl = VTraits<v_uint8>::vlanes();
    v_uint8 a0 = vx_setall_u8(isMax ? 0 : 255), a1 = a0, a2 = a0, a3 = a0;
    size_t i = 0;
    for (; i + vl <= npix; i += vl)
    {
        v_uint8 v0 = vx_setzero_u8(), v1 = vx_setzero_u8(), v2 = vx_setzero_u8(), v3 = vx_setzero_u8();
        reduceNarrowLoad<cn>(src + i * cn, v0, v1, v2, v3);
        a0 = reduceNarrowExtremum<isMax>(a0, v0);
        a1 = reduceNarrowExtremum<isMax>(a1, v1);
        if (cn > 2)
            a2 = reduceNarrowExtremum<isMax>(a2, v2);
        if (cn > 3)
            a3 = reduceNarrowExtremum<isMax>(a3, v3);
    }
    result[0] = isMax ? v_reduce_max(a0) : v_reduce_min(a0);
    result[1] = isMax ? v_reduce_max(a1) : v_reduce_min(a1);
    if (cn > 2)
        result[2] = isMax ? v_reduce_max(a2) : v_reduce_min(a2);
    if (cn > 3)
        result[3] = isMax ? v_reduce_max(a3) : v_reduce_min(a3);
    for (src += i * cn; i < npix; i++, src += cn)
        for (int c = 0; c < cn; c++)
            result[c] = isMax ? std::max(result[c], src[c]) : std::min(result[c], src[c]);
}

static const size_t REDUCE_NARROW_BLOCK = 1 << 17; // pixels per task

template<int cn, typename DT>
static void reduceNarrowSumTo(const Mat& srcmat, Mat& dstmat)
{
    const size_t npix = (size_t)srcmat.rows; // one pixel per row: cn == cols * channels
    const int nblocks = (int)((npix + REDUCE_NARROW_BLOCK - 1) / REDUCE_NARROW_BLOCK);
    AutoBuffer<uint64> part((size_t)nblocks * cn);
    const uchar* src = srcmat.data;
    parallel_for_(Range(0, nblocks), [&](const Range& r)
    {
        for (int b = r.start; b < r.end; b++)
        {
            const size_t first = (size_t)b * REDUCE_NARROW_BLOCK;
            const size_t count = std::min(REDUCE_NARROW_BLOCK, npix - first);
            reduceNarrowSum8u<cn>(src + first * cn, count, part.data() + (size_t)b * cn);
        }
        vx_cleanup();
    });
    DT* dst = dstmat.ptr<DT>(0);
    for (int c = 0; c < cn; c++)
    {
        uint64 sum = 0;
        for (int b = 0; b < nblocks; b++)
            sum += part[(size_t)b * cn + c];
        // Integer destinations wrap like the generic kernel; floating ones round once.
        dst[c] = std::is_same<DT, int>::value ? (DT)(unsigned)sum : (DT)(double)sum;
    }
}

template<int cn, bool isMax>
static void reduceNarrowMinMaxTo(const Mat& srcmat, Mat& dstmat)
{
    const size_t npix = (size_t)srcmat.rows; // one pixel per row: cn == cols * channels
    const int nblocks = (int)((npix + REDUCE_NARROW_BLOCK - 1) / REDUCE_NARROW_BLOCK);
    AutoBuffer<uchar> part((size_t)nblocks * cn);
    const uchar* src = srcmat.data;
    parallel_for_(Range(0, nblocks), [&](const Range& r)
    {
        for (int b = r.start; b < r.end; b++)
        {
            const size_t first = (size_t)b * REDUCE_NARROW_BLOCK;
            const size_t count = std::min(REDUCE_NARROW_BLOCK, npix - first);
            reduceNarrowMinMax8u<cn, isMax>(src + first * cn, count, part.data() + (size_t)b * cn);
        }
        vx_cleanup();
    });
    uchar* dst = dstmat.ptr<uchar>(0);
    for (int c = 0; c < cn; c++)
    {
        uchar v = part[c];
        for (int b = 1; b < nblocks; b++)
            v = isMax ? std::max(v, part[(size_t)b * cn + c]) : std::min(v, part[(size_t)b * cn + c]);
        dst[c] = v;
    }
}

template<int cn>
static ReduceSumFunc getReduceRNarrow8uKernelCn(int op, int ddepth)
{
    if (op == REDUCE_SUM)
    {
        if (ddepth == CV_32S) return reduceNarrowSumTo<cn, int>;
        if (ddepth == CV_32F) return reduceNarrowSumTo<cn, float>;
        if (ddepth == CV_64F) return reduceNarrowSumTo<cn, double>;
    }
    else if (ddepth == CV_8U)
    {
        if (op == REDUCE_MAX) return reduceNarrowMinMaxTo<cn, true>;
        if (op == REDUCE_MIN) return reduceNarrowMinMaxTo<cn, false>;
    }
    return nullptr;
}

#endif // CV_SIMD || CV_SIMD_SCALABLE

ReduceSumFunc getReduceRNarrow8uKernel(int op, int ddepth, int ncols)
{
#if (CV_SIMD || CV_SIMD_SCALABLE)
    switch (ncols)
    {
    case 2: return getReduceRNarrow8uKernelCn<2>(op, ddepth);
    case 3: return getReduceRNarrow8uKernelCn<3>(op, ddepth);
    case 4: return getReduceRNarrow8uKernelCn<4>(op, ddepth);
    default: break;
    }
#else
    CV_UNUSED(op);
    CV_UNUSED(ddepth);
    CV_UNUSED(ncols);
#endif
    return nullptr;
}

#endif // CV_CPU_OPTIMIZATION_DECLARATIONS_ONLY

CV_CPU_OPTIMIZATION_NAMESPACE_END
} // namespace cv
