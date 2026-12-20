// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef OPENCV_NON_CPU_HAL_GPU_CORE_NORMALIZE_KERNELS_HPP
#define OPENCV_NON_CPU_HAL_GPU_CORE_NORMALIZE_KERNELS_HPP

// Non-CPU HAL, GPU: the kernels of normalize, compiled in a translation unit of their own on the runtime. A reduction
// leaves one partial result per block, one block folds them and computes the scale and shift as cv::normalize does,
// and the conversion reads them, so the three run in a row on the stream.

namespace cv { namespace accel { namespace CV_GPU_NS { namespace kernels {

namespace {

// the cv::NormTypes normalize takes
enum { NORM_INF = 1, NORM_L1 = 2, NORM_L2 = 4, NORM_MINMAX = 32 };

//! the most blocks a reduction launches: up to 16 across a row and 64 down
const int NORMALIZE_BLOCKS_X = 16, NORMALIZE_BLOCKS_Y = 64;
//! the elements a thread takes at a time, in one load where the rows allow
const int NORMALIZE_V = 4;
//! DBL_EPSILON, which cv::normalize compares the norm with
const double NORMALIZE_EPSILON = 2.220446049250313080847e-16;

//! the result of one block of the reduction: the minimum and maximum for NORM_MINMAX, else the maximum or sum in v[0]
struct NormalizePartial
{
    double v[2];
};

//! what the conversion computes with: the scale and shift, as doubles for CV_32S to CV_32S and as floats otherwise,
//! as Mat::convertTo takes them
struct NormalizeParams
{
    double scale, shift;
    float fscale, fshift;
    int noScale;        // Mat::convertTo's test of alpha 1 and beta 0: a plain conversion
};

//! normalize's work as its kernels take it (normalize() in normalize.hpp)
struct NormalizeArgs
{
    const unsigned char* src;
    size_t sstep;
    const unsigned char* mask;
    size_t mstep;
    unsigned char* dst;
    size_t dstep;
    int rows, n;        // n elements in a row: cols * cn
    int loadAligned;    // src and mask rows start at multiples of NORMALIZE_V elements
    int storeAligned;   // and dst rows
    int clearUnmasked;
    int normType;
    int partials;       // the blocks of the reduction
    int dstIsFloat;     // CV_32F output, for which cv::normalize rounds the NORM_MINMAX scale to float
    double a, b;
    NormalizePartial* partial;
    NormalizeParams* params;
};

#ifndef CV_ACCEL_GPU_JIT_HOST

//! the elements a thread takes at a time, in one load
template<typename T> struct alignas(NORMALIZE_V * sizeof(T)) NormalizeVec { T v[NORMALIZE_V]; };

template<bool C, typename A, typename B> struct NormalizeSelect { typedef A type; };
template<typename A, typename B> struct NormalizeSelect<false, A, B> { typedef B type; };
template<typename T> struct NormalizeIsFloat { enum { value = 0 }; };
template<> struct NormalizeIsFloat<float> { enum { value = 1 }; };

//! |x| as W, without overflow for INT_MIN
template<typename W, typename T> __device__ inline W magnitude(T x)
{
    const long long v = (long long)x;
    return (W)(v < 0 ? -v : v);
}
template<typename W> __device__ inline W magnitude(float x) { return (W)fabsf(x); }

__device__ inline int highest(int) { return 2147483647; }
__device__ inline float highest(float) { return __builtin_huge_valf(); }
__device__ inline int lowest(int) { return -2147483647 - 1; }
__device__ inline float lowest(float) { return -__builtin_huge_valf(); }

/* How the reduction of a norm accumulates T into v0 and v1, in W, exact where cv::minMaxIdx and cv::norm are: the
   elements for NORM_MINMAX, their magnitudes for NORM_INF, sums in 64 bits for integers or in double for NORM_L1
   and NORM_L2, whose CPU loops sum CV_32S squares and float elements in double too */
template<typename T, int NORM> struct NormalizeAcc;

template<typename T> struct NormalizeAcc<T, NORM_MINMAX>
{
    typedef typename NormalizeSelect<NormalizeIsFloat<T>::value, float, int>::type W;
    static __device__ void init(W& v0, W& v1) { v0 = highest(W()); v1 = lowest(W()); }
    static __device__ void add(W& v0, W& v1, T x)
    {
        const W w = (W)x;
        v0 = w < v0 ? w : v0;
        v1 = w > v1 ? w : v1;
    }
    static __device__ void merge(W& v0, W& v1, W u0, W u1)
    {
        v0 = u0 < v0 ? u0 : v0;
        v1 = u1 > v1 ? u1 : v1;
    }
};

template<typename T> struct NormalizeAcc<T, NORM_INF>
{
    typedef typename NormalizeSelect<NormalizeIsFloat<T>::value, float, unsigned>::type W;
    static __device__ void init(W& v0, W& v1) { v0 = v1 = 0; }
    static __device__ void add(W& v0, W&, T x)
    {
        const W w = magnitude<W>(x);
        v0 = w > v0 ? w : v0;
    }
    static __device__ void merge(W& v0, W&, W u0, W) { v0 = u0 > v0 ? u0 : v0; }
};

template<typename T> struct NormalizeAcc<T, NORM_L1>
{
    typedef typename NormalizeSelect<NormalizeIsFloat<T>::value, double, unsigned long long>::type W;
    static __device__ void init(W& v0, W& v1) { v0 = v1 = 0; }
    static __device__ void add(W& v0, W&, T x) { v0 += magnitude<W>(x); }
    static __device__ void merge(W& v0, W&, W u0, W) { v0 += u0; }
};

//! squares of 8- and 16-bit integers sum exactly in 64 bits
template<typename T> struct NormalizeAcc<T, NORM_L2>
{
    typedef unsigned long long W;
    static __device__ void init(W& v0, W& v1) { v0 = v1 = 0; }
    static __device__ void add(W& v0, W&, T x) { v0 += (W)((long long)x * x); }
    static __device__ void merge(W& v0, W&, W u0, W) { v0 += u0; }
};

//! CV_32S and float squares in double, with the fma of the CPU's loops
template<typename T> struct NormalizeAccL2Double
{
    typedef double W;
    static __device__ void init(W& v0, W& v1) { v0 = v1 = 0; }
    static __device__ void add(W& v0, W&, T x) { v0 = fma((double)x, (double)x, v0); }
    static __device__ void merge(W& v0, W&, W u0, W) { v0 += u0; }
};
template<> struct NormalizeAcc<int, NORM_L2> : NormalizeAccL2Double<int> {};
template<> struct NormalizeAcc<float, NORM_L2> : NormalizeAccL2Double<float> {};

// a thread folds its elements into v0 and v1, then the block folds its threads' into one partial result
template<typename T, int NORM, bool MASKED>
__device__ __forceinline__ void normalizeReduceDevice(const NormalizeArgs& a, const ThreadContext2D& ctx,
                                                      typename NormalizeAcc<T, NORM>::W* s0,
                                                      typename NormalizeAcc<T, NORM>::W* s1)
{
    typedef NormalizeAcc<T, NORM> Acc;
    typedef typename Acc::W W;
    const int n = a.n;
    W v0, v1;
    Acc::init(v0, v1);
    for (unsigned y = ctx.blockY * ctx.blockSizeY + ctx.threadY; y < (unsigned)a.rows;
         y += ctx.gridSizeY * ctx.blockSizeY)
    {
        const T* row = (const T*)(a.src + (size_t)y * a.sstep);
        const unsigned char* mrow = MASKED ? a.mask + (size_t)y * a.mstep : 0;
        for (int x = (int)(ctx.blockX * ctx.blockSizeX + ctx.threadX) * NORMALIZE_V; x < n;
             x += (int)(ctx.gridSizeX * ctx.blockSizeX) * NORMALIZE_V)
        {
            if (a.loadAligned && x + NORMALIZE_V <= n)
            {
                const NormalizeVec<T> s = *(const NormalizeVec<T>*)(row + x);
                NormalizeVec<unsigned char> m;
                if (MASKED)
                    m = *(const NormalizeVec<unsigned char>*)(mrow + x);
#pragma unroll
                for (int i = 0; i < NORMALIZE_V; i++)
                    if (!MASKED || m.v[i])
                        Acc::add(v0, v1, s.v[i]);
            }
            else
                for (int i = x; i < x + NORMALIZE_V && i < n; i++)
                    if (!MASKED || mrow[i])
                        Acc::add(v0, v1, row[i]);
        }
    }
    const unsigned tid = ctx.threadY * ctx.blockSizeX + ctx.threadX, count = ctx.blockSizeX * ctx.blockSizeY;
    s0[tid] = v0;
    s1[tid] = v1;
    __syncthreads();
    for (unsigned k = count / 2; k > 0; k /= 2)
    {
        if (tid < k)
            Acc::merge(s0[tid], s1[tid], s0[tid + k], s1[tid + k]);
        __syncthreads();
    }
    if (tid == 0)
    {
        NormalizePartial& p = a.partial[ctx.blockY * ctx.gridSizeX + ctx.blockX];
        p.v[0] = (double)s0[0];
        p.v[1] = (double)s1[0];
    }
}

template<typename T, int NORM, bool MASKED>
__global__ void normalizeReduceKernel(NormalizeArgs a)
{
    typedef typename NormalizeAcc<T, NORM>::W W;
    __shared__ W s0[BLOCK_X * BLOCK_Y], s1[BLOCK_X * BLOCK_Y];
    normalizeReduceDevice<T, NORM, MASKED>(a, currentThreadContext2D(), s0, s1);
}

// the scale and shift of cv::normalize, in its order of double operations, never contracted into fmas
__device__ inline void normalizeScale(const NormalizeArgs& a, double v0, double v1, NormalizeParams& p)
{
#pragma clang fp contract(off)
    double scale, shift = 0;
    if (a.normType == NORM_MINMAX)
    {
        const double smin = v0 <= v1 ? v0 : 0, smax = v0 <= v1 ? v1 : 0;   // no element: cv::minMaxIdx gives 0, 0
        const double dmin = a.a > a.b ? a.b : a.a, dmax = a.a < a.b ? a.b : a.a;
        scale = (dmax - dmin) * (smax - smin > NORMALIZE_EPSILON ? 1. / (smax - smin) : 0);
        if (a.dstIsFloat)
        {
            scale = (float)scale;
            shift = (float)dmin - (float)(smin * scale);
        }
        else
            shift = dmin - smin * scale;
    }
    else
    {
        const double norm = a.normType == NORM_L2 ? sqrt(v0) : v0;
        scale = norm > NORMALIZE_EPSILON ? a.a / norm : 0.;
    }
    p.scale = scale;
    p.shift = shift;
    p.fscale = (float)scale;
    p.fshift = (float)shift;
    p.noScale = fabs(scale - 1) < NORMALIZE_EPSILON && fabs(shift) < NORMALIZE_EPSILON;
}

// one block folds the partial results of the reduction, in double, and leaves the parameters of the conversion
__device__ __forceinline__ void normalizeFinalizeDevice(const NormalizeArgs& a, const ThreadContext2D& ctx,
                                                        double* s0, double* s1)
{
    const bool minmax = a.normType == NORM_MINMAX, sum = a.normType == NORM_L1 || a.normType == NORM_L2;
    const unsigned tid = ctx.threadY * ctx.blockSizeX + ctx.threadX, count = ctx.blockSizeX * ctx.blockSizeY;
    double v0 = minmax ? __builtin_huge_val() : 0, v1 = minmax ? -__builtin_huge_val() : 0;
    for (int i = (int)tid; i < a.partials; i += (int)count)
    {
        const NormalizePartial p = a.partial[i];
        if (minmax)
        {
            v0 = p.v[0] < v0 ? p.v[0] : v0;
            v1 = p.v[1] > v1 ? p.v[1] : v1;
        }
        else
            v0 = sum ? v0 + p.v[0] : (p.v[0] > v0 ? p.v[0] : v0);
    }
    s0[tid] = v0;
    s1[tid] = v1;
    __syncthreads();
    for (unsigned k = count / 2; k > 0; k /= 2)
    {
        if (tid < k)
        {
            if (minmax)
            {
                s0[tid] = s0[tid + k] < s0[tid] ? s0[tid + k] : s0[tid];
                s1[tid] = s1[tid + k] > s1[tid] ? s1[tid + k] : s1[tid];
            }
            else
                s0[tid] = sum ? s0[tid] + s0[tid + k] : (s0[tid + k] > s0[tid] ? s0[tid + k] : s0[tid]);
        }
        __syncthreads();
    }
    if (tid == 0)
        normalizeScale(a, s0[0], s1[0], *a.params);
}

__global__ void normalizeFinalizeKernel(NormalizeArgs a)
{
    __shared__ double s0[BLOCK_X * BLOCK_Y], s1[BLOCK_X * BLOCK_Y];
    normalizeFinalizeDevice(a, currentThreadContext2D(), s0, s1);
}

//! one element as Mat::convertTo computes it: an fma in float, or in double from CV_32S to CV_32S
template<typename T, typename D>
__device__ inline D normalizeConvert(T x, const NormalizeParams& p)
{
    if (!NormalizeIsFloat<T>::value && !NormalizeIsFloat<D>::value && sizeof(T) == 4 && sizeof(D) == 4)
    {
        if (p.noScale)
            return (D)x;
        const double r = rint(fma((double)x, p.scale, p.shift));
        return r >= -2147483648.0 && r <= 2147483647.0 ? (D)r : (D)INT_INDEFINITE;
    }
    return saturate<D>(p.noScale ? (float)x : fmaf((float)x, p.fscale, p.fshift));
}

template<typename T, typename D, bool MASKED>
__device__ __forceinline__ void normalizeConvertDevice(const NormalizeArgs& a, const ThreadContext2D& ctx)
{
    const NormalizeParams p = *a.params;
    const int n = a.n, x = (int)(ctx.blockX * ctx.blockSizeX + ctx.threadX) * NORMALIZE_V;
    if (x >= n)
        return;
    const bool vec = a.loadAligned && a.storeAligned && x + NORMALIZE_V <= n;
    for (unsigned y = ctx.blockY * ctx.blockSizeY + ctx.threadY; y < (unsigned)a.rows;
         y += ctx.gridSizeY * ctx.blockSizeY)
    {
        const T* row = (const T*)(a.src + (size_t)y * a.sstep);
        const unsigned char* mrow = MASKED ? a.mask + (size_t)y * a.mstep : 0;
        D* out = (D*)(a.dst + (size_t)y * a.dstep);
        if (vec)
        {
            const NormalizeVec<T> s = *(const NormalizeVec<T>*)(row + x);
            NormalizeVec<D> d;
            NormalizeVec<unsigned char> m;
            if (MASKED)
            {
                m = *(const NormalizeVec<unsigned char>*)(mrow + x);
                if (!a.clearUnmasked)
                    d = *(const NormalizeVec<D>*)(out + x);
            }
#pragma unroll
            for (int i = 0; i < NORMALIZE_V; i++)
                d.v[i] = !MASKED || m.v[i] ? normalizeConvert<T, D>(s.v[i], p) : a.clearUnmasked ? (D)0 : d.v[i];
            *(NormalizeVec<D>*)(out + x) = d;
        }
        else
            for (int i = x; i < x + NORMALIZE_V && i < n; i++)
            {
                if (!MASKED || mrow[i])
                    out[i] = normalizeConvert<T, D>(row[i], p);
                else if (a.clearUnmasked)
                    out[i] = (D)0;
            }
    }
}

template<typename T, typename D, bool MASKED>
__global__ void normalizeConvertKernel(NormalizeArgs a)
{
    normalizeConvertDevice<T, D, MASKED>(a, currentThreadContext2D());
}

#endif // !CV_ACCEL_GPU_JIT_HOST

#ifdef CV_ACCEL_GPU_JIT_HOST
//! the element type of @p depth as the kernels' name expressions spell it
inline const char* normalizeTypeName(int depth)
{
    switch (depth)
    {
    case CV_8U: return "unsigned char";
    case CV_8S: return "signed char";
    case CV_16U: return "unsigned short";
    case CV_16S: return "short";
    case CV_32S: return "int";
    default: return "float";
    }
}

inline std::string normalizeReduceName(int sdepth, int normType, bool masked)
{
    return "&" + jitQualified(format("normalizeReduceKernel<%s, %d, %s >", normalizeTypeName(sdepth), normType,
                                     masked ? "true" : "false"));
}

inline std::string normalizeFinalizeName()
{
    return "&" + jitQualified("normalizeFinalizeKernel");
}

inline std::string normalizeConvertName(int sdepth, int ddepth, bool masked)
{
    return "&" + jitQualified(format("normalizeConvertKernel<%s, %s, %s >", normalizeTypeName(sdepth),
                                     normalizeTypeName(ddepth), masked ? "true" : "false"));
}

const int NORMALIZE_DEPTHS[] = { CV_8U, CV_8S, CV_16U, CV_16S, CV_32S, CV_32F };
const int NORMALIZE_NORMS[] = { NORM_INF, NORM_L1, NORM_L2, NORM_MINMAX };
#endif

#ifndef CV_ACCEL_GPU_JIT_DEVICE

//! launches @p kernel (in AOT builds) or the instance named @p name (JIT) on @p g x @p b
inline CV_GPU(Error_t) normalizeLaunch(const void* kernel, const std::string& name, dim3 g, dim3 b,
                                       NormalizeArgs& a, CV_GPU(Stream_t) s, JitCache* jit)
{
    void* args[] = { &a };
#ifdef CV_ACCEL_GPU_JIT_HOST
    (void)kernel;
    return jitLaunch(jit, "normalize", name, g, b, args, s);
#else
    (void)name;
    (void)jit;
    return CV_GPU(LaunchKernel)(kernel, g, b, args, 0, s);
#endif
}

// the kernels of one call: each (sdepth, ddepth, norm, mask) needs its own reduction and conversion
template<typename T, typename D, int NORM, bool MASKED>
CV_GPU(Error_t) normalizeRun(NormalizeArgs& a, int sdepth, int ddepth, dim3 reduceGrid, CV_GPU(Stream_t) s,
                             JitCache* jit)
{
#ifdef CV_ACCEL_GPU_JIT_HOST
    const void* reduce = 0;
    const void* finalize = 0;
    const void* convert = 0;
    const std::string reduceName = normalizeReduceName(sdepth, NORM, MASKED), finalizeName = normalizeFinalizeName(),
                      convertName = normalizeConvertName(sdepth, ddepth, MASKED);
#else
    const void* reduce = (const void*)normalizeReduceKernel<T, NORM, MASKED>;
    const void* finalize = (const void*)normalizeFinalizeKernel;
    const void* convert = (const void*)normalizeConvertKernel<T, D, MASKED>;
    const std::string reduceName, finalizeName, convertName;
    (void)sdepth;
    (void)ddepth;
#endif
    const dim3 b(BLOCK_X, BLOCK_Y);
    CV_GPU(Error_t) r = normalizeLaunch(reduce, reduceName, reduceGrid, b, a, s, jit);
    if (r == CV_GPU(Success))
        r = normalizeLaunch(finalize, finalizeName, dim3(1), b, a, s, jit);
    if (r == CV_GPU(Success))
        r = normalizeLaunch(convert, convertName, grid(a.rows, a.n, BLOCK_X * NORMALIZE_V, BLOCK_Y), b, a, s, jit);
    return r;
}

template<typename T, typename D>
CV_GPU(Error_t) normalizeByNorm(NormalizeArgs& a, int sdepth, int ddepth, bool masked, dim3 g, CV_GPU(Stream_t) s,
                                JitCache* jit)
{
    switch (a.normType * 2 + masked)
    {
    case NORM_INF * 2: return normalizeRun<T, D, NORM_INF, false>(a, sdepth, ddepth, g, s, jit);
    case NORM_INF * 2 + 1: return normalizeRun<T, D, NORM_INF, true>(a, sdepth, ddepth, g, s, jit);
    case NORM_L1 * 2: return normalizeRun<T, D, NORM_L1, false>(a, sdepth, ddepth, g, s, jit);
    case NORM_L1 * 2 + 1: return normalizeRun<T, D, NORM_L1, true>(a, sdepth, ddepth, g, s, jit);
    case NORM_L2 * 2: return normalizeRun<T, D, NORM_L2, false>(a, sdepth, ddepth, g, s, jit);
    case NORM_L2 * 2 + 1: return normalizeRun<T, D, NORM_L2, true>(a, sdepth, ddepth, g, s, jit);
    case NORM_MINMAX * 2: return normalizeRun<T, D, NORM_MINMAX, false>(a, sdepth, ddepth, g, s, jit);
    case NORM_MINMAX * 2 + 1: return normalizeRun<T, D, NORM_MINMAX, true>(a, sdepth, ddepth, g, s, jit);
    default: return CV_GPU(ErrorInvalidValue);
    }
}

template<typename T>
CV_GPU(Error_t) normalizeToDepth(NormalizeArgs& a, int sdepth, int ddepth, bool masked, dim3 g, CV_GPU(Stream_t) s,
                                 JitCache* jit)
{
    switch (ddepth)
    {
    case CV_8U: return normalizeByNorm<T, unsigned char>(a, sdepth, ddepth, masked, g, s, jit);
    case CV_8S: return normalizeByNorm<T, signed char>(a, sdepth, ddepth, masked, g, s, jit);
    case CV_16U: return normalizeByNorm<T, unsigned short>(a, sdepth, ddepth, masked, g, s, jit);
    case CV_16S: return normalizeByNorm<T, short>(a, sdepth, ddepth, masked, g, s, jit);
    case CV_32S: return normalizeByNorm<T, int>(a, sdepth, ddepth, masked, g, s, jit);
    case CV_32F: return normalizeByNorm<T, float>(a, sdepth, ddepth, masked, g, s, jit);
    default: return CV_GPU(ErrorInvalidValue);
    }
}

#endif // !CV_ACCEL_GPU_JIT_DEVICE

#ifdef CV_ACCEL_GPU_JIT_HOST
//! the instances of the source depth and masking of @p instance, compiled together on first use: the reductions of
//! every norm, the fold and the conversions to every depth, as a compilation costs a fixed ~180 ms with hiprtc
inline void normalizeJitInstances(const std::string& instance, std::vector<std::string>& names)
{
    for (int sdepth : NORMALIZE_DEPTHS)
        for (bool masked : { false, true })
        {
            std::vector<std::string> group;
            for (int norm : NORMALIZE_NORMS)
                group.push_back(normalizeReduceName(sdepth, norm, masked));
            for (int ddepth : NORMALIZE_DEPTHS)
                group.push_back(normalizeConvertName(sdepth, ddepth, masked));
            for (const std::string& name : group)
                if (name == instance)
                {
                    names.insert(names.end(), group.begin(), group.end());
                    names.push_back(normalizeFinalizeName());
                    return;
                }
        }
    if (instance == normalizeFinalizeName())
        names.push_back(instance);
}
#endif

} // namespace

#ifndef CV_ACCEL_GPU_JIT_DEVICE
size_t normalizeWorkspaceSize()
{
    return sizeof(NormalizePartial) * NORMALIZE_BLOCKS_X * NORMALIZE_BLOCKS_Y + sizeof(NormalizeParams);
}

CV_GPU(Error_t) normalize(const unsigned char* src, size_t sstep, int rows, int cols, int sdepth, int cn,
                          unsigned char* dst, size_t dstep, int ddepth, const unsigned char* mask, size_t mstep,
                          bool clearUnmasked, int normType, double a, double b, void* workspace,
                          CV_GPU(Stream_t) s, JitCache* jit)
{
    if (rows <= 0 || cols <= 0)
        return CV_GPU(Success);
    NormalizeArgs args;
    args.src = src;
    args.sstep = sstep;
    args.mask = mask;
    args.mstep = mstep;
    args.dst = dst;
    args.dstep = dstep;
    args.rows = rows;
    args.n = cols * cn;
    // the kernels' depths are of 1, 2 or 4 bytes: CV_8U and CV_8S, CV_16U and CV_16S, CV_32S and CV_32F
    const size_t vs = NORMALIZE_V * ((size_t)1 << (sdepth / 2)), vd = NORMALIZE_V * ((size_t)1 << (ddepth / 2));
    args.loadAligned = aligned(src, sstep, src, sstep, vs) && (!mask || aligned(mask, mstep, mask, mstep, NORMALIZE_V));
    args.storeAligned = aligned(dst, dstep, dst, dstep, vd);
    args.clearUnmasked = clearUnmasked;
    args.normType = normType;
    args.dstIsFloat = ddepth == CV_32F;
    args.a = a;
    args.b = b;
    args.partial = (NormalizePartial*)workspace;
    args.params = (NormalizeParams*)(args.partial + NORMALIZE_BLOCKS_X * NORMALIZE_BLOCKS_Y);
    const long long gx = blocksFor(args.n, BLOCK_X * NORMALIZE_V), gy = blocksFor(rows, BLOCK_Y);
    const dim3 g((unsigned)(gx < NORMALIZE_BLOCKS_X ? gx : NORMALIZE_BLOCKS_X),
                 (unsigned)(gy < NORMALIZE_BLOCKS_Y ? gy : NORMALIZE_BLOCKS_Y));
    args.partials = (int)(g.x * g.y);
    switch (sdepth)
    {
    case CV_8U: return normalizeToDepth<unsigned char>(args, sdepth, ddepth, mask != 0, g, s, jit);
    case CV_8S: return normalizeToDepth<signed char>(args, sdepth, ddepth, mask != 0, g, s, jit);
    case CV_16U: return normalizeToDepth<unsigned short>(args, sdepth, ddepth, mask != 0, g, s, jit);
    case CV_16S: return normalizeToDepth<short>(args, sdepth, ddepth, mask != 0, g, s, jit);
    case CV_32S: return normalizeToDepth<int>(args, sdepth, ddepth, mask != 0, g, s, jit);
    case CV_32F: return normalizeToDepth<float>(args, sdepth, ddepth, mask != 0, g, s, jit);
    default: return CV_GPU(ErrorInvalidValue);
    }
}

#endif // !CV_ACCEL_GPU_JIT_DEVICE

}}}} // namespace cv::accel::CV_GPU_NS::kernels

#endif // OPENCV_NON_CPU_HAL_GPU_CORE_NORMALIZE_KERNELS_HPP
