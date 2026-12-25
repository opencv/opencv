// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html

#include "precomp.hpp"
#include "rand_fast.hpp"

namespace cv {

// dst points to n elements of the given depth (channels already folded into n).
// dist is RNG::UNIFORM or RNG::NORMAL; a, b are low/high or mean/stddev.
typedef void (*FillFastFunc)(unsigned* state, void* dst, size_t n, int depth, int dist, double a, double b);

CV_CPU_OPTIMIZATION_NAMESPACE_BEGIN

FillFastFunc getFillFastFunc();

#ifndef CV_CPU_OPTIMIZATION_DECLARATIONS_ONLY

// The float code below must round exactly like the scalar reference on every target, so it uses
// only IEEE add, mul, sqrt, min and conversions. Every a * b + c is a separate multiply and add and
// must never be contracted into a fused multiply-add, which would round differently.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize ("fp-contract=off")
#endif
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
// MSVC before 2022 contracts under the default /fp:precise, intrinsics included.
#if defined(_MSC_VER) && !defined(__clang__)
#pragma fp_contract(off)
#endif

using namespace rngfast;

#if CV_SIMD && !(defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
#define CV_RNGFAST_SIMD 1
#else
#define CV_RNGFAST_SIMD 0
#endif
// Scalable vectors cannot be array elements, so RVV has its own kernels.
#define CV_RNGFAST_RVV (CV_RVV && CV_SIMD_SCALABLE)

// ---------------------------------------------------------------------------------------------
// Scalar reference of the element transforms. The vector kernels compute the same values.
// ---------------------------------------------------------------------------------------------

static inline float bitsToFloat(unsigned u) { float f; std::memcpy(&f, &u, sizeof(f)); return f; }
static inline unsigned floatToBits(float f) { unsigned u; std::memcpy(&u, &f, sizeof(u)); return u; }

static const unsigned LOG_BIAS = 0x3F3504F3u;                 // bits of sqrt(0.5)
static const unsigned LOG_BIAS_E = LOG_BIAS + (24u << 23);     // also folds the -24 of ln(u / 2^24)
static const float LN2 = 0.693147180559945f;
static const float HALF_PI_2M32 = 1.5707963267948966f * (1.f / 4294967296.f);   // (pi/2) * 2^-32

// ln(x) - 24 ln 2 for a float x in [1, 2^24] (an integer converted to float).
static inline float logScalar(float x)
{
    const int i = (int)(floatToBits(x) - LOG_BIAS_E);
    const float e = (float)(i >> 23);
    const float t = bitsToFloat(((unsigned)i & 0x007FFFFFu) + LOG_BIAS) - 1.f;
    float p = -1.0224164155583605E-1f;
    p = p * t + 1.6141166690071112E-1f;
    p = p * t - 1.7166913146024226E-1f;
    p = p * t + 1.9910239593369033E-1f;
    p = p * t - 2.4980573693407318E-1f;
    p = p * t + 3.3334690974340320E-1f;
    const float z = t * t;
    const float tz = t * z;
    float y = tz * p;
    y = z * -0.5f + y;
    y = t + y;
    return e * LN2 + y;
}

// Box-Muller on two words; cosOut/sinOut are the two normals scaled by sigma and shifted by mean.
// The standard normal radius * sin/cos is formed first and sigma applied afterwards. For a stddev
// above HALF_SCALE_SIGMA the caller passes sigma and mean halved and post = 2, so z * sigma cannot
// overflow before the mean is added; the halving and the final doubling are exact, so the result
// is the one an unbounded float would give.
// The angle is the whole word wv read as a fraction of a turn, rounded to the nearest quadrant q;
// the remainder is a signed offset in [-pi/4, pi/4) for the sin/cos polynomials.
static const float HALF_SCALE_SIGMA = 1e30f;

static inline void normalPairScalar(unsigned wu, unsigned wv, float sigma, float mean, float post,
                                    float& cosOut, float& sinOut)
{
    const float k1 = (float)((int)(wu >> 8) + 1);
    const float r = std::sqrt(logScalar(k1) * -2.f);

    const unsigned v = wv + 0x20000000u;
    const float y = (float)(int)((v << 2) ^ 0x80000000u) * HALF_PI_2M32;
    const float z = y * y;
    float sp = -1.9515295891E-4f * z + 8.3321608736E-3f;
    sp = sp * z - 1.6666654611E-1f;
    const float yz = y * z;
    const float sv = yz * sp + y;
    const float cp = -1.3652449768105442E-3f * z + 4.1661278600789275E-2f;
    const float zz = z * z;
    const float h = z * -0.5f + 1.f;
    const float cs = zz * cp + h;

    const bool swap = (v & 0x40000000u) != 0;
    const unsigned cb = floatToBits(swap ? sv : cs) ^ ((v ^ (v << 1)) & 0x80000000u);
    const unsigned sb = floatToBits(swap ? cs : sv) ^ (v & 0x80000000u);
    cosOut = (bitsToFloat(cb) * r * sigma + mean) * post;
    sinOut = (bitsToFloat(sb) * r * sigma + mean) * post;
}

// ---------------------------------------------------------------------------------------------
// Element policies. Each one describes how a depth/distribution turns stream words into values:
//   E       elements per stream word
//   UNIT    words consumed by one bulk step (a multiple of 16 so whole steps are used)
//   scalar  converts cnt elements starting at word w0 of a 32-word buffer
//   bulk    converts `units` bulk steps straight from the lane state
// ---------------------------------------------------------------------------------------------

#if CV_RNGFAST_SIMD

static const int VL = VTraits<v_uint32>::max_nlanes;
static const int G = LANES / VL;
static_assert(LANES % VL == 0, "RNGFast needs 4, 8 or 16 lanes per vector");

struct Gen
{
    v_uint32 a[G], b[G], c[G], d, one;
    explicit Gen(const unsigned* st)
    {
        for (int g = 0; g < G; g++)
        {
            a[g] = vx_load(st + OFF_A + g * VL);
            b[g] = vx_load(st + OFF_B + g * VL);
            c[g] = vx_load(st + OFF_C + g * VL);
        }
        d = vx_setall_u32(st[OFF_CNT]);
        one = vx_setall_u32(1);
    }
    void save(unsigned* st) const
    {
        for (int g = 0; g < G; g++)
        {
            v_store(st + OFF_A + g * VL, a[g]);
            v_store(st + OFF_B + g * VL, b[g]);
            v_store(st + OFF_C + g * VL, c[g]);
        }
        st[OFF_CNT] = v_get0(d);
    }
    // One step of all 16 lanes: out[g] holds lanes g*VL .. g*VL+VL-1.
    inline void step(v_uint32* out)
    {
        for (int g = 0; g < G; g++)
        {
            v_uint32 t = v_add(v_add(a[g], b[g]), d);
            a[g] = v_xor(b[g], v_shr<9>(b[g]));
            b[g] = v_add(c[g], v_shl<3>(c[g]));
            c[g] = v_add(v_or(v_shl<21>(c[g]), v_shr<11>(c[g])), t);
            out[g] = t;
        }
        d = v_add(d, one);
    }
};

// Correctly rounded square root. The 32-bit NEON v_sqrt is a reciprocal-estimate iteration that is not.
#if CV_NEON && !CV_SIMD128_64F
static inline v_float32 sqrtV(const v_float32& a)
{
    float A[VL];
    v_store(A, a);
    for (int i = 0; i < VL; i++)
        A[i] = std::sqrt(A[i]);
    return vx_load(A);
}
#else
static inline v_float32 sqrtV(const v_float32& a) { return v_sqrt(a); }
#endif

// Vector twin of logScalar.
static inline v_float32 logVec(const v_float32& x)
{
    const v_int32 i = v_sub(v_reinterpret_as_s32(x), vx_setall_s32((int)LOG_BIAS_E));
    const v_float32 e = v_cvt_f32(v_shr<23>(i));
    const v_float32 t = v_sub(v_reinterpret_as_f32(v_add(v_and(i, vx_setall_s32(0x007FFFFF)), vx_setall_s32((int)LOG_BIAS))),
                              vx_setall_f32(1.f));
    v_float32 p = vx_setall_f32(-1.0224164155583605E-1f);
    p = v_add(v_mul(p, t), vx_setall_f32(1.6141166690071112E-1f));
    p = v_add(v_mul(p, t), vx_setall_f32(-1.7166913146024226E-1f));
    p = v_add(v_mul(p, t), vx_setall_f32(1.9910239593369033E-1f));
    p = v_add(v_mul(p, t), vx_setall_f32(-2.4980573693407318E-1f));
    p = v_add(v_mul(p, t), vx_setall_f32(3.3334690974340320E-1f));
    const v_float32 z = v_mul(t, t);
    v_float32 y = v_mul(v_mul(t, z), p);
    y = v_add(v_mul(z, vx_setall_f32(-0.5f)), y);
    y = v_add(t, y);
    return v_add(v_mul(e, vx_setall_f32(LN2)), y);
}

#elif CV_RNGFAST_RVV

// A register group of LMUL=4 holds all 16 lanes for every VLEN >= 128, so the kernels run with
// vl = LANES and keep the lane layout of the fixed-width targets.
static inline vuint32m4_t rvvStep(vuint32m4_t& a, vuint32m4_t& b, vuint32m4_t& c, unsigned& cnt)
{
    const size_t vl = LANES;
    const vuint32m4_t t = __riscv_vadd_vx_u32m4(__riscv_vadd_vv_u32m4(a, b, vl), cnt++, vl);
    a = __riscv_vxor_vv_u32m4(b, __riscv_vsrl_vx_u32m4(b, 9, vl), vl);
    b = __riscv_vadd_vv_u32m4(c, __riscv_vsll_vx_u32m4(c, 3, vl), vl);
    c = __riscv_vor_vv_u32m4(__riscv_vsll_vx_u32m4(c, 21, vl), __riscv_vsrl_vx_u32m4(c, 11, vl), vl);
    c = __riscv_vadd_vv_u32m4(c, t, vl);
    return t;
}

// The functions that keep vectors in registers are not inlined: a frame with scalable spill slots
// must not be one that an exception unwinds through.
// Passes the words of `steps` consecutive steps to sink, one step at a time.
template<class Sink> __attribute__((noinline)) static void rvvSteps(unsigned* st, size_t steps, Sink sink)
{
    vuint32m4_t a = __riscv_vle32_v_u32m4(st + OFF_A, LANES);
    vuint32m4_t b = __riscv_vle32_v_u32m4(st + OFF_B, LANES);
    vuint32m4_t c = __riscv_vle32_v_u32m4(st + OFF_C, LANES);
    unsigned cnt = st[OFF_CNT];
    for (size_t s = 0; s < steps; s++)
        sink(rvvStep(a, b, c, cnt));
    __riscv_vse32_v_u32m4(st + OFF_A, a, LANES);
    __riscv_vse32_v_u32m4(st + OFF_B, b, LANES);
    __riscv_vse32_v_u32m4(st + OFF_C, c, LANES);
    st[OFF_CNT] = cnt;
}

// Vector twin of logScalar.
static inline vfloat32m4_t logRvv(const vfloat32m4_t& x)
{
    const size_t vl = LANES;
    const vint32m4_t i = __riscv_vsub_vx_i32m4(__riscv_vreinterpret_v_f32m4_i32m4(x), (int)LOG_BIAS_E, vl);
    const vfloat32m4_t e = __riscv_vfcvt_f_x_v_f32m4(__riscv_vsra_vx_i32m4(i, 23, vl), vl);
    const vint32m4_t m = __riscv_vadd_vx_i32m4(__riscv_vand_vx_i32m4(i, 0x007FFFFF, vl), (int)LOG_BIAS, vl);
    const vfloat32m4_t t = __riscv_vfsub_vf_f32m4(__riscv_vreinterpret_v_i32m4_f32m4(m), 1.f, vl);
    vfloat32m4_t p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vf_f32m4(t, -1.0224164155583605E-1f, vl), 1.6141166690071112E-1f, vl);
    p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(p, t, vl), -1.7166913146024226E-1f, vl);
    p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(p, t, vl), 1.9910239593369033E-1f, vl);
    p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(p, t, vl), -2.4980573693407318E-1f, vl);
    p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(p, t, vl), 3.3334690974340320E-1f, vl);
    const vfloat32m4_t z = __riscv_vfmul_vv_f32m4(t, t, vl);
    vfloat32m4_t y = __riscv_vfmul_vv_f32m4(__riscv_vfmul_vv_f32m4(t, z, vl), p, vl);
    y = __riscv_vfadd_vv_f32m4(__riscv_vfmul_vf_f32m4(z, -0.5f, vl), y, vl);
    y = __riscv_vfadd_vv_f32m4(t, y, vl);
    return __riscv_vfadd_vv_f32m4(__riscv_vfmul_vf_f32m4(e, LN2, vl), y, vl);
}


// Vector twin of normalPairScalar over `blocks` pairs of steps.
__attribute__((noinline)) static void rvvNormal(unsigned* st, float* dst, size_t blocks, float sigma, float mean, float post)
{
    const size_t vl = LANES;
    vuint32m4_t a = __riscv_vle32_v_u32m4(st + OFF_A, vl);
    vuint32m4_t b = __riscv_vle32_v_u32m4(st + OFF_B, vl);
    vuint32m4_t c = __riscv_vle32_v_u32m4(st + OFF_C, vl);
    unsigned cnt = st[OFF_CNT];
    for (size_t blk = 0; blk < blocks; blk++, dst += 2 * LANES)
    {
        const vuint32m4_t wu = rvvStep(a, b, c, cnt);
        const vint32m4_t iu = __riscv_vreinterpret_v_u32m4_i32m4(__riscv_vsrl_vx_u32m4(wu, 8, vl));
        const vfloat32m4_t k1 = __riscv_vfcvt_f_x_v_f32m4(__riscv_vadd_vx_i32m4(iu, 1, vl), vl);
        const vfloat32m4_t r = __riscv_vfsqrt_v_f32m4(__riscv_vfmul_vf_f32m4(logRvv(k1), -2.f, vl), vl);

        const vuint32m4_t v = __riscv_vadd_vx_u32m4(rvvStep(a, b, c, cnt), 0x20000000u, vl);
        const vuint32m4_t v1 = __riscv_vsll_vx_u32m4(v, 1, vl);
        const vuint32m4_t iy = __riscv_vxor_vx_u32m4(__riscv_vsll_vx_u32m4(v, 2, vl), 0x80000000u, vl);
        const vfloat32m4_t y = __riscv_vfmul_vf_f32m4(
            __riscv_vfcvt_f_x_v_f32m4(__riscv_vreinterpret_v_u32m4_i32m4(iy), vl), HALF_PI_2M32, vl);
        const vfloat32m4_t z = __riscv_vfmul_vv_f32m4(y, y, vl);
        vfloat32m4_t sp = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vf_f32m4(z, -1.9515295891E-4f, vl), 8.3321608736E-3f, vl);
        sp = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(sp, z, vl), -1.6666654611E-1f, vl);
        const vfloat32m4_t sv = __riscv_vfadd_vv_f32m4(__riscv_vfmul_vv_f32m4(__riscv_vfmul_vv_f32m4(y, z, vl), sp, vl), y, vl);
        const vfloat32m4_t cp = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vf_f32m4(z, -1.3652449768105442E-3f, vl), 4.1661278600789275E-2f, vl);
        const vfloat32m4_t h = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vf_f32m4(z, -0.5f, vl), 1.f, vl);
        const vfloat32m4_t cs = __riscv_vfadd_vv_f32m4(__riscv_vfmul_vv_f32m4(__riscv_vfmul_vv_f32m4(z, z, vl), cp, vl), h, vl);

        const vbool8_t swap = __riscv_vmslt_vx_i32m4_b8(__riscv_vreinterpret_v_u32m4_i32m4(v1), 0, vl);
        const vuint32m4_t cbase = __riscv_vreinterpret_v_f32m4_u32m4(__riscv_vmerge_vvm_f32m4(cs, sv, swap, vl));
        const vuint32m4_t sbase = __riscv_vreinterpret_v_f32m4_u32m4(__riscv_vmerge_vvm_f32m4(sv, cs, swap, vl));
        const vuint32m4_t csign = __riscv_vand_vx_u32m4(__riscv_vxor_vv_u32m4(v, v1, vl), 0x80000000u, vl);
        vfloat32m4_t nc = __riscv_vreinterpret_v_u32m4_f32m4(__riscv_vxor_vv_u32m4(cbase, csign, vl));
        vfloat32m4_t ns = __riscv_vreinterpret_v_u32m4_f32m4(
            __riscv_vxor_vv_u32m4(sbase, __riscv_vand_vx_u32m4(v, 0x80000000u, vl), vl));
        nc = __riscv_vfmul_vf_f32m4(__riscv_vfmul_vv_f32m4(nc, r, vl), sigma, vl);
        ns = __riscv_vfmul_vf_f32m4(__riscv_vfmul_vv_f32m4(ns, r, vl), sigma, vl);
        __riscv_vse32_v_f32m4(dst, __riscv_vfmul_vf_f32m4(__riscv_vfadd_vf_f32m4(nc, mean, vl), post, vl), vl);
        __riscv_vse32_v_f32m4(dst + LANES, __riscv_vfmul_vf_f32m4(__riscv_vfadd_vf_f32m4(ns, mean, vl), post, vl), vl);
    }
    __riscv_vse32_v_u32m4(st + OFF_A, a, vl);
    __riscv_vse32_v_u32m4(st + OFF_B, b, vl);
    __riscv_vse32_v_u32m4(st + OFF_C, c, vl);
    st[OFF_CNT] = cnt;
}

#endif // CV_RNGFAST_SIMD

// Writes `steps` consecutive steps (16 words each) of the stream to out.
static void genSteps(unsigned* st, unsigned* out, int steps)
{
#if CV_RNGFAST_SIMD
    Gen gen(st);
    v_uint32 w[G];
    for (int s = 0; s < steps; s++)
    {
        gen.step(w);
        for (int g = 0; g < G; g++)
            v_store(out + s * LANES + g * VL, w[g]);
    }
    gen.save(st);
    vx_cleanup();
#elif CV_RNGFAST_RVV
    rvvSteps(st, (size_t)steps, [&out](vuint32m4_t w)
    {
        __riscv_vse32_v_u32m4(out, w, LANES);
        out += LANES;
    });
#else
    for (int s = 0; s < steps; s++)
        stepScalar(st, out + s * LANES);
#endif
}

static inline void genBuf(unsigned* st) { genSteps(st, st + OFF_BUF, 2); }

// Bulk through the scalar converter, for policies without a vector kernel.
template<class K> static void bulkViaBuffer(unsigned* st, typename K::T* dst, size_t units, const K& k)
{
    const size_t perUnit = (size_t)K::UNIT * K::E;
    const size_t batch = 8;
    unsigned tmp[batch * K::UNIT];
    while (units)
    {
        const size_t m = std::min(units, batch);
        genSteps(st, tmp, (int)m * (K::UNIT / LANES));
        k.scalar(tmp, 0, m * perUnit, dst);
        dst += m * perUnit;
        units -= m;
    }
}

struct UniformF32
{
    typedef float T;
    enum { E = 1, UNIT = LANES };
    float lo, scale, hiPrev;
    // Smallest float >= x. Rounding both bounds up keeps every output in [a, b): lo >= a, and the
    // largest output, the float just below hi, is below b.
    static float ceilToFloat(double x)
    {
        const float f = (float)x;
        return (double)f < x ? std::nextafter(f, std::numeric_limits<float>::infinity()) : f;
    }
    UniformF32(double a, double b)
    {
        lo = ceilToFloat(a);
        const float hi = ceilToFloat(b);
        CV_CheckLT(lo, hi, "RNGFast uniform: the range must be non-empty in float precision");
        const float range = hi - lo;
        CV_Check(range, range <= FLT_MAX, "RNGFast uniform: b - a overflows float");
        scale = range * (1.f / 16777216.f);
        hiPrev = std::nextafter(hi, -std::numeric_limits<float>::infinity());
    }
    static inline float conv(unsigned w, float lo, float scale, float hiPrev)
    {
        const float x = (float)(int)(w >> 8) * scale + lo;
        return x < hiPrev ? x : hiPrev;
    }
    void scalar(const unsigned* buf, int w0, size_t cnt, float* dst) const
    {
        for (size_t j = 0; j < cnt; j++)
            dst[j] = conv(buf[w0 + j], lo, scale, hiPrev);
    }
    void bulk(unsigned* st, float* dst, size_t steps) const
    {
#if CV_RNGFAST_SIMD
        Gen gen(st);
        const v_float32 vlo = vx_setall_f32(lo), vsc = vx_setall_f32(scale), vhi = vx_setall_f32(hiPrev);
        v_uint32 w[G];
        for (size_t s = 0; s < steps; s++, dst += LANES)
        {
            gen.step(w);
            for (int g = 0; g < G; g++)
            {
                v_float32 f = v_cvt_f32(v_reinterpret_as_s32(v_shr<8>(w[g])));
                v_float32 x = v_min(v_add(v_mul(f, vsc), vlo), vhi);
                v_store(dst + g * VL, x);
            }
        }
        gen.save(st);
        vx_cleanup();
#elif CV_RNGFAST_RVV
        rvvSteps(st, steps, [this, &dst](vuint32m4_t w)
        {
            const size_t vl = LANES;
            const vint32m4_t i = __riscv_vreinterpret_v_u32m4_i32m4(__riscv_vsrl_vx_u32m4(w, 8, vl));
            vfloat32m4_t x = __riscv_vfmul_vf_f32m4(__riscv_vfcvt_f_x_v_f32m4(i, vl), scale, vl);
            x = __riscv_vfmin_vf_f32m4(__riscv_vfadd_vf_f32m4(x, lo, vl), hiPrev, vl);
            __riscv_vse32_v_f32m4(dst, x, vl);
            dst += LANES;
        });
#else
        bulkViaBuffer(st, dst, steps, *this);
#endif
    }
};

struct NormalF32
{
    typedef float T;
    enum { E = 1, UNIT = 2 * LANES };
    float sigma, mean, post;
    NormalF32(double m, double s)
    {
        CV_Check(s, s >= 0 && s <= FLT_MAX, "RNGFast normal: stddev must be finite and non-negative");
        CV_Check(m, std::fabs(m) <= FLT_MAX, "RNGFast normal: the mean must be finite and fit in float");
        mean = (float)m;
        sigma = (float)s;
        post = 1.f;
        if (sigma > HALF_SCALE_SIGMA)
        {
            sigma *= 0.5f;
            mean *= 0.5f;
            post = 2.f;
        }
    }
    void scalar(const unsigned* buf, int w0, size_t cnt, float* dst) const
    {
        // Word p of each 32-word block pairs with word p + 16 (p < 16) or p - 16: cos for the first
        // half of the block, sin for the second.
        for (size_t j = 0; j < cnt; j++)
        {
            const size_t p = (size_t)w0 + j;
            const unsigned* blk = buf + (p & ~(size_t)(2 * LANES - 1));
            const size_t lane = p & (LANES - 1);
            float c, s;
            normalPairScalar(blk[lane], blk[LANES + lane], sigma, mean, post, c, s);
            dst[j] = (p & LANES) ? s : c;
        }
    }
    void bulk(unsigned* st, float* dst, size_t blocks) const
    {
#if CV_RNGFAST_SIMD
        Gen gen(st);
        const v_float32 vneg = vx_setall_f32(-2.f), vsigma = vx_setall_f32(sigma), vmean = vx_setall_f32(mean), vpost = vx_setall_f32(post);
        const v_float32 vC = vx_setall_f32(HALF_PI_2M32), vhalf = vx_setall_f32(-0.5f), vone = vx_setall_f32(1.f);
        const v_int32 i1 = vx_setall_s32(1), qbias = vx_setall_s32(0x20000000);
        const v_uint32 signbit = vx_setall_u32(0x80000000u);
        v_uint32 wu[G], wv[G];
        for (size_t blk = 0; blk < blocks; blk++, dst += 2 * LANES)
        {
            gen.step(wu);
            gen.step(wv);
            for (int g = 0; g < G; g++)
            {
                v_float32 k1 = v_cvt_f32(v_add(v_reinterpret_as_s32(v_shr<8>(wu[g])), i1));
                v_float32 r = sqrtV(v_mul(logVec(k1), vneg));

                v_uint32 v = v_add(wv[g], v_reinterpret_as_u32(qbias));
                v_uint32 v1 = v_shl<1>(v);
                v_float32 y = v_mul(v_cvt_f32(v_reinterpret_as_s32(v_xor(v_shl<2>(v), signbit))), vC);
                v_float32 z = v_mul(y, y);
                v_float32 sp = v_add(v_mul(vx_setall_f32(-1.9515295891E-4f), z), vx_setall_f32(8.3321608736E-3f));
                sp = v_add(v_mul(sp, z), vx_setall_f32(-1.6666654611E-1f));
                v_float32 sv = v_add(v_mul(v_mul(y, z), sp), y);
                v_float32 cp = v_add(v_mul(vx_setall_f32(-1.3652449768105442E-3f), z), vx_setall_f32(4.1661278600789275E-2f));
                v_float32 cs = v_add(v_mul(v_mul(z, z), cp), v_add(v_mul(z, vhalf), vone));

                v_float32 swap = v_reinterpret_as_f32(v_shr<31>(v_reinterpret_as_s32(v1)));
                v_uint32 cb = v_xor(v_reinterpret_as_u32(v_select(swap, sv, cs)), v_and(v_xor(v, v1), signbit));
                v_uint32 sb = v_xor(v_reinterpret_as_u32(v_select(swap, cs, sv)), v_and(v, signbit));
                v_store(dst + g * VL, v_mul(v_add(v_mul(v_mul(v_reinterpret_as_f32(cb), r), vsigma), vmean), vpost));
                v_store(dst + LANES + g * VL, v_mul(v_add(v_mul(v_mul(v_reinterpret_as_f32(sb), r), vsigma), vmean), vpost));
            }
        }
        gen.save(st);
        vx_cleanup();
#elif CV_RNGFAST_RVV
        rvvNormal(st, dst, blocks, sigma, mean, post);
#else
        bulkViaBuffer(st, dst, blocks, *this);
#endif
    }
};

#if CV_RNGFAST_SIMD
static inline void packStore(uchar* p, const v_int16& x) { v_pack_u_store(p, x); }
static inline void packStore(schar* p, const v_int16& x) { v_pack_store(p, x); }
#endif

// Integer uniform [lo, lo + range) for 8-bit depths, range < 256. A 16-bit draw is mapped with a
// multiply-high, which is exact for power-of-two ranges and biased by at most range/65536 otherwise.
template<typename Tp> struct UniformInt8
{
    typedef Tp T;
    enum { E = 2, UNIT = LANES };   // two 16-bit draws per word
    int lo;
    unsigned range;
    UniformInt8(int ilo, unsigned r) : lo(ilo), range(r) {}
    void scalar(const unsigned* buf, int w0, size_t cnt, Tp* dst) const
    {
        for (size_t j = 0; j < cnt; j++)
        {
            const unsigned x = (buf[w0 + (j >> 1)] >> (16 * (j & 1))) & 0xFFFFu;
            dst[j] = (Tp)(lo + (int)((x * range) >> 16));
        }
    }
    void bulk(unsigned* st, Tp* dst, size_t steps) const
    {
#if CV_RNGFAST_SIMD
        Gen gen(st);
        const v_uint16 vr = vx_setall_u16((ushort)range);
        const v_int16 vlo = vx_setall_s16((short)lo);
        v_uint32 w[G];
        for (size_t s = 0; s < steps; s++, dst += 2 * LANES)
        {
            gen.step(w);
            for (int g = 0; g < G; g++)
            {
                v_int16 x = v_reinterpret_as_s16(v_mul_hi(v_reinterpret_as_u16(w[g]), vr));
                packStore(dst + g * 2 * VL, v_add(x, vlo));
            }
        }
        gen.save(st);
        vx_cleanup();
#elif CV_RNGFAST_RVV
        rvvSteps(st, steps, [this, &dst](vuint32m4_t w)
        {
            const size_t vl = 2 * LANES;
            vuint16m4_t x = __riscv_vmulhu_vx_u16m4(__riscv_vreinterpret_v_u32m4_u16m4(w), (ushort)range, vl);
            x = __riscv_vadd_vx_u16m4(x, (ushort)lo, vl);
            __riscv_vse8_v_u8m2((uchar*)dst, __riscv_vncvt_x_x_w_u8m2(x, vl), vl);
            dst += 2 * LANES;
        });
#else
        bulkViaBuffer(st, dst, steps, *this);
#endif
    }
};

// 8-bit depth with range 256: random bytes straight from the stream.
template<typename Tp> struct RawBytes
{
    typedef Tp T;
    enum { E = 4, UNIT = LANES };
    void scalar(const unsigned* buf, int w0, size_t cnt, Tp* dst) const
    {
        for (size_t j = 0; j < cnt; j++)
            dst[j] = (Tp)(buf[w0 + (j >> 2)] >> (8 * (j & 3)));
    }
    void bulk(unsigned* st, Tp* dst, size_t steps) const
    {
#if CV_RNGFAST_SIMD
        Gen gen(st);
        v_uint32 w[G];
        for (size_t s = 0; s < steps; s++, dst += 4 * LANES)
        {
            gen.step(w);
            for (int g = 0; g < G; g++)
                v_store((uchar*)dst + g * 4 * VL, v_reinterpret_as_u8(w[g]));
        }
        gen.save(st);
        vx_cleanup();
#elif CV_RNGFAST_RVV
        rvvSteps(st, steps, [&dst](vuint32m4_t w)
        {
            __riscv_vse8_v_u8m4((uchar*)dst, __riscv_vreinterpret_v_u32m4_u8m4(w), 4 * LANES);
            dst += 4 * LANES;
        });
#else
        bulkViaBuffer(st, dst, steps, *this);
#endif
    }
};

// 16-bit and 32-bit signed/unsigned integer depths: one word per element, 32-bit multiply-high.
template<typename Tp> struct UniformInt32
{
    typedef Tp T;
    enum { E = 1, UNIT = LANES };
    int64 lo;
    uint64 range;
    UniformInt32(int64 ilo, uint64 r) : lo(ilo), range(r) {}
    void scalar(const unsigned* buf, int w0, size_t cnt, Tp* dst) const
    {
        for (size_t j = 0; j < cnt; j++)
            dst[j] = (Tp)(lo + (int64)(((uint64)buf[w0 + j] * range) >> 32));
    }
    void bulk(unsigned* st, Tp* dst, size_t steps) const { bulkViaBuffer(st, dst, steps, *this); }
};

template<class K> static void drive(unsigned* st, typename K::T* dst, size_t n, const K& k)
{
    unsigned* buf = st + OFF_BUF;
    int pos = (int)st[OFF_POS];
    if (pos < BUF_WORDS)
    {
        const size_t cnt = std::min(n, (size_t)(BUF_WORDS - pos) * K::E);
        k.scalar(buf, pos, cnt, dst);
        pos += (int)((cnt + K::E - 1) / K::E);
        dst += cnt;
        n -= cnt;
    }
    const size_t perUnit = (size_t)K::UNIT * K::E;
    const size_t units = n / perUnit;
    if (units)
    {
        k.bulk(st, dst, units);
        dst += units * perUnit;
        n -= units * perUnit;
    }
    if (n)
    {
        genBuf(st);
        k.scalar(buf, 0, n, dst);
        pos = (int)((n + K::E - 1) / K::E);
    }
    st[OFF_POS] = (unsigned)pos;
}

static void fillFast(unsigned* st, void* dst, size_t n, int depth, int dist, double a, double b)
{
    if (dist == RNG::NORMAL)
    {
        CV_Check(depth, depth == CV_32F, "RNGFast normal distribution supports CV_32F only");
        drive(st, (float*)dst, n, NormalF32(a, b));
        return;
    }
    CV_Check(a, std::isfinite(a) && std::isfinite(b) && a < b, "RNGFast uniform: need finite a < b");
    if (depth == CV_32F)
    {
        drive(st, (float*)dst, n, UniformF32(a, b));
        return;
    }
    double dmin, dmax;
    switch (depth)
    {
    case CV_8U: dmin = 0; dmax = 255; break;
    case CV_8S: dmin = -128; dmax = 127; break;
    case CV_16U: dmin = 0; dmax = 65535; break;
    case CV_16S: dmin = -32768; dmax = 32767; break;
    case CV_32S: dmin = -2147483648.0; dmax = 2147483647.0; break;
    default:
        CV_Error_(Error::StsUnsupportedFormat, ("RNGFast::fill supports CV_8U, 8S, 16U, 16S, 32S and 32F, got depth %d", depth));
    }
    const int64 ilo = (int64)std::nearbyint(std::min(std::max(a, dmin), dmax));
    const int64 ihi = (int64)std::nearbyint(std::min(std::max(b, dmin), dmax + 1));
    CV_CheckGT((double)ihi, (double)ilo, "RNGFast uniform: the integer range [a, b) is empty after rounding and saturation");
    const uint64 range = (uint64)(ihi - ilo);
    switch (depth)
    {
    case CV_8U:
        if (range == 256) drive(st, (uchar*)dst, n, RawBytes<uchar>());
        else drive(st, (uchar*)dst, n, UniformInt8<uchar>((int)ilo, (unsigned)range));
        break;
    case CV_8S:
        if (range == 256) drive(st, (schar*)dst, n, RawBytes<schar>());
        else drive(st, (schar*)dst, n, UniformInt8<schar>((int)ilo, (unsigned)range));
        break;
    case CV_16U: drive(st, (ushort*)dst, n, UniformInt32<ushort>(ilo, range)); break;
    case CV_16S: drive(st, (short*)dst, n, UniformInt32<short>(ilo, range)); break;
    default: drive(st, (int*)dst, n, UniformInt32<int>(ilo, range)); break;
    }
}

FillFastFunc getFillFastFunc() { return fillFast; }

#endif // CV_CPU_OPTIMIZATION_DECLARATIONS_ONLY

CV_CPU_OPTIMIZATION_NAMESPACE_END
} // namespace
