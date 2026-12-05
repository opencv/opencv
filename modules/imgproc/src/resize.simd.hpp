/*M///////////////////////////////////////////////////////////////////////////////////////
//
//  IMPORTANT: READ BEFORE DOWNLOADING, COPYING, INSTALLING OR USING.
//
//  By downloading, copying, installing or using the software you agree to this license.
//  If you do not agree to this license, do not download, install,
//  copy or use the software.
//
//
//                           License Agreement
//                For Open Source Computer Vision Library
//
// Copyright (C) 2000-2008, Intel Corporation, all rights reserved.
// Copyright (C) 2009, Willow Garage Inc., all rights reserved.
// Copyright (C) 2014-2015, Itseez Inc., all rights reserved.
// Third party copyrights are property of their respective owners.
//
// Redistribution and use in source and binary forms, with or without modification,
// are permitted provided that the following conditions are met:
//
//   * Redistribution's of source code must retain the above copyright notice,
//     this list of conditions and the following disclaimer.
//
//   * Redistribution's in binary form must reproduce the above copyright notice,
//     this list of conditions and the following disclaimer in the documentation
//     and/or other materials provided with the distribution.
//
//   * The name of the copyright holders may not be used to endorse or promote products
//     derived from this software without specific prior written permission.
//
// This software is provided by the copyright holders and contributors "as is" and
// any express or implied warranties, including, but not limited to, the implied
// warranties of merchantability and fitness for a particular purpose are disclaimed.
// In no event shall the Intel Corporation or contributors be liable for any direct,
// indirect, incidental, special, exemplary, or consequential damages
// (including, but not limited to, procurement of substitute goods or services;
// loss of use, data, or profits; or business interruption) however caused
// and on any theory of liability, whether in contract, strict liability,
// or tort (including negligence or otherwise) arising in any way out of
// the use of this software, even if advised of the possibility of such damage.
//
//M*/

#include "precomp.hpp"
#include "opencv2/core/hal/intrin.hpp"

namespace cv {
CV_CPU_OPTIMIZATION_NAMESPACE_BEGIN

// Nearest-neighbour resize of dst rows [range) for 2- and 4-byte pixels. x_ofs holds a source byte
// offset per dst column, y_ofs a source row per dst row. Returns false when this target has no
// vector path, and the caller then runs the generic scalar loop.
bool resizeNN2or4(const Mat& src, Mat& dst, int* x_ofs, const int* y_ofs, const Range& range);
int vresizeLanczos4_32f16u(const float** src, ushort* dst, const float* beta, int width);
// One dst row of 2x2 INTER_AREA. Returns how many elements it wrote.
int resizeArea2x2Row(const uchar* S, uchar* D, int w, int step, int cn);
int resizeArea2x2Row(const ushort* S, ushort* D, int w, int step, int cn);
int resizeArea2x2Row(const short* S, short* D, int w, int step, int cn);
int resizeArea2x2Row(const float* S, float* D, int w, int step, int cn);

#ifndef CV_CPU_OPTIMIZATION_DECLARATIONS_ONLY

// Nearest neighbour is a pure gather, so only targets with a gather instruction get a vector path:
// the 256- and 512-bit ones and RVV. On 128-bit targets the vector would be assembled from the
// same scalar loads the plain loop does.
#if (CV_SIMD || CV_SIMD_SCALABLE) && CV_SIMD_WIDTH >= 32

static void resizeNN4(const Mat& src, Mat& dst, const int* x_ofs, const int* y_ofs, const Range& range)
{
    const int width = dst.cols, VECSZ = VTraits<v_int32>::vlanes();
    for (int y = range.start; y < range.end; y++)
    {
        const int* S = (const int*)(src.data + src.step*y_ofs[y]);
        int* D = (int*)(dst.data + dst.step*y);
        int x = 0;
        // x_ofs is in bytes; v_lut indexes 32-bit elements
        for (; x <= width - VECSZ; x += VECSZ)
            v_store(D + x, v_lut(S, v_shr<2>(vx_load(x_ofs + x))));
        for (; x < width; x++)
            D[x] = S[x_ofs[x] >> 2];
    }
    vx_cleanup();
}

// There is no 16-bit gather, so this fetches the 32-bit word that ends with each pixel, keeps its
// upper half and packs two such vectors into one. The word starts 2 bytes before the pixel, which
// leaves the pixels taken from source column 0 to the scalar loop; x_ofs never decreases, so they
// are a prefix of every row.
static void resizeNN2(const Mat& src, Mat& dst, const int* x_ofs, const int* y_ofs, const Range& range)
{
    const int width = dst.cols;
    const int VECSZ = VTraits<v_uint16>::vlanes(), HALF = VTraits<v_uint32>::vlanes();
    int x0 = 0;
    while (x0 < width && x_ofs[x0] < 2)
        x0++;

    for (int y = range.start; y < range.end; y++)
    {
        const uchar* S = src.data + src.step*y_ofs[y];
        ushort* D = (ushort*)(dst.data + dst.step*y);
        int x = 0;
        for (; x < x0; x++)
            D[x] = *(const ushort*)(S + x_ofs[x]);
        for (; x <= width - VECSZ; x += VECSZ)
        {
            v_uint32 a = v_shr<16>(v_reinterpret_as_u32(vx_lut_quads((const schar*)(S - 2), x_ofs + x)));
            v_uint32 b = v_shr<16>(v_reinterpret_as_u32(vx_lut_quads((const schar*)(S - 2), x_ofs + x + HALF)));
            v_store(D + x, v_pack_u(v_reinterpret_as_s32(a), v_reinterpret_as_s32(b)));
        }
        for (; x < width; x++)
            D[x] = *(const ushort*)(S + x_ofs[x]);
    }
    vx_cleanup();
}

#endif

bool resizeNN2or4(const Mat& src, Mat& dst, int* x_ofs, const int* y_ofs, const Range& range)
{
#if (CV_SIMD || CV_SIMD_SCALABLE) && CV_SIMD_WIDTH >= 32
    const size_t pix_size = src.elemSize();
    if (pix_size == 4)
    {
        resizeNN4(src, dst, x_ofs, y_ofs, range);
        return true;
    }
    if (pix_size == 2)
    {
        resizeNN2(src, dst, x_ofs, y_ofs, range);
        return true;
    }
#else
    CV_UNUSED(src); CV_UNUSED(dst); CV_UNUSED(x_ofs); CV_UNUSED(y_ofs); CV_UNUSED(range);
#endif
    return false;
}

// Vertical Lanczos4 pass, float rows to ushort. Returns how many elements it wrote; the caller
// finishes the row.
int vresizeLanczos4_32f16u(const float** src, ushort* dst, const float* beta, int width)
{
#if (CV_SIMD || CV_SIMD_SCALABLE)
    const int VECSZ = VTraits<v_float32>::vlanes();
    const float *S0 = src[0], *S1 = src[1], *S2 = src[2], *S3 = src[3],
                *S4 = src[4], *S5 = src[5], *S6 = src[6], *S7 = src[7];
    const v_float32 b0 = vx_setall_f32(beta[0]), b1 = vx_setall_f32(beta[1]),
                    b2 = vx_setall_f32(beta[2]), b3 = vx_setall_f32(beta[3]),
                    b4 = vx_setall_f32(beta[4]), b5 = vx_setall_f32(beta[5]),
                    b6 = vx_setall_f32(beta[6]), b7 = vx_setall_f32(beta[7]);
    int x = 0;
    for (; x <= width - 2*VECSZ; x += 2*VECSZ)
    {
        const int x1 = x + VECSZ;
        v_float32 d0 = v_mul(vx_load(S0 + x), b0), d1 = v_mul(vx_load(S0 + x1), b0);
        d0 = v_muladd(vx_load(S1 + x), b1, d0); d1 = v_muladd(vx_load(S1 + x1), b1, d1);
        d0 = v_muladd(vx_load(S2 + x), b2, d0); d1 = v_muladd(vx_load(S2 + x1), b2, d1);
        d0 = v_muladd(vx_load(S3 + x), b3, d0); d1 = v_muladd(vx_load(S3 + x1), b3, d1);
        d0 = v_muladd(vx_load(S4 + x), b4, d0); d1 = v_muladd(vx_load(S4 + x1), b4, d1);
        d0 = v_muladd(vx_load(S5 + x), b5, d0); d1 = v_muladd(vx_load(S5 + x1), b5, d1);
        d0 = v_muladd(vx_load(S6 + x), b6, d0); d1 = v_muladd(vx_load(S6 + x1), b6, d1);
        d0 = v_muladd(vx_load(S7 + x), b7, d0); d1 = v_muladd(vx_load(S7 + x1), b7, d1);
        v_store(dst + x, v_pack_u(v_round(d0), v_round(d1)));
    }
    vx_cleanup();
    return x;
#else
    CV_UNUSED(src); CV_UNUSED(dst); CV_UNUSED(beta); CV_UNUSED(width);
    return 0;
#endif
}

#if CV_SIMD
// the 2x2 sums of n = nlanes(WT) dst pixels of 3 channels, transposed to planar b, g, r
template<typename WT, typename ET>
static CV_ALWAYS_INLINE void areaSum2x2C3(const ET* S0, const ET* S1, WT& b, WT& g, WT& r)
{
    const int n = VTraits<WT>::nlanes;
    WT s[6], t[6];
    for (int i = 0; i < 6; i++)
    {
        if constexpr (sizeof(WT) == 16)
            s[i] = v_add(v_load_expand(S0 + i*n), v_load_expand(S1 + i*n));
        else
            s[i] = v_add(vx_load_expand(S0 + i*n), vx_load_expand(S1 + i*n));
    }
    for (int k = 1; k < n; k *= 2)
    {
        v_zip(s[0], s[3], t[0], t[1]); v_zip(s[1], s[4], t[2], t[3]); v_zip(s[2], s[5], t[4], t[5]);
        for (int i = 0; i < 6; i++)
            s[i] = t[i];
    }
    b = v_add(s[0], s[3]); g = v_add(s[1], s[4]); r = v_add(s[2], s[5]);
}

template<typename WT, typename ET>
static CV_ALWAYS_INLINE int resizeArea2x2C3(const ET* S0, const ET* S1, ET* D, int w)
{
    const int n = VTraits<WT>::nlanes;
    int dx = 0;
    for ( ; dx <= w - 6*n; dx += 6*n, S0 += 12*n, S1 += 12*n, D += 6*n)
    {
        WT bl, gl, rl, bh, gh, rh;
        areaSum2x2C3(S0, S1, bl, gl, rl);
        areaSum2x2C3(S0 + 6*n, S1 + 6*n, bh, gh, rh);
        v_store_interleave(D, v_rshr_pack<2>(bl, bh), v_rshr_pack<2>(gl, gh), v_rshr_pack<2>(rl, rh));
    }
    return dx;
}
#endif

int resizeArea2x2Row(const uchar* S, uchar* D, int w, int step, int cn)
{
#if CV_SIMD
    const int n = VTraits<v_uint16>::nlanes;
    int dx = 0;
    const uchar* S0 = S;
    const uchar* S1 = S0 + step;

    if (cn == 1)
    {
        const v_uint16 masklow = vx_setall_u16(0x00ff);
        for ( ; dx <= w - n; dx += n, S0 += 2*n, S1 += 2*n, D += n)
        {
            v_uint16 r0 = v_reinterpret_as_u16(vx_load(S0));
            v_uint16 r1 = v_reinterpret_as_u16(vx_load(S1));
            v_rshr_pack_store<2>(D, v_add(v_add(v_add(v_shr<8>(r0), v_and(r0, masklow)), v_shr<8>(r1)), v_and(r1, masklow)));
        }
    }
    else if (cn == 3)
    {
        // the 256-bit transpose is slower than the 128-bit one on cores with 128-bit SIMD units
#if CV_SIMD_WIDTH == 64
        dx = resizeArea2x2C3<v_uint16>(S0, S1, D, w);
#else
        dx = resizeArea2x2C3<v_uint16x8>(S0, S1, D, w);
#endif
    }
    else
    {
        CV_Assert(cn == 4);
        for ( ; dx <= w - 2*n; dx += 2*n, S0 += 4*n, S1 += 4*n, D += 2*n)
        {
            v_uint32 r00, r01, r10, r11;
            v_load_deinterleave((const unsigned*)S0, r00, r01);
            v_load_deinterleave((const unsigned*)S1, r10, r11);

            v_uint16 r00l, r01l, r10l, r11l, r00h, r01h, r10h, r11h;
            v_expand(v_reinterpret_as_u8(r00), r00l, r00h);
            v_expand(v_reinterpret_as_u8(r01), r01l, r01h);
            v_expand(v_reinterpret_as_u8(r10), r10l, r10h);
            v_expand(v_reinterpret_as_u8(r11), r11l, r11h);
            v_store(D, v_rshr_pack<2>(v_add(r00l, r01l, r10l, r11l), v_add(r00h, r01h, r10h, r11h)));
        }
    }
    vx_cleanup();
    return dx;
#else
    CV_UNUSED(S); CV_UNUSED(D); CV_UNUSED(w); CV_UNUSED(step); CV_UNUSED(cn);
    return 0;
#endif
}

#if CV_SIMD
static inline v_uint32 areaAs32(const v_uint16& v) { return v_reinterpret_as_u32(v); }
static inline v_int32 areaAs32(const v_int16& v) { return v_reinterpret_as_s32(v); }
#if CV_SIMD_WIDTH >= 64
static inline v_uint16 areaAs16(const v_uint64& v) { return v_reinterpret_as_u16(v); }
static inline v_int16 areaAs16(const v_int64& v) { return v_reinterpret_as_s16(v); }
#endif
// the low 16 bits of every 32-bit lane, zero- or sign-extended
static inline v_uint32 areaLow16(const v_uint32& v) { return v_and(v, vx_setall_u32(0xffff)); }
static inline v_int32 areaLow16(const v_int32& v) { return v_shr<16>(v_shl<16>(v)); }

// 16U and 16S: VT is v_uint16 or v_int16
template<typename VT, typename T>
static int resizeArea2x2Row16(const T* S, T* D, int w, int step, int cn)
{
    typedef typename V_RegTraits<VT>::w_reg WT;
    const int n = VTraits<WT>::nlanes;
    int dx = 0;
    const T* S0 = S;
    const T* S1 = (const T*)((const uchar*)S + step);

    if (cn == 1)
    {
        for ( ; dx <= w - n; dx += n, S0 += 2*n, S1 += 2*n, D += n)
        {
            WT r0 = areaAs32(vx_load(S0)), r1 = areaAs32(vx_load(S1));
            v_rshr_pack_store<2>(D, v_add(v_add(v_add(v_shr<16>(r0), areaLow16(r0)), v_shr<16>(r1)), areaLow16(r1)));
        }
    }
    else if (cn == 3)
    {
#if CV_SIMD_WIDTH < 64
        for ( ; dx <= w - 4; dx += 3, S0 += 6, S1 += 6, D += 3)
            v_rshr_pack_store<2>(D, v_add(v_add(v_add(v_load_expand(S0), v_load_expand(S0 + 3)), v_load_expand(S1)), v_load_expand(S1 + 3)));
#else
        dx = resizeArea2x2C3<WT>(S0, S1, D, w);
#endif
    }
    else
    {
        CV_Assert(cn == 4);
        for ( ; dx <= w - 2*n; dx += 2*n, S0 += 4*n, S1 += 4*n, D += 2*n)
        {
#if CV_SIMD_WIDTH >= 64
            typedef typename V_RegTraits<WT>::w_reg QT;
            typedef typename VTraits<QT>::lane_type QLT;
            QT r00, r01, r10, r11;
            v_load_deinterleave((const QLT*)S0, r00, r01);
            v_load_deinterleave((const QLT*)S1, r10, r11);

            WT r00l, r01l, r10l, r11l, r00h, r01h, r10h, r11h;
            v_expand(areaAs16(r00), r00l, r00h);
            v_expand(areaAs16(r01), r01l, r01h);
            v_expand(areaAs16(r10), r10l, r10h);
            v_expand(areaAs16(r11), r11l, r11h);
            v_store(D, v_rshr_pack<2>(v_add(r00l, r01l, r10l, r11l), v_add(r00h, r01h, r10h, r11h)));
#else
            WT r0 = v_add(vx_load_expand(S0), vx_load_expand(S1));
            WT r1 = v_add(vx_load_expand(S0 + n), vx_load_expand(S1 + n));
            WT r2 = v_add(vx_load_expand(S0 + 2*n), vx_load_expand(S1 + 2*n));
            WT r3 = v_add(vx_load_expand(S0 + 3*n), vx_load_expand(S1 + 3*n));
#if CV_SIMD_WIDTH == 32
            WT t0, t1, t2, t3;
            v_recombine(r0, r1, t0, t1); v_recombine(r2, r3, t2, t3);
            r0 = t0; r1 = t1; r2 = t2; r3 = t3;
#endif
            v_store(D, v_rshr_pack<2>(v_add(r0, r1), v_add(r2, r3)));
#endif
        }
    }
    vx_cleanup();
    return dx;
}
#endif

int resizeArea2x2Row(const ushort* S, ushort* D, int w, int step, int cn)
{
#if CV_SIMD
    return resizeArea2x2Row16<v_uint16>(S, D, w, step, cn);
#else
    CV_UNUSED(S); CV_UNUSED(D); CV_UNUSED(w); CV_UNUSED(step); CV_UNUSED(cn);
    return 0;
#endif
}

int resizeArea2x2Row(const short* S, short* D, int w, int step, int cn)
{
#if CV_SIMD
    return resizeArea2x2Row16<v_int16>(S, D, w, step, cn);
#else
    CV_UNUSED(S); CV_UNUSED(D); CV_UNUSED(w); CV_UNUSED(step); CV_UNUSED(cn);
    return 0;
#endif
}

// The four floats of a cell are added as (a + b) + (c + d), a and b from the first row, at every
// vector width, so the result does not depend on the dispatched width.
int resizeArea2x2Row(const float* S, float* D, int w, int step, int cn)
{
#if CV_SIMD
    const float* S0 = S, * S1 = (const float*)((const uchar*)(S0) + step);
    int dx = 0;
    const v_float32x4 q = v_setall_f32(0.25f);

    if (cn == 1)
    {
        // 256-bit deinterleaves are slower than 128-bit ones on cores with 128-bit SIMD units
#if CV_SIMD_WIDTH == 64
        const int n = VTraits<v_float32>::nlanes;
        const v_float32 v_025 = vx_setall_f32(0.25f);
        for ( ; dx <= w - n; dx += n, S0 += 2*n, S1 += 2*n, D += n)
        {
            v_float32 r00, r01, r10, r11;
            v_load_deinterleave(S0, r00, r01);
            v_load_deinterleave(S1, r10, r11);
            v_store(D, v_mul(v_add(v_add(r00, r01), v_add(r10, r11)), v_025));
        }
#endif
        for ( ; dx <= w - 4; dx += 4, S0 += 8, S1 += 8, D += 4)
        {
            v_float32x4 r00, r01, r10, r11;
            v_load_deinterleave(S0, r00, r01);
            v_load_deinterleave(S1, r10, r11);
            v_store(D, v_mul(v_add(v_add(r00, r01), v_add(r10, r11)), q));
        }
    }
    else if (cn == 4)
    {
#if CV_SIMD256
        const v_float32x8 v_025 = v256_setall_f32(0.25f);
        for ( ; dx <= w - 8; dx += 8, S0 += 16, S1 += 16, D += 8)
        {
            v_float32x8 a0, b0, a1, b1;
            v_recombine(v256_load(S0), v256_load(S0 + 8), a0, b0);
            v_recombine(v256_load(S1), v256_load(S1 + 8), a1, b1);
            v_store(D, v_mul(v_add(v_add(a0, b0), v_add(a1, b1)), v_025));
        }
#endif
        for ( ; dx <= w - 4; dx += 4, S0 += 8, S1 += 8, D += 4)
            v_store(D, v_mul(v_add(v_add(v_load(S0), v_load(S0 + 4)), v_add(v_load(S1), v_load(S1 + 4))), q));
    }
    vx_cleanup();
    return dx;
#else
    CV_UNUSED(S); CV_UNUSED(D); CV_UNUSED(w); CV_UNUSED(step); CV_UNUSED(cn);
    return 0;
#endif
}

#endif // CV_CPU_OPTIMIZATION_DECLARATIONS_ONLY

CV_CPU_OPTIMIZATION_NAMESPACE_END
} // namespace cv
