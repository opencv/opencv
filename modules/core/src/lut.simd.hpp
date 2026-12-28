// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html
// Copyright (C) 2026, Advanced Micro Devices, Inc., all rights reserved.

#include "precomp.hpp"

// On x86, AVX-512 VBMI uses native 64-byte vpermb via v_lut.
// Non-VBMI x86 targets (AVX512_SKX, AVX2, SSE4.1) use an in-register pshufb
// binary tree instead of gather, which avoids gather latency and beats scalar.
// Non-x86 (NEON, RVV, etc.) uses the generic v_lut path.
#if CV_AVX_512VBMI
#define CV_LUT8U_SIMD 1
#define CV_LUT8U_X86_PSHUFB 0
#elif CV_AVX512_SKX
#define CV_LUT8U_SIMD 0
#define CV_LUT8U_X86_PSHUFB 512
#elif CV_AVX2
#define CV_LUT8U_SIMD 0
#define CV_LUT8U_X86_PSHUFB 256
#elif CV_SSE4_1
#define CV_LUT8U_SIMD 0
#define CV_LUT8U_X86_PSHUFB 128
#elif (defined(CV_CPU_COMPILE_SSE) || defined(CV_CPU_COMPILE_SSE2) || defined(CV_CPU_COMPILE_SSE3) || \
       defined(CV_CPU_COMPILE_SSSE3) || defined(CV_CPU_COMPILE_SSE4_2) || \
       defined(CV_CPU_COMPILE_AVX) || defined(CV_CPU_COMPILE_AVX_512F) || \
       defined(CV_CPU_COMPILE_AVX512_COMMON) || defined(CV_CPU_COMPILE_AVX512_CNL) || \
       defined(CV_CPU_COMPILE_AVX512_CLX))
#define CV_LUT8U_SIMD 0
#define CV_LUT8U_X86_PSHUFB 0
#elif CV_SIMD || CV_SIMD_SCALABLE
#define CV_LUT8U_SIMD 1
#define CV_LUT8U_X86_PSHUFB 0
#else
#define CV_LUT8U_SIMD 0
#define CV_LUT8U_X86_PSHUFB 0
#endif

#if CV_LUT8U_SIMD && !(defined(__GNUC__) && !defined(__clang__) && defined(__aarch64__))
#define CV_LUT8U_LOCAL_TABLE 1
#else
#define CV_LUT8U_LOCAL_TABLE 0
#endif

namespace cv {
CV_CPU_OPTIMIZATION_NAMESPACE_BEGIN

void LUT8u_( const uchar* src, const uchar* lut, uchar* dst, int len, int cn, int lutcn );
void LUT16u_( const uchar* src, const ushort* lut, ushort* dst, int len, int cn, int lutcn );

#ifndef CV_CPU_OPTIMIZATION_DECLARATIONS_ONLY

#if CV_LUT8U_X86_PSHUFB == 512

struct LUT8uPshufbTable
{
    __m512i t[16];

    inline void init( const uchar* lut )
    {
        for( int k = 0; k < 16; k++ )
            t[k] = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*)(lut + k * 16)));
    }

    static inline void prepare( const __m512i u, __m512i& lo, __mmask64& k4, __mmask64& k5, __mmask64& k6, __mmask64& k7 )
    {
        lo = _mm512_and_si512(u, _mm512_set1_epi8(0x0F));
        k7 = _mm512_movepi8_mask(u);
        k6 = _mm512_movepi8_mask(_mm512_add_epi8(u, u));
        k5 = _mm512_movepi8_mask(_mm512_slli_epi16(u, 2));
        k4 = _mm512_movepi8_mask(_mm512_slli_epi16(u, 3));
    }

    inline __m512i eval( const __m512i lo, const __mmask64 k4, const __mmask64 k5, const __mmask64 k6, const __mmask64 k7 ) const
    {
        __m512i r0  = _mm512_mask_shuffle_epi8(_mm512_shuffle_epi8(t[0], lo), k7, t[8],  lo);
        __m512i r1  = _mm512_mask_shuffle_epi8(_mm512_shuffle_epi8(t[1], lo), k7, t[9],  lo);
        __m512i m01 = _mm512_mask_mov_epi8(r0, k4, r1);

        __m512i r2  = _mm512_mask_shuffle_epi8(_mm512_shuffle_epi8(t[2], lo), k7, t[10], lo);
        __m512i r3  = _mm512_mask_shuffle_epi8(_mm512_shuffle_epi8(t[3], lo), k7, t[11], lo);
        __m512i m23 = _mm512_mask_mov_epi8(r2, k4, r3);
        __m512i m03 = _mm512_mask_mov_epi8(m01, k5, m23);

        __m512i r4  = _mm512_mask_shuffle_epi8(_mm512_shuffle_epi8(t[4], lo), k7, t[12], lo);
        __m512i r5  = _mm512_mask_shuffle_epi8(_mm512_shuffle_epi8(t[5], lo), k7, t[13], lo);
        __m512i m45 = _mm512_mask_mov_epi8(r4, k4, r5);

        __m512i r6  = _mm512_mask_shuffle_epi8(_mm512_shuffle_epi8(t[6], lo), k7, t[14], lo);
        __m512i r7  = _mm512_mask_shuffle_epi8(_mm512_shuffle_epi8(t[7], lo), k7, t[15], lo);
        __m512i m67 = _mm512_mask_mov_epi8(r6, k4, r7);
        __m512i m47 = _mm512_mask_mov_epi8(m45, k5, m67);

        return _mm512_mask_mov_epi8(m03, k6, m47);
    }

    inline v_uint8 lookup( const v_uint8& u ) const
    {
        __m512i lo;
        __mmask64 k4, k5, k6, k7;
        prepare(u.val, lo, k4, k5, k6, k7);
        return v_uint8(eval(lo, k4, k5, k6, k7));
    }

    inline void lookup_pair( const v_uint8& u, const LUT8uPshufbTable& hi_tab, v_uint8& out_lo, v_uint8& out_hi ) const
    {
        __m512i lo;
        __mmask64 k4, k5, k6, k7;
        prepare(u.val, lo, k4, k5, k6, k7);
        out_lo = v_uint8(eval(lo, k4, k5, k6, k7));
        out_hi = v_uint8(hi_tab.eval(lo, k4, k5, k6, k7));
    }
};

static const int CV_LUT8U_PSHUFB_MIN_LEN = 64;

#elif CV_LUT8U_X86_PSHUFB == 256

struct LUT8uPshufbTable
{
    __m256i t[16];

    inline void init( const uchar* lut )
    {
        for( int k = 0; k < 16; k++ )
            t[k] = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(lut + k * 16)));
    }

    static inline void prepare( const __m256i u, __m256i& idx_lo, __m256i& idx_hi, __m256i& b4, __m256i& b5, __m256i& b6 )
    {
        idx_lo = _mm256_and_si256(u, _mm256_set1_epi8((char)0x8F));
        idx_hi = _mm256_xor_si256(idx_lo, _mm256_set1_epi8((char)0x80));
        b4 = _mm256_slli_epi16(u, 3);
        b5 = _mm256_slli_epi16(u, 2);
        b6 = _mm256_add_epi8(u, u);
    }

    inline __m256i eval( const __m256i idx_lo, const __m256i idx_hi, const __m256i b4, const __m256i b5, const __m256i b6 ) const
    {
        __m256i r0  = _mm256_or_si256(_mm256_shuffle_epi8(t[0], idx_lo), _mm256_shuffle_epi8(t[8],  idx_hi));
        __m256i r1  = _mm256_or_si256(_mm256_shuffle_epi8(t[1], idx_lo), _mm256_shuffle_epi8(t[9],  idx_hi));
        __m256i m01 = _mm256_blendv_epi8(r0, r1, b4);

        __m256i r2  = _mm256_or_si256(_mm256_shuffle_epi8(t[2], idx_lo), _mm256_shuffle_epi8(t[10], idx_hi));
        __m256i r3  = _mm256_or_si256(_mm256_shuffle_epi8(t[3], idx_lo), _mm256_shuffle_epi8(t[11], idx_hi));
        __m256i m23 = _mm256_blendv_epi8(r2, r3, b4);
        __m256i m03 = _mm256_blendv_epi8(m01, m23, b5);

        __m256i r4  = _mm256_or_si256(_mm256_shuffle_epi8(t[4], idx_lo), _mm256_shuffle_epi8(t[12], idx_hi));
        __m256i r5  = _mm256_or_si256(_mm256_shuffle_epi8(t[5], idx_lo), _mm256_shuffle_epi8(t[13], idx_hi));
        __m256i m45 = _mm256_blendv_epi8(r4, r5, b4);

        __m256i r6  = _mm256_or_si256(_mm256_shuffle_epi8(t[6], idx_lo), _mm256_shuffle_epi8(t[14], idx_hi));
        __m256i r7  = _mm256_or_si256(_mm256_shuffle_epi8(t[7], idx_lo), _mm256_shuffle_epi8(t[15], idx_hi));
        __m256i m67 = _mm256_blendv_epi8(r6, r7, b4);
        __m256i m47 = _mm256_blendv_epi8(m45, m67, b5);

        return _mm256_blendv_epi8(m03, m47, b6);
    }

    inline v_uint8 lookup( const v_uint8& u ) const
    {
        __m256i idx_lo, idx_hi, b4, b5, b6;
        prepare(u.val, idx_lo, idx_hi, b4, b5, b6);
        return v_uint8(eval(idx_lo, idx_hi, b4, b5, b6));
    }

    inline void lookup_pair( const v_uint8& u, const LUT8uPshufbTable& hi_tab, v_uint8& out_lo, v_uint8& out_hi ) const
    {
        __m256i idx_lo, idx_hi, b4, b5, b6;
        prepare(u.val, idx_lo, idx_hi, b4, b5, b6);
        out_lo = v_uint8(eval(idx_lo, idx_hi, b4, b5, b6));
        out_hi = v_uint8(hi_tab.eval(idx_lo, idx_hi, b4, b5, b6));
    }
};

static const int CV_LUT8U_PSHUFB_MIN_LEN = 64;

#elif CV_LUT8U_X86_PSHUFB == 128

struct LUT8uPshufbTable
{
    __m128i t[16];

    inline void init( const uchar* lut )
    {
        for( int k = 0; k < 16; k++ )
            t[k] = _mm_loadu_si128((const __m128i*)(lut + k * 16));
    }

    static inline void prepare( const __m128i u, __m128i& idx_lo, __m128i& idx_hi, __m128i& b4, __m128i& b5, __m128i& b6 )
    {
        idx_lo = _mm_and_si128(u, _mm_set1_epi8((char)0x8F));
        idx_hi = _mm_xor_si128(idx_lo, _mm_set1_epi8((char)0x80));
        b4 = _mm_slli_epi16(u, 3);
        b5 = _mm_slli_epi16(u, 2);
        b6 = _mm_add_epi8(u, u);
    }

    inline __m128i eval( const __m128i idx_lo, const __m128i idx_hi, const __m128i b4, const __m128i b5, const __m128i b6 ) const
    {
        __m128i r0  = _mm_or_si128(_mm_shuffle_epi8(t[0], idx_lo), _mm_shuffle_epi8(t[8],  idx_hi));
        __m128i r1  = _mm_or_si128(_mm_shuffle_epi8(t[1], idx_lo), _mm_shuffle_epi8(t[9],  idx_hi));
        __m128i m01 = _mm_blendv_epi8(r0, r1, b4);

        __m128i r2  = _mm_or_si128(_mm_shuffle_epi8(t[2], idx_lo), _mm_shuffle_epi8(t[10], idx_hi));
        __m128i r3  = _mm_or_si128(_mm_shuffle_epi8(t[3], idx_lo), _mm_shuffle_epi8(t[11], idx_hi));
        __m128i m23 = _mm_blendv_epi8(r2, r3, b4);
        __m128i m03 = _mm_blendv_epi8(m01, m23, b5);

        __m128i r4  = _mm_or_si128(_mm_shuffle_epi8(t[4], idx_lo), _mm_shuffle_epi8(t[12], idx_hi));
        __m128i r5  = _mm_or_si128(_mm_shuffle_epi8(t[5], idx_lo), _mm_shuffle_epi8(t[13], idx_hi));
        __m128i m45 = _mm_blendv_epi8(r4, r5, b4);

        __m128i r6  = _mm_or_si128(_mm_shuffle_epi8(t[6], idx_lo), _mm_shuffle_epi8(t[14], idx_hi));
        __m128i r7  = _mm_or_si128(_mm_shuffle_epi8(t[7], idx_lo), _mm_shuffle_epi8(t[15], idx_hi));
        __m128i m67 = _mm_blendv_epi8(r6, r7, b4);
        __m128i m47 = _mm_blendv_epi8(m45, m67, b5);

        return _mm_blendv_epi8(m03, m47, b6);
    }

    inline v_uint8 lookup( const v_uint8& u ) const
    {
        __m128i idx_lo, idx_hi, b4, b5, b6;
        prepare(u.val, idx_lo, idx_hi, b4, b5, b6);
        return v_uint8(eval(idx_lo, idx_hi, b4, b5, b6));
    }
};

static const int CV_LUT8U_PSHUFB_MIN_LEN = 128;

#endif // CV_LUT8U_X86_PSHUFB

void LUT8u_( const uchar* src, const uchar* lut, uchar* dst, int len, int cn, int lutcn )
{
    const int total = len * cn;

    if( lutcn == 1 )
    {
        int i = 0;
#if CV_LUT8U_SIMD
        const int nlanes = VTraits<v_uint8>::vlanes();
#if CV_LUT8U_LOCAL_TABLE
        if( total >= (1 << 14) && nlanes <= 256 )
        {
            uchar CV_DECL_ALIGNED(CV_SIMD_WIDTH) tab[256];
            for( int j = 0; j < 256; j += nlanes )
                v_store_aligned(tab + j, vx_load(lut + j));
            for( ; i <= total - 2*nlanes; i += 2*nlanes )
            {
                v_uint8 r0 = v_lut(tab, vx_load(src + i));
                v_uint8 r1 = v_lut(tab, vx_load(src + i + nlanes));
                v_store(dst + i, r0);
                v_store(dst + i + nlanes, r1);
            }
        }
#endif
        for( ; i <= total - nlanes; i += nlanes )
        {
            v_uint8 idx = vx_load(src + i);
            v_uint8 result = v_lut(lut, idx);
            v_store(dst + i, result);
        }
#elif CV_LUT8U_X86_PSHUFB
        if( total >= CV_LUT8U_PSHUFB_MIN_LEN )
        {
            const int nlanes = VTraits<v_uint8>::vlanes();
            LUT8uPshufbTable tab;
            tab.init(lut);
            for( ; i <= total - nlanes; i += nlanes )
            {
                v_uint8 idx = vx_load(src + i);
                v_store(dst + i, tab.lookup(idx));
            }
        }
#endif
        for( ; i < total; i++ )
            dst[i] = lut[src[i]];
    }
#if CV_LUT8U_SIMD || CV_LUT8U_X86_PSHUFB
    else if( cn == 3 )
    {
        // Deinterleave the 3-channel LUT into per-channel tables
        uchar CV_DECL_ALIGNED(64) lut0[256], lut1[256], lut2[256];
        const int nlanes = VTraits<v_uint8>::vlanes();
        {
            unsigned j = 0;
            for( ; j + (unsigned)nlanes <= 256; j += (unsigned)nlanes )
            {
                v_uint8 a, b, c;
                v_load_deinterleave(lut + j * 3, a, b, c);
                v_store(lut0 + j, a);
                v_store(lut1 + j, b);
                v_store(lut2 + j, c);
            }
            for( ; j < 256; j++ )
            {
                const unsigned idx = j * 3;
                lut0[j] = lut[idx];
                lut1[j] = lut[idx + 1];
                lut2[j] = lut[idx + 2];
            }
        }
        int i = 0;
#if CV_LUT8U_SIMD
        for( ; i <= total - nlanes*3; i += nlanes*3 )
        {
            v_uint8 r, g, b;
            v_load_deinterleave(src + i, r, g, b);
            r = v_lut(lut0, r);
            g = v_lut(lut1, g);
            b = v_lut(lut2, b);
            v_store_interleave(dst + i, r, g, b);
        }
#else
        if( total >= CV_LUT8U_PSHUFB_MIN_LEN * 3 )
        {
            LUT8uPshufbTable tab0, tab1, tab2;
            tab0.init(lut0);
            tab1.init(lut1);
            tab2.init(lut2);
            for( ; i <= total - nlanes*3; i += nlanes*3 )
            {
                v_uint8 r, g, b;
                v_load_deinterleave(src + i, r, g, b);
                r = tab0.lookup(r);
                g = tab1.lookup(g);
                b = tab2.lookup(b);
                v_store_interleave(dst + i, r, g, b);
            }
        }
#endif
        for( ; i < total; i += 3 )
        {
            dst[i]   = lut0[src[i]];
            dst[i+1] = lut1[src[i+1]];
            dst[i+2] = lut2[src[i+2]];
        }
    }
#endif
    else
    {
        for( int i = 0; i < total; i += cn )
            for( int k = 0; k < cn; k++ )
                dst[i+k] = lut[src[i+k]*cn + k];
    }
}

void LUT16u_( const uchar* src, const ushort* lut, ushort* dst, int len, int cn, int lutcn )
{
    const int total = len * cn;

    if( lutcn == 1 )
    {
        int i = 0;
#if CV_LUT8U_SIMD || (CV_LUT8U_X86_PSHUFB >= 256)
#if CV_LUT8U_X86_PSHUFB >= 256
        if( total >= CV_LUT8U_PSHUFB_MIN_LEN )
#endif
        {
            // Split ushort LUT into low-byte and high-byte tables,
            // then use two byte lookups + interleave.
            uchar CV_DECL_ALIGNED(64) lut_lo[256], lut_hi[256];
            for( int j = 0; j < 256; j++ )
            {
                lut_lo[j] = (uchar)(lut[j]);
                lut_hi[j] = (uchar)(lut[j] >> 8);
            }
            const int nlanes8 = VTraits<v_uint8>::vlanes();
            const int nlanes16 = VTraits<v_uint16>::vlanes();
#if CV_LUT8U_SIMD
            for( ; i <= total - nlanes8; i += nlanes8 )
            {
                v_uint8 idx = vx_load(src + i);
                v_uint8 lo = v_lut(lut_lo, idx);
                v_uint8 hi = v_lut(lut_hi, idx);
                // Zip low and high bytes: [l0,h0,l1,h1,...] -> ushort values on little-endian
                v_uint8 res0, res1;
                v_zip(lo, hi, res0, res1);
                v_store(dst + i, v_reinterpret_as_u16(res0));
                v_store(dst + i + nlanes16, v_reinterpret_as_u16(res1));
            }
#else
            LUT8uPshufbTable tab_lo, tab_hi;
            tab_lo.init(lut_lo);
            tab_hi.init(lut_hi);
            for( ; i <= total - nlanes8; i += nlanes8 )
            {
                v_uint8 idx = vx_load(src + i);
                v_uint8 lo, hi;
                tab_lo.lookup_pair(idx, tab_hi, lo, hi);
                v_uint8 res0, res1;
                v_zip(lo, hi, res0, res1);
                v_store(dst + i, v_reinterpret_as_u16(res0));
                v_store(dst + i + nlanes16, v_reinterpret_as_u16(res1));
            }
#endif
        }
#endif
        for( ; i < total; i++ )
            dst[i] = lut[src[i]];
    }
    else
    {
        for( int i = 0; i < total; i += cn )
            for( int k = 0; k < cn; k++ )
                dst[i+k] = lut[src[i+k]*cn + k];
    }
}

#endif // CV_CPU_OPTIMIZATION_DECLARATIONS_ONLY

CV_CPU_OPTIMIZATION_NAMESPACE_END
} // namespace cv
