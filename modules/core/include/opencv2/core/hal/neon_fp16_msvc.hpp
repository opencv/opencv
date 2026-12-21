// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#ifndef OPENCV_HAL_NEON_FP16_MSVC_HPP
#define OPENCV_HAL_NEON_FP16_MSVC_HPP

// MSVC has no 16-bit float type, and its arm64_neon.h hides the *_f16 names when
// _ARM64_DISTINCT_NEON_TYPES is set, which OpenCV needs. The raw neon_* intrinsics stay available.

//! @cond IGNORED

#include <cstring>

#define __fp16 cv::hfloat

typedef __n64    float16x4_t;
typedef __n128   float16x8_t;
typedef __n128x2 float16x8x2_t;
typedef __n128x3 float16x8x3_t;
typedef __n128x4 float16x8x4_t;

namespace cv { namespace neon_fp16_msvc {
template<typename D, typename S> __forceinline D cast(const S& s)
{
    static_assert(sizeof(D) == sizeof(S), "size mismatch");
    D d; std::memcpy(&d, &s, sizeof(d)); return d;
}
}} // namespace

#define CV_MSVC_F16_CAST(type, v) cv::neon_fp16_msvc::cast<type>(v)

// memory
#define vld1_f16(p) neon_ld1m_16((const __int16*)(p))
#define vld1q_f16(p) neon_ld1m_q16((const __int16*)(p))
#define vld2q_f16(p) neon_ld2m_q16((const __int16*)(p))
#define vld3q_f16(p) neon_ld3m_q16((const __int16*)(p))
#define vld4q_f16(p) neon_ld4m_q16((const __int16*)(p))
#define vst1_f16(p, v) neon_st1m_16((__int16*)(p), (v))
#define vst1q_f16(p, v) neon_st1m_q16((__int16*)(p), (v))
#define vst2q_f16(p, v) neon_st2m_q16((__int16*)(p), (v))
#define vst3q_f16(p, v) neon_st3m_q16((__int16*)(p), (v))
#define vst4q_f16(p, v) neon_st4m_q16((__int16*)(p), (v))

// scalars and lanes
#define vdup_n_f16(v) neon_dupr16(CV_MSVC_F16_CAST(short, (cv::hfloat)(v)))
#define vdupq_n_f16(v) neon_dupqr16(CV_MSVC_F16_CAST(short, (cv::hfloat)(v)))
#define vgetq_lane_f16(v, lane) CV_MSVC_F16_CAST(cv::hfloat, neon_dups16q((v), (lane)))
#define vget_low_f16(v) neon_dups64q((v), 0)
#define vget_high_f16(v) neon_dups64q((v), 1)
#define vcombine_f16(lo, hi) neon_combine((lo), (hi))
#define vextq_f16(a, b, n) neon_extq16((a), (b), (n))

// arithmetic
#define vaddq_f16(a, b) neon_faddq16((a), (b))
#define vsubq_f16(a, b) neon_fsubq16((a), (b))
#define vmulq_f16(a, b) neon_fmulq16((a), (b))
#define vdivq_f16(a, b) neon_fdivq16((a), (b))
#define vminq_f16(a, b) neon_fminq16((a), (b))
#define vmaxq_f16(a, b) neon_fmaxq16((a), (b))
#define vabdq_f16(a, b) neon_fabdq16((a), (b))
#define vpaddq_f16(a, b) neon_faddpq16((a), (b))
#define vabsq_f16(a) neon_fabsq16(a)
#define vsqrtq_f16(a) neon_fsqrtq16(a)
#define vfmaq_f16(a, b, c) neon_fmlaq16((a), (b), (c))
#define vfmaq_lane_f16(a, b, v, lane) neon_fmlaqvind16((a), (b), (v), (lane))
#define vmulq_lane_f16(a, v, lane) neon_fmulqvind16((a), (v), (lane))
__forceinline cv::hfloat vmaxvq_f16(float16x8_t v)
{ v = neon_fmaxpq16(v, v); v = neon_fmaxpq16(v, v); return vgetq_lane_f16(neon_fmaxpq16(v, v), 0); }
__forceinline cv::hfloat vminvq_f16(float16x8_t v)
{ v = neon_fminpq16(v, v); v = neon_fminpq16(v, v); return vgetq_lane_f16(neon_fminpq16(v, v), 0); }

// permutations
#define vzip1q_f16(a, b) neon_zip1_q16((a), (b))
#define vzip2q_f16(a, b) neon_zip2_q16((a), (b))
#define vuzp1q_f16(a, b) neon_uzp1_q16((a), (b))
#define vuzp2q_f16(a, b) neon_uzp2_q16((a), (b))
#define vuzp1_f16(a, b) neon_uzp1_16((a), (b))
#define vuzp2_f16(a, b) neon_uzp2_16((a), (b))
#define vtrn1q_f16(a, b) neon_trn1_q16((a), (b))
#define vtrn2q_f16(a, b) neon_trn2_q16((a), (b))

// comparisons and selection
#define vceqq_f16(a, b) CV_MSVC_F16_CAST(uint16x8_t, neon_fcmeqq16((a), (b)))
#define vcgeq_f16(a, b) CV_MSVC_F16_CAST(uint16x8_t, neon_fcmgeq16((a), (b)))
#define vcgtq_f16(a, b) CV_MSVC_F16_CAST(uint16x8_t, neon_fcmgtq16((a), (b)))
#define vcleq_f16(a, b) vcgeq_f16(b, a)
#define vcltq_f16(a, b) vcgtq_f16(b, a)
#define vbslq_f16(m, a, b) neon_bslq(CV_MSVC_F16_CAST(__n128, m), (a), (b))

// conversions
#define vcvt_f16_f32(a) neon_fcvtn_32(CV_MSVC_F16_CAST(__n128, a))
#define vcvt_f32_f16(a) CV_MSVC_F16_CAST(float32x4_t, neon_fcvtl_32(a))
#define vcvtq_f16_s16(a) neon_scvtfq16(CV_MSVC_F16_CAST(__n128, a))
#define vcvtq_f16_u16(a) neon_ucvtfq16(CV_MSVC_F16_CAST(__n128, a))
#define vcvtq_s16_f16(a) CV_MSVC_F16_CAST(int16x8_t, neon_fcvtzsq16(a))
#define vcvtnq_s16_f16(a) CV_MSVC_F16_CAST(int16x8_t, neon_fcvtnsq16(a))
#define vcvtmq_s16_f16(a) CV_MSVC_F16_CAST(int16x8_t, neon_fcvtmsq16(a))
#define vcvtpq_s16_f16(a) CV_MSVC_F16_CAST(int16x8_t, neon_fcvtpsq16(a))

// functions, not macros: OpenCV declares fallback templates with some of these names
#define CV_MSVC_F16_REINTERPRET(type, suffix) \
__forceinline type vreinterpretq_##suffix##_f16(float16x8_t v) { return CV_MSVC_F16_CAST(type, v); } \
__forceinline float16x8_t vreinterpretq_f16_##suffix(type v) { return CV_MSVC_F16_CAST(__n128, v); }
CV_MSVC_F16_REINTERPRET(uint8x16_t, u8)
CV_MSVC_F16_REINTERPRET(int8x16_t, s8)
CV_MSVC_F16_REINTERPRET(uint16x8_t, u16)
CV_MSVC_F16_REINTERPRET(int16x8_t, s16)
CV_MSVC_F16_REINTERPRET(uint32x4_t, u32)
CV_MSVC_F16_REINTERPRET(int32x4_t, s32)
CV_MSVC_F16_REINTERPRET(uint64x2_t, u64)
CV_MSVC_F16_REINTERPRET(int64x2_t, s64)
CV_MSVC_F16_REINTERPRET(float32x4_t, f32)
CV_MSVC_F16_REINTERPRET(float64x2_t, f64)
#undef CV_MSVC_F16_REINTERPRET

//! @endcond

#endif // OPENCV_HAL_NEON_FP16_MSVC_HPP
