// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#ifndef OPENCV_HAL_NEON_FP16_MSVC_HPP
#define OPENCV_HAL_NEON_FP16_MSVC_HPP

// MSVC has no 16-bit float type, and _ARM64_DISTINCT_NEON_TYPES, which this build requires,
// hides the *_f16 names. The same instructions stay reachable as raw neon_*.

//! @cond IGNORED

#define __fp16 cv::hfloat
typedef __n64 float16x4_t;
typedef __n128 float16x8_t;
typedef __n128x2 float16x8x2_t;
typedef __n128x3 float16x8x3_t;
typedef __n128x4 float16x8x4_t;

template<typename D, typename S> __forceinline D cv_f16_cast(const S& s)
{
    D d; std::memcpy(&d, &s, sizeof(d)); return d;
}

#define vld1_f16(p) neon_ld1m_16((const __int16*)(p))
#define vld1q_f16(p) neon_ld1m_q16((const __int16*)(p))
#define vld2q_f16(p) neon_ld2m_q16((const __int16*)(p))
#define vld3q_f16(p) neon_ld3m_q16((const __int16*)(p))
#define vld4q_f16(p) neon_ld4m_q16((const __int16*)(p))
#define vst1_f16(p, v) neon_st1m_16((__int16*)(p), v)
#define vst1q_f16(p, v) neon_st1m_q16((__int16*)(p), v)
#define vst2q_f16(p, v) neon_st2m_q16((__int16*)(p), v)
#define vst3q_f16(p, v) neon_st3m_q16((__int16*)(p), v)
#define vst4q_f16(p, v) neon_st4m_q16((__int16*)(p), v)

#define vdup_n_f16(v) neon_dupr16(cv_f16_cast<short>((cv::hfloat)(v)))
#define vdupq_n_f16(v) neon_dupqr16(cv_f16_cast<short>((cv::hfloat)(v)))
#define vgetq_lane_f16(v, lane) cv_f16_cast<cv::hfloat>(neon_dups16q(v, lane))
#define vget_low_f16(v) neon_dups64q(v, 0)
#define vget_high_f16(v) neon_dups64q(v, 1)
#define vcombine_f16 neon_combine
#define vextq_f16 neon_extq16
#define vzip1q_f16 neon_zip1_q16
#define vzip2q_f16 neon_zip2_q16
#define vuzp1q_f16 neon_uzp1_q16
#define vuzp2q_f16 neon_uzp2_q16
#define vuzp1_f16 neon_uzp1_16
#define vuzp2_f16 neon_uzp2_16
#define vtrn1q_f16 neon_trn1_q16
#define vtrn2q_f16 neon_trn2_q16

#define vaddq_f16 neon_faddq16
#define vsubq_f16 neon_fsubq16
#define vmulq_f16 neon_fmulq16
#define vdivq_f16 neon_fdivq16
#define vminq_f16 neon_fminq16
#define vmaxq_f16 neon_fmaxq16
#define vabdq_f16 neon_fabdq16
#define vpaddq_f16 neon_faddpq16
#define vabsq_f16 neon_fabsq16
#define vsqrtq_f16 neon_fsqrtq16
#define vfmaq_f16 neon_fmlaq16
#define vfmaq_lane_f16 neon_fmlaqvind16
#define vmulq_lane_f16 neon_fmulqvind16

// MSVC has no vmaxvq_f16 and vminvq_f16
__forceinline cv::hfloat vmaxvq_f16(float16x8_t v)
{ v = neon_fmaxpq16(v, v); v = neon_fmaxpq16(v, v); return vgetq_lane_f16(neon_fmaxpq16(v, v), 0); }
__forceinline cv::hfloat vminvq_f16(float16x8_t v)
{ v = neon_fminpq16(v, v); v = neon_fminpq16(v, v); return vgetq_lane_f16(neon_fminpq16(v, v), 0); }

#define vceqq_f16(a, b) cv_f16_cast<uint16x8_t>(neon_fcmeqq16(a, b))
#define vcgeq_f16(a, b) cv_f16_cast<uint16x8_t>(neon_fcmgeq16(a, b))
#define vcgtq_f16(a, b) cv_f16_cast<uint16x8_t>(neon_fcmgtq16(a, b))
#define vcleq_f16(a, b) vcgeq_f16(b, a)
#define vcltq_f16(a, b) vcgtq_f16(b, a)
#define vbslq_f16(m, a, b) neon_bslq(cv_f16_cast<__n128>(m), a, b)

#define vcvt_f16_f32(a) neon_fcvtn_32(cv_f16_cast<__n128>(a))
#define vcvt_f32_f16(a) cv_f16_cast<float32x4_t>(neon_fcvtl_32(a))
#define vcvtq_f16_s16(a) neon_scvtfq16(cv_f16_cast<__n128>(a))
#define vcvtq_f16_u16(a) neon_ucvtfq16(cv_f16_cast<__n128>(a))
#define vcvtq_s16_f16(a) cv_f16_cast<int16x8_t>(neon_fcvtzsq16(a))
#define vcvtnq_s16_f16(a) cv_f16_cast<int16x8_t>(neon_fcvtnsq16(a))
#define vcvtmq_s16_f16(a) cv_f16_cast<int16x8_t>(neon_fcvtmsq16(a))
#define vcvtpq_s16_f16(a) cv_f16_cast<int16x8_t>(neon_fcvtpsq16(a))

#define CV_F16_REINTERPRET(suffix, type) \
__forceinline type vreinterpretq_##suffix##_f16(float16x8_t a) { return cv_f16_cast<type>(a); } \
__forceinline float16x8_t vreinterpretq_f16_##suffix(type a) { return cv_f16_cast<__n128>(a); }
CV_F16_REINTERPRET(u8, uint8x16_t)
CV_F16_REINTERPRET(s8, int8x16_t)
CV_F16_REINTERPRET(u16, uint16x8_t)
CV_F16_REINTERPRET(s16, int16x8_t)
CV_F16_REINTERPRET(u32, uint32x4_t)
CV_F16_REINTERPRET(s32, int32x4_t)
CV_F16_REINTERPRET(u64, uint64x2_t)
CV_F16_REINTERPRET(s64, int64x2_t)
CV_F16_REINTERPRET(f32, float32x4_t)
CV_F16_REINTERPRET(f64, float64x2_t)

//! @endcond

#endif // OPENCV_HAL_NEON_FP16_MSVC_HPP
