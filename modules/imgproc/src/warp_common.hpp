// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#ifndef __OPENCV_IMGPROC_WARP_COMMON_HPP__
#define __OPENCV_IMGPROC_WARP_COMMON_HPP__

#include <algorithm>
#include <cstring>

#include "opencv2/core/hal/intrin.hpp"

#include "warp_common.vector.hpp"
#include "warp_common.scalar.hpp"

namespace cv {

typedef void (*ImgWarpFunc)(const float* x, const float* y, int len,
                            const void* src, size_t srcstep, Size size,
                            void* dst, const float* params,
                            int borderType, const void* borderVal, int channels);

ImgWarpFunc getImgWarpFunc(int type, int interpolation);

// Interpolates a run of pixels whose whole footprint lies inside the source.
using RemapBilinearHalfFunc = void (*)(const hfloat* src, size_t step, hfloat* dst,
                                       const short* xy, const ushort* fractions,
                                       const float* weights, int length, const Point& offset, int channels);

// Interpolates one pixel whose whole 8x8 footprint lies inside the source.
using RemapLanczosHalfFunc = void (*)(const hfloat* src, size_t step, const float* weights,
                                      hfloat* dst, int channels);

#if CV_SIMD128 && CV_FP16 && (CV_NEON || CV_AVX2)
static inline v_float32x4 loadBilinearFourHalf(const hfloat* source)
{
#if CV_AVX2
    // F16C expands four halves. The generic SSE expansion loads eight.
    return v_float32x4(_mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(source))));
#else
    return v_load_expand(source);
#endif
}

// Writes exactly three halves without passing them through the stack.
static inline void storeThreeHalf(const v_float32x4& rgb, hfloat* dst)
{
#if CV_AVX2
    const __m128i halves = _mm_cvtps_ph(rgb.val, _MM_FROUND_TO_NEAREST_INT);
    const uint32_t first = static_cast<uint32_t>(_mm_cvtsi128_si32(halves));
    const uint16_t last = static_cast<uint16_t>(_mm_extract_epi16(halves, 2));
#else
    const uint16x4_t halves = vreinterpret_u16_f16(vcvt_f16_f32(rgb.val));
    const uint32_t first = vget_lane_u32(vreinterpret_u32_u16(halves), 0);
    const uint16_t last = vget_lane_u16(halves, 2);
#endif
    std::memcpy(static_cast<void*>(dst), &first, sizeof(first));
    std::memcpy(static_cast<void*>(dst + 2), &last, sizeof(last));
}
#endif

// Constant sizes turn the common channel counts into plain loads and stores; a memcpy of a
// runtime size this small would be inlined as a slow string move.
static inline void copyHalfPixel(const hfloat* src, hfloat* dst, int channels)
{
    switch (channels)
    {
    case 2:
        std::memcpy(static_cast<void*>(dst), src, 2*sizeof(hfloat));
        break;
    case 3:
        std::memcpy(static_cast<void*>(dst), src, 3*sizeof(hfloat));
        break;
    case 4:
        std::memcpy(static_cast<void*>(dst), src, 4*sizeof(hfloat));
        break;
    default:
        std::copy_n(src, channels, dst);
    }
}

// Interpolate two adjacent RGB pixels from each row, then store three channels. With a following pixel
// still to be written, a single four-half store is cheaper and its last sample is overwritten.
static inline void bilinearHalfRGB(const hfloat* top, const hfloat* bottom,
                                   float w0, float w1, float w2, float w3, hfloat* dst, bool nextFollows = false)
{
#if CV_SIMD128 && CV_FP16 && (CV_NEON || CV_AVX2)
    // These four-half loads collectively read only the six samples in each row.
    const v_float32x4 tl = loadBilinearFourHalf(top);
    const v_float32x4 tr = v_rotate_right<1>(loadBilinearFourHalf(top + 2));
    const v_float32x4 bl = loadBilinearFourHalf(bottom);
    const v_float32x4 br = v_rotate_right<1>(loadBilinearFourHalf(bottom + 2));
    v_float32x4 sum = v_add(v_mul(tl, v_setall_f32(w0)), v_mul(tr, v_setall_f32(w1)));
    sum = v_add(sum, v_mul(bl, v_setall_f32(w2)));
    sum = v_add(sum, v_mul(br, v_setall_f32(w3)));
    if (nextFollows)
        v_pack_store(dst, sum);
    else
        storeThreeHalf(sum, dst);
#else
    CV_UNUSED(nextFollows);
    for (int c = 0; c < 3; ++c)
        dst[c] = hfloat(float(top[c])*w0 + float(top[c + 3])*w1 +
                        float(bottom[c])*w2 + float(bottom[c + 3])*w3);
#endif
}

}

#endif // __OPENCV_IMGPROC_WARP_COMMON_HPP__
