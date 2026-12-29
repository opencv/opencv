// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html
// Copyright (C) 2026, Advanced Micro Devices, Inc., all rights reserved.

#include "precomp.hpp"

#include "lut.simd.hpp"
#include "lut.simd_declarations.hpp" // defines CV_CPU_DISPATCH_MODES_ALL=AVX512_ICL,...,BASELINE based on CMakeLists.txt content

namespace cv {

namespace {

typedef void (*LUT8uFunc)( const uchar*, const uchar*, uchar*, int, int, int );
typedef void (*LUT16uFunc)( const uchar*, const ushort*, ushort*, int, int, int );

static LUT8uFunc resolveLUT8uFunc()
{
#if CV_TRY_AVX512_ICL
    if (cv::checkHardwareSupport(CV_CPU_AVX512_ICL))
        return opt_AVX512_ICL::LUT8u_;
#endif
#if CV_TRY_AVX512_SKX
    if (cv::checkHardwareSupport(CV_CPU_AVX512_SKX))
        return opt_AVX512_SKX::LUT8u_;
#endif
#if CV_TRY_AVX2
    if (cv::checkHardwareSupport(CV_CPU_AVX2))
        return opt_AVX2::LUT8u_;
#endif
#if CV_TRY_SSE4_1
    if (cv::checkHardwareSupport(CV_CPU_SSE4_1))
        return opt_SSE4_1::LUT8u_;
#endif
    return cpu_baseline::LUT8u_;
}

static LUT16uFunc resolveLUT16uFunc()
{
#if CV_TRY_AVX512_ICL
    if (cv::checkHardwareSupport(CV_CPU_AVX512_ICL))
        return opt_AVX512_ICL::LUT16u_;
#endif
#if CV_TRY_AVX512_SKX
    if (cv::checkHardwareSupport(CV_CPU_AVX512_SKX))
        return opt_AVX512_SKX::LUT16u_;
#endif
    return cpu_baseline::LUT16u_;
}

} // namespace

void LUT8u_dispatch( const uchar* src, const uchar* lut, uchar* dst, int len, int cn, int lutcn );

void LUT8u_dispatch( const uchar* src, const uchar* lut, uchar* dst, int len, int cn, int lutcn )
{
    CV_INSTRUMENT_REGION();
    if (!cv::useOptimized())
    {
        cpu_baseline::LUT8u_(src, lut, dst, len, cn, lutcn);
        return;
    }
    static LUT8uFunc fn = resolveLUT8uFunc();
    fn(src, lut, dst, len, cn, lutcn);
}

void LUT16u_dispatch( const uchar* src, const ushort* lut, ushort* dst, int len, int cn, int lutcn );

void LUT16u_dispatch( const uchar* src, const ushort* lut, ushort* dst, int len, int cn, int lutcn )
{
    CV_INSTRUMENT_REGION();
    if (!cv::useOptimized())
    {
        cpu_baseline::LUT16u_(src, lut, dst, len, cn, lutcn);
        return;
    }
    static LUT16uFunc fn = resolveLUT16uFunc();
    fn(src, lut, dst, len, cn, lutcn);
}

} // namespace cv
