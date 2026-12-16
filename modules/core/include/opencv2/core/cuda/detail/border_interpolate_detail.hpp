// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#ifndef OPENCV_CUDA_BORDER_INTERPOLATE_DETAIL_HPP
#define OPENCV_CUDA_BORDER_INTERPOLATE_DETAIL_HPP

//! @cond IGNORED

namespace cv { namespace cuda { namespace device
{
    // Match cv::borderInterpolate() for BORDER_REFLECT_101 across arbitrary distances,
    // including |i| >= len, len <= 1, and INT_MIN without signed overflow.
#ifdef __CUDACC__
    __host__ __device__ __forceinline__
#else
    inline
#endif
    int brdReflect101Index(int i, int len)
    {
        if (len <= 1)
            return 0;
        if (static_cast<unsigned>(i) < static_cast<unsigned>(len))
            return i;
        const unsigned period = 2u * static_cast<unsigned>(len - 1);
        const unsigned u = i < 0 ? (0u - static_cast<unsigned>(i)) : static_cast<unsigned>(i);
        const unsigned m = u % period;
        return static_cast<int>(m < static_cast<unsigned>(len) ? m : period - m);
    }

    // Match cv::borderInterpolate() for BORDER_REFLECT across arbitrary distances,
    // including |i| >= len, len <= 1, and INT_MIN without signed overflow.
#ifdef __CUDACC__
    __host__ __device__ __forceinline__
#else
    inline
#endif
    int brdReflectIndex(int i, int len)
    {
        if (len <= 1)
            return 0;
        if (static_cast<unsigned>(i) < static_cast<unsigned>(len))
            return i;
        const unsigned period = 2u * static_cast<unsigned>(len);
        const unsigned u = i < 0 ? ~static_cast<unsigned>(i) : static_cast<unsigned>(i);
        const unsigned m = u % period;
        return static_cast<int>(m < static_cast<unsigned>(len) ? m : period - 1u - m);
    }

    // Match cv::borderInterpolate() for BORDER_WRAP across arbitrary distances,
    // including i < -len, len <= 1, and INT_MIN without signed overflow.
#ifdef __CUDACC__
    __host__ __device__ __forceinline__
#else
    inline
#endif
    int brdWrapIndex(int i, int len)
    {
        if (len <= 1)
            return 0;
        if (static_cast<unsigned>(i) < static_cast<unsigned>(len))
            return i;
        const unsigned ulen = static_cast<unsigned>(len);
        if (i >= 0)
            return static_cast<int>(static_cast<unsigned>(i) % ulen);
        const unsigned rem = (0u - static_cast<unsigned>(i)) % ulen;
        return rem == 0u ? 0 : static_cast<int>(ulen - rem);
    }
}}} // namespace cv { namespace cuda { namespace device

//! @endcond

#endif // OPENCV_CUDA_BORDER_INTERPOLATE_DETAIL_HPP
