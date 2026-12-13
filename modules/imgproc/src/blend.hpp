// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#ifndef OPENCV_IMGPROC_BLEND_HPP
#define OPENCV_IMGPROC_BLEND_HPP

#include <cstddef>
#include <climits>

namespace cv { namespace detail {

inline int blendLinearGetMaxChunkPixels(int cn)
{
    return INT_MAX / cn;
}

struct BlendLinearChunk
{
    int pixelOffset;
    int pixelCount;
    int width;
    std::size_t elementOffset;
};

inline bool blendLinearGetNextChunk(int cols, int cn, int maxChunkPixels,
                                    int& pixelOffset, BlendLinearChunk& chunk)
{
    CV_DbgAssert(cn > 0);
    CV_DbgAssert(maxChunkPixels > 0 && maxChunkPixels <= blendLinearGetMaxChunkPixels(cn));
    CV_DbgAssert(pixelOffset >= 0);

    if (pixelOffset >= cols)
        return false;

    const int remainingPixels = cols - pixelOffset;
    chunk.pixelOffset = pixelOffset;
    chunk.pixelCount = remainingPixels < maxChunkPixels ? remainingPixels : maxChunkPixels;
    chunk.width = chunk.pixelCount * cn;
    chunk.elementOffset = static_cast<std::size_t>(pixelOffset) * cn;
    pixelOffset += chunk.pixelCount;
    return true;
}

}} // namespace cv::detail

#endif // OPENCV_IMGPROC_BLEND_HPP
