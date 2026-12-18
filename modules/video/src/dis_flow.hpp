// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html

#ifndef OPENCV_VIDEO_DIS_FLOW_HPP
#define OPENCV_VIDEO_DIS_FLOW_HPP

namespace cv {
namespace detail {

// Inputs of one DIS patch inverse search pass (see PatchInverseSearch_ParBody)
struct DISPatchSearchArgs
{
    int w, h, ws, hs;
    int patch_size, patch_stride, border_size;
    int grad_descent_iter, num_iter, stripe_sz;
    bool use_mean_normalization, use_spatial_propagation;
    float *Ux, *Uy;                 // input dense flow
    float *Sx, *Sy;                 // output sparse flow
    uchar *I0, *I1;
    short *I0x, *I0y;
    float *xx, *yy, *xy, *x, *y;    // precomputed structure tensor and gradient sums
    float *initial_Ux, *initial_Uy; // temporal candidates, NULL if not used
};

} // namespace detail
} // namespace cv

#endif
