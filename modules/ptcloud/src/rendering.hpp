// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html

#ifndef OPENCV_PTCLOUD_RENDERING_HPP
#define OPENCV_PTCLOUD_RENDERING_HPP

#include "opencv2/core.hpp"

namespace cv { namespace detail {

float normalizedFarDepth(double zNear, double zFar);
void linearizeRasterizedDepth(Mat& depth, double zNear, double zFar);

}} // namespace cv::detail

#endif
