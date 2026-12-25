// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#ifndef OPENCV_PTCLOUD_HASH_TSDF_RAYCAST_TEST_HPP
#define OPENCV_PTCLOUD_HASH_TSDF_RAYCAST_TEST_HPP

#include "opencv2/core/cvdef.h"

namespace cv { namespace detail {

struct HashTsdfRaycastTestState
{
    enum Path { NotExecuted, Original, Rasterized };

    bool disableRasterization = false;
    Path path = NotExecuted;
};

CV_EXPORTS HashTsdfRaycastTestState& getHashTsdfRaycastTestState();

}} // namespace cv::detail

#endif
