// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html
#pragma once

// Private header: small geometric helpers shared by the marker and fractal detectors of aruco2.

#include <opencv2/core.hpp>
#include "opencv2/imgproc.hpp"
#include <vector>

namespace cv {
namespace aruco2 {
namespace detail {

/** @brief Maps points of the unit square [0,1]x[0,1] to the quadrilateral given by 4 corners
 * (the unit square corners (0,0), (1,0), (1,1) and (0,1) go to out[0], out[1], out[2] and out[3]).
 */
struct Homographer {
    explicit Homographer(const std::vector<cv::Point2f> &out) {
        const std::vector<cv::Point2f> in = {cv::Point2f(0, 0), cv::Point2f(1, 0), cv::Point2f(1, 1), cv::Point2f(0, 1)};
        H = cv::getPerspectiveTransform(in, out);
    }
    cv::Point2f operator()(const cv::Point2f &p) const {
        const double *m = H.ptr<double>(0);
        const double a = m[0] * p.x + m[1] * p.y + m[2];
        const double b = m[3] * p.x + m[4] * p.y + m[5];
        const double c = m[6] * p.x + m[7] * p.y + m[8];
        return cv::Point2f(float(a / c), float(b / c));
    }
    cv::Mat H;
};

/** @brief Bilinear interpolation of a CV_8UC1 image at a subpixel position.
 *
 * Returns 0 when the 2x2 neighbourhood of the point is not fully inside the image.
 */
inline float getSubpixelValue(const cv::Mat &im_grey, const cv::Point2f &p) {
    const int ix = cvFloor(p.x);
    const int iy = cvFloor(p.y);
    // The 2x2 patch (ix..ix+1, iy..iy+1) must lie inside the image
    if (ix < 0 || iy < 0 || ix >= im_grey.cols - 1 || iy >= im_grey.rows - 1)
        return 0.0f;
    const float dx = p.x - ix;
    const float dy = p.y - iy;
    const uchar *ptr = im_grey.ptr<uchar>(iy) + ix;
    const size_t step = im_grey.step;
    const float top = ptr[0] + dx * (float(ptr[1]) - float(ptr[0]));
    const float bot = ptr[step] + dx * (float(ptr[step + 1]) - float(ptr[step]));
    return top + dy * (bot - top);
}

/** @brief Orders the 4 corners of a quadrilateral clockwise (in image coordinates, Y down),
 * keeping the first corner.
 */
inline void sortCornersClockwise(std::vector<cv::Point2f> &corners) {
    CV_DbgAssert(corners.size() == 4);
    const double dx1 = corners[1].x - corners[0].x;
    const double dy1 = corners[1].y - corners[0].y;
    const double dx2 = corners[2].x - corners[0].x;
    const double dy2 = corners[2].y - corners[0].y;
    // if the third point is on the left side of the line from the first to the second one,
    // the corners are anti-clockwise
    if ((dx1 * dy2) - (dy1 * dx2) < 0.0)
        std::swap(corners[1], corners[3]);
}

} // namespace detail
} // namespace aruco2
} // namespace cv
