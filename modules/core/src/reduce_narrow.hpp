// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html

#ifndef OPENCV_CORE_SRC_REDUCE_NARROW_HPP
#define OPENCV_CORE_SRC_REDUCE_NARROW_HPP

namespace cv {

typedef void (*ReduceSumFunc)(const Mat& src, Mat& dst);

// Selects the single-pass kernel for a continuous 8-bit matrix that is 2..4 values wide, or null.
ReduceSumFunc getReduceRNarrow8uFunc(int dim, int sdepth, const Mat& src, int tempDepth, int op, int ddepth);

} // namespace cv

#endif
