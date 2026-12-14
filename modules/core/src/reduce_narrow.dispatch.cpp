// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html

#include "precomp.hpp"

#include "reduce_narrow.simd.hpp"
#include "reduce_narrow.simd_declarations.hpp"

namespace cv {

typedef void (*ReduceSumFunc)(const Mat& src, Mat& dst);

static ReduceSumFunc getNarrowFunc(int op, int ddepth, int ncols)
{
    CV_INSTRUMENT_REGION();
    CV_CPU_DISPATCH(getReduceRNarrow8uKernel, (op, ddepth, ncols),
        CV_CPU_DISPATCH_MODES_ALL);
}

// Selects the single-pass kernel for a continuous 8-bit matrix that is 2..4 values wide, or null.
ReduceSumFunc getReduceRNarrow8uFunc(int dim, int sdepth, const Mat& src, int tempDepth, int op, int ddepth)
{
    const int ncols = src.cols*src.channels();
    if( dim != 0 || sdepth != CV_8U || !src.isContinuous() || tempDepth != ddepth || ncols < 2 || ncols > 4 )
        return nullptr;
    return getNarrowFunc(op, ddepth, ncols);
}

} // namespace cv
