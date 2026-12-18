// Internal test support for BFMatcher OpenCL dispatch. Not installed.
#ifndef OPENCV_FEATURES2D_MATCHERS_TEST_HPP
#define OPENCV_FEATURES2D_MATCHERS_TEST_HPP

#ifdef OPENCV_FEATURES2D_TEST_HOOKS

#include "opencv2/core/cvdef.h"

namespace cv { namespace features2d { namespace test {

enum BFMatcherOclKernel
{
    BF_MATCH,
    BF_KNN_MATCH,
    BF_RADIUS_MATCH,
    BF_CROSS_CHECK_MATCH
};

struct BFMatcherOclEvent
{
    BFMatcherOclKernel kernel;
    int kercn;
};

typedef void (*BFMatcherOclCallback)(const BFMatcherOclEvent* event, void* userData);

struct BFMatcherOclObserver
{
    BFMatcherOclCallback callback;
    void* userData;
    bool forceCrossCheckFallback;
    bool callbackFailed;
};

// The observer and its userData must outlive the registration. The event pointer
// is valid only during the callback. Callbacks must not throw, invoke BFMatcher matching operations, or change observer registration.
// Nested registrations restore the prior observer.
CV_EXPORTS BFMatcherOclObserver* setBFMatcherOclObserver(BFMatcherOclObserver* observer);

}}} // namespace cv::features2d::test

#endif // OPENCV_FEATURES2D_TEST_HOOKS

#endif // OPENCV_FEATURES2D_MATCHERS_TEST_HPP
