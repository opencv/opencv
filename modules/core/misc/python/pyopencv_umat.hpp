#ifdef HAVE_OPENCV_CORE

#include "opencv2/core/mat.hpp"

typedef std::vector<Range> vector_Range;

CV_PY_TO_CLASS(UMat)
CV_PY_FROM_CLASS(UMat)

template<>
bool pyopencv_to(PyObject* o, PyInputArray_<cv::UMat>& dst, const ArgInfo& info)
{
    dst.is_scalar = false;
    if (!o || o == Py_None)
        return true;

    cv::Ptr<cv::UMat>* uptr = nullptr;
    if (pyopencv_UMat_getp(o, uptr))
    {
        if (uptr && *uptr)
            dst.arr = **uptr;
        return true;
    }

    PyInputArray_<cv::Mat> tmp;
    if (!pyopencv_to(o, tmp, info))
        return false;
    if (tmp.is_scalar)
    {
        dst.scalar = tmp.scalar;
        dst.is_scalar = true;
        return true;
    }
    tmp.arr.copyTo(dst.arr);
    return true;
}

static bool cv_mappable_to(const Ptr<Mat>& src, Ptr<UMat>& dst)
{
    //dst.reset(new UMat(src->getUMat(ACCESS_RW)));
    dst.reset(new UMat());
    src->copyTo(*dst);
    return true;
}

static void* cv_UMat_queue()
{
    return cv::ocl::Queue::getDefault().ptr();
}

static void* cv_UMat_context()
{
    return cv::ocl::Context::getDefault().ptr();
}

static Mat cv_UMat_get(const UMat* _self)
{
    Mat m;
    m.allocator = &GetNumpyAllocator();
    _self->copyTo(m);
    return m;
}

#endif
