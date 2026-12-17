// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html

#define  CV_DESCALE(x,n)     (((x) + (1 << ((n)-1))) >> (n))

namespace {

//constants for conversion from/to RGB and Gray, YUV, YCrCb according to BT.601
static const float B2YF = 0.114f;
static const float G2YF = 0.587f;
static const float R2YF = 0.299f;

enum
{
    gray_shift = 15,
    yuv_shift = 14,
    xyz_shift = 12,
    R2Y = 4899, // == R2YF*16384
    G2Y = 9617, // == G2YF*16384
    B2Y = 1868, // == B2YF*16384
    RY15 =  9798, // == R2YF*32768 + 0.5
    GY15 = 19235, // == G2YF*32768 + 0.5
    BY15 =  3735, // == B2YF*32768 + 0.5
    BLOCK_SIZE = 256
};

template<typename _Tp> struct ColorChannel
{
    typedef float worktype_f;
    static inline _Tp max() { return std::numeric_limits<_Tp>::max(); }
    static inline _Tp half() { return (_Tp)(max()/2 + 1); }
};

template<> struct ColorChannel<float>
{
    typedef float worktype_f;
    static inline float max() { return 1.f; }
    static inline float half() { return 0.5f; }
};

// in-place swap; works for sizeless scalable vector types, where std::swap may not compile
template<typename _Tp> static inline void v_swap(_Tp& a, _Tp& b)
{
    _Tp t = a; a = b; b = t;
}

/*template<> struct ColorChannel<double>
{
    typedef double worktype_f;
    static double max() { return 1.; }
    static double half() { return 0.5; }
};*/


template<int i0, int i1 = -1, int i2 = -1>
struct Set
{
    static inline bool contains(int i)
    {
        return (i == i0 || i == i1 || i == i2);
    }
    enum { v0 = i0, v1 = i1, v2 = i2 };
};

template<int i0, int i1>
struct Set<i0, i1, -1>
{
    static inline bool contains(int i)
    {
        return (i == i0 || i == i1);
    }
    enum { v0 = i0, v1 = i1, v2 = -1 };
};

template<int i0>
struct Set<i0, -1, -1>
{
    static inline bool contains(int i)
    {
        return (i == i0);
    }
    enum { v0 = i0, v1 = -1, v2 = -1 };
};

enum SizePolicy
{
    TO_YUV, FROM_YUV, FROM_UYVY, TO_UYVY, NONE
};

static inline std::string depthWithDtype(int depth)
{
    switch (depth)
    {
    case CV_8U:   return "CV_8U (uint8)";
    case CV_8S:   return "CV_8S (int8)";
    case CV_16U:  return "CV_16U (uint16)";
    case CV_16S:  return "CV_16S (int16)";
    case CV_32U:  return "CV_32U (uint32)";
    case CV_32S:  return "CV_32S (int32)";
    case CV_64U:  return "CV_64U (uint64)";
    case CV_64S:  return "CV_64S (int64)";
    case CV_32F:  return "CV_32F (float32)";
    case CV_64F:  return "CV_64F (float64)";
    case CV_16F:  return "CV_16F (float16)";
    case CV_Bool: return "CV_Bool (bool)";
    default:      return cv::depthToString(depth);
    }
}

template<typename VDepth>
static inline void checkCvtDepth(int depth)
{
    if (VDepth::contains(depth))
        return;

    std::string supported;
    const int vals[3] = { VDepth::v0, VDepth::v1, VDepth::v2 };
    for (int k = 0; k < 3; ++k)
    {
        if (vals[k] < 0)
            continue;
        if (!supported.empty())
            supported += ", ";
        supported += depthWithDtype(vals[k]);
    }
    CV_Error_(cv::Error::StsError, (
        "Unsupported depth of input image: %s. "
        "Supported depths for this conversion: %s. "
        "Convert the image to a supported depth/dtype before calling cvtColor.",
        depthWithDtype(depth).c_str(),
        supported.c_str()
    ));
}
template< typename VScn, typename VDcn, typename VDepth, SizePolicy sizePolicy = NONE >
struct CvtHelper
{
    CvtHelper(InputArray _src, OutputArray _dst, int dcn)
    {
        CV_Assert(!_src.empty());

        int stype = _src.type();
        scn = CV_MAT_CN(stype), depth = CV_MAT_DEPTH(stype);

        CV_CheckChannels(scn, VScn::contains(scn), "Invalid number of channels in input image");
        CV_CheckChannels(dcn, VDcn::contains(dcn), "Invalid number of channels in output image");
        checkCvtDepth<VDepth>(depth);

        if (_src.getObj() == _dst.getObj()) // inplace processing (#6653)
            _src.copyTo(src);
        else
            src = _src.getMat();
        Size sz = src.size();
        switch (sizePolicy)
        {
        case TO_YUV:
            CV_Assert( sz.width % 2 == 0 && sz.height % 2 == 0);
            dstSz = Size(sz.width, sz.height / 2 * 3);
            break;
        case FROM_YUV:
            CV_Assert( sz.width % 2 == 0 && sz.height % 3 == 0);
            dstSz = Size(sz.width, sz.height * 2 / 3);
            break;
        case FROM_UYVY:
        case TO_UYVY:
            CV_Assert( sz.width % 2 == 0);
            dstSz = sz;
            break;
        case NONE:
        default:
            dstSz = sz;
            break;
        }
        _dst.create(dstSz, CV_MAKETYPE(depth, dcn));
        dst = _dst.getMat();
    }
    Mat src, dst;
    int depth, scn;
    Size dstSz;
};


///////////////////////////// Top-level template function ////////////////////////////////

template <typename Cvt>
class CvtColorLoop_Invoker : public ParallelLoopBody
{
    typedef typename Cvt::channel_type _Tp;
public:

    CvtColorLoop_Invoker(const uchar * src_data_, size_t src_step_, uchar * dst_data_, size_t dst_step_, int width_, const Cvt& _cvt) :
        ParallelLoopBody(), src_data(src_data_), src_step(src_step_), dst_data(dst_data_), dst_step(dst_step_),
        width(width_), cvt(_cvt)
    {
    }

    virtual void operator()(const Range& range) const CV_OVERRIDE
    {
        CV_TRACE_FUNCTION();

        const uchar* yS = src_data + static_cast<size_t>(range.start) * src_step;
        uchar* yD = dst_data + static_cast<size_t>(range.start) * dst_step;

        for( int i = range.start; i < range.end; ++i, yS += src_step, yD += dst_step )
            cvt(reinterpret_cast<const _Tp*>(yS), reinterpret_cast<_Tp*>(yD), width);
    }

private:
    const uchar * src_data;
    const size_t src_step;
    uchar * dst_data;
    const size_t dst_step;
    const int width;
    const Cvt& cvt;

    CvtColorLoop_Invoker(const CvtColorLoop_Invoker&);  // = delete;
    const CvtColorLoop_Invoker& operator= (const CvtColorLoop_Invoker&);  // = delete;
};

template <typename Cvt> static inline
void CvtColorLoop(const uchar * src_data, size_t src_step, uchar * dst_data, size_t dst_step, int width, int height, const Cvt& cvt)
{
    CV_AVX_GUARD
    parallel_for_(Range(0, height),
                  CvtColorLoop_Invoker<Cvt>(src_data, src_step, dst_data, dst_step, width, cvt),
                  (width * height) / static_cast<double>(1<<16));
}

// run CvtColorLoop for CV_8U/CV_16U/CV_32F, building the per-depth functor via make(<typed tag>)
template <typename MakeCvt> static inline
void CvtColorLoopDepth(const uchar * src_data, size_t src_step, uchar * dst_data, size_t dst_step,
                       int width, int height, int depth, const MakeCvt& make)
{
    if( depth == CV_8U )
        CvtColorLoop(src_data, src_step, dst_data, dst_step, width, height, make(uchar(0)));
    else if( depth == CV_16U )
        CvtColorLoop(src_data, src_step, dst_data, dst_step, width, height, make(ushort(0)));
    else
        CvtColorLoop(src_data, src_step, dst_data, dst_step, width, height, make(float(0)));
}

} //namespace
