#define NO_IMPORT_ARRAY  // the numpy C-API table is imported once, in cv2.cpp
#define PY_ARRAY_UNIQUE_SYMBOL opencv_ARRAY_API

#include "cv2_util.hpp"
#include "opencv2/core.hpp"
#include "opencv2/core/utils/configuration.private.hpp"
#include "opencv2/core/utils/logger.hpp"

// NumPy 2.x headers provide PyDataType_ELSIZE() as an inline function, not a macro;
// 1.x headers expose the field directly.
#if NPY_ABI_VERSION < 0x02000000
#define PyDataType_ELSIZE(descr) ((descr)->elsize)
#endif

PyObject* opencv_error = NULL;
cv::TLSData<std::vector<std::string> > conversionErrorsTLS;

int cvDepthToNumpyType(int depth)
{
    switch (depth)
    {
    case CV_8U:   return NPY_UBYTE;
    case CV_8S:   return NPY_BYTE;
    case CV_16U:  return NPY_USHORT;
    case CV_16S:  return NPY_SHORT;
    case CV_32U:  return NPY_UINT32;
    case CV_32S:  return NPY_INT32;
    case CV_64U:  return NPY_UINT64;
    case CV_64S:  return NPY_INT64;
    case CV_32F:  return NPY_FLOAT;
    case CV_64F:  return NPY_DOUBLE;
    case CV_16F:  return NPY_HALF;
    case CV_Bool: return NPY_BOOL;
    default:
        CV_Error(cv::Error::StsNotImplemented,
                 cv::format("Mat depth %d has no corresponding NumPy dtype", depth));
    }
}

namespace {

// Dtypes registered by ml_dtypes on import. Their type numbers depend on registration order,
// so they are resolved by name; OpenCV never imports ml_dtypes itself.
struct NonConventionalDtype
{
    int depth;
    const char* name;
    int itemsize;
};

const NonConventionalDtype kNonConventionalDtypes[] = {
    { CV_16BF,         "bfloat16",        2 },
    { CV_8F_E4M3FN,    "float8_e4m3fn",   1 },
    { CV_8F_E4M3FNUZ,  "float8_e4m3fnuz", 1 },
};
const int kNumNonConventionalDtypes =
    sizeof(kNonConventionalDtypes) / sizeof(kNonConventionalDtypes[0]);

bool g_useExactNumpyDtypes = false;

// Process-lifetime cache, accessed under the GIL. Misses are not cached, so a later
// `import ml_dtypes` still takes effect.
PyArray_Descr* g_nonConventionalDescrs[kNumNonConventionalDtypes] = {};

PyArray_Descr* nonConventionalDescr(int idx)
{
    if (!g_nonConventionalDescrs[idx])
    {
        const NonConventionalDtype& t = kNonConventionalDtypes[idx];
        PyObject* name = PyUnicode_FromString(t.name);
        PyArray_Descr* descr = nullptr;
        if (!name || !PyArray_DescrConverter(name, &descr))
            descr = nullptr;
        Py_XDECREF(name);
        PyErr_Clear();
        // Reject a same-named dtype with another layout.
        if (descr && (descr->type_num < NPY_USERDEF || PyDataType_ELSIZE(descr) != t.itemsize))
        {
            Py_DECREF(descr);
            descr = nullptr;
        }
        g_nonConventionalDescrs[idx] = descr;
    }
    return g_nonConventionalDescrs[idx];
}

int nonConventionalIndex(int depth)
{
    for (int i = 0; i < kNumNonConventionalDtypes; i++)
        if (kNonConventionalDtypes[i].depth == depth)
            return i;
    return -1;
}

}  // namespace

void setUseExactNumpyDtypes(bool flag)
{
    g_useExactNumpyDtypes = flag;
}

bool useExactNumpyDtypes()
{
    return g_useExactNumpyDtypes;
}

bool isNonConventionalDepth(int depth)
{
    return nonConventionalIndex(depth) >= 0;
}

PyArray_Descr* nonConventionalDescrForCvDepth(int depth)
{
    const int idx = nonConventionalIndex(depth);
    if (!g_useExactNumpyDtypes || idx < 0)
        return nullptr;
    return nonConventionalDescr(idx);
}

int nonConventionalTypeToCvDepth(int typenum)
{
    if (typenum < NPY_USERDEF)
        return -1;
    for (int i = 0; i < kNumNonConventionalDtypes; i++)
    {
        PyArray_Descr* descr = nonConventionalDescr(i);
        if (descr && descr->type_num == typenum)
            return kNonConventionalDtypes[i].depth;
    }
    return -1;
}

int numpyTypeToCvDepth(int typenum)
{
    // Only canonical NPY_* values may be used as case labels: the fixed-width
    // aliases (NPY_INT32, NPY_INT64, ...) expand to these and would collide.
    switch (typenum)
    {
    case NPY_UBYTE:     return CV_8U;
    case NPY_BYTE:      return CV_8S;
    case NPY_USHORT:    return CV_16U;
    case NPY_SHORT:     return CV_16S;
    case NPY_UINT:      return CV_32U;
    case NPY_INT:       return CV_32S;
    case NPY_LONGLONG:  return CV_64S;
    case NPY_ULONGLONG: return CV_64U;
    // 'long' is 64-bit on LP64 but 32-bit on LLP64, so decide by size, not by name.
    case NPY_LONG:      return NPY_SIZEOF_LONG == 8 ? CV_64S : CV_32S;
    case NPY_ULONG:     return NPY_SIZEOF_LONG == 8 ? CV_64U : CV_32U;
    case NPY_HALF:      return CV_16F;
    case NPY_FLOAT:     return CV_32F;
    case NPY_DOUBLE:    return CV_64F;
    case NPY_BOOL:      return CV_Bool;
    default:            return -1;
    }
}

using namespace cv;

//======================================================================================================================

bool isPythonBindingsDebugEnabled()
{
    static bool param_debug = cv::utils::getConfigurationParameterBool("OPENCV_PYTHON_DEBUG", false);
    return param_debug;
}

void emit_failmsg(PyObject * exc, const char *msg)
{
    static bool param_debug = isPythonBindingsDebugEnabled();
    if (param_debug)
    {
        CV_LOG_WARNING(NULL, "Bindings conversion failed: " << msg);
    }
    PyErr_SetString(exc, msg);
}

int failmsg(const char *fmt, ...)
{
    char str[1000];

    va_list ap;
    va_start(ap, fmt);
    vsnprintf(str, sizeof(str), fmt, ap);
    va_end(ap);

    emit_failmsg(PyExc_TypeError, str);
    return 0;
}

PyObject* failmsgp(const char *fmt, ...)
{
    char str[1000];

    va_list ap;
    va_start(ap, fmt);
    vsnprintf(str, sizeof(str), fmt, ap);
    va_end(ap);

    emit_failmsg(PyExc_TypeError, str);
    return 0;
}

// Error texts can contain bytes that are not valid UTF-8 (for example a file name
// or an operator name read from a broken model file). Decoding them strictly
// returns NULL, so replace the bad bytes instead. With "replace" the decoding can
// only fail on MemoryError, in which case NULL is returned with the error set.
static PyObject* pyStringFromUtf8Lossy(const std::string& s)
{
#if PY_MAJOR_VERSION >= 3
    return PyUnicode_DecodeUTF8(s.c_str(), (Py_ssize_t)s.size(), "replace");
#else
    return PyString_FromString(s.c_str());
#endif
}

static void setCVErrorAttr(const char* name, PyObject* value)
{
    if (!value)
    {
        PyErr_Clear();
        return;
    }
    PyObject_SetAttrString(opencv_error, name, value);
    Py_DECREF(value);
}

void pyRaiseCVException(const cv::Exception &e)
{
    setCVErrorAttr("file", pyStringFromUtf8Lossy(e.file));
    setCVErrorAttr("func", pyStringFromUtf8Lossy(e.func));
    setCVErrorAttr("line", PyInt_FromLong(e.line));
    setCVErrorAttr("code", PyInt_FromLong(e.code));
    setCVErrorAttr("msg", pyStringFromUtf8Lossy(e.msg));
    setCVErrorAttr("err", pyStringFromUtf8Lossy(e.err));
    PyObject* what = pyStringFromUtf8Lossy(e.what());
    if (!what)
        return;  // MemoryError is already set
    PyErr_SetObject(opencv_error, what);
    Py_DECREF(what);
}

//======================================================================================================================

void pyRaiseCVOverloadException(const std::string& functionName)
{
    const std::vector<std::string>& conversionErrors = conversionErrorsTLS.getRef();
    const std::size_t conversionErrorsCount = conversionErrors.size();
    if (conversionErrorsCount > 0)
    {
        // In modern std libraries small string optimization is used = no dynamic memory allocations,
        // but it can be applied only for string with length < 18 symbols (in GCC)
        const std::string bullet = "\n - ";

        // Estimate required buffer size - save dynamic memory allocations = faster
        std::size_t requiredBufferSize = bullet.size() * conversionErrorsCount;
        for (std::size_t i = 0; i < conversionErrorsCount; ++i)
        {
            requiredBufferSize += conversionErrors[i].size();
        }

        // Only string concatenation is required so std::string is way faster than
        // std::ostringstream
        std::string errorMessage("Overload resolution failed:");
        errorMessage.reserve(errorMessage.size() + requiredBufferSize);
        for (std::size_t i = 0; i < conversionErrorsCount; ++i)
        {
            errorMessage += bullet;
            errorMessage += conversionErrors[i];
        }
        cv::Exception exception(Error::StsBadArg, errorMessage, functionName, "", -1);
        pyRaiseCVException(exception);
    }
    else
    {
        cv::Exception exception(Error::StsInternal, "Overload resolution failed, but no errors reported",
                                functionName, "", -1);
        pyRaiseCVException(exception);
    }
}

void pyPopulateArgumentConversionErrors()
{
    if (PyErr_Occurred())
    {
        PySafeObject exception_type;
        PySafeObject exception_value;
        PySafeObject exception_traceback;
        PyErr_Fetch(exception_type, exception_value, exception_traceback);
        PyErr_NormalizeException(exception_type, exception_value,
                                 exception_traceback);

        PySafeObject exception_message(PyObject_Str(exception_value));
        std::string message;
        getUnicodeString(exception_message, message);
        conversionErrorsTLS.getRef().push_back(std::move(message));
    }
}

//======================================================================================================================

static int OnError(int status, const char *func_name, const char *err_msg, const char *file_name, int line, void *userdata)
{
    PyGILState_STATE gstate;
    gstate = PyGILState_Ensure();

    PyObject *on_error = (PyObject*)userdata;

    // The texts can contain bytes that are not valid UTF-8, which Py_BuildValue("s") does not accept
    // (it returns NULL), so decode them with the bad bytes replaced.
    PyObject *py_func_name = pyStringFromUtf8Lossy(func_name ? func_name : "");
    PyObject *py_err_msg = pyStringFromUtf8Lossy(err_msg ? err_msg : "");
    PyObject *py_file_name = pyStringFromUtf8Lossy(file_name ? file_name : "");
    PyObject *args = NULL;
    if (py_func_name && py_err_msg && py_file_name)
        args = Py_BuildValue("iOOOi", status, py_func_name, py_err_msg, py_file_name, line);
    Py_XDECREF(py_func_name);
    Py_XDECREF(py_err_msg);
    Py_XDECREF(py_file_name);

    if (args == NULL) {
        PyErr_Print();  // out of memory, there is nothing to call the handler with
    } else {
        PyObject *r = PyObject_Call(on_error, args, NULL);
        if (r == NULL) {
            PyErr_Print();
        } else {
            Py_DECREF(r);
        }
        Py_DECREF(args);
    }

    PyGILState_Release(gstate);

    return 0; // The return value isn't used
}

PyObject *pycvRedirectError(PyObject*, PyObject *args, PyObject *kw)
{
    const char *keywords[] = { "on_error", NULL };
    PyObject *on_error;

    if (!PyArg_ParseTupleAndKeywords(args, kw, "O", (char**)keywords, &on_error))
        return NULL;

    if ((on_error != Py_None) && !PyCallable_Check(on_error))  {
        PyErr_SetString(PyExc_TypeError, "on_error must be callable");
        return NULL;
    }

    // Keep track of the previous handler parameter, so we can decref it when no longer used
    static PyObject* last_on_error = NULL;
    if (last_on_error) {
        Py_DECREF(last_on_error);
        last_on_error = NULL;
    }

    if (on_error == Py_None) {
        ERRWRAP2(redirectError(NULL));
    } else {
        last_on_error = on_error;
        Py_INCREF(last_on_error);
        ERRWRAP2(redirectError(OnError, last_on_error));
    }
    Py_RETURN_NONE;
}
