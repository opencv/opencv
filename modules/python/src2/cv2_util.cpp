#include "cv2_util.hpp"
#include "opencv2/core.hpp"
#include "opencv2/core/utils/configuration.private.hpp"
#include "opencv2/core/utils/logger.hpp"

PyObject* opencv_error = NULL;
cv::TLSData<std::vector<std::string> > conversionErrorsTLS;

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

namespace {

PyObject* g_on_error_handler = NULL;

} // namespace

static int OnError(int status, const char *func_name, const char *err_msg, const char *file_name, int line, void *userdata)
{
    CV_UNUSED(userdata);
    PyEnsureGIL gil;

    PyObject *on_error = g_on_error_handler;
    if (on_error == NULL)
    {
        return 0;
    }
    Py_INCREF(on_error);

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

    Py_DECREF(on_error);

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

    // Release the previous handler only after unregistering or replacing the C callback.
    PyObject* old_on_error = g_on_error_handler;
    if (on_error == Py_None) {
        redirectError(NULL);
        g_on_error_handler = NULL;
    } else {
        Py_INCREF(on_error);
        g_on_error_handler = on_error;
        redirectError(OnError, NULL);
    }
    Py_XDECREF(old_on_error);

    Py_RETURN_NONE;
}
