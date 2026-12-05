// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#ifndef OPENCV_CORE_ACCEL_GPU_JIT_IMPL_HPP
#define OPENCV_CORE_ACCEL_GPU_JIT_IMPL_HPP

#include "runtime.hpp"
#include "gpu/common.hpp"
#include "opencv2/core/utils/logger.hpp"
#include "accel_jit_sources.hpp"
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

#ifdef CV_ACCEL_GPU_HIP
#include <hip/hiprtc.h>
#define CV_RTC(name) hiprtc##name
#define CV_RTC_SUCCESS HIPRTC_SUCCESS
#define CV_RTC_CODE_SIZE hiprtcGetCodeSize
#define CV_RTC_CODE hiprtcGetCode
typedef hipModule_t JitModule;
typedef hipFunction_t JitFunction;
typedef hipCtx_t JitContext;
#else
#include <cuda.h>
#include <nvrtc.h>
#define CV_RTC(name) nvrtc##name
#define CV_RTC_SUCCESS NVRTC_SUCCESS
#define CV_RTC_CODE_SIZE nvrtcGetPTXSize
#define CV_RTC_CODE nvrtcGetPTX
typedef CUmodule JitModule;
typedef CUfunction JitFunction;
typedef CUcontext JitContext;
#endif

namespace cv { namespace accel { namespace CV_GPU_NS { namespace kernels {
namespace {

struct JitProgram
{
    CV_RTC(Program) program = 0;
    ~JitProgram() { if (program) CV_RTC(DestroyProgram)(&program); }
};

struct JitEntry
{
    JitModule module = 0;
    JitFunction function = 0;
};

// Each loaded module belongs to its context. Keep it alive for queued asynchronous launches,
// like the runtime's AOT modules. Failed compilations are not cached.
struct JitCache
{
    std::mutex mutex;
    std::map<JitContext, std::map<std::string, JitEntry> > contexts;
};

CV_GPU(Error_t) jitLaunch(const char* family, const char* kernel, int elementBytes, bool wide,
                          dim3 grid, dim3 block, void** args, CV_GPU(Stream_t) stream)
{
    int device = 0;
    CV_GPU(Error_t) error = CV_GPU(GetDevice)(&device);
    if (error != CV_GPU(Success))
        return error;
    JitContext context = 0;
#ifdef CV_ACCEL_GPU_HIP
    error = hipCtxGetCurrent(&context);
    if (error != hipSuccess)
        return error;
    if (!context)
    {
        error = hipFree(0);
        if (error != hipSuccess)
            return error;
        error = hipCtxGetCurrent(&context);
        if (error != hipSuccess)
            return error;
    }
#else
    if (cuCtxGetCurrent(&context) != CUDA_SUCCESS)
        return cudaErrorInvalidValue;
    if (!context)
    {
        error = cudaFree(0);
        if (error != cudaSuccess)
            return error;
        if (cuCtxGetCurrent(&context) != CUDA_SUCCESS)
            return cudaErrorInvalidValue;
    }
#endif
    std::ostringstream expression;
    expression << "&cv::accel::" << CVAUX_STR(CV_GPU_NS) << "::kernels::" << kernel
               << "<cv::accel::" << CVAUX_STR(CV_GPU_NS) << "::kernels::"
               << (wide ? "Elem<" : "Bytes<") << elementBytes << "> >";
    const std::string name = expression.str();
    static JitCache cache;
    JitFunction function = 0;
    {
        std::lock_guard<std::mutex> lock(cache.mutex);
        std::map<std::string, JitEntry>& entries = cache.contexts[context];
        std::map<std::string, JitEntry>::const_iterator it = entries.find(name);
        if (it != entries.end())
            function = it->second.function;
        else
        {
            cvGpuDeviceProp prop;
            error = CV_GPU(GetDeviceProperties)(&prop, device);
            if (error != CV_GPU(Success))
                return error;
            std::ostringstream arch;
#ifdef CV_ACCEL_GPU_HIP
            arch << "--gpu-architecture=" << prop.gcnArchName;
#else
            arch << "--gpu-architecture=compute_" << prop.major << prop.minor;
#endif
            const std::string architecture = arch.str();
            const char* options[] = { "--std=c++11", architecture.c_str() };
            // RTC sees only device code; the host launchers below use the same family headers.
            const std::string source = std::string(
                "#define CV_ACCEL_GPU_JIT_DEVICE\n#define CV_GPU_NS ") + CVAUX_STR(CV_GPU_NS) +
                "\ntypedef decltype(sizeof(0)) size_t;\nnamespace cv { namespace accel { namespace " + CVAUX_STR(CV_GPU_NS) +
                " { namespace kernels { const int BLOCK_X=32, BLOCK_Y=8; }}}}\n" +
                primitives_hpp + (std::string(family) == "flip" ? core_src_flip_kernels_hpp : core_src_transpose_kernels_hpp);
            JitProgram program;
            CV_RTC(Result) result = CV_RTC(CreateProgram)(&program.program, source.c_str(), family, 0, 0, 0);
            if (result == CV_RTC_SUCCESS)
                result = CV_RTC(AddNameExpression)(program.program, name.c_str());
            if (result == CV_RTC_SUCCESS)
                result = CV_RTC(CompileProgram)(program.program, 2, options);
            if (result != CV_RTC_SUCCESS)
            {
                CV_LOG_ERROR(NULL, "Non-CPU HAL " << CV_GPU_RUNTIME << " JIT: " << CV_RTC(GetErrorString)(result));
                size_t size = 0;
                if (program.program && CV_RTC(GetProgramLogSize)(program.program, &size) == CV_RTC_SUCCESS && size)
                {
                    std::vector<char> log(size, 0);
                    if (CV_RTC(GetProgramLog)(program.program, log.data()) == CV_RTC_SUCCESS)
                        CV_LOG_ERROR(NULL, "Non-CPU HAL " << CV_GPU_RUNTIME << " JIT: " << log.data());
                }
                return CV_GPU(ErrorInvalidValue);
            }
            const char* lowered = 0;
            size_t codeSize = 0;
            if (CV_RTC(GetLoweredName)(program.program, name.c_str(), &lowered) != CV_RTC_SUCCESS ||
                CV_RTC_CODE_SIZE(program.program, &codeSize) != CV_RTC_SUCCESS || !codeSize)
                return CV_GPU(ErrorInvalidValue);
            std::vector<char> code(codeSize);
            if (CV_RTC_CODE(program.program, code.data()) != CV_RTC_SUCCESS)
                return CV_GPU(ErrorInvalidValue);
            JitEntry entry;
#ifdef CV_ACCEL_GPU_HIP
            error = hipModuleLoadData(&entry.module, code.data());
            if (error != hipSuccess)
                return error;
            error = hipModuleGetFunction(&entry.function, entry.module, lowered);
            if (error != hipSuccess)
            {
                hipModuleUnload(entry.module);
                return error;
            }
#else
            if (cuModuleLoadData(&entry.module, code.data()) != CUDA_SUCCESS)
                return cudaErrorInvalidPtx;
            if (cuModuleGetFunction(&entry.function, entry.module, lowered) != CUDA_SUCCESS)
            {
                cuModuleUnload(entry.module);
                return cudaErrorInvalidDeviceFunction;
            }
#endif
            entries.insert(std::make_pair(name, entry));
            function = entry.function;
        }
    }
#ifdef CV_ACCEL_GPU_HIP
    return hipModuleLaunchKernel(function, grid.x, grid.y, grid.z, block.x, block.y, block.z,
                                 0, stream, args, 0);
#else
    return cuLaunchKernel(function, grid.x, grid.y, grid.z, block.x, block.y, block.z,
                          0, stream, args, 0) == CUDA_SUCCESS ? cudaSuccess : cudaErrorLaunchFailure;
#endif
}

} // namespace

std::atomic<int>& launchFailureCountdown()
{
    static std::atomic<int> n(0);
    return n;
}

}}}} // namespace cv::accel::CV_GPU_NS::kernels

#define CV_ACCEL_GPU_JIT_HOST
#include "gpu/primitives.hpp"
#include "gpu/core/src/kernels.hpp"
#include "gpu/core/src/flip.kernels.hpp"
#include "gpu/core/src/transpose.kernels.hpp"

#undef CV_RTC
#undef CV_RTC_SUCCESS
#undef CV_RTC_CODE_SIZE
#undef CV_RTC_CODE
#endif
