// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#ifndef OPENCV_CORE_ACCEL_GPU_JIT_IMPL_HPP
#define OPENCV_CORE_ACCEL_GPU_JIT_IMPL_HPP

#include "runtime.hpp"
#include "opencv2/core.hpp"
#include "gpu/common.hpp"
#include "opencv2/core/utils/logger.hpp"
#include "opencv2/core/utils/configuration.private.hpp"
#include "accel_jit_sources.hpp"
#include <array>
#include <cstring>
#include <mutex>
#include <sstream>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#ifdef CV_ACCEL_GPU_HIP
typedef hipModule_t JitModule;
typedef hipFunction_t JitFunction;
#ifdef CV_ACCEL_GPU_HAVE_RTC
#include <hip/hiprtc.h>
#define CV_RTC(name) hiprtc##name
#define CV_RTC_SUCCESS HIPRTC_SUCCESS
#define CV_RTC_CODE_SIZE GetCodeSize
#define CV_RTC_CODE GetCode
#endif
#else
// The optional CUDA JIT path is enabled only with CUDA 12.8+ runtime library loading.
typedef cudaLibrary_t JitModule;
typedef cudaKernel_t JitFunction;
#ifdef CV_ACCEL_GPU_HAVE_RTC
#include <nvrtc.h>
#define CV_RTC(name) nvrtc##name
#define CV_RTC_SUCCESS NVRTC_SUCCESS
#define CV_RTC_CODE_SIZE GetCUBINSize
#define CV_RTC_CODE GetCUBIN
#endif
#endif

namespace cv { namespace accel { namespace CV_GPU_NS { namespace kernels {
namespace {

const int elementSizes[] = { 1, 2, 3, 4, 6, 8, 12, 16, 24, 32 };
enum { SIZE_COUNT = sizeof(elementSizes) / sizeof(elementSizes[0]),
       FAMILY_COUNT = sizeof(accel_jit_families) / sizeof(accel_jit_families[0]) };

struct JitKey
{
    int kernel, size, aligned;
};

#ifdef CV_ACCEL_GPU_HAVE_RTC
// Each device owns its compiler handle. No compiler or driver library is linked into core.
class RtcApi
{
public:
#define RTC_ENTRY(name) decltype(&CV_RTC(name)) name = 0
    RTC_ENTRY(CreateProgram);
    RTC_ENTRY(DestroyProgram);
    RTC_ENTRY(AddNameExpression);
    RTC_ENTRY(CompileProgram);
    RTC_ENTRY(GetLoweredName);
    RTC_ENTRY(GetProgramLogSize);
    RTC_ENTRY(GetProgramLog);
    RTC_ENTRY(CV_RTC_CODE_SIZE);
    RTC_ENTRY(CV_RTC_CODE);
#undef RTC_ENTRY

    ~RtcApi()
    {
#ifdef _WIN32
        if (handle_) FreeLibrary(handle_);
#else
        if (handle_) dlclose(handle_);
#endif
    }

    bool load()
    {
#ifdef CV_ACCEL_GPU_HIP
        const String overridePath = utils::getConfigurationParameterString("OPENCV_ACCEL_HIPRTC_LIBRARY", "");
#ifdef _WIN32
        const String defaultPath = "hiprtc.dll";
#else
        const String defaultPath = "libhiprtc.so";
#endif
#ifdef OPENCV_ACCEL_HIP_RTC_PATH
        const String toolkitPath = OPENCV_ACCEL_HIP_RTC_PATH;
#else
        const String toolkitPath;
#endif
#else
        const String overridePath = utils::getConfigurationParameterString("OPENCV_ACCEL_NVRTC_LIBRARY", "");
#ifdef _WIN32
        const String defaultPath = format("nvrtc64_%d0_0.dll", CUDART_VERSION / 1000);
#else
        const String defaultPath = format("libnvrtc.so.%d", CUDART_VERSION / 1000);
#endif
#ifdef OPENCV_ACCEL_CUDA_RTC_PATH
        const String toolkitPath = OPENCV_ACCEL_CUDA_RTC_PATH;
#else
        const String toolkitPath;
#endif
#endif
        if (!overridePath.empty())
            open(overridePath); // explicit path is authoritative, including an intentionally absent library
        else
        {
            if (!toolkitPath.empty()) open(toolkitPath);
            if (!handle_) open(defaultPath);
        }
        if (!handle_) return false;
#define RTC_LOAD(name) name = reinterpret_cast<decltype(name)>(symbol(CVAUX_STR(CV_RTC(name)))); if (!name) return false
        RTC_LOAD(CreateProgram);
        RTC_LOAD(DestroyProgram);
        RTC_LOAD(AddNameExpression);
        RTC_LOAD(CompileProgram);
        RTC_LOAD(GetLoweredName);
        RTC_LOAD(GetProgramLogSize);
        RTC_LOAD(GetProgramLog);
        RTC_LOAD(CV_RTC_CODE_SIZE);
        RTC_LOAD(CV_RTC_CODE);
#undef RTC_LOAD
        return true;
    }
private:
    void open(const String& path)
    {
#ifdef _WIN32
        handle_ = LoadLibraryA(path.c_str());
#else
        handle_ = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
#endif
    }
    void* symbol(const char* name)
    {
#ifdef _WIN32
        return reinterpret_cast<void*>(GetProcAddress(handle_, name));
#else
        return dlsym(handle_, name);
#endif
    }
#ifdef _WIN32
    HMODULE handle_ = 0;
#else
    void* handle_ = 0;
#endif
};

struct JitProgram
{
    explicit JitProgram(RtcApi& api) : api(api) {}
    ~JitProgram() { if (program) api.DestroyProgram(&program); }
    RtcApi& api;
    CV_RTC(Program) program = 0;
};
#endif // CV_ACCEL_GPU_HAVE_RTC

struct JitFamily
{
    std::once_flag once;
    JitModule module = 0;
    JitFunction functions[2][SIZE_COUNT][2] = {};
    bool available = false; // failed compilation/load is cached as well
};

} // namespace

// Owned by GpuDevice, shared with its streams. There is no process-global mutable cache.
struct JitCache
{
    explicit JitCache(int device) : device(device) {}
    ~JitCache()
    {
        // A module must outlive every queued use, even after the last stream is destroyed.
        bool loaded = false;
        for (int f = 0; f < FAMILY_COUNT; ++f) loaded = loaded || families[f].module != 0;
        if (!loaded) return;
        int previous = device;
        if (CV_GPU(GetDevice)(&previous) != CV_GPU(Success)) (void)CV_GPU(GetLastError)();
        if (CV_GPU(SetDevice)(device) != CV_GPU(Success)) { (void)CV_GPU(GetLastError)(); return; }
        (void)CV_GPU(DeviceSynchronize)();
        for (int f = 0; f < FAMILY_COUNT; ++f)
            if (families[f].module)
            {
#ifdef CV_ACCEL_GPU_HIP
                (void)hipModuleUnload(families[f].module);
#else
                (void)cudaLibraryUnload(families[f].module);
#endif
            }
        if (previous != device) (void)CV_GPU(SetDevice)(previous);
    }

    void compile(int family)
    {
        JitFamily& entry = families[family];
        entry.available = compileFamily(family, entry);
        if (!entry.available)
        {
            if (entry.module)
            {
#ifdef CV_ACCEL_GPU_HIP
                (void)hipModuleUnload(entry.module);
#else
                (void)cudaLibraryUnload(entry.module);
#endif
                entry.module = 0;
            }
            (void)CV_GPU(GetLastError)();
            CV_LOG_WARNING(NULL, "accel(" CV_GPU_RUNTIME "): JIT of " << accel_jit_families[family][0]
                           << " failed on device " << device << "; the CPU runs it");
        }
    }

    bool compileFamily(int family, JitFamily& entry)
    {
#ifdef CV_ACCEL_GPU_HAVE_RTC
        std::call_once(compilerOnce, [this] { compilerAvailable = api.load(); });
        if (!compilerAvailable) return false;
        cvGpuDeviceProp prop;
        if (CV_GPU(GetDeviceProperties)(&prop, device) != CV_GPU(Success)) return false;
        std::ostringstream arch;
#ifdef CV_ACCEL_GPU_HIP
        arch << "--gpu-architecture=" << prop.gcnArchName;
#else
        arch << "--gpu-architecture=sm_" << prop.major << prop.minor;
#endif
        const std::string architecture = arch.str();
        const char* options[] = { "--std=c++11", architecture.c_str() };
        const std::string source = std::string(
            "#define CV_ACCEL_GPU_JIT_DEVICE\n#define CV_GPU_NS ") + CVAUX_STR(CV_GPU_NS) +
            "\ntypedef decltype(sizeof(0)) size_t;\n" + constants_hpp + primitives_hpp + accel_jit_families[family][1];
        JitProgram program(api);
        if (api.CreateProgram(&program.program, source.c_str(), accel_jit_families[family][0], 0, 0, 0) != CV_RTC_SUCCESS)
            return false;
        std::string names[2][SIZE_COUNT][2];
        // Compile all instances once per family/device, outside any global cache lock.
        for (int k = 0; k < 2; ++k)
            for (int n = 0; n < SIZE_COUNT; ++n)
                for (int a = 0; a < 2; ++a)
                {
                    std::ostringstream name;
                    name << "&cv::accel::" << CVAUX_STR(CV_GPU_NS) << "::kernels::"
                         << accel_jit_families[family][0] << (k ? "InplaceKernel" : "Kernel")
                         << "<cv::accel::" << CVAUX_STR(CV_GPU_NS) << "::kernels::"
                         << (a ? "Elem<" : "Bytes<") << elementSizes[n] << "> >";
                    names[k][n][a] = name.str();
                    if (api.AddNameExpression(program.program, names[k][n][a].c_str()) != CV_RTC_SUCCESS) return false;
                }
        if (api.CompileProgram(program.program, 2, options) != CV_RTC_SUCCESS)
        {
            size_t size = 0;
            if (api.GetProgramLogSize(program.program, &size) == CV_RTC_SUCCESS && size)
            {
                std::vector<char> log(size, 0);
                if (api.GetProgramLog(program.program, log.data()) == CV_RTC_SUCCESS)
                    CV_LOG_DEBUG(NULL, "accel(" CV_GPU_RUNTIME ") JIT: " << log.data());
            }
            return false;
        }
        size_t size = 0;
        if (api.CV_RTC_CODE_SIZE(program.program, &size) != CV_RTC_SUCCESS || !size) return false;
        std::vector<char> code(size);
        if (api.CV_RTC_CODE(program.program, code.data()) != CV_RTC_SUCCESS) return false;
#ifdef CV_ACCEL_GPU_HIP
        if (hipModuleLoadData(&entry.module, code.data()) != hipSuccess) return false;
#else
        if (cudaLibraryLoadData(&entry.module, code.data(), 0, 0, 0, 0, 0, 0) != cudaSuccess) return false;
#endif
        for (int k = 0; k < 2; ++k)
            for (int n = 0; n < SIZE_COUNT; ++n)
                for (int a = 0; a < 2; ++a)
                {
                    const char* lowered = 0;
                    if (api.GetLoweredName(program.program, names[k][n][a].c_str(), &lowered) != CV_RTC_SUCCESS) return false;
#ifdef CV_ACCEL_GPU_HIP
                    if (hipModuleGetFunction(&entry.functions[k][n][a], entry.module, lowered) != hipSuccess) return false;
#else
                    if (cudaLibraryGetKernel(&entry.functions[k][n][a], entry.module, lowered) != cudaSuccess) return false;
#endif
                }
        return true;
#else
        CV_UNUSED(family); CV_UNUSED(entry);
        return false;
#endif
    }

    const int device;
    std::array<JitFamily, FAMILY_COUNT> families;
#ifdef CV_ACCEL_GPU_HAVE_RTC
    RtcApi api;
    std::once_flag compilerOnce;
    bool compilerAvailable = false;
#endif
};

std::shared_ptr<JitCache> createJitCache(int device)
{
    return std::make_shared<JitCache>(device);
}

namespace {

CV_GPU(Error_t) jitLaunch(JitCache* cache, const char* family, int kernel, int elementBytes, bool wide,
                          dim3 grid, dim3 block, void** args, CV_GPU(Stream_t) stream)
{
    int familyIndex = -1;
    for (int i = 0; i < FAMILY_COUNT; ++i)
        if (std::strcmp(family, accel_jit_families[i][0]) == 0) { familyIndex = i; break; }
    CV_Assert(familyIndex >= 0 && "kernel family missing from _accel_families in modules/core/CMakeLists.txt");
    int sizeIndex = -1;
    for (int i = 0; i < SIZE_COUNT; ++i)
        if (elementSizes[i] == elementBytes) { sizeIndex = i; break; }
    CV_Assert(cache && sizeIndex >= 0 && kernel >= 0 && kernel < 2);
    const JitKey key = { kernel, sizeIndex, wide ? 1 : 0 };
    JitFamily& entry = cache->families[familyIndex];
    std::call_once(entry.once, &JitCache::compile, cache, familyIndex);
    if (!entry.available) return CV_GPU_ERROR_NO_KERNEL_IMAGE;
    JitFunction function = entry.functions[key.kernel][key.size][key.aligned];
#ifdef CV_ACCEL_GPU_HIP
    return hipModuleLaunchKernel(function, grid.x, grid.y, grid.z, block.x, block.y, block.z, 0, stream, args, 0);
#else
    return cudaLaunchKernel(reinterpret_cast<const void*>(function), grid, block, args, 0, stream);
#endif
}

} // namespace
}}}} // namespace cv::accel::CV_GPU_NS::kernels

#define CV_ACCEL_GPU_JIT_HOST
#include "gpu/primitives.hpp"
#include "gpu/core/src/kernels.hpp"
#include "gpu/core/src/flip.kernels.hpp"
#include "gpu/core/src/transpose.kernels.hpp"

#ifdef CV_ACCEL_GPU_HAVE_RTC
#undef CV_RTC
#undef CV_RTC_SUCCESS
#undef CV_RTC_CODE_SIZE
#undef CV_RTC_CODE
#endif
#endif
