// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

// not precomp.hpp: in a build with CUDA too it brings in CUDA's runtime headers, whose vector
// types clash with HIP's
#include "cvconfig.h"
#include "accel_impl.hpp"

#ifdef HAVE_HIP

#define CV_ACCEL_GPU_HIP
#include "gpu/backend.impl.hpp"

#include <set>

namespace cv { namespace accel { namespace hip_impl {

namespace {

class HipBackend CV_FINAL : public GpuBackend
{
public:
    HipBackend()
    {
        for (size_t i = 0; i < devs_.size(); i++)
        {
            GpuDevice& d = *devs_[i];
            d.shared = d.prop.integrated && d.prop.canMapHostMemory;
        }
    }

    String name() const CV_OVERRIDE { return "hip"; }

    void* importDmaBuf(int device, int fd, size_t size, bool& shared) CV_OVERRIDE
    {
        DeviceGuard g(device);
        hipExternalMemoryHandleDesc desc;
        memset(&desc, 0, sizeof(desc));
        desc.type = hipExternalMemoryHandleTypeOpaqueFd;
        desc.handle.fd = fd;
        desc.size = size;
        hipExternalMemory_t mem = 0;
        hipError_t r = hipImportExternalMemory(&mem, &desc);
        if (r != hipSuccess)
        {
            (void)hipGetLastError();
            CV_LOG_WARNING(NULL, "accel(hip): importing a dma-buf failed: " << hipGetErrorString(r));
            return 0;
        }
        hipExternalMemoryBufferDesc buf;
        memset(&buf, 0, sizeof(buf));
        buf.size = size;
        void* p = 0;
        r = hipExternalMemoryGetMappedBuffer(&p, mem, &buf);
        if (r != hipSuccess)
        {
            (void)hipGetLastError();
            CV_LOG_WARNING(NULL, "accel(hip): mapping a dma-buf failed: " << hipGetErrorString(r));
            (void)hipDestroyExternalMemory(mem);
            return 0;
        }
        std::lock_guard<std::mutex> lock(importsMutex_);
        imports_[p] = mem;
        shared = false;     // a device pointer, not a CPU address: the CPU goes through copies
        return p;
    }

    void deallocate(int device, void* handle) CV_OVERRIDE
    {
        hipExternalMemory_t mem = 0;
        bool moved = false;
        {
            std::lock_guard<std::mutex> lock(importsMutex_);
            std::map<void*, hipExternalMemory_t>::iterator it = imports_.find(handle);
            if (it != imports_.end())
            {
                mem = it->second;
                imports_.erase(it);
            }
            else
                moved = moved_.erase(handle) != 0;
        }
        if (moved)
        {
            const hipError_t r = hipFree(handle);
            if (r != hipSuccess)
            {
                (void)hipGetLastError();
                CV_LOG_WARNING(NULL, "accel(hip): freeing exported memory failed: " << hipGetErrorString(r));
            }
            return;
        }
        if (!mem)
        {
            GpuBackend::deallocate(device, handle);
            return;
        }
        // called while UMats are released: report failures, never throw; both calls work from any device
        hipError_t r = hipFree(handle);
        if (r == hipSuccess)
            r = hipDestroyExternalMemory(mem);
        if (r != hipSuccess)
        {
            (void)hipGetLastError();
            CV_LOG_WARNING(NULL, "accel(hip): releasing a dma-buf import failed: " << hipGetErrorString(r));
        }
    }

    int exportDmaBuf(int device, void*& handle, size_t size) CV_OVERRIDE
    {
        DeviceGuard g(device);
        // ROCr cuts requests below 2 MiB out of a shared block, and HIP drops their offset in the dma-buf
        const size_t ownBlock = (size_t)2 << 20;
        bool imported, whole;
        {
            std::lock_guard<std::mutex> lock(importsMutex_);
            imported = imports_.count(handle) != 0;
            whole = imported || size >= ownBlock || moved_.count(handle) != 0;
        }
        int fd = whole ? exportRange(handle, size) : -1;
        if (fd >= 0)
            return fd;
        if (imported)
            return -1;  // someone else's memory never moves
        // a slice of a shared block: copy it to a block of its own
        void* p = 0;
        const hipError_t r = hipMalloc(&p, std::max(size, ownBlock));
        if (r != hipSuccess)
        {
            (void)hipGetLastError();
            CV_LOG_WARNING(NULL, "accel(hip): allocating memory to export failed: " << hipGetErrorString(r));
            return -1;
        }
        if (hipMemcpy(p, handle, size, hipMemcpyDeviceToDevice) == hipSuccess &&
            hipStreamSynchronize(0) == hipSuccess)  // done before OpenCV frees the old memory
            fd = exportRange(p, size);
        if (fd < 0)
        {
            (void)hipGetLastError();
            (void)hipFree(p);
            return -1;
        }
        std::lock_guard<std::mutex> lock(importsMutex_);
        moved_.insert(p);
        handle = p;
        return fd;
    }

private:
    //! a dma-buf fd of [p, p + size), -1 when HIP cannot export it
    static int exportRange(void* p, size_t size)
    {
#if HIP_VERSION_MAJOR >= 7
        int fd = -1;
        if (hipMemGetHandleForAddressRange(&fd, (hipDeviceptr_t)p, size, hipMemRangeHandleTypeDmaBufFd, 0) != hipSuccess)
        {
            (void)hipGetLastError();
            return -1;
        }
        return fd;
#else
        CV_UNUSED(p); CV_UNUSED(size);
        return -1;
#endif
    }

    std::mutex importsMutex_;
    std::map<void*, hipExternalMemory_t> imports_;     // device pointers of dma-buf imports
    std::set<void*> moved_;                             // blocks of their own that exportDmaBuf() copied memory to
};

} // namespace

Ptr<Backend> createHipBackend()
{
    return makePtr<HipBackend>();
}

}}} // namespace cv::accel::hip_impl

#endif // HAVE_HIP
