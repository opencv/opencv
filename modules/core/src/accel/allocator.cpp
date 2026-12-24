// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

// Non-CPU HAL: device memory behind UMat. Copies and CPU access go through the calling thread's
// stream, so they come after the work that thread queued before.

#include "../precomp.hpp"
#include "../umatrix.hpp"
#include "accel_impl.hpp"

#ifndef _WIN32
#include <unistd.h>     // lseek
#endif

namespace cv {

// implemented in umatrix.cpp
void setSize(UMat& m, int _dims, const int* _sz, const size_t* _steps, bool autoSteps);
void finalizeHdr(UMat& m);

} // namespace cv

namespace cv { namespace accel { namespace detail {

namespace {

//! UMatData::allocatorFlags_
enum
{
    DEVICE_ONLY = 1,        // the memory came from Backend::allocateDeviceOnly()
    EXTERNAL = 2,           // others write it too: unmap() drops the host copy
    OLD_DEVICE_ONLY = 4     // so did userdata, the block exportDmaBuf() moved away from
};

inline Device::Impl* deviceOf(const UMatData* u)
{
    return static_cast<Device::Impl*>(u->allocatorContext.get());
}

//! the deleter of an import's allocatorContext: the rows of its image
struct ImportedImage
{
    size_t step, width, rows;
    void operator()(void*) const {}
};

//! Backend::allocateDeviceOnly() when @p deviceOnly, else allocate(); NULL when out of memory
inline void* allocateOn(Backend& b, int device, size_t size, bool deviceOnly)
{
    return deviceOnly ? b.allocateDeviceOnly(device, size) : b.allocate(device, size);
}

//! a header that keeps @p u alive, for Stream::retain()
UMat holderOf(UMatData* u)
{
    UMat m;
    m.u = u;
    m.addref();
    return m;
}

// calls fn(srcOffset, dstOffset, srcPitch, dstPitch, widthBytes, rows) per 2-D plane of an N-D
// region; as everywhere in MatAllocator, the last dimension's sizes and offsets are in bytes
template<typename Fn>
void forEachPlane(int dims, const size_t sz[], const size_t srcofs[], const size_t srcstep[],
                  const size_t dstofs[], const size_t dststep[], Fn fn)
{
    CV_Assert(dims >= 1 && dims <= CV_MAX_DIM);
    for (int i = 0; i < dims; i++)
        if (sz[i] == 0)
            return;
    size_t srcBase = 0, dstBase = 0;
    for (int i = 0; i < dims; i++)
    {
        if (srcofs)
            srcBase += srcofs[i] * (i < dims - 1 ? srcstep[i] : 1);
        if (dstofs)
            dstBase += dstofs[i] * (i < dims - 1 ? dststep[i] : 1);
    }
    const size_t width = sz[dims - 1];
    const size_t rows = dims >= 2 ? sz[dims - 2] : 1;
    const size_t srcPitch = dims >= 2 ? srcstep[dims - 2] : width;
    const size_t dstPitch = dims >= 2 ? dststep[dims - 2] : width;
    const int outer = dims - 2;     // dimensions iterated around the planes
    size_t idx[CV_MAX_DIM] = {0};
    for (;;)
    {
        size_t so = srcBase, dof = dstBase;
        for (int i = 0; i < outer; i++)
        {
            so += idx[i] * srcstep[i];
            dof += idx[i] * dststep[i];
        }
        fn(so, dof, srcPitch, dstPitch, width, rows);
        int i = outer - 1;
        for (; i >= 0; i--)
        {
            if (++idx[i] < sz[i])
                break;
            idx[i] = 0;
        }
        if (i < 0)
            break;
    }
}

} // namespace

UMatData* BackendAllocator::allocate(Device::Impl* dev, int dims, const int* sizes, int type, size_t* step,
                                     UMatUsageFlags usage) const
{
    size_t total = CV_ELEM_SIZE(type);
    for (int i = dims - 1; i >= 0; i--)
    {
        step[i] = total;
        total *= (size_t)sizes[i];
    }
    CV_Assert(total > 0);

    Backend& b = *dev->backend;
    bool deviceOnly = (usage & USAGE_ALLOCATE_DEVICE_MEMORY) != 0;
    void* handle = allocateOn(b, dev->index, total, deviceOnly);
    if (!handle)
    {
        // memory kept for this thread's finished work is given back first
        Stream& s = threadStream(dev);
        s.synchronize();
        s.releaseFinished();
        handle = allocateOn(b, dev->index, total, deviceOnly);
    }
    if (!handle && deviceOnly)
    {
        // a device's own memory, such as an integrated GPU's carve-out, can be full while the rest is not
        deviceOnly = false;
        handle = b.allocate(dev->index, total);
    }
    if (!handle)
        CV_Error_(Error::StsNoMem, ("accel: %s is out of memory (%llu bytes requested)",
                                    dev->name.c_str(), (unsigned long long)total));

    UMatData* u = new UMatData(this);
    u->flags |= UMatData::ACCEL_MEMORY;     // what getDevice() and UMat::getMat() test
    u->size = total;
    u->handle = handle;
    u->allocatorContext = std::shared_ptr<void>(dev, [](void*) {});    // devices live as long as the process
    u->allocatorFlags_ = deviceOnly ? DEVICE_ONLY : 0;
    u->data = u->origdata = deviceOnly ? 0 : (uchar*)b.hostAddress(dev->index, handle);
    if (!u->data)
        u->flags |= UMatData::COPY_ON_MAP;  // the host copy is made on the first CPU access
    return u;
}

UMatData* BackendAllocator::importDmaBuf(Device::Impl* dev, int fd, size_t size, size_t offset, size_t step,
                                         size_t width, size_t rows) const
{
    // only the image: Mat views must not reach the rest of the dma-buf, such as another plane
    const size_t span = step * (rows - 1) + width;
    bool shared = false;
    void* handle = dev->backend->importDmaBuf(dev->index, fd, size, offset, span, shared);
    if (!handle)
        return 0;

    std::shared_ptr<void> context;
    UMatData* u = 0;
    try
    {
        const ImportedImage image = { step, width, rows };
        context = std::shared_ptr<void>(dev, image);
        u = new UMatData(this);
    }
    catch (...)
    {
        dev->backend->deallocate(dev->index, handle);   // no UMatData owns the import yet
        throw;
    }
    u->flags |= UMatData::ACCEL_MEMORY | UMatData::USER_ALLOCATED;    // outputUsable() keeps such outputs in place
    u->size = span;
    u->handle = handle;
    u->allocatorContext = context;
    u->allocatorFlags_ = 0;     // deallocate() releases the import
    u->data = u->origdata = shared ? (uchar*)dev->backend->hostAddress(dev->index, handle) : 0;
    if (!u->data)
    {
        u->flags |= UMatData::COPY_ON_MAP;
        u->allocatorFlags_ |= EXTERNAL;
        u->markHostCopyObsolete(true);  // the bytes are on the device
    }
    return u;
}

UMatData* BackendAllocator::allocate(int, const int*, int, void*, size_t*, AccessFlag, UMatUsageFlags) const
{
    CV_Error(Error::StsNotImplemented, "accel: device data is created with UMat::createOn()");
}

bool BackendAllocator::allocate(UMatData*, AccessFlag, UMatUsageFlags) const
{
    return false;   // never takes over memory of another allocator (Mat::getUMat)
}

void BackendAllocator::deallocate(UMatData* u) const
{
    CV_Assert(u);
    CV_Assert(u->urefcount == 0);
    CV_Assert(u->refcount == 0 && "UMat deallocation error: some derived Mat is still alive");
    // device work using the memory holds references (Stream::retain), so it has finished
    Device::Impl* dev = deviceOf(u);
    if (u->copyOnMap())
        fastFree(u->data);
    if (u->allocatorFlags_ & DEVICE_ONLY)
        dev->backend->deallocateDeviceOnly(dev->index, u->handle);
    else
        dev->backend->deallocate(dev->index, u->handle);
    if (u->userdata)
    {
        if (u->allocatorFlags_ & OLD_DEVICE_ONLY)
            dev->backend->deallocateDeviceOnly(dev->index, u->userdata);
        else
            dev->backend->deallocate(dev->index, u->userdata);
        u->userdata = 0;
    }
    u->handle = 0;
    u->data = u->origdata = 0;
    delete u;
}

void BackendAllocator::map(UMatData* u, AccessFlag accessFlags) const
{
    CV_Assert(u && u->handle);
    UMatDataAutoLock lock(u);
    Device::Impl* dev = deviceOf(u);
    Stream& s = threadStream(dev);
    if (!u->copyOnMap())
    {
        s.synchronize();    // the CPU uses the device's own bytes
        s.releaseFinished();
        return;
    }
    if (!u->data)
        u->data = u->origdata = (uchar*)fastMalloc(u->size);
    if (u->hostCopyObsolete())
    {
        dev->backend->copy(dev->index, COPY_DEVICE_TO_HOST, DeviceRef(u->data), u->size,
                           DeviceRef(u->handle), u->size, u->size, 1, s);
        u->markHostCopyObsolete(false);
        s.releaseFinished();    // the copy waited for the work before it
    }
    // getMat() maps every view, so a later write view marks it here
    if (!!(accessFlags & ACCESS_WRITE))
        u->markDeviceCopyObsolete(true);
}

void BackendAllocator::unmap(UMatData* u) const
{
    CV_Assert(u);
    if (u->refcount == 0 && u->copyOnMap() && u->deviceCopyObsolete())
    {
        UMatDataAutoLock lock(u);
        Device::Impl* dev = deviceOf(u);
        // the bytes between an imported image's rows may belong to other wraps of the same dma-buf
        const ImportedImage* im = std::get_deleter<ImportedImage>(u->allocatorContext);
        const size_t step = im ? im->step : u->size;
        dev->backend->copy(dev->index, COPY_HOST_TO_DEVICE, DeviceRef(u->handle), step,
                           DeviceRef(u->data), step, im ? im->width : u->size, im ? im->rows : 1,
                           threadStream(dev));
        u->markDeviceCopyObsolete(false);
    }
    if (u->refcount == 0 && (u->allocatorFlags_ & EXTERNAL))
    {
        UMatDataAutoLock lock(u);
        u->markHostCopyObsolete(true);  // others may write it before the next CPU access
    }
    if (u->urefcount == 0 && u->refcount == 0)
        deallocate(u);
}

void BackendAllocator::download(UMatData* u, void* dst, int dims, const size_t sz[],
                                const size_t srcofs[], const size_t srcstep[],
                                const size_t dststep[]) const
{
    CV_Assert(u && dst);
    UMatDataAutoLock lock(u);
    Device::Impl* dev = deviceOf(u);
    Stream& s = threadStream(dev);
    if (!u->copyOnMap() || (u->data && !u->hostCopyObsolete()))
    {
        // the CPU reaches these bytes: shared memory or a current host copy
        if (!u->copyOnMap())
            s.synchronize();
        forEachPlane(dims, sz, srcofs, srcstep, 0, dststep,
                     [&](size_t so, size_t dof, size_t sp, size_t dp, size_t w, size_t rows) {
            for (size_t r = 0; r < rows; r++)
                memcpy((uchar*)dst + dof + r * dp, u->data + so + r * sp, w);
        });
        return;
    }
    forEachPlane(dims, sz, srcofs, srcstep, 0, dststep,
                 [&](size_t so, size_t dof, size_t sp, size_t dp, size_t w, size_t rows) {
        dev->backend->copy(dev->index, COPY_DEVICE_TO_HOST, DeviceRef(dst, dof), dp,
                           DeviceRef(u->handle, so), sp, w, rows, s);
    });
    s.releaseFinished();    // the copies waited for the work before them
}

void BackendAllocator::upload(UMatData* u, const void* src, int dims, const size_t sz[],
                              const size_t dstofs[], const size_t dststep[],
                              const size_t srcstep[]) const
{
    CV_Assert(u && src);
    UMatDataAutoLock lock(u);
    Device::Impl* dev = deviceOf(u);
    Stream& s = threadStream(dev);
    if (!u->copyOnMap() || u->refcount > 0)
    {
        // shared memory, or the host copy Mat views use; unmap() uploads it
        if (!u->copyOnMap())
            s.synchronize();
        forEachPlane(dims, sz, 0, srcstep, dstofs, dststep,
                     [&](size_t so, size_t dof, size_t sp, size_t dp, size_t w, size_t rows) {
            for (size_t r = 0; r < rows; r++)
                memcpy(u->data + dof + r * dp, (const uchar*)src + so + r * sp, w);
        });
        if (u->copyOnMap())
            u->markDeviceCopyObsolete(true);
        return;
    }
    forEachPlane(dims, sz, 0, srcstep, dstofs, dststep,
                 [&](size_t so, size_t dof, size_t sp, size_t dp, size_t w, size_t rows) {
        dev->backend->copy(dev->index, COPY_HOST_TO_DEVICE, DeviceRef(u->handle, dof), dp,
                           DeviceRef(src, so), sp, w, rows, s);
    });
    u->markHostCopyObsolete(true);
    u->markDeviceCopyObsolete(false);
}

void BackendAllocator::copy(UMatData* srcdata, UMatData* dstdata, int dims, const size_t sz[],
                            const size_t srcofs[], const size_t srcstep[],
                            const size_t dstofs[], const size_t dststep[], bool sync) const
{
    CV_Assert(srcdata && dstdata);
    Device::Impl* dev = deviceOf(srcdata);
    if (dev == deviceOf(dstdata) && srcdata->refcount == 0 && dstdata->refcount == 0)
    {
        UMatDataAutoLock lock(srcdata, dstdata);
        Stream& s = threadStream(dev);
        forEachPlane(dims, sz, srcofs, srcstep, dstofs, dststep,
                     [&](size_t so, size_t dof, size_t sp, size_t dp, size_t w, size_t rows) {
            dev->backend->copy(dev->index, COPY_DEVICE_TO_DEVICE, DeviceRef(dstdata->handle, dof), dp,
                               DeviceRef(srcdata->handle, so), sp, w, rows, s);
        });
        s.retain({ holderOf(srcdata), holderOf(dstdata) });
        dstdata->markHostCopyObsolete(true);
        if (sync)
            s.synchronize();
        return;
    }
    // across devices, or with Mat views alive: through host memory
    size_t tmpstep[CV_MAX_DIM] = {0};
    size_t total = sz[dims - 1];
    tmpstep[dims - 1] = 1;
    for (int k = dims - 2; k >= 0; k--)
    {
        tmpstep[k] = total;
        total *= sz[k];
    }
    AutoBuffer<uchar> tmp(total);
    download(srcdata, tmp.data(), dims, sz, srcofs, srcstep, tmpstep);
    upload(dstdata, tmp.data(), dims, sz, dstofs, dststep, tmpstep);
}

} // namespace detail

UMat wrapDmaBuf(const Device& device, int fd, Size size, int type, size_t step, size_t offset)
{
    CV_Assert(!device.empty() && "accel: wrapDmaBuf needs a device");
    CV_Assert(fd >= 0 && size.width > 0 && size.height > 0);
    type = CV_MAT_TYPE(type);
    const size_t row = (size_t)size.width * CV_ELEM_SIZE(type);
    if (step == Mat::AUTO_STEP)
        step = row;
    CV_Assert(step >= row && step % CV_ELEM_SIZE1(type) == 0 && offset % CV_ELEM_SIZE1(type) == 0);
    // offset + step * (height - 1) + row, refusing a step or offset that would wrap it
    const size_t rowsBefore = (size_t)(size.height - 1);
    CV_Assert((rowsBefore == 0 || step <= (SIZE_MAX - row) / rowsBefore) && "accel: the dma-buf step is too large");
    const size_t span = step * rowsBefore + row;
    CV_Assert(offset <= SIZE_MAX - span && "accel: the dma-buf offset is too large");
    const size_t needed = offset + span;
    size_t bufferSize = 0;
#ifndef _WIN32
    const off_t end = ::lseek(fd, 0, SEEK_END);   // the size of a dma-buf
    if (end > 0)
        bufferSize = (size_t)end;
#endif
    if (bufferSize == 0)
        CV_Error(Error::StsBadArg, "accel: cannot tell the size of the dma-buf");
    if (needed > bufferSize)
        CV_Error_(Error::StsOutOfRange, ("accel: the image needs %llu bytes, the dma-buf has %llu",
                                         (unsigned long long)needed, (unsigned long long)bufferSize));

    Device::Impl* dev = device.impl();
    UMatData* u = dev->allocator->importDmaBuf(dev, fd, bufferSize, offset, step, row, (size_t)size.height);
    if (!u)
        CV_Error_(Error::StsNotImplemented, ("accel: %s cannot import dma-bufs", dev->name.c_str()));

    // a UMat header over the import, as Mat::getUMat() builds one
    const int sizes[] = { size.height, size.width };
    const size_t steps[] = { step, (size_t)CV_ELEM_SIZE(type) };
    UMat m;
    m.flags = type | UMat::MAGIC_VAL;
    cv::setSize(m, 2, sizes, steps, false);
    cv::finalizeHdr(m);
    m.u = u;
    m.addref();
    return m;
}

int exportDmaBuf(const UMat& m)
{
    const Device device = getDevice(m);
    if (device.empty())
        CV_Error(Error::StsBadArg, "accel: exportDmaBuf needs a UMat in device memory");
    UMatData* u = m.u;
    if (u->refcount > 0)
        CV_Error(Error::StsError, "accel: release the Mat views of a UMat before exporting it");
    if (u->flags & UMatData::USER_ALLOCATED)
        CV_Error(Error::StsBadArg, "accel: a wrapped dma-buf is shared through the fd it was wrapped from");
    if (u->deviceCopyObsolete())
        u->currAllocator->unmap(u);     // what the CPU wrote goes to the device first
    UMatDataAutoLock lock(u);
    Device::Impl* dev = device.impl();
    Stream& s = detail::threadStream(dev);
    s.synchronize();
    s.releaseFinished();
    void* handle = u->handle;
    const int fd = dev->backend->exportDmaBuf(dev->index, handle, u->size);
    if (fd < 0)
        CV_Error_(Error::StsNotImplemented, ("accel: %s cannot export its memory as a dma-buf", dev->name.c_str()));
    if (handle != u->handle)
    {
        // the backend copied it to memory it can export
        CV_Assert(!(u->flags & UMatData::USER_ALLOCATED) && "accel: wrapped memory never moves");
        // other threads' queued work may still use the old block; deallocate() frees it
        CV_Assert(!u->userdata);
        u->userdata = u->handle;
        if (u->allocatorFlags_ & detail::DEVICE_ONLY)
            u->allocatorFlags_ = (u->allocatorFlags_ & ~detail::DEVICE_ONLY) | detail::OLD_DEVICE_ONLY;
        u->handle = handle;
        if (!u->copyOnMap())
        {
            u->data = u->origdata = 0;  // pointed into the old memory; the CPU goes through a host copy now
            u->flags |= UMatData::COPY_ON_MAP;
        }
    }
    if (u->copyOnMap())
    {
        u->allocatorFlags_ |= detail::EXTERNAL;
        u->markHostCopyObsolete(true);  // someone else may write it from now on
    }
    return fd;
}

}} // namespace cv::accel
