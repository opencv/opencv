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

namespace cv { namespace accel { namespace hip_impl {

namespace {

class HipBackend CV_FINAL : public GpuBackend
{
public:
    HipBackend() : tuning_(std::make_shared<KernelTuning>())
    {
        tuning_->add(flipTunable());
        tuning_->addPolicy("heuristic", &createHeuristicPolicy);
        for (size_t i = 0; i < devs_.size(); i++)
        {
            GpuDevice& d = *devs_[i];
            d.shared = d.prop.integrated && d.prop.canMapHostMemory;
            tuning_->setDevice(describeDevice((int)i, d.prop));
        }
    }

    String name() const CV_OVERRIDE { return "hip"; }

    Ptr<Stream> createStream(int device) CV_OVERRIDE
    {
        Ptr<GpuStream> stream = makePtr<GpuStream>(device, eventFlags(device), devs_[device]->jit);
        stream->tuning_ = tuning_;
        return stream;
    }

    void setTuning(const String& spec) CV_OVERRIDE
    {
        tuning_->setManual(spec);
    }

    void setSelectionPolicy(const String& name, const String& config) CV_OVERRIDE
    {
        tuning_->setPolicy(name, config);
    }

private:
    const std::shared_ptr<KernelTuning> tuning_;
};

} // namespace

Ptr<Backend> createHipBackend()
{
    return makePtr<HipBackend>();
}

}}} // namespace cv::accel::hip_impl

#endif // HAVE_HIP
