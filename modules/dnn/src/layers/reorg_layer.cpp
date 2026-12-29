/*M ///////////////////////////////////////////////////////////////////////////////////////
//
//  IMPORTANT: READ BEFORE DOWNLOADING, COPYING, INSTALLING OR USING.
//
//  By downloading, copying, installing or using the software you agree to this license.
//  If you do not agree to this license, do not download, install,
//  copy or use the software.
//
//
//                           License Agreement
//                For Open Source Computer Vision Library
//
// Copyright (C) 2013, OpenCV Foundation, all rights reserved.
// Copyright (C) 2017, Intel Corporation, all rights reserved.
// Third party copyrights are property of their respective owners.
//
// Redistribution and use in source and binary forms, with or without modification,
// are permitted provided that the following conditions are met:
//
//   * Redistribution's of source code must retain the above copyright notice,
//     this list of conditions and the following disclaimer.
//
//   * Redistribution's in binary form must reproduce the above copyright notice,
//     this list of conditions and the following disclaimer in the documentation
//     and/or other materials provided with the distribution.
//
//   * The name of the copyright holders may not be used to endorse or promote products
//     derived from this software without specific prior written permission.
//
// This software is provided by the copyright holders and contributors "as is" and
// any express or implied warranties, including, but not limited to, the implied
// warranties of merchantability and fitness for a particular purpose are disclaimed.
// In no event shall the Intel Corporation or contributors be liable for any direct,
// indirect, incidental, special, exemplary, or consequential damages
// (including, but not limited to, procurement of substitute goods or services;
// loss of use, data, or profits; or business interruption) however caused
// and on any theory of liability, whether in contract, strict liability,
// or tort (including negligence or otherwise) arising in any way out of
// the use of this software, even if advised of the possibility of such damage.
//
//M*/

#include "../precomp.hpp"

#include <opencv2/dnn/shape_utils.hpp>
#include <opencv2/dnn/all_layers.hpp>

#ifdef HAVE_OPENCL
#include "opencl_kernels_dnn.hpp"
#endif

#include "../op_inf_engine.hpp"
#ifdef HAVE_DNN_NGRAPH
#include "../ie_ngraph.hpp"
#include <openvino/op/reorg_yolo.hpp>
#endif

#include "../op_cuda.hpp"
#ifdef HAVE_CUDA
#include "../cuda4dnn/primitives/reorg.hpp"
using namespace cv::dnn::cuda4dnn;
#endif

namespace cv
{
namespace dnn
{

class ReorgLayerImpl CV_FINAL : public ReorgLayer
{
    int reorgStride;
public:

    ReorgLayerImpl(const LayerParams& params)
    {
        setParamsFrom(params);

        reorgStride = params.get<int>("reorg_stride", 2);
        CV_Assert(reorgStride > 0);
        if ((uint64_t)reorgStride * (uint64_t)reorgStride > (uint64_t)INT_MAX)
            CV_Error(Error::StsOutOfRange, "Reorg layer reorg_stride^2 overflows int");
    }

    bool getMemoryShapes(const std::vector<MatShape> &inputs,
                         const int requiredOutputs,
                         std::vector<MatShape> &outputs,
                         std::vector<MatShape> &internals) const CV_OVERRIDE
    {
        CV_CheckEQ(inputs.size(), (size_t)1, "Reorg layer requires a single input");
        CV_CheckGE(requiredOutputs, 0, "Reorg layer requiredOutputs must be non-negative");
        if (requiredOutputs > 0)
            CV_CheckEQ(requiredOutputs, 1, "Reorg layer produces a single output");

        const MatShape& inpShape = inputs[0];
        CV_CheckEQ(inpShape.size(), (size_t)4, "Reorg layer expects a 4-dimensional input (N, C, H, W)");
        for (int i = 0; i < 4; ++i)
            CV_CheckGT(inpShape[i], 0, "Reorg layer input dimensions must be positive");
        CV_CheckEQ(inpShape[2] % reorgStride, 0, "Reorg layer input height must be divisible by reorg_stride");
        CV_CheckEQ(inpShape[3] % reorgStride, 0, "Reorg layer input width must be divisible by reorg_stride");

        const uint64_t outChannels = (uint64_t)inpShape[1] * (uint64_t)reorgStride * (uint64_t)reorgStride;
        if (outChannels > (uint64_t)INT_MAX)
            CV_Error(Error::StsOutOfRange, "Reorg layer output channels overflow int");

        outputs.assign(1, shape(
            inpShape[0],
            (int)outChannels,
            inpShape[2] / reorgStride,
            inpShape[3] / reorgStride));
        internals.clear();

        return false;
    }

    void getTypes(const std::vector<MatType>& inputs,
        const int requiredOutputs,
        const int requiredInternals,
        std::vector<MatType>& outputs,
        std::vector<MatType>& internals) const CV_OVERRIDE
    {
        CV_CheckEQ(inputs.size(), (size_t)1, "Reorg layer requires a single input");
        CV_CheckGE(requiredOutputs, 0, "Reorg layer requiredOutputs must be non-negative");
        if (requiredOutputs > 0)
            CV_CheckEQ(requiredOutputs, 1, "Reorg layer produces a single output");
        CV_CheckEQ(requiredInternals, 0, "Reorg layer uses no internal blobs");

        const MatType input = inputs[0];
        if (preferableTarget == DNN_TARGET_OPENCL_FP16)
            CV_CheckType(input, input == CV_16F || input == CV_8S || input == CV_8U || input == CV_32S || input == CV_64S, "");
        else
            CV_CheckType(input, input == CV_32F || input == CV_8S || input == CV_8U || input == CV_32S || input == CV_64S, "");

        outputs.assign(requiredOutputs, input);
        internals.clear();
    }

    virtual void finalize(InputArrayOfArrays inputs_arr, OutputArrayOfArrays outputs_arr) CV_OVERRIDE
    {
        std::vector<Mat> inputs, outputs;
        inputs_arr.getMatVector(inputs);
        outputs_arr.getMatVector(outputs);

        CV_CheckEQ(inputs.size(), (size_t)1, "Reorg layer requires a single input");
        CV_CheckEQ(outputs.size(), (size_t)1, "Reorg layer requires a single output");

        Mat inp = inputs[0];
        Mat out = outputs[0];
        CV_CheckEQ(inp.dims, 4, "Reorg layer expects a 4-dimensional input (N, C, H, W)");
        CV_CheckEQ(out.dims, 4, "Reorg layer expects a 4-dimensional output (N, C, H, W)");
        for (int i = 0; i < 4; ++i)
            CV_CheckGT(inp.size[i], 0, "Reorg layer input dimensions must be positive");
        CV_CheckEQ(inp.size[2] % reorgStride, 0, "Reorg layer input height must be divisible by reorg_stride");
        CV_CheckEQ(inp.size[3] % reorgStride, 0, "Reorg layer input width must be divisible by reorg_stride");

        const uint64_t strideSq = (uint64_t)reorgStride * (uint64_t)reorgStride;
        const uint64_t outChannels = (uint64_t)inp.size[1] * strideSq;
        CV_CheckEQ(out.size[0], inp.size[0], "Reorg layer output batch must match input batch");
        if (out.size[1] <= 0 || (uint64_t)out.size[1] != outChannels)
            CV_Error(Error::StsBadArg, "Reorg layer output channels mismatch");
        CV_CheckEQ(out.size[2], inp.size[2] / reorgStride, "Reorg layer output height mismatch");
        CV_CheckEQ(out.size[3], inp.size[3] / reorgStride, "Reorg layer output width mismatch");
        CV_CheckTypeEQ(out.type(), inp.type(), "Reorg layer output type must match input type");

        const uint64_t ch = (uint64_t)inp.size[1] * (uint64_t)inp.size[2];
        if (ch % strideSq != 0)
            CV_Error(Error::StsBadArg, "Reorg layer channels * height must be divisible by reorg_stride^2");
        const uint64_t permDim = ch / strideSq;
        if (permDim > (uint64_t)INT_MAX)
            CV_Error(Error::StsOutOfRange, "Reorg layer permute dimension overflows int");

        int batchSize = inp.size[0];

        LayerParams permParams;
        if (batchSize == 1)
        {
            int order[] = {1, 3, 0, 2};
            permParams.set("order", DictValue::arrayInt(&order[0], 4));

            permuteInpShape.resize(4);
            permuteInpShape[0] = (int)permDim;  // (channels*height)/(r*r)
            permuteInpShape[1] = reorgStride;
            permuteInpShape[2] = inp.size[3];  // width
            permuteInpShape[3] = reorgStride;

            permuteOutShape.resize(4);
            for (int i = 0; i < 4; ++i)
                permuteOutShape[i] = permuteInpShape[order[i]];
        }
        else
        {
            int order[] = {0, 2, 4, 1, 3};
            permParams.set("order", DictValue::arrayInt(&order[0], 5));

            permuteInpShape.resize(5);
            permuteInpShape[0] = batchSize;
            permuteInpShape[1] = (int)permDim;  // (channels*height)/(r*r)
            permuteInpShape[2] = reorgStride;
            permuteInpShape[3] = inp.size[3];  // width
            permuteInpShape[4] = reorgStride;

            permuteOutShape.resize(5);
            for (int i = 0; i < 5; ++i)
                permuteOutShape[i] = permuteInpShape[order[i]];
        }
        permute = PermuteLayer::create(permParams);
        std::vector<Mat> permuteInputs(1, inp.reshape(1, permuteInpShape));
        std::vector<Mat> permuteOutputs(1, out.reshape(1, permuteOutShape));
        permute->finalize(permuteInputs, permuteOutputs);
    }

    virtual bool supportBackend(int backendId) CV_OVERRIDE
    {
#ifdef HAVE_INF_ENGINE
        if (backendId == DNN_BACKEND_INFERENCE_ENGINE_NGRAPH)
            return true;
#endif
        return backendId == DNN_BACKEND_OPENCV ||
               backendId == DNN_BACKEND_CUDA;
    }

#ifdef HAVE_OPENCL
    bool forward_ocl(InputArrayOfArrays inps, OutputArrayOfArrays outs, OutputArrayOfArrays internals)
    {
        std::vector<UMat> inputs;
        std::vector<UMat> outputs;

        inps.getUMatVector(inputs);
        outs.getUMatVector(outputs);

        CV_CheckEQ(inputs.size(), (size_t)1, "Reorg layer requires a single input");
        CV_CheckEQ(outputs.size(), (size_t)1, "Reorg layer requires a single output");
        CV_Assert(!permute.empty());
        CV_Assert(!inputs[0].empty());
        CV_Assert(!outputs[0].empty());
        CV_CheckTypeEQ(outputs[0].type(), inputs[0].type(), "Reorg layer output type must match input type");

        inputs[0] = inputs[0].reshape(1, permuteInpShape.size(), &permuteInpShape[0]);
        outputs[0] = outputs[0].reshape(1, permuteOutShape.size(), &permuteOutShape[0]);
        permute->preferableTarget = preferableTarget;
        permute->forward(inputs, outputs, internals);
        return true;
    }
#endif

    void forward(InputArrayOfArrays inputs_arr, OutputArrayOfArrays outputs_arr, OutputArrayOfArrays internals_arr) CV_OVERRIDE
    {
        CV_TRACE_FUNCTION();
        CV_TRACE_ARG_VALUE(name, "name", name.c_str());

        CV_OCL_RUN(IS_DNN_OPENCL_TARGET(preferableTarget),
                   forward_ocl(inputs_arr, outputs_arr, internals_arr))

        std::vector<Mat> inputs, outputs;
        inputs_arr.getMatVector(inputs);
        outputs_arr.getMatVector(outputs);

        CV_CheckEQ(inputs.size(), (size_t)1, "Reorg layer requires a single input");
        CV_CheckEQ(outputs.size(), (size_t)1, "Reorg layer requires a single output");
        CV_Assert(!permute.empty());
        CV_Assert(!inputs[0].empty());
        CV_Assert(!outputs[0].empty());
        CV_CheckTypeEQ(outputs[0].type(), inputs[0].type(), "Reorg layer output type must match input type");

        if (inputs[0].depth() == CV_16F)
        {
            forward_fallback(inputs_arr, outputs_arr, internals_arr);
            return;
        }

        inputs[0] = inputs[0].reshape(1, permuteInpShape);
        outputs[0] = outputs[0].reshape(1, permuteOutShape);
        permute->forward(inputs, outputs, internals_arr);
    }


#ifdef HAVE_DNN_NGRAPH
    virtual Ptr<BackendNode> initNgraph(const std::vector<Ptr<BackendWrapper> > &inputs,
                                        const std::vector<Ptr<BackendNode> >& nodes) CV_OVERRIDE
    {
        auto& ieInpNode = nodes[0].dynamicCast<InfEngineNgraphNode>()->node;
        auto reorg = std::make_shared<ov::op::v0::ReorgYolo>(ieInpNode, ov::Strides{(size_t)reorgStride});
        return Ptr<BackendNode>(new InfEngineNgraphNode(reorg));
    }
#endif  // HAVE_DNN_NGRAPH


#ifdef HAVE_CUDA
    Ptr<BackendNode> initCUDA(
        void *context_,
        const std::vector<Ptr<BackendWrapper>>& inputs,
        const std::vector<Ptr<BackendWrapper>>& outputs
    ) override
    {
        auto context = reinterpret_cast<csl::CSLContext*>(context_);
        return make_cuda_node_with_type<cuda4dnn::ReorgOp>(preferableTarget, inputs[0]->getHostMatDepth(), std::move(context->stream), reorgStride);
    }
#endif

    virtual int64 getFLOPS(const std::vector<MatShape> &inputs,
                           const std::vector<MatShape> &outputs) const CV_OVERRIDE
    {
        CV_UNUSED(outputs); // suppress unused variable warning

        int64 flops = 0;
        for(int i = 0; i < inputs.size(); i++)
        {
            flops += 21*total(inputs[i]);
        }
        return flops;
    }

private:
    Ptr<PermuteLayer> permute;
    std::vector<int> permuteInpShape, permuteOutShape;
};

Ptr<ReorgLayer> ReorgLayer::create(const LayerParams& params)
{
    return Ptr<ReorgLayer>(new ReorgLayerImpl(params));
}

}  // namespace dnn
}  // namespace cv
