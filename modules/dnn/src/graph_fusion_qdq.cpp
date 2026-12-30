// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#include "precomp.hpp"
#include "net_impl.hpp"

namespace cv { namespace dnn {
CV__DNN_INLINE_NS_BEGIN

using std::vector;
using std::string;

namespace {

struct QParam
{
    float scale = 0.f;
    int zp = 0;       // Raw zero-point (uint8 [0..255] or int8 [-128..127])
    int dtype = -1;   // CV_8U or CV_8S
    bool valid = false;

    int toSignedZp() const
    {
        return dtype == CV_8U ? zp - 128 : zp;
    }

    bool matchesSameQuant(const QParam& other) const
    {
        return valid && other.valid && dtype == other.dtype && zp == other.zp &&
               std::abs(scale - other.scale) <= 1e-6f * std::max(scale, other.scale);
    }
};

// ONNX TensorProto DataType codes for 8-bit integers (avoids protobuf header dependency).
enum { ONNX_DTYPE_UINT8 = 2, ONNX_DTYPE_INT8 = 3 };

bool isSupported8BitDtype(int t)
{
    return t == CV_8S || t == CV_8U;
}

bool isVectorLikeOutCn(const Mat& m, int outCn, int maxAllowedDims)
{
    if (m.empty())
        return false;
    if (m.total() == 1)
        return true;
    if (m.total() != (size_t)outCn || m.dims < 1 || m.dims > maxAllowedDims)
        return false;
    return m.size[m.dims - 1] == outCn;
}

bool readDoubleTensorElement(const Mat& m, size_t idx, double& out)
{
    if (!m.isContinuous() || idx >= m.total())
        return false;
    if (m.depth() == CV_32F) {
        out = (double)m.ptr<float>()[idx];
        return std::isfinite(out);
    }
    if (m.depth() == CV_64F) {
        out = m.ptr<double>()[idx];
        return std::isfinite(out);
    }
    if (m.depth() == CV_32S) {
        out = (double)m.ptr<int>()[idx];
        return true;
    }
    return false;
}

} // namespace

struct ModelFusionQDQ
{
    ModelFusionQDQ(Net::Impl* netimpl_) : netimpl(netimpl_) {}

    void fuse()
    {
        int i, niter = 10;
        netimpl->useCounts(usecounts);
        for (i = 0; i < niter; i++) {
            bool fused_any = fuseGraph(netimpl->mainGraph);
            if (!fused_any)
                break;
        }
    }

    template<typename _LayerType> _LayerType*
    getLayer(const std::vector<Ptr<LayerInfo> >& newprog, int op_idx) const
    {
        return (op_idx >= 0 && op_idx < (int)newprog.size())
            ? dynamic_cast<_LayerType*>(newprog.at(op_idx).get())
            : 0;
    }

    static bool getInt8OutputParams(Layer* layer, float& sc, int& zp)
    {
        if (auto* p = dynamic_cast<Conv2Int8Layer*>(layer))
            { sc = p->output_sc; zp = p->output_zp; return !p->int32_output; }
        if (auto* p = dynamic_cast<Eltwise2Int8Layer*>(layer))
            { sc = p->output_sc; zp = p->output_zp; return true; }
        if (auto* p = dynamic_cast<InnerProductLayerInt8*>(layer))
            { sc = p->output_sc; zp = p->output_zp; return true; }
        return false;
    }

    static void setInt8OutputParams(Layer* layer, float sc, int zp)
    {
        if (auto* p = dynamic_cast<Conv2Int8Layer*>(layer))
            { p->output_sc = sc; p->output_zp = zp; }
        else if (auto* p = dynamic_cast<Eltwise2Int8Layer*>(layer))
            { p->output_sc = sc; p->output_zp = zp; }
        else if (auto* p = dynamic_cast<InnerProductLayerInt8*>(layer))
            { p->output_sc = sc; p->output_zp = zp; }
    }

    int resolveArgDtype(Arg arg,
                        const std::vector<int>& producer_of,
                        const std::vector<Ptr<LayerInfo> >& newprog,
                        const std::map<int, int>& fused_out_dtypes) const
    {
        if (arg.idx <= 0)
            return -1;
        if ((size_t)arg.idx < producer_of.size()) {
            if (auto* ql = getLayer<QuantizeLinearLayer>(newprog, producer_of.at(arg.idx))) {
                if (ql->output_onnx_dtype >= 0 &&
                    ql->output_onnx_dtype != ONNX_DTYPE_UINT8 &&
                    ql->output_onnx_dtype != ONNX_DTYPE_INT8)
                    return -1;
                if (ql->output_dtype >= 0)
                    return ql->output_dtype;
                if (ql->inputs.size() >= 3 && netimpl->isConstArg(ql->inputs[2]))
                    return netimpl->argTensor(ql->inputs[2]).depth();
                return CV_8U;
            }
        }
        auto it = fused_out_dtypes.find(arg.idx);
        if (it != fused_out_dtypes.end())
            return it->second;
        int t = netimpl->argData(arg).type;
        if (t >= 0)
            return t;
        if (netimpl->isConstArg(arg)) {
            const Mat& m = netimpl->argTensor(arg);
            return !m.empty() ? m.type() : -1;
        }
        if ((size_t)arg.idx < producer_of.size()) {
            if (Layer* prod = getLayer<Layer>(newprog, producer_of.at(arg.idx))) {
                if (auto* c2 = dynamic_cast<Conv2Int8Layer*>(prod))
                    return (!c2->int32_output && !c2->float_input && !c2->inputs.empty())
                        ? resolveArgDtype(c2->inputs[0], producer_of, newprog, fused_out_dtypes)
                        : -1;
                if (auto* mm = dynamic_cast<MatMulInt8Layer*>(prod))
                    return mm->output_type;
                if (auto* fc = dynamic_cast<InnerProductLayerInt8*>(prod))
                    return fc->output_type;
                if (auto* elt = dynamic_cast<Eltwise2Int8Layer*>(prod))
                    return !elt->inputs.empty() ? resolveArgDtype(elt->inputs[0], producer_of, newprog, fused_out_dtypes) : -1;
                if (auto* pool = dynamic_cast<Pool2Int8Layer*>(prod))
                    return !pool->inputs.empty() ? resolveArgDtype(pool->inputs[0], producer_of, newprog, fused_out_dtypes) : -1;
                if (auto* act = dynamic_cast<ActivationLayerInt8*>(prod))
                    return !act->activationLUT.empty() ? act->activationLUT.depth() : -1;
                if (prod->isDataShuffling() && !prod->inputs.empty())
                    return resolveArgDtype(prod->inputs[0], producer_of, newprog, fused_out_dtypes);
            }
        }
        return -1;
    }

    QParam extractScalarQParam(Arg scale_arg, Arg zp_arg, int fallback_dtype) const
    {
        QParam qp;
        if (scale_arg.idx <= 0 || !netimpl->isConstArg(scale_arg))
            return qp;
        const Mat& sc_m = netimpl->argTensor(scale_arg);
        if (sc_m.empty() || sc_m.depth() != CV_32F || sc_m.total() != 1)
            return qp;
        float sc = sc_m.at<float>(0);
        if (!std::isfinite(sc) || sc <= 0.f)
            return qp;

        if (zp_arg.idx > 0) {
            if (!netimpl->isConstArg(zp_arg))
                return qp;
            const Mat& zp_m = netimpl->argTensor(zp_arg);
            if (zp_m.empty() || zp_m.total() != 1 || !isSupported8BitDtype(zp_m.depth()))
                return qp;
            qp.zp = (zp_m.depth() == CV_8U) ? (int)zp_m.at<uint8_t>(0) : (int)zp_m.at<int8_t>(0);
            qp.dtype = zp_m.depth();
        } else {
            qp.zp = 0;
            qp.dtype = fallback_dtype;
        }

        if (!isSupported8BitDtype(qp.dtype))
            return qp;
        qp.scale = sc;
        qp.valid = true;
        return qp;
    }

    QParam extractQlQParam(const QuantizeLinearLayer* ql) const
    {
        if (!ql || (ql->inputs.size() != 2 && ql->inputs.size() != 3) || ql->block_size != 0)
            return QParam{};
        if (ql->output_onnx_dtype >= 0 &&
            ql->output_onnx_dtype != ONNX_DTYPE_UINT8 &&
            ql->output_onnx_dtype != ONNX_DTYPE_INT8)
            return QParam{};

        int fallback_dtype = ql->output_dtype;
        if (fallback_dtype < 0 && !ql->outputs.empty())
            fallback_dtype = netimpl->argData(ql->outputs[0]).type;
        if (fallback_dtype < 0)
            fallback_dtype = CV_8U; // ONNX spec default when zero_point & output_dtype omitted

        Arg zp_arg = ql->inputs.size() >= 3 ? ql->inputs[2] : Arg();
        QParam qp = extractScalarQParam(ql->inputs[1], zp_arg, fallback_dtype);
        if (qp.valid && ql->output_dtype >= 0 && ql->output_dtype != qp.dtype)
            return QParam{};
        return qp;
    }

    QParam extractDqQParam(const DequantizeLinearLayer* dq,
                           const std::vector<int>& producer_of,
                           const std::vector<Ptr<LayerInfo> >& newprog,
                           const std::map<int, int>& fused_out_dtypes) const
    {
        if (!dq || (dq->inputs.size() != 2 && dq->inputs.size() != 3) || dq->block_size != 0)
            return QParam{};

        int in_dtype = resolveArgDtype(dq->inputs[0], producer_of, newprog, fused_out_dtypes);
        if (in_dtype >= 0 && !isSupported8BitDtype(in_dtype))
            return QParam{};
        if (in_dtype < 0 && dq->inputs.size() < 3)
            return QParam{};

        Arg zp_arg = dq->inputs.size() >= 3 ? dq->inputs[2] : Arg();
        QParam qp = extractScalarQParam(dq->inputs[1], zp_arg, in_dtype);
        if (qp.valid && in_dtype >= 0 && in_dtype != qp.dtype)
            return QParam{};
        return qp;
    }

    bool extractWeightDq(const DequantizeLinearLayer* dq_w,
                         int w_dims,
                         int expected_axis,
                         int outCn,
                         Mat& wt_sc,
                         bool& per_channel) const
    {
        if (!dq_w || (dq_w->inputs.size() != 2 && dq_w->inputs.size() != 3) || dq_w->block_size != 0)
            return false;
        if (!netimpl->isConstArg(dq_w->inputs[1]))
            return false;
        if (dq_w->inputs.size() >= 3 && !netimpl->isConstArg(dq_w->inputs[2]))
            return false;

        const Mat& w_sc_m = netimpl->argTensor(dq_w->inputs[1]);
        if (w_sc_m.empty() || !w_sc_m.isContinuous() || w_sc_m.depth() != CV_32F ||
            (w_sc_m.total() != 1 && w_sc_m.total() != (size_t)outCn))
            return false;
        if (w_sc_m.total() > 1 && w_dims > 0) {
            int norm_axis = ((dq_w->axis % w_dims) + w_dims) % w_dims;
            if (norm_axis != expected_axis)
                return false;
        }
        for (size_t t = 0; t < w_sc_m.total(); t++) {
            float sc = w_sc_m.ptr<float>()[t];
            if (!std::isfinite(sc) || sc <= 0.f)
                return false;
        }

        if (dq_w->inputs.size() >= 3) {
            const Mat& w_zp_m = netimpl->argTensor(dq_w->inputs[2]);
            if (w_zp_m.empty() || !w_zp_m.isContinuous() || !isSupported8BitDtype(w_zp_m.depth()) ||
                (w_zp_m.total() != 1 && w_zp_m.total() != (size_t)outCn))
                return false;
            for (size_t t = 0; t < w_zp_m.total(); t++) {
                int wz = w_zp_m.depth() == CV_8S ? (int)w_zp_m.ptr<int8_t>()[t]
                                                 : (int)w_zp_m.ptr<uint8_t>()[t];
                if (wz != 0)
                    return false;
            }
        }

        per_channel = (w_sc_m.total() == (size_t)outCn);
        wt_sc = per_channel
            ? w_sc_m.reshape(1, 1)
            : Mat(1, outCn, CV_32F, Scalar(w_sc_m.at<float>(0))).clone();
        return true;
    }

    bool extractBiasDq(Arg bias_arg,
                       int& dq_bias_idx,
                       Mat& b_q,
                       Mat& b_sc_m,
                       const std::vector<int>& producer_of,
                       const std::vector<Ptr<LayerInfo> >& newprog) const
    {
        dq_bias_idx = producer_of.at(bias_arg.idx);
        DequantizeLinearLayer* dq_b = getLayer<DequantizeLinearLayer>(newprog, dq_bias_idx);
        if (!dq_b || (dq_b->inputs.size() != 2 && dq_b->inputs.size() != 3) ||
            dq_b->block_size != 0 || usecounts.at(bias_arg.idx) != 1 ||
            !netimpl->isConstArg(dq_b->inputs[0]) ||
            !netimpl->isConstArg(dq_b->inputs[1]) ||
            (dq_b->inputs.size() >= 3 && !netimpl->isConstArg(dq_b->inputs[2])))
            return false;
        b_q = netimpl->argTensor(dq_b->inputs[0]);
        b_sc_m = netimpl->argTensor(dq_b->inputs[1]);
        if (b_q.empty() || !b_q.isContinuous() || b_q.depth() != CV_32S ||
            b_sc_m.empty() || !b_sc_m.isContinuous() || b_sc_m.depth() != CV_32F ||
            (b_sc_m.total() != 1 && b_sc_m.total() != b_q.total()))
            return false;
        if (dq_b->inputs.size() >= 3) {
            const Mat& b_zp_m = netimpl->argTensor(dq_b->inputs[2]);
            if (b_zp_m.empty() || !b_zp_m.isContinuous() || b_zp_m.depth() != CV_32S ||
                (b_zp_m.total() != 1 && b_zp_m.total() != b_q.total()))
                return false;
            for (size_t t = 0; t < b_zp_m.total(); t++) {
                if (b_zp_m.ptr<int>()[t] != 0)
                    return false;
            }
        }
        return true;
    }

    template<typename LayerT>
    bool getQdqPatternContext(Layer* layer_ptr,
                              size_t ninputs,
                              const std::vector<Arg>& inputs,
                              const std::vector<int>& producer_of,
                              std::vector<Ptr<LayerInfo> >& newprog,
                              Arg& q_data_in,
                              QParam& out_q,
                              int& mid_layer_idx,
                              LayerT*& mid_layer) const
    {
        QuantizeLinearLayer* ql = dynamic_cast<QuantizeLinearLayer*>(layer_ptr);
        if (!ql || (ninputs != 2 && ninputs != 3) || usecounts.at(inputs[0].idx) != 1)
            return false;
        out_q = extractQlQParam(ql);
        if (!out_q.valid)
            return false;
        q_data_in = inputs[0];
        mid_layer_idx = producer_of.at(q_data_in.idx);
        mid_layer = getLayer<LayerT>(newprog, mid_layer_idx);
        return mid_layer != 0;
    }

    template<typename Fn>
    Ptr<ActivationLayerInt8> createActivationInt8(const String& name,
                                                  const String& actType,
                                                  const QParam& in_q,
                                                  const QParam& out_q,
                                                  Fn&& fn) const
    {
        const bool isU8 = (in_q.dtype == CV_8U);
        Mat lookUpTable(1, 256, isU8 ? CV_8U : CV_8S);
        if (isU8) {
            uint8_t* table = lookUpTable.ptr<uint8_t>();
            for (int t = 0; t < 256; t++) {
                float x = in_q.scale * (t - in_q.zp);
                int q = out_q.zp + cvRound(fn(x) / out_q.scale);
                table[t] = saturate_cast<uint8_t>(q);
            }
        } else {
            int8_t* table = lookUpTable.ptr<int8_t>();
            for (int t = -128; t < 128; t++) {
                float x = in_q.scale * (t - in_q.zp);
                int q = out_q.zp + cvRound(fn(x) / out_q.scale);
                table[t + 128] = saturate_cast<int8_t>(q);
            }
        }

        ActivationInt8Params ap;
        ap.name = name;
        ap.activationType = actType;
        ap.input_sc = in_q.scale;
        ap.input_zp = in_q.zp;
        ap.output_sc = out_q.scale;
        ap.output_zp = out_q.zp;
        ap.activationLUT = lookUpTable;
        Ptr<ActivationLayerInt8> layerInt8 = ActivationLayerInt8::create(ap);
        layerInt8->netimpl = netimpl;
        return layerInt8;
    }

    bool tryFuseEltwise(NaryEltwiseLayer* elt,
                        int elt_idx,
                        const QParam& out_q,
                        bool with_relu,
                        int relu_idx,
                        Arg q_data_in,
                        Arg relu_in,
                        const std::vector<int>& producer_of,
                        std::vector<Ptr<LayerInfo> >& newprog,
                        const std::map<int, int>& fused_out_dtypes,
                        std::map<int, std::pair<Arg, Eltwise2Int8Layer*> >& relu_to_eltwise,
                        int& fused_layer_idx,
                        std::vector<Arg>& fused_inputs,
                        std::vector<Arg>& removed_args,
                        const std::vector<Arg>& ql_outputs)
    {
        if (!elt)
            return false;
        const bool isMul = (elt->op == NaryEltwiseLayer::OPERATION::PROD);
        const bool isAdd = (elt->op == NaryEltwiseLayer::OPERATION::ADD ||
                            elt->op == NaryEltwiseLayer::OPERATION::SUM);
        if (!isMul && !isAdd)
            return false;
        const size_t nadd = elt->inputs.size();
        if (isMul ? (nadd != 2) : (nadd < 2))
            return false;

        vector<int> dq_prog_indices;
        vector<Arg> int8_inputs;
        vector<float> in_scales(nadd);
        vector<int> in_zps(nadd);

        for (size_t k = 0; k < nadd; k++) {
            const Arg& add_inp = elt->inputs[k];
            int dq_idx = producer_of.at(add_inp.idx);
            DequantizeLinearLayer* dq = getLayer<DequantizeLinearLayer>(newprog, dq_idx);

            if (dq) {
                if (usecounts.at(add_inp.idx) != 1)
                    return false;
                QParam in_q = extractDqQParam(dq, producer_of, newprog, fused_out_dtypes);
                if (!in_q.valid || in_q.dtype != out_q.dtype)
                    return false;
                dq_prog_indices.push_back(dq_idx);
                int8_inputs.push_back(dq->inputs[0]);
                in_scales[k] = in_q.scale;
                in_zps[k] = in_q.zp;
            } else if (with_relu) {
                Arg int8_arg = add_inp;
                int arg_type = resolveArgDtype(add_inp, producer_of, newprog, fused_out_dtypes);
                auto relu_it = relu_to_eltwise.find(add_inp.idx);
                if (relu_it != relu_to_eltwise.end() && relu_it->second.second) {
                    int8_arg = relu_it->second.first;
                    arg_type = resolveArgDtype(int8_arg, producer_of, newprog, fused_out_dtypes);
                    if (!isSupported8BitDtype(arg_type) || arg_type != out_q.dtype)
                        return false;
                    in_scales[k] = relu_it->second.second->output_sc;
                    in_zps[k] = relu_it->second.second->output_zp;
                } else {
                    if (!isSupported8BitDtype(arg_type) || arg_type != out_q.dtype)
                        return false;
                    Layer* prod = getLayer<Layer>(newprog, producer_of.at(add_inp.idx));
                    if (!prod || !getInt8OutputParams(prod, in_scales[k], in_zps[k]))
                        return false;
                }
                dq_prog_indices.push_back(-1);
                int8_inputs.push_back(int8_arg);
            } else {
                return false;
            }
        }

        Eltwise2Int8Params ep;
        ep.name = elt->name;
        ep.input_scales = in_scales;
        ep.input_zeropoints = in_zps;
        ep.output_sc = out_q.scale;
        ep.output_zp = out_q.zp;
        ep.with_relu = with_relu;
        ep.operation = isMul ? "mul" : "add";
        Ptr<Eltwise2Int8Layer> eltInt8 = Eltwise2Int8Layer::create(ep);
        eltInt8->netimpl = netimpl;

        fused_inputs.swap(int8_inputs);
        if (!with_relu) {
            fused_layer_idx = elt_idx;
            newprog[elt_idx] = eltInt8;
            removed_args.push_back(q_data_in);
            for (const Arg& add_inp : elt->inputs)
                removed_args.push_back(add_inp);
            for (int dq_prog_idx : dq_prog_indices)
                newprog[dq_prog_idx] = Ptr<LayerInfo>();
        } else if (usecounts.at(q_data_in.idx) <= 1) {
            fused_layer_idx = elt_idx;
            newprog[elt_idx] = eltInt8;
            newprog[relu_idx] = Ptr<LayerInfo>();
            removed_args.push_back(q_data_in);
            removed_args.push_back(relu_in);
            for (const Arg& add_inp : elt->inputs)
                removed_args.push_back(add_inp);
            for (int dq_prog_idx : dq_prog_indices) {
                if (dq_prog_idx >= 0)
                    newprog[dq_prog_idx] = Ptr<LayerInfo>();
            }
        } else {
            fused_layer_idx = (int)newprog.size();
            newprog.push_back(eltInt8);
            usecounts.at(q_data_in.idx) -= 1;
            relu_to_eltwise[q_data_in.idx] = {ql_outputs[0], eltInt8.get()};
        }
        return true;
    }

    bool tryFuseConv(Conv2Layer* conv,
                     int conv_idx,
                     ReLULayer* relu,
                     int relu_idx,
                     Arg relu_in,
                     Arg q_data_in,
                     const QParam& out_q,
                     const std::vector<int>& producer_of,
                     std::vector<Ptr<LayerInfo> >& newprog,
                     const std::map<int, int>& fused_out_dtypes,
                     int& fused_layer_idx,
                     std::vector<Arg>& fused_inputs,
                     std::vector<Arg>& removed_args)
    {
        if (!conv || (conv->inputs.size() != 2 && conv->inputs.size() != 3))
            return false;
        if (relu && relu->negativeSlope != 0.f)
            return false;

        const Arg conv_x = conv->inputs[0];
        const Arg conv_w = conv->inputs[1];
        const int dq_x_idx = producer_of.at(conv_x.idx);
        const int dq_w_idx = producer_of.at(conv_w.idx);
        DequantizeLinearLayer* dq_x = getLayer<DequantizeLinearLayer>(newprog, dq_x_idx);
        DequantizeLinearLayer* dq_w = getLayer<DequantizeLinearLayer>(newprog, dq_w_idx);
        if (!dq_x || !dq_w || !netimpl->isConstArg(dq_w->inputs[0]) || usecounts.at(conv_w.idx) != 1)
            return false;

        QParam in_q = extractDqQParam(dq_x, producer_of, newprog, fused_out_dtypes);
        if (!in_q.valid || in_q.dtype != out_q.dtype)
            return false;

        Mat w_q = netimpl->argTensor(dq_w->inputs[0]);
        if (w_q.empty() || !w_q.isContinuous() || w_q.depth() != CV_8S || w_q.dims < 3)
            return false;

        const int outCn = w_q.size[0];
        Mat wt_sc;
        bool per_channel = false;
        if (!extractWeightDq(dq_w, w_q.dims, 0, outCn, wt_sc, per_channel))
            return false;

        // Conv2Int8 packs and stores grouped non-depthwise outputs in K0=8 blocks;
        // any Kg not divisible by 8 overlaps neighboring group blocks.
        const int ngroups = std::max(conv->ngroups, 1);
        const int outChannelsPerGroup = outCn / ngroups;
        const int inChannelsPerGroup = (w_q.dims >= 2) ? w_q.size[1] : 1;
        const bool isDepthwise = (ngroups == outCn) && (inChannelsPerGroup == 1) && (outCn > 1);
        if (ngroups > 1 && !isDepthwise &&
            (outCn % ngroups != 0 || (outChannelsPerGroup % 8) != 0))
            return false;

        Mat bias = Mat::zeros(1, outCn, CV_32S);
        int dq_bias_idx = -1;
        if (conv->inputs.size() == 3) {
            const Arg bias_arg = conv->inputs[2];
            if (netimpl->isConstArg(bias_arg)) {
                Mat b = netimpl->argTensor(bias_arg);
                if (b.empty() || !b.isContinuous() || b.total() != (size_t)outCn)
                    return false;
                if (b.depth() == CV_32S) {
                    bias = b.reshape(1, 1);
                } else if (b.depth() == CV_32F || b.depth() == CV_64F) {
                    Mat b1 = b.reshape(1, 1);
                    for (int oc = 0; oc < outCn; oc++) {
                        double b_real = 0.0;
                        if (!readDoubleTensorElement(b1, (size_t)oc, b_real))
                            return false;
                        const double denom = (double)in_q.scale * (double)wt_sc.at<float>(oc);
                        if (std::abs(denom) < 1e-12)
                            return false;
                        const double scaled_b = b_real / denom;
                        if (!std::isfinite(scaled_b) || std::abs(scaled_b) > 1e9)
                            return false;
                        bias.at<int>(oc) = cvRound(scaled_b);
                    }
                } else {
                    return false;
                }
            } else {
                Mat bq, b_sc_m;
                if (!extractBiasDq(bias_arg, dq_bias_idx, bq, b_sc_m, producer_of, newprog) ||
                    bq.total() != (size_t)outCn)
                    return false;
                Mat bq1 = bq.reshape(1, 1);
                for (int oc = 0; oc < outCn; oc++) {
                    const float b_sc = b_sc_m.total() == 1 ? b_sc_m.at<float>(0) : b_sc_m.ptr<float>()[oc];
                    const double denom = (double)in_q.scale * (double)wt_sc.at<float>(oc);
                    if (!std::isfinite(b_sc) || b_sc <= 0.f || std::abs(denom) < 1e-12)
                        return false;
                    if (std::abs((double)b_sc - denom) <= 1e-5 * denom) {
                        bias.at<int>(oc) = bq1.at<int>(oc);
                    } else {
                        const double scaled_b = (double)bq1.at<int>(oc) * (double)b_sc / denom;
                        if (!std::isfinite(scaled_b) || std::abs(scaled_b) > 1e9)
                            return false;
                        bias.at<int>(oc) = cvRound(scaled_b);
                    }
                }
            }
        }

        const bool inputIsU8 = (in_q.dtype == CV_8U);
        const int inp_zp_kernel = inputIsU8 ? 0 : in_q.zp;
        Mat weights_2d = w_q.reshape(1, outCn);
        Mat biasFused(1, outCn, CV_32S);
        Mat outputMultiplier(1, outCn, CV_32F);
        for (int oc = 0; oc < outCn; oc++) {
            int64_t bf = (int64_t)bias.at<int>(oc) - (int64_t)inp_zp_kernel * (int64_t)cv::sum(weights_2d.row(oc))[0];
            if (bf < INT_MIN || bf > INT_MAX)
                return false;
            biasFused.at<int>(oc) = (int)bf;
            float mult = (float)(((double)in_q.scale * (double)wt_sc.at<float>(oc)) / (double)out_q.scale);
            if (!std::isfinite(mult) || mult <= 0.f)
                return false;
            outputMultiplier.at<float>(oc) = mult;
        }

        Conv2Int8Params cp;
        cp.name = conv->name;
        cp.strides = conv->strides;
        cp.dilations = conv->dilations;
        cp.pads = conv->pads;
        cp.ngroups = conv->ngroups;
        cp.auto_pad = conv->auto_pad;
        cp.ceil_mode = conv->ceil_mode;
        cp.input_sc = in_q.scale;
        cp.input_zp = in_q.zp;
        cp.output_sc = out_q.scale;
        cp.output_zp = out_q.zp;
        cp.per_channel = per_channel;
        cp.input_is_u8 = inputIsU8;
        cp.weights = w_q;
        cp.bias = biasFused;
        cp.outputMultiplier = outputMultiplier;
        Ptr<Conv2Int8Layer> convInt8 = Conv2Int8Layer::create(cp);
        convInt8->netimpl = netimpl;

        if (relu) {
            Ptr<ActivationLayerInt8> act = createActivationInt8(
                relu->name, "ReLUInt8", out_q, out_q,
                [](float x) { return std::max(0.0f, x); });
            if (!convInt8->setActivation(act.dynamicCast<ActivationLayer>()))
                return false;
        }

        fused_layer_idx = conv_idx;
        newprog[conv_idx] = convInt8;
        fused_inputs.assign(1, dq_x->inputs[0]);
        removed_args.push_back(q_data_in);
        if (relu) {
            removed_args.push_back(relu_in);
            newprog[relu_idx] = Ptr<LayerInfo>();
        }
        removed_args.push_back(conv_w);
        if (conv->inputs.size() == 3) {
            if (usecounts.at(conv->inputs[2].idx) <= 1) {
                removed_args.push_back(conv->inputs[2]);
                if (dq_bias_idx >= 0)
                    newprog[dq_bias_idx] = Ptr<LayerInfo>();
            } else {
                usecounts.at(conv->inputs[2].idx) -= 1;
            }
        }
        if (usecounts.at(conv_x.idx) <= 1) {
            removed_args.push_back(conv_x);
            newprog[dq_x_idx] = Ptr<LayerInfo>();
        } else {
            usecounts.at(conv_x.idx) -= 1;
        }
        newprog[dq_w_idx] = Ptr<LayerInfo>();
        return true;
    }

    bool computeMatMulInt8Bias(Arg bias_arg,
                               float alpha_val,
                               float beta_val,
                               int max_bias_dims,
                               const QParam& in_q,
                               const QParam& out_q,
                               const Mat& wt_sc,
                               const Mat& weights,
                               Mat& bias,
                               Mat& outputMultiplier,
                               int& dq_bias_idx,
                               const std::vector<int>& producer_of,
                               const std::vector<Ptr<LayerInfo> >& newprog) const
    {
        const int outCn = weights.size[0];
        const int inp_zp_signed = in_q.toSignedZp();
        bias.create(1, outCn, CV_32S);
        outputMultiplier.create(1, outCn, CV_32F);
        dq_bias_idx = -1;

        bool has_const_bias = false;
        Mat float_bias;
        Mat dq_b_scales;
        if (bias_arg.idx > 0) {
            if (netimpl->isConstArg(bias_arg)) {
                float_bias = netimpl->argTensor(bias_arg);
                if (!float_bias.isContinuous() || !isVectorLikeOutCn(float_bias, outCn, max_bias_dims))
                    return false;
                if (float_bias.depth() != CV_32F &&
                    float_bias.depth() != CV_64F &&
                    float_bias.depth() != CV_32S)
                    return false;
                has_const_bias = true;
            } else {
                if (!extractBiasDq(bias_arg, dq_bias_idx, float_bias, dq_b_scales, producer_of, newprog) ||
                    !isVectorLikeOutCn(float_bias, outCn, max_bias_dims))
                    return false;
                has_const_bias = true;
            }
        }

        const bool scalar_bias = has_const_bias && float_bias.total() == 1;
        for (int ioc = 0; ioc < outCn; ioc++) {
            double denom = (double)alpha_val * (double)in_q.scale * (double)wt_sc.at<float>(ioc);
            if (!std::isfinite(denom) || std::abs(denom) < 1e-12)
                return false;
            int64_t zp_correction = -(int64_t)inp_zp_signed * (int64_t)cv::sum(weights.row(ioc))[0];
            int64_t bias_i64 = zp_correction;
            if (has_const_bias && beta_val != 0.f) {
                size_t bi = scalar_bias ? 0 : (size_t)ioc;
                double b_real = 0.0;
                if (!readDoubleTensorElement(float_bias, bi, b_real))
                    return false;
                if (!dq_b_scales.empty()) {
                    float b_sc = dq_b_scales.total() == 1
                        ? dq_b_scales.at<float>(0)
                        : dq_b_scales.ptr<float>()[bi];
                    if (!std::isfinite(b_sc) || b_sc <= 0.f)
                        return false;
                    b_real *= (double)b_sc;
                }
                double scaled_b = (double)beta_val * b_real / denom;
                if (!std::isfinite(scaled_b) || std::abs(scaled_b) > 1e9)
                    return false;
                bias_i64 += (int64_t)cvRound(scaled_b);
            }
            if (bias_i64 < INT_MIN || bias_i64 > INT_MAX)
                return false;
            bias.at<int>(ioc) = (int)bias_i64;
            float mult = (float)(denom / (double)out_q.scale);
            if (!std::isfinite(mult) || mult <= 0.f)
                return false;
            outputMultiplier.at<float>(ioc) = mult;
        }
        return true;
    }

    bool tryFuseLinearQDQ(const String& layer_name,
                          int target_layer_idx,
                          Arg x_arg,
                          Arg w_arg,
                          Arg bias_arg,
                          bool trans_b,
                          float alpha_val,
                          float beta_val,
                          const QParam& out_q,
                          Arg q_data_in,
                          Arg extra_removed_arg,
                          int extra_removed_layer_idx,
                          const std::vector<int>& producer_of,
                          std::vector<Ptr<LayerInfo> >& newprog,
                          const std::map<int, int>& fused_out_dtypes,
                          int& fused_layer_idx,
                          std::vector<Arg>& fused_inputs,
                          std::vector<Arg>& removed_args)
    {
        if (usecounts.at(x_arg.idx) != 1 || usecounts.at(w_arg.idx) != 1)
            return false;
        int dq_x_idx = producer_of.at(x_arg.idx);
        int dq_w_idx = producer_of.at(w_arg.idx);
        DequantizeLinearLayer* dq_x = getLayer<DequantizeLinearLayer>(newprog, dq_x_idx);
        DequantizeLinearLayer* dq_w = getLayer<DequantizeLinearLayer>(newprog, dq_w_idx);
        if (!dq_x || !dq_w || !netimpl->isConstArg(dq_w->inputs[0]))
            return false;

        QParam in_q = extractDqQParam(dq_x, producer_of, newprog, fused_out_dtypes);
        if (!in_q.valid)
            return false;

        Mat w_q = netimpl->argTensor(dq_w->inputs[0]);
        if (w_q.empty() || !w_q.isContinuous() || w_q.depth() != CV_8S || w_q.dims != 2)
            return false;

        Mat weights = trans_b ? w_q : w_q.t();
        int outCn = weights.size[0];
        Mat wt_sc;
        bool per_channel = false;
        if (!extractWeightDq(dq_w, w_q.dims, trans_b ? 0 : 1, outCn, wt_sc, per_channel))
            return false;

        const int firstInpDims = (int)netimpl->argData(x_arg).shape.size();
        const int max_bias_dims = std::max(2, firstInpDims);
        Mat bias, outputMultiplier;
        int dq_bias_idx = -1;
        if (!computeMatMulInt8Bias(bias_arg, alpha_val, beta_val, max_bias_dims, in_q, out_q,
                                   wt_sc, weights, bias, outputMultiplier, dq_bias_idx,
                                   producer_of, newprog))
            return false;

        MatMulInt8Params fp;
        fp.name = layer_name;
        fp.num_output = outCn;
        fp.inp_dims = firstInpDims;
        fp.input_sc = in_q.scale;
        fp.input_zp = in_q.toSignedZp();
        fp.output_sc = out_q.scale;
        fp.output_zp = out_q.toSignedZp();
        fp.output_type = out_q.dtype;
        fp.per_channel = per_channel;
        fp.weights = weights;
        fp.bias = bias;
        fp.outputMultiplier = outputMultiplier;
        Ptr<MatMulInt8Layer> mmInt8 = MatMulInt8Layer::create(fp);
        mmInt8->netimpl = netimpl;

        fused_layer_idx = target_layer_idx;
        newprog[target_layer_idx] = mmInt8;
        fused_inputs.assign(1, dq_x->inputs[0]);
        removed_args.push_back(q_data_in);
        if (extra_removed_arg.idx > 0)
            removed_args.push_back(extra_removed_arg);
        removed_args.push_back(x_arg);
        removed_args.push_back(w_arg);
        if (dq_bias_idx >= 0) {
            removed_args.push_back(bias_arg);
            newprog[dq_bias_idx] = Ptr<LayerInfo>();
        }
        if (extra_removed_layer_idx >= 0)
            newprog[extra_removed_layer_idx] = Ptr<LayerInfo>();
        newprog[dq_x_idx] = Ptr<LayerInfo>();
        newprog[dq_w_idx] = Ptr<LayerInfo>();
        return true;
    }

    bool fuseGraph(Ptr<Graph>& graph)
    {
        vector<Arg> removed_args;
        bool modified = false;
        const std::vector<Ptr<LayerInfo> >& prog = graph->prog();
        size_t i, nargs = netimpl->args.size(), nops = prog.size();
        std::vector<int> producer_of(nargs, -1);
        std::vector<Ptr<LayerInfo> > newprog;
        std::vector<Arg> fused_inputs;
        std::map<int, int> fused_out_dtypes;
        std::map<int, std::pair<Arg, Eltwise2Int8Layer*> > relu_to_eltwise;

        for (i = 0; i < nops; i++) {
            const Ptr<LayerInfo>& layer = prog[i];
            Layer* layer_ptr = (Layer*)layer.get();
            int fused_layer_idx = -1;
            int fused_out_dtype = -1;
            std::vector<Ptr<Graph> >* subgraphs = layer->subgraphs();
            if (subgraphs) {
                for (Ptr<Graph>& g : *subgraphs) {
                    if (fuseGraph(g))
                        modified = true;
                }
            }
            const std::vector<Arg>& inputs = layer->inputs;
            const std::vector<Arg>& outputs = layer->outputs;
            size_t ninputs = inputs.size();
            removed_args.clear();
            fused_inputs.clear();

            for (;;) {
                Arg q_data_in;
                QParam out_q;

                // 1. DQ -> Eltwise -> QL
                int add_layer_idx = -1;
                NaryEltwiseLayer* add = 0;
                if (getQdqPatternContext<NaryEltwiseLayer>(layer_ptr, ninputs, inputs, producer_of,
                                                           newprog, q_data_in, out_q,
                                                           add_layer_idx, add) &&
                    tryFuseEltwise(add, add_layer_idx, out_q, false, -1, q_data_in, Arg(),
                                   producer_of, newprog, fused_out_dtypes, relu_to_eltwise,
                                   fused_layer_idx, fused_inputs, removed_args, outputs)) {
                    fused_out_dtype = out_q.dtype;
                    break;
                }

                // 2. DQ -> ReLU / LeakyReLU -> QL
                int relu_layer_idx = -1;
                ReLULayer* relu = 0;
                if (getQdqPatternContext<ReLULayer>(layer_ptr, ninputs, inputs, producer_of,
                                                    newprog, q_data_in, out_q,
                                                    relu_layer_idx, relu) &&
                    relu->inputs.size() == 1) {
                    Arg relu_in = relu->inputs[0];
                    int dq_idx = producer_of.at(relu_in.idx);
                    DequantizeLinearLayer* dq = getLayer<DequantizeLinearLayer>(newprog, dq_idx);
                    if (dq && usecounts.at(relu_in.idx) == 1) {
                        QParam in_q = extractDqQParam(dq, producer_of, newprog, fused_out_dtypes);
                        if (in_q.valid && in_q.dtype == out_q.dtype) {
                            const float slope = relu->negativeSlope;
                            const String actType = (slope != 0.f) ? "LeakyReLUInt8" : "ReLUInt8";
                            Ptr<ActivationLayerInt8> actInt8 = createActivationInt8(
                                relu->name, actType, in_q, out_q,
                                [slope](float x) { return x >= 0.f ? x : slope * x; });
                            fused_layer_idx = relu_layer_idx;
                            newprog[relu_layer_idx] = actInt8;
                            fused_inputs.assign(1, dq->inputs[0]);
                            removed_args.push_back(q_data_in);
                            removed_args.push_back(relu_in);
                            newprog[dq_idx] = Ptr<LayerInfo>();
                            fused_out_dtype = out_q.dtype;
                            break;
                        }
                    }

                    // 3. DQ -> Conv2 -> ReLU -> QL into Conv2Int8 + ReLU LUT
                    int conv_idx = producer_of.at(relu_in.idx);
                    Conv2Layer* conv = getLayer<Conv2Layer>(newprog, conv_idx);
                    if (conv && usecounts.at(relu_in.idx) == 1 &&
                        tryFuseConv(conv, conv_idx, relu, relu_layer_idx, relu_in, q_data_in, out_q,
                                    producer_of, newprog, fused_out_dtypes,
                                    fused_layer_idx, fused_inputs, removed_args)) {
                        fused_out_dtype = out_q.dtype;
                        break;
                    }
                }

                // 4. DQ -> Sigmoid -> QL
                int sig_layer_idx = -1;
                SigmoidLayer* sigmoid_layer = 0;
                if (getQdqPatternContext<SigmoidLayer>(layer_ptr, ninputs, inputs, producer_of,
                                                       newprog, q_data_in, out_q,
                                                       sig_layer_idx, sigmoid_layer) &&
                    sigmoid_layer->inputs.size() == 1) {
                    Arg sig_in = sigmoid_layer->inputs[0];
                    int dq_idx = producer_of.at(sig_in.idx);
                    DequantizeLinearLayer* dq = getLayer<DequantizeLinearLayer>(newprog, dq_idx);
                    if (dq && usecounts.at(sig_in.idx) == 1) {
                        QParam in_q = extractDqQParam(dq, producer_of, newprog, fused_out_dtypes);
                        if (in_q.valid && in_q.dtype == out_q.dtype) {
                            Ptr<ActivationLayerInt8> sigInt8 = createActivationInt8(
                                sigmoid_layer->name, "SigmoidInt8", in_q, out_q,
                                [](float x) { return 1.f / (1.f + std::exp(-x)); });
                            fused_layer_idx = sig_layer_idx;
                            newprog[sig_layer_idx] = sigInt8;
                            fused_inputs.assign(1, dq->inputs[0]);
                            removed_args.push_back(q_data_in);
                            removed_args.push_back(sig_in);
                            newprog[dq_idx] = Ptr<LayerInfo>();
                            fused_out_dtype = out_q.dtype;
                            break;
                        }
                    }
                }

                // 5. DQ -> Eltwise + ReLU -> QL (standard ReLU only)
                QuantizeLinearLayer* ql_compound = dynamic_cast<QuantizeLinearLayer*>(layer_ptr);
                if (ql_compound && (ninputs == 2 || ninputs == 3)) {
                    QParam compound_out_q = extractQlQParam(ql_compound);
                    Arg q_inp = inputs[0];
                    int relu_idx2 = (q_inp.idx < (int)producer_of.size()) ? producer_of.at(q_inp.idx) : -1;
                    ReLULayer* relu2 = getLayer<ReLULayer>(newprog, relu_idx2);
                    if (compound_out_q.valid && relu2 && relu2->inputs.size() == 1 &&
                        relu2->negativeSlope == 0.f) {
                        Arg relu_in2 = relu2->inputs[0];
                        int add_idx2 = producer_of.at(relu_in2.idx);
                        NaryEltwiseLayer* add2 = getLayer<NaryEltwiseLayer>(newprog, add_idx2);
                        if (add2 && usecounts.at(relu_in2.idx) == 1 &&
                            tryFuseEltwise(add2, add_idx2, compound_out_q, true, relu_idx2,
                                           q_inp, relu_in2, producer_of, newprog, fused_out_dtypes,
                                           relu_to_eltwise, fused_layer_idx, fused_inputs,
                                           removed_args, outputs)) {
                            fused_out_dtype = compound_out_q.dtype;
                            break;
                        }
                    }
                }

                // 6. DQ -> Conv2 -> QL
                int conv_layer_idx = -1;
                Conv2Layer* conv = 0;
                if (getQdqPatternContext<Conv2Layer>(layer_ptr, ninputs, inputs, producer_of,
                                                   newprog, q_data_in, out_q,
                                                   conv_layer_idx, conv) &&
                    tryFuseConv(conv, conv_layer_idx, nullptr, -1, Arg(), q_data_in, out_q,
                                producer_of, newprog, fused_out_dtypes,
                                fused_layer_idx, fused_inputs, removed_args)) {
                    fused_out_dtype = out_q.dtype;
                    break;
                }

                // 7. DQ -> MatMul -> QL
                int mm_layer_idx = -1;
                MatMulLayer* mm = 0;
                if (getQdqPatternContext<MatMulLayer>(layer_ptr, ninputs, inputs, producer_of,
                                                      newprog, q_data_in, out_q,
                                                      mm_layer_idx, mm) &&
                    mm->inputs.size() == 2 &&
                    tryFuseLinearQDQ(mm->name, mm_layer_idx, mm->inputs[0], mm->inputs[1], Arg(),
                                     false, 1.f, 0.f, out_q, q_data_in, Arg(), -1,
                                     producer_of, newprog, fused_out_dtypes,
                                     fused_layer_idx, fused_inputs, removed_args)) {
                    fused_out_dtype = out_q.dtype;
                    break;
                }

                // 8. DQ -> MatMul + Add -> QL
                int add_bias_idx = -1;
                NaryEltwiseLayer* add_bias = 0;
                if (getQdqPatternContext<NaryEltwiseLayer>(layer_ptr, ninputs, inputs, producer_of,
                                                            newprog, q_data_in, out_q,
                                                            add_bias_idx, add_bias) &&
                    (add_bias->op == NaryEltwiseLayer::OPERATION::ADD ||
                     add_bias->op == NaryEltwiseLayer::OPERATION::SUM) &&
                    add_bias->inputs.size() == 2) {
                    int mm_inp_k = -1;
                    int bias_inp_k = -1;
                    MatMulLayer* mm2 = nullptr;
                    int mm2_idx = -1;
                    for (int k = 0; k < 2; k++) {
                        int prod_idx = producer_of.at(add_bias->inputs[k].idx);
                        MatMulLayer* candidate = getLayer<MatMulLayer>(newprog, prod_idx);
                        if (candidate && candidate->inputs.size() == 2 && mm2 == nullptr) {
                            mm_inp_k = k;
                            mm2 = candidate;
                            mm2_idx = prod_idx;
                        } else {
                            bias_inp_k = k;
                        }
                    }
                    if (mm2 && mm_inp_k >= 0 && bias_inp_k >= 0 &&
                        usecounts.at(add_bias->inputs[mm_inp_k].idx) == 1 &&
                        tryFuseLinearQDQ(mm2->name, add_bias_idx, mm2->inputs[0], mm2->inputs[1],
                                         add_bias->inputs[bias_inp_k], false, 1.f, 1.f, out_q,
                                         q_data_in, add_bias->inputs[mm_inp_k], mm2_idx,
                                         producer_of, newprog, fused_out_dtypes,
                                         fused_layer_idx, fused_inputs, removed_args)) {
                        fused_out_dtype = out_q.dtype;
                        break;
                    }
                }

                // 9. DQ -> Gemm -> QL
                int gemm_layer_idx = -1;
                GemmLayer* gemm = 0;
                if (getQdqPatternContext<GemmLayer>(layer_ptr, ninputs, inputs, producer_of,
                                                    newprog, q_data_in, out_q,
                                                    gemm_layer_idx, gemm) &&
                    gemm->inputs.size() >= 2 && !gemm->trans_a) {
                    Arg bias_arg = gemm->inputs.size() >= 3 ? gemm->inputs[2] : Arg();
                    if (tryFuseLinearQDQ(gemm->name, gemm_layer_idx, gemm->inputs[0], gemm->inputs[1],
                                         bias_arg, gemm->trans_b, gemm->alpha, gemm->beta, out_q,
                                         q_data_in, Arg(), -1, producer_of, newprog, fused_out_dtypes,
                                         fused_layer_idx, fused_inputs, removed_args)) {
                        fused_out_dtype = out_q.dtype;
                        break;
                    }
                }

                // 10. DQ -> MaxPool -> QL
                int pool_layer_idx = -1;
                MaxPoolLayer* maxpool = 0;
                if (getQdqPatternContext<MaxPoolLayer>(layer_ptr, ninputs, inputs, producer_of,
                                                       newprog, q_data_in, out_q,
                                                       pool_layer_idx, maxpool) &&
                    maxpool->inputs.size() == 1) {
                    Arg pool_in = maxpool->inputs[0];
                    int dq_idx = producer_of.at(pool_in.idx);
                    DequantizeLinearLayer* dq = getLayer<DequantizeLinearLayer>(newprog, dq_idx);
                    if (dq && usecounts.at(pool_in.idx) == 1) {
                        QParam in_q = extractDqQParam(dq, producer_of, newprog, fused_out_dtypes);
                        if (in_q.matchesSameQuant(out_q)) {
                            Pool2Int8Params p;
                            p.name = maxpool->name;
                            p.kernel_shape = maxpool->kernel_shape;
                            p.strides = maxpool->strides;
                            p.pads = maxpool->pads;
                            p.auto_pad = maxpool->auto_pad;
                            p.ceil_mode = maxpool->ceil_mode;
                            p.is_global_pooling = false;
                            p.is_max_pool = true;
                            p.input_sc = in_q.scale;
                            p.input_zp = in_q.zp;
                            p.output_sc = out_q.scale;
                            p.output_zp = out_q.zp;
                            Ptr<Pool2Int8Layer> poolInt8 = Pool2Int8Layer::create(p);
                            poolInt8->netimpl = netimpl;
                            fused_layer_idx = pool_layer_idx;
                            newprog[pool_layer_idx] = poolInt8;
                            fused_inputs.assign(1, dq->inputs[0]);
                            removed_args.push_back(q_data_in);
                            removed_args.push_back(pool_in);
                            newprog[dq_idx] = Ptr<LayerInfo>();
                            fused_out_dtype = out_q.dtype;
                            break;
                        }
                    }
                }

                // 11. DQ -> DataShuffling / Concat -> QL
                {
                    int shuffle_idx = -1;
                    Layer* shuffle_layer = 0;
                    if (getQdqPatternContext<Layer>(layer_ptr, ninputs, inputs, producer_of,
                                                    newprog, q_data_in, out_q,
                                                    shuffle_idx, shuffle_layer) &&
                        shuffle_layer->isDataShuffling() && !shuffle_layer->inputs.empty()) {
                        if (dynamic_cast<ConcatLayer*>(shuffle_layer)) {
                            std::vector<int> dq_indices;
                            std::vector<Arg> concat_inps;
                            bool all_ok = true;
                            for (const Arg& c_inp : shuffle_layer->inputs) {
                                int dq_idx = producer_of.at(c_inp.idx);
                                DequantizeLinearLayer* dq = getLayer<DequantizeLinearLayer>(newprog, dq_idx);
                                if (!dq || usecounts.at(c_inp.idx) != 1 ||
                                    !extractDqQParam(dq, producer_of, newprog, fused_out_dtypes).matchesSameQuant(out_q)) {
                                    all_ok = false;
                                    break;
                                }
                                dq_indices.push_back(dq_idx);
                                concat_inps.push_back(dq->inputs[0]);
                            }
                            if (all_ok) {
                                fused_layer_idx = shuffle_idx;
                                fused_inputs.swap(concat_inps);
                                removed_args.push_back(q_data_in);
                                for (const Arg& c_inp : shuffle_layer->inputs)
                                    removed_args.push_back(c_inp);
                                for (int dq_idx : dq_indices)
                                    newprog[dq_idx] = Ptr<LayerInfo>();
                                fused_out_dtype = out_q.dtype;
                                break;
                            }
                        } else {
                            Arg shuffle_inp = shuffle_layer->inputs[0];
                            int dq_idx = producer_of.at(shuffle_inp.idx);
                            DequantizeLinearLayer* dq = getLayer<DequantizeLinearLayer>(newprog, dq_idx);
                            if (dq && usecounts.at(shuffle_inp.idx) == 1 &&
                                extractDqQParam(dq, producer_of, newprog, fused_out_dtypes).matchesSameQuant(out_q)) {
                                fused_layer_idx = shuffle_idx;
                                fused_inputs.assign(1, dq->inputs[0]);
                                for (size_t si = 1; si < shuffle_layer->inputs.size(); si++)
                                    fused_inputs.push_back(shuffle_layer->inputs[si]);
                                removed_args.push_back(q_data_in);
                                removed_args.push_back(shuffle_inp);
                                newprog[dq_idx] = Ptr<LayerInfo>();
                                fused_out_dtype = out_q.dtype;
                                break;
                            }
                        }
                    }
                }

                // 12. Fuse adjacent INT8 activation LUT into producer INT8 layer.
                ActivationLayerInt8* activ_int8 = dynamic_cast<ActivationLayerInt8*>(layer_ptr);
                if (activ_int8 && ninputs == 1 && usecounts.at(inputs[0].idx) == 1) {
                    Arg activ_inp = inputs[0];
                    int producer_idx = producer_of.at(activ_inp.idx);
                    if (producer_idx >= 0 && !newprog[producer_idx].empty()) {
                        Layer* producer_layer = dynamic_cast<Layer*>(newprog[producer_idx].get());
                        float prod_sc = 0.f;
                        int prod_zp = 0;
                        if (producer_layer &&
                            getInt8OutputParams(producer_layer, prod_sc, prod_zp) &&
                            prod_sc == activ_int8->input_sc &&
                            prod_zp == activ_int8->input_zp &&
                            activ_int8->output_sc == activ_int8->input_sc &&
                            activ_int8->output_zp == activ_int8->input_zp) {
                            Ptr<ActivationLayer> activ_layer = layer.dynamicCast<ActivationLayer>();
                            if (producer_layer->setActivation(activ_layer)) {
                                setInt8OutputParams(producer_layer,
                                                    activ_int8->output_sc,
                                                    activ_int8->output_zp);
                                fused_layer_idx = producer_idx;
                                removed_args.push_back(activ_inp);
                                fused_out_dtype = resolveArgDtype(activ_inp, producer_of, newprog, fused_out_dtypes);
                                break;
                            }
                        }
                    }
                }
                break;
            }

            if (fused_layer_idx >= 0) {
                modified = true;
                Layer* fused_layer = (Layer*)newprog[fused_layer_idx].get();
                fused_layer->outputs = outputs;
                if (!fused_inputs.empty())
                    fused_layer->inputs = fused_inputs;
                for (const Arg& new_out : outputs) {
                    producer_of[new_out.idx] = fused_layer_idx;
                    if (fused_out_dtype >= 0)
                        fused_out_dtypes[new_out.idx] = fused_out_dtype;
                }
                for (const Arg& old_out : removed_args) {
                    usecounts.at(old_out.idx) = 0;
                    producer_of.at(old_out.idx) = -1;
                }
            } else {
                for (auto out : outputs)
                    producer_of[out.idx] = (int)newprog.size();
                newprog.push_back(layer);
            }
        }

        // Convert bare MaxPool operating directly on INT8 data into Pool2Int8.
        for (size_t j = 0; j < newprog.size(); j++) {
            if (newprog[j].empty()) continue;
            MaxPoolLayer* maxpool = dynamic_cast<MaxPoolLayer*>(newprog[j].get());
            if (!maxpool || maxpool->inputs.size() != 1)
                continue;

            Arg mp_out = maxpool->outputs[0];
            bool consumer_is_ql = false;
            for (size_t j2 = j + 1; j2 < newprog.size(); j2++) {
                if (newprog[j2].empty()) continue;
                bool is_consumer = false;
                for (const Arg& a : newprog[j2]->inputs)
                    if (a.idx == mp_out.idx) { is_consumer = true; break; }
                if (is_consumer) {
                    consumer_is_ql = dynamic_cast<QuantizeLinearLayer*>(newprog[j2].get()) != nullptr;
                    break;
                }
            }
            if (consumer_is_ql)
                continue;

            int cur = producer_of.at(maxpool->inputs[0].idx);
            QuantizeLinearLayer* ql = nullptr;
            while (cur >= 0 && !newprog[cur].empty()) {
                ql = dynamic_cast<QuantizeLinearLayer*>(newprog[cur].get());
                if (ql) break;
                Layer* l = (Layer*)newprog[cur].get();
                if (l->inputs.empty()) { ql = nullptr; break; }
                cur = producer_of.at(l->inputs[0].idx);
            }
            QParam inp_q = extractQlQParam(ql);
            if (!inp_q.valid)
                continue;

            Pool2Int8Params p;
            p.name = maxpool->name;
            p.kernel_shape = maxpool->kernel_shape;
            p.strides = maxpool->strides;
            p.dilations = maxpool->dilations;
            p.pads = maxpool->pads;
            p.auto_pad = maxpool->auto_pad;
            p.ceil_mode = maxpool->ceil_mode;
            p.is_max_pool = true;
            p.input_sc = inp_q.scale;
            p.input_zp = inp_q.zp;
            p.output_sc = inp_q.scale;
            p.output_zp = inp_q.zp;
            Ptr<Pool2Int8Layer> poolInt8 = Pool2Int8Layer::create(p);
            poolInt8->netimpl = netimpl;
            poolInt8->inputs = maxpool->inputs;
            poolInt8->outputs = maxpool->outputs;
            newprog[j] = poolInt8;
            modified = true;
        }

        // Fuse input QuantizeLinear into the first Conv2Int8 (float_input=true).
        for (size_t j = 0; j < newprog.size(); j++) {
            if (newprog[j].empty()) continue;
            Conv2Int8Layer* conv = dynamic_cast<Conv2Int8Layer*>(newprog[j].get());
            if (!conv || conv->inputs.empty() || conv->float_input || conv->int32_output)
                continue;

            Arg conv_in0 = conv->inputs[0];
            size_t ql_idx = newprog.size();
            for (size_t k = 0; k < j; k++) {
                if (newprog[k].empty()) continue;
                QuantizeLinearLayer* ql_cand = dynamic_cast<QuantizeLinearLayer*>(newprog[k].get());
                if (!ql_cand || ql_cand->outputs.empty())
                    continue;
                if (ql_cand->outputs[0].idx == conv_in0.idx) {
                    ql_idx = k;
                    break;
                }
            }
            if (ql_idx >= newprog.size()) continue;
            QuantizeLinearLayer* ql = dynamic_cast<QuantizeLinearLayer*>(newprog[ql_idx].get());
            QParam ql_q = extractQlQParam(ql);
            if (!ql_q.valid) continue;
            const Arg& ql_data = ql->inputs[0];
            if (netimpl->argKind(ql_data) != DNN_ARG_INPUT) continue;

            if (ql_q.zp != conv->input_zp ||
                std::abs(ql_q.scale - conv->input_sc) > 1e-6f * std::max(ql_q.scale, conv->input_sc))
                continue;
            if (!conv->outputs.empty()) {
                auto dt_it = fused_out_dtypes.find(conv->outputs[0].idx);
                if (dt_it != fused_out_dtypes.end() && ql_q.dtype != dt_it->second)
                    continue;
            }

            int ql_out_uc = 0;
            for (size_t k = 0; k < newprog.size(); k++) {
                if (newprog[k].empty()) continue;
                for (const Arg& a : newprog[k]->inputs)
                    if (a.idx == conv_in0.idx) ql_out_uc++;
            }
            for (const Arg& go : graph->outputs())
                if (go.idx == conv_in0.idx) ql_out_uc++;
            if (ql_out_uc != 1) continue;

            conv->float_input = true;
            conv->inputs[0] = ql_data;
            newprog[ql_idx] = Ptr<LayerInfo>();
            modified = true;
        }

        if (modified) {
            std::vector<int> uc(nargs, 0);
            for (const auto& layer : newprog) {
                if (layer.empty()) continue;
                for (const Arg& inp : layer->inputs) {
                    if (inp.idx >= 0 && inp.idx < (int)nargs)
                        uc[inp.idx]++;
                }
            }
            const auto& graph_outputs = graph->outputs();
            for (const Arg& out : graph_outputs) {
                if (out.idx >= 0 && out.idx < (int)nargs)
                    uc[out.idx]++;
            }
            bool changed = true;
            while (changed) {
                changed = false;
                for (auto& layer : newprog) {
                    if (layer.empty()) continue;
                    bool all_dead = true;
                    for (const Arg& out : layer->outputs) {
                        if (out.idx >= 0 && out.idx < (int)nargs && uc[out.idx] > 0) {
                            all_dead = false;
                            break;
                        }
                    }
                    if (all_dead) {
                        for (const Arg& inp : layer->inputs) {
                            if (inp.idx >= 0 && inp.idx < (int)nargs)
                                uc[inp.idx]--;
                        }
                        layer = Ptr<LayerInfo>();
                        changed = true;
                    }
                }
            }
            size_t j = 0, newops = newprog.size();
            for (i = 0; i < newops; i++) {
                if (!newprog[i].empty()) {
                    if (j < i)
                        newprog[j] = newprog[i];
                    j++;
                }
            }
            newprog.resize(j);
            graph->setProg(newprog);
        }

        return modified;
    }

    Net::Impl* netimpl;
    vector<int> usecounts;
};

void Net::Impl::fuseQDQ()
{
    ModelFusionQDQ qdqFusion(this);
    qdqFusion.fuse();
}

CV__DNN_INLINE_NS_END
}}  // cv::dnn
