// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "../precomp.hpp"
#include "../net_impl.hpp"
#include "layers_common.hpp"
#include "conv2_common.hpp"
#include <math.h>

namespace cv { namespace dnn {
CV__DNN_INLINE_NS_BEGIN

std::string fastActivationToString(FastActivation fastActivation)
{
    switch (fastActivation) {
    case FAST_ACTIV_NONE: return "None";
    case FAST_ACTIV_RELU: return "ReLU";
    case FAST_ACTIV_LEAKY_RELU: return "LeakyReLU";
    case FAST_ACTIV_PRELU: return "PReLU";
    case FAST_ACTIV_CLIP: return "Clip";
    default: return format("unknown(%d)", int(fastActivation));
    }
}

AutoPadding getAutoPadding(const LayerParams& params)
{
    std::string auto_pad = params.get<std::string>("auto_pad", "NOTSET");
    std::string pad_mode = params.get<std::string>("pad_mode", "");
    // auto_pad distinguishes SAME_UPPER from SAME_LOWER, pad_mode does not, so it wins.
    if (auto_pad == "SAME_UPPER")
        return AUTO_PAD_SAME_UPPER;
    if (auto_pad == "SAME_LOWER")
        return AUTO_PAD_SAME_LOWER;
    if (pad_mode == "SAME")
        return AUTO_PAD_SAME_UPPER;
    if (pad_mode == "VALID")
        return AUTO_PAD_VALID;
    if (auto_pad == "NOTSET")
        return AUTO_PAD_NONE;
    if (auto_pad != "VALID") {
        CV_Error_(Error::StsBadArg, ("invalid auto_pad value '%s'", auto_pad.c_str()));
    }
    return AUTO_PAD_VALID;
}

// computes shape of the output tensor of convolution
// (including depth-wise convolution), max pooling or average pooling operations
// computes shape of the output tensor of convolution
// (including depth-wise convolution), max pooling or average pooling operations
MatShape convInferShape(const MatShape& inpShape, const MatShape& wshape,
                        const std::vector<int>& kernelShape, int ngroups,
                        const std::vector<int>& strides,
                        const std::vector<int>& dilations,
                        const std::vector<int>& pads,
                        AutoPadding autoPad, bool ceilMode)
{
    bool blockLayout = (inpShape.layout == DATA_LAYOUT_BLOCK);
    int ndims = inpShape.dims;
    size_t nspatialdims = (size_t)(ndims - 2 - int(blockLayout));
    MatShape outshape = inpShape;
    int kshape[MatShape::MAX_DIMS];

    if (!kernelShape.empty()) {
        size_t kshape_size = kernelShape.size();
        CV_Assert(kshape_size == nspatialdims || kshape_size == nspatialdims+2);
        for (size_t i = 0; i < nspatialdims; i++)
            kshape[i] = kernelShape[kshape_size - nspatialdims + i];
    } else {
        CV_Assert(!wshape.empty() && wshape.dims == nspatialdims + 2);
        for (size_t i = 0; i < nspatialdims; i++)
            kshape[i] = wshape[wshape.dims - nspatialdims + i];
    }

    if (ngroups == 0 || wshape.empty()) {
        outshape[1] = inpShape[1];
    } else if (blockLayout) {
        int C0 = inpShape[ndims-1];
        outshape[1] = (wshape[0] + C0 - 1)/C0;
    } else {
        outshape[1] = wshape[0];
    }

    CV_Assert(strides.empty() || strides.size() == nspatialdims);
    CV_Assert(dilations.empty() || dilations.size() == nspatialdims);
    CV_Assert(autoPad == AUTO_PAD_NONE || pads.empty());
    CV_Assert(pads.empty() || pads.size() == nspatialdims*2);

    for (size_t i = 0; i < nspatialdims; i++) {
        int inpsz = inpShape[i+2], k_i = kshape[i];
        int stride = strides.empty() ? 1 : strides[i];
        int dilation = dilations.empty() ? 1 : dilations[i];
        int outsz;
        if (autoPad == AUTO_PAD_NONE || autoPad == AUTO_PAD_VALID) {
            int pad0 = 0, pad = 0;
            if (!pads.empty()) {
                pad0 = pads[i];
                pad = pads[i] + pads[i + nspatialdims];
            }
            outsz = (inpsz + pad - 1 - dilation * (k_i - 1) + (ceilMode ? stride - 1 : 0)) / stride + 1;
            // ONNX: with ceil_mode a sliding window that starts in the right/bottom
            // padding region is dropped
            if (ceilMode && (outsz - 1) * stride >= inpsz + pad0)
                outsz--;
        } else {
            if (ceilMode)
                outsz = (inpsz + stride - 1)/stride;
            else
                outsz = (inpsz - 1)/stride + 1;
        }
        outshape[i + 2] = outsz;
    }

    if (blockLayout) {
        outshape.C = ngroups == 0 || wshape.empty() ? inpShape.C : wshape[0];
    } else {
        outshape.C = 0;
    }

    return outshape;
}

void getPadding(const std::vector<int>& pads,
                 int dim, int nspatialdims, AutoPadding autoPad,
                 const SpatialDim& d, int& pad0, int& pad1)
{
    CV_Assert(0 <= dim && dim < nspatialdims);

    if (autoPad == AUTO_PAD_NONE || autoPad == AUTO_PAD_VALID) {
        if (!pads.empty()) {
            pad0 = pads[dim];
            pad1 = pads[dim + nspatialdims];
        } else {
            pad0 = pad1 = 0;
        }
    } else {
        CV_Assert(autoPad == AUTO_PAD_SAME_LOWER || autoPad == AUTO_PAD_SAME_UPPER);
        // ONNX SAME_*: pad so output == ceil(input/stride); odd pixel last for SAME_UPPER.
        int64_t outsz = ((int64_t)d.inpsz - 1) / d.stride + 1;
        int64_t total = std::max<int64_t>(
            (outsz - 1) * d.stride + (int64_t)(d.ksize - 1) * d.dilation + 1 - d.inpsz, 0);
        if (total > INT_MAX)
            CV_Error(Error::StsOutOfRange, "DNN/Conv: SAME padding size overflow");
        pad0 = (int)(autoPad == AUTO_PAD_SAME_UPPER ? total / 2 : total - total / 2);
        pad1 = (int)(total - pad0);
    }
}

static void computeInnerBounds(int inpsize, int outsize, int ksize, int stride, int dilation,
                               int pad0, int pad1, int& inner0Out, int& inner1Out)
{
    int64_t kspan = (int64_t)(ksize - 1) * dilation;
    if (kspan > INT_MAX)
        CV_Error(Error::StsOutOfRange, "DNN/Conv: dilated kernel span overflow");
    if ((int64_t)inpsize + pad0 + pad1 > INT_MAX)
        CV_Error(Error::StsOutOfRange, "DNN/Conv: padded input spatial size overflow");
    if (((int64_t)outsize - 1) * stride - pad0 + kspan > INT_MAX)
        CV_Error(Error::StsOutOfRange, "DNN/Conv: kernel coordinate overflow");
    int64_t inner0 = ((int64_t)pad0 + stride - 1) / stride;
    int64_t rhs = (int64_t)inpsize + pad0 - kspan;
    int64_t inner1 = rhs > 0 ? (rhs + stride - 1) / stride : 0;
    inner1 = std::min<int64_t>(inner1, outsize);
    if (inner0 >= inner1) {
        inner0 = inner1 = outsize;
    }
    inner0Out = (int)inner0;
    inner1Out = (int)inner1;
}

bool ConvState::sameShape(const ConvState& cs) const
{
    for (int i = 0; i < ConvState::MAX_CONV_DIMS; i++) {
        if (kshape[i] != cs.kshape[i] ||
            strides[i] != cs.strides[i] ||
            dilations[i] != cs.dilations[i] ||
            pads[i] != cs.pads[i] ||
            pads[i + MAX_CONV_DIMS] != cs.pads[i + MAX_CONV_DIMS]) {
            return false;
        }
    }
    return inpshape == cs.inpshape && outshape == cs.outshape;
}

static MatShape getWpackShape(const MatShape& wshape, int ngroups, int C0)
{
    CV_Assert(wshape.dims >= 3);
    int K = wshape[0], Cg = wshape[1];
    int ksize = int(wshape.total())/(K*Cg);
    CV_Assert_N(K % ngroups == 0);
    int Kg = K / ngroups, K0 = C0;
    int Kblk = (Kg + K0 - 1)/K0;
    int C1Max = 0;
    for (int g = 0; g < ngroups; ++g) {
        int c_start = g * Cg;
        int c00 = c_start & (C0 - 1);
        int cblocks = (c00 + Cg + C0 - 1)/C0;
        C1Max = std::max(C1Max, cblocks);
    }
    return MatShape({ngroups, Kblk, ksize, C1Max, C0*K0}, DATA_LAYOUT_UNKNOWN);
}

void ConvState::initConv(const MatShape& inpshape_,
                         const MatShape& wshape_,
                         const MatShape& outshape_,
                         int ngroups_,
                         const std::vector<int>& strides_,
                         const std::vector<int>& dilations_,
                         const std::vector<int>& pads_,
                         AutoPadding autoPad, bool ceilMode,
                         FastActivation fastActivation_,
                         ActivationFunc activationFunc_,
                         const std::vector<float>& activParams_)
{
    nspatialdims = wshape_.dims - 2;
    CV_Assert(0 < nspatialdims && nspatialdims <= ConvState::MAX_CONV_DIMS);
    CV_Assert(strides_.empty() || (strides_.size() == size_t(nspatialdims)));
    CV_Assert(dilations_.empty() || (dilations_.size() == size_t(nspatialdims)));
    CV_Assert(pads_.empty() || (pads_.size() == size_t(nspatialdims*2)));
    CV_Assert(inpshape_.dims == outshape_.dims);
    CV_Assert(inpshape_.dims == nspatialdims + 2 + int(inpshape_.layout == DATA_LAYOUT_BLOCK));
    CV_Assert_N(inpshape_.layout == outshape_.layout,
                inpshape_[0] == outshape_[0]);

    inpshape = inpshape_;
    outshape = outshape_;
    ngroups = ngroups_;

    int C = inpshape.channels();
    int K = outshape.channels();

    depthwise = ngroups == C && ngroups == K;

    if (inpshape.layout == DATA_LAYOUT_BLOCK) {
        CV_Assert(inpshape.back() == outshape.back());
    }

    fastActivation = fastActivation_;
    activation = activationFunc_;
    activParams = activParams_;

    CV_Assert(wshape_[0] > 0 && wshape_[1] > 0);
    for (int i = 0; i < MAX_CONV_DIMS; i++) {
        kshape[i] = strides[i] = dilations[i] = 1;
        pads[i] = pads[i + MAX_CONV_DIMS] = 0;
        inner[i] = 0;
        inner[i + MAX_CONV_DIMS] = 1;
    }

    for (int i = 0; i < nspatialdims; i++) {
        int j = i + (MAX_CONV_DIMS - nspatialdims);
        kshape[j] = wshape_[i+2];
        CV_Assert(kshape[j] > 0);

        strides[j] = strides_.empty() ? 1 : strides_[i];
        dilations[j] = dilations_.empty() ? 1 : dilations_[i];

        CV_Assert(strides[j] > 0);
        CV_Assert(dilations[j] > 0);

        int pad0, pad1;
        getPadding(pads_, i, nspatialdims, autoPad,
                   {kshape[j], inpshape[i+2], strides[j], dilations[j]}, pad0, pad1);
        CV_Assert_N(pad0 >= 0, pad1 >= 0);
        pads[j] = pad0;
        pads[j + MAX_CONV_DIMS] = pad1;

        computeInnerBounds(inpshape[i+2], outshape[i+2], kshape[j], strides[j], dilations[j],
                           pad0, pad1, inner[j], inner[j + MAX_CONV_DIMS]);
    }

    initOfs();
    if (!depthwise && inpshape.layout == DATA_LAYOUT_BLOCK) {
        int C0 = inpshape.back();
        wshape = getWpackShape(wshape_, ngroups, C0);

        CV_Assert(wshape.dims == 5);
    }
}

void repackConvWeights(const Mat& weights, Mat& Wpack, int outtype, int ngroups, int C0_)
{
    CV_Assert(weights.isContinuous());
    CV_Assert_N(weights.type() == CV_32F, outtype == CV_32F);
    CV_Assert(ngroups > 0);
    CV_Assert((C0_ & (C0_ - 1)) == 0 && C0_ >= 4);

    MatShape wshape = weights.shape();
    CV_Assert(wshape.dims >= 3);

    int K = wshape[0];
    CV_Assert(K % ngroups == 0);

    if (!Wpack.isContinuous()) {
        Wpack.release();
    }
    MatShape wpackShape = getWpackShape(weights.shape(), ngroups, C0_);
    Wpack.create(wpackShape, CV_32F);
    Wpack.setZero();

    parallel_for_(Range(0, K), [&](const Range& range) {
        const ConvWeightPack pack = ConvWeightPack::forConv(wshape, wpackShape, ngroups, C0_);
        const int Cg = pack.Cg, ksize = pack.ksize;
        const size_t tapStride = pack.tapStride();
        const float* wdata = weights.ptr<float>();
        float* Wpackdata = Wpack.ptr<float>();

        for (int k = range.start; k < range.end; ++k) {
            for (int c = 0; c < Cg; ++c) {
                const float* wptr = wdata + ((size_t)(k * Cg + c) * ksize);
                float* wpackptr = Wpackdata + pack.offset(k, c);
                for (int i = 0; i < ksize; ++i) {
                    wpackptr[i*tapStride] = wptr[i];
                }
            }
        }
    });
}


void ConvState::initPooling(const MatShape& inpshape_,
                            const MatShape& outshape_,
                            const std::vector<int>& kshape_,
                            const std::vector<int>& strides_,
                            const std::vector<int>& dilations_,
                            const std::vector<int>& pads_,
                            AutoPadding autoPad, bool ceilMode)
{
    nspatialdims = int(kshape_.size());
    CV_Assert(0 < nspatialdims && nspatialdims <= ConvState::MAX_CONV_DIMS);
    CV_Assert(strides_.empty() || (strides_.size() == size_t(nspatialdims)));
    CV_Assert(dilations_.empty() || (dilations_.size() == size_t(nspatialdims)));
    CV_Assert(pads_.empty() || (pads_.size() == size_t(nspatialdims*2)));
    bool block = inpshape_.layout == DATA_LAYOUT_BLOCK;
    CV_Assert(inpshape_.dims == nspatialdims + 2 + int(block));

    int C = block ? inpshape_.C : inpshape_[1];
    inpshape = inpshape_;
    outshape = outshape_;
    ngroups = C;
    depthwise = true;

    for (int i = 0; i < MAX_CONV_DIMS; i++) {
        kshape[i] = strides[i] = dilations[i] = 1;
        pads[i] = pads[i + MAX_CONV_DIMS] = 0;
        inner[i] = 0;
        inner[i + MAX_CONV_DIMS] = 1;
    }

    for (int i = 0; i < nspatialdims; i++) {
        int j = i + (MAX_CONV_DIMS - nspatialdims);
        kshape[j] = kshape_[i];
        CV_Assert(kshape[j] > 0);

        strides[j] = strides_.empty() ? 1 : strides_[i];
        dilations[j] = dilations_.empty() ? 1 : dilations_[i];

        CV_Assert(strides[j] > 0);
        CV_Assert(dilations[j] > 0);

        int pad0, pad1;
        getPadding(pads_, i, nspatialdims, autoPad,
                   {kshape[j], inpshape[i+2], strides[j], dilations[j]}, pad0, pad1);
        CV_Assert_N(pad0 >= 0, pad1 >= 0);
        pads[j] = pad0;
        pads[j + MAX_CONV_DIMS] = pad1;

        computeInnerBounds(inpshape[i+2], outshape[i+2], kshape[j], strides[j], dilations[j],
                           pad0, pad1, inner[j], inner[j + MAX_CONV_DIMS]);
    }
    initOfs();
}

static MatShape getDeconvWpackShape(const MatShape& wshape, int ngroups, int C0)
{
    CV_Assert(wshape.dims >= 3);
    int C_in = wshape[0], Kg = wshape[1];
    CV_Assert(C_in % ngroups == 0);
    int Cg = C_in / ngroups;
    int ksize = int(wshape.total()) / (C_in * Kg);
    int K0 = C0;
    int Kblk = (Kg + K0 - 1) / K0;
    int C1Max = 0;
    for (int g = 0; g < ngroups; ++g) {
        int c_start = g * Cg;
        int c00 = c_start & (C0 - 1);
        int cblocks = (c00 + Cg + C0 - 1) / C0;
        C1Max = std::max(C1Max, cblocks);
    }
    return MatShape({ngroups, Kblk, ksize, C1Max, C0 * K0}, DATA_LAYOUT_UNKNOWN);
}

MatShape deconvInferShape(const MatShape& inpShape, const MatShape& wshape,
                          const std::vector<int>& kernelShape, int ngroups,
                          const std::vector<int>& strides,
                          const std::vector<int>& dilations,
                          const std::vector<int>& pads,
                          const std::vector<int>& adjustPads,
                          AutoPadding autoPad)
{
    bool blockLayout = (inpShape.layout == DATA_LAYOUT_BLOCK);
    int ndims = inpShape.dims;
    int nspatialdims = ndims - 2 - int(blockLayout);
    CV_Assert(nspatialdims >= 1);
    MatShape outshape = inpShape;

    int kshape_[MatShape::MAX_DIMS];
    if (!kernelShape.empty()) {
        int kshape_size = (int)kernelShape.size();
        for (int i = 0; i < nspatialdims; i++)
            kshape_[i] = kernelShape[kshape_size - nspatialdims + i];
    } else {
        CV_Assert(!wshape.empty() && wshape.dims == nspatialdims + 2);
        for (int i = 0; i < nspatialdims; i++)
            kshape_[i] = wshape[i + 2];
    }

    int K_out = ngroups * wshape[1];
    if (blockLayout) {
        int C0 = inpShape[ndims - 1];
        outshape[1] = (K_out + C0 - 1) / C0;
    } else {
        outshape[1] = K_out;
    }

    CV_Assert(strides.empty() || (int)strides.size() == nspatialdims);
    CV_Assert(dilations.empty() || (int)dilations.size() == nspatialdims);
    CV_Assert(pads.empty() || (int)pads.size() == nspatialdims * 2);
    CV_Assert(adjustPads.empty() || (int)adjustPads.size() == nspatialdims);

    for (int i = 0; i < nspatialdims; i++) {
        int inpsz   = inpShape[i + 2];
        int k_i     = kshape_[i];
        int stride  = strides.empty()  ? 1 : strides[i];
        int dilation = dilations.empty() ? 1 : dilations[i];
        int adj     = adjustPads.empty() ? 0 : adjustPads[i];
        int outsz;
        if (autoPad == AUTO_PAD_NONE || autoPad == AUTO_PAD_VALID) {
            int pad_total = 0;
            if (!pads.empty())
                pad_total = pads[i] + pads[i + nspatialdims];
            outsz = (inpsz - 1) * stride - pad_total + dilation * (k_i - 1) + 1 + adj;
        } else {
            // ONNX: SAME_UPPER/SAME_LOWER pad the input so that output == input * stride.
            outsz = inpsz * stride;
        }
        outshape[i + 2] = outsz;
    }
    outshape.C = blockLayout ? K_out : 0;
    return outshape;
}

void repackDeconvWeights(const Mat& weights, Mat& Wpack, int outtype, int ngroups, int C0_)
{
    CV_Assert(weights.isContinuous());
    CV_Assert_N(weights.type() == CV_32F, outtype == CV_32F);
    CV_Assert(ngroups > 0);
    CV_Assert((C0_ & (C0_ - 1)) == 0 && C0_ >= 4);

    MatShape wshape = weights.shape();
    CV_Assert(wshape.dims >= 3);
    int C_in = wshape[0], Kg = wshape[1];
    CV_Assert(C_in % ngroups == 0);
    int K_out = ngroups * Kg;

    if (!Wpack.isContinuous())
        Wpack.release();

    MatShape wpackShape = getDeconvWpackShape(wshape, ngroups, C0_);
    Wpack.create(wpackShape, CV_32F);
    Wpack.setZero();

    parallel_for_(Range(0, K_out), [&](const Range& range) {
        int Cg = C_in / ngroups;
        int ksize = wpackShape[2], Kblk = wpackShape[1], C1Max = wpackShape[3];
        int C0 = C0_, K0 = C0;
        const float* wdata = weights.ptr<float>();
        float* Wpackdata = Wpack.ptr<float>();

        for (int k = range.start; k < range.end; ++k) {
            int g   = k / Kg;
            int kin = k - g * Kg;       // output channel within group
            int kblk = kin / K0;
            int k0   = kin & (K0 - 1);

            int c_start = g * Cg;
            int c00 = c_start & (C0 - 1);

            for (int c = 0; c < Cg; ++c) {
                int ch = c00 + c;
                int c1  = ch / C0;
                int c0  = ch & (C0 - 1);

                int c_global = g * Cg + c;
                const float* wptr = wdata + (c_global * Kg + kin) * ksize;
                float* wpackptr = Wpackdata + (((g * Kblk + kblk) * ksize * C1Max + c1) * C0 + c0) * K0 + k0;
                for (int i = 0; i < ksize; ++i) {
                    wpackptr[i * (C1Max * C0 * K0)] = wptr[i];
                }
            }
        }
    });
}

void ConvState::initDeconv(const MatShape& inpshape_,
                           const MatShape& wshape_,
                           const MatShape& outshape_,
                           int ngroups_,
                           const std::vector<int>& strides_,
                           const std::vector<int>& dilations_,
                           const std::vector<int>& pads_)
{
    nspatialdims = wshape_.dims - 2;
    CV_Assert(0 < nspatialdims && nspatialdims <= ConvState::MAX_CONV_DIMS);
    CV_Assert(strides_.empty()  || (int)strides_.size()   == nspatialdims);
    CV_Assert(dilations_.empty() || (int)dilations_.size() == nspatialdims);
    CV_Assert(pads_.empty()     || (int)pads_.size()      == nspatialdims * 2);
    CV_Assert(inpshape_.dims == outshape_.dims);
    CV_Assert(inpshape_.dims == nspatialdims + 2 + int(inpshape_.layout == DATA_LAYOUT_BLOCK));

    inpshape = inpshape_;
    outshape = outshape_;
    ngroups = ngroups_;
    depthwise = false;

    fastActivation = FAST_ACTIV_NONE;
    activation = nullptr;
    activParams.clear();

    for (int i = 0; i < MAX_CONV_DIMS; i++) {
        kshape[i] = strides[i] = dilations[i] = 1;
        pads[i] = pads[i + MAX_CONV_DIMS] = 0;
        inner[i] = inner[i + MAX_CONV_DIMS] = 0;
    }

    for (int i = 0; i < nspatialdims; i++) {
        int j = i + (MAX_CONV_DIMS - nspatialdims);
        kshape[j]           = wshape_[i + 2];
        strides[j]          = strides_.empty()   ? 1 : strides_[i];
        dilations[j]        = dilations_.empty()  ? 1 : dilations_[i];
        pads[j]             = pads_.empty() ? 0 : pads_[i];
        pads[j + MAX_CONV_DIMS] = pads_.empty() ? 0 : pads_[i + nspatialdims];
    }

    if (inpshape.layout == DATA_LAYOUT_BLOCK) {
        int C0 = inpshape.back();
        wshape = getDeconvWpackShape(wshape_, ngroups, C0);
        CV_Assert(wshape.dims == 5);
    }
}

void ConvState::initOfs()
{
    CV_Assert(MAX_CONV_DIMS == 3);
    int sdims = nspatialdims;
    int KD = kshape[0], KH = kshape[1], KW = kshape[2];
    int DZ = dilations[0], DY = dilations[1], DX = dilations[2];
    int Hi = sdims > 1 ? inpshape[sdims] : 1;
    int Wi = inpshape[sdims + 1];
    if ((int64_t)KD * KH > INT_MAX / MAX_CONV_DIMS / KW)
        CV_Error(Error::StsOutOfRange, "DNN/Conv: kernel size overflow");
    int ksize = KD*KH*KW;
    int C0 = inpshape.layout == DATA_LAYOUT_BLOCK ? inpshape.back() : 1;
    bool hasInner = inner[0] < inner[MAX_CONV_DIMS] &&
                    inner[1] < inner[MAX_CONV_DIMS + 1] &&
                    inner[2] < inner[MAX_CONV_DIMS + 2];
    coordtab.resize(ksize*MAX_CONV_DIMS);
    ofstab.resize(ksize);
    for (int z = 0, k = 0; z < KD; z++) {
        int dz = z*DZ;
        for (int y = 0; y < KH; y++) {
            int dy = y*DY;
            for (int x = 0; x < KW; x++, k++) {
                int dx = x*DX;
                coordtab[k*MAX_CONV_DIMS] = dz;
                coordtab[k*MAX_CONV_DIMS + 1] = dy;
                coordtab[k*MAX_CONV_DIMS + 2] = dx;
                // only the interior region uses ofstab; there the offsets stay inside the input plane
                int64_t ofs = hasInner ? (((int64_t)dz*Hi + dy)*Wi + dx)*C0 : 0;
                if (ofs > INT_MAX)
                    CV_Error(Error::StsOutOfRange, "DNN/Conv: offset table overflow");
                ofstab[k] = (int)ofs;
            }
        }
    }
}

CV__DNN_INLINE_NS_END
}}
