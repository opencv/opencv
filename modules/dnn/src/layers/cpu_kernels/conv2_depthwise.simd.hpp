// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "../conv2_common.hpp"
#include "opencv2/core/hal/intrin.hpp"
#include "../../hal_replacement.hpp"
#include <cfloat>

// === dispatched calls (implemented here)

namespace cv {
namespace dnn {
CV_CPU_OPTIMIZATION_NAMESPACE_BEGIN

cv::dnn::ConvFunc getDepthwiseConvFunc_(int depth);

CV_CPU_OPTIMIZATION_NAMESPACE_END
}} // cv::dnn::

// === implementation

#ifndef CV_CPU_OPTIMIZATION_DECLARATIONS_ONLY

namespace cv {
namespace dnn {
CV_CPU_OPTIMIZATION_NAMESPACE_BEGIN

static void depthwiseConv32f(const void* inp__, const void* residual__,
                             void* out__, const ConvState& cs,
                             const void* weights__, const float* scale__,
                             const float* bias__)
{
    int NC1 = cs.inpshape[0]*cs.inpshape[1];

    CV_Assert(cs.inpshape.layout == DATA_LAYOUT_BLOCK);
    CV_Assert(cs.outshape.layout == DATA_LAYOUT_BLOCK);
    CV_Assert(cs.inpshape.dims == cs.outshape.dims);

    // Offer this task range to an accelerated HAL first, flattening the descriptor into a
    // stable C argument list (no dnn types cross the boundary). The HAL fuses conv, scale,
    // bias, residual and the fast-activation (out = min(s>=0 ? s : s*alpha, maxval)). A
    // generic activation is a function pointer that cannot cross the ABI, so when one is
    // present we still run the HAL for the heavy conv and apply the (elementwise) activation
    // over this range afterwards -- matching the built-in fast-epilogue-then-activation
    // order below. On NOT_IMPLEMENTED fall through to the built-in path.
    int sd = cs.nspatialdims;
    int insize[3]  = { sd > 2 ? cs.inpshape[sd-1] : 1, sd > 1 ? cs.inpshape[sd] : 1, cs.inpshape[sd+1] };
    int outsize[3] = { sd > 2 ? cs.outshape[sd-1] : 1, sd > 1 ? cs.outshape[sd] : 1, cs.outshape[sd+1] };
    {
        float maxval = FLT_MAX, default_alpha = 0.f;
        const float* prelu_slope = nullptr;
        switch (cs.fastActivation) {
            case FAST_ACTIV_CLIP:       maxval = cs.activParams[1]; break;
            case FAST_ACTIV_LEAKY_RELU: default_alpha = cs.activParams[0]; break;
            case FAST_ACTIV_PRELU:      prelu_slope = cs.activParams.data(); break;
            case FAST_ACTIV_NONE:       default_alpha = 1.f; break;
            default: break; // FAST_ACTIV_RELU: maxval = FLT_MAX, default_alpha = 0
        }
        int hal_res = cv_hal_dnn_depthwise_conv32f(
                 (const float*)inp__, (const float*)residual__, (float*)out__,
                 (const float*)weights__, scale__, bias__,
                 cs.inpshape.C, cs.inpshape.back(), cs.inpshape[1],
                 insize, outsize, cs.strides, cs.pads, cs.inner,
                 cs.coordtab.data(), cs.ofstab.data(), (int)cs.ofstab.size(),
                 maxval, default_alpha, prelu_slope,
                 0, NC1);
        if (hal_res == CV_HAL_ERROR_OK) {
            if (cs.activation) {
                // The HAL wrote conv + scale/bias/residual with an identity fast-epilogue;
                // apply the generic activation in place over this range's output planes.
                int planesz = outsize[0]*outsize[1]*outsize[2]*cs.inpshape.back();
                const float* activParams = cs.activParams.data();
                parallel_for_(Range(0, NC1), [&](const Range& r) {
                    float* outp = (float*)out__ + (size_t)r.start*planesz;
                    for (int nc1 = r.start; nc1 < r.end; nc1++, outp += planesz)
                        cs.activation(outp, outp, planesz, activParams);
                });
            }
            return;
        }
        else if (hal_res != CV_HAL_ERROR_NOT_IMPLEMENTED)
            CV_Error_(cv::Error::StsInternal,
                ("HAL implementation dnn_depthwise_conv32f ==> cv_hal_dnn_depthwise_conv32f returned %d (0x%08x)", hal_res, hal_res));
    }

    const int nrows = outsize[0]*outsize[1];
    const double row_macs = (double)outsize[2]*cs.outshape.back()*cs.ofstab.size();
    const int nchunks = computeSpatChunks(NC1, nrows, row_macs, 1);
    const int ntasks = NC1*nchunks;

    parallel_for_(Range(0, ntasks), [&](const Range& range)
    {
        constexpr int MAX_CONV_DIMS = ConvState::MAX_CONV_DIMS;
        constexpr int C0 = 8;

        CV_Assert(cs.nspatialdims <= MAX_CONV_DIMS && MAX_CONV_DIMS == 3);
        CV_Assert(C0 == cs.inpshape.back());

        int sdims = cs.nspatialdims;
        int C = cs.inpshape.C;
        int C1 = cs.inpshape[1];
        int Di = sdims > 2 ? cs.inpshape[sdims - 1] : 1;
        int Hi = sdims > 1 ? cs.inpshape[sdims] : 1;
        int Wi = cs.inpshape[sdims + 1];
        int D = sdims > 2 ? cs.outshape[sdims - 1] : 1;
        int H = sdims > 1 ? cs.outshape[sdims] : 1;
        int W = cs.outshape[sdims + 1];
        int iplanesize = Di*Hi*Wi*C0;
        int planesize = D*H*W*C0;
        int SZ = cs.strides[0], SY = cs.strides[1], SX = cs.strides[2];
        int padZ0 = cs.pads[0], padY0 = cs.pads[1], padX0 = cs.pads[2];
        int inner_z0 = cs.inner[0], inner_z1 = cs.inner[MAX_CONV_DIMS];
        int inner_y0 = cs.inner[1], inner_y1 = cs.inner[MAX_CONV_DIMS + 1];
        int inner_x0 = cs.inner[2], inner_x1 = cs.inner[MAX_CONV_DIMS + 2];
        int ksize = (int)cs.ofstab.size();
        const int* zyxtab = cs.coordtab.data();
        const int* ofstab = cs.ofstab.data();
        const float* scale_ = scale__;
        const float* bias_ = bias__;

        FastActivation fastActivation = cs.fastActivation;
        const float* activParams = cs.activParams.data();
        ActivationFunc activation = cs.activation;
        float maxval = FLT_MAX, defaultAlpha = 0.f;
        float scalebuf[C0], biasbuf[C0], alphabuf[C0];
        if (fastActivation == FAST_ACTIV_CLIP) {
            CV_Assert(cs.activParams.size() == 2u);
            maxval = activParams[1];
        } else if (fastActivation == FAST_ACTIV_RELU) {
            CV_Assert(!activParams);
        } else if (fastActivation == FAST_ACTIV_LEAKY_RELU) {
            CV_Assert(cs.activParams.size() == 1u);
            defaultAlpha = activParams[0];
        } else if (fastActivation == FAST_ACTIV_PRELU) {
            CV_Assert(cs.activParams.size() == size_t(C));
        } else {
            // FAST_ACTIV_NONE: activation (if any) is handled via function pointer
            defaultAlpha = 1.f;
        }

    #if CV_SIMD
        v_float32 v_maxval = vx_setall_f32(maxval);
        v_float32 z = vx_setzero_f32();
        const int nlanes = VTraits<v_float32>::vlanes();
        // RVV (CV_SIMD_SCALABLE) disabled for the m1 switch: with the fixed C0=8 the
        // block is narrower than the register at VLEN>=512, tripping this assert. Runs
        // scalar on RVV; re-enable via v_setvlmax<v_float32>(C0) (#29493, cf #29180).
        CV_Assert(C0 == nlanes || C0 == nlanes*2 || C0 % (nlanes*4) == 0);
    #endif

        for (int task = range.start; task < range.end; task++) {
            const int nc1 = task / nchunks, chunk = task - nc1*nchunks;
            const int r0 = (int)((int64_t)chunk*nrows/nchunks);
            const int r1 = (int)((int64_t)(chunk + 1)*nrows/nchunks);
            const size_t outofs = (size_t)nc1*planesize + (size_t)r0*W*C0;
            const float* inp = (const float*)inp__ + (size_t)nc1*iplanesize;
            float* out = (float*)out__ + outofs;
            const float* residual = residual__ ? (const float*)residual__ + outofs : nullptr;
            float* const outrows = out;
            int n = nc1 / C1;
            int c_base = (nc1 - n*C1)*C0;
            int c_count = std::min(C0, C - c_base);
            const float* weights = (const float*)weights__ + (c_base/C0)*ksize*C0;

            {
                int c = 0;
                for (; c < c_count; c++) {
                    scalebuf[c] = scale_ ? scale_[c_base + c] : 1.f;
                    biasbuf[c] = bias_ ? bias_[c_base + c] : 0.f;
                    alphabuf[c] = fastActivation == FAST_ACTIV_PRELU ? activParams[c_base + c] : defaultAlpha;
                }
                for (; c < C0; c++) {
                    scalebuf[c] = 0.f;
                    biasbuf[c] = 0.f;
                    alphabuf[c] = 0.f;
                }
            }

            for (int z0 = r0 / H; z0*H < r1; z0++) {
                int zi_ = z0*SZ - padZ0;
                for (int y0 = std::max(r0 - z0*H, 0), y1 = std::min(r1 - z0*H, H); y0 < y1;
                     y0++, out += W*C0, residual += (residual ? W*C0 : 0)) {
                    //int64_t x0 = 0, x1 = W;
                    int x0 = 0;
                    int x1 = z0 >= inner_z0 && z0 < inner_z1 &&
                        y0 >= inner_y0 && y0 < inner_y1 ? inner_x0 : W;
                    int yi_ = y0*SY - padY0;

                #if !(CV_SIMD)
                    memset(out, 0, W*C0*sizeof(out[0]));
                #endif

                    for(;;) {
                    #if CV_SIMD
                        if (nlanes == C0) {
                            v_float32 sc0 = vx_load(scalebuf), b0 = vx_load(biasbuf);
                            v_float32 alpha0 = vx_load(alphabuf);
                            for (; x0 < x1; x0++) {
                                int xi_ = x0*SX - padX0;
                                v_float32 s0 = z;
                                for (int k = 0; k < ksize; k++) {
                                    int zi = zi_ + zyxtab[k*MAX_CONV_DIMS];
                                    int yi = yi_ + zyxtab[k*MAX_CONV_DIMS + 1];
                                    int xi = xi_ + zyxtab[k*MAX_CONV_DIMS + 2];
                                    v_float32 v0, w0;
                                    if ((unsigned)zi >= (unsigned)Di ||
                                        (unsigned)yi >= (unsigned)Hi ||
                                        (unsigned)xi >= (unsigned)Wi)
                                        continue;
                                    v0 = vx_load(inp + ((zi*Hi + yi)*Wi + xi)*C0);
                                    w0 = vx_load(weights + k*C0);
                                    s0 = v_fma(v0, w0, s0);
                                }
                                s0 = v_fma(s0, sc0, b0);
                                if (residual)
                                    s0 = v_add(s0, vx_load(residual + x0*C0));
                                s0 = v_min(v_select(v_ge(s0, z), s0, v_mul(s0, alpha0)), v_maxval);
                                vx_store(out + x0*C0, s0);
                            }
                        } else {
                            for (; x0 < x1; x0++) {
                                int xi_ = x0*SX - padX0;
                                for (int c = 0; c < C0; c += nlanes*2) {
                                    v_float32 s0 = z, s1 = z;
                                    for (int k = 0; k < ksize; k++) {
                                        int zi = zi_ + zyxtab[k*MAX_CONV_DIMS];
                                        int yi = yi_ + zyxtab[k*MAX_CONV_DIMS + 1];
                                        int xi = xi_ + zyxtab[k*MAX_CONV_DIMS + 2];
                                        v_float32 v0, v1, w0, w1;
                                        if ((unsigned)zi >= (unsigned)Di ||
                                            (unsigned)yi >= (unsigned)Hi ||
                                            (unsigned)xi >= (unsigned)Wi)
                                            continue;
                                        int ofs_k = ((zi*Hi + yi)*Wi + xi)*C0 + c;
                                        int ofs_w = k*C0;
                                        v0 = vx_load(inp + ofs_k);
                                        v1 = vx_load(inp + ofs_k + nlanes);
                                        w0 = vx_load(weights + ofs_w);
                                        w1 = vx_load(weights + ofs_w + nlanes);
                                        s0 = v_fma(v0, w0, s0);
                                        s1 = v_fma(v1, w1, s1);
                                    }
                                    s0 = v_fma(s0, vx_load(scalebuf + c), vx_load(biasbuf + c));
                                    s1 = v_fma(s1, vx_load(scalebuf + c + nlanes), vx_load(biasbuf + c + nlanes));
                                    if (residual) {
                                        s0 = v_add(s0, vx_load(residual + x0*C0 + c));
                                        s1 = v_add(s1, vx_load(residual + x0*C0 + c + nlanes));
                                    }
                                    v_float32 alpha0 = vx_load(alphabuf + c);
                                    v_float32 alpha1 = vx_load(alphabuf + c + nlanes);

                                    s0 = v_min(v_select(v_ge(s0, z), s0, v_mul(s0, alpha0)), v_maxval);
                                    s1 = v_min(v_select(v_ge(s1, z), s1, v_mul(s1, alpha1)), v_maxval);
                                    vx_store(out + x0*C0 + c, s0);
                                    vx_store(out + x0*C0 + c + nlanes, s1);
                                }
                            }
                        }
                    #else
                        for (; x0 < x1; x0++) {
                            int xi_ = x0*SX - padX0;
                            for (int k = 0; k < ksize; k++) {
                                int zi = zi_ + zyxtab[k*MAX_CONV_DIMS];
                                int yi = yi_ + zyxtab[k*MAX_CONV_DIMS + 1];
                                int xi = xi_ + zyxtab[k*MAX_CONV_DIMS + 2];
                                if ((unsigned)zi >= (unsigned)Di ||
                                    (unsigned)yi >= (unsigned)Hi ||
                                    (unsigned)xi >= (unsigned)Wi)
                                    continue;
                                const float* inptr = inp + ((zi*Hi + yi)*Wi + xi)*C0;
                                for (int c = 0; c < C0; c++)
                                    out[x0*C0 + c] += inptr[c]*weights[k*C0 + c];
                            }
                        }
                    #endif

                        if (x0 == W)
                            break;
                        x1 = inner_x1;

                    #if CV_SIMD
                        if (nlanes == C0) {
                            v_float32 sc0 = vx_load(scalebuf), b0 = vx_load(biasbuf), alpha0 = vx_load(alphabuf);
                            for (; x0 < x1; x0++) {
                                int xi_ = x0*SX - padX0;
                                const float* inp_xi = inp + ((Hi*zi_ + yi_)*Wi + xi_)*C0;

                                v_float32 s0 = z;
                                for (int k = 0; k < ksize; k++) {
                                    v_float32 v0 = vx_load(inp_xi + ofstab[k]);
                                    v_float32 w0 = vx_load(weights + k*C0);
                                    s0 = v_fma(v0, w0, s0);
                                }
                                s0 = v_fma(s0, sc0, b0);
                                if (residual)
                                    s0 = v_add(s0, vx_load(residual + x0*C0));
                                s0 = v_min(v_select(v_ge(s0, z), s0, v_mul(s0, alpha0)), v_maxval);
                                vx_store(out + x0*C0, s0);
                            }
                        } else if (nlanes*2 == C0) {
                            v_float32 sc0 = vx_load(scalebuf), sc1 = vx_load(scalebuf + nlanes);
                            v_float32 b0 = vx_load(biasbuf), b1 = vx_load(biasbuf + nlanes);
                            v_float32 alpha0 = vx_load(alphabuf), alpha1 = vx_load(alphabuf + nlanes);
                            for (; x0 < x1; x0++) {
                                int xi_ = x0*SX - padX0;
                                const float* inp_xi = inp + ((Hi*zi_ + yi_)*Wi + xi_)*C0;

                                v_float32 s0 = z, s1 = z;
                                for (int k = 0; k < ksize; k++) {
                                    int ofs_k = ofstab[k], ofs_w = k*C0;
                                    v_float32 v0 = vx_load(inp_xi + ofs_k);
                                    v_float32 v1 = vx_load(inp_xi + ofs_k + nlanes);
                                    v_float32 w0 = vx_load(weights + ofs_w);
                                    v_float32 w1 = vx_load(weights + ofs_w + nlanes);
                                    s0 = v_fma(v0, w0, s0);
                                    s1 = v_fma(v1, w1, s1);
                                }
                                s0 = v_fma(s0, sc0, b0);
                                s1 = v_fma(s1, sc1, b1);
                                if (residual) {
                                    s0 = v_add(s0, vx_load(residual + x0*C0));
                                    s1 = v_add(s1, vx_load(residual + x0*C0 + nlanes));
                                }
                                s0 = v_min(v_select(v_ge(s0, z), s0, v_mul(s0, alpha0)), v_maxval);
                                s1 = v_min(v_select(v_ge(s1, z), s1, v_mul(s1, alpha1)), v_maxval);
                                vx_store(out + x0*C0, s0);
                                vx_store(out + x0*C0 + nlanes, s1);
                            }
                        } else {
                            for (; x0 < x1; x0++) {
                                int xi_ = x0*SX - padX0;
                                for (int c = 0; c < C0; c += nlanes*4) {
                                    const float* inp_xi = inp + ((Hi*zi_ + yi_)*Wi + xi_)*C0 + c;
                                    v_float32 s0 = z, s1 = z, s2 = z, s3 = z;
                                    for (int k = 0; k < ksize; k++) {
                                        int ofs_k = ofstab[k], ofs_w = k*C0 + c;
                                        v_float32 v0 = vx_load(inp_xi + ofs_k);
                                        v_float32 v1 = vx_load(inp_xi + ofs_k + nlanes);
                                        v_float32 v2 = vx_load(inp_xi + ofs_k + nlanes*2);
                                        v_float32 v3 = vx_load(inp_xi + ofs_k + nlanes*3);
                                        v_float32 w0 = vx_load(weights + ofs_w);
                                        v_float32 w1 = vx_load(weights + ofs_w + nlanes);
                                        v_float32 w2 = vx_load(weights + ofs_w + nlanes*2);
                                        v_float32 w3 = vx_load(weights + ofs_w + nlanes*3);
                                        s0 = v_fma(v0, w0, s0);
                                        s1 = v_fma(v1, w1, s1);
                                        s2 = v_fma(v2, w2, s2);
                                        s3 = v_fma(v3, w3, s3);
                                    }
                                    s0 = v_fma(s0, vx_load(scalebuf + c),
                                               vx_load(biasbuf + c));
                                    s1 = v_fma(s1, vx_load(scalebuf + c + nlanes),
                                               vx_load(biasbuf + c + nlanes));
                                    s2 = v_fma(s2, vx_load(scalebuf + c + nlanes*2),
                                               vx_load(biasbuf + c + nlanes*2));
                                    s3 = v_fma(s3, vx_load(scalebuf + c + nlanes*3),
                                               vx_load(biasbuf + c + nlanes*3));

                                    if (residual) {
                                        s0 = v_add(s0, vx_load(residual + x0*C0 + c));
                                        s1 = v_add(s1, vx_load(residual + x0*C0 + c + nlanes));
                                        s2 = v_add(s2, vx_load(residual + x0*C0 + c + nlanes*2));
                                        s3 = v_add(s3, vx_load(residual + x0*C0 + c + nlanes*3));
                                    }

                                    v_float32 alpha0 = vx_load(alphabuf + c);
                                    v_float32 alpha1 = vx_load(alphabuf + c + nlanes);
                                    v_float32 alpha2 = vx_load(alphabuf + c + nlanes*2);
                                    v_float32 alpha3 = vx_load(alphabuf + c + nlanes*3);

                                    s0 = v_min(v_select(v_ge(s0, z), s0, v_mul(s0, alpha0)), v_maxval);
                                    s1 = v_min(v_select(v_ge(s1, z), s1, v_mul(s1, alpha1)), v_maxval);
                                    s2 = v_min(v_select(v_ge(s2, z), s2, v_mul(s2, alpha2)), v_maxval);
                                    s3 = v_min(v_select(v_ge(s3, z), s3, v_mul(s3, alpha3)), v_maxval);
                                    vx_store(out + x0*C0 + c, s0);
                                    vx_store(out + x0*C0 + c + nlanes, s1);
                                    vx_store(out + x0*C0 + c + nlanes*2, s2);
                                    vx_store(out + x0*C0 + c + nlanes*3, s3);
                                }
                            }
                        }
                    #else
                        for (; x0 < x1; x0++) {
                            int xi_ = x0*SX - padX0;
                            const float* inp_xi = inp + ((Hi*zi_ + yi_)*Wi + xi_)*C0;

                            for (int k = 0; k < ksize; k++) {
                                const float* inptr = inp_xi + ofstab[k];
                                for (int c = 0; c < C0; c++)
                                    out[x0*C0 + c] += inptr[c]*weights[k*C0 + c];
                            }
                        }
                    #endif

                        x1 = W;
                    }

                #if !(CV_SIMD)
                    if (residual) {
                        for (int x = 0; x < W*C0; x += C0) {
                            for (int c = 0; c < C0; c++) {
                                float v = out[x + c]*scalebuf[c] + biasbuf[c] + residual[x + c];
                                v = std::min(v*(v >= 0 ? 1.f : alphabuf[c]), maxval);
                                out[x + c] = v;
                            }
                        }
                    } else {
                        for (int x = 0; x < W*C0; x += C0) {
                            for (int c = 0; c < C0; c++) {
                                float v = out[x + c]*scalebuf[c] + biasbuf[c];
                                v = std::min(v*(v >= 0 ? 1.f : alphabuf[c]), maxval);
                                out[x + c] = v;
                            }
                        }
                    }
                #endif
                }
            }

            if (activation)
                activation(outrows, outrows, (r1 - r0)*W*C0, activParams);
        }
    }, convStripes(ntasks, NC1*nrows*row_macs));
}

// FP16/BF16 depthwise convolution, C0 == 8. The C0 channels of a block map one-to-one
// onto the v_float32 lanes, so operands expand on load and pack on store while the MAC
// chain accumulates in FP32.
template <typename _Tp>
static void depthwiseConv16xf(const void* inp__, const void* residual__, void* out__,
                              const ConvState& cs, const void* weights__,
                              const float* scale__, const float* bias__)
{
    // static, so the lambda below does not capture them: MSVC then rejects C0 as an array bound
    static constexpr int MAX_CONV_DIMS = ConvState::MAX_CONV_DIMS;
    static constexpr int C0 = 8;

    CV_Assert(cs.inpshape.layout == DATA_LAYOUT_BLOCK);
    CV_Assert(cs.outshape.layout == DATA_LAYOUT_BLOCK);
    CV_Assert(cs.inpshape.dims == cs.outshape.dims);
    CV_Assert(cs.nspatialdims <= MAX_CONV_DIMS && MAX_CONV_DIMS == 3);
    CV_Assert(C0 == cs.inpshape.back());

    const int sdims = cs.nspatialdims;
    const int C = cs.inpshape.C;
    const int C1 = cs.inpshape[1];
    const int NC1 = cs.inpshape[0]*C1;
    const int Di = sdims > 2 ? cs.inpshape[sdims - 1] : 1;
    const int Hi = sdims > 1 ? cs.inpshape[sdims] : 1;
    const int Wi = cs.inpshape[sdims + 1];
    const int D = sdims > 2 ? cs.outshape[sdims - 1] : 1;
    const int H = sdims > 1 ? cs.outshape[sdims] : 1;
    const int W = cs.outshape[sdims + 1];
    const size_t iplanesize = (size_t)Di*Hi*Wi*C0;
    const size_t planesize = (size_t)D*H*W*C0;
    const int SZ = cs.strides[0], SY = cs.strides[1], SX = cs.strides[2];
    const int padZ0 = cs.pads[0], padY0 = cs.pads[1], padX0 = cs.pads[2];
    const int ksize = (int)cs.ofstab.size();
    const int* zyxtab = cs.coordtab.data();

    const FastActivation fastActivation = cs.fastActivation;
    const float* activParams = cs.activParams.data();
    const ActivationFunc activation = cs.activation;
    float maxval = FLT_MAX, defaultAlpha = 0.f;
    if (fastActivation == FAST_ACTIV_CLIP) {
        CV_Assert(cs.activParams.size() == 2u);
        maxval = activParams[1];
    } else if (fastActivation == FAST_ACTIV_LEAKY_RELU) {
        CV_Assert(cs.activParams.size() == 1u);
        defaultAlpha = activParams[0];
    } else if (fastActivation == FAST_ACTIV_PRELU) {
        CV_Assert(cs.activParams.size() == size_t(C));
    } else if (fastActivation == FAST_ACTIV_NONE) {
        defaultAlpha = 1.f;
    }

#if (CV_SIMD || CV_SIMD_SCALABLE)
    const int nlanes = VTraits<v_float32>::vlanes();
    const bool vec_ok = (nlanes <= C0) && (C0 % nlanes == 0);
#endif

    parallel_for_(Range(0, NC1), [&](const Range& range) {
        float scalebuf[C0], biasbuf[C0], alphabuf[C0];
        std::vector<float> actbuf(activation ? planesize : 0);

        for (int nc1 = range.start; nc1 < range.end; nc1++) {
            const int n = nc1 / C1;
            const int c_base = (nc1 - n*C1)*C0;
            const int c_count = std::min(C0, C - c_base);
            const _Tp* weights = (const _Tp*)weights__ + (c_base/C0)*ksize*C0;
            const _Tp* inp = (const _Tp*)inp__ + (size_t)nc1*iplanesize;
            _Tp* out = (_Tp*)out__ + (size_t)nc1*planesize;
            const _Tp* residual = residual__ ? (const _Tp*)residual__ + (size_t)nc1*planesize : nullptr;

            int c = 0;
            for (; c < c_count; c++) {
                scalebuf[c] = scale__ ? scale__[c_base + c] : 1.f;
                biasbuf[c] = bias__ ? bias__[c_base + c] : 0.f;
                alphabuf[c] = fastActivation == FAST_ACTIV_PRELU ? activParams[c_base + c] : defaultAlpha;
            }
            for (; c < C0; c++) {
                scalebuf[c] = 0.f;
                biasbuf[c] = 0.f;
                alphabuf[c] = 0.f;
            }

            for (int z0 = 0; z0 < D; z0++) {
                const int zi_ = z0*SZ - padZ0;
                for (int y0 = 0; y0 < H; y0++) {
                    const int yi_ = y0*SY - padY0;
                    for (int x0 = 0; x0 < W; x0++) {
                        const int xi_ = x0*SX - padX0;
                        const size_t outofs = (size_t)((z0*H + y0)*W + x0)*C0;

#if (CV_SIMD || CV_SIMD_SCALABLE)
                        if (vec_ok) {
                            for (int co = 0; co < C0; co += nlanes) {
                                v_float32 acc = vx_setzero_f32();
                                for (int k = 0; k < ksize; k++) {
                                    const int zi = zi_ + zyxtab[k*MAX_CONV_DIMS];
                                    const int yi = yi_ + zyxtab[k*MAX_CONV_DIMS + 1];
                                    const int xi = xi_ + zyxtab[k*MAX_CONV_DIMS + 2];
                                    if ((unsigned)zi >= (unsigned)Di ||
                                        (unsigned)yi >= (unsigned)Hi ||
                                        (unsigned)xi >= (unsigned)Wi)
                                        continue;
                                    const _Tp* inptr = inp + (size_t)((zi*Hi + yi)*Wi + xi)*C0 + co;
                                    const _Tp* wptr = weights + k*C0 + co;
                                    acc = v_fma(vx_load_expand(inptr), vx_load_expand(wptr), acc);
                                }
                                acc = v_fma(acc, vx_load(scalebuf + co), vx_load(biasbuf + co));
                                if (residual)
                                    acc = v_add(acc, vx_load_expand(residual + outofs + co));
                                v_float32 z = vx_setzero_f32();
                                acc = v_min(v_select(v_ge(acc, z), acc,
                                                     v_mul(acc, vx_load(alphabuf + co))),
                                            vx_setall_f32(maxval));
                                v_pack_store(out + outofs + co, acc);
                            }
                            continue;
                        }
#endif
                        {
                            float acc[C0];
                            for (int i = 0; i < C0; i++)
                                acc[i] = 0.f;

                            for (int k = 0; k < ksize; k++) {
                                const int zi = zi_ + zyxtab[k*MAX_CONV_DIMS];
                                const int yi = yi_ + zyxtab[k*MAX_CONV_DIMS + 1];
                                const int xi = xi_ + zyxtab[k*MAX_CONV_DIMS + 2];
                                if ((unsigned)zi >= (unsigned)Di ||
                                    (unsigned)yi >= (unsigned)Hi ||
                                    (unsigned)xi >= (unsigned)Wi)
                                    continue;
                                const _Tp* inptr = inp + (size_t)((zi*Hi + yi)*Wi + xi)*C0;
                                const _Tp* wptr = weights + k*C0;
                                for (int i = 0; i < C0; i++)
                                    acc[i] += (float)inptr[i]*(float)wptr[i];
                            }

                            for (int i = 0; i < C0; i++) {
                                float v = acc[i]*scalebuf[i] + biasbuf[i];
                                if (residual)
                                    v += (float)residual[outofs + i];
                                v = v >= 0.f ? v : v*alphabuf[i];
                                out[outofs + i] = _Tp(std::min(v, maxval));
                            }
                        }
                    }
                }

                if (activation) {
                    _Tp* plane = out + (size_t)z0*H*W*C0;
                    const int n_el = H*W*C0;
                    for (int i = 0; i < n_el; i++)
                        actbuf[i] = (float)plane[i];
                    activation(actbuf.data(), actbuf.data(), n_el, activParams);
                    for (int i = 0; i < n_el; i++)
                        plane[i] = _Tp(actbuf[i]);
                }
            }
        }
    });
}

#if CV_SIMD128_FP16
// Native FP16 (NEON_FP16 build): one v_float16x8 per pixel holds its 8 channels, 8 pixels at a time.
template <>
void depthwiseConv16xf<hfloat>(const void* inp__, const void* residual__, void* out__,
                               const ConvState& cs, const void* weights__,
                               const float* scale__, const float* bias__)
{
    // static, so the lambda below does not capture them as array bounds
    static constexpr int MAX_CONV_DIMS = ConvState::MAX_CONV_DIMS;
    static constexpr int C0 = 8, NB = 8;

    CV_Assert(cs.inpshape.layout == DATA_LAYOUT_BLOCK);
    CV_Assert(cs.outshape.layout == DATA_LAYOUT_BLOCK);
    CV_Assert(cs.inpshape.dims == cs.outshape.dims);
    CV_Assert(cs.nspatialdims <= MAX_CONV_DIMS && MAX_CONV_DIMS == 3);
    CV_Assert(C0 == cs.inpshape.back());

    const int sdims = cs.nspatialdims;
    const int C = cs.inpshape.C;
    const int C1 = cs.inpshape[1];
    const int NC1 = cs.inpshape[0]*C1;
    const int Di = sdims > 2 ? cs.inpshape[sdims - 1] : 1;
    const int Hi = sdims > 1 ? cs.inpshape[sdims] : 1;
    const int Wi = cs.inpshape[sdims + 1];
    const int D = sdims > 2 ? cs.outshape[sdims - 1] : 1;
    const int H = sdims > 1 ? cs.outshape[sdims] : 1;
    const int W = cs.outshape[sdims + 1];
    const size_t iplanesize = (size_t)Di*Hi*Wi*C0;
    const size_t planesize = (size_t)D*H*W*C0;
    const int planeblocks = D*H*W;
    const int SZ = cs.strides[0], SY = cs.strides[1], SX = cs.strides[2];
    const int padZ0 = cs.pads[0], padY0 = cs.pads[1], padX0 = cs.pads[2];
    const int ksize = (int)cs.ofstab.size();
    const int* zyxtab = cs.coordtab.data();

    FastActivation fastActivation;
    const float* activParams;
    ActivationFunc activation;
    float maxval, defaultAlpha;
    setupActivation(cs, C, fastActivation, activParams, activation, maxval, defaultAlpha);

    parallel_for_(Range(0, NC1), [&](const Range& range) {
        float scalebuf[C0], biasbuf[C0], alphabuf[C0];
        hfloat zbuf[C0];
        const v_float16x8 vzero = v_setzero_f16(), vmax = v_setall_f16(hfloat(maxval));
        v_store(zbuf, vzero);
        std::vector<float> actbuf(activation ? planesize : 0);

        for (int nc1 = range.start; nc1 < range.end; nc1++) {
            const int n = nc1 / C1;
            const int c_base = (nc1 - n*C1)*C0;
            const int c_count = std::min(C0, C - c_base);
            const hfloat* weights = (const hfloat*)weights__ + (c_base/C0)*ksize*C0;
            const hfloat* inp = (const hfloat*)inp__ + (size_t)nc1*iplanesize;
            hfloat* out = (hfloat*)out__ + (size_t)nc1*planesize;
            const hfloat* residual = residual__ ? (const hfloat*)residual__ + (size_t)nc1*planesize : nullptr;

            fillCoeffBufs(fastActivation, activParams, defaultAlpha, c_count, c_base,
                          scale__, bias__, scalebuf, biasbuf, alphabuf, C0);
            // the per-channel coefficients come as float; narrow them once per block
            const v_float16x8 sc = v_cvt_f16(v_load(scalebuf), v_load(scalebuf + 4));
            const v_float16x8 b = v_cvt_f16(v_load(biasbuf), v_load(biasbuf + 4));
            const v_float16x8 a = v_cvt_f16(v_load(alphabuf), v_load(alphabuf + 4));

            for (int p = 0; p < planeblocks; p += NB) {
                // a short last block repeats its last pixel; those lanes are not stored
                const int nb = std::min(NB, planeblocks - p);
                int zi0[NB], yi0[NB], xi0[NB];
                for (int j = 0; j < NB; j++) {
                    const int pj = p + std::min(j, nb - 1);
                    const int z0 = pj / (H*W), yx = pj - z0*(H*W);
                    const int y0 = yx / W, x0 = yx - y0*W;
                    zi0[j] = z0*SZ - padZ0;
                    yi0[j] = y0*SY - padY0;
                    xi0[j] = x0*SX - padX0;
                }

                v_float16x8 s[NB];
                for (int j = 0; j < NB; j++)
                    s[j] = v_setzero_f16();

                for (int k = 0; k < ksize; k++) {
                    const int* ofs = zyxtab + k*MAX_CONV_DIMS;
                    const v_float16x8 wv = v_load(weights + k*C0);
                    for (int j = 0; j < NB; j++) {
                        const int zi = zi0[j] + ofs[0], yi = yi0[j] + ofs[1], xi = xi0[j] + ofs[2];
                        const bool inside = (unsigned)zi < (unsigned)Di &&
                                            (unsigned)yi < (unsigned)Hi &&
                                            (unsigned)xi < (unsigned)Wi;
                        const hfloat* inptr = inside ? inp + (size_t)((zi*Hi + yi)*Wi + xi)*C0 : zbuf;
                        s[j] = v_fma(v_load(inptr), wv, s[j]);
                    }
                }

                for (int j = 0; j < nb; j++) {
                    const size_t outofs = (size_t)(p + j)*C0;
                    v_float16x8 v = v_fma(s[j], sc, b);
                    if (residual)
                        v = v_add(v, v_load(residual + outofs));
                    v = v_min(v_select(v_ge(v, vzero), v, v_mul(v, a)), vmax);
                    v_store(out + outofs, v);
                }
            }

            if (activation) {
                for (size_t i = 0; i < planesize; i++)
                    actbuf[i] = (float)out[i];
                activation(actbuf.data(), actbuf.data(), planesize, activParams);
                for (size_t i = 0; i < planesize; i++)
                    out[i] = hfloat(actbuf[i]);
            }
        }
    });
}
#endif // CV_SIMD128_FP16

static void depthwiseConv16f(const void* inp, const void* residual, void* out,
                             const ConvState& cs, const void* weights,
                             const float* scale, const float* bias)
{
    depthwiseConv16xf<hfloat>(inp, residual, out, cs, weights, scale, bias);
}

static void depthwiseConv16bf(const void* inp, const void* residual, void* out,
                              const ConvState& cs, const void* weights,
                              const float* scale, const float* bias)
{
    depthwiseConv16xf<bfloat>(inp, residual, out, cs, weights, scale, bias);
}

ConvFunc getDepthwiseConvFunc_(int depth)
{
    if (depth == CV_32F)  return depthwiseConv32f;
    if (depth == CV_16F)  return depthwiseConv16f;
    if (depth == CV_16BF) return depthwiseConv16bf;
    return nullptr;
}

CV_CPU_OPTIMIZATION_NAMESPACE_END
}}

#endif
