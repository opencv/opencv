// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html

#include "precomp.hpp"
#include "dis_flow.hpp"
#include "opencv2/core/hal/intrin.hpp"

namespace cv {
namespace detail {

CV_CPU_OPTIMIZATION_NAMESPACE_BEGIN

void DISPatchInverseSearch(const DISPatchSearchArgs& a, const Range& range);

CV_CPU_OPTIMIZATION_NAMESPACE_END

} // namespace detail
} // namespace cv

#ifndef CV_CPU_OPTIMIZATION_DECLARATIONS_ONLY

namespace cv {
namespace detail {

CV_CPU_OPTIMIZATION_NAMESPACE_BEGIN

static const float DIS_EPS = 0.001F;
static const float DIS_INF = 1E+10F;

/////////////////////////////////////////////* Patch processing functions */////////////////////////////////////////////

/* Some auxiliary macros */
#define HAL_INIT_BILINEAR_8x8_PATCH_EXTRACTION                                                                         \
    v_float32 w00v = vx_setall_f32(w00);                                                                               \
    v_float32 w01v = vx_setall_f32(w01);                                                                               \
    v_float32 w10v = vx_setall_f32(w10);                                                                               \
    v_float32 w11v = vx_setall_f32(w11);                                                                               \
                                                                                                                       \
    v_uint32 I1_row, I1_row_shifted, I1_row_next, I1_row_next_shifted;

#define HAL_INIT_BILINEAR_8x8_PATCH_COLUMN(c)                                                                          \
    /* Preload and expand the first row of I1 for this column block: */                                                \
    I1_row = vx_load_expand_q(I1_ptr + (c));                                                                           \
    I1_row_shifted = vx_load_expand_q(I1_ptr + (c) + 1);

#define HAL_PROCESS_BILINEAR_8x8_PATCH_EXTRACTION(c, row)                                                              \
    /* Load the next row of I1: */                                                                                     \
    I1_row_next = vx_load_expand_q(I1_ptr + ((row) + 1) * I1_stride + (c));                                            \
    I1_row_next_shifted = vx_load_expand_q(I1_ptr + ((row) + 1) * I1_stride + (c) + 1);                                \
                                                                                                                       \
    /* Load current row of I0: */                                                                                      \
    v_uint32 I0_row = vx_load_expand_q(I0_ptr + (row) * I0_stride + (c));                                              \
                                                                                                                       \
    /* Compute diffs between I0 and bilinearly interpolated I1: */                                                     \
    v_float32 I_diff = v_sub(v_add(v_mul(w00v, v_cvt_f32(v_reinterpret_as_s32(I1_row))),                               \
                             v_mul(w01v, v_cvt_f32(v_reinterpret_as_s32(I1_row_shifted))),                             \
                             v_mul(w10v, v_cvt_f32(v_reinterpret_as_s32(I1_row_next))),                                \
                             v_mul(w11v, v_cvt_f32(v_reinterpret_as_s32(I1_row_next_shifted)))),                       \
                             v_cvt_f32(v_reinterpret_as_s32(I0_row)));

#define HAL_BILINEAR_8x8_PATCH_EXTRACTION_NEXT_ROW                                                                     \
    I1_row = I1_row_next;                                                                                              \
    I1_row_shifted = I1_row_next_shifted;

/* This function essentially performs one iteration of gradient descent when finding the most similar patch in I1 for a
 * given one in I0. It assumes that I0_ptr and I1_ptr already point to the corresponding patches and w00, w01, w10, w11
 * are precomputed bilinear interpolation weights. It returns the SSD (sum of squared differences) between these patches
 * and computes the values (dst_dUx, dst_dUy) that are used in the flow vector update. HAL acceleration is implemented
 * only for the default patch size (8x8) and only when the SIMD lane width divides it (vlanes <= 8). Everything is
 * processed in floats as using fixed-point approximations harms the quality significantly.
 */
inline float processPatch(float &dst_dUx, float &dst_dUy, uchar *I0_ptr, uchar *I1_ptr, short *I0x_ptr, short *I0y_ptr,
                          int I0_stride, int I1_stride, float w00, float w01, float w10, float w11, int patch_sz)
{
    float SSD = 0.0f;
#if (CV_SIMD || CV_SIMD_SCALABLE)
    /* The patch row is 8 px wide. Lane counts are powers of two on every backend, so
     * vlanes <= 8 also guarantees that vlanes divides 8; wider vectors use the scalar loop. */
    const int vlanes = VTraits<v_float32>::vlanes();
    if (patch_sz == 8 && vlanes <= 8)
    {
        /* Variables to accumulate the sums */
        v_float32 Ux_vec = vx_setzero_f32();
        v_float32 Uy_vec = vx_setzero_f32();
        v_float32 SSD_vec = vx_setzero_f32();

        HAL_INIT_BILINEAR_8x8_PATCH_EXTRACTION;
        for (int c = 0; c < 8; c += vlanes)
        {
            HAL_INIT_BILINEAR_8x8_PATCH_COLUMN(c);
            for (int row = 0; row < 8; row++)
            {
                HAL_PROCESS_BILINEAR_8x8_PATCH_EXTRACTION(c, row);
                v_float32 I0x_row = v_cvt_f32(vx_load_expand(I0x_ptr + row * I0_stride + c));
                v_float32 I0y_row = v_cvt_f32(vx_load_expand(I0y_ptr + row * I0_stride + c));

                /* Update the sums: */
                Ux_vec = v_add(Ux_vec, v_mul(I_diff, I0x_row));
                Uy_vec = v_add(Uy_vec, v_mul(I_diff, I0y_row));
                SSD_vec = v_add(SSD_vec, v_mul(I_diff, I_diff));

                HAL_BILINEAR_8x8_PATCH_EXTRACTION_NEXT_ROW;
            }
        }

        /* Final reduce operations: */
        dst_dUx = v_reduce_sum(Ux_vec);
        dst_dUy = v_reduce_sum(Uy_vec);
        SSD = v_reduce_sum(SSD_vec);
    }
    else
#endif
    {
        dst_dUx = 0.0f;
        dst_dUy = 0.0f;
        float diff;
        for (int i = 0; i < patch_sz; i++)
            for (int j = 0; j < patch_sz; j++)
            {
                diff = w00 * I1_ptr[i * I1_stride + j] + w01 * I1_ptr[i * I1_stride + j + 1] +
                       w10 * I1_ptr[(i + 1) * I1_stride + j] + w11 * I1_ptr[(i + 1) * I1_stride + j + 1] -
                       I0_ptr[i * I0_stride + j];

                SSD += diff * diff;
                dst_dUx += diff * I0x_ptr[i * I0_stride + j];
                dst_dUy += diff * I0y_ptr[i * I0_stride + j];
            }
    }
    return SSD;
}

/* Same as processPatch, but with patch mean normalization, which improves robustness under changing
 * lighting conditions
 */
inline float processPatchMeanNorm(float &dst_dUx, float &dst_dUy, uchar *I0_ptr, uchar *I1_ptr, short *I0x_ptr,
                                  short *I0y_ptr, int I0_stride, int I1_stride, float w00, float w01, float w10,
                                  float w11, int patch_sz, float x_grad_sum, float y_grad_sum)
{
    float sum_diff = 0.0, sum_diff_sq = 0.0;
    float sum_I0x_mul = 0.0, sum_I0y_mul = 0.0;
    float n = (float)patch_sz * patch_sz;

#if (CV_SIMD || CV_SIMD_SCALABLE)
    const int vlanes = VTraits<v_float32>::vlanes();
    if (patch_sz == 8 && vlanes <= 8)
    {
        /* Variables to accumulate the sums */
        v_float32 sum_I0x_mul_vec = vx_setzero_f32();
        v_float32 sum_I0y_mul_vec = vx_setzero_f32();
        v_float32 sum_diff_vec = vx_setzero_f32();
        v_float32 sum_diff_sq_vec = vx_setzero_f32();

        HAL_INIT_BILINEAR_8x8_PATCH_EXTRACTION;
        for (int c = 0; c < 8; c += vlanes)
        {
            HAL_INIT_BILINEAR_8x8_PATCH_COLUMN(c);
            for (int row = 0; row < 8; row++)
            {
                HAL_PROCESS_BILINEAR_8x8_PATCH_EXTRACTION(c, row);
                v_float32 I0x_row = v_cvt_f32(vx_load_expand(I0x_ptr + row * I0_stride + c));
                v_float32 I0y_row = v_cvt_f32(vx_load_expand(I0y_ptr + row * I0_stride + c));

                /* Update the sums: */
                sum_I0x_mul_vec = v_add(sum_I0x_mul_vec, v_mul(I_diff, I0x_row));
                sum_I0y_mul_vec = v_add(sum_I0y_mul_vec, v_mul(I_diff, I0y_row));
                sum_diff_sq_vec = v_add(sum_diff_sq_vec, v_mul(I_diff, I_diff));
                sum_diff_vec = v_add(sum_diff_vec, I_diff);

                HAL_BILINEAR_8x8_PATCH_EXTRACTION_NEXT_ROW;
            }
        }

        /* Final reduce operations: */
        sum_I0x_mul = v_reduce_sum(sum_I0x_mul_vec);
        sum_I0y_mul = v_reduce_sum(sum_I0y_mul_vec);
        sum_diff = v_reduce_sum(sum_diff_vec);
        sum_diff_sq = v_reduce_sum(sum_diff_sq_vec);
    }
    else
#endif
    {
        float diff;
        for (int i = 0; i < patch_sz; i++)
            for (int j = 0; j < patch_sz; j++)
            {
                diff = w00 * I1_ptr[i * I1_stride + j] + w01 * I1_ptr[i * I1_stride + j + 1] +
                       w10 * I1_ptr[(i + 1) * I1_stride + j] + w11 * I1_ptr[(i + 1) * I1_stride + j + 1] -
                       I0_ptr[i * I0_stride + j];

                sum_diff += diff;
                sum_diff_sq += diff * diff;

                sum_I0x_mul += diff * I0x_ptr[i * I0_stride + j];
                sum_I0y_mul += diff * I0y_ptr[i * I0_stride + j];
            }
    }
    dst_dUx = sum_I0x_mul - sum_diff * x_grad_sum / n;
    dst_dUy = sum_I0y_mul - sum_diff * y_grad_sum / n;
    return sum_diff_sq - sum_diff * sum_diff / n;
}

/* Similar to processPatch, but compute only the sum of squared differences (SSD) between the patches */
inline float computeSSD(uchar *I0_ptr, uchar *I1_ptr, int I0_stride, int I1_stride, float w00, float w01, float w10,
                        float w11, int patch_sz)
{
    float SSD = 0.0f;
#if (CV_SIMD || CV_SIMD_SCALABLE)
    const int vlanes = VTraits<v_float32>::vlanes();
    if (patch_sz == 8 && vlanes <= 8)
    {
        v_float32 SSD_vec = vx_setzero_f32();
        HAL_INIT_BILINEAR_8x8_PATCH_EXTRACTION;
        for (int c = 0; c < 8; c += vlanes)
        {
            HAL_INIT_BILINEAR_8x8_PATCH_COLUMN(c);
            for (int row = 0; row < 8; row++)
            {
                HAL_PROCESS_BILINEAR_8x8_PATCH_EXTRACTION(c, row);
                SSD_vec = v_add(SSD_vec, v_mul(I_diff, I_diff));
                HAL_BILINEAR_8x8_PATCH_EXTRACTION_NEXT_ROW;
            }
        }
        SSD = v_reduce_sum(SSD_vec);
    }
    else
#endif
    {
        float diff;
        for (int i = 0; i < patch_sz; i++)
            for (int j = 0; j < patch_sz; j++)
            {
                diff = w00 * I1_ptr[i * I1_stride + j] + w01 * I1_ptr[i * I1_stride + j + 1] +
                       w10 * I1_ptr[(i + 1) * I1_stride + j] + w11 * I1_ptr[(i + 1) * I1_stride + j + 1] -
                       I0_ptr[i * I0_stride + j];
                SSD += diff * diff;
            }
    }
    return SSD;
}

/* Same as computeSSD, but with patch mean normalization */
inline float computeSSDMeanNorm(uchar *I0_ptr, uchar *I1_ptr, int I0_stride, int I1_stride, float w00, float w01,
                                float w10, float w11, int patch_sz)
{
    float sum_diff = 0.0f, sum_diff_sq = 0.0f;
    float n = (float)patch_sz * patch_sz;
#if (CV_SIMD || CV_SIMD_SCALABLE)
    const int vlanes = VTraits<v_float32>::vlanes();
    if (patch_sz == 8 && vlanes <= 8)
    {
        v_float32 sum_diff_vec = vx_setzero_f32();
        v_float32 sum_diff_sq_vec = vx_setzero_f32();
        HAL_INIT_BILINEAR_8x8_PATCH_EXTRACTION;
        for (int c = 0; c < 8; c += vlanes)
        {
            HAL_INIT_BILINEAR_8x8_PATCH_COLUMN(c);
            for (int row = 0; row < 8; row++)
            {
                HAL_PROCESS_BILINEAR_8x8_PATCH_EXTRACTION(c, row);
                sum_diff_sq_vec = v_add(sum_diff_sq_vec, v_mul(I_diff, I_diff));
                sum_diff_vec = v_add(sum_diff_vec, I_diff);
                HAL_BILINEAR_8x8_PATCH_EXTRACTION_NEXT_ROW;
            }
        }
        sum_diff = v_reduce_sum(sum_diff_vec);
        sum_diff_sq = v_reduce_sum(sum_diff_sq_vec);
    }
    else
#endif
    {
        float diff;
        for (int i = 0; i < patch_sz; i++)
            for (int j = 0; j < patch_sz; j++)
            {
                diff = w00 * I1_ptr[i * I1_stride + j] + w01 * I1_ptr[i * I1_stride + j + 1] +
                       w10 * I1_ptr[(i + 1) * I1_stride + j] + w11 * I1_ptr[(i + 1) * I1_stride + j + 1] -
                       I0_ptr[i * I0_stride + j];

                sum_diff += diff;
                sum_diff_sq += diff * diff;
            }
    }
    return sum_diff_sq - sum_diff * sum_diff / n;
}

#undef HAL_INIT_BILINEAR_8x8_PATCH_EXTRACTION
#undef HAL_INIT_BILINEAR_8x8_PATCH_COLUMN
#undef HAL_PROCESS_BILINEAR_8x8_PATCH_EXTRACTION
#undef HAL_BILINEAR_8x8_PATCH_EXTRACTION_NEXT_ROW
void DISPatchInverseSearch(const DISPatchSearchArgs& a, const Range& range)
{
    int psz = a.patch_size;
    int psz2 = psz / 2;
    int w_ext = a.w + 2 * a.border_size; //!< width of I1_ext
    int bsz = a.border_size;

    /* Input dense flow */
    float *Ux_ptr = a.Ux;
    float *Uy_ptr = a.Uy;

    /* Output sparse flow */
    float *Sx_ptr = a.Sx;
    float *Sy_ptr = a.Sy;

    uchar *I0_ptr = a.I0;
    uchar *I1_ptr = a.I1;
    short *I0x_ptr = a.I0x;
    short *I0y_ptr = a.I0y;

    /* Precomputed structure tensor */
    float *xx_ptr = a.xx;
    float *yy_ptr = a.yy;
    float *xy_ptr = a.xy;
    /* And extra buffers for mean-normalization: */
    float *x_ptr = a.x;
    float *y_ptr = a.y;

    float *initial_Ux_ptr = a.initial_Ux, *initial_Uy_ptr = a.initial_Uy;
    bool use_temporal_candidates = initial_Ux_ptr != NULL;

    int i, j, dir;
    int start_is, end_is, start_js, end_js;
    int start_i, start_j;
    // Clamp so the psz+1 (bilinear) read stays inside the padded I1_ext buffer even when
    // psz > bsz; unchanged for psz <= bsz (the common case). See #20185.
    float i_lower_limit = std::max(bsz - psz + 1.0f, 0.0f);
    float i_upper_limit = std::min(bsz + a.h - 1.0f, a.h + 2.0f * bsz - 1.0f - psz);
    float j_lower_limit = std::max(bsz - psz + 1.0f, 0.0f);
    float j_upper_limit = std::min(bsz + a.w - 1.0f, a.w + 2.0f * bsz - 1.0f - psz);
    float dUx, dUy, i_I1, j_I1, w00, w01, w10, w11, dx, dy;

#define INIT_BILINEAR_WEIGHTS(Ux, Uy) \
    i_I1 = min(max(i + Uy + bsz, i_lower_limit), i_upper_limit); \
    j_I1 = min(max(j + Ux + bsz, j_lower_limit), j_upper_limit); \
    { \
        float di = i_I1 - floor(i_I1); \
        float dj = j_I1 - floor(j_I1); \
        w11 = di       * dj; \
        w10 = di       * (1 - dj); \
        w01 = (1 - di) * dj; \
        w00 = (1 - di) * (1 - dj); \
    }

#define COMPUTE_SSD(dst, Ux, Uy)                                                                                       \
    INIT_BILINEAR_WEIGHTS(Ux, Uy);                                                                                     \
    if (a.use_mean_normalization)                                                                                   \
        dst = computeSSDMeanNorm(I0_ptr + i * a.w + j, I1_ptr + (int)i_I1 * w_ext + (int)j_I1, a.w, w_ext, w00,  \
                                 w01, w10, w11, psz);                                                                  \
    else                                                                                                               \
        dst = computeSSD(I0_ptr + i * a.w + j, I1_ptr + (int)i_I1 * w_ext + (int)j_I1, a.w, w_ext, w00, w01,     \
                         w10, w11, psz);

    int num_inner_iter = (int)floor(a.grad_descent_iter / (float)a.num_iter);
    for (int iter = 0; iter < a.num_iter; iter++)
    {
        if (iter % 2 == 0)
        {
            dir = 1;
            start_is = min(range.start * a.stripe_sz, a.hs);
            end_is = min(range.end * a.stripe_sz, a.hs);
            start_js = 0;
            end_js = a.ws;
            start_i = start_is * a.patch_stride;
            start_j = 0;
        }
        else
        {
            dir = -1;
            start_is = min(range.end * a.stripe_sz, a.hs) - 1;
            end_is = min(range.start * a.stripe_sz, a.hs) - 1;
            start_js = a.ws - 1;
            end_js = -1;
            start_i = start_is * a.patch_stride;
            start_j = (a.ws - 1) * a.patch_stride;
        }

        i = start_i;
        for (int is = start_is; dir * is < dir * end_is; is += dir)
        {
            j = start_j;
            for (int js = start_js; dir * js < dir * end_js; js += dir)
            {
                if (iter == 0)
                {
                    /* Using result form the previous pyramid level as the very first approximation: */
                    Sx_ptr[is * a.ws + js] = Ux_ptr[(i + psz2) * a.w + j + psz2];
                    Sy_ptr[is * a.ws + js] = Uy_ptr[(i + psz2) * a.w + j + psz2];
                }

                float min_SSD = DIS_INF, cur_SSD;
                if (use_temporal_candidates || a.use_spatial_propagation)
                {
                    COMPUTE_SSD(min_SSD, Sx_ptr[is * a.ws + js], Sy_ptr[is * a.ws + js]);
                }

                if (use_temporal_candidates)
                {
                    /* Try temporal candidates (vectors from the initial flow field that was passed to the function) */
                    COMPUTE_SSD(cur_SSD, initial_Ux_ptr[(i + psz2) * a.w + j + psz2],
                                initial_Uy_ptr[(i + psz2) * a.w + j + psz2]);
                    if (cur_SSD < min_SSD)
                    {
                        min_SSD = cur_SSD;
                        Sx_ptr[is * a.ws + js] = initial_Ux_ptr[(i + psz2) * a.w + j + psz2];
                        Sy_ptr[is * a.ws + js] = initial_Uy_ptr[(i + psz2) * a.w + j + psz2];
                    }
                }

                if (a.use_spatial_propagation)
                {
                    /* Try spatial candidates: */
                    if (dir * js > dir * start_js)
                    {
                        COMPUTE_SSD(cur_SSD, Sx_ptr[is * a.ws + js - dir], Sy_ptr[is * a.ws + js - dir]);
                        if (cur_SSD < min_SSD)
                        {
                            min_SSD = cur_SSD;
                            Sx_ptr[is * a.ws + js] = Sx_ptr[is * a.ws + js - dir];
                            Sy_ptr[is * a.ws + js] = Sy_ptr[is * a.ws + js - dir];
                        }
                    }
                    /* Flow vectors won't actually propagate across different stripes, which is the reason for keeping
                     * the number of stripes constant. It works well enough in practice and doesn't introduce any
                     * visible seams.
                     */
                    if (dir * is > dir * start_is)
                    {
                        COMPUTE_SSD(cur_SSD, Sx_ptr[(is - dir) * a.ws + js], Sy_ptr[(is - dir) * a.ws + js]);
                        if (cur_SSD < min_SSD)
                        {
                            min_SSD = cur_SSD;
                            Sx_ptr[is * a.ws + js] = Sx_ptr[(is - dir) * a.ws + js];
                            Sy_ptr[is * a.ws + js] = Sy_ptr[(is - dir) * a.ws + js];
                        }
                    }
                }

                /* Use the best candidate as a starting point for the gradient descent: */
                float cur_Ux = Sx_ptr[is * a.ws + js];
                float cur_Uy = Sy_ptr[is * a.ws + js];

                /* Computing the inverse of the structure tensor: */
                float detH = xx_ptr[is * a.ws + js] * yy_ptr[is * a.ws + js] -
                             xy_ptr[is * a.ws + js] * xy_ptr[is * a.ws + js];
                if (abs(detH) < DIS_EPS)
                    detH = DIS_EPS;
                float invH11 = yy_ptr[is * a.ws + js] / detH;
                float invH12 = -xy_ptr[is * a.ws + js] / detH;
                float invH22 = xx_ptr[is * a.ws + js] / detH;
                float prev_SSD = DIS_INF, SSD;
                float x_grad_sum = x_ptr[is * a.ws + js];
                float y_grad_sum = y_ptr[is * a.ws + js];

                for (int t = 0; t < num_inner_iter; t++)
                {
                    INIT_BILINEAR_WEIGHTS(cur_Ux, cur_Uy);
                    if (a.use_mean_normalization)
                        SSD = processPatchMeanNorm(dUx, dUy,
                                I0_ptr  + i * a.w + j, I1_ptr + (int)i_I1 * w_ext + (int)j_I1,
                                I0x_ptr + i * a.w + j, I0y_ptr + i * a.w + j,
                                a.w, w_ext, w00, w01, w10, w11, psz,
                                x_grad_sum, y_grad_sum);
                    else
                        SSD = processPatch(dUx, dUy,
                                I0_ptr  + i * a.w + j, I1_ptr + (int)i_I1 * w_ext + (int)j_I1,
                                I0x_ptr + i * a.w + j, I0y_ptr + i * a.w + j,
                                a.w, w_ext, w00, w01, w10, w11, psz);

                    dx = invH11 * dUx + invH12 * dUy;
                    dy = invH12 * dUx + invH22 * dUy;
                    cur_Ux -= dx;
                    cur_Uy -= dy;

                    /* Break when patch distance stops decreasing */
                    if (SSD >= prev_SSD)
                        break;
                    prev_SSD = SSD;
                }

                /* If gradient descent converged to a flow vector that is very far from the initial approximation
                 * (more than patch size) then we don't use it. Noticeably improves the robustness.
                 */
                if (norm(Vec2f(cur_Ux - Sx_ptr[is * a.ws + js], cur_Uy - Sy_ptr[is * a.ws + js])) <= psz)
                {
                    Sx_ptr[is * a.ws + js] = cur_Ux;
                    Sy_ptr[is * a.ws + js] = cur_Uy;
                }
                j += dir * a.patch_stride;
            }
            i += dir * a.patch_stride;
        }
    }
#if (CV_SIMD || CV_SIMD_SCALABLE)
    vx_cleanup();
#endif
#undef INIT_BILINEAR_WEIGHTS
#undef COMPUTE_SSD
}

CV_CPU_OPTIMIZATION_NAMESPACE_END

} // namespace detail
} // namespace cv

#endif // CV_CPU_OPTIMIZATION_DECLARATIONS_ONLY
