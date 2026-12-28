// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#ifndef OPENCV_HAL_RVV_IMGPROC_DERIV_HPP_INCLUDED
#define OPENCV_HAL_RVV_IMGPROC_DERIV_HPP_INCLUDED

#include "rvv_hal.hpp"

#include <algorithm>
#include <vector>

#if CV_HAL_RVV_1P0_ENABLED

namespace cv { namespace rvv_hal { namespace imgproc { namespace common {

// dst = saturate(src * scale + delta), scale and delta are ignored if scaled is false
template<bool scaled>
inline void convertRow(const int16_t* src, uint8_t* dst_data, int width, int dst_depth, float scale, float delta)
{
    size_t vl;
    for (int x = 0; x < width; x += static_cast<int>(vl))
    {
        vl = __riscv_vsetvl_e16m4(width - x);
        vint16m4_t v = __riscv_vle16_v_i16m4(src + x, vl);
        if (scaled || dst_depth == CV_32F)
        {
            vfloat32m8_t f = __riscv_vfwcvt_f_x_v_f32m8(v, vl);
            if (scaled)
                f = __riscv_vfmadd_vf_f32m8(f, scale, __riscv_vfmv_v_f_f32m8(delta, vl), vl);
            if (dst_depth == CV_32F)
            {
                __riscv_vse32_v_f32m8(reinterpret_cast<float*>(dst_data) + x, f, vl);
                continue;
            }
            v = __riscv_vfncvt_x_f_w_i16m4(f, vl);
        }

        if (dst_depth == CV_16S)
            __riscv_vse16_v_i16m4(reinterpret_cast<int16_t*>(dst_data) + x, v, vl);
        else
        {
            vuint16m4_t u = __riscv_vreinterpret_v_i16m4_u16m4(__riscv_vmax_vx_i16m4(v, 0, vl));
            __riscv_vse8_v_u8m2(dst_data + x, __riscv_vnclipu_wx_u8m2(u, 0, __RISCV_VXRM_RNU, vl), vl);
        }
    }
}

// Applies an 8U -> 16S derivative kernel to a submatrix and scales the result.
//
// kernel(start, end, src_data, src_step, dst_data, dst_step, width, height) processes rows of a whole image.
// It gets the submatrix extended by up to radius pixels of the full image from each side,
// so the border is extrapolated only at the sides of the full image.
template<typename Kernel>
inline int invokeDeriv(const uint8_t* src_data, size_t src_step, uint8_t* dst_data, size_t dst_step,
                       int width, int height, int dst_depth,
                       int margin_left, int margin_top, int margin_right, int margin_bottom,
                       int radius, double scale, double delta, Kernel kernel)
{
    const int left = std::min(margin_left, radius), right = std::min(margin_right, radius);
    const int top = std::min(margin_top, radius), bottom = std::min(margin_bottom, radius);
    const int ext_width = left + width + right, ext_height = top + height + bottom;
    const uint8_t* ext_data = src_data - top * src_step - left;
    const auto convert = scale != 1 || delta != 0 ? convertRow<true> : convertRow<false>;

    auto process = [&](const Range& range) -> int
    {
        const int max_rows = 16, align = 64;
        // the submatrix part of each buffer row is aligned
        const size_t row_size = cv::alignSize(static_cast<size_t>(align) + width + right, align);
        const size_t buf_step = row_size * sizeof(int16_t);
        std::vector<int16_t> buf(row_size * std::min(max_rows, range.size()) + align);
        int16_t* rows_data = cv::alignPtr(buf.data(), align * static_cast<int>(sizeof(int16_t))) + align;
        for (int y = range.start; y < range.end; y += max_rows)
        {
            const int rows = std::min(max_rows, range.end - y);
            // the kernel writes row i to dst_data + i * dst_step
            uint8_t* buf_data = reinterpret_cast<uint8_t*>(rows_data - left) - (top + y) * buf_step;
            int res = kernel(top + y, top + y + rows, ext_data, src_step, buf_data, buf_step, ext_width, ext_height);
            if (res != CV_HAL_ERROR_OK)
                return res;
            for (int i = 0; i < rows; i++)
                convert(rows_data + row_size * i, dst_data + (y + i) * dst_step,
                        width, dst_depth, static_cast<float>(scale), static_cast<float>(delta));
        }
        return CV_HAL_ERROR_OK;
    };

    // the kernel rejects unsupported parameters before it writes anything
    int res = process(Range(0, 1));
    if (res == CV_HAL_ERROR_OK && height > 1)
        cv::parallel_for_(Range(1, height), [&](const Range& range) { process(range); }, cv::getNumThreads());
    return res;
}

}}}} // cv::rvv_hal::imgproc::common

#endif // CV_HAL_RVV_1P0_ENABLED

#endif // OPENCV_HAL_RVV_IMGPROC_DERIV_HPP_INCLUDED
