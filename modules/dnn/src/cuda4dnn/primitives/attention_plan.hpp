// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#ifndef OPENCV_DNN_SRC_CUDA4DNN_PRIMITIVES_ATTENTION_PLAN_HPP
#define OPENCV_DNN_SRC_CUDA4DNN_PRIMITIVES_ATTENTION_PLAN_HPP

#include <opencv2/core.hpp>

#include <algorithm>
#include <cstddef>
#include <vector>

namespace cv { namespace dnn { namespace cuda4dnn {

    struct AttentionWorkspacePlan {
        // One query tile's scores, [B*N, q_tile, S], take at most this many bytes (one row if a row alone is larger).
        enum : std::size_t { ATTN_SCORES_BUDGET = std::size_t(64) << 20 };

        std::size_t max_proj_width = 0;
        std::size_t q_tile = 0;
        std::size_t mask_rows_elems = 0;
        std::size_t mask_dims[4] = { 1, 1, 1, 1 };
        bool has_mask = false;
        bool mask_as_scores = false;
        std::size_t workspace_bytes = 0;

        static std::size_t round256(std::size_t bytes) noexcept {
            return ((bytes + 255) / 256) * 256;
        }

        // Query rows per tile: all S while [B*N, S, S] scores fit ATTN_SCORES_BUDGET, else the fewest tiles that fit.
        static std::size_t queryTile(std::size_t B, std::size_t N, std::size_t S, std::size_t elem_size) noexcept {
            const std::size_t rowBytes = B * N * S * elem_size;
            const std::size_t fit = rowBytes ? std::max<std::size_t>(ATTN_SCORES_BUDGET / rowBytes, 1) : S;
            if (fit >= S)
                return S;
            const std::size_t tiles = (S + fit - 1) / fit;
            return (S + tiles - 1) / tiles;
        }

        static AttentionWorkspacePlan build(
            std::size_t B, std::size_t N, std::size_t S,
            const std::vector<std::size_t>& qkv_hidden_sizes,
            std::size_t elem_size,
            bool has_mask_, const std::vector<std::size_t>& mask_shape)
        {
            CV_CheckEQ(qkv_hidden_sizes.size(), static_cast<std::size_t>(3),
                       "DNN/CUDA Attention: qkv_hidden_sizes must have 3 entries");
            CV_CheckGT(N, static_cast<std::size_t>(0), "DNN/CUDA Attention: num_heads must be positive");

            AttentionWorkspacePlan plan;
            const std::size_t headV = qkv_hidden_sizes[2] / N;
            plan.max_proj_width = std::max(qkv_hidden_sizes[0],
                                           std::max(qkv_hidden_sizes[1], qkv_hidden_sizes[2]));
            plan.q_tile = queryTile(B, N, S, elem_size);
            plan.has_mask = has_mask_;

            // Match csl::WorkspaceBuilder::require<T>(): each span is rounded up to 256 bytes independently.
            std::size_t bytes = 0;
            bytes += round256(B * S * plan.max_proj_width * elem_size);
            for (int i = 0; i < 3; i++)
                bytes += round256(B * N * S * (qkv_hidden_sizes[i] / N) * elem_size);
            bytes += round256(B * N * plan.q_tile * S * elem_size);
            bytes += round256(B * N * S * headV * elem_size);

            if (plan.has_mask) {
                for (std::size_t i = 0; i + 4 < mask_shape.size(); ++i)
                    CV_CheckEQ(mask_shape[i], static_cast<std::size_t>(1),
                               "DNN/CUDA Attention: mask leading axes beyond rank 4 must be 1");
                auto maskAxis = [&](std::size_t i) -> std::size_t {
                    return mask_shape.size() + i >= 4 ? mask_shape[mask_shape.size() + i - 4] : 1;
                };
                plan.mask_dims[0] = maskAxis(0);
                plan.mask_dims[1] = maskAxis(1);
                plan.mask_dims[2] = maskAxis(2);
                plan.mask_dims[3] = maskAxis(3);

                CV_Check(plan.mask_dims[0], plan.mask_dims[0] == 1 || plan.mask_dims[0] == B,
                         "DNN/CUDA Attention: the mask batch axis must be 1 or the batch size");
                CV_Check(plan.mask_dims[1], plan.mask_dims[1] == 1 || plan.mask_dims[1] == N,
                         "DNN/CUDA Attention: the mask head axis must be 1 or the number of heads");
                CV_Check(plan.mask_dims[2], plan.mask_dims[2] == 1 || plan.mask_dims[2] == S,
                         "DNN/CUDA Attention: the mask query axis must be 1 or the sequence length");
                CV_Check(plan.mask_dims[3], plan.mask_dims[3] == 1 || plan.mask_dims[3] == S,
                         "DNN/CUDA Attention: the mask key axis must be 1 or the sequence length");

                plan.mask_as_scores = (plan.mask_dims[0] == B && plan.mask_dims[1] == N &&
                                       plan.mask_dims[2] == S && plan.mask_dims[3] == S);
                plan.mask_rows_elems = (!plan.mask_as_scores && plan.mask_dims[2] != 1 &&
                                        plan.mask_dims[0] * plan.mask_dims[1] > 1 && S > plan.q_tile)
                                     ? plan.mask_dims[0] * plan.mask_dims[1] * plan.q_tile * plan.mask_dims[3] : 0;
                if (plan.mask_rows_elems)
                    bytes += round256(plan.mask_rows_elems * elem_size);
            }

            plan.workspace_bytes = bytes;
            return plan;
        }
    };

}}} /* namespace cv::dnn::cuda4dnn */

#endif /* OPENCV_DNN_SRC_CUDA4DNN_PRIMITIVES_ATTENTION_PLAN_HPP */
