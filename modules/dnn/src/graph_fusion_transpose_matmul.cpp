// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

// Folds a Transpose-of-last-two-dims into the consuming MatMul's trans_a / trans_b.
//
// Pattern:
//   X -> Transpose(perm=[0,..,n-3, n-1, n-2]) -> MatMul(., Y)
//   =>  X -> MatMul(trans_a=true, ., Y)
//
// Symmetric on the second operand -> trans_b.

#include "precomp.hpp"
#include "net_impl.hpp"

namespace cv { namespace dnn {
CV__DNN_INLINE_NS_BEGIN

using std::vector;
using std::string;

struct ModelFusionTransposeMatMul
{
    explicit ModelFusionTransposeMatMul(Net::Impl* netimpl_) : netimpl(netimpl_) {}

    void fuse() { fuseGraph(netimpl->mainGraph); }

    static bool isLastTwoSwap(const vector<int>& perm)
    {
        int n = (int)perm.size();
        if (n < 2) return false;
        for (int i = 0; i < n - 2; i++)
            if (perm[i] != i) return false;
        return perm[n - 2] == n - 1 && perm[n - 1] == n - 2;
    }

    bool fuseGraph(Ptr<Graph>& graph)
    {
        const vector<Ptr<LayerInfo>>& prog = graph->prog();
        size_t nops = prog.size();
        bool modified = false;

        for (size_t i = 0; i < nops; i++) {
            if (!prog[i]) continue;
            vector<Ptr<Graph>>* subgraphs = prog[i]->subgraphs();
            if (subgraphs) {
                for (Ptr<Graph>& g : *subgraphs)
                    if (fuseGraph(g)) modified = true;
            }
        }

        // Graph outputs count as uses, so a producer that is one never reaches zero.
        vector<int> usecounts;
        netimpl->useCounts(usecounts);

        std::map<int, int> producer;
        for (size_t i = 0; i < nops; i++) {
            if (!prog[i]) continue;
            for (Arg out : prog[i]->outputs)
                producer[out.idx] = (int)i;
        }

        vector<bool> dropped(nops, false);

        for (size_t i = 0; i < nops; i++) {
            const Ptr<LayerInfo>& layer = prog[i];
            if (!layer || dropped[i]) continue;

            MatMulLayer* mm = dynamic_cast<MatMulLayer*>(layer.get());
            if (!mm) continue;
            // MatMulInt8Layer does not read trans_a/trans_b
            if (dynamic_cast<MatMulInt8Layer*>(layer.get())) continue;

            if (layer->inputs.size() != 2) continue;

            for (int slot = 0; slot < 2; slot++) {
                Arg in = layer->inputs[slot];
                auto it = producer.find(in.idx);
                if (it == producer.end()) continue;
                int prod_idx = it->second;
                if (prod_idx < 0 || dropped[prod_idx]) continue;

                const Ptr<LayerInfo>& pl = prog[prod_idx];
                TransposeLayer* tr = dynamic_cast<TransposeLayer*>(pl.get());
                if (!tr || pl->outputs.size() != 1) continue;
                if (!isLastTwoSwap(tr->perm)) continue;

                // MatMul does not know perm, so leave a Transpose of the wrong rank in place to be
                // rejected. The rank is known here only for graph inputs.
                const int src_dims = netimpl->argData(pl->inputs[0]).shape.dims;
                if (src_dims >= 0 && src_dims != (int)tr->perm.size()) continue;

                if (slot == 0) mm->trans_a = !mm->trans_a;
                else           mm->trans_b = !mm->trans_b;

                // A shared Transpose stays until its last consumer has folded it.
                Arg src = pl->inputs[0];
                layer->inputs[slot] = src;
                usecounts[src.idx]++;
                if (--usecounts[in.idx] == 0) {
                    dropped[prod_idx] = true;
                    usecounts[src.idx]--;
                }
                modified = true;
            }
        }

        if (modified) {
            vector<Ptr<LayerInfo>> newprog;
            newprog.reserve(nops);
            for (size_t i = 0; i < nops; i++) {
                if (!dropped[i] && prog[i])
                    newprog.push_back(prog[i]);
            }
            graph->setProg(newprog);
        }
        return modified;
    }

    Net::Impl* netimpl;
};

void Net::Impl::fuseTransposeMatMul()
{
    ModelFusionTransposeMatMul pass(this);
    pass.fuse();
}

CV__DNN_INLINE_NS_END
}}
