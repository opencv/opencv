// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

// Copyright (C) 2020, Intel Corporation, all rights reserved.
// Third party copyrights are property of their respective owners.

#include "precomp.hpp"

#include "graph_simplifier.hpp"


namespace cv { namespace dnn {

Subgraph::~Subgraph() {}

int Subgraph::addNodeToMatch(const std::string& op, int input_0, int input_1,
                             int input_2, int input_3)
{
    int nodeInputs[] = {input_0, input_1, input_2, input_3};
    int numInputs = 0;
    for (int i = 0; i < 4; ++i)
    {
        numInputs += (int)(nodeInputs[i] != -1);
    }
    return addNodeToMatch(op, std::vector<int>(&nodeInputs[0], &nodeInputs[0] + numInputs));
}

int Subgraph::addNodeToMatch(const std::string& op, const std::vector<int>& inputs_)
{
    for (int i = 0; i < inputs_.size(); ++i)
    {
        CV_Assert(inputs_[i] < (int)nodes.size());
    }
    nodes.push_back(op);
    inputs.push_back(inputs_);
    return nodes.size() - 1;
}

void Subgraph::setFusedNode(const std::string& op, int input_0, int input_1,
                            int input_2, int input_3, int input_4, int input_5)
{
    int nodeInputs[] = {input_0, input_1, input_2, input_3, input_4, input_5};
    int numInputs = 0;
    for (int i = 0; i < 6; ++i)
    {
        CV_Assert(nodeInputs[i] < (int)nodes.size());
        numInputs += (int)(nodeInputs[i] != -1);
    }
    setFusedNode(op, std::vector<int>(&nodeInputs[0], &nodeInputs[0] + numInputs));
}

void Subgraph::setFusedNode(const std::string& op, const std::vector<int>& inputs_)
{
    fusedNodeInputs = inputs_;
    fusedNodeOp = op;
}

int Subgraph::getInputNodeId(const Ptr<ImportGraphWrapper>& net,
                             const Ptr<ImportNodeWrapper>& node,
                             int inpId)
{
    CV_Assert(inpId < node->getNumInputs());
    std::string name = node->getInputName(inpId);
    const int numNodes = net->getNumNodes();
    for (int i = 0; i < numNodes; ++i)
    {
        const int numOutputs = net->getNumOutputs(i);
        for (int j = 0; j < numOutputs; j++)
        {
            if (net->getOutputName(i, j) == name)
                return i;
        }
    }
    return -1;  // not found in this graph — input comes from outer scope (valid for subgraphs)
}

bool Subgraph::match(const Ptr<ImportGraphWrapper>& net, int nodeId,
                     std::vector<int>& matchedNodesIds)
{
    matchedNodesIds.clear();
    matchedTensorNames.clear();

    const Ptr<ImportNodeWrapper> rootNode = net->getNode(nodeId);
    if (!nodes.back().empty() &&
        (rootNode->getType() != nodes.back() || rootNode->getNumInputs() != inputs.back().size()))
        return false;

    struct Matcher
    {
        const Ptr<ImportGraphWrapper>& net;
        const std::vector<std::string>& nodes;
        const std::vector<std::vector<int>>& inputs;

        struct Binding
        {
            int nodeId = -1;
            std::string tensorName;
        };
        std::vector<Binding> bindings;
        std::vector<int> bound;

        Matcher(const Ptr<ImportGraphWrapper>& net_,
                const std::vector<std::string>& nodes_,
                const std::vector<std::vector<int>>& inputs_)
            : net(net_), nodes(nodes_), inputs(inputs_), bindings(nodes_.size())
        {
            bound.reserve(nodes.size());
        }

        bool matchInputs(int targetId, const Ptr<ImportNodeWrapper>& node, bool reversed)
        {
            const size_t checkpoint = bound.size();
            const std::vector<int>& inputNodes = inputs[targetId];
            bool matched = true;
            for (int i = 0; i < inputNodes.size(); ++i)
            {
                const int inp = reversed ? 1 - i : i;
                const int targetInput = inputNodes[i];
                const std::string name = node->getInputName(inp);
                Binding& binding = bindings[targetInput];
                if (binding.nodeId >= 0)
                {
                    // The same pattern input must refer to the same tensor,
                    // not merely to an output of the same producer node.
                    if (binding.tensorName != name)
                    {
                        matched = false;
                        break;
                    }
                }
                else
                {
                    int producer = Subgraph::getInputNodeId(net, node, inp);
                    if (producer < 0)
                    {
                        matched = false;
                        break;
                    }
                    binding.nodeId = producer;
                    binding.tensorName = name;
                    bound.push_back(targetInput);
                }
            }

            if (matched && matchNode(targetId - 1))
                return true;

            // A failed permutation must not leave bindings in another branch.
            while (bound.size() > checkpoint)
            {
                bindings[bound.back()] = Binding();
                bound.pop_back();
            }
            return false;
        }

        bool matchNode(int targetId)
        {
            if (targetId < 0)
                return true;
            const int nodeId = bindings[targetId].nodeId;
            if (nodeId < 0)
                return false;
            if (nodes[targetId].empty())
                return matchNode(targetId - 1);

            const Ptr<ImportNodeWrapper> node = net->getNode(nodeId);
            if (node->getType() != nodes[targetId] || node->getNumInputs() != inputs[targetId].size())
                return false;

            const bool commutative = net->isCommutativeOp(node->getType());
            if (commutative && inputs[targetId].size() != 2)
                CV_Error(Error::StsNotImplemented, "Commutative op fusion with more than 2 inputs");

            if (matchInputs(targetId, node, false))
                return true;

            return commutative && inputs[targetId][0] != inputs[targetId][1] &&
                   node->getInputName(0) != node->getInputName(1) &&
                   matchInputs(targetId, node, true);
        }
    };

    // Pattern input indices precede their consumers. Walk in reverse order
    // so every use has to agree on a binding before that node is processed.
    Matcher matcher(net, nodes, inputs);
    matcher.bindings.back().nodeId = nodeId;
    if (!matcher.matchNode(static_cast<int>(nodes.size()) - 1))
        return false;

    matchedNodesIds.reserve(nodes.size());
    matchedTensorNames.reserve(nodes.size());
    for (const auto& binding : matcher.bindings)
    {
        matchedNodesIds.push_back(binding.nodeId);
        matchedTensorNames.push_back(binding.tensorName);
    }
    return true;
}

void Subgraph::replace(const Ptr<ImportGraphWrapper>& net, const std::vector<int>& matchedNodesIds)
{
    // Reuse the tensor names from the successful match, including the
    // selected order of commutative inputs and the producer's output port.
    CV_Assert(matchedTensorNames.size() == matchedNodesIds.size());
    std::vector<std::string> inputsNames(fusedNodeInputs.size());
    for (int i = 0; i < fusedNodeInputs.size(); ++i)
    {
        inputsNames[i] = matchedTensorNames[fusedNodeInputs[i]];
        CV_Assert(!inputsNames[i].empty());
    }

    Ptr<ImportNodeWrapper> node = net->getNode(matchedNodesIds.back());

    // Modify the last node to be a fused one.
    node->setType(fusedNodeOp);
    node->setInputNames(inputsNames);

    std::vector<Ptr<ImportNodeWrapper> > inputNodes(inputsNames.size());
    for (int i = 0; i < inputsNames.size(); ++i)
    {
        inputNodes[i] = net->getNode(getInputNodeId(net, node, i));
    }
    finalize(net, node, inputNodes);
}

void Subgraph::finalize(const Ptr<ImportGraphWrapper>& net,
                        const Ptr<ImportNodeWrapper>& fusedNode,
                        std::vector<Ptr<ImportNodeWrapper> >& inputs) {}

void simplifySubgraphs(const Ptr<ImportGraphWrapper>& net,
                       const std::vector<Ptr<Subgraph> >& patterns)
{
    int numNodes = net->getNumNodes();
    std::vector<int> matchedNodesIds;
    std::vector<int> nodesToRemove;
    for (int j = 0; j < patterns.size(); ++j)
    {
        for (int i = 0; i < numNodes; ++i)
        {
            if (patterns[j]->match(net, i, matchedNodesIds))
            {
                patterns[j]->replace(net, matchedNodesIds);
                // Remove matched nodes except the last one.
                nodesToRemove.insert(nodesToRemove.end(), matchedNodesIds.begin(), matchedNodesIds.end() - 1);
            }
        }
    }

    if (nodesToRemove.empty())
        return;

    // Collect reference counts for every node
    std::vector<int> refcounts(net->getNumNodes(), 0);
    std::map<std::string, int> nodeIds;

    // Register node outputs.
    // Every usage of one of the node's outputs should be counted.
    for (int nodeId = 0; nodeId < refcounts.size(); ++nodeId) {
        for (int i = 0; i < net->getNumOutputs(nodeId); ++i) {
            std::string name = net->getOutputName(nodeId, i);
            nodeIds[name] = nodeId;
        }
    }

    for (int nodeId = 0; nodeId < refcounts.size(); ++nodeId) {
        // Increase counters for node's inputs
        auto node = net->getNode(nodeId);
        for (int i = 0; i < node->getNumInputs(); ++i) {
            std::string inpName = node->getInputName(i);
            if (inpName.empty())
                continue;
            auto it = nodeIds.find(inpName);
            if (it == nodeIds.end())
                continue;
            refcounts[it->second] += 1;
        }
    }

    // Remove all fused nodes. Indices expected to be in descending order.
    std::sort(nodesToRemove.begin(), nodesToRemove.end(), [](int a, int b) { return a > b; });
    for (int nodeId : nodesToRemove) {
        if (refcounts[nodeId] == 0) {
            // Decrease references to node's inputs and remove node itself
            auto node = net->getNode(nodeId);
            for (int i = 0; i < node->getNumInputs(); ++i) {
                std::string inpName = node->getInputName(i);
                auto it = nodeIds.find(inpName);
                if (it == nodeIds.end())
                    continue;
                refcounts[it->second] -= 1;
            }
            net->removeNode(nodeId);
            refcounts[nodeId] = -1;  // Same node cannot be removed twice
        }
    }
}

}}  // namespace cv::dnn
