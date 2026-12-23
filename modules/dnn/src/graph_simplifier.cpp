// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

// Copyright (C) 2020, Intel Corporation, all rights reserved.
// Third party copyrights are property of their respective owners.

#include "precomp.hpp"

#include "graph_simplifier.hpp"

#include <algorithm>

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

// Returns id of a node that produces the tensor or -1 if there is no such node in the graph.
static int getProducerId(const Ptr<ImportGraphWrapper>& net, const std::string& tensorName)
{
    const int numNodes = net->getNumNodes();
    for (int i = 0; i < numNodes; ++i)
    {
        const int numOutputs = net->getNumOutputs(i);
        for (int j = 0; j < numOutputs; j++)
        {
            if (net->getOutputName(i, j) == tensorName)
                return i;
        }
    }
    return -1;  // not found in this graph — input comes from outer scope (valid for subgraphs)
}

int Subgraph::getInputNodeId(const Ptr<ImportGraphWrapper>& net,
                             const Ptr<ImportNodeWrapper>& node,
                             int inpId)
{
    CV_Assert(inpId < node->getNumInputs());
    return getProducerId(net, node->getInputName(inpId));
}

// Two nodes that compute the same, e.g. "x - mean(x)" exported twice.
// Values of constants are not compared: "Resize" patterns use one node for two different constants.
static bool isDuplicatedNode(const Ptr<ImportNodeWrapper>& a, const Ptr<ImportNodeWrapper>& b)
{
    if (a->getType() != b->getType() || a->getNumInputs() != b->getNumInputs())
        return false;
    for (int i = 0; i < a->getNumInputs(); ++i)
    {
        if (a->getInputName(i) != b->getInputName(i))
            return false;
    }
    return a->getType() == "Constant" || a->hasSameAttributes(b);
}

bool Subgraph::match(const Ptr<ImportGraphWrapper>& net, int nodeId,
                     std::vector<int>& matchedNodesIds)
{
    matchedNodesIds.clear();

    // A pattern node to be matched with a producer of the tensor.
    struct Edge
    {
        int targetNodeId;
        std::string tensorName;
    };

    // One way to match the subgraph. Every order of commutative op's inputs has its own candidate.
    struct Candidate
    {
        std::vector<int> nodesIds;             // Matched graph node for every pattern node, -1 if not matched yet.
        std::vector<std::string> tensorsNames; // Tensors that connect the matched nodes with their consumers.
        std::vector<Edge> edges;               // What is left to match.
    };

    // Matches the pattern node and adds its inputs to the list of edges.
    // The second order of inputs of a commutative op goes to a new candidate.
    std::vector<Candidate> candidates;
    auto matchNode = [&](Candidate& candidate, int targetNodeId, int nodeToMatch) -> bool
    {
        candidate.nodesIds[targetNodeId] = nodeToMatch;

        // Empty placeholder matches with any input type
        if (nodes[targetNodeId].empty())
            return true;

        const Ptr<ImportNodeWrapper> node = net->getNode(nodeToMatch);
        if (node->getType() != nodes[targetNodeId])
            return false;

        const std::vector<int>& inputNodes = inputs[targetNodeId];
        const int numInputs = (int)inputNodes.size();
        if (numInputs != node->getNumInputs())
            return false;

        if (net->isCommutativeOp(node->getType()))
        {
            if (numInputs != 2)
                CV_Error(Error::StsNotImplemented, "Commutative op fusion with more than 2 inputs");

            candidates.push_back(candidate);
            candidates.back().edges.push_back({inputNodes[0], node->getInputName(1)});
            candidates.back().edges.push_back({inputNodes[1], node->getInputName(0)});
        }
        for (int i = 0; i < numInputs; ++i)
            candidate.edges.push_back({inputNodes[i], node->getInputName(i)});
        return true;
    };

    Candidate root;
    root.nodesIds.resize(nodes.size(), -1);
    root.tensorsNames.resize(nodes.size());
    if (!matchNode(root, (int)nodes.size() - 1, nodeId))
        return false;
    candidates.push_back(root);

    while (!candidates.empty())
    {
        Candidate candidate = std::move(candidates.back());
        candidates.pop_back();

        bool matched = true;
        while (matched && !candidate.edges.empty())
        {
            const Edge edge = candidate.edges.back();
            candidate.edges.pop_back();

            const int matchedId = candidate.nodesIds[edge.targetNodeId];
            if (matchedId == -1)
            {
                const int inputId = getProducerId(net, edge.tensorName);
                candidate.tensorsNames[edge.targetNodeId] = edge.tensorName;
                matched = inputId != -1 && matchNode(candidate, edge.targetNodeId, inputId);
            }
            else if (candidate.tensorsNames[edge.targetNodeId] != edge.tensorName)
            {
                // A pattern node with several consumers must be the same tensor for all of them.
                const int inputId = getProducerId(net, edge.tensorName);
                matched = !nodes[edge.targetNodeId].empty() && inputId != -1 && inputId != matchedId &&
                          isDuplicatedNode(net->getNode(inputId), net->getNode(matchedId));
            }
        }

        if (matched && std::find(candidate.nodesIds.begin(), candidate.nodesIds.end(), -1) == candidate.nodesIds.end())
        {
            matchedNodesIds = candidate.nodesIds;
            return true;
        }
    }
    return false;
}

void Subgraph::replace(const Ptr<ImportGraphWrapper>& net, const std::vector<int>& matchedNodesIds)
{
    // Extract names of input nodes.
    std::vector<std::string> inputsNames(fusedNodeInputs.size());
    for (int i = 0; i < fusedNodeInputs.size(); ++i)
    {
        std::string inpName;
        // Find input node name looking at inputs of fused nodes.
        for (int j = 0; j < matchedNodesIds.size() && inpName.empty(); ++j)
        {
            Ptr<ImportNodeWrapper> node = net->getNode(matchedNodesIds[j]);
            std::vector<int>& inpIndices = inputs[j];

            CV_Assert(inpIndices.empty() || node->getNumInputs() == inpIndices.size());
            for (int k = 0; k < inpIndices.size(); ++k)
            {
                if (inpIndices[k] == fusedNodeInputs[i])
                {
                    inpName = node->getInputName(k);
                    break;
                }
            }
        }
        CV_Assert(!inpName.empty());
        inputsNames[i] = inpName;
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

    for (const std::string& name : net->getExternallyUsedTensors()) {
        auto it = nodeIds.find(name);
        if (it != nodeIds.end())
            refcounts[it->second] += 1;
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
