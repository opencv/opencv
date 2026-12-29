// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
//
// Copyright (C) 2017, Intel Corporation, all rights reserved.
// Third party copyrights are property of their respective owners.

#include "test_precomp.hpp"
#include <opencv2/dnn/all_layers.hpp>
#include <opencv2/dnn/shape_utils.hpp>

namespace opencv_test { namespace {

int64_t getValueAt(const Mat &m, const int *indices)
{
    if (m.type() == CV_Bool)
        return m.at<bool>(indices);
    else if (m.type() == CV_8U)
        return m.at<uint8_t>(indices);
    else if (m.type() == CV_8S)
        return m.at<int8_t>(indices);
    else if (m.type() == CV_16U)
        return m.at<uint16_t>(indices);
    else if (m.type() == CV_16S)
        return m.at<int16_t>(indices);
    else if (m.type() == CV_32U)
        return m.at<uint32_t>(indices);
    else if (m.type() == CV_32S)
        return m.at<int32_t>(indices);
    else if (m.type() == CV_64U)
        return (int64_t)m.at<uint64_t>(indices);
    else if (m.type() == CV_64S)
        return m.at<int64_t>(indices);
    else
        CV_Error(Error::BadDepth, "Unsupported type");
    return -1;
}

int64_t getValueAt(const Mat &m, int index)
{
    if (m.type() == CV_Bool)
        return m.ptr<bool>()[index];
    else if (m.type() == CV_8U)
        return m.ptr<uint8_t>()[index];
    else if (m.type() == CV_8S)
        return m.ptr<int8_t>()[index];
    else if (m.type() == CV_16U)
        return m.ptr<uint16_t>()[index];
    else if (m.type() == CV_16S)
        return m.ptr<int16_t>()[index];
    else if (m.type() == CV_32U)
        return m.ptr<uint32_t>()[index];
    else if (m.type() == CV_32S)
        return m.ptr<int32_t>()[index];
    else if (m.type() == CV_64U)
        return (int64_t)m.ptr<uint64_t>()[index];
    else if (m.type() == CV_64S)
        return m.ptr<int64_t>()[index];
    else
        CV_Error(Error::BadDepth, "Unsupported type");
    return -1;
}

void fillRandom(Mat& m, int matType, Backend backend)
{
    if (matType == CV_64S && backend == DNN_BACKEND_INFERENCE_ENGINE_NGRAPH)
        cv::randu(m, 1000000000, 1000000100); // Looks like OpenVINO uses int32 internal values for int64 operations
    else if (matType == CV_64S)
        cv::randu(m, 1000000000000000ll, 1000000000000100ll);
    else if (matType == CV_32S)
        cv::randu(m, 1000000000, 1000000100);
    // CV_64U stays inside the int64_t range so getValueAt() round-trips exactly.
    else if (matType == CV_64U)
        cv::randu(m, 1000000000000000ll, 1000000000000100ll);
    else if (matType == CV_32U)
        cv::randu(m, 1000000000, 1000000100);
    else if (matType == CV_16S)
        cv::randu(m, -1000, 1000);
    else if (matType == CV_16U)
        cv::randu(m, 0, 1000);
    else if (matType == CV_8S)
        cv::randu(m, -50, 50);
    else if (matType == CV_8U)
        cv::randu(m, 0, 100);
    else if (matType == CV_Bool)
        cv::randu(m, 0, 2);
    else
        CV_Error(Error::BadDepth, "Unsupported type");
}

void setValueAt(Mat &m, int index, int64_t value)
{
    if (m.type() == CV_Bool)
        m.ptr<bool>()[index] = (bool)value;
    else if (m.type() == CV_8U)
        m.ptr<uint8_t>()[index] = (uint8_t)value;
    else if (m.type() == CV_8S)
        m.ptr<int8_t>()[index] = (int8_t)value;
    else if (m.type() == CV_16U)
        m.ptr<uint16_t>()[index] = (uint16_t)value;
    else if (m.type() == CV_16S)
        m.ptr<int16_t>()[index] = (int16_t)value;
    else if (m.type() == CV_32U)
        m.ptr<uint32_t>()[index] = (uint32_t)value;
    else if (m.type() == CV_32S)
        m.ptr<int32_t>()[index] = (int32_t)value;
    else if (m.type() == CV_64U)
        m.ptr<uint64_t>()[index] = (uint64_t)value;
    else if (m.type() == CV_64S)
        m.ptr<int64_t>()[index] = value;
    else
        CV_Error(Error::BadDepth, "Unsupported type");
}

int64_t minValueAt(int matType)
{
    if (matType == CV_8S)
        return std::numeric_limits<int8_t>::min();
    else if (matType == CV_16S)
        return std::numeric_limits<int16_t>::min();
    else if (matType == CV_32S)
        return std::numeric_limits<int32_t>::min();
    else if (matType == CV_64S)
        return std::numeric_limits<int64_t>::min();
    return 0;
}

// Abs and Sign are decided by the sign of their input, and fillRandom keeps the 32-bit
// and 64-bit signed ranges above zero.
void fillRandomSigned(Mat& m, int matType, Backend backend)
{
    if (matType == CV_32S)
        cv::randu(m, -1000000000, 1000000000);
    else if (matType == CV_64S)
        cv::randu(m, -1000000000000000ll, 1000000000000000ll);
    else
        fillRandom(m, matType, backend);
}

typedef testing::TestWithParam<tuple<int, tuple<Backend, Target> > > Test_NaryEltwise_Int;
TEST_P(Test_NaryEltwise_Int, random)
{
    int matType = get<0>(GetParam());
    tuple<Backend, Target> backend_target= get<1>(GetParam());
    Backend backend = get<0>(backend_target);
    Target target = get<1>(backend_target);

    std::vector<int> inShape{2, 3, 4, 5};
    Mat input1(inShape, matType);
    Mat input2(inShape, matType);
    fillRandom(input1, matType, backend);
    fillRandom(input2, matType, backend);

    Net net;
    LayerParams lp;
    lp.type = "NaryEltwise";
    lp.name = "testLayer";
    if (matType == CV_Bool)
        lp.set("operation", "or");
    else
        lp.set("operation", "add");
    int id = net.addLayerToPrev(lp.name, lp.type, lp);
    net.connect(0, 1, id, 1);

    vector<String> inpNames(2);
    inpNames[0] = "input1";
    inpNames[1] = "input2";
    net.setInputsNames(inpNames);
    net.setInput(input1, inpNames[0]);
    net.setInput(input2, inpNames[1]);

    net.setPreferableBackend(backend);
    net.setPreferableTarget(target);

    Mat re;
    re = net.forward();
    EXPECT_EQ(re.depth(), matType);
    EXPECT_EQ(re.size.dims, 4);
    EXPECT_EQ(re.size[0], input1.size[0]);
    EXPECT_EQ(re.size[1], input1.size[1]);
    EXPECT_EQ(re.size[2], input1.size[2]);
    EXPECT_EQ(re.size[3], input1.size[3]);

    std::vector<int> reIndices(4);
    for (int i0 = 0; i0 < re.size[0]; ++i0)
    {
        reIndices[0] = i0;
        for (int i1 = 0; i1 < re.size[1]; ++i1)
        {
            reIndices[1] = i1;
            for (int i2 = 0; i2 < re.size[2]; ++i2)
            {
                reIndices[2] = i2;
                for (int i3 = 0; i3 < re.size[3]; ++i3)
                {
                    reIndices[3] = i3;
                    if (matType == CV_Bool)
                        EXPECT_EQ(getValueAt(re, reIndices.data()), getValueAt(input1, reIndices.data()) | getValueAt(input2, reIndices.data()));
                    else
                        EXPECT_EQ(getValueAt(re, reIndices.data()), getValueAt(input1, reIndices.data()) + getValueAt(input2, reIndices.data()));
                }
            }
        }
    }
}

INSTANTIATE_TEST_CASE_P(/**/, Test_NaryEltwise_Int, Combine(
    testing::Values(CV_Bool, CV_8U, CV_8S, CV_32S, CV_64S),
    dnnBackendsAndTargets()
));

typedef testing::TestWithParam<tuple<int, tuple<Backend, Target> > > Test_Const_Int;
TEST_P(Test_Const_Int, random)
{
    int matType = get<0>(GetParam());
    tuple<Backend, Target> backend_target= get<1>(GetParam());
    Backend backend = get<0>(backend_target);
    Target target = get<1>(backend_target);

    std::vector<int> inShape{2, 3, 4, 5};
    Mat input1(inShape, matType);
    Mat inputConst(inShape, matType);
    fillRandom(input1, matType, backend);
    fillRandom(inputConst, matType, backend);

    Net net;

    LayerParams lpConst;
    lpConst.type = "Const";
    lpConst.name = "constLayer";
    lpConst.blobs.push_back(inputConst);
    int idConst = net.addLayer(lpConst.name, lpConst.type, lpConst);

    LayerParams lp;
    lp.type = "NaryEltwise";
    lp.name = "testLayer";
    if (matType == CV_Bool)
        lp.set("operation", "or");
    else
        lp.set("operation", "add");
    int idSum = net.addLayer(lp.name, lp.type, lp);

    net.connect(0, 0, idSum, 0);
    net.connect(idConst, 0, idSum, 1);

    net.setInput(input1);
    net.setPreferableBackend(backend);
    net.setPreferableTarget(target);

    Mat re;
    re = net.forward();
    EXPECT_EQ(re.depth(), matType);
    EXPECT_EQ(re.size.dims, 4);
    EXPECT_EQ(re.size[0], input1.size[0]);
    EXPECT_EQ(re.size[1], input1.size[1]);
    EXPECT_EQ(re.size[2], input1.size[2]);
    EXPECT_EQ(re.size[3], input1.size[3]);

    std::vector<int> reIndices(4);
    for (int i0 = 0; i0 < re.size[0]; ++i0)
    {
        reIndices[0] = i0;
        for (int i1 = 0; i1 < re.size[1]; ++i1)
        {
            reIndices[1] = i1;
            for (int i2 = 0; i2 < re.size[2]; ++i2)
            {
                reIndices[2] = i2;
                for (int i3 = 0; i3 < re.size[3]; ++i3)
                {
                    reIndices[3] = i3;
                    if (matType == CV_Bool)
                        EXPECT_EQ(getValueAt(re, reIndices.data()), getValueAt(input1, reIndices.data()) | getValueAt(inputConst, reIndices.data()));
                    else
                        EXPECT_EQ(getValueAt(re, reIndices.data()), getValueAt(input1, reIndices.data()) + getValueAt(inputConst, reIndices.data()));
                }
            }
        }
    }
}

INSTANTIATE_TEST_CASE_P(/**/, Test_Const_Int, Combine(
    testing::Values(CV_Bool, CV_8U, CV_8S, CV_32S, CV_64S),
    dnnBackendsAndTargets()
));


typedef testing::TestWithParam<tuple<int, int, tuple<Backend, Target> > > Test_ScatterND_Int;
TEST_P(Test_ScatterND_Int, random)
{
    int matType = get<0>(GetParam());
    int indicesType = get<1>(GetParam());
    tuple<Backend, Target> backend_target= get<2>(GetParam());
    Backend backend = get<0>(backend_target);
    Target target = get<1>(backend_target);

    const bool wideIntType = matType == CV_16U || matType == CV_16S ||
                             matType == CV_32U || matType == CV_64U;
    if (backend == DNN_BACKEND_INFERENCE_ENGINE_NGRAPH && wideIntType)
        applyTestTag(CV_TEST_TAG_DNN_SKIP_IE_NGRAPH); // OpenVINO carries a tensor type for 8-bit, signed 32/64-bit and float depths only
    if (backend == DNN_BACKEND_CUDA && wideIntType)
        applyTestTag(CV_TEST_TAG_DNN_SKIP_CUDA); // The CUDA wrapper carries a tensor type for 8-bit, signed 32/64-bit and float depths only

    std::vector<int> inShape{2, 3, 4, 5};
    Mat input(inShape, matType);
    fillRandom(input, matType, backend);

    std::vector<int64_t> indicesValues{0, 1, 2, 3,
                                       1, 2, 3, 4};
    std::vector<int64_t> updatesValues{25, 35};
    if (matType == CV_Bool)
    {
        updatesValues[0] = 1;
        updatesValues[1] = 0;
    }

    Mat indices(2, 4, indicesType);
    std::vector<int> updatesShape{2};
    Mat updates(updatesShape, matType);

    for (int i = 0; i < indicesValues.size(); ++i)
    {
        if (indicesType == CV_32S)
            indices.ptr<int32_t>()[i] = indicesValues[i];
        else
            indices.ptr<int64_t>()[i] = indicesValues[i];
    }

    for (int i = 0; i < updatesValues.size(); ++i)
        setValueAt(updates, i, updatesValues[i]);

    Net net;
    LayerParams lp;
    lp.type = "ScatterND";
    lp.name = "testLayer";
    int id = net.addLayerToPrev(lp.name, lp.type, lp);
    net.connect(0, 1, id, 1);
    net.connect(0, 2, id, 2);

    std::vector<String> inpNames(3);
    inpNames[0] = "scattedND_input";
    inpNames[1] = "scatterND_indices";
    inpNames[2] = "scatterND_updates";
    net.setInputsNames(inpNames);
    net.setInput(input, inpNames[0]);
    net.setInput(indices, inpNames[1]);
    net.setInput(updates, inpNames[2]);

    net.setPreferableBackend(backend);
    net.setPreferableTarget(target);

    Mat re;
    re = net.forward();
    EXPECT_EQ(re.depth(), matType);
    EXPECT_EQ(re.size.dims, 4);
    ASSERT_EQ(shape(input), shape(re));

    std::vector<int> reIndices(4);
    for (int i0 = 0; i0 < input.size[0]; ++i0)
    {
        reIndices[0] = i0;
        for (int i1 = 0; i1 < input.size[1]; ++i1)
        {
            reIndices[1] = i1;
            for (int i2 = 0; i2 < input.size[2]; ++i2)
            {
                reIndices[2] = i2;
                for (int i3 = 0; i3 < input.size[3]; ++i3)
                {
                    reIndices[3] = i3;
                    if (reIndices[0] == indicesValues[0] &&
                        reIndices[1] == indicesValues[1] &&
                        reIndices[2] == indicesValues[2] &&
                        reIndices[3] == indicesValues[3])
                    {
                        EXPECT_EQ(getValueAt(re, reIndices.data()), updatesValues[0]);
                    }
                    else if (reIndices[0] == indicesValues[4] &&
                             reIndices[1] == indicesValues[5] &&
                             reIndices[2] == indicesValues[6] &&
                             reIndices[3] == indicesValues[7])
                    {
                        EXPECT_EQ(getValueAt(re, reIndices.data()), updatesValues[1]);
                    }
                    else
                    {
                        EXPECT_EQ(getValueAt(re, reIndices.data()), getValueAt(input, reIndices.data()));
                    }
                }
            }
        }
    }
}

typedef testing::TestWithParam<tuple<int, int, tuple<Backend, Target> > > Test_Scatter_Int;
TEST_P(Test_Scatter_Int, random)
{
    int matType = get<0>(GetParam());
    int indicesType = get<1>(GetParam());
    tuple<Backend, Target> backend_target= get<2>(GetParam());
    Backend backend = get<0>(backend_target);
    Target target = get<1>(backend_target);

    const int axis = 2, scatterAt = 2;
    std::vector<int> inShape{2, 3, 4, 5};
    Mat input(inShape, matType);
    fillRandom(input, matType, backend);

    // One update per (i0, i1, i3), all aimed at the same position along the axis.
    std::vector<int> idxShape{2, 3, 1, 5};
    Mat indices(idxShape, indicesType);
    Mat updates(idxShape, matType);
    for (int i = 0; i < (int)updates.total(); ++i)
    {
        if (indicesType == CV_32S)
            indices.ptr<int32_t>()[i] = scatterAt;
        else
            indices.ptr<int64_t>()[i] = scatterAt;
        setValueAt(updates, i, matType == CV_Bool ? 1 : i + 1);
    }

    Net net;
    LayerParams lp;
    lp.type = "Scatter";
    lp.name = "testLayer";
    lp.set("axis", axis);
    int id = net.addLayerToPrev(lp.name, lp.type, lp);
    net.connect(0, 1, id, 1);
    net.connect(0, 2, id, 2);

    std::vector<String> inpNames(3);
    inpNames[0] = "scatter_input";
    inpNames[1] = "scatter_indices";
    inpNames[2] = "scatter_updates";
    net.setInputsNames(inpNames);
    net.setInput(input, inpNames[0]);
    net.setInput(indices, inpNames[1]);
    net.setInput(updates, inpNames[2]);

    net.setPreferableBackend(backend);
    net.setPreferableTarget(target);

    Mat re;
    re = net.forward();
    EXPECT_EQ(re.depth(), matType);
    ASSERT_EQ(shape(input), shape(re));

    std::vector<int> reIndices(4);
    for (int i0 = 0; i0 < input.size[0]; ++i0)
    {
        reIndices[0] = i0;
        for (int i1 = 0; i1 < input.size[1]; ++i1)
        {
            reIndices[1] = i1;
            for (int i2 = 0; i2 < input.size[2]; ++i2)
            {
                reIndices[2] = i2;
                for (int i3 = 0; i3 < input.size[3]; ++i3)
                {
                    reIndices[3] = i3;
                    if (i2 == scatterAt)
                    {
                        int flat = (i0 * idxShape[1] + i1) * idxShape[3] + i3;
                        EXPECT_EQ(getValueAt(re, reIndices.data()), getValueAt(updates, flat));
                    }
                    else
                        EXPECT_EQ(getValueAt(re, reIndices.data()), getValueAt(input, reIndices.data()));
                }
            }
        }
    }
}

// Only the OpenCV backend implements the integer kernels.
INSTANTIATE_TEST_CASE_P(/**/, Test_Scatter_Int, Combine(
    testing::Values(CV_Bool, CV_8U, CV_8S, CV_16U, CV_16S, CV_32U, CV_32S, CV_64U, CV_64S),
    testing::Values(CV_32S, CV_64S),
    dnnBackendsAndTargets(false, false, true, false, false, false, false, false)
));

INSTANTIATE_TEST_CASE_P(/**/, Test_ScatterND_Int, Combine(
    testing::Values(CV_Bool, CV_8U, CV_8S, CV_16U, CV_16S, CV_32U, CV_32S, CV_64U, CV_64S),
    testing::Values(CV_32S, CV_64S),
    dnnBackendsAndTargets()
));

typedef testing::TestWithParam<tuple<int, tuple<Backend, Target> > > Test_Concat_Int;
TEST_P(Test_Concat_Int, random)
{
    int matType = get<0>(GetParam());
    tuple<Backend, Target> backend_target= get<1>(GetParam());
    Backend backend = get<0>(backend_target);
    Target target = get<1>(backend_target);

    std::vector<int> inShape1{2, 3, 4, 5};
    Mat input1(inShape1, matType);
    fillRandom(input1, matType, backend);
    std::vector<int> inShape2{2, 2, 4, 5};
    Mat input2(inShape2, matType);
    fillRandom(input2, matType, backend);

    Net net;
    LayerParams lp;
    lp.type = "Concat";
    lp.name = "testLayer";
    lp.set<int>("axis", 1);

    int id = net.addLayerToPrev(lp.name, lp.type, lp);
    net.connect(0, 1, id, 1);

    vector<String> inpNames(2);
    inpNames[0] = "input1";
    inpNames[1] = "input2";
    net.setInputsNames(inpNames);
    net.setInput(input1, inpNames[0]);
    net.setInput(input2, inpNames[1]);

    net.setPreferableBackend(backend);
    net.setPreferableTarget(target);

    Mat re;
    re = net.forward();
    EXPECT_EQ(re.depth(), matType);
    EXPECT_EQ(re.size.dims, 4);
    EXPECT_EQ(re.size[0], input1.size[0]);
    EXPECT_EQ(re.size[1], input1.size[1] + input2.size[1]);
    EXPECT_EQ(re.size[2], input1.size[2]);
    EXPECT_EQ(re.size[3], input1.size[3]);

    std::vector<int> inIndices(4);
    std::vector<int> reIndices(4);
    for (int i0 = 0; i0 < re.size[0]; ++i0)
    {
        reIndices[0] = i0;
        inIndices[0] = i0;
        for (int i1 = 0; i1 < re.size[1]; ++i1)
        {
            reIndices[1] = i1;
            if (i1 < input1.size[1])
                inIndices[1] = i1;
            else
                inIndices[1] = i1 - input1.size[1];
            for (int i2 = 0; i2 < re.size[2]; ++i2)
            {
                reIndices[2] = i2;
                inIndices[2] = i2;
                for (int i3 = 0; i3 < re.size[3]; ++i3)
                {
                    reIndices[3] = i3;
                    inIndices[3] = i3;
                    if (i1 < input1.size[1])
                    {
                        EXPECT_EQ(getValueAt(re, reIndices.data()), getValueAt(input1, inIndices.data()));
                    }
                    else
                    {
                        EXPECT_EQ(getValueAt(re, reIndices.data()), getValueAt(input2, inIndices.data()));
                    }
                }
            }
        }
    }
}

INSTANTIATE_TEST_CASE_P(/**/, Test_Concat_Int, Combine(
    testing::Values(CV_Bool, CV_8U, CV_8S, CV_32S, CV_64S),
    dnnBackendsAndTargets()
));

typedef testing::TestWithParam<tuple<int, tuple<Backend, Target> > > Test_ArgMax_Int;
TEST_P(Test_ArgMax_Int, random)
{
    int matType = get<0>(GetParam());
    tuple<Backend, Target> backend_target= get<1>(GetParam());
    Backend backend = get<0>(backend_target);
    Target target = get<1>(backend_target);

    if (backend == DNN_BACKEND_INFERENCE_ENGINE_NGRAPH)
        applyTestTag(CV_TEST_TAG_DNN_SKIP_IE_NGRAPH); // There is a problem with OpenVINO and custom int64 layers. After model compilation the output tensor type changes from int64 to int32

    std::vector<int> inShape{5, 4, 3, 2};
    Mat input(inShape, matType);
    fillRandom(input, matType, backend);

    Net net;
    LayerParams lp;
    lp.type = "Arg";
    lp.name = "testLayer";
    lp.set("op", "max");
    lp.set<int>("keepdims", 0);
    lp.set<int>("axis", 1);
    net.addLayerToPrev(lp.name, lp.type, lp);

    net.setInput(input);
    net.setPreferableBackend(backend);
    net.setPreferableTarget(target);

    Mat re;
    re = net.forward();
    EXPECT_EQ(re.depth(), CV_64S);
    EXPECT_EQ(re.size.dims, 3);
    EXPECT_EQ(re.size[0], inShape[0]);
    EXPECT_EQ(re.size[1], inShape[2]);
    EXPECT_EQ(re.size[2], inShape[3]);

    std::vector<int> inIndices(4);
    std::vector<int> reIndices(3);

    for (int i0 = 0; i0 < re.size[0]; ++i0)
    {
        inIndices[0] = i0;
        reIndices[0] = i0;
        for (int i1 = 0; i1 < re.size[1]; ++i1)
        {
            inIndices[2] = i1;
            reIndices[1] = i1;
            for (int i2 = 0; i2 < re.size[2]; ++i2)
            {
                inIndices[3] = i2;
                reIndices[2] = i2;

                int64_t max_value = -1000000000000000000l;
                int64_t index = 0;
                for (int j = 0; j < input.size[1]; ++j)
                {
                    inIndices[1] = j;
                    int64_t cur_value = getValueAt(input, inIndices.data());
                    if (cur_value > max_value)
                    {
                        max_value = cur_value;
                        index = j;
                    }
                }
                EXPECT_EQ(getValueAt(re, reIndices.data()), index);
            }
        }
    }
}

INSTANTIATE_TEST_CASE_P(/**/, Test_ArgMax_Int, Combine(
    testing::Values(CV_8U, CV_8S, CV_32S, CV_64S),
    dnnBackendsAndTargets()
));

typedef testing::TestWithParam<tuple<int, tuple<Backend, Target> > > Test_Blank_Int;
TEST_P(Test_Blank_Int, random)
{
    int matType = get<0>(GetParam());
    tuple<Backend, Target> backend_target= get<1>(GetParam());
    Backend backend = get<0>(backend_target);
    Target target = get<1>(backend_target);

    std::vector<int> inShape{2, 3, 4, 5};
    Mat input(inShape, matType);
    fillRandom(input, matType, backend);

    Net net;
    LayerParams lp;
    lp.type = "Identity";
    lp.name = "testLayer";
    net.addLayerToPrev(lp.name, lp.type, lp);

    net.setInput(input);
    net.setPreferableBackend(backend);
    net.setPreferableTarget(target);

    Mat re;
    re = net.forward();
    EXPECT_EQ(re.depth(), matType);
    EXPECT_EQ(re.size.dims, 4);
    EXPECT_EQ(re.size[0], 2);
    EXPECT_EQ(re.size[1], 3);
    EXPECT_EQ(re.size[2], 4);
    EXPECT_EQ(re.size[3], 5);

    std::vector<int> reIndices(4);
    for (int i0 = 0; i0 < re.size[0]; ++i0)
    {
        reIndices[0] = i0;
        for (int i1 = 0; i1 < re.size[1]; ++i1)
        {
            reIndices[1] = i1;
            for (int i2 = 0; i2 < re.size[2]; ++i2)
            {
                reIndices[2] = i2;
                for (int i3 = 0; i3 < re.size[3]; ++i3)
                {
                    reIndices[3] = i3;
                    EXPECT_EQ(getValueAt(re, reIndices.data()), getValueAt(input, reIndices.data()));
                }
            }
        }
    }
}

INSTANTIATE_TEST_CASE_P(/**/, Test_Blank_Int, Combine(
    testing::Values(CV_Bool, CV_8U, CV_8S, CV_32S, CV_64S),
    dnnBackendsAndTargets()
));

typedef testing::TestWithParam<tuple<int, tuple<Backend, Target> > > Test_Expand_Int;
TEST_P(Test_Expand_Int, random)
{
    int matType = get<0>(GetParam());
    tuple<Backend, Target> backend_target= get<1>(GetParam());
    Backend backend = get<0>(backend_target);
    Target target = get<1>(backend_target);

    std::vector<int> inShape{2, 3, 1, 5};
    Mat input(inShape, matType);
    fillRandom(input, matType, backend);
    std::vector<int> outShape{2, 1, 4, 5};

    Net net;
    LayerParams lp;
    lp.type = "Expand";
    lp.name = "testLayer";
    lp.set("shape", DictValue::arrayInt<int*>(&outShape[0], outShape.size()));
    net.addLayerToPrev(lp.name, lp.type, lp);

    net.setInput(input);
    net.setPreferableBackend(backend);
    net.setPreferableTarget(target);

    Mat re;
    re = net.forward();
    EXPECT_EQ(re.depth(), matType);
    EXPECT_EQ(re.size.dims, 4);
    EXPECT_EQ(re.size[0], 2);
    EXPECT_EQ(re.size[1], 3);
    EXPECT_EQ(re.size[2], 4);
    EXPECT_EQ(re.size[3], 5);

    std::vector<int> inIndices(4);
    std::vector<int> reIndices(4);
    for (int i0 = 0; i0 < re.size[0]; ++i0)
    {
        inIndices[0] = i0 % inShape[0];
        reIndices[0] = i0;
        for (int i1 = 0; i1 < re.size[1]; ++i1)
        {
            inIndices[1] = i1 % inShape[1];
            reIndices[1] = i1;
            for (int i2 = 0; i2 < re.size[2]; ++i2)
            {
                inIndices[2] = i2 % inShape[2];
                reIndices[2] = i2;
                for (int i3 = 0; i3 < re.size[3]; ++i3)
                {
                    inIndices[3] = i3 % inShape[3];
                    reIndices[3] = i3;
                    EXPECT_EQ(getValueAt(re, reIndices.data()), getValueAt(input, inIndices.data()));
                }
            }
        }
    }
}

INSTANTIATE_TEST_CASE_P(/**/, Test_Expand_Int, Combine(
    testing::Values(CV_Bool, CV_8U, CV_8S, CV_32S, CV_64S),
    dnnBackendsAndTargets()
));

typedef testing::TestWithParam<tuple<tuple<std::vector<int>, std::vector<int> >, int, tuple<Backend, Target> > > Test_Permute_Int;
TEST_P(Test_Permute_Int, random)
{
    const std::vector<int> inShape = get<0>(get<0>(GetParam()));
    const std::vector<int> order = get<1>(get<0>(GetParam()));
    int matType = get<1>(GetParam());
    tuple<Backend, Target> backend_target= get<2>(GetParam());
    Backend backend = get<0>(backend_target);
    Target target = get<1>(backend_target);

    Mat input(inShape, matType);
    fillRandom(input, matType, backend);

    Net net;
    LayerParams lp;
    lp.type = "Permute";
    lp.name = "testLayer";
    lp.set("order", DictValue::arrayInt<const int*>(&order[0], order.size()));
    net.addLayerToPrev(lp.name, lp.type, lp);

    net.setInput(input);
    net.setPreferableBackend(backend);
    net.setPreferableTarget(target);

    Mat re;
    re = net.forward();
    const int dims = (int)order.size();
    EXPECT_EQ(re.depth(), matType);
    ASSERT_EQ(re.dims, dims);
    for (int i = 0; i < dims; ++i)
        ASSERT_EQ(re.size[i], inShape[order[i]]);

    std::vector<int> inIndices(dims);
    for (int pos = 0; pos < (int)re.total(); ++pos)
    {
        // Turn the flat output position into input indices.
        int rest = pos;
        for (int i = dims - 1; i >= 0; --i)
        {
            inIndices[order[i]] = rest % re.size[i];
            rest /= re.size[i];
        }
        EXPECT_EQ(getValueAt(re, pos), getValueAt(input, inIndices.data()));
    }
}

INSTANTIATE_TEST_CASE_P(/**/, Test_Permute_Int, Combine(
    testing::Values(
        std::make_tuple(std::vector<int>{3, 4, 5}, std::vector<int>{0, 2, 1}),
        std::make_tuple(std::vector<int>{2, 3, 4, 5}, std::vector<int>{0, 2, 3, 1}),
        std::make_tuple(std::vector<int>{2, 3, 4, 5, 6}, std::vector<int>{0, 1, 3, 4, 2}),
        std::make_tuple(std::vector<int>{1, 2, 3, 4, 5, 6}, std::vector<int>{0, 1, 3, 2, 4, 5})
    ),
    testing::Values(CV_Bool, CV_8U, CV_8S, CV_32S, CV_64S),
    dnnBackendsAndTargets()
));

typedef testing::TestWithParam<tuple<int, int, tuple<Backend, Target> > > Test_GatherElements_Int;
TEST_P(Test_GatherElements_Int, random)
{
    int matType = get<0>(GetParam());
    int indicesType = get<1>(GetParam());
    tuple<Backend, Target> backend_target= get<2>(GetParam());
    Backend backend = get<0>(backend_target);
    Target target = get<1>(backend_target);

    const bool wideIntType = matType == CV_16U || matType == CV_16S ||
                             matType == CV_32U || matType == CV_64U;
    if (backend == DNN_BACKEND_INFERENCE_ENGINE_NGRAPH && wideIntType)
        applyTestTag(CV_TEST_TAG_DNN_SKIP_IE_NGRAPH); // OpenVINO carries a tensor type for 8-bit, signed 32/64-bit and float depths only
    if (backend == DNN_BACKEND_CUDA && wideIntType)
        applyTestTag(CV_TEST_TAG_DNN_SKIP_CUDA); // The CUDA wrapper carries a tensor type for 8-bit, signed 32/64-bit and float depths only

    std::vector<int> inShape{2, 3, 4, 5};
    Mat input(inShape, matType);
    fillRandom(input, matType, backend);

    std::vector<int> indicesShape{2, 3, 10, 5};
    Mat indicesMat(indicesShape, indicesType);
    cv::randu(indicesMat, 0, 4);

    Net net;
    LayerParams lp;
    lp.type = "GatherElements";
    lp.name = "testLayer";
    lp.set("axis", 2);
    int id = net.addLayerToPrev(lp.name, lp.type, lp);
    net.connect(0, 1, id, 1);

    std::vector<String> inpNames(2);
    inpNames[0] = "gather_input";
    inpNames[1] = "gather_indices";
    net.setInputsNames(inpNames);
    net.setInput(input, inpNames[0]);
    net.setInput(indicesMat, inpNames[1]);

    net.setPreferableBackend(backend);
    net.setPreferableTarget(target);

    Mat re;
    re = net.forward();
    EXPECT_EQ(re.depth(), matType);
    EXPECT_EQ(re.size.dims, 4);
    ASSERT_EQ(shape(indicesMat), shape(re));

    std::vector<int> inIndices(4);
    std::vector<int> reIndices(4);
    for (int i0 = 0; i0 < input.size[0]; ++i0)
    {
        inIndices[0] = i0;
        reIndices[0] = i0;
        for (int i1 = 0; i1 < input.size[1]; ++i1)
        {
            inIndices[1] = i1;
            reIndices[1] = i1;
            for (int i2 = 0; i2 < indicesMat.size[2]; ++i2)
            {
                reIndices[2] = i2;
                for (int i3 = 0; i3 < input.size[3]; ++i3)
                {
                    inIndices[3] = i3;
                    reIndices[3] = i3;
                    inIndices[2] = getValueAt(indicesMat, reIndices.data());
                    EXPECT_EQ(getValueAt(re, reIndices.data()), getValueAt(input, inIndices.data()));
                }
            }
        }
    }
}

INSTANTIATE_TEST_CASE_P(/**/, Test_GatherElements_Int, Combine(
    testing::Values(CV_Bool, CV_8U, CV_8S, CV_16U, CV_16S, CV_32U, CV_32S, CV_64U, CV_64S),
    testing::Values(CV_32S, CV_64S),
    dnnBackendsAndTargets()
));

typedef testing::TestWithParam<tuple<int, int, tuple<Backend, Target> > > Test_Gather_Int;
TEST_P(Test_Gather_Int, random)
{
    int matType = get<0>(GetParam());
    int indicesType = get<1>(GetParam());
    tuple<Backend, Target> backend_target= get<2>(GetParam());
    Backend backend = get<0>(backend_target);
    Target target = get<1>(backend_target);

    std::vector<int> inShape{5, 1};
    Mat input(inShape, matType);
    fillRandom(input, matType, backend);

    std::vector<int> indices_shape = {1, 1};
    Mat indicesMat = cv::Mat(indices_shape, indicesType, 0.0);

    std::vector<int> output_shape = {5, 1};
    cv::Mat outputRef = cv::Mat(output_shape, matType, input(cv::Range::all(), cv::Range(0, 1)).data);

    Net net;
    LayerParams lp;
    lp.type = "Gather";
    lp.name = "testLayer";
    lp.set("axis", 1);
    lp.set("real_ndims", 1);
    int id = net.addLayerToPrev(lp.name, lp.type, lp);
    net.connect(0, 1, id, 1);

    std::vector<String> inpNames(2);
    inpNames[0] = "gather_input";
    inpNames[1] = "gather_indices";
    net.setInputsNames(inpNames);
    net.setInput(input, inpNames[0]);
    net.setInput(indicesMat, inpNames[1]);

    net.setPreferableBackend(backend);
    net.setPreferableTarget(target);

    Mat re;
    re = net.forward();
    EXPECT_EQ(re.depth(), matType);

    ASSERT_EQ(shape(outputRef), shape(re));
    normAssert(outputRef, re);
}

INSTANTIATE_TEST_CASE_P(/**/, Test_Gather_Int, Combine(
    testing::Values(CV_Bool, CV_8U, CV_8S, CV_32S, CV_64S),
    testing::Values(CV_32S, CV_64S),
    dnnBackendsAndTargets()
));

typedef testing::TestWithParam<tuple<int, int, tuple<Backend, Target> > > Test_Cast_Int;
TEST_P(Test_Cast_Int, random)
{
    int inMatType = get<0>(GetParam());
    int outMatType = get<1>(GetParam());
    tuple<Backend, Target> backend_target= get<2>(GetParam());
    Backend backend = get<0>(backend_target);
    Target target = get<1>(backend_target);

    std::vector<int> inShape{2, 3, 4, 5};
    Mat input(inShape, inMatType);
    if (inMatType == CV_Bool || outMatType == CV_Bool)
        cv::randu(input, 0, 1.1);
    else
        cv::randu(input, 0, 100);
    Mat outputRef;
    input.convertTo(outputRef, outMatType);

    Net net;
    LayerParams lp;
    lp.type = "Cast";
    lp.name = "testLayer";
    lp.set("outputType", outMatType);
    net.addLayerToPrev(lp.name, lp.type, lp);

    net.setInput(input);
    net.setPreferableBackend(backend);
    net.setPreferableTarget(target);

    Mat re;
    re = net.forward();
    EXPECT_EQ(re.depth(), outMatType);
    EXPECT_EQ(re.size.dims, 4);

    ASSERT_EQ(shape(input), shape(re));
    normAssert(outputRef, re);
}

INSTANTIATE_TEST_CASE_P(/**/, Test_Cast_Int, Combine(
    testing::Values(CV_Bool, CV_8U, CV_8S, CV_32S, CV_64S),
    testing::Values(CV_Bool, CV_8U, CV_8S, CV_32S, CV_64S),
    dnnBackendsAndTargets()
));

typedef testing::TestWithParam<tuple<int, tuple<Backend, Target> > > Test_Pad_Int;
TEST_P(Test_Pad_Int, random)
{
    int matType = get<0>(GetParam());
    tuple<Backend, Target> backend_target= get<1>(GetParam());
    Backend backend = get<0>(backend_target);
    Target target = get<1>(backend_target);

    std::vector<int> inShape{2, 3, 4, 5};
    Mat input(inShape, matType);
    fillRandom(input, matType, backend);
    std::vector<int> paddings{0, 0, 0, 0, 1, 0, 0, 1};
    int64_t padValue = matType == CV_Bool ? 1 : 25;

    Net net;
    LayerParams lp;
    lp.type = "Padding";
    lp.name = "testLayer";
    lp.set("paddings", DictValue::arrayInt<int*>(&paddings[0], paddings.size()));
    lp.set<double>("value", padValue);

    net.addLayerToPrev(lp.name, lp.type, lp);

    net.setInput(input);
    net.setPreferableBackend(backend);
    net.setPreferableTarget(target);

    Mat re;
    re = net.forward();
    EXPECT_EQ(re.depth(), matType);
    EXPECT_EQ(re.size.dims, 4);
    EXPECT_EQ(re.size[0], 2);
    EXPECT_EQ(re.size[1], 3);
    EXPECT_EQ(re.size[2], 5);
    EXPECT_EQ(re.size[3], 6);

    std::vector<int> reIndices(4);
    std::vector<int> inIndices(4);
    for (int i0 = 0; i0 < re.size[0]; ++i0)
    {
        reIndices[0] = i0;
        inIndices[0] = i0;
        for (int i1 = 0; i1 < re.size[1]; ++i1)
        {
            reIndices[1] = i1;
            inIndices[1] = i1;
            for (int i2 = 0; i2 < re.size[2]; ++i2)
            {
                reIndices[2] = i2;
                inIndices[2] = i2 - 1;
                for (int i3 = 0; i3 < re.size[3]; ++i3)
                {
                    reIndices[3] = i3;
                    inIndices[3] = i3;
                    if (i2 < 1 || i3 >= input.size[3])
                    {
                        EXPECT_EQ(getValueAt(re, reIndices.data()), padValue);
                    }
                    else
                    {
                        EXPECT_EQ(getValueAt(re, reIndices.data()), getValueAt(input, inIndices.data()));
                    }
                }
            }
        }
    }
}

INSTANTIATE_TEST_CASE_P(/**/, Test_Pad_Int, Combine(
    testing::Values(CV_Bool, CV_8U, CV_8S, CV_32S, CV_64S),
    dnnBackendsAndTargets()
));

typedef testing::TestWithParam<tuple<int, tuple<Backend, Target> > > Test_Slice_Int;
TEST_P(Test_Slice_Int, random)
{
    int matType = get<0>(GetParam());
    tuple<Backend, Target> backend_target= get<1>(GetParam());
    Backend backend = get<0>(backend_target);
    Target target = get<1>(backend_target);

    std::vector<int> inputShape{1, 16, 6, 8};
    std::vector<int> begin{0, 4, 0, 0};
    std::vector<int> end{1, 8, 6, 8};
    Mat input(inputShape, matType);
    fillRandom(input, matType, backend);

    std::vector<Range> range(4);
    for (int i = 0; i < 4; ++i)
        range[i] = Range(begin[i], end[i]);

    Net net;
    LayerParams lp;
    lp.type = "Slice";
    lp.name = "testLayer";
    lp.set("begin", DictValue::arrayInt<int*>(&(begin[0]), 4));
    lp.set("end", DictValue::arrayInt<int*>(&(end[0]), 4));
    net.addLayerToPrev(lp.name, lp.type, lp);

    net.setInput(input);
    net.setPreferableBackend(backend);
    net.setPreferableTarget(target);
    Mat out = net.forward();

    Mat gt = input(range);
    EXPECT_EQ(out.size.dims, 4);
    EXPECT_EQ(out.size[0], gt.size[0]);
    EXPECT_EQ(out.size[1], gt.size[1]);
    EXPECT_EQ(out.size[2], gt.size[2]);
    EXPECT_EQ(out.size[3], gt.size[3]);
    for (int i = 0; i < out.total(); ++i)
        EXPECT_EQ(getValueAt(out, i), getValueAt(gt, i));
}

INSTANTIATE_TEST_CASE_P(/**/, Test_Slice_Int, Combine(
    testing::Values(CV_Bool, CV_8U, CV_8S, CV_32S, CV_64S),
    dnnBackendsAndTargets()
));

typedef testing::TestWithParam<tuple<int, tuple<Backend, Target> > > Test_Reshape_Int;
TEST_P(Test_Reshape_Int, random)
{
    int matType = get<0>(GetParam());
    tuple<Backend, Target> backend_target= get<1>(GetParam());
    Backend backend = get<0>(backend_target);
    Target target = get<1>(backend_target);

    std::vector<int> inShape{2, 3, 4, 5};
    std::vector<int> outShape{2, 3, 2, 10};
    Mat input(inShape, matType);
    fillRandom(input, matType, backend);

    Net net;
    LayerParams lp;
    lp.type = "Reshape";
    lp.name = "testLayer";
    lp.set("dim", DictValue::arrayInt<int*>(&outShape[0], outShape.size()));
    net.addLayerToPrev(lp.name, lp.type, lp);

    net.setInput(input);
    net.setPreferableBackend(backend);
    net.setPreferableTarget(target);

    Mat re;
    re = net.forward();
    EXPECT_EQ(re.depth(), matType);
    EXPECT_EQ(re.size.dims, 4);
    EXPECT_EQ(re.size[0], outShape[0]);
    EXPECT_EQ(re.size[1], outShape[1]);
    EXPECT_EQ(re.size[2], outShape[2]);
    EXPECT_EQ(re.size[3], outShape[3]);

    for (int i = 0; i < input.total(); ++i)
        EXPECT_EQ(getValueAt(re, i), getValueAt(input, i));
}

INSTANTIATE_TEST_CASE_P(/**/, Test_Reshape_Int, Combine(
    testing::Values(CV_Bool, CV_8U, CV_8S, CV_32S, CV_64S),
    dnnBackendsAndTargets()
));

typedef testing::TestWithParam<tuple<int, tuple<Backend, Target> > > Test_Flatten_Int;
TEST_P(Test_Flatten_Int, random)
{
    int matType = get<0>(GetParam());
    tuple<Backend, Target> backend_target= get<1>(GetParam());
    Backend backend = get<0>(backend_target);
    Target target = get<1>(backend_target);

    std::vector<int> inShape{2, 3, 4, 5};
    Mat input(inShape, matType);
    fillRandom(input, matType, backend);

    Net net;
    LayerParams lp;
    lp.type = "Flatten";
    lp.name = "testLayer";
    lp.set("axis", 1);
    net.addLayerToPrev(lp.name, lp.type, lp);

    net.setInput(input);
    net.setPreferableBackend(backend);
    net.setPreferableTarget(target);

    Mat re;
    re = net.forward();
    EXPECT_EQ(re.depth(), matType);
    EXPECT_EQ(re.size.dims, 2);
    EXPECT_EQ(re.size[0], inShape[0]);
    EXPECT_EQ(re.size[1], inShape[1] * inShape[2] * inShape[3]);

    for (int i = 0; i < input.total(); ++i)
        EXPECT_EQ(getValueAt(re, i), getValueAt(input, i));
}

INSTANTIATE_TEST_CASE_P(/**/, Test_Flatten_Int, Combine(
    testing::Values(CV_Bool, CV_8U, CV_8S, CV_32S, CV_64S),
    dnnBackendsAndTargets()
));

typedef testing::TestWithParam<tuple<int, tuple<Backend, Target> > > Test_Tile_Int;
TEST_P(Test_Tile_Int, random)
{
    int matType = get<0>(GetParam());
    tuple<Backend, Target> backend_target= get<1>(GetParam());
    Backend backend = get<0>(backend_target);
    Target target = get<1>(backend_target);

    std::vector<int> inShape{2, 3, 4, 5};
    Mat input(inShape, matType);
    fillRandom(input, matType, backend);
    std::vector<int> repeats{1, 1, 2, 3};

    Net net;
    LayerParams lp;
    lp.type = "Tile";
    lp.name = "testLayer";
    lp.set("repeats", DictValue::arrayInt<int*>(repeats.data(), repeats.size()));
    net.addLayerToPrev(lp.name, lp.type, lp);

    net.setInput(input);
    net.setPreferableBackend(backend);
    net.setPreferableTarget(target);

    Mat re;
    re = net.forward();
    EXPECT_EQ(re.depth(), matType);
    EXPECT_EQ(re.size.dims, 4);
    EXPECT_EQ(re.size[0], inShape[0] * repeats[0]);
    EXPECT_EQ(re.size[1], inShape[1] * repeats[1]);
    EXPECT_EQ(re.size[2], inShape[2] * repeats[2]);
    EXPECT_EQ(re.size[3], inShape[3] * repeats[3]);

    std::vector<int> inIndices(4);
    std::vector<int> reIndices(4);
    for (int i0 = 0; i0 < re.size[0]; ++i0)
    {
        inIndices[0] = i0 % inShape[0];
        reIndices[0] = i0;
        for (int i1 = 0; i1 < re.size[1]; ++i1)
        {
            inIndices[1] = i1 % inShape[1];
            reIndices[1] = i1;
            for (int i2 = 0; i2 < re.size[2]; ++i2)
            {
                inIndices[2] = i2 % inShape[2];
                reIndices[2] = i2;
                for (int i3 = 0; i3 < re.size[3]; ++i3)
                {
                    inIndices[3] = i3 % inShape[3];
                    reIndices[3] = i3;
                    EXPECT_EQ(getValueAt(re, reIndices.data()), getValueAt(input, inIndices.data()));
                }
            }
        }
    }
}

INSTANTIATE_TEST_CASE_P(/**/, Test_Tile_Int, Combine(
    testing::Values(CV_Bool, CV_8U, CV_8S, CV_32S, CV_64S),
    dnnBackendsAndTargets()
));

typedef testing::TestWithParam<tuple<int, tuple<Backend, Target> > > Test_Reduce_Int;
TEST_P(Test_Reduce_Int, random)
{
    int matType = get<0>(GetParam());
    tuple<Backend, Target> backend_target= get<1>(GetParam());
    Backend backend = get<0>(backend_target);
    Target target = get<1>(backend_target);

    const bool wideIntType = matType == CV_32U || matType == CV_64U;
    if (backend == DNN_BACKEND_INFERENCE_ENGINE_NGRAPH && wideIntType)
        applyTestTag(CV_TEST_TAG_DNN_SKIP_IE_NGRAPH); // OpenVINO carries a tensor type for 8-bit, signed 32/64-bit and float depths only
    if (backend == DNN_BACKEND_CUDA && wideIntType)
        applyTestTag(CV_TEST_TAG_DNN_SKIP_CUDA); // The CUDA wrapper carries a tensor type for 8-bit, signed 32/64-bit and float depths only
    if (backend == DNN_BACKEND_INFERENCE_ENGINE_NGRAPH && matType == CV_64S)
        applyTestTag(CV_TEST_TAG_DNN_SKIP_IE_NGRAPH); // There is a problem with OpenVINO and custom int64 layers. After model compilation the output tensor type changes from int64 to int32

    std::vector<int> inShape{5, 4, 3, 2};
    Mat input(inShape, matType);
    if (matType == CV_64S && backend == DNN_BACKEND_INFERENCE_ENGINE_NGRAPH)
        cv::randu(input, 100000000, 100000100); // Looks like OpenVINO uses int32 internal values for int64 operations
    else if (matType == CV_64S || matType == CV_64U)
        cv::randu(input, 1000000000000000ll, 1000000000000100ll);
    else if (matType == CV_32S || matType == CV_32U)
        cv::randu(input, 100000000, 100000100);
    else if (matType == CV_8S)
        cv::randu(input, -25, 25);
    else if (matType == CV_8U)
        cv::randu(input, 0, 50);
    else
        CV_Error(Error::BadDepth, "Unsupported type");

    std::vector<int> axes{1};
    Net net;

    LayerParams lp;
    lp.type = "Reduce";
    lp.name = "testLayer";
    lp.set("reduce", "SUM");
    lp.set("keepdims", false);
    lp.set("axes", DictValue::arrayInt<int*>(axes.data(), axes.size()));
    net.addLayerToPrev(lp.name, lp.type, lp);

    net.setInput(input);
    net.setPreferableBackend(backend);
    net.setPreferableTarget(target);

    Mat re;
    re = net.forward();
    EXPECT_EQ(re.depth(), matType);
    EXPECT_EQ(re.size.dims, 3);
    EXPECT_EQ(re.size[0], inShape[0]);
    EXPECT_EQ(re.size[1], inShape[2]);
    EXPECT_EQ(re.size[2], inShape[3]);

    std::vector<int> inIndices(4);
    std::vector<int> reIndices(3);

    for (int i0 = 0; i0 < re.size[0]; ++i0)
    {
        inIndices[0] = i0;
        reIndices[0] = i0;
        for (int i1 = 0; i1 < re.size[1]; ++i1)
        {
            inIndices[2] = i1;
            reIndices[1] = i1;
            for (int i2 = 0; i2 < re.size[2]; ++i2)
            {
                inIndices[3] = i2;
                reIndices[2] = i2;

                int64_t value = 0;
                for (int j = 0; j < input.size[1]; ++j)
                {
                    inIndices[1] = j;
                    value += getValueAt(input, inIndices.data());
                }
                EXPECT_EQ(getValueAt(re, reIndices.data()), value);
            }
        }
    }
}

typedef testing::TestWithParam<tuple<int, tuple<Backend, Target> > > Test_Reduce_Int;
TEST_P(Test_Reduce_Int, two_axes)
{
    int matType = get<0>(GetParam());
    tuple<Backend, Target> backend_target= get<1>(GetParam());
    Backend backend = get<0>(backend_target);
    Target target = get<1>(backend_target);

    const bool wideIntType = matType == CV_32U || matType == CV_64U;
    if (backend == DNN_BACKEND_INFERENCE_ENGINE_NGRAPH && wideIntType)
        applyTestTag(CV_TEST_TAG_DNN_SKIP_IE_NGRAPH); // OpenVINO carries a tensor type for 8-bit, signed 32/64-bit and float depths only
    if (backend == DNN_BACKEND_CUDA && wideIntType)
        applyTestTag(CV_TEST_TAG_DNN_SKIP_CUDA); // The CUDA wrapper carries a tensor type for 8-bit, signed 32/64-bit and float depths only
    if (backend == DNN_BACKEND_INFERENCE_ENGINE_NGRAPH && matType == CV_64S)
        applyTestTag(CV_TEST_TAG_DNN_SKIP_IE_NGRAPH); // There is a problem with OpenVINO and custom int64 layers. After model compilation the output tensor type changes from int64 to int32

    std::vector<int> inShape{5, 4, 3, 2};
    Mat input(inShape, matType);
    if (matType == CV_64S && backend == DNN_BACKEND_INFERENCE_ENGINE_NGRAPH)
        cv::randu(input, 100000000, 100000100); // Looks like OpenVINO uses int32 internal values for int64 operations
    else if (matType == CV_64S || matType == CV_64U)
        cv::randu(input, 1000000000000000ll, 1000000000000100ll);
    else if (matType == CV_32S || matType == CV_32U)
        cv::randu(input, 100000000, 100000100);
    else if (matType == CV_8S)
        cv::randu(input, -15, 15);
    else if (matType == CV_8U)
        cv::randu(input, 0, 30);
    else
        CV_Error(Error::BadDepth, "Unsupported type");

    std::vector<int> axes{1, 3};

    Net net;
    LayerParams lp;
    lp.type = "Reduce";
    lp.name = "testLayer";
    lp.set("reduce", "SUM");
    lp.set("keepdims", false);
    lp.set("axes", DictValue::arrayInt<int*>(axes.data(), axes.size()));
    net.addLayerToPrev(lp.name, lp.type, lp);

    net.setInput(input);
    net.setPreferableBackend(backend);
    net.setPreferableTarget(target);

    Mat re;
    re = net.forward();
    EXPECT_EQ(re.depth(), matType);
    EXPECT_EQ(re.size.dims, 2);
    EXPECT_EQ(re.size[0], inShape[0]);
    EXPECT_EQ(re.size[1], inShape[2]);

    std::vector<int> inIndices(4);
    std::vector<int> reIndices(2);

    for (int i0 = 0; i0 < re.size[0]; ++i0)
    {
        inIndices[0] = i0;
        reIndices[0] = i0;
        for (int i1 = 0; i1 < re.size[1]; ++i1)
        {
            inIndices[2] = i1;
            reIndices[1] = i1;
            int64_t value = 0;
            for (int i2 = 0; i2 < input.size[3]; ++i2)
            {
                inIndices[3] = i2;

                for (int j = 0; j < input.size[1]; ++j)
                {
                    inIndices[1] = j;
                    value += getValueAt(input, inIndices.data());
                }
            }
            EXPECT_EQ(getValueAt(re, reIndices.data()), value);
        }
    }
}

INSTANTIATE_TEST_CASE_P(/**/, Test_Reduce_Int, Combine(
    testing::Values(CV_8U, CV_8S, CV_32S, CV_64S, CV_32U, CV_64U),
    dnnBackendsAndTargets()
));

typedef testing::TestWithParam<tuple<int, tuple<Backend, Target> > > Test_Abs_Int;
TEST_P(Test_Abs_Int, random)
{
    int matType = get<0>(GetParam());
    tuple<Backend, Target> backend_target= get<1>(GetParam());
    Backend backend = get<0>(backend_target);
    Target target = get<1>(backend_target);

    std::vector<int> inShape{2, 3, 4, 5};
    Mat input(inShape, matType);
    fillRandomSigned(input, matType, backend);
    setValueAt(input, 0, minValueAt(matType));
    setValueAt(input, 1, 0);

    Net net;
    LayerParams lp;
    lp.type = "AbsVal";
    lp.name = "testLayer";
    net.addLayerToPrev(lp.name, lp.type, lp);

    net.setInput(input);
    net.setPreferableBackend(backend);
    net.setPreferableTarget(target);

    Mat re;
    re = net.forward();
    EXPECT_EQ(re.depth(), matType);
    ASSERT_EQ(re.total(), input.total());

    for (int i = 0; i < (int)input.total(); ++i)
    {
        int64_t value = getValueAt(input, i);
        // the minimum has no positive counterpart, so it maps to itself
        int64_t expected = value == minValueAt(matType) ? value : (value < 0 ? -value : value);
        EXPECT_EQ(getValueAt(re, i), expected) << "index " << i;
    }
}

// Only the OpenCV backend implements the integer kernels.
INSTANTIATE_TEST_CASE_P(/**/, Test_Abs_Int, Combine(
    testing::Values(CV_8U, CV_8S, CV_16U, CV_16S, CV_32U, CV_32S, CV_64U, CV_64S),
    dnnBackendsAndTargets(false, false, true, false, false, false, false, false)
));

static Ptr<Layer> makeQuantDequantLayer(const char* type, bool is1D, int axis, int blockSize,
                                        const std::vector<float>& scales, const std::vector<int>& zeropoints)
{
    LayerParams lp;
    lp.name = "quant_dequant_test";
    lp.type = type;
    lp.set("is1D", is1D);
    lp.set("axis", axis);
    lp.set("block_size", blockSize);
    if (!scales.empty())
        lp.set("scales", DictValue::arrayReal(scales.data(), (int)scales.size()));
    if (!zeropoints.empty())
        lp.set("zeropoints", DictValue::arrayInt(zeropoints.data(), (int)zeropoints.size()));
    return LayerFactory::createLayerInstance(type, lp);
}

static Mat runExternalQuantDequantNet(const char* type, int axis, int blockSize,
                                      const std::vector<Mat>& inputs)
{
    Net net;
    LayerParams lp;
    lp.name = "quant_dequant_ext";
    lp.type = type;
    lp.set("axis", axis);
    lp.set("block_size", blockSize);
    int id = net.addLayerToPrev(lp.name, lp.type, lp);
    std::vector<String> names = {"x"};
    for (size_t i = 1; i < inputs.size(); ++i)
    {
        net.connect(0, (int)i, id, (int)i);
        names.push_back(cv::format("p%d", (int)i));
    }
    net.setInputsNames(names);
    for (size_t i = 0; i < inputs.size(); ++i)
        net.setInput(inputs[i], names[i]);
    net.setPreferableBackend(DNN_BACKEND_OPENCV);
    net.setPreferableTarget(DNN_TARGET_CPU);
    return net.forward();
}

TEST(Layer_QuantizeDequantize, BlockedBroadcastBounds)
{
    const char* const kCountErr = "Quantize/Dequantize: scale/zeropoint count does not match the blocked broadcast shape";

    // Runtime external operands via Net: blocked Dequantize/Quantize with fewer
    // scale/zero-point elements than prod(subTargetShape) (and 2-input omitted zp).
    {
        const int szX[] = {1, 8, 32};
        const int szP[] = {1, 2, 3, 2};  // 12 elements; subTargetShape [1,4,32] expects 128
        const Mat x8s(3, szX, CV_8S, Scalar(10));
        const Mat x32f(3, szX, CV_32F, Scalar(10.0f));
        const Mat sc12(4, szP, CV_32F, Scalar(0.5f));
        const Mat zp12(4, szP, CV_8U, Scalar(1));
        CV_TEST_EXPECT_EXCEPTION_MESSAGE(runExternalQuantDequantNet("Dequantize", 1, 2, {x8s, sc12, zp12}), kCountErr);
        CV_TEST_EXPECT_EXCEPTION_MESSAGE(runExternalQuantDequantNet("Quantize", 1, 2, {x32f, sc12, zp12}), kCountErr);

        const int sz4[] = {1, 4, 3, 2};
        const Mat scExact(4, szP, CV_32F, Scalar(0.5f));  // 12 elements matching [1,2,3,2], but zp omitted (len 1)
        CV_TEST_EXPECT_EXCEPTION_MESSAGE(runExternalQuantDequantNet("Dequantize", 1, 2, {Mat(4, sz4, CV_8S, Scalar(1)), scExact}), kCountErr);
        CV_TEST_EXPECT_EXCEPTION_MESSAGE(runExternalQuantDequantNet("Quantize", 1, 2, {Mat(4, sz4, CV_32F, Scalar(1.0f)), scExact}), kCountErr);
    }

    // Constant attribute operands (finalize path): undersized and oversized counts.
    for (const char* type : {"Dequantize", "Quantize"})
    for (int count : {2, 11, 13})
    {
        SCOPED_TRACE(cv::format("%s count=%d", type, count));
        const int sz[] = {1, 4, 3, 2};
        const bool isQ = std::string(type) == "Quantize";
        const std::vector<Mat> in = {Mat(4, sz, isQ ? CV_32F : CV_8S, Scalar(1))};
        std::vector<Mat> out = {Mat(4, sz, isQ ? CV_8S : CV_32F, Scalar(0))};
        Ptr<Layer> layer = makeQuantDequantLayer(type, true, 1, 2, std::vector<float>(count, 1.0f), std::vector<int>(count, 0));
        CV_TEST_EXPECT_EXCEPTION_MESSAGE(layer->finalize(in, out), kCountErr);
    }

    // Axis bounds (negative, out-of-range, and 0-D scalar) evaluated before targetShape[axis].
    {
        const int sz[] = {1, 4};
        const std::vector<Mat> in = {Mat(2, sz, CV_32F, Scalar(1.0f)), Mat(1, 2, CV_32F, Scalar(1.0f))};
        std::vector<Mat> out = {Mat(2, sz, CV_8S, Scalar(0))}, internals;
        Ptr<Layer> negAxis = makeQuantDequantLayer("Quantize", true, -1, 2, {1.0f, 1.0f}, {0, 0});
        CV_TEST_EXPECT_EXCEPTION_MESSAGE(negAxis->forward(in, out, internals), "Quantization axis must be non-negative.");
        Ptr<Layer> highAxis = makeQuantDequantLayer("Quantize", true, 2, 2, {1.0f, 1.0f}, {0, 0});
        CV_TEST_EXPECT_EXCEPTION_MESSAGE(highAxis->forward(in, out, internals), "Quantization axis must be within the valid range of target shape dimensions.");

        const std::vector<Mat> scalarIn = {Mat(MatShape::scalar(), CV_8S, Scalar(1))};
        std::vector<Mat> scalarOut = {Mat(MatShape::scalar(), CV_32F, Scalar(0.0f))};
        Ptr<Layer> scalarLayer = makeQuantDequantLayer("Dequantize", true, 0, 2, {1.0f}, {0});
        CV_TEST_EXPECT_EXCEPTION_MESSAGE(scalarLayer->finalize(scalarIn, scalarOut), "Quantization axis must be within the valid range of target shape dimensions.");
    }

    // block_size positivity and existing divisor bounds.
    {
        const int sz[] = {1, 4};
        const std::vector<Mat> in = {Mat(2, sz, CV_8S, Scalar(1))};
        std::vector<Mat> out = {Mat(2, sz, CV_32F, Scalar(0.0f))};
        const struct { int blockSize; const char* err; } cases[] = {
            {-2, "Block size must be positive."},
            {std::numeric_limits<int>::min(), "Block size must be positive."},
            {3, "Block size must be a divisor of the target dimension size and not exceed it."},
            {8, "Block size must be a divisor of the target dimension size and not exceed it."},
        };
        for (const auto& c : cases)
        {
            Ptr<Layer> layer = makeQuantDequantLayer("Dequantize", true, 1, c.blockSize, {1.0f}, {0});
            CV_TEST_EXPECT_EXCEPTION_MESSAGE(layer->finalize(in, out), c.err);
        }
    }

    // Positive blocked dimensions and overflow-checked product.
    {
        const int szZero[] = {1, 4, 0, 2};
        const std::vector<Mat> inZero = {Mat(4, szZero, CV_8S, nullptr)};
        std::vector<Mat> outZero = {Mat(4, szZero, CV_32F, nullptr)};
        Ptr<Layer> zeroLayer = makeQuantDequantLayer("Dequantize", true, 1, 2, {1.0f}, {0});
        CV_TEST_EXPECT_EXCEPTION_MESSAGE(zeroLayer->finalize(inZero, outZero), "Blocked quantization dimensions must be positive.");

        const int big = 1 << 30;
        const int szHuge[] = {1, 4, big, big, big};
        const std::vector<Mat> inHuge = {Mat(5, szHuge, CV_8S, nullptr)};
        std::vector<Mat> outHuge;
        Ptr<Layer> hugeLayer = makeQuantDequantLayer("Dequantize", true, 1, 2, {1.0f}, {0});
        CV_TEST_EXPECT_EXCEPTION_MESSAGE(hugeLayer->finalize(inHuge, outHuge), "Blocked quantization shape is too large.");
    }

    // Benign controls: blocked Dequantize and Quantize (constant and external Net paths).
    {
        const int sz18[] = {1, 8};
        const std::vector<float> scales = {1.0f, 2.0f, 4.0f, 8.0f};
        const std::vector<int> zps = {0, 1, 2, 3};
        const float expectedDeq[] = {8.f, 8.f, 14.f, 14.f, 24.f, 24.f, 40.f, 40.f};
        Mat refDeq(2, sz18, CV_32F, const_cast<float*>(expectedDeq));

        const std::vector<Mat> inD = {Mat(2, sz18, CV_8S, Scalar(8))};
        std::vector<Mat> outD = {Mat(2, sz18, CV_32F, Scalar(0.0f))}, internals;
        Ptr<Layer> dLayer = makeQuantDequantLayer("Dequantize", true, 1, 2, scales, zps);
        dLayer->finalize(inD, outD);
        dLayer->forward(inD, outD, internals);
        normAssert(refDeq, outD[0], "blocked dequantize constant control", 0.0, 0.0);

        const int sz14[] = {1, 4};
        Mat extDeq = runExternalQuantDequantNet("Dequantize", 1, 2, {
            Mat(2, sz18, CV_8S, Scalar(8)),
            Mat(2, sz14, CV_32F, const_cast<float*>(scales.data())).clone(),
            Mat(2, sz14, CV_32S, const_cast<int*>(zps.data())).clone()
        });
        normAssert(refDeq, extDeq, "blocked dequantize external control", 0.0, 0.0);

        const signed char expectedQ[] = {8, 8, 5, 5, 4, 4, 4, 4};
        Mat refQ(2, sz18, CV_8S, const_cast<signed char*>(expectedQ));
        const std::vector<Mat> inQ = {Mat(2, sz18, CV_32F, Scalar(8.0f))};
        std::vector<Mat> outQ = {Mat(2, sz18, CV_8S, Scalar(0))};
        Ptr<Layer> qLayer = makeQuantDequantLayer("Quantize", true, 1, 2, scales, zps);
        qLayer->finalize(inQ, outQ);
        qLayer->forward(inQ, outQ, internals);
        ASSERT_EQ(cvtest::norm(outQ[0], refQ, NORM_INF), 0.0);

        Mat extQ = runExternalQuantDequantNet("Quantize", 1, 2, {
            Mat(2, sz18, CV_32F, Scalar(8.0f)),
            Mat(2, sz14, CV_32F, const_cast<float*>(scales.data())).clone(),
            Mat(2, sz14, CV_32S, const_cast<int*>(zps.data())).clone()
        });
        ASSERT_EQ(cvtest::norm(extQ, refQ, NORM_INF), 0.0);
    }
}

TEST(Layer_QuantizeDequantize, StandardBroadcastAndParameterBounds)
{
    // Standard broadcast (block_size == 0): axis bounds and non-empty scale/zeropoint.
    {
        const int sz22[] = {2, 2};
        const std::vector<Mat> in = {Mat(2, sz22, CV_32F, Scalar(1.0f)), Mat(1, 2, CV_32F, Scalar(1.0f))};
        std::vector<Mat> out = {Mat(2, sz22, CV_8S, Scalar(0))}, internals;
        Ptr<Layer> negAxis = makeQuantDequantLayer("Quantize", true, -1, 0, {1.0f, 1.0f}, {0, 0});
        CV_TEST_EXPECT_EXCEPTION_MESSAGE(negAxis->forward(in, out, internals), "Quantization axis must be non-negative.");
        Ptr<Layer> highAxis = makeQuantDequantLayer("Quantize", true, 2, 0, {1.0f, 1.0f}, {0, 0});
        CV_TEST_EXPECT_EXCEPTION_MESSAGE(highAxis->forward(in, out, internals), "Quantization axis must be within the valid range of target shape dimensions.");

        const std::vector<Mat> scalarIn = {Mat(MatShape::scalar(), CV_8S, Scalar(1))};
        std::vector<Mat> scalarOut = {Mat(MatShape::scalar(), CV_32F, Scalar(0.0f))};
        Ptr<Layer> scalarLayer = makeQuantDequantLayer("Dequantize", true, 0, 0, {1.0f}, {0});
        CV_TEST_EXPECT_EXCEPTION_MESSAGE(scalarLayer->finalize(scalarIn, scalarOut), "Quantization axis must be within the valid range of target shape dimensions.");

        Ptr<Layer> emptyDataLayer = makeQuantDequantLayer("Quantize", true, 0, 0, {1.0f, 1.0f}, {0, 0});
        emptyDataLayer.dynamicCast<QuantizeLayer>()->scales.clear();
        const std::vector<Mat> in1 = {Mat(2, sz22, CV_32F, Scalar(1.0f))};
        CV_TEST_EXPECT_EXCEPTION_MESSAGE(emptyDataLayer->finalize(in1, out), "Quantize/Dequantize: scale/zeropoint must not be empty.");
    }

    // Constructor: zeropoints count must not exceed scales count; shorter zeropoints zero-fill.
    for (const char* type : {"Quantize", "Dequantize"})
    {
        SCOPED_TRACE(type);
        CV_TEST_EXPECT_EXCEPTION_MESSAGE(
            makeQuantDequantLayer(type, true, 1, 0, {1.0f, 2.0f}, {0, 1, 2, 3}),
            "Zero point count exceeds scale count.");
        Ptr<Layer> partialZp = makeQuantDequantLayer(type, true, 1, 0, {1.0f, 2.0f}, {3});
        ASSERT_TRUE(partialZp);
    }

    // External runtime scale tensor must not be empty (direct and 5.x graph paths).
    for (const char* type : {"Dequantize", "Quantize"})
    {
        SCOPED_TRACE(type);
        const bool isQ = std::string(type) == "Quantize";
        const int sz14[] = {1, 4};
        const int sz0[] = {0};
        const Mat x(2, sz14, isQ ? CV_32F : CV_8S, Scalar(1));
        const Mat emptyScale(1, sz0, CV_32F);
        const Mat emptyZp(1, sz0, CV_32S);
        std::vector<Mat> out = {Mat(2, sz14, isQ ? CV_8S : CV_32F, Scalar(0))}, internals;

        Ptr<Layer> l2 = makeQuantDequantLayer(type, false, 1, 0, {}, {});
        std::vector<Mat> in2 = {x, emptyScale};
        CV_TEST_EXPECT_EXCEPTION_MESSAGE(l2->forward(in2, out, internals), "Scale missing.");

        Ptr<Layer> l3 = makeQuantDequantLayer(type, false, 1, 0, {}, {});
        std::vector<Mat> in3 = {x, emptyScale, emptyZp};
        CV_TEST_EXPECT_EXCEPTION_MESSAGE(l3->forward(in3, out, internals), "Scale missing.");
    }

    // Benign standard per-channel controls (Dequantize and Quantize via Net).
    {
        const int sz[] = {1, 4, 2, 2};
        const int sz4[] = {4};
        const std::vector<float> scales = {0.5f, 1.0f, 1.5f, 2.0f};
        const std::vector<int> zps = {0, 1, 2, 3};
        Mat outD = runExternalQuantDequantNet("Dequantize", 1, 0, {
            Mat(4, sz, CV_8S, Scalar(6)),
            Mat(1, sz4, CV_32F, const_cast<float*>(scales.data())).clone(),
            Mat(1, sz4, CV_32S, const_cast<int*>(zps.data())).clone()
        });
        const float chDeq[] = {3.0f, 5.0f, 6.0f, 6.0f};
        Mat refD(4, sz, CV_32F);
        for (int c = 0; c < 4; ++c)
            refD.reshape(1, 4).row(c).setTo(Scalar(chDeq[c]));
        normAssert(refD, outD, "per-channel dequantize control", 1e-5, 1e-5);

        const std::vector<float> qScales = {1.0f, 2.0f, 4.0f, 8.0f};
        Mat outQ = runExternalQuantDequantNet("Quantize", 1, 0, {
            Mat(4, sz, CV_32F, Scalar(8.0f)),
            Mat(1, sz4, CV_32F, const_cast<float*>(qScales.data())).clone(),
            Mat(1, sz4, CV_32S, const_cast<int*>(zps.data())).clone()
        });
        const signed char chQ[] = {8, 5, 4, 4};
        Mat refQ(4, sz, CV_8S);
        for (int c = 0; c < 4; ++c)
            refQ.reshape(1, 4).row(c).setTo(Scalar(chQ[c]));
        ASSERT_EQ(cvtest::norm(outQ, refQ, NORM_INF), 0.0);
    }
}

typedef testing::TestWithParam<tuple<int, tuple<Backend, Target> > > Test_Sign_Int;
TEST_P(Test_Sign_Int, random)
{
    int matType = get<0>(GetParam());
    tuple<Backend, Target> backend_target= get<1>(GetParam());
    Backend backend = get<0>(backend_target);
    Target target = get<1>(backend_target);

    std::vector<int> inShape{2, 3, 4, 5};
    Mat input(inShape, matType);
    fillRandomSigned(input, matType, backend);
    setValueAt(input, 0, minValueAt(matType));
    setValueAt(input, 1, 0);

    Net net;
    LayerParams lp;
    lp.type = "Sign";
    lp.name = "testLayer";
    net.addLayerToPrev(lp.name, lp.type, lp);

    net.setInput(input);
    net.setPreferableBackend(backend);
    net.setPreferableTarget(target);

    Mat re;
    re = net.forward();
    EXPECT_EQ(re.depth(), matType);
    ASSERT_EQ(re.total(), input.total());

    for (int i = 0; i < (int)input.total(); ++i)
    {
        int64_t value = getValueAt(input, i);
        int64_t expected = (value > 0) - (value < 0);
        EXPECT_EQ(getValueAt(re, i), expected) << "index " << i;
    }
}

// Only the OpenCV backend implements the integer kernels.
INSTANTIATE_TEST_CASE_P(/**/, Test_Sign_Int, Combine(
    testing::Values(CV_8U, CV_8S, CV_16U, CV_16S, CV_32U, CV_32S, CV_64U, CV_64S),
    dnnBackendsAndTargets(false, false, true, false, false, false, false, false)
));

typedef testing::TestWithParam<tuple<int, tuple<Backend, Target> > > Test_ReLU_Int;
TEST_P(Test_ReLU_Int, random)
{
    int matType = get<0>(GetParam());
    tuple<Backend, Target> backend_target= get<1>(GetParam());
    Backend backend = get<0>(backend_target);
    Target target = get<1>(backend_target);

    std::vector<int> inShape{2, 3, 4, 5};
    Mat input(inShape, matType);
    fillRandomSigned(input, matType, backend);
    setValueAt(input, 0, minValueAt(matType));
    setValueAt(input, 1, 0);

    Net net;
    LayerParams lp;
    lp.type = "ReLU";
    lp.name = "testLayer";
    net.addLayerToPrev(lp.name, lp.type, lp);

    net.setInput(input);
    net.setPreferableBackend(backend);
    net.setPreferableTarget(target);

    Mat re;
    re = net.forward();
    EXPECT_EQ(re.depth(), matType);
    ASSERT_EQ(re.total(), input.total());

    for (int i = 0; i < (int)input.total(); ++i)
    {
        int64_t value = getValueAt(input, i);
        int64_t expected = value < 0 ? 0 : value;
        EXPECT_EQ(getValueAt(re, i), expected) << "index " << i;
    }
}

// Only the OpenCV backend implements the integer kernels.
INSTANTIATE_TEST_CASE_P(/**/, Test_ReLU_Int, Combine(
    testing::Values(CV_8U, CV_8S, CV_16U, CV_16S, CV_32U, CV_32S, CV_64U, CV_64S),
    dnnBackendsAndTargets(false, false, true, false, false, false, false, false)
));

// ONNX Neg imports as Power with scale=-1, which is the only form of Power that has an
// integer path.
typedef testing::TestWithParam<tuple<int, tuple<Backend, Target> > > Test_Neg_Int;
TEST_P(Test_Neg_Int, random)
{
    int matType = get<0>(GetParam());
    tuple<Backend, Target> backend_target= get<1>(GetParam());
    Backend backend = get<0>(backend_target);
    Target target = get<1>(backend_target);

    std::vector<int> inShape{2, 3, 4, 5};
    Mat input(inShape, matType);
    fillRandomSigned(input, matType, backend);
    setValueAt(input, 0, 0);
    setValueAt(input, 1, minValueAt(matType));

    Net net;
    LayerParams lp;
    lp.type = "Power";
    lp.name = "testLayer";
    lp.set("scale", -1);
    net.addLayerToPrev(lp.name, lp.type, lp);

    net.setInput(input);
    net.setPreferableBackend(backend);
    net.setPreferableTarget(target);

    Mat re;
    re = net.forward();
    EXPECT_EQ(re.depth(), matType);
    ASSERT_EQ(re.total(), input.total());

    for (int i = 0; i < (int)input.total(); ++i)
    {
        int64_t value = getValueAt(input, i);
        // the minimum has no positive counterpart, so it wraps to itself
        int64_t expected = value == minValueAt(matType) ? value : -value;
        EXPECT_EQ(getValueAt(re, i), expected) << "index " << i;
    }
}

// Only the OpenCV backend implements the integer kernels.
INSTANTIATE_TEST_CASE_P(/**/, Test_Neg_Int, Combine(
    testing::Values(CV_32S, CV_64S),
    dnnBackendsAndTargets(false, false, true, false, false, false, false, false)
));

typedef testing::TestWithParam<tuple<int, int, tuple<Backend, Target> > > Test_GatherND_Int;
TEST_P(Test_GatherND_Int, random)
{
    int matType = get<0>(GetParam());
    int indicesType = get<1>(GetParam());
    tuple<Backend, Target> backend_target= get<2>(GetParam());
    Backend backend = get<0>(backend_target);
    Target target = get<1>(backend_target);

    const bool wideIntType = matType == CV_16U || matType == CV_16S ||
                             matType == CV_32U || matType == CV_64U;
    if (backend == DNN_BACKEND_INFERENCE_ENGINE_NGRAPH && wideIntType)
        applyTestTag(CV_TEST_TAG_DNN_SKIP_IE_NGRAPH); // OpenVINO carries a tensor type for 8-bit, signed 32/64-bit and float depths only
    if (backend == DNN_BACKEND_CUDA && wideIntType)
        applyTestTag(CV_TEST_TAG_DNN_SKIP_CUDA); // The CUDA wrapper carries a tensor type for 8-bit, signed 32/64-bit and float depths only
    if (backend == DNN_BACKEND_INFERENCE_ENGINE_NGRAPH && matType == CV_64S)
        applyTestTag(CV_TEST_TAG_DNN_SKIP_IE_NGRAPH); // There is a problem with OpenVINO and custom int64 layers. After model compilation the output tensor type changes from int64 to int32

    std::vector<int> inShape{4, 5};
    Mat input(inShape, matType);
    fillRandom(input, matType, backend);

    // Each row of indices selects one full row of the input.
    std::vector<int64_t> rowPicks{2, 0, 3};
    std::vector<int> idxShape{(int)rowPicks.size(), 1};
    Mat indices(idxShape, indicesType);
    for (size_t i = 0; i < rowPicks.size(); ++i)
    {
        if (indicesType == CV_32S)
            indices.ptr<int32_t>()[i] = (int32_t)rowPicks[i];
        else
            indices.ptr<int64_t>()[i] = rowPicks[i];
    }

    Net net;
    LayerParams lp;
    lp.type = "GatherND";
    lp.name = "testLayer";
    int id = net.addLayerToPrev(lp.name, lp.type, lp);
    net.connect(0, 1, id, 1);

    std::vector<String> inpNames(2);
    inpNames[0] = "gathernd_input";
    inpNames[1] = "gathernd_indices";
    net.setInputsNames(inpNames);
    net.setInput(input, inpNames[0]);
    net.setInput(indices, inpNames[1]);

    net.setPreferableBackend(backend);
    net.setPreferableTarget(target);

    Mat re;
    re = net.forward();
    EXPECT_EQ(re.depth(), matType);
    ASSERT_EQ(re.size.dims, 2);
    ASSERT_EQ(re.size[0], (int)rowPicks.size());
    ASSERT_EQ(re.size[1], input.size[1]);

    std::vector<int> reIndices(2), inIndices(2);
    for (int i = 0; i < re.size[0]; ++i)
    {
        reIndices[0] = i;
        inIndices[0] = (int)rowPicks[i];
        for (int j = 0; j < re.size[1]; ++j)
        {
            reIndices[1] = j;
            inIndices[1] = j;
            EXPECT_EQ(getValueAt(re, reIndices.data()), getValueAt(input, inIndices.data()));
        }
    }
}

INSTANTIATE_TEST_CASE_P(/**/, Test_GatherND_Int, Combine(
    testing::Values(CV_Bool, CV_8U, CV_8S, CV_16U, CV_16S, CV_32U, CV_32S, CV_64U, CV_64S),
    testing::Values(CV_32S, CV_64S),
    dnnBackendsAndTargets()
));

}} // namespace
