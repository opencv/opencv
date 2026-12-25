// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "perf_precomp.hpp"
#include <opencv2/dnn/all_layers.hpp>
#include <opencv2/dnn/shape_utils.hpp>

namespace opencv_test {

struct FastGemm1t_int8_t{
    std::vector<int> vec_shape;
    std::vector<int> wt_shape;

    int zeropoint;
    FastGemm1t_int8_t(std::vector<int> vec_shape_, std::vector<int>wt_shape_, int zero_point_ = 0)
        : vec_shape(vec_shape_), wt_shape(wt_shape_), zeropoint(zero_point_){}

};

static inline void PrintTo(const FastGemm1t_int8_t & params, std::ostream* os){
    auto print_shape = [os] (const std::vector<int>& shape, const std::string tag){
        if(shape.empty()){
            return;
        }

        *os << tag << "=[";
        for (size_t i = 0; i < shape.size(); ++i){
            if(i == shape.size() - 1){
                *os << shape[i]<<"]";
                break;
            }
            *os << shape[i]<<",";
        }

    };
    print_shape(params.vec_shape, "vec");
    print_shape(params.wt_shape, ", wt");
}

static const FastGemm1t_int8_t test_fast_gemm1_configs[]={
    {{1, 192}, {1, 192}},
    {{1, 1024},{192, 1024}},
    {{1, 64}, {192, 64}},
    {{1, 192}, {512, 192}},
    {{64, 192}, {192, 192}},
    {{64, 1024}, {192, 1024}},

    { {  768,  768 }, {  768,  768 }},
    { { 1024, 1024 }, { 1024, 1024 }},
    { {   50,  768 }, {  2304, 768 }},
    { {  197,  768 }, {  2304, 768}},
    { {   50, 1024 }, { 3072, 1024 }},
    { {  197, 1024 }, { 3072, 1024 }},

};

class Layer_FastGemm1t : public  TestBaseWithParam<FastGemm1t_int8_t>{};

PERF_TEST_P_(Layer_FastGemm1t, fastgemm1t){

    const FastGemm1t_int8_t& p = GetParam();
    const int N = p.wt_shape[0], K = p.wt_shape[1];

    Mat wt(N, K, CV_8S);
    randu(wt,   -127,    127);

    Mat bias(1, N, CV_32S);
    randu(bias, -128,    128);

    Mat mult(1, N, CV_32F);
    randu(mult, 0.001f,  0.01f);

    // Built the same way as the QDQ fusion builds MatMulInt8 for int8 models.
    MatMulInt8Params mp;
    mp.name             = "TestMatMulInt8";
    mp.num_output       = N;
    mp.inp_dims         = (int)p.vec_shape.size();
    mp.input_sc         = 0.02f;
    mp.input_zp         = p.zeropoint;
    mp.output_sc        = 0.03f;
    mp.output_zp        = 0;
    mp.output_type      = CV_8S;
    mp.weights          = wt;
    mp.bias             = bias;
    mp.outputMultiplier = mult;
    Ptr<MatMulInt8Layer> layer = MatMulInt8Layer::create(mp);

    Mat vec(p.vec_shape, CV_8S);
    randu(vec, -127, 127);

    std::vector<MatShape> inputShapes(1, shape(vec)), outputShapes, internalShapes;
    layer->getMemoryShapes(inputShapes, 1, outputShapes, internalShapes);
    std::vector<Mat> inputs(1, vec), outputs(1, Mat(outputShapes[0], CV_8S)), internals;
    layer->finalize(inputs, outputs);
    layer->forward(inputs, outputs, internals); // warmup

    TEST_CYCLE() {
        layer->forward(inputs, outputs, internals);
    }

    SANITY_CHECK_NOTHING();

}

INSTANTIATE_TEST_CASE_P(/**/, Layer_FastGemm1t, testing::ValuesIn(test_fast_gemm1_configs));

}
