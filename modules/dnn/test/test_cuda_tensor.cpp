// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "test_precomp.hpp"
#include <opencv2/core/cuda.hpp>

#ifdef CV_CUDA4DNN

#include "../src/cuda4dnn/csl/tensor.hpp"
#include "../src/cuda4dnn/csl/workspace.hpp"

namespace opencv_test { namespace {

using cv::dnn::cuda4dnn::csl::DevicePtr;
using cv::dnn::cuda4dnn::csl::Tensor;
using cv::dnn::cuda4dnn::csl::TensorSpan;
using cv::dnn::cuda4dnn::csl::TensorView;
using cv::dnn::cuda4dnn::csl::Workspace;
using cv::dnn::cuda4dnn::csl::WorkspaceAllocator;
using cv::dnn::cuda4dnn::csl::WorkspaceInstance;

typedef std::vector<int> Shape;

static TensorSpan<float> slice(const TensorSpan<float>& tensor, size_t offset, const Shape& shape)
{
    return tensor.subspan(offset, shape.begin(), shape.end());
}

static TensorView<float> slice(const TensorView<float>& tensor, size_t offset, const Shape& shape)
{
    return tensor.subview(offset, shape.begin(), shape.end());
}

// The elements are never read, so they need not be on the device
template <class TensorType>
static void testSlice()
{
    float data[24] = {};
    const Shape shape = {2, 3, 4};
    const TensorType tensor(DevicePtr<float>(data), shape.begin(), shape.end());

    const TensorType part = slice(tensor, 6, {2, 5});
    EXPECT_EQ(data + 6, part.get().get());
    EXPECT_EQ(std::vector<size_t>({2, 5}), part.shape_as_vector());
    EXPECT_EQ(1u, slice(tensor, 23, {}).size());  // an empty shape is one element

    EXPECT_THROW(slice(tensor, 15, {2, 5}), cv::Exception);
    EXPECT_THROW(slice(tensor, 0, {2, 0}), cv::Exception);
    EXPECT_THROW(slice(tensor, 0, {65536, 65536}), cv::Exception);  // 0 elements in 32 bits
    EXPECT_THROW(TensorType(tensor, 20, 2, 3), cv::Exception);
}

TEST(CUDA4DNN_Tensor, subspan) { testSlice<TensorSpan<float> >(); }
TEST(CUDA4DNN_Tensor, subview) { testSlice<TensorView<float> >(); }

template <class TensorType>
static void testLargeSize()
{
    if (sizeof(std::size_t) < 8)
        throw SkipTestException("Needs 64-bit size_t");
    const Shape shape = {65536, 65536};
    TensorType tensor(DevicePtr<float>(nullptr), shape.begin(), shape.end());
    EXPECT_EQ(size_t(1) << 32, tensor.size());
    EXPECT_EQ(size_t(1) << 32, tensor.size_range(0, 2));
    EXPECT_THROW(tensor.reshape(65536, 32768), cv::Exception);
    EXPECT_THROW(tensor.reshape(4294967297, 4294967296), cv::Exception);  // 2^64 + 2^32 elements
    const std::vector<std::size_t> badUnsigned = {std::numeric_limits<std::size_t>::max(), 1};
    EXPECT_THROW(tensor.reshape(badUnsigned.begin(), badUnsigned.end()), cv::Exception);
    tensor.reshape(32768, 131072);
    tensor.reshape(-1, 32768);
    EXPECT_EQ(size_t(131072), tensor.get_axis_size(0));
}

TEST(CUDA4DNN_Tensor, largeSpan) { testLargeSize<TensorSpan<float> >(); }
TEST(CUDA4DNN_Tensor, largeView) { testLargeSize<TensorView<float> >(); }

TEST(CUDA4DNN_Tensor, resizeOverflow)
{
    const Shape shape = {2147418113, 1718039348, 5};  // 2^64 + 4 elements
    Tensor<std::int8_t> tensor;
    EXPECT_THROW(tensor.resize(shape.begin(), shape.end()), cv::Exception);
}

TEST(CUDA4DNN_Tensor, workspace)
{
    if (cv::cuda::getCudaEnabledDeviceCount() <= 0)
        throw SkipTestException("CUDA device not available");

    Workspace workspace;
    workspace.require(1024);
    WorkspaceAllocator allocator(workspace);
    const Shape tooLarge = {65536, 65536}, oneElement;
    EXPECT_THROW(allocator.get_tensor_span<float>(tooLarge.begin(), tooLarge.end()), cv::Exception);

    const WorkspaceInstance instance = allocator.get_instance(256), oneByte = allocator.get_instance(1);
    EXPECT_THROW(instance.get_tensor_span<float>(tooLarge.begin(), tooLarge.end()), cv::Exception);
    EXPECT_THROW(oneByte.get_tensor_span<float>(oneElement.begin(), oneElement.end()), cv::Exception);
    const std::size_t tooManyFloats = std::numeric_limits<std::size_t>::max() / sizeof(float) + 2;
    EXPECT_THROW(allocator.get_span<float>(tooManyFloats), cv::Exception);
    EXPECT_THROW(instance.get_span<float>(tooManyFloats), cv::Exception);
}

}} // namespace opencv_test

#endif // CV_CUDA4DNN
