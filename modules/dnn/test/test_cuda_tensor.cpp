// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "test_precomp.hpp"
#include <opencv2/core/cuda.hpp>

#ifdef CV_CUDA4DNN

#include "../src/cuda4dnn/csl/tensor.hpp"
#include "../src/cuda4dnn/csl/workspace.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace opencv_test { namespace {

using cv::dnn::cuda4dnn::csl::DevicePtr;
using cv::dnn::cuda4dnn::csl::ManagedPtr;
using cv::dnn::cuda4dnn::csl::Tensor;
using cv::dnn::cuda4dnn::csl::TensorSpan;
using cv::dnn::cuda4dnn::csl::TensorView;
using cv::dnn::cuda4dnn::csl::Workspace;
using cv::dnn::cuda4dnn::csl::WorkspaceAllocator;
using cv::dnn::cuda4dnn::csl::WorkspaceBuilder;
using cv::dnn::cuda4dnn::csl::WorkspaceInstance;

template <class Fn>
void expectErrorCode(int expectedCode, Fn&& fn)
{
    try
    {
        fn();
        FAIL() << "Expected cv::Exception with code " << expectedCode;
    }
    catch (const cv::Exception& e)
    {
        EXPECT_EQ(expectedCode, e.code) << e.what();
    }
}

TEST(CUDA4DNN_Tensor, TensorSpanSubspan)
{
    std::array<float, 24> storage{};
    float* basePtr = storage.data();
    const std::vector<std::int64_t> shape = { 2, 3, 4 };
    TensorSpan<float> span(DevicePtr<float>(basePtr), shape.begin(), shape.end());
    ASSERT_EQ(static_cast<std::size_t>(24), span.size());
    ASSERT_EQ(basePtr, span.get().get());

    // Zero offset, non-zero offset, and exact-fit boundary on iterator-range overload
    const std::vector<std::int64_t> subShape = { 2, 5 };
    TensorSpan<float> atZero = span.subspan(0, subShape.begin(), subShape.end());
    EXPECT_EQ(static_cast<std::size_t>(2), atZero.rank());
    EXPECT_EQ(static_cast<std::size_t>(10), atZero.size());
    EXPECT_EQ(basePtr, atZero.get().get());

    TensorSpan<float> sub = span.subspan(6, subShape.begin(), subShape.end());
    EXPECT_EQ(static_cast<std::size_t>(2), sub.rank());
    EXPECT_EQ(static_cast<std::size_t>(10), sub.size());
    EXPECT_EQ(static_cast<std::size_t>(2), sub.get_axis_size(0));
    EXPECT_EQ(static_cast<std::size_t>(5), sub.get_axis_size(1));
    EXPECT_EQ(basePtr + 6, sub.get().get());

    TensorSpan<float> exactFit = span.subspan(14, subShape.begin(), subShape.end());
    EXPECT_EQ(static_cast<std::size_t>(10), exactFit.size());
    EXPECT_EQ(basePtr + 14, exactFit.get().get());

    // Variadic overload, subspan constructors (variadic and iterator-range), and chained subspan
    TensorSpan<float> variadic = span.subspan(4, 2, 3);
    EXPECT_EQ(static_cast<std::size_t>(2), variadic.rank());
    EXPECT_EQ(static_cast<std::size_t>(6), variadic.size());
    EXPECT_EQ(basePtr + 4, variadic.get().get());

    TensorSpan<float> fromCtor(span, 3, 2, 4);
    EXPECT_EQ(static_cast<std::size_t>(2), fromCtor.rank());
    EXPECT_EQ(static_cast<std::size_t>(8), fromCtor.size());
    EXPECT_EQ(basePtr + 3, fromCtor.get().get());

    TensorSpan<float> fromIterCtor(span, 5, subShape.begin(), subShape.end());
    EXPECT_EQ(static_cast<std::size_t>(2), fromIterCtor.rank());
    EXPECT_EQ(static_cast<std::size_t>(10), fromIterCtor.size());
    EXPECT_EQ(basePtr + 5, fromIterCtor.get().get());

    TensorSpan<float> chained = variadic.subspan(2, 4);
    EXPECT_EQ(static_cast<std::size_t>(1), chained.rank());
    EXPECT_EQ(static_cast<std::size_t>(4), chained.size());
    EXPECT_EQ(basePtr + 6, chained.get().get());

    // Empty iterator range -> 1-element slice at offset (including last valid element)
    const std::vector<std::int64_t> emptyShape;
    TensorSpan<float> scalar = span.subspan(11, emptyShape.begin(), emptyShape.end());
    EXPECT_EQ(static_cast<std::size_t>(1), scalar.rank());
    EXPECT_EQ(static_cast<std::size_t>(1), scalar.size());
    EXPECT_EQ(static_cast<std::size_t>(1), scalar.get_axis_size(0));
    EXPECT_EQ(basePtr + 11, scalar.get().get());

    TensorSpan<float> lastScalar = span.subspan(23, emptyShape.begin(), emptyShape.end());
    EXPECT_EQ(static_cast<std::size_t>(1), lastScalar.size());
    EXPECT_EQ(basePtr + 23, lastScalar.get().get());

    // OOB slice, invalid axis sizes, overflow-wrapping shapes, and invalid subspan constructor throw StsBadArg
    const std::vector<std::int64_t> oobShape = { 2, 5 }; // 10 elements at offset 15 > 24
    expectErrorCode(cv::Error::StsBadArg, [&]() { (void)span.subspan(15, oobShape.begin(), oobShape.end()); });
    expectErrorCode(cv::Error::StsBadArg, [&]() { (void)span.subspan(20, 2, 3); });
    expectErrorCode(cv::Error::StsBadArg, [&]() { TensorSpan<float> bad(span, 20, 2, 3); (void)bad; });
    const std::vector<int> intOverflowShape = { 65536, 65536 }; // 65536 * 65536 wraps 32-bit int to 0
    expectErrorCode(cv::Error::StsBadArg, [&]() { (void)span.subspan(0, intOverflowShape.begin(), intOverflowShape.end()); });
    const std::vector<std::int64_t> int64OverflowShape = { 65536, 65536 };
    expectErrorCode(cv::Error::StsBadArg, [&]() { (void)span.subspan(0, int64OverflowShape.begin(), int64OverflowShape.end()); });
    expectErrorCode(cv::Error::StsBadArg, [&]() { (void)span.subspan(0, 65536, 65536); });
    const std::vector<std::uint64_t> u64OverflowShape = { std::uint64_t(1) << 32, std::uint64_t(1) << 32 };
    expectErrorCode(cv::Error::StsBadArg, [&]() { (void)span.subspan(0, u64OverflowShape.begin(), u64OverflowShape.end()); });
    std::vector<float> largeStorage(70000);
    const std::vector<int> largeShape = { 1, 70000 }; // each axis in intOverflowShape <= 70000, product wraps int to 0
    TensorSpan<float> largeSpan(DevicePtr<float>(largeStorage.data()), largeShape.begin(), largeShape.end());
    expectErrorCode(cv::Error::StsBadArg, [&]() { (void)largeSpan.subspan(0, intOverflowShape.begin(), intOverflowShape.end()); });
    expectErrorCode(cv::Error::StsBadArg, [&]() { (void)largeSpan.subspan(0, 65536, 65536); });
    // Parent span with size > INT_MAX must not wrap int in size() and bypass subspan bound checks
    const std::vector<std::size_t> hugeShape = { 2, 1073741825 };
    const std::vector<std::size_t> hugeTooBig = { 2, 1073741826 };
    TensorSpan<float> hugeSpan(DevicePtr<float>(nullptr), hugeShape.begin(), hugeShape.end());
    EXPECT_EQ(static_cast<std::size_t>(2147483650UL), hugeSpan.size());
    EXPECT_EQ(static_cast<std::size_t>(2147483650UL), hugeSpan.subspan(0, hugeShape.begin(), hugeShape.end()).size());
    expectErrorCode(cv::Error::StsBadArg, [&]() { (void)hugeSpan.subspan(0, hugeTooBig.begin(), hugeTooBig.end()); });
    if (sizeof(std::size_t) >= 8)
    {
        const std::vector<std::size_t> wrap32Shape = { 65536, 65536 };
        const std::vector<std::size_t> wrap32TooBig = { 65536, 65537 };
        TensorSpan<float> wrap32Span(DevicePtr<float>(nullptr), wrap32Shape.begin(), wrap32Shape.end());
        EXPECT_EQ(static_cast<std::size_t>(4294967296ULL), wrap32Span.size());
        EXPECT_EQ(static_cast<std::size_t>(10), wrap32Span.subspan(0, subShape.begin(), subShape.end()).size());
        expectErrorCode(cv::Error::StsBadArg, [&]() { (void)wrap32Span.subspan(0, wrap32TooBig.begin(), wrap32TooBig.end()); });
    }
    const std::vector<std::int64_t> zeroShape = { 0, 2 };
    expectErrorCode(cv::Error::StsBadArg, [&]() { (void)span.subspan(0, zeroShape.begin(), zeroShape.end()); });
    const std::vector<std::int64_t> negShape = { -1, 2 };
    expectErrorCode(cv::Error::StsBadArg, [&]() { (void)span.subspan(0, negShape.begin(), negShape.end()); });
    // offset >= cur_size and rank overflow (> span.rank()) fail CV_Assert
    expectErrorCode(cv::Error::StsAssert, [&]() { (void)span.subspan(24, emptyShape.begin(), emptyShape.end()); });
    expectErrorCode(cv::Error::StsAssert, [&]() { (void)span.subspan(25, emptyShape.begin(), emptyShape.end()); });
    const std::vector<std::int64_t> tooManyAxes = { 2, 3, 2, 2 }; // rank 4 > span.rank() == 3
    expectErrorCode(cv::Error::StsAssert, [&]() { (void)span.subspan(0, tooManyAxes.begin(), tooManyAxes.end()); });
}

TEST(CUDA4DNN_Tensor, TensorViewSubview)
{
    std::array<float, 24> storage{};
    const float* basePtr = storage.data();
    const std::vector<std::int64_t> shape = { 2, 3, 4 };
    TensorView<float> view(DevicePtr<const float>(basePtr), shape.begin(), shape.end());
    ASSERT_EQ(static_cast<std::size_t>(24), view.size());
    ASSERT_EQ(basePtr, view.get().get());

    // Zero offset, non-zero offset, and exact-fit boundary on iterator-range overload
    const std::vector<std::int64_t> subShape = { 2, 5 };
    TensorView<float> atZero = view.subview(0, subShape.begin(), subShape.end());
    EXPECT_EQ(static_cast<std::size_t>(2), atZero.rank());
    EXPECT_EQ(static_cast<std::size_t>(10), atZero.size());
    EXPECT_EQ(basePtr, atZero.get().get());

    TensorView<float> sub = view.subview(7, subShape.begin(), subShape.end());
    EXPECT_EQ(static_cast<std::size_t>(2), sub.rank());
    EXPECT_EQ(static_cast<std::size_t>(10), sub.size());
    EXPECT_EQ(static_cast<std::size_t>(2), sub.get_axis_size(0));
    EXPECT_EQ(static_cast<std::size_t>(5), sub.get_axis_size(1));
    EXPECT_EQ(basePtr + 7, sub.get().get());

    TensorView<float> exactFit = view.subview(14, subShape.begin(), subShape.end());
    EXPECT_EQ(static_cast<std::size_t>(10), exactFit.size());
    EXPECT_EQ(basePtr + 14, exactFit.get().get());

    // Variadic overload, subview constructors (variadic and iterator-range), and chained subview
    TensorView<float> variadic = view.subview(5, 2, 3);
    EXPECT_EQ(static_cast<std::size_t>(2), variadic.rank());
    EXPECT_EQ(static_cast<std::size_t>(6), variadic.size());
    EXPECT_EQ(basePtr + 5, variadic.get().get());

    TensorView<float> fromCtor(view, 3, 2, 4);
    EXPECT_EQ(static_cast<std::size_t>(2), fromCtor.rank());
    EXPECT_EQ(static_cast<std::size_t>(8), fromCtor.size());
    EXPECT_EQ(basePtr + 3, fromCtor.get().get());

    TensorView<float> fromIterCtor(view, 5, subShape.begin(), subShape.end());
    EXPECT_EQ(static_cast<std::size_t>(2), fromIterCtor.rank());
    EXPECT_EQ(static_cast<std::size_t>(10), fromIterCtor.size());
    EXPECT_EQ(basePtr + 5, fromIterCtor.get().get());

    TensorView<float> chained = variadic.subview(3, 3);
    EXPECT_EQ(static_cast<std::size_t>(1), chained.rank());
    EXPECT_EQ(static_cast<std::size_t>(3), chained.size());
    EXPECT_EQ(basePtr + 8, chained.get().get());

    // Empty iterator range -> 1-element slice at offset (including last valid element)
    const std::vector<std::int64_t> emptyShape;
    TensorView<float> scalar = view.subview(13, emptyShape.begin(), emptyShape.end());
    EXPECT_EQ(static_cast<std::size_t>(1), scalar.rank());
    EXPECT_EQ(static_cast<std::size_t>(1), scalar.size());
    EXPECT_EQ(static_cast<std::size_t>(1), scalar.get_axis_size(0));
    EXPECT_EQ(basePtr + 13, scalar.get().get());

    TensorView<float> lastScalar = view.subview(23, emptyShape.begin(), emptyShape.end());
    EXPECT_EQ(static_cast<std::size_t>(1), lastScalar.size());
    EXPECT_EQ(basePtr + 23, lastScalar.get().get());

    // OOB slice, invalid axis sizes, overflow-wrapping shapes, and invalid subview constructor throw StsBadArg (must not terminate)
    const std::vector<std::int64_t> oobShape = { 2, 5 }; // 10 elements at offset 15 > 24
    expectErrorCode(cv::Error::StsBadArg, [&]() { (void)view.subview(15, oobShape.begin(), oobShape.end()); });
    expectErrorCode(cv::Error::StsBadArg, [&]() { (void)view.subview(20, 2, 3); });
    expectErrorCode(cv::Error::StsBadArg, [&]() { TensorView<float> bad(view, 20, 2, 3); (void)bad; });
    const std::vector<int> intOverflowShape = { 65536, 65536 }; // 65536 * 65536 wraps 32-bit int to 0
    expectErrorCode(cv::Error::StsBadArg, [&]() { (void)view.subview(0, intOverflowShape.begin(), intOverflowShape.end()); });
    const std::vector<std::int64_t> int64OverflowShape = { 65536, 65536 };
    expectErrorCode(cv::Error::StsBadArg, [&]() { (void)view.subview(0, int64OverflowShape.begin(), int64OverflowShape.end()); });
    expectErrorCode(cv::Error::StsBadArg, [&]() { (void)view.subview(0, 65536, 65536); });
    const std::vector<std::uint64_t> u64OverflowShape = { std::uint64_t(1) << 32, std::uint64_t(1) << 32 };
    expectErrorCode(cv::Error::StsBadArg, [&]() { (void)view.subview(0, u64OverflowShape.begin(), u64OverflowShape.end()); });
    std::vector<float> largeStorage(70000);
    const std::vector<int> largeShape = { 1, 70000 }; // each axis in intOverflowShape <= 70000, product wraps int to 0
    TensorView<float> largeView(DevicePtr<const float>(largeStorage.data()), largeShape.begin(), largeShape.end());
    expectErrorCode(cv::Error::StsBadArg, [&]() { (void)largeView.subview(0, intOverflowShape.begin(), intOverflowShape.end()); });
    expectErrorCode(cv::Error::StsBadArg, [&]() { (void)largeView.subview(0, 65536, 65536); });
    // Parent view with size > INT_MAX must not wrap int in size() and bypass subview bound checks
    const std::vector<std::size_t> hugeShape = { 2, 1073741825 };
    const std::vector<std::size_t> hugeTooBig = { 2, 1073741826 };
    TensorView<float> hugeView(DevicePtr<const float>(nullptr), hugeShape.begin(), hugeShape.end());
    EXPECT_EQ(static_cast<std::size_t>(2147483650UL), hugeView.size());
    EXPECT_EQ(static_cast<std::size_t>(2147483650UL), hugeView.subview(0, hugeShape.begin(), hugeShape.end()).size());
    expectErrorCode(cv::Error::StsBadArg, [&]() { (void)hugeView.subview(0, hugeTooBig.begin(), hugeTooBig.end()); });
    if (sizeof(std::size_t) >= 8)
    {
        const std::vector<std::size_t> wrap32Shape = { 65536, 65536 };
        const std::vector<std::size_t> wrap32TooBig = { 65536, 65537 };
        TensorView<float> wrap32View(DevicePtr<const float>(nullptr), wrap32Shape.begin(), wrap32Shape.end());
        EXPECT_EQ(static_cast<std::size_t>(4294967296ULL), wrap32View.size());
        EXPECT_EQ(static_cast<std::size_t>(10), wrap32View.subview(0, subShape.begin(), subShape.end()).size());
        expectErrorCode(cv::Error::StsBadArg, [&]() { (void)wrap32View.subview(0, wrap32TooBig.begin(), wrap32TooBig.end()); });
    }
    const std::vector<std::int64_t> zeroShape = { 0, 2 };
    expectErrorCode(cv::Error::StsBadArg, [&]() { (void)view.subview(0, zeroShape.begin(), zeroShape.end()); });
    const std::vector<std::int64_t> negShape = { -1, 2 };
    expectErrorCode(cv::Error::StsBadArg, [&]() { (void)view.subview(0, negShape.begin(), negShape.end()); });
    // offset >= cur_size and rank overflow (> view.rank()) fail CV_Assert
    expectErrorCode(cv::Error::StsAssert, [&]() { (void)view.subview(24, emptyShape.begin(), emptyShape.end()); });
    expectErrorCode(cv::Error::StsAssert, [&]() { (void)view.subview(25, emptyShape.begin(), emptyShape.end()); });
    const std::vector<std::int64_t> tooManyAxes = { 2, 3, 2, 2 }; // rank 4 > view.rank() == 3
    expectErrorCode(cv::Error::StsAssert, [&]() { (void)view.subview(0, tooManyAxes.begin(), tooManyAxes.end()); });
}

// size(), size_range() and reshape() of spans and views with 2^32 elements. The memory is never touched.
template <class TensorType, class Pointer>
void testMoreThanUint32Elements(Pointer ptr)
{
    if (sizeof(std::size_t) < 8)
        throw SkipTestException("Needs a 64-bit size_t");
    const std::vector<int> shape = { 65536, 65536 };
    const std::size_t total = std::size_t(1) << 32;
    const TensorType tensor(ptr, shape.begin(), shape.end());
    EXPECT_EQ(total, tensor.size());
    EXPECT_EQ(total, tensor.size_range(0, 2));
    EXPECT_EQ(std::size_t(65536), tensor.size_range(1, 2));

    TensorType same = tensor;
    same.reshape(32768, 131072);
    EXPECT_EQ(std::size_t(32768), same.get_axis_size(0));
    EXPECT_EQ(std::size_t(131072), same.get_axis_size(1));

    TensorType deduced = tensor;
    deduced.reshape(-1, 32768);
    EXPECT_EQ(std::size_t(131072), deduced.get_axis_size(0));
    EXPECT_EQ(std::size_t(32768), deduced.get_axis_size(1));

    TensorType wrong = tensor;
    expectErrorCode(cv::Error::StsBadArg, [&]() { wrong.reshape(65536, 65537); });
    const std::vector<int> wrongShape = { 65536, 65537 };
    expectErrorCode(cv::Error::StsBadArg, [&]() { wrong.reshape(wrongShape.begin(), wrongShape.end()); });

    // 2^64 + 4 elements, which wrap to 4 in 64 bits
    const std::vector<int> four = { 1, 2, 2 };
    TensorType small(ptr, four.begin(), four.end());
    expectErrorCode(cv::Error::StsBadArg, [&]() { small.reshape(2147418113, 1718039348, 5); });
    EXPECT_EQ(std::size_t(4), small.size());
}

TEST(CUDA4DNN_Tensor, TensorSpanMoreThanUint32Elements)
{
    testMoreThanUint32Elements<TensorSpan<float> >(DevicePtr<float>(nullptr));
}

TEST(CUDA4DNN_Tensor, TensorViewMoreThanUint32Elements)
{
    testMoreThanUint32Elements<TensorView<float> >(DevicePtr<const float>(nullptr));
}

TEST(CUDA4DNN_Tensor, TensorMoreThanUint32Elements)
{
    applyTestTag(CV_TEST_TAG_MEMORY_6GB);
    if (cv::cuda::getCudaEnabledDeviceCount() <= 0)
        throw SkipTestException("CUDA device not available");

    const std::vector<int> shape = { 65536, 65537 };
    const std::size_t total = std::size_t(65536) * 65537;
    Tensor<std::int8_t> tensor(shape.begin(), shape.end());
    EXPECT_EQ(total, tensor.size());
    EXPECT_EQ(total, tensor.size_range(0, 2));
    tensor.reshape(65537, 65536);
    EXPECT_EQ(std::size_t(65537), tensor.get_axis_size(0));
    EXPECT_EQ(std::size_t(65536), tensor.get_axis_size(1));
}

TEST(CUDA4DNN_Tensor, TensorResizeOverflow)
{
    // 2^64 + 4 elements, which wrap to 4 in int and in size_t
    const std::vector<int> shape = { 2147418113, 1718039348, 5 };
    Tensor<std::int8_t> tensor;
    expectErrorCode(cv::Error::StsBadArg, [&]() { tensor.resize(shape.begin(), shape.end()); });
    EXPECT_TRUE(tensor.empty());
}

// This many floats take 2^64 + 4 bytes, which wrap to 4 in size_t
static const std::size_t tooManyFloats = std::numeric_limits<std::size_t>::max() / sizeof(float) + 2;

TEST(CUDA4DNN_Tensor, ManagedPtrOverflow)
{
    expectErrorCode(cv::Error::StsNoMem, [&]() { ManagedPtr<float> ptr(tooManyFloats); });
}

TEST(CUDA4DNN_Tensor, WorkspaceBuilderOverflow)
{
    WorkspaceBuilder builder;
    expectErrorCode(cv::Error::StsNoMem, [&]() { builder.require<float>(tooManyFloats); });
    EXPECT_EQ(std::size_t(0), builder.required_workspace_size());

    // Each request fits, but not all of them together
    const std::size_t half = std::numeric_limits<std::size_t>::max() / 2 - 255;
    builder.require(half);
    builder.require(half);
    builder.require(256);
    expectErrorCode(cv::Error::StsNoMem, [&]() { builder.require(1); });
    EXPECT_EQ(2 * half + 256, builder.required_workspace_size());
}

TEST(CUDA4DNN_Tensor, WorkspaceTensorSpan)
{
    if (cv::cuda::getCudaEnabledDeviceCount() <= 0)
        throw SkipTestException("CUDA device not available");

    Workspace workspace;
    workspace.require(1 << 20);
    const std::vector<int> fits = { 16, 16 };
    // 2^32 and 2^32 + 32768 elements, which are 0 and 32768 in 32-bit int
    const std::vector<int> tooLarge[] = { { 65536, 65536 }, { 32768, 131073 } };

    WorkspaceAllocator allocator(workspace);
    EXPECT_EQ(std::size_t(256), allocator.get_tensor_span<float>(fits.begin(), fits.end()).size());
    for (const std::vector<int>& shape : tooLarge)
        expectErrorCode(cv::Error::StsNoMem, [&]() { allocator.get_tensor_span<float>(shape.begin(), shape.end()); });
    expectErrorCode(cv::Error::StsNoMem, [&]() { allocator.get_span<float>(tooManyFloats); });

    WorkspaceInstance instance = allocator.get_instance(1 << 19);
    EXPECT_EQ(std::size_t(256), instance.get_tensor_span<float>(fits.begin(), fits.end()).size());
    for (const std::vector<int>& shape : tooLarge)
        expectErrorCode(cv::Error::StsNoMem, [&]() { instance.get_tensor_span<float>(shape.begin(), shape.end()); });
    expectErrorCode(cv::Error::StsNoMem, [&]() { instance.get_span<float>(tooManyFloats); });

    // An empty shape is one element, and one byte is too small for a float
    const std::vector<int> scalar;
    WorkspaceInstance oneByte = allocator.get_instance(1);
    expectErrorCode(cv::Error::StsNoMem, [&]() { oneByte.get_tensor_span<float>(scalar.begin(), scalar.end()); });
}

}} // namespace opencv_test

#endif // CV_CUDA4DNN
