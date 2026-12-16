// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "test_precomp.hpp"

#ifdef CV_CUDA4DNN

#include "../src/cuda4dnn/csl/tensor.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace opencv_test { namespace {

using cv::dnn::cuda4dnn::csl::DevicePtr;
using cv::dnn::cuda4dnn::csl::TensorSpan;
using cv::dnn::cuda4dnn::csl::TensorView;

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

    // OOB slice, invalid axis sizes, and invalid subspan constructor throw StsBadArg
    const std::vector<std::int64_t> oobShape = { 2, 5 }; // 10 elements at offset 15 > 24
    expectErrorCode(cv::Error::StsBadArg, [&]() { (void)span.subspan(15, oobShape.begin(), oobShape.end()); });
    expectErrorCode(cv::Error::StsBadArg, [&]() { (void)span.subspan(20, 2, 3); });
    expectErrorCode(cv::Error::StsBadArg, [&]() { TensorSpan<float> bad(span, 20, 2, 3); (void)bad; });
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

    // OOB slice, invalid axis sizes, and invalid subview constructor throw StsBadArg (must not terminate)
    const std::vector<std::int64_t> oobShape = { 2, 5 }; // 10 elements at offset 15 > 24
    expectErrorCode(cv::Error::StsBadArg, [&]() { (void)view.subview(15, oobShape.begin(), oobShape.end()); });
    expectErrorCode(cv::Error::StsBadArg, [&]() { (void)view.subview(20, 2, 3); });
    expectErrorCode(cv::Error::StsBadArg, [&]() { TensorView<float> bad(view, 20, 2, 3); (void)bad; });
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

}} // namespace opencv_test

#endif // CV_CUDA4DNN
