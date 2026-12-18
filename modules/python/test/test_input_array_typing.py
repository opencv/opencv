#!/usr/bin/env python

import cv2 as cv
import numpy as np

from tests_common import NewOpenCVTests


class input_array_typing_test(NewOpenCVTests):
    def test_scalar_operands(self):
        image = np.ones((3, 5, 3), dtype=np.float32)
        scalar = (1.0, 2.0, 3.0, 0.0)
        added = cv.add(image, scalar)
        multiplied = cv.multiply(image, scalar)
        np.testing.assert_array_equal(added, image + np.array([1.0, 2.0, 3.0], dtype=np.float32))
        np.testing.assert_array_equal(multiplied, image * np.array([1.0, 2.0, 3.0], dtype=np.float32))

    def test_empty_second_remap_map(self):
        image = np.arange(15, dtype=np.uint8).reshape(3, 5)
        x, y = np.meshgrid(np.arange(5, dtype=np.float32), np.arange(3, dtype=np.float32))
        map1, _ = cv.convertMaps(x, y, cv.CV_16SC2, nninterpolation=True)
        remapped = cv.remap(image, map1, None, cv.INTER_NEAREST)
        np.testing.assert_array_equal(remapped, image)

    def test_small_array_with_scalar_issue_31045(self):
        # Regression test for Issue #31045:
        # A 1x1 or 0D array combined with a scalar operand must return (1, 1), not (4, 1).
        for dtype in [np.float64, np.float32, np.int32, np.uint8]:
            with self.subTest(dtype=dtype):
                a = np.full((1, 1), 5, dtype=dtype)

                # cv.add
                res_add = cv.add(a, 1.0)
                self.assertEqual(res_add.shape, (1, 1))
                self.assertEqual(res_add[0, 0], 6)

                # cv.subtract
                res_sub = cv.subtract(a, 2.0)
                self.assertEqual(res_sub.shape, (1, 1))
                self.assertEqual(res_sub[0, 0], 3)

                # cv.multiply
                res_mul = cv.multiply(a, 2.0)
                self.assertEqual(res_mul.shape, (1, 1))
                self.assertEqual(res_mul[0, 0], 10)

                # cv.divide
                res_div = cv.divide(a, 2.0)
                self.assertEqual(res_div.shape, (1, 1))

                # cv.absdiff
                res_abs = cv.absdiff(a, 1.0)
                self.assertEqual(res_abs.shape, (1, 1))
                self.assertEqual(res_abs[0, 0], 4)

                # Python int operand
                res_int = cv.add(a, 1)
                self.assertEqual(res_int.shape, (1, 1))
                self.assertEqual(res_int[0, 0], 6)

                # Tuple and 1D scalar-like ndarray operands
                res_tuple = cv.add(a, (1.0,))
                self.assertEqual(res_tuple.shape, (1, 1))
                self.assertEqual(res_tuple[0, 0], 6)

                res_1d_scalar = cv.add(a, np.array([1.0]))
                self.assertEqual(res_1d_scalar.shape, (1, 1))
                self.assertEqual(res_1d_scalar[0, 0], 6)

                # Scalar on left (scalar op array)
                res_rev_add = cv.add(1.0, a)
                self.assertEqual(res_rev_add.shape, (1, 1))
                self.assertEqual(res_rev_add[0, 0], 6)

                res_rev_sub = cv.subtract(10.0, a)
                self.assertEqual(res_rev_sub.shape, (1, 1))
                self.assertEqual(res_rev_sub[0, 0], 5)

                res_rev_div = cv.divide(10.0, a)
                self.assertEqual(res_rev_div.shape, (1, 1))
                self.assertEqual(res_rev_div[0, 0], 2)

        # 0D array (degenerate scalar array)
        a_0d = np.array(5.0, dtype=np.float64)
        res_0d = cv.add(a_0d, 1.0)
        self.assertEqual(res_0d.shape, (1, 1))
        self.assertEqual(res_0d[0, 0], 6.0)

        # 1D array with > 4 elements (1D arrays with <= 4 elements are treated as cv::Scalar per #24057)
        a_1d = np.full((5,), 5.0, dtype=np.float64)
        res_1d = cv.add(a_1d, 1.0)
        self.assertEqual(res_1d.shape, (5, 1))
        np.testing.assert_array_equal(res_1d, np.full((5, 1), 6.0, dtype=np.float64))

        # Genuine 2D (4, 1) array with scalar operand must preserve (4, 1) shape
        a_4x1 = np.full((4, 1), 2.0, dtype=np.float64)
        res_4x1 = cv.add(a_4x1, 1.0)
        self.assertEqual(res_4x1.shape, (4, 1))
        np.testing.assert_array_equal(res_4x1, np.full((4, 1), 3.0, dtype=np.float64))

        # Genuine 2D (4, 1) float64 array with a distinct 4-tuple treats the tuple as cv::Scalar
        res_4x1_tuple = cv.add(a_4x1, (1.0, 2.0, 3.0, 4.0))
        self.assertEqual(res_4x1_tuple.shape, (4, 1))
        self.assertEqual(res_4x1_tuple.dtype, np.float64)
        np.testing.assert_array_equal(res_4x1_tuple, np.full((4, 1), 3.0, dtype=np.float64))

        res_4x1_tuple_rev = cv.add((1.0, 2.0, 3.0, 4.0), a_4x1)
        self.assertEqual(res_4x1_tuple_rev.shape, (4, 1))
        self.assertEqual(res_4x1_tuple_rev.dtype, np.float64)
        np.testing.assert_array_equal(res_4x1_tuple_rev, np.full((4, 1), 3.0, dtype=np.float64))

        # Genuine 2D (4, 1) uint8/int32/float32 arrays with scalar number preserve shape and dtype
        for dtype in [np.uint8, np.int32, np.float32]:
            with self.subTest(dtype=dtype):
                a_4x1_typed = np.full((4, 1), 2, dtype=dtype)
                res_4x1_typed = cv.add(a_4x1_typed, 1.0)
                self.assertEqual(res_4x1_typed.shape, (4, 1))
                self.assertEqual(res_4x1_typed.dtype, dtype)
                np.testing.assert_array_equal(res_4x1_typed, np.full((4, 1), 3, dtype=dtype))

        # Genuine 2D (4, 1) array combined with (1, 1) array must broadcast to (4, 1)
        b_1x1_2 = np.full((1, 1), 2.0, dtype=np.float64)
        a_4x1_vals = np.array([[1.0], [3.0], [2.0], [4.0]], dtype=np.float64)
        res_broadcast = cv.add(b_1x1_2, a_4x1_vals)
        self.assertEqual(res_broadcast.shape, (4, 1))
        np.testing.assert_array_equal(res_broadcast, np.array([[3.0], [5.0], [4.0], [6.0]], dtype=np.float64))

        # Array op array of shape (1, 1)
        b_1x1 = np.full((1, 1), 3.0, dtype=np.float64)
        res_arr = cv.add(np.full((1, 1), 2.0, dtype=np.float64), b_1x1)
        self.assertEqual(res_arr.shape, (1, 1))
        self.assertEqual(res_arr[0, 0], 5.0)


        # UMat inputs with scalar operands (both operand orders)
        for dtype in [np.float64, np.float32, np.int32, np.uint8]:
            with self.subTest(umat_dtype=dtype):
                u_1x1 = cv.UMat(np.full((1, 1), 5, dtype=dtype))
                for op_name, res_umat in [
                    ("float", cv.add(u_1x1, 1.0)),
                    ("rev_float", cv.add(1.0, u_1x1)),
                    ("int", cv.add(u_1x1, 1)),
                    ("tuple", cv.add(u_1x1, (1.0,))),
                    ("1d_ndarray", cv.add(u_1x1, np.array([1.0]))),
                ]:
                    with self.subTest(op=op_name):
                        res = res_umat.get()
                        self.assertEqual(res.shape, (1, 1))
                        self.assertEqual(res.dtype, dtype)
                        self.assertEqual(res[0, 0], 6)

                res_u_sub = cv.subtract(u_1x1, 2.0).get()
                self.assertEqual(res_u_sub.shape, (1, 1))
                self.assertEqual(res_u_sub[0, 0], 3)

                res_u_rev_sub = cv.subtract(10.0, u_1x1).get()
                self.assertEqual(res_u_rev_sub.shape, (1, 1))
                self.assertEqual(res_u_rev_sub[0, 0], 5)

                res_u_mul = cv.multiply(u_1x1, 2.0).get()
                self.assertEqual(res_u_mul.shape, (1, 1))
                self.assertEqual(res_u_mul[0, 0], 10)

                res_u_div = cv.divide(u_1x1, 2.0).get()
                self.assertEqual(res_u_div.shape, (1, 1))

                res_u_rev_div = cv.divide(10.0, u_1x1).get()
                self.assertEqual(res_u_rev_div.shape, (1, 1))
                self.assertEqual(res_u_rev_div[0, 0], 2)

                res_u_abs = cv.absdiff(u_1x1, 1.0).get()
                self.assertEqual(res_u_abs.shape, (1, 1))
                self.assertEqual(res_u_abs[0, 0], 4)

        u_4x1 = cv.UMat(np.full((4, 1), 2.0, dtype=np.float64))
        for op_name, res_umat in [
            ("scalar", cv.add(u_4x1, 1.0)),
            ("tuple", cv.add(u_4x1, (1.0, 2.0, 3.0, 4.0))),
            ("rev_tuple", cv.add((1.0, 2.0, 3.0, 4.0), u_4x1)),
        ]:
            with self.subTest(umat_4x1_op=op_name):
                res = res_umat.get()
                self.assertEqual(res.shape, (4, 1))
                self.assertEqual(res.dtype, np.float64)
                np.testing.assert_array_equal(res, np.full((4, 1), 3.0, dtype=np.float64))

        for dtype in [np.uint8, np.int32, np.float32]:
            with self.subTest(umat_4x1_dtype=dtype):
                u_4x1_typed = cv.UMat(np.full((4, 1), 2, dtype=dtype))
                res = cv.add(u_4x1_typed, 1.0).get()
                self.assertEqual(res.shape, (4, 1))
                self.assertEqual(res.dtype, dtype)
                np.testing.assert_array_equal(res, np.full((4, 1), 3, dtype=dtype))


        # Two short scalar operands with dtype or mask operate elementwise
        res_two_dtype = cv.add((1, 2, 3, 4), (5, 6, 7, 8), dtype=cv.CV_32S)
        self.assertEqual(res_two_dtype.shape, (4, 1))
        self.assertEqual(res_two_dtype.dtype, np.int32)
        np.testing.assert_array_equal(res_two_dtype, np.array([[6], [8], [10], [12]], dtype=np.int32))

        mask4 = np.array([[1], [0], [1], [0]], dtype=np.uint8)
        res_two_mask = cv.add((1, 2, 3, 4), (5, 6, 7, 8), mask=mask4)
        self.assertEqual(res_two_mask.shape, (4, 1))
        np.testing.assert_array_equal(res_two_mask, np.array([[6.0], [0.0], [10.0], [0.0]], dtype=np.float64))


if __name__ == '__main__':
    NewOpenCVTests.bootstrap()
