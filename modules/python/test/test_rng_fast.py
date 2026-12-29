#!/usr/bin/env python
'''cv.RNGFast in the Python bindings.'''

import numpy as np
import cv2 as cv

from tests_common import NewOpenCVTests


class rng_fast_test(NewOpenCVTests):

    def test_same_seed_same_stream(self):
        a, b = cv.RNGFast(11), cv.RNGFast(11)
        self.assertEqual([a.next() for _ in range(40)], [b.next() for _ in range(40)])
        self.assertNotEqual(cv.RNGFast(11).next(), cv.RNGFast(12).next())

    def test_64bit_seed(self):
        self.assertNotEqual(cv.RNGFast(2**64 - 1).next(), cv.RNGFast(2**32 - 1).next())

    def test_fill_in_place_and_reseed(self):
        rng = cv.RNGFast(3)
        first = np.empty((37, 29, 3), np.float32)
        rng.fill(first, cv.RNG_NORMAL, 2.0, 0.5)
        rng.seed(3)
        second = np.empty_like(first)
        rng.fill(second, cv.RNG_NORMAL, 2.0, 0.5)
        np.testing.assert_array_equal(first, second)
        self.assertLess(abs(first.mean() - 2.0), 0.05)
        self.assertLess(abs(first.std() - 0.5), 0.05)

    def test_uniform_ranges(self):
        rng = cv.RNGFast(9)
        f = np.empty((200, 300), np.float32)
        rng.fill(f, cv.RNG_UNIFORM, -1.0, 4.0)
        self.assertGreaterEqual(f.min(), -1.0)
        self.assertLess(f.max(), 4.0)
        u = np.empty((200, 300), np.uint8)
        rng.fill(u, cv.RNG_UNIFORM, 10, 20)
        self.assertEqual(sorted(set(u.ravel().tolist())), list(range(10, 20)))

    def test_independent_of_cv_rng(self):
        cv.setRNGSeed(1)
        a = np.empty((8, 8), np.float32)
        cv.RNGFast(5).fill(a, cv.RNG_UNIFORM, 0.0, 1.0)
        cv.setRNGSeed(2)
        b = np.empty((8, 8), np.float32)
        cv.RNGFast(5).fill(b, cv.RNG_UNIFORM, 0.0, 1.0)
        np.testing.assert_array_equal(a, b)

    def test_invalid_arguments(self):
        rng = cv.RNGFast(1)
        with self.assertRaises(cv.error):
            rng.fill(np.empty((4, 4), np.float32), cv.RNG_UNIFORM, 1.0, 1.0)
        with self.assertRaises(cv.error):
            rng.fill(np.empty((4, 4), np.uint8), cv.RNG_NORMAL, 0.0, 1.0)


if __name__ == '__main__':
    NewOpenCVTests.bootstrap()
