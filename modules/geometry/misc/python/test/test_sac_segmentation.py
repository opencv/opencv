#!/usr/bin/env python
from __future__ import print_function

import numpy as np
import cv2 as cv

from tests_common import NewOpenCVTests


class sac_segmentation_test(NewOpenCVTests):

    def test_create_and_properties(self):
        sac = cv.SACSegmentation.create()
        self.assertIsInstance(sac, cv.SACSegmentation)
        sac_compat = cv.SACSegmentation_create(
            cv.SAC_MODEL_SPHERE, cv.SAC_METHOD_RANSAC, 0.3, 500
        )
        self.assertIsInstance(sac_compat, cv.SACSegmentation)

        sac.setSacModelType(cv.SAC_MODEL_SPHERE)
        self.assertEqual(sac.getSacModelType(), cv.SAC_MODEL_SPHERE)

        sac.setSacMethodType(cv.SAC_METHOD_RANSAC)
        self.assertEqual(sac.getSacMethodType(), cv.SAC_METHOD_RANSAC)

        sac.setDistanceThreshold(0.25)
        self.assertAlmostEqual(sac.getDistanceThreshold(), 0.25)

        sac.setRadiusLimits(1.5, 12.5)
        rmin, rmax = sac.getRadiusLimits()
        self.assertAlmostEqual(rmin, 1.5)
        self.assertAlmostEqual(rmax, 12.5)

        sac.setMaxIterations(500)
        self.assertEqual(sac.getMaxIterations(), 500)

        sac.setConfidence(0.95)
        self.assertAlmostEqual(sac.getConfidence(), 0.95)

        sac.setNumberOfModelsExpected(2)
        self.assertEqual(sac.getNumberOfModelsExpected(), 2)

        sac.setParallel(True)
        self.assertTrue(sac.isParallel())
        sac.setParallel(False)
        self.assertFalse(sac.isParallel())

        sac.setRandomGeneratorState(12345)
        self.assertEqual(sac.getRandomGeneratorState(), 12345)

    def test_plane_segmentation(self):
        rng = np.random.RandomState(0)
        xy = rng.uniform(-5.0, 5.0, size=(100, 2))
        inliers = np.column_stack([xy, np.full(100, 2.0)]).astype(np.float32)
        outliers = np.column_stack([
            rng.uniform(-5.0, 5.0, size=15),
            rng.uniform(-5.0, 5.0, size=15),
            rng.uniform(20.0, 30.0, size=15),
        ]).astype(np.float32)
        pts = np.vstack([inliers, outliers])

        sac = cv.SACSegmentation.create(
            cv.SAC_MODEL_PLANE, cv.SAC_METHOD_RANSAC, 0.1, 1000
        )
        sac.setConfidence(0.99)
        sac.setRandomGeneratorState(42)

        num_models, labels, coeffs = sac.segment(pts, None, None)

        self.assertEqual(num_models, 1)
        labels = np.asarray(labels).reshape(-1)
        self.assertEqual(labels.shape[0], pts.shape[0])
        self.assertTrue(np.all(labels[:100] == 1))
        self.assertTrue(np.all(labels[100:] == 0))

        self.assertEqual(coeffs.shape, (1, 4))
        self.assertEqual(coeffs.dtype, np.float64)
        normal = coeffs[0, :3]
        norm = np.linalg.norm(normal)
        self.assertGreater(norm, 0.0)
        unit_normal = normal / norm
        self.assertGreater(abs(unit_normal[2]), 0.999)
        self.assertAlmostEqual(abs(coeffs[0, 3]) / norm, 2.0, delta=0.05)

    def test_sphere_segmentation(self):
        center = np.array([1.0, -2.0, 3.0], dtype=np.float64)
        radius = 5.0

        n_inliers = 120
        idx = np.arange(n_inliers, dtype=np.float64) + 0.5
        phi = np.arccos(1.0 - 2.0 * idx / n_inliers)
        theta = np.pi * (1.0 + 5.0 ** 0.5) * idx
        unit_pts = np.column_stack([
            np.sin(phi) * np.cos(theta),
            np.sin(phi) * np.sin(theta),
            np.cos(phi),
        ])
        inliers = (center + radius * unit_pts).astype(np.float32)

        rng = np.random.RandomState(1)
        outliers = (center + rng.uniform(15.0, 25.0, size=(15, 3))).astype(np.float32)
        pts = np.vstack([inliers, outliers])

        sac = cv.SACSegmentation.create(
            cv.SAC_MODEL_SPHERE, cv.SAC_METHOD_RANSAC, 0.2, 1000
        )
        sac.setRadiusLimits(3.0, 7.0)
        sac.setConfidence(0.99)
        sac.setRandomGeneratorState(42)

        num_models, labels, coeffs = sac.segment(pts, None, None)

        self.assertEqual(num_models, 1)
        labels = np.asarray(labels).reshape(-1)
        self.assertEqual(labels.shape[0], pts.shape[0])
        self.assertTrue(np.all(labels[:n_inliers] == 1))
        self.assertTrue(np.all(labels[n_inliers:] == 0))

        self.assertEqual(coeffs.shape, (1, 4))
        self.assertEqual(coeffs.dtype, np.float64)
        np.testing.assert_allclose(coeffs[0, :3], center, atol=0.1)
        self.assertAlmostEqual(coeffs[0, 3], radius, delta=0.1)


if __name__ == '__main__':
    NewOpenCVTests.bootstrap()
