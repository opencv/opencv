#!/usr/bin/env python

'''
Watershed segmentation test
'''

# Python 2/3 compatibility
from __future__ import print_function

import numpy as np
import cv2 as cv

from tests_common import NewOpenCVTests

class watershed_test(NewOpenCVTests):
    def test_watershed(self):

        img = self.get_sample('cv/inpaint/orig.png')
        markers = self.get_sample('cv/watershed/wshed_exp.png', 0)
        refSegments = self.get_sample('cv/watershed/wshed_segments.png')

        if img is None or markers is None:
            self.assertEqual(0, 1, 'Missing test data')

        # cv.watershed() writes into markers in place, so the CV_32S array must be bound
        # to a name: np.int32(markers) inline would hand over a temporary.
        markers = np.int32(markers)
        before = markers.copy()

        colors = np.int32( list(np.ndindex(3, 3, 3)) ) * 122
        cv.watershed(img, markers)

        self.assertFalse(np.array_equal(before, markers),
                         'cv.watershed() did not modify the markers in place')

        segments = colors[np.maximum(markers, 0)]

        if refSegments is None:
            refSegments = segments.copy()
            cv.imwrite(self.extraTestDataPath + '/cv/watershed/wshed_segments.png', refSegments)

        self.assertLess(cv.norm(segments - refSegments, cv.NORM_L1) / 255.0, 50)

if __name__ == '__main__':
    NewOpenCVTests.bootstrap()

class watershed_nd_test(NewOpenCVTests):
    def test_watershed_nd_volume(self):
        # wrap_channels=False keeps a 3D numpy array a 3D volume instead of an HxW image with channels
        def vol(a):
            return cv.Mat(a, wrap_channels=False)

        topo = np.zeros((4, 5, 6), np.uint8)
        topo[:, :, 3] = 9
        markers = np.zeros(topo.shape, np.int32)
        markers[1, 2, 0] = 1
        markers[1, 2, 5] = 2
        mask = np.ones(topo.shape, np.uint8)
        mask[0, :, :] = 0
        labels = np.asarray(cv.watershedND(vol(topo), vol(markers), mask=vol(mask), connectivity=1))
        self.assertEqual(labels.shape, topo.shape)
        self.assertEqual(labels.dtype, np.int32)
        self.assertTrue((labels[0] == 0).all())
        self.assertTrue((labels[1:, :, :3] == 1).all())
        self.assertTrue((labels[1:, :, 4:] == 2).all())

    def test_watershed_nd_offset_matrix(self):
        topo = np.zeros((3, 4, 5), np.uint8)
        markers = np.zeros(topo.shape, np.int32)
        markers[1, 1, 0] = 1
        faces = np.array([[-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, -1], [0, 0, 1]], np.int32)
        by_int = np.asarray(cv.watershedND(cv.Mat(topo, wrap_channels=False), cv.Mat(markers, wrap_channels=False)))
        by_matrix = np.asarray(cv.watershedND(cv.Mat(topo, wrap_channels=False), cv.Mat(markers, wrap_channels=False),
                                              mask=None, connectivity=faces))
        np.testing.assert_array_equal(by_int, by_matrix)
        self.assertTrue((by_matrix == 1).all())
