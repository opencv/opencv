#!/usr/bin/env python

'''
Test for imread
'''

# Python 2/3 compatibility
from __future__ import print_function

import cv2 as cv
import numpy as np
import os
import sys
import tempfile

from tests_common import NewOpenCVTests

class imread_test(NewOpenCVTests):
    def test_unicode_filename(self):
        src = np.zeros((5, 7, 3), np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            for ext in ('.bmp', '.png', '.jpg', '.tif', '.webp', '.hdr'):
                if not cv.haveImageWriter(ext):
                    continue
                path = os.path.join(tmp, '\u00e9' + ext)
                # A round trip through OpenCV alone can open the same wrong file.
                with self.subTest(ext=ext, op='imread'):
                    ok, data = cv.imencode(ext, src)
                    self.assertTrue(ok)
                    data.tofile(path)
                    np.testing.assert_array_equal(cv.imread(path), src)
                with self.subTest(ext=ext, op='imwrite'):
                    self.assertTrue(cv.imwrite(path, 255 - src))
                    data = np.fromfile(path, dtype=np.uint8)
                    np.testing.assert_array_equal(cv.imdecode(data, cv.IMREAD_COLOR), 255 - src)

    def test_imread_to_buffer(self):
        path = self.extraTestDataPath + '/cv/shared/lena.png'
        ref = cv.imread(path)

        img = np.zeros_like(ref)
        cv.imread(path, img)
        self.assertEqual(cv.norm(ref, img, cv.NORM_INF), 0.0)

    def test_imread_with_meta(self):
        path = self.extraTestDataPath + '/highgui/readwrite/testExifOrientation_1.jpg'
        img, meta_types, meta_data = cv.imreadWithMetadata(path, flags=cv.IMREAD_ANYCOLOR)
        self.assertTrue(img is not None)
        self.assertTrue(meta_types is not None)
        self.assertTrue(meta_data is not None)

        path = self.extraTestDataPath + '/highgui/readwrite/testExifOrientation_1.png'
        img, meta_types, meta_data = cv.imreadWithMetadata(path, flags=cv.IMREAD_ANYCOLOR)
        self.assertTrue(img is not None)
        self.assertTrue(meta_types is not None)
        self.assertTrue(meta_data is not None)

if __name__ == '__main__':
    NewOpenCVTests.bootstrap()
