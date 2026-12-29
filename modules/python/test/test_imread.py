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
        # Solid black and white also round-trip through the lossy formats below.
        src = np.zeros((5, 7, 3), np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            for ext in ('.bmp', '.png', '.jpg', '.tif', '.webp', '.hdr', '.jxl', '.avif'):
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

    def test_windows_bytes_filename(self):
        if os.name != 'nt':
            self.skipTest('Windows active code page')

        # The UTF-8 bytes for é can name a different file (茅 on CP936).
        with tempfile.TemporaryDirectory() as tmp:
            try:
                raw = os.path.join(tmp.encode('mbcs'), b'\xc3\xa9.bmp')
                native = raw.decode('mbcs')
            except UnicodeError:
                self.skipTest('Filename cannot be represented in this code page')
            path = os.path.join(tmp, '\u00e9.bmp')
            if native == path or os.path.dirname(native) != tmp:
                self.skipTest('Need distinct filenames in the same directory')

            class BytesPath:
                def __fspath__(self):
                    return raw

            src = np.full((5, 7), 23, np.uint8)
            self.assertTrue(cv.imwrite(path, src))
            self.assertTrue(cv.imwrite(BytesPath(), 255 - src))
            for name, expected in ((path, src), (native, 255 - src)):
                data = np.fromfile(name, dtype=np.uint8)
                np.testing.assert_array_equal(cv.imdecode(data, cv.IMREAD_GRAYSCALE), expected)
            np.testing.assert_array_equal(cv.imread(raw, cv.IMREAD_GRAYSCALE), 255 - src)
            np.testing.assert_array_equal(cv.imread(path, cv.IMREAD_GRAYSCALE), src)
            self.assertEqual(set(os.listdir(tmp)), {os.path.basename(path), os.path.basename(native)})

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
