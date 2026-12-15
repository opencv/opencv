#!/usr/bin/env python

"""
Regression tests for the audio spectrogram sample.
"""

import os
import sys

import numpy as np

from tests_common import NewOpenCVTests

samples_dir = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', '..', '..', 'samples', 'python')
)
sys.path.insert(0, samples_dir)

from audio_spectrogram import AudioDrawing


class audio_spectrogram_test(NewOpenCVTests):

    def setUp(self):
        self.drawing = AudioDrawing.__new__(AudioDrawing)

    def get_waveform_rows(self, amplitude):
        audio = np.full(900, amplitude, dtype=np.int16)
        image = self.drawing.drawAmplitude(audio)

        self.assertEqual(image.shape, (400, 900, 3))
        self.assertEqual(image.dtype, np.uint8)

        rows = np.where((image[:, 450] != 255).any(axis=1))[0]
        self.assertGreater(len(rows), 0)

        return rows

    def test_audio_amplitude_positive(self):
        rows = self.get_waveform_rows(12000)
        self.assertLess(rows.mean(), 200)

    def test_audio_amplitude_negative(self):
        rows = self.get_waveform_rows(-12000)
        self.assertGreater(rows.mean(), 200)

    def test_audio_amplitude_silence(self):
        rows = self.get_waveform_rows(0)
        self.assertLess(abs(rows.mean() - 200), 5)

    def test_audio_amplitude_int16_minimum(self):
        rows = self.get_waveform_rows(-32768)
        self.assertGreater(rows.mean(), 200)

    def test_audio_amplitude_varying_waveform(self):
        samples = np.linspace(0, 2 * np.pi, 900, endpoint=False)
        audio = (np.sin(samples) * 32767).astype(np.int16)

        image = self.drawing.drawAmplitude(audio)

        rows = np.where(np.any(image != 255, axis=(1, 2)))[0]

        self.assertGreater(len(rows), 0)
        self.assertLess(rows.min(), 10)
        self.assertGreater(rows.max(), 390)


if __name__ == '__main__':
    NewOpenCVTests.bootstrap()
