from pathlib import Path
from tempfile import TemporaryDirectory

import multiview_calibration as calibration
from tests_common import NewOpenCVTests


class MultiviewCalibrationPreconditionsTest(NewOpenCVTests):

    def _calibrate(self, files_with_images=(), grid_size=(3, 3), models=None,
                   pattern_type="checkerboard", board_dict_path=None):
        if models is None:
            models = [object() for _ in files_with_images]
        return calibration.calibrateFromImages(
            files_with_images=files_with_images,
            grid_size=grid_size,
            pattern_type=pattern_type,
            models=models,
            dist_m=1.0,
            winsize=(5, 5),
            points_json_file=None,
            debug_corners=False,
            RESIZE_IMAGE=1.0,
            find_intrinsics_in_python=False,
            use_stereo_init=False,
            is_parallel_detection=False,
            board_dict_path=board_dict_path,
        )

    def test_calibration_rejects_invalid_input_shape(self):
        cases = (
            ((3, 3), [object()], "one camera model"),
            ((3,), [], "width and height"),
        )
        for grid_size, models, message in cases:
            with self.subTest(grid_size=grid_size, models=models):
                with self.assertRaisesRegex(ValueError, message):
                    self._calibrate(grid_size=grid_size, models=models)

    def test_calibration_rejects_invalid_charuco_board_path(self):
        with TemporaryDirectory() as directory:
            image_list = str(Path(directory) / "images.txt")
            for board_path in (None, str(Path(directory) / "missing-board.json")):
                with self.subTest(board_path=board_path):
                    with self.assertRaisesRegex(ValueError, "ChArUco board file"):
                        self._calibrate([image_list], pattern_type="charuco", board_dict_path=board_path)

    def test_calibration_rejects_a_missing_image_list(self):
        with TemporaryDirectory() as directory:
            missing_list = Path(directory) / "missing.txt"
            with self.assertRaisesRegex(FileNotFoundError, "Image list file does not exist"):
                self._calibrate([str(missing_list)])

    def test_calibration_rejects_differing_image_counts(self):
        with TemporaryDirectory() as directory:
            first = Path(directory) / "cam1.txt"
            second = Path(directory) / "cam2.txt"
            first.write_text("frame1.png\nframe2.png\n", encoding="utf-8")
            second.write_text("frame1.png\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Expected 2 images.*got 1"):
                self._calibrate([str(first), str(second)])
