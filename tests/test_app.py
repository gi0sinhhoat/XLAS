import io
import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app_utils import (
    MAX_FILE_BYTES,
    clamp_roi,
    decode_image,
    metrics_csv,
    roi_from_click,
    validate_image,
)
from processor import process_xray_pipeline, read_and_normalize_image


def _make_png_bytes(array: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(array).save(buf, format="PNG")
    return buf.getvalue()


class TestInputValidation(unittest.TestCase):
    def test_empty_and_invalid_bytes_rejected(self):
        with self.assertRaises(ValueError):
            validate_image(b"")
        with self.assertRaises(ValueError):
            validate_image(b"not an image at all")

    def test_oversized_file_rejected(self):
        with self.assertRaises(ValueError):
            validate_image(b"\x00" * (MAX_FILE_BYTES + 1))

    def test_excessive_pixel_count_rejected(self):
        # 5001 x 5001 = 25,010,001 > 25,000,000 pixels
        huge = np.zeros((5001, 5001), dtype=np.uint8)
        data = _make_png_bytes(huge)
        with self.assertRaises(ValueError):
            validate_image(data)


class TestRoiHelpers(unittest.TestCase):
    def test_clamp_roi_bounds(self):
        self.assertEqual(clamp_roi(-10, 600, 128), (0, 384, 128))
        self.assertEqual(clamp_roi(450, 450, 128), (384, 384, 128))
        self.assertEqual(clamp_roi(0, 0, 16), (0, 0, 32))
        self.assertEqual(clamp_roi(100, 100, 999), (0, 0, 512))

    def test_roi_from_click_scaled_image(self):
        click = {"x": 256, "y": 256, "width": 256, "height": 256}
        # Click at bottom-right of a 256x256 display maps to (512, 512) -> clamped to 512 - 128
        self.assertEqual(roi_from_click(click, 128), (384, 384, 128))

        center_click = {"x": 128, "y": 128, "width": 256, "height": 256}
        # Center (256, 256) minus half ROI (64) -> (192, 192)
        self.assertEqual(roi_from_click(center_click, 128), (192, 192, 128))


class TestPipelineAndNormalization(unittest.TestCase):
    def test_sample_pipeline_outputs_and_csv(self):
        sample_path = ROOT / "static" / "samples" / "sample1_wrist.jpg"
        data = sample_path.read_bytes()
        result = process_xray_pipeline(data)

        self.assertEqual(len(result["images"]), 19)

        p2_bytes = decode_image(result["images"]["p2_full"])
        with Image.open(io.BytesIO(p2_bytes)) as p2_img:
            self.assertEqual(p2_img.size, (512, 512))

        for method in ("orig", "p0", "p1", "p2"):
            hist = result["metrics"][method]["hist"]
            self.assertEqual(len(hist), 256)
            self.assertEqual(sum(hist), 512 * 512)

        csv_bytes = metrics_csv(result["metrics"])
        self.assertTrue(csv_bytes.startswith(b"\xef\xbb\xbf"))

    def test_16bit_png_normalization(self):
        arr16 = np.linspace(1000, 60000, 64 * 64, dtype=np.uint16).reshape((64, 64))
        png16_bytes = _make_png_bytes(arr16)
        norm = read_and_normalize_image(png16_bytes)

        self.assertEqual(norm.shape, (512, 512))
        self.assertEqual(norm.dtype, np.uint8)
        self.assertEqual(int(norm.min()), 0)
        self.assertEqual(int(norm.max()), 255)


class TestStreamlitUI(unittest.TestCase):
    def test_streamlit_app_tabs_dataframe_and_controls(self):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=30)
        at.run()
        self.assertEqual(len(at.exception), 0)
        self.assertEqual(len(at.tabs), 4)
        self.assertEqual(len(at.dataframe), 1)

        # Adjust CLAHE clip_limit slider and ROI X coordinate
        at.slider[0].set_value(3.0).run()
        self.assertEqual(len(at.exception), 0)
        at.number_input[0].set_value(120).run()
        self.assertEqual(len(at.exception), 0)


if __name__ == "__main__":
    unittest.main()
