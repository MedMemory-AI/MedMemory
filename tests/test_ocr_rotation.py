"""Tests for Tesseract OSD rotation confidence gating in ingestion OCR."""
from __future__ import annotations

import unittest
from unittest.mock import patch

from PIL import Image

from app.services.ingestion.ocr import rotate_image_upright


class RotateImageUprightTests(unittest.TestCase):
    def test_skips_rotation_when_osd_confidence_is_low(self) -> None:
        img = Image.new("RGB", (100, 200), color="white")
        low_conf_osd = (
            "Page number: 0\n"
            "Orientation in degrees: 180\n"
            "Rotate: 180\n"
            "Orientation confidence: 0.05\n"
            "Script: Arabic\n"
            "Script confidence: 0.24\n"
        )

        with patch("app.services.ingestion.ocr.configure_tesseract"), patch(
            "app.services.ingestion.ocr.pytesseract.image_to_osd",
            return_value=low_conf_osd,
        ):
            result = rotate_image_upright(img)

        self.assertIs(result, img)
        self.assertEqual(result.size, (100, 200))

    def test_rotates_when_osd_confidence_meets_threshold(self) -> None:
        img = Image.new("RGB", (100, 200), color="white")
        high_conf_osd = (
            "Page number: 0\n"
            "Orientation in degrees: 270\n"
            "Rotate: 90\n"
            "Orientation confidence: 3.13\n"
            "Script: Latin\n"
            "Script confidence: 1.21\n"
        )

        with patch("app.services.ingestion.ocr.configure_tesseract"), patch(
            "app.services.ingestion.ocr.pytesseract.image_to_osd",
            return_value=high_conf_osd,
        ):
            result = rotate_image_upright(img)

        self.assertEqual(result.size, (200, 100))


if __name__ == "__main__":
    unittest.main()
