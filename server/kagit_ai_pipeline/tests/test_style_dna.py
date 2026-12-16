"""Unit tests for CIE L*a*b* StyleDNA extraction (`style_dna.py`)."""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np
from PIL import Image, ImageDraw

PIPELINE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PIPELINE_ROOT not in sys.path:
    sys.path.insert(0, PIPELINE_ROOT)

from pipeline.style_dna import (  # noqa: E402
    extract_style_dna,
    lab_to_rgb_uint8,
    linear_to_srgb,
    rgb_uint8_to_lab,
    srgb_to_linear,
)


class TestStyleDnaV2(unittest.TestCase):
    def test_srgb_linear_and_lab_roundtrip(self) -> None:
        rgb = np.array([[[250, 246, 236], [28, 25, 23], [52, 120, 210]]], dtype=np.uint8)
        lin = srgb_to_linear(rgb.astype(np.float64) / 255.0)
        back = linear_to_srgb(lin)
        self.assertLess(float(np.max(np.abs(back - rgb.astype(np.float64) / 255.0))), 1e-5)

        lab = rgb_uint8_to_lab(rgb)
        rgb_back = lab_to_rgb_uint8(lab)
        self.assertLessEqual(int(np.max(np.abs(rgb_back.astype(np.int32) - rgb.astype(np.int32)))), 2)

    def test_had_alpha_preserves_ivory_fills_over_transparent_bg(self) -> None:
        im = Image.new("RGBA", (192, 192), (0, 0, 0, 0))
        draw = ImageDraw.Draw(im)
        # Ivory garment / face fill (#FAF6EC) with thin dark ink outline
        draw.ellipse((46, 28, 146, 160), fill=(250, 246, 236, 255), outline=(28, 25, 23, 255), width=4)
        dna = extract_style_dna(im)
        self.assertTrue(dna["styleDnaV2"]["hadAlpha"])
        # Warm paper ivory must survive into palette when foreground had alpha
        lums = []
        for hx in dna["palette"]:
            clean = hx.lstrip("#")
            r, g, b = int(clean[0:2], 16), int(clean[2:4], 16), int(clean[4:6], 16)
            lums.append(0.2126 * r + 0.7152 * g + 0.0722 * b)
        self.assertGreater(max(lums), 220.0)

    def test_achromatic_drawing_never_hallucinates_crimson_accent(self) -> None:
        im = Image.new("RGBA", (192, 192), (250, 246, 236, 255))
        draw = ImageDraw.Draw(im)
        # Pure neutral charcoal / ivory drawing with zero red chroma
        draw.rounded_rectangle((48, 32, 144, 156), radius=16, fill=(130, 130, 130, 255), outline=(20, 20, 22, 255), width=5)
        dna = extract_style_dna(im)
        self.assertNotEqual(dna["accentColor"].upper(), "#E54D2E")
        self.assertTrue(dna["styleDnaV2"]["isAchromatic"])


if __name__ == "__main__":
    unittest.main()
