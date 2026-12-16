"""Unit tests for Stage 0: Deterministic CPU-Only Archetype Router (`archetype_router.py`)."""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np
from PIL import Image, ImageDraw

PIPELINE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PIPELINE_ROOT not in sys.path:
    sys.path.insert(0, PIPELINE_ROOT)

from pipeline.archetype_router import (  # noqa: E402
    ArchetypeRouteResult,
    classify_drawing_archetype,
)


def _draw_stick_figure_rgba(size: int = 384, dark_canvas: bool = False) -> Image.Image:
    bg = (18, 22, 26, 255) if dark_canvas else (250, 246, 236, 255)
    fg = (242, 244, 246, 255) if dark_canvas else (22, 20, 24, 255)
    im = Image.new("RGBA", (size, size), bg)
    draw = ImageDraw.Draw(im)
    cx = size // 2
    # Thin circular head outline + thin stick torso + arms + legs
    r = int(size * 0.08)
    hy = int(size * 0.24)
    draw.ellipse((cx - r, hy - r, cx + r, hy + r), outline=fg, width=3)
    draw.line((cx, hy + r, cx, int(size * 0.56)), fill=fg, width=3)
    draw.line((cx, int(size * 0.38), cx - int(size * 0.16), int(size * 0.46)), fill=fg, width=3)
    draw.line((cx, int(size * 0.38), cx + int(size * 0.16), int(size * 0.46)), fill=fg, width=3)
    draw.line((cx, int(size * 0.56), cx - int(size * 0.12), int(size * 0.78)), fill=fg, width=3)
    draw.line((cx, int(size * 0.56), cx + int(size * 0.12), int(size * 0.78)), fill=fg, width=3)
    return im


def _draw_filled_cartoon_rgba(size: int = 384, cropped_bottom: bool = False) -> Image.Image:
    im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(im)
    cx = size // 2
    y_shift = int(size * 0.28) if cropped_bottom else 0
    # Filled chunky cartoon character with dark ink outline
    draw.ellipse(
        (cx - 46, 48 + y_shift, cx + 46, 136 + y_shift),
        fill=(242, 198, 165, 255),
        outline=(20, 18, 22, 255),
        width=4,
    )
    draw.rounded_rectangle(
        (cx - 56, 134 + y_shift, cx + 56, 260 + y_shift),
        radius=20,
        fill=(54, 118, 196, 255),
        outline=(20, 18, 22, 255),
        width=4,
    )
    # Chunky arms & legs
    draw.rounded_rectangle(
        (cx - 98, 140 + y_shift, cx - 54, 232 + y_shift),
        radius=12,
        fill=(54, 118, 196, 255),
        outline=(20, 18, 22, 255),
        width=4,
    )
    draw.rounded_rectangle(
        (cx + 54, 140 + y_shift, cx + 98, 232 + y_shift),
        radius=12,
        fill=(54, 118, 196, 255),
        outline=(20, 18, 22, 255),
        width=4,
    )
    draw.rounded_rectangle(
        (cx - 46, 256 + y_shift, cx - 10, 356 + y_shift),
        radius=12,
        fill=(46, 52, 70, 255),
        outline=(20, 18, 22, 255),
        width=4,
    )
    draw.rounded_rectangle(
        (cx + 10, 256 + y_shift, cx + 46, 356 + y_shift),
        radius=12,
        fill=(46, 52, 70, 255),
        outline=(20, 18, 22, 255),
        width=4,
    )
    return im


def _draw_hollow_cartoon_rgba(size: int = 384) -> Image.Image:
    im = Image.new("RGBA", (size, size), (250, 246, 236, 255))
    draw = ImageDraw.Draw(im)
    cx = size // 2
    ink = (20, 18, 22, 255)
    # Closed thick outer contours with unfilled hollow interior holes (beta_1 >= 2)
    draw.ellipse((cx - 50, 42, cx + 50, 140), outline=ink, width=8)
    draw.rectangle((cx - 60, 140, cx + 60, 250), outline=ink, width=8)
    draw.rectangle((cx - 105, 144, cx - 60, 230), outline=ink, width=7)
    draw.rectangle((cx + 60, 144, cx + 105, 230), outline=ink, width=7)
    draw.rectangle((cx - 48, 250, cx - 8, 344), outline=ink, width=8)
    draw.rectangle((cx + 8, 250, cx + 48, 344), outline=ink, width=8)
    return im


class TestArchetypeRouter(unittest.TestCase):
    def test_stick_figure_routes_to_route_a(self) -> None:
        img = _draw_stick_figure_rgba(384)
        res = classify_drawing_archetype(img)
        self.assertIsInstance(res, ArchetypeRouteResult)
        self.assertEqual(res.route, "route_a_stick_line")
        self.assertEqual(res.route_code, "A")
        self.assertFalse(res.override_applied)
        self.assertGreaterEqual(len(res.features_16d), 16)
        self.assertIn("x1", res.features_16d)
        self.assertIn("x16", res.features_16d)
        payload = res.to_dict()
        self.assertEqual(payload["route"], "route_a_stick_line")
        self.assertIsInstance(payload["canonical_size_wh"], list)

    def test_filled_cartoon_routes_to_route_b_cartoon(self) -> None:
        img = _draw_filled_cartoon_rgba(384)
        res = classify_drawing_archetype(img)
        self.assertEqual(res.route, "route_b_cartoon")
        self.assertEqual(res.route_code, "B")
        self.assertTrue(res.had_transparent_alpha)
        self.assertFalse(res.is_cropped_drawing)

    def test_hollow_cartoon_detected_and_routed_to_b_hollow(self) -> None:
        img = _draw_hollow_cartoon_rgba(384)
        res = classify_drawing_archetype(img)
        self.assertTrue(res.is_hollow_cartoon)
        self.assertEqual(res.route, "route_b_hollow")
        self.assertEqual(res.route_code, "B-Hollow")

    def test_explicit_asset_type_overrides_for_prop_and_creature(self) -> None:
        img = _draw_filled_cartoon_rgba(256)
        prop_res = classify_drawing_archetype(img, asset_type="prop")
        self.assertEqual(prop_res.route, "route_b_prop")
        self.assertEqual(prop_res.route_code, "B-Prop")
        self.assertTrue(prop_res.override_applied)

        creature_res = classify_drawing_archetype(img, asset_type="creature")
        self.assertEqual(creature_res.route, "route_c_creature")
        self.assertEqual(creature_res.route_code, "C")
        self.assertTrue(creature_res.override_applied)

    def test_dark_chalkboard_canvas_and_cropped_drawing_detection(self) -> None:
        chalk = _draw_stick_figure_rgba(384, dark_canvas=True)
        chalk_res = classify_drawing_archetype(chalk)
        self.assertEqual(chalk_res.route, "route_a_stick_line")
        self.assertGreater(chalk_res.confidence, 0.5)

        cropped = _draw_filled_cartoon_rgba(384, cropped_bottom=True)
        cropped_res = classify_drawing_archetype(cropped)
        self.assertTrue(cropped_res.is_cropped_drawing)

    def test_warm_latency_under_50ms(self) -> None:
        img = _draw_filled_cartoon_rgba(384)
        _ = classify_drawing_archetype(img)  # warm-up caches
        res = classify_drawing_archetype(img)
        self.assertLess(res.latency_ms, 50.0)


if __name__ == "__main__":
    unittest.main()
