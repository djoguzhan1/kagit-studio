"""End-to-end unit tests for KÂĞIT 2.5D AI Pipeline (runs cleanly with standard unittest)."""

from __future__ import annotations

import base64
import io
import struct
import unittest

import numpy as np
from PIL import Image, ImageDraw

from pipeline.background_slicer import decompose_background
from pipeline.character_decomposer import (
    _strip_light_paper_bg,
    compute_depth_and_normal_maps,
    decompose_character,
    detect_hardware_capabilities,
)
from pipeline.cinema_refiner import refine_cinema_frame, resolve_gemini_aspect_ratio
from pipeline.director_llm import _normalize_llm_film_response, direct_film_script
from pipeline.mp4_transcoder import FFMPEG_LOOK_FILTERS, find_ffmpeg_binary
from pipeline.style_dna import extract_style_dna
from pipeline.voice_tts import (
    EDGE_VOICE_MAP,
    MAX_SPOKEN_CHARS,
    PIPER_VITS_VOICE_ROSTER,
    VOICE_PRESETS,
    _combine_prosody,
    _fallback_formant_wav,
    apply_td_psola_prosody,
    get_piper_voice_spec,
    list_piper_vits_voices,
    validate_wav_audio_bytes,
)


def _make_sample_character() -> Image.Image:
    img = Image.new("RGBA", (320, 380), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    # Coat torso
    d.rounded_rectangle([110, 150, 210, 290], radius=18, fill="#26221F", outline="#1C1917", width=4)
    # Scarf
    d.rounded_rectangle([105, 138, 215, 166], radius=10, fill="#E54D2E", outline="#1C1917", width=3)
    # Head
    d.ellipse([115, 48, 205, 138], fill="#FAF3E4", outline="#1C1917", width=4)
    # Arms
    d.line([110, 175, 58, 205], fill="#1C1917", width=12)
    d.line([210, 175, 262, 205], fill="#1C1917", width=12)
    # Legs
    d.line([138, 290, 130, 355], fill="#1C1917", width=12)
    d.line([182, 290, 190, 355], fill="#1C1917", width=12)
    return img


def _make_sample_background() -> Image.Image:
    img = Image.new("RGB", (640, 360), "#1A2233")
    d = ImageDraw.Draw(img)
    # Bright sun/moon top-right
    d.ellipse([480, 30, 560, 110], fill="#FFF5D6")
    # Ground bottom half
    d.rectangle([0, 200, 640, 360], fill="#242936")
    return img


class TestKagit25DPipeline(unittest.TestCase):
    def test_style_dna_extraction(self) -> None:
        dna = extract_style_dna(_make_sample_character())
        self.assertGreaterEqual(len(dna["palette"]), 3)
        self.assertTrue(dna["inkColor"].startswith("#"))
        self.assertGreaterEqual(dna["lineWeightPx"], 1.8)
        self.assertLessEqual(dna["lineWeightPx"], 5.8)

    def test_character_amodal_decomposition_and_maps(self) -> None:
        result = decompose_character(_make_sample_character())
        self.assertEqual(len(result["parts"]), 6)
        roles = {p["role"] for p in result["parts"]}
        self.assertEqual(roles, {"head", "torso", "arm_l", "arm_r", "leg_l", "leg_r"})

        # Verify every returned base64 PNG decodes cleanly
        for part in result["parts"]:
            decoded = Image.open(io.BytesIO(base64.b64decode(part["png_b64"])))
            self.assertEqual(decoded.mode, "RGBA")
            self.assertGreater(decoded.width, 4)

        depth = Image.open(io.BytesIO(base64.b64decode(result["depth_png_b64"])))
        normal = Image.open(io.BytesIO(base64.b64decode(result["normal_png_b64"])))
        self.assertEqual(depth.size, normal.size)

    def test_background_6_layer_slicing_and_light_estimation(self) -> None:
        result = decompose_background(_make_sample_background(), horizon_y=0.56)
        self.assertEqual(len(result["planes"]), 5)
        self.assertEqual([p["z_layer"] for p in result["planes"]], ["z0", "z1", "z2", "z3", "z5"])
        # Bright moon is on the right -> positive key light angle!
        self.assertGreater(result["light_angle_deg"], 15)
        for pl in result["planes"]:
            decoded = Image.open(io.BytesIO(base64.b64decode(pl["png_b64"])))
            self.assertEqual(decoded.size, (1280, 720))

    def test_director_script_compilation(self) -> None:
        res = direct_film_script(
            "Yağmurlu sokak. Karakter soldan yürür. Şimşek çakar ve 'Başardık!' der."
        )
        self.assertEqual(res["world"]["setId"], "rainy-alley")
        self.assertGreaterEqual(len(res["shots"]), 2)
        self.assertTrue(any(s["dialogue"] == "Başardık!" for s in res["shots"]))

    def test_phase5_cinema_refiner_gpu_opencv(self) -> None:
        frame = _make_sample_background()
        res = refine_cinema_frame(frame, look="ghibli-watercolor", engine="gpu-opencv")
        self.assertEqual(res["look"], "ghibli-watercolor")
        self.assertEqual(res["width"], 640)
        self.assertEqual(res["height"], 360)
        decoded = Image.open(io.BytesIO(base64.b64decode(res["refined_png_b64"])))
        self.assertEqual(decoded.size, (640, 360))

    def test_phase5_voice_wav_and_capabilities(self) -> None:
        wav_bytes = _fallback_formant_wav("Sonunda buldum!")
        self.assertEqual(wav_bytes[:4], b"RIFF")
        self.assertEqual(wav_bytes[8:12], b"WAVE")
        self.assertGreater(len(wav_bytes), 4000)
        caps = detect_hardware_capabilities()
        self.assertIn("device", caps)
        self.assertIn("ffmpeg", caps)
        self.assertIsNotNone(find_ffmpeg_binary())

    def test_additive_voice_prosody_preserves_character_timbre(self) -> None:
        # Deep Charon (-12Hz) + Happy (+8Hz) stays deeper (-4Hz) instead of overwriting to +8Hz
        self.assertEqual(_combine_prosody("-12Hz", "+8Hz", "Hz", -24, 24), "-4Hz")
        self.assertEqual(_combine_prosody("-8%", "+6%", "%", -30, 30), "-2%")
        # Clamping prevents extreme out-of-range SSML values
        self.assertEqual(_combine_prosody("+20Hz", "+10Hz", "Hz", -24, 24), "+24Hz")

    def test_cinema_refiner_dynamic_grain_varies_between_frames(self) -> None:
        frame = _make_sample_background()
        res_a = refine_cinema_frame(frame, look="noir-35mm", engine="gpu-opencv", grain_seed=101)
        res_b = refine_cinema_frame(frame, look="noir-35mm", engine="gpu-opencv", grain_seed=202)
        self.assertNotEqual(res_a["refined_png_b64"], res_b["refined_png_b64"])

    def test_faz3_baron_white_shirt_preserved_and_voronoi_normals(self) -> None:
        # White paper background + dark-ink outlined white shirt & eye sclera
        img = Image.new("RGBA", (160, 200), (252, 250, 246, 255))
        d = ImageDraw.Draw(img)
        # Enclosed white shirt
        d.rectangle([45, 80, 115, 165], fill=(252, 250, 246, 255), outline="#1C1917", width=4)
        # Enclosed head + white sclera
        d.ellipse([52, 24, 108, 78], fill=(252, 250, 246, 255), outline="#1C1917", width=4)
        stripped = _strip_light_paper_bg(img)
        arr = np.asarray(stripped, dtype=np.uint8)
        self.assertEqual(int(arr[0, 0, 3]), 0)
        # Interior white shirt center MUST stay opaque (0 hollowing!)
        self.assertGreaterEqual(int(arr[120, 80, 3]), 240)
        # Interior white head/sclera MUST stay opaque!
        self.assertGreaterEqual(int(arr[50, 80, 3]), 240)

        # Voronoi exterior normal extrapolation check
        _, normal_img = compute_depth_and_normal_maps(stripped)
        narr = np.asarray(normal_img, dtype=np.uint8)
        transparent_mask = narr[:, :, 3] == 0
        self.assertTrue(np.any(transparent_mask))
        # Exterior pixels have extrapolated non-zero RGB normals (not all 0,0,0)
        ext_rgb_sum = narr[transparent_mask, :3].sum(axis=1)
        self.assertTrue(np.all(ext_rgb_sum > 0))

        # No fake gpu-neural mode when no neural model is loaded
        caps = detect_hardware_capabilities()
        self.assertEqual(caps["mode"], "local-cv")

    def test_faz3_cinema_refiner_looks_and_aspect_ratios(self) -> None:
        frame = _make_sample_background()
        outputs = {}
        for look in ("ghibli-watercolor", "klaus-3d-cel", "anime-makoto", "noir-35mm"):
            res = refine_cinema_frame(
                frame,
                look=look,
                engine="gpu-opencv",
                grain_seed=777,
                style_dna={"warmTemp": 0.4, "inkColor": "#1C1917", "lineWeightPx": 3.5},
            )
            outputs[look] = res["refined_png_b64"]
        # All 4 looks must produce distinct outputs even on CPU path
        self.assertEqual(len(set(outputs.values())), 4)
        self.assertEqual(resolve_gemini_aspect_ratio(1280, 720), "16:9")
        self.assertEqual(resolve_gemini_aspect_ratio(720, 1280), "9:16")
        self.assertEqual(resolve_gemini_aspect_ratio(1024, 1024), "1:1")

    def test_faz3_background_slicer_zero_sky_leak_and_pillar_z5(self) -> None:
        # Sky + flat wall with no foreground pillar -> z5 MUST have 0 sky leakage!
        sky_scene = _make_sample_background()
        res_clean = decompose_background(sky_scene, horizon_y=0.56)
        self.assertEqual(res_clean["source_engine"], "local-cv")
        z5_clean = Image.open(io.BytesIO(base64.b64decode(res_clean["planes"][4]["png_b64"])))
        z5_clean_alpha = np.asarray(z5_clean, dtype=np.uint8)[:, :, 3]
        self.assertEqual(int((z5_clean_alpha[:180, :] > 0).sum()), 0)

        # Scene with strong bottom-anchored vertical pillar crossing horizon
        pillar_scene = Image.new("RGB", (640, 360), "#98C8F0")
        d = ImageDraw.Draw(pillar_scene)
        d.rectangle([0, 200, 640, 360], fill="#607850")
        d.rectangle([50, 90, 96, 359], fill="#241610")  # Tall dark foreground pillar
        res_pillar = decompose_background(pillar_scene, horizon_y=0.56)
        z5_p = Image.open(io.BytesIO(base64.b64decode(res_pillar["planes"][4]["png_b64"])))
        z5_p_arr = np.asarray(z5_p, dtype=np.uint8)
        # Sky area (away from pillar) has 0 alpha on z5; pillar region has >0 alpha
        self.assertEqual(int((z5_p_arr[:120, 400:600, 3] > 0).sum()), 0)
        self.assertGreater(int((z5_p_arr[240:680, 110:180, 3] > 20).sum()), 100)

    def test_faz3_director_v4_schema_and_all_sets(self) -> None:
        res = direct_film_script(
            "Okul koridorunda iki arkadaş buluşur. 'Haydi koşalım!' der.",
            actor_ids=["actor-1", "actor-2"],
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["world"]["setId"], "school-hallway")
        self.assertIn("screenplay", res)
        self.assertGreaterEqual(len(res["screenplay"]["shots"]), 2)
        first_shot = res["screenplay"]["shots"][0]
        self.assertIn("actor-1", first_shot["actorTracks"])
        self.assertIn("actor-2", first_shot["actorTracks"])

        # Normalize LLM response with all new ShotGrammarIds, sets, and dip-to-black
        norm = _normalize_llm_film_response(
            {
                "title": "Uzay Macerası",
                "world": {"setId": "cosmic-nebula", "weather": "none"},
                "shots": [
                    {
                        "title": "Açılış",
                        "durationSec": 3.5,
                        "framing": "establishing-wide",
                        "transition": "dip-to-black",
                        "action": "walk-hero",
                        "emotion": "determined",
                        "dialogue": "Yola çıkıyoruz.",
                    }
                ],
            },
            actor_ids=["hero-1"],
        )
        self.assertIsNotNone(norm)
        assert norm is not None
        self.assertEqual(norm["world"]["setId"], "cosmic-nebula")
        self.assertEqual(norm["screenplay"]["shots"][0]["shotGrammar"], "establishing-wide")
        self.assertEqual(norm["screenplay"]["shots"][0]["transition"], "dip-to-black")

    def test_faz3_voice_wav_data_before_fmt_ieee_float_and_roster(self) -> None:
        self.assertEqual(MAX_SPOKEN_CHARS, 2400)
        for v in (
            "baron_tr_deep",
            "hero_tr_youth",
            "narrator_tr_warm",
            "kid_tr_bright",
            "hero_en_youth",
            "narrator_en_warm",
            "villain_en_gravel",
            "kid_en_bright",
        ):
            self.assertIn(v, VOICE_PRESETS)
            self.assertIn(v, EDGE_VOICE_MAP)

        # Craft RIFF WAV where 'data' chunk appears BEFORE 'fmt ' chunk (IEEE float32 at 48000 Hz)
        samples = [0.25 * (i % 16) / 16.0 for i in range(480)]
        data_bytes = struct.pack(f"<{len(samples)}f", *samples)
        fmt_bytes = struct.pack("<HHIIHH", 3, 1, 48000, 48000 * 4, 4, 32)
        riff_body = b"WAVE" + b"data" + struct.pack("<I", len(data_bytes)) + data_bytes + b"fmt " + struct.pack("<I", len(fmt_bytes)) + fmt_bytes
        wav_in = b"RIFF" + struct.pack("<I", len(riff_body)) + riff_body
        wav_out = validate_wav_audio_bytes(wav_in)
        # Verify parsed 48000 Hz sample rate is preserved in output WAV fmt chunk
        sr_out = struct.unpack("<I", wav_out[24:28])[0]
        self.assertEqual(sr_out, 48000)

        # Formant fallback no longer truncates at 42 chars
        short_wav = _fallback_formant_wav("Merhaba dünya")
        long_wav = _fallback_formant_wav("Merhaba dünya, bu çok uzun bir animasyon sahnesi repliği ve kırk iki karakterden uzun!")
        self.assertGreater(len(long_wav), len(short_wav) + 2000)

    def test_faz3_mp4_transcoder_look_filters_aligned(self) -> None:
        for look_id in ("natural", "watercolor", "cinema-35mm", "vibrant-anime", "vintage-ink"):
            self.assertIn(look_id, FFMPEG_LOOK_FILTERS)

    def test_faz6_piper_vits_roster_and_voice_spec(self) -> None:
        self.assertEqual(len(PIPER_VITS_VOICE_ROSTER), 8)
        tr_voices = [v for v in PIPER_VITS_VOICE_ROSTER.values() if v["locale"] == "tr_TR"]
        en_voices = [v for v in PIPER_VITS_VOICE_ROSTER.values() if v["locale"] in ("en_US", "en_GB")]
        self.assertEqual(len(tr_voices), 4)
        self.assertEqual(len(en_voices), 4)

        for model_id, entry in PIPER_VITS_VOICE_ROSTER.items():
            onnx_path = str(entry["onnx_path"])
            self.assertTrue(onnx_path.startswith("/dev/shm/piper/"))
            self.assertTrue(onnx_path.endswith(".onnx"))
            self.assertEqual(onnx_path, f"/dev/shm/piper/{model_id}.onnx")

        listed = list_piper_vits_voices()
        self.assertEqual(len(listed), 8)
        self.assertEqual({item["voice_id"] for item in listed}, set(PIPER_VITS_VOICE_ROSTER.keys()))
        for item in listed:
            self.assertIsInstance(item["available"], bool)
            self.assertTrue(str(item["onnx_path"]).startswith("/dev/shm/piper/"))

        # Auto-detection on Turkish and English text
        tr_auto = get_piper_voice_spec(text="Merhaba, sonunda buldum ve devam ediyoruz!")
        self.assertEqual(tr_auto["voice_id"], "tr_TR-dfki-medium")
        self.assertEqual(tr_auto["locale"], "tr_TR")

        tr_diacritic = get_piper_voice_spec(text="Yağmurlu sokak, çok güzel.")
        self.assertEqual(tr_diacritic["voice_id"], "tr_TR-dfki-medium")

        en_auto = get_piper_voice_spec(text="Hello, we finally found the key and we are ready.")
        self.assertEqual(en_auto["voice_id"], "en_US-lessac-medium")
        self.assertEqual(en_auto["locale"], "en_US")

        # Direct model ID lookup
        direct = get_piper_voice_spec("en_GB-alan-medium", text="Merhaba")
        self.assertEqual(direct["voice_id"], "en_GB-alan-medium")

        # Legacy preset mapping (language-aware for Puck/Aoede/Charon/Kore/Fenrir)
        charon_tr = get_piper_voice_spec("Charon", "Şimşek çaktı, dur!")
        self.assertEqual(charon_tr["voice_id"], "tr_TR-fahrettin-medium")
        charon_en = get_piper_voice_spec("Charon", "Wait, the storm is here and we must run!")
        self.assertEqual(charon_en["voice_id"], "en_GB-alan-medium")

        puck_tr = get_piper_voice_spec("Puck", "Haydi koşalım!")
        self.assertEqual(puck_tr["voice_id"], "tr_TR-fettah-medium")
        puck_en = get_piper_voice_spec("Puck", "Hello, we are ready and it is time!")
        self.assertEqual(puck_en["voice_id"], "en_US-ryan-high")

    def test_faz6_td_psola_prosody_harmonic_clamping_and_edge_cases(self) -> None:
        sr = 22050
        t = np.arange(int(sr * 0.5), dtype=np.float32) / sr
        harmonic = (
            0.55 * np.sin(2.0 * np.pi * 150.0 * t)
            + 0.25 * np.sin(2.0 * np.pi * 300.0 * t)
            + 0.12 * np.sin(2.0 * np.pi * 450.0 * t)
        ).astype(np.float32)

        # time_scale changes output duration proportionally
        stretched = apply_td_psola_prosody(harmonic, sr, pitch_scale=1.0, time_scale=1.35)
        compressed = apply_td_psola_prosody(harmonic, sr, pitch_scale=1.0, time_scale=0.75)
        self.assertEqual(stretched.shape[0], round(harmonic.shape[0] * 1.35))
        self.assertEqual(compressed.shape[0], round(harmonic.shape[0] * 0.75))
        self.assertTrue(np.all(np.isfinite(stretched)))
        self.assertTrue(np.all(np.isfinite(compressed)))
        self.assertGreater(float(np.max(np.abs(stretched))), 0.1)
        self.assertGreater(float(np.max(np.abs(compressed))), 0.1)

        # pitch_scale clamps to [0.65, 1.65]
        low_clamped = apply_td_psola_prosody(harmonic, sr, pitch_scale=0.20, time_scale=1.0)
        low_bound = apply_td_psola_prosody(harmonic, sr, pitch_scale=0.65, time_scale=1.0)
        high_clamped = apply_td_psola_prosody(harmonic, sr, pitch_scale=3.00, time_scale=1.0)
        high_bound = apply_td_psola_prosody(harmonic, sr, pitch_scale=1.65, time_scale=1.0)
        np.testing.assert_array_equal(low_clamped, low_bound)
        np.testing.assert_array_equal(high_clamped, high_bound)
        self.assertTrue(np.all(np.isfinite(low_clamped)))
        self.assertTrue(np.all(np.isfinite(high_clamped)))

        # NaN / Inf in input are sanitized with zero NaN/Inf in output
        dirty = harmonic.copy()
        dirty[100] = np.nan
        dirty[200] = np.inf
        dirty[300] = -np.inf
        cleaned = apply_td_psola_prosody(dirty, sr, pitch_scale=1.15, time_scale=0.9)
        self.assertTrue(np.all(np.isfinite(cleaned)))

        # Empty, short, and silent arrays are handled safely
        empty_out = apply_td_psola_prosody(np.array([], dtype=np.float32), sr, pitch_scale=1.2, time_scale=1.2)
        self.assertEqual(empty_out.size, 0)
        self.assertEqual(empty_out.dtype, np.float32)

        short_arr = np.linspace(-0.4, 0.4, 16, dtype=np.float32)
        short_out = apply_td_psola_prosody(short_arr, sr, pitch_scale=1.25, time_scale=1.25)
        self.assertEqual(short_out.shape[0], round(16 * 1.25))
        self.assertTrue(np.all(np.isfinite(short_out)))

        silent_i16 = np.zeros(2000, dtype=np.int16)
        silent_out = apply_td_psola_prosody(silent_i16, sr, pitch_scale=1.1, time_scale=0.8)
        self.assertEqual(silent_out.dtype, np.int16)
        self.assertEqual(silent_out.shape[0], round(2000 * 0.8))
        self.assertTrue(np.all(silent_out == 0))


if __name__ == "__main__":
    unittest.main()
