"""
KÂĞIT Phase 5 — Real AI Character Voice Acting TTS Pipeline:
  Tier 1: Gemini 3.8 Flash TTS (when GEMINI_API_KEY has active credits, 15.0s timeout)
  Tier 2: Free Neural Turkish / English Human Voices via edge-tts + FFmpeg WAV (15.0s timeout)
  Tier 2.5: Local Piper VITS ONNX Neural Voices (/dev/shm/piper/*.onnx) + TD-PSOLA Prosody
  Tier 3: Deterministic Offline Formant Speech Fallback (zero internet required)
"""

from __future__ import annotations

import array
import asyncio
import concurrent.futures
import io
import math
import os
import re
import shutil
import struct
import subprocess
import tempfile
import wave

import numpy as np

from .mp4_transcoder import find_ffmpeg_binary

TTS_TIMEOUT_SEC = 15.0
MAX_TTS_TEXT_CHARS = 4000
MAX_SPOKEN_CHARS = 2400
MAX_WAV_BYTES = 25 * 1024 * 1024

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]")

VOICE_PRESETS = {
    "Puck": "Genç Kahraman (Erkek · TR)",
    "Aoede": "Sıcak Anlatıcı (Kadın · TR)",
    "Charon": "Derin Sinematik (Erkek · TR)",
    "Kore": "Yumuşak Duygusal (Kadın · TR)",
    "Fenrir": "Kararlı & Güçlü (Erkek · TR)",
    # Canonical 8-voice TR/EN roster
    "baron_tr_deep": "Baron · Derin & Karizmatik (TR)",
    "hero_tr_youth": "Genç Kahraman · Dinamik (TR)",
    "narrator_tr_warm": "Sıcak Anlatıcı (TR)",
    "kid_tr_bright": "Neşeli Çocuk Sesi (TR)",
    "hero_en_youth": "Youth Hero · Dynamic (EN)",
    "narrator_en_warm": "Warm Storyteller (EN)",
    "villain_en_gravel": "Gravel Villain · Deep (EN)",
    "kid_en_bright": "Bright Kid Voice (EN)",
}

# 8 TR/EN Piper VITS ONNX voices (4 Turkish, 4 English)
PIPER_VITS_VOICE_ROSTER: dict[str, dict[str, object]] = {
    "tr_TR-dfki-medium": {
        "voice_id": "tr_TR-dfki-medium",
        "onnx_path": "/dev/shm/piper/tr_TR-dfki-medium.onnx",
        "model_path": "/dev/shm/piper/tr_TR-dfki-medium.onnx",
        "config_path": "/dev/shm/piper/tr_TR-dfki-medium.onnx.json",
        "base_pitch_hz": 128.0,
        "speaking_rate": 1.0,
        "locale": "tr_TR",
        "sample_rate": 22050,
    },
    "tr_TR-fahrettin-medium": {
        "voice_id": "tr_TR-fahrettin-medium",
        "onnx_path": "/dev/shm/piper/tr_TR-fahrettin-medium.onnx",
        "model_path": "/dev/shm/piper/tr_TR-fahrettin-medium.onnx",
        "config_path": "/dev/shm/piper/tr_TR-fahrettin-medium.onnx.json",
        "base_pitch_hz": 112.0,
        "speaking_rate": 0.94,
        "locale": "tr_TR",
        "sample_rate": 22050,
    },
    "tr_TR-fettah-medium": {
        "voice_id": "tr_TR-fettah-medium",
        "onnx_path": "/dev/shm/piper/tr_TR-fettah-medium.onnx",
        "model_path": "/dev/shm/piper/tr_TR-fettah-medium.onnx",
        "config_path": "/dev/shm/piper/tr_TR-fettah-medium.onnx.json",
        "base_pitch_hz": 136.0,
        "speaking_rate": 1.04,
        "locale": "tr_TR",
        "sample_rate": 22050,
    },
    "tr_TR-ayse-high": {
        "voice_id": "tr_TR-ayse-high",
        "onnx_path": "/dev/shm/piper/tr_TR-ayse-high.onnx",
        "model_path": "/dev/shm/piper/tr_TR-ayse-high.onnx",
        "config_path": "/dev/shm/piper/tr_TR-ayse-high.onnx.json",
        "base_pitch_hz": 214.0,
        "speaking_rate": 1.0,
        "locale": "tr_TR",
        "sample_rate": 22050,
    },
    "en_US-lessac-medium": {
        "voice_id": "en_US-lessac-medium",
        "onnx_path": "/dev/shm/piper/en_US-lessac-medium.onnx",
        "model_path": "/dev/shm/piper/en_US-lessac-medium.onnx",
        "config_path": "/dev/shm/piper/en_US-lessac-medium.onnx.json",
        "base_pitch_hz": 196.0,
        "speaking_rate": 1.0,
        "locale": "en_US",
        "sample_rate": 22050,
    },
    "en_US-ryan-high": {
        "voice_id": "en_US-ryan-high",
        "onnx_path": "/dev/shm/piper/en_US-ryan-high.onnx",
        "model_path": "/dev/shm/piper/en_US-ryan-high.onnx",
        "config_path": "/dev/shm/piper/en_US-ryan-high.onnx.json",
        "base_pitch_hz": 124.0,
        "speaking_rate": 1.03,
        "locale": "en_US",
        "sample_rate": 22050,
    },
    "en_US-amy-medium": {
        "voice_id": "en_US-amy-medium",
        "onnx_path": "/dev/shm/piper/en_US-amy-medium.onnx",
        "model_path": "/dev/shm/piper/en_US-amy-medium.onnx",
        "config_path": "/dev/shm/piper/en_US-amy-medium.onnx.json",
        "base_pitch_hz": 218.0,
        "speaking_rate": 1.02,
        "locale": "en_US",
        "sample_rate": 22050,
    },
    "en_GB-alan-medium": {
        "voice_id": "en_GB-alan-medium",
        "onnx_path": "/dev/shm/piper/en_GB-alan-medium.onnx",
        "model_path": "/dev/shm/piper/en_GB-alan-medium.onnx",
        "config_path": "/dev/shm/piper/en_GB-alan-medium.onnx.json",
        "base_pitch_hz": 114.0,
        "speaking_rate": 0.95,
        "locale": "en_GB",
        "sample_rate": 22050,
    },
}

_PRESET_TO_PIPER_MAP: dict[str, tuple[str, str]] = {
    "Puck": ("tr_TR-fettah-medium", "en_US-ryan-high"),
    "Aoede": ("tr_TR-ayse-high", "en_US-lessac-medium"),
    "Charon": ("tr_TR-fahrettin-medium", "en_GB-alan-medium"),
    "Kore": ("tr_TR-ayse-high", "en_US-amy-medium"),
    "Fenrir": ("tr_TR-dfki-medium", "en_GB-alan-medium"),
    "baron_tr_deep": ("tr_TR-fahrettin-medium", "tr_TR-fahrettin-medium"),
    "hero_tr_youth": ("tr_TR-fettah-medium", "tr_TR-fettah-medium"),
    "narrator_tr_warm": ("tr_TR-ayse-high", "tr_TR-ayse-high"),
    "kid_tr_bright": ("tr_TR-dfki-medium", "tr_TR-dfki-medium"),
    "hero_en_youth": ("en_US-ryan-high", "en_US-ryan-high"),
    "narrator_en_warm": ("en_US-lessac-medium", "en_US-lessac-medium"),
    "villain_en_gravel": ("en_GB-alan-medium", "en_GB-alan-medium"),
    "kid_en_bright": ("en_US-amy-medium", "en_US-amy-medium"),
}

_PIPER_TO_PRESET_MAP: dict[str, str] = {
    "tr_TR-dfki-medium": "kid_tr_bright",
    "tr_TR-fahrettin-medium": "baron_tr_deep",
    "tr_TR-fettah-medium": "hero_tr_youth",
    "tr_TR-ayse-high": "narrator_tr_warm",
    "en_US-lessac-medium": "narrator_en_warm",
    "en_US-ryan-high": "hero_en_youth",
    "en_US-amy-medium": "kid_en_bright",
    "en_GB-alan-medium": "villain_en_gravel",
}

# Emotion-calibrated prosody for free Neural Turkish/English acting via edge-tts
EDGE_VOICE_MAP = {
    "Puck": ("tr-TR-AhmetNeural", "en-US-ChristopherNeural", "+6Hz", "+4%"),
    "Aoede": ("tr-TR-EmelNeural", "en-US-AriaNeural", "+2Hz", "+0%"),
    "Charon": ("tr-TR-AhmetNeural", "en-US-GuyNeural", "-12Hz", "-8%"),
    "Kore": ("tr-TR-EmelNeural", "en-US-JennyNeural", "+8Hz", "-4%"),
    "Fenrir": ("tr-TR-AhmetNeural", "en-US-EricNeural", "-6Hz", "+2%"),
    # Canonical 8-voice TR/EN roster mappings
    "baron_tr_deep": ("tr-TR-AhmetNeural", "en-US-GuyNeural", "-12Hz", "-6%"),
    "hero_tr_youth": ("tr-TR-AhmetNeural", "en-US-ChristopherNeural", "+6Hz", "+4%"),
    "narrator_tr_warm": ("tr-TR-EmelNeural", "en-US-AriaNeural", "+2Hz", "+0%"),
    "kid_tr_bright": ("tr-TR-EmelNeural", "en-US-AnaNeural", "+14Hz", "+6%"),
    "hero_en_youth": ("en-US-ChristopherNeural", "en-US-ChristopherNeural", "+4Hz", "+4%"),
    "narrator_en_warm": ("en-US-AriaNeural", "en-US-AriaNeural", "+0Hz", "-2%"),
    "villain_en_gravel": ("en-US-GuyNeural", "en-US-GuyNeural", "-14Hz", "-8%"),
    "kid_en_bright": ("en-US-AnaNeural", "en-US-AnaNeural", "+14Hz", "+6%"),
}

_GEMINI_VOICE_MAP = {
    "baron_tr_deep": "Charon",
    "hero_tr_youth": "Puck",
    "narrator_tr_warm": "Aoede",
    "kid_tr_bright": "Kore",
    "hero_en_youth": "Puck",
    "narrator_en_warm": "Aoede",
    "villain_en_gravel": "Fenrir",
    "kid_en_bright": "Kore",
}

EMOTION_DIRECTIONS = {
    "neutral": "natural, clear animated film acting voice",
    "tired": "slightly tired, breathless, gentle storytelling voice",
    "surprised": "excited, surprised gasp and bright expressive voice",
    "happy": "warm, joyful, smiling animated film hero voice",
    "determined": "brave, confident, determined cinematic hero voice",
    "angry": "intense, urgent, passionate dramatic voice",
}

EMOTION_RATE_PITCH = {
    "neutral": ("+0%", "+0Hz"),
    "tired": ("-14%", "-6Hz"),
    "surprised": ("+10%", "+10Hz"),
    "happy": ("+6%", "+8Hz"),
    "determined": ("+2%", "-4Hz"),
    "angry": ("+12%", "+4Hz"),
}

_EMOTION_PSOLA_SCALES: dict[str, tuple[float, float]] = {
    "neutral": (1.0, 1.0),
    "tired": (0.94, 1.14),
    "surprised": (1.12, 0.92),
    "happy": (1.08, 0.95),
    "determined": (0.96, 0.98),
    "angry": (1.05, 0.90),
}


def sanitize_tts_text(text: str) -> str:
    """Validates length (<= 4000 chars) and strips control/bidi characters."""
    if not isinstance(text, str):
        raise ValueError("Dialogue text must be a string")
    if len(text) > MAX_TTS_TEXT_CHARS:
        raise ValueError(f"Dialogue text exceeds maximum length of {MAX_TTS_TEXT_CHARS} characters")
    cleaned = _CONTROL_CHARS_RE.sub("", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        raise ValueError("Dialogue text cannot be empty")
    return cleaned


def _looks_english(text: str) -> bool:
    if re.search(r"[ğüşıöçĞÜŞİÖÇ]", text):
        return False
    low = text.lower()
    en_hits = len(re.findall(r"\b(the|and|is|are|found|finally|hello|wait|run|look|we|you|it)\b", low))
    tr_hits = len(re.findall(r"\b(ve|bir|bu|ne|ben|sen|buldum|devam|merhaba|bak|dur|haydi|sonunda)\b", low))
    return en_hits > tr_hits and en_hits >= 1


def get_piper_voice_spec(voice_id: str | None = None, text: str = "") -> dict:
    """Resolves a Piper VITS voice specification by model ID, preset ID, or text language."""
    clean_id = voice_id.strip() if isinstance(voice_id, str) else ""
    if clean_id in PIPER_VITS_VOICE_ROSTER:
        model_id = clean_id
    elif clean_id in _PRESET_TO_PIPER_MAP:
        tr_model, en_model = _PRESET_TO_PIPER_MAP[clean_id]
        model_id = en_model if _looks_english(text) else tr_model
    else:
        model_id = "en_US-lessac-medium" if _looks_english(text) else "tr_TR-dfki-medium"

    spec = dict(PIPER_VITS_VOICE_ROSTER[model_id])
    spec["available"] = os.path.isfile(str(spec["onnx_path"]))
    spec["requested_voice_id"] = clean_id or None
    return spec


def list_piper_vits_voices() -> list[dict]:
    """Returns metadata and availability for all 8 TR/EN Piper VITS voices."""
    voices: list[dict] = []
    for model_id, entry in PIPER_VITS_VOICE_ROSTER.items():
        item = dict(entry)
        item["voice_id"] = model_id
        item["available"] = os.path.isfile(str(item["onnx_path"]))
        voices.append(item)
    return voices


def apply_td_psola_prosody(
    pcm: np.ndarray,
    sample_rate: int,
    pitch_scale: float = 1.0,
    time_scale: float = 1.0,
) -> np.ndarray:
    """
    Pure-Python/NumPy TD-PSOLA pitch and duration scaling using autocorrelation
    pitch period estimation and Hann-windowed overlap-add.
    Clamped to [0.65, 1.65] for pitch_scale and [0.65, 1.55] for time_scale.
    """
    arr = np.asarray(pcm)
    orig_dtype = arr.dtype if arr.dtype != object else np.float32
    is_int_dtype = np.issubdtype(orig_dtype, np.integer)
    out_dtype = orig_dtype if (is_int_dtype or np.issubdtype(orig_dtype, np.floating)) else np.float32

    if arr.size == 0:
        return np.empty(0, dtype=out_dtype)

    flat = np.nan_to_num(arr.astype(np.float64).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
    if is_int_dtype:
        info = np.iinfo(orig_dtype)
        max_abs = float(max(abs(info.min), info.max))
        if max_abs > 0:
            flat = flat / max_abs

    p_scale = float(pitch_scale) if isinstance(pitch_scale, (int, float)) and math.isfinite(pitch_scale) else 1.0
    t_scale = float(time_scale) if isinstance(time_scale, (int, float)) and math.isfinite(time_scale) else 1.0
    p_scale = max(0.65, min(1.65, p_scale))
    t_scale = max(0.65, min(1.55, t_scale))

    n = flat.shape[0]
    if abs(p_scale - 1.0) < 1e-4 and abs(t_scale - 1.0) < 1e-4:
        res = flat.copy()
        if is_int_dtype:
            info = np.iinfo(orig_dtype)
            return np.clip(np.round(res * info.max), info.min, info.max).astype(orig_dtype)
        return res.astype(out_dtype)

    sr = int(sample_rate) if isinstance(sample_rate, (int, float)) and math.isfinite(sample_rate) else 24000
    sr = max(4000, min(96000, sr))

    out_len = max(1, int(round(n * t_scale)))
    peak = float(np.max(np.abs(flat)))
    if peak < 1e-6:
        return np.zeros(out_len, dtype=out_dtype)

    min_lag = max(4, int(round(sr / 450.0)))
    max_lag = min(max(min_lag + 1, n // 2), int(round(sr / 65.0)))
    default_period = max(min_lag, min(max_lag, int(round(sr / 150.0))))

    if n < max(64, 2 * min_lag + 4):
        # Very short array: safe linear time-resampling fallback
        xp = np.linspace(0.0, 1.0, num=n, endpoint=True)
        x_new = np.linspace(0.0, 1.0, num=out_len, endpoint=True)
        res = np.interp(x_new, xp, flat)
        if is_int_dtype:
            info = np.iinfo(orig_dtype)
            return np.clip(np.round(res * info.max), info.min, info.max).astype(orig_dtype)
        return res.astype(out_dtype)

    def _estimate_period(center: int) -> int:
        win_half = max(max_lag, int(round(0.015 * sr)))
        lo = max(0, center - win_half)
        hi = min(n, center + win_half)
        seg = flat[lo:hi]
        if seg.shape[0] < 2 * min_lag + 2:
            return default_period
        seg_zm = seg - np.mean(seg)
        energy = float(np.dot(seg_zm, seg_zm))
        if energy < 1e-8:
            return default_period
        local_max_lag = min(max_lag, seg_zm.shape[0] - 2)
        if local_max_lag <= min_lag:
            return default_period
        fft_len = 1 << (2 * seg_zm.shape[0] - 1).bit_length()
        spec = np.fft.rfft(seg_zm, n=fft_len)
        acf = np.fft.irfft(spec * np.conj(spec), n=fft_len)[: local_max_lag + 1]
        if acf[0] <= 1e-10:
            return default_period
        search = acf[min_lag : local_max_lag + 1] / acf[0]
        best_idx = int(np.argmax(search))
        if float(search[best_idx]) < 0.22:
            return default_period
        return min_lag + best_idx

    # Build analysis pitch marks
    marks: list[int] = []
    periods: list[int] = []
    pos = default_period
    while pos < n:
        p_est = _estimate_period(pos)
        snap_r = max(1, p_est // 4)
        s_lo = max(0, pos - snap_r)
        s_hi = min(n, pos + snap_r + 1)
        if s_hi > s_lo:
            peak_offset = int(np.argmax(flat[s_lo:s_hi]))
            mark = s_lo + peak_offset
        else:
            mark = pos
        if marks and mark <= marks[-1]:
            mark = min(n - 1, marks[-1] + max(2, p_est // 2))
        marks.append(mark)
        periods.append(p_est)
        if mark >= n - 1:
            break
        pos = mark + p_est

    if not marks:
        marks = [n // 2]
        periods = [default_period]

    marks_arr = np.asarray(marks, dtype=np.float64)
    out = np.zeros(out_len, dtype=np.float64)
    win_sum = np.zeros(out_len, dtype=np.float64)

    t_s = 0.0
    while t_s < out_len:
        target_a = t_s / t_scale
        idx = int(np.searchsorted(marks_arr, target_a))
        if idx <= 0:
            a_idx = 0
        elif idx >= len(marks):
            a_idx = len(marks) - 1
        else:
            a_idx = idx if abs(marks_arr[idx] - target_a) < abs(marks_arr[idx - 1] - target_a) else idx - 1

        t_a = marks[a_idx]
        p_a = periods[a_idx]
        half_w = max(4, p_a)
        win_len = 2 * half_w + 1
        hann = np.hanning(win_len)

        a_start = t_a - half_w
        a_end = t_a + half_w + 1
        g_start = 0
        g_end = win_len
        if a_start < 0:
            g_start = -a_start
            a_start = 0
        if a_end > n:
            g_end -= a_end - n
            a_end = n

        if a_end > a_start and g_end > g_start:
            grain = flat[a_start:a_end] * hann[g_start:g_end]
            w_slice = hann[g_start:g_end]

            s_center = int(round(t_s))
            s_start = s_center - half_w + g_start
            s_end = s_start + (g_end - g_start)

            o_clip_l = max(0, -s_start)
            o_clip_r = max(0, s_end - out_len)
            if (s_end - o_clip_r) > (s_start + o_clip_l):
                out[s_start + o_clip_l : s_end - o_clip_r] += grain[o_clip_l : len(grain) - o_clip_r]
                win_sum[s_start + o_clip_l : s_end - o_clip_r] += w_slice[o_clip_l : len(w_slice) - o_clip_r]

        step_s = max(2.0, float(p_a) / p_scale)
        t_s += step_s

    valid = win_sum > 1e-6
    out[valid] /= win_sum[valid]
    out = np.clip(out, -1.0, 1.0)

    if is_int_dtype:
        info = np.iinfo(orig_dtype)
        return np.clip(np.round(out * info.max), info.min, info.max).astype(orig_dtype)
    return out.astype(out_dtype)


def apply_wav_prosody(
    wav_bytes: bytes,
    pitch_scale: float = 1.0,
    time_scale: float = 1.0,
) -> bytes:
    """Applies TD-PSOLA pitch/time scaling to a validated 16-bit PCM WAV buffer."""
    validated = validate_wav_audio_bytes(wav_bytes)
    p_scale = max(0.65, min(1.65, float(pitch_scale)))
    t_scale = max(0.65, min(1.55, float(time_scale)))
    if abs(p_scale - 1.0) < 1e-4 and abs(t_scale - 1.0) < 1e-4:
        return validated

    with wave.open(io.BytesIO(validated), "rb") as wf:
        sr = wf.getframerate()
        nchannels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        frames = wf.readframes(wf.getnframes())

    if sampwidth != 2 or not frames:
        return validated

    pcm = np.frombuffer(frames, dtype=np.int16)
    if nchannels > 1:
        pcm = pcm.reshape(-1, nchannels).mean(axis=1).astype(np.int16)

    processed = apply_td_psola_prosody(pcm, sr, pitch_scale=p_scale, time_scale=t_scale)
    return _wrap_pcm16_to_wav(processed.astype(np.int16).tobytes(), sample_rate=sr)


def validate_wav_audio_bytes(wav_bytes: bytes) -> bytes:
    """Verifies RIFF WAVE container integrity and rejects empty, silent, or NaN/Inf float buffers."""
    if not isinstance(wav_bytes, (bytes, bytearray)) or len(wav_bytes) < 44:
        raise ValueError("Audio WAV buffer is empty or truncated")
    raw = bytes(wav_bytes)
    if len(raw) > MAX_WAV_BYTES:
        raise ValueError("Audio WAV buffer exceeds maximum allowed size")
    if raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError("Invalid RIFF WAVE header")

    # Inspect fmt and data chunks regardless of RIFF chunk order (e.g. data before fmt)
    offset = 12
    fmt_tag = 1
    sample_rate = 24000
    bits_per_sample = 16
    found_fmt = False
    found_data = False
    data_payload = b""
    while offset + 8 <= len(raw):
        chunk_id = raw[offset : offset + 4]
        chunk_size = struct.unpack("<I", raw[offset + 4 : offset + 8])[0]
        chunk_start = offset + 8
        chunk_end = min(len(raw), chunk_start + chunk_size)
        if chunk_id == b"fmt " and chunk_end - chunk_start >= 16:
            fmt_tag, _channels, sample_rate, _byte_rate, _block_align, bits_per_sample = struct.unpack(
                "<HHIIHH", raw[chunk_start : chunk_start + 16]
            )
            if sample_rate < 4000 or sample_rate > 96000:
                raise ValueError("Unsupported WAV sample rate")
            found_fmt = True
        elif chunk_id == b"data":
            data_payload = raw[chunk_start:chunk_end]
            found_data = True
        if found_fmt and found_data:
            break
        offset = chunk_start + chunk_size + (chunk_size & 1)

    if not found_fmt:
        raise ValueError("WAV fmt chunk is missing")
    if len(data_payload) < 4:
        raise ValueError("WAV data chunk is empty")

    if fmt_tag == 3:
        # IEEE float WAV: reject NaN/Inf and convert to clean 16-bit PCM preserving parsed sample_rate
        elem_fmt = "f" if bits_per_sample == 32 else ("d" if bits_per_sample == 64 else "")
        if not elem_fmt:
            raise ValueError("Unsupported float WAV bit depth")
        elem_size = 4 if elem_fmt == "f" else 8
        count = len(data_payload) // elem_size
        if count <= 0:
            raise ValueError("Empty float WAV buffer")
        floats = struct.unpack(f"<{count}{elem_fmt}", data_payload[: count * elem_size])
        peak = 0.0
        pcm16 = array.array("h")
        for val in floats:
            if not math.isfinite(val):
                raise ValueError("WAV buffer contains NaN or Inf audio samples")
            clamped = max(-1.0, min(1.0, float(val)))
            peak = max(peak, abs(clamped))
            pcm16.append(int(round(clamped * 32767.0)))
        if peak < 1e-4:
            raise ValueError("WAV audio buffer is completely silent")
        return _wrap_pcm16_to_wav(pcm16.tobytes(), sample_rate=sample_rate)

    if fmt_tag != 1 or bits_per_sample != 16:
        try:
            with wave.open(io.BytesIO(raw), "rb") as wf:
                if wf.getnframes() <= 0:
                    raise ValueError("WAV contains 0 frames")
        except wave.Error as exc:
            raise ValueError("Corrupt WAV container") from exc
        return raw

    sample_count = len(data_payload) // 2
    if sample_count <= 0:
        raise ValueError("WAV PCM16 payload has 0 samples")
    samples = array.array("h")
    samples.frombytes(data_payload[: sample_count * 2])
    if struct.pack("<h", 1) != array.array("h", [1]).tobytes():
        samples.byteswap()
    peak_i16 = max((abs(int(s)) for s in samples), default=0)
    if peak_i16 < 8:
        raise ValueError("WAV PCM16 buffer is silent")
    return raw


def _wrap_pcm16_to_wav(raw_bytes: bytes, sample_rate: int = 24000) -> bytes:
    """Ensures audio bytes are a valid, non-empty, non-silent RIFF WAV container."""
    if not isinstance(raw_bytes, (bytes, bytearray)) or len(raw_bytes) == 0:
        raise ValueError("Raw PCM audio payload is empty")
    raw = bytes(raw_bytes)
    if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WAVE":
        return validate_wav_audio_bytes(raw)

    safe_sr = max(8000, min(96000, int(sample_rate) if isinstance(sample_rate, (int, float)) and math.isfinite(sample_rate) else 24000))
    even_len = len(raw) - (len(raw) % 2)
    if even_len < 4:
        raise ValueError("PCM16 audio payload is too short")

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(safe_sr)
        wf.writeframes(raw[:even_len])
    return validate_wav_audio_bytes(buf.getvalue())


def _combine_prosody(base: str, delta: str, unit: str, lo: int, hi: int) -> str:
    """Additively combines character timbre prosody with emotion delta, clamped safely."""
    def _parse(val: str) -> int:
        m = re.match(r"^([+-]?\d+)", val.strip())
        return int(m.group(1)) if m else 0

    total = max(lo, min(hi, _parse(base) + _parse(delta)))
    return f"{total:+d}{unit}"


def _synthesize_piper_vits_wav(
    text: str,
    emotion: str,
    voice_name: str,
    piper_spec: dict | None = None,
) -> tuple[bytes, str] | None:
    """Synthesizes offline neural speech via local Piper VITS ONNX model + TD-PSOLA prosody."""
    spec = piper_spec if piper_spec is not None else get_piper_voice_spec(voice_name, text)
    onnx_path = str(spec["onnx_path"])
    if not os.path.isfile(onnx_path):
        return None
    piper_bin = shutil.which("piper")
    if not piper_bin:
        return None

    tmp_dir: str | None = None
    try:
        tmp_dir = tempfile.mkdtemp(prefix="kagit_piper_")
        wav_path = os.path.join(tmp_dir, "piper.wav")
        proc = subprocess.run(
            [piper_bin, "--model", onnx_path, "--output_file", wav_path],
            input=text.encode("utf-8"),
            shell=False,
            capture_output=True,
            timeout=TTS_TIMEOUT_SEC,
        )
        if proc.returncode != 0 or not os.path.isfile(wav_path):
            return None
        with open(wav_path, "rb") as f:
            wav_raw = validate_wav_audio_bytes(f.read())
        em_pitch, em_time = _EMOTION_PSOLA_SCALES.get(emotion, (1.0, 1.0))
        sp_rate = float(spec.get("speaking_rate", 1.0) or 1.0)
        time_scale = em_time / max(0.5, sp_rate)
        wav_shaped = apply_wav_prosody(wav_raw, pitch_scale=em_pitch, time_scale=time_scale)
        return wav_shaped, f"piper-vits ({spec['voice_id']})"
    except Exception:
        return None
    finally:
        if tmp_dir is not None:
            shutil.rmtree(tmp_dir, ignore_errors=True)


def _synthesize_edge_neural_wav(text: str, emotion: str, voice_name: str) -> tuple[bytes, str] | None:
    """Synthesizes human Turkish/English neural voice using edge-tts + host FFmpeg -> 24kHz WAV."""
    try:
        import edge_tts  # type: ignore
    except ImportError:
        return None

    ffmpeg = find_ffmpeg_binary()
    if not ffmpeg:
        return None

    tr_voice, en_voice, base_pitch, base_rate = EDGE_VOICE_MAP.get(
        voice_name, EDGE_VOICE_MAP["Puck"]
    )
    if voice_name.endswith("_en_youth") or voice_name.endswith("_en_warm") or voice_name.endswith("_en_gravel") or voice_name.endswith("_en_bright"):
        neural_voice = en_voice
    elif voice_name.endswith("_tr_deep") or voice_name.endswith("_tr_youth") or voice_name.endswith("_tr_warm") or voice_name.endswith("_tr_bright"):
        neural_voice = tr_voice
    else:
        neural_voice = en_voice if _looks_english(text) else tr_voice
    em_rate, em_pitch = EMOTION_RATE_PITCH.get(emotion, ("+0%", "+0Hz"))
    rate = _combine_prosody(base_rate, em_rate, "%", -30, 30)
    pitch = _combine_prosody(base_pitch, em_pitch, "Hz", -24, 24)

    async def _gen_mp3() -> bytes:
        comm = edge_tts.Communicate(text=text, voice=neural_voice, rate=rate, pitch=pitch)
        chunks: list[bytes] = []
        total = 0
        async for chunk in comm.stream():
            if chunk["type"] == "audio":
                data = chunk["data"]
                total += len(data)
                if total > MAX_WAV_BYTES:
                    raise ValueError("TTS stream exceeded maximum audio size")
                chunks.append(data)
        return b"".join(chunks)

    async def _gen_mp3_bounded() -> bytes:
        return await asyncio.wait_for(_gen_mp3(), timeout=TTS_TIMEOUT_SEC)

    tmp_dir: str | None = None
    try:
        try:
            mp3_bytes = asyncio.run(_gen_mp3_bounded())
        except RuntimeError:
            loop = asyncio.new_event_loop()
            try:
                mp3_bytes = loop.run_until_complete(_gen_mp3_bounded())
            finally:
                loop.close()

        if len(mp3_bytes) < 256:
            return None

        tmp_dir = tempfile.mkdtemp(prefix="kagit_tts_")
        mp3_path = os.path.join(tmp_dir, "voice.mp3")
        wav_path = os.path.join(tmp_dir, "voice.wav")
        with open(mp3_path, "wb") as f:
            f.write(mp3_bytes)
        proc = subprocess.run(
            [
                ffmpeg,
                "-nostdin",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-protocol_whitelist",
                "file,pipe",
                "-i",
                mp3_path,
                "-ac",
                "1",
                "-ar",
                "24000",
                "-t",
                "60",
                wav_path,
            ],
            shell=False,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=TTS_TIMEOUT_SEC,
        )
        if proc.returncode != 0 or not os.path.isfile(wav_path):
            return None
        with open(wav_path, "rb") as f:
            wav_raw = validate_wav_audio_bytes(f.read())
        return wav_raw, f"neural-tts ({neural_voice})"
    except Exception:
        return None
    finally:
        if tmp_dir is not None:
            shutil.rmtree(tmp_dir, ignore_errors=True)


def _fallback_formant_wav(text: str, base_pitch_hz: float = 195.0) -> bytes:
    """Deterministic syllable-formant WAV fallback if completely offline."""
    sr = 24000
    pitch_center = (
        float(base_pitch_hz)
        if isinstance(base_pitch_hz, (int, float)) and math.isfinite(base_pitch_hz)
        else 195.0
    )
    pitch_center = max(75.0, min(360.0, pitch_center))
    safe_in = _CONTROL_CHARS_RE.sub("", text if isinstance(text, str) else "")
    clean = [
        ch.lower()
        for ch in safe_in.strip()[:MAX_SPOKEN_CHARS]
        if ch.isalnum() or ch in " .,!?;:"
    ]
    if not clean or not any(ch.isalnum() for ch in clean):
        clean = list("merhaba")
    syl_dur = 0.048
    n_syl = int(sr * syl_dur)
    samples: list[int] = []
    max_total_samples = int(sr * 60)  # Cap safely inside MAX_WAV_BYTES
    for idx, ch in enumerate(clean):
        if len(samples) >= max_total_samples:
            break
        if ch == " ":
            samples.extend([0] * (n_syl // 2))
            continue
        if ch in ".,!?;:":
            samples.extend([0] * (n_syl * 3))
            continue
        if ch in "aâ":
            f1, f2, amp = 740.0, 1240.0, 0.55
        elif ch in "eiıî":
            f1, f2, amp = 460.0, 2250.0, 0.48
        elif ch in "oö":
            f1, f2, amp = 430.0, 820.0, 0.52
        elif ch in "uü":
            f1, f2, amp = 320.0, 680.0, 0.46
        elif ch in "fvszşçh":
            f1, f2, amp = 3400.0, 4200.0, 0.28
        else:
            f1, f2, amp = 580.0, 1480.0, 0.34
        base_pitch = pitch_center + 18.0 * math.sin(idx * 0.6)
        for i in range(n_syl):
            t = i / sr
            env = math.sin(math.pi * i / max(1, n_syl))
            sig = (
                0.45 * math.sin(2 * math.pi * base_pitch * t)
                + 0.35 * math.sin(2 * math.pi * f1 * t)
                + 0.20 * math.sin(2 * math.pi * f2 * t)
            ) * amp * env
            if not math.isfinite(sig):
                sig = 0.0
            samples.append(int(max(-1.0, min(1.0, sig)) * 30000))
    raw = struct.pack("<" + "h" * len(samples), *samples)
    return _wrap_pcm16_to_wav(raw, sr)


def synthesize_character_voice(
    text: str,
    emotion: str = "neutral",
    voice_name: str = "Puck",
    *,
    pitch_scale: float = 1.0,
    time_scale: float = 1.0,
) -> tuple[bytes, str]:
    """Synthesizes real character speech WAV audio (Gemini TTS -> Edge Neural TTS -> Piper VITS -> Offline Fallback)."""
    validated_text = sanitize_tts_text(text)
    spoken_text = validated_text[:MAX_SPOKEN_CHARS]

    raw_voice = voice_name.strip() if isinstance(voice_name, str) else ""
    if raw_voice in PIPER_VITS_VOICE_ROSTER:
        piper_spec = get_piper_voice_spec(raw_voice, spoken_text)
        chosen_voice = _PIPER_TO_PRESET_MAP.get(raw_voice, "Puck")
    elif raw_voice in VOICE_PRESETS:
        chosen_voice = raw_voice
        piper_spec = get_piper_voice_spec(chosen_voice, spoken_text)
    else:
        chosen_voice = "Puck"
        piper_spec = get_piper_voice_spec(chosen_voice, spoken_text)
    gemini_voice = _GEMINI_VOICE_MAP.get(chosen_voice, chosen_voice)
    direction = EMOTION_DIRECTIONS.get(emotion, EMOTION_DIRECTIONS["neutral"])
    api_key = os.getenv("GEMINI_API_KEY", "").strip()

    def _maybe_prosody(wav_bytes: bytes, engine_label: str) -> tuple[bytes, str]:
        if abs(float(pitch_scale) - 1.0) >= 1e-4 or abs(float(time_scale) - 1.0) >= 1e-4:
            return apply_wav_prosody(wav_bytes, pitch_scale=pitch_scale, time_scale=time_scale), engine_label
        return wav_bytes, engine_label

    # Tier 1: Gemini 3.8 Flash TTS (when key has active credits, strictly bounded to 15.0s)
    if api_key:
        try:
            from google import genai  # type: ignore
            from google.genai import types  # type: ignore

            prompt = (
                f"Speak the following animated movie dialogue line in a {direction}. "
                f"Speak ONLY the dialogue itself, naturally and expressively:\n{spoken_text}"
            )

            def _call_gemini_tts() -> object:
                try:
                    client = genai.Client(
                        api_key=api_key,
                        http_options={"timeout": int(TTS_TIMEOUT_SEC * 1000)},
                    )
                except TypeError:
                    client = genai.Client(api_key=api_key)
                return client.models.generate_content(
                    model="gemini-3.8-flash-tts",
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_modalities=["AUDIO"],
                        speech_config=types.SpeechConfig(
                            voice_config=types.VoiceConfig(
                                prebuilt_voice_config=types.PrebuiltVoiceConfig(
                                    voice_name=gemini_voice
                                )
                            )
                        ),
                    ),
                )

            pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            fut = pool.submit(_call_gemini_tts)
            try:
                resp = fut.result(timeout=TTS_TIMEOUT_SEC)
            finally:
                pool.shutdown(wait=False, cancel_futures=True)

            for part in getattr(resp, "parts", None) or []:
                if part.inline_data and part.inline_data.data:
                    wav_bytes = _wrap_pcm16_to_wav(part.inline_data.data, sample_rate=24000)
                    return _maybe_prosody(wav_bytes, f"gemini-3.8-flash-tts ({chosen_voice})")
        except Exception:
            pass

    # Tier 2: Free Broadcast-Quality Human Turkish / English Neural TTS (edge-tts + FFmpeg WAV!)
    neural = _synthesize_edge_neural_wav(spoken_text, emotion, chosen_voice)
    if neural is not None:
        return _maybe_prosody(neural[0], neural[1])

    # Tier 2.5: Local Piper VITS ONNX Neural TTS + TD-PSOLA prosody
    piper_res = _synthesize_piper_vits_wav(
        spoken_text, emotion, str(piper_spec["voice_id"]), piper_spec=piper_spec
    )
    if piper_res is not None:
        return _maybe_prosody(piper_res[0], piper_res[1])

    # Tier 3: Deterministic Offline Formant Fallback
    fallback_pitch = float(piper_spec.get("base_pitch_hz", 195.0) or 195.0)
    return _maybe_prosody(
        _fallback_formant_wav(spoken_text, base_pitch_hz=fallback_pitch),
        f"local-formant-tts ({chosen_voice})",
    )
