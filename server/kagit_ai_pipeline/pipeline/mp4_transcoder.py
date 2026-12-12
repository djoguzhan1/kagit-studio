"""
KÂĞIT Phase 5 — Real FFmpeg Broadcast H.264 / AAC MP4 Transcoder & Cinema Grade Filtergraph.
Converts browser MediaRecorder WebM/MP4 streams or validated raster frame sequences into universal,
iPhone/YouTube/Instagram-ready H.264 (yuv420p, faststart) + AAC 192k MP4 files using the host's
physical FFmpeg binary with strict SSRF / playlist-injection (`m3u8` / `concat`) isolation.
"""

from __future__ import annotations

import glob
import io
import os
import shutil
import struct
import subprocess
import tempfile
from typing import Sequence

from PIL import Image, UnidentifiedImageError

FFMPEG_TIMEOUT_SEC = 45
MAX_MP4_OUTPUT_BYTES = 100 * 1024 * 1024
MAX_VIDEO_BYTES_CEILING = 100 * 1024 * 1024


def get_max_video_input_bytes() -> int:
    try:
        val = int(os.getenv("KAGIT_MAX_VIDEO_BYTES", str(25 * 1024 * 1024)))
    except ValueError:
        val = 25 * 1024 * 1024
    return max(1024 * 1024, min(MAX_VIDEO_BYTES_CEILING, val))


MAX_VIDEO_INPUT_BYTES = get_max_video_input_bytes()
MAX_TRANSCODE_FRAMES = 600
MAX_FRAME_DIMENSION = 8192
MAX_FRAME_PIXELS = 25_000_000

Image.MAX_IMAGE_PIXELS = MAX_FRAME_PIXELS

ALLOWED_INPUT_EXTS = frozenset({"webm", "mp4", "mov", "png", "jpg", "jpeg", "webp"})
FORBIDDEN_PLAYLIST_EXTS = frozenset(
    {"m3u8", "m3u", "pls", "concat", "ffconcat", "txt", "svg", "xml", "html", "sdp", "mpd", "avi", "mkv"}
)
_FORBIDDEN_FTYP_BRANDS = frozenset(
    {b"heic", b"heix", b"hevc", b"hevx", b"avif", b"avis", b"mif1", b"msf1", b"qt  "}
)
_FORBIDDEN_TEXT_PREFIXES = (
    b"#extm3u",
    b"ffconcat",
    b"<svg",
    b"<?xml",
    b"<!doctype",
    b"<html",
    b"http://",
    b"https://",
    b"file://",
    b"concat:",
    b"subfile:",
    b"tcp://",
    b"udp://",
    b"rtmp://",
)

FFMPEG_LOOK_FILTERS = {
    # Canonical TS CinemaLookId keys (src/types/film.ts)
    "natural": "",
    "watercolor": "eq=contrast=1.05:saturation=1.14:brightness=0.02,unsharp=3:3:0.55:3:3:0.0,vignette=PI/6",
    "cinema-35mm": "eq=contrast=1.18:saturation=0.86:gamma=0.94,vignette=PI/4.5,noise=alls=8:allf=t+u",
    "vibrant-anime": "eq=contrast=1.12:saturation=1.22:brightness=0.01,unsharp=3:3:0.85:3:3:0.0",
    "vintage-ink": "eq=contrast=1.10:saturation=0.78:gamma=0.96,unsharp=5:5:0.7:5:5:0.0,vignette=PI/5.2",
    # Legacy pipeline aliases
    "none": "",
    "ghibli-watercolor": "eq=contrast=1.05:saturation=1.14:brightness=0.02,unsharp=3:3:0.55:3:3:0.0,vignette=PI/6",
    "klaus-3d-cel": "eq=contrast=1.10:saturation=1.10:gamma=0.97,unsharp=5:5:0.7:5:5:0.0,vignette=PI/5.5",
    "anime-makoto": "eq=contrast=1.12:saturation=1.22:brightness=0.01,unsharp=3:3:0.85:3:3:0.0",
    "noir-35mm": "eq=contrast=1.18:saturation=0.86:gamma=0.94,vignette=PI/4.5,noise=alls=8:allf=t+u",
}


def find_ffmpeg_binary() -> str | None:
    found = shutil.which("ffmpeg")
    if found:
        return found
    winget_glob = os.path.expandvars(
        r"%LOCALAPPDATA%\Microsoft\WinGet\Packages\*FFmpeg*\*\bin\ffmpeg.exe"
    )
    matches = glob.glob(winget_glob)
    return matches[0] if matches else None


def _assert_not_playlist_or_ssrf_payload(raw: bytes) -> None:
    head = raw[:512].lstrip(b"\xef\xbb\xbf \t\r\n").lower()
    for prefix in _FORBIDDEN_TEXT_PREFIXES:
        if head.startswith(prefix) or prefix in head[:256]:
            raise ValueError("Playlist, concat, SVG/XML, or remote URL payloads are strictly forbidden")


def _verify_pil_raster_bounds(raw: bytes, expected_formats: tuple[str, ...]) -> None:
    Image.MAX_IMAGE_PIXELS = MAX_FRAME_PIXELS
    try:
        probe = Image.open(io.BytesIO(raw))
        fmt = (probe.format or "").upper()
        if fmt not in expected_formats:
            raise ValueError(f"Unexpected decoded raster container format: {fmt}")
        w, h = probe.size
        if w < 1 or h < 1 or w > MAX_FRAME_DIMENSION or h > MAX_FRAME_DIMENSION:
            raise ValueError("Frame dimensions exceed safety limits")
        if w * h > MAX_FRAME_PIXELS:
            raise ValueError("Frame pixel count exceeds safety budget")
        probe.verify()
    except ValueError:
        raise
    except (Image.DecompressionBombError, UnidentifiedImageError, OSError, SyntaxError, OverflowError) as exc:
        raise ValueError("Corrupt or unsafe raster frame image") from exc


def validate_frame_image_bytes(frame_bytes: bytes) -> str:
    """
    Strictly verifies that a frame is a genuine PNG, JPEG, or WebP raster image via magic bytes FIRST
    (VETO-S2-07), preserving legitimate Adobe XMP APP1/iTXt metadata (`http://ns.adobe.com/xap/1.0/`,
    `<?xml`) while rejecting SVG, HTML, m3u8, and ffconcat text payloads.
    """
    if not isinstance(frame_bytes, (bytes, bytearray)) or len(frame_bytes) < 16:
        raise ValueError("Frame image bytes are empty or truncated")
    raw = bytes(frame_bytes)
    max_input_bytes = get_max_video_input_bytes()
    if len(raw) > max_input_bytes:
        raise ValueError("Frame image exceeds maximum byte size")

    # 1. Check binary raster magic signatures FIRST (never reject XMP metadata inside valid images)
    if raw[:8] == b"\x89PNG\r\n\x1a\n":
        if len(raw) < 24 or raw[12:16] != b"IHDR":
            raise ValueError("Malformed PNG header")
        w, h = struct.unpack(">II", raw[16:24])
        if w < 1 or h < 1 or w > MAX_FRAME_DIMENSION or h > MAX_FRAME_DIMENSION or w * h > MAX_FRAME_PIXELS:
            raise ValueError("PNG frame dimensions exceed safety limits")
        _verify_pil_raster_bounds(raw, ("PNG",))
        return "png"

    if raw[:3] == b"\xff\xd8\xff":
        _verify_pil_raster_bounds(raw, ("JPEG", "MPO"))
        return "jpg"

    if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        _verify_pil_raster_bounds(raw, ("WEBP",))
        return "webp"

    # 2. Not a genuine PNG/JPEG/WebP binary signature -> reject playlist/SVG/SSRF payloads immediately
    _assert_not_playlist_or_ssrf_payload(raw)
    raise ValueError("Frame magic bytes must be genuine PNG, JPEG, or WebP")


def _is_valid_isobmff_mp4_header(raw: bytes) -> bool:
    if len(raw) < 32:
        return False
    box_type = raw[4:8]
    if box_type not in (b"ftyp", b"moov", b"mdat", b"wide", b"free"):
        return False
    box_size = struct.unpack(">I", raw[:4])[0]
    if box_size != 0 and box_size != 1 and (box_size < 8 or box_size > len(raw)):
        return False
    if box_type == b"ftyp":
        if box_size < 12:
            return False
        major_brand = raw[8:12]
        if major_brand in _FORBIDDEN_FTYP_BRANDS:
            raise ValueError("Unsupported ISO BMFF brand (HEIC/AVIF/QuickTime)")
    return True


def sniff_safe_transcode_input(input_bytes: bytes, input_ext: str = "webm") -> str:
    """
    Validates binary container magic bytes FIRST (VETO-S2-07) so Adobe XMP JPEG/PNG/WebP uploads
    pass cleanly, while m3u8 / ffconcat / SVG / remote-URL SSRF payloads are rejected.
    """
    if not isinstance(input_bytes, (bytes, bytearray)) or len(input_bytes) < 16:
        raise ValueError("Media input is empty or truncated")
    raw = bytes(input_bytes)
    max_input_bytes = get_max_video_input_bytes()
    if len(raw) > max_input_bytes:
        raise ValueError(f"Media input exceeds maximum allowed size ({max_input_bytes // (1024 * 1024)} MB)")

    clean_ext = "".join(ch for ch in (input_ext or "").strip().lower().lstrip(".") if ch.isalnum()) or "webm"
    if clean_ext in FORBIDDEN_PLAYLIST_EXTS or clean_ext not in ALLOWED_INPUT_EXTS:
        raise ValueError(f"Unsupported or forbidden media input extension: {clean_ext}")

    # 1. Raster single-frame inputs (PNG / JPEG / WebP checked by binary magic bytes FIRST)
    if raw[:8] == b"\x89PNG\r\n\x1a\n" or raw[:3] == b"\xff\xd8\xff" or (
        len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP"
    ):
        return validate_frame_image_bytes(raw)

    # 2. WebM / Matroska EBML binary header (1A 45 DF A3)
    if len(raw) >= 32 and raw[:4] == b"\x1a\x45\xdf\xa3":
        return "webm"

    # 3. ISO BMFF MP4 container box header (excluding HEIC/AVIF/qt  )
    if _is_valid_isobmff_mp4_header(raw):
        return "mp4"

    # 4. Non-matching header -> run explicit SSRF/playlist/markup check for clear diagnostics and reject
    _assert_not_playlist_or_ssrf_payload(raw)
    raise ValueError("Media magic bytes do not match a valid WebM/MP4 video or PNG/JPEG/WebP frame")


def _run_hardened_ffmpeg(cmd: list[str], out_path: str) -> bytes:
    try:
        proc = subprocess.run(
            cmd,
            shell=False,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=FFMPEG_TIMEOUT_SEC,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("FFmpeg transcode timed out after 45s limit") from exc

    if proc.returncode != 0 or not os.path.isfile(out_path):
        raise RuntimeError("FFmpeg transcode failed on input media")

    out_size = os.path.getsize(out_path)
    if out_size <= 0 or out_size > MAX_MP4_OUTPUT_BYTES:
        raise RuntimeError("FFmpeg output size invalid or exceeded safety ceiling")

    with open(out_path, "rb") as f:
        return f.read()


def transcode_frames_to_mp4(
    frames: Sequence[bytes],
    fps: int = 24,
    cinema_look: str = "none",
) -> bytes:
    """Transcodes a sequence of magic-byte-verified PNG/JPEG/WebP frames into H.264 MP4."""
    if not frames or len(frames) == 0:
        raise ValueError("At least 1 frame is required")
    if len(frames) > MAX_TRANSCODE_FRAMES:
        raise ValueError(f"Frame count ({len(frames)}) exceeds maximum allowed ({MAX_TRANSCODE_FRAMES})")

    ffmpeg = find_ffmpeg_binary()
    if not ffmpeg:
        raise RuntimeError("FFmpeg binary not found on host system")

    safe_fps = max(1, min(60, int(fps) if isinstance(fps, (int, float)) else 24))
    vf = FFMPEG_LOOK_FILTERS.get(cinema_look, "")
    scale_fix = "scale=trunc(iw/2)*2:trunc(ih/2)*2"
    vf_chain = f"{scale_fix},{vf}" if vf else scale_fix

    first_ext = validate_frame_image_bytes(frames[0])
    tmp_dir = tempfile.mkdtemp(prefix="kagit_frames_")
    try:
        for idx, frame_raw in enumerate(frames):
            ext = validate_frame_image_bytes(frame_raw)
            if ext != first_ext:
                raise ValueError("All frames in sequence must share the same image format")
            frame_path = os.path.join(tmp_dir, f"frame_{idx:05d}.{first_ext}")
            with open(frame_path, "wb") as f:
                f.write(frame_raw)

        pattern_path = os.path.join(tmp_dir, f"frame_%05d.{first_ext}")
        out_path = os.path.join(tmp_dir, "output.mp4")
        cmd = [
            ffmpeg,
            "-nostdin",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-protocol_whitelist",
            "file,pipe",
            "-framerate",
            str(safe_fps),
            "-i",
            pattern_path,
            "-vf",
            vf_chain,
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-t",
            "240",
            out_path,
        ]
        return _run_hardened_ffmpeg(cmd, out_path)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def transcode_to_broadcast_mp4(
    input_bytes: bytes,
    input_ext: str = "webm",
    cinema_look: str = "none",
) -> bytes:
    """Transcodes validated video/frame bytes into universal broadcast-ready H.264 + AAC MP4."""
    canonical_ext = sniff_safe_transcode_input(input_bytes, input_ext=input_ext)

    ffmpeg = find_ffmpeg_binary()
    if not ffmpeg:
        raise RuntimeError("FFmpeg binary not found on host system")

    vf = FFMPEG_LOOK_FILTERS.get(cinema_look, "")
    scale_fix = "scale=trunc(iw/2)*2:trunc(ih/2)*2"
    vf_chain = f"{scale_fix},{vf}" if vf else scale_fix

    tmp_dir = tempfile.mkdtemp(prefix="kagit_mp4_")
    try:
        in_path = os.path.join(tmp_dir, f"input.{canonical_ext}")
        out_path = os.path.join(tmp_dir, "output.mp4")
        with open(in_path, "wb") as f:
            f.write(input_bytes)

        cmd = [
            ffmpeg,
            "-nostdin",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-protocol_whitelist",
            "file,pipe",
        ]
        if canonical_ext in ("png", "jpg", "webp"):
            cmd.extend(["-loop", "1", "-t", "1"])
        cmd.extend(
            [
                "-i",
                in_path,
                "-vf",
                vf_chain,
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-shortest",
                "-t",
                "240",
                out_path,
            ]
        )
        return _run_hardened_ffmpeg(cmd, out_path)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
