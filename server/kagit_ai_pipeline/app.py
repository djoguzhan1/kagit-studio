"""
KÂĞIT 2.5D Real Full-Stack GPU / OpenCV / Gemini / FFmpeg FastAPI Production Server.
Endpoints:
  GET  /health
  POST /api/v1/decompose-character
  POST /api/v1/decompose-background
  POST /api/v1/direct-film
  POST /api/v1/refine-frame          (Phase 5 RTX CUDA / OpenCV + Gemini Neural Cinema Refiner)
  POST /api/v1/synthesize-voice      (Phase 5 Gemini 3.8 Flash TTS Character Voice Acting)
  POST /api/v1/transcode-mp4         (Phase 5 Broadcast H.264/AAC FFmpeg MP4 Transcoder)
  GET  /                             (Serves built production dist/ automatically when present!)
"""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import math
import os
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field

from pipeline.background_slicer import decompose_background
from pipeline.character_decomposer import decompose_character, detect_hardware_capabilities
from pipeline.cinema_refiner import (
    MAX_IMAGE_DIMENSION,
    MAX_IMAGE_PIXELS,
    load_validated_raster_image,
    refine_cinema_frame,
)
from pipeline.director_llm import MAX_PROMPT_CHARS, direct_film_script
from pipeline.mp4_transcoder import MAX_TRANSCODE_FRAMES, transcode_to_broadcast_mp4
from pipeline.voice_tts import MAX_TTS_TEXT_CHARS, VOICE_PRESETS, synthesize_character_voice

logger = logging.getLogger("kagit.ai_pipeline")

# Ensure Pillow pixel-bomb ceiling stays locked globally across all endpoints
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS

DEFAULT_ALLOWED_ORIGINS = (
    "https://inktrope.com",
    "https://www.inktrope.com",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
    "http://localhost:8034",
    "http://127.0.0.1:8034",
    "http://localhost:8090",
    "http://127.0.0.1:8090",
)


def _resolve_allowed_origins() -> list[str]:
    raw = os.getenv("KAGIT_ALLOWED_ORIGINS", "")
    parsed = [
        origin.strip()
        for origin in raw.split(",")
        if origin.strip() and origin.strip() != "*"
    ]
    return parsed or list(DEFAULT_ALLOWED_ORIGINS)


MAX_UPLOAD_BYTES = int(os.getenv("KAGIT_MAX_UPLOAD_BYTES", str(25 * 1024 * 1024)))
MAX_IMAGE_BYTES = min(MAX_UPLOAD_BYTES, int(os.getenv("KAGIT_MAX_IMAGE_BYTES", str(25 * 1024 * 1024))))
MAX_VIDEO_BYTES = min(MAX_UPLOAD_BYTES, int(os.getenv("KAGIT_MAX_VIDEO_BYTES", str(25 * 1024 * 1024))))
MAX_JSON_BYTES = int(os.getenv("KAGIT_MAX_JSON_BYTES", str(256 * 1024)))
MAX_STYLE_DNA_JSON_BYTES = 16 * 1024

PIPELINE_SEMAPHORE = asyncio.Semaphore(max(1, int(os.getenv("KAGIT_MAX_CONCURRENT_JOBS", "2"))))

app = FastAPI(
    title="KÂĞIT 2.5D Film AI & Cinema Pipeline",
    version="2.0.0",
    description="RTX CUDA + OpenCV + Gemini + FFmpeg Production Backend for KÂĞIT Studio",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_resolve_allowed_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-Pipeline-Token", "X-Kagit-Token"],
    expose_headers=["X-Voice-Engine", "X-Video-Codec", "X-Refiner-Engine"],
)


def _status_to_error_code(status_code: int) -> str:
    return {
        400: "bad_request",
        401: "unauthorized",
        403: "forbidden",
        413: "payload_too_large",
        415: "unsupported_media_type",
        422: "unprocessable_entity",
        429: "rate_limited",
    }.get(status_code, "pipeline_error")


def _sanitize_public_message(detail: Any, fallback: str = "Request could not be processed.") -> str:
    if not isinstance(detail, str) or not detail.strip():
        return fallback
    # Never expose internal file paths or Python tracebacks
    if "Traceback" in detail or "/tmp/" in detail or "/app/" in detail or "File \"" in detail:
        return fallback
    return detail.strip()[:240]


@app.exception_handler(HTTPException)
async def _handle_http_exception(_request: Request, exc: HTTPException) -> JSONResponse:
    safe_msg = _sanitize_public_message(exc.detail)
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": _status_to_error_code(exc.status_code), "detail": safe_msg},
        headers=dict(exc.headers) if exc.headers else None,
    )


@app.exception_handler(RequestValidationError)
async def _handle_validation_exception(_request: Request, _exc: RequestValidationError) -> JSONResponse:
    return JSONResponse(
        status_code=422,
        content={
            "error": "unprocessable_entity",
            "detail": "Request parameters failed validation or exceeded safety limits.",
        },
    )


@app.exception_handler(Exception)
async def _handle_unexpected_exception(_request: Request, exc: Exception) -> JSONResponse:
    logger.error("Unhandled pipeline exception (%s)", type(exc).__name__)
    return JSONResponse(
        status_code=500,
        content={
            "error": "internal_pipeline_error",
            "detail": "Internal pipeline processing error.",
        },
    )


@app.middleware("http")
async def _request_size_and_security_headers(request: Request, call_next: Any) -> Response:
    content_length_hdr = request.headers.get("content-length")
    if content_length_hdr is not None:
        try:
            content_length = int(content_length_hdr.strip())
        except ValueError:
            return JSONResponse(
                status_code=400,
                content={"error": "bad_request", "detail": "Invalid Content-Length header."},
            )
        if content_length < 0:
            return JSONResponse(
                status_code=400,
                content={"error": "bad_request", "detail": "Negative Content-Length header."},
            )
        max_allowed = MAX_UPLOAD_BYTES
        if request.url.path in ("/api/v1/direct-film", "/api/v1/synthesize-voice"):
            max_allowed = min(MAX_UPLOAD_BYTES, MAX_JSON_BYTES)
        if content_length > max_allowed:
            return JSONResponse(
                status_code=413,
                content={
                    "error": "payload_too_large",
                    "detail": f"Request payload exceeds max allowed size ({MAX_UPLOAD_BYTES // (1024 * 1024)} MB).",
                },
            )

    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    if request.url.path in ("/", "/index.html", "/sw.js"):
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    return response


def _extract_request_token(request: Request) -> str:
    auth_hdr = request.headers.get("authorization", "").strip()
    if auth_hdr.lower().startswith("bearer "):
        return auth_hdr[7:].strip()
    pipeline_hdr = request.headers.get("x-pipeline-token", "").strip()
    if pipeline_hdr:
        return pipeline_hdr
    return request.headers.get("x-kagit-token", "").strip()


async def _verify_pipeline_auth(request: Request) -> None:
    """
    Backwards-compatible constant-time authentication:
    - When KAGIT_PIPELINE_TOKEN is set: enforces Bearer / X-Pipeline-Token with hmac.compare_digest.
    - When KAGIT_PIPELINE_TOKEN is unset/empty: permits local development & locked unit tests.
    """
    expected_token = os.getenv("KAGIT_PIPELINE_TOKEN", "").strip()
    if not expected_token:
        return
    provided_token = _extract_request_token(request)
    expected_bytes = expected_token.encode("utf-8")
    provided_bytes = provided_token.encode("utf-8")
    is_valid = bool(provided_token) and hmac.compare_digest(provided_bytes, expected_bytes)
    if not is_valid:
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing pipeline authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        )


async def _read_bounded(upload: UploadFile, max_bytes: int, label: str) -> bytes:
    chunks: list[bytes] = []
    total = 0
    chunk_size = 64 * 1024
    while True:
        piece = await upload.read(chunk_size)
        if not piece:
            break
        total += len(piece)
        if total > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"{label} exceeds max allowed size ({max_bytes // (1024 * 1024)} MB).",
            )
        chunks.append(piece)
    raw = b"".join(chunks)
    if len(raw) == 0:
        raise HTTPException(status_code=422, detail=f"{label} must not be empty (0 bytes).")
    return raw


def _parse_bounded_style_dna(style_dna_json: str) -> dict[str, Any]:
    if not style_dna_json or not isinstance(style_dna_json, str):
        return {}
    if len(style_dna_json) > MAX_STYLE_DNA_JSON_BYTES:
        raise HTTPException(status_code=422, detail="style_dna_json exceeds maximum allowed size.")
    try:
        parsed = json.loads(style_dna_json)
    except Exception:
        return {}
    return parsed if isinstance(parsed, dict) else {}


class DirectFilmRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=MAX_PROMPT_CHARS)
    style_dna: dict[str, Any] | None = None
    frame_count: int | None = Field(default=None, ge=1, le=MAX_TRANSCODE_FRAMES)
    width: int | None = Field(default=None, ge=16, le=MAX_IMAGE_DIMENSION)
    height: int | None = Field(default=None, ge=16, le=MAX_IMAGE_DIMENSION)


class SynthesizeVoiceRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_TTS_TEXT_CHARS)
    emotion: str = Field(default="neutral", max_length=32)
    voice_name: str = Field(default="Puck", max_length=32)


@app.get("/health")
def health() -> dict[str, Any]:
    caps = detect_hardware_capabilities()
    return {
        "status": "ok",
        "version": "2.0.0",
        "auth_required": bool(os.getenv("KAGIT_PIPELINE_TOKEN", "").strip()),
        "max_upload_bytes": MAX_UPLOAD_BYTES,
        "voices": VOICE_PRESETS,
        **caps,
    }


@app.post("/api/v1/decompose-character", dependencies=[Depends(_verify_pipeline_auth)])
async def api_decompose_character(file: UploadFile = File(...)) -> dict[str, Any]:
    raw = await _read_bounded(file, MAX_IMAGE_BYTES, "Character image")
    try:
        img = load_validated_raster_image(raw)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=_sanitize_public_message(str(exc), "Invalid character image.")) from exc

    async with PIPELINE_SEMAPHORE:
        return await asyncio.to_thread(decompose_character, img)


@app.post("/api/v1/decompose-background", dependencies=[Depends(_verify_pipeline_auth)])
async def api_decompose_background(
    file: UploadFile = File(...),
    horizon_y: float = Form(0.56),
) -> dict[str, Any]:
    raw = await _read_bounded(file, MAX_IMAGE_BYTES, "Background image")
    try:
        img = load_validated_raster_image(raw)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=_sanitize_public_message(str(exc), "Invalid background image.")) from exc

    safe_horizon = 0.56
    if isinstance(horizon_y, (int, float)) and math.isfinite(float(horizon_y)):
        safe_horizon = max(0.05, min(0.95, float(horizon_y)))

    async with PIPELINE_SEMAPHORE:
        return await asyncio.to_thread(decompose_background, img, safe_horizon)


@app.post("/api/v1/direct-film", dependencies=[Depends(_verify_pipeline_auth)])
def api_direct_film(req: DirectFilmRequest) -> dict[str, Any]:
    if req.width is not None and req.height is not None and req.width * req.height > MAX_IMAGE_PIXELS:
        raise HTTPException(status_code=422, detail="Requested film dimensions exceed pixel budget.")
    try:
        return direct_film_script(req.prompt, style_dna=req.style_dna)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=_sanitize_public_message(str(exc), "Invalid film prompt.")) from exc


@app.post("/api/v1/refine-frame", dependencies=[Depends(_verify_pipeline_auth)])
async def api_refine_frame(
    file: UploadFile = File(...),
    look: str = Form("ghibli-watercolor"),
    engine: str = Form("gpu-opencv"),
    light_angle_deg: float = Form(22.0),
    style_dna_json: str = Form("{}"),
) -> dict[str, Any]:
    raw = await _read_bounded(file, MAX_IMAGE_BYTES, "Frame image")
    style_dna = _parse_bounded_style_dna(style_dna_json)
    safe_angle = 22.0
    if isinstance(light_angle_deg, (int, float)) and math.isfinite(float(light_angle_deg)):
        safe_angle = max(-360.0, min(360.0, float(light_angle_deg)))

    try:
        img = load_validated_raster_image(raw)
        async with PIPELINE_SEMAPHORE:
            return await asyncio.to_thread(
                refine_cinema_frame,
                img,
                look[:32],
                engine[:32],
                safe_angle,
                style_dna,
            )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=_sanitize_public_message(str(exc), "Invalid frame image.")) from exc


@app.post("/api/v1/synthesize-voice", dependencies=[Depends(_verify_pipeline_auth)])
def api_synthesize_voice(req: SynthesizeVoiceRequest) -> Response:
    try:
        wav_bytes, engine_tag = synthesize_character_voice(
            text=req.text,
            emotion=req.emotion,
            voice_name=req.voice_name,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=_sanitize_public_message(str(exc), "Invalid dialogue text.")) from exc
    except Exception as exc:
        logger.error("TTS synthesis error (%s)", type(exc).__name__)
        raise HTTPException(status_code=500, detail="Voice synthesis failed safely.") from exc

    return Response(
        content=wav_bytes,
        media_type="audio/wav",
        headers={"X-Voice-Engine": engine_tag},
    )


@app.post("/api/v1/transcode-mp4", dependencies=[Depends(_verify_pipeline_auth)])
async def api_transcode_mp4(
    file: UploadFile = File(...),
    cinema_look: str = Form("none"),
    frame_count: int = Form(1),
) -> Response:
    if frame_count < 1 or frame_count > MAX_TRANSCODE_FRAMES:
        raise HTTPException(
            status_code=422,
            detail=f"frame_count must be between 1 and {MAX_TRANSCODE_FRAMES}.",
        )
    raw = await _read_bounded(file, MAX_VIDEO_BYTES, "Video upload")
    ext = "webm"
    if file.filename and "." in file.filename:
        ext = file.filename.rsplit(".", 1)[-1][:12]
    try:
        async with PIPELINE_SEMAPHORE:
            mp4_bytes = await asyncio.to_thread(
                transcode_to_broadcast_mp4,
                raw,
                ext,
                cinema_look[:32],
            )
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=_sanitize_public_message(str(exc), "Unsupported or unsafe video upload."),
        ) from exc
    except RuntimeError as exc:
        logger.error("FFmpeg transcode error (%s)", type(exc).__name__)
        raise HTTPException(status_code=422, detail="Video stream could not be transcoded.") from exc

    return Response(
        content=mp4_bytes,
        media_type="video/mp4",
        headers={"X-Video-Codec": "h264-aac-yuv420p"},
    )


# Mount built Vite production dist/ if present so http://localhost:8090 serves the full app!
_DIST_DIR = Path(__file__).resolve().parents[2] / "dist"
if (_DIST_DIR / "index.html").is_file() and os.getenv("KAGIT_SERVE_STATIC", "1") == "1":
    app.mount("/", StaticFiles(directory=str(_DIST_DIR), html=True), name="kagit-web")
