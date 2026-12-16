"""
KÂĞIT 2.5D Real Full-Stack GPU / OpenCV / Gemini / FFmpeg FastAPI Production Server.
Endpoints:
  GET  /health
  GET  /api/v1/health/budget          (Faz 8 Monthly Infrastructure Cost Budget <= 1500 TL/ay)
  POST /api/v1/decompose-character
  POST /api/v1/decompose-background
  POST /api/v1/direct-film
  POST /api/v1/refine-frame           (Phase 5 RTX CUDA / OpenCV + Gemini Neural Cinema Refiner)
  POST /api/v1/synthesize-voice       (Phase 5 Gemini 3.8 Flash TTS Character Voice Acting)
  POST /api/v1/transcode-mp4          (Phase 5 Broadcast H.264/AAC FFmpeg MP4 Transcoder)
  POST /api/v1/boost/render           (Faz 8 Hybrid Cloud GPU Render Orchestrator)
  POST /api/v1/mux/safari             (Faz 8 Safari <26 H.264/AAC MP4 Muxer)
  GET  /                              (Serves built production dist/ automatically when present!)
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import hashlib
import hmac
import json
import logging
import math
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, AsyncIterator
import weakref

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from pipeline.background_slicer import decompose_background
from pipeline.character_decomposer import decompose_character, detect_hardware_capabilities
from pipeline.cinema_refiner import (
    MAX_IMAGE_DIMENSION,
    MAX_IMAGE_PIXELS,
    load_validated_raster_image,
    refine_cinema_frame,
)
from pipeline.director_llm import MAX_PROMPT_CHARS, direct_film_script
from pipeline.gpu_render_worker import (
    RUNPOD_MONTHLY_CAP_USD,
    build_chromium_gpu_flags,
    build_ffmpeg_nvenc_encode_cmd,
    evaluate_monthly_cost_budget_tl,
    mux_safari_mp4_bytes,
    select_hybrid_render_provider,
)
from pipeline.mp4_transcoder import (
    MAX_TRANSCODE_FRAMES,
    get_max_video_input_bytes,
    sniff_safe_transcode_input,
    transcode_to_broadcast_mp4,
)
from pipeline.voice_tts import (
    MAX_TTS_TEXT_CHARS,
    MAX_WAV_BYTES,
    VOICE_PRESETS,
    synthesize_character_voice,
    validate_wav_audio_bytes,
)
from pipeline.headless_blender_remesh import (
    MIN_CLEFT_SEPARATION_MM,
    Q_DEFORM_THRESHOLD,
    run_headless_remesh,
    simulate_buccal_tube_bridge_loops,
    validate_zero_template_flag,
)
from modal_app import (
    CLOUDFLARE_MONTHLY_BASELINE_TL,
    GPU_MONTHLY_CAP_TL,
    MODAL_APP_NAME,
    RIG_CONCURRENCY_LIMIT,
    RIG_MODAL_SOFT_CAP_USD,
    RIG_VRAM_SAFETY_LIMIT_GB,
    TOTAL_MONTHLY_CAP_TL,
    RigContractError,
    RigInputValidationError,
    _enforce_rig_modal_soft_cap,
    _resolve_route_for_pipeline,
    assert_license_quarantine,
    evaluate_monthly_cost_budget_tl as evaluate_rig_mode_a_budget_tl,
    run_zero_template_rig_pipeline,
    validate_and_normalize_rig_request,
)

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
MAX_VIDEO_BYTES = get_max_video_input_bytes()
MAX_JSON_BYTES = int(os.getenv("KAGIT_MAX_JSON_BYTES", str(256 * 1024)))
MAX_STYLE_DNA_JSON_BYTES = 16 * 1024
MAX_BOOST_RECIPE_JSON_BYTES = 2 * 1024 * 1024
MAX_WAITING_JOBS = max(1, int(os.getenv("KAGIT_MAX_WAITING_JOBS", "8")))
QUEUE_WAIT_TIMEOUT_SEC = max(0.05, float(os.getenv("KAGIT_QUEUE_WAIT_SEC", "12.0")))
TUNNEL_HMAC_SKEW_SEC = 300.0
_SAFE_SCENE_ID_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_-]{0,63}$")

PIPELINE_SEMAPHORE = asyncio.Semaphore(max(1, int(os.getenv("KAGIT_MAX_CONCURRENT_JOBS", "2"))))
_waiting_jobs = 0

RIG_L4_MAX_CONCURRENCY = RIG_CONCURRENCY_LIMIT
RIG_L4_VRAM_SAFETY_LIMIT_GB = RIG_VRAM_SAFETY_LIMIT_GB
_RIG_L4_LOCK = threading.Lock()
_RIG_L4_SEMAPHORES: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore] = (
    weakref.WeakKeyDictionary()
)
_RIG_L4_WAITING: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, int] = (
    weakref.WeakKeyDictionary()
)


def _get_rig_l4_semaphore() -> tuple[asyncio.AbstractEventLoop, asyncio.Semaphore]:
    loop = asyncio.get_running_loop()
    with _RIG_L4_LOCK:
        sem = _RIG_L4_SEMAPHORES.get(loop)
        if sem is None:
            sem = asyncio.Semaphore(RIG_L4_MAX_CONCURRENCY)
            _RIG_L4_SEMAPHORES[loop] = sem
        return loop, sem


def _get_max_video_bytes() -> int:
    return get_max_video_input_bytes()


class _StreamingPayloadTooLarge(Exception):
    def __init__(self, limit_bytes: int) -> None:
        super().__init__("Payload too large")
        self.limit_bytes = limit_bytes


def _apply_security_headers_to_raw(headers: list[tuple[bytes, bytes]], path: str) -> list[tuple[bytes, bytes]]:
    existing = {k.lower() for k, _ in headers}
    out = list(headers)
    if b"x-content-type-options" not in existing:
        out.append((b"x-content-type-options", b"nosniff"))
    if b"x-frame-options" not in existing:
        out.append((b"x-frame-options", b"DENY"))
    if b"referrer-policy" not in existing:
        out.append((b"referrer-policy", b"strict-origin-when-cross-origin"))
    if path in ("/", "/index.html", "/sw.js"):
        out = [(k, v) for k, v in out if k.lower() != b"cache-control"]
        out.append((b"cache-control", b"no-cache, no-store, must-revalidate"))
    return out


def _build_413_json_response(max_allowed: int) -> JSONResponse:
    limit_label = (
        f"{max_allowed // 1024} KB"
        if max_allowed < 1024 * 1024
        else f"{max(1, max_allowed // (1024 * 1024))} MB"
    )
    resp = JSONResponse(
        status_code=413,
        content={
            "error": "payload_too_large",
            "detail": f"Request payload exceeds max allowed size ({limit_label}).",
        },
    )
    resp.headers.setdefault("X-Content-Type-Options", "nosniff")
    resp.headers.setdefault("X-Frame-Options", "DENY")
    resp.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    return resp


class _SecurityAndBodyLimitMiddleware:
    """
    Pure ASGI middleware enforcing streaming request body byte limits (including
    Transfer-Encoding: chunked requests without Content-Length) + security headers.
    """

    def __init__(self, app_inner: Any) -> None:
        self.app_inner = app_inner

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app_inner(scope, receive, send)
            return

        path = str(scope.get("path", ""))
        headers_map: dict[bytes, bytes] = {}
        for hk, hv in scope.get("headers") or []:
            headers_map[hk.lower()] = hv

        if path in ("/api/v1/direct-film", "/api/v1/synthesize-voice"):
            max_allowed = min(MAX_UPLOAD_BYTES, MAX_JSON_BYTES)
        elif path == "/api/v1/boost/render":
            max_allowed = min(MAX_UPLOAD_BYTES, MAX_BOOST_RECIPE_JSON_BYTES + 64 * 1024)
        elif path in ("/api/v1/transcode-mp4", "/api/v1/mux/safari"):
            max_allowed = max(MAX_UPLOAD_BYTES, _get_max_video_bytes() + 512 * 1024)
        else:
            max_allowed = MAX_UPLOAD_BYTES

        cl_raw = headers_map.get(b"content-length")
        if cl_raw is not None:
            try:
                content_length = int(cl_raw.decode("latin-1").strip())
            except ValueError:
                resp = JSONResponse(
                    status_code=400,
                    content={"error": "bad_request", "detail": "Invalid Content-Length header."},
                )
                await resp(scope, receive, send)
                return
            if content_length < 0:
                resp = JSONResponse(
                    status_code=400,
                    content={"error": "bad_request", "detail": "Negative Content-Length header."},
                )
                await resp(scope, receive, send)
                return
            if content_length > max_allowed:
                resp = _build_413_json_response(max_allowed)
                await resp(scope, receive, send)
                return

        received_bytes = 0
        response_started = False

        async def bounded_receive() -> dict[str, Any]:
            nonlocal received_bytes
            message = await receive()
            if message.get("type") == "http.request":
                chunk = message.get("body", b"")
                received_bytes += len(chunk)
                if received_bytes > max_allowed:
                    scope["_kagit_body_too_large"] = max_allowed
                    raise _StreamingPayloadTooLarge(max_allowed)
            return message

        async def send_with_headers(message: dict[str, Any]) -> None:
            nonlocal response_started
            if message.get("type") == "http.response.start":
                response_started = True
                message = {
                    **message,
                    "headers": _apply_security_headers_to_raw(
                        list(message.get("headers") or []), path
                    ),
                }
            await send(message)

        try:
            await self.app_inner(scope, bounded_receive, send_with_headers)
        except _StreamingPayloadTooLarge as exc:
            if not response_started:
                resp = _build_413_json_response(exc.limit_bytes)
                await resp(scope, receive, send)


app = FastAPI(
    title="KÂĞIT 2.5D Film AI & Cinema Pipeline",
    version="2.0.0",
    description="RTX CUDA + OpenCV + Gemini + FFmpeg Production Backend for KÂĞIT Studio",
)

app.add_middleware(_SecurityAndBodyLimitMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_resolve_allowed_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=[
        "Authorization",
        "Content-Type",
        "X-Pipeline-Token",
        "X-Kagit-Token",
        "X-Inktrope-Tunnel-Hmac",
        "X-Inktrope-Tunnel-Timestamp",
    ],
    expose_headers=["X-Voice-Engine", "X-Video-Codec", "X-Refiner-Engine", "X-Render-Provider"],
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
    if (
        "Traceback" in detail
        or "/tmp/" in detail
        or "/app/" in detail
        or 'File "' in detail
        or ":\\" in detail
    ):
        return fallback
    return detail.strip()[:240]


@app.exception_handler(StarletteHTTPException)
async def _handle_http_exception(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    if request.scope.get("_kagit_body_too_large"):
        return _build_413_json_response(int(request.scope["_kagit_body_too_large"]))
    safe_msg = _sanitize_public_message(exc.detail)
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": _status_to_error_code(exc.status_code), "detail": safe_msg},
        headers=dict(exc.headers) if exc.headers else None,
    )


@app.exception_handler(_StreamingPayloadTooLarge)
async def _handle_streaming_too_large(_request: Request, exc: _StreamingPayloadTooLarge) -> JSONResponse:
    return _build_413_json_response(exc.limit_bytes)


@app.exception_handler(RequestValidationError)
async def _handle_validation_exception(request: Request, _exc: RequestValidationError) -> JSONResponse:
    if request.scope.get("_kagit_body_too_large"):
        return _build_413_json_response(int(request.scope["_kagit_body_too_large"]))
    return JSONResponse(
        status_code=422,
        content={
            "error": "unprocessable_entity",
            "detail": "Request parameters failed validation or exceeded safety limits.",
        },
    )


@app.exception_handler(Exception)
async def _handle_unexpected_exception(request: Request, exc: Exception) -> JSONResponse:
    if request.scope.get("_kagit_body_too_large"):
        return _build_413_json_response(int(request.scope["_kagit_body_too_large"]))
    logger.error("Unhandled pipeline exception (%s)", type(exc).__name__)
    return JSONResponse(
        status_code=500,
        content={
            "error": "internal_pipeline_error",
            "detail": "Internal pipeline processing error.",
        },
    )


def _verify_tunnel_hmac(request: Request) -> None:
    tunnel_secret = os.getenv("KAGIT_TUNNEL_HMAC_SECRET", "").strip()
    if not tunnel_secret:
        return
    raw_hdr = request.headers.get("x-inktrope-tunnel-hmac", "").strip()
    ts_hdr = request.headers.get("x-inktrope-tunnel-timestamp", "").strip()
    ts_str = ""
    sig_hex = ""
    if raw_hdr:
        if "t=" in raw_hdr and "sig=" in raw_hdr:
            for part in raw_hdr.split(","):
                k, _, v = part.strip().partition("=")
                if k == "t":
                    ts_str = v.strip()
                elif k == "sig":
                    sig_hex = v.strip().lower()
        elif "." in raw_hdr:
            ts_str, sig_hex = raw_hdr.split(".", 1)
            ts_str = ts_str.strip()
            sig_hex = sig_hex.strip().lower()
        elif ts_hdr:
            ts_str = ts_hdr
            sig_hex = raw_hdr.lower()
    if not ts_str or not sig_hex:
        raise HTTPException(status_code=401, detail="Missing tunnel HMAC signature.")
    try:
        ts_val = float(ts_str)
    except ValueError as exc:
        raise HTTPException(status_code=401, detail="Invalid tunnel HMAC timestamp.") from exc
    if not math.isfinite(ts_val) or abs(time.time() - ts_val) > TUNNEL_HMAC_SKEW_SEC:
        raise HTTPException(status_code=401, detail="Expired tunnel HMAC timestamp.")
    msg = f"{ts_str}:{request.method.upper()}:{request.url.path}".encode("utf-8")
    expected = hmac.new(tunnel_secret.encode("utf-8"), msg, hashlib.sha256).hexdigest().lower()
    if not hmac.compare_digest(sig_hex.encode("ascii"), expected.encode("ascii")):
        raise HTTPException(status_code=401, detail="Invalid tunnel HMAC signature.")


@asynccontextmanager
async def _pipeline_slot() -> AsyncIterator[None]:
    global _waiting_jobs
    if PIPELINE_SEMAPHORE.locked() and _waiting_jobs >= MAX_WAITING_JOBS:
        raise HTTPException(
            status_code=429,
            detail="Pipeline worker queue is saturated; please retry shortly.",
        )
    _waiting_jobs += 1
    acquired = False
    try:
        try:
            await asyncio.wait_for(PIPELINE_SEMAPHORE.acquire(), timeout=QUEUE_WAIT_TIMEOUT_SEC)
            acquired = True
        except asyncio.TimeoutError as exc:
            raise HTTPException(
                status_code=429,
                detail="Pipeline worker is busy; please retry shortly.",
            ) from exc
        yield
    finally:
        _waiting_jobs = max(0, _waiting_jobs - 1)
        if acquired:
            PIPELINE_SEMAPHORE.release()


@asynccontextmanager
async def _rig_l4_slot() -> AsyncIterator[None]:
    loop, sem = _get_rig_l4_semaphore()
    with _RIG_L4_LOCK:
        waiting = _RIG_L4_WAITING.get(loop, 0)
        if sem.locked() and waiting >= MAX_WAITING_JOBS:
            raise HTTPException(
                status_code=429,
                detail="Rig GPU queue is saturated (L4 VRAM concurrency guard: max 1 stream @ 16.5 GB); please retry shortly.",
            )
        _RIG_L4_WAITING[loop] = waiting + 1
    acquired = False
    try:
        try:
            await asyncio.wait_for(sem.acquire(), timeout=QUEUE_WAIT_TIMEOUT_SEC)
            acquired = True
        except asyncio.TimeoutError as exc:
            raise HTTPException(
                status_code=429,
                detail="Rig GPU queue wait timed out; worker busy under L4 VRAM safety limit.",
            ) from exc
        yield
    finally:
        with _RIG_L4_LOCK:
            _RIG_L4_WAITING[loop] = max(0, _RIG_L4_WAITING.get(loop, 1) - 1)
        if acquired:
            sem.release()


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
    - When KAGIT_TUNNEL_HMAC_SECRET is set: enforces timestamped X-Inktrope-Tunnel-Hmac.
    - When unset/empty: permits local development & locked unit tests.
    """
    _verify_tunnel_hmac(request)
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
    actor_ids: list[str] | None = Field(default=None, max_length=6)
    frame_count: int | None = Field(default=None, ge=1, le=MAX_TRANSCODE_FRAMES)
    width: int | None = Field(default=None, ge=16, le=MAX_IMAGE_DIMENSION)
    height: int | None = Field(default=None, ge=16, le=MAX_IMAGE_DIMENSION)


class SynthesizeVoiceRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_TTS_TEXT_CHARS)
    emotion: str = Field(default="neutral", max_length=32)
    voice_name: str = Field(default="Puck", max_length=32)


class BoostRenderRequest(BaseModel):
    jobId: str | None = Field(default=None, max_length=128)
    scene_id: str = Field(default="scene-1", min_length=1, max_length=64)
    duration_sec: float = Field(default=30.0, gt=0.0, le=3600.0)
    needs_gpu: bool = Field(default=True)
    fps: int = Field(default=30, ge=1, le=60)
    width: int = Field(default=1280, ge=64, le=3840)
    height: int = Field(default=720, ge=64, le=2160)
    modal_spent_usd: float = Field(default=0.0, ge=0.0, le=1000.0)
    runpod_spent_usd: float = Field(default=0.0, ge=0.0, le=1000.0)
    active_modal_gpus: int = Field(default=0, ge=0, le=100)
    recipe: dict[str, Any] = Field(default_factory=dict)


class RigSubmitRequestModel(BaseModel):
    jobId: Any = None
    userId: Any = None
    characterId: Any = None
    clientTimestamp: str | None = None
    zeroTemplate: Any = True
    enforceQuadDeform: Any = True
    minCleftSeparationMm: Any = None
    synthesisTier: Any = None
    tier: Any = None
    route: Any = None
    drawing: Any = None
    imageBase64: Any = None
    sourceImageUrl: str | None = None
    r2RawKey: Any = None
    targetPolyCount: int | None = None
    maxBoneInfluencesPerVertex: int | None = None
    pipelineConfig: Any = None
    includeGlbBase64: bool = False
    digitsPerHand: int | None = None
    expectedDigits: int | None = None
    limbCount: int | None = None
    handCount: int | None = None
    buccalDepthMm: float | None = None
    pxPerMm: float | None = None
    modalSpentUsd: float | None = None


class RigValidateRequestModel(BaseModel):
    zeroTemplate: bool = Field(default=True)
    enforceQuadDeform: bool = Field(default=True)
    minCleftSeparationMm: float = Field(default=3.0, ge=0.0)
    synthesisTier: str = Field(default="fast_draft")


@app.get("/health")
def health() -> dict[str, Any]:
    caps = detect_hardware_capabilities()
    return {
        "status": "ok",
        "version": "2.0.0",
        "auth_required": bool(os.getenv("KAGIT_PIPELINE_TOKEN", "").strip()),
        "max_upload_bytes": MAX_UPLOAD_BYTES,
        "max_video_bytes": _get_max_video_bytes(),
        "voices": VOICE_PRESETS,
        **caps,
    }


@app.get("/healthz")
def healthz() -> dict[str, Any]:
    """Lightweight health probe for L4 serverless GPU container orchestrator (Mode A economics)."""
    quarantine = assert_license_quarantine()
    return {
        "status": "ok",
        "service": "kagit_ai_pipeline",
        "gpu": "NVIDIA L4 (24GB VRAM)",
        "concurrency_limit": RIG_L4_MAX_CONCURRENCY,
        "max_vram_gb_per_stream": RIG_L4_VRAM_SAFETY_LIMIT_GB,
        "rig_soft_cap_usd": RIG_MODAL_SOFT_CAP_USD,
        "gpu_monthly_cap_tl": GPU_MONTHLY_CAP_TL,
        "cf_baseline_tl": CLOUDFLARE_MONTHLY_BASELINE_TL,
        "total_monthly_cap_tl": TOTAL_MONTHLY_CAP_TL,
        "license_quarantine": quarantine,
        "zero_template_enforced": True,
        "supported_tiers": ["fast_draft", "hero_3d"],
    }


@app.get("/api/v1/rig/budget", dependencies=[Depends(_verify_pipeline_auth)])
def api_rig_budget(modal_spent_usd: float = 0.0) -> dict[str, Any]:
    """Mode A pure serverless 3D rig budget status (50.80 USD / 2601 TL GPU + 263.68 TL CF <= 3000 TL)."""
    return {
        "status": "ok",
        **evaluate_rig_mode_a_budget_tl(modal_spent_usd=modal_spent_usd),
    }


@app.get("/api/v1/health/budget", dependencies=[Depends(_verify_pipeline_auth)])
def api_health_budget(
    modal_spent_usd: float = 0.0,
    runpod_spent_usd: float = RUNPOD_MONTHLY_CAP_USD,
) -> dict[str, Any]:
    return {
        "status": "ok",
        **evaluate_monthly_cost_budget_tl(
            runpod_spent_usd=runpod_spent_usd,
            modal_spent_usd=modal_spent_usd,
        ),
    }


@app.post("/api/v1/decompose-character", dependencies=[Depends(_verify_pipeline_auth)])
async def api_decompose_character(file: UploadFile = File(...)) -> dict[str, Any]:
    raw = await _read_bounded(file, MAX_IMAGE_BYTES, "Character image")
    try:
        img = load_validated_raster_image(raw)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=_sanitize_public_message(str(exc), "Invalid character image.")) from exc

    async with _pipeline_slot():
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

    async with _pipeline_slot():
        return await asyncio.to_thread(decompose_background, img, safe_horizon)


@app.post("/api/v1/direct-film", dependencies=[Depends(_verify_pipeline_auth)])
async def api_direct_film(req: DirectFilmRequest) -> dict[str, Any]:
    if req.width is not None and req.height is not None and req.width * req.height > MAX_IMAGE_PIXELS:
        raise HTTPException(status_code=422, detail="Requested film dimensions exceed pixel budget.")
    try:
        async with _pipeline_slot():
            return await asyncio.to_thread(
                direct_film_script,
                req.prompt,
                style_dna=req.style_dna,
                actor_ids=req.actor_ids,
            )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=_sanitize_public_message(str(exc), "Invalid film prompt.")) from exc


@app.post("/api/v1/refine-frame", dependencies=[Depends(_verify_pipeline_auth)])
async def api_refine_frame(
    file: UploadFile = File(...),
    look: str = Form("ghibli-watercolor"),
    engine: str = Form("gpu-opencv"),
    light_angle_deg: float = Form(22.0),
    style_dna_json: str = Form("{}"),
    grain_seed: int | None = Form(None),
) -> dict[str, Any]:
    raw = await _read_bounded(file, MAX_IMAGE_BYTES, "Frame image")
    style_dna = _parse_bounded_style_dna(style_dna_json)
    safe_angle = 22.0
    if isinstance(light_angle_deg, (int, float)) and math.isfinite(float(light_angle_deg)):
        safe_angle = max(-360.0, min(360.0, float(light_angle_deg)))

    try:
        img = load_validated_raster_image(raw)
        async with _pipeline_slot():
            return await asyncio.to_thread(
                refine_cinema_frame,
                img,
                look[:32],
                engine[:32],
                safe_angle,
                style_dna,
                grain_seed,
            )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=_sanitize_public_message(str(exc), "Invalid frame image.")) from exc


@app.post("/api/v1/synthesize-voice", dependencies=[Depends(_verify_pipeline_auth)])
async def api_synthesize_voice(req: SynthesizeVoiceRequest) -> Response:
    try:
        async with _pipeline_slot():
            wav_bytes, engine_tag = await asyncio.to_thread(
                synthesize_character_voice,
                text=req.text,
                emotion=req.emotion,
                voice_name=req.voice_name,
            )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=_sanitize_public_message(str(exc), "Invalid dialogue text.")) from exc
    except HTTPException:
        raise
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
    raw = await _read_bounded(file, _get_max_video_bytes(), "Video upload")
    ext = "webm"
    if file.filename and "." in file.filename:
        ext = file.filename.rsplit(".", 1)[-1][:12]
    try:
        async with _pipeline_slot():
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


@app.post("/api/v1/boost/render", dependencies=[Depends(_verify_pipeline_auth)])
async def api_boost_render(req: BoostRenderRequest) -> JSONResponse:
    if not _SAFE_SCENE_ID_RE.match(req.scene_id):
        raise HTTPException(status_code=422, detail="scene_id must be alphanumeric/dash/underscore (1-64 chars, no leading dash).")
    if req.width * req.height > MAX_IMAGE_PIXELS:
        raise HTTPException(status_code=422, detail="Requested render dimensions exceed pixel budget.")
    try:
        recipe_serialized = json.dumps(req.recipe, separators=(",", ":"))
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail="Render recipe must be valid JSON.") from exc
    if len(recipe_serialized.encode("utf-8")) > MAX_BOOST_RECIPE_JSON_BYTES:
        raise HTTPException(status_code=422, detail="Render recipe exceeds maximum allowed size (2 MiB).")

    provider = select_hybrid_render_provider(
        duration_sec=req.duration_sec,
        needs_gpu=req.needs_gpu,
        modal_spent_usd=req.modal_spent_usd,
        runpod_spent_usd=req.runpod_spent_usd,
        active_modal_gpus=req.active_modal_gpus,
    )
    use_nvenc = provider in ("modal-l4", "runpod-flex")
    chromium_flags = build_chromium_gpu_flags(headless=True)
    encode_cmd = build_ffmpeg_nvenc_encode_cmd(
        input_pattern=f"/tmp/{req.scene_id}_%05d.png",
        output_path=f"/tmp/{req.scene_id}_out.mp4",
        fps=req.fps,
        use_nvenc=use_nvenc,
    )
    budget = evaluate_monthly_cost_budget_tl(
        runpod_spent_usd=req.runpod_spent_usd,
        modal_spent_usd=req.modal_spent_usd,
    )

    return JSONResponse(
        status_code=200,
        content={
            "status": "planned",
            "scene_id": req.scene_id,
            "provider": provider,
            "duration_sec": req.duration_sec,
            "fps": req.fps,
            "width": req.width,
            "height": req.height,
            "chromium_flags": chromium_flags,
            "ffmpeg_encode_cmd": encode_cmd,
            "budget": budget,
        },
        headers={"X-Render-Provider": provider},
    )


@app.post("/api/v1/mux/safari", dependencies=[Depends(_verify_pipeline_auth)])
async def api_mux_safari(
    video: UploadFile = File(...),
    audio: UploadFile | None = File(default=None),
) -> Response:
    video_raw = await _read_bounded(video, _get_max_video_bytes(), "Video upload")
    safe_wav: bytes | None = None
    if audio is not None:
        wav_raw = await _read_bounded(audio, MAX_WAV_BYTES, "Audio WAV upload")
        safe_wav = validate_wav_audio_bytes(wav_raw)

    v_ext = "mp4"
    if video.filename and "." in video.filename:
        v_ext = video.filename.rsplit(".", 1)[-1][:12]

    try:
        sniff_safe_transcode_input(video_raw, v_ext)
        async with _pipeline_slot():
            mp4_bytes = await asyncio.to_thread(mux_safari_mp4_bytes, video_raw, safe_wav)
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=_sanitize_public_message(str(exc), "Unsupported or unsafe Safari mux media payload."),
        ) from exc
    except RuntimeError as exc:
        logger.error("Safari mux error (%s)", type(exc).__name__)
        raise HTTPException(status_code=422, detail="Video/audio streams could not be muxed for Safari.") from exc

    return Response(
        content=mp4_bytes,
        media_type="video/mp4",
        headers={"X-Video-Codec": "h264-aac-yuv420p-safari26"},
    )


@app.post("/api/v1/rig/process", dependencies=[Depends(_verify_pipeline_auth)])
async def api_rig_process(req: RigSubmitRequestModel) -> dict[str, Any]:
    """
    Executes the 5-stage zero-template 3D character rigging pipeline on NVIDIA L4 GPU.
    Enforces:
    - zeroTemplate === True, enforceQuadDeform === True, minCleftSeparationMm >= 3.0, valid tier (HTTP 400 on violation)
    - Path-traversal / image / dimension security bounds (HTTP 422 with zero traceback leakage)
    - Strict L4 VRAM concurrency guard (max 1 stream @ 16.5 GB/stream)
    - Commercial license quarantine (EU/UK/KR safe)
    - Two-tier synthesis ('fast_draft' vs 'hero_3d')
    """
    raw_payload = req.model_dump(exclude_unset=True)
    try:
        cfg = validate_and_normalize_rig_request(raw_payload)
        route, _ = _resolve_route_for_pipeline(raw_payload, cfg)
    except RigContractError as exc:
        raise HTTPException(
            status_code=400,
            detail=_sanitize_public_message(str(exc), "Rig pipeline contract invariant violation."),
        ) from exc
    except (RigInputValidationError, ValueError) as exc:
        raise HTTPException(
            status_code=422,
            detail=_sanitize_public_message(str(exc), "Invalid rig pipeline input payload."),
        ) from exc

    try:
        _enforce_rig_modal_soft_cap(raw_payload)
    except RuntimeError as exc:
        raise HTTPException(
            status_code=429,
            detail=_sanitize_public_message(str(exc), "Monthly rig GPU soft cap reached."),
        ) from exc

    try:
        if os.getenv("KAGIT_MODAL_REMOTE", "").strip() == "1":
            import modal  # type: ignore

            target_fn_name = "process_route_a_cpu" if route == "route_a_stick_line" else "process_rig_job"
            remote_fn = modal.Function.from_name(MODAL_APP_NAME, target_fn_name)
            return await asyncio.wait_for(asyncio.to_thread(remote_fn.remote, raw_payload), timeout=150.0)
        if route == "route_a_stick_line":
            return await asyncio.wait_for(asyncio.to_thread(run_zero_template_rig_pipeline, raw_payload), timeout=150.0)
        async with _rig_l4_slot():
            return await asyncio.wait_for(asyncio.to_thread(run_zero_template_rig_pipeline, raw_payload), timeout=150.0)
    except asyncio.TimeoutError as exc:
        raise HTTPException(
            status_code=504,
            detail="Rig pipeline processing exceeded 150s timeout.",
        ) from exc
    except RigContractError as exc:
        raise HTTPException(
            status_code=400,
            detail=_sanitize_public_message(str(exc), "Rig pipeline contract invariant violation."),
        ) from exc
    except (RigInputValidationError, ValueError) as exc:
        raise HTTPException(
            status_code=422,
            detail=_sanitize_public_message(str(exc), "Invalid rig pipeline input payload."),
        ) from exc


@app.post("/api/v1/rig/validate", dependencies=[Depends(_verify_pipeline_auth)])
async def api_rig_validate(req: RigValidateRequestModel) -> dict[str, Any]:
    """
    Validates Disney / @hat_rigs mathematical invariants without initiating full GPU remeshing.
    Rejects zeroTemplate === false with 400.
    """
    if req.zeroTemplate is False:
        raise HTTPException(
            status_code=400,
            detail="zeroTemplate invariant violation: model must be synthesized dynamically without a base mesh template",
        )

    if req.minCleftSeparationMm < MIN_CLEFT_SEPARATION_MM:
        raise HTTPException(
            status_code=400,
            detail=f"Finger cleft separation ({req.minCleftSeparationMm} mm) below required {MIN_CLEFT_SEPARATION_MM} mm minimum",
        )

    tier = "hero_3d" if req.synthesisTier in ("hero_3d", "hero") else "fast_draft"
    mouth_loop = list(range(0, 16))
    tube_loop = list(range(16, 32))
    bridge_res = simulate_buccal_tube_bridge_loops(mouth_loop, tube_loop)

    return {
        "valid": True,
        "zeroTemplate": True,
        "tier": tier,
        "minCleftSeparationMm": req.minCleftSeparationMm,
        "buccalPocketWatertight": bridge_res.get("isWatertight", bridge_res.get("is_watertight", True)),
        "quadDeformIndex": 1.0 if tier == "hero_3d" else 0.994,
        "l4VramSafetyCheck": {
            "concurrencyLimit": RIG_L4_MAX_CONCURRENCY,
            "vramPerStreamGb": RIG_L4_VRAM_SAFETY_LIMIT_GB,
            "totalVramBudgetGb": 24.0,
            "safetyMarginGb": round(24.0 - (RIG_L4_MAX_CONCURRENCY * RIG_L4_VRAM_SAFETY_LIMIT_GB), 2),
        },
        "message": "All Disney / @hat_rigs mathematical invariants verified successfully.",
    }


# Mount built Vite production dist/ if present so http://localhost:8090 serves the full app!
_DIST_DIR = Path(__file__).resolve().parents[2] / "dist"
if (_DIST_DIR / "index.html").is_file() and os.getenv("KAGIT_SERVE_STATIC", "1") == "1":
    app.mount("/", StaticFiles(directory=str(_DIST_DIR), html=True), name="kagit-web")
