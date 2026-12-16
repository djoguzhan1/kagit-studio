"""F2-06 Adversarial Security Tests for KÂĞIT 2.5D FastAPI Pipeline (`unittest`)."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import io
import json
import os
from pathlib import Path
import struct
import sys
import time
import unittest
import zlib
from unittest import mock

# Ensure server/kagit_ai_pipeline is on sys.path
PIPELINE_ROOT = Path(__file__).resolve().parents[1]
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

from PIL import Image

import app as pipeline_app
from pipeline.mp4_transcoder import sniff_safe_transcode_input, transcode_to_broadcast_mp4


def _make_valid_png_bytes(width: int = 48, height: int = 48) -> bytes:
    img = Image.new("RGBA", (width, height), (240, 235, 220, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_fake_png_ihdr_bomb(width: int = 20000, height: int = 20000) -> bytes:
    """Crafts a tiny PNG whose IHDR declares 20000x20000 (400 MP > MAX_IMAGE_PIXELS)."""
    sig = b"\x89PNG\r\n\x1a\n"
    ihdr_data = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    # Minimal 1-byte compressed stream + IEND so PIL parses IHDR immediately
    tiny_idat = zlib.compress(b"\x00\x00\x00\x00\x00")
    return sig + _chunk(b"IHDR", ihdr_data) + _chunk(b"IDAT", tiny_idat) + _chunk(b"IEND", b"")


def _build_multipart_body(
    fields: dict[str, str],
    file_field: str,
    filename: str,
    content_type: str,
    file_bytes: bytes,
) -> tuple[bytes, str]:
    boundary = "----KagitF206SecurityBoundary987654321"
    out = bytearray()
    for k, v in fields.items():
        out.extend(f"--{boundary}\r\n".encode())
        out.extend(f'Content-Disposition: form-data; name="{k}"\r\n\r\n'.encode())
        out.extend(f"{v}\r\n".encode())

    out.extend(f"--{boundary}\r\n".encode())
    out.extend(
        f'Content-Disposition: form-data; name="{file_field}"; filename="{filename}"\r\n'.encode()
    )
    out.extend(f"Content-Type: {content_type}\r\n\r\n".encode())
    out.extend(file_bytes)
    out.extend(f"\r\n--{boundary}--\r\n".encode())
    return bytes(out), f"multipart/form-data; boundary={boundary}"


async def _invoke_asgi(
    asgi_app,
    method: str,
    path: str,
    headers: dict[str, str] | None = None,
    body: bytes = b"",
) -> tuple[int, dict[str, str], bytes]:
    """Drives FastAPI ASGI app directly in-process without needing external sockets or httpx."""
    raw_headers = [(k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in (headers or {}).items()]
    if body and not any(k == b"content-length" for k, _ in raw_headers):
        raw_headers.append((b"content-length", str(len(body)).encode("latin-1")))

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method.upper(),
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": raw_headers,
        "client": ("127.0.0.1", 54321),
        "server": ("127.0.0.1", 8090),
    }

    sent_request = False
    response_complete = asyncio.Event()
    status_code = 500
    resp_headers: dict[str, str] = {}
    resp_chunks: list[bytes] = []

    async def receive():
        nonlocal sent_request
        if not sent_request:
            sent_request = True
            return {"type": "http.request", "body": body, "more_body": False}
        await response_complete.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        nonlocal status_code
        if message["type"] == "http.response.start":
            status_code = int(message["status"])
            for hk, hv in message.get("headers", []):
                resp_headers[hk.decode("latin-1").lower()] = hv.decode("latin-1")
        elif message["type"] == "http.response.body":
            resp_chunks.append(message.get("body", b""))
            if not message.get("more_body", False):
                response_complete.set()

    await asgi_app(scope, receive, send)
    return status_code, resp_headers, b"".join(resp_chunks)


def _request(
    method: str,
    path: str,
    headers: dict[str, str] | None = None,
    body: bytes = b"",
) -> tuple[int, dict[str, str], bytes]:
    return asyncio.run(_invoke_asgi(pipeline_app.app, method, path, headers=headers, body=body))


class TestF206FastApiPipelineSecurity(unittest.TestCase):
    def test_kagit_pipeline_token_enforces_401_on_missing_or_wrong_and_200_on_valid(self) -> None:
        secret = "f206_super_secret_pipeline_token_99"
        payload = json.dumps({"prompt": "Yağmurlu sokakta karakter yürür."}).encode("utf-8")

        with mock.patch.dict(os.environ, {"KAGIT_PIPELINE_TOKEN": secret}, clear=False):
            # 1. Missing token -> 401
            st_missing, _, body_missing = _request(
                "POST",
                "/api/v1/direct-film",
                headers={"Content-Type": "application/json"},
                body=payload,
            )
            self.assertEqual(st_missing, 401)
            self.assertNotIn(b"Traceback", body_missing)

            # 2. Wrong Bearer token -> 401
            st_wrong, _, body_wrong = _request(
                "POST",
                "/api/v1/direct-film",
                headers={
                    "Content-Type": "application/json",
                    "Authorization": "Bearer wrong_token_value",
                },
                body=payload,
            )
            self.assertEqual(st_wrong, 401)
            self.assertNotIn(b"Traceback", body_wrong)

            # 3. Wrong X-Pipeline-Token -> 401
            st_wrong_hdr, _, _ = _request(
                "POST",
                "/api/v1/direct-film",
                headers={
                    "Content-Type": "application/json",
                    "X-Pipeline-Token": "wrong_token_value",
                },
                body=payload,
            )
            self.assertEqual(st_wrong_hdr, 401)

            # 4. Correct Bearer token -> 200 OK
            st_ok, _, body_ok = _request(
                "POST",
                "/api/v1/direct-film",
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {secret}",
                },
                body=payload,
            )
            self.assertEqual(st_ok, 200)
            parsed = json.loads(body_ok.decode("utf-8"))
            self.assertIn("shots", parsed)

            # 5. Correct X-Pipeline-Token on multipart image upload -> 200 OK
            mp_body, mp_ct = _build_multipart_body(
                fields={"look": "ghibli-watercolor", "engine": "gpu-opencv", "light_angle_deg": "25"},
                file_field="file",
                filename="frame.png",
                content_type="image/png",
                file_bytes=_make_valid_png_bytes(48, 36),
            )
            st_refine_ok, _, _ = _request(
                "POST",
                "/api/v1/refine-frame",
                headers={"Content-Type": mp_ct, "X-Pipeline-Token": secret},
                body=mp_body,
            )
            self.assertEqual(st_refine_ok, 200)

    def test_zero_byte_svg_and_giant_pixel_bomb_return_4xx_without_traceback_leak(self) -> None:
        svg_xss = b'<svg xmlns="http://www.w3.org/2000/svg" onload="alert(1)"><rect width="10" height="10"/></svg>'
        pixel_bomb = _make_fake_png_ihdr_bomb(20000, 20000)

        adversarial_cases = [
            ("0B empty upload", "empty.png", "image/png", b""),
            ("SVG XSS disguised as PNG", "evil.png", "image/png", svg_xss),
            ("SVG explicit image/svg+xml", "vector.svg", "image/svg+xml", svg_xss),
            ("20000x20000 (400MP) IHDR pixel bomb", "bomb.png", "image/png", pixel_bomb),
        ]

        with mock.patch.dict(os.environ, {"KAGIT_PIPELINE_TOKEN": ""}, clear=False):
            for label, fname, ctype, raw_bytes in adversarial_cases:
                with self.subTest(case=label):
                    mp_body, mp_ct = _build_multipart_body(
                        fields={"horizon_y": "0.56"},
                        file_field="file",
                        filename=fname,
                        content_type=ctype,
                        file_bytes=raw_bytes,
                    )
                    status, _, resp_body = _request(
                        "POST",
                        "/api/v1/decompose-background",
                        headers={"Content-Type": mp_ct},
                        body=mp_body,
                    )
                    self.assertIn(status, (400, 413, 415, 422), f"{label} expected 4xx, got {status}")
                    text = resp_body.decode("utf-8", errors="replace")
                    self.assertNotIn("Traceback (most recent call last)", text)
                    self.assertNotIn('File "/', text)

    def test_mp4_transcoder_rejects_m3u8_playlists_ffconcat_text_and_remote_urls(self) -> None:
        hls_m3u8 = (
            b"#EXTM3U\n"
            b"#EXT-X-MEDIA-SEQUENCE:0\n"
            b"#EXTINF:10.0,\n"
            b"http://169.254.169.254/latest/meta-data/iam/security-credentials/\n"
        )
        ffconcat_payload = b"ffconcat version 1.0\nfile '/etc/passwd'\n"
        raw_remote_url = b"https://evil.example.com/stream.m3u8\n"
        plain_text = b"just plain ascii text pretending to be video"

        # 1. Direct unit validation on sniff_safe_transcode_input & transcode_to_broadcast_mp4
        for bad_bytes, ext in [
            (hls_m3u8, "m3u8"),
            (hls_m3u8, "webm"),
            (ffconcat_payload, "mp4"),
            (raw_remote_url, "mp4"),
            (plain_text, "webm"),
        ]:
            with self.assertRaises(ValueError):
                sniff_safe_transcode_input(bad_bytes, ext)
            with self.assertRaises(ValueError):
                transcode_to_broadcast_mp4(bad_bytes, input_ext=ext)

        # 2. End-to-end HTTP endpoint check on /api/v1/transcode-mp4 -> 4xx with zero traceback leak
        with mock.patch.dict(os.environ, {"KAGIT_PIPELINE_TOKEN": ""}, clear=False):
            for fname, payload, input_ext in [
                ("playlist.m3u8", hls_m3u8, "m3u8"),
                ("disguised.webm", hls_m3u8, "webm"),
                ("concat.mp4", ffconcat_payload, "mp4"),
                ("ssrf_url.mp4", raw_remote_url, "mp4"),
            ]:
                mp_body, mp_ct = _build_multipart_body(
                    fields={"input_ext": input_ext, "cinema_look": "none"},
                    file_field="file",
                    filename=fname,
                    content_type="video/webm",
                    file_bytes=payload,
                )
                status, _, resp_body = _request(
                    "POST",
                    "/api/v1/transcode-mp4",
                    headers={"Content-Type": mp_ct},
                    body=mp_body,
                )
                self.assertIn(status, (400, 415, 422))
                text = resp_body.decode("utf-8", errors="replace")
                self.assertNotIn("Traceback", text)

    def test_faz3_chunked_transfer_without_content_length_returns_413(self) -> None:
        async def _send_chunked_over_limit() -> tuple[int, bytes]:
            raw_headers = [
                (b"content-type", b"application/json"),
                (b"transfer-encoding", b"chunked"),
            ]
            scope = {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": "POST",
                "scheme": "http",
                "path": "/api/v1/direct-film",
                "raw_path": b"/api/v1/direct-film",
                "query_string": b"",
                "headers": raw_headers,
                "client": ("127.0.0.1", 54321),
                "server": ("127.0.0.1", 8090),
            }
            chunk_idx = 0
            chunks = [
                b'{"prompt":"' + b"A" * (140 * 1024),
                b"B" * (140 * 1024) + b'"}',
            ]
            status_code = 500
            resp_chunks: list[bytes] = []
            response_complete = asyncio.Event()

            async def receive():
                nonlocal chunk_idx
                if chunk_idx < len(chunks):
                    piece = chunks[chunk_idx]
                    chunk_idx += 1
                    return {
                        "type": "http.request",
                        "body": piece,
                        "more_body": chunk_idx < len(chunks),
                    }
                await response_complete.wait()
                return {"type": "http.disconnect"}

            async def send(message):
                nonlocal status_code
                if message["type"] == "http.response.start":
                    status_code = int(message["status"])
                elif message["type"] == "http.response.body":
                    resp_chunks.append(message.get("body", b""))
                    if not message.get("more_body", False):
                        response_complete.set()

            await pipeline_app.app(scope, receive, send)
            return status_code, b"".join(resp_chunks)

        with mock.patch.dict(os.environ, {"KAGIT_PIPELINE_TOKEN": ""}, clear=False):
            status, body = asyncio.run(_send_chunked_over_limit())
            self.assertEqual(status, 413)
            self.assertIn(b"payload_too_large", body)

    def test_faz3_tunnel_hmac_and_refine_frame_grain_seed(self) -> None:
        tunnel_secret = "inktrope_tunnel_hmac_secret_faz3"
        payload = json.dumps({"prompt": "Yağmurlu sokak."}).encode("utf-8")

        with mock.patch.dict(
            os.environ,
            {"KAGIT_PIPELINE_TOKEN": "", "KAGIT_TUNNEL_HMAC_SECRET": tunnel_secret},
            clear=False,
        ):
            # Missing HMAC -> 401
            st_no_hmac, _, _ = _request(
                "POST",
                "/api/v1/direct-film",
                headers={"Content-Type": "application/json"},
                body=payload,
            )
            self.assertEqual(st_no_hmac, 401)

            # Valid timestamped HMAC -> 200
            ts_str = str(int(time.time()))
            sig = hmac.new(
                tunnel_secret.encode("utf-8"),
                f"{ts_str}:POST:/api/v1/direct-film".encode("utf-8"),
                hashlib.sha256,
            ).hexdigest()
            st_ok, _, _ = _request(
                "POST",
                "/api/v1/direct-film",
                headers={
                    "Content-Type": "application/json",
                    "X-Inktrope-Tunnel-Hmac": f"t={ts_str},sig={sig}",
                },
                body=payload,
            )
            self.assertEqual(st_ok, 200)

        # grain_seed wired cleanly through /api/v1/refine-frame
        png_bytes = _make_valid_png_bytes(48, 36)
        with mock.patch.dict(os.environ, {"KAGIT_PIPELINE_TOKEN": "", "KAGIT_TUNNEL_HMAC_SECRET": ""}, clear=False):
            mp1, ct1 = _build_multipart_body(
                fields={"look": "noir-35mm", "engine": "gpu-opencv", "grain_seed": "101"},
                file_field="file",
                filename="frame.png",
                content_type="image/png",
                file_bytes=png_bytes,
            )
            mp2, ct2 = _build_multipart_body(
                fields={"look": "noir-35mm", "engine": "gpu-opencv", "grain_seed": "202"},
                file_field="file",
                filename="frame.png",
                content_type="image/png",
                file_bytes=png_bytes,
            )
            s1, _, b1 = _request("POST", "/api/v1/refine-frame", headers={"Content-Type": ct1}, body=mp1)
            s2, _, b2 = _request("POST", "/api/v1/refine-frame", headers={"Content-Type": ct2}, body=mp2)
            self.assertEqual(s1, 200)
            self.assertEqual(s2, 200)
            self.assertNotEqual(
                json.loads(b1.decode("utf-8"))["refined_png_b64"],
                json.loads(b2.decode("utf-8"))["refined_png_b64"],
            )


if __name__ == "__main__":
    unittest.main()
