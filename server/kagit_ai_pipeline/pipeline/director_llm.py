"""
AI Film Director (Natural-Language Script -> Deterministic Multi-Shot FilmGraph IR):
- Uses official google-genai SDK (Gemini 2.5 Flash structured JSON) when GEMINI_API_KEY is configured
- Enforces strict 15.0s external timeout, <= 4000 char prompt wall, and control-character sanitization
- Falls back cleanly to a deterministic Turkish/English Cinematographer when offline!
"""

from __future__ import annotations

import concurrent.futures
import json
import math
import os
import re
from typing import Any

LLM_TIMEOUT_SEC = 15.0
MAX_PROMPT_CHARS = 4000
MAX_STYLE_DNA_JSON_CHARS = 4096

# Strip ASCII C0/C1 control chars (except \n, \r, \t) and Unicode bidi override chars
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]")

_ALLOWED_SETS = {"rainy-alley", "golden-hill", "moonlit-forest"}
_ALLOWED_WEATHERS = {"rain", "wind-leaves", "fireflies", "snow", "none"}
_ALLOWED_FRAMINGS = {"wide", "medium", "closeup", "low-angle"}
_ALLOWED_ACTIONS = {
    "walk-tired",
    "walk-hero",
    "run",
    "jump-joy",
    "kneel-pickup",
    "surprise",
    "wave",
    "talk-hero",
    "idle-breathe",
}
_ALLOWED_EMOTIONS = {"neutral", "tired", "surprised", "happy", "determined", "angry"}


def sanitize_director_prompt(prompt: str) -> str:
    """Validates prompt bounds (<= 4000 chars) and strips control/bidi injection characters."""
    if not isinstance(prompt, str):
        raise ValueError("Prompt must be a string")
    if len(prompt) > MAX_PROMPT_CHARS:
        raise ValueError(f"Prompt exceeds maximum length of {MAX_PROMPT_CHARS} characters")
    cleaned = _CONTROL_CHARS_RE.sub("", prompt).replace("\r\n", "\n").replace("\r", "\n").strip()
    if not cleaned:
        raise ValueError("Prompt must not be empty")
    return cleaned


def _sanitize_style_dna_for_prompt(style_dna: dict[str, Any] | None) -> str:
    if not isinstance(style_dna, dict):
        return "{}"
    safe_dict: dict[str, Any] = {}
    for k, v in list(style_dna.items())[:12]:
        if not isinstance(k, str) or len(k) > 40:
            continue
        clean_k = _CONTROL_CHARS_RE.sub("", k).strip()
        if isinstance(v, str):
            safe_dict[clean_k] = _CONTROL_CHARS_RE.sub("", v)[:120]
        elif isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
            safe_dict[clean_k] = round(float(v), 4)
        elif isinstance(v, list):
            safe_dict[clean_k] = [
                _CONTROL_CHARS_RE.sub("", item)[:32]
                for item in v[:8]
                if isinstance(item, str)
            ]
    encoded = json.dumps(safe_dict, ensure_ascii=False)
    return encoded[:MAX_STYLE_DNA_JSON_CHARS]


def _normalize_llm_film_response(parsed: Any) -> dict[str, Any] | None:
    if not isinstance(parsed, dict):
        return None
    raw_shots = parsed.get("shots")
    if not isinstance(raw_shots, list) or len(raw_shots) == 0:
        return None

    raw_world = parsed.get("world") if isinstance(parsed.get("world"), dict) else {}
    set_id = raw_world.get("setId") if raw_world.get("setId") in _ALLOWED_SETS else "rainy-alley"
    weather = raw_world.get("weather") if raw_world.get("weather") in _ALLOWED_WEATHERS else "rain"

    norm_shots: list[dict[str, Any]] = []
    for idx, shot in enumerate(raw_shots[:8]):
        if not isinstance(shot, dict):
            continue
        framing = shot.get("framing") if shot.get("framing") in _ALLOWED_FRAMINGS else "medium"
        action = shot.get("action") if shot.get("action") in _ALLOWED_ACTIONS else "idle-breathe"
        emotion = shot.get("emotion") if shot.get("emotion") in _ALLOWED_EMOTIONS else "neutral"
        raw_dur = shot.get("durationSec", 2.8)
        dur = 2.8
        if isinstance(raw_dur, (int, float)) and not isinstance(raw_dur, bool) and math.isfinite(float(raw_dur)):
            dur = max(1.0, min(10.0, float(raw_dur)))

        raw_title = shot.get("title")
        title = (
            _CONTROL_CHARS_RE.sub("", raw_title).strip()[:80]
            if isinstance(raw_title, str) and raw_title.strip()
            else f"Plan {idx + 1} · {framing.title()}"
        )
        raw_dlg = shot.get("dialogue")
        dialogue = _CONTROL_CHARS_RE.sub("", raw_dlg).strip()[:240] if isinstance(raw_dlg, str) else ""

        raw_lt = shot.get("lightningAtSec")
        lightning: float | None = None
        if isinstance(raw_lt, (int, float)) and not isinstance(raw_lt, bool) and math.isfinite(float(raw_lt)):
            if 0.0 <= float(raw_lt) <= dur:
                lightning = round(float(raw_lt), 2)

        norm_shots.append(
            {
                "title": title,
                "durationSec": dur,
                "framing": framing,
                "action": action,
                "emotion": emotion,
                "dialogue": dialogue,
                "lightningAtSec": lightning,
            }
        )

    if not norm_shots:
        return None

    return {
        "engine": "gemini-2.5-flash",
        "world": {"setId": set_id, "weather": weather},
        "shots": norm_shots,
    }


def _fallback_direct_script(prompt: str) -> dict[str, Any]:
    low = prompt.lower()
    set_id = "rainy-alley"
    weather = "rain"
    if re.search(r"orman|forest|moon|ay ışık|ateşböce", low):
        set_id, weather = "moonlit-forest", "fireflies"
    elif re.search(r"gün batım|sunset|tepe|hill|rüzgar|rüzgâr", low):
        set_id, weather = "golden-hill", "wind-leaves"

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", prompt.strip()) if len(s.strip()) > 4]
    beats = sentences[:4] if len(sentences) >= 2 else [prompt.strip()[:160], "Orta Plan", "Yakın Plan"]

    shots = []
    for idx, text in enumerate(beats):
        tlow = text.lower()
        framing = "wide" if idx == 0 else ("closeup" if idx == len(beats) - 1 else "medium")
        dlg_match = re.search(r"['\"“”«]([^'\"“”»]{2,90})['\"“”»]", text)
        dialogue = dlg_match.group(1).strip() if dlg_match else ""
        shots.append(
            {
                "title": f"Plan {idx + 1} · {framing.title()}",
                "durationSec": 3.2 if dialogue else 2.6,
                "framing": framing,
                "action": "talk-hero" if dialogue else ("walk-tired" if idx == 0 else "surprise"),
                "emotion": "happy" if re.search(r"gülümse|mutlu|happy|smile", tlow) else "neutral",
                "dialogue": dialogue,
                "lightningAtSec": 0.7 if re.search(r"şimşek|lightning|gök", tlow) else None,
            }
        )

    return {
        "engine": "deterministic-director",
        "world": {"setId": set_id, "weather": weather},
        "shots": shots,
    }


def direct_film_script(prompt: str, style_dna: dict[str, Any] | None = None) -> dict[str, Any]:
    """Compiles a movie description into structured multi-shot FilmGraph JSON."""
    clean_prompt = sanitize_director_prompt(prompt)
    dna_json = _sanitize_style_dna_for_prompt(style_dna)

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if api_key:
        try:
            from google import genai  # type: ignore

            sys_prompt = (
                "You are an animated film cinematographer for KÂĞIT 2.5D Studio. "
                "Convert the user's scene description into JSON with keys: "
                "world: {setId: 'rainy-alley'|'golden-hill'|'moonlit-forest', weather: 'rain'|'wind-leaves'|'fireflies'|'snow'|'none'}, "
                "shots: array of 2-4 shots, each with {title, durationSec (1.5..5.0), framing ('wide'|'medium'|'closeup'|'low-angle'), "
                "action ('walk-tired'|'walk-hero'|'run'|'jump-joy'|'kneel-pickup'|'surprise'|'wave'|'talk-hero'|'idle-breathe'), "
                "emotion ('neutral'|'tired'|'surprised'|'happy'|'determined'|'angry'), dialogue, lightningAtSec (number|null)}. "
                f"Character Style-DNA: {dna_json}. Return ONLY valid JSON."
            )

            def _call_llm() -> Any:
                try:
                    client = genai.Client(
                        api_key=api_key,
                        http_options={"timeout": int(LLM_TIMEOUT_SEC * 1000)},
                    )
                except TypeError:
                    client = genai.Client(api_key=api_key)
                return client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=[sys_prompt, clean_prompt],
                    config={"response_mime_type": "application/json"},
                )

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                resp = pool.submit(_call_llm).result(timeout=LLM_TIMEOUT_SEC)

            raw_text = (resp.text or "{}")[:65536]
            parsed = json.loads(raw_text)
            normalized = _normalize_llm_film_response(parsed)
            if normalized is not None:
                return normalized
        except Exception:
            pass

    return _fallback_direct_script(clean_prompt)
