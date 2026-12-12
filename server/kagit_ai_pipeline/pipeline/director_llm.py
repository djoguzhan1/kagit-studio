"""
AI Film Director (Natural-Language Script -> Deterministic Multi-Shot FilmGraph IR + V4 DirectedScreenplayResponse):
- Uses official google-genai SDK (Gemini 2.5 Flash structured JSON) when GEMINI_API_KEY is configured
- Enforces strict 15.0s external timeout (with non-blocking ThreadPoolExecutor shutdown), <= 4000 char prompt wall,
  and control-character sanitization
- Supports all 8 canonical WorldSetIds, 12 ShotGrammarIds + legacy framing aliases, 8 transitions (incl. dip-to-black),
  and multi-actor `actorTracks` while preserving 100% backward compatibility with legacy `{ engine, world, shots }`.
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

_ALLOWED_SETS = {
    "rainy-alley",
    "golden-hill",
    "moonlit-forest",
    "cosmic-nebula",
    "concert-stage",
    "canyon-chase",
    "cozy-living-room",
    "school-hallway",
}

_SET_ALIASES = {
    "night-city": "rainy-alley",
    "rainy": "rainy-alley",
    "meadow": "golden-hill",
    "beach": "golden-hill",
    "forest": "moonlit-forest",
    "space": "cosmic-nebula",
    "cosmic": "cosmic-nebula",
    "stage": "concert-stage",
    "concert": "concert-stage",
    "canyon": "canyon-chase",
    "escape": "canyon-chase",
    "desk": "cozy-living-room",
    "living-room": "cozy-living-room",
    "cozy": "cozy-living-room",
    "school": "school-hallway",
    "hallway": "school-hallway",
}

_SET_TO_V4_SCENE = {
    "rainy-alley": "night-city",
    "golden-hill": "meadow",
    "moonlit-forest": "forest",
    "cosmic-nebula": "space",
    "concert-stage": "stage",
    "canyon-chase": "meadow",
    "cozy-living-room": "desk",
    "school-hallway": "desk",
}

_ALLOWED_WEATHERS = {"rain", "wind-leaves", "fireflies", "snow", "none"}

_SHOT_GRAMMAR_IDS = {
    "establishing-wide",
    "wide-master",
    "medium-two-shot",
    "medium-single",
    "over-shoulder",
    "closeup-face",
    "extreme-closeup",
    "low-angle-hero",
    "high-angle-vulnerable",
    "dutch-tilt-tension",
    "tracking-follow",
    "reaction-insert",
}

_LEGACY_FRAMINGS = {"wide", "medium", "closeup", "low-angle", "pan-follow", "close-up"}
_ALLOWED_FRAMINGS = _SHOT_GRAMMAR_IDS | _LEGACY_FRAMINGS

_ALLOWED_TRANSITIONS = {
    "cut",
    "dissolve",
    "dip-to-black",
    "wipe-left",
    "wipe-right",
    "iris-in",
    "iris-out",
    "whip-pan",
}

_ALLOWED_ACTIONS = {
    "walk-tired",
    "walk-hero",
    "walk-natural",
    "run",
    "sprint",
    "jump-joy",
    "kneel-pickup",
    "surprise",
    "wave",
    "wave-greet",
    "talk-hero",
    "talk-expressive",
    "idle-breathe",
}
_ALLOWED_EMOTIONS = {"neutral", "tired", "surprised", "happy", "determined", "angry", "excited", "sad"}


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


def _resolve_set_id(raw_set: Any) -> str:
    if isinstance(raw_set, str):
        low = raw_set.strip().lower()
        if low in _ALLOWED_SETS:
            return low
        if low in _SET_ALIASES:
            return _SET_ALIASES[low]
    return "rainy-alley"


def _resolve_legacy_camera(framing: str) -> str:
    if framing in ("closeup", "close-up", "closeup-face", "extreme-closeup", "reaction-insert"):
        return "closeup"
    if framing in ("low-angle", "low-angle-hero"):
        return "low-angle"
    if framing in ("wide", "establishing-wide", "wide-master"):
        return "wide"
    if framing in ("pan-follow", "tracking-follow"):
        return "pan-follow"
    return "medium"


def _normalize_actor_ids(actor_ids: list[str] | None) -> list[str]:
    if not isinstance(actor_ids, list) or len(actor_ids) == 0:
        return ["actor-1"]
    out: list[str] = []
    for raw_id in actor_ids[:6]:
        if isinstance(raw_id, str):
            clean = _CONTROL_CHARS_RE.sub("", raw_id).strip()[:40]
            if clean and clean not in out:
                out.append(clean)
    return out or ["actor-1"]


def _build_actor_tracks(
    raw_tracks: Any,
    cast_ids: list[str],
    action: str,
    emotion: str,
    dialogue: str,
) -> dict[str, dict[str, Any]]:
    tracks: dict[str, dict[str, Any]] = {}
    primary_id = cast_ids[0]
    raw_map: dict[str, dict[str, Any]] = {}
    if isinstance(raw_tracks, dict):
        for k, v in raw_tracks.items():
            if isinstance(k, str) and isinstance(v, dict):
                raw_map[k] = v
    elif isinstance(raw_tracks, list):
        for item in raw_tracks:
            if isinstance(item, dict) and isinstance(item.get("actorId"), str):
                raw_map[item["actorId"]] = item

    for idx, aid in enumerate(cast_ids):
        tr = raw_map.get(aid) or {}
        tr_action = tr.get("action") if tr.get("action") in _ALLOWED_ACTIONS else (action if aid == primary_id else "idle-breathe")
        tr_emotion = tr.get("emotion") if tr.get("emotion") in _ALLOWED_EMOTIONS else emotion
        sx = tr.get("startX", 0.28 + idx * 0.14)
        ex = tr.get("endX", sx + (0.14 if idx == 0 else -0.06))
        gy = tr.get("groundY", 0.79 + (idx % 3) * 0.03)
        yaw = tr.get("viewYawDeg", 0)
        start_x = round(max(0.12, min(0.88, float(sx))) if isinstance(sx, (int, float)) and math.isfinite(float(sx)) else 0.28, 3)
        end_x = round(max(0.12, min(0.88, float(ex))) if isinstance(ex, (int, float)) and math.isfinite(float(ex)) else start_x, 3)
        ground_y = round(max(0.68, min(0.90, float(gy))) if isinstance(gy, (int, float)) and math.isfinite(float(gy)) else 0.79, 3)
        view_yaw = round(max(-180.0, min(180.0, float(yaw))) if isinstance(yaw, (int, float)) and math.isfinite(float(yaw)) else 0.0, 1)

        raw_look_at = tr.get("lookAtActorId")
        look_at_id = (
            raw_look_at
            if isinstance(raw_look_at, str) and raw_look_at in cast_ids and raw_look_at != aid
            else None
        )
        raw_dlg = tr.get("dialogue")
        tr_dialogue = (
            _CONTROL_CHARS_RE.sub("", raw_dlg).strip()[:240]
            if isinstance(raw_dlg, str) and raw_dlg.strip()
            else (dialogue if aid == primary_id else "")
        )
        tracks[aid] = {
            "actorId": aid,
            "action": tr_action,
            "emotion": tr_emotion,
            "startX": start_x,
            "endX": end_x,
            "groundY": ground_y,
            "viewYawDeg": view_yaw,
            "lookAtActorId": look_at_id,
            "dialogue": tr_dialogue,
        }
    return tracks


def _normalize_llm_film_response(
    parsed: Any,
    actor_ids: list[str] | None = None,
) -> dict[str, Any] | None:
    if not isinstance(parsed, dict):
        return None
    raw_shots = parsed.get("shots")
    if not isinstance(raw_shots, list) or len(raw_shots) == 0:
        return None

    cast_ids = _normalize_actor_ids(actor_ids)
    primary_default = cast_ids[0]

    raw_world = parsed.get("world") if isinstance(parsed.get("world"), dict) else {}
    set_id = _resolve_set_id(raw_world.get("setId"))
    weather = raw_world.get("weather") if raw_world.get("weather") in _ALLOWED_WEATHERS else "rain"
    v4_scene = _SET_TO_V4_SCENE.get(set_id, "meadow")

    norm_shots: list[dict[str, Any]] = []
    v4_shots: list[dict[str, Any]] = []

    for idx, shot in enumerate(raw_shots[:8]):
        if not isinstance(shot, dict):
            continue
        raw_framing = shot.get("framing") or shot.get("camera")
        framing = raw_framing if raw_framing in _ALLOWED_FRAMINGS else "medium"
        if framing == "close-up":
            framing = "closeup"
        action = shot.get("action") if shot.get("action") in _ALLOWED_ACTIONS else "idle-breathe"
        emotion = shot.get("emotion") if shot.get("emotion") in _ALLOWED_EMOTIONS else "neutral"
        transition = shot.get("transition") if shot.get("transition") in _ALLOWED_TRANSITIONS else "cut"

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
        raw_narr = shot.get("narration")
        narration = _CONTROL_CHARS_RE.sub("", raw_narr).strip()[:160] if isinstance(raw_narr, str) else dialogue[:160]

        raw_lt = shot.get("lightningAtSec")
        lightning: float | None = None
        if isinstance(raw_lt, (int, float)) and not isinstance(raw_lt, bool) and math.isfinite(float(raw_lt)):
            if 0.0 <= float(raw_lt) <= dur:
                lightning = round(float(raw_lt), 2)

        raw_primary = shot.get("primaryActorId")
        primary_actor = raw_primary if isinstance(raw_primary, str) and raw_primary in cast_ids else primary_default
        shot_scene = _SET_TO_V4_SCENE.get(_resolve_set_id(shot.get("scene")), v4_scene) if shot.get("scene") else v4_scene
        actor_tracks = _build_actor_tracks(shot.get("actorTracks"), cast_ids, action, emotion, dialogue)

        norm_shots.append(
            {
                "title": title,
                "durationSec": dur,
                "framing": framing,
                "action": action,
                "emotion": emotion,
                "dialogue": dialogue,
                "lightningAtSec": lightning,
                "transition": transition,
            }
        )
        v4_shots.append(
            {
                "title": title,
                "durationSec": dur,
                "scene": shot_scene,
                "camera": _resolve_legacy_camera(framing),
                "shotGrammar": framing,
                "transition": transition,
                "primaryActorId": primary_actor,
                "narration": narration,
                "actorTracks": actor_tracks,
            }
        )

    if not norm_shots:
        return None

    screenplay_title = (
        _CONTROL_CHARS_RE.sub("", parsed.get("title")).strip()[:80]
        if isinstance(parsed.get("title"), str) and parsed.get("title").strip()
        else (norm_shots[0]["title"] or "KÂĞIT 2.5D Film")
    )

    return {
        "ok": True,
        "source": "gemini-2.5-flash",
        "engine": "gemini-2.5-flash",
        "world": {"setId": set_id, "weather": weather},
        "shots": norm_shots,
        "screenplay": {
            "title": screenplay_title,
            "shots": v4_shots,
        },
    }


def _fallback_direct_script(prompt: str, actor_ids: list[str] | None = None) -> dict[str, Any]:
    low = prompt.lower()
    cast_ids = _normalize_actor_ids(actor_ids)
    primary_id = cast_ids[0]

    set_id = "rainy-alley"
    weather = "rain"
    if re.search(r"uzay|nebula|galaksi|space|cosmos|yıldız", low):
        set_id, weather = "cosmic-nebula", "none"
    elif re.search(r"konser|sahne|concert|stage|spot|müzik", low):
        set_id, weather = "concert-stage", "none"
    elif re.search(r"kanyon|canyon|kovalamaca|chase|çöl|desert", low):
        set_id, weather = "canyon-chase", "wind-leaves"
    elif re.search(r"salon|ev|oturma|cozy|living\s*room|şömine|masa", low):
        set_id, weather = "cozy-living-room", "none"
    elif re.search(r"okul|koridor|school|hallway|sınıf|dolap", low):
        set_id, weather = "school-hallway", "none"
    elif re.search(r"orman|forest|moon|ay ışık|ateşböce", low):
        set_id, weather = "moonlit-forest", "fireflies"
    elif re.search(r"gün batım|sunset|tepe|hill|rüzgar|rüzgâr", low):
        set_id, weather = "golden-hill", "wind-leaves"

    v4_scene = _SET_TO_V4_SCENE.get(set_id, "meadow")
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", prompt.strip()) if len(s.strip()) > 4]
    beats = sentences[:4] if len(sentences) >= 2 else [prompt.strip()[:160], "Orta Plan", "Yakın Plan"]

    shots: list[dict[str, Any]] = []
    v4_shots: list[dict[str, Any]] = []
    for idx, text in enumerate(beats):
        tlow = text.lower()
        framing = "wide" if idx == 0 else ("closeup" if idx == len(beats) - 1 else "medium")
        shot_grammar = (
            "establishing-wide"
            if idx == 0
            else ("closeup-face" if idx == len(beats) - 1 else "medium-single")
        )
        dlg_match = re.search(r"['\"“”«]([^'\"“”»]{2,90})['\"“”»]", text)
        dialogue = dlg_match.group(1).strip() if dlg_match else ""
        action = "talk-hero" if dialogue else ("walk-tired" if idx == 0 else "surprise")
        emotion = "happy" if re.search(r"gülümse|mutlu|happy|smile|başardık", tlow) else "neutral"
        transition = "dip-to-black" if idx == len(beats) - 1 and len(beats) >= 3 else ("dissolve" if idx > 0 else "cut")

        shots.append(
            {
                "title": f"Plan {idx + 1} · {framing.title()}",
                "durationSec": 3.2 if dialogue else 2.6,
                "framing": framing,
                "action": action,
                "emotion": emotion,
                "dialogue": dialogue,
                "lightningAtSec": 0.7 if re.search(r"şimşek|lightning|gök", tlow) else None,
                "transition": transition,
            }
        )
        v4_shots.append(
            {
                "title": f"Plan {idx + 1} · {framing.title()}",
                "durationSec": 3.2 if dialogue else 2.6,
                "scene": v4_scene,
                "camera": _resolve_legacy_camera(framing),
                "shotGrammar": shot_grammar,
                "transition": transition,
                "primaryActorId": primary_id,
                "narration": dialogue[:160] if dialogue else text[:120],
                "actorTracks": _build_actor_tracks(None, cast_ids, action, emotion, dialogue),
            }
        )

    return {
        "ok": True,
        "source": "deterministic-director",
        "engine": "deterministic-director",
        "world": {"setId": set_id, "weather": weather},
        "shots": shots,
        "screenplay": {
            "title": prompt.strip()[:60] or "KÂĞIT 2.5D Film",
            "shots": v4_shots,
        },
    }


def direct_film_script(
    prompt: str,
    style_dna: dict[str, Any] | None = None,
    actor_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Compiles a movie description into structured multi-shot FilmGraph + V4 DirectedScreenplayResponse JSON."""
    clean_prompt = sanitize_director_prompt(prompt)
    dna_json = _sanitize_style_dna_for_prompt(style_dna)
    cast_ids = _normalize_actor_ids(actor_ids)

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if api_key:
        try:
            from google import genai  # type: ignore

            sets_csv = "|".join(sorted(_ALLOWED_SETS))
            grammars_csv = "|".join(sorted(_SHOT_GRAMMAR_IDS))
            trans_csv = "|".join(sorted(_ALLOWED_TRANSITIONS))
            sys_prompt = (
                "You are an animated film cinematographer for KÂĞIT 2.5D Studio. "
                "Convert the user's scene description into JSON with keys: "
                f"title (string), world: {{setId: '{sets_csv}', weather: 'rain'|'wind-leaves'|'fireflies'|'snow'|'none'}}, "
                f"shots: array of 2-6 shots, each with {{title, durationSec (1.5..6.0), "
                f"framing ('{grammars_csv}'|'wide'|'medium'|'closeup'|'low-angle'), "
                f"transition ('{trans_csv}'), primaryActorId (one of {cast_ids}), narration (string), "
                "action ('walk-tired'|'walk-hero'|'run'|'jump-joy'|'kneel-pickup'|'surprise'|'wave'|'talk-hero'|'idle-breathe'), "
                "emotion ('neutral'|'tired'|'surprised'|'happy'|'determined'|'angry'), dialogue, lightningAtSec (number|null), "
                "actorTracks: [{actorId, action, emotion, startX, endX, groundY, viewYawDeg, lookAtActorId, dialogue}]}}. "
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

            pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            fut = pool.submit(_call_llm)
            try:
                resp = fut.result(timeout=LLM_TIMEOUT_SEC)
            finally:
                pool.shutdown(wait=False, cancel_futures=True)

            raw_text = (resp.text or "{}")[:65536]
            parsed = json.loads(raw_text)
            normalized = _normalize_llm_film_response(parsed, actor_ids=cast_ids)
            if normalized is not None:
                return normalized
        except Exception:
            pass

    return _fallback_direct_script(clean_prompt, actor_ids=cast_ids)
