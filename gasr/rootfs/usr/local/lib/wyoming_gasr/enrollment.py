"""Shared enrollment, --langid detection, and speaker DB helpers."""

import io
import json
import logging
import re
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import List, Optional, Tuple

from .config import GasrConfig

_LOGGER = logging.getLogger(__name__)

_LANG_PAIR_RE = re.compile(r"\b([a-z]{2}[-_][a-zA-Z]{2,4})\b")
_LANG_KV_RE = re.compile(
    r"\b(?:langid|lang|language|locale)\s*[:=]\s*([a-zA-Z]{2}(?:[-_][a-zA-Z]{2,4})?)\b",
    re.I,
)


def normalize_lang(code: Optional[str]) -> Optional[str]:
    if not code:
        return None
    clean = code.strip().replace("_", "-")
    if "-" in clean:
        lang, region = clean.split("-", 1)
        return f"{lang.lower()}-{region.upper()}"
    return clean.lower()


def pcm16_to_wav_bytes(
    pcm_bytes: bytes, rate: int = 16000, width: int = 2, channels: int = 1
) -> bytes:
    """Wrap raw PCM frames into a RIFF/WAVE payload in memory."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(width)
        wf.setframerate(rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def extract_langid(payload: dict) -> Tuple[Optional[str], Optional[float]]:
    """Extract top (lang, prob) from a gasr JSONL final object."""
    val = payload.get("langid")
    if isinstance(val, list) and val:
        dict_items = [x for x in val if isinstance(x, dict) and x.get("lang")]
        if dict_items:
            best = max(dict_items, key=lambda x: float(x.get("prob") or 0.0))
            lang = normalize_lang(str(best["lang"]))
            prob = best.get("prob")
            try:
                return lang, (float(prob) if prob is not None else None)
            except (TypeError, ValueError):
                return lang, None
        first = val[0]
        if isinstance(first, str) and first.strip():
            return normalize_lang(first), None

    for key in ("langid", "best_lang", "top_lang", "locale", "language", "lang"):
        v = payload.get(key)
        if isinstance(v, dict):
            code = v.get("lang") or v.get("locale") or v.get("code")
            if isinstance(code, str) and code.strip():
                prob = v.get("prob")
                try:
                    return normalize_lang(code), (float(prob) if prob is not None else None)
                except (TypeError, ValueError):
                    return normalize_lang(code), None
        if isinstance(v, str) and v.strip():
            return normalize_lang(v), None

    return None, None


def detect_langid(config: GasrConfig, wav_path: Path) -> Optional[str]:
    """Run gasr --langid on a temporary WAV file and extract the best locale."""
    for use_jsonl in (True, False):
        res = subprocess.run(
            config.build_langid_command(wav_path, jsonl=use_jsonl),
            capture_output=True,
            text=True,
        )
        _LOGGER.debug(
            "gasr --langid (jsonl=%s, rc=%d) stdout=%r stderr=%r",
            use_jsonl,
            res.returncode,
            res.stdout,
            res.stderr,
        )
        if res.returncode != 0:
            continue

        for line in res.stdout.splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            lang, _ = extract_langid(payload)
            if lang:
                return lang

        combined = "\n".join(filter(None, [res.stdout, res.stderr]))
        if m := _LANG_KV_RE.search(combined):
            return normalize_lang(m.group(1))
        if m := _LANG_PAIR_RE.search(combined):
            return normalize_lang(m.group(1))

        stripped = res.stdout.strip()
        if len(stripped) == 2 and stripped.isalpha():
            return normalize_lang(stripped)

    return None


def enroll_wav_bytes(config: GasrConfig, speaker_name: str, wav_bytes: bytes) -> Optional[str]:
    """Enroll a speaker from WAV bytes via a temporary file and run --langid."""
    if not wav_bytes.startswith(b"RIFF"):
        raise ValueError("Expected RIFF/WAVE PCM16 audio")

    config.enrollment_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".wav", dir=config.enrollment_dir) as tmp:
        tmp.write(wav_bytes)
        tmp.flush()
        tmp_path = Path(tmp.name)

        res = subprocess.run(
            config.build_enroll_command(speaker_name, tmp_path),
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(res.stderr.strip() or f"gasr --enroll exited with {res.returncode}")

        lang = detect_langid(config, tmp_path)
        config.save_speaker_meta(speaker_name, lang)
        _LOGGER.info("Enrolled speaker %r (detected lang=%s)", speaker_name, lang)
        return lang


def list_speakers(config: GasrConfig) -> List[dict]:
    if not config.speaker_db_path.is_file():
        return []
    res = subprocess.run(
        config.build_list_speakers_command(),
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        _LOGGER.warning("--list-speakers failed (%d): %s", res.returncode, res.stderr.strip())
        return []

    meta = config.load_speakers_meta()
    speakers: List[dict] = []
    for line in res.stdout.splitlines():
        name = line.strip()
        if not name:
            continue
        info = meta.get(name, {}) if isinstance(meta.get(name), dict) else {}
        speakers.append({"name": name, "lang": info.get("lang")})
    return speakers


def delete_speaker(config: GasrConfig, speaker_name: str) -> None:
    if config.speaker_db_path.is_file():
        res = subprocess.run(
            config.build_delete_speaker_command(speaker_name),
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(res.stderr.strip() or f"exit {res.returncode}")
    config.delete_speaker_meta(speaker_name)
