"""Configuration, speaker policy, and command builders for gasr."""

import json
import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

_LOGGER = logging.getLogger(__name__)


def parse_csv_names(raw: str) -> List[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


@dataclass
class SpeakerPolicy:
    """Dynamic speaker matching and access-control policy (hot-reloaded from /data/enrollment)."""

    voice_match: bool = False
    target_speaker: str = ""
    allowed_speakers: List[str] = field(default_factory=list)
    blocked_speakers: List[str] = field(default_factory=list)
    vm_thresh: float = 0.50

    def needs_voice_match(self) -> bool:
        return self.voice_match or bool(self.allowed_speakers) or bool(self.blocked_speakers)

    def is_speaker_allowed(self, speaker: Optional[str], score: Optional[float]) -> bool:
        """Evaluate lock-in (allowed_speakers) and lock-out (blocked_speakers) rules."""
        norm = speaker.strip().lower() if speaker else ""

        if self.blocked_speakers and norm in {s.lower() for s in self.blocked_speakers}:
            _LOGGER.info("Rejected transcript from blocked speaker %r (cos=%s)", speaker, score)
            return False

        if self.allowed_speakers:
            if not norm or norm not in {s.lower() for s in self.allowed_speakers}:
                _LOGGER.info(
                    "Rejected transcript: speaker %r (cos=%s) not in allowed_speakers=%s",
                    speaker,
                    score,
                    self.allowed_speakers,
                )
                return False

        return True

    def to_dict(self) -> dict:
        return {
            "voice_match": self.voice_match,
            "target_speaker": self.target_speaker,
            "allowed_speakers": self.allowed_speakers,
            "blocked_speakers": self.blocked_speakers,
            "vm_thresh": self.vm_thresh,
        }


class EnrollmentCoordinator:
    """Thread-safe one-shot trigger to enroll the next incoming Wyoming utterance."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._armed_name: Optional[str] = None
        self._expires_at: float = 0.0
        self._in_progress_name: Optional[str] = None
        self._seq: int = 0
        self._last_result: Optional[dict] = None

    def arm(self, speaker_name: str, ttl_seconds: float = 120.0) -> dict:
        with self._lock:
            self._armed_name = speaker_name
            self._expires_at = time.monotonic() + ttl_seconds
            self._in_progress_name = None
            self._seq += 1
            return self._snapshot_locked()

    def cancel(self) -> dict:
        with self._lock:
            self._armed_name = None
            self._expires_at = 0.0
            self._seq += 1
            return self._snapshot_locked()

    def take_armed(self) -> Optional[str]:
        """Atomically claim an armed enrollment on AudioStart."""
        with self._lock:
            if not self._armed_name:
                return None
            if time.monotonic() > self._expires_at:
                self._armed_name = None
                self._expires_at = 0.0
                return None
            name = self._armed_name
            self._armed_name = None
            self._expires_at = 0.0
            self._in_progress_name = name
            self._seq += 1
            return name

    def finish_result(
        self,
        speaker_name: str,
        ok: bool,
        lang: Optional[str] = None,
        error: Optional[str] = None,
    ) -> None:
        with self._lock:
            if self._in_progress_name == speaker_name:
                self._in_progress_name = None
            self._seq += 1
            self._last_result = {
                "seq": self._seq,
                "speaker": speaker_name,
                "ok": ok,
                "lang": lang,
                "error": error,
            }

    def status(self) -> dict:
        with self._lock:
            if self._armed_name and time.monotonic() > self._expires_at:
                self._armed_name = None
                self._expires_at = 0.0
            return self._snapshot_locked()

    def _snapshot_locked(self) -> dict:
        remaining = (
            max(0, int(self._expires_at - time.monotonic()))
            if self._armed_name
            else 0
        )
        return {
            "armed": self._armed_name is not None,
            "speaker": self._armed_name,
            "remaining_s": remaining,
            "in_progress": self._in_progress_name,
            "seq": self._seq,
            "last_result": self._last_result,
        }


@dataclass
class GasrConfig:
    """Runtime options for gasr inference and speaker enrollment."""

    binary_path: Path = Path("/usr/local/bin/gasr")
    model_dir: Path = Path("/models")
    data_dir: Path = Path("/data")
    mode: str = "continuous"
    chunk_t: int = 1
    casc_chunk_t: int = 4
    no_pass2_live: bool = True
    spoken_punct: bool = False
    no_rescore: bool = False
    enhancer: str = "auto"
    prior_w: float = 0.26
    domain: str = "auto"

    # Streaming & VAD options
    stream_transcripts: bool = False
    internal_vad: bool = False
    ep: bool = False
    vad_rms: float = 0.0
    silence_ms: int = 750
    mic_gain: float = 0.0
    prefers_auto_gain: bool = True
    prefers_noise_reduction: bool = False

    speaker_policy: SpeakerPolicy = field(default_factory=SpeakerPolicy)
    extra_args: List[str] = field(default_factory=list)
    enrollment: EnrollmentCoordinator = field(default_factory=EnrollmentCoordinator, repr=False)

    def resolve_model_dir(self) -> Path:
        override_dir = self.data_dir / "models"
        if (override_dir / "conch_en_us.bin").is_file():
            return override_dir
        return self.model_dir

    @property
    def enrollment_dir(self) -> Path:
        return self.data_dir / "enrollment"

    @property
    def speaker_db_path(self) -> Path:
        return self.enrollment_dir / "speakers.db"

    @property
    def policy_path(self) -> Path:
        return self.enrollment_dir / "policy.json"

    def effective_policy(self) -> SpeakerPolicy:
        if self.policy_path.is_file():
            try:
                raw = json.loads(self.policy_path.read_text(encoding="utf-8"))
                return SpeakerPolicy(
                    voice_match=bool(raw.get("voice_match", self.speaker_policy.voice_match)),
                    target_speaker=str(raw.get("target_speaker") or "").strip(),
                    allowed_speakers=[
                        str(s).strip() for s in raw.get("allowed_speakers", []) if str(s).strip()
                    ],
                    blocked_speakers=[
                        str(s).strip() for s in raw.get("blocked_speakers", []) if str(s).strip()
                    ],
                    vm_thresh=float(raw.get("vm_thresh", self.speaker_policy.vm_thresh)),
                )
            except Exception as err:
                _LOGGER.warning("Failed to read %s, using config defaults: %s", self.policy_path, err)
        return self.speaker_policy

    def save_policy(self, policy: SpeakerPolicy) -> None:
        self.enrollment_dir.mkdir(parents=True, exist_ok=True)
        self.policy_path.write_text(json.dumps(policy.to_dict(), indent=2), encoding="utf-8")

    def build_command(
        self,
        policy: Optional[SpeakerPolicy] = None,
        force_vad: Optional[bool] = None,
    ) -> List[str]:
        pol = policy or self.effective_policy()
        use_vad = self.internal_vad if force_vad is None else force_vad
        cmd = [
            str(self.binary_path),
            str(self.resolve_model_dir()),
            "--stdin",
            "--vad" if use_vad else "--no-vad",
            "--jsonl",
            "--mode",
            self.mode,
            "--chunk-t",
            str(self.chunk_t),
            "--casc-chunk-t",
            str(self.casc_chunk_t),
            "--prior-w",
            str(self.prior_w),
        ]
        if self.domain != "auto":
            cmd.extend(["--domain", str(self.domain)])
        if self.no_pass2_live:
            cmd.append("--no-pass2-live")
        if self.spoken_punct:
            cmd.append("--spoken-punct")
        if self.no_rescore:
            cmd.append("--no-rescore")
        if self.enhancer == "on":
            cmd.append("--enhancer")
        elif self.enhancer == "off":
            cmd.append("--no-enhancer")

        if use_vad:
            if self.ep:
                cmd.append("--ep")
            if self.vad_rms > 0:
                cmd.extend(["--vad-rms", str(self.vad_rms)])
            cmd.extend(["--silence-ms", str(self.silence_ms)])
            if self.mic_gain > 0:
                cmd.extend(["--mic-gain", str(self.mic_gain)])

        wants_voice_match = pol.needs_voice_match()
        wants_target = bool(pol.target_speaker)
        if wants_voice_match or wants_target:
            if self.speaker_db_path.is_file():
                cmd.extend(["--speaker-db", str(self.speaker_db_path)])
                if wants_voice_match:
                    cmd.extend(["--voice-match", "--vm-thresh", str(pol.vm_thresh)])
                if wants_target:
                    cmd.extend(["--target-speaker", pol.target_speaker])
            else:
                _LOGGER.warning(
                    "Speaker profile requested, but %s does not exist yet (enroll a voice first)",
                    self.speaker_db_path,
                )

        if self.extra_args:
            cmd.extend(self.extra_args)
        return cmd

    def build_enroll_command(self, speaker_name: str, wav_path: Optional[Path] = None) -> List[str]:
        cmd = [
            str(self.binary_path),
            str(self.resolve_model_dir()),
            "--speaker-db",
            str(self.speaker_db_path),
            "--enroll",
            speaker_name,
        ]
        if wav_path is not None:
            cmd.extend(["--wav", str(wav_path)])
        else:
            cmd.append("--stdin")
        return cmd

    def build_list_speakers_command(self) -> List[str]:
        return [
            str(self.binary_path),
            str(self.resolve_model_dir()),
            "--speaker-db",
            str(self.speaker_db_path),
            "--list-speakers",
        ]

    def build_delete_speaker_command(self, speaker_name: str) -> List[str]:
        return [
            str(self.binary_path),
            str(self.resolve_model_dir()),
            "--speaker-db",
            str(self.speaker_db_path),
            "--delete-speaker",
            speaker_name,
        ]

    @property
    def speakers_meta_path(self) -> Path:
        return self.enrollment_dir / "speakers.json"

    def resolve_model_dir(self, lang_hint: Optional[str] = None) -> Path:
        """Prefer /data/models/<lang> or /data/models if present, else baked /models."""
        if lang_hint:
            norm = lang_hint.strip().lower().replace("_", "-")
            for candidate_name in (norm, norm.replace("-", "_")):
                lang_dir = self.data_dir / "models" / candidate_name
                if any(lang_dir.glob("*.bin")):
                    return lang_dir
        override_dir = self.data_dir / "models"
        if (override_dir / "conch_en_us.bin").is_file():
            return override_dir
        return self.model_dir

    def load_speakers_meta(self) -> dict:
        if not self.speakers_meta_path.is_file():
            return {}
        try:
            data = json.loads(self.speakers_meta_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception as err:
            _LOGGER.warning("Failed to read %s: %s", self.speakers_meta_path, err)
            return {}

    def save_speaker_meta(self, speaker_name: str, lang: Optional[str]) -> None:
        self.enrollment_dir.mkdir(parents=True, exist_ok=True)
        meta = self.load_speakers_meta()
        entry = meta.get(speaker_name, {})
        if not isinstance(entry, dict):
            entry = {}
        if lang:
            entry["lang"] = lang
        meta[speaker_name] = entry
        self.speakers_meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def delete_speaker_meta(self, speaker_name: str) -> None:
        if not self.speakers_meta_path.is_file():
            return
        meta = self.load_speakers_meta()
        if speaker_name in meta:
            del meta[speaker_name]
            self.speakers_meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def build_langid_command(self, wav_path: Path, jsonl: bool = True) -> List[str]:
        cmd = [
            str(self.binary_path),
            str(self.resolve_model_dir()),
            "--wav",
            str(wav_path),
            "--langid",
            "--no-pass2-live",
            "--no-rescore",
        ]
        if jsonl:
            cmd.append("--jsonl")
        return cmd
