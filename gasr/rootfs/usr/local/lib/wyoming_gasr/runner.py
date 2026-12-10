"""Async subprocess wrapper streaming PCM audio into gasr --stdin --jsonl."""

import asyncio
import contextlib
import json
import logging
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Optional

from .config import GasrConfig, SpeakerPolicy

_LOGGER = logging.getLogger(__name__)


class GasrProcessError(RuntimeError):
    """Raised when the gasr subprocess fails or exits unexpectedly."""


@dataclass
class GasrResult:
    """Parsed final result from gasr JSONL output."""

    text: str
    pass1: str = ""
    pass2: str = ""
    audio_s: Optional[float] = None
    elapsed_ms: Optional[float] = None
    rtf: Optional[float] = None
    speaker: Optional[str] = None
    speaker_score: Optional[float] = None
    raw_final: dict = field(default_factory=dict)


def _extract_speaker(payload: dict) -> tuple[Optional[str], Optional[float]]:
    """Extract speaker name and cosine similarity from gasr final JSON."""
    speaker = payload.get("speaker")
    score = payload.get("speaker_cos")
    if score is None:
        score = payload.get("speaker_score")

    if isinstance(speaker, str):
        speaker = speaker.strip() or None
    else:
        speaker = None

    try:
        score_f = float(score) if score is not None else None
    except (TypeError, ValueError):
        score_f = None

    return speaker, score_f


class GasrSession:
    """Manages one streaming utterance piped to a gasr subprocess."""

    def __init__(
        self,
        config: GasrConfig,
        policy: Optional[SpeakerPolicy] = None,
        on_partial: Optional[Callable[[str], Awaitable[None]]] = None,
        on_final: Optional[Callable[[GasrResult], Awaitable[None]]] = None,
    ) -> None:
        self._config = config
        self._policy = policy or config.effective_policy()
        self._on_partial = on_partial
        self._on_final = on_final
        self._proc: Optional[asyncio.subprocess.Process] = None
        self._stdout_task: Optional[asyncio.Task[None]] = None
        self._stderr_task: Optional[asyncio.Task[None]] = None
        self._final_event: Optional[dict] = None
        self._last_partial: str = ""
        self._stderr_lines: list[str] = []
        self._stdin_closed = False
        self._final_notified = False

    async def start(self) -> None:
        cmd = self._config.build_command(self._policy)
        _LOGGER.debug("Spawning gasr: %s", cmd)
        self._proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        self._stdout_task = asyncio.create_task(self._read_stdout())
        self._stderr_task = asyncio.create_task(self._read_stderr())

    async def write_audio(self, pcm_bytes: bytes) -> None:
        if not pcm_bytes or self._proc is None or self._proc.stdin is None or self._stdin_closed:
            return
        try:
            self._proc.stdin.write(pcm_bytes)
            await self._proc.stdin.drain()
        except (BrokenPipeError, ConnectionResetError):
            _LOGGER.debug("gasr stdin closed early while writing audio")
            self._stdin_closed = True

    async def finish(self, timeout: float = 60.0) -> GasrResult:
        if self._proc is None:
            return GasrResult(text="")

        self._close_stdin_sync()
        if self._proc.stdin is not None:
            with contextlib.suppress(BrokenPipeError, ConnectionResetError, OSError):
                await self._proc.stdin.wait_closed()

        try:
            await asyncio.wait_for(self._wait_all(), timeout=timeout)
        except asyncio.TimeoutError as err:
            await self.abort()
            raise GasrProcessError(f"gasr timed out after {timeout:.0f}s") from err

        rc = self._proc.returncode
        if rc != 0:
            stderr_msg = "; ".join(self._stderr_lines[-5:]) or f"exit code {rc}"
            raise GasrProcessError(f"gasr failed ({rc}): {stderr_msg}")

        return self._build_result()

    async def abort(self) -> None:
        if self._proc is not None and self._proc.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                self._proc.kill()
            with contextlib.suppress(Exception):
                await self._proc.wait()
        for task in (self._stdout_task, self._stderr_task):
            if task is not None and not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
        self._proc = None

    def _close_stdin_sync(self) -> None:
        if self._proc is not None and self._proc.stdin is not None and not self._stdin_closed:
            self._stdin_closed = True
            with contextlib.suppress(BrokenPipeError, ConnectionResetError, OSError):
                if self._proc.stdin.can_write_eof():
                    self._proc.stdin.write_eof()
                self._proc.stdin.close()

    def _build_result(self) -> GasrResult:
        if self._final_event is not None:
            speaker, score = _extract_speaker(self._final_event)
            return GasrResult(
                text=str(self._final_event.get("text") or "").strip(),
                pass1=str(self._final_event.get("pass1") or "").strip(),
                pass2=str(self._final_event.get("pass2") or "").strip(),
                audio_s=self._final_event.get("audio_s"),
                elapsed_ms=self._final_event.get("elapsed_ms"),
                rtf=self._final_event.get("rtf"),
                speaker=speaker,
                speaker_score=score,
                raw_final=self._final_event,
            )
        return GasrResult(text=self._last_partial.strip(), pass1=self._last_partial.strip())

    async def _wait_all(self) -> None:
        tasks = [t for t in (self._stdout_task, self._stderr_task) if t is not None]
        if tasks:
            await asyncio.gather(*tasks)
        if self._proc is not None:
            await self._proc.wait()

    async def _read_stdout(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        while True:
            raw_line = await self._proc.stdout.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                _LOGGER.debug("gasr non-JSON stdout: %s", line)
                continue

            event_type = payload.get("type")
            if event_type == "partial":
                partial_text = str(payload.get("pass1") or "").strip()
                if partial_text and partial_text != self._last_partial:
                    self._last_partial = partial_text
                    _LOGGER.debug("gasr partial: %s", partial_text)
                    if self._on_partial is not None:
                        await self._on_partial(partial_text)
            elif event_type == "final":
                self._final_event = payload
                _LOGGER.debug("gasr final JSON: %s", payload)
                # In internal_vad mode, close stdin on first final so gasr exits cleanly
                if self._config.internal_vad and not self._final_notified:
                    self._final_notified = True
                    self._close_stdin_sync()
                    if self._on_final is not None:
                        await self._on_final(self._build_result())

    async def _read_stderr(self) -> None:
        assert self._proc is not None and self._proc.stderr is not None
        while True:
            raw_line = await self._proc.stderr.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").rstrip()
            if line:
                self._stderr_lines.append(line)
                _LOGGER.debug("gasr stderr: %s", line)
