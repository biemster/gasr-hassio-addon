"""Async subprocess wrapper streaming PCM audio into gasr --stdin --no-vad --jsonl."""

import asyncio
import contextlib
import json
import logging
from dataclasses import dataclass
from typing import Optional

from .config import GasrConfig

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


class GasrSession:
    """Manages one streaming utterance piped to a gasr subprocess."""

    def __init__(self, config: GasrConfig) -> None:
        self._config = config
        self._proc: Optional[asyncio.subprocess.Process] = None
        self._stdout_task: Optional[asyncio.Task[None]] = None
        self._stderr_task: Optional[asyncio.Task[None]] = None
        self._final_event: Optional[dict] = None
        self._last_partial: str = ""
        self._stderr_lines: list[str] = []
        self._stdin_closed = False

    async def start(self) -> None:
        """Spawn the gasr subprocess and start async stdout/stderr readers."""
        cmd = self._config.build_command()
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
        """Write raw 16 kHz mono s16le PCM bytes to gasr stdin."""
        if not pcm_bytes or self._proc is None or self._proc.stdin is None or self._stdin_closed:
            return
        try:
            self._proc.stdin.write(pcm_bytes)
            await self._proc.stdin.drain()
        except (BrokenPipeError, ConnectionResetError):
            _LOGGER.debug("gasr stdin closed early while writing audio")
            self._stdin_closed = True

    async def finish(self, timeout: float = 60.0) -> GasrResult:
        """Close stdin (EOF), wait for gasr to flush, and return the final transcript."""
        if self._proc is None:
            return GasrResult(text="")

        if self._proc.stdin is not None and not self._stdin_closed:
            self._stdin_closed = True
            with contextlib.suppress(BrokenPipeError, ConnectionResetError, OSError):
                if self._proc.stdin.can_write_eof():
                    self._proc.stdin.write_eof()
                self._proc.stdin.close()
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

        if self._final_event is not None:
            return GasrResult(
                text=str(self._final_event.get("text") or "").strip(),
                pass1=str(self._final_event.get("pass1") or "").strip(),
                pass2=str(self._final_event.get("pass2") or "").strip(),
                audio_s=self._final_event.get("audio_s"),
                elapsed_ms=self._final_event.get("elapsed_ms"),
                rtf=self._final_event.get("rtf"),
            )

        return GasrResult(text=self._last_partial.strip(), pass1=self._last_partial.strip())

    async def abort(self) -> None:
        """Terminate and reap the subprocess on disconnect or cancellation."""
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
                self._last_partial = str(payload.get("pass1") or "")
                _LOGGER.debug("gasr partial: %s", self._last_partial)
            elif event_type == "final":
                self._final_event = payload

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
