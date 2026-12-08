"""Wyoming AsyncEventHandler bridging AudioStart/Chunk/Stop to gasr."""

import logging
from typing import Optional

from wyoming.asr import Transcribe, Transcript
from wyoming.audio import AudioChunk, AudioChunkConverter, AudioStart, AudioStop
from wyoming.error import Error
from wyoming.event import Event
from wyoming.info import Describe, Info
from wyoming.server import AsyncEventHandler

from .config import GasrConfig
from .runner import GasrProcessError, GasrSession

_LOGGER = logging.getLogger(__name__)

TARGET_RATE = 16000
TARGET_WIDTH = 2
TARGET_CHANNELS = 1


class GasrEventHandler(AsyncEventHandler):
    """Handles Wyoming ASR events for a single client connection."""

    def __init__(
        self,
        wyoming_info: Info,
        config: GasrConfig,
        *args,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.wyoming_info = wyoming_info
        self.config = config
        self._session: Optional[GasrSession] = None
        self._converter: Optional[AudioChunkConverter] = None
        self._audio_bytes: int = 0
        self._language: Optional[str] = None

    async def handle_event(self, event: Event) -> bool:
        if Describe.is_type(event.type):
            await self.write_event(self.wyoming_info.event())
            _LOGGER.debug("Sent Wyoming Info")
            return True

        if Transcribe.is_type(event.type):
            transcribe = Transcribe.from_event(event)
            self._language = transcribe.language
            if self._language and not self._language.lower().startswith("en"):
                _LOGGER.warning(
                    "Requested language %r, but gasr only supports English (en / en-US)",
                    self._language,
                )
            return True

        if AudioStart.is_type(event.type):
            audio_start = AudioStart.from_event(event)
            _LOGGER.debug(
                "AudioStart: rate=%d width=%d channels=%d",
                audio_start.rate,
                audio_start.width,
                audio_start.channels,
            )
            await self._start_session()
            return True

        if AudioChunk.is_type(event.type):
            chunk = AudioChunk.from_event(event)
            if self._session is None or self._converter is None:
                await self._start_session()
            assert self._session is not None and self._converter is not None
            converted = self._converter.convert(chunk)
            if converted.audio:
                self._audio_bytes += len(converted.audio)
                await self._session.write_audio(converted.audio)
            return True

        if AudioStop.is_type(event.type):
            _LOGGER.debug("AudioStop (%d PCM bytes received)", self._audio_bytes)
            if self._session is None or self._audio_bytes == 0:
                if self._session is not None:
                    await self._session.abort()
                    self._session = None
                await self._safe_write_event(Transcript(text="").event())
                return True

            session = self._session
            self._session = None
            try:
                result = await session.finish()
            except GasrProcessError as err:
                _LOGGER.error("%s", err)
                await self._safe_write_event(
                    Error(text=str(err), code="gasr-error").event()
                )
                return True

            _LOGGER.info(
                "Transcript: %r (audio=%.2fs, elapsed=%.1fms, rtf=%.3f)",
                result.text,
                result.audio_s or 0.0,
                result.elapsed_ms or 0.0,
                result.rtf or 0.0,
            )
            await self._safe_write_event(Transcript(text=result.text).event())
            return True

        _LOGGER.debug("Ignoring unhandled Wyoming event type: %s", event.type)
        return True

    async def disconnect(self) -> None:
        if self._session is not None:
            await self._session.abort()
            self._session = None
        await super().disconnect()

    async def _start_session(self) -> None:
        if self._session is not None:
            await self._session.abort()
        self._audio_bytes = 0
        self._converter = AudioChunkConverter(
            rate=TARGET_RATE,
            width=TARGET_WIDTH,
            channels=TARGET_CHANNELS,
        )
        self._session = GasrSession(self.config)
        await self._session.start()

    async def _safe_write_event(self, event: Event) -> None:
        try:
            await self.write_event(event)
        except (BrokenPipeError, ConnectionResetError):
            _LOGGER.debug("Client disconnected before receiving %s", event.type)
