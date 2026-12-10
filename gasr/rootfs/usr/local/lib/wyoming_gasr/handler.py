"""Wyoming AsyncEventHandler bridging AudioStart/Chunk/Stop to gasr and satellite enrollment."""

import asyncio
import logging
from typing import Optional

from wyoming.asr import (
    Transcribe,
    Transcript,
    TranscriptChunk,
    TranscriptStart,
    TranscriptStop,
)
from wyoming.audio import AudioChunk, AudioChunkConverter, AudioStart, AudioStop
from wyoming.error import Error
from wyoming.event import Event
from wyoming.info import Describe, Info
from wyoming.server import AsyncEventHandler

from .config import GasrConfig, SpeakerPolicy
from .enrollment import enroll_wav_bytes, pcm16_to_wav_bytes
from .runner import GasrProcessError, GasrResult, GasrSession

_LOGGER = logging.getLogger(__name__)

TARGET_RATE = 16000
TARGET_WIDTH = 2
TARGET_CHANNELS = 1

# Minimum 0.5s, maximum 30s for satellite enrollment buffer
MIN_ENROLL_BYTES = TARGET_RATE * TARGET_WIDTH // 2
MAX_ENROLL_BYTES = TARGET_RATE * TARGET_WIDTH * 30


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
        self._active_policy: SpeakerPolicy = config.effective_policy()
        self._sent_transcript: bool = False
        self._enroll_speaker: Optional[str] = None
        self._enroll_pcm: bytearray = bytearray()

    async def handle_event(self, event: Event) -> bool:
        if Describe.is_type(event.type):
            await self.write_event(self.wyoming_info.event())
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
            await self._start_session()
            return True

        if AudioChunk.is_type(event.type):
            chunk = AudioChunk.from_event(event)
            if self._converter is None or (self._session is None and self._enroll_speaker is None):
                await self._start_session()
            assert self._converter is not None

            if self._enroll_speaker is not None:
                converted = self._converter.convert(chunk)
                if converted.audio and len(self._enroll_pcm) < MAX_ENROLL_BYTES:
                    remaining = MAX_ENROLL_BYTES - len(self._enroll_pcm)
                    self._enroll_pcm.extend(converted.audio[:remaining])
                return True

            if self._sent_transcript:
                return True
            assert self._session is not None
            converted = self._converter.convert(chunk)
            if converted.audio:
                self._audio_bytes += len(converted.audio)
                await self._session.write_audio(converted.audio)
            return True

        if AudioStop.is_type(event.type):
            if self._enroll_speaker is not None:
                await self._finish_satellite_enrollment()
                return True

            if self._sent_transcript:
                if self._session is not None:
                    await self._session.abort()
                    self._session = None
                return True

            if self._session is None or self._audio_bytes == 0:
                if self._session is not None:
                    await self._session.abort()
                    self._session = None
                await self._emit_final_transcript(GasrResult(text=""))
                return True

            session = self._session
            self._session = None
            try:
                result = await session.finish()
            except GasrProcessError as err:
                _LOGGER.error("%s", err)
                await self._safe_write_event(Error(text=str(err), code="gasr-error").event())
                return True

            if not self._sent_transcript:
                await self._emit_final_transcript(result)
            return True

        return True

    async def disconnect(self) -> None:
        if self._enroll_speaker is not None:
            self.config.enrollment.finish_result(
                self._enroll_speaker,
                ok=False,
                error="Satellite disconnected before AudioStop",
            )
            self._enroll_speaker = None
            self._enroll_pcm.clear()
        if self._session is not None:
            await self._session.abort()
            self._session = None
        await super().disconnect()

    async def _start_session(self) -> None:
        if self._session is not None:
            await self._session.abort()
            self._session = None

        self._audio_bytes = 0
        self._sent_transcript = False
        self._enroll_pcm.clear()
        self._converter = AudioChunkConverter(
            rate=TARGET_RATE,
            width=TARGET_WIDTH,
            channels=TARGET_CHANNELS,
        )

        # Claim armed satellite enrollment if one is waiting
        self._enroll_speaker = self.config.enrollment.take_armed()
        if self._enroll_speaker is not None:
            _LOGGER.info(
                "Capturing next Wyoming utterance for satellite enrollment: %r",
                self._enroll_speaker,
            )
            return

        self._active_policy = self.config.effective_policy()
        self._session = GasrSession(
            self.config,
            policy=self._active_policy,
            on_partial=self._handle_partial if self.config.stream_transcripts else None,
            on_final=self._handle_early_final if self.config.internal_vad else None,
        )
        await self._session.start()
        if self.config.stream_transcripts:
            await self._safe_write_event(
                TranscriptStart(language=self._language or "en").event()
            )

    async def _finish_satellite_enrollment(self) -> None:
        speaker_name = self._enroll_speaker
        pcm_bytes = bytes(self._enroll_pcm)
        self._enroll_speaker = None
        self._enroll_pcm.clear()
        assert speaker_name is not None

        if len(pcm_bytes) < MIN_ENROLL_BYTES:
            err = "Captured audio too short (< 0.5s); try speaking longer"
            _LOGGER.warning("Satellite enrollment failed for %r: %s", speaker_name, err)
            self.config.enrollment.finish_result(speaker_name, ok=False, error=err)
        else:
            try:
                wav_bytes = pcm16_to_wav_bytes(
                    pcm_bytes, rate=TARGET_RATE, width=TARGET_WIDTH, channels=TARGET_CHANNELS
                )
                lang = await asyncio.to_thread(enroll_wav_bytes, self.config, speaker_name, wav_bytes)
                self.config.enrollment.finish_result(speaker_name, ok=True, lang=lang)
            except Exception as err:
                _LOGGER.error("Satellite enrollment failed for %r: %s", speaker_name, err)
                self.config.enrollment.finish_result(speaker_name, ok=False, error=str(err))

        # Return empty transcript so Wyoming completes cleanly without triggering an Assist intent
        if self.config.stream_transcripts:
            await self._safe_write_event(TranscriptStart(language=self._language or "en").event())
        await self._safe_write_event(Transcript(text="").event())
        if self.config.stream_transcripts:
            await self._safe_write_event(TranscriptStop().event())

    async def _handle_partial(self, partial_text: str) -> None:
        if self._sent_transcript:
            return
        await self._safe_write_event(TranscriptChunk(text=partial_text).event())

    async def _handle_early_final(self, result: GasrResult) -> None:
        if not self._sent_transcript:
            await self._emit_final_transcript(result)

    async def _emit_final_transcript(self, result: GasrResult) -> None:
        self._sent_transcript = True
        text = result.text

        if self._active_policy.allowed_speakers or self._active_policy.blocked_speakers:
            if not self._active_policy.is_speaker_allowed(result.speaker, result.speaker_score):
                text = ""

        _LOGGER.info(
            "Transcript: %r (speaker=%s cos=%s audio=%.2fs elapsed=%.1fms rtf=%.3f)",
            text,
            result.speaker,
            result.speaker_score,
            result.audio_s or 0.0,
            result.elapsed_ms or 0.0,
            result.rtf or 0.0,
        )
        await self._safe_write_event(Transcript(text=text).event())
        if self.config.stream_transcripts:
            await self._safe_write_event(TranscriptStop().event())

    async def _safe_write_event(self, event: Event) -> None:
        try:
            await self.write_event(event)
        except (BrokenPipeError, ConnectionResetError):
            _LOGGER.debug("Client disconnected before receiving %s", event.type)
