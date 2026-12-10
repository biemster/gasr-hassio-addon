"""CLI entrypoint for the wyoming_gasr server."""

import argparse
import asyncio
import contextlib
import logging
import shlex
import sys
from functools import partial
from pathlib import Path

from wyoming.info import AsrModel, AsrProgram, Attribution, Info
from wyoming.server import AsyncServer

from . import __version__
from .config import GasrConfig, SpeakerPolicy, parse_csv_names
from .handler import GasrEventHandler
from .web_ui import start_web_server

_LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Wyoming STT server for gasr")
    parser.add_argument("--uri", default="tcp://0.0.0.0:10300")
    parser.add_argument("--web-port", type=int, default=8099)
    parser.add_argument("--gasr-bin", type=Path, default=Path("/usr/local/bin/gasr"))
    parser.add_argument("--model-dir", type=Path, default=Path("/models"))
    parser.add_argument("--data-dir", type=Path, default=Path("/data"))
    parser.add_argument("--mode", choices=["continuous", "short", "natcon"], default="continuous")
    parser.add_argument("--chunk-t", type=int, choices=[1, 2, 4, 8], default=1)
    parser.add_argument("--casc-chunk-t", type=int, choices=[1, 2, 4, 8], default=4)
    parser.add_argument("--no-pass2-live", action="store_true")
    parser.add_argument("--spoken-punct", action="store_true")
    parser.add_argument("--no-rescore", action="store_true")
    parser.add_argument("--enhancer", choices=["auto", "on", "off"], default="auto")
    parser.add_argument("--prior-w", type=float, default=0.26)
    parser.add_argument("--domain", default="auto")
    parser.add_argument("--stream-transcripts", action="store_true")
    parser.add_argument("--internal-vad", action="store_true")
    parser.add_argument("--ep", action="store_true")
    parser.add_argument("--vad-rms", type=float, default=0.0)
    parser.add_argument("--silence-ms", type=int, default=750)
    parser.add_argument("--mic-gain", type=float, default=0.0)
    parser.add_argument("--prefers-auto-gain", action="store_true")
    parser.add_argument("--prefers-noise-reduction", action="store_true")
    parser.add_argument("--voice-match", action="store_true")
    parser.add_argument("--target-speaker", default="")
    parser.add_argument("--allowed-speakers", default="")
    parser.add_argument("--blocked-speakers", default="")
    parser.add_argument("--vm-thresh", type=float, default=0.50)
    parser.add_argument("--extra-args", default="")
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args()


async def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )

    policy = SpeakerPolicy(
        voice_match=args.voice_match,
        target_speaker=args.target_speaker.strip(),
        allowed_speakers=parse_csv_names(args.allowed_speakers),
        blocked_speakers=parse_csv_names(args.blocked_speakers),
        vm_thresh=args.vm_thresh,
    )

    config = GasrConfig(
        binary_path=args.gasr_bin,
        model_dir=args.model_dir,
        data_dir=args.data_dir,
        mode=args.mode,
        chunk_t=args.chunk_t,
        casc_chunk_t=args.casc_chunk_t,
        no_pass2_live=args.no_pass2_live,
        spoken_punct=args.spoken_punct,
        no_rescore=args.no_rescore,
        enhancer=args.enhancer,
        prior_w=args.prior_w,
        domain=args.domain,
        stream_transcripts=args.stream_transcripts,
        internal_vad=args.internal_vad,
        ep=args.ep,
        vad_rms=args.vad_rms,
        silence_ms=args.silence_ms,
        mic_gain=args.mic_gain,
        prefers_auto_gain=args.prefers_auto_gain,
        prefers_noise_reduction=args.prefers_noise_reduction,
        speaker_policy=policy,
        extra_args=shlex.split(args.extra_args) if args.extra_args else [],
    )

    model_dir = config.resolve_model_dir()
    if not config.binary_path.is_file():
        _LOGGER.critical("gasr binary not found at %s", config.binary_path)
        sys.exit(1)
    if not (model_dir / "conch_en_us.bin").is_file():
        _LOGGER.critical("conch_en_us.bin not found in %s", model_dir)
        sys.exit(1)

    if args.web_port > 0:
        start_web_server(config, port=args.web_port)

    wyoming_info = Info(
        asr=[
            AsrProgram(
                name="gasr",
                description="Streaming Conformer-Transducer ASR (SODA en_us)",
                attribution=Attribution(
                    name="biemster / gasr",
                    url="https://github.com/biemster/gasr",
                ),
                installed=True,
                version=__version__,
                supports_transcript_streaming=config.stream_transcripts,
                requires_external_vad=not config.internal_vad,
                prefers_auto_gain_enabled=config.prefers_auto_gain,
                prefers_noise_reduction_enabled=config.prefers_noise_reduction,
                models=[
                    AsrModel(
                        name="soda-en-us",
                        description=f"SODA en_us Conformer-Transducer ({config.mode} mode)",
                        attribution=Attribution(
                            name="Google SODA / gasr",
                            url="https://github.com/biemster/gasr",
                        ),
                        installed=True,
                        version=__version__,
                        languages=["en", "en-US"],
                    )
                ],
            )
        ]
    )

    server = AsyncServer.from_uri(args.uri)
    _LOGGER.info(
        "Ready on %s (models=%s, cmd=%s)",
        args.uri,
        model_dir,
        " ".join(config.build_command()),
    )
    await server.run(partial(GasrEventHandler, wyoming_info, config))


if __name__ == "__main__":
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(main())
