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
from .config import GasrConfig
from .handler import GasrEventHandler

_LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Wyoming STT server for gasr")
    parser.add_argument(
        "--uri",
        default="tcp://0.0.0.0:10300",
        help="Server URI (e.g. tcp://0.0.0.0:10300 or unix:///tmp/gasr.sock)",
    )
    parser.add_argument(
        "--gasr-bin",
        type=Path,
        default=Path("/usr/local/bin/gasr"),
        help="Path to the gasr binary",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("/models"),
        help="Directory containing conch_en_us.bin and vocab/mean_stddev files",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("/data"),
        help="Persistent data directory (checked for /data/models overrides & future enrollment)",
    )
    parser.add_argument(
        "--mode",
        choices=["continuous", "short", "natcon"],
        default="continuous",
        help="SODA decoding pipeline mode",
    )
    parser.add_argument(
        "--chunk-t",
        type=int,
        choices=[1, 2, 4, 8],
        default=1,
        help="Pass-1 Conformer chunk size in frames",
    )
    parser.add_argument(
        "--casc-chunk-t",
        type=int,
        choices=[1, 2, 4, 8],
        default=4,
        help="Pass-2 Cascaded Conformer chunk size in frames",
    )
    parser.add_argument(
        "--no-pass2-live",
        action="store_true",
        help="Defer Pass-2 Cascaded Conformer + beam search until AudioStop",
    )
    parser.add_argument(
        "--spoken-punct",
        action="store_true",
        help="Convert spoken punctuation macros to punctuation characters",
    )
    parser.add_argument(
        "--no-rescore",
        action="store_true",
        help="Disable acoustic and Conformer LM rescoring",
    )
    parser.add_argument(
        "--enhancer",
        choices=["auto", "on", "off"],
        default="auto",
        help="VOICE_CLEANER denoiser policy",
    )
    parser.add_argument(
        "--extra-args",
        default="",
        help="Additional gasr CLI arguments",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug logging",
    )
    return parser.parse_args()


async def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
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
        extra_args=shlex.split(args.extra_args) if args.extra_args else [],
    )

    model_dir = config.resolve_model_dir()
    if not config.binary_path.is_file():
        _LOGGER.critical("gasr binary not found at %s", config.binary_path)
        sys.exit(1)
    if not (model_dir / "conch_en_us.bin").is_file():
        _LOGGER.critical("conch_en_us.bin not found in %s", model_dir)
        sys.exit(1)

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
