"""Configuration and command builder for gasr."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List


@dataclass
class GasrConfig:
    """Runtime options for gasr inference and future enrollment extensions."""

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
    extra_args: List[str] = field(default_factory=list)

    def resolve_model_dir(self) -> Path:
        """Prefer /data/models if custom models exist there, otherwise use baked /models."""
        override_dir = self.data_dir / "models"
        if (override_dir / "conch_en_us.bin").is_file():
            return override_dir
        return self.model_dir

    @property
    def enrollment_dir(self) -> Path:
        """Directory under /data reserved for future speaker enrollment profiles."""
        return self.data_dir / "enrollment"

    def build_command(self) -> List[str]:
        """Construct the gasr subprocess command line for a single streaming utterance."""
        cmd = [
            str(self.binary_path),
            str(self.resolve_model_dir()),
            "--stdin",
            "--no-vad",
            "--jsonl",
            "--mode",
            self.mode,
            "--chunk-t",
            str(self.chunk_t),
            "--casc-chunk-t",
            str(self.casc_chunk_t),
        ]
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
        if self.extra_args:
            cmd.extend(self.extra_args)
        return cmd
