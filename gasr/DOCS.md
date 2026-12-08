# Home Assistant Add-on: gasr

Fast, standalone English (`en` / `en-US`) speech-to-text using [gasr](https://github.com/biemster/gasr) (pure-C11 Conformer-Transducer engine for Google SODA `en_us`) over the Wyoming protocol.

## How to use

1. Install and start the **gasr** add-on.
2. Home Assistant automatically discovers the service via **Settings → Devices & services → Wyoming**. Click **Configure** to add it.
3. Select **gasr** as the Speech-to-Text engine in your **Assist** voice pipeline (**Settings → Voice assistants**).

> Note: `gasr` only supports English (`en` / `en-US`). Make sure your Assist pipeline language is set to English.

## Configuration

### Option: `mode`
Selects the SODA decoding profile:
- `continuous` *(default)*: Dictation / far-field (`domain_id=2`, denoiser off by default).
- `short`: Short voice commands (`domain_id=1`, denoiser on by default).
- `natcon`: Natural conversation (`domain_id=1`, denoiser on, `large_natcon` vocabulary).

### Option: `chunk_t`
Pass-1 Conformer chunk size (`1`, `2`, `4`, or `8` frames at `60 ms`/frame).

### Option: `casc_chunk_t`
Pass-2 Cascaded Conformer chunk size (`1`, `2`, `4`, or `8`). Pairing `chunk_t: "1"`, `casc_chunk_t: "4"`, and `no_pass2_live: true` runs lightweight Pass-1 frames while audio streams and bursts Pass-2 at utterance end.

### Option: `no_pass2_live`
When `true` *(default)*, defers Pass-2 Cascaded Conformer and beam search until `AudioStop`.

### Option: `spoken_punct`
Converts spoken punctuation macros (`period`, `comma`, `question-mark`, etc.) into punctuation characters.

### Option: `no_rescore`
Disables acoustic + Conformer LM rescoring at utterance flush.

### Option: `enhancer`
Controls the `VOICE_CLEANER` mel-domain speech denoiser:
- `auto` *(default)*: Off for `continuous`, on for `short` and `natcon`.
- `on`: Always enable `--enhancer`.
- `off`: Always pass `--no-enhancer`.

### Option: `debug_logging`
Enables debug logs including intermediate Pass-1 partials, `gasr` stderr output, and real-time factor (`rtf`) timings.

### Option: `extra_args` (optional)
Additional command-line flags appended to the `gasr` invocation (e.g., `--prior-w 0.26 --domain 1`).

## Hardware requirements

- Supported architectures: `amd64` and `aarch64` (64-bit).
- Uses runtime CPUID dispatch (`AVX2`/`FMA` on x86-64, `NEON` on ARM64).
