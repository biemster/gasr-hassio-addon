# Changelog

## 1.0.4

- Enable VAD for partial transcripts in Live Stream Test

## 1.0.3

- attach gasr stdout to pseudo terminal for partial transcripts

## 1.0.2

- Add streaming test to gasr Voice Ingress web UI

## 1.0.1

- fix initial value of vm_thresh parameter

## 1.0

- Initial release wrapping `gasr` (SODA `en_us` Conformer-Transducer) as a Home Assistant Wyoming STT add-on (`amd64` and `aarch64`).
- Baked `/models` via multi-stage build with zero C compiler in either stage.
- Added configurable UI options for `mode`, `chunk_t`, `casc_chunk_t`, `no_pass2_live`, `spoken_punct`, `no_rescore`, `enhancer`, `debug_logging`, and `extra_args`.
- Added automatic Home Assistant Wyoming service discovery on port `10300`.
