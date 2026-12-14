# Changelog

All notable changes to this project are documented here: the changes since the last
release in this file, each release in a file of its own under
[docs/changelog](docs/changelog) (moved there when it is released). The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Entries that finish a backlog
item keep its number (`Bn`, `Dn`; open items are in [docs/backlog.md](docs/backlog.md));
the full reports of the inference engine are in
[docs/native-inference.md](docs/native-inference.md).

## [Unreleased]

### Added

- **Speech recognition on the CPU** (`mormot.ai.asr`, `.asr.native`,
  `mormot.ai.infer.audio`, `.infer.model.qwen3asr`, `.infer.asr.qwen3`, demo
  `demos/asr/transcribe`; backlog B30, slices A0-A4 of
  [docs/native-asr.md](docs/native-asr.md)): Qwen3-ASR-0.6B from a WAV file or samples
  to text, 30 languages detected or forced, an optional context, long audio cut at quiet
  moments. The WAV reader is checked against soundfile, the resampler against
  `librosa.resample`, both log-mel front ends (Qwen3-ASR, Parakeet), the encoder and the
  text handling against transformers 5.19.0, the input gain against the `qwen-asr`
  package 0.0.6.
- Test `SilentClientDisconnectIsReported`: a client that closes while the stream is silent
  is seen by polling `AsyncResponsePending()` alone, within a second (Linux 7-14 ms, Windows
  16 ms).

### Changed

- `tests/test.net.asyncstream.pas` asserts what it only measured before, now that mORMot2
  fixed both Linux findings (#870, #871): `AsyncResponseEnd` returns within a second with
  unread data, and every start attempted inside `Request()` is answered `acrBackpressure`.
  The test needs mORMot2 81b1ef8f0 or later.

### Fixed

- `ChatStructured` (`mormot.ai.llm.structured`) and several tests and demos kept a
  `PDocVariantData` into the variant returned by a function (`_Json`, `_JsonFast`,
  `_JsonFastFloat`, `GetValueOrNull`) and used it in later statements, after that
  temporary value could already be gone. The parsed value now lives in a local variable,
  or `GetAsDocVariantSafe` points into the owning document
  ([#5](https://github.com/landrix/mormot2-ai/issues/5), reported with an access
  violation in `TTestMcpCore.InputRequiredRoundTrip` under FPC 3.2.5).
- FPC 3.2.4 warnings about uninitialised managed function results in
  `mormot.ai.llm.native` and two test units.

## Releases

- [0.1.0](docs/changelog/0.1.0.md) - 2026-12-06

[Unreleased]: https://github.com/landrix/mormot2-ai/compare/v0.1.0...HEAD
