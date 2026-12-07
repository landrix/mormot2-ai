# Changelog

All notable changes to this project are documented here: the changes since the last
release in this file, each release in a file of its own under
[docs/changelog](docs/changelog) (moved there when it is released). The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Entries that finish a backlog
item keep its number (`Bn`, `Dn`; open items are in [docs/backlog.md](docs/backlog.md));
the full reports of the inference engine are in
[docs/native-inference.md](docs/native-inference.md).

## [Unreleased]

### Changed

- `tests/test.net.asyncstream.pas` asserts what it only measured before, now that mORMot2
  fixed both Linux findings (#870, #871): `AsyncResponseEnd` returns within a second with
  unread data, and every start attempted inside `Request()` is answered `acrBackpressure`.
  The test needs mORMot2 81b1ef8f0 or later.

### Added

- Test `SilentClientDisconnectIsReported`: a client that closes while the stream is silent
  is seen by polling `AsyncResponsePending()` alone, within a second (Linux 7-14 ms, Windows
  16 ms).

## Releases

- [0.1.0](docs/changelog/0.1.0.md) - 2026-12-06

[Unreleased]: https://github.com/landrix/mormot2-ai/compare/v0.1.0...HEAD
