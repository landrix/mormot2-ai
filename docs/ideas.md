# Ideas — no deadline

Thoughts that are not yet a backlog entry: no plan, no commitment. When an idea becomes
concrete, it moves to [backlog.md](backlog.md) and is struck from here.

## Speech output on the CPU: Kokoro-82M (noted 2026-10-19)

Reason: neural-api speaks text with Kokoro-82M entirely in FPC and without a GPU
(`neuralkokorosession`, example `examples/KokoroTTS`; only as a hint that it can be done - LGPL,
not a template for code).

- **Model:** hexgrad/Kokoro-82M (Apache-2.0), StyleTTS2 with an iSTFTNet vocoder, 82 million
  parameters; voices as style vectors. Not a decoder in the sense of phase D: a new
  model class (text encoder, duration/prosody prediction, vocoder with inverse STFT).
- **Pronunciation conversion (G2P):** Kokoro expects phonemes. hexgrad/misaki provides dictionaries
  and rules (Apache-2.0); the usual fallback for unknown words is espeak-ng - **GPL**,
  so it would not be an option. For German, our own work would be needed (misaki mainly covers
  English).
- **Scope:** flydev builds Qwen3-TTS on mormot2-ai (`flydev-fr/mormot2-qwen-tts`, GPU,
  multilingual); what he needed is in [the 0.1.0 changelog](changelog/0.1.0.md) B14
  and B18 (done). Kokoro would be the small counterpart: CPU, fast, few voices.
- **What could be reused:** safetensors loader, the CPU's linear/conv kernels, threads.
  New: 1-D convolution in width, LSTM, AdaIN, inverse STFT, the G2P stage.
- **Open:** demand (who needs speech output in a trades app?), a licensing route for G2P
  without GPL, the German language.
