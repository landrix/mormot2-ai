# Native speech recognition (ASR) — plan

Status: 2026-12-16. Plan reviewed by Codex (findings worked in below).
A1 done in code (`mormot.ai.infer.audio`: WAV, gain, resampler, both log-mel front ends,
checked against `asr-frontend`, `asr-audio` and the speech clips of `asr-qwen3`). A2 done:
the Qwen3-ASR-0.6B decoder, fed with the reference's prompt and projector rows, gives
transformers' greedy tokens on both clips, forced German and auto-detected. A3 done on the
CPU (`mormot.ai.infer.model.qwen3asr`): WAV -> front end -> encoder -> decoder gives the
reference's tokens on both clips. A4 done (`mormot.ai.asr`, `mormot.ai.asr.native`,
`mormot.ai.infer.asr.qwen3`, demo `demos/asr/transcribe`): prompt and text handling checked
against `asr-qwen3-text`, `TranscribeWav` gives the processor's parsed text on all four
cases, long audio is cut at quiet moments by our rule, the input gain is bit for bit that
of the `qwen-asr` package (`asr-qwen-asr`). A5 step 1 done (2026-12-16, branch
`feat/asr-a5`): the decoder runs on Vulkan or CUDA (`TNativeAsrQwen3.Device`) with the
same texts as on the CPU, and in Q8_0 on the CPU; the encoder stays on the CPU. A6 done
(2026-12-16, branch `feat/asr-a6`): Qwen3-ASR-1.7B runs with the same code and passes
every check of the 0.6B model against its own reference (`asr-qwen3-1.7b`). B1 to B3
done (2026-12-16, branch `feat/asr-b`, `mormot.ai.infer.model.parakeet`): Parakeet TDT
0.6B v3 on the CPU - our front end, the FastConformer encoder, the TDT decoder and the
text give every step, duration and text of transformers on both clips and on a cut
of the short one with a padded encoder row (`asr-parakeet`).
B4 done (2026-12-16, on main): `TNativeAsrParakeet` behind `IAsrTranscriber`, demo, and
Parakeet Ultra with the same code (`asr-parakeet-ultra`). Next: a GPU encoder only if
measurements ask for it (see A5).
The speech clips of A0 are the author's own recordings under CC0 1.0 (NOTICE).

## Goal

Transcribe audio locally with the native engine (no Python, no llama.cpp), on the same
platforms and compilers as the decoder (FPC and Delphi 7 to 13; CPU, Vulkan, CUDA). Two
model families, in this order:

1. **Qwen3-ASR** (Alibaba Qwen, Apache-2.0): 0.6B first, then 1.7B. Audio encoder + a
   plain Qwen3 decoder, so most of it runs on what the engine already has.
2. **Parakeet TDT 0.6B v3** (NVIDIA, CC-BY-4.0) and its post-trained variant
   **Parakeet Ultra** (`moondream/parakeet-ultra`, CC-BY-4.0, same network and
   tokenizer, extra `vad_head.*`). New model family: FastConformer encoder + TDT
   transducer (LSTM prediction net, joint net).

Canary 1B v2 is out of scope for now (FastConformer encoder as Parakeet + transformer
decoder with cross-attention); it becomes cheap once phase B exists.

Why this order: Qwen3-ASR reuses the Qwen3 decoder on all backends, the tokenizer, the
safetensors loader, `TDecoderModel.CreateStack` and `ForwardEmbeds` (B14). Parakeet needs
an entirely new encoder and decoder. On German FLEURS (one harness, Handy's Q8_0 GGUF
cards) the 1.7B is at least as good as Parakeet Ultra: Qwen3-ASR 1.7B 4.25, Canary 1B v2
4.46, Parakeet Ultra 4.58, Parakeet v3 5.24, Qwen3-ASR 0.6B 6.80 (WER %). Parakeet is the
faster model (smaller, non-autoregressive encoder output, tiny decoder), which matters for
live dictation on weak hardware.

## Facts the plan rests on

Researched 2026-12-07 from the model repositories, the reference code and the papers (see
"Sources"). What a slice relies on is checked there against a numerical oracle;
statements about how other tools behave stay out of this repository until an oracle run
shows them (the research notes on them are kept locally).

### Qwen3-ASR

- Checkpoints: two families with different tensor names. We use the **`-hf` repos**
  (`Qwen/Qwen3-ASR-0.6B-hf`, `Qwen/Qwen3-ASR-1.7B-hf`; single `model.safetensors`, BF16,
  `tokenizer.json`): transformers 5.19 of our reference environment loads the 0.6B one
  (dataset `asr-qwen3`); the 1.7B one is checked in A6. The original repos (`thinker.*`
  names) belong to the separate package `qwen-asr` (only its input handling is run, as an
  oracle); one name scheme is enough.
- Front end (Whisper large-v3 style): 16 kHz mono; periodic Hann 400, n_fft 400, hop 160,
  `center=True` with reflect padding, last frame dropped (T = n div 160); power spectrum;
  128 mel filters Slaney scale + Slaney norm, 0..8000 Hz; `log10(max(x,1e-10))`,
  `max(x, max_all - 8)`, `(x + 4) / 4`. No padding to 30 s; clips < 0.5 s are padded to
  0.5 s. Checked: dataset `asr-frontend`.
- Encoder ("AuT"): mel split into 1 s chunks of 100 frames (tail zero-padded to 100 in
  normalised space); per chunk three Conv2d(k3, s2, p1) 1→480→480→480 + exact GELU →
  (480, 16 freq, 13 time) → flatten `c*16+f` → Linear 7680→d (no bias) → sinusoidal
  positions 0..12 restarting per chunk (concat sin, cos). Valid tokens per chunk from the
  three stride formulas; N = 13·(T div 100) + c(T mod 100). Then pre-LN transformer
  layers (bias on q, k, v, out; LayerNorm eps 1e-5; exact GELU FFN), **block-diagonal
  attention in windows of 104 tokens (8 s)**, `ln_post`, projector Linear→GELU→Linear to
  the LLM hidden size. 0.6B: d 896, 18 layers, 14 heads; 1.7B: d 1024, 24 layers, 16 heads.
- Decoder: plain Qwen3 (0.6B: hidden 1024; 1.7B: hidden 2048; 28 layers, 16/8 heads,
  head_dim 128, rope theta 1e6, tied embeddings). The `-hf` config says
  `rope_type: default`; our plain 1-D RoPE gives the reference's tokens (`asr-qwen3`).
  The mrope fields of the original config are not used here. Prefix
  `model.language_model.`, projector `model.multi_modal_projector.linear_{1,2}`, encoder
  `model.audio_tower.`.
- Prompt: `<|im_start|>system\n{context}<|im_end|>\n<|im_start|>user\n<|audio_start|>`
  + N × `<|audio_pad|>` (rows replaced by the encoder output) + `<|audio_end|><|im_end|>\n<|im_start|>assistant\n`.
  Output `language German<asr_text>…`; forced language by prefilling
  `language German<asr_text>`. Greedy; stop on `<|im_end|>` / `<|endoftext|>` (the
  `eos_token_id` of `generation_config.json`; the test clips all end on `<|im_end|>`).
  `<asr_text>` and `<non_speech>` are added tokens with special=false.
- Long audio, our rule (`AsrSplit`, A4): pieces of at most `PieceSeconds` (default 30 s);
  each cut lies in the last 30 % of its piece, at the middle of the quietest 0.2 s window
  (five frames of 40 ms, sum of squares; of equal windows the latest). The texts are
  joined with a space, without one for Chinese, Cantonese, Japanese and Thai
  (`AsrJoin`). The rule is ours and is judged by its own tests and the word errors on the
  long clip. The `qwen-asr` package 0.0.6 cuts differently (oracle
  `tools/infer-ref/oracle_qwen_asr.py`, recorded in the manifest of `asr-qwen-asr`):
  `split_audio_into_chunks` searches the cut on both sides of the nominal one (parameter
  defaults `search_expand_sec` 5.0, `min_window_ms` 100), so a piece can be longer than
  the limit - with 8 s the long clip becomes 7.57 s, 10.08 s and a 0.1 s tail padded with
  zeros to 0.5 s (ours: 7.58 s, 5.70 s, 4.47 s); on noise with one silent gap a gap at
  11 s ends the first piece there, gaps at 14 s and 2.5 s are not reached. Which limit
  the package passes when it transcribes was not run.
  Ours stays (decided 2026-12-07): no piece is longer than `PieceSeconds`, which bounds
  working memory and latency. How the package joins the texts was not run.
  Known limit: the last piece can be as short as half a window (0.1 s, padded to 0.5 s
  by the front end) when the quietest window lies at the very end; not seen to matter
  yet. Language names are matched with ASCII case folding only (our decision; the
  30 names and codes are ASCII).
  Word timestamps would need the separate aligner model Qwen3-ForcedAligner-0.6B — not
  planned.
- Input gain (`InferAudioLimitPeak`): channels averaged, divided by the peak **only if
  the peak exceeds 1** (then clipped to [-1, 1], which changes no finite value); quiet
  audio is not raised. Bit for bit as `float_range_normalize` of `qwen-asr` 0.0.6 on nine cases (`asr-qwen-asr`,
  `TTestInferAudio.LimitPeakQwenAsr`; multiplying by the reciprocal instead fails two).
- Token count per 100-frame chunk with r valid frames: `(r + 7) div 8`, so
  N = 13·(T div 100) + ((T mod 100) + 7) div 8.

### Parakeet TDT 0.6B v3 / Ultra

- Checkpoints: HF `model.safetensors` with transformers names (v3: F32; Ultra: F16 weights,
  F32 norms), `tokenizer.json` (SentencePiece BPE, 8192 pieces + blank 8192). Reference:
  transformers `ParakeetForTDT` in 5.19; NeMo as a second, independent oracle.
- Front end: pre-emphasis 0.97; symmetric Hann 400 centred in n_fft 512; hop 160;
  `center=True` with **zero** padding; power; 128 mel Slaney/Slaney; natural
  `log(x + 2^-24)`; per-feature normalisation over the valid frames (n div 160) with
  N−1 std and `+1e-5` on the std; invalid frames zeroed. No dither at inference.
  Checked: dataset `asr-frontend`.
- Encoder: dw_striding subsampling ×8 (Conv2d 1→256 + ReLU, then twice depthwise 3×3 s2 +
  pointwise 1×1 + ReLU, flatten `c*16+f`, Linear 4096→1024); 24 FastConformer layers,
  d 1024, 8 heads × 128: `x += ½FF1(LN)`, `x += RelPosAttn(LN)`, `x += Conv(LN)`,
  `x += ½FF2(LN)`, `x = LN(x)`; FF without biases, SiLU; attention without biases, with
  per-layer `bias_u`/`bias_v`, `relative_k_proj`, Transformer-XL rel_shift, interleaved
  sin/cos relative positions; conv module pointwise 1024→2048 + GLU, depthwise k9,
  BatchNorm (fold), SiLU, pointwise. Full attention (local attention [256,256] only for
  very long audio).
- TDT decoder: embedding 8193×640 (blank row zero), 2-layer LSTM 640, joint
  `head(ReLU(enc_proj(f) + pred_proj(g)))` → 8193 token/blank logits + 5 duration logits
  (durations 0..4). Greedy: blank does not advance the LSTM; `t += duration`. One encoder
  frame = 80 ms (timestamps come free; the frame is recorded before advancing).
  Corner cases, our rules since B3: the search starts with the blank from the zero LSTM
  state; a blank of duration 0 advances 1 frame; any other token of duration 0 stays on
  its frame, with no limit of tokens per frame (`max_symbols_per_step` only bounds the
  length: 10 steps per encoder row of the whole input, the start token counted);
  the end token of `generation_config.json` ends the search (v3: `<|endoftext|>`, id 3;
  Ultra has none, see B4); the argmax takes the first of equal values.
  Only the list of durations 0, 1, 2 ... is accepted (the duration logit's index is the
  number of frames; another list is refused when the model loads).
  What the reference data back: every step and duration of the three cases in
  `asr-parakeet` - among them chains of up to two words of duration 0 on one row. None
  of the cases ends on the end token or on the length bound, and the data cannot show a
  blank of duration 0 (a blank that advances one frame is stored with duration 1 by both
  sides, whatever the joint predicted); those rules are tested only on scripted networks (`ParakeetGreedyCorners`),
  which check our code, not transformers. The rule for ties is not tested at all (the
  scripted networks hand over the chosen indices; whether the reference steps met a
  tie is not known, the data keep the logits of the first step only).
  Cross-check with NeMo (2026-12-16, `tools/infer-ref/oracle_nemo_parakeet.py`, nemo_toolkit
  3.0.0, torch 2.15.0, the `.nemo` file of the same revision, sha256
  `3cbdc85877e668ca7b82d0d56770eb1fac76691f55d6b97545e8d61ca588d10d`): with both greedy
  strategies (`greedy_batch`, the checkpoint's own, and `greedy`; two different decoder
  classes) the tokens other than the blank, the frame of each and the text of the three
  cases equal `asr-parakeet` - the tokens of duration 0 in `de_long` and `de_cut`
  included. The comparison covers these, not the full sequence of steps and durations.
  None of the reference searches ends on the end token or reaches the length bound; the
  comparison does not establish how NeMo handles blanks of duration 0 or ties.
- Tokenizer: `tokenizer.json` with a `Metaspace` decoder; the existing SentencePiece-BPE
  class (built for Gemma) refuses that pipeline. Parakeet only needs id → text:
  `TParakeetText` joins the pieces, U+2581 becomes a space, the space the first piece
  starts with is dropped; a vocabulary with U+2581 inside a piece is refused, so the
  space falls exactly where a piece begins with it. Our rule: the control tokens give no
  text - an added token marked special or reading `<...>` (`<unk>`, `<pad>`,
  `<|endoftext|>`, `<|nospeech|>` ...); the other added tokens give their piece. In the
  `tokenizer.json` of v3 and of Ultra those are the digits 0 to 9 (ids 234 to 243,
  special=false): the reference text of `de_long` in `asr-parakeet-ultra` holds "15 mm",
  and ours gives the same (B4 found this; the clips of `asr-parakeet` hold no digit). An added token whose content is not its piece, or one listed twice, is refused. Both
  manifests also keep six decodings of the processor (`decodes`, `skip_special_tokens=True`):
  ours give the same text except for the control tokens that are not special, which the
  processor prints (`Im<|nospeech|>4`) and our rule drops (`Im4`).
- Memory: full attention over 20 min = 15,000 frames is a 7.2 GB score tensor for eight
  heads in F32 (the relative scores before the shift almost twice that). The model card
  names local attention [256, 256] for long audio. B2 never holds the whole tensor: each
  head computes its scores in blocks of 64 query rows, the subsampling runs in pieces of
  32 output rows, so the working memory of `Encode` grows with the length at about
  90 KB per encoder row (11 KB per input frame; 1.3 GB for 20 minutes; counted from its
  buffers, not measured) besides the 2.5 GB of weights. Long audio is still split (A4) for the transcriber; local attention
  only if needed.

## Engine pieces

| Piece | Exists | New |
|---|---|---|
| safetensors parser F32/BF16/F16, Q8_0 on load for decoder matrices | yes | encoder weights: a shape-checked conversion path incl. F16 from safetensors (Parakeet Ultra mixes F16 and F32) |
| BPE tokenizer (`tokenizer.json`) | yes; added tokens are deliberately not matched by `Encode` | the prompt is assembled from structural ids (`TokenId`) + encoded text; `<asr_text>`/`<non_speech>` kept when decoding |
| Qwen3 decoder CPU/Vulkan/CUDA, `CreateStack`, `ForwardEmbeds` | yes: single-head `CreateStack` with config path `text_config`, prefix `model.language_model.`, embedding and head both `embed_tokens.weight` (tied) | — |
| LayerNorm, GELU (erf), bidirectional attention (XLM-R) | yes; on the generic Vulkan/CUDA backends only `Linear` is offloaded | windows: one attention call per 104-token window, no mask kernel; the encoder stays on the CPU (A5), device kernels only if needed |
| WAV reader, resampler, DFT, mel filterbank, log-mel variants | yes (A1, `mormot.ai.infer.audio`) | — |
| Conv2d 3×3 s2 (im2col + matmul), depthwise Conv1d/Conv2d, GLU, BatchNorm fold | yes (A3, B2) | — |
| Relative-position attention + rel_shift | yes (B2, `ParakeetAttention`) | — |
| LSTM cell, joint net, TDT greedy loop | yes (B3, `TParakeetDecoder`, `TParakeetGreedy`) | — |
| SentencePiece BPE detokenizer for Parakeet | yes (B3, `TParakeetText`: id → text only; `tokenizer.spbpe` refuses the Metaspace pipeline) | — |

DFT instead of FFT: 400-point (Qwen) and 512-point (Parakeet) frames at 100 frames/s cost
16 to 26 M multiply-adds per second of audio as a plain DFT; the second and third
convolutions of the Qwen encoder cost ~2.1 G per second of audio. So the DFT stays plain
(in double, see A1) and the convolutions are what to measure and tile (im2col in blocks,
the existing worker pool, scratch per call).

Platforms: Delphi 7 / Win32 builds everything and runs the small fixtures; real
checkpoints run on 64-bit only: the weights widened to floats (about 3.1 GB for the
0.6B model, whose BF16 file has 1.56 GB) do not fit a 32-bit address space. The decoder
runs on Vulkan and CUDA through the existing
`TQwen3Vulkan` / `TQwen3Cuda` devices; front end and encoder run on the CPU everywhere. Checked with the real model on Windows
(Vulkan, CUDA) and macOS (Vulkan via MoltenVK).

## Public API (A4)

`mormot.ai.asr` (interface) + `mormot.ai.asr.native` (engine binding), in the style of
`mormot.ai.embed.native` / `mormot.ai.llm.native`:

- `IAsrTranscriber.Transcribe(aSamples, aCount, aSampleRate, aOptions, out aResult)`:
  mono float samples at any rate (resampled to 16 kHz); `TranscribeWav` takes a RIFF/WAVE
  file in memory (channels averaged).
- `TAsrOptions`: language (code or name, '' = detected), context text, `PieceSeconds`
  (default 30, 1 to 300), `MaxNewTokens` (default 512). Parakeet is not told the
  language (it is reported as given, any text) and ignores the context; its
  `MaxNewTokens` counts the tokens that give text.
- `TAsrResult`: text, language, pieces (start/end, text, language, tokens, complete),
  audio length, encoder and decoding time, tokens. A piece is not complete when it hit
  `MaxNewTokens`, or (Parakeet) when the search stopped at its length bound.
- Long audio is split inside `Transcribe` by `AsrSplit` and joined by `AsrJoin`.
- Later, outside this plan: OpenAI-wire `/v1/audio/transcriptions` in the gateway / MCP
  tool; Parakeet word times as an extension of `TAsrPiece`.

## Phases

Each slice: oracle data under `tests/data/infer-ref/`, tests, build on FPC and Delphi 13,
Delphi 7 in the last run of a slice, review by Claude finders + Codex, docs (README,
this file, backlog, UPSTREAM_BASE/NOTICE with pinned revisions) before the commit.

### Phase A — Qwen3-ASR

- **A0 Test audio and oracle environment.** Reference environment as for the decoder:
  transformers **5.19.0** (CPU float32) is the executable reference of every slice; where
  a slice compares with the `qwen-asr` package (gain, splitting) it pins the version and
  runs it (A4: `qwen-asr` 0.0.6 in its own venv, `tools/infer-ref/requirements-qwen-asr.txt`). The model oracles run on the Mac (same packages as `requirements.txt`, laptop
  WSL too small). Test clips: two German recordings by a contributor with transcripts
  (4.9 s and 17.7 s, recorded as AAC 48 kHz stereo; in the repository as 16 kHz mono
  PCM16 WAV), plus silence and a < 1 s cut. Pin model revisions and SHA-256.
- **A1 Audio front end** (shared with B1), done: WAV reader (PCM 8/16/24/32, float 32/64,
  plain and extensible, exactly libsndfile's samples), channel mix, our gain rule,
  resampler (windowed sinc; against librosa/soxr away from the 80 samples at each end:
  <= 3.6e-6 down to 16 kHz, <= 4.4e-4 up from 8 and 11.025 kHz; at the ends, where each
  pads the signal its own way, <= 0.084; a tone above Nyquist vanishes, an impulse keeps
  its place; reductions beyond 64:1 refused), DFT in double, Slaney mel filterbank, both log-mel variants. Findings: the
  reference spectrum is float32, so bins ~110 dB below their frame carry its rounding
  (compared as mel power with a tolerance relative to the frame); the normalisation of transformers' `ParakeetFeatureExtractor`
  of a constant bin (silence) divides float32 noise by 1e-5 in the reference (-0.16
  everywhere) where the exact answer is 0 — ours gives 0; its effect on the encoder and
  on blank emission is not checked (the cases of B2/B3 are speech). With fewer than two valid frames the std counts
  as 0 (our decision; what the reference does there is not checked). On the speech clips (`asr-qwen3`) the
  Whisper-style features match the processor's within 4.3e-5.
- **A2 Decoder splice first** (needs no encoder of ours), done: `CreateStack(folder,
  backend, 'text_config', 'model.language_model.', <embed_tokens>, <embed_tokens>)` (the
  head tied to the embedding); the processor's prompt ids become rows (`Embed`, the
  projector rows of the oracle in place of the `<|audio_pad|>` ids) for one
  `ForwardEmbeds`, then greedy steps with `Forward`. Oracle `asr-qwen3` (transformers
  5.19.0, CPU float32, eager attention, on the Mac): prompt ids, features, encoder stages,
  projector rows, first-step logits, greedy tokens, for both clips with forced German
  (the prompt ends with `language German<asr_text>`) and with the model's own language
  detection. Result (`tests/test.infer.asr.pas`): first-step logits of the short clip
  (the dataset keeps them for it only) within 7.0e-5 (forced) and 1.7e-4 (auto), all
  four greedy sequences token-identical with the
  reference up to `<|im_end|>`. The prompt ids still come from the reference: building
  them (chat template + tokenizer) moves to A4. What the model hears is its own: on the
  long clip it writes "Kupferrohre" and "Absperventile" where "Kupferrohr" and
  "Absperrventile" were spoken - the reference does the same.
- **A3 Audio encoder on CPU**: chunking, Conv2d via im2col + matmul, positions, layers in
  104-token windows (one attention call per window), `ln_post`, projector. Oracle:
  per-stage dumps (after conv_out + positions, layers 0/8/17, `ln_post`, projector) on the 0.6B; clips
  < 8 s and > 8 s, 799/800/801 valid frames, and a perturbation confined to the second
  window that must not change the first. Then the full chain: post-processing as the
  reference (strip, repetition collapse, `language …<asr_text>` split). First
  end-to-end transcription. Real-time factor measured here.
  Done (`TQwen3AsrEncoder` in `mormot.ai.infer.model.qwen3asr`, BF16 widened to F32 at
  load; `tests/test.infer.asr.pas`): every stage against `asr-qwen3` (rows entering
  layer 0, layers 0/8/17, `ln_post`, projector; the reference's features in) within
  1e-4, the projector within 1.8e-6; the long clip cut to 799/800/801 valid frames (104,
  104, 105 rows - the last one alone in a second window) from our own features within
  4.8e-6; a change from frame 800 on leaves the 104 rows of the first window bit for bit
  and changes the rest. End to end, from the WAV through our front end, encoder and the
  decoder: the audio rows within 1.2e-6 of the reference's, all four greedy sequences
  token-identical with it. Frames past the valid ones count as zero whatever the caller
  passes there (checked with garbage in the padding). Front end plus
  encoder take 0.64 s for the 17.75 s clip on the Mac (FPC, CPU, unoptimised im2col per
  chunk); the decoding is timed in A4. Counterproof: attention over the whole sequence
  instead of windows fails the stage and window checks - while the greedy text of the
  long clip stays the same, so a transcript alone does not prove the encoder. Moved to
  A4: the prompt from our tokenizer and the text post-processing.
- **A4 API and long audio** (done): `mormot.ai.asr` (`IAsrTranscriber`, `TAsrOptions`,
  `TAsrResult` with pieces, `AsrSplit`, `AsrJoin`), `mormot.ai.asr.native`
  (`TNativeAsrQwen3`: front end, encoder, prompt with the audio rows in place of the pads,
  greedy decoding up to `<|im_end|>`/`<|endoftext|>`, text parsed) and
  `mormot.ai.infer.asr.qwen3` (`TQwen3AsrText`: prompt from the chat template, language
  names, decoding with `skip_special_tokens`, U+FFFD replacement; `Qwen3AsrParse` with the
  repetition fix). Result:
  - `asr-qwen3-text` (transformers 5.19.0 processor and tokenizer, no weights): 30
    language names, prompts with and without context and forced language, 34 outputs
    parsed, 19 repetition cases, 13 decodings incl. invalid UTF-8 - all equal.
  - `TranscribeWav` on the four cases of `asr-qwen3`: the processor's parsed text, the
    language German, the greedy tokens minus the stop token.
  - Mac M2, FPC, CPU, F32: 17.75 s clip in 0.67-0.71 s encoder plus 1.8-2.4 s decoding
    (32-44 tokens/s), real-time factor 0.14-0.17. In pieces of 8 s the long clip is cut
    at 7.58 s and 13.28 s (the second at the very start of its search range, 5.7 s into
    its piece) with one word error, two in one piece.
  - Delphi 13 / Win64 with the model (RTX machine, i9-14900K, CPU): the same texts and
    token counts, 12-14 tokens/s decoding (FPC on the M2 is faster). Delphi 7 / Win32
    runs everything but the model tests (10,550 assertions).
  - Context: "Kupferrohr, Absperrventil, Pressfitting, Eckventil" makes the model write
    "Kupferrohr" correctly.
  - Counterproofs: three mutations of the text unit fail 2, 2 and 8 checks.
  - `qwen-asr` 0.0.6 run as an oracle (no model): its gain equals ours bit for bit, its
    splitting differs (see "Long audio" above).
  - Tested with the model: refused input, no samples, the token limit (one token, the
    piece not complete), the context, the pieces of the long clip joined without gaps.
  Working memory: one piece of at most 300 s goes through the front end at a time;
  the signal is held as the caller's samples (`TranscribeWav`: the WAV bytes and the
  decoded floats) plus our resampled, peak-limited copy - for 20 minutes of 16 kHz mono
  PCM16 about 38 + 77 + 77 MB. Concurrent calls on one instance make their copies
  before they wait for the lock.
  Review (Claude + Codex) worked in: prompt length checked against the positions of
  the decoder before the rows are allocated, the token buffer grows with the tokens,
  greedy choice among the tokenizer's ids only (the head has 231 rows past them that
  decode to nothing), non-finite samples and out-of-range options refused (NaN by its
  bits), the resampler holds an overshoot past the single range at the largest single
  (our rule; the full-scale cases of the resampler and transcription tests fail
  without it), overflow bounds in the
  text helpers, `AsrSplit` refuses windows that are no multiple of 5 or do not fit its
  search range.
- **A5 GPU** — step 1 done (2026-12-16): the decoder on the GPU, the encoder measured.
  `TNativeAsrQwen3.Device` takes a `TQwen3Vulkan` or `TQwen3Cuda` of `Decoder` (owned,
  swapped under the transcription lock, a device of another model refused); the demo
  takes `--vulkan` / `--cuda`. A new constructor argument loads the decoder weights in
  Q8_0 (`--q8`): a quarter of the memory of F32, tokens may differ from the reference.
  Checks (`Qwen3AsrTranscribeDevice`, `Qwen3AsrTranscribeQ8`): on Vulkan, CUDA and back
  on the CPU every case gives the parsed text and token count of the reference, the
  device is the decoder's and its operation counter moves; Q8_0 within one word error
  per case (measured: none).

  Decode time of `de_long` (17.75 s of audio, 77 tokens, forced German; the time
  includes the prefill of the ~250-row prompt):

  | Machine, compiler | CPU F32 | CPU Q8_0 | Vulkan | CUDA | encoder (CPU) |
  |---|---|---|---|---|---|
  | i9-14900K + RTX 5090, Delphi 13 | 5.94 s | 3.18 s | 0.48 s | 0.33 s | 1.06 s |
  | same machine, FPC 3.2.2 Win64 | 7.81 s | — | 0.37 s | 0.28 s | — |
  | M5 Pro, FPC 3.2.4 | 1.69 s | 0.82 s | 0.89 s (MoltenVK) | — | 0.64 s |

  Findings: with the decoder on the GPU the encoder is the larger part on the RTX
  machine, but at 1.06 s for 17.75 s of audio it is still far below real time, so it
  stays on the CPU for now. The slow decoding with Delphi 13 seen in A4 was the
  machine, not the compiler: on the same i9, FPC decodes slower than Delphi 13; the
  CPU path reads about 2.4 GB of F32 weights per token, and Q8_0 nearly halves the
  time. On the M5 Pro the CPU in Q8_0 is as fast as Vulkan.
  Still open (step 2, only if needed): the encoder on Vulkan and CUDA via the XLM-R
  kernels + conv.
- **A6 1.7B** — done (2026-12-16). The engine needed no change: every size comes from
  `config.json` (encoder 1024 wide, 24 layers, 16 heads; decoder 2048 wide, 28 layers;
  embedding and head tied as in 0.6B). The generator takes the model as a parameter and
  writes `asr-qwen3-1.7b` (layers 0, 11 and 23 of the encoder; deterministic, made on
  the Mac); both manifests now keep the model configuration, which the tests compare the
  engine with instead of fixed 0.6B sizes. `TTestInferAsr17` inherits every test of
  `TTestInferAsr`: front end, encoder stages, first logits, greedy tokens, WAV to text,
  the transcriber on the CPU, Vulkan and CUDA, Q8_0. The one model-specific rule is the
  word the context corrects (`ContextFix`: 0.6B "Kupferrohre" -> "Kupferrohr", 1.7B
  "Absperventile" -> "Absperrventile"). Encoder stages within 1.3e-4, first logits
  within 1.4e-4, greedy tokens and texts as the reference on all four cases.

  The 1.7B model writes numbers as digits in one piece ("15", "7:30"), in words in
  pieces of 8 s; against the spoken text: 4 word errors in one piece, 1 in pieces
  (0.6B: 2 and 1). Decode time of `de_long` (17.75 s, 75 tokens, forced German, with
  the prefill of the prompt):

  | Machine, compiler | CPU F32 | CPU Q8_0 | Vulkan | CUDA | encoder (CPU) |
  |---|---|---|---|---|---|
  | i9-14900K + RTX 5090, Delphi 13 | 21.2 s | 9.54 s | 0.61 s | 0.51 s | 1.75 s |
  | same machine, FPC 3.2.2 Win64 | 18.1 s | 8.60 s | 0.52 s | 0.52 s | 1.29 s |
  | M5 Pro, FPC 3.2.4 | 4.56 s | 1.65 s | 2.20 s (MoltenVK) | — | 0.90 s |

  On the RTX machine the GPU is the way to run 1.7B (the CPU in F32 is slower than real
  time); on the M5 Pro the CPU in Q8_0 is the fastest path, faster than Vulkan.
  Not done: Q4 weights and GGUF (`ggml-org/Qwen3-ASR-*-GGUF` with `mmproj`) - optional,
  only if memory asks for it.

### Phase B — Parakeet TDT v3 / Ultra

- **B1 Front end** variant (pre-emphasis, symmetric window in 512, zero padding,
  natural log with additive guard, per-feature normalisation). Done: on the speech clips
  our features are the processor's within 3.7e-5 (`ParakeetFeatures`; the frame counts
  too: n div 160 valid, one padding frame).
- **B2 FastConformer encoder on CPU**: dw_striding subsampling, rel-pos attention with
  rel_shift, conv module (GLU, depthwise, folded BatchNorm), macaron FF. Oracle per layer;
  a three-frame case checks that query i, key j selects relative position i - j. Working
  memory budget for the attention scores.
  Done (2026-12-16, `TParakeetEncoder` in `mormot.ai.infer.model.parakeet`): the
  subsampling zeroes a step past the valid length of a stage and only the valid rows
  enter the layers (our design); the CPU backend only, because the
  attention hands per-call matrices to `Linear`. Against `asr-parakeet` (both clips and
  `de_cut`, the short clip cut to 61,440 samples: 48 valid encoder rows of 49, the last
  one padding, of which only the valid rows are compared): the layers the reference
  keeps (0, 11 and 23 of the short clip, 23 of the others) within 2.4e-4, layer 23
  within 5.7e-6, the projected rows within 2e-4, the same from our own features (FPC
  3.2.4 and 3.2.2, Delphi 13); the subsampled rows within 0.0103 (they reach 7,300,
  a value near 0 there is the difference of large float sums; the test allows 0.05 for
  that stage only, 1e-3 elsewhere). `ParakeetRelativeAttention` checks position i - j on
  three frames (key 0 wins for the first and the last query; the reverse shift fails the
  test, counter-checked) and across the blocks of 64 rows against a plain double
  computation. Memory: see the facts above.
- **B3 TDT decoder**: LSTM, joint, greedy TDT, Metaspace id → text,
  token timestamps. Oracle: token and duration sequences from transformers on the
  ordinary path; unit tests for the corners (initial predictor state, repeated blanks,
  ten consecutive duration-0 emissions, a last duration past the valid frames); one
  cross-check with NeMo.
  Done (2026-12-16), the NeMo cross-check included (see the facts above):
  `TParakeetDecoder` (embedding, LSTM,
  projector, joint), `TParakeetGreedy` (our rules, see the facts above),
  `TParakeetText`. The joint logits of the start token within 1e-4; on all three cases
  every step and duration equals the reference (27, 123 and 28 steps; `de_cut` bounds
  the search by all 49 rows and reads the 48 valid ones), from the reference's rows
  and from our own WAV -> features -> encoder; the frame of each step is the sum of the
  durations before it; the text is the processor's - on `de_long` the spoken text word
  for word (Qwen3-ASR: 2 word errors with 0.6B, 4 with 1.7B, in one piece). Corner cases
  on scripted networks: no rows, the start state, blanks, ten words of duration 0 on one
  row, the maximum length, a last duration past the valid rows, the end token, a word of
  duration 0 on the last row.

  Time for `de_long` (17.75 s of audio, CPU F32; the encoder includes the subsampling,
  the front end is not counted):

  | Machine, compiler | encoder | decoder (123 steps) |
  |---|---|---|
  | i9-14900K, FPC 3.2.2 Win64 | 1.86 s | 0.18 s |
  | same machine, Delphi 13 | 2.06 s | 0.19 s |
  | M5 Pro, FPC 3.2.4 | 1.05 s | 0.03 s |

  The steps of the decoder are single rows, so on the 24 threads of the i9 they cost
  more than on the M5 Pro; the whole clip is still 9x faster than real time there.
  The reference set `asr-parakeet` (Mac, transformers 5.19.0) is deterministic: a second
  run gives the same tensors.bin.
- **B4 Parakeet behind `IAsrTranscriber`**: done (2026-12-16, `TNativeAsrParakeet` in
  `mormot.ai.asr.native`): the input rules of `TNativeAsrQwen3` (now shared), the chain
  front end -> encoder -> greedy search -> text per piece. Our rules for the options: the
  model is not told the language, a language of the options is reported as given; the
  context is ignored; `MaxNewTokens` counts the tokens that give text (a piece cut there,
  maybe within a word, is not complete; so is a piece whose search stopped at its length
  bound before the last row); less than one frame (160 samples) gives an empty piece;
  a 32-bit process is refused. Tests (`ParakeetTranscribe`): the text and tokens of the
  reference for both clips, a second of silence gives no text, refused input, the token
  limit, language and context, `de_long` in pieces of 8 s without a word error. The demo
  `demos/asr/transcribe` picks the class by the `model_type` of `config.json`.
- **B4 Parakeet Ultra**: done (2026-12-16). The checkpoint (`moondream/parakeet-ultra`,
  revision `73175eb7aeb0d82f1e2a6b53b3aabc10a90bcd0b`) mixes F16 weights and F32 norms;
  the loader widens F16 as it does BF16, and the tensors under `vad_head.` stay unread
  (energy-based splitting from A4 instead). It ships only `config.json`,
  `model.safetensors` and `tokenizer.json`: no `generation_config.json`, no processor
  files. Our rule for a checkpoint without `generation_config.json`: the search starts
  from the blank and has no end token (`Eos = -1`). The reference set
  `asr-parakeet-ultra` comes from the same generator: it borrows the processor of v3 (same
  front end) and runs `generate` with the blank as start token, no end token and the
  duration logits suppressed in the token choice (our token argmax never sees them). Same tests
  as v3 (`TTestInferParakeetUltra` inherits every check of `TTestInferParakeet`): every
  step, duration and text of the reference on both clips and `de_cut`, and the
  transcriber checks. On `de_long` Ultra writes "15 mm" in digits and drops "Uhr dreißig"
  ("ab sieben. durchgeführt"), as the reference does - a property of the model, not of
  our code. Published Ultra numbers were measured with Moondream's runtime; ours are only
  parity with transformers on the test clips.
- **B5 GPU** if CPU is too slow for live dictation.

## Open decisions (user)

1. Canary 1B v2 after phase B?

Decided: live dictation (streaming) comes (2026-12-16); concept and slices L0 to L6 in
[native-asr-live.md](native-asr-live.md).

Decided: the two recorded clips are the author's own voice, under CC0 1.0 (2026-12-07).
Decided: `qwen-asr` 0.0.6 installed on the Mac in its own venv
`~/remote-toolchains/asr/venv-qwenasr` as an oracle (2026-12-07).
Decided: long audio keeps our splitting rule, not the one of `qwen-asr` (2026-12-07).

## Sources (fetched 2026-12-07)

- Qwen3-ASR: https://huggingface.co/Qwen/Qwen3-ASR-0.6B-hf, https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf
  (revisions `7f1569a48a89f3e3f4dc3a5c9d28bddd903bc76c`, `bcd2b5b7f32b480ab5790554cfa8347f246a14f3`),
  transformers `src/transformers/models/qwen3_asr/` (v5.26.0 browsed for the plan; the code
  follows 5.19.0, the version of the reference environment), https://github.com/QwenLM/Qwen3-ASR
  (`7c6daf77a2421100f5fb066495372c00129d39ff`), arXiv 2601.21337.
- Parakeet: https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3 (`541d1f99c6b0c3cd0b11a95167540bb8edefd82b`),
  https://huggingface.co/moondream/parakeet-ultra (`73175eb7aeb0d82f1e2a6b53b3aabc10a90bcd0b`),
  transformers `src/transformers/models/parakeet/`, NeMo `nemo/collections/asr/` (main 4f428dd).
- German WER: Handy GGUF model cards (`handy-computer/*-gguf`), Moondream card, NVIDIA cards.
- Executable references: transformers 5.19.0 in the reference environment
  (`tools/infer-ref/requirements.txt`); `make_reference_asr.py` writes the datasets.
