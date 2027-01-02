# infer-ref — reference data for the native inference

`make_reference.py` generates the reference data the native engine
([docs/native-inference.md](../../docs/native-inference.md)) is checked against. The tool
runs only during provisioning, never at run time and never in a test. The tests read the
checked-in results under [tests/data/infer-ref/](../../tests/data/infer-ref/).

## Reference environment

The authoritative reference is **CPU on WSL aarch64**: Python 3.12.13, torch 2.14.1+cpu,
transformers 5.19.0. The full package resolution is in
[requirements.txt](requirements.txt). The environment lives outside the repo:

```bash
uv venv -p 3.12 ~/.venvs/lai-infer-ref
VIRTUAL_ENV=~/.venvs/lai-infer-ref uv pip install \
  --index-url https://download.pytorch.org/whl/cpu torch==2.14.1+cpu
VIRTUAL_ENV=~/.venvs/lai-infer-ref uv pip install -r tools/infer-ref/requirements.txt
~/.venvs/lai-infer-ref/bin/python tools/infer-ref/make_reference.py            # everything
~/.venvs/lai-infer-ref/bin/python tools/infer-ref/make_reference.py ops tiny   # without model
~/.venvs/lai-infer-ref/bin/python tools/infer-ref/make_reference.py tokens     # tokenizer only
```

Targets: `ops`, `tiny`, `bge-m3` (model, cases, corpus vectors), `tokens` (tokenizer gate),
plus for phase 1b `q8`, `tiny-gguf` and `lembed-tokens`, for phase 3e `q4` (Q4_0 from
ggml itself: `quantize_row_q4_0_ref`, `dequantize_row_q4_0`, `ggml_vec_dot_q4_0_q8_0`),
for backlog B16 `q5` (Q5_0: `quantize_row_q5_0_ref`, `dequantize_row_q5_0`,
`ggml_vec_dot_q5_0_q8_0`) and `q51` (Q5_1: `quantize_row_q5_1_ref`, `dequantize_row_q5_1`,
`quantize_row_q8_1`, `ggml_vec_dot_q5_1_q8_1`) and for backlog D5b `mxfp4` (MXFP4: `quantize_row_mxfp4_ref`,
`dequantize_row_mxfp4`, `ggml_vec_dot_mxfp4_q8_0`).
With `bge-m3` or `tokens` the script loads BAAI/bge-m3 in the fixed revision
`5617a9f61b028005a4858fdac845db406aefb181` (about 2.3 GB into the Hugging Face cache).

The phase 1b targets compute with **ggml itself**, not with a reimplementation: they load
`libggml-base.so` and `libggml-cpu.so` from `vendor/sqlite-ext/aarch64-linux/` (the build
of the lembed oracle, redirectable with `LAI_GGML_DIR`) and call their exported functions
(`quantize_row_q8_0`, `ggml_vec_dot_q8_0_q8_0`, `quantize_row_q8_0_ref`,
`dequantize_row_q8_0`, `ggml_fp32_to_fp16`). The SHA-256 hashes of the libraries are in the
manifests. `lembed-tokens` also loads `lembed0.so` into Python's `sqlite3` and the
GGUF `vendor/models/bge-m3-q8_0.gguf` (redirectable with `LAI_GGUF`); the script aborts
if its SHA-256 is not the one of reference contract v1. Invocation:

```bash
LD_LIBRARY_PATH=$PWD/vendor/sqlite-ext/aarch64-linux ~/.venvs/lai-infer-ref/bin/python tools/infer-ref/make_reference.py q8 q4 q5 q51 mxfp4 tiny-gguf lembed-tokens
```

`quantize_q5_1.py` writes `vendor/models/qwen3-0.6b-q5_1.gguf` (no official Q5_1 file
exists): every Q8_0 matrix of Qwen's `qwen3-0.6b-q8_0.gguf` quantized again to Q5_1 from the
BF16 weights of `model.safetensors`, like `llama-quantize --pure`, with gguf-py's quantizer
from a llama.cpp checkout (`LAI_LLAMA_CPP`); numpy only, it prints the SHA-256 of its inputs
and of the file:

```bash
LAI_LLAMA_CPP=<llama.cpp checkout> python tools/infer-ref/quantize_q5_1.py \
  vendor/models/qwen3-0.6b vendor/models/qwen3-0.6b-q8_0.gguf vendor/models/qwen3-0.6b-q5_1.gguf
```

## Throughput of other engines

`bench_embed.py` is no generator: it measures BGE-M3 on the CPU in ONNX Runtime, OpenVINO and
llama.cpp over the texts of `demos/infer/embed-bench`, and prints tokens/s, the lowest cosine
against the FP32 vectors and the nDCG@10. The engines are not in `requirements.txt`; the
results, versions and model files are in
[docs/native-inference.md](../../docs/native-inference.md), "BGE-M3 on the CPU against other
engines".

## Sliding window and NoPE (phase D, D4)

`make_reference_d4.py` uses the same environment and the helpers of `make_reference_qwen3.py`
and loads no model: it generates `tiny-smollm3` (every combination of window and RoPE) and
`tiny-qwen3-sliding` (windows from `max_window_layers`). Greedy runs without EOS over
24 tokens, equal with the transformers cache and without a cache; it also checks that the
logits differ without a window (the reference really measures a window).

```bash
~/.venvs/lai-infer-ref/bin/python tools/infer-ref/make_reference_d4.py          # both
~/.venvs/lai-infer-ref/bin/python tools/infer-ref/make_reference_d4.py tiny-smollm3
```

## gpt-oss (phase D, D5)

`make_reference_d5.py` uses the same environment and the helpers of `make_reference_d4.py`
and loads no model: it generates `tiny-gpt-oss` - three layers (window 5, full, window 5),
8 experts of which a token takes 3, YaRN rotary positions, attention sinks, a bias on Q,
K, V, the output, the router and the experts, and a `swiglu_limit` of 0.8, so that the
clamp of the SwiGLU changes about a third of the values (checked by the generator).
transformers runs with the eager attention and the eager experts (one expert after the
other). Besides the states and the greedy continuations it stores the rotary factors of
positions 0..63 (`rope.*`), and those of two YaRN variants (`rope_t`: `truncate` true,
`rope_a`: an `attention_factor` and other betas) for the settings test. The target
`tiny-gpt-oss-narrow` writes `tiny-gpt-oss/narrow/`: experts of width 16 for a hidden width
of 64.

`tiny-gpt-oss-mxfp4` writes `tiny-gpt-oss/mxfp4/`: the same configuration with its own seed,
the experts quantized to MXFP4 and stored the way `openai/gpt-oss-20b` stores them
(`quantization_config` mxfp4, `*_blocks` and `*_scales`), split into two files with a
`model.safetensors.index.json`. Layer 0 gets a zero block with the exponent 0 and a block of
-0 values with the exponent 255. transformers loads the folder dequantized (exact in float32,
`Mxfp4Config(dequantize=True)`: what it does on a CPU anyway, without asking for
accelerate); the script checks that it reads the same values it wrote.

```bash
~/.venvs/lai-infer-ref/bin/python tools/infer-ref/make_reference_d5.py          # the tiny ones
```

`tiny-gpt-oss-gguf` writes `tiny-gpt-oss/gguf/` from `tiny-gpt-oss/mxfp4`: the tensors and
metadata keys llama.cpp's converter writes for gpt-oss (those of `ggml-org/gpt-oss-20b-GGUF`),
the MXFP4 blocks repacked into ggml's layout and read back with ggml's own
`dequantize_row_mxfp4` (so it needs the ggml build, `LD_LIBRARY_PATH` as for `make_reference.py
q8`); matrices in BF16 or in Q8_0, one file with other YaRN betas, and damaged files.

`gpt-oss-20b` runs only when named. It reads `openai/gpt-oss-20b` in the revision
`6cee5e81ee83917806bbde320786a8fb61efebee` from `$LAI_GPTOSS_DIR` (by default
`vendor/models/gpt-oss-20b`; the script downloads nothing and checks the pinned hashes).
The experts stay in BF16 (the MXFP4 values are exact there) and are taken to float32 one
expert at a time as transformers uses them; everything else computes in float32. That needs
about 50 GB of RAM - more than the WSL reference has - so this dataset is generated on the
RTX computer (Windows x86_64, 96 GB) in an environment with the same pins
(`requirements.txt`, uv 0.11.18, Python 3.12.13, torch 2.14.1+cpu):

```bash
LAI_GPTOSS_DIR=/path/to/gpt-oss-20b python tools/infer-ref/make_reference_d5.py gpt-oss-20b
```

## The tokenizer of gpt-oss (phase D, D5c)

`make_reference_d5c.py` reads only the tokenizer files of `openai/gpt-oss-20b` in the same
revision (`$LAI_GPTOSS_DIR`, by default `vendor/models/gpt-oss-20b`; checked against the
pinned hashes, no weights needed) and loads no model:

- `o200k-unicode` writes `src/infer/mormot.ai.infer.unicode.o200k.inc`: the classes of the
  o200k Split regex (upper and title case, lower case, modifier and other letters, marks,
  numbers, white space), each set measured code point by code point with the regex engine
  of the tokenizers library, also the two negated classes; the letters, numbers and white
  space must equal those of `mormot.ai.infer.unicode.inc`, and the case folding of the
  contractions is measured as for Qwen2.
- `gpt-oss-tokens` writes the tokenizer gate: the texts of `qwen3-tokens` plus o200k edge
  cases and 1200 generated mixtures over the classes of the regex; per case the ids of
  `tokenizer.json` without its added tokens and the pieces of its pre-tokenizer.
- `gpt-oss-chat` writes the Harmony gate: conversations and tool schemas through the
  `chat_template.jinja` of the revision, rendered by transformers (`apply_chat_template`,
  the template kwargs `reasoning_effort` and `model_identity`, a message's reasoning as
  `thinking`; `qwen3-chat` passes it as `reasoning_content`) with the date fixed - the
  script replaces the `datetime` that transformers' `strftime_now` calls - and their ids;
  400 schemas generated over the branches of the TypeScript rendering. A case transformers
  refuses is stored with its error: the native template must refuse it too.

```bash
LAI_GPTOSS_DIR=/path/to/gpt-oss-20b python tools/infer-ref/make_reference_d5c.py
```

## The tiny Gemma 4 models (phase D, D6a)

`make_reference_d6.py` writes seeded tiny Gemma 4 models with their transformers reference
(every state, the rotary factors of both sets, logits, greedy); its docstring lists the
targets. Since point 9 also `tiny-gemma4-narrow` (`tiny-gemma4/narrow`): full layers with
heads of 16, narrower than the sliding ones of 32 and than the first rotary set - the
tests also turn its full layers into NoRope layers of that width (`Gemma4VariantModel`).

```bash
python tools/infer-ref/make_reference_d6.py tiny-gemma4-narrow
```

## The published Gemma 4 checkpoints (phase D, D6b)

`make_reference_d6b.py` writes `gemma4-26b-a4b`, `gemma4-31b` and `gemma4-12b` from
`google/gemma-4-26B-A4B-it`, `gemma-4-31B-it` and `gemma-4-12B-it` in their pinned revisions
(`$LAI_GEMMA4_26B_DIR`, `$LAI_GEMMA4_31B_DIR`, `$LAI_GEMMA4_12B_DIR`, by default
`vendor/models/<name>`; nothing is downloaded, the pinned hashes are checked). It runs only
on the RTX computer (96 GB) and only for the targets named. A model is loaded in BF16 and
every matrix - each Linear, the embedding with its scale, the experts of
`Gemma4TextExperts` - goes to float32 only inside its product (`upcast_gemma`); the other
parameters of the text model are read again from the files in their stored type, the
buffers are made float32. The target `upcast-check` shows on the tiny models of D6a that
this is a float32 load bit for bit; `LAI_GEMMA_F32=1` loads in float32 instead (the 12B fits:
its two datasets are the same bits). The raw-text prompts get `<bos>` from the script - the
tokenizer of Gemma 4 adds none. For a model with experts the choice of its router is kept
too. `LAI_THREADS` sets the torch threads (the datasets: 16).

```bash
python tools/infer-ref/make_reference_d6b.py upcast-check
LAI_THREADS=16 python tools/infer-ref/make_reference_d6b.py gemma4-12b gemma4-26b-a4b gemma4-31b
```

## Gemma 4 from GGUF (phase D, D6d)

`make_reference_d6d.py` writes three things, none of them with a model download:

- `tiny-gemma4-gguf`: both tiny models of D6a as llama.cpp's converter writes the
  architecture `gemma4` (followed in `conversion/gemma.py` of the llama.cpp commit
  `2a4daf0…`), in BF16 and in Q8_0 (ggml's reference quantizer, as `llama-quantize` writes
  it), 15 damaged files, a model with a full head of 44 (15 rotating pairs) and a tokenizer
  alone (valid, and with a byte token that is no `<0xHH>`). Their expected values are those
  of the tiny folders. Since 8a also `tiny-gemma4/ple` (BF16) and `ple32` (Q8_0, the
  per-layer projection kept in BF16 as ggml-org writes E2B) with `feed_forward_length` per
  layer and without the stale K/V of the shared layers (as the Q4_0 files of ggml-org; their
  Q8_0 file of E2B keeps them, which `ple-stale.gguf` covers), and
  `ple-k` (shared sources in another layout than the published GGUF files: refused).
  Since point 9 also `gateup-odd.gguf`: a seeded tiny Gemma 4 of hidden 32 and experts of
  25 (router gap at least 0.02 on three seed probes, float32 before quantization), Q8_0 but
  `ffn_down_exps` in BF16 - gate and up of an expert 850 bytes, no whole number of words; the
  devices must fall back to one buffer per expert. No expected values of its own: CPU and
  devices read the same file.
- `gemma4-tokens-12b`: the tokenizer.json of `google/gemma-4-12B-it` at `43c9d01` - the file
  its GGUF holds, 239 merges fewer than `4d7ae49` - gives other ids only where a dropped
  merge would join two parts. One case per dropped merge, ids from the tokenizers library.
  It needs that file in `$LAI_GEMMA4_12B_TOKENIZER` (sha256 pinned) and the 26B-A4B one in
  `$LAI_GEMMA4_DIR`.
- `gemma4-tokenizer-gguf`: `vendor/models/gemma-4-26B-A4B-it/tokenizer.gguf` (gitignored),
  the metadata of `ggml-org/gemma-4-26B-A4B-it-GGUF` without its tensors (an HTTP range of the
  pinned Q8_0 file, sha256 pinned) - the tokenizer of a published GGUF on every machine.

```bash
python tools/infer-ref/make_reference_d6d.py tiny-gemma4-gguf gemma4-tokenizer-gguf
LAI_GEMMA4_12B_TOKENIZER=/path/to/tokenizer.json python tools/infer-ref/make_reference_d6d.py gemma4-tokens-12b
```

## The tokenizer and chat format of Gemma 4 (phase D, D6c)

`make_reference_d6c.py` reads only the tokenizer files of `google/gemma-4-26B-A4B-it`
(`$LAI_GEMMA4_DIR`, by default `vendor/models/gemma-4-26B-A4B-it`; checked against the
pinned hashes, no weights needed) and loads no model:

- `gemma4-tokens` writes the tokenizer gate: the texts of `qwen3-tokens` and
  `gpt-oss-tokens`, Gemma cases (runs of spaces, tabs and newlines, byte fallback, the
  added tokens as text) and 1200 generated mixtures; per case the ids of `tokenizer.json`
  without its added tokens, and the decoded text where it is not the input (U+2581).
- `gemma4-chat` writes the template gate: conversations and tool schemas through the
  `chat_template.jinja` of the revision, rendered by transformers (the template kwargs
  `enable_thinking` and `preserve_thinking`, a message's reasoning as `reasoning`), and
  their ids; 400 schemas generated over the branches of `format_parameters`. A case with
  an added-token literal in its text is marked `literal`: the HF ids read it as a control
  token, the native ones as text.
- `gemma4-chat-e2b` (8a) writes the conversations of `gemma4-chat` through the template of
  `google/gemma-4-E2B-it` at `4adf157` (no empty thought channel when thinking is off),
  rendered with its own tokenizer, and keeps both templates in the manifest. It needs the
  E2B tokenizer files in `$LAI_GEMMA4_E2B_DIR` (default `vendor/models/gemma-4-E2B-it`,
  hashes pinned, no weights).

```bash
LAI_GEMMA4_DIR=/path/to/gemma-4-26B-A4B-it python tools/infer-ref/make_reference_d6c.py
LAI_GEMMA4_E2B_DIR=/path/to/gemma-4-E2B-it python tools/infer-ref/make_reference_d6c.py gemma4-chat-e2b
```

## Qwen3.5 and the Gated DeltaNet (phase D, D7a)

`make_reference_d7.py` builds the tiny models from the modeling code of transformers alone
and reads `Qwen/Qwen3.5-0.8B` only for its own target. Without the `flash-linear-attention`
and `causal-conv1d` packages (not installed in this environment, on purpose) transformers
takes its torch paths: the chunked delta rule for a prompt, the recurrent one for a cached
step.

- `tiny-qwen35` writes a seeded 4-layer Qwen3.5 in the layout of the published checkpoints
  (`Qwen3_5ForConditionalGeneration`: `text_config`, the text tensors under
  `model.language_model.`, a tiny vision tower and one `mtp` tensor beside them): three
  DeltaNet layers, one gated full attention layer, a quarter of each head rotating. Per
  case every state, the logits of one pass and of one token at a time with the cache,
  greedy continuations (equal with and without the cache), and the proof that the state
  and the output gate change the logits.
- `tiny-qwen35-text` writes the same kind of model as `Qwen3_5ForCausalLM` under
  `tiny-qwen35/text`: explicit layer types, an untied head, two value heads per key head,
  value heads of 8 values for keys of 16, a convolution of 3, half of each head rotating.
- `tiny-qwen35-linear` (point 9) writes `tiny-qwen35/linear`: as `tiny-qwen35-text` with 3
  layers, all DeltaNet - no attention layer at all. A forward with the transformers cache
  raised for it (the message is kept as `cache_error`, `cache_ok` false in the manifest), so
  it has no stepwise logits and its greedy continuations are recomputed without cache.
- `tiny-qwen35-gguf` (D7f, after both tiny targets) writes both tiny models under
  `tiny-qwen35/gguf` as llama.cpp's converter writes the architecture `qwen35` (looked up in
  `conversion/qwen.py` of llama.cpp `956591f`): the weights in float32 before any change,
  the norms as `1 + weight`, `A_log` as `-exp(A_log)`, `conv1d` squeezed, the value heads of
  the text model reordered to the tiled order; the matrices in BF16 or Q8_0 (ggml's
  reference quantizer, so it needs `LD_LIBRARY_PATH` to the lembed build like `q8`); an mtp
  layer after the published layout; ten damaged files. No expected values of their own: the
  tests compare with the source folders.
- `qwen35-0.8b` writes four prompts of the real model (`$LAI_QWEN35_DIR`, else the Hugging
  Face cache at the pinned revision; checked against the pinned hashes) in float32: ids,
  the last logits, the last row of every state, greedy with the cache.
- `qwen38-27b` (D7g) runs only when named: the same prompts for `Qwen/Qwen3.8-27B`
  (`$LAI_QWEN38_DIR`, by default `vendor/models/qwen3.8-27b`; nothing is downloaded, the
  pinned hashes are checked). In float32 the model would need 110 GB, so the BF16 matrices
  of every Linear and the embedding stay BF16 and go to float32 only inside their product
  (exact); everything else is read again from the files in its stored type (Qwen3.5-0.8B
  keeps `A_log` and the gated norm in F32, which a BF16 load would round) and taken to
  float32. With `LAI_QWEN35_UPCAST=1` the target `qwen35-0.8b` takes the same path into
  `qwen35-0.8b-upcast`, which must equal `qwen35-0.8b` bit for bit (checked 2026-11-11). It
  is generated on the RTX computer (Windows x86_64, 96 GB, about 60 GB used, an hour on one
  thread) in an environment with the pins of `requirements.txt`.

```bash
python tools/infer-ref/make_reference_d7.py                 # all four
python tools/infer-ref/make_reference_d7.py tiny-qwen35     # one of them
```

## Qwen3.5 as a chat model (phase D, D7c)

`make_reference_d7c.py` reads the tokenizer files of `Qwen/Qwen3.5-0.8B` (`$LAI_QWEN35_DIR`,
else `vendor/models/qwen3.5-0.8b`, checked against the pinned hashes); the weights are not
needed.

- `qwen35-tokens`: per case the ids of `tokenizer.json` without its added tokens, the NFC
  text, and the pieces of its Split pre-tokenizer - the regex of Qwen3.5 joins the combining
  marks to the letters, so the cases put marks in every position and add scripts that
  write with them.
- `qwen35-chat`: conversations and tool schemas through `chat_template.jinja`, rendered by
  transformers, and their ids; the arguments of a call go in as their object (the template
  iterates them), what transformers refuses is marked as an error.

```bash
python tools/infer-ref/make_reference_d7c.py                 # both
python tools/infer-ref/make_reference_d7c.py qwen35-chat     # one of them
```

## Qwen3.8 as a chat model (phase D, D7h)

`make_reference_d7h.py` reads the tokenizer files of `Qwen/Qwen3.8-27B` (`$LAI_QWEN38_DIR`,
else `vendor/models/qwen3.8-27b`, checked against the pinned hashes) and those of
Qwen3.5 (`make_reference_d7c.py`); the weights are not needed. It checks that the tokenizer
of Qwen3.8 is that of Qwen3.5 with seven audio tokens appended, so the tests encode with
the Qwen3.5 tokenizer.

- `qwen38-chat`: the cases of `qwen35-chat` and 52 of its own (the reasoning efforts with
  thinking on, off and undefined, with and without a system text or tools,
  `preserve_thinking`, a `</think>` in a content, the argument values the template writes
  as `tojson`, `''` as arguments) and the same 134 tool schemas, rendered by transformers
  through `chat_template.jinja`, and their ids; an option a case does not name is undefined
  for the template (thinking on, effort xhigh, reasoning preserved). The manifest also
  keeps both templates (`chat_template`, `qwen35_chat_template`): the client tells them
  apart. Left out: an empty `reasoning_effort` (transformers refuses it, the client takes
  it as no value) and a float of more than 15 digits in the arguments (transformers rounds
  it, the native template keeps it as written - see `make_reference_d7c.py`).
- `qwen38-parse`: answers as the model would write them (with and without thinking, a call
  without `</think>` before it, two calls without `</tool_call>` between them, values of
  every schema type, a broken value) after their prompt, both as ids, and what
  transformers' `parse_response` makes of them with the `response_template` of
  `tokenizer_config.json` and the tools of the case.

```bash
python tools/infer-ref/make_reference_d7h.py                 # both
python tools/infer-ref/make_reference_d7h.py qwen38-parse    # one of them
```

## Decoder stacks (backlog B14)

`make_reference_b14.py` needs only Python: it creates `tiny-qwen3/stack/` - the weights of
`tiny-qwen3` under the prefix `outer.model.`, its own head, a foreign tensor, a
broken stack with one tensor too many and in `config.json` the settings as objects
(with the multimodal RoPE of a talker, a faulty one and a scaled one). Nothing is
computed: `CreateStack` must give the bits of `tiny-qwen3`.

```bash
python tools/infer-ref/make_reference_b14.py
```

## A wide GQA group with a window (backlog D4b)

`make_reference_d4b.py` needs numpy (the environment above): it creates
`tiny-qwen3-sliding/g16/` - the config of `tiny-qwen3-sliding` with 16 query heads on one KV
head, random BF16 weights from a fixed seed. Nothing is computed: the Vulkan and CUDA tests
compare the device with the CPU on it; a group of 16 is more than the 8 queries
`attention.comp` holds, which a window layer of a `flash.comp` prefill must respect.

```bash
~/.venvs/lai-infer-ref/bin/python tools/infer-ref/make_reference_d4b.py
```

## Qwen2.5 (phase D, D1b)

`make_reference_qwen2.py` uses the same environment and the helpers of
`make_reference_qwen3.py`. It loads Qwen/Qwen2.5-0.5B-Instruct in the revision
`7ae557604adf67be50417f59c2c2f167def9a775` into `vendor/models/qwen2.5-0.5b-instruct/`
(redirectable with `LAI_QWEN25_DIR`) and from Qwen/Qwen2.5-0.5B-Instruct-GGUF (revision
`9217f5db79a29953eb74d5343926648285ec7e67`) the files `q8_0` and `q4_k_m` into
`vendor/models/`.

```bash
~/.venvs/lai-infer-ref/bin/python tools/infer-ref/make_reference_qwen2.py          # everything
~/.venvs/lai-infer-ref/bin/python tools/infer-ref/make_reference_qwen2.py tiny-qwen2
```

Targets: `tiny-qwen2` (with `gguf/`), `qwen25-chat`, `qwen25`. Greedy with `repetition_penalty`
1: the model's `generation_config.json` asks for 1.1, and `generate` applies it even without
sampling - the reference is meant to be the pure argmax.

## Qwen3 (phase 2)

`make_reference_qwen3.py` uses the same environment and writes the Qwen3 datasets. It
loads Qwen/Qwen3-0.6B in the revision `c1899de289a04d12100db370d81485cdf75e47ca` (about
1.5 GB) and copies the files to `vendor/models/qwen3-0.6b/` (gitignored, redirectable with
`LAI_QWEN3_DIR`).

```bash
~/.venvs/lai-infer-ref/bin/python tools/infer-ref/make_reference_qwen3.py          # everything
~/.venvs/lai-infer-ref/bin/python tools/infer-ref/make_reference_qwen3.py qwen3-unicode
```

Targets:
- `qwen3-unicode` writes `src/infer/mormot.ai.infer.unicode.inc`. It measures every
  code point class against the pre-tokenizer of tokenizer.json and builds the NFC tables so
  that a reimplementation of the Pascal algorithm matches the HF normalizer for every code
  point, every pair and starter times character. The HF normalizer is based on older
  Unicode data than Python, so it is the contract and not `unicodedata`.
- `qwen3-tokens` and `qwen3-chat` are the gates of 2a.
- `tiny-qwen3moe` belongs to phase D (D2, MoE).
- `tiny-qwen3` and `qwen3` belong to 2b and 2c. The real model needs about 6 GB RAM
  and runs for several minutes on one thread.

## What the script pins down

- **FP32, eval(), one thread, deterministic algorithms, attention "eager".** Every
  case runs twice and must come out bit-identical. Two runs of the script write
  byte-identical blobs and a byte-identical `model.safetensors`; only the timestamp in the
  manifests changes.
- **Pooling from the revision itself:** `1_Pooling/config.json` must ask for CLS only and
  `modules.json` must contain a `Normalize`, otherwise the script aborts.
- **Weights as safetensors.** The revision contains only `pytorch_model.bin` (pickle). The
  script loads it with `weights_only=True` and writes an F32 `model.safetensors` to
  `vendor/models/bge-m3/` (gitignored, redirectable with `LAI_MODEL_DIR`), together with
  tokenizer and configuration. Then it loads the file again and compares tensor by
  tensor. The forward pass from both sources must also be bit-identical. Missing weights
  abort; only the pooler (`pooler.dense.*`) stays unused, because BGE-M3 dense takes the
  CLS state, not `pooler_output`.
- **Token IDs from SentencePiece**, not from the HF tokenizer. SentencePiece never recognizes
  its control symbols (`<s>`, `</s>`, `<pad>`) in the text. That is `parse_special=false`, and
  this is how the native tokenizer must work. The HF tokenizer, in contrast, recognizes `<s>`
  even with `split_special_tokens` or `encode_special_tokens`, because `<s>` is an entry of its
  Unigram vocabulary (measured, see `tokenizer_checks` in the manifest). For the cases of
  `bge-m3` and the corpus texts the script checks that both give the same IDs without such a
  literal; `bge-m3-tokens` has more cases where they differ, each with its `hf_ids`. Mapping to
  XLM-R: SentencePiece ID + 1, except `<unk>` 0→3, `<s>` 1→0, `</s>` 2→2.

Regenerate only when the model, the environment or the cases change. Then rewrite all
datasets together, update `requirements.txt` and [UPSTREAM_BASE](../../UPSTREAM_BASE)
and state in the commit what changed.

## Speech recognition (docs/native-asr.md)

`make_reference_asr.py` uses the same environment; for the Parakeet feature extractor it
needs librosa (added to `requirements.txt` on 2026-12-07 with its dependencies, among
them soxr and soundfile, which the `asr-audio` target uses as well). Only the
`processor_config.json` of each pinned model revision is downloaded, never the weights:

```bash
~/.venvs/lai-infer-ref/bin/python tools/infer-ref/make_reference_asr.py asr-frontend asr-audio
~/.venvs/lai-infer-ref/bin/python tools/infer-ref/make_reference_asr.py asr-frontend # one target
```

Targets: `asr-frontend` (the log-mel of Qwen3-ASR and of Parakeet TDT on synthetic
signals, both filter banks) and `asr-audio` (WAV files in nine encodings, tones resampled
by `librosa.resample`), both small enough for the laptop.

`asr-qwen3` loads the whole Qwen3-ASR-0.6B checkpoint (1.56 GB in BF16, about 3.1 GB
widened to float32)
and runs on the Mac, in a venv with the same packages under `~/remote-toolchains/asr`
(uv, Python 3.12; `~/.local` there is not writable):

```bash
cd <copy of tools/infer-ref and tests/data/asr>
HF_HOME=~/remote-toolchains/asr/hf ~/remote-toolchains/asr/venv/bin/python tools/infer-ref/make_reference_asr.py asr-qwen3
```

It reads the clips of `tests/data/asr` (their sha256 go into the manifest; a clip marked
`"reference": false` in `transcripts.json`, such as `de_dictation`, is left out) and writes
`tests/data/infer-ref/asr-qwen3`; copy that folder back. `asr-qwen3-1.7b` does the same
for Qwen3-ASR-1.7B (4.08 GB in BF16, about 8 GB in float32) and writes
`tests/data/infer-ref/asr-qwen3-1.7b`; both manifests keep the model configuration
(encoder and decoder sizes) that the tests compare the engine with.

`asr-parakeet` loads the whole Parakeet TDT 0.6B v3 checkpoint (2.5 GB in float32) in
the same Mac venv and writes `tests/data/infer-ref/asr-parakeet`: features, the subsampled
rows, layers 0, 11 and 23 (the other cases only the last), the projected rows, the joint
logits of the start token, and every step of `generate` (blanks included) with its
duration and the decoded text, for both clips and for `de_cut`, the short clip cut to
61,440 samples so that its last encoder row is padding; copy that folder back. The
manifest also keeps `decodes`: the processor's text of six id lists (digits, blanks,
control tokens special and not).

```bash
HF_HOME=~/remote-toolchains/asr/hf ~/remote-toolchains/asr/venv/bin/python tools/infer-ref/make_reference_asr.py asr-parakeet
```

`asr-parakeet-ultra` writes the same tensors for Parakeet Ultra
(`moondream/parakeet-ultra`, 1.26 GB, F16 weights) into
`tests/data/infer-ref/asr-parakeet-ultra`. The checkpoint ships no processor and no
`generation_config.json`: the target takes the processor of v3 (same front end) and runs
`generate` from the blank, without an end token and with the duration logits suppressed;
the manifest records both under `borrowed`.

```bash
HF_HOME=~/remote-toolchains/asr/hf ~/remote-toolchains/asr/venv/bin/python tools/infer-ref/make_reference_asr.py asr-parakeet-ultra
```

`asr-qwen3-text` needs only the tokenizer and processor files of the 0.6B revision
(no weights, no clips) and was made in the same Mac venv:

```bash
HF_HOME=~/remote-toolchains/asr/hf ~/remote-toolchains/asr/venv/bin/python tools/infer-ref/make_reference_asr.py asr-qwen3-text
```

It writes `tests/data/infer-ref/asr-qwen3-text` (language names, prompts, decodings,
parsed outputs, repetition cases); copy that folder back.

`asr-qwen-asr` runs the `qwen-asr` package 0.0.6 itself, which declares
`transformers==4.57.6`, so it has its own venv on the Mac (packages:
`requirements-qwen-asr.txt`, no model):

```bash
cd <copy of tools/infer-ref and tests/data/asr>
~/remote-toolchains/asr/venv-qwenasr/bin/python -I -W ignore tools/infer-ref/oracle_qwen_asr.py
```

It asserts what `docs/native-asr.md` says about the package (gain rule, how it cuts the
long clip) and writes `tests/data/infer-ref/asr-qwen-asr`; copy that folder back.

`oracle_nemo_parakeet.py` is the second oracle of Parakeet TDT 0.6B v3: NeMo, in its own
venv on the Mac (packages: `requirements-nemo.txt`), runs the `.nemo` file of the
revision in `asr-parakeet` with its greedy TDT decoding (strategies `greedy_batch` and
`greedy`) on the cases of `asr-parakeet` and compares the tokens, the frame of each token
and the text with that set. It refuses other inputs than those of the recorded result
(digest of the `.nemo` file, nemo_toolkit version, reference blob, clips, cases), writes
nothing and exits with 1 when a case differs.

```bash
cd <copy of tools/infer-ref, tests/data/asr and tests/data/infer-ref/asr-parakeet>
HF_HOME=~/remote-toolchains/asr/hf ~/remote-toolchains/asr/venv-nemo/bin/python tools/infer-ref/oracle_nemo_parakeet.py
```
