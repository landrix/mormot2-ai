#!/usr/bin/env python3
"""Reference data for the native speech recognition (docs/native-asr.md).

Targets (all of them when called without arguments):
  asr-audio       tests/data/infer-ref/asr-audio: WAV files in every common encoding with
                  the samples soundfile reads from them, and tones resampled to 16 kHz
                  by librosa.resample (res_type soxr_hq)
  asr-frontend    tests/data/infer-ref/asr-frontend: the audio front ends of Qwen3-ASR
                  (Whisper-style log-mel) and Parakeet TDT (NeMo-style normalised log-mel)
                  on synthetic signals, computed by the feature extractors of
                  transformers with the configuration of the pinned model revisions, plus
                  both mel filter matrices
  asr-qwen3       tests/data/infer-ref/asr-qwen3: Qwen3-ASR-0.6B on the German clips of
                  tests/data/asr (forced German and the model's own language
                  detection): prompt ids, features, encoder stages, projector rows,
                  the logits of the first generated token, the greedy tokens; and
                  the projector rows of the long clip cut to 799, 800 and 801 frames
  asr-qwen3-1.7b  tests/data/infer-ref/asr-qwen3-1.7b: the same for Qwen3-ASR-1.7B
  asr-parakeet    tests/data/infer-ref/asr-parakeet: Parakeet TDT 0.6B v3 on the same
                  clips: the processor's features, the encoder stages (subsampling,
                  three layers, the last one, the projection to the joint), the joint
                  logits of the first step and the greedy steps of transformers'
                  generate (tokens with blanks, durations) and their text, and the
                  processor's text of six id lists
  asr-parakeet-ultra  tests/data/infer-ref/asr-parakeet-ultra: the same for Parakeet
                  Ultra (moondream/parakeet-ultra, the processor borrowed from v3)
  asr-qwen3-text  tests/data/infer-ref/asr-qwen3-text: the text side of the Qwen3-ASR
                  processor (tokenizer files only): prompt ids for contexts, languages
                  and audio lengths, the resolution of a language argument,
                  parse_output and its repetition fix on raw outputs, decoding of ids

Same environment, format and rules as make_reference.py (CPU, float32). asr-audio and
asr-frontend download only the preprocessor configuration of each model (into the
Hugging Face cache); asr-qwen3 needs the whole checkpoint (1.56 GB) and runs on a
machine with the memory for it, asr-qwen3-1.7b likewise (4.08 GB, about 8 GB in float32).
"""
import json
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_reference as mr  # noqa: E402

from huggingface_hub import hf_hub_download  # noqa: E402
from transformers.models.qwen3_asr.feature_extraction_qwen3_asr import (  # noqa: E402
    Qwen3ASRFeatureExtractor)
from transformers.models.parakeet.feature_extraction_parakeet import (  # noqa: E402
    ParakeetFeatureExtractor)

QWEN_ID = "Qwen/Qwen3-ASR-0.6B-hf"
QWEN_REVISION = "7f1569a48a89f3e3f4dc3a5c9d28bddd903bc76c"
QWEN_17_ID = "Qwen/Qwen3-ASR-1.7B-hf"
QWEN_17_REVISION = "bcd2b5b7f32b480ab5790554cfa8347f246a14f3"
PARAKEET_ID = "nvidia/parakeet-tdt-0.6b-v3"
PARAKEET_REVISION = "541d1f99c6b0c3cd0b11a95167540bb8edefd82b"
ULTRA_ID = "moondream/parakeet-ultra"
ULTRA_REVISION = "73175eb7aeb0d82f1e2a6b53b3aabc10a90bcd0b"
SAMPLE_RATE = 16000
SIGNAL_SEED = 20261207


def signals():
    """(name, samples, note): synthetic mono float32 signals at 16 kHz; lengths chosen
    to hit the edge cases (not a multiple of the hop, shorter than 0.5 s, exact second)"""
    sr = SAMPLE_RATE
    rng = np.random.default_rng(SIGNAL_SEED)
    out = []
    t = np.arange(sr) / sr
    out.append(("sine", 0.5 * np.sin(2 * math.pi * 440.0 * t),
                "440 Hz, amplitude 0.5, exactly 1 s"))
    n = int(2.5 * sr) + 37
    t = np.arange(n) / sr
    f0, f1 = 100.0, 7000.0
    k = (f1 - f0) / (n / sr)
    out.append(("chirp", 0.8 * np.sin(2 * math.pi * (f0 * t + 0.5 * k * t * t)),
                "linear chirp 100 -> 7000 Hz, amplitude 0.8, 2.5 s + 37 samples"))
    out.append(("noise", 0.1 * rng.standard_normal(11683),
                "white noise, std 0.1, 11683 samples (not a multiple of 160)"))
    n = int(0.3 * sr)
    burst = np.zeros(n)
    burst[1000:1400] = 0.9 * np.sin(2 * math.pi * 1000.0 * np.arange(400) / sr)
    out.append(("short", burst, "0.3 s, a 1 kHz burst of 25 ms in silence "
                "(shorter than Qwen's minimum of 0.5 s)"))
    out.append(("silence", np.zeros(sr), "1 s of zeros"))
    return [(name, s.astype(np.float32), note) for name, s, note in out]


def environment():
    env = mr.environment()
    env["generator"] = "tools/infer-ref/make_reference_asr.py"
    return env


def canonical_wav(raw):
    """libsndfile writes a PEAK chunk with the time of writing into float files: zero
    its timestamp, so that the bytes (and the hashes) do not change from run to run"""
    raw = bytearray(raw)
    i = 12
    while i + 8 <= len(raw):
        cid = bytes(raw[i:i + 4])
        size = int.from_bytes(raw[i + 4:i + 8], "little")
        if cid == b"PEAK":
            raw[i + 12:i + 16] = bytes(4)  # after version (4 bytes)
        if cid == b"data":
            break
        i += 8 + size + (size & 1)
    return bytes(raw)


def config_files(repo, revision, names):
    files = {}
    for name in names:
        path = hf_hub_download(repo, name, revision=revision)
        files[name] = mr.sha256_file(path)
    return files


def asr_frontend():
    qwen = Qwen3ASRFeatureExtractor.from_pretrained(QWEN_ID, revision=QWEN_REVISION)
    para = ParakeetFeatureExtractor.from_pretrained(PARAKEET_ID, revision=PARAKEET_REVISION)
    blob = mr.Blob()
    blob.add("qwen/mel_filters", qwen.mel_filters,
             "[n_fft/2+1 = 201, 128]: Slaney scale and norm, 0..8000 Hz")
    blob.add("parakeet/mel_filters", para.mel_filters.numpy(),
             "[128, n_fft/2+1 = 257]: librosa Slaney scale and norm, 0..8000 Hz")
    cases = []
    for name, wav, note in signals():
        blob.add(f"{name}/wav", wav, note)
        # Qwen3-ASR: the arguments its processor passes (processing_qwen3_asr.py _defaults)
        q = qwen(wav, sampling_rate=SAMPLE_RATE, padding=True, truncation=False,
                 n_window=50, return_tensors="np", return_attention_mask=True)
        qf = q["input_features"][0]
        qm = q["attention_mask"][0]
        valid = int(qm.sum())
        if qm[:valid].min() != 1 or (valid < len(qm) and qm[valid:].max() != 0):
            raise ValueError(f"{name}: qwen mask is not a prefix")
        blob.add(f"{name}/qwen/features", qf,
                 "[128, T padded to a multiple of 100]: log-mel after (x+4)/4, zero-padded")
        # Parakeet: the feature extractor with its defaults
        p = para(wav, sampling_rate=SAMPLE_RATE, return_tensors="pt",
                 return_attention_mask=True)
        pf = p["input_features"][0].numpy()
        pm = p["attention_mask"][0].numpy()
        pvalid = int(pm.sum())
        blob.add(f"{name}/parakeet/features", pf,
                 "[T, 128]: per-feature normalised log-mel, invalid frames zeroed")
        # the log-mel before the normalisation, by the extractor's own function on the
        # pre-emphasised signal (the first steps of its __call__)
        x = torch.from_numpy(wav)[None, :]
        x = torch.cat([x[:, :1], x[:, 1:] - para.preemphasis * x[:, :-1]], dim=1)
        pl = para._torch_extract_fbank_features(x)[0].numpy()
        if pl.shape != pf.shape:
            raise ValueError(f"{name}: parakeet log-mel shape {pl.shape} != {pf.shape}")
        blob.add(f"{name}/parakeet/logmel", pl,
                 "[T, 128]: natural log of mel + 2^-24, before the normalisation")
        # the normalisation divides by the per-bin std: where it is tiny against the
        # values (a steady tone, silence), the float32 rounding of the reference decides
        # the result, and no other implementation can match it
        v = pl[:pvalid].astype(np.float64)
        sensitivity = float(np.max(np.finfo(np.float32).eps * np.abs(v).max(axis=0)
                                   / (v.std(axis=0, ddof=1) + 1e-5)))
        mean = v.mean(axis=0)
        std = v.std(axis=0, ddof=1)
        again = np.zeros_like(pf, dtype=np.float64)
        again[:pvalid] = (v - mean) / (std + 1e-5)
        comparable = sensitivity < 1e-4
        if comparable and np.max(np.abs(again - pf)) > 1e-3:
            raise ValueError(f"{name}: parakeet normalisation not reproduced from the log-mel")
        cases.append({"name": name, "samples": int(len(wav)), "note": note,
                      "qwen_valid_frames": valid, "qwen_frames": int(qf.shape[1]),
                      "parakeet_valid_frames": pvalid, "parakeet_frames": int(pf.shape[0]),
                      "parakeet_sensitivity": sensitivity,
                      "parakeet_normalised_comparable": comparable})
        print(f"  {name}: {len(wav)} samples, qwen {valid}/{qf.shape[1]}, "
              f"parakeet {pvalid}/{pf.shape[0]}, sensitivity {sensitivity:.2e}")
    manifest = {
        "dataset": "asr-frontend",
        "environment": environment(),
        "models": [
            {"id": QWEN_ID, "revision": QWEN_REVISION,
             "files": config_files(QWEN_ID, QWEN_REVISION, ["processor_config.json"])},
            {"id": PARAKEET_ID, "revision": PARAKEET_REVISION,
             "files": config_files(PARAKEET_ID, PARAKEET_REVISION,
                                   ["processor_config.json"])},
        ],
        "extractors": {"qwen": qwen.to_dict(), "parakeet": para.to_dict()},
        "signal_seed": SIGNAL_SEED,
        "cases": cases,
    }
    # to_dict carries the filter matrices as lists: the blob holds them already
    for k in ("qwen", "parakeet"):
        manifest["extractors"][k].pop("mel_filters", None)
    blob.write(os.path.join(mr.OUT, "asr-frontend"), manifest)


def asr_audio():
    """WAV files in every common encoding, as soundfile writes and reads them, and
    resampled tones as librosa.resample (res_type soxr_hq) gives them"""
    import io as _io
    import librosa
    import soundfile as sf
    blob = mr.Blob()
    rng = np.random.default_rng(SIGNAL_SEED + 1)
    # a short stereo signal: different content per channel, peaks inside [-1, 1]
    n = 1000
    t = np.arange(n) / 16000.0
    left = 0.6 * np.sin(2 * math.pi * 523.0 * t)
    right = 0.3 * rng.standard_normal(n).clip(-3, 3) / 3
    stereo = np.stack([left, right], axis=1).astype(np.float64)
    wavs = []
    for name, subtype, fmt, channels in [
            ("pcm16-stereo", "PCM_16", "WAV", 2), ("pcm16-mono", "PCM_16", "WAV", 1),
            ("pcm24-stereo", "PCM_24", "WAV", 2), ("pcm32-mono", "PCM_32", "WAV", 1),
            ("u8-mono", "PCM_U8", "WAV", 1), ("float-stereo", "FLOAT", "WAV", 2),
            ("double-mono", "DOUBLE", "WAV", 1), ("pcm16-wavex", "PCM_16", "WAVEX", 2),
            ("float-wavex", "FLOAT", "WAVEX", 1)]:
        data = stereo if channels == 2 else stereo[:, :1]
        buf = _io.BytesIO()
        sf.write(buf, data, 16000, subtype=subtype, format=fmt)
        raw = canonical_wav(buf.getvalue())
        back, sr = sf.read(_io.BytesIO(raw), dtype="float64", always_2d=True)
        if sr != 16000 or back.shape != (n, channels):
            raise ValueError(f"{name}: read back {back.shape} at {sr}")
        blob.add(f"wav/{name}/file", np.frombuffer(raw, dtype=np.uint8),
                 f"the bytes of a {fmt} file, {subtype}, {channels} channel(s), 16 kHz")
        blob.add(f"wav/{name}/mono", back.mean(axis=1),
                 "soundfile's samples (int / 2^(bits-1); u8: (x - 128) / 128), "
                 "channels averaged")
        wavs.append({"name": name, "subtype": subtype, "format": fmt,
                     "channels": channels, "frames": n, "bytes": len(raw)})
    # the rails of the integer encodings: -1, 0 and the largest positive value
    for name, subtype, top in [("u8-rails", "PCM_U8", 127 / 128), ("pcm16-rails", "PCM_16",
                                                                   32767 / 32768)]:
        data = np.array([[-1.0], [0.0], [top], [-0.5], [0.5]])
        buf = _io.BytesIO()
        sf.write(buf, data, 16000, subtype=subtype, format="WAV")
        raw = canonical_wav(buf.getvalue())
        back, sr = sf.read(_io.BytesIO(raw), dtype="float64", always_2d=True)
        blob.add(f"wav/{name}/file", np.frombuffer(raw, dtype=np.uint8),
                 f"-1, 0, the largest value, -0.5, 0.5 as {subtype}")
        blob.add(f"wav/{name}/mono", back[:, 0], "soundfile's samples")
        wavs.append({"name": name, "subtype": subtype, "format": "WAV", "channels": 1,
                     "frames": 5, "bytes": len(raw)})
    # resampling: tones well inside the passband of both rates, so that any good
    # band-limited resampler agrees with soxr away from the edges
    resamples = []
    # 44101 Hz: a ratio of 16000/44101 needs 16000 filter phases, more than the
    # engine tabulates - the path that computes the weights per sample
    for rate in (8000, 11025, 22050, 44100, 44101, 48000):
        n = int(rate * 0.75) + 13
        t = np.arange(n) / rate
        x = (0.3 * np.sin(2 * math.pi * 440.0 * t) + 0.2 * np.sin(2 * math.pi * 1250.0 * t)
             + 0.1 * np.sin(2 * math.pi * 3100.0 * t)).astype(np.float32)
        y = librosa.resample(x, orig_sr=rate, target_sr=16000)
        blob.add(f"resample/{rate}/in", x, f"tones 440, 1250, 3100 Hz at {rate} Hz")
        blob.add(f"resample/{rate}/out", y, "librosa.resample to 16 kHz (soxr_hq)")
        resamples.append({"rate": rate, "in": int(n), "out": int(len(y))})
    # a tone above the Nyquist frequency of 16 kHz must vanish (a resampler that only
    # picks samples would fold it to 6 kHz), and an impulse shows the alignment
    n = 48000 // 2
    t = np.arange(n) / 48000
    x = (0.5 * np.sin(2 * math.pi * 10000.0 * t)).astype(np.float32)
    blob.add("resample/alias/in", x, "10 kHz at 48 kHz, above the output Nyquist frequency")
    blob.add("resample/alias/out", librosa.resample(x, orig_sr=48000, target_sr=16000),
             "librosa.resample to 16 kHz: about zero")
    x = np.zeros(4801, dtype=np.float32)
    x[2400] = 1.0
    blob.add("resample/impulse/in", x, "a unit impulse at sample 2400 of 48 kHz")
    blob.add("resample/impulse/out", librosa.resample(x, orig_sr=48000, target_sr=16000),
             "librosa.resample to 16 kHz: its peak at output sample 800")
    manifest = {
        "dataset": "asr-audio",
        "environment": environment(),
        "versions": {"soundfile": sf.__version__, "libsndfile": sf.__libsndfile_version__,
                     "librosa": librosa.__version__},
        "signal_seed": SIGNAL_SEED + 1,
        "wav": wavs,
        "resample": resamples,
    }
    blob.write(os.path.join(mr.OUT, "asr-audio"), manifest)


QWEN_MODEL_FILES = ["config.json", "generation_config.json", "model.safetensors",
                    "processor_config.json", "tokenizer.json", "tokenizer_config.json",
                    "chat_template.jinja"]
CLIPS = os.path.join(mr.ROOT, "tests", "data", "asr")
MAX_NEW_TOKENS = 200
# valid frames around the first attention window (8 chunks of 100 frames)
EDGE_FRAMES = (799, 800, 801)


def asr_qwen3(model_id=QWEN_ID, revision=QWEN_REVISION, dataset="asr-qwen3"):
    """Qwen3-ASR (0.6B by default) on the German clips of tests/data/asr: the
    processor's prompt ids and features, the stages of the audio encoder, the projector
    rows, the logits of the first generated token and the greedy token sequence
    (transformers, CPU, float32 - the BF16 weights widened exactly)"""
    import soundfile as sf
    from huggingface_hub import snapshot_download
    from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration
    snap = snapshot_download(model_id, revision=revision, allow_patterns=QWEN_MODEL_FILES)
    proc = AutoProcessor.from_pretrained(snap)
    model = Qwen3ASRForConditionalGeneration.from_pretrained(
        snap, dtype=torch.float32, attn_implementation="eager")
    model.eval()
    tower = model.model.audio_tower
    acfg = model.config.audio_config
    tcfg = model.config.text_config
    hid, out_dim = acfg.d_model, acfg.output_dim
    # the encoder layers whose outputs the short clip keeps: first, middle, last
    # (0, 8, 17 for the 18 layers of the 0.6B model)
    layers = acfg.encoder_layers
    dump_layers = (0, layers // 2 - 1, layers - 1)
    with open(os.path.join(CLIPS, "transcripts.json"), encoding="utf-8") as f:
        transcripts = json.load(f)
    # a clip marked "reference": false is for the measurements only
    transcripts["clips"] = [c for c in transcripts["clips"]
                            if c.get("reference", True)]
    blob = mr.Blob()
    cases = []
    # forced German (the prompt ends with "language German<asr_text>") and the
    # model's own language detection (the prompt ends with the assistant header)
    for clip in transcripts["clips"]:
        name = os.path.splitext(clip["file"])[0]
        wav, sr = sf.read(os.path.join(CLIPS, clip["file"]), dtype="float32")
        if sr != SAMPLE_RATE or wav.ndim != 1:
            raise ValueError(f"{name}: {sr} Hz, shape {wav.shape}")
        for mode, lang in (("de", "German"), ("auto", None)):
            key = f"{name}/{mode}"
            inputs = proc.apply_transcription_request(
                audio=wav, language=lang, return_tensors="pt",
                processor_kwargs={"audio_kwargs": {"sampling_rate": SAMPLE_RATE}})
            ids = inputs["input_ids"][0]
            feats = inputs["input_features"][0]
            mask = inputs["input_features_mask"][0]
            n_audio = int((ids == model.config.audio_token_id).sum())
            blob.add(f"{key}/prompt_ids", ids.numpy(),
                     "the processor's input_ids: chat template, <|audio_pad|> per audio row")
            # the encoder: the packed rows entering layer 0 (after the convolutions, the
            # linear map and the positions), the outputs of some layers, ln_post and
            # the projector - once per clip (the audio does not depend on the mode)
            stages = {}
            hooks = [tower.layers[0].register_forward_pre_hook(
                lambda m, a, kw: stages.__setitem__("embed", a[0].clone()),
                with_kwargs=True)]
            for l in dump_layers:
                hooks.append(tower.layers[l].register_forward_hook(
                    lambda m, a, o, l=l: stages.__setitem__(
                        f"layer{l:02d}", (o[0] if isinstance(o, tuple) else o).clone())))
            try:
                audio = model.model.get_audio_features(feats[None], mask[None],
                                                       return_dict=True)
            finally:
                for h in hooks:
                    h.remove()
            rows = audio.pooler_output
            if rows.shape[0] != n_audio:
                raise ValueError(f"{key}: {rows.shape[0]} rows for {n_audio} pads")
            if mode == "de":
                blob.add(f"{name}/features", feats.numpy(),
                         "[128, T padded to a multiple of 100]: the processor's features")
                blob.add(f"{name}/encoder/embed", stages["embed"].numpy(),
                         f"[N, {hid}]: the rows entering encoder layer 0")
                if name == "de_short":
                    for l in dump_layers:
                        blob.add(f"{name}/encoder/layer{l:02d}",
                                 stages[f"layer{l:02d}"].numpy(),
                                 f"[N, {hid}]: the output of encoder layer {l}")
                blob.add(f"{name}/encoder/ln_post", audio.last_hidden_state.numpy(),
                         f"[N, {hid}]: after ln_post")
                blob.add(f"{name}/projector", rows.numpy(),
                         f"[N, {out_dim}]: the projector rows that replace the "
                         "<|audio_pad|> ids")
            # the decoder: the logits after the whole prompt, then greedy decoding
            out = model(**inputs)
            logits = out.logits[0, -1]
            gen = model.generate(**inputs, do_sample=False, max_new_tokens=MAX_NEW_TOKENS)
            new = gen[0, ids.shape[0]:]
            if name == "de_short":
                blob.add(f"{key}/logits_first", logits.numpy(),
                         "[vocab]: the logits after the last prompt token")
            blob.add(f"{key}/greedy", new.numpy(),
                     "the greedy tokens up to and including the stop token")
            raw = proc.decode(new, skip_special_tokens=False)
            parsed = proc.parse_output(proc.decode(new, skip_special_tokens=True))
            cases.append({
                "name": key, "clip": clip["file"], "samples": int(len(wav)),
                "language": lang, "prompt_tokens": int(ids.shape[0]),
                "audio_tokens": n_audio, "valid_frames": int(mask.sum()),
                "frames": int(feats.shape[1]),
                "first_argmax": int(logits.argmax()),
                "greedy_tokens": int(new.shape[0]),
                "stopped": bool(new.shape[0] and int(new[-1]) in (151643, 151645)),
                "decoded": raw, "parsed": parsed, "spoken": clip["text"]})
            print(f"  {key}: {ids.shape[0]} prompt ids ({n_audio} audio), "
                  f"{new.shape[0]} new: {raw!r}")
    # the edges of the first attention window (8 chunks of 100 frames = 104 rows):
    # the long clip cut to 799, 800 and 801 valid frames, the projector rows only
    # (the engine computes the features itself; they match within 1e-4)
    edges = []
    wav, _ = sf.read(os.path.join(CLIPS, "de_long.wav"), dtype="float32")
    for frames in EDGE_FRAMES:
        x = wav[:frames * proc.feature_extractor.hop_length]
        f = proc.feature_extractor(x, sampling_rate=SAMPLE_RATE, padding=True,
                                   truncation=False, n_window=50, return_tensors="pt",
                                   return_attention_mask=True)
        feats = f["input_features"]
        mask = f["attention_mask"]
        rows = model.model.get_audio_features(feats, mask, return_dict=True).pooler_output
        valid = int(mask.sum())
        if valid != frames:
            raise ValueError(f"edge {frames}: {valid} valid frames")
        blob.add(f"edge/{frames}/projector", rows.numpy(),
                 f"[N, {out_dim}]: de_long cut to {frames} * hop samples")
        edges.append({"frames": frames, "samples": int(len(x)),
                      "padded_frames": int(feats.shape[2]), "audio_tokens": int(rows.shape[0])})
        print(f"  edge {frames}: {rows.shape[0]} rows, {feats.shape[2]} padded frames")
    manifest = {
        "dataset": dataset,
        "environment": environment(),
        "model": {"id": model_id, "revision": revision,
                  "files": {n: mr.sha256_file(os.path.join(snap, n))
                            for n in QWEN_MODEL_FILES}},
        "clips": {c["file"]: mr.sha256_file(os.path.join(CLIPS, c["file"]))
                  for c in transcripts["clips"]},
        "special_ids": {t: proc.tokenizer.convert_tokens_to_ids(t) for t in (
            "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|audio_start|>",
            "<|audio_pad|>", "<|audio_end|>", "<asr_text>")},
        "config": {
            "encoder": {"hidden": hid, "layers": layers,
                        "heads": acfg.encoder_attention_heads, "output_dim": out_dim},
            "decoder": {"hidden": tcfg.hidden_size, "layers": tcfg.num_hidden_layers,
                        "vocab": tcfg.vocab_size}},
        "dump_layers": list(dump_layers),
        "edges": edges,
        "max_new_tokens": MAX_NEW_TOKENS,
        "cases": cases,
    }
    blob.write(os.path.join(mr.OUT, dataset), manifest)


QWEN_TEXT_FILES = ["config.json", "processor_config.json", "tokenizer.json",
                   "tokenizer_config.json", "chat_template.jinja"]

# what the processor does with its text: contexts and languages of the prompt, raw
# model outputs to parse, ids to decode (texts as UTF-8 bytes: the manifest is ASCII)
TEXT_CONTEXTS = [None, "", "Kupferrohr, Absperrventil, Pressfitting",
                 "Zeile eins\nZeile zwei: \u00dcmlaute \u00df \u4e2d\u6587 \U0001F600",
                 "  leading and trailing  "]
TEXT_LANGUAGES = [None, "German", "de", "en", "English", "yue", "fil", "german",
                  "GERMAN", "De", " German", "Klingon", "xx", ""]
TEXT_AUDIO = [1600, 16000, 79189]  # samples: 7 (padded to 0.5 s), 13 and 64 audio tokens
TEXT_REPEAT = "\u597d"
TEXT_PARSE = [
    "language German<asr_text>Im Badezimmer muss ein neues Waschbecken montiert werden.",
    "language English<asr_text> hello world ",
    "language None<asr_text>",
    "LANGUAGE none<asr_text>text",
    "  \n language German \n<asr_text>Text\n",
    "German<asr_text>Text",
    "\n\nlanguage  Chinese\nsecond<asr_text>x",
    "language <asr_text>x",
    "language\tGerman<asr_text>x",
    "no marker at all",
    "",
    "   ",
    "a<asr_text>b<asr_text>c",
    "system\nfoo\nassistant\nlanguage German<asr_text>Hallo",
    "assistant\nassistant\nlanguage German<asr_text>zweimal",
    "language German<asr_text>" + "a" * 25,
    "language German<asr_text>" + "ha" * 30,
    "language German<asr_text>" + "ab" * 19 + "x",
    "language German<asr_text>" + "x" * 20,
    "language German<asr_text>" + "x" * 21,
    "language German<asr_text>" + "abcdefghijklmnopqrst" * 21,
    "language German<asr_text>" + "abcdefghijklmnopqrstu" * 21,
    "language Chinese<asr_text>" + TEXT_REPEAT * 30,
    "language German<asr_text>" + "\U0001F600" * 25,
    "language German<asr_text>" + "Das ist gut. " * 25,
    "language German<asr_text>start " + "abc" * 40 + " end",
    "\u3000language German\u00a0<asr_text>\u2003Text\u2028",
    "language German\r\n<asr_text>x",
    "\x1clanguage French\x1d<asr_text>y",
    "\x85language French\u2029second<asr_text>z",
    "language German\x0b\x0c<asr_text>\x1e\x1f",
    "language Germ\u00e4n<asr_text>\u00fc",
    "<asr_text>nur Text",
    "language German<asr_text><non_speech>",
]
TEXT_REPEATS = [
    "", "a", "a" * 20, "a" * 21, "a" * 100 + "b" * 100, "xy" * 20, "xy" * 21 + "z",
    "q" + "xy" * 25 + "q", "abc" * 13 + "ab", "abc" * 14, "abcd" * 20 + "!" * 30,
    ("012345678901234567890" * 3) * 20, "ab" * 20 + "cd" * 20 + "ef" * 20,
    "der die das " * 30 + "Ende", "x" * 39, "x" * 41, "ab" * 50 + "a",
    "\U0001F600\u4e2d" * 22, "aaaaab" * 21,
]


def qwen_text_ids(tok, parts):
    """ids from a list of texts and added tokens (an int is taken as is)"""
    out = []
    for p in parts:
        out.extend([p] if isinstance(p, int) else tok.encode(p, add_special_tokens=False))
    return out


def asr_qwen3_text():
    """the text side of the Qwen3-ASR processor (no model weights): prompt ids for
    contexts, languages and audio lengths; the resolution of a language argument;
    parse_output and the repetition fix on raw outputs; decoding of id lists"""
    from huggingface_hub import snapshot_download
    from transformers import AutoProcessor
    from transformers.audio_utils import prepare_language_inputs
    from transformers.models.qwen3_asr import processing_qwen3_asr as pq
    snap = snapshot_download(QWEN_ID, revision=QWEN_REVISION, allow_patterns=QWEN_TEXT_FILES)
    proc = AutoProcessor.from_pretrained(snap)
    tok = proc.tokenizer
    blob = mr.Blob()

    def utf8(name, text, note=None):
        blob.add(name, np.frombuffer(text.encode("utf-8"), dtype=np.uint8), note)

    # the prompts: every context with forced German and auto, the other languages
    # with an empty context; the audio as zeros of three lengths
    prompts = []
    combos = [(c, l, n) for c in TEXT_CONTEXTS for l in (None, "German")
              for n in TEXT_AUDIO[:2]]
    combos += [(None, l, TEXT_AUDIO[2]) for l in ("de", "en", "English", "yue", "fil")]
    for i, (ctx, lang, n) in enumerate(combos):
        inputs = proc.apply_transcription_request(
            audio=np.zeros(n, dtype=np.float32), language=lang, prompt=ctx,
            processor_kwargs={"audio_kwargs": {"sampling_rate": SAMPLE_RATE}})
        ids = np.asarray(inputs["input_ids"][0], dtype=np.int32)
        blob.add(f"prompt/{i}/ids", ids, "the processor's input_ids")
        if ctx is not None:
            utf8(f"prompt/{i}/context", ctx, "the prompt argument (context)")
        prompts.append({"index": i, "context_none": ctx is None, "language": lang,
                        "samples": n,
                        "audio_tokens": int((ids == model_audio_id(tok)).sum())})
    # the language argument: the name the prompt gets, or the error
    languages = []
    for lang in TEXT_LANGUAGES:
        try:
            got = prepare_language_inputs(lang, 1, pq.LANGUAGE_CODE_TO_NAME,
                                          return_code=False)[0]
            languages.append({"input": lang, "name": got})
        except Exception as e:  # noqa: BLE001 - the refusal is the result
            languages.append({"input": lang, "error": type(e).__name__})
    names = dict(pq.LANGUAGE_CODE_TO_NAME)
    # parse_output (with its repetition fix) and the repetition fix alone
    parse = []
    for i, raw in enumerate(TEXT_PARSE):
        got = proc.parse_output(raw)
        utf8(f"parse/{i}/raw", raw)
        utf8(f"parse/{i}/transcription", got["transcription"])
        if got["language"] is not None:
            utf8(f"parse/{i}/language", got["language"])
        parse.append({"index": i, "language_none": got["language"] is None})
    for i, raw in enumerate(TEXT_REPEATS):
        utf8(f"repeat/{i}/input", raw)
        utf8(f"repeat/{i}/output", pq._detect_and_fix_repetitions(raw))
    # decoding: special tokens skipped, added non-special ones kept, cut or invalid
    # UTF-8 sequences (single byte-level tokens) as the tokenizer gives them
    sid = {t: tok.convert_tokens_to_ids(t) for t in (
        "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|audio_pad|>", "<asr_text>",
        "<non_speech>")}
    byte_ids = {}
    for b, ch in bytes_to_unicode().items():
        byte_ids[b] = tok.convert_tokens_to_ids(ch)
    decode_cases = [
        ["language German", sid["<asr_text>"], "Hallo Welt.", sid["<|im_end|>"]],
        [sid["<|im_start|>"], "assistant\n", sid["<|audio_pad|>"], "x",
         sid["<|endoftext|>"]],
        ["language German", sid["<asr_text>"], sid["<non_speech>"]],
        ["Gr\u00fc\u00dfe \u4e2d\u6587 \U0001F600"],
        [byte_ids[0xC3]],
        ["a", byte_ids[0xC3], "x"],
        ["a", byte_ids[0xE4], byte_ids[0xB8]],
        [byte_ids[0xF0], byte_ids[0x9F], "z"],
        [byte_ids[0xFF], byte_ids[0xFE]],
        [byte_ids[0xC0], byte_ids[0x80]],
        [byte_ids[0xED], byte_ids[0xA0], byte_ids[0x80]],
        [byte_ids[0xE4], byte_ids[0xB8], byte_ids[0xAD], byte_ids[0x80]],
        [byte_ids[0xF4], byte_ids[0x90], byte_ids[0x80], byte_ids[0x80]],
    ]
    for i, parts in enumerate(decode_cases):
        ids = qwen_text_ids(tok, parts)
        blob.add(f"decode/{i}/ids", np.asarray(ids, dtype=np.int32))
        utf8(f"decode/{i}/text", proc.decode(ids, skip_special_tokens=True))
    manifest = {
        "dataset": "asr-qwen3-text",
        "environment": environment(),
        "model": {"id": QWEN_ID, "revision": QWEN_REVISION,
                  "files": {n: mr.sha256_file(os.path.join(snap, n))
                            for n in QWEN_TEXT_FILES}},
        "language_names": names,
        "prompts": prompts,
        "languages": languages,
        "parse": parse,
        "repeats": len(TEXT_REPEATS),
        "decodes": len(decode_cases),
        "special_ids": sid,
    }
    blob.write(os.path.join(mr.OUT, "asr-qwen3-text"), manifest)


def model_audio_id(tok):
    return tok.convert_tokens_to_ids("<|audio_pad|>")


def bytes_to_unicode():
    """the byte-level alphabet of GPT-2 style BPE: byte -> the character of its token"""
    bs = (list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1))
          + list(range(ord("\xae"), ord("\xff") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


# 48 encoder rows of 8 frames of 160 samples: the processor adds one frame, the
# encoder one row, which is padding
PARAKEET_CUT = 48 * 8 * 160

PARAKEET_MODEL_FILES = ["config.json", "generation_config.json", "model.safetensors",
                        "processor_config.json", "tokenizer.json", "tokenizer_config.json"]


def asr_parakeet(model_id=PARAKEET_ID, revision=PARAKEET_REVISION,
                 files=None, dataset="asr-parakeet", borrowed=False):
    """Parakeet TDT 0.6B v3 (or model_id) on the German clips of tests/data/asr (transformers, CPU,
    float32, eager attention): the processor's features and valid frames, the
    subsampled rows, the outputs of the first, a middle and the last encoder layer
    (short clip; the last layer for both), the encoder rows projected for the joint,
    the joint logits of the first step (the start token on frame 0) and the steps of
    generate: the token of each step (blanks included, the start token first) and
    its duration, with the processor's text; a third case cuts the short clip to
    PARAKEET_CUT samples, a multiple of 8 frames, so that its last encoder row is
    padding (the rows past encoder_valid are stored but are not compared)
    - borrowed: the checkpoint has no processor and no generation_config.json (Parakeet
      Ultra): the processor of v3 at PARAKEET_REVISION computes the features and the
      text, and generate starts from the blank with no end token - our rule, the one
      the Pascal loader applies to such a checkpoint - and suppresses the duration
      logits in its token choice"""
    import soundfile as sf
    from huggingface_hub import snapshot_download
    from transformers import AutoProcessor, ParakeetForTDT
    files = files or PARAKEET_MODEL_FILES
    # generation_config.json asked for too: a borrowed checkpoint must not have one
    snap = snapshot_download(model_id, revision=revision,
                             allow_patterns=files + ["generation_config.json"])
    if borrowed:
        proc_snap = snapshot_download(PARAKEET_ID, revision=PARAKEET_REVISION,
                                      allow_patterns=PARAKEET_MODEL_FILES)
        if os.path.exists(os.path.join(snap, "generation_config.json")):
            raise ValueError(f"{model_id}: has a generation_config.json, not borrowed")
    else:
        proc_snap = snap
    proc = AutoProcessor.from_pretrained(proc_snap)
    model = ParakeetForTDT.from_pretrained(snap, dtype=torch.float32,
                                           attn_implementation="eager")
    model.eval()
    if borrowed:
        model.generation_config.decoder_start_token_id = model.config.blank_token_id
        model.generation_config.eos_token_id = None
        # the duration logits kept out of the token choice: our rule, our token
        # argmax never sees them
        model.generation_config.suppress_tokens = list(range(
            model.config.vocab_size, model.config.vocab_size + len(model.config.durations)))
    enc = model.encoder
    ecfg = model.config.encoder_config
    layers = ecfg.num_hidden_layers
    dump_layers = (0, layers // 2 - 1, layers - 1)
    hid = ecfg.hidden_size
    dec = model.config.decoder_hidden_size
    vocab = model.config.vocab_size
    with open(os.path.join(CLIPS, "transcripts.json"), encoding="utf-8") as f:
        transcripts = json.load(f)
    # a clip marked "reference": false is for the measurements only
    transcripts["clips"] = [c for c in transcripts["clips"]
                            if c.get("reference", True)]
    blob = mr.Blob()
    cases = []
    runs = [(os.path.splitext(c["file"])[0], c, None) for c in transcripts["clips"]]
    runs.append(("de_cut", next(c for c in transcripts["clips"]
                                if c["file"] == "de_short.wav"), PARAKEET_CUT))
    for name, clip, cut in runs:
        wav, sr = sf.read(os.path.join(CLIPS, clip["file"]), dtype="float32")
        if sr != SAMPLE_RATE or wav.ndim != 1:
            raise ValueError(f"{name}: {sr} Hz, shape {wav.shape}")
        if cut is not None:
            if cut > len(wav):
                raise ValueError(f"{name}: {cut} samples of {len(wav)}")
            wav = wav[:cut]
        inputs = proc(wav, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        feats = inputs["input_features"]
        mask = inputs["attention_mask"]
        stages = {}
        hooks = [enc.subsampling.register_forward_hook(
            lambda m, a, o: stages.__setitem__("subsampling", o[0].clone()))]
        for l in dump_layers:
            hooks.append(enc.layers[l].register_forward_hook(
                lambda m, a, o, l=l: stages.__setitem__(
                    f"layer{l:02d}", (o[0] if isinstance(o, tuple) else o)[0].clone())))
        try:
            audio = model.get_audio_features(input_features=feats, attention_mask=mask,
                                             output_attention_mask=True)
        finally:
            for h in hooks:
                h.remove()
        rows = audio.last_hidden_state[0]
        frames = int(audio.attention_mask.sum())
        if cut is not None and frames >= rows.shape[0]:
            raise ValueError(f"{name}: no padded encoder row ({frames} of {rows.shape[0]})")
        blob.add(f"{name}/features", feats[0].numpy(),
                 "[T, 128]: the processor's normalised log-mel features")
        blob.add(f"{name}/encoder/subsampling", stages["subsampling"].numpy(),
                 f"[N, {hid}]: the subsampled rows entering layer 0")
        for l in dump_layers:
            if name == "de_short" or l == dump_layers[-1]:
                blob.add(f"{name}/encoder/layer{l:02d}", stages[f"layer{l:02d}"].numpy(),
                         f"[N, {hid}]: the output of encoder layer {l}")
        blob.add(f"{name}/projected", audio.pooler_output[0].numpy(),
                 f"[N, {dec}]: the encoder rows projected for the joint")
        # the joint on frame 0 with the start token: one step of the decoder
        start = model.generation_config.decoder_start_token_id
        if name == "de_short":
            out = model(encoder_outputs=audio, decoder_input_ids=torch.tensor([[start]]))
            blob.add(f"{name}/logits_first", out.logits[0, 0].numpy(),
                     f"[{vocab} + durations]: the joint logits of the start token on frame 0")
        gen = model.generate(input_features=feats, attention_mask=mask,
                             return_dict_in_generate=True)
        seq = gen.sequences[0]
        durs = gen.durations[0]
        blob.add(f"{name}/steps", seq.numpy().astype(np.int32),
                 "the token of each step of generate, blanks included, the start token first")
        blob.add(f"{name}/durations", durs.numpy().astype(np.int32),
                 "the duration of each step in encoder frames (0 for the start token)")
        text = proc.decode(seq, skip_special_tokens=True)
        tokens = [int(t) for t in seq[1:] if int(t) != model.config.blank_token_id]
        cases.append({
            "name": name, "clip": clip["file"], "samples": int(len(wav)),
            "cut_samples": cut,
            "frames": int(feats.shape[1]), "valid_frames": int(mask.sum()),
            "encoder_frames": int(rows.shape[0]), "encoder_valid": frames,
            "steps": int(seq.shape[0]), "tokens": tokens,
            "text": text, "spoken": clip["text"] if cut is None else None})
        print(f"  {name}: {feats.shape[1]} frames, {rows.shape[0]} encoder rows, "
              f"{seq.shape[0]} steps, {len(tokens)} tokens: {text!r}")
    manifest = {
        "dataset": dataset,
        "environment": environment(),
        "model": {"id": model_id, "revision": revision,
                  "files": {n: mr.sha256_file(os.path.join(snap, n))
                            for n in files}},
        "clips": {c["file"]: mr.sha256_file(os.path.join(CLIPS, c["file"]))
                  for c in transcripts["clips"]},
        "config": {
            "encoder": {"hidden": hid, "layers": layers,
                        "heads": ecfg.num_attention_heads,
                        "intermediate": ecfg.intermediate_size,
                        "conv_kernel": ecfg.conv_kernel_size,
                        "subsampling_channels": ecfg.subsampling_conv_channels,
                        "subsampling_factor": ecfg.subsampling_factor,
                        "scale_input": bool(ecfg.scale_input)},
            "decoder": {"hidden": dec, "layers": model.config.num_decoder_layers,
                        "vocab": vocab, "blank": model.config.blank_token_id,
                        "durations": list(model.config.durations),
                        "start": int(model.generation_config.decoder_start_token_id),
                        "eos": model.generation_config.eos_token_id}},
        "dump_layers": list(dump_layers),
        "cases": cases,
        "decodes": parakeet_decodes(proc, model.config.blank_token_id),
    }
    if borrowed:
        manifest["borrowed"] = {
            "processor": {"id": PARAKEET_ID, "revision": PARAKEET_REVISION},
            "generation": "decoder_start_token_id = blank_token_id, no eos_token_id, "
                          "suppress_tokens = the duration logits"}
    blob.write(os.path.join(mr.OUT, dataset), manifest)


# pieces of the Parakeet tokenizer: text, the digits (added tokens, not special) and
# control tokens of both kinds (special and not)
PARAKEET_DECODES = [
    ["\u2581Im", "\u2581", "1", "5", "\u2581m", "m"],
    ["\u2581Im", "<|endoftext|>", "2"],
    ["\u2581Im", "<unk>", "<pad>", "3"],
    ["\u2581Im", "<|nospeech|>", "4"],
    ["\u2581Im", "<|startoftranscript|>", "<|pnc|>", "\u2581", "5"],
    [None, "\u2581Im", None, "\u2581mit", None],
]


def parakeet_decodes(proc, blank):
    """the processor's text (skip_special_tokens=True, as for the cases) of
    PARAKEET_DECODES - None stands for the blank"""
    tok = proc.tokenizer
    out = []
    for parts in PARAKEET_DECODES:
        ids = []
        for p in parts:
            if p is None:
                ids.append(blank)
                continue
            i = tok.convert_tokens_to_ids(p)
            if i is None or (i == tok.unk_token_id and p != tok.unk_token):
                raise ValueError(f"piece {p!r} not in the tokenizer")
            ids.append(int(i))
        out.append({"ids": ids, "text": proc.decode(ids, skip_special_tokens=True)})
        print(f"  decode {ids}: {out[-1]['text']!r}")
    return out


def asr_parakeet_ultra():
    """asr-parakeet for Parakeet Ultra (moondream/parakeet-ultra): F16 and F32
    weights, no processor and no generation_config.json of its own"""
    asr_parakeet(ULTRA_ID, ULTRA_REVISION, ["config.json", "model.safetensors",
                                            "tokenizer.json"],
                 "asr-parakeet-ultra", borrowed=True)


def asr_qwen3_17():
    """asr-qwen3 for Qwen3-ASR-1.7B"""
    asr_qwen3(QWEN_17_ID, QWEN_17_REVISION, "asr-qwen3-1.7b")


TARGETS = {"asr-frontend": asr_frontend, "asr-audio": asr_audio, "asr-qwen3": asr_qwen3,
           "asr-qwen3-1.7b": asr_qwen3_17, "asr-qwen3-text": asr_qwen3_text,
           "asr-parakeet": asr_parakeet, "asr-parakeet-ultra": asr_parakeet_ultra}

if __name__ == "__main__":
    torch.set_grad_enabled(False)
    mr.setup_determinism()
    names = sys.argv[1:] or list(TARGETS)
    for n in names:
        if n not in TARGETS:
            sys.exit(f"unknown target {n}; known: {', '.join(TARGETS)}")
        TARGETS[n]()
