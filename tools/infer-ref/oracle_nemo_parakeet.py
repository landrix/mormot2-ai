#!/usr/bin/env python3
"""Second oracle for Parakeet TDT 0.6B v3 (docs/native-asr.md, B3): NeMo, NVIDIA's own
toolkit, on the cases of tests/data/infer-ref/asr-parakeet.

The reference set comes from transformers (make_reference_asr.py asr-parakeet), and the
Pascal search reproduces its steps. This script runs the .nemo checkpoint of the same
revision with NeMo's greedy TDT decoding (both strategies, "greedy_batch" and "greedy";
the script asserts that the checkpoint's decoding config names "greedy_batch" and prints
the class each strategy decodes with, which must differ) on the same audio, and compares per case:

  - the tokens that are not the blank, in order,
  - the encoder frame of each of them (NeMo's timestamp; in the reference the sum of
    the durations of the steps before it),
  - the text.

It refuses other inputs than those the result in docs/native-asr.md was found with (the
digest of the .nemo file, the nemo_toolkit version, the reference blob, the clips and
the cases). It writes nothing; it prints the comparison and exits with 1 when a case
differs.
Runs in its own venv (other torch and transformers versions than the reference venv; see
requirements-nemo.txt), e.g. on the Mac:

  HF_HOME=~/remote-toolchains/asr/hf ~/remote-toolchains/asr/venv-nemo/bin/python \\
      tools/infer-ref/oracle_nemo_parakeet.py
"""
import hashlib
import json
import os
import sys
from importlib.metadata import version

import numpy as np
import soundfile as sf
import torch
from huggingface_hub import hf_hub_download

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REF = os.path.join(ROOT, "tests", "data", "infer-ref", "asr-parakeet")
CLIPS = os.path.join(ROOT, "tests", "data", "asr")
NEMO_FILE = "parakeet-tdt-0.6b-v3.nemo"
# what the result in docs/native-asr.md was found with; any other input is refused
# (the manifest pins the blob, the clips, the cases with their tokens and texts)
MANIFEST_SHA256 = "332543102748efa94980020dc9b3e4a027f380ca0be1ab80439c03c3d285abb2"
NEMO_SHA256 = "3cbdc85877e668ca7b82d0d56770eb1fac76691f55d6b97545e8d61ca588d10d"
NEMO_VERSION = "3.0.0"
CASES = {"de_short": ("de_short.wav", 79189), "de_long": ("de_long.wav", 283989),
         "de_cut": ("de_short.wav", 61440)}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tensor(manifest, blob, name):
    e = next(t for t in manifest["tensors"] if t["name"] == name)
    if e["dtype"] != "i32":
        raise ValueError(f"{name}: {e['dtype']}")
    return np.frombuffer(blob, dtype="<i4", count=e["bytes"] // 4,
                         offset=e["offset"]).reshape(e["shape"])


def reference(manifest, blob, case):
    """tokens (not the blank, not the start token) and their frames"""
    name = case["name"]
    steps = tensor(manifest, blob, f"{name}/steps")
    durs = tensor(manifest, blob, f"{name}/durations")
    blank = manifest["config"]["decoder"]["blank"]
    tokens, frames = [], []
    frame = 0
    for i in range(len(steps)):
        if i > 0 and steps[i] != blank:
            tokens.append(int(steps[i]))
            frames.append(frame)
        frame += int(durs[i])
    if tokens != case["tokens"]:
        raise ValueError(f"{name}: steps and tokens of the manifest disagree")
    return tokens, frames


def main():
    import nemo.collections.asr as nemo_asr
    from omegaconf import open_dict

    path = os.path.join(REF, "manifest.json")
    if sha256(path) != MANIFEST_SHA256:
        raise ValueError("manifest.json is not the one the result was found with")
    with open(path, encoding="utf-8") as f:
        manifest = json.load(f)
    with open(os.path.join(REF, "tensors.bin"), "rb") as f:
        blob = f.read()
    if hashlib.sha256(blob).hexdigest() != manifest["blob"]["sha256"]:
        raise ValueError("tensors.bin does not match the manifest")
    for clip, digest in manifest["clips"].items():
        if sha256(os.path.join(CLIPS, clip)) != digest:
            raise ValueError(f"{clip} does not match the manifest")
    if sorted(manifest["clips"]) != ["de_long.wav", "de_short.wav"]:
        raise ValueError(f"clips of the manifest: {sorted(manifest['clips'])}")
    names = {c["name"]: (c["clip"], c["samples"]) for c in manifest["cases"]}
    if names != CASES or len(manifest["cases"]) != len(CASES):
        raise ValueError(f"cases of the manifest: {names}")
    if version("nemo_toolkit") != NEMO_VERSION:
        raise ValueError(f"nemo_toolkit {version('nemo_toolkit')}, expected {NEMO_VERSION}")
    model_id = manifest["model"]["id"]
    revision = manifest["model"]["revision"]
    path = hf_hub_download(model_id, NEMO_FILE, revision=revision)
    digest = sha256(path)
    if digest != NEMO_SHA256:
        raise ValueError(f"{NEMO_FILE}: sha256 {digest}")
    torch.set_num_threads(1)
    model = nemo_asr.models.ASRModel.restore_from(path, map_location="cpu")
    model.eval()
    print(f"nemo_toolkit {version('nemo_toolkit')}, torch {torch.__version__}, "
          f"{model_id}@{revision} {NEMO_FILE} sha256 {digest}")
    if model.cfg.decoding.strategy != "greedy_batch":
        raise ValueError(f"decoding strategy of the checkpoint: {model.cfg.decoding.strategy}")
    differ = 0
    classes = set()
    for strategy in ("greedy_batch", "greedy"):
        cfg = model.cfg.decoding
        with open_dict(cfg):
            cfg.strategy = strategy
        model.change_decoding_strategy(cfg, verbose=False)
        cls = type(model.decoding.decoding).__name__
        classes.add(cls)
        print(f"{strategy}: {cls}")
        for case in manifest["cases"]:
            wav, sr = sf.read(os.path.join(CLIPS, case["clip"]), dtype="float32")
            if sr != 16000 or wav.ndim != 1:
                raise ValueError(f"{case['clip']}: {sr} Hz, shape {wav.shape}")
            if case["cut_samples"] is not None:
                wav = wav[:case["cut_samples"]]
            if len(wav) != case["samples"]:
                raise ValueError(f"{case['name']}: {len(wav)} samples")
            hyp = model.transcribe([wav], batch_size=1, return_hypotheses=True,
                                   verbose=False)[0]
            tokens = [int(t) for t in hyp.y_sequence]
            frames = [int(t) for t in hyp.timestamp]
            ref_tokens, ref_frames = reference(manifest, blob, case)
            same = (tokens == ref_tokens, frames == ref_frames, hyp.text == case["text"])
            print(f"{strategy:12} {case['name']:9} tokens {'=' if same[0] else '!='} "
                  f"frames {'=' if same[1] else '!='} text {'=' if same[2] else '!='} "
                  f"({len(tokens)} tokens): {hyp.text!r}")
            if not all(same):
                differ += 1
                print(f"  nemo      {tokens}\n            {frames}\n"
                      f"  reference {ref_tokens}\n            {ref_frames}\n"
                      f"  text      {case['text']!r}")
    if len(classes) != 2:
        raise ValueError(f"the two strategies decode with {classes}")
    print("same on every case" if differ == 0 else f"{differ} cases differ")
    return 1 if differ else 0


if __name__ == "__main__":
    sys.exit(main())
