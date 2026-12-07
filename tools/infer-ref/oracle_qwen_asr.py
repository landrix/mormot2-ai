#!/usr/bin/env python3
"""Oracle of the qwen-asr package (0.0.6) for the native speech recognition
(docs/native-asr.md): what its input handling does, run with the package itself.

Runs in its own venv (qwen-asr declares transformers==4.57.6, the reference environment of
make_reference*.py uses 5.19; see requirements-qwen-asr.txt), needs no model:
only qwen_asr.inference.utils is called.

Writes tests/data/infer-ref/asr-qwen-asr:
  gain/<case>/in, gain/<case>/out   float_range_normalize on small float32 inputs;
                                    InferAudioLimitPeak must give the same bits
                                    (TTestInferAudio.LimitPeakQwenAsr)
and records in its manifest what split_audio_into_chunks does with
tests/data/asr/de_long.wav. Its splitting is not ours (AsrSplit): the assertions
below hold the facts docs/native-asr.md states about it, so that a rerun shows
them again.
"""
import hashlib
import inspect
import json
import os
import platform
import sys
from datetime import datetime, timezone
from importlib.metadata import requires, version

import numpy as np
from qwen_asr.inference import utils as qu

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "tests", "data", "infer-ref", "asr-qwen-asr")
LONG_WAV = os.path.join(ROOT, "tests", "data", "asr", "de_long.wav")
SEED = 20261207
RATE = 16000


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


class Blob:
    """the format of make_reference.Blob (f32 only), without its torch imports"""

    def __init__(self):
        self.parts = []
        self.size = 0
        self.entries = []

    def add(self, name, array, note=None):
        a = np.ascontiguousarray(array, dtype="<f4")
        assert a.size > 0 and np.all(np.isfinite(a)), name
        raw = a.tobytes(order="C")
        e = {"name": name, "dtype": "f32", "shape": list(a.shape),
             "offset": self.size, "bytes": len(raw), "sha256": sha256_bytes(raw)}
        if note:
            e["note"] = note
        self.entries.append(e)
        self.parts.append(raw)
        self.size += len(raw)

    def write(self, folder, manifest):
        os.makedirs(folder, exist_ok=True)
        data = b"".join(self.parts)
        with open(os.path.join(folder, "tensors.bin"), "wb") as f:
            f.write(data)
        manifest["format"] = 1
        manifest["blob"] = {"file": "tensors.bin", "bytes": len(data),
                            "sha256": sha256_bytes(data), "byte_order": "little",
                            "layout": "row-major (C order)"}
        manifest["tensors"] = self.entries
        with open(os.path.join(folder, "manifest.json"), "w", encoding="utf-8",
                  newline="\n") as f:
            json.dump(manifest, f, indent=1, ensure_ascii=True)
            f.write("\n")
        print(f"  {os.path.relpath(folder, ROOT)}: {len(self.entries)} tensors")


def gain_cases():
    """(name, float32 samples, note)"""
    rng = np.random.default_rng(SEED)
    f = np.float32
    above1 = np.nextafter(f(1), f(2))
    return [
        ("quiet", [0.25, -0.5, 0, 0.125], "peak 0.5: unchanged"),
        ("peak4", [2, -1, 0.5, -4], "negative peak 4"),
        ("exact1", [1, -1, 0.3, -0.7], "peak exactly 1: unchanged"),
        ("zeros", [0, 0, 0], "silence: unchanged"),
        ("above1", [above1, 0.3, -0.7, 1], "peak one ulp above 1"),
        ("single", [5], "one sample"),
        ("int16", rng.integers(-32768, 32768, 64), "integers of the int16 range"),
        ("normal", 1.7 * rng.standard_normal(257), "std 1.7, 257 samples"),
        ("quietnoise", 0.05 * rng.standard_normal(100), "std 0.05: unchanged"),
    ]


def gain(blob):
    out = []
    for name, x, note in gain_cases():
        a = np.asarray(x, dtype=np.float32)
        y = qu.float_range_normalize(a.copy())
        assert y.dtype == np.float32
        # the rule docs/native-asr.md states: divide by the peak only above 1 (a
        # clip to [-1, 1] after it changes no finite value, so it is not tested)
        peak = np.float32(np.max(np.abs(a)))
        expect = (a / peak if peak > 1 else a.copy()).astype(np.float32)
        assert np.array_equal(y.view(np.uint32), expect.view(np.uint32)), name
        blob.add(f"gain/{name}/in", a, note)
        blob.add(f"gain/{name}/out", y, "float_range_normalize")
        out.append(name)
    assert qu.float_range_normalize(np.zeros(0, np.float32)).size == 0
    return out


def split():
    """what split_audio_into_chunks does with the long clip (facts for the docs)"""
    sig = inspect.signature(qu.split_audio_into_chunks)
    assert sig.parameters["search_expand_sec"].default == 5.0
    assert sig.parameters["min_window_ms"].default == 100.0
    assert qu.MAX_ASR_INPUT_SECONDS == 1200
    assert qu.MAX_FORCE_ALIGN_INPUT_SECONDS == 180
    assert qu.MIN_ASR_INPUT_SECONDS == 0.5
    wav = qu.normalize_audio_input(LONG_WAV)
    assert wav.dtype == np.float32 and wav.shape == (283989,)
    rec = {}
    for limit in (8.0, 10.0, 30.0):
        parts = qu.split_audio_into_chunks(wav, RATE, limit)
        rec[f"{limit:g}"] = {"samples": [int(c.shape[0]) for c, _ in parts],
                             "offset_sec": [round(float(o), 6) for _, o in parts]}
    # 8 s: the first cut near ours (7.58 s), the second piece longer than the
    # limit (search +-5 s around the nominal cut), the 0.1 s tail zero-padded
    # to 0.5 s; 30 s: one piece
    assert rec["8"]["samples"] == [121148, 161246, 8000], rec["8"]
    assert 283989 - 121148 - 161246 == 1595
    tail = qu.split_audio_into_chunks(wav, RATE, 8.0)[2][0]
    assert np.array_equal(tail[:1595], wav[-1595:]) and not np.any(tail[1595:])
    assert rec["10"]["samples"] == [210596, 73393], rec["10"]
    assert rec["30"]["samples"] == [283989], rec["30"]
    # the boundary search on synthetic signals: noise with one silent gap of
    # 0.2 s, limit 8 s - a gap 3 s after the nominal cut ends the first piece
    # (11 s long), gaps 6 s after or 5.5 s before it are not reached
    def first_piece(gap_sec):
        rng = np.random.default_rng(SEED)
        x = (0.3 * rng.standard_normal(20 * RATE)).astype(np.float32)
        g = int(gap_sec * RATE)
        x[g:g + RATE // 5] = 0
        return int(qu.split_audio_into_chunks(x, RATE, 8.0)[0][0].shape[0])
    for gap in (11.0, 14.0, 2.5):
        rec[f"gap_at_{gap:g}s_limit_8s"] = {"first_piece_samples": first_piece(gap)}
    assert rec["gap_at_11s_limit_8s"]["first_piece_samples"] == 11 * RATE
    f14 = rec["gap_at_14s_limit_8s"]["first_piece_samples"]
    f25 = rec["gap_at_2.5s_limit_8s"]["first_piece_samples"]
    assert 3 * RATE <= f14 <= 13 * RATE and f14 != 14 * RATE, f14
    assert 3 * RATE <= f25 <= 13 * RATE and f25 != int(2.5 * RATE), f25
    return rec


def main():
    assert "transformers==4.57.6" in requires("qwen-asr")
    blob = Blob()
    names = gain(blob)
    manifest = {
        "dataset": "asr-qwen-asr",
        "environment": {
            "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "platform": f"{platform.system()} {platform.machine()}",
            "python": platform.python_version(),
            "qwen-asr": version("qwen-asr"),
            "numpy": np.__version__,
            "librosa": version("librosa"),
            "soundfile": version("soundfile"),
            "generator": "tools/infer-ref/oracle_qwen_asr.py",
        },
        "gain_cases": names,
        "split_de_long": split(),
    }
    blob.write(OUT, manifest)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        sys.exit("no arguments")
    main()
