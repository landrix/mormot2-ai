#!/usr/bin/env python3
"""Reference data for phase D slice D7a of the native inference engine: Qwen3.5
(Gated DeltaNet beside gated full attention).

Targets (all of them when called without arguments):
  tiny-qwen35           tests/data/infer-ref/tiny-qwen35: a seeded 4-layer Qwen3.5 in the
                        layout of the published checkpoints (Qwen3_5ForConditionalGeneration,
                        model_type qwen3_5, the text settings in text_config, the tensors
                        under model.language_model., a tiny vision tower under model.visual.
                        and an mtp tensor beside them that a text model leaves alone): the
                        default layer types (three linear_attention, then full_attention),
                        2 key and 2 value heads of 16 in the DeltaNet layers with a
                        convolution of 4, full attention with an output gate, 4 heads of 32,
                        2 KV heads, a quarter of each head rotating; tied head; BF16 weights.
                        Every state, the logits, greedy continuations, the rotary factors of
                        positions 0..63, and the logits of every position computed one
                        token at a time with the cache (the recurrent form) beside those of
                        one pass (the chunked form)
  tiny-qwen35-text      tests/data/infer-ref/tiny-qwen35/text: Qwen3_5ForCausalLM
                        (model_type qwen3_5_text, the settings at the top, the tensors under
                        model.), 5 layers of explicit layer_types (linear, full, linear,
                        linear, full), 2 key heads read by 4 value heads (repeat_interleave),
                        a convolution of 3, half of each head rotating, an untied head
  tiny-qwen35-linear    tests/data/infer-ref/tiny-qwen35/linear: as tiny-qwen35-text with 3
                        layers, all linear_attention - no attention layer at all
  tiny-qwen35-gguf      tests/data/infer-ref/tiny-qwen35/gguf (D7f): both tiny models as
                        llama.cpp's converter writes qwen35 (the keys of
                        ggml-org/Qwen3.5-0.8B-GGUF), matrices in BF16 or Q8_0, the value heads
                        of text tiled, an mtp layer after the published one, damaged files;
                        no expected values of their own (needs both tiny folders first)
  qwen35-0.8b           tests/data/infer-ref/qwen35-0.8b: Qwen/Qwen3.5-0.8B at the pinned
                        revision (LAI_QWEN35_DIR, else the Hugging Face cache): ids of a few
                        prompts (plain text and the chat template without thinking),
                        logits of the last position, the last row of every state, greedy
                        continuations with the cache
  qwen38-27b            tests/data/infer-ref/qwen38-27b (D7g, only when named): the same
                        prompts and states for Qwen/Qwen3.8-27B at the pinned revision
                        (LAI_QWEN38_DIR, else vendor/models/qwen3.8-27b; nothing is
                        downloaded). The BF16 matrices stay BF16 and go to float32 only
                        inside their products (about 60 GB of RAM instead of 110); with
                        LAI_QWEN35_UPCAST=1 qwen35-0.8b takes the same path into
                        qwen35-0.8b-upcast, which must equal qwen35-0.8b bit for bit

Same environment, format and rules as make_reference.py. Every tiny case is checked
twice: two runs give the same bits, and - where the transformers cache could be used
(cache_ok in the manifest of tiny-qwen35-linear) - the greedy continuation with the
cache equals the one recomputed without cache; otherwise two greedy runs without cache. Without the fla and causal-conv1d packages
transformers takes its torch paths: torch_chunk_gated_delta_rule for a prompt,
torch_recurrent_gated_delta_rule for a cached step, causal_conv1d_fn / _update.
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_reference as mr  # noqa: E402
import make_reference_d4 as d4  # noqa: E402
import make_reference_qwen3 as q3  # noqa: E402

TINY_SEED = 20261021
ROPE_POSITIONS = 64
VOCAB = 96


def seeded_weights(model, seed):
    """BF16-exact weights: the zero-centered norms (1 + weight) around 1, the gated
    norm of the DeltaNet around 1, decays that keep a memory over the cases
    (A between 0.05 and 1), a convolution that mixes the tokens"""
    torch.manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("linear_attn.norm.weight"):
                p.copy_(1.0 + 0.25 * torch.randn_like(p))
            elif name.endswith("norm.weight"):
                p.copy_(0.25 * torch.randn_like(p))
            elif name.endswith("A_log"):
                p.copy_(torch.empty_like(p).uniform_(0.05, 1.0).log())
            elif name.endswith("dt_bias"):
                p.copy_(0.5 * torch.randn_like(p))
            elif name.endswith("conv1d.weight"):
                p.copy_(0.3 * torch.randn_like(p))
            else:
                p.copy_(0.08 * torch.randn_like(p))
            p.copy_(p.to(torch.bfloat16).to(torch.float32))
    model.eval()


def text_model(model):
    inner = model.model
    return inner.language_model if hasattr(inner, "language_model") else inner


def record(model, ids):
    """one forward pass without cache: the input of the first layer, every layer
    output, the mixer (DeltaNet or attention) and MLP output of layer 0, the final
    norm and the logits"""
    taken = {}
    hooks = []
    inner = text_model(model)

    def keep(name):
        def hook(_mod, _inp, out):
            taken[name] = (out[0] if isinstance(out, tuple) else out).detach().clone()
        return hook

    hooks.append(inner.embed_tokens.register_forward_hook(keep("embed")))
    for i, layer in enumerate(inner.layers):
        hooks.append(layer.register_forward_hook(keep(f"layer{i:02d}")))
    first = inner.layers[0]
    mixer = first.linear_attn if first.block_type == "linear_attention" else first.self_attn
    hooks.append(mixer.register_forward_hook(keep("layer00_attn")))
    hooks.append(first.mlp.register_forward_hook(keep("layer00_mlp")))
    hooks.append(inner.norm.register_forward_hook(keep("norm")))
    try:
        with torch.no_grad():
            out = model(input_ids=torch.tensor([ids]), use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    taken["logits"] = out.logits.detach().clone()
    return {k: v[0].numpy() for k, v in taken.items()}


def stepwise(model, ids):
    """the logits of every position, one token at a time with the cache: the
    recurrent form of the delta rule and the convolution update"""
    rows = []
    past = None
    with torch.no_grad():
        for t in ids:
            o = model(input_ids=torch.tensor([[t]]), past_key_values=past, use_cache=True)
            past = o.past_key_values
            rows.append(o.logits[0, -1].clone())
    return torch.stack(rows).numpy()


def greedy_margins_no_cache(model, ids, count):
    """greedy without cache, every step a full pass: the new tokens and the gap
    between the two largest logits of each step"""
    seq = list(ids)
    new, margins = [], []
    with torch.no_grad():
        for _ in range(count):
            row = model(input_ids=torch.tensor([seq]), use_cache=False).logits[0, -1]
            top = torch.topk(row, 2)
            t = int(top.indices[0])
            new.append(t)
            margins.append(float(top.values[0] - top.values[1]))
            seq.append(t)
    return new, margins


def cases(back, seed, cache=True):
    """cache False: a model whose transformers cache cannot be used (no
    attention layer) - no stepwise logits, greedy recomputed without cache"""
    rng = np.random.default_rng(seed)
    seqs = [rng.integers(3, VOCAB, size=n).tolist() for n in d4.LENGTHS]
    blob = mr.Blob()
    entries = []
    for k, ids in enumerate(seqs):
        a = record(back, ids)
        b = record(back, ids)
        for name in a:
            if not np.array_equal(a[name], b[name]):
                raise ValueError(f"case {k} {name}: two runs differ")
        e = {"case": k, "ids": ids, "tokens": len(ids)}
        blob.add(f"case{k}.ids", np.array(ids, dtype=np.int64))
        for name, v in a.items():
            blob.add(f"case{k}.{name}", v)
        if cache:
            steps = stepwise(back, ids)
            blob.add(f"case{k}.logits_steps", steps,
                     "the logits of every position, one token at a time with the cache")
            e["steps_vs_pass"] = float(np.abs(steps - a["logits"]).max())
            new, margins = d4.greedy(back, ids, d4.GREEDY_TOKENS)
            if q3.greedy_no_cache(back, ids, d4.GREEDY_TOKENS, []) != new:
                raise ValueError(f"case {k}: greedy with and without cache differ")
        else:
            new, margins = greedy_margins_no_cache(back, ids, d4.GREEDY_TOKENS)
            if greedy_margins_no_cache(back, ids, d4.GREEDY_TOKENS)[0] != new:
                raise ValueError(f"case {k}: two greedy runs differ")
        blob.add(f"case{k}.greedy", np.array(new, dtype=np.int64))
        blob.add(f"case{k}.greedy_margin", np.array(margins, dtype=np.float32))
        e["greedy"] = new
        e["min_margin"] = min(margins)
        entries.append(e)
    return blob, entries


def rope_factors(rotary):
    """cos and sin of positions 0..ROPE_POSITIONS-1 ([positions, rotary dims / 2]:
    the first half of what the model applies; the three position rows of a text
    token are equal, so the interleaved sections change nothing)"""
    pos = torch.arange(ROPE_POSITIONS).unsqueeze(0)
    x = torch.zeros(1, dtype=torch.float32)
    with torch.no_grad():
        cos, sin = rotary(x, pos)
    half = cos.shape[-1] // 2
    if not (torch.equal(cos[..., :half], cos[..., half:]) and
            torch.equal(sin[..., :half], sin[..., half:])):
        raise ValueError("the rotary halves differ")
    return cos[0, :, :half].numpy(), sin[0, :, :half].numpy()


def recurrence_acts(back, ids):
    """the recurrent state carries: the same tokens with the DeltaNet decay at
    its fastest (A huge: the state forgets at once) give other logits"""
    with torch.no_grad():
        a = back(input_ids=torch.tensor([ids]), use_cache=False).logits[0, -1].clone()
        keep = []
        for layer in text_model(back).layers:
            if layer.block_type == "linear_attention":
                keep.append((layer.linear_attn.A_log, layer.linear_attn.A_log.clone()))
                layer.linear_attn.A_log.fill_(30.0)
        try:
            b = back(input_ids=torch.tensor([ids]), use_cache=False).logits[0, -1]
        finally:
            for p, v in keep:
                p.copy_(v)
    if torch.equal(a, b):
        raise ValueError("the recurrent state changes nothing")
    return float((a - b).abs().max())


def gate_acts(back, ids):
    """the output gate of the full attention bites: with the gate rows of q_proj
    zeroed (sigmoid 0.5 everywhere) the logits change"""
    with torch.no_grad():
        a = back(input_ids=torch.tensor([ids]), use_cache=False).logits[0, -1].clone()
        keep = []
        for layer in text_model(back).layers:
            if layer.block_type == "full_attention":
                at = layer.self_attn
                w = at.q_proj.weight
                keep.append((w, w.clone()))
                v = w.view(at.config.num_attention_heads, 2 * at.head_dim, -1)
                v[:, at.head_dim:, :] = 0
        try:
            b = back(input_ids=torch.tensor([ids]), use_cache=False).logits[0, -1]
        finally:
            for p, v in keep:
                p.copy_(v)
    if torch.equal(a, b):
        raise ValueError("the output gate changes nothing")
    return float((a - b).abs().max())


def save(sd, folder, extra=None):
    from safetensors.torch import save_file
    os.makedirs(folder, exist_ok=True)
    sd = {k: v.to(torch.bfloat16).contiguous() for k, v in sd.items()}
    if extra:
        sd.update(extra)
    st = os.path.join(folder, "model.safetensors")
    save_file(sd, st, metadata={"format": "pt"})
    return st


def write_json(conf, folder):
    with open(os.path.join(folder, "config.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(conf, f, indent=1)
        f.write("\n")


TINY_TEXT = {
    "vocab_size": VOCAB, "hidden_size": 64, "intermediate_size": 96,
    "num_hidden_layers": 4, "num_attention_heads": 4, "num_key_value_heads": 2,
    "head_dim": 32, "linear_conv_kernel_dim": 4, "linear_key_head_dim": 16,
    "linear_value_head_dim": 16, "linear_num_key_heads": 2, "linear_num_value_heads": 2,
    "full_attention_interval": 4, "hidden_act": "silu", "rms_norm_eps": 1e-6,
    "max_position_embeddings": 512, "attention_bias": False, "attention_dropout": 0.0,
    "attn_output_gate": True, "mlp_only_layers": [], "tie_word_embeddings": True,
    "rope_parameters": {"rope_type": "default", "rope_theta": 10000000.0,
                        "partial_rotary_factor": 0.25, "mrope_interleaved": True,
                        "mrope_section": [2, 1, 1]},
    "bos_token_id": None, "eos_token_id": 1, "pad_token_id": None, "use_cache": True,
    "initializer_range": 0.02,
}

TINY_VISION = {
    "depth": 1, "hidden_size": 32, "intermediate_size": 64, "num_heads": 2,
    "out_hidden_size": 64, "patch_size": 16, "spatial_merge_size": 2,
    "temporal_patch_size": 2, "num_position_embeddings": 64,
    "hidden_act": "gelu_pytorch_tanh", "in_channels": 3,
}

TEXT_TEXT = dict(TINY_TEXT)
TEXT_TEXT.update({
    "num_hidden_layers": 5, "linear_num_value_heads": 4, "linear_conv_kernel_dim": 3,
    "linear_value_head_dim": 8,
    "tie_word_embeddings": False,
    "layer_types": ["linear_attention", "full_attention", "linear_attention",
                    "linear_attention", "full_attention"],
    "rope_parameters": {"rope_type": "default", "rope_theta": 10000000.0,
                        "partial_rotary_factor": 0.5, "mrope_interleaved": True,
                        "mrope_section": [4, 2, 2]},
})
del TEXT_TEXT["full_attention_interval"]


def load_back(cls, folder):
    back = cls.from_pretrained(folder, dtype=torch.float32, attn_implementation="eager")
    back.eval()
    return back


def check_layers(back, types):
    got = [layer.block_type for layer in text_model(back).layers]
    if got != types:
        raise ValueError(f"layer types {got}")


def finish(folder, back, blob, entries, manifest, gate=True):
    longest = entries[-1]["ids"]
    manifest["recurrence_effect"] = recurrence_acts(back, longest)
    if gate:
        manifest["gate_effect"] = gate_acts(back, longest)
    cos, sin = rope_factors(text_model(back).rotary_emb)
    blob.add("rope.cos", cos)
    blob.add("rope.sin", sin)
    manifest["environment"] = mr.environment()
    manifest["cases"] = entries
    blob.write(folder, manifest)


def tiny_qwen35():
    print("tiny Qwen3.5")
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration
    folder = os.path.join(mr.OUT, "tiny-qwen35")
    text = dict(TINY_TEXT)
    cfg = Qwen3_5Config(text_config=dict(text), vision_config=dict(TINY_VISION),
                        tie_word_embeddings=True)
    model = Qwen3_5ForConditionalGeneration(cfg)
    seeded_weights(model, TINY_SEED)
    sd = {k: v for k, v in model.state_dict().items() if k != "lm_head.weight"}
    # the published checkpoints carry the multi-token prediction head beside the
    # model (Qwen3_5PreTrainedModel ignores ^mtp.*): one such tensor
    torch.manual_seed(TINY_SEED + 7)
    mtp = {"mtp.fc.weight": (0.08 * torch.randn(64, 128)).to(torch.bfloat16)}
    st = save(sd, folder, mtp)
    conf = {"architectures": ["Qwen3_5ForConditionalGeneration"], "model_type": "qwen3_5",
            "text_config": dict(text, model_type="qwen3_5_text", dtype="bfloat16"),
            "vision_config": dict(TINY_VISION, model_type="qwen3_5"),
            "image_token_id": 90, "video_token_id": 91, "vision_start_token_id": 92,
            "vision_end_token_id": 93, "tie_word_embeddings": True}
    write_json(conf, folder)
    back = load_back(Qwen3_5ForConditionalGeneration, folder)
    check_layers(back, ["linear_attention"] * 3 + ["full_attention"])
    blob, entries = cases(back, TINY_SEED)
    manifest = {
        "dataset": "tiny-qwen35",
        "note": "seeded Qwen3.5 (Qwen3_5ForConditionalGeneration, text only), 4 layers "
                "of the default types: 0..2 linear_attention (Gated DeltaNet: 2 key and "
                "2 value heads of 16, a depthwise causal convolution of 4 with silu, "
                "q and k L2-normed, beta = sigmoid(b), decay g = -exp(A_log) "
                "softplus(a + dt_bias), a gated RMSNorm per value head, out_proj), 3 "
                "full_attention (4 heads of 32, 2 KV heads, q_proj twice as wide: per "
                "head the query, then the gate; q and k normed; a quarter of each head "
                "rotating with theta 1e7; the output times sigmoid(gate)); RMSNorms "
                "times (1 + weight), the gated one times its weight; hidden 64, SwiGLU "
                "96; tied head; BF16 weights; a tiny vision tower under model.visual. "
                "and one mtp tensor, both outside the text model. Per case (5, 13, 29 "
                "tokens): embed, layerNN, layer00_attn (the DeltaNet output), "
                "layer00_mlp, norm, logits (all positions, one pass: the chunked delta "
                "rule), logits_steps (the same positions one token at a time with the "
                "cache: the recurrent rule), greedy (24 tokens, no eos) with the top-2 "
                "margin - checked equal with the transformers cache and without. "
                "rope.cos / rope.sin [64, 4]",
        "config": json.load(open(os.path.join(folder, "config.json"), encoding="utf-8")),
        "safetensors_sha256": mr.sha256_file(st),
        "seed": TINY_SEED,
    }
    finish(folder, back, blob, entries, manifest)


def tiny_qwen35_text():
    print("tiny Qwen3.5, text layout")
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
    folder = os.path.join(mr.OUT, "tiny-qwen35", "text")
    cfg = Qwen3_5TextConfig(**TEXT_TEXT)
    model = Qwen3_5ForCausalLM(cfg)
    seeded_weights(model, TINY_SEED + 1)
    st = save(model.state_dict(), folder)
    conf = dict(TEXT_TEXT, architectures=["Qwen3_5ForCausalLM"],
                model_type="qwen3_5_text", dtype="bfloat16")
    write_json(conf, folder)
    back = load_back(Qwen3_5ForCausalLM, folder)
    check_layers(back, TEXT_TEXT["layer_types"])
    if torch.equal(back.lm_head.weight, text_model(back).embed_tokens.weight):
        raise ValueError("the head is tied")
    blob, entries = cases(back, TINY_SEED + 1)
    manifest = {
        "dataset": "tiny-qwen35/text",
        "note": "seeded Qwen3.5 as Qwen3_5ForCausalLM (model_type qwen3_5_text, the "
                "settings at the top of config.json, tensors under model., lm_head of "
                "its own), 5 layers: linear, full, linear, linear, full; 2 key heads "
                "read by 4 value heads (each key head by two neighbours: "
                "repeat_interleave), value heads of 8 values for keys of 16, a "
                "convolution of 3, half of each head rotating; "
                "otherwise as tiny-qwen35; the same kinds of cases",
        "config": json.load(open(os.path.join(folder, "config.json"), encoding="utf-8")),
        "safetensors_sha256": mr.sha256_file(st),
        "seed": TINY_SEED + 1,
    }
    finish(folder, back, blob, entries, manifest)


# no attention layer at all: three DeltaNet layers (backlog point 9)
LINEAR_TEXT = dict(TEXT_TEXT)
LINEAR_TEXT.update({
    "num_hidden_layers": 3,
    "layer_types": ["linear_attention"] * 3,
})


def tiny_qwen35_linear():
    print("tiny Qwen3.5, DeltaNet layers only")
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
    folder = os.path.join(mr.OUT, "tiny-qwen35", "linear")
    cfg = Qwen3_5TextConfig(**LINEAR_TEXT)
    model = Qwen3_5ForCausalLM(cfg)
    seeded_weights(model, TINY_SEED + 2)
    st = save(model.state_dict(), folder)
    conf = dict(LINEAR_TEXT, architectures=["Qwen3_5ForCausalLM"],
                model_type="qwen3_5_text", dtype="bfloat16")
    write_json(conf, folder)
    back = load_back(Qwen3_5ForCausalLM, folder)
    check_layers(back, LINEAR_TEXT["layer_types"])
    # probe the transformers cache of this model: only the refusal of a cache
    # of linear attention layers alone (the message recorded as cache_error)
    # means the cases go without it - any other error stops the generator
    cache_error = None
    try:
        with torch.no_grad():
            back(input_ids=torch.tensor([[3, 4]]), use_cache=True)
    except ValueError as e:
        if not ("get_seq_length" in str(e) and
                "only contain LinearAttention layers" in str(e)):
            raise
        cache_error = str(e)
    cache_ok = cache_error is None
    blob, entries = cases(back, TINY_SEED + 2, cache=cache_ok)
    note = ("seeded Qwen3.5 as Qwen3_5ForCausalLM with 3 layers, all "
            "linear_attention - a model without any attention layer; otherwise "
            "the settings of tiny-qwen35/text (2 key heads read by 4 value heads, "
            "a convolution of 3, an untied head); the same kinds of cases, no "
            "output gate to probe")
    if cache_ok:
        note += "; logits_steps through the transformers cache"
    else:
        note += ("; cache_ok false: a forward with the transformers cache raised "
                 "(cache_error), so no logits_steps and greedy recomputed without "
                 "cache every step")
    manifest = {
        "dataset": "tiny-qwen35/linear",
        "note": note,
        "config": json.load(open(os.path.join(folder, "config.json"), encoding="utf-8")),
        "safetensors_sha256": mr.sha256_file(st),
        "seed": TINY_SEED + 2,
        "cache_ok": cache_ok,
        "cache_error": cache_error,
    }
    finish(folder, back, blob, entries, manifest, gate=False)


QWEN35_ID = "Qwen/Qwen3.5-0.8B"
QWEN35_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
QWEN35_SHA256 = {
    "model.safetensors-00001-of-00001.safetensors":
        "04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696",
    "tokenizer.json":
        "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
}
QWEN35_PROMPTS = [
    ("raw", "The capital of France is"),
    ("german", "Die Handwerkskammer prüft die Rechnung des Betriebs, weil"),
    ("code", "def fibonacci(n):\n    "),
    ("chat", None),  # the chat template of the revision, thinking off
]
QWEN35_CHAT = [{"role": "user", "content": "What is 17 times 23? Answer briefly."}]
QWEN35_GREEDY = 24

QWEN38_ID = "Qwen/Qwen3.8-27B"
QWEN38_REVISION = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
QWEN38_SHA256 = {
    "model-00001-of-00018.safetensors":
        "ba0ce20aae489ad196733da5064bcdf159a1fe84f53336648196e1ebb7751b1c",
    "model-00002-of-00018.safetensors":
        "06a148c01bfbe3faa14a5f184a7ff29a706f7ae1c8b2705d2058e26d17a001fb",
    "model-00003-of-00018.safetensors":
        "2e1bf62cbcd406eaa64b60d10353e1f0ef4039d0976e56f05cabe953454f9968",
    "model-00004-of-00018.safetensors":
        "511e34063187882659753c4d93f3859f93c019fd438d8813071921c81d9a3f1a",
    "model-00005-of-00018.safetensors":
        "635cb53446dc74f219740fc59e18b774f877b803b9722e289ca62575a6efa701",
    "model-00006-of-00018.safetensors":
        "0bc5214fac607f0e6cc92eec3789d4b8559410ef9fce66621ba8158e8410dae0",
    "model-00007-of-00018.safetensors":
        "80b0c49033e9a0d5762562aa12f4acdb7f54da586f3d0110f28c48d91cf07892",
    "model-00008-of-00018.safetensors":
        "7192c5b66185d3592927daabee1cc19e6f6e0ce75988ee20e824b624765fda79",
    "model-00009-of-00018.safetensors":
        "af3c48cc37af44f3db6ae0579baf019180d48d9c527caa0a1f03ff85813a56d8",
    "model-00010-of-00018.safetensors":
        "163490a76f3bea3a40855b7efc04ce6d27afaf1a34f0bbde495b9491f76457c9",
    "model-00011-of-00018.safetensors":
        "5f3ae1b948aeee39da77aec558e8236cd65fe4d7cb7686a76bb007acc563c6d8",
    "model-00012-of-00018.safetensors":
        "a3de1c7114677a8f5ac5c4892c90e8238ea5c1e2038c80e757dfc87c3902ca55",
    "model-00013-of-00018.safetensors":
        "06ab79a41f74c9c5cb734816feb0c7fc364104b227165ee7391231e1155aa02a",
    "model-00014-of-00018.safetensors":
        "4138ed94603065ba884bbcadedb04d7718bb40117e85e6f5c6fc5b9c05b7a85b",
    "model-00015-of-00018.safetensors":
        "69224e27b9de4e7dbf6fc936c6eaae08447bda3b80a6c31a871ab451173afd22",
    "model-00016-of-00018.safetensors":
        "73cb9a1089fb6155cb648609478d6633be8a5c7d9ca5a05bc8925ce8a553cefe",
    "model-00017-of-00018.safetensors":
        "beb51f01056142ac4984bd800507b0dd0fd18de57f8e9ef6ea41d1a3598983a8",
    "model-00018-of-00018.safetensors":
        "1d3479509e21494658f9b64d317f5ea8e55c4025d28c702d6c4d0b356ce8ea06",
    "tokenizer.json":
        "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3",
}


def qwen35_folder():
    folder = os.environ.get("LAI_QWEN35_DIR")
    if folder:
        return folder
    from huggingface_hub import snapshot_download
    return snapshot_download(QWEN35_ID, revision=QWEN35_REVISION)


def upcast_in_products(model, folder):
    """keep the BF16 matrices of every Linear and the embedding, take each to float32
    (exact) only inside its product; everything else (norms, convolution, A_log, dt
    bias) read again from the files in its stored type (A_log and the gated norm can be
    F32 there, which a BF16 load rounds) and taken to float32: the same arithmetic as a
    float32 load, in half the RAM"""
    import types
    import torch.nn.functional as F
    from safetensors import safe_open
    big = set()

    def linear(self, x):
        b = None if self.bias is None else self.bias.float()
        return F.linear(x, self.weight.float(), b)

    def embedding(self, ids):
        return F.embedding(ids, self.weight, self.padding_idx).float()

    for mod in model.modules():
        if isinstance(mod, torch.nn.Linear):
            mod.forward = types.MethodType(linear, mod)
            big.add(id(mod.weight))
        elif isinstance(mod, torch.nn.Embedding):
            mod.forward = types.MethodType(embedding, mod)
            big.add(id(mod.weight))
    for p in model.parameters():
        if id(p) not in big:
            continue
        if p.dtype != torch.bfloat16:
            raise ValueError(f"a matrix in {p.dtype}")
    index = os.path.join(folder, "model.safetensors.index.json")
    if os.path.exists(index):
        with open(index, encoding="utf-8") as f:
            where = json.load(f)["weight_map"]
    else:
        files = [n for n in os.listdir(folder) if n.endswith(".safetensors")]
        if len(files) != 1:
            raise ValueError(f"{folder}: no index and {len(files)} safetensors files")
        with safe_open(os.path.join(folder, files[0]), "pt") as f:
            where = {k: files[0] for k in f.keys()}
    small = {}
    for name, p in model.named_parameters():
        if id(p) not in big:
            small.setdefault(where[name], []).append((name, p))
    with torch.no_grad():
        for file, params in small.items():
            with safe_open(os.path.join(folder, file), "pt") as f:
                for name, p in params:
                    t = f.get_tensor(name)
                    if t.shape != p.shape:
                        raise ValueError(f"{name}: {tuple(t.shape)} in the file")
                    p.data = t.float()
        for name, b in model.named_buffers():
            if b.is_floating_point() and b.dtype != torch.float32:
                raise ValueError(f"buffer {name} in {b.dtype}")


def qwen35_real(dataset, model_id, revision, sha256, folder, upcast):
    """ids, the last row of every state, the last logits and a greedy continuation of
    QWEN35_PROMPTS for a published Qwen3.5-style checkpoint"""
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
    for name, want in sha256.items():
        got = mr.sha256_file(os.path.join(folder, name))
        if got != want:
            raise ValueError(f"{name}: sha256 {got}, pinned {want}")
    with open(os.path.join(folder, "config.json"), encoding="utf-8") as f:
        conf = json.load(f)
    tok = AutoTokenizer.from_pretrained(folder)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        folder, dtype=torch.bfloat16 if upcast else torch.float32,
        attn_implementation="eager")
    model.eval()
    if upcast:
        upcast_in_products(model, folder)
    eos = [tok.convert_tokens_to_ids("<|im_end|>"), conf["text_config"]["eos_token_id"]]
    blob = mr.Blob()
    entries = []
    for k, (kind, text) in enumerate(QWEN35_PROMPTS):
        if text is None:
            rendered = tok.apply_chat_template(QWEN35_CHAT, add_generation_prompt=True,
                                               tokenize=False, enable_thinking=False)
            ids = tok(rendered, add_special_tokens=False)["input_ids"]
        else:
            rendered = text
            ids = tok(text, add_special_tokens=False)["input_ids"]
        print(f"  case {k} ({kind}): {len(ids)} tokens", flush=True)
        x = torch.tensor([ids])
        taken = {}
        hooks = []

        def keep(name):
            def hook(_mod, _inp, out):
                o = out[0] if isinstance(out, tuple) else out
                if o.dtype != torch.float32:
                    raise ValueError(f"{name}: {o.dtype}")
                taken[name] = o[0, -1].detach().float().clone()
            return hook

        inner = text_model(model)
        hooks.append(inner.embed_tokens.register_forward_hook(keep("embed")))
        for i, layer in enumerate(inner.layers):
            hooks.append(layer.register_forward_hook(keep(f"layer{i:02d}")))
        hooks.append(inner.norm.register_forward_hook(keep("norm")))
        try:
            with torch.no_grad():
                out = model(input_ids=x, use_cache=False)
        finally:
            for h in hooks:
                h.remove()
        if out.logits.dtype != torch.float32:
            raise ValueError(f"logits: {out.logits.dtype}")
        logits = out.logits[0, -1].float().numpy()
        if k == 0:
            with torch.no_grad():
                again = model(input_ids=x, use_cache=False).logits[0, -1].float().numpy()
            if not np.array_equal(logits, again):
                raise ValueError("two runs differ")
        greedy, margins = q3.greedy(model, ids, QWEN35_GREEDY, eos)
        blob.add(f"case{k}.ids", np.asarray(ids, dtype=np.int32))
        blob.add(f"case{k}.logits_last", logits)
        for name, v in taken.items():
            blob.add(f"case{k}.last.{name}", v.numpy(), "the state at the last position")
        blob.add(f"case{k}.greedy", np.asarray(greedy, dtype=np.int32))
        blob.add(f"case{k}.greedy_margin", np.asarray(margins, dtype=np.float32))
        entries.append({"case": k, "kind": kind, "text": rendered, "tokens": len(ids),
                        "greedy_text": tok.decode(greedy), "min_margin": min(margins)})
    how = ("BF16 weights kept, every matrix taken to float32 (exactly) inside its "
           "product and everything else in float32 - the arithmetic of a float32 load"
           if upcast else "BF16 weights upcast exactly")
    manifest = {
        "dataset": dataset,
        "note": f"{model_id} (Qwen3_5ForConditionalGeneration, text only), {how}, "
                "computed in float32, eager attention, one "
                "thread, the torch paths of the delta rule. Per case: ids (tokenizer.json "
                "of the revision, no special tokens added; case 3 the chat template with "
                "the generation prompt and enable_thinking false), logits_last, "
                "last.embed / last.layerNN / last.norm: the row of the last position, "
                "greedy up to 24 tokens with the cache (eos: <|im_end|> and "
                "<|endoftext|>) and the top-2 margin per step",
        "model": {"id": model_id, "revision": revision, "sha256": sha256},
        "eos": eos,
        "config": conf,
        "environment": mr.environment(),
        "cases": entries,
    }
    blob.write(os.path.join(mr.OUT, dataset), manifest)


def qwen35_08b():
    print("Qwen3.5-0.8B")
    upcast = os.environ.get("LAI_QWEN35_UPCAST") == "1"  # only to check the 27B path
    qwen35_real("qwen35-0.8b-upcast" if upcast else "qwen35-0.8b", QWEN35_ID,
                QWEN35_REVISION, QWEN35_SHA256, qwen35_folder(), upcast)


def qwen38_27b():
    print("Qwen3.8-27B")
    folder = os.environ.get("LAI_QWEN38_DIR",
                            os.path.join(mr.ROOT, "vendor", "models", "qwen3.8-27b"))
    qwen35_real("qwen38-27b", QWEN38_ID, QWEN38_REVISION, QWEN38_SHA256, folder, True)


def reorder_v_heads(a, dim, num_k, per_k, head_dim):
    """llama.cpp's _reorder_v_heads: the value heads along dim from grouped by key
    head [G0 v0..v(r-1), G1 v0..] to tiled [G0 v0, G1 v0, .., G0 v1, G1 v1, ..]"""
    shape = list(a.shape)
    a = a.reshape(shape[:dim] + [num_k, per_k, head_dim] + shape[dim + 1:])
    a = np.swapaxes(a, dim, dim + 1)
    return np.ascontiguousarray(a).reshape(shape)


def qwen35_gguf_tensors(g, cfg, sd, matrix):
    """the tensors of a qwen35 GGUF as llama.cpp's converter (Qwen3_5TextModel,
    _LinearAttentionVReorderBase, Qwen3NextModel.modify_tensors) writes them: the
    weights in float32 before any change (BF16 is converted first), the value heads
    tiled when there are more of them than key heads, A_log as -exp(A_log), every
    norm but linear_attn.norm as 1 + weight, conv1d squeezed; 1-D tensors, norms and
    conv1d in F32, the matrices in BF16 (the bits of the float32 values: exact) or
    in Q8_0 from ggml's reference quantizer (matrix 'bf16' or 'q8')"""
    nk = cfg["linear_num_key_heads"]
    nv = cfg["linear_num_value_heads"]
    dk = cfg["linear_key_head_dim"]
    dv = cfg["linear_value_head_dim"]
    per = nv // nk
    ts = []

    def f32(name):
        a = sd[name]
        if a.dtype == np.uint16:
            return (a.astype(np.uint32) << 16).view(np.float32)
        return a.astype(np.float32)

    def vec(name, a):
        a = np.ascontiguousarray(a, np.float32)
        ts.append((name, 0, list(reversed(a.shape)), a.tobytes()))

    def mat(name, a):
        a = np.ascontiguousarray(a, np.float32)
        ne = list(reversed(a.shape))
        if matrix == "q8":
            ts.append((name, 8, ne, b"".join(g.quant_ref(r) for r in a)))
        else:
            ts.append((name, 30, ne, (a.view(np.uint32) >> 16).astype(np.uint16).tobytes()))

    def tiled(a, dim, head_dim):
        return reorder_v_heads(a, dim, nk, per, head_dim) if nk != nv else a

    mat("token_embd.weight", f32("model.embed_tokens.weight"))
    vec("output_norm.weight", f32("model.norm.weight") + np.float32(1))
    if "lm_head.weight" in sd:
        mat("output.weight", f32("lm_head.weight"))
    for i, kind in enumerate(cfg["layer_types"]):
        p = f"model.layers.{i}."
        b = f"blk.{i}."
        vec(b + "attn_norm.weight", f32(p + "input_layernorm.weight") + np.float32(1))
        vec(b + "post_attention_norm.weight",
            f32(p + "post_attention_layernorm.weight") + np.float32(1))
        for hf, gg in [("gate_proj", "ffn_gate"), ("up_proj", "ffn_up"),
                       ("down_proj", "ffn_down")]:
            mat(b + gg + ".weight", f32(p + "mlp." + hf + ".weight"))
        if kind == "full_attention":
            a = p + "self_attn."
            for hf, gg in [("q_proj", "attn_q"), ("k_proj", "attn_k"),
                           ("v_proj", "attn_v"), ("o_proj", "attn_output")]:
                mat(b + gg + ".weight", f32(a + hf + ".weight"))
            vec(b + "attn_q_norm.weight", f32(a + "q_norm.weight") + np.float32(1))
            vec(b + "attn_k_norm.weight", f32(a + "k_norm.weight") + np.float32(1))
            continue
        a = p + "linear_attn."
        qkv = f32(a + "in_proj_qkv.weight")
        qkv = np.concatenate([qkv[:2 * nk * dk], tiled(qkv[2 * nk * dk:], 0, dv)])
        mat(b + "attn_qkv.weight", qkv)
        mat(b + "attn_gate.weight", tiled(f32(a + "in_proj_z.weight"), 0, dv))
        mat(b + "ssm_beta.weight", tiled(f32(a + "in_proj_b.weight"), 0, 1))
        mat(b + "ssm_alpha.weight", tiled(f32(a + "in_proj_a.weight"), 0, 1))
        mat(b + "ssm_out.weight", tiled(f32(a + "out_proj.weight"), 1, dv))
        conv = f32(a + "conv1d.weight").reshape(-1, cfg["linear_conv_kernel_dim"])
        conv = np.concatenate([conv[:2 * nk * dk], tiled(conv[2 * nk * dk:], 0, dv)])
        vec(b + "ssm_conv1d.weight", conv)
        vec(b + "ssm_dt.bias", tiled(f32(a + "dt_bias")[:, None], 0, 1)[:, 0])
        # -torch.exp in float32, as the converter computes it
        alog = torch.from_numpy(tiled(f32(a + "A_log")[:, None], 0, 1)[:, 0].copy())
        vec(b + "ssm_a", (-torch.exp(alog)).numpy())
        vec(b + "ssm_norm.weight", f32(a + "norm.weight"))
    return ts


def qwen35_gguf_kvs(cfg, name, blocks, mtp, recurrent):
    """the keys of ggml-org/Qwen3.5-0.8B-GGUF for cfg (the text settings)"""
    arch = "qwen35"
    rp = cfg["rope_parameters"]
    sections = list(rp["mrope_section"]) + [0] * (4 - len(rp["mrope_section"]))
    kvs = [("general.architecture", "str", arch),
           ("general.name", "str", name),
           (arch + ".block_count", "u32", blocks),
           (arch + ".context_length", "u32", cfg["max_position_embeddings"]),
           (arch + ".embedding_length", "u32", cfg["hidden_size"]),
           (arch + ".feed_forward_length", "u32", cfg["intermediate_size"]),
           (arch + ".attention.head_count", "u32", cfg["num_attention_heads"]),
           (arch + ".attention.head_count_kv", "u32", cfg["num_key_value_heads"]),
           (arch + ".rope.dimension_sections", "arr", ("i32", sections)),
           (arch + ".rope.freq_base", "f32", rp["rope_theta"]),
           (arch + ".attention.layer_norm_rms_epsilon", "f32", cfg["rms_norm_eps"]),
           (arch + ".attention.key_length", "u32", cfg["head_dim"]),
           (arch + ".attention.value_length", "u32", cfg["head_dim"]),
           (arch + ".ssm.conv_kernel", "u32", cfg["linear_conv_kernel_dim"]),
           (arch + ".ssm.state_size", "u32", cfg["linear_key_head_dim"]),
           (arch + ".ssm.group_count", "u32", cfg["linear_num_key_heads"]),
           (arch + ".ssm.time_step_rank", "u32", cfg["linear_num_value_heads"]),
           (arch + ".ssm.inner_size", "u32",
            cfg["linear_value_head_dim"] * cfg["linear_num_value_heads"])]
    if recurrent:
        kvs.append((arch + ".attention.recurrent_layers", "arr",
                    ("bool", [t == "linear_attention" for t in cfg["layer_types"]] +
                     [False] * (blocks - len(cfg["layer_types"])))))
    kvs.append((arch + ".full_attention_interval", "u32",
                cfg.get("full_attention_interval", 4)))
    kvs.append((arch + ".rope.dimension_count", "u32",
                int(cfg["head_dim"] * rp["partial_rotary_factor"])))
    if mtp:
        kvs.append((arch + ".nextn_predict_layers", "u32", mtp))
    return kvs


def tiny_qwen35_gguf():
    """tiny-qwen35 and tiny-qwen35/text as GGUF, as llama.cpp's converter writes
    qwen35 (ggml-org/Qwen3.5-0.8B-GGUF)"""
    print("tiny Qwen3.5 as GGUF")
    from safetensors.torch import load_file
    g = mr.Ggml()
    base = os.path.join(mr.OUT, "tiny-qwen35")
    folder = os.path.join(base, "gguf")
    os.makedirs(folder, exist_ok=True)

    def source(sub, prefix):
        src = os.path.join(base, sub)
        conf = json.load(open(os.path.join(src, "config.json"), encoding="utf-8"))
        cfg = dict(conf.get("text_config", conf))
        if "layer_types" not in cfg:
            n = cfg["full_attention_interval"]
            cfg["layer_types"] = ["linear_attention" if (i + 1) % n else "full_attention"
                                  for i in range(cfg["num_hidden_layers"])]
        sd = {}
        for k, v in load_file(os.path.join(src, "model.safetensors")).items():
            if not k.startswith(prefix):
                if k != "lm_head.weight":
                    continue  # the vision tower, the mtp head
            else:
                k = "model." + k[len(prefix):]
            sd[k] = (v.view(torch.int16).numpy().view(np.uint16)
                     if v.dtype == torch.bfloat16 else v.numpy())
        if conf.get("tie_word_embeddings"):
            sd.pop("lm_head.weight", None)
        return cfg, sd

    pub, psd = source("", "model.language_model.")
    txt, tsd = source("text", "model.")
    layers = len(pub["layer_types"])
    # the published file appends the multi-token prediction layer (nextn): a
    # full-attention block after the model, here three of its tensors
    torch.manual_seed(TINY_SEED + 9)
    h = pub["hidden_size"]
    extra = [(f"blk.{layers}.attn_norm.weight", 0, [h], np.ones(h, np.float32).tobytes()),
             (f"blk.{layers}.nextn.enorm.weight", 0, [h], np.ones(h, np.float32).tobytes()),
             (f"blk.{layers}.nextn.eh_proj.weight", 0, [2 * h, h],
              (0.08 * torch.randn(h, 2 * h)).numpy().astype(np.float32).tobytes())]
    kvp = qwen35_gguf_kvs(pub, "tiny-qwen35", layers + 1, 1, False)
    kvt = qwen35_gguf_kvs(txt, "tiny-qwen35-text", len(txt["layer_types"]), 0, True)
    pb = qwen35_gguf_tensors(g, pub, psd, "bf16")
    tb = qwen35_gguf_tensors(g, txt, tsd, "bf16")
    files = {"bf16.gguf": (kvp, pb + extra),
             "q8_0.gguf": (kvp, qwen35_gguf_tensors(g, pub, psd, "q8") + extra),
             "text-bf16.gguf": (kvt, tb),
             "text-q8_0.gguf": (kvt, qwen35_gguf_tensors(g, txt, tsd, "q8"))}

    def kv(kvs, key, t, v):
        out = [k for k in kvs if k[0] != key]
        return out + [(key, t, v)] if v is not None else out

    # damaged: each one fails a different check of the loader; those refused
    # while the settings are read carry only the embedding and the last norm
    a = "qwen35."
    ph = [t for t in pb if t[0] in ("token_embd.weight", "output_norm.weight")]
    th = [t for t in tb if t[0] in ("token_embd.weight", "output_norm.weight")]
    files["bad-arch.gguf"] = (kv(kvp, "general.architecture", "str", "qwen3next"), ph)
    files["bad-prism.gguf"] = (kvp + [("prism.hadamard.version", "u32", 1)], ph)
    files["bad-inner.gguf"] = (kv(kvt, a + "ssm.inner_size", "u32", 30), th)
    files["bad-mtp.gguf"] = (kv(kvp, a + "nextn_predict_layers", "u32", layers + 1), ph)
    files["bad-recurrent.gguf"] = (kv(kvt, a + "attention.recurrent_layers", "arr",
                                      ("bool", [True, False])), th)
    files["bad-rope.gguf"] = (kv(kvp, a + "rope.dimension_count", "u32", 7), ph)
    files["bad-scaling.gguf"] = (kvp + [(a + "rope.scaling.type", "str", "yarn")], ph)
    files["bad-missing.gguf"] = (kvp, [t for t in pb if t[0] != "blk.1.ssm_a"])
    files["bad-extra.gguf"] = (kvp, pb + [t for t in tb if t[0] == "blk.1.attn_k_norm.weight"])
    # A_log as it is (a converter that forgot -exp): a growing state
    raw = psd["model.layers.0.linear_attn.A_log"]
    raw = ((raw.astype(np.uint32) << 16).view(np.float32) if raw.dtype == np.uint16
           else raw.astype(np.float32))
    files["bad-ssm-a.gguf"] = (kvp, [t if t[0] != "blk.0.ssm_a" else
                                     (t[0], 0, t[2], np.abs(raw).astype(np.float32).tobytes())
                                     for t in pb])
    for name, (k, t) in files.items():
        mr.gguf_write(os.path.join(folder, name), k, t)
    manifest = {"dataset": "tiny-qwen35/gguf", "environment": mr.environment(),
                "ggml": {"dir": os.path.relpath(mr.GGML_DIR, mr.ROOT), "sha256": g.libs},
                "source": "tiny-qwen35, tiny-qwen35/text",
                "note": "tiny-qwen35 (bf16, q8_0) and tiny-qwen35/text (text-bf16, "
                        "text-q8_0) as llama.cpp's converter writes qwen35, with the "
                        "keys of ggml-org/Qwen3.5-0.8B-GGUF: the text settings, the "
                        "ssm.* shapes, full_attention_interval and, for text, "
                        "attention.recurrent_layers; the weights in float32 before "
                        "any change, the value heads of text (2 key, 4 value) in the "
                        "tiled order, A_log as -exp(A_log), every norm but "
                        "linear_attn.norm as 1 + weight, conv1d squeezed; norms, "
                        "vectors and conv1d in F32, the matrices in BF16 or Q8_0 "
                        "(quantize_row_q8_0_ref, the head and ssm_alpha / ssm_beta "
                        "too, as the published file); bf16 and q8_0 carry an mtp "
                        "layer after the model (block_count 5, nextn_predict_layers "
                        "1, three tensors under blk.4). The expected values are those "
                        "of the source folders. bad-* (the first seven with the "
                        "embedding and the last norm only): another architecture, a "
                        "prism.hadamard key, an inner size of no whole value heads, "
                        "as many mtp layers as blocks, recurrent_layers of another "
                        "count, an odd rotary count, a rope scaling, a missing "
                        "blk.1.ssm_a, an extra blk.1.attn_k_norm.weight, "
                        "a positive blk.0.ssm_a (A_log not negated)",
                "files": {n: mr.sha256_file(os.path.join(folder, n)) for n in sorted(files)}}
    with open(os.path.join(folder, "manifest.json"), "w", encoding="utf-8",
              newline="\n") as f:
        json.dump(manifest, f, indent=1)
        f.write("\n")


TARGETS = {"tiny-qwen35": tiny_qwen35, "tiny-qwen35-text": tiny_qwen35_text,
           "tiny-qwen35-linear": tiny_qwen35_linear,
           "tiny-qwen35-gguf": tiny_qwen35_gguf, "qwen35-0.8b": qwen35_08b,
           "qwen38-27b": qwen38_27b}

if __name__ == "__main__":
    want = sys.argv[1:] or [t for t in TARGETS if t != "qwen38-27b"]
    for t in want:
        if t not in TARGETS:
            raise SystemExit(f"unknown target {t}; known: {', '.join(TARGETS)}")
    torch.set_num_threads(1)
    for t in want:
        TARGETS[t]()
