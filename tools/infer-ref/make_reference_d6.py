#!/usr/bin/env python3
"""Reference data for phase D slice D6 of the native inference engine: Gemma 4.

Targets (all of them when called without arguments):
  tiny-gemma4           tests/data/infer-ref/tiny-gemma4: a seeded 4-layer Gemma 4 in the
                        layout of the published checkpoints (Gemma4ForConditionalGeneration,
                        model_type gemma4, the text settings in text_config, the tensors
                        under model.language_model.): layers sliding (window 5), full,
                        sliding, full; head_dim 16 in the sliding layers, global_head_dim
                        32 with one KV head and attention_k_eq_v (no v_proj) in the full
                        ones; the "proportional" rotary set in the full layers (a quarter
                        of the head rotates); a dense GeGLU block beside 8 experts of which
                        a token takes 3 (enable_moe_block); final_logit_softcapping 3 (it
                        bites on these logits); a layer_scalar per layer; BF16 weights.
                        Every state, the logits, greedy continuations and the rotary
                        factors of both sets for positions 0..63
  tiny-gemma4-narrow    tests/data/infer-ref/tiny-gemma4/narrow: tiny-gemma4 with
                        head_dim 32 and global_head_dim 16 - the full layers narrower
                        than the sliding ones (and than the first rotary set)
  tiny-gemma4-dense     tests/data/infer-ref/tiny-gemma4/dense: 6 layers without
                        layer_types and rope_parameters in config.json (the defaults:
                        five sliding, one full; theta 10000 and the proportional set),
                        no experts, attention_k_eq_v false (v_proj in every layer, the
                        full layers keep num_key_value_heads), the same cases

No model download. Same environment, format and rules as make_reference.py; the helpers
of make_reference_d4.py are reused. Every case is checked twice: two runs give the same
bits, and the greedy continuation with the transformers cache equals the one recomputed
without cache. The experts run with the eager implementation (one expert after the
other), as our CPU computes them.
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

TINY_SEED = 20261020
ROPE_POSITIONS = 64
VOCAB = 96


def seeded_weights(model, seed):
    """BF16-exact weights: norms and scales around 1, the router sharp enough
    that its top-k does not hang on a rounding, the layer scalars apart from 1"""
    torch.manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("norm.weight") or name.endswith("router.scale") or \
               name.endswith("per_expert_scale"):
                p.copy_(1.0 + 0.25 * torch.randn_like(p))
            elif name.endswith("router.proj.weight"):
                p.copy_(3.0 * torch.randn_like(p))
            else:
                p.copy_(0.08 * torch.randn_like(p))
            p.copy_(p.to(torch.bfloat16).to(torch.float32))
        for name, b in model.named_buffers():
            if name.endswith("layer_scalar"):
                b.copy_(0.6 + 0.8 * torch.rand_like(b))
                b.copy_(b.to(torch.bfloat16).to(torch.float32))
    model.eval()


def text_model(model):
    return model.model.language_model


def record(model, ids):
    """one forward pass without cache: the input of the first layer, every layer
    output, layer 0 attention and dense MLP output, the final norm and the logits"""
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
    hooks.append(inner.layers[0].self_attn.register_forward_hook(keep("layer00_attn")))
    hooks.append(inner.layers[0].mlp.register_forward_hook(keep("layer00_mlp")))
    hooks.append(inner.norm.register_forward_hook(keep("norm")))
    # the per-layer inputs [n, layers, P] as project_per_layer_inputs returns them
    # (no module of their own: the method is wrapped for the call)
    project = getattr(inner, "project_per_layer_inputs", None)
    if inner.config.hidden_size_per_layer_input:
        def wrapped(*args, **kwargs):
            r = project(*args, **kwargs)
            taken["ple"] = r.detach().clone()
            return r
        inner.project_per_layer_inputs = wrapped
    try:
        with torch.no_grad():
            out = model(input_ids=torch.tensor([ids]), use_cache=False)
    finally:
        for h in hooks:
            h.remove()
        if inner.config.hidden_size_per_layer_input:
            del inner.project_per_layer_inputs
    taken["logits"] = out.logits.detach().clone()
    return {k: v[0].numpy() for k, v in taken.items()}


def router_gap(model, ids, k):
    """the smallest gap between the k-th and the (k+1)-th router logit of any
    token in any layer: the choice must not hang on a rounding"""
    gaps = []
    hooks = []

    def hook(_mod, _inp, out):
        s = torch.sort(out.double(), dim=-1, descending=True).values
        gaps.append(float((s[..., k - 1] - s[..., k]).min()))

    for layer in text_model(model).layers:
        hooks.append(layer.router.proj.register_forward_hook(hook))
    try:
        with torch.no_grad():
            model(input_ids=torch.tensor([ids]), use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    return min(gaps)


def cases(back, seed, extra=None):
    """the cases of d4.LENGTHS, then the sequences of extra (each a case of its own)"""
    rng = np.random.default_rng(seed)
    seqs = [rng.integers(3, VOCAB, size=n).tolist() for n in d4.LENGTHS]
    seqs += list(extra or [])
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
        new, margins = d4.greedy(back, ids, d4.GREEDY_TOKENS)
        if q3.greedy_no_cache(back, ids, d4.GREEDY_TOKENS, []) != new:
            raise ValueError(f"case {k}: greedy with and without cache differ")
        blob.add(f"case{k}.greedy", np.array(new, dtype=np.int64))
        blob.add(f"case{k}.greedy_margin", np.array(margins, dtype=np.float32))
        e["greedy"] = new
        e["min_margin"] = min(margins)
        entries.append(e)
    return blob, entries


def rope_factors(rotary, layer_type):
    """cos and sin of positions 0..ROPE_POSITIONS-1 of one layer type ([positions,
    head_dim / 2]: the first half of what the model applies)"""
    pos = torch.arange(ROPE_POSITIONS).unsqueeze(0)
    x = torch.zeros(1, dtype=torch.float32)
    with torch.no_grad():
        cos, sin = rotary(x, pos, layer_type)
    half = cos.shape[-1] // 2
    if not (torch.equal(cos[..., :half], cos[..., half:]) and
            torch.equal(sin[..., :half], sin[..., half:])):
        raise ValueError("the rotary halves differ")
    return cos[0, :, :half].numpy(), sin[0, :, :half].numpy()


def per_layer_form(text):
    """the text settings as save_pretrained writes them: per_layer_config by
    layer index in place of global_head_dim and num_global_key_value_heads"""
    t = dict(text)
    ghd = t.pop("global_head_dim", 512)
    gkv = t.pop("num_global_key_value_heads", None)
    types = t.get("layer_types") or [
        "sliding_attention" if (i + 1) % 6 else "full_attention"
        for i in range(t["num_hidden_layers"])]
    types = list(types)
    types[-1] = "full_attention"
    over = {"head_dim": ghd}
    if t.get("attention_k_eq_v") and gkv is not None:
        over["num_key_value_heads"] = gkv
    t["per_layer_config"] = {str(i): dict(over) for i, k in enumerate(types)
                             if k == "full_attention"}
    return t


def write_folder(model, text, folder, surplus=None):
    """config.json with the text settings in text_config (the form of the
    published checkpoints google/gemma-4-*, or per_layer_config when text has
    one), model.safetensors in BF16 without the tied lm_head; surplus: more
    tensors by name (what transformers ignores when it loads)"""
    from safetensors.torch import save_file
    os.makedirs(folder, exist_ok=True)
    sd = {k: v.to(torch.bfloat16).contiguous() for k, v in model.state_dict().items()
          if k != "lm_head.weight"}
    for k, v in (surplus or {}).items():
        if k in sd:
            raise ValueError(f"surplus tensor {k} is a weight of the model")
        sd[k] = v.to(torch.bfloat16).contiguous()
    st = os.path.join(folder, "model.safetensors")
    save_file(sd, st, metadata={"format": "pt"})
    conf = {"architectures": ["Gemma4ForConditionalGeneration"], "model_type": "gemma4",
            "text_config": dict(text, model_type="gemma4_text", dtype="bfloat16"),
            "tie_word_embeddings": True, "dtype": "bfloat16"}
    with open(os.path.join(folder, "config.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(conf, f, indent=1)
        f.write("\n")
    return st


def build(text, seed):
    from transformers import Gemma4Config, Gemma4ForConditionalGeneration
    cfg = Gemma4Config(text_config=dict(text), tie_word_embeddings=True)
    cfg.text_config._attn_implementation = "eager"
    model = Gemma4ForConditionalGeneration(cfg)
    seeded_weights(model, seed)
    return model


def load_back(folder):
    from transformers import Gemma4ForConditionalGeneration
    back = Gemma4ForConditionalGeneration.from_pretrained(
        folder, dtype=torch.float32, attn_implementation="eager",
        experts_implementation="eager")
    back.eval()
    return back


def check_shapes(back, text):
    """what config.json must give back: the head shapes of every layer"""
    tc = back.config.text_config
    for i, t in enumerate(tc.layer_types):
        a = text_model(back).layers[i].self_attn
        if a.is_kv_shared_layer:
            # no K/V of its own: only the query head counts
            want_hd = text.get("global_head_dim", 512) if t == "full_attention" \
                else text["head_dim"]
            if a.head_dim != want_hd or hasattr(a, "k_proj"):
                raise ValueError(f"shared layer {i}: head {a.head_dim}")
            continue
        if t == "full_attention":
            want_hd = text.get("global_head_dim", 512)
            kv = text.get("num_global_key_value_heads") \
                if text.get("attention_k_eq_v") else text["num_key_value_heads"]
            if (a.v_proj is None) != bool(text.get("attention_k_eq_v")):
                raise ValueError(f"layer {i}: v_proj and attention_k_eq_v disagree")
        else:
            want_hd = text["head_dim"]
            kv = text["num_key_value_heads"]
        if a.head_dim != want_hd or a.k_proj.out_features != kv * want_hd:
            raise ValueError(f"layer {i}: head {a.head_dim}, k_proj {a.k_proj.out_features}")


def window_acts(folder, back, ids):
    """the reference really slides: the same weights with a window wider than
    the case give other logits"""
    from transformers import AutoConfig, Gemma4ForConditionalGeneration
    c = AutoConfig.from_pretrained(folder)
    c.text_config.sliding_window = 4096
    wide = Gemma4ForConditionalGeneration.from_pretrained(
        folder, config=c, dtype=torch.float32, attn_implementation="eager",
        experts_implementation="eager")
    wide.eval()
    with torch.no_grad():
        a = back(input_ids=torch.tensor([ids]), use_cache=False).logits[0, -1]
        b = wide(input_ids=torch.tensor([ids]), use_cache=False).logits[0, -1]
    if torch.equal(a, b):
        raise ValueError("the sliding window changes nothing")
    return float((a - b).abs().max())


def softcap_bites(back, ids, cap):
    """the soft cap changes the logits: some exceed half of it before"""
    taken = {}

    def hook(_mod, _inp, out):
        taken["raw"] = out.detach().clone()

    h = back.lm_head.register_forward_hook(hook)
    try:
        with torch.no_grad():
            back(input_ids=torch.tensor([ids]), use_cache=False)
    finally:
        h.remove()
    top = float(taken["raw"].abs().max())
    if top < cap / 2:
        raise ValueError(f"the largest logit {top} is far below the cap {cap}")
    return top


TINY_TEXT = {
    "vocab_size": VOCAB, "hidden_size": 64, "intermediate_size": 64,
    "num_hidden_layers": 4, "num_attention_heads": 4, "num_key_value_heads": 2,
    "head_dim": 16, "global_head_dim": 32, "num_global_key_value_heads": 1,
    "attention_k_eq_v": True, "sliding_window": 5,
    "layer_types": ["sliding_attention", "full_attention", "sliding_attention",
                    "full_attention"],
    "rope_parameters": {
        "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
        "full_attention": {"rope_type": "proportional", "partial_rotary_factor": 0.25,
                           "rope_theta": 1000000.0}},
    "enable_moe_block": True, "num_experts": 8, "top_k_experts": 3,
    "moe_intermediate_size": 32, "final_logit_softcapping": 3.0,
    "hidden_activation": "gelu_pytorch_tanh", "rms_norm_eps": 1e-6,
    "max_position_embeddings": 512, "hidden_size_per_layer_input": 0,
    "vocab_size_per_layer_input": VOCAB, "num_kv_shared_layers": 0,
    "use_double_wide_mlp": False, "attention_bias": False, "attention_dropout": 0.0,
    "tie_word_embeddings": True, "use_bidirectional_attention": None,
    "bos_token_id": 2, "eos_token_id": 1, "pad_token_id": 0, "use_cache": True,
    "initializer_range": 0.02,
}

DENSE_TEXT = {
    "vocab_size": VOCAB, "hidden_size": 64, "intermediate_size": 96,
    "num_hidden_layers": 6, "num_attention_heads": 4, "num_key_value_heads": 2,
    "head_dim": 16, "global_head_dim": 32, "num_global_key_value_heads": 1,
    "attention_k_eq_v": False, "sliding_window": 5,
    "enable_moe_block": False, "final_logit_softcapping": 3.0,
    "hidden_activation": "gelu_pytorch_tanh", "rms_norm_eps": 1e-6,
    "max_position_embeddings": 512, "hidden_size_per_layer_input": 0,
    "vocab_size_per_layer_input": VOCAB, "num_kv_shared_layers": 0,
    "use_double_wide_mlp": False, "attention_bias": False, "attention_dropout": 0.0,
    "tie_word_embeddings": True, "use_bidirectional_attention": None,
    "bos_token_id": 2, "eos_token_id": 1, "pad_token_id": 0, "use_cache": True,
    "initializer_range": 0.02,
}


def moe_folder(text, folder, base_seed):
    """a seeded MoE model of text written to folder, read back, its cases recorded:
    the first seed from base_seed whose router choice keeps a gap of 0.02"""
    seed = base_seed
    rng = np.random.default_rng(base_seed)
    probe = [rng.integers(3, VOCAB, size=n).tolist() for n in d4.LENGTHS]
    while True:
        model = build(text, seed)
        gap = min(router_gap(model, ids, text["top_k_experts"]) for ids in probe)
        if gap >= 0.02:
            break
        seed += 1
        if seed > base_seed + 200:
            raise ValueError("no seed with a clear router choice")
    st = write_folder(model, text, folder)
    back = load_back(folder)
    if back.config.text_config._experts_implementation != "eager":
        raise ValueError("experts not eager")
    check_shapes(back, text)
    blob, entries = cases(back, base_seed)
    longest = entries[-1]["ids"]
    effect = window_acts(folder, back, longest)
    top = softcap_bites(back, longest, text["final_logit_softcapping"])
    rot = text_model(back).rotary_emb
    for name, kind in (("rope", "sliding_attention"), ("rope2", "full_attention")):
        cos, sin = rope_factors(rot, kind)
        blob.add(f"{name}.cos", cos)
        blob.add(f"{name}.sin", sin)
    return st, seed, gap, effect, top, blob, entries


def tiny_gemma4():
    print("tiny Gemma 4")
    folder = os.path.join(mr.OUT, "tiny-gemma4")
    st, seed, gap, effect, top, blob, entries = moe_folder(TINY_TEXT, folder, TINY_SEED)
    manifest = {
        "dataset": "tiny-gemma4",
        "note": "seeded Gemma 4 (Gemma4ForConditionalGeneration, text only), 4 layers: "
                "0 and 2 sliding (window 5, head_dim 16, 2 KV heads, rope theta 10000), "
                "1 and 3 full (global_head_dim 32, 1 KV head, attention_k_eq_v: no "
                "v_proj, proportional rope theta 1e6 with a quarter of the head "
                "rotating); hidden 64, 4 heads, a dense GeGLU of 64 beside 8 experts of "
                "width 32, 3 per token (router: RMSNorm without weight times scale and "
                "hidden^-0.5, softmax, top 3 renormed, times per_expert_scale); "
                "final_logit_softcapping 3; layer_scalar between 0.6 and 1.4; tied head; "
                "BF16 weights. The contract is model.safetensors + config.json in the "
                "form of the published checkpoints (text_config, tensors under "
                "model.language_model., no lm_head). Per case (5, 13, 29 tokens): "
                "embed, layerNN, layer00_attn, layer00_mlp (the dense block), norm, "
                "logits (all positions, soft-capped), greedy (24 tokens, no eos) with "
                "the top-2 margin - checked equal with the transformers cache and "
                "without. rope.cos / rope.sin [64, 8]: the sliding set; rope2.cos / "
                "rope2.sin [64, 16]: the full set (pairs 4..15 do not rotate)",
        "config": json.load(open(os.path.join(folder, "config.json"), encoding="utf-8")),
        "safetensors_sha256": mr.sha256_file(st),
        "environment": mr.environment(),
        "seed": seed,
        "router_gap": gap,
        "window_effect": effect,
        "largest_raw_logit": top,
        "cases": entries,
    }
    blob.write(folder, manifest)


# the head widths of tiny-gemma4 swapped: the full layers (proportional set, a
# quarter rotating) narrower than the sliding ones (default set, the whole head)
NARROW_TEXT = dict(TINY_TEXT, head_dim=32, global_head_dim=16)


def tiny_gemma4_narrow():
    print("tiny Gemma 4, full layers narrower than the sliding ones")
    folder = os.path.join(mr.OUT, "tiny-gemma4", "narrow")
    st, seed, gap, effect, top, blob, entries = moe_folder(NARROW_TEXT, folder,
                                                           TINY_SEED + 5)
    manifest = {
        "dataset": "tiny-gemma4/narrow",
        "note": "tiny-gemma4 with the head widths swapped: head_dim 32 in the sliding "
                "layers 0 and 2 (the default set rotates all 32), global_head_dim 16 in "
                "the full layers 1 and 3 (the proportional set: a quarter of 16 "
                "rotates) - a layer of the second set narrower than the first set; "
                "otherwise the settings and cases of tiny-gemma4. rope.cos / rope.sin "
                "[64, 16]: the sliding set; rope2.cos / rope2.sin [64, 8]: the full set",
        "config": json.load(open(os.path.join(folder, "config.json"), encoding="utf-8")),
        "safetensors_sha256": mr.sha256_file(st),
        "environment": mr.environment(),
        "seed": seed,
        "router_gap": gap,
        "window_effect": effect,
        "largest_raw_logit": top,
        "cases": entries,
    }
    blob.write(folder, manifest)


def tiny_gemma4_dense():
    print("tiny Gemma 4, dense with the default layer types and rope")
    folder = os.path.join(mr.OUT, "tiny-gemma4", "dense")
    model = build(DENSE_TEXT, TINY_SEED + 1)
    # as save_pretrained writes it: per_layer_config, no global_head_dim
    st = write_folder(model, per_layer_form(DENSE_TEXT), folder)
    back = load_back(folder)
    tc = back.config.text_config
    if tc.layer_types != ["sliding_attention"] * 5 + ["full_attention"]:
        raise ValueError(f"default layer types {tc.layer_types}")
    check_shapes(back, DENSE_TEXT)
    blob, entries = cases(back, TINY_SEED + 1)
    effect = window_acts(folder, back, entries[-1]["ids"])
    rot = text_model(back).rotary_emb
    for name, kind in (("rope", "sliding_attention"), ("rope2", "full_attention")):
        cos, sin = rope_factors(rot, kind)
        blob.add(f"{name}.cos", cos)
        blob.add(f"{name}.sin", sin)
    manifest = {
        "dataset": "tiny-gemma4/dense",
        "note": "seeded Gemma 4, 6 layers from the defaults (no layer_types: five "
                "sliding, the last full; no rope_parameters: sliding theta 10000, "
                "full proportional theta 1e6 with a quarter rotating), window 5, no "
                "experts, intermediate 96, attention_k_eq_v false (v_proj in every "
                "layer; the full layers keep 2 KV heads with a head of 32), config.json "
                "as save_pretrained writes it (per_layer_config {\"5\": {\"head_dim\": "
                "32}} in place of global_head_dim), "
                "final_logit_softcapping 3, BF16 weights; the cases of tiny-gemma4",
        "config": json.load(open(os.path.join(folder, "config.json"), encoding="utf-8")),
        "safetensors_sha256": mr.sha256_file(st),
        "environment": mr.environment(),
        "window_effect": effect,
        "cases": entries,
    }
    blob.write(folder, manifest)


def ple_text(types, ple, shared, double, k_eq_v):
    """the dense tiny settings with per-layer inputs of width ple, the last shared
    layers on the cache of an earlier one and (double) the double-wide MLP there"""
    t = dict(DENSE_TEXT)
    t.update({"num_hidden_layers": len(types), "intermediate_size": 64,
              "layer_types": ["full_attention" if c == "F" else "sliding_attention"
                              for c in types],
              "rope_parameters": TINY_TEXT["rope_parameters"],
              "hidden_size_per_layer_input": ple, "vocab_size_per_layer_input": VOCAB,
              "num_kv_shared_layers": shared, "use_double_wide_mlp": double,
              "attention_k_eq_v": k_eq_v})
    if not k_eq_v:
        t.pop("num_global_key_value_heads")
    return t


def kv_sources(text):
    """the layer whose cache each shared layer reads (transformers: the last layer
    of the same type before the first shared one, store_full_length_kv)"""
    types = text["layer_types"]
    first = len(types) - text["num_kv_shared_layers"]
    head = types[:first]
    return {i: first - 1 - head[::-1].index(types[i]) for i in range(first, len(types))}


def gguf_layout_sources(text):
    """the sources in the layout of the published E2B / E4B GGUF files (the first
    shared layer minus 2 for a sliding layer, minus 1 for a full one): the only one
    the GGUF loader takes, any other is not decided"""
    types = text["layer_types"]
    first = len(types) - text["num_kv_shared_layers"]
    return {i: first - (2 if types[i] == "sliding_attention" else 1)
            for i in range(first, len(types))}


def stale_kv(model, text, seed):
    """k_proj, v_proj and k_norm of the shared layers, as the published E2B and E4B
    files carry them (transformers ignores them on load): seeded, never used"""
    g = torch.Generator().manual_seed(seed)
    inner = text_model(model)
    out = {}
    for i, layer in enumerate(inner.layers):
        a = layer.self_attn
        if not a.is_kv_shared_layer:
            continue
        full = text["layer_types"][i] == "full_attention"
        kv = text.get("num_global_key_value_heads") if full and text["attention_k_eq_v"] \
            else text["num_key_value_heads"]
        w = kv * a.head_dim
        p = f"model.language_model.layers.{i}.self_attn."
        out[p + "k_proj.weight"] = 0.08 * torch.randn(w, text["hidden_size"], generator=g)
        if not (full and text["attention_k_eq_v"]):
            out[p + "v_proj.weight"] = 0.08 * torch.randn(w, text["hidden_size"], generator=g)
        out[p + "k_norm.weight"] = 1.0 + 0.25 * torch.randn(a.head_dim, generator=g)
    return out


def tiny_gemma4_ple(name, types, ple, shared, double, k_eq_v, seed, note):
    print(f"tiny Gemma 4 with per-layer inputs: {name}")
    folder = os.path.join(mr.OUT, "tiny-gemma4", name)
    text = ple_text(types, ple, shared, double, k_eq_v)
    model = build(text, seed)
    st = write_folder(model, text, folder, stale_kv(model, text, seed))
    back = load_back(folder)
    check_shapes(back, text)
    inner = text_model(back)
    src = kv_sources(text)
    for i, layer in enumerate(inner.layers):
        a = layer.self_attn
        if a.is_kv_shared_layer != (i in src):
            raise ValueError(f"layer {i}: shared {a.is_kv_shared_layer}")
        if a.store_full_length_kv != (i in src.values()):
            raise ValueError(f"layer {i}: store_full_length_kv {a.store_full_length_kv}")
        width = layer.mlp.gate_proj.out_features
        if width != text["intermediate_size"] * (2 if double and i in src else 1):
            raise ValueError(f"layer {i}: mlp width {width}")
    # the stale tensors change nothing: the folder gives the model in memory
    probe = list(range(3, 3 + 11))
    with torch.no_grad():
        a = model(input_ids=torch.tensor([probe]), use_cache=False).logits
        b = back(input_ids=torch.tensor([probe]), use_cache=False).logits
    if not torch.equal(a, b):
        raise ValueError("the folder does not give the model back")
    # the padding row and the highest id: a case of their own
    blob, entries = cases(back, seed, [[2, 0, VOCAB - 1, 7, 0, VOCAB - 1, 40, 41, 3]])
    effect = window_acts(folder, back, entries[2]["ids"])
    rot = inner.rotary_emb
    for rname, kind in (("rope", "sliding_attention"), ("rope2", "full_attention")):
        cos, sin = rope_factors(rot, kind)
        blob.add(f"{rname}.cos", cos)
        blob.add(f"{rname}.sin", sin)
    manifest = {
        "dataset": f"tiny-gemma4/{name}",
        "note": note + "; the cases of tiny-gemma4 plus case3 (9 tokens with the "
                "padding id 0 and the highest id) and per case ple [n, layers, P]: what "
                "project_per_layer_inputs returns",
        "config": json.load(open(os.path.join(folder, "config.json"), encoding="utf-8")),
        "safetensors_sha256": mr.sha256_file(st),
        "environment": mr.environment(),
        "seed": seed,
        "kv_sources": {str(k): v for k, v in src.items()},
        "gguf_layout_sources": {str(k): v for k, v in gguf_layout_sources(text).items()},
        "window_effect": effect,
        "cases": entries,
    }
    blob.write(folder, manifest)


def tiny_gemma4_ple_all():
    tiny_gemma4_ple(
        "ple", "ssFsFssF", 8, 3, True, False, TINY_SEED + 2,
        "seeded Gemma 4 in the form of E2B: 8 layers s s F s F | s s F (window 5), "
        "per-layer inputs of width 8 (hidden_size_per_layer_input), the last 3 layers "
        "on the cache of layer 3 (sliding) and 4 (full) without K/V of their own, the "
        "double-wide MLP there (128, else 64); stale k_proj, v_proj, k_norm of the "
        "shared layers in the file as in the published E2B; hidden 64, 4 heads, 2 KV "
        "heads, head_dim 16 / global_head_dim 32, attention_k_eq_v false, "
        "final_logit_softcapping 3, BF16 weights")
    tiny_gemma4_ple(
        "ple32", "ssFsFssF", 32, 3, False, False, TINY_SEED + 3,
        "the layers of tiny-gemma4/ple in the form of E4B: per-layer inputs of width 32 "
        "(whole blocks of 32 for Q8_0 and Q4_0), no double-wide MLP (64 in every layer)")
    tiny_gemma4_ple(
        "ple-k", "sFsssF", 8, 3, False, True, TINY_SEED + 4,
        "seeded Gemma 4, 6 layers s F s | s s F: the shared layers read layer 2 "
        "(sliding) and layer 1 (full) - the layout of the published GGUF files would "
        "take 1 and 2; "
        "attention_k_eq_v true (layer 1 without v_proj, 1 KV head of 32); per-layer "
        "inputs of width 8, no double-wide MLP")


TARGETS = {"tiny-gemma4": tiny_gemma4, "tiny-gemma4-dense": tiny_gemma4_dense,
           "tiny-gemma4-narrow": tiny_gemma4_narrow,
           "tiny-gemma4-ple": tiny_gemma4_ple_all}

if __name__ == "__main__":
    want = sys.argv[1:] or list(TARGETS)
    for t in want:
        if t not in TARGETS:
            raise SystemExit(f"unknown target {t}; known: {', '.join(TARGETS)}")
    torch.set_num_threads(1)
    for t in want:
        TARGETS[t]()
