"""Throughput of BGE-M3 on the CPU in other engines, for the comparison with
demos/infer/embed-bench: the same 320 texts of tests/data/embed-de (documents, then
queries), one at a time, the tokenizer included, every vector compared with the FP32
ones of transformers (tests/data/infer-ref/bge-m3-embed-de).

usage: bench_embed.py ort|openvino <model.onnx> <tokenizer.json> [threads]
       bench_embed.py llama <llama-server> <model.gguf> [threads]

- threads 0 or none: the default of the engine
- ort: ONNX Runtime, CPU provider; openvino: the same file, CPU device, latency hint
- llama: a llama-server of its own on a free port of 127.0.0.1, stopped at the end;
  every text is one HTTP request on one connection. The time of a request that does no
  work (/health) is printed too: the engine has no other way to embed text by text
  in the release packages
- needs numpy, and onnxruntime / openvino and tokenizers (as in requirements.txt) for
  the first two
"""
import http.client
import json
import os
import socket
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, "tests", "data")


def corpus():
    texts = []
    for name in ("corpus", "queries"):
        with open(os.path.join(DATA, "embed-de", name + ".jsonl"), encoding="utf-8") as f:
            texts += [json.loads(line)["text"] for line in f if line.strip()]
    ref = np.fromfile(os.path.join(DATA, "infer-ref", "bge-m3-embed-de", "tensors.bin"),
                      dtype="<f4").reshape(len(texts), 1024)
    return texts, ref


def ndcg10(vectors):
    """the mean nDCG@10 of the queries, as tests/test.infer.gguf.pas computes it"""
    rows = {}
    for name in ("corpus", "queries"):
        with open(os.path.join(DATA, "embed-de", name + ".jsonl"), encoding="utf-8") as f:
            rows[name] = [json.loads(line) for line in f if line.strip()]
    docs, queries = rows["corpus"], rows["queries"]
    v = np.array(vectors, dtype=np.float64)
    gain = 1 / np.log2(np.arange(2, 12))
    total = 0.0
    for query, scores in zip(queries, v[len(docs):] @ v[:len(docs)].T):
        grades = np.array([query["rel"].get(doc["id"], 0) for doc in docs])
        best = np.sort(grades)[::-1][:10]
        found = grades[np.argsort(-scores, kind="stable")[:10]]
        total += np.sum((2.0 ** found - 1) * gain) / np.sum((2.0 ** best - 1) * gain)
    return total / len(queries)


def tokenizer(path):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(path)
    if tok.truncation or tok.padding:
        sys.exit(path + " truncates or pads: the texts would not be the same")
    return tok


def dense(out):
    """the normed CLS vector of [1, seq, 1024] states, or a [1, 1024] vector as it is"""
    v = out[0, 0] if out.ndim == 3 else out[0]
    return v / np.linalg.norm(v)


def pick(names):
    """the states where a model has them, else its first output"""
    for name in ("last_hidden_state", "token_embeddings"):
        if name in names:
            return names.index(name)
    return 0


def ort(model, tok_path, threads):
    import onnxruntime as rt
    opt = rt.SessionOptions()
    opt.intra_op_num_threads = threads
    sess = rt.InferenceSession(model, opt, providers=["CPUExecutionProvider"])
    inputs = {i.name for i in sess.get_inputs()}
    outputs = [o.name for o in sess.get_outputs()]
    wanted = [outputs[pick(outputs)]]
    tok = tokenizer(tok_path)

    def embed(text):
        ids = np.array([tok.encode(text).ids], dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": np.ones_like(ids),
                "token_type_ids": np.zeros_like(ids)}
        return dense(sess.run(wanted, {k: v for k, v in feed.items() if k in inputs})[0])
    return f"onnxruntime {rt.__version__}, output {wanted[0]}", embed, None


def openvino(model, tok_path, threads):
    import openvino as ov
    core = ov.Core()
    cfg = {"PERFORMANCE_HINT": "LATENCY"}
    if threads:
        cfg["INFERENCE_NUM_THREADS"] = threads
    net = core.compile_model(core.read_model(model), "CPU", cfg)
    inputs = {i.get_any_name() for i in net.inputs}
    outputs = [o.get_any_name() for o in net.outputs]
    which = pick(outputs)
    request = net.create_infer_request()
    tok = tokenizer(tok_path)

    def embed(text):
        ids = np.array([tok.encode(text).ids], dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": np.ones_like(ids),
                "token_type_ids": np.zeros_like(ids)}
        request.infer({k: v for k, v in feed.items() if k in inputs})
        return dense(request.get_output_tensor(which).data)
    return (f"openvino {ov.__version__}, {net.get_property('INFERENCE_NUM_THREADS')} threads, "
            f"precision {net.get_property('INFERENCE_PRECISION_HINT')}, output {outputs[which]}",
            embed, None)


def llama(server, model, threads):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    args = [server, "-m", model, "--embedding", "--pooling", "cls", "--host", "127.0.0.1",
            "--port", str(port), "-c", "512", "-b", "512", "-ub", "512", "-np", "1",
            "-ngl", "0", "--device", "none"]
    if threads:
        args += ["-t", str(threads), "-tb", str(threads)]
    proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)

    def call(method, path, body=None):
        conn.request(method, path, body, {"Content-Type": "application/json"})
        answer = conn.getresponse()
        return answer.status, answer.read()

    try:
        for _ in range(600):
            if proc.poll() is not None:
                raise RuntimeError(f"llama-server ended with {proc.returncode}")
            try:
                if call("GET", "/health")[0] == 200:
                    break
            except OSError:
                conn.close()
            time.sleep(0.1)
        else:
            raise RuntimeError("llama-server does not answer")
        t0 = time.perf_counter()
        for _ in range(200):
            call("GET", "/health")
        idle = (time.perf_counter() - t0) / 200
    except BaseException:
        proc.kill()
        raise

    def embed(text):
        status, raw = call("POST", "/embedding", json.dumps({"content": text}))
        if status != 200:
            raise RuntimeError(raw[:200])
        v = np.array(json.loads(raw)[0]["embedding"], dtype=np.float32)
        return dense(v.reshape(1, -1))

    def stop():
        conn.close()
        proc.kill()
        proc.wait()
    return f"llama-server, an empty request takes {idle * 1000:.2f} ms", embed, stop


def main():
    if len(sys.argv) < 4 or sys.argv[1] not in ("ort", "openvino", "llama"):
        sys.exit(__doc__)
    threads = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    texts, ref = corpus()
    name, embed, stop = globals()[sys.argv[1]](sys.argv[2], sys.argv[3], threads)
    try:
        for text in texts[:8]:  # warm-up
            embed(text)
        vectors = []
        t0 = time.perf_counter()
        for text in texts:
            vectors.append(embed(text))
        seconds = time.perf_counter() - t0
    finally:
        if stop:
            stop()
    cos = np.sum(np.array(vectors, dtype=np.float64) * ref, axis=1)
    # the token count of the corpus (BGE-M3 tokenizer, <s> and </s> included)
    tokens = 16268
    print(f"{name}, threads {threads or 'default'}: {len(texts)} texts in {seconds * 1000:.0f} ms, "
          f"{tokens / seconds:.0f} tokens/s, cosine to FP32 min {cos.min():.5f}, "
          f"nDCG@10 {ndcg10(vectors):.4f} (FP32 {ndcg10(ref):.4f})")


if __name__ == "__main__":
    main()
