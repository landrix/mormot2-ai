# Native embeddings + vector search in Pascal — analysis

> **Status (2026-10-13):** Plan decided and being implemented. **Built + measured:**
> step 1 (reference contract, test corpus, baseline metrics) and step 2a (native store,
> exact search) — see "Plan with checkpoints". **Still an estimate:** everything about the
> later stages (int8/IVF, native encoder), in particular effort and performance.
> Goal: replace the C dependencies `vec0` (sqlite-vec) and `lembed0` + `libllama`/`ggml`
> (sqlite-lembed) with native Pascal code — no `load_extension`, no
> per-platform arch bundles. It came out of a design discussion (Claude + Codex),
> checked against the real code; the implementation is reviewed with Codex and Claude Fable.
>
> Versions checked: this repo, mORMot2 (submodule), neural-api `b172061`
> (2026-10-11), model file `vendor/models/bge-m3-q8_0.gguf`.
> Classification in the overall strategy: [CONCEPT.md §3/§5](../CONCEPT.md).
>
> **Addendum 2026-10-14:** Part B turns into the plan for an **own inference engine**
> ([native-inference.md](native-inference.md)). Option D becomes phase 1 there; steps
> 3–6 below are called phases 1a–1c there. neural-api is no longer pursued (#225
> closed). Part B stays here as an analysis.

## Summary

The replacement splits into **two independent parts with very different risk**:

| Part | replaces | Effort | Risk |
|---|---|---|---|
| **A. Native vector store** | `vec0` | ~1 week | low |
| **B. Native embedder** | `lembed0` + `libllama`/`ggml` | several weeks | high (tokenizer, numerics, performance) |

Part A is worthwhile regardless of how B turns out. For B, **neural-api is not a
ready-made route for our model** (bge-m3). Since 2026-10-14: an own engine for
embeddings **and** generative inference, see [native-inference.md](native-inference.md).

---

## Part A — native vector search (replacing vec0)

### Starting point

- `TVec0Store` (`src/mormot.ai.vectorstore.sqlitevec.pas`) loads `vec0` via
  `load_extension`, table `vec_documents USING vec0(embedding float[N])`, KNN via
  `WHERE embedding MATCH ? AND k = ?`.
- The schema names **no metric** → vec0 computes with **L2** (default). Important for
  parity: cosine changes distance values and, for non-normalized vectors, the
  ranking too. For unit vectors the ranking is the same, the distance values are not.
- mORMot binds `sqlite3.create_function_v2` and `create_module_v2` — also in the
  **static** SQLite (`mormot.db.raw.sqlite3.static.pas`). Own SQL functions
  and virtual tables in Pascal are therefore possible without C.
- mORMot has **no** SIMD dot product for `single` vectors.

### Quantity structure (state 2026-10-13, given by the user)

Largest real SQLite DB: **2 million articles**. Alternatively an index over transactions with
items: **30,000 documents in 14 years** with 10–100 (sometimes more) items each,
so roughly 1.5 million items (~107k/year); in another 10 years linearly ~2.6 million.

| Holdings (bge-m3, 1024 dim) | Vectors | float32 | int8 | 1-bit |
|---|---|---|---|---|
| Articles (largest DB) | 2 million | 7.6 GiB | 1.9 GiB | 244 MiB |
| Items today | ~1.5 million | 5.7 GiB | 1.4 GiB | 183 MiB |
| Items in 10 years | ~2.6 million | 9.9 GiB | 2.5 GiB | 317 MiB |
| Articles + items | ~4.6 million | ~17.5 GiB | ~4.4 GiB | ~560 MiB |

Consequences:
- **Brute force with float32 in RAM is ruled out.** An exact scan over 2 million × 1024 is
  ~2 billion multiplications and ~2 GB of memory reads per query (int8 too) — roughly
  ≥ 100 ms per query and core (**estimate, unmeasured**); too slow with four workers.
- **Quantization + rescoring belong in v1** (implemented in 2b as a 1-bit index), an
  **ANN index (IVF) only if needed** (2c).
- **Articles and items are separate stores** (user, 2026-10-13: items are
  usually not copies of articles and are not to be merged) — each with its own
  index contract, no dedup across holdings. Within a store, optionally only an
  embedding cache for **word-identical** texts (same text = same vector), no
  semantic merging.
- **Prefilter + hybrid search**: transactions are almost always searched in a restricted way (customer,
  project, period, product group) — filters before the vector comparison shrink the set
  by orders of magnitude. For article numbers/EAN/dimensions FTS5 is better anyway; robust is
  **FTS5 + vector, merged by reciprocal rank fusion**.
- **The bottleneck is embedding generation, not search**: bge-m3 has 568 million parameters;
  at an assumed 50 texts/s the initial indexing of 2 million articles takes ~11 h, at
  200/s ~3 h (**throughput unmeasured**, gate 5). Hence a **smaller model** is also to be
  put to the test (e.g. multilingual-e5-small, 384 dim: vectors ⅓ the size, inference roughly
  5× faster — decide quality on short German article texts with the test corpus).
  Initial indexing as a resumable background job, never in the request handler.

**Clarification by the user (2026-10-13):**
- **What is embedded**: at first only the **texts** of articles or items.
  The purpose is **analysis** of current items ("what was taken, what was searched for"),
  not just search. Consequences:
  - **Domain filters are mandatory** (period, customer, transaction type …): `IVectorStore.Search`
    needs a filter extension (allowed ID set or SQL join onto a domain table),
    filter **before** top-k.
  - **Clustering comes for free with IVF**: the k-means centroids are at the same time topic clusters
    (e.g. "which item groups more often in 2025 than in 2024") — another reason for IVF.
  - For analysis runs an exact scan over a filtered subset is more bearable than
    for interactive search.
- **Hardware**: consumer class, **32/64 GB RAM** acceptable. ⇒ originally **int8 in RAM**
  was planned as the default (2 million × 1024 ≈ 1.9 GiB); what is implemented in 2b is the **1-bit index**
  (244 MiB) with exact rescoring, because int8 without SIMD was ~10× slower; RAM budget per store
  configurable (guideline 2–4 GiB). SIMD target **AVX2 + NEON** (AVX-512 cannot be relied on in consumer
  CPUs; ARM laptops/Macs do occur).
- **Model**: bge-m3 was good for German; an **external provider** is possible —
  **stay flexible**. From this:
  - **Index contract per store** (model, dimension, metric, fingerprint); model change =
    reindexing, never silent mixing of vector spaces.
  - **Reindexing without downtime**: build the new index in parallel in the background, then
    switch over — the store must be able to hold two vector spaces side by side.
  - **bge-m3 externally too** (if offered hosted): local and external vectors
    are then practically interchangeable (q8 vs. fp16 — check with the test corpus); local and external
    can be mixed without reindexing. A different model at the provider = reindexing.
  - **Data protection**: item texts contain customer data — an external provider needs a
    data processing agreement/GDPR clarification; provide it as an operator switch.
- **External provider: IONOS AI Model Hub** offers **BGE M3 (1024 dim)** and is said to be
  GDPR-compliant (a data processing agreement is still needed). Connection via the provider route
  (`TProviderEmbedder`, OpenAI wire) — check endpoint/compatibility when building it in.
  To test: interchangeability of local (q8) and IONOS vectors. A cautionary example for the
  index contract: IONOS removes BGE Large 1.5 on 2026-10-22 ("Embeddings from the two
  models are not interchangeable") — deprecations force reindexing.
- **Consequence for the order**: part A (native store) is the core. Part B (option D)
  loses urgency — until then lembed and the provider cover the embedding;
  D remains the goal for pure offline operation without C dependencies.

### Use case and domain filters (confirmed by the user, 2026-10-13)

**Goal**: analyze new quotes from plain text or GAEB import and build them automatically
from old items.

1. **Input**: GAEB bill of quantities or free text (free text first split into items, e.g. via
   LLM with `mormot.ai.llm.structured`) → per item short text, long text, quantity, unit.
2. **Per new item**: embed → search similar **old** items.
3. **Proposal**: take over calculation (unit price breakdown), article, long text; the
   editor confirms.

**Hard filters** (exclude, **before** top-k — otherwise no hits remain after
sorting out):
- tenant/company (security);
- item type: only real service items (legacy `poaNormal`, `poaBedarfMitGB`); text/
  execution descriptions, alternative, do-not-process, shadow drop out.

**Ranking signals** (weighted, do not exclude):
- unit (m² vs. pcs vs. lump sum): the same unit weighs more — deliberately **not** a hard
  filter (user, 2026-10-13), because the same services are
  offered in different units;
- "taken": items from quotes that became an order/invoice move up;
  rejected ones stay visible as "offered, not taken";
- recency (newer prices weigh more; no hard time filter, otherwise rare
  services disappear);
- same customer;
- exact hits beat the embedding: same STLB service number, article number,
  FTS5 hit — merged by reciprocal rank fusion.

**Grouping instead of single hits** (the analysis part): bundle almost identical old items into
**one** proposal — "used 37×, last in 2025, unit price median X, range Y–Z".

**Split between extension and domain layer:**
- Extension (`IVectorStore`): `Search` with a filter that works through an **SQL join** onto the
  items table of the same DB (only possible because the vectors lie as a plain BLOB in
  a normal table — another argument against vec0). For a very selective
  filter the store itself decides whether an exact scan of the filtered set is cheaper
  than IVF.
- Domain layer (backend): ranking signals, fusion with FTS5/STLB, grouping and
  statistics — **not** in the generic extension.

### Options

| | Approach | Assessment |
|---|---|---|
| (a) | Normal table with `embedding BLOB` + brute-force KNN in Pascal over a matrix in memory | **recommended** |
| (b) | Pascal SQL function `vec_distance_*(blob, blob)` + `ORDER BY … LIMIT k` | optional, for diagnostics/ad-hoc SQL |
| (c) | Own vec0-like virtual table | Effort without return |

### Recommended design: `mormot.ai.vectorstore.native`

- **Schema** (implemented in 2a): per **vector space** ("space", e.g. `articles`,
  `positions`, `positions_v2`) two tables `<space>_items(id, ext_id, content,
  embedding BLOB NOT NULL CHECK(length = dim·4))` and `<space>_meta` (contract as JSON).
  Text, key and vector are **one** atomic row — the two-table
  synchronization of vec0 (`documents` ↔ `vec_documents`) is gone. Several spaces
  lie side by side in the same file (reindexing without downtime).
- **Validation on write**: exact length (= dimension), no NaN/Inf, no
  zero vector.
- **Store metadata** (own table): dimension, metric, fingerprint of model and
  tokenizer, format version. Model change ⇒ forced reindexing.
- **Search (staged, implemented in 2b)**: each row additionally stores a
  **1-bit code** (column `sign`, bit i = component i > 0; 128 bytes at 1024 dim). From
  `IndexMinRows` (default 20,000) the store keeps these codes in RAM (244 MiB at 2 million),
  selects `Oversample` candidates (default 2000) by **Hamming distance** (popcount, counting sort
  instead of a sorted list) and rescores them **exactly with the float32
  originals from SQLite** — candidate scan under a read lock (parallel
  requests, filtered too), rescoring in **one** statement
  (`id IN (SELECT value FROM json_each(?))`) and the hit texts afterwards — both in the
  **same** read snapshot. Below that, or when
  k ≥ row count: exact scan (2a). Domain filters mask the index slots **before** the
  candidate selection (preselection) and are applied **again** in the rescoring statement —
  so filter, vector and text always match the same snapshot, even if another
  connection changes the domain data in between.
  **Deviation from the original plan (int8 as default):** measured without SIMD assembler
  (200k vectors, one core, aarch64): exact float32 160 ms, int8 + rescoring 95 ms,
  **1 bit + rescoring 10 ms** (1000 candidates, recall@10 0.99) — extrapolated to
  2 million, int8 would be around 950 ms. int8 remains an option for a later SIMD stage.
- **Embedding cache (optional)**: embed word-identical texts within **one** store only once;
  articles and items remain separate stores.
- **Domain filters**: extension of `Search` by filters (ID set or SQL join), applied
  before top-k.
- **Several vector spaces**: during reindexing a store can hold two index contracts
  side by side; switching over only after the build is complete.
- **v2 — IVF partitioning**: k-means centroids (≈ √N clusters), column `cluster_id`
  with a normal index; search checks only the nearest `nprobe` clusters. Insert = assign the nearest
  centroid, delete = `DELETE`, periodic retraining. Fully
  persistent in normal tables, no RAM graph (hence IVF instead of HNSW: HNSW needs
  graph + vectors in RAM and has difficult deletion).
- **Transactions**: `AddBatch` stays fully atomic; adopt the existing
  `RollbackIfOpen` pattern (mORMot's `Commit` clears the transaction flag
  even on commit errors).
- **Cache invalidation (implemented in 2b)**: a **persistent** generation counter in
  `<space>_meta`, which triggers raise on every INSERT/UPDATE/DELETE on `<space>_items` —
  no matter which connection writes. Own writes read the generation in their
  IMMEDIATE transaction before and after the statements and **patch** the RAM index after
  the commit, provided it was exactly at the before state; otherwise (a foreign writer
  in between) it is discarded. Each search compares the generation and reloads the index
  on a mismatch (only the codes). Rollback/commit errors publish nothing.
  This lifts the earlier restriction "one coordinated write path per database"
  for **consistency**; WAL remains a prerequisite (see below).
  **Latency limit:** every foreign change forces a full reload of the codes (2.8–11 s
  at 2 million, depending on the file cache) under the connection lock. A second process that
  keeps writing thus makes every search slow — writing belongs in the process that
  also searches (then the index is only patched), or bulk imports run before the start.
- **Memory**: float32 only persistent (truth), in RAM only the quantized copy —
  at 2 million × 1024 float32 is 7.6 GiB, int8 1.9 GiB, 1-bit 244 MiB. Measure the recall of
  the quantization against the exact scan. Cache with memory limit/LRU, not all
  stores permanently loaded; preload vs. stream per configuration.
- **SIMD**: first a scalar reference (also the test oracle), then AVX2 (with
  run-time check) and NEON. SIMD is an optimization, not a prerequisite. For stage 2b
  note: `column_blob` returns **unaligned** pointers for small BLOBs within a page —
  kernels with aligned loads must copy into an own,
  aligned buffer (the RAM index is that anyway).
- **Concurrency / WAL** (implemented in 2a, documented in the unit header): The store has
  its own connection. If the application writes the same file in parallel, the
  file **must** run in WAL mode — in rollback journal a scan holds a SHARED lock, on
  which every COMMIT of the application fails immediately with SQLITE_BUSY (mORMot sets no
  busy timeout there). `TNativeVectorStore.JournalMode` reports the mode on opening;
  the application sets WAL and a busy timeout on its side. The RAM index of 2b
  shortens the read lock to the reloading of the hits.
- ~~**Extension loader**~~ — **done**: `EnableSqliteExtensions`/`LoadSqliteExtension`
  live in `mormot.ai.sqlite`; lembed needs them until part B is in place.

### Comparison with sqlite-vec — equivalent, better or worse?

We use only a small part of vec0: flat `float[N]` table, L2 default,
`MATCH … AND k = ?` — **no** ANN indexes, metadata/partition columns or
int8/bit vectors. What is shipped is `v0.1.10-alpha.4` (stable: v0.1.9; ANN indexes
DiskANN/IVF/Rescore came with 0.1.10-alpha, IVF still experimental, deletes with DiskANN
expensive according to the release notes).

**Better:**
- no third-party dependency (no `load_extension`, no arch bundles, no SHA256 download),
  store buildable under Delphi too;
- no alpha version as a production dependency;
- one atomic row instead of two tables to be kept in sync; upsert without
  delete + re-insert;
- full control: filter before top-k, deterministic ties, input validation,
  model/metric contract in the metadata;
- presumably faster search (contiguous matrix in RAM instead of reading chunks from
  SQLite pages per query) — **unmeasured**.

**Worse:**
- **RAM**: vec0 scans from disk (page cache), our design keeps the matrix in
  memory (~391 MiB at 100k × 1024) + build cost after restart/invalidation;
- **no ANN**: from ~10⁶ vectors vec0 scales better (once stable);
- **no KNN in SQL** (joins in one query), as long as option (b) is not built;
- **slower at first without SIMD** (to our knowledge vec0 brings AVX/NEON
  distance functions — not checked on the shipped build);
- **Maturity**: vec0 is widespread and fuzz-tested, our code is new.

**Assessment** (written under the assumption ≤ 10⁵ vectors — overtaken by the quantity structure
above; for 2 million+ the staged design with quantization + IVF applies, which vec0
in the flat mode used cannot keep up with anyway): For ≤ 10⁵ vectors per store equivalent to better — vec0 also does brute force internally in the mode
we use. The real design question is
**matrix in RAM** (fast, memory-hungry) vs. **streaming from SQLite per query** (like
vec0, frugal, slower); it depends on the quantity structure (open question below). A real
ANN need will become a separate expansion stage behind `IVectorStore` (HNSW/IVF in Pascal or
pgvector in the server case).

### Reference: sqliteai/sqlite-vector — confirms the design

[sqliteai/sqlite-vector](https://github.com/sqliteai/sqlite-vector) (checked: `0c2223a`,
2026-09-11, version 1.1.2) implements almost exactly option (a) — in C:

- **License Apache 2.0** (according to the changelog earlier restricted, later released; company
  sqliteai/SQLite Cloud behind it → pin the version when using it).
- **Normal tables with BLOB columns**, no virtual table for the data (only the
  scan functions are table-valued functions).
- Types f32/f16/bf16/i8/u8/bit; metrics L2, L2², L1, cosine, dot, Hamming.
- **Exact full scan** + **quantized scan** (int8/uint8/1-bit/TurboQuant 2–4 bit),
  each **preloaded** or **streamed from SQLite**; **no ANN** (deliberately, "no need to
  preindex"). Filters via normal SQL.
- SIMD per backend file: AVX2, AVX512, SSE2, NEON, RISC-V Vector.
- Own figures (Apple M5 Pro, file-based DB): int8 preloaded 37.6 ms/query at
  740 MB, int8 streamed 114 ms at 30 MB, exact float32 scan 484 ms — exactly the
  RAM-vs-streaming trade-off from the open question below.

**Future-proofing** comes not from the choice of library but from two
decisions: (1) vectors as a **plain float32 BLOB in the own table** —
so the search engine (our Pascal engine, sqlite-vector, later ANN) is exchangeable without
data migration, unlike vec0 with its shadow tables; (2) the
`IVectorStore` seam.

**Recommendation:**
- Own Pascal engine following this proven design: full scan (reference) +
  **quantized scan with float32 rescoring**, preload/stream per configuration.
  (Implemented in 2b as a **1-bit** index instead of int8 — without SIMD int8 was around 10× slower.)
  Adopt ideas, code clean-room (Apache 2.0 is not compatible with the GPL-2 variant of the
  mORMot tri-license).
- **sqlite-vector as a possible replacement backend** (`TSqliteVectorStore`), if our
  engine cannot keep up — same data format, switch by configuration; but then C again
  (statically linked into mORMot's SQLite instead of `load_extension`, a C build per architecture).
- ANN only on real need (≫ 10⁶ vectors): HNSW in Pascal or pgvector.
- Adopt the benchmark methodology (file-based DB, measured peak RSS) for gate 5.

---

## Part B — native embeddings (replacing lembed)

### What the existing model brings

`vendor/models/bge-m3-q8_0.gguf` (GGUF v3) is **self-contained**:

| Key | Value |
|---|---|
| `general.architecture` | `bert` |
| `bert.block_count` / `embedding_length` / `feed_forward_length` / `head_count` | 24 / 1024 / 4096 / 16 |
| `bert.pooling_type` | 2 (CLS) |
| `bert.attention.layer_norm_epsilon` | 1e-5 |
| `tokenizer.ggml.model` | `t5` (= Unigram/UGM in llama.cpp) |
| Tokens | 250,002, already in the XLM-R ID space (bos 0, pad 1, eos/sep 2, unk 3) — **no** Fairseq remapping |
| `tokenizer.ggml.precompiled_charsmap` | 237,539 bytes |
| Tensors | 145 × Q8_0, 244 × F32; position table `[1024, 8192]` |

### neural-api — state `b172061`

**Present** (considerably more than noted in CONCEPT.md so far):
`BuildXLMRobertaFromSafeTensors` (incl. `pQuantizeInt8`, also for the
embedding table), Unigram/SentencePiece tokenizer, `PoolSentenceEmbedding` with
CLS/Mean/LastToken, instruction prefixes for E5/BGE, a GGUF reader
(`neuralgguf.pas`) with Q8_0/K-quants, SafeTensors reader.

**Gaps for bge-m3:**

1. **Charsmap is ignored** (`neuralhftokenizer.pas:334/2444`) → normalization
   deviates for German/Unicode text. **Risk no. 1.**
2. The GGUF path rejects `architecture=bert` and `tokenizer.model=t5` (only
   llama/qwen2/gemma2) → for our asset a SafeTensors download + an own
   provisioning step would be needed.
3. **AArch64 without SIMD** (`NOTAVX`, purely scalar) — affects ARM development machines,
   Apple Silicon and ARM servers.
4. A network is **not reentrant** (`Compute` overwrites internal outputs) →
   serialized queue.
5. Dependency surface: `neuralpretrained.pas` has ~91k lines and pulls in chat,
   audio, diffusion, Torch/GGUF units; `neuralthread` needs Lazarus `UTF8Process`.
6. Parity tests only against a pico fixture (2 layers, hidden 8, vocabulary 11).
7. The BERT sentence helpers do not fit directly (`[CLS]/[SEP]`, mean pooling, no
   padding mask) — BGE needs its own token preparation + `epCLS` + normalization.

License: LGPL-2.1 with linking exception — uncritical for us. FPC-only was considered
allowed at the time (backend behind the seam); since 2026-10-14 CONCEPT.md §1 requires Delphi 7 to 13,
and neural-api is discarded.

### Option D — own lean encoder on the existing GGUF

| Unit | Content |
|---|---|
| `mormot.ai.gguf` | read-only GGUF v3 reader (metadata + mapped tensors; F32/F16/Q8_0), robust against damaged files |
| `mormot.ai.tokenizer.ugm` | Unigram/Viterbi tokenizer incl. `precompiled_charsmap` (clean-room following the SentencePiece specification) |
| `mormot.ai.encoder.bert` | BERT/XLM-R forward + CLS pooling + L2 norm; Q8_0×F32 kernel |
| `mormot.ai.embed.native` | `TNativeEmbedder: IEmbedder`, process-wide service, own queue |

**Advantages:**
- Same weights and tokenizer data as lembed → **lembed is the test oracle**.
- No conversion, no Python, the model asset stays unchanged.
- Also builds under Delphi 7 to 13 (compiler range of the extension).
- Small, controlled code base; the charsmap work can go upstream to neural-api.

**What is easily underestimated** (from the review):
- **Positions**: the table has 8192 rows, the XLM-R offset (+2) is already cut off when
  converting → start at position 0.
- **Charsmap**: binary Darts/XCDA trie with replacement strings and longest-prefix match —
  a general NFKC is not enough. Plus whitespace order, UTF-8 boundaries,
  score ties, unknown merging, special tokens.
- **Numerics**: embedding LayerNorm, attention scaling `1/√64`, stable softmax,
  padding mask. ggml uses tanh-GELU and in the Q8_0 path also quantizes the
  activations → **parity only approximate**, not exact. Pin the shipped
  lembed/llama build as the reference.
- **Memory/speed**: full attention at 8192 tokens × 16 heads ≈ 4 GiB float32 →
  cap the context length and/or compute in blocks. Blocking, buffer planning and SIMD
  dominate the production effort.
- The initial estimate "3–5k lines" is **not reliable**; plan several weeks for the
  encoder.

### Coexistence and later switch

Both routes fit unchanged behind `IEmbedder`. One shared service per model,
never a model copy per store. Every switch needs an **index contract**
(fingerprint of model + tokenizer, pooling, normalization, truncation, metric) —
`Model()` alone is not enough; switch = controlled reindexing.
~~neural-api takes over the embedder as soon as it fulfills this contract~~ — superseded
(2026-10-14): own engine, see [native-inference.md](native-inference.md). For E5 models `IEmbedder` still lacks
the intended use (query vs. document, prefixes `query:`/`passage:`).

Alternative as an entry point (Codex, round 1): **multilingual-e5-small** (384 dim,
mean pooling, 512 tokens) as a smaller neural-api spike — but it does not solve the
tokenizer problem automatically and forces a model change.

---

## Reference contract v1 (step 1, 2026-10-13)

The contract describes **what a vector in a store means**. Every store keeps
it in its metadata; an embedder that does not match it exactly may neither write into this store
nor search with it. Change of a field = new vector space =
reindexing.

| Field | Value v1 | Origin |
|---|---|---|
| Model | `BAAI/bge-m3` | user decision |
| Model file | `bge-m3-q8_0.gguf`, **SHA-256 in the manifest** | `vendor/models/` |
| Runtime (oracle) | sqlite-lembed `v0.0.1-alpha.8-landrix.1` (llama.cpp), SQLite 3.51.2 | measured |
| Dimension | 1024 | measured |
| Pooling | CLS | GGUF `bert.pooling_type = 2` |
| Normalization | L2 (unit vectors) | measured: norm 1 ± 1e-6 |
| Metric | **Cosine** = dot product on unit vectors; distance `1 − dot` | decision |
| Max. tokens | **512 incl. `<s>`/`</s>`** | measured (llama.cpp default context) |
| Prefixes | none (neither query nor document) | bge-m3 model card |
| Input text | the text unchanged (short text + `\n` + long text) | decision |
| Special tokens | `add_special = true`; `parse_special`: oracle `true`, native **`false`** | measured / decision |

**Metric**: vec0 so far computed L2. Because all vectors have unit length, the
ranking by L2 and by cosine is **identical** (`‖a−b‖² = 2 − 2·a·b`); only the numeric values
differ. The native store therefore computes with the dot product — that is the
cheapest operation and fits int8 quantization directly.

### Findings on the oracle (measured)

- **Long texts**: lembed **refuses** inputs over 512 tokens with an SQL error
  ("Input too large: 548 tokens exceeds model context size of 512") instead of truncating. If
  `n_ctx` is raised via `lembed_context_options('n_ctx', 8192)`, **the process aborts**
  (`GGML_ASSERT(cparams.n_ubatch >= n_tokens && "encoder requires n_ubatch >= n_tokens")`) —
  lembed does not let `n_ubatch` be set. ⇒ The caller must truncate to 512 tokens **beforehand**;
  `n_ctx` must **never** be raised in production. Long GAEB long texts
  need a truncation rule (v1: cut off; chunking only if needed).
- **Tokenizer**: multiple spaces are merged; Unicode normalization via
  the charsmap is active (NFD "Größe" yields the same IDs as NFC, full-width/ligatures
  are folded). `lembed_tokenize_json` returns the token IDs — **oracle for step 3**.
- **Special tokens in user text**: lembed tokenizes with `parse_special = true`, i.e.
  `</s>`, `<s>`, `<pad>` in an item text become real control tokens (IDs 2, 0, 1)
  and distort the embedding. The native tokenizer treats user text as text
  (`parse_special = false`); the test corpus deliberately does not contain these strings.
- **Determinism**: the same text twice ⇒ cosine 1.0; two separate generator runs
  deliver **bit-identical** vector files.
- **Throughput** (Snapdragon X, WSL aarch64, serialized, strongly length-dependent):
  **~25 texts/s** at ~15 tokens, **~3.6–5.7 texts/s** on the corpus (⌀ 51 tokens, max. 234;
  spread over four runs, the value in the manifest is that of the generating run).
  Extrapolated to 2 million articles ≈ **22 h** (short texts) to **> 100 h** (item length)
  of initial indexing — confirmed: generation is the bottleneck; IONOS or a faster
  local path is mandatory for large holdings. Not yet measured on x86_64.

### Reference data

- Corpus: [`tests/data/embed-de/`](../tests/data/embed-de/) — self-written German
  trade items and articles with graded queries (grade 2 = same service,
  1 = related), incl. hard negatives and dimension variants.
- Generator: `demos/rag/embed-reference.lpr`, invocation `scripts/embed-reference.sh`
  (needs the gitignored `vendor/` artifacts). It checks the contract (token limit,
  unit norm, dimension, known IDs) and writes `reference/manifest.json`
  (contract, SHA-256 of model and corpus, statistics, metrics, exact top 20 per query)
  as well as `docs.f32`/`queries.f32` (float32 little-endian, file order).
- The reference is **checked in**: parity and quality tests of the following steps
  thus run without lembed (Delphi, CI without `vendor/`).
- Corpus size: **262 documents** (221 items, 41 articles; 61 with long text), **58
  queries** (terse, bill-of-quantities style, colloquial), 164 grade-2 and 104 grade-1 pairs,
  ~55 concepts across 10 trades, 11 hard negatives without their own query.

### Baseline metrics of the oracle (lembed + bge-m3 q8, state 2026-10-13)

| nDCG@10 | Recall@10 (grade 2) | MRR (first grade-2 document, full ranking) |
|---|---|---|
| **0.896** | **0.974** | **0.928** |

This is the yardstick for gate 4/5 (native encoder: nDCG@10 at most 1 percentage point
below) and the reference ranking for gate 2 (native store in exact mode: identical
top 20; places whose reference scores are less than 1e-6 apart count as a
tie and may swap — the reference has real neighbor distances from ~2e-7, and
other rounding paths (Delphi, FMA, SIMD/int8 in stage 2) must not count as an error there). Equal scores are ordered by generator and store in file order (= rowid).
The weakest queries are the expectedly hard ones:
colloquial customer emails ("Bad soll neue Fliesen an der Wand bekommen") and wall vs.
floor tiles — so the corpus does discriminate, it is not trivial.

## Plan with checkpoints

| # | Step | Scope | Release only if |
|---|---|---|---|
| 1 ✓ | Reference contract: model hash, runtime version, token flags, context limit, metric, **German test corpus** — **done 2026-10-13**, see "Reference contract v1" | 1–2 days | fixed and documented |
| 2a ✓ | Native store, exact search: float32 BLOB per vector space, contract persisted + enforced, domain filters (`IFilteredVectorStore.SearchWhere`, read-only SQL on domain tables of the same file, before top-k), several spaces per file, input check — **done 2026-10-13** (`mormot.ai.vectorstore.native`, tests `test.llm.vectorstore.native`) | – | **Parity: all 58 reference queries deliver the reference's top 20 (score per rank ± 1e-5, document per rank identical except for a near-tie < 1e-6)**; FTS5 key queries (hybrid search) work; atomicity, error cases, restart, space separation tested |
| 2b ✓ | Native store, fast: 1-bit index in RAM + exact float32 rescoring, generation counter, parallel queries, benchmark `demos/rag/vector-bench.lpr` — **done 2026-10-13** | – | through the index with full rescoring **identical** to the reference; recall@10 with only 20 of 262 candidates **0.929** (real bge-m3 vectors); gate 5 see below |
| 2c | IVF partitioning (only if needed, see gate 5 result) | ~1–2 weeks | recall@10 ≥ 0.95 against exact scan at 2 million × 1024; insert/delete correct without retraining |
| 3 → 1b | GGUF reader + UGM tokenizer (now phase 1b in [native-inference.md](native-inference.md), after FP32 phase 1a) | ~1 week | identical token IDs to lembed on ≥ 1000 Unicode cases (literal special tokens separately against `parse_special = false`); damaged files safely rejected |
| 4 | Encoder: scalar reference, then blocking/SIMD | several weeks | cosine ≥ 0.999 per case, correct norms, batch = single; nDCG@10 at most 1 percentage point below lembed |
| 5 | Measurement on target hardware | – | ≥ 80 % of lembed throughput, ≤ 125 % peak RSS; store p95 ≤ 100 ms at **2 million × 1024**, k = 10, four clients; recall@10 ≥ 0.95 against exact scan; store RAM within the configured budget (guideline 2–4 GiB, consumer hardware with 32/64 GB); initial-indexing throughput for 2 million texts determined — otherwise optimize or stop D |
| 6 | Integration: FPC 3.2.2/3.2.4 + Delphi 7 to 13; separate the extension download at the consumer per provider | 2–3 days | then default "native", lembed remains an explicit fallback |

The gate figures are **proposals**, not yet agreed.

### Gate 5 measurement of the store (2026-10-13)

2 million synthetic 1024-dim vectors (mixed from the real bge-m3 reference vectors
+ noise, normalized), file 9.2 GB, WAL, Snapdragon X under WSL (aarch64 — **without**
hardware popcount in mORMot; x86_64 with POPCNT is not yet measured):

| Candidates | Recall@10 vs. exact | p95 1 client | p95 4 clients |
|---|---|---|---|
| 1000 | 0.94 | 81 ms | 89 ms |
| **2000 (default)** | **0.97** | **88 ms** | **105 ms** |
| 4000 | 0.99 | 118 ms | 166 ms |

Method: recall over the first **10** reference queries (resolution 0.01); latency from the
58 reference queries per client (1 client: 58 samples, 4 clients: 232), cache warm, same
order — the values fluctuate between runs by a few ms. Insert 7,473 rows/s
(2 million in 4.5 min), index load 2.8–11 s depending on the file cache (244 MiB; call `WarmUp` at
server start), exact scan for comparison 5.4 s per query. Recall gate (≥ 0.95)
met, latency gate (p95 ≤ 100 ms at 4 clients) missed by a few ms — the
Hamming scan dominates. Next levers, if needed: scan of one query across several cores, NEON/POPCNT
kernel, IVF (2c) to shrink the scanned set.

## Open questions (to be clarified before the start)

- ~~Metric~~ — **decided**: cosine = dot product on unit vectors (ranking
  identical to L2), see "Reference contract v1".
- ~~Quantity structure~~ — **answered** (up to 2 million articles, items ~2.6 million in 10
  years, see "Quantity structure"): quantization in v1 (1-bit index, 2b), IVF only if needed (2c).
- ~~Target hardware~~ — **answered**: consumer class, 32/64 GB RAM; 1-bit index in RAM as default (2b).
- ~~What is embedded~~ — **answered**: texts of articles or items, separate
  stores, purpose analysis.
- ~~Model~~ — **answered**: bge-m3 locally + IONOS (BGE M3) as external provider;
  a smaller model only if local throughput is not enough.
- ~~Domain filters~~ — **answered**, see "Use case and domain filters".
- ~~neural-api contribution~~ — **done**: issue
  [#225](https://github.com/joaopauloschuler/neural-api/issues/225) closed as "not planned" on 2026-10-14 without
  a reply; own engine ([native-inference.md](native-inference.md)).
- Maximum context length for embeddings (512? 2048?) — determines the memory needs of
  the attention.
- ~~Option D or directly neural-api?~~ — **decided**: own engine, option D is absorbed
  as phase 1 in it.
- Will today's `TVec0Store` be deleted after part A (greenfield) or kept
  as a fallback?
