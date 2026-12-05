# Distributed execution on idle machines — plan

> **Status (2026-10-15):** Plan, no code yet. Working title **Rechenknecht**, the name
> is open.
> The basis is the user's draft "Plan: Distributed execution on idle machines" of 2026-10-15.
> It is adapted here to the state of the engine. The sections "What already exists", "Layers"
> and "Open decisions" are new.
> Inspired by Apple's "Minions" (source below). Classification: [CONCEPT.md §9](../CONCEPT.md),
> Point 11.

## Goal

Large inference jobs are to be distributed to machines on the network that nobody is
currently using. First come embedding batches, later LLM completions. The basis is
the own Pascal engine from [native-inference.md](native-inference.md).

## Basic principle

- **Tasks, not the model, are distributed.** A large job is split into independent
  subtasks, for example 1 million documents into 1000 packages of 1000 documents each.
  - Each machine processes whole packages with a complete, locally loaded
    model.
  - A single model is not distributed across several machines.
- **Pull instead of push.** The machines ask for work themselves. The server does not need to reach any
  machine, so this also works behind NAT and firewalls.
- **Mixed hardware.** Every machine on which the engine runs can take part:
  Windows, Linux and macOS, with or without a GPU.

## What already exists

The situation has changed since the draft. Phase 1 can start immediately.

| Building block | State | Use here |
|---|---|---|
| **Native embeddings** (`mormot.ai.embed.native`, BGE-M3 from the Q8_0 GGUF) | Phase 1 of the engine done; the recommended provider in the backend | The executor's computation, without a foreign `.so`. One code base, one binary per platform. |
| **Kernels and threads** (`TInferCpuFastBackend`, AVX2/NEON) | done, measured | A capability the executor can report (`avx2`, `neon`, `pascal`). |
| **Load governor** (`mormot.ai.governor`) | built, no caller yet | The executor's brake: duty cycle, temperature threshold, throughput heuristic. It pauses **between** units of work. `Abort` only ends its waiting times, it does not interrupt a running computation. |
| **Determinism** | measured (soak test, one machine) | On one machine (i9, Linux x86_64) the same binary delivers bit-identical vectors over 90 minutes: 79,308 comparisons, 0 deviations. Between machines this has not been measured. |
| **Exact mode** of the backend | done | Bit-identical to the scalar reference **of the same build** (tested). Whether two platforms compute bit-identically in exact mode (same double arithmetic, but different RTL functions such as `Exp`) has not been measured. Phase 1 checks this. |
| **Qwen3 decoder** | done up to 2c | LLM jobs (phase 4 below) still need 2d (`ILlmClient`) and phase 3 of the engine (quantization, sampling). |

**What is missing:**
- the idle detection;
- queue, lease and REST API;
- the executor as its own binary.

## Components

### Server

- Job queue in SQLite (mORMot2).
- REST API on top of mORMot2's HTTP server (`THttpAsyncServer` and `TUriRouter`).
- Hands out subtasks with a **lease time** instead of a fixed assignment.
- Collects the results and assembles them into the overall result.
- Distributes model files with a hash check.

### Executor (on every machine)

- The Pascal binary with the inference engine.
- Detects idle time and fetches work only then.
- Reports its capabilities: backend (Pascal, AVX2, NEON, later CUDA or Metal),
  memory, threads and the models in the cache.
- Sends heartbeats while it works on a task.
- Throttles or pauses as soon as someone uses the machine again:
  - The load governor does the throttling (duty cycle, temperature). But it pauses
    only between units of work.
  - An **immediate** halt in the middle of a package has yet to be built: an
    abort check between the embedder's batches. The lease then goes back.
  - The trigger is the new idle detection.

### Watchdog (in the server)

A separate service is not necessary:
- If a lease time expires without a heartbeat or a result arriving, the
  subtask goes back into the queue.
- After N failed attempts it is marked as faulty.

## Data model

| Table | Content |
|---|---|
| `jobs` | ID, type (embed / generate), model and hash, quantization, status, progress, creator, created at |
| `tasks` | ID, job ID, input reference, status (open / assigned / done / faulty), executor ID, lease until, attempts |
| `results` | task ID, result reference or BLOB, computing time, executor ID, backend |
| `executors` | ID, name, platform, backend, memory, models in the cache, last contact, authorization group, blocked |
| `models` | name, version, quantization, hash, file size, download path |

## REST API (draft)

| Method | Path | Purpose |
|---|---|---|
| POST | `/executor/register` | Executor registers with its capabilities |
| POST | `/task/claim` | Fetch the next matching subtask, with a lease |
| POST | `/task/{id}/heartbeat` | Extend the lease, report progress |
| POST | `/task/{id}/result` | Deliver the result |
| POST | `/task/{id}/fail` | Report an error, release the task |
| GET | `/model/{name}` | Download the model file |
| POST | `/job` | Create a new job |
| GET | `/job/{id}` | Status and progress |

- **Matching tasks:** `/task/claim` only hands out tasks whose model, quantization
  and memory requirement match the executor.
- **Idempotent result:** A result delivered twice must not write anything twice. This happens, for
  example, when an executor still delivers after its lease has expired. Only the result of the
  current lease holder is valid, or
  the first one that arrives.
- **Short handlers:** All calls are short. Claim, heartbeat and result are
  DB operations, never long waits. The server pool of mORMot is small and
  must not block.
- **Package size:** by default mORMot buffers request bodies completely in RAM.
  - Packages therefore stay small: 1000 documents yield about 4 MB of vectors
    (1000 × 1024 × 4 bytes), best binary rather than as a JSON list of numbers.
  - Larger results can be accepted as a stream through `OnBodyDownload` (mORMot
    `THttpAsyncServer`). Memory then stays bounded.

## Idle detection

| Platform | User input | Additionally |
|---|---|---|
| Windows | `GetLastInputInfo` | CPU and GPU load, battery or mains power; switch off EcoQoS (see below) |
| macOS | IOKit `HIDIdleTime` | Load, battery, power-saving mode |
| Linux | logind `IdleHint` or X11/Wayland | Load average; a server without users is always free |

- **Configurable per machine:** minimum idle time, permitted times of day, mains power
  only, maximum load, whether the GPU may be used.
- **Windows trap (measured 2026-10-14):** On the i9, a process started over SSH ran
  at only about half performance because of EcoQoS.
  - The same is to be expected for services, but has not been measured.
  - The executor should switch off the throttling with
    `SetProcessInformation(ProcessPowerThrottling)`. `demos/infer/embed-bench.lpr`
    already tries this (except with `LAI_THROTTLE`), and its success has to be checked.

## Consistency

- **Same model everywhere.** Model version and quantization are fixed per job
  and checked by hash.
- **Same machine class:** On one machine the same binary delivers bit-identical
  vectors (soak test). Whether two machines with the same binary and the same backend
  compute bit-identically is probable, but has yet to be shown in phase 1.
- **Different backends deviate minimally.**
  - AVX2, NEON and Pascal deliver minimally different values. As measured, the
    retrieval quality stays the same: nDCG@10 is 0.8994 on AVX2 and 0.9004 on NEON.
  - Executor and backend are logged per result.
  - Where bit-identical results are needed, exact mode is the candidate. It is
    bit-identical to the reference of the same build. Bit-identity across platforms
    has yet to be measured.
- **Optional:** Have samples computed twice and compared, bit-identical for the same class,
  within tolerance for different ones. This also yields the
  proof across machines as a by-product.

## Security

- **Connection:** TLS for all connections.
- **Executor identity:** Every executor has its own token. Individual machines
  can be blocked at any time.
- **Authorization groups:** Jobs with sensitive data go only to machines of their own group.
- **Data on the executor:** Inputs and results are kept only in memory or
  encrypted in the local cache and are deleted after completion.
- **Models:** Model files come only from the own server, with a hash check.
- **Rights:** The executor runs with restricted rights.

## Layers

The rule from CONCEPT.md §2 applies here too: generic code belongs in the extension, the
binding to Landrix in the consumer.
- **landrixai (generic):**
  - queue, lease and watchdog as a library;
  - the executor loop (claim, heartbeat, result, governor, idle);
  - the idle detection per platform;
  - the executor binary.
  - Working name of the units: `mormot.ai.dist.*`.
- **Consumer (Landrix backend):** It provides:
  - login and rights (who may create jobs, who may manage executors);
  - tenants;
  - storage location of inputs and results (blob storage);
  - importing finished vectors into the vector store.

## Phases

### Phase 1 — Embeddings on the LAN

- Server with queue, lease and REST API.
- Executor on the CPU, idle detection for Windows and Linux, throttling through the
  load governor.
- Only the job type "embed", one model (BGE-M3, Q8_0 GGUF).

**Done when:** All three conditions are met:
- A large embedding job is distributed to several machines.
- A machine switched off in the middle loses no data.
- The result matches a run on a single machine, within tolerance.
  Whether bit-identity is even achievable across machines of the same class or through exact mode
  is measured in this phase.

### Phase 2 — Robustness and convenience

- Model distribution and cache.
- Authorization groups, tokens, block list.
- Status overview: jobs, progress, active machines.
- macOS executor (IOKit `HIDIdleTime`).

### Phase 3 — GPU machines

- The executor uses the engine's CUDA, Metal or Vulkan backend. This requires
  phase 4 of the engine.
- The scheduler prefers fast machines for large packages.

### Phase 4 — LLM jobs

- Job type "generate" for batch completions, e.g. the classification of many texts.
- Assignment by available memory.
- Requires the decoder behind `ILlmClient` (engine phase 2d) and quantization
  (engine phase 3). In FP32, Qwen3-0.6B needs about 2.4 GB.

### Optional later

- Federation across sites (internet instead of LAN).
- Prioritization and quotas per user.

## Start

1. Set up the data model and REST API with mORMot2, at first with a
   dummy executor that only waits and reports back.
2. Test lease expiry and reassignment: deliberately crash the executor.
3. Build in the idle detection for Windows.
4. Hook in the real embedding computation (`TNativeEmbedder`). This works immediately, because
   phase 1 of the engine is done.

The distribution part can thus be developed and tested in parallel to the engine. The
engine roadmap (decoder behind `ILlmClient`, quantization, GPU) is
unaffected.

## Open decisions

1. **Name:** Rechenknecht or another.
2. **Where the server runs:**
   - as its own daemon from the extension;
   - or as part of the Landrix backend, with its login and blob storage.
3. **How inputs and results are transferred:**
   - inline (small, simple);
   - or as a reference into blob storage (large packages, 4 MiB chunks).
4. **Gate of phase 1:** Tolerance across mixed machines, or bit-identical. Bit-identical
   requires that the measurement confirms exact mode across platforms.
   It is slower.
5. **Executor registration:** How the token gets onto a new machine, for example through a
   one-time pairing by code.

## Source

Minions: A Dynamic and Distributed Virtual GPU Cloud Built on Idle Apple Silicon
Devices — Apple Machine Learning Research, October 2026 —
https://machinelearning.apple.com/research/distributed-gpu-cloud
