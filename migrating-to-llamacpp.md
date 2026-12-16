# Contextual embeddings on llama.cpp, through `GeckoAIService`

Design for bug 2097843 (meta: bug 2097838). Part 1 is the proposal. Part 2 is for whoever reviews or works on the stack. The patches are written, and run on try on Linux, Windows and macOS.

# Part 1: Proposal

## Summary

- We move the contextual embeddings model (MiniLM) from `onnxruntime` to `llama.cpp`, in the HWInference process, behind a pref that is off by default.
- Features don't change. Everything below `EmbeddingsGenerator` is new.
- Fidelity, memory, cold start and speed are measured for both backends at each step of the stack, in CI and locally (see "Testing", and "Reading the results" in Part 2).
- Clients that can't run llama.cpp keep exactly what they have today.

What I need from reviewers:

1. Agreement on the three design choices of the Proposal section: no `MLEngine` shim, `GeckoAIService`, separate model and context.
2. Agreement on having no fallback to ONNX (see "What changes for users").
3. An answer to the question on Places at the end (Joe or Erik).
4. Agreement on what has to be true before llama.cpp becomes the default (see "Monitoring").

## Context

Firefox features get embeddings through `EmbeddingsGenerator`. It creates an `MLEngine` with backend `best-onnx` and calls `run` on it. The engine lives in the inference process as a `transformers.js` pipeline backed by `onnxruntime`, and stays in an engine cache for `timeoutMS` after its last use. The model is [`Xenova/all-MiniLM-L6-v2`](https://huggingface.co/Xenova/all-MiniLM-L6-v2), except for Places on Linux: native onnxruntime isn't available there, so Places uses static embeddings.

One flaw of this design matters here: the consumer is given back a handle, but the handle doesn't keep the engine alive. `EmbeddingsGenerator` has to check that the engine is still live and reload it itself.

We recently introduced `HWInference`, a utility process for hardware-accelerated compute. It is less bulky than the inference process (it doesn't load a JS engine), and it already hosts `llama.cpp` for text generation. `llama.cpp` can run MiniLM: Joe validated the output fidelity, and preliminary measurements pointed at large memory and cold start gains.

Moving out of the inference process means losing what `MLEngine` provides there, starting with the engine cache. The migration has to bring a replacement.

## Proposal

```
Features (Places, memories, tab grouping)
  |
  v
EmbeddingsGenerator
  |
  |-- today, and when the pref is off or the CPU isn't supported
  |     MLEngine --IPC--> Inference process
  |                         ONNX engine, with its own copy of the model
  |
  `-- pref on
        GeckoAIService --IPC--> HWInference process
                          context "semantic-history:index-history" --.
                          context "semantic-history:embed-query" ----+--> model, loaded once
```

Two words in this diagram come back below:

- A **context** is a llama.cpp `llama_context`: the compute buffers and threads that run texts on a loaded model.
- A **purpose** says what a call is for, e.g. `semantic-history:embed-query`. Callers of `EmbeddingsGenerator` already pass one today, for telemetry.

`EmbeddingsGenerator` uses llama.cpp when `browser.ml.embedGen.useLlamaCpp` is on and the CPU can run it (x86-64 with AVX2, or aarch64). Features keep calling it with the same arguments. The proposal makes three choices.

### 1. No `MLEngine` shim

For text generation, we kept the call sites intact and added `TextGenerationEngine`, which shims the `MLEngine` API on top of the `TextGenerator` WebIDL.

Embeddings don't need that. `EmbeddingsGenerator` already centralizes the call sites, and they make one call and get vectors back. A shim would only emulate an engine lifecycle that no caller uses, so `EmbeddingsGenerator` calls the new API directly.

### 2. `GeckoAIService`

We have to rewrite warm model caching anyway, so I propose we introduce `GeckoAIService`: a JS singleton in the parent process that owns Gecko AI runtime operations. Consumers call two methods:

```js
// Optional: download the model ahead of time, and load it if a TTL is given.
await GeckoAIService.ensure(model, { featureId, ttlMs });

const { embeddings } = await GeckoAIService.embed(texts, {
  model, // { id, revision, file } of a GGUF file on the model hub
  featureId: "simple-text-embedder",
  purpose: "semantic-history:embed-query",
  numThreads: 2,
  ttlMs: 120_000,
});
```

- The caller gets vectors back, not a handle. There is no engine to check and reload.
- The service downloads the file, loads the model, runs the texts and unloads what is no longer used. `ttlMs` replaces `timeoutMS`, up to ten minutes.
- If the HWInference process dies during an `embed` call, the service retries the call once on a new process.
- It records the same `firefox.ai.runtime` events as `MLEngine`. A run is labeled with its `purpose`, so indexing and address bar queries can be told apart in the field. A model load is labeled with the `featureId`.

### 3. Separate model and context

`LlamaBackend`, our llama.cpp glue for text generation, owns two very different objects: a `llama_model`, which holds the weights, and a `llama_context`, which holds the compute buffers for an input. llama.cpp is designed so that one model is shared by several contexts. I propose we make that explicit, all the way up to JS, with two WebIDL interfaces, each over its own IPC protocol:

- `HWInferenceModel` is a GGUF file loaded in the HWInference process.
- `TextEmbedder` is a context opened on a loaded model, with its own threads.

They are two separate handles: closing a model doesn't close its embedders, and the weights stay loaded until the last embedder on them is closed. `GeckoAIService` ties them together and alone decides when each one is closed: a context once its TTL has passed and no call is running on it, a model once no context uses it and no `ensure` TTL is running.

The service keeps one model per file, and one context per `purpose`, model and thread count. Calls with the same purpose run in order, and calls with different purposes run in parallel on the same weights.

A context keeps the working memory of the longest text it has processed until it expires: about 15 MiB after a 100-token text, 38 MiB after 256 tokens and 80 MiB at 512 tokens, the model's limit. `EmbeddingsGenerator.embedMany` cuts texts at 100 tokens, but `EmbeddingsGenerator.embed`, which takes one text, does not cap it. If a caller sends long texts often, we can cap them or give that purpose a shorter TTL.

`LlamaBackend` stays as it is. Moving text generation onto the shared model and the service is the next step after this work.

## What changes for users

- **Who switches.** Desktop clients with the pref on and a supported CPU. The pref is read when a generator is created, and the features in the tree create theirs once, so a client switches at the next startup. Everyone else, Android included, keeps the same backend, the same model and the same stored vectors, with no new download.
- **Downloads.** The GGUF file is downloaded the first time it is needed. The ONNX and static embeddings files stay on disk, so rolling back needs no download.
- **Linux.** The switch also moves Places from static to contextual embeddings, so Linux users get semantic history results built on a better model.
- **Stored vectors.** Places is the only caller that stores vectors on disk. When the model changes, it drops them and re-embeds history in the background, and shows no semantic results until enough entries are back. This happens on Linux when switching and again when rolling back. For Windows and Mac, see the question at the end.
- **No fallback to ONNX.** A failure on llama.cpp is a failed embedding call, and the feature behaves as it does today when embedding fails. We would rather see failures in telemetry and fix them than hide them behind ONNX.
- **Rolling back.** Turning the pref off brings a client back to what it had, at the next startup for the same reason.

## Landing order

The stack lands in this order. Steps 2 to 4 each start with parts that only move shared helpers out of text generation.

| Step | Bug | What lands | Where to look first |
| --- | --- | --- | --- |
| 1 | Bug 2097839 | The fidelity and perf tests, on ONNX only. They are the baseline. | `browser_ml_embeddings_fidelity.js`, `browser_ml_embeddings_batch_perf.js` |
| 2 | Bug 2097841 | Models in HWInference, and the llama.cpp embedder (C++, IPC, WebIDL). | `LlamaModel`, `LlamaEmbedder`, `HWInferenceModel.webidl`, `PHWInferenceModel.ipdl` |
| 3 | Bug 2097842 | Embedders, from JS to the HWInference process (IPC, WebIDL). | `TextEmbedder.webidl`, `PTextEmbedding.ipdl` |
| 4 | Bug 2106166 | `GeckoAIService`. | `GeckoAIService.sys.mjs`, `ModelStore.sys.mjs` |
| 5 | Bug 2106167 | The routing in `EmbeddingsGenerator`, behind the pref. | `EmbeddingsGenerator.sys.mjs` |
| 6 | Bug 2106165 | Embedding threads pinned to the performance cores of hybrid Intel processors, on Linux. Also touches `hal` and the utility process sandbox. | `ThreadPlacement.cpp`, `LinuxHeterogeneousCpuInfo.cpp` |
| 7 | Bug 2106164 | The llamafile matrix multiplication kernels, built into llama.cpp. | `third_party/llama.cpp/moz.build` |

Steps 6 and 7 are the tuning of bug 2097844. They compare both backends at the same thread count, and aim to bring llama.cpp level with ONNX where it is slower, not to make it faster elsewhere.

After the stack, bug 2092232 moves semantic history search to llama.cpp: an experiment turns the pref on for eligible clients only, so that both branches run on comparable machines, and stored history vectors are rebuilt if the question below calls for it.

## Testing

| What we need to show | Test | Where it runs in CI |
| --- | --- | --- |
| The vectors are the same | `browser_ml_embeddings_fidelity.js`: both backends against an fp32 reference | ml-models, `M(bc-ml)` |
| Telemetry is the same | `browser_ml_embeddings_events.js`: both backends run the same calls, events compared field by field | ml-models |
| It isn't slower on the inputs that matter | `browser_ml_embeddings_batch_perf.js` and `browser_urlbar_semantic_history_perf.js`, one task per backend on the same build | perftest |
| The service loads, keeps and unloads what it should, and a crash of the process is survived | `browser_ml_gecko_ai_embed.js`, `browser_ml_model_store.js`, `browser_ml_hwinference_process.js`. Lifetimes are tested on a fake clock | browser-chrome |
| Each kind of failure can be identified in telemetry | `browser_ml_gecko_ai_embed.js`, one test per failure mode | browser-chrome |
| The routing follows the pref, and unsupported CPUs keep ONNX | `browser_ml_embeddings_generator_llama.js`, including on Windows 32-bit | browser-chrome |
| The C++ and IPC layers hold | `browser_ml_hwinference_model.js`, `browser_ml_textembedder.js`, and the `TestLlama*`, `TestTextEmbedding`, `TestHWInferenceModel` and `TestThreadPlacement` gtests | browser-chrome, gtest |
| Text generation is unaffected | Its existing tests | browser-chrome, gtest |

browser-chrome and gtest run on autoland. ml-models and the perftests download real models, and run on mozilla-central at tier 2, on Linux x86-64, macOS aarch64 and Windows x86-64.

## Monitoring

The `firefox.ai.runtime` events carry a `backend` and a `purpose`, so each question can be asked per backend and per feature call.

| What we want to know | Where we look |
| --- | --- |
| Is llama.cpp used, and for what? | `engine_run` with `backend: llama.cpp`, by `purpose` |
| Is it as fast? | `wall_milliseconds` of `engine_run`, per purpose, on both backends |
| Is cold start better? | `duration` of `engine_creation` |
| Does it fail, and at which step? | `outcome`, `error` and `failed_step` of `engine_creation`; `error` of `engine_run` |
| Does the process crash? | `process_losses` of `engine_run` when the call recovered, the error `InferenceProcessCrash` when it didn't, `engine_creation` with `AbortError` when it died during a load, and the crash pings of the utility process |
| Did the new model download? | `model_download` for the GGUF model: outcome, duration, bytes |
| Did history get re-embedded? | The Places metrics: number of entries in the semantic database, chunk time, indexing stopped |

Two limits:

- `cpu_milliseconds` and `memory_bytes` are process-wide. The HWInference process also hosts text generation, and calls on different contexts overlap, so our queries have to take this into account.
- We don't report the memory of each model and context yet, so we can't check in the field that the memory numbers measured in CI hold. This could be added later.

llama.cpp can become the default for eligible clients once the experiment shows no regression in speed or failures, and once we know which callers send long texts. ONNX stays for clients that can't run llama.cpp.

## Question for reviewers

On Windows and Mac, both backends run the same model. Do we let Places re-embed history when switching, or do we treat the vectors as compatible and keep them? (For Joe or Erik.)

## Reference

The details are in two pages that land with the stack in `toolkit/components/ml/docs/`:

- `gecko-ai-service.md`, for a developer who calls the service: a first call, how to choose each option, the errors and what to do about them, and debugging. `gecko-ai-service-telemetry.md` details what each event key measures and where a failure shows up.
- `gecko-ai-service-internals.md`, for us: what every task shares (loading a model, lifetime, a crash of the process, errors), what text embedding brings (its IPC protocol, its thread, context memory, thread pinning), and what adding a task takes.

# Part 2: Review companion

## Try checkpoints

Before landing, `embqa.sh` (DO NOT LAND tooling on the stack) pushes the stack to try at three checkpoints:

| Checkpoint | What runs |
| --- | --- |
| Bug 2106167, the migration | ml-models and perf |
| Bug 2106165, core pinning | ml-models and perf |
| Bug 2106164, the whole stack | ml-models and perf; the tests of the stack on opt, debug, ASan, TSan and test-verify; every build, including gcc, non-unified and the oldest toolchains, with gtest |

ml-models and perf run three times per checkpoint. The llama.cpp and ONNX perf tasks of a push run on the same build, and ONNX is the control between checkpoints.

## Reading the results

- PerfCompare between two checkpoints, for each backend.
- `embperf.py ci <revision>` fetches the perf runs of a push, `embperf.py run` runs the same tests on a local build, and `embperf.py report` puts every machine and both backends in one table.
- The review companion page (`embqa.html`) shows each bug, its revisions and the try pushes of each checkpoint.

## Working with this stack

The landable range ends at bug 2106164. Three DO NOT LAND commits sit on top of it:

- **`MOZ_EMBED_THREADS` and `MOZ_EMBED_CPUS`** override the thread count of a context and the CPUs its threads run on. They are for tuning experiments on a local build.
- **Tooling:** `embperf.py`, `embqa.sh` and `embqa.html`, in `toolkit/components/ml/tests/tools/`.
- **This document.**

Submit only the landable range to Phabricator. Keep the DO NOT LAND commits on top when you rebase.

Try:

- Push with `embqa.sh`. Without `--push` it prints the tasks of each push. `--kinds` and a list of bugs restrict it. After changing a commit, push again the checkpoints at or above it.
- Push plainly and don't add jobs to a push afterwards. `treeherder-cli --add-jobs --times N` schedules the dependencies of the new jobs again for each run, PGO builds included.
- The Linux perftests and ml-models need `--full`, which caps `--rebuild` at 3.
- `MOZ_ML_BACKENDS` picks the backend of a perftest task. The llama.cpp and ONNX tasks of a push share a build.

Builds:

- Local clang builds are unified, and miss what the gcc and non-unified CI builds catch: a missing include, a gcc-only warning. To check each file alone, compile it with the flags from `./mach compileflags <file>` and `-fsyntax-only`.
- llama.cpp runs on x86-64 with AVX2 and on aarch64. Elsewhere, including 32-bit Windows, the tests check the ONNX path instead.
- The greedy-text golden of `browser_ml_native.js` changes with the llama.cpp kernels. With llamafile, x86-64 and aarch64 produce the same text.

Tests:

- Test lifetimes on the fake clock of `head.js` (`useFakeClock()`), never with real timers. Wait for the HWInference process to exit with `utilityProcessGone(pid)`.
- test-verify skips the fidelity and events tests. They download real models, and run in ml-models.
