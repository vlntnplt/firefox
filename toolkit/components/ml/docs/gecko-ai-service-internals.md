(gecko-ai-service-internals)=

# GeckoAIService internals

This page is for people who change `GeckoAIService`: to fix it, review a patch to it, or add a task to it. It assumes you know the service from its {doc}`callers' side <gecko-ai-service>` and the {ref}`HWInference process <hwinference-architecture>`.

## Overview

The service is split along one line: what every task needs, and what a single task brings.

Every task needs a model file downloaded, loaded once in the HWInference process, shared, unloaded when unused, and loaded again after a crash. That part knows nothing about any task.

A task brings a *context*: an object opened on a loaded model to run inputs, with its own buffers and threads. Text embedding is the only task today, and its context is a llama.cpp `llama_context`. Several contexts, of one task or of several, share one model.

```{mermaid}
flowchart LR
  subgraph Parent[Parent process]
    S[GeckoAIService] --> MS[ModelStore] --> HM[HWInferenceModel]
    S --> T1["TextEmbedder<br/>purpose A"]
    S --> T2["TextEmbedder<br/>purpose B"]
  end
  subgraph HW[HWInference process]
    LM[("LlamaModel<br/>ref-counted weights,<br/>shared by all tasks")]
    E1["LlamaEmbedder<br/>on its own thread"] --> LM
    E2["LlamaEmbedder<br/>on its own thread"] --> LM
  end
  HM -- PHWInferenceModel --> LM
  T1 -- PTextEmbedding --> E1
  T2 -- PTextEmbedding --> E2
```

Policy lives in one place. `HWInferenceModel` and `TextEmbedder` are handles that do what they are told. Every decision about what to load, how long to keep it and when to retry is made in `GeckoAIService.sys.mjs`.

## Code map

{searchfox}`toolkit/components/ml/GeckoAIService.sys.mjs`
: The public methods (`ensure`, `embed`, `snapshot`), and all the policy: who holds which model (`ModelUse`), contexts and their expiry (`ModelContext`), the retry after a crash, and telemetry (`CallRecorder`).

{searchfox}`toolkit/components/ml/ModelStore.sys.mjs`, {searchfox}`toolkit/components/ml/ModelFetch.sys.mjs`
: One loaded `HWInferenceModel` per model file, and the download of the file from the model hub. Once a model is loaded, the store never unloads it on its own.

{searchfox}`dom/chrome-webidl/HWInferenceModel.webidl`, `toolkit/components/ml/ipc/HWInferenceModel*`, {searchfox}`toolkit/components/ml/ipc/PHWInferenceModel.ipdl`
: The handle on a model loaded in the HWInference process. The comment at the top of the WebIDL file is the error contract that every task interface follows.

`toolkit/components/ml/backends/llama/LlamaModel.*`
: The `llama_model`, reference-counted so that contexts can outlive the handle.

{searchfox}`toolkit/components/ml/ipc/HWInferenceProcess.cpp`
: Launching the process, its restart budget, and its shutdown when idle.

{searchfox}`toolkit/components/ml/ipc/HWInferenceFailure.cpp`
: Turns a backend error into the DOM error name of the contract.

{searchfox}`dom/chrome-webidl/TextEmbedder.webidl`, {searchfox}`toolkit/components/ml/textembedding/`
: The text embedding context: its handle, its top-level protocol, and its thread in the HWInference process.

`toolkit/components/ml/backends/llama/LlamaEmbedder.*`
: The `llama_context` of text embedding: tokenizing, pooling and normalizing.

{searchfox}`toolkit/components/ml/ipc/ThreadPlacement.cpp`
: Which CPUs the threads of a context may run on. Not specific to embedding.

## Invariants

These hold across the code, and a change that breaks one is probably wrong:

- **One load per model file is tracked at a time.** `ModelStore` keys loads by `id/revision/file` and hands the same promise to concurrent callers. An unloaded entry leaves the map at once, so a new call can start a fresh load while the old one finishes and is terminated.
- **A model is unloaded in one place.** `unloadIfUnused` unloads a model when it has no holder left and no `ensure` time running. The only other unloads are `unloadAll`, forgetting a model whose process died, and `ModelStore.load` dropping a load that failed.
- **Handles hold no policy.** Neither WebIDL interface has a timer or a retry. Keep it that way: the service has to see every load and every loss to record them.
- **Weights outlive handles.** `HWInferenceModel.terminate()` releases a handle. The weights stay loaded in the HWInference process until the last context created on them is gone, because each context's child actor holds a reference to the `LlamaModel`.
- **Every consumer actor holds the process.** `HWInferenceModelParent`, `TextEmbeddingParent` and `TextGenerationParent` each hold a keep-alive of the HWInference process, and give it back through `HWInferenceProcess::ReleaseAfterIdleGrace` when destroyed. That is the only source of the idle grace period. The `PHWInference` actor itself holds none.
- **Blocking work never runs on an actor thread.** Model loads run on a background task. Each context runs on a thread of its own.

## Loading a model

```{mermaid}
sequenceDiagram
  box Parent process
    participant MS as ModelStore
    participant HM as HWInferenceModel
    participant MP as HWInferenceModelParent
    participant HP as HWInferenceParent
  end
  box HWInference process
    participant MC as HWInferenceModelChild
  end
  MS->>MS: fetchModelFile: download if not cached
  MS->>HM: load(file-backed Blob)
  HM->>MP: Create(file descriptor)
  Note over MP: takes a keep-alive, which starts the process if needed
  MP->>HP: StartModel
  Note over HP: waits for the process to be ready
  HP->>MC: PHWInferenceModel constructor(file descriptor)
  Note over MC: LlamaModel::Load on a background task
  MC-->>MP: Ready(device), or the error
  MP-->>HM: WhenReady resolves
  HM-->>MS: load() resolves with the HWInferenceModel
```

- `ModelStore.load` gets a file-backed `Blob` from `fetchModelFile`, and `HWInferenceModel.load` turns it into a file descriptor, so the bytes of the model never cross IPC. A `Blob` that isn't backed by a file is rejected with `DataError`.
- `PHWInferenceModel` is managed by `PHWInference`. If the process never comes up, the load fails without reaching the child.

`PHWInferenceModel` carries nothing but `Ready` and `__delete__`. Running a model is the business of the task protocols.

## Lifetime

A model is held by holders, tracked in a `ModelUse` per model file:

- A context holds its model from the start of its first call to its close (`holdModel`, `releaseModel`).
- An `ensure` call holds the model while it loads, then leaves an expiry time in `keptUntil`.

`ModelContext` implements the `ttlMs` of a context. It counts the calls running on it. When the last one ends, it sets a timer for the latest expiry any call asked for, and closes the context when the timer fires. A context whose model failed to load closes immediately, as there is nothing to keep. A context whose creation failed keeps its model until the timer fires, and the next call tries to create it again.

A context goes through these states:

```{mermaid}
stateDiagram-v2
  direction LR
  [*] --> Loading: first call
  Loading --> Running: model held, context created
  Loading --> Waiting: context creation failed
  Loading --> Loading: process lost, call retried once
  Loading --> [*]: model load failed, or process lost twice
  Running --> Waiting: last call ends, timer set
  Waiting --> Running: new call, timer cleared
  Waiting --> [*]: timer fires
  Running --> Loading: process lost, call retried once
  Running --> [*]: process lost twice
```

The context only ends once no call is running on it. A loss always goes back through `Loading`, because closing the context releases its model.

When `browser.ml.enable` becomes `false`, `unloadAll` closes every context, forgets every holder and clears the store.

## Losing the process

When the HWInference process dies, every actor is destroyed, and every pending or later call on a handle rejects with `AbortError`. That name is how `isProcessLost` recognizes a lost process. An `AbortError` tagged with a download step is an aborted download, not a lost process.

On a loss, `ModelContext` closes the context and tells the store to forget the model it had, then runs the call once more: the model is loaded again in a new process and a new context is created. A second loss rejects the call. `ModelStore.unload(model, lost)` only forgets the lost handle, so a model that another call has already loaded again is left alone.

A loss also clears the time an `ensure` asked to keep the model. `ensure` itself is not retried.

The process has a restart budget: after `browser.ml.hwinference.max_restarts` crashes or failed launches in a row, it isn't started again, and loads reject with `OperationError`.

## Errors and failed steps

The HWInference process reports a failure as a `BackendError`. `Failure`, in `HWInferenceFailure.cpp`, maps it, and the failures of the parent side, to a DOM error name:

| Cause | Name |
| --- | --- |
| The process went away | `AbortError` |
| llama.cpp is not available | `NotSupportedError` |
| The file, the model or an input cannot be used | `DataError` |
| The process could not be started, or llama.cpp failed | `OperationError` |

The `failed_step` of an `engine_creation` event is attached to the error where it is caught, with `MLTelemetry.setFailedStep`. `ModelStore` attaches `model-download` when the hub didn't name a step itself, `runtime-load` when the load rejects with `NotSupportedError`, and `model-load` for any other rejection of the load. `GeckoAIService` attaches `context-create` when creating a context rejects. An error without a step happened during the run, and is recorded on `engine_run`.

Each call records its events through one `CallRecorder`. The events and their keys are described for callers under {ref}`telemetry <gecko-ai-service-telemetry>`.

## Text embedding

`embed` keys its contexts by purpose, model file and thread count, in the `embedders` map, and runs `TextEmbedder.embed` on the context through `ModelContext.run`.

### Opening a context

```{mermaid}
sequenceDiagram
  box Parent process
    participant S as GeckoAIService
    participant TE as TextEmbedder
    participant TP as TextEmbeddingParent
    participant HP as HWInferenceParent
  end
  box HWInference process
    participant HC as HWInferenceChild
    participant TC as TextEmbeddingChild
  end
  S->>TE: create(model, { numThreads, purpose })
  TE->>TP: Create
  Note over TP: takes a keep-alive, creates the PTextEmbedding endpoints
  TP->>HP: through the model actor's manager
  HP->>HC: NewTextEmbedding(child endpoint, model actor)
  HC->>TC: bind, with a reference to the LlamaModel
  Note over TC: starts the TextEmbedder thread, creates the LlamaEmbedder on it
  TC-->>TP: Ready(dimension)
  TP-->>TE: WhenReady resolves
  TE-->>S: create() resolves with the TextEmbedder
```

- `TextEmbedder.create` rejects a thread count outside llama.cpp's range with `TypeError`, and a terminated model with `InvalidStateError`. `TextEmbeddingParent::Create` also requires the model actor to be alive and loaded.
- `PTextEmbedding` is a top-level protocol: its child endpoint travels in `PHWInference::NewTextEmbedding`, next to the model actor, so that the child actor can take its reference to that model's `LlamaModel`.

`LlamaEmbedder` pools as the model file says, and uses mean pooling when it says nothing. It rejects a reranker with `DataError`.

### Running texts

`TextEmbedder.embed(texts, maxTokens)` sends `Embed`, and the handler posts the work to the embedder's thread. That thread runs the texts one at a time: each is tokenized, cut at `maxTokens` or the model's limit, evaluated in one batch, and normalized. The thread samples the CPU time and memory of the process before and after, adds the `ML:TextEmbedding` profiler marker, and replies through the actor thread.

- Calls on one embedder run in order because it has a single thread. Two embedders have two threads, and run at the same time on the same `LlamaModel`.
- An embedder that is destroyed stops between two texts, and drops the ones it hasn't run.
- `inputTokens` counts tokens before the cut.

### Memory

The `llama_context` is sized for the longest text it has run, rounded up to a power of two, between 128 tokens and the model's limit. A longer text makes `LlamaEmbedder` replace its context with a larger one. The context never shrinks, so the memory stays until the context is closed.

### Thread placement

The threads of a context get a CPU affinity for the performance cores, when the machine has both performance and other cores, and at least `numThreads` performance cores. Otherwise they are left to the scheduler. It is a preference, not a guarantee.

- The parent process lists the performance cores (`PerformanceCpus`), and the HWInference process decides whether to pin (`CpusToPin`). Both are in `ThreadPlacement.cpp`.
- On Linux, only the cores the process may run on are counted.
- The affinity takes effect on Linux and Windows. llama.cpp ignores it on macOS.
- The `pinned` field of the profiler marker says whether pinning was requested.

## Adding a task

A new task needs:

- A WebIDL handle with a static `create(model, options)` and a `terminate()`. `ModelContext` accepts any such handle.
- A top-level IPC protocol whose child endpoint is sent through `PHWInference` along with the model actor, so that the child actor can take its reference to the `LlamaModel`.
- A parent actor that holds a keep-alive of the process and returns it with `ReleaseAfterIdleGrace`.
- A thread of its own in the HWInference process.
- Failures reported as a `BackendError` and rejected through `Failure`, so that a lost process becomes an `AbortError` and the retry works.
- A method on the service that keys its contexts, tags a failed creation with `context-create`, and records the call with a `CallRecorder`.

The service still assumes text embedding in a few places, which a second task will have to generalize:

- `embedders` is the only map of contexts, and `unloadAll` and `snapshot` only walk it.
- `holdModel` and `ensure` name the task `feature-extraction` to the model hub (`EMBED_TASK_NAME`).
- `CallRecorder.ran` reads a `TextEmbeddingResult`.
- `ModelStore` loads models without a placement, so every model lands on the CPU.
