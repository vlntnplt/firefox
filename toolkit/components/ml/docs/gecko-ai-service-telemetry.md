(gecko-ai-service-telemetry)=

# GeckoAIService telemetry

Calls of {doc}`gecko-ai-service` record the same `firefox.ai.runtime` events as engines created with `createEngine`, with `backend: llama.cpp` and `host_process: hwinference`. There is no engine, so `engine_id` is not set on these events, and `model_id` is the `id` of the model.

| Event | Recorded when | Labeled with |
| --- | --- | --- |
| `engine_run` | A task call returns, or fails after its model and context were ready. | Its `purpose` |
| `engine_creation` | A call loads a model (`outcome: success`), or fails before running (`outcome: error`). | `featureId`, in the `purpose` field |
| `model_download` | A network fetch of the model file ends. | `featureId`, in the `engine_id` field |

To follow a feature in the field, query `engine_run` by purpose.

## What the keys measure

Some keys don't mean quite what their names suggest on these events:

- `wall_milliseconds` runs from the start of the call to its end, minus a model load the call started, which is recorded on `engine_creation`. Everything else counts: waiting behind earlier calls of the same purpose, waiting for a load another call started, opening the context, and reloading after a crash.
- `duration`, on `engine_creation`, is the length of the load, download included. On a failure, it runs from the start of the call to the failure, minus a load the call already recorded.
- `input_tokens` is the number of tokens of the inputs, before any cut.
- `process_losses` counts how many times the call lost the process, and is absent when it lost none.
- `device_kind` is set on successes only.
- `cpu_milliseconds` and `memory_bytes` are measured on the whole HWInference process, which also runs other tasks and other calls.

```{warning}
Don't read `cpu_milliseconds` and `memory_bytes` as the cost of one call.
```

## Where a failure shows up

A call goes through these steps, and the step it failed at decides which event records the failure. Each step before the run is also the `failed_step` of the failure:

```{mermaid}
flowchart LR
  subgraph creation["Fails here: engine_creation, outcome: error"]
    A[model-download] --> B[model-cache] --> C[runtime-load] --> D[model-load] --> E[context-create]
  end
  E --> R[run]
  R -. a failure here .-> X["engine_run, outcome: error"]
```

| `failed_step` | What failed | Usual `error` |
| --- | --- | --- |
| `model-download` | Downloading the model file. A `model_download` event with `outcome: error` is recorded too. | An error of the model hub |
| `model-cache` | Storing or reading back the model file. | An error of the model hub |
| `runtime-load` | Loading llama.cpp. | `NotSupportedError` |
| `model-load` | Loading the model, starting the process, or the process died during the load. | `DataError`, `OperationError`, `AbortError` |
| `context-create` | Opening the context of the task. | `DataError`, `TypeError`, `OperationError`, `AbortError` |

An `AbortError` at `model-load` or `context-create` means the process died, and only shows once the retry lost it too: after two losses for a task call, one for `ensure`.

A failure during the run records an `engine_run` with `outcome: error`. If the process died twice, its `error` is `InferenceProcessCrash` and `process_losses` is `2`. A call that recovered from one crash succeeds with `process_losses: 1`.

A call that loads the model and then fails records both events: the load as a success, then the failure.
