(gecko-ai-service-embed)=

# Text embedding

```ts
GeckoAIService.embed(texts: string[], options: EmbedOptions): Promise<EmbedResult>
```

Turns each text into an embedding vector, using an embedding model run on llama.cpp.

The vectors are normalized to unit length, so the dot product of two vectors is their cosine similarity. They are pooled the way the model file specifies, or averaged over the tokens (mean pooling) if it specifies nothing.

This page covers what is specific to embedding. Lifetime, `ensure`, errors and telemetry work as for every task of {doc}`gecko-ai-service`.

## Example

```js
const { GeckoAIService } = ChromeUtils.importESModule(
  "moz-src:///toolkit/components/ml/GeckoAIService.sys.mjs"
);

const model = {
  id: "mozilla/all-minilm-l6-v2",
  revision: "v1.0.0",
  file: "all-MiniLM-L6-v2-Q8_0.gguf",
};

const { embeddings } = await GeckoAIService.embed(["a query", "a document"], {
  model,
  featureId: "my-feature",
  purpose: "my-feature:embed-query",
  numThreads: 2,
  ttlMs: 120_000,
});

let similarity = 0;
for (let i = 0; i < embeddings[0].length; i++) {
  similarity += embeddings[0][i] * embeddings[1][i];
}
```

## Arguments

`texts`
: An array of strings. Each one gets its own vector.

`options.model`
: The GGUF file of an embedding model: `{ id, revision, file }` on the model hub. Vectors from different models, or different revisions of a model, cannot be compared with each other.

`options.featureId`
: The name of your feature. See [options every call takes](gecko-ai-service.md#options-every-call-takes).

`options.purpose`
: What the call is for, such as `my-feature:embed-query`. Calls with the same purpose run in order, calls with different purposes run at the same time. See [contexts and purposes](gecko-ai-service.md#contexts-and-purposes).

`options.numThreads`
: How many CPU threads compute the embeddings of this purpose. Required: there is no good default for every feature. `EmbeddingsGenerator` uses 2. Each thread takes a core from the rest of the browser while a call runs, so measure with the {doc}`perf tests <perf>` before raising it.

  ```{note}
  Keep the thread count fixed for a purpose. It identifies the context along with the purpose, so calling one purpose with two counts opens two contexts.
  ```

`options.maxTokens` (optional)
: Each text is cut after this many tokens. The default, `0`, cuts at the model's limit. Longer texts are cut, never refused.

`options.ttlMs` (optional)
: How long to keep the model and the context loaded after the call. See {ref}`lifetime <gecko-ai-service-lifetime>`.

`options.flowId` (optional)
: See [options every call takes](gecko-ai-service.md#options-every-call-takes).

## Returns

An object with:

`embeddings`
: One `Float32Array` per text, in the order of `texts`. Its length is the dimension of the model, 384 for the model in the example.

`load`
: `{ durationMs }` if this call started the load of the model, `null` otherwise.

`resources`
: `{ before, after }`, each `{ cpuTimeMs, memoryBytes }`, measured on the whole HWInference process before and after the run. Other calls may have run at the same time.

`deviceKind`
: Where the model ran. Always `"cpu"` today.

## Errors

On top of the errors of {ref}`every call <gecko-ai-service-errors>`, `embed` rejects with:

- `TypeError`, before anything runs, if `texts` is not an array of strings, if `purpose` is not a non-empty string, or if `numThreads` is not an integer of at least 1. Nothing is recorded.
- `TypeError`, once the model is loaded, if `numThreads` is above llama.cpp's maximum (`GGML_MAX_N_THREADS`). Telemetry records it as a failure of the `context-create` step.
- `DataError` if the model cannot produce embeddings (a reranker, for example), or if a text cannot be embedded.

## Memory

A context keeps the working memory of the longest text it has embedded, until it is unloaded. For the model in the example:

| Longest text so far | Memory of the context |
| --- | --- |
| 100 tokens | about 15 MiB |
| 256 tokens | about 38 MiB |
| 512 tokens, the model's limit | about 80 MiB |

If your texts can be long and their beginning is enough for your feature, set `maxTokens`.

## Threads

On machines that have both performance and efficiency cores, the threads of a context are kept on the performance cores when there are at least `numThreads` of them. This applies on Linux and Windows.

## Profiling

Each successful call adds an `ML:TextEmbedding` marker on the `TextEmbedder` thread of the HWInference process. Its fields are the `purpose`, the number of `texts`, the `inputTokens` before any cut, the number of `threads`, and whether they were `pinned` to the performance cores.
