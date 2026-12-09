/* Any copyright is dedicated to the Public Domain.
   http://creativecommons.org/publicdomain/zero/1.0/ */

"use strict";

const { TextEmbeddingEngine } = ChromeUtils.importESModule(
  "moz-src:///toolkit/components/ml/textembedding/TextEmbeddingEngine.sys.mjs"
);
const { GeckoAIService } = ChromeUtils.importESModule(
  "moz-src:///toolkit/components/ml/GeckoAIService.sys.mjs"
);
const { TextGenerationEngine } = ChromeUtils.importESModule(
  "moz-src:///toolkit/components/ml/textgeneration/TextGenerationEngine.sys.mjs"
);

const ENGINE_OPTIONS = {
  featureId: "simple-text-embedder",
  taskName: "feature-extraction",
  backend: "llama.cpp",
  modelId: TEST_EMBEDDER_MODEL.id,
  modelRevision: TEST_EMBEDDER_MODEL.revision,
  modelFile: TEST_EMBEDDER_MODEL.file,
};

const REQUEST_OPTIONS = { pooling: "mean", normalize: true };

function events(name) {
  return Glean.firefoxAiRuntime[name].testGetValue() ?? [];
}

function only(name) {
  const all = events(name);
  Assert.equal(all.length, 1, `Exactly one ${name} event`);
  return all[0].extra;
}

add_task(async function test_llama_cpp_engines_route_by_task() {
  for (const [options, embedding] of [
    [ENGINE_OPTIONS, true],
    [TINYSTORIES_ENGINE_OPTIONS, false],
    [{ ...ENGINE_OPTIONS, backend: "onnx" }, null],
  ]) {
    Assert.equal(
      TextEmbeddingEngine.shouldRoute(options),
      embedding === true,
      `${options.backend} ${options.taskName} and TextEmbeddingEngine`
    );
    Assert.equal(
      TextGenerationEngine.shouldRoute(options),
      embedding === false,
      `${options.backend} ${options.taskName} and TextGenerationEngine`
    );
  }
});

add_task(async function test_engine_embeds_through_the_service() {
  const { cleanup } = await setup();
  const reference = await fetchTestEmbedderReference();

  const engine = await createEngine(ENGINE_OPTIONS);
  Assert.ok(engine instanceof TextEmbeddingEngine, "createEngine routes here");
  Assert.equal(engine.engineStatus, "ready", "The engine is ready");
  Assert.equal(await hwInferencePid(), 0, "And has loaded nothing");
  Assert.equal(events("engineCreation").length, 0, "Nor recorded a creation");

  const rows = await engine.run(
    {
      args: [reference.examples.map(({ text }) => text)],
      options: { ...REQUEST_OPTIONS, max_length: reference.maxTokens },
    },
    { purpose: "test:engine" }
  );
  assertMatchesTestEmbedderReference(rows, reference);
  Assert.greater(rows.resourcesAfter.memory, 0, "The run carries resources");

  // The first run loads the model: that is the creation.
  const created = only("engineCreation");
  Assert.equal(created.outcome, "success");
  Assert.equal(created.engine_id, "simple-text-embedder-engine");
  Assert.equal(created.model_id, TEST_EMBEDDER_MODEL.id);
  Assert.equal(created.backend, "llama.cpp");
  Assert.equal(created.host_process, "hwinference");
  Assert.equal(created.device_kind, "cpu");
  Assert.greater(Number(created.duration), 0, "The load is timed");

  const run = only("engineRun");
  Assert.equal(run.outcome, "success");
  Assert.equal(run.purpose, "test:engine");
  Assert.equal(run.engine_id, "simple-text-embedder-engine");
  Assert.equal(run.model_id, TEST_EMBEDDER_MODEL.id);
  Assert.equal(run.backend, "llama.cpp");
  Assert.equal(run.host_process, "hwinference");
  Assert.equal(run.device_kind, "cpu");
  Assert.greater(Number(run.wall_milliseconds), 0, "The run is timed");
  Assert.greater(Number(run.memory_bytes), 0, "And its process sampled");
  Assert.greaterOrEqual(Number(run.cpu_milliseconds), 0, "For CPU time too");

  // Engines name a model; the service loads it once for all of them.
  const other = await createEngine(ENGINE_OPTIONS);
  const pid = await hwInferencePid();
  await other.run(
    { args: ["hello world"], options: REQUEST_OPTIONS },
    { purpose: "test:other" }
  );
  Assert.equal(await hwInferencePid(), pid, "A second engine shares the model");
  Assert.equal(events("engineCreation").length, 1, "And loads nothing");

  await engine.terminate();
  await other.terminate();
  await utilityProcessGone(pid);
  await cleanup();
});

add_task(async function test_engine_passes_its_threads_to_the_service() {
  const { sinon } = ChromeUtils.importESModule(
    "resource://testing-common/Sinon.sys.mjs"
  );
  const warmupStub = sinon
    .stub(GeckoAIService, "warmup")
    .resolves({ load: null, deviceKind: "cpu" });
  const embedStub = sinon.stub(GeckoAIService, "embed").resolves({
    embeddings: [new Float32Array(1)],
    load: null,
    resources: null,
    deviceKind: "cpu",
  });
  try {
    for (const [numThreads, expected] of [
      [2, 2],
      [undefined, 0],
    ]) {
      const engine = await createEngine({ ...ENGINE_OPTIONS, numThreads });
      await engine.run(
        { args: ["hello world"], options: REQUEST_OPTIONS },
        { purpose: "test:threads" }
      );
      Assert.equal(
        embedStub.lastCall.args[1].numThreads,
        expected,
        `numThreads ${numThreads} reaches the service as ${expected}`
      );
      await engine.terminate();
    }
  } finally {
    embedStub.restore();
    warmupStub.restore();
  }
});

add_task(async function test_warmup_is_the_creation() {
  const { cleanup } = await setup();

  const engine = await createEngine(ENGINE_OPTIONS);
  const load = await engine.warmup();
  Assert.greater(load.durationMs, 0, "Warming up loads the model");
  const pid = await hwInferencePid();
  Assert.greater(pid, 0, "In the HWInference process");
  Assert.equal(
    only("engineCreation").purpose,
    "simple-text-embedder",
    "Under the purpose of the engine"
  );
  Assert.equal(await engine.warmup(), null, "A warm model is not loaded again");
  await engine.run({ args: ["hello world"], options: REQUEST_OPTIONS });
  Assert.equal(events("engineCreation").length, 1, "Nor by a run");

  await engine.terminate();
  GeckoAIService._unload();
  await utilityProcessGone(pid);
  await cleanup();
});

add_task(async function test_creation_needs_a_model_file() {
  const { cleanup } = await setup();

  await Assert.rejects(
    createEngine({ ...ENGINE_OPTIONS, modelFile: undefined }),
    /modelFile/,
    "An engine without a model file is refused"
  );
  Assert.equal(only("engineCreation").outcome, "error");

  await cleanup();
});

add_task(async function test_failed_load_is_a_failed_creation() {
  const { cleanup } = await setup();

  const engine = await createEngine({
    ...ENGINE_OPTIONS,
    modelFile: "no-such-file.gguf",
  });
  await Assert.rejects(
    engine.run({ args: ["hello world"], options: REQUEST_OPTIONS }),
    /./,
    "A model the hub does not have fails the run"
  );
  const created = only("engineCreation");
  Assert.equal(created.outcome, "error");
  Assert.equal(created.failed_step, "model-download");
  Assert.equal(created.purpose, "simple-text-embedder");
  Assert.equal(events("engineRun").length, 0, "No run happened");

  await engine.terminate();
  await cleanup();
});
