/* Any copyright is dedicated to the Public Domain.
   http://creativecommons.org/publicdomain/zero/1.0/ */

"use strict";

requestLongerTimeout(2);

const { GeckoAIService } = ChromeUtils.importESModule(
  "moz-src:///toolkit/components/ml/GeckoAIService.sys.mjs"
);
const { sinon } = ChromeUtils.importESModule(
  "resource://testing-common/Sinon.sys.mjs"
);

const KEEP_MS = 60_000;

const LONG_BATCH = Array(20000).fill("hello world");

const SPACED_EMBEDS = 5;
const SPACED_EMBEDS_GAP_MS = 300;
// Threads that spin between embeds would burn the whole gap on each of them.
const MAX_CPU_MS_PER_SPACED_EMBED = SPACED_EMBEDS_GAP_MS / 2;

const FEATURE_ID = "simple-text-embedder";

function measuredEmbed(texts, options = {}) {
  return GeckoAIService.embed(texts, {
    model: TEST_EMBEDDER_MODEL,
    purpose: "test:first",
    featureId: FEATURE_ID,
    numThreads: 2,
    ttlMs: KEEP_MS,
    ...options,
  });
}

async function embed(texts, options) {
  return (await measuredEmbed(texts, options)).embeddings;
}

const contexts = () => GeckoAIService.snapshot().contexts;
const models = () => GeckoAIService.snapshot().models;

async function unload() {
  const gone = utilityProcessGone(await hwInferencePid());
  GeckoAIService.unloadForTesting();
  await gone;
}

function events(name) {
  return (Glean.firefoxAiRuntime[name].testGetValue() ?? []).map(
    event => event.extra
  );
}

function only(name) {
  const all = events(name);
  Assert.equal(all.length, 1, `Exactly one ${name} event`);
  return all[0];
}

function killHWInferenceProcess(pid) {
  const gone = utilityProcessGone(pid);
  Cc["@mozilla.org/processtools-service;1"]
    .getService(Ci.nsIProcessToolsService)
    .kill(pid);
  return gone.then(() => noteIntentionalUtilityCrash(pid));
}

add_task(async function test_embed_matches_the_reference() {
  const { cleanup } = await setup();
  const reference = await fetchTestEmbedderReference();
  const texts = reference.examples.map(({ text }) => text);
  const { maxTokens } = reference;

  assertMatchesTestEmbedderReference(
    await embed(texts, { maxTokens }),
    reference
  );
  Assert.equal(contexts().length, 1, "One context");
  Assert.equal(models().length, 1, "On one model");

  assertMatchesTestEmbedderReference(
    await embed(texts, { maxTokens }),
    reference
  );
  Assert.equal(contexts().length, 1, "The context is reused");

  await unload();
  await cleanup();
});

add_task(async function test_embed_reports_what_it_cost() {
  const { cleanup } = await setup();
  const { ModelHub } = ChromeUtils.importESModule(
    "chrome://global/content/ml/ModelHub.sys.mjs"
  );
  const fetched = sinon.spy(ModelHub.prototype, "endDownloadSession");

  const first = await measuredEmbed(["hello world"]);
  Assert.greater(first.load.durationMs, 0, "The call that loads says so");
  Assert.equal(first.deviceKind, "cpu", "And where the model is");
  Assert.greater(
    first.resources.after.memoryBytes,
    0,
    "The process is sampled"
  );
  Assert.greaterOrEqual(
    first.resources.after.cpuTimeMs,
    first.resources.before.cpuTimeMs,
    "Around the embedding"
  );

  const again = await measuredEmbed(["hello world"]);
  Assert.equal(again.load, null, "A loaded model is not loaded again");
  Assert.greater(again.resources.after.memoryBytes, 0, "Every call is sampled");
  const other = await measuredEmbed(["hello world"], {
    purpose: "test:second",
  });
  Assert.equal(other.load, null, "Nor by another purpose");

  Assert.equal(fetched.callCount, 1, "The file is fetched once");
  Assert.equal(
    fetched.firstCall.args[0].featureId,
    FEATURE_ID,
    "For the feature that asked first"
  );
  fetched.restore();

  await unload();
  await cleanup();
});

add_task(async function test_a_failed_load_names_its_step() {
  const { cleanup } = await setup();
  const { MLTelemetry } = ChromeUtils.importESModule(
    "chrome://global/content/ml/MLTelemetry.sys.mjs"
  );

  const error = await measuredEmbed(["hello world"], {
    model: { ...TEST_EMBEDDER_MODEL, file: "no-such-file.gguf" },
    ttlMs: 0,
  }).then(
    () => null,
    e => e
  );
  Assert.ok(error, "A model the hub does not have fails to load");
  Assert.equal(
    MLTelemetry.failedStep(error),
    "model-download",
    "While fetched"
  );
  Assert.equal(models().length, 0, "Nothing is kept");
  Assert.equal(contexts().length, 0, "Nor a context");
  const creation = only("engineCreation");
  Assert.equal(creation.outcome, "error", "The failure is a creation event");
  Assert.equal(creation.failed_step, "model-download", "With its step");
  Assert.equal(events("engineRun").length, 0, "And no run");

  await cleanup();
});

add_task(async function test_a_file_that_is_not_a_model_names_its_step() {
  const { cleanup } = await setup();
  await Assert.rejects(
    measuredEmbed(["hello world"], {
      model: { ...TEST_EMBEDDER_MODEL, file: "test-embedder.reference.json" },
      ttlMs: 0,
    }),
    error => error.name === "DataError",
    "llama.cpp refuses a file that is not a model"
  );
  Assert.equal(models().length, 0, "Nothing is kept");
  Assert.equal(contexts().length, 0, "Nor a context");
  const creation = only("engineCreation");
  Assert.equal(creation.outcome, "error");
  Assert.equal(creation.error, "DataError");
  Assert.equal(creation.failed_step, "model-load");
  Assert.equal(events("engineRun").length, 0, "And no run");

  await cleanup();
}).skip(); // TODO bug 2099421: llama.cpp aborts the process on such a file

add_task(async function test_an_aborted_download_is_not_a_lost_process() {
  const { cleanup } = await setup();
  const hub = sinon
    .stub(MLEngineParent, "createModelHub")
    .rejects(new DOMException("The download was aborted", "AbortError"));
  Services.fog.testResetFOG();

  await Assert.rejects(
    embed(["hello world"], { ttlMs: 0 }),
    error => error.name === "AbortError",
    "The call fails with the error of the download"
  );
  hub.restore();
  Assert.equal(hub.callCount, 1, "The download is not tried again");
  const creation = only("engineCreation");
  Assert.equal(creation.failed_step, "model-download");
  Assert.equal(creation.error, "AbortError");
  Assert.equal(events("engineRun").length, 0, "Nothing ran");
  Assert.equal(contexts().length, 0, "And no context is left");

  await cleanup();
});

add_task(async function test_embed_checks_its_arguments() {
  const { cleanup } = await setup();

  await Assert.rejects(
    embed("hello world"),
    /texts must be strings/,
    "Texts must be an array"
  );
  await Assert.rejects(
    embed(["hello", 1]),
    /texts must be strings/,
    "Of strings"
  );
  await Assert.rejects(
    embed(["hello world"], { purpose: "" }),
    /a purpose is required/,
    "A purpose is required"
  );
  await Assert.rejects(
    embed(["hello world"], { featureId: undefined }),
    /a featureId is required/,
    "So is the feature the call is for"
  );
  await Assert.rejects(
    embed(["hello world"], { numThreads: undefined }),
    /numThreads is required/,
    "And a thread count"
  );
  for (const ttlMs of [-1, GeckoAIService.maxTtlMs + 1, NaN]) {
    await Assert.rejects(
      embed(["hello world"], { ttlMs }),
      /ttlMs is between/,
      `A time to live of ${ttlMs} is refused`
    );
    await Assert.rejects(
      GeckoAIService.ensure(TEST_EMBEDDER_MODEL, {
        featureId: FEATURE_ID,
        ttlMs,
      }),
      /ttlMs is between/,
      "By both verbs"
    );
  }
  await Assert.rejects(
    GeckoAIService.ensure(TEST_EMBEDDER_MODEL, {}),
    /a featureId is required/,
    "Making a model available is for a feature too"
  );
  Assert.equal(contexts().length, 0, "A refused call holds nothing");
  Assert.equal(await hwInferencePid(), 0, "And starts no process");

  await cleanup();
});

add_task(async function test_purposes_have_their_own_context() {
  const { cleanup } = await setup();

  const settled = [];
  const note = name => () => settled.push(name);
  const long = embed(LONG_BATCH).then(note("long"));
  const queued = embed(["a", "b"]).then(note("queued"));
  const other = embed(["a", "b"], { purpose: "test:second" }).then(
    note("other")
  );
  await Promise.all([long, queued, other]);

  Assert.deepEqual(
    settled,
    ["other", "long", "queued"],
    "A purpose runs its calls in order and waits on no other purpose"
  );
  Assert.equal(contexts().length, 2, "One context per purpose");
  Assert.equal(models().length, 1, "On one copy of the weights");

  await unload();
  await cleanup();
});

add_task(async function test_threads_rest_between_embeds() {
  const { cleanup } = await setup();
  const cpuMs = async () =>
    (await getInferenceProcessInfo("hwInference")).cpuTime / 1e6;

  await measuredEmbed(["hello world"], { numThreads: 4 });
  const before = await cpuMs();
  for (let i = 0; i < SPACED_EMBEDS; i++) {
    await measuredEmbed(["hello world"], { numThreads: 4 });
    // eslint-disable-next-line mozilla/no-arbitrary-setTimeout
    await new Promise(resolve => setTimeout(resolve, SPACED_EMBEDS_GAP_MS));
  }
  const perEmbed = ((await cpuMs()) - before) / SPACED_EMBEDS;
  info(`${perEmbed.toFixed(1)} ms of CPU per spaced embed`);
  Assert.less(
    perEmbed,
    MAX_CPU_MS_PER_SPACED_EMBED,
    "The threads rest once an embed is done"
  );

  await unload();
  await cleanup();
});

add_task(async function test_a_context_goes_after_its_time_to_live() {
  const { cleanup } = await setup();
  const clock = useFakeClock();
  await embed(["hello world"]);
  const pid = await hwInferencePid();
  await embed(["hello world"], { purpose: "test:second", ttlMs: 0 });
  clock.tick(0);
  Assert.equal(contexts().length, 1, "The context goes once its time is up");
  Assert.equal(contexts()[0].purpose, "test:first", "The other stays");
  Assert.equal(models().length, 1, "And holds the model");
  Assert.equal(await hwInferencePid(), pid, "And the process");

  await embed(["hello world"], { ttlMs: 0 });
  clock.tick(KEEP_MS - 1);
  Assert.equal(
    contexts().length,
    1,
    "A later call does not shorten the time an earlier call asked for"
  );
  const gone = utilityProcessGone(pid);
  clock.tick(1);
  Assert.equal(contexts().length, 0, "The context goes at the end of it");
  Assert.equal(models().length, 0, "With the model it held");
  await gone;

  clock.restore();
  await cleanup();
});

add_task(async function test_nothing_stays_without_a_time_to_live() {
  const { cleanup } = await setup();
  const clock = useFakeClock();
  await embed(["hello world"], { ttlMs: undefined });
  const gone = utilityProcessGone(await hwInferencePid());
  clock.tick(0);
  Assert.equal(contexts().length, 0, "The context went with the call");
  Assert.equal(models().length, 0, "And the model with it");
  await gone;
  clock.restore();
  await cleanup();
});

add_task(async function test_ensure_makes_a_model_available() {
  const { cleanup } = await setup();
  const created = sinon.spy(
    Cu.getGlobalForObject(GeckoAIService).TextEmbedder,
    "create"
  );
  const { ModelHub } = ChromeUtils.importESModule(
    "chrome://global/content/ml/ModelHub.sys.mjs"
  );
  const fetched = sinon.spy(ModelHub.prototype, "getModelFileAsBlob");
  const clock = useFakeClock();
  const ensure = options =>
    GeckoAIService.ensure(TEST_EMBEDDER_MODEL, {
      featureId: FEATURE_ID,
      ...options,
    });

  Assert.equal((await ensure()).load, null, "Without a time, nothing loads");
  Assert.equal(models().length, 0, "No model is held");
  Assert.equal(await hwInferencePid(), 0, "And no process started");
  Assert.equal(events("engineCreation").length, 0, "Nor a creation recorded");
  Assert.equal(fetched.callCount, 1, "The file is fetched");
  Assert.equal(
    fetched.firstCall.args[0].featureId,
    FEATURE_ID,
    "For the feature that asked"
  );

  const ahead = await ensure({ ttlMs: 500, flowId: "test-ensure" });
  Assert.greater(ahead.load.durationMs, 0, "With a time, the model is loaded");
  Assert.equal(models().length, 1, "The weights are held");
  Assert.equal(contexts().length, 0, "Without a context");
  Assert.equal(created.callCount, 0, "Nor an embedder");
  const pid = await hwInferencePid();
  Assert.greater(pid, 0, "In the HWInference process");
  const creation = only("engineCreation");
  Assert.equal(creation.purpose, FEATURE_ID, "The creation is the feature's");
  Assert.equal(creation.flow_id, "test-ensure", "In the flow of the call");

  Assert.equal((await ensure({ ttlMs: 500 })).load, null, "It stays loaded");
  Assert.equal(
    (await measuredEmbed(["hello world"], { ttlMs: 0 })).load,
    null,
    "A call on a loaded model loads nothing"
  );
  Assert.equal(created.callCount, 1, "And creates its context");
  Assert.equal(events("engineCreation").length, 1, "One creation in all");
  clock.tick(0);
  Assert.equal(contexts().length, 0, "The context goes with its call");
  Assert.equal(models().length, 1, "The model stays for its own time");

  await ensure({ ttlMs: 1 });
  clock.tick(499);
  Assert.equal(
    models().length,
    1,
    "A later call does not shorten the time an earlier call asked for"
  );
  const gone = utilityProcessGone(pid);
  clock.tick(1);
  Assert.equal(models().length, 0, "The model goes after its time");
  await gone;

  clock.restore();
  created.restore();
  fetched.restore();
  await cleanup();
});

add_task(async function test_a_model_goes_with_its_last_use() {
  const { cleanup } = await setup();
  const clock = useFakeClock();
  const ensure = ttlMs =>
    GeckoAIService.ensure(TEST_EMBEDDER_MODEL, {
      featureId: FEATURE_ID,
      ttlMs,
    });

  await ensure(200);
  const pid = await hwInferencePid();
  await embed(["hello world"], { ttlMs: 600 });
  clock.tick(400);
  Assert.equal(contexts().length, 1, "The context is in its time");
  Assert.equal(
    models().length,
    1,
    "And keeps the model past the time ensure() asked for"
  );
  Assert.equal(await hwInferencePid(), pid, "In the same process");

  await ensure(GeckoAIService.maxTtlMs);
  clock.tick(199);
  Assert.equal(contexts().length, 1, "The context is in its time until 600");
  clock.tick(1);
  Assert.equal(contexts().length, 0, "And goes then");
  Assert.equal(models().length, 1, "ensure() keeps the model past the context");
  Assert.equal(await hwInferencePid(), pid, "And the process with it");

  await unload();
  Assert.equal(models().length, 0, "Unloading ends the time ensure() asked");
  clock.restore();
  await cleanup();
});

add_task(async function test_a_call_is_recorded_under_its_feature() {
  const { cleanup } = await setup();
  const first = await measuredEmbed(["hello world", "hello"], {
    flowId: "test-flow",
  });
  const created = only("engineCreation");
  Assert.equal(created.outcome, "success");
  Assert.equal(created.engine_id, undefined, "There is no engine");
  Assert.equal(created.flow_id, "test-flow", "In the flow of the call");
  Assert.equal(created.model_id, TEST_EMBEDDER_MODEL.id);
  Assert.equal(created.backend, "llama.cpp");
  Assert.equal(created.host_process, "hwinference");
  Assert.equal(created.device_kind, "cpu");
  Assert.equal(created.purpose, FEATURE_ID, "The creation is the feature's");
  Assert.equal(
    Number(created.duration),
    Math.round(first.load.durationMs),
    "The creation is the load"
  );

  const run = only("engineRun");
  Assert.equal(run.outcome, "success");
  Assert.equal(run.flow_id, "test-flow");
  Assert.equal(run.purpose, "test:first");
  Assert.equal(run.engine_id, undefined);
  Assert.equal(run.model_id, TEST_EMBEDDER_MODEL.id);
  Assert.equal(run.backend, "llama.cpp");
  Assert.equal(run.host_process, "hwinference");
  Assert.equal(run.device_kind, "cpu");
  Assert.greater(Number(run.input_tokens), 4, "The tokens are counted");
  Assert.equal(run.process_losses, undefined, "The process was not lost");
  Assert.greater(Number(run.memory_bytes), 0, "The process is sampled");
  Assert.greaterOrEqual(Number(run.cpu_milliseconds), 0, "For CPU time too");

  await measuredEmbed(["hello world"], { purpose: "test:second" });
  Assert.equal(
    events("engineCreation").length,
    1,
    "A second purpose loads nothing"
  );
  Assert.deepEqual(
    events("engineRun").map(({ purpose }) => purpose),
    ["test:first", "test:second"],
    "Each call is a run under its purpose"
  );

  await unload();
  await cleanup();
});

add_task(async function test_a_context_that_cannot_be_created_names_its_step() {
  const { cleanup } = await setup();
  await embed(["hello world"]);
  Services.fog.testResetFOG();
  await Assert.rejects(
    embed(["hello world"], { purpose: "test:second", numThreads: 100000 }),
    error => error.name === "TypeError",
    "A thread count llama.cpp cannot take is refused"
  );
  const creation = only("engineCreation");
  Assert.equal(creation.outcome, "error");
  Assert.equal(creation.error, "TypeError");
  Assert.equal(creation.failed_step, "context-create");
  Assert.equal(creation.purpose, FEATURE_ID);
  Assert.equal(events("engineRun").length, 0, "Nothing ran");
  await unload();
  await cleanup();
});

add_task(async function test_a_load_is_recorded_when_its_call_fails() {
  const { cleanup } = await setup();
  Services.fog.testResetFOG();
  await Assert.rejects(
    embed(["hello world"], { numThreads: 100000 }),
    error => error.name === "TypeError",
    "The model loads and its context is refused"
  );
  const [loaded, refused] = events("engineCreation");
  Assert.equal(loaded.outcome, "success", "The load is recorded");
  Assert.greater(Number(loaded.duration), 0);
  Assert.equal(refused.outcome, "error");
  Assert.equal(refused.failed_step, "context-create");

  await embed(["hello world"]);
  Assert.equal(
    events("engineCreation").length,
    2,
    "The next call finds the model loaded"
  );
  await unload();
  await cleanup();
});

add_task(async function test_a_call_can_go_without_a_flow() {
  const { cleanup } = await setup();
  Services.fog.testResetFOG();
  await embed(["hello world"], { flowId: MLTelemetry.NO_FLOW });
  Assert.equal(only("engineCreation").flow_id, undefined);
  Assert.equal(only("engineRun").flow_id, undefined);

  Services.fog.testResetFOG();
  await Assert.rejects(
    embed(["hello world"], {
      purpose: "test:second",
      numThreads: 100000,
      flowId: MLTelemetry.NO_FLOW,
    }),
    error => error.name === "TypeError",
    "The failure keeps its error"
  );
  Assert.equal(only("engineCreation").flow_id, undefined);
  await unload();
  await cleanup();
});

/**
 * One row per way a call fails: what is made to fail, and the events that
 * tell it from the others.
 *
 * @type {Array<{
 *   name: string,
 *   on: "load" | "create" | "embed",
 *   error: string,
 *   event: "engineCreation" | "engineRun",
 *   failedStep?: string,
 *   recordedAs?: string,
 *   processLosses?: string,
 * }>}
 */
const FAILURES = [
  {
    name: "llama.cpp is not available",
    on: "load",
    error: "NotSupportedError",
    event: "engineCreation",
    failedStep: "runtime-load",
  },
  {
    name: "the file is not a model llama.cpp can load",
    on: "load",
    error: "DataError",
    event: "engineCreation",
    failedStep: "model-load",
  },
  {
    name: "the process cannot be started",
    on: "load",
    error: "OperationError",
    event: "engineCreation",
    failedStep: "model-load",
  },
  {
    name: "the process is lost at each load",
    on: "load",
    error: "AbortError",
    event: "engineCreation",
    failedStep: "model-load",
  },
  {
    name: "a context cannot be created",
    on: "create",
    error: "OperationError",
    event: "engineCreation",
    failedStep: "context-create",
  },
  {
    name: "a text cannot be embedded",
    on: "embed",
    error: "DataError",
    event: "engineRun",
  },
  {
    name: "llama.cpp fails the run",
    on: "embed",
    error: "OperationError",
    event: "engineRun",
  },
  {
    name: "the process is lost at each run",
    on: "embed",
    error: "AbortError",
    event: "engineRun",
    recordedAs: "InferenceProcessCrash",
    processLosses: "2",
  },
];

add_task(async function test_each_failure_is_told_apart() {
  const { cleanup } = await setup();
  const { HWInferenceModel, TextEmbedder } =
    Cu.getGlobalForObject(GeckoAIService);
  const targets = {
    load: [HWInferenceModel, "load"],
    create: [TextEmbedder, "create"],
    embed: [TextEmbedder.prototype, "embed"],
  };
  const told = new Set();

  for (const failure of FAILURES) {
    const { name, on, error, event, failedStep, processLosses } = failure;
    const stub = sinon
      .stub(...targets[on])
      .callsFake(() => Promise.reject(new DOMException(name, error)));
    Services.fog.testResetFOG();

    await Assert.rejects(
      embed(["hello world"]),
      e => e.name === error,
      `${name}: the call fails with ${error}`
    );
    stub.restore();

    const other = event === "engineRun" ? "engineCreation" : "engineRun";
    const recordedAs = failure.recordedAs ?? error;
    Assert.deepEqual(
      events(event)
        .filter(e => e.outcome === "error")
        .map(e => [e.failed_step ?? null, e.error, e.process_losses]),
      [[failedStep ?? null, recordedAs, processLosses]],
      `${name}: recorded as ${event}, once for the call`
    );
    Assert.deepEqual(
      events(other).filter(e => e.outcome === "error"),
      [],
      `${name}: and as nothing else`
    );
    told.add([event, failedStep, recordedAs].join());

    const pid = await hwInferencePid();
    GeckoAIService.unloadForTesting();
    if (pid) {
      await utilityProcessGone(pid);
    }
  }

  Assert.equal(told.size, FAILURES.length, "No two failures look the same");
  await cleanup();
});

add_task(async function test_embed_retries_once_after_a_lost_process() {
  const { cleanup } = await setup();
  const reference = await fetchTestEmbedderReference();
  const texts = reference.examples.map(({ text }) => text);
  const { maxTokens } = reference;

  await embed(texts, { maxTokens });
  const pid = await hwInferencePid();
  await killHWInferenceProcess(pid);

  Services.fog.testResetFOG();
  assertMatchesTestEmbedderReference(
    await embed(texts, { maxTokens }),
    reference
  );
  const run = only("engineRun");
  Assert.equal(run.outcome, "success", "The call is one run, as it ended");
  Assert.equal(run.process_losses, "1", "That says it lost the process once");
  const reload = only("engineCreation");
  Assert.equal(reload.outcome, "success", "The reload is a creation");
  Assert.greaterOrEqual(
    Number(run.wall_milliseconds),
    Number(reload.duration),
    "And is part of what the call took"
  );
  const newPid = await hwInferencePid();
  Assert.notEqual(newPid, pid, "The model was loaded again in a new process");
  Assert.equal(models().length, 1, "Once");

  const interrupted = embed(LONG_BATCH);
  const waiting = embed(texts, { maxTokens });
  await killHWInferenceProcess(newPid);
  Assert.equal(
    (await interrupted).length,
    LONG_BATCH.length,
    "A call the loss interrupted is run again"
  );
  assertMatchesTestEmbedderReference(await waiting, reference);
  Assert.equal(models().length, 1, "Both share the new model");

  await unload();
  await cleanup();
});

add_task(async function test_kill_switch_closes_contexts() {
  const { cleanup } = await setup();

  await embed(["hello world"]);
  const gone = utilityProcessGone(await hwInferencePid());
  const interrupted = embed(LONG_BATCH);
  await SpecialPowers.pushPrefEnv({ set: [["browser.ml.enable", false]] });
  Assert.equal(contexts().length, 0, "No context is left");
  Assert.equal(models().length, 0, "Nor a model");
  await Assert.rejects(interrupted, /disabled/, "The call under way is cut");
  await gone;
  await Assert.rejects(
    embed(["hello world"]),
    /disabled/,
    "Nothing runs while the pref is off"
  );
  await SpecialPowers.popPrefEnv();

  Assert.equal((await embed(["hello world"])).length, 1, "Then it runs again");
  await unload();
  await cleanup();
});
