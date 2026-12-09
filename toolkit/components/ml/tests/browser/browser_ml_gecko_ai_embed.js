/* Any copyright is dedicated to the Public Domain.
   http://creativecommons.org/publicdomain/zero/1.0/ */

"use strict";

const { GeckoAIService } = ChromeUtils.importESModule(
  "moz-src:///toolkit/components/ml/GeckoAIService.sys.mjs"
);
const { sinon } = ChromeUtils.importESModule(
  "resource://testing-common/Sinon.sys.mjs"
);

const KEEP_MS = 60_000;

// Takes the test embedder long enough to observe what happens meanwhile.
const LONG_BATCH = Array(20000).fill("hello world");

function measuredEmbed(texts, options = {}) {
  return GeckoAIService.embed(texts, {
    model: TEST_EMBEDDER_MODEL,
    purpose: "test:first",
    ttlMs: KEEP_MS,
    ...options,
  });
}

async function embed(texts, options) {
  return (await measuredEmbed(texts, options)).embeddings;
}

/** Closes every context and waits for the process to go with them. */
async function unload() {
  const gone = utilityProcessGone(await hwInferencePid());
  GeckoAIService._unload();
  await gone;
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
  Assert.equal(GeckoAIService._contexts.size, 1, "One context");
  Assert.equal(GeckoAIService._models.size, 1, "On one model");

  assertMatchesTestEmbedderReference(
    await embed(texts, { maxTokens }),
    reference
  );
  Assert.equal(GeckoAIService._contexts.size, 1, "The context is reused");

  await unload();
  await cleanup();
});

add_task(async function test_embed_reports_what_it_cost() {
  const { cleanup } = await setup();
  const { ModelHub } = ChromeUtils.importESModule(
    "chrome://global/content/ml/ModelHub.sys.mjs"
  );
  const fetched = sinon.spy(ModelHub.prototype, "notifyModelDownloadComplete");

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
    fetched.firstCall.args[0].purpose,
    "test:first",
    "For the purpose that asked first"
  );
  fetched.restore();

  await unload();
  await cleanup();
});

add_task(async function test_warmup_loads_ahead() {
  const { cleanup } = await setup();

  const warm = await GeckoAIService.warmup(TEST_EMBEDDER_MODEL, {
    purpose: "test:first",
    ttlMs: KEEP_MS,
  });
  Assert.greater(warm.load.durationMs, 0, "Warming up loads the model");
  Assert.equal(warm.deviceKind, "cpu", "And says where");
  Assert.equal(GeckoAIService._models.size, 1, "The model is loaded");
  Assert.equal(GeckoAIService._contexts.size, 0, "Without a context");
  const pid = await hwInferencePid();
  Assert.greater(pid, 0, "In the HWInference process");

  Assert.equal(
    (await measuredEmbed(["hello world"])).load,
    null,
    "A call on a warm model loads nothing"
  );
  Assert.equal(
    (await GeckoAIService.warmup(TEST_EMBEDDER_MODEL, { ttlMs: KEEP_MS })).load,
    null,
    "Nor does warming up again"
  );
  const [loaded] = GeckoAIService._models.values();
  Assert.equal(loaded.users, 2, "The warm-up and the context hold the model");

  // The model stays for the warm-up alone, then for its time only.
  await measuredEmbed(["hello world"], { ttlMs: 0 });
  await TestUtils.waitForCondition(
    () => GeckoAIService._contexts.size === 0,
    "The context goes"
  );
  Assert.equal(await hwInferencePid(), pid, "The warm model stays");
  const gone = utilityProcessGone(pid);
  await GeckoAIService.warmup(TEST_EMBEDDER_MODEL, { ttlMs: 0 });
  await gone;
  Assert.equal(GeckoAIService._models.size, 0, "Then goes with its time");

  await cleanup();
});

add_task(async function test_a_failed_load_names_its_step() {
  const { cleanup } = await setup();
  const { MLTelemetry } = ChromeUtils.importESModule(
    "chrome://global/content/ml/MLTelemetry.sys.mjs"
  );

  const error = await GeckoAIService.warmup({
    ...TEST_EMBEDDER_MODEL,
    file: "no-such-file.gguf",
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
  Assert.equal(GeckoAIService._models.size, 0, "Nothing is kept");
  Assert.equal(GeckoAIService._warm.size, 0, "Nor held");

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
  Assert.deepEqual(
    await measuredEmbed([]),
    { embeddings: [], load: null, resources: null, deviceKind: null },
    "No text, no vector"
  );
  Assert.equal(GeckoAIService._contexts.size, 0, "And no context");
  Assert.equal(await hwInferencePid(), 0, "Nor a process");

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
  Assert.equal(GeckoAIService._contexts.size, 2, "One context per purpose");
  const [loaded] = GeckoAIService._models.values();
  Assert.equal(GeckoAIService._models.size, 1, "On one copy of the weights");
  Assert.equal(loaded.users, 2, "That both contexts hold");

  await unload();
  await cleanup();
});

add_task(async function test_a_context_goes_after_its_time_to_live() {
  const { cleanup } = await setup();

  await embed(["hello world"]);
  await embed(["hello world"], { purpose: "test:second" });
  const pid = await hwInferencePid();

  // An earlier call cannot keep the context past a later one.
  await embed(["hello world"], { purpose: "test:second", ttlMs: 0 });
  await TestUtils.waitForCondition(
    () => GeckoAIService._contexts.size === 1,
    "The context goes once its time is up"
  );
  Assert.equal(GeckoAIService._models.size, 1, "The other holds the model");
  Assert.equal(await hwInferencePid(), pid, "And the process");

  const gone = utilityProcessGone(pid);
  await embed(["hello world"], { ttlMs: 0 });
  await gone;
  Assert.equal(GeckoAIService._contexts.size, 0, "No context is left");
  Assert.equal(GeckoAIService._models.size, 0, "The model went with the last");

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

  assertMatchesTestEmbedderReference(
    await embed(texts, { maxTokens }),
    reference
  );
  const newPid = await hwInferencePid();
  Assert.notEqual(newPid, pid, "The model was loaded again in a new process");
  Assert.equal(GeckoAIService._models.size, 1, "Once");

  const interrupted = embed(LONG_BATCH);
  const waiting = embed(texts, { maxTokens });
  await killHWInferenceProcess(newPid);
  Assert.equal(
    (await interrupted).length,
    LONG_BATCH.length,
    "A call the loss interrupted is run again"
  );
  assertMatchesTestEmbedderReference(await waiting, reference);
  Assert.equal(GeckoAIService._models.size, 1, "Both share the new model");

  await unload();
  await cleanup();
});

add_task(async function test_kill_switch_closes_contexts() {
  const { cleanup } = await setup();

  await embed(["hello world"]);
  const gone = utilityProcessGone(await hwInferencePid());
  const interrupted = embed(LONG_BATCH);
  await SpecialPowers.pushPrefEnv({ set: [["browser.ml.enable", false]] });
  Assert.equal(GeckoAIService._contexts.size, 0, "No context is left");
  Assert.equal(GeckoAIService._models.size, 0, "Nor a model");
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
