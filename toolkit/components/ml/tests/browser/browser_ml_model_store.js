/* Any copyright is dedicated to the Public Domain.
   http://creativecommons.org/publicdomain/zero/1.0/ */

"use strict";

const { ModelStore } = ChromeUtils.importESModule(
  "moz-src:///toolkit/components/ml/ModelStore.sys.mjs"
);

const REQUESTER = {
  taskName: "feature-extraction",
  featureId: "simple-text-embedder",
};

function load(model = TEST_EMBEDDER_MODEL) {
  return ModelStore.load(model, REQUESTER);
}

async function unload(model = TEST_EMBEDDER_MODEL) {
  const gone = utilityProcessGone(await hwInferencePid());
  ModelStore.unload(model);
  await gone;
}

add_task(async function test_one_load_per_model_file() {
  const { cleanup } = await setup();

  const [first, second] = await Promise.all([load(), load()]);
  Assert.equal(first.model, second.model, "Both callers got the same model");
  Assert.greater(first.loadMs, 0, "The call that started the load says so");
  Assert.equal(second.loadMs, null, "The other does not");
  Assert.greater(first.model.device.length, 0, "The model is loaded");
  Assert.ok(ModelStore.isLoaded(TEST_EMBEDDER_MODEL), "The store says so");
  Assert.deepEqual(
    ModelStore.snapshot(),
    [{ ...TEST_EMBEDDER_MODEL, deviceKind: "cpu" }],
    "One model"
  );
  const pid = await hwInferencePid();
  Assert.greater(pid, 0, "The HWInference utility process is running");

  const third = await load();
  Assert.equal(third.model, second.model, "A later caller shares it too");
  Assert.equal(third.loadMs, null, "Without a load");
  Assert.equal(await hwInferencePid(), pid, "The process is still there");

  await unload();
  Assert.deepEqual(ModelStore.snapshot(), [], "It stays until it is unloaded");
  Assert.ok(!ModelStore.isLoaded(TEST_EMBEDDER_MODEL), "And then is gone");

  await cleanup();
});

add_task(async function test_a_failed_load_is_not_kept() {
  const { cleanup } = await setup();
  const { MLTelemetry } = ChromeUtils.importESModule(
    "chrome://global/content/ml/MLTelemetry.sys.mjs"
  );

  const error = await load({
    ...TEST_EMBEDDER_MODEL,
    file: "no-such-file.gguf",
  }).then(
    () => null,
    e => e
  );
  Assert.ok(error, "A file the hub does not have fails the load");
  Assert.equal(MLTelemetry.failedStep(error), "model-download", "At its step");
  Assert.deepEqual(ModelStore.snapshot(), [], "Nothing was kept");
  Assert.equal(await hwInferencePid(), 0, "No process was started for it");

  await cleanup();
});

add_task(async function test_the_download_is_attributed_to_the_requester() {
  const { cleanup } = await setup();
  const { sinon } = ChromeUtils.importESModule(
    "resource://testing-common/Sinon.sys.mjs"
  );
  const { ModelHub } = ChromeUtils.importESModule(
    "chrome://global/content/ml/ModelHub.sys.mjs"
  );
  const fetched = sinon.spy(ModelHub.prototype, "endDownloadSession");

  await ModelStore.fetch(TEST_EMBEDDER_MODEL, REQUESTER);
  Assert.equal(fetched.callCount, 1, "The file is fetched once");
  Assert.equal(
    fetched.firstCall.args[0].featureId,
    REQUESTER.featureId,
    "For the feature that asked"
  );
  Assert.deepEqual(ModelStore.snapshot(), [], "A fetch loads nothing");
  Assert.equal(await hwInferencePid(), 0, "And starts no process");

  fetched.restore();
  await cleanup();
});

add_task(async function test_clear_unloads() {
  const { cleanup } = await setup();

  const first = await load();
  const loading = load({ ...TEST_EMBEDDER_MODEL, revision: "other" });
  const gone = utilityProcessGone(await hwInferencePid());
  ModelStore.clear();
  Assert.deepEqual(ModelStore.snapshot(), [], "The models are unloaded");
  await Assert.rejects(loading, /./, "A load under way does not complete");
  await gone;

  const reloaded = await load();
  Assert.notEqual(reloaded.model, first.model, "The model loads again");
  Assert.greater(reloaded.loadMs, 0, "With a load");
  await unload();

  await cleanup();
});

add_task(async function test_an_unload_during_a_load_fails_the_load() {
  const { cleanup } = await setup();

  const loading = load();
  ModelStore.unload(TEST_EMBEDDER_MODEL);
  const error = await loading.then(
    () => null,
    e => e
  );
  Assert.ok(error, "The load does not complete");
  Assert.equal(MLTelemetry.failedStep(error), "model-load", "As a load");
  Assert.deepEqual(ModelStore.snapshot(), [], "Nothing is kept");
  const pid = await hwInferencePid();
  if (pid) {
    await utilityProcessGone(pid);
  }

  await cleanup();
});

add_task(async function test_a_lost_model_is_loaded_again() {
  const { cleanup } = await setup();

  const lost = await load();
  const pid = await hwInferencePid();
  const gone = utilityProcessGone(pid);
  Cc["@mozilla.org/processtools-service;1"]
    .getService(Ci.nsIProcessToolsService)
    .kill(pid);
  await gone;
  noteIntentionalUtilityCrash(pid);

  ModelStore.unload(TEST_EMBEDDER_MODEL, lost.model);
  const fresh = await load();
  Assert.notEqual(fresh.model, lost.model, "The model was loaded again");
  Assert.greater(fresh.loadMs, 0, "With a load");
  Assert.notEqual(await hwInferencePid(), pid, "In a new process");

  ModelStore.unload(TEST_EMBEDDER_MODEL, lost.model);
  Assert.equal(
    ModelStore.snapshot().length,
    1,
    "A second report of the loss leaves its replacement alone"
  );
  await unload();

  await cleanup();
});
