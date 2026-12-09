/* Any copyright is dedicated to the Public Domain.
   http://creativecommons.org/publicdomain/zero/1.0/ */

"use strict";

const { GeckoAIService } = ChromeUtils.importESModule(
  "moz-src:///toolkit/components/ml/GeckoAIService.sys.mjs"
);

const TASK = "feature-extraction";

function acquireModel(model = TEST_EMBEDDER_MODEL) {
  return GeckoAIService._acquireModel(model, TASK);
}

add_task(async function test_one_load_per_model_file() {
  const { cleanup } = await setup();

  const [first, second] = await Promise.all([acquireModel(), acquireModel()]);
  Assert.equal(first, second, "Both callers got the same model");
  Assert.equal(first.users, 2, "The model counts its users");
  Assert.equal(GeckoAIService._models.size, 1, "One model is loaded");
  Assert.greater(first.model.device.length, 0, "The model is loaded");
  const pid = await hwInferencePid();
  Assert.greater(pid, 0, "The HWInference utility process is running");

  GeckoAIService._releaseModel(first);
  Assert.equal(GeckoAIService._models.size, 1, "The model has a user left");
  const third = await acquireModel();
  Assert.equal(third, first, "A later caller shares it too");
  Assert.equal(await hwInferencePid(), pid, "The process is still there");

  const gone = utilityProcessGone(pid);
  GeckoAIService._releaseModel(second);
  GeckoAIService._releaseModel(third);
  Assert.equal(GeckoAIService._models.size, 0, "The model went with them");
  await gone;

  await cleanup();
});

add_task(async function test_a_failed_load_is_not_kept() {
  const { cleanup } = await setup();

  await Assert.rejects(
    acquireModel({ ...TEST_EMBEDDER_MODEL, file: "no-such-file.gguf" }),
    /./,
    "A file the hub does not have fails the load"
  );
  Assert.equal(GeckoAIService._models.size, 0, "Nothing was kept");
  Assert.equal(await hwInferencePid(), 0, "No process was started for it");

  await cleanup();
});

add_task(async function test_kill_switch_unloads() {
  const { cleanup } = await setup();

  const loaded = await acquireModel();
  const gone = utilityProcessGone(await hwInferencePid());
  await SpecialPowers.pushPrefEnv({ set: [["browser.ml.enable", false]] });
  Assert.equal(GeckoAIService._models.size, 0, "The model is unloaded");
  await gone;
  await Assert.rejects(
    acquireModel(),
    /disabled/,
    "Nothing loads while the pref is off"
  );
  GeckoAIService._releaseModel(loaded);
  await SpecialPowers.popPrefEnv();

  const reloaded = await acquireModel();
  Assert.notEqual(reloaded, loaded, "The model loads again once enabled");
  const goneAgain = utilityProcessGone(await hwInferencePid());
  GeckoAIService._releaseModel(reloaded);
  await goneAgain;

  await cleanup();
});

add_task(async function test_a_lost_model_is_loaded_again() {
  const { cleanup } = await setup();

  const lost = await acquireModel();
  const pid = await hwInferencePid();
  const gone = utilityProcessGone(pid);
  Cc["@mozilla.org/processtools-service;1"]
    .getService(Ci.nsIProcessToolsService)
    .kill(pid);
  await gone;
  noteIntentionalUtilityCrash(pid);

  GeckoAIService._forgetModel(lost);
  const fresh = await acquireModel();
  Assert.notEqual(fresh, lost, "The model was loaded again");
  const newPid = await hwInferencePid();
  Assert.notEqual(newPid, pid, "In a new process");

  GeckoAIService._releaseModel(lost);
  Assert.equal(
    GeckoAIService._models.get(fresh.key),
    fresh,
    "Releasing the lost model leaves its replacement alone"
  );
  const goneAgain = utilityProcessGone(newPid);
  GeckoAIService._releaseModel(fresh);
  await goneAgain;

  await cleanup();
});
