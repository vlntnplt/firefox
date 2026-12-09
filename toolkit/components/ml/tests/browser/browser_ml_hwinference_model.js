/* Any copyright is dedicated to the Public Domain.
   http://creativecommons.org/publicdomain/zero/1.0/ */

"use strict";

/* global HWInferenceModel */

function embedderModelFile() {
  return File.createFromFileName(
    getTestFilePath(TEST_EMBEDDER_DIR + TEST_EMBEDDER_MODEL.file)
  );
}

add_task(async function test_load_and_terminate() {
  const model = await HWInferenceModel.load(await embedderModelFile());
  Assert.greater(model.device.length, 0, "The model names its device");
  Assert.equal(model.deviceKind, "cpu", "And its kind");
  const pid = await hwInferencePid();
  Assert.greater(pid, 0, "The HWInference utility process is running");

  const gone = utilityProcessGone(pid);
  model.terminate();
  model.terminate();
  await gone;
});

add_task(async function test_models_share_the_process() {
  const first = await HWInferenceModel.load(await embedderModelFile());
  const pid = await hwInferencePid();
  const second = await HWInferenceModel.load(await embedderModelFile());
  Assert.equal(await hwInferencePid(), pid, "One process for both models");

  first.terminate();
  // A round trip through the process, which outlives its first model.
  const third = await HWInferenceModel.load(await embedderModelFile());
  Assert.equal(await hwInferencePid(), pid, "The process is still there");

  const gone = utilityProcessGone(pid);
  second.terminate();
  third.terminate();
  await gone;
});

add_task(async function test_load_rejects_what_it_cannot_load() {
  await Assert.rejects(
    HWInferenceModel.load(new Blob(["not a file"])),
    error => error.name === "DataError",
    "A Blob with no file behind it is refused"
  );
  Assert.equal(await hwInferencePid(), 0, "No process was started for it");

  await Assert.rejects(
    HWInferenceModel.load(await embedderModelFile(), {
      placement: { devices: ["no-such-device"] },
    }),
    error => error.name === "NotSupportedError",
    "A placement no device matches fails the load"
  );
  await TestUtils.waitForCondition(
    async () => !(await hwInferencePid()),
    "The process goes with the model that failed to load"
  );
});
