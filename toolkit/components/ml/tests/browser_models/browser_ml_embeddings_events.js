/* Any copyright is dedicated to the Public Domain.
   https://creativecommons.org/publicdomain/zero/1.0/ */

"use strict";

const { EmbeddingsGeneratorFactory } = ChromeUtils.importESModule(
  "chrome://global/content/ml/EmbeddingsGenerator.sys.mjs"
);
const { EngineProcess } = ChromeUtils.importESModule(
  "chrome://global/content/ml/EngineProcess.sys.mjs"
);
const { GeckoAIService } = ChromeUtils.importESModule(
  "moz-src:///toolkit/components/ml/GeckoAIService.sys.mjs"
);

requestLongerTimeout(4);

const BACKENDS = ["best-onnx", "llama.cpp"];

const RUN = { purpose: "test:events", flowId: "test-flow" };

// What the two backends may record differently.
const DIFFERENT = [
  "engine_id",
  "backend",
  "host_process",
  "device_kind",
  "model_id",
  "model_revision",
];
const MEASURED = [
  "duration",
  "wall_milliseconds",
  "cpu_milliseconds",
  "memory_bytes",
  "system_memory_mb",
  "files",
  "bytes",
  "failed_files",
];

/**
 * @type {Array<{
 *   name: string,
 *   run: (generator: EmbeddingsGenerator) => Promise<void>,
 * }>}
 */
const SCENARIOS = [
  {
    name: "one text on a new generator",
    run: generator => generator.embed("hello world", RUN),
  },
  {
    name: "a batch, then one text, on a loaded model",
    async run(generator) {
      await generator.embed("hello world", RUN);
      Services.fog.testResetFOG();
      await generator.embedMany(["hello world", "hello", "world"], RUN);
      await generator.embed("hello", { purpose: "test:other" });
    },
  },
  {
    name: "a run after the engine was asked for",
    async run(generator) {
      await generator.ensureEngine();
      await generator.embed("hello world", RUN);
    },
  },
  {
    name: "a model the hub does not have",
    async run(generator) {
      generator.options = {
        ...generator.options,
        modelId: "mozilla/no-such-model",
        model: { ...generator.options.model, id: "mozilla/no-such-model" },
      };
      await Assert.rejects(
        generator.embed("hello world", RUN),
        /./,
        "The run fails"
      );
    },
  },
];

/**
 * @param {string} name
 * @returns {Array<Record<string, string>>}
 */
function recorded(name) {
  return (Glean.firefoxAiRuntime[name].testGetValue() ?? []).map(
    ({ extra }) => {
      const event = { ...extra };
      for (const key of DIFFERENT) {
        delete event[key];
      }
      for (const key of MEASURED) {
        if (key in event) {
          event[key] = "measured";
        }
      }
      if (event.flow_id !== RUN.flowId) {
        event.flow_id = "generated";
      }
      return event;
    }
  );
}

/**
 * @param {Array<Record<string, string>>} events
 * @returns {Array<Record<string, string>>}
 */
function distinct(events) {
  const seen = new Map(
    events.map(event => [JSON.stringify(Object.entries(event).sort()), event])
  );
  return [...seen.values()];
}

/**
 * @param {string} backend
 * @param {(typeof SCENARIOS)[0]} scenario
 */
async function eventsOf(backend, scenario) {
  Services.fog.testResetFOG();
  const generator = new EmbeddingsGeneratorFactory().forGeneral();
  Assert.equal(generator.options.backend, backend, "The backend under test");
  try {
    await scenario.run(generator);
  } finally {
    await generator.shutdown();
    await EngineProcess.destroyMLEngine();
    GeckoAIService.unloadForTesting();
  }
  return {
    // The ONNX model is several files, fetched in more than one round.
    modelDownload: distinct(recorded("modelDownload")),
    engineCreation: recorded("engineCreation"),
    engineRun: recorded("engineRun"),
  };
}

add_task(async function test_both_backends_record_the_same_events() {
  if (
    !Cc["@mozilla.org/ml-utils;1"].getService(Ci.nsIMLUtils).canUseLlamaCpp()
  ) {
    info("llama.cpp does not run on this CPU");
    return;
  }

  for (const scenario of SCENARIOS) {
    const events = {};
    for (const backend of BACKENDS) {
      await SpecialPowers.pushPrefEnv({
        set: [["browser.ml.embedGen.useLlamaCpp", backend === "llama.cpp"]],
      });
      events[backend] = await eventsOf(backend, scenario);
      info(`${scenario.name}, ${backend}: ${JSON.stringify(events[backend])}`);
      await SpecialPowers.popPrefEnv();
    }
    const [onnx, llama] = BACKENDS.map(backend => events[backend]);
    Assert.greater(
      onnx.engineCreation.length + onnx.engineRun.length,
      0,
      `${scenario.name}: events are recorded`
    );
    Assert.deepEqual(llama, onnx, `${scenario.name}: the same on both`);
  }
});
