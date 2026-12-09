/* Any copyright is dedicated to the Public Domain.
   http://creativecommons.org/publicdomain/zero/1.0/ */

"use strict";

const { EMBEDDING_TYPE, EmbeddingsGenerator, EmbeddingsGeneratorFactory } =
  ChromeUtils.importESModule(
    "chrome://global/content/ml/EmbeddingsGenerator.sys.mjs"
  );

const { GeckoAIService } = ChromeUtils.importESModule(
  "moz-src:///toolkit/components/ml/GeckoAIService.sys.mjs"
);

const USE_LLAMA_CPP = { set: [["browser.ml.embedGen.useLlamaCpp", true]] };
const LLAMA_CPP_SUPPORTED = Cc["@mozilla.org/ml-utils;1"]
  .getService(Ci.nsIMLUtils)
  .canUseLlamaCpp();
const NEEDS_LLAMA_CPP = { skip_if: () => !LLAMA_CPP_SUPPORTED };

/**
 * Lets what the generator kept reach the end of its time, and waits for the
 * process to go with it.
 *
 * @param {ReturnType<typeof useFakeClock>} clock
 */
async function expireAll(clock) {
  const gone = utilityProcessGone(await hwInferencePid());
  clock.tick(GeckoAIService.maxTtlMs);
  Assert.deepEqual(
    GeckoAIService.snapshot(),
    { models: [], contexts: [] },
    "Nothing is kept past its time"
  );
  await gone;
}

/** @returns {EmbeddingsGenerator} */
function createLlamaCppGenerator() {
  const embeddingsGenerator = EmbeddingsGenerator.forTest({
    type: EMBEDDING_TYPE.CONTEXTUAL,
  });
  embeddingsGenerator.options = {
    ...embeddingsGenerator.options,
    model: TEST_EMBEDDER_MODEL,
  };
  return embeddingsGenerator;
}

add_task(async function test_llama_cpp_pref_selects_the_backend() {
  await SpecialPowers.pushPrefEnv({
    set: [
      ["browser.ml.embedGen.useLlamaCpp", true],
      ["browser.ml.embedGen.textEmbeddingFeatureModel", "test/model"],
      ["places.semanticHistory.embeddingType", "contextual"],
    ],
  });
  for (const eg of [
    new EmbeddingsGeneratorFactory().forGeneral(),
    new EmbeddingsGeneratorFactory().forPlaces(),
    EmbeddingsGenerator.forTest({ type: EMBEDDING_TYPE.CONTEXTUAL }),
  ]) {
    if (!LLAMA_CPP_SUPPORTED) {
      Assert.equal(
        eg.options.backend,
        "best-onnx",
        "Contextual stays on ONNX where llama.cpp cannot run"
      );
      continue;
    }
    Assert.equal(eg.options.backend, "llama.cpp", "Contextual uses llama.cpp");
    Assert.deepEqual(
      eg.modelContext,
      {
        featureId: "simple-text-embedder",
        embeddingDimension: 384,
        modelId: "mozilla/all-minilm-l6-v2",
      },
      "With the model its file belongs to"
    );
  }
  Assert.equal(
    EmbeddingsGenerator.forTest({ type: EMBEDDING_TYPE.STATIC }).options
      .backend,
    "static-embeddings",
    "Static embeddings stay where they are"
  );
  await SpecialPowers.popPrefEnv();
});

add_task(NEEDS_LLAMA_CPP, async function test_llama_cpp_embeds() {
  const { cleanup } = await setup();
  await SpecialPowers.pushPrefEnv(USE_LLAMA_CPP);
  const clock = useFakeClock();
  const reference = await fetchTestEmbedderReference();
  const examples = reference.examples.filter(
    ({ tokens }) => tokens < reference.maxTokens
  );
  const embeddingsGenerator = createLlamaCppGenerator();

  const rows = await embeddingsGenerator.embedMany(
    examples.map(({ text }) => text),
    { purpose: "test" }
  );
  Assert.ok(rows.every(Array.isArray), "Rows are arrays, as with ONNX");
  assertMatchesTestEmbedderReference(rows, { ...reference, examples });

  const [example] = examples;
  const single = await embeddingsGenerator.embed(example.text, {
    purpose: "test",
  });
  Assert.equal(single.length, 1, "One text gives one row");
  assertMatchesTestEmbedderReference(single, {
    ...reference,
    examples: [example],
  });

  await expireAll(clock);
  clock.restore();
  await SpecialPowers.popPrefEnv();
  await cleanup();
});

add_task(
  NEEDS_LLAMA_CPP,
  async function test_llama_cpp_context_goes_when_idle() {
    const { cleanup } = await setup();
    await SpecialPowers.pushPrefEnv(USE_LLAMA_CPP);
    const clock = useFakeClock();
    const embeddingsGenerator = createLlamaCppGenerator();

    await embeddingsGenerator.embed("before going idle", { purpose: "test" });
    Assert.greater(
      await hwInferencePid(),
      0,
      "The HWInference utility process is running"
    );
    await expireAll(clock);

    const rows = await embeddingsGenerator.embed("after going idle", {
      purpose: "test",
    });
    Assert.equal(rows.length, 1, "The generator still embeds text");
    Assert.equal(
      Glean.firefoxAiRuntime.engineCreation.testGetValue().length,
      2,
      "Each load is a creation: the generator's, then the one after the idle"
    );
    Assert.equal(
      Glean.firefoxAiRuntime.engineRun.testGetValue().length,
      2,
      "Next to the two runs"
    );
    await expireAll(clock);

    await embeddingsGenerator.shutdown();
    Assert.equal(
      (await embeddingsGenerator.embed("after shutdown", { purpose: "test" }))
        .length,
      1,
      "A generator that was shut down still embeds"
    );

    await expireAll(clock);
    clock.restore();
    await SpecialPowers.popPrefEnv();
    await cleanup();
  }
);

add_task(NEEDS_LLAMA_CPP, async function test_llama_cpp_has_no_engine() {
  const { cleanup } = await setup();
  await SpecialPowers.pushPrefEnv(USE_LLAMA_CPP);
  const { sinon } = ChromeUtils.importESModule(
    "resource://testing-common/Sinon.sys.mjs"
  );
  const { TextGenerationEngine } = ChromeUtils.importESModule(
    "moz-src:///toolkit/components/ml/textgeneration/TextGenerationEngine.sys.mjs"
  );
  const clock = useFakeClock();
  const engineCreated = sinon.spy(TextGenerationEngine, "create");

  const embeddingsGenerator = createLlamaCppGenerator();
  await embeddingsGenerator.ensureEngine();
  await embeddingsGenerator.createEngineIfNotPresent();
  Assert.equal(engineCreated.callCount, 0, "Asking for the engine makes none");
  Assert.greater(await hwInferencePid(), 0, "It makes the model available");
  Assert.deepEqual(GeckoAIService.snapshot().contexts, [], "And no context");
  Assert.equal(
    Glean.firefoxAiRuntime.engineCreation.testGetValue().length,
    1,
    "Its load is recorded once"
  );

  await embeddingsGenerator.embed("hello world", { purpose: "test" });
  Assert.equal(
    Glean.firefoxAiRuntime.engineCreation.testGetValue().length,
    1,
    "The run that follows loads nothing"
  );
  await embeddingsGenerator.shutdown();
  Assert.equal(engineCreated.callCount, 0, "Nor does a run or a shutdown");
  engineCreated.restore();

  embeddingsGenerator.options = {
    ...embeddingsGenerator.options,
    model: { ...TEST_EMBEDDER_MODEL, file: "no-such-file.gguf" },
  };
  await Assert.rejects(
    embeddingsGenerator.ensureEngine(),
    /Unable to initialize the ML engine/,
    "A model that cannot be made available fails as an engine does"
  );

  await expireAll(clock);
  clock.restore();
  await SpecialPowers.popPrefEnv();
  await cleanup();
});
