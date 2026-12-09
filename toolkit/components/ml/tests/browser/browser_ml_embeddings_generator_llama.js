/* Any copyright is dedicated to the Public Domain.
   http://creativecommons.org/publicdomain/zero/1.0/ */

"use strict";

// EmbeddingsGenerator on llama.cpp, see browser_ml_embeddings_generator.js for
// what does not depend on the backend.

const { EMBEDDING_TYPE, EmbeddingsGenerator, EmbeddingsGeneratorFactory } =
  ChromeUtils.importESModule(
    "chrome://global/content/ml/EmbeddingsGenerator.sys.mjs"
  );

const USE_LLAMA_CPP = { set: [["browser.ml.embedGen.useLlamaCpp", true]] };

/**
 * Points the llama.cpp engine at the test embedder, see make_test_embedder.py.
 *
 * @returns {EmbeddingsGenerator}
 */
function createLlamaCppGenerator() {
  const embeddingsGenerator = EmbeddingsGenerator.forTest({
    type: EMBEDDING_TYPE.CONTEXTUAL,
  });
  embeddingsGenerator.options = {
    ...embeddingsGenerator.options,
    modelId: TEST_EMBEDDER_MODEL.id,
    modelRevision: TEST_EMBEDDER_MODEL.revision,
    modelFile: TEST_EMBEDDER_MODEL.file,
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
  // forPlaces() picks contextual on every platform, Linux included.
  for (const eg of [
    new EmbeddingsGeneratorFactory().forGeneral(),
    new EmbeddingsGeneratorFactory().forPlaces(),
    EmbeddingsGenerator.forTest({ type: EMBEDDING_TYPE.CONTEXTUAL }),
  ]) {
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

add_task(async function test_llama_cpp_embeds() {
  const { cleanup } = await setup();
  await SpecialPowers.pushPrefEnv(USE_LLAMA_CPP);
  const reference = await fetchTestEmbedderReference();
  // embedMany() cuts at 100 tokens, the reference earlier.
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

  await Assert.rejects(
    embeddingsGenerator.engineRun({ args: ["hello world"] }),
    /mean-pooled and normalized/,
    "Other poolings are refused"
  );

  await utilityProcessGone(await hwInferencePid());
  await SpecialPowers.popPrefEnv();
  await cleanup();
});

/**
 * The llama.cpp context goes after browser.ml.modelCacheTimeout of idle, the
 * process with it, and the generator still embeds afterwards.
 */
add_task(async function test_llama_cpp_context_goes_when_idle() {
  const { cleanup } = await setup();
  await SpecialPowers.pushPrefEnv(USE_LLAMA_CPP);
  const embeddingsGenerator = createLlamaCppGenerator();

  await embeddingsGenerator.embed("before going idle", { purpose: "test" });
  const pid = await hwInferencePid();
  Assert.greater(pid, 0, "The HWInference utility process is running");
  await utilityProcessGone(pid);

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
  await utilityProcessGone(await hwInferencePid());

  await embeddingsGenerator.shutdown();
  await Assert.rejects(
    embeddingsGenerator.engineRun({
      args: ["hello world"],
      options: { pooling: "mean", normalize: true },
    }),
    /engine is closed/,
    "A terminated engine refuses runs"
  );
  Assert.equal(
    (await embeddingsGenerator.embed("after shutdown", { purpose: "test" }))
      .length,
    1,
    "And the generator makes a new one"
  );
  await utilityProcessGone(await hwInferencePid());

  await SpecialPowers.popPrefEnv();
  await cleanup();
});
