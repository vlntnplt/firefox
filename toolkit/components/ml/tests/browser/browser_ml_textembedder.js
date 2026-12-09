/* Any copyright is dedicated to the Public Domain.
   http://creativecommons.org/publicdomain/zero/1.0/ */

"use strict";

/* global HWInferenceModel, TextEmbedder */

async function loadEmbedderModel() {
  return HWInferenceModel.load(
    await File.createFromFileName(
      getTestFilePath(TEST_EMBEDDER_DIR + TEST_EMBEDDER_MODEL.file)
    )
  );
}

add_task(async function test_embeddings_match_the_reference() {
  const reference = await fetchTestEmbedderReference();
  const model = await loadEmbedderModel();
  const embedder = await TextEmbedder.create(model, {
    maxTokens: reference.maxTokens,
    numThreads: 2,
  });
  Assert.equal(embedder.dimension, reference.dimension, "Model dimension");

  const { embeddings, resources } = await embedder.embed(
    reference.examples.map(({ text }) => text)
  );
  assertMatchesTestEmbedderReference(embeddings, reference);
  Assert.greater(resources.after.memoryBytes, 0, "The process is sampled");
  Assert.greaterOrEqual(
    resources.after.cpuTimeMs,
    resources.before.cpuTimeMs,
    "Around the call"
  );
  Assert.deepEqual(
    (await embedder.embed([])).embeddings,
    [],
    "No text, no vector"
  );

  const gone = utilityProcessGone(await hwInferencePid());
  embedder.terminate();
  embedder.terminate();
  model.terminate();
  await gone;

  await Assert.rejects(
    embedder.embed(["hello world"]),
    error => error.name === "InvalidStateError",
    "A terminated embedder rejects"
  );
});

add_task(async function test_embedders_share_and_outlive_their_model() {
  const reference = await fetchTestEmbedderReference();
  const texts = reference.examples.map(({ text }) => text);
  const model = await loadEmbedderModel();
  const options = { maxTokens: reference.maxTokens, numThreads: 1 };
  const first = await TextEmbedder.create(model, options);
  const second = await TextEmbedder.create(model, options);
  const pid = await hwInferencePid();

  model.terminate();
  await Assert.rejects(
    TextEmbedder.create(model),
    error => error.name === "InvalidStateError",
    "A terminated model takes no more embedders"
  );

  const [fromFirst, fromSecond] = await Promise.all([
    first.embed(texts),
    second.embed(texts),
  ]);
  assertMatchesTestEmbedderReference(fromFirst.embeddings, reference);
  assertMatchesTestEmbedderReference(fromSecond.embeddings, reference);
  Assert.equal(await hwInferencePid(), pid, "The process is still there");

  const gone = utilityProcessGone(pid);
  first.terminate();
  second.terminate();
  await gone;
});

add_task(async function test_create_rejects_a_bad_thread_count() {
  const model = await loadEmbedderModel();
  await Assert.rejects(
    TextEmbedder.create(model, { numThreads: 100000 }),
    error => error.name === "TypeError",
    "A thread count past llama.cpp's limit is refused"
  );
  const gone = utilityProcessGone(await hwInferencePid());
  model.terminate();
  await gone;
});

add_task(async function test_embed_rejects_when_the_process_goes_away() {
  const model = await loadEmbedderModel();
  const embedder = await TextEmbedder.create(model, { numThreads: 1 });
  const pid = await hwInferencePid();

  const gone = utilityProcessGone(pid);
  // Long enough to still be running when the kill lands.
  const pending = embedder.embed(Array(20000).fill("hello world"));
  Cc["@mozilla.org/processtools-service;1"]
    .getService(Ci.nsIProcessToolsService)
    .kill(pid);
  await Assert.rejects(
    pending,
    error => error.name === "AbortError",
    "A call interrupted by the loss of the process rejects"
  );
  await gone;
  noteIntentionalUtilityCrash(pid);

  await Assert.rejects(
    embedder.embed(["hello world"]),
    error => error.name === "AbortError",
    "So does a call after it"
  );
  await Assert.rejects(
    TextEmbedder.create(model),
    error => error.name === "AbortError",
    "And a new embedder on the lost model"
  );
  embedder.terminate();
  model.terminate();
});
