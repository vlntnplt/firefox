/* Any copyright is dedicated to the Public Domain.
   https://creativecommons.org/publicdomain/zero/1.0/ */

"use strict";

const { EmbeddingsGeneratorFactory } = ChromeUtils.importESModule(
  "chrome://global/content/ml/EmbeddingsGenerator.sys.mjs"
);
const { EngineProcess } = ChromeUtils.importESModule(
  "chrome://global/content/ml/EngineProcess.sys.mjs"
);

// The model download comes first.
requestLongerTimeout(4);

const BATCH_SIZE = 16;

// Mean cosine of the shipped model to its fp32 export, a little under what
// each backend measures.
const MIN_MEAN_COSINE = {
  "best-onnx": 0.985,
};

function cosineSimilarity(a, b) {
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }
  return dot / Math.sqrt(normA * normB);
}

/**
 * Embeds the reference texts and compares each vector with its fp32 one.
 *
 * @param {EmbeddingsGenerator} generator
 * @param {object} reference - The parsed embeddings_reference.json.
 * @returns {Promise<{ mean: number, min: number }>} Cosine to the reference.
 */
async function measureFidelity(generator, reference) {
  const { examples } = reference;
  const rows = [];
  for (let i = 0; i < examples.length; i += BATCH_SIZE) {
    const texts = examples.slice(i, i + BATCH_SIZE).map(({ text }) => text);
    rows.push(...(await generator.embedMany(texts, { purpose: "test" })));
  }
  Assert.equal(rows.length, examples.length, "One vector per text");

  const cosines = examples.map((example, i) => {
    Assert.equal(rows[i].length, reference.dimension, "Model dimension");
    const cosine = cosineSimilarity(rows[i], example.embedding);
    info(
      `${cosine.toFixed(6)} ${example.tokens} tokens ` +
        JSON.stringify(example.text.slice(0, 40))
    );
    return cosine;
  });
  return {
    mean: cosines.reduce((sum, cosine) => sum + cosine, 0) / cosines.length,
    min: Math.min(...cosines),
  };
}

add_task(async function test_embeddings_match_the_fp32_reference() {
  const response = await fetch(
    getRootDirectory(gTestPath) + "data/embeddings_reference.json"
  );
  const reference = await response.json();

  const generator = new EmbeddingsGeneratorFactory().forGeneral();
  registerCleanupFunction(async () => {
    await generator.shutdown();
    await EngineProcess.destroyMLEngine();
  });
  const { backend } = generator.options;
  Assert.equal(generator.embeddingSize, reference.dimension, "Same dimension");

  const { mean, min } = await measureFidelity(generator, reference);
  info(`${backend}: cosine to fp32, mean ${mean} min ${min}`);
  Assert.greaterOrEqual(mean, MIN_MEAN_COSINE[backend], "Mean cosine to fp32");
});
