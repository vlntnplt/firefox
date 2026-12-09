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

// Mean cosine of the shipped model to its fp32 export. The ONNX floor is a
// little under what it measures; llama.cpp must also do no worse than ONNX
// does in the same run.
const MIN_MEAN_COSINE = {
  "best-onnx": 0.985,
  "llama.cpp": 0.999,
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

/**
 * @param {string} backend - The backend the shared generator must resolve to.
 * @returns {Promise<{ mean: number, min: number }>} Cosine to the reference.
 */
async function measureBackend(backend) {
  const response = await fetch(
    getRootDirectory(gTestPath) + "data/embeddings_reference.json"
  );
  const reference = await response.json();

  const generator = new EmbeddingsGeneratorFactory().forGeneral();
  Assert.equal(generator.options.backend, backend, "The backend under test");
  Assert.equal(generator.embeddingSize, reference.dimension, "Same dimension");
  try {
    const fidelity = await measureFidelity(generator, reference);
    info(
      `${backend}: cosine to fp32, mean ${fidelity.mean} min ${fidelity.min}`
    );
    Assert.greaterOrEqual(
      fidelity.mean,
      MIN_MEAN_COSINE[backend],
      "Mean cosine to fp32"
    );
    return fidelity;
  } finally {
    await generator.shutdown();
  }
}

/** @type {{ mean: number, min: number }} */
let onnxFidelity;

add_task(async function test_onnx_matches_the_fp32_reference() {
  onnxFidelity = await measureBackend("best-onnx");
  await EngineProcess.destroyMLEngine();
});

add_task(async function test_llama_cpp_is_no_further_from_fp32_than_onnx() {
  if (
    !Cc["@mozilla.org/ml-utils;1"].getService(Ci.nsIMLUtils).canUseLlamaCpp()
  ) {
    info("llama.cpp does not run on this CPU");
    return;
  }
  await SpecialPowers.pushPrefEnv({
    set: [["browser.ml.embedGen.useLlamaCpp", true]],
  });
  const { mean } = await measureBackend("llama.cpp");
  Assert.greaterOrEqual(mean, onnxFidelity.mean, "No worse than ONNX");
  await SpecialPowers.popPrefEnv();
});
