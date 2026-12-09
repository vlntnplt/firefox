/* Any copyright is dedicated to the Public Domain.
http://creativecommons.org/publicdomain/zero/1.0/ */
"use strict";

const perfMetadata = {
  owner: "GenAI Team",
  name: "browser_ml_embeddings_batch_perf.js",
  description:
    "Latency and memory of contextual embeddings over single texts and even and uneven batches",
  options: {
    default: {
      perfherder: true,
      // Declared names are substring matchers.
      perfherder_metrics: [
        { name: "engine-creation-time", unit: "ms", shouldAlert: false },
        { name: "engine-run-time", unit: "ms", shouldAlert: false },
        { name: "memory-before-run", unit: "MiB", shouldAlert: false },
        { name: "memory-after-run", unit: "MiB", shouldAlert: false },
        { name: "peak-memory", unit: "MiB", shouldAlert: false },
      ],
      verbose: true,
      ml_services: true,
      manifest: "perftest.toml",
      manifest_flavor: "browser-chrome",
      try_platform: ["linux", "mac", "win"],
    },
  },
};

requestLongerTimeout(20);

const { MLPerfTestUtils } = ChromeUtils.importESModule(
  "resource://testing-common/MLPerfTestUtils.sys.mjs"
);
const { EmbeddingsGeneratorFactory } = ChromeUtils.importESModule(
  "chrome://global/content/ml/EmbeddingsGenerator.sys.mjs"
);

MLPerfTestUtils.init(this);

const BATCH_SIZE = 25;
const SINGLE_TEXT_WORDS = { short: 16, long: 400, "very-long": 1024 };

/**
 * @returns {Record<string, string[]>} One batch of texts per scenario.
 */
function buildScenarios() {
  // "fox" is a single token.
  const words = count => Array(count).fill("fox").join(" ");
  const batchOf = (filler, last) => [
    ...Array(BATCH_SIZE - 1).fill(words(filler)),
    words(last),
  ];
  return {
    "even-short": batchOf(16, 16),
    "even-long": batchOf(400, 400),
    "one-long": batchOf(16, 400),
    "one-very-long": batchOf(16, 1024),
  };
}

/**
 * @param {string} metricPrefix
 * @param {(generator: EmbeddingsGenerator) => Promise<number[][]>} embed
 * @param {number} count - How many embeddings a run returns.
 */
async function runEmbeddingsScenario(metricPrefix, embed, count) {
  let generator;
  await MLPerfTestUtils.runPerfScenario({
    metricPrefix,
    engines: [{ featureId: "simple-text-embedder", expectedRuns: 1 }],
    measureFirstUse: false,
    coldIterations: 5,
    warmIterations: 10,
    memoryIterations: 3,
    peakMemorySampleIntervalMs: 20,
    async scenario({ lifecycle }) {
      if (lifecycle !== "warm") {
        generator = new EmbeddingsGeneratorFactory().forGeneral();
      }
      const embeddings = await embed(generator);
      Assert.equal(embeddings.length, count, "One embedding per text");
      return {};
    },
  });
}

add_task(async function test_ml_embeddings_single() {
  for (const [name, words] of Object.entries(SINGLE_TEXT_WORDS)) {
    const query = Array(words).fill("fox").join(" ");
    await runEmbeddingsScenario(
      `EMBEDDINGS-SINGLE-${name}`,
      generator => generator.embed(query, { purpose: "test" }),
      1
    );
  }
});

add_task(async function test_ml_embeddings_batches() {
  for (const [name, texts] of Object.entries(buildScenarios())) {
    await runEmbeddingsScenario(
      `EMBEDDINGS-BATCH-${name}`,
      generator => generator.embedMany(texts, { purpose: "test" }),
      BATCH_SIZE
    );
  }
});
