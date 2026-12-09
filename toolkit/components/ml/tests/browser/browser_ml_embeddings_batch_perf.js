/* Any copyright is dedicated to the Public Domain.
http://creativecommons.org/publicdomain/zero/1.0/ */
"use strict";

const perfMetadata = {
  owner: "GenAI Team",
  name: "browser_ml_embeddings_batch_perf.js",
  description:
    "Latency and memory of contextual embeddings over single texts, even batches, and history chunks of real titles and descriptions",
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
        { name: "idle-memory", unit: "MiB", shouldAlert: false },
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
// Lengths in tokens, [CLS] and [SEP] included.
const SINGLE_TEXT_TOKENS = { tiny: 8, short: 24, medium: 64, long: 256 };
// EmbeddingsGenerator.embedMany() truncates at 100 tokens.
const BATCH_TEXT_TOKENS = { tiny: 8, medium: 64, capped: 100 };
// A history sweep embeds what is pending, up to a chunk of 25.
const HISTORY_CHUNK_SIZES = [1, 5, 25];
// Share of the sample entries with a description.
const HISTORY_DESCRIBED_SHARE = 0.24;
const PLACES_SAMPLE_DATA =
  "chrome://mochitests/content/browser/toolkit/components/ml/tests/browser/data/search_history/profile_places.json";
// See MIN_TITLE_LENGTH in PlacesSemanticHistoryManager.sys.mjs.
const MIN_TITLE_LENGTH = 4;

// The llama.cpp job measures the engine EmbeddingsGenerator has behind a pref.
add_setup(async function select_the_pinned_backend() {
  if (Services.env.get("MOZ_ML_BACKENDS") === "llama.cpp") {
    await SpecialPowers.pushPrefEnv({
      set: [["browser.ml.embedGen.useLlamaCpp", true]],
    });
  }
});

/**
 * @param {number} tokens - The length, [CLS] and [SEP] included.
 * @returns {string} A text of that many tokens; "fox" is a single token.
 */
function textOfTokens(tokens) {
  return Array(tokens - 2)
    .fill("fox")
    .join(" ");
}

/**
 * Builds history chunks from the sample profile as the semantic history
 * indexing task does, each from the first run of entries whose share of
 * described entries matches the sample's.
 *
 * @returns {Promise<Record<string, string[]>>} One chunk per size.
 */
async function buildHistoryChunks() {
  const response = await fetch(PLACES_SAMPLE_DATA);
  const entries = (await response.json())
    .filter(
      ({ title, description }) =>
        title != null && (title + (description || "")).length > MIN_TITLE_LENGTH
    )
    .map(({ title, description }) => ({
      content: `${title} ${description || ""}`.trim(),
      described: !!description,
    }));

  const chunks = {};
  for (const size of HISTORY_CHUNK_SIZES) {
    const described = Math.round(size * HISTORY_DESCRIBED_SHARE);
    const start = entries.findIndex(
      (_, i) =>
        i + size <= entries.length &&
        entries.slice(i, i + size).filter(entry => entry.described).length ==
          described
    );
    const chunk = entries.slice(start, start + size).map(e => e.content);
    info(
      `History chunk of ${size}: words per entry ${JSON.stringify(
        chunk.map(content => content.split(/\s+/).length)
      )}`
    );
    chunks[size] = chunk;
  }
  return chunks;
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
    // TEMPORARY, DO NOT LAND: the ONNX and llama.cpp jobs report the same
    // series, for PerfCompare.
    tagBackend: false,
    engines: [{ featureId: "simple-text-embedder", expectedRuns: 1 }],
    measureFirstUse: false,
    coldIterations: 5,
    warmIterations: 10,
    memoryIterations: 3,
    peakMemorySampleIntervalMs: 20,
    idleMemoryIterations: 3,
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
  for (const [name, tokens] of Object.entries(SINGLE_TEXT_TOKENS)) {
    const query = textOfTokens(tokens);
    await runEmbeddingsScenario(
      `EMBEDDINGS-SINGLE-${name}`,
      generator => generator.embed(query, { purpose: "test" }),
      1
    );
  }
});

add_task(async function test_ml_embeddings_batches() {
  for (const [name, tokens] of Object.entries(BATCH_TEXT_TOKENS)) {
    const texts = Array(BATCH_SIZE).fill(textOfTokens(tokens));
    await runEmbeddingsScenario(
      `EMBEDDINGS-BATCH-even-${name}`,
      generator => generator.embedMany(texts, { purpose: "test" }),
      BATCH_SIZE
    );
  }
});

add_task(async function test_ml_embeddings_history_chunks() {
  for (const [size, texts] of Object.entries(await buildHistoryChunks())) {
    await runEmbeddingsScenario(
      `EMBEDDINGS-HISTORY-${size}`,
      generator => generator.embedMany(texts, { purpose: "test" }),
      texts.length
    );
  }
});
