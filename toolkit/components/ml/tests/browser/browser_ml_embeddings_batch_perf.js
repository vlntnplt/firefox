/* Any copyright is dedicated to the Public Domain.
http://creativecommons.org/publicdomain/zero/1.0/ */
"use strict";

const perfMetadata = {
  owner: "GenAI Team",
  name: "browser_ml_embeddings_batch_perf.js",
  description:
    "Latency and memory of contextual embeddings over single texts, even batches, history chunks of real titles and descriptions, and a query alone and while a history chunk is indexed",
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
        { name: "latency", unit: "ms", shouldAlert: false },
        { name: "cpu-time", unit: "ms", shouldAlert: false },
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
const SINGLE_TEXT_TOKENS = { tiny: 8, short: 24, medium: 64, long: 256 };
const BATCH_TEXT_TOKENS = { tiny: 8, medium: 64, capped: 100 };
const HISTORY_CHUNK_SIZES = [1, 5, 25];
const HISTORY_DESCRIBED_SHARE = 0.24;
const PLACES_SAMPLE_DATA =
  "chrome://mochitests/content/browser/toolkit/components/ml/tests/browser/data/search_history/profile_places.json";
const MIN_TITLE_LENGTH = 4;
const QUERY = "how to bake sourdough bread at home";
const QUERY_PURPOSE = "semantic-history:embed-query";
const INDEX_PURPOSE = "semantic-history:index-history";
const QUERY_ITERATIONS = 30;
const TYPING_GAP_MS = 150;
const INDEXING_HEAD_START_MS = 10;

add_setup(async function select_the_pinned_backend() {
  if (Services.env.get("MOZ_ML_BACKENDS") === "llama.cpp") {
    await SpecialPowers.pushPrefEnv({
      set: [["browser.ml.embedGen.useLlamaCpp", true]],
    });
  }
  const mlUtils = Cc["@mozilla.org/ml-utils;1"].getService(Ci.nsIMLUtils);
  const cpu = await Services.sysinfo.processInfo;
  info(
    `CPU: ${cpu.count} logical, ${cpu.cores} physical, big/medium/little ` +
      `${cpu.pcount}/${cpu.mcount}/${cpu.ecount}, optimal ` +
      `${mlUtils.getOptimalCPUConcurrency()}, MOZ_EMBED_THREADS ` +
      `${Services.env.get("MOZ_EMBED_THREADS") || "unset"}`
  );
});

/**
 * @param {number} tokens
 * @returns {string}
 */
function textOfTokens(tokens) {
  return Array(tokens - 2)
    .fill("fox")
    .join(" ");
}

/** @returns {Promise<Record<string, string[]>>} */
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
 * @param {number} count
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

/** @param {number} ms */
function wait(ms) {
  // eslint-disable-next-line mozilla/no-arbitrary-setTimeout
  return new Promise(resolve => setTimeout(resolve, ms));
}

/**
 * @param {EmbeddingsGenerator} generator
 * @returns {Promise<number>}
 */
async function servingProcessCpuMs(generator) {
  const { cpuTime } = await getInferenceProcessInfo(
    generator.options.backend === "llama.cpp" ? "hwInference" : "inference"
  );
  return cpuTime / 1e6;
}

add_task(async function test_ml_embeddings_query_while_indexing() {
  const chunk = (await buildHistoryChunks())[BATCH_SIZE];
  for (const indexing of [false, true]) {
    let generator;
    await MLPerfTestUtils.runPerfScenario({
      metricPrefix: `EMBEDDINGS-QUERY-${indexing ? "while-indexing" : "alone"}`,
      engines: [
        { featureId: "simple-text-embedder", expectedRuns: indexing ? 2 : 1 },
      ],
      reportEngineRuns: false,
      measureFirstUse: false,
      coldIterations: 0,
      warmIterations: QUERY_ITERATIONS,
      memoryIterations: 0,
      async scenario({ lifecycle }) {
        if (lifecycle !== "warm") {
          generator = new EmbeddingsGeneratorFactory().forGeneral();
        }
        const measurements = {};
        let indexed = false;
        let chunkIndexed;
        if (indexing) {
          const start = ChromeUtils.now();
          chunkIndexed = generator
            .embedMany(chunk, { purpose: INDEX_PURPOSE })
            .then(() => {
              indexed = true;
              measurements["chunk-latency"] = ChromeUtils.now() - start;
            });
          await wait(INDEXING_HEAD_START_MS);
          Assert.ok(!indexed, "The query starts while the chunk is indexed");
        }
        const cpuBefore = indexing ? 0 : await servingProcessCpuMs(generator);
        const start = ChromeUtils.now();
        await generator.embed(QUERY, { purpose: QUERY_PURPOSE });
        measurements.latency = ChromeUtils.now() - start;
        await chunkIndexed;
        await wait(TYPING_GAP_MS);
        if (!indexing) {
          measurements["cpu-time"] =
            (await servingProcessCpuMs(generator)) - cpuBefore;
        }
        return measurements;
      },
    });
  }
});
