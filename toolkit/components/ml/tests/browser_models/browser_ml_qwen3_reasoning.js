/* Any copyright is dedicated to the Public Domain.
   https://creativecommons.org/publicdomain/zero/1.0/ */

"use strict";

const { BACKENDS, EngineProcess, PipelineOptions, createEngine } =
  ChromeUtils.importESModule(
    "chrome://global/content/ml/EngineProcess.sys.mjs"
  );
const { JsonSchema } = ChromeUtils.importESModule(
  "resource://gre/modules/JsonSchema.sys.mjs"
);

requestLongerTimeout(10);

const RUNS = 5;
const MAX_TOKENS = 1024;

const CASES = [
  {
    question:
      "Tom has 15 marbles. He gives 6 to Sue and then finds 4 more. How many " +
      "marbles does Tom have?",
    answer: 13,
  },
  {
    question: "What is 17 plus 26, minus 8?",
    answer: 35,
  },
  {
    question:
      "Anna is 4 years older than Ben. Ben is twice as old as Carl. Carl is " +
      "7. How old is Anna?",
    answer: 18,
  },
  {
    question:
      "A shop sells apples at 3 for 2 euros. How many euros do 18 apples cost?",
    answer: 12,
  },
];

const ANSWER_SCHEMA = {
  type: "object",
  additionalProperties: false,
  required: ["answer"],
  properties: { answer: { type: "integer", minimum: 0, maximum: 9999 } },
};

const SYSTEM =
  "Reply with a JSON object with one key, `answer`, an integer. Reply with " +
  "the JSON object only.";

async function ask(engine, testCase, reasoningEffort, seed) {
  return engine.run({
    args: [
      { role: "system", content: SYSTEM },
      { role: "user", content: testCase.question },
    ],
    inferenceParams: {
      samplers: [
        { type: "top-k", topK: 20 },
        { type: "top-p", topP: 0.95 },
        { type: "temperature", temp: 0.6 },
        { type: "dist", seed },
      ],
      max_completion_tokens: MAX_TOKENS,
      reasoning_effort: reasoningEffort,
      response_format: {
        type: "json_schema",
        json_schema: { name: "Answer", schema: ANSWER_SCHEMA },
      },
    },
  });
}

add_task(async function test_qwen3_reasoning_effort() {
  const engine = await createEngine(
    new PipelineOptions({
      engineId: "qwen3-reasoning",
      taskName: "text-generation",
      backend: BACKENDS.llamaCpp,
      modelId: "unsloth/Qwen3-0.6B-GGUF",
      modelRevision: "main",
      modelHubUrlTemplate: "{model}/{revision}",
      modelHubRootUrl: "https://model-hub.mozilla.org/",
      modelFile: "Qwen3-0.6B-Q8_0.gguf",
    })
  );
  try {
    const validator = new JsonSchema.Validator(ANSWER_SCHEMA);
    const row = cells => cells.map(cell => String(cell).padStart(18)).join("");
    const table = [
      row(["reasoning_effort", "correct", "reasoning tokens", "output tokens"]),
    ];
    for (const reasoningEffort of ["none", "high"]) {
      const tally = { correct: 0, reasoningTokens: 0, outputTokens: 0 };
      for (const testCase of CASES) {
        for (let seed = 0; seed < RUNS; seed++) {
          const { finalOutput, finishReason, metrics } = await ask(
            engine,
            testCase,
            reasoningEffort,
            seed
          );
          info(
            `${reasoningEffort} ${testCase.answer} ${seed}: ` +
              `${metrics.reasoningTokens} reasoning tokens of ` +
              `${metrics.outputTokens}, ${finishReason} ` +
              JSON.stringify(finalOutput)
          );

          if (reasoningEffort === "none") {
            Assert.equal(metrics.reasoningTokens, 0, "The model did not think");
          } else {
            Assert.greater(metrics.reasoningTokens, 1, "The model thought");
          }
          Assert.ok(
            !/<\/?think>/.test(finalOutput),
            "The thought stays out of the output"
          );
          if (finishReason === "eos") {
            Assert.ok(
              validator.validate(JSON.parse(finalOutput)).valid,
              "The answer follows the response_format"
            );
            if (JSON.parse(finalOutput).answer === testCase.answer) {
              tally.correct++;
            }
          }
          tally.reasoningTokens += metrics.reasoningTokens;
          tally.outputTokens += metrics.outputTokens;
        }
      }
      const runs = RUNS * CASES.length;
      table.push(
        row([
          reasoningEffort,
          `${tally.correct} of ${runs}`,
          Math.round(tally.reasoningTokens / runs),
          Math.round(tally.outputTokens / runs),
        ])
      );
    }
    info(`reasoning_effort on Qwen3-0.6B, ${RUNS} replies per question`);
    table.forEach(line => info(line));
  } finally {
    await engine.terminate();
    await EngineProcess.destroyMLEngine();
  }
});
