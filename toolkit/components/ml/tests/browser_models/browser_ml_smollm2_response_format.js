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

const RUNS = 10;
const MAX_TOKENS = 4096;

const CASES = [
  {
    name: "MonitorResult",
    schema: {
      type: "object",
      additionalProperties: false,
      required: ["explanation", "conditionMet"],
      properties: {
        explanation: { type: "string", maxLength: 200 },
        conditionMet: { type: "boolean" },
      },
    },
    system:
      "You check whether a condition is met by the content of a web page. " +
      "Reply with a JSON object with two keys: `explanation`, a string, and " +
      "`conditionMet`, a boolean. Reply with the JSON object only.",
    user:
      "Condition: the concert tickets are on sale.\n" +
      "Page content: Summer Tour 2027. Tickets go on sale on Friday at 10 am. " +
      "Sign up to be notified.",
  },
  {
    name: "SmartFormFillFieldClassification",
    schema: {
      type: "object",
      additionalProperties: false,
      required: ["fields"],
      properties: {
        fields: {
          type: "array",
          maxItems: 3,
          items: {
            type: "object",
            additionalProperties: false,
            required: ["id", "type", "confidence"],
            properties: {
              id: { type: "string", maxLength: 4 },
              type: { type: "string", maxLength: 20 },
              confidence: { type: "string", enum: ["low", "medium", "high"] },
            },
          },
        },
      },
    },
    system:
      "You classify the fields of a web form. Reply with a JSON object with " +
      "one key, `fields`: an array with one object per field, each with the " +
      "keys `id` (the id of the field), `type` (what the field asks for, " +
      "such as `email` or `given-name`) and `confidence` (`low`, `medium` or " +
      "`high`). Reply with the JSON object only.",
    user: JSON.stringify([
      { id: "f1", label: "First name", placeholder: "" },
      { id: "f2", label: "E-mail", placeholder: "you@example.com" },
      { id: "f3", label: "Phone", placeholder: "" },
    ]),
  },
  {
    name: "MemoriesMergeCandidates",
    schema: {
      type: "array",
      maxItems: 2,
      items: {
        type: "object",
        additionalProperties: false,
        required: ["component_statements", "new_reasoning", "new_statement"],
        properties: {
          component_statements: {
            type: "array",
            minItems: 2,
            maxItems: 3,
            items: { type: "string", maxLength: 40 },
          },
          new_reasoning: { type: "string", maxLength: 80 },
          new_statement: { type: "string", maxLength: 80 },
        },
      },
    },
    system:
      "You merge statements about a user that say the same thing. Reply with " +
      "a JSON array with one object per merge, each with the keys " +
      "`component_statements` (an array of the statements merged, at least " +
      "two), `new_reasoning` (a string, why they belong together) and " +
      "`new_statement` (a string, the merged statement). Reply with the JSON " +
      "array only.",
    user:
      "- Likes hiking in the Alps\n" +
      "- Goes hiking in the mountains most weekends\n" +
      "- Works as a nurse\n" +
      "- Is vegetarian",
  },
];

function parseJSON(text) {
  try {
    return JSON.parse(text);
  } catch {
    return undefined;
  }
}

async function sample(engine, testCase, constrained) {
  const validator = new JsonSchema.Validator(testCase.schema);
  const tally = { valid: 0, unparsable: 0, offSchema: 0, truncated: 0 };
  for (let run = 0; run < RUNS; run++) {
    const inferenceParams = {
      samplers: [
        { type: "temperature", temp: 1 },
        { type: "dist", seed: run },
      ],
      max_completion_tokens: MAX_TOKENS,
    };
    if (constrained) {
      inferenceParams.response_format = {
        type: "json_schema",
        json_schema: { name: testCase.name, schema: testCase.schema },
      };
    }
    const { finalOutput, finishReason } = await engine.run({
      args: [
        { role: "system", content: testCase.system },
        { role: "user", content: testCase.user },
      ],
      inferenceParams,
    });
    const document = parseJSON(finalOutput);
    let outcome;
    if (finishReason !== "eos") {
      outcome = "truncated";
    } else if (document === undefined) {
      outcome = "unparsable";
    } else if (!validator.validate(document).valid) {
      outcome = "offSchema";
    } else {
      outcome = "valid";
    }
    tally[outcome]++;
    info(
      `${testCase.name} ${constrained ? "constrained" : "free"} ${run}: ` +
        `${outcome} ${JSON.stringify(finalOutput)}`
    );
  }
  return tally;
}

add_task(async function test_smollm2_response_format() {
  const engine = await createEngine(
    new PipelineOptions({
      engineId: "smollm2-response-format",
      taskName: "text-generation",
      backend: BACKENDS.llamaCpp,
      modelId: "HuggingFaceTB/SmolLM2-360M-Instruct-GGUF",
      modelRevision: "main",
      modelHubUrlTemplate: "{model}/{revision}",
      modelHubRootUrl: "https://model-hub.mozilla.org/",
      modelFile: "smollm2-360m-instruct-q8_0.gguf",
    })
  );
  try {
    const OUTCOMES = ["valid", "unparsable", "offSchema", "truncated"];
    const row = (name, arm, cells) =>
      name.padEnd(34) +
      arm.padEnd(13) +
      cells.map(c => c.padStart(12)).join("");
    const table = [row("schema", "arm", OUTCOMES)];
    const totals = { free: 0, constrained: 0 };
    for (const testCase of CASES) {
      const tallies = {
        free: await sample(engine, testCase, false),
        constrained: await sample(engine, testCase, true),
      };
      for (const [arm, tally] of Object.entries(tallies)) {
        table.push(
          row(
            testCase.name,
            arm,
            OUTCOMES.map(outcome => String(tally[outcome]))
          )
        );
        totals[arm] += tally.valid;
      }
      Assert.equal(
        tallies.constrained.valid,
        RUNS,
        `${testCase.name}: every constrained reply is valid`
      );
    }
    const runs = RUNS * CASES.length;
    info(`response_format on SmolLM2-360M, ${RUNS} replies per schema and arm`);
    table.forEach(line => info(line));
    info(
      `valid replies: ${totals.free} of ${runs} free, ` +
        `${totals.constrained} of ${runs} constrained`
    );
    Assert.greater(
      totals.constrained,
      totals.free,
      "The model follows the schemas more often when constrained"
    );
  } finally {
    await engine.terminate();
    await EngineProcess.destroyMLEngine();
  }
});
