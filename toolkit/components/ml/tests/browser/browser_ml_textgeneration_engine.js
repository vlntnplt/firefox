/* Any copyright is dedicated to the Public Domain.
   http://creativecommons.org/publicdomain/zero/1.0/ */

"use strict";

const { sinon } = ChromeUtils.importESModule(
  "resource://testing-common/Sinon.sys.mjs"
);

const { Progress } = ChromeUtils.importESModule(
  "chrome://global/content/ml/Utils.sys.mjs"
);

const { JsonSchema } = ChromeUtils.importESModule(
  "resource://gre/modules/JsonSchema.sys.mjs"
);

add_task(async function test_engine_download_notifications() {
  const { cleanup } = await setup();
  const sandbox = sinon.createSandbox();
  const sentinel = new Error("stop after download");
  mockModelHubModel(sandbox, {
    id: "https://example.com/model.gguf",
    model: TINYSTORIES_ENGINE_OPTIONS.modelId,
    error: sentinel,
  });

  const notifications = [];
  try {
    await Assert.rejects(
      createEngine(
        { ...TINYSTORIES_ENGINE_OPTIONS, engineId: "hwi-wiring-notifications" },
        data => notifications.push(data)
      ),
      error => error === sentinel,
      "Engine creation surfaces the download failure"
    );

    Assert.equal(
      notifications.length,
      3,
      "Every hub progress payload reached the notifications callback"
    );
    for (const notification of notifications) {
      Assert.equal(
        notification.type,
        Progress.ProgressType.DOWNLOAD,
        "The payload carries the download progress type"
      );
    }
    const [initiate, inProgress, done] = notifications;
    Assert.equal(initiate.statusText, Progress.ProgressStatusText.INITIATE);
    Assert.equal(
      inProgress.statusText,
      Progress.ProgressStatusText.IN_PROGRESS
    );
    Assert.equal(inProgress.totalLoaded, 256);
    Assert.equal(inProgress.total, 1024);
    Assert.equal(
      Math.round((100 * inProgress.totalLoaded) / inProgress.total),
      25,
      "The LinkPreviewModel.onDownload percentage math works on the payload"
    );
    Assert.equal(
      done.statusText,
      Progress.ProgressStatusText.DONE,
      "The terminal payload carries the DONE status LinkPreviewModel keys on"
    );
    Assert.equal(done.totalLoaded, 1024);
  } finally {
    sandbox.restore();
    await cleanup();
  }
});

add_task(async function test_engine_abort_signal() {
  const { cleanup } = await setup();
  const sandbox = sinon.createSandbox();
  const hubStub = sandbox.stub(ModelHub.prototype, "getModelDataAsFile");
  try {
    const preAborted = new AbortController();
    preAborted.abort();
    await Assert.rejects(
      createEngine(
        { ...TINYSTORIES_ENGINE_OPTIONS, engineId: "hwi-wiring-abort" },
        null,
        preAborted.signal
      ),
      error => error.name === "AbortError",
      "An already-aborted signal rejects engine creation"
    );
    Assert.equal(
      hubStub.callCount,
      0,
      "No download is attempted for an aborted signal"
    );

    const sentinel = new Error("stop after download");
    let receivedSignal = null;
    hubStub.callsFake(async function ({ abortSignal }) {
      receivedSignal = abortSignal;
      throw sentinel;
    });
    const live = new AbortController();
    await Assert.rejects(
      createEngine(
        { ...TINYSTORIES_ENGINE_OPTIONS, engineId: "hwi-wiring-abort-live" },
        null,
        live.signal
      ),
      error => error === sentinel,
      "Engine creation surfaces the download failure"
    );
    Assert.equal(
      receivedSignal,
      live.signal,
      "The caller's abort signal is the one handed to the model download"
    );
  } finally {
    sandbox.restore();
    await cleanup();
  }
});

add_task(async function test_engine_device() {
  const { cleanup } = await setup();
  let engine;
  try {
    // Falls back to the CPU on a machine with no accelerator.
    engine = await createEngine({
      ...TINYSTORIES_ENGINE_OPTIONS,
      engineId: "hwi-device-gpu",
      device: { kinds: ["gpu", "cpu"] },
    });
    const text = await collectGeneratedText(
      engine.runWithGenerator({
        prompt: TINYSTORIES_STORYTELLER_PROMPT,
        nPredict: 4,
        samplers: TINYSTORIES_GREEDY_SAMPLERS,
      })
    );
    Assert.greater(text.length, 0, "A GPU-first placement generates");

    await Assert.rejects(
      createEngine({
        ...TINYSTORIES_ENGINE_OPTIONS,
        engineId: "hwi-device-none",
        device: { devices: ["no-such-device"] },
      }),
      /no device matches/,
      "A placement no device matches rejects"
    );
  } finally {
    await engine?.terminate();
    await cleanup();
  }
});

add_task(async function test_engine_chat_completion_request() {
  const { cleanup } = await setup();
  let engine;
  try {
    engine = await createEngine({
      ...TINYSTORIES_ENGINE_OPTIONS,
      engineId: "hwi-chat-completion",
    });

    const result = await engine.run({
      args: TINYSTORIES_STORYTELLER_PROMPT,
      token: "unused",
      chatId: "unused",
      inferenceParams: { temperature: 0, max_completion_tokens: 4 },
    });
    Assert.greater(result.finalOutput.length, 0, "A completion run generates");
    Assert.lessOrEqual(
      result.metrics.outputTokens,
      4,
      "max_completion_tokens bounds the output"
    );
    Assert.equal(
      result.finishReason,
      "length",
      "A run that hits its budget says so"
    );

    const text = await collectGeneratedText(
      engine.runWithGenerator({
        args: TINYSTORIES_STORYTELLER_PROMPT,
        streamOptions: { enabled: true },
        inferenceParams: {
          temperature: 0.7,
          top_p: 0.9,
          max_tokens: 4,
        },
      })
    );
    Assert.greater(text.length, 0, "A streamed completion run yields text");

    const greedy = await engine.run({
      args: TINYSTORIES_STORYTELLER_PROMPT,
      inferenceParams: { temperature: 0, max_completion_tokens: 8 },
    });
    const chained = await engine.run({
      args: TINYSTORIES_STORYTELLER_PROMPT,
      inferenceParams: {
        samplers: TINYSTORIES_GREEDY_SAMPLERS,
        max_completion_tokens: 8,
      },
    });
    Assert.equal(
      chained.finalOutput,
      greedy.finalOutput,
      "A samplers chain in the parameters drives the run"
    );
    const adjusted = await engine.run({
      args: TINYSTORIES_STORYTELLER_PROMPT,
      inferenceParams: {
        samplers: [{ type: "temperature", temp: 1 }, { type: "dist" }],
        temperature: 0,
        max_completion_tokens: 8,
      },
    });
    Assert.equal(
      adjusted.finalOutput,
      greedy.finalOutput,
      "temperature adjusts the chain"
    );

    await Assert.rejects(
      engine.run({
        args: TINYSTORIES_STORYTELLER_PROMPT,
        tools: [{ type: "function", function: { name: "search" } }],
      }),
      /tools are not supported/,
      "A request with tools rejects"
    );
    await Assert.rejects(
      engine.run({
        args: [
          { role: "assistant", content: "", tool_calls: [{ id: "call" }] },
        ],
      }),
      /tool calls are not supported/,
      "A message with tool calls rejects"
    );
    await Assert.rejects(
      engine.run({ args: [{ role: "tool", content: "result" }] }),
      /unsupported message role "tool"/,
      "A tool role rejects"
    );
    await Assert.rejects(
      engine.run({ args: [{ role: "user", content: [{ type: "text" }] }] }),
      /content must be a string/,
      "Non-string content rejects"
    );

    const controller = new AbortController();
    const cancel = sinon.spy(engine, "cancel");
    const aborted = engine.run(
      { args: TINYSTORIES_STORYTELLER_PROMPT },
      { signal: controller.signal }
    );
    controller.abort();
    await Assert.rejects(
      aborted,
      error => error.name === "AbortError",
      "An aborted run rejects with the signal's reason"
    );
    Assert.ok(cancel.calledOnce, "The abort stops the generation");
    await Assert.rejects(
      engine.run(
        { args: TINYSTORIES_STORYTELLER_PROMPT },
        { signal: controller.signal }
      ),
      error => error.name === "AbortError",
      "An aborted signal rejects before generating"
    );
    Assert.ok(cancel.calledOnce, "No generation started");
    cancel.restore();

    const after = await engine.run({
      prompt: TINYSTORIES_STORYTELLER_PROMPT,
      nPredict: 4,
      samplers: TINYSTORIES_GREEDY_SAMPLERS,
    });
    Assert.greater(
      after.finalOutput.length,
      0,
      "The llama request shape still runs after rejected requests"
    );
  } finally {
    await engine?.terminate();
    await cleanup();
  }
});

const BOUNDED_SCHEMA = {
  type: "object",
  additionalProperties: false,
  required: ["id", "kind", "score"],
  properties: {
    id: { type: "string", format: "uuid" },
    kind: { enum: ["note", "task", null] },
    score: { type: "integer", minimum: -5, maximum: 120 },
    done: { type: "boolean" },
    tags: {
      type: "array",
      minItems: 1,
      maxItems: 3,
      items: { type: "string", format: "date" },
    },
  },
};

add_task(async function test_engine_response_format() {
  const { cleanup } = await setup();
  const args = [{ role: "user", content: "x" }];
  const responseFormat = {
    type: "json_schema",
    json_schema: { name: "Bounded", strict: false, schema: BOUNDED_SCHEMA },
  };
  const validator = new JsonSchema.Validator(BOUNDED_SCHEMA);
  const isValid = text => {
    try {
      return validator.validate(JSON.parse(text)).valid;
    } catch {
      return false;
    }
  };
  let engine;
  try {
    engine = await createEngine({
      ...TINYSTORIES_ENGINE_OPTIONS,
      modelFile: "byte-fallback.gguf",
      engineId: "hwi-response-format",
    });

    const free = await engine.run({
      args,
      inferenceParams: { temperature: 0, max_completion_tokens: 64 },
    });
    Assert.ok(
      !isValid(free.finalOutput),
      "The model does not follow the schema by itself"
    );
    const text = await engine.run({
      args,
      inferenceParams: {
        temperature: 0,
        max_completion_tokens: 64,
        response_format: { type: "text" },
      },
    });
    Assert.equal(
      text.finalOutput,
      free.finalOutput,
      "A text format leaves the output alone"
    );

    const documents = new Set();
    for (let run = 0; run < 24; run++) {
      const result = await engine.run({
        args,
        inferenceParams: {
          max_completion_tokens: 1024,
          response_format: responseFormat,
        },
      });
      Assert.equal(result.finishReason, "eos", "The document is complete");
      Assert.ok(
        isValid(result.finalOutput),
        `Valid against the schema: ${result.finalOutput}`
      );
      documents.add(result.finalOutput);
    }
    Assert.greater(documents.size, 12, "The runs explored the schema");

    const streamed = await collectGeneratedText(
      engine.runWithGenerator({
        args,
        inferenceParams: {
          max_completion_tokens: 1024,
          response_format: responseFormat,
        },
      })
    );
    Assert.ok(isValid(streamed), `A streamed run is constrained: ${streamed}`);

    const object = await engine.run({
      args,
      inferenceParams: {
        temperature: 0,
        max_completion_tokens: 8,
        response_format: { type: "json_object" },
      },
    });
    Assert.ok(
      object.finalOutput.startsWith("{"),
      `A json_object format opens an object: ${object.finalOutput}`
    );

    await Assert.rejects(
      engine.run({
        args,
        inferenceParams: { response_format: { type: "grammar" } },
      }),
      /unsupported response_format type "grammar"/,
      "An unknown format type rejects"
    );
    await Assert.rejects(
      engine.run({
        args,
        inferenceParams: {
          response_format: {
            type: "json_schema",
            json_schema: {
              schema: { type: "string", maxLength: 5000 },
            },
          },
        },
      }),
      /cannot use the grammar of the JSON schema/,
      "A schema llama.cpp cannot use rejects"
    );
  } finally {
    await engine?.terminate();
    await cleanup();
  }
});

add_task(async function test_engine_reasoning_effort() {
  const { cleanup } = await setup();
  const args = [{ role: "user", content: "x" }];
  const responseFormat = {
    type: "json_schema",
    json_schema: { name: "Letter", schema: { const: "b" } },
  };
  let engine;
  let plainEngine;
  try {
    engine = await createEngine({
      ...TINYSTORIES_ENGINE_OPTIONS,
      modelFile: "reasoning.gguf",
      engineId: "hwi-reasoning-effort",
    });

    for (const reasoning_effort of [undefined, "none", "low", "high"]) {
      const result = await engine.run({
        args,
        inferenceParams: { temperature: 0, reasoning_effort },
      });
      const reasons = reasoning_effort && reasoning_effort != "none";
      Assert.equal(result.finalOutput, "a", "The output is the answer");
      Assert.equal(
        result.metrics.reasoningTokens,
        reasons ? 2 : 0,
        "The thought is counted"
      );
      Assert.equal(
        result.metrics.outputTokens,
        reasons ? 3 : 1,
        "With the answer"
      );
    }

    const streamed = await collectGeneratedText(
      engine.runWithGenerator({
        args,
        inferenceParams: { temperature: 0, reasoning_effort: "high" },
      })
    );
    Assert.equal(streamed, "a", "The chunks are the answer");

    const reasoned = await engine.run({
      args,
      inferenceParams: {
        temperature: 0,
        reasoning_effort: "high",
        response_format: responseFormat,
      },
    });
    Assert.equal(reasoned.finalOutput, '"b"', "The format holds the answer");
    Assert.equal(
      reasoned.metrics.reasoningTokens,
      2,
      "The format leaves the thought free"
    );

    const unreasoned = await engine.run({
      args,
      inferenceParams: {
        temperature: 0,
        reasoning_effort: "none",
        response_format: responseFormat,
      },
    });
    Assert.equal(unreasoned.finalOutput, '"b"', "The format holds the answer");
    Assert.equal(
      unreasoned.metrics.reasoningTokens,
      0,
      "With reasoning off there is no thought"
    );

    await Assert.rejects(
      engine.run({ args, inferenceParams: { reasoning_effort: "max" } }),
      /unsupported reasoning_effort "max"/,
      "An unknown effort rejects"
    );

    plainEngine = await createEngine({
      ...TINYSTORIES_ENGINE_OPTIONS,
      engineId: "hwi-reasoning-effort-plain",
    });
    await plainEngine.run({
      args,
      inferenceParams: { reasoning_effort: "none", max_completion_tokens: 4 },
    });
    await Assert.rejects(
      plainEngine.run({ args, inferenceParams: { reasoning_effort: "low" } }),
      /the chat template has no reasoning to turn on/,
      "A model without reasoning rejects"
    );
  } finally {
    await engine?.terminate();
    await plainEngine?.terminate();
    await cleanup();
  }
});
