/* Any copyright is dedicated to the Public Domain.
   http://creativecommons.org/publicdomain/zero/1.0/ */

"use strict";

/* global TextGenerator */

add_task(async function test_reasoning() {
  const modelFile = await File.createFromFileName(
    getTestFilePath("data/Mozilla/test-llama/main/reasoning.gguf")
  );
  const generator = await TextGenerator.create(modelFile);
  const request = {
    messages: [{ role: "user", content: "x" }],
    maxTokens: 64,
    samplers: TINYSTORIES_GREEDY_SAMPLERS,
  };
  try {
    for (const reasoning of [undefined, false]) {
      generator.clear();
      const direct = await generator.generate({ ...request, reasoning });
      Assert.equal(direct.content, "a", "The answer comes alone");
      Assert.equal(direct.usage.reasoningTokens, 0, "Without a thought");
    }

    generator.clear();
    const deltas = [];
    const thinking = await generator.generate(
      { ...request, reasoning: true },
      text => deltas.push(text)
    );
    Assert.equal(thinking.content, "a", "The thought is not in the content");
    Assert.equal(deltas.join(""), "a", "Nor in the deltas");
    Assert.equal(thinking.reason, "eos");
    Assert.equal(
      thinking.usage.reasoningTokens,
      2,
      "The thought and the token closing it are counted"
    );
    Assert.equal(thinking.usage.generatedTokens, 3, "As generated tokens too");

    generator.clear();
    const constrained = await generator.generate({
      ...request,
      reasoning: true,
      jsonSchema: JSON.stringify({ const: "b" }),
    });
    Assert.equal(
      JSON.parse(constrained.content),
      "b",
      "The schema constrains the answer, after the thought"
    );
    Assert.equal(constrained.usage.reasoningTokens, 2);

    generator.clear();
    const truncated = await generator.generate({
      ...request,
      reasoning: true,
      maxTokens: 1,
    });
    Assert.equal(truncated.content, "", "The thought counts against the limit");
    Assert.equal(truncated.reason, "length");
    Assert.equal(truncated.usage.reasoningTokens, 1);
  } finally {
    generator.terminate();
  }

  const noReasoning = await TextGenerator.create(
    await File.createFromFileName(
      getTestFilePath("data/Mozilla/test-llama/main/TinyStories-656K.Q8_0.gguf")
    )
  );
  try {
    await Assert.rejects(
      noReasoning.generate({ ...request, reasoning: true }),
      /the chat template has no reasoning to turn on/,
      "A template without reasoning rejects"
    );
  } finally {
    noReasoning.terminate();
  }
});
