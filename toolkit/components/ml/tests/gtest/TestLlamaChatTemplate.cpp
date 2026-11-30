/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

#include "LlamaTestUtils.h"
#include "gtest/gtest.h"
#include "mozilla/RefPtr.h"
#include "mozilla/llama/LlamaBackend.h"

using namespace mozilla;
using namespace mozilla::llama;

namespace {

LlamaFormatChatOptions Chat() {
  LlamaFormatChatOptions options;
  options.mMessages.AppendElement(
      LlamaChatMessage{"system"_ns, "Instructions"_ns});
  options.mMessages.AppendElement(LlamaChatMessage{"user"_ns, "Question"_ns});
  return options;
}

TEST(LlamaChatTemplate, RunsTheTemplateOfTheModel)
{
  RefPtr<LlamaBackend> backend = LoadLlamaBackend("reasoning.gguf");
  ASSERT_TRUE(backend);
  const nsLiteralCString turns =
      "<|im_start|>system\nInstructions<|im_end|>\n"
      "<|im_start|>user\nQuestion<|im_end|>\n"_ns;

  LlamaFormatChatOptions options = Chat();
  auto prompt = backend->FormatChat(options);
  ASSERT_TRUE(prompt.isOk());
  EXPECT_EQ(prompt.unwrap().mPrompt,
            nsCString(turns + "<|im_start|>assistant\n<think></think>"_ns));

  options.mAddAssistant = false;
  prompt = backend->FormatChat(options);
  ASSERT_TRUE(prompt.isOk());
  EXPECT_EQ(prompt.unwrap().mPrompt, turns);
}

TEST(LlamaChatTemplate, FallsBackToChatML)
{
  RefPtr<LlamaBackend> backend = LoadLlamaBackend("TinyStories-656K.Q8_0.gguf");
  ASSERT_TRUE(backend);
  auto prompt = backend->FormatChat(Chat());
  ASSERT_TRUE(prompt.isOk());
  EXPECT_EQ(prompt.unwrap().mPrompt,
            "<|im_start|>system\nInstructions<|im_end|>\n"
            "<|im_start|>user\nQuestion<|im_end|>\n"
            "<|im_start|>assistant\n"_ns);
}

}  // namespace
