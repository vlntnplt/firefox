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

struct Output {
  nsCString mReasoning;
  nsCString mAnswer;
  size_t mReasoningTokens = 0;
};

class LlamaReasoning : public ::testing::Test {
 protected:
  static FormattedChatResult Format(LlamaBackend* aBackend, bool aReasoning) {
    LlamaFormatChatOptions options;
    options.mMessages.AppendElement(LlamaChatMessage{"user"_ns, "Hi"_ns});
    options.mReasoning = aReasoning;
    return aBackend->FormatChat(options);
  }

  static Output Generate(LlamaBackend* aBackend, bool aReasoning,
                         const char* aJsonSchema = "") {
    Output output;
    auto formatted = Format(aBackend, aReasoning);
    EXPECT_TRUE(formatted.isOk());
    if (formatted.isErr()) {
      return output;
    }
    LlamaFormattedChat chat = formatted.unwrap();
    LlamaChatOptions options;
    options.mPrompt = chat.mPrompt;
    options.mMaxGeneratedTokens = 64;
    options.mReasoning = chat.mReasoning;
    options.mJsonSchema = aJsonSchema;
    auto result = aBackend->Generate(
        options,
        [&](const LlamaChatResponse& aResponse) -> ResultStatus {
          if (aResponse.mPhase == LlamaChatPhase::Reasoning) {
            output.mReasoning.Append(aResponse.mPiece);
            output.mReasoningTokens += aResponse.mTokens.Length();
          } else if (aResponse.mPhase == LlamaChatPhase::Generation) {
            output.mAnswer.Append(aResponse.mPiece);
          }
          return Ok();
        },
        [] { return false; });
    EXPECT_TRUE(result.isOk());
    return output;
  }
};

TEST_F(LlamaReasoning, TurnsReasoningOnInTheTemplate) {
  RefPtr<LlamaBackend> backend = LoadLlamaBackend("reasoning.gguf");
  ASSERT_TRUE(backend);
  EXPECT_STREQ(Format(backend, false).unwrap().mPrompt.get(),
               "<|im_start|>user\nHi<|im_end|>\n"
               "<|im_start|>assistant\n<think></think>");
  EXPECT_STREQ(Format(backend, true).unwrap().mPrompt.get(),
               "<|im_start|>user\nHi<|im_end|>\n"
               "<|im_start|>assistant\n<think>");
}

TEST_F(LlamaReasoning, FailsOnATemplateWithoutReasoning) {
  RefPtr<LlamaBackend> backend = LoadLlamaBackend("TinyStories-656K.Q8_0.gguf");
  ASSERT_TRUE(backend);
  EXPECT_TRUE(Format(backend, false).isOk());
  EXPECT_TRUE(Format(backend, true).isErr());
}

TEST_F(LlamaReasoning, SeparatesTheReasoning) {
  RefPtr<LlamaBackend> backend = LoadLlamaBackend("reasoning.gguf");
  ASSERT_TRUE(backend);
  Output thinking = Generate(backend, true);
  EXPECT_STREQ(thinking.mReasoning.get(), "t</think>");
  EXPECT_EQ(thinking.mReasoningTokens, 2u);
  EXPECT_STREQ(thinking.mAnswer.get(), "a");

  Output direct = Generate(backend, false);
  EXPECT_STREQ(direct.mReasoning.get(), "");
  EXPECT_STREQ(direct.mAnswer.get(), "a");
}

TEST_F(LlamaReasoning, ConstrainsTheAnswerAfterTheReasoning) {
  RefPtr<LlamaBackend> backend = LoadLlamaBackend("reasoning.gguf");
  ASSERT_TRUE(backend);
  Output output = Generate(backend, true, "{\"const\": \"b\"}");
  EXPECT_STREQ(output.mReasoning.get(), "t</think>");
  EXPECT_STREQ(output.mAnswer.get(), "\"b\"");
}

}  // namespace
