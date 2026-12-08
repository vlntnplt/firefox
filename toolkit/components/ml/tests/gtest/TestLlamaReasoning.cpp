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

FormattedChatResult Format(LlamaBackend* aBackend,
                           const char* aJsonSchema = "") {
  LlamaFormatChatOptions options;
  options.mMessages.AppendElement(LlamaChatMessage{"user"_ns, "Hi"_ns});
  options.mJsonSchema = aJsonSchema;
  return aBackend->FormatChat(options);
}

nsCString Answer(LlamaBackend* aBackend, const char* aJsonSchema = "",
                 nsTArray<LlamaSamplerConfig>&& aSamplers = {}) {
  nsCString answer;
  auto formatted = Format(aBackend, aJsonSchema);
  EXPECT_TRUE(formatted.isOk());
  if (formatted.isErr()) {
    return answer;
  }
  LlamaFormattedChat chat = formatted.unwrap();
  LlamaChatOptions options;
  options.mPrompt = chat.mPrompt;
  options.mChat = std::move(chat.mChat);
  options.mMaxGeneratedTokens = 64;
  options.mSamplers = std::move(aSamplers);
  auto result = aBackend->Generate(
      options,
      [&](const LlamaChatResponse& aResponse) -> ResultStatus {
        if (aResponse.mPhase == LlamaChatPhase::Generation) {
          answer.Append(aResponse.mPiece);
        }
        return Ok();
      },
      [] { return false; });
  EXPECT_TRUE(result.isOk());
  return answer;
}

TEST(LlamaReasoning, TurnsReasoningOffInTheTemplate)
{
  RefPtr<LlamaBackend> backend = LoadLlamaBackend("reasoning.gguf");
  ASSERT_TRUE(backend);
  EXPECT_STREQ(Format(backend).unwrap().mPrompt.get(),
               "<|im_start|>user\nHi<|im_end|>\n"
               "<|im_start|>assistant\n<think></think>");
}

TEST(LlamaReasoning, LeavesTheThoughtOutOfTheAnswer)
{
  RefPtr<LlamaBackend> backend = LoadLlamaBackend("reasoning.gguf");
  ASSERT_TRUE(backend);
  EXPECT_STREQ(Answer(backend).get(), "a");
  EXPECT_STREQ(Answer(backend, R"({"const": "b"})").get(), "\"b\"");
}

TEST(LlamaReasoning, ReloadingRefreshesTheTemplate)
{
  RefPtr<LlamaBackend> backend = LoadLlamaBackend("reasoning.gguf");
  ASSERT_TRUE(backend);
  ASSERT_TRUE(Format(backend).isOk());
  FILE* fp = fopen("TinyStories-656K.Q8_0.gguf", "rb");
  ASSERT_TRUE(fp);
  LlamaModelOptions options;
  options.mUseMmap = false;
  options.mContext.mNThreads = 1;
  options.mContext.mNThreadsBatch = 1;
  auto reloaded = backend->Reinitialize(options, fp);
  fclose(fp);
  ASSERT_TRUE(reloaded.isOk());
  EXPECT_STREQ(Format(backend).unwrap().mPrompt.get(),
               "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n");
}

nsTArray<LlamaSamplerConfig> Promote(llama_token aToken) {
  nsTArray<LlamaSamplerConfig> samplers;
  LlamaSamplerConfig bias;
  bias.mType = LlamaSamplerType::LogitBias;
  bias.mLogitBias.AppendElement(llama_logit_bias{aToken, 1000.0f});
  samplers.AppendElement(std::move(bias));
  LlamaSamplerConfig dist;
  dist.mType = LlamaSamplerType::Dist;
  samplers.AppendElement(std::move(dist));
  return samplers;
}

TEST(LlamaReasoning, NeverOpensAThought)
{
  RefPtr<LlamaBackend> backend = LoadLlamaBackend("reasoning.gguf");
  ASSERT_TRUE(backend);
  const llama_token thinkStart = 261;
  const llama_token thinkEnd = 262;
  EXPECT_EQ(Answer(backend, "", Promote(thinkStart)).Find("<think>"),
            kNotFound);
  EXPECT_NE(Answer(backend, "", Promote(thinkEnd)).Find("</think>"), kNotFound);
}

TEST(LlamaReasoning, RejectsATemplateThatOpensAThought)
{
  RefPtr<LlamaBackend> backend = LoadLlamaBackend("open-thought.gguf");
  ASSERT_TRUE(backend);
  auto formatted = Format(backend);
  ASSERT_TRUE(formatted.isErr());
  EXPECT_NE(formatted.inspectErr().mMessage.Find("opens a thought"), kNotFound)
      << formatted.inspectErr().mMessage.get();
}

TEST(LlamaReasoning, TurnsReasoningOffForGemma4)
{
  RefPtr<LlamaBackend> backend = LoadLlamaBackend("gemma4.gguf");
  ASSERT_TRUE(backend);
  auto formatted = Format(backend);
  ASSERT_TRUE(formatted.isOk())
  << formatted.inspectErr().mMessage.get();
  EXPECT_STREQ(formatted.unwrap().mPrompt.get(),
               "<|turn>user\nHi<turn|>\n"
               "<|turn>model\n<|channel>thought\n<channel|>");
  EXPECT_STREQ(Answer(backend, R"({"const": "b"})").get(), "\"b\"");
}

}  // namespace
