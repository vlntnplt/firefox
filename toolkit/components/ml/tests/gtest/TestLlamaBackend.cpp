/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

#include "LlamaTestUtils.h"
#include "gtest/gtest.h"
#include "mozilla/RefPtr.h"
#include "mozilla/ScopeExit.h"
#include "mozilla/llama/LlamaBackend.h"
#include "mozilla/mozinference/MozInferenceRuntimeLinker.h"
#include "nsTArray.h"

#include <math.h>
#include <stdio.h>

#include <initializer_list>

using namespace mozilla;
using namespace mozilla::llama;

// TinyStories adds a BOS and prefixes a space, and its vocabulary has no "▁."
// token, so "." becomes [BOS, "▁", "."]: more tokens than the prompt has
// bytes plus one, which is the initial size of the tokenization buffer.
TEST(LlamaBackend, TokenizeRetriesWhenTheBufferIsTooSmall)
{
  FILE* fp = fopen("TinyStories-656K.Q8_0.gguf", "rb");
  ASSERT_TRUE(fp);
  auto closeFp = MakeScopeExit([fp] { fclose(fp); });

  LlamaModelOptions modelOptions;
  modelOptions.mUseMmap = false;
  modelOptions.mContext.mNBatch = 64;
  modelOptions.mContext.mNThreads = 2;
  modelOptions.mContext.mNThreadsBatch = 2;

  RefPtr<LlamaBackend> backend = new LlamaBackend();
  auto init = backend->Reinitialize(modelOptions, fp);
  ASSERT_TRUE(init.isOk())
  << init.inspectErr().mMessage.get();

  LlamaChatOptions chatOptions;
  chatOptions.mPrompt = "."_ns;
  chatOptions.mMaxGeneratedTokens = 1;

  Maybe<size_t> promptTokens;
  auto result = backend->Generate(
      chatOptions,
      [&](const LlamaChatResponse& aResponse) -> ResultStatus {
        if (aResponse.mPhase == LlamaChatPhase::Prompt) {
          promptTokens = Some(aResponse.mTokens.Length());
        }
        return Ok();
      },
      [] { return false; });

  ASSERT_TRUE(result.isOk())
  << result.inspectErr().mMessage.get();
  ASSERT_TRUE(promptTokens.isSome());
  EXPECT_EQ(*promptTokens, 3u);
}

TEST(LlamaBackend, RefusesATruncatedModel)
{
  FILE* model = fopen("TinyStories-656K.Q8_0.gguf", "rb");
  ASSERT_TRUE(model);
  auto closeModel = MakeScopeExit([model] { fclose(model); });
  ASSERT_EQ(fseek(model, 0, SEEK_END), 0);
  const long size = ftell(model);
  ASSERT_GT(size, 0);
  rewind(model);

  nsTArray<char> half;
  half.SetLength(size / 2);
  ASSERT_EQ(fread(half.Elements(), 1, half.Length(), model), half.Length());
  FILE* truncated = tmpfile();
  ASSERT_TRUE(truncated);
  auto closeTruncated = MakeScopeExit([truncated] { fclose(truncated); });
  ASSERT_EQ(fwrite(half.Elements(), 1, half.Length(), truncated),
            half.Length());
  rewind(truncated);

  LlamaModelOptions modelOptions;
  modelOptions.mUseMmap = false;
  RefPtr<LlamaBackend> backend = new LlamaBackend();
  EXPECT_TRUE(backend->Reinitialize(modelOptions, truncated).isErr());
}

static ResultStatus GenerateWithSchema(LlamaBackend* aBackend,
                                       const nsACString& aJsonSchema) {
  LlamaFormatChatOptions format;
  format.mMessages.AppendElement(LlamaChatMessage{"user"_ns, "."_ns});
  format.mJsonSchema = aJsonSchema;
  auto formatted = aBackend->FormatChat(format);
  if (formatted.isErr()) {
    return Err(formatted.unwrapErr());
  }
  LlamaFormattedChat chat = formatted.unwrap();
  LlamaChatOptions options;
  options.mPrompt = chat.mPrompt;
  options.mChat = std::move(chat.mChat);
  options.mMaxGeneratedTokens = 1;
  return aBackend->Generate(
      options, [](const LlamaChatResponse&) -> ResultStatus { return Ok(); },
      [] { return false; });
}

TEST(LlamaBackend, GeneratesAfterAnInvalidJsonSchema)
{
  RefPtr<LlamaBackend> backend = LoadLlamaBackend("TinyStories-656K.Q8_0.gguf");
  ASSERT_TRUE(backend);
  EXPECT_TRUE(GenerateWithSchema(backend, "{"_ns).isErr());
  EXPECT_TRUE(GenerateWithSchema(backend, ""_ns).isOk());
}

TEST(LlamaBackend, CatchesWhatLlamaThrows)
{
  mozinference::MozInferenceLib* lib =
      mozinference::MozInferenceRuntimeLinker::Get();
  ASSERT_TRUE(lib);
  FILE* fp = fopen("TinyStories-656K.Q8_0.gguf", "rb");
  ASSERT_TRUE(fp);
  auto closeFp = MakeScopeExit([fp] { fclose(fp); });
  llama_model_params params = lib->llama_model_default_params();
  params.use_mmap = false;
  llama_model* model = lib->llama_model_load_from_file_handle(fp, params);
  ASSERT_TRUE(model);
  auto freeModel = MakeScopeExit([&] { lib->llama_model_free(model); });
  const llama_vocab* vocab = lib->llama_model_get_vocab(model);

  auto toPiece = [&](llama_token aToken) {
    char piece[16];
    return lib->fallible.llama_token_to_piece(vocab, aToken, piece,
                                              sizeof(piece), 0, true);
  };

  auto valid = toPiece(1);
  ASSERT_TRUE(valid.isOk());
  EXPECT_GT(*valid, 0);

  auto outOfRange = toPiece(lib->llama_vocab_n_tokens(vocab));
  ASSERT_TRUE(outOfRange.isErr());
  EXPECT_STRNE(outOfRange.Message(), "unknown exception");

  auto again = toPiece(1);
  ASSERT_TRUE(again.isOk());
  EXPECT_GT(*again, 0);
}

static LlamaSamplerConfig Sampler(LlamaSamplerType aType) {
  LlamaSamplerConfig config;
  config.mType = aType;
  return config;
}

static LlamaSamplerConfig LogitBias(
    std::initializer_list<llama_logit_bias> aBias) {
  LlamaSamplerConfig config = Sampler(LlamaSamplerType::LogitBias);
  config.mLogitBias.AppendElements(aBias.begin(), aBias.size());
  return config;
}

static Result<int32_t, Error> FirstToken(
    LlamaBackend* aBackend, nsTArray<LlamaSamplerConfig>&& aSamplers,
    const nsACString& aJsonSchema = ""_ns) {
  LlamaFormatChatOptions format;
  format.mMessages.AppendElement(LlamaChatMessage{"user"_ns, "."_ns});
  format.mJsonSchema = aJsonSchema;
  auto formatted = aBackend->FormatChat(format);
  if (formatted.isErr()) {
    return Err(formatted.unwrapErr());
  }
  LlamaFormattedChat chat = formatted.unwrap();
  LlamaChatOptions options;
  options.mPrompt = chat.mPrompt;
  options.mChat = std::move(chat.mChat);
  options.mMaxGeneratedTokens = 1;
  options.mSamplers = std::move(aSamplers);
  int32_t token = -1;
  auto result = aBackend->Generate(
      options,
      [&](const LlamaChatResponse& aResponse) -> ResultStatus {
        if (aResponse.mPhase == LlamaChatPhase::Generation &&
            !aResponse.mTokens.IsEmpty()) {
          token = aResponse.mTokens[0];
        }
        return Ok();
      },
      [] { return false; });
  if (result.isErr()) {
    return Err(result.unwrapErr());
  }
  return token;
}

TEST(LlamaBackend, RejectsALogitBiasAfterAnotherSampler)
{
  RefPtr<LlamaBackend> backend = LoadLlamaBackend("TinyStories-656K.Q8_0.gguf");
  ASSERT_TRUE(backend);
  LlamaSamplerConfig topK = Sampler(LlamaSamplerType::TopK);
  topK.mTopK = 1;
  nsTArray<LlamaSamplerConfig> samplers;
  samplers.AppendElement(std::move(topK));
  samplers.AppendElement(LogitBias({{5, 1000.0f}}));
  samplers.AppendElement(Sampler(LlamaSamplerType::Dist));
  auto token = FirstToken(backend, std::move(samplers));
  ASSERT_TRUE(token.isErr());
  EXPECT_NE(token.inspectErr().mMessage.Find("logit bias must start"),
            kNotFound)
      << token.inspectErr().mMessage.get();
}

TEST(LlamaBackend, RejectsAJsonSchemaWithANul)
{
  RefPtr<LlamaBackend> backend = LoadLlamaBackend("TinyStories-656K.Q8_0.gguf");
  ASSERT_TRUE(backend);
  static const char kSchema[] = "{}\0{";
  EXPECT_TRUE(GenerateWithSchema(
                  backend, nsDependentCSubstring(kSchema, sizeof(kSchema) - 1))
                  .isErr());
}

TEST(LlamaBackend, RejectsAJsonSchemaItCanOnlyPartlyEnforce)
{
  RefPtr<LlamaBackend> backend = LoadLlamaBackend("TinyStories-656K.Q8_0.gguf");
  ASSERT_TRUE(backend);
  EXPECT_TRUE(GenerateWithSchema(backend,
                                 R"({"type":"string","pattern":"^(?=a)b$"})"_ns)
                  .isErr());
}

TEST(LlamaBackend, FailsWhenTheGrammarLeavesNoToken)
{
  RefPtr<LlamaBackend> backend = LoadLlamaBackend("reasoning.gguf");
  ASSERT_TRUE(backend);
  const float ban = -INFINITY;
  nsTArray<LlamaSamplerConfig> samplers;
  samplers.AppendElement(
      LogitBias({{37, ban}, {35, ban}, {13, ban}, {12, ban}, {16, ban}}));
  samplers.AppendElement(Sampler(LlamaSamplerType::Dist));
  auto token = FirstToken(backend, std::move(samplers), R"({"const":"b"})"_ns);
  ASSERT_TRUE(token.isErr())
  << "sampled " << token.inspect();
  EXPECT_NE(token.inspectErr().mMessage.Find("leave no token"), kNotFound)
      << token.inspectErr().mMessage.get();
  EXPECT_EQ(token.inspectErr().mMessage.Find("</think>"), kNotFound)
      << token.inspectErr().mMessage.get();
}
