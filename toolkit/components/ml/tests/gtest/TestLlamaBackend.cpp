/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

#include "gtest/gtest.h"
#include "mozilla/RefPtr.h"
#include "mozilla/ScopeExit.h"
#include "mozilla/llama/LlamaBackend.h"
#include "mozilla/mozinference/MozInferenceRuntimeLinker.h"
#include "nsTArray.h"

#include <stdio.h>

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

  char piece[16];
  char message[64] = "";
  EXPECT_GT(lib->llama_token_to_piece(vocab, 1, piece, sizeof(piece), 0, true),
            0);
  EXPECT_FALSE(lib->TakeException(message, sizeof(message)));

  EXPECT_EQ(lib->llama_token_to_piece(vocab, lib->llama_vocab_n_tokens(vocab),
                                      piece, sizeof(piece), 0, true),
            0);
  EXPECT_TRUE(lib->TakeException(message, sizeof(message)));
  EXPECT_STRNE(message, "");
  EXPECT_FALSE(lib->TakeException(message, sizeof(message)));

  EXPECT_GT(lib->llama_token_to_piece(vocab, 1, piece, sizeof(piece), 0, true),
            0);
  EXPECT_FALSE(lib->TakeException(message, sizeof(message)));
}
