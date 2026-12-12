/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

#include "LlamaEmbedder.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "GeckoProfiler.h"
#include "mozilla/MathAlgorithms.h"
#include "mozilla/Try.h"
#include "nsFmtString.h"

namespace mozilla::llama {

static constexpr uint32_t kMinCapacity = 128;

static Error MakeError(const char* aMessage,
                       ErrorKind aKind = ErrorKind::Failed) {
  return Error{nsFmtCString("LlamaEmbedder: {}", aMessage), aKind};
}

LlamaEmbedder::LlamaEmbedder(LlamaLibWrapper* aLib, RefPtr<LlamaModel> aModel)
    : mLib(aLib), mModel(std::move(aModel)) {}

Result<Ok, Error> LlamaEmbedder::Reserve(uint32_t aTokens) {
  if (mCtx && aTokens <= mCapacity) {
    return Ok();
  }
  mCtx = nullptr;
  mCapacity = std::min(
      std::max(static_cast<uint32_t>(RoundUpPow2(aTokens)), kMinCapacity),
      mContextSize);

  llama_context_params params = mLib->llama_context_default_params();
  params.n_ctx = mCapacity;
  params.n_batch = mCapacity;
  params.n_ubatch = mCapacity;
  params.n_seq_max = 1;
  params.n_threads = static_cast<int32_t>(mNumThreads);
  params.n_threads_batch = static_cast<int32_t>(mNumThreads);
  params.embeddings = true;
  params.pooling_type = mPooling;
  params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
  const bool onAccelerator =
      mModel->DeviceKind() != dom::HWInferenceDeviceKind::Cpu;
  params.offload_kqv = onAccelerator;
  params.op_offload = onAccelerator;
  mCtx.reset(mLib->llama_init_from_model(mModel->Get(), params));
  if (!mCtx) {
    return Err(MakeError("failed to create the context"));
  }
  mLib->llama_attach_threadpool(mCtx.get(), mThreadpool.get(), nullptr);
  return Ok();
}

/* static */
Result<UniquePtr<LlamaEmbedder>, Error> LlamaEmbedder::Create(
    RefPtr<LlamaModel> aModel, const LlamaEmbedderOptions& aOptions) {
  LlamaLibWrapper* lib = LlamaRuntimeLinker::Get();
  if (!lib) {
    return Err(MakeError("llama.cpp is not available", ErrorKind::Unavailable));
  }
  const uint32_t numThreads = aOptions.mNumThreads;
  if (numThreads == 0 || numThreads > GGML_MAX_N_THREADS) {
    return Err(MakeError("bad thread count"));
  }
  UniquePtr<LlamaEmbedder> embedder(new LlamaEmbedder(lib, std::move(aModel)));
  const llama_model* model = embedder->mModel->Get();

  const int32_t contextSize = lib->llama_model_n_ctx_train(model);
  const int32_t dimension = lib->llama_model_n_embd_out(model);
  if (contextSize <= 0 || dimension <= 0) {
    return Err(MakeError("the model reports no context or embedding size",
                         ErrorKind::BadData));
  }
  embedder->mContextSize = static_cast<uint32_t>(contextSize);
  embedder->mDimension = static_cast<uint32_t>(dimension);
  embedder->mNumThreads = numThreads;

  ggml_threadpool_params poolParams;
  lib->ggml_threadpool_params_init(&poolParams,
                                   static_cast<int32_t>(numThreads));
  poolParams.poll = 0;
  for (uint32_t cpu : aOptions.mCpus) {
    if (cpu >= GGML_MAX_N_THREADS) {
      return Err(MakeError("bad CPU"));
    }
    poolParams.cpumask[cpu] = true;
  }
  poolParams.thread_create_callback = []() {
    PROFILER_REGISTER_THREAD("llama.cpp");
  };
  poolParams.thread_destroy_callback = []() { PROFILER_UNREGISTER_THREAD(); };
  embedder->mThreadpool.reset(lib->ggml_threadpool_new(&poolParams));
  if (!embedder->mThreadpool) {
    return Err(MakeError("failed to create the threadpool"));
  }

  MOZ_TRY(embedder->Reserve(kMinCapacity));
  if (lib->llama_pooling_type(embedder->mCtx.get()) ==
      LLAMA_POOLING_TYPE_NONE) {
    embedder->mPooling = LLAMA_POOLING_TYPE_MEAN;
    embedder->mCtx = nullptr;
    MOZ_TRY(embedder->Reserve(kMinCapacity));
  }
  if (lib->llama_pooling_type(embedder->mCtx.get()) ==
      LLAMA_POOLING_TYPE_RANK) {
    return Err(MakeError("the model is a reranker", ErrorKind::BadData));
  }
  return embedder;
}

Result<nsTArray<llama_token>, Error> LlamaEmbedder::Tokenize(
    const nsACString& aText, uint32_t aMaxTokens,
    uint32_t* aInputTokens) const {
  if (aText.Length() >
      static_cast<size_t>(std::numeric_limits<int32_t>::max()) - 2) {
    return Err(MakeError("text too long to tokenize", ErrorKind::BadData));
  }
  const llama_vocab* vocab = mLib->llama_model_get_vocab(mModel->Get());
  nsTArray<llama_token> tokens;
  tokens.SetLength(aText.Length() + 2);
  auto tokenize = [&] {
    return mLib->llama_tokenize(
        vocab, aText.BeginReading(), static_cast<int32_t>(aText.Length()),
        tokens.Elements(), static_cast<int32_t>(tokens.Length()),
        /* add_special */ true,
        /* parse_special */ true);
  };
  int32_t count = tokenize();
  if (count == std::numeric_limits<int32_t>::min()) {
    return Err(MakeError("text too long to tokenize", ErrorKind::BadData));
  }
  if (count < 0) {
    tokens.SetLength(static_cast<size_t>(-count));
    count = tokenize();
  }
  if (count <= 0) {
    return Err(MakeError("a text has no tokens", ErrorKind::BadData));
  }
  tokens.SetLength(static_cast<size_t>(count));
  if (aInputTokens) {
    *aInputTokens = static_cast<uint32_t>(count);
  }
  const uint32_t limit =
      aMaxTokens ? std::min(aMaxTokens, mContextSize) : mContextSize;
  if (tokens.Length() > limit) {
    const llama_token last = tokens.LastElement();
    tokens.SetLength(limit);
    if (last == mLib->llama_vocab_sep(vocab) ||
        last == mLib->llama_vocab_eos(vocab)) {
      tokens.LastElement() = last;
    }
  }
  return tokens;
}

Result<nsTArray<float>, Error> LlamaEmbedder::Embed(const nsACString& aText,
                                                    uint32_t aMaxTokens,
                                                    uint32_t* aInputTokens) {
  auto tokenized = Tokenize(aText, aMaxTokens, aInputTokens);
  if (tokenized.isErr()) {
    return tokenized.propagateErr();
  }
  nsTArray<llama_token> tokens = tokenized.unwrap();
  MOZ_TRY(Reserve(tokens.Length()));

  mLib->llama_memory_clear(mLib->llama_get_memory(mCtx.get()), true);
  llama_batch batch = mLib->llama_batch_get_one(
      tokens.Elements(), static_cast<int32_t>(tokens.Length()));
  if (mLib->llama_decode(mCtx.get(), batch) != 0) {
    return Err(MakeError("failed to evaluate a text"));
  }
  const float* pooled = mLib->llama_get_embeddings_seq(mCtx.get(), 0);
  if (!pooled) {
    return Err(MakeError("the model produced no embedding"));
  }

  double squares = 0.0;
  for (uint32_t i = 0; i < mDimension; ++i) {
    squares += static_cast<double>(pooled[i]) * pooled[i];
  }
  const double norm = std::sqrt(squares);
  const double scale = norm > 0.0 ? 1.0 / norm : 0.0;
  nsTArray<float> embedding(mDimension);
  for (uint32_t i = 0; i < mDimension; ++i) {
    embedding.AppendElement(static_cast<float>(pooled[i] * scale));
  }
  return embedding;
}

}  // namespace mozilla::llama
