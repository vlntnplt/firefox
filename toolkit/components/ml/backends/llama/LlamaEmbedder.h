/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

#ifndef mozilla_llama_embedder_h
#define mozilla_llama_embedder_h

#include "LlamaModel.h"
#include "mozilla/Result.h"
#include "mozilla/UniquePtr.h"
#include "nsString.h"
#include "nsTArray.h"

namespace mozilla::llama {

struct LlamaEmbedderOptions {
  uint32_t mNumThreads = 1;
  nsTArray<uint32_t> mCpus;
};

class LlamaEmbedder final {
 public:
  static Result<UniquePtr<LlamaEmbedder>, Error> Create(
      RefPtr<LlamaModel> aModel, const LlamaEmbedderOptions& aOptions);

  uint32_t Dimension() const { return mDimension; }
  uint32_t ContextSize() const { return mContextSize; }

  // aInputTokens receives the token count of aText before any cut.
  Result<nsTArray<float>, Error> Embed(const nsACString& aText,
                                       uint32_t aMaxTokens = 0,
                                       uint32_t* aInputTokens = nullptr);

 private:
  LlamaEmbedder(LlamaLibWrapper* aLib, RefPtr<LlamaModel> aModel);

  Result<Ok, Error> Reserve(uint32_t aTokens);
  Result<nsTArray<llama_token>, Error> Tokenize(const nsACString& aText,
                                                uint32_t aMaxTokens,
                                                uint32_t* aInputTokens) const;

  LlamaLibWrapper* const mLib;
  const RefPtr<LlamaModel> mModel;
  GgmlThreadpoolUPtr mThreadpool;
  LlamaContextUPtr mCtx;
  uint32_t mNumThreads = 1;
  enum llama_pooling_type mPooling = LLAMA_POOLING_TYPE_UNSPECIFIED;
  uint32_t mDimension = 0;
  uint32_t mContextSize = 0;
  uint32_t mCapacity = 0;
};

}  // namespace mozilla::llama

#endif
