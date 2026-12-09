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
  // Each text is cut to this many tokens; 0 is the model's trained context.
  uint32_t mMaxTokens = 0;
  uint32_t mNumThreads = 1;
};

// One embedding context over weights it shares. Confined to one thread.
class LlamaEmbedder final {
 public:
  static Result<UniquePtr<LlamaEmbedder>, Error> Create(
      RefPtr<LlamaModel> aModel, const LlamaEmbedderOptions& aOptions);

  uint32_t Dimension() const { return mDimension; }
  uint32_t MaxTokens() const { return mMaxTokens; }

  // The embedding of aText, of unit length: pooled the way the model asks
  // for, or mean-pooled when it does not say.
  Result<nsTArray<float>, Error> Embed(const nsACString& aText);

 private:
  LlamaEmbedder(LlamaLibWrapper* aLib, RefPtr<LlamaModel> aModel);

  LlamaBackend::LlamaContextUPtr CreateContext(
      uint32_t aNumThreads, enum llama_pooling_type aPooling) const;
  // aText with its special tokens, cut to MaxTokens().
  Result<nsTArray<llama_token>, Error> Tokenize(const nsACString& aText) const;

  LlamaLibWrapper* const mLib;
  // Declared in the order they must outlive each other.
  const RefPtr<LlamaModel> mModel;
  LlamaBackend::GgmlThreadpoolUPtr mThreadpool;
  LlamaBackend::LlamaContextUPtr mCtx;
  uint32_t mDimension = 0;
  uint32_t mMaxTokens = 0;
};

}  // namespace mozilla::llama

#endif
