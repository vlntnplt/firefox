/* -*- Mode: C++; tab-width: 8; indent-tabs-mode: nil; c-basic-offset: 2 -*- */
/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

#ifndef mozilla_hwinference_TextEmbeddingChild_h
#define mozilla_hwinference_TextEmbeddingChild_h

#include "mozilla/Atomics.h"
#include "mozilla/UniquePtr.h"
#include "mozilla/hwinference/PTextEmbeddingChild.h"
#include "mozilla/hwinference/TextEmbeddingTypes.h"
#include "nsCOMPtr.h"
#include "nsIThread.h"

namespace mozilla::llama {
class LlamaEmbedder;
class LlamaModel;
}  // namespace mozilla::llama

namespace mozilla::hwinference {

class TextEmbeddingChild final : public PTextEmbeddingChild {
 public:
  NS_INLINE_DECL_THREADSAFE_REFCOUNTING(TextEmbeddingChild, override);

  TextEmbeddingChild(RefPtr<llama::LlamaModel> aModel,
                     const TextEmbeddingOptions& aOptions);

  void Initialize();

  mozilla::ipc::IPCResult RecvEmbed(nsTArray<nsCString>&& aTexts,
                                    uint32_t aMaxTokens,
                                    EmbedResolver&& aResolve);

  void ActorDestroy(ActorDestroyReason aReason) override;

 private:
  friend PTextEmbeddingChild;
  ~TextEmbeddingChild();

  EmbedderCreateResult CreateOnThread();
  EmbedResponse EmbedOnThread(const nsTArray<nsCString>& aTexts,
                              uint32_t aMaxTokens);

  const TextEmbeddingOptions mOptions;

  const nsCOMPtr<nsIThread> mThread;
  const nsCOMPtr<nsISerialEventTarget> mActorThread;

  RefPtr<llama::LlamaModel> mModel;
  UniquePtr<llama::LlamaEmbedder> mEmbedder;

  bool mPinned = false;
  Atomic<bool> mShutdown{false};
};

}  // namespace mozilla::hwinference

#endif  // mozilla_hwinference_TextEmbeddingChild_h
