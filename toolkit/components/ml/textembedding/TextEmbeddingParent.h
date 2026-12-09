/* -*- Mode: C++; tab-width: 8; indent-tabs-mode: nil; c-basic-offset: 2 -*- */
/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

#ifndef mozilla_hwinference_TextEmbeddingParent_h
#define mozilla_hwinference_TextEmbeddingParent_h

#include "mozilla/MozPromise.h"
#include "mozilla/hwinference/HWInferenceModelParent.h"
#include "mozilla/hwinference/PTextEmbeddingParent.h"

namespace mozilla::hwinference {

// Main-process side of one embedder. Main thread only.
class TextEmbeddingParent final : public PTextEmbeddingParent {
 public:
  NS_INLINE_DECL_THREADSAFE_REFCOUNTING(TextEmbeddingParent, override);

  using ReadyPromise = MozPromise<EmbedderCreated, LoadFailure, false>;

  // An embedder on aModel, in the process that holds it. Null if that process
  // is gone. The caller ends it with Close().
  static already_AddRefed<TextEmbeddingParent> Create(
      HWInferenceModelParent& aModel, const TextEmbeddingOptions& aOptions);

  // Settles once the context is created or could not be.
  RefPtr<ReadyPromise> WhenReady() { return mReadyPromise; }

  mozilla::ipc::IPCResult RecvReady(const EmbedderCreateResult& aResult);

  void ActorDestroy(ActorDestroyReason aReason) override;

 private:
  friend PTextEmbeddingParent;
  explicit TextEmbeddingParent(RefPtr<ipc::UtilityProcessKeepAlive> aKeepAlive);
  ~TextEmbeddingParent();

  // Released from ActorDestroy, so the process outlives the embedder.
  RefPtr<ipc::UtilityProcessKeepAlive> mKeepAlive;
  const RefPtr<ReadyPromise::Private> mReadyPromise =
      new ReadyPromise::Private("TextEmbeddingParent::mReadyPromise");
};

}  // namespace mozilla::hwinference

#endif  // mozilla_hwinference_TextEmbeddingParent_h
