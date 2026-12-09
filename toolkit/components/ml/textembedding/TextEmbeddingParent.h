/* -*- Mode: C++; tab-width: 8; indent-tabs-mode: nil; c-basic-offset: 2 -*- */
/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

#ifndef mozilla_hwinference_TextEmbeddingParent_h
#define mozilla_hwinference_TextEmbeddingParent_h

#include "mozilla/MozPromise.h"
#include "mozilla/Result.h"
#include "mozilla/hwinference/HWInferenceFailure.h"
#include "mozilla/hwinference/PTextEmbeddingParent.h"
#include "mozilla/hwinference/TextEmbeddingTypes.h"

namespace mozilla::ipc {
class UtilityProcessKeepAlive;
}  // namespace mozilla::ipc

namespace mozilla::hwinference {

class HWInferenceModelParent;

class TextEmbeddingParent final : public PTextEmbeddingParent {
 public:
  NS_INLINE_DECL_THREADSAFE_REFCOUNTING(TextEmbeddingParent, override);

  using ReadyPromise = MozPromise<EmbedderCreated, Failure, false>;

  static mozilla::Result<RefPtr<TextEmbeddingParent>, Failure> Create(
      HWInferenceModelParent& aModel, const TextEmbeddingOptions& aOptions);

  RefPtr<ReadyPromise> WhenReady() { return mReadyPromise; }

  mozilla::ipc::IPCResult RecvReady(const EmbedderCreateResult& aResult);

  void ActorDestroy(ActorDestroyReason aReason) override;

 private:
  friend PTextEmbeddingParent;
  explicit TextEmbeddingParent(RefPtr<ipc::UtilityProcessKeepAlive> aKeepAlive);
  ~TextEmbeddingParent();

  RefPtr<ipc::UtilityProcessKeepAlive> mKeepAlive;
  const RefPtr<ReadyPromise::Private> mReadyPromise =
      new ReadyPromise::Private("TextEmbeddingParent::mReadyPromise");
};

}  // namespace mozilla::hwinference

#endif  // mozilla_hwinference_TextEmbeddingParent_h
