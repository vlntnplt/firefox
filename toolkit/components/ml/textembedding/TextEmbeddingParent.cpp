/* -*- Mode: C++; tab-width: 8; indent-tabs-mode: nil; c-basic-offset: 2 -*- */
/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

#include "TextEmbeddingParent.h"

#include "mozilla/hwinference/HWInferenceLog.h"
#include "mozilla/hwinference/HWInferenceProcess.h"
#include "mozilla/ipc/Endpoint.h"
#include "mozilla/ipc/UtilityProcessManager.h"

namespace mozilla::hwinference {

#define LOGD(fmt, ...) \
  MOZ_LOG_FMT(gHWInferenceLog, LogLevel::Debug, fmt, ##__VA_ARGS__)

TextEmbeddingParent::TextEmbeddingParent(
    RefPtr<ipc::UtilityProcessKeepAlive> aKeepAlive)
    : mKeepAlive(std::move(aKeepAlive)) {}

TextEmbeddingParent::~TextEmbeddingParent() = default;

/* static */
already_AddRefed<TextEmbeddingParent> TextEmbeddingParent::Create(
    HWInferenceModelParent& aModel, const TextEmbeddingOptions& aOptions) {
  AssertIsOnMainThread();
  if (!aModel.CanSend()) {
    return nullptr;
  }
  // The model keeps its process up, so this starts none.
  RefPtr<ipc::UtilityProcessKeepAlive> keepAlive =
      HWInferenceProcess::Browser().Acquire();
  if (!keepAlive) {
    return nullptr;
  }

  ipc::Endpoint<PTextEmbeddingParent> parentEnd;
  ipc::Endpoint<PTextEmbeddingChild> childEnd;
  MOZ_ALWAYS_SUCCEEDS(PTextEmbedding::CreateEndpoints(&parentEnd, &childEnd));
  RefPtr<TextEmbeddingParent> embedder =
      new TextEmbeddingParent(std::move(keepAlive));
  MOZ_ALWAYS_TRUE(parentEnd.Bind(embedder));
  (void)aModel.SendNewTextEmbedding(std::move(childEnd), aOptions);
  return embedder.forget();
}

ipc::IPCResult TextEmbeddingParent::RecvReady(
    const EmbedderCreateResult& aResult) {
  LOGD("[{} - {}]", fmt::ptr(this), __func__);
  if (aResult.type() == EmbedderCreateResult::TEmbedderCreated) {
    mReadyPromise->Resolve(aResult.get_EmbedderCreated(), __func__);
  } else {
    mReadyPromise->Reject(LoadFailure{LoadFailure::Cause::Backend,
                                      aResult.get_EmbedderError().message()},
                          __func__);
  }
  return IPC_OK();
}

void TextEmbeddingParent::ActorDestroy(ActorDestroyReason aReason) {
  LOGD("[{} - {}]", fmt::ptr(this), __func__);
  // A no-op once the creation has reported.
  mReadyPromise->Reject(
      LoadFailure{LoadFailure::Cause::ActorGone,
                  "TextEmbedder: the inference process went away"_ns},
      __func__);
  HWInferenceProcess::ReleaseAfterIdleGrace(std::move(mKeepAlive));
}

#undef LOGD

}  // namespace mozilla::hwinference
