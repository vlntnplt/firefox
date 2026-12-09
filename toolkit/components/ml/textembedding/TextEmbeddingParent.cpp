/* -*- Mode: C++; tab-width: 8; indent-tabs-mode: nil; c-basic-offset: 2 -*- */
/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

#include "TextEmbeddingParent.h"

#include "mozilla/hwinference/HWInferenceLog.h"
#include "mozilla/hwinference/HWInferenceModelParent.h"
#include "mozilla/hwinference/HWInferenceParent.h"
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

static constexpr auto kProcessGone =
    "TextEmbedder: the inference process went away"_ns;

/* static */
mozilla::Result<RefPtr<TextEmbeddingParent>, Failure>
TextEmbeddingParent::Create(HWInferenceModelParent& aModel,
                            const TextEmbeddingOptions& aOptions) {
  AssertIsOnMainThread();
  if (!aModel.CanSend()) {
    return Err(Failure{Failure::Cause::ProcessGone, kProcessGone});
  }
  if (!aModel.IsLoaded()) {
    return Err(Failure{Failure::Cause::BadData,
                       "TextEmbedder: the model is not loaded"_ns});
  }
  RefPtr<ipc::UtilityProcessKeepAlive> keepAlive =
      HWInferenceProcess::AcquireBrowser();
  if (!keepAlive) {
    return Err(
        Failure{Failure::Cause::ProcessUnavailable,
                "TextEmbedder: failed to start the inference process"_ns});
  }

  ipc::Endpoint<PTextEmbeddingParent> parentEnd;
  ipc::Endpoint<PTextEmbeddingChild> childEnd;
  MOZ_ALWAYS_SUCCEEDS(PTextEmbedding::CreateEndpoints(&parentEnd, &childEnd));
  RefPtr<TextEmbeddingParent> embedder =
      new TextEmbeddingParent(std::move(keepAlive));
  MOZ_ALWAYS_TRUE(parentEnd.Bind(embedder));
  auto* process = static_cast<HWInferenceParent*>(aModel.Manager());
  (void)process->SendNewTextEmbedding(std::move(childEnd), WrapNotNull(&aModel),
                                      aOptions);
  return embedder;
}

ipc::IPCResult TextEmbeddingParent::RecvReady(
    const EmbedderCreateResult& aResult) {
  LOGD("[{} - {}]", fmt::ptr(this), __func__);
  if (aResult.type() == EmbedderCreateResult::TEmbedderCreated) {
    mReadyPromise->Resolve(aResult.get_EmbedderCreated(), __func__);
  } else {
    mReadyPromise->Reject(Failure::From(aResult.get_BackendError()), __func__);
  }
  return IPC_OK();
}

void TextEmbeddingParent::ActorDestroy(ActorDestroyReason aReason) {
  LOGD("[{} - {}]", fmt::ptr(this), __func__);
  mReadyPromise->Reject(Failure{Failure::Cause::ProcessGone, kProcessGone},
                        __func__);
  HWInferenceProcess::ReleaseAfterIdleGrace(std::move(mKeepAlive));
}

#undef LOGD

}  // namespace mozilla::hwinference
