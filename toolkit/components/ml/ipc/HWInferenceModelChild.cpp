/* -*- Mode: C++; tab-width: 8; indent-tabs-mode: nil; c-basic-offset: 2 -*- */
/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

#include "HWInferenceModelChild.h"

#include "mozilla/ScopeExit.h"
#include "mozilla/hwinference/HWInferenceLog.h"
#include "mozilla/hwinference/ModelFileUtils.h"
#include "mozilla/hwinference/TextEmbeddingChild.h"
#include "mozilla/llama/LlamaModel.h"
#include "nsThreadUtils.h"

namespace mozilla::hwinference {

#define LOGD(fmt, ...) \
  MOZ_LOG_FMT(gHWInferenceLog, LogLevel::Debug, fmt, ##__VA_ARGS__)

using ModelResult = Result<RefPtr<llama::LlamaModel>, llama::Error>;

HWInferenceModelChild::HWInferenceModelChild() = default;

HWInferenceModelChild::~HWInferenceModelChild() = default;

static ModelResult LoadModel(const ipc::FileDescriptor& aFile,
                             const DevicePlacement& aPlacement) {
  FILE* fp = OpenModelFile(aFile);
  if (!fp) {
    return Err(
        llama::Error{"HWInferenceModel: failed to open the model file"_ns});
  }
  auto closeFp = MakeScopeExit([fp] { fclose(fp); });
  dom::HWInferencePlacement placement;
  MOZ_RELEASE_ASSERT(
      placement.mDevices.AppendElements(aPlacement.devices(), fallible));
  MOZ_RELEASE_ASSERT(
      placement.mKinds.AppendElements(aPlacement.kinds(), fallible));
  return llama::LlamaModel::Load(fp, placement);
}

void HWInferenceModelChild::Load(const ipc::FileDescriptor& aFile,
                                 const DevicePlacement& aPlacement) {
  LOGD("[{} - {}]", fmt::ptr(this), __func__);
  // Reading the weights blocks: keep it off the thread the actors live on.
  MOZ_ALWAYS_SUCCEEDS(NS_DispatchBackgroundTask(
      NS_NewRunnableFunction(
          "HWInferenceModelChild::Load",
          [self = RefPtr{this},
           actorThread = nsCOMPtr{GetCurrentSerialEventTarget()}, file = aFile,
           placement = aPlacement]() mutable {
            ModelResult loaded = LoadModel(file, placement);
            MOZ_ALWAYS_SUCCEEDS(actorThread->Dispatch(NS_NewRunnableFunction(
                "HWInferenceModelChild::Ready",
                [self = std::move(self), loaded = std::move(loaded)]() mutable {
                  // Closed during the load: the weights go with this task.
                  if (!self->CanSend()) {
                    return;
                  }
                  if (loaded.isErr()) {
                    (void)self->SendReady(
                        ModelLoadError(loaded.unwrapErr().mMessage));
                    return;
                  }
                  self->mModel = loaded.unwrap();
                  (void)self->SendReady(ModelLoaded(
                      self->mModel->DeviceId(), self->mModel->DeviceKind()));
                })));
          }),
      NS_DISPATCH_EVENT_MAY_BLOCK));
}

ipc::IPCResult HWInferenceModelChild::RecvNewTextEmbedding(
    Endpoint<PTextEmbeddingChild>&& aEndpoint,
    const TextEmbeddingOptions& aOptions) {
  LOGD("[{} - {}]", fmt::ptr(this), __func__);
  RefPtr<TextEmbeddingChild> actor = new TextEmbeddingChild(mModel, aOptions);
  if (!aEndpoint.Bind(actor)) {
    return IPC_FAIL(this, "Failed to bind TextEmbeddingChild");
  }
  actor->Initialize();
  return IPC_OK();
}

void HWInferenceModelChild::ActorDestroy(ActorDestroyReason aReason) {
  LOGD("[{} - {}]", fmt::ptr(this), __func__);
  if (!mModel) {
    return;
  }
  // Freeing the weights on the actor thread would stall every actor in the
  // process behind it.
  MOZ_ALWAYS_SUCCEEDS(NS_DispatchBackgroundTask(NS_NewRunnableFunction(
      "HWInferenceModelChild::ReleaseModel",
      [model = std::move(mModel)]() mutable { model = nullptr; })));
}

#undef LOGD

}  // namespace mozilla::hwinference
