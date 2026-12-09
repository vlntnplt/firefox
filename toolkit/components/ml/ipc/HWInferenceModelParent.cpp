/* -*- Mode: C++; tab-width: 8; indent-tabs-mode: nil; c-basic-offset: 2 -*- */
/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

#include "HWInferenceModelParent.h"

#include "mozilla/hwinference/HWInferenceLog.h"
#include "mozilla/hwinference/HWInferenceParent.h"
#include "mozilla/hwinference/HWInferenceProcess.h"
#include "mozilla/ipc/Endpoint.h"
#include "mozilla/ipc/UtilityProcessManager.h"

namespace mozilla::hwinference {

#define LOGD(fmt, ...) \
  MOZ_LOG_FMT(gHWInferenceLog, LogLevel::Debug, fmt, ##__VA_ARGS__)

HWInferenceModelParent::HWInferenceModelParent(
    RefPtr<ipc::UtilityProcessKeepAlive> aKeepAlive)
    : mKeepAlive(std::move(aKeepAlive)) {}

HWInferenceModelParent::~HWInferenceModelParent() = default;

/* static */
already_AddRefed<HWInferenceModelParent> HWInferenceModelParent::Create(
    const ipc::FileDescriptor& aFile, const DevicePlacement& aPlacement) {
  AssertIsOnMainThread();
  RefPtr<ipc::UtilityProcessKeepAlive> keepAlive =
      HWInferenceProcess::AcquireBrowser();
  if (!keepAlive) {
    return nullptr;
  }
  RefPtr<HWInferenceParent> process = HWInferenceProcess::Browser().Actor();

  ipc::Endpoint<PHWInferenceModelParent> parentEnd;
  ipc::Endpoint<PHWInferenceModelChild> childEnd;
  MOZ_ALWAYS_SUCCEEDS(
      PHWInferenceModel::CreateEndpoints(&parentEnd, &childEnd));
  RefPtr<HWInferenceModelParent> model =
      new HWInferenceModelParent(std::move(keepAlive));
  MOZ_ALWAYS_TRUE(parentEnd.Bind(model));
  process->StartModel(std::move(childEnd), aFile, aPlacement);
  return model.forget();
}

ipc::IPCResult HWInferenceModelParent::RecvReady(
    const ModelLoadResult& aResult) {
  LOGD("[{} - {}]", fmt::ptr(this), __func__);
  if (aResult.type() == ModelLoadResult::TModelLoaded) {
    mReadyPromise->Resolve(aResult.get_ModelLoaded(), __func__);
  } else {
    mReadyPromise->Reject(LoadFailure{LoadFailure::Cause::Backend,
                                      aResult.get_ModelLoadError().message()},
                          __func__);
  }
  return IPC_OK();
}

void HWInferenceModelParent::ActorDestroy(ActorDestroyReason aReason) {
  LOGD("[{} - {}]", fmt::ptr(this), __func__);
  // A no-op once the load has reported.
  mReadyPromise->Reject(
      LoadFailure{LoadFailure::Cause::ActorGone,
                  "HWInferenceModel: the inference process went away"_ns},
      __func__);
  HWInferenceProcess::ReleaseAfterIdleGrace(std::move(mKeepAlive));
}

#undef LOGD

}  // namespace mozilla::hwinference
