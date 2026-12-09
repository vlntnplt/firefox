/* -*- Mode: C++; tab-width: 8; indent-tabs-mode: nil; c-basic-offset: 2 -*- */
/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

#include "HWInferenceModelParent.h"

#include "mozilla/hwinference/HWInferenceLog.h"
#include "mozilla/hwinference/HWInferenceParent.h"
#include "mozilla/hwinference/HWInferenceProcess.h"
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

  RefPtr<HWInferenceModelParent> model =
      new HWInferenceModelParent(std::move(keepAlive));
  process->StartModel(model, aFile, aPlacement);
  return model.forget();
}

ipc::IPCResult HWInferenceModelParent::RecvReady(
    const ModelLoadResult& aResult) {
  LOGD("[{} - {}]", fmt::ptr(this), __func__);
  if (aResult.type() == ModelLoadResult::TModelLoaded) {
    mLoaded = true;
    mReadyPromise->Resolve(aResult.get_ModelLoaded(), __func__);
  } else {
    mReadyPromise->Reject(Failure::From(aResult.get_BackendError()), __func__);
  }
  return IPC_OK();
}

void HWInferenceModelParent::Fail(Failure::Cause aCause,
                                  const nsLiteralCString& aMessage) {
  mReadyPromise->Reject(Failure{aCause, aMessage}, __func__);
  HWInferenceProcess::ReleaseAfterIdleGrace(std::move(mKeepAlive));
}

void HWInferenceModelParent::Close() {
  LOGD("[{} - {}]", fmt::ptr(this), __func__);
  mClosed = true;
  if (CanSend()) {
    (void)Send__delete__(this);
    return;
  }
  Fail(Failure::Cause::ProcessGone, "HWInferenceModel: closed"_ns);
}

void HWInferenceModelParent::LaunchFailed() {
  LOGD("[{} - {}]", fmt::ptr(this), __func__);
  Fail(Failure::Cause::ProcessUnavailable,
       "HWInferenceModel: failed to start the inference process"_ns);
}

void HWInferenceModelParent::ActorDestroy(ActorDestroyReason aReason) {
  LOGD("[{} - {}]", fmt::ptr(this), __func__);
  Fail(Failure::Cause::ProcessGone,
       "HWInferenceModel: the inference process went away"_ns);
}

#undef LOGD

}  // namespace mozilla::hwinference
