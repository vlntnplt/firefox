/* -*- Mode: C++; tab-width: 8; indent-tabs-mode: nil; c-basic-offset: 2 -*- */
/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

#include "TextGenerationParent.h"

#include "mozilla/hwinference/HWInferenceProcess.h"
#include "mozilla/hwinference/HWInferenceLog.h"
#include "mozilla/hwinference/HWInferenceParent.h"
#include "mozilla/ipc/Endpoint.h"
#include "mozilla/ipc/UtilityProcessManager.h"

namespace mozilla::hwinference {

#define LOGD(fmt, ...) \
  MOZ_LOG_FMT(gHWInferenceLog, LogLevel::Debug, fmt, ##__VA_ARGS__)

TextGenerationParent::TextGenerationParent(
    RefPtr<ipc::UtilityProcessKeepAlive> aKeepAlive, bool aProcessReused)
    : mKeepAlive(std::move(aKeepAlive)), mProcessReused(aProcessReused) {}

TextGenerationParent::~TextGenerationParent() = default;

/* static */
already_AddRefed<TextGenerationParent> TextGenerationParent::Create(
    const ipc::FileDescriptor& aModel, const TextGenerationOptions& aOptions) {
  AssertIsOnMainThread();
  bool processReused = false;
  RefPtr<ipc::UtilityProcessKeepAlive> keepAlive =
      HWInferenceProcess::AcquireBrowser(&processReused);
  if (!keepAlive) {
    return nullptr;
  }
  RefPtr<HWInferenceParent> process = HWInferenceProcess::Browser().Actor();

  ipc::Endpoint<PTextGenerationParent> parentEnd;
  ipc::Endpoint<PTextGenerationChild> childEnd;
  MOZ_ALWAYS_SUCCEEDS(PTextGeneration::CreateEndpoints(&parentEnd, &childEnd));
  RefPtr<TextGenerationParent> generator =
      new TextGenerationParent(std::move(keepAlive), processReused);
  MOZ_ALWAYS_TRUE(parentEnd.Bind(generator));
  process->StartTextGeneration(std::move(childEnd), aModel, aOptions);
  return generator.forget();
}

RefPtr<TextGenerationParent::ReadyPromise> TextGenerationParent::WhenReady() {
  if (mLoaded) {
    return ReadyPromise::CreateAndResolve(*mLoaded, __func__);
  }
  if (mLoadFailure) {
    return ReadyPromise::CreateAndReject(*mLoadFailure, __func__);
  }
  return mReadyPromise.Ensure(__func__);
}

ipc::IPCResult TextGenerationParent::RecvReady(const LoadResult& aResult) {
  LOGD("[{} - {}]", fmt::ptr(this), __func__);
  if (aResult.type() == LoadResult::TLoadSuccess) {
    LOGD("[{} - {}] loaded on {}", fmt::ptr(this), __func__,
         aResult.get_LoadSuccess().device());
    mLoaded = Some(aResult.get_LoadSuccess());
    mReadyPromise.ResolveIfExists(*mLoaded, __func__);
  } else {
    mLoadFailure = Some(LoadFailure{LoadFailure::Cause::Backend,
                                    aResult.get_LoadError().message()});
    mReadyPromise.RejectIfExists(*mLoadFailure, __func__);
  }
  return IPC_OK();
}

ipc::IPCResult TextGenerationParent::RecvDelta(const nsCString& aText) {
  LOGD("[{} - {}]", fmt::ptr(this), __func__);
  // Keep the callable alive while it's being used.
  const DeltaHandler handler = mDeltaHandler;
  if (handler) {
    handler(aText);
  }
  return IPC_OK();
}

void TextGenerationParent::ActorDestroy(ActorDestroyReason aReason) {
  LOGD("[{} - {}]", fmt::ptr(this), __func__);
  if (mLoaded.isNothing() && mLoadFailure.isNothing()) {
    mLoadFailure = Some(LoadFailure{LoadFailure::Cause::ActorGone,
                                    "TextGenerator: actor destroyed"_ns});
    mReadyPromise.RejectIfExists(*mLoadFailure, __func__);
  }
  HWInferenceProcess::ReleaseAfterIdleGrace(std::move(mKeepAlive));
}

#undef LOGD

}  // namespace mozilla::hwinference
