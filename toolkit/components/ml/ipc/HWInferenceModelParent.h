/* -*- Mode: C++; tab-width: 8; indent-tabs-mode: nil; c-basic-offset: 2 -*- */
/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

#ifndef mozilla_hwinference_HWInferenceModelParent_h
#define mozilla_hwinference_HWInferenceModelParent_h

#include "mozilla/MozPromise.h"
#include "mozilla/hwinference/HWInferenceDeviceTypes.h"
#include "mozilla/hwinference/PHWInferenceModelParent.h"
#include "mozilla/ipc/FileDescriptor.h"

namespace mozilla::ipc {
class UtilityProcessKeepAlive;
}  // namespace mozilla::ipc

namespace mozilla::hwinference {

// Why a model or a task on it never became usable: the backend refused it, or
// the process went away before reporting.
struct LoadFailure {
  enum class Cause { Backend, ActorGone };
  Cause cause;
  nsCString message;
};

// Main-process side of one model. Main thread only.
class HWInferenceModelParent final : public PHWInferenceModelParent {
 public:
  NS_INLINE_DECL_THREADSAFE_REFCOUNTING(HWInferenceModelParent, override);

  using ReadyPromise = MozPromise<ModelLoaded, LoadFailure, false>;

  // A model on the browser HWInference process, launched if needed: aFile is
  // the model file the parent opened. Null if the process cannot be launched.
  // The caller ends it with Close().
  static already_AddRefed<HWInferenceModelParent> Create(
      const ipc::FileDescriptor& aFile, const DevicePlacement& aPlacement);

  // Settles once the load has finished.
  RefPtr<ReadyPromise> WhenReady() { return mReadyPromise; }

  mozilla::ipc::IPCResult RecvReady(const ModelLoadResult& aResult);

  void ActorDestroy(ActorDestroyReason aReason) override;

 private:
  friend PHWInferenceModelParent;
  explicit HWInferenceModelParent(
      RefPtr<ipc::UtilityProcessKeepAlive> aKeepAlive);
  ~HWInferenceModelParent();

  // Released from ActorDestroy, so the process outlives the model.
  RefPtr<ipc::UtilityProcessKeepAlive> mKeepAlive;
  const RefPtr<ReadyPromise::Private> mReadyPromise =
      new ReadyPromise::Private("HWInferenceModelParent::mReadyPromise");
};

}  // namespace mozilla::hwinference

#endif  // mozilla_hwinference_HWInferenceModelParent_h
