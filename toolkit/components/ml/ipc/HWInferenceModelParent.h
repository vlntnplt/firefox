/* -*- Mode: C++; tab-width: 8; indent-tabs-mode: nil; c-basic-offset: 2 -*- */
/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

#ifndef mozilla_hwinference_HWInferenceModelParent_h
#define mozilla_hwinference_HWInferenceModelParent_h

#include "mozilla/MozPromise.h"
#include "mozilla/hwinference/HWInferenceDeviceTypes.h"
#include "mozilla/hwinference/HWInferenceFailure.h"
#include "mozilla/hwinference/PHWInferenceModelParent.h"
#include "mozilla/ipc/FileDescriptor.h"

namespace mozilla::ipc {
class UtilityProcessKeepAlive;
}  // namespace mozilla::ipc

namespace mozilla::hwinference {

class HWInferenceModelParent final : public PHWInferenceModelParent {
 public:
  NS_INLINE_DECL_THREADSAFE_REFCOUNTING(HWInferenceModelParent, override);

  using ReadyPromise = MozPromise<ModelLoaded, Failure, false>;

  // Null when the inference process cannot be started.
  static already_AddRefed<HWInferenceModelParent> Create(
      const ipc::FileDescriptor& aFile, const DevicePlacement& aPlacement);

  // The process never came up: the actor was not constructed.
  void LaunchFailed();

  // Releases the handle. The weights live until the last consumer created
  // with this model goes.
  void Close();

  bool IsClosed() const { return mClosed; }
  bool IsLoaded() const { return mLoaded; }

  RefPtr<ReadyPromise> WhenReady() { return mReadyPromise; }

  mozilla::ipc::IPCResult RecvReady(const ModelLoadResult& aResult);

  void ActorDestroy(ActorDestroyReason aReason) override;

 private:
  friend PHWInferenceModelParent;
  explicit HWInferenceModelParent(
      RefPtr<ipc::UtilityProcessKeepAlive> aKeepAlive);
  ~HWInferenceModelParent();

  void Fail(Failure::Cause aCause, const nsLiteralCString& aMessage);

  RefPtr<ipc::UtilityProcessKeepAlive> mKeepAlive;
  bool mClosed = false;
  bool mLoaded = false;
  const RefPtr<ReadyPromise::Private> mReadyPromise =
      new ReadyPromise::Private("HWInferenceModelParent::mReadyPromise");
};

}  // namespace mozilla::hwinference

#endif  // mozilla_hwinference_HWInferenceModelParent_h
