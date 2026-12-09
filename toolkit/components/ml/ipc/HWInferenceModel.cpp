/* -*- Mode: C++; tab-width: 8; indent-tabs-mode: nil; c-basic-offset: 2 -*- */
/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

#include "HWInferenceModel.h"

#include "mozilla/dom/Blob.h"
#include "mozilla/dom/Promise.h"
#include "mozilla/hwinference/HWInferenceModelParent.h"
#include "mozilla/hwinference/HWInferenceParent.h"
#include "mozilla/hwinference/ModelFileUtils.h"

using namespace mozilla::hwinference;

namespace mozilla::dom {

NS_IMPL_CYCLE_COLLECTING_ADDREF(HWInferenceModel)
NS_IMPL_CYCLE_COLLECTING_RELEASE(HWInferenceModel)
NS_IMPL_CYCLE_COLLECTION_WRAPPERCACHE(HWInferenceModel, mGlobal)
NS_INTERFACE_MAP_BEGIN_CYCLE_COLLECTION(HWInferenceModel)
  NS_WRAPPERCACHE_INTERFACE_MAP_ENTRY
  NS_INTERFACE_MAP_ENTRY(nsISupports)
NS_INTERFACE_MAP_END

HWInferenceModel::HWInferenceModel(nsIGlobalObject* aGlobal,
                                   RefPtr<HWInferenceModelParent> aActor)
    : mGlobal(aGlobal), mActor(std::move(aActor)) {}

HWInferenceModel::~HWInferenceModel() { Terminate(); }

JSObject* HWInferenceModel::WrapObject(JSContext* aCx,
                                       JS::Handle<JSObject*> aGivenProto) {
  return HWInferenceModel_Binding::Wrap(aCx, this, aGivenProto);
}

/* static */
already_AddRefed<Promise> HWInferenceModel::Load(
    const GlobalObject& aGlobal, Blob& aFile,
    const HWInferenceModelOptions& aOptions, ErrorResult& aRv) {
  AssertIsOnMainThread();
  nsCOMPtr<nsIGlobalObject> global = do_QueryInterface(aGlobal.GetAsSupports());
  RefPtr<Promise> promise = Promise::Create(global, aRv);
  if (!promise) {
    return nullptr;
  }

  mozilla::ipc::FileDescriptor file;
  if (NS_FAILED(BlobToFileDescriptor(aFile, &file))) {
    promise->MaybeRejectWithDataError(
        "HWInferenceModel.load: the Blob is not file-backed");
    return promise.forget();
  }
  RefPtr<HWInferenceModelParent> actor = HWInferenceModelParent::Create(
      file, ToDevicePlacement(aOptions.mPlacement));
  if (!actor) {
    promise->MaybeRejectWithOperationError(
        "HWInferenceModel.load: failed to start the inference process");
    return promise.forget();
  }

  RefPtr<HWInferenceModel> model = new HWInferenceModel(global, actor);
  actor->WhenReady()->Then(
      GetMainThreadSerialEventTarget(), __func__,
      [promise, model](const ModelLoaded& aLoaded) {
        model->mDevice = aLoaded.device();
        model->mDeviceKind = aLoaded.deviceKind();
        promise->MaybeResolve(model);
      },
      [promise, model](const LoadFailure& aFailure) {
        model->Terminate();
        if (aFailure.cause == LoadFailure::Cause::ActorGone) {
          promise->MaybeRejectWithAbortError(aFailure.message);
        } else {
          promise->MaybeRejectWithNotSupportedError(aFailure.message);
        }
      });
  return promise.forget();
}

void HWInferenceModel::Terminate() {
  RefPtr<HWInferenceModelParent> actor = std::move(mActor);
  if (actor && actor->CanSend()) {
    actor->Close();
  }
}

}  // namespace mozilla::dom
