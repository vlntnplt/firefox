/* -*- Mode: C++; tab-width: 8; indent-tabs-mode: nil; c-basic-offset: 2 -*- */
/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

#ifndef mozilla_dom_HWInferenceModel_h
#define mozilla_dom_HWInferenceModel_h

#include "mozilla/ErrorResult.h"
#include "mozilla/dom/BindingDeclarations.h"
#include "mozilla/dom/HWInferenceBinding.h"
#include "mozilla/dom/HWInferenceModelBinding.h"
#include "nsCycleCollectionParticipant.h"
#include "nsIGlobalObject.h"
#include "nsString.h"
#include "nsWrapperCache.h"

namespace mozilla::hwinference {
class HWInferenceModelParent;
}  // namespace mozilla::hwinference

namespace mozilla::dom {

class Blob;
class Promise;

// Chrome-JS wrapper over one PHWInferenceModel actor. Main thread only.
class HWInferenceModel final : public nsISupports, public nsWrapperCache {
 public:
  NS_DECL_CYCLE_COLLECTING_ISUPPORTS
  NS_DECL_CYCLE_COLLECTION_WRAPPERCACHE_CLASS(HWInferenceModel)

  static already_AddRefed<Promise> Load(const GlobalObject& aGlobal,
                                        Blob& aFile,
                                        const HWInferenceModelOptions& aOptions,
                                        ErrorResult& aRv);

  void Terminate();

  void GetDevice(nsACString& aDevice) const { aDevice = mDevice; }

  HWInferenceDeviceKind DeviceKind() const { return mDeviceKind; }

  // For the tasks created on the model. Null once terminated.
  hwinference::HWInferenceModelParent* Actor() const { return mActor; }

  nsIGlobalObject* GetParentObject() const { return mGlobal; }
  JSObject* WrapObject(JSContext* aCx,
                       JS::Handle<JSObject*> aGivenProto) override;

 private:
  HWInferenceModel(nsIGlobalObject* aGlobal,
                   RefPtr<hwinference::HWInferenceModelParent> aActor);
  ~HWInferenceModel();

  nsCOMPtr<nsIGlobalObject> mGlobal;
  // Null once terminated.
  RefPtr<hwinference::HWInferenceModelParent> mActor;
  nsCString mDevice;
  HWInferenceDeviceKind mDeviceKind = HWInferenceDeviceKind::Cpu;
};

}  // namespace mozilla::dom

#endif  // mozilla_dom_HWInferenceModel_h
