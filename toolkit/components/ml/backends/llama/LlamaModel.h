/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

#ifndef mozilla_llama_model_h
#define mozilla_llama_model_h

#include <cstdio>

#include "LlamaBackend.h"
#include "mozilla/RefPtr.h"
#include "mozilla/Result.h"
#include "nsISupportsImpl.h"
#include "nsString.h"

namespace mozilla::llama {

// The weights of one model on one device. Immutable once loaded, so any
// number of contexts can use it from any thread.
class LlamaModel final {
 public:
  NS_INLINE_DECL_THREADSAFE_REFCOUNTING(LlamaModel)

  // Loads on the first device of aPlacement that takes the model.
  static Result<RefPtr<LlamaModel>, Error> Load(
      FILE* aFp, const dom::HWInferencePlacement& aPlacement);

  llama_model* Get() const { return mModel.get(); }

  // Id of the device that loaded the model.
  const nsCString& DeviceId() const { return mDevice; }
  dom::HWInferenceDeviceKind DeviceKind() const { return mDeviceKind; }

 private:
  LlamaModel(LlamaBackend::LlamaModelUPtr aModel, const Device& aDevice);
  ~LlamaModel() = default;

  const LlamaBackend::LlamaModelUPtr mModel;
  const nsCString mDevice;
  const dom::HWInferenceDeviceKind mDeviceKind;
};

}  // namespace mozilla::llama

#endif
