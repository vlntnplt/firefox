/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

#ifndef mozilla_llama_model_h
#define mozilla_llama_model_h

#include <cstdio>

#include "LlamaError.h"
#include "LlamaRuntimeLinker.h"
#include "ggml-backend.h"
#include "mozilla/RefPtr.h"
#include "mozilla/Result.h"
#include "mozilla/ResultVariant.h"
#include "mozilla/UniquePtr.h"
#include "mozilla/dom/HWInferenceBinding.h"
#include "nsISupportsImpl.h"
#include "nsString.h"
#include "nsTArray.h"

namespace mozilla::llama {

struct GgmlThreadpoolDeleter {
  void operator()(struct ggml_threadpool* aTp) const;
};

struct LlamaModelDeleter {
  void operator()(llama_model* aModel) const;
};

struct LlamaContextDeleter {
  void operator()(llama_context* aCtx) const;
};

using GgmlThreadpoolUPtr =
    mozilla::UniquePtr<struct ggml_threadpool, GgmlThreadpoolDeleter>;
using LlamaModelUPtr = mozilla::UniquePtr<llama_model, LlamaModelDeleter>;
using LlamaContextUPtr = mozilla::UniquePtr<llama_context, LlamaContextDeleter>;

// A ggml device that initialised for real. Its strings belong to llama.cpp,
// which stays loaded until the process exits.
struct Device {
  ggml_backend_dev_t mHandle;
  // Physical id where the backend reports one, else its name.
  const char* mId;
  const char* mDescription;
  dom::HWInferenceDeviceKind mKind;
};

// The devices of this process, enumerated and probed once.
const nsTArray<Device>& Devices(const LlamaLibWrapper* aLib);

struct LlamaLoadOptions {
  bool mUseMmap = true;
  bool mUseMlock = false;
  bool mCheckTensors = false;
  dom::HWInferencePlacement mPlacement;
};

// Loads on the first device matching aOptions.mPlacement that takes the
// model.
Result<LlamaModelUPtr, Error> LoadOnFirstDevice(
    const LlamaLibWrapper* aLib, const LlamaLoadOptions& aOptions, FILE* aFp,
    const Device** aDevice);

class LlamaModel final {
 public:
  NS_INLINE_DECL_THREADSAFE_REFCOUNTING(LlamaModel)

  static Result<RefPtr<LlamaModel>, Error> Load(
      FILE* aFp, const dom::HWInferencePlacement& aPlacement);

  llama_model* Get() const { return mModel.get(); }

  const nsCString& DeviceId() const { return mDevice; }
  dom::HWInferenceDeviceKind DeviceKind() const { return mDeviceKind; }

 private:
  LlamaModel(LlamaModelUPtr aModel, const Device& aDevice);
  ~LlamaModel() = default;

  const LlamaModelUPtr mModel;
  const nsCString mDevice;
  const dom::HWInferenceDeviceKind mDeviceKind;
};

}  // namespace mozilla::llama

#endif
