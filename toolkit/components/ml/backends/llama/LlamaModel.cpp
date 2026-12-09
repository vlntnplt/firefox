/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

#include "LlamaModel.h"

namespace mozilla::llama {

LlamaModel::LlamaModel(LlamaBackend::LlamaModelUPtr aModel,
                       const Device& aDevice)
    : mModel(std::move(aModel)),
      mDevice(aDevice.mId),
      mDeviceKind(aDevice.mKind) {}

/* static */
Result<RefPtr<LlamaModel>, Error> LlamaModel::Load(
    FILE* aFp, const dom::HWInferencePlacement& aPlacement) {
  LlamaLibWrapper* lib = LlamaRuntimeLinker::Get();
  if (!lib) {
    return Err(Error{"LlamaModel: llama.cpp is not available"_ns});
  }
  LlamaModelOptions options;
  // mmap of a descriptor needs syscalls the utility sandbox denies.
  options.mUseMmap = false;
  options.mPlacement = aPlacement;
  const Device* device = nullptr;
  auto loaded = LoadOnFirstDevice(lib, options, aFp, &device);
  if (loaded.isErr()) {
    return loaded.propagateErr();
  }
  return RefPtr<LlamaModel>(new LlamaModel(loaded.unwrap(), *device));
}

}  // namespace mozilla::llama
