/* -*- Mode: C++; tab-width: 8; indent-tabs-mode: nil; c-basic-offset: 2 -*- */
/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

#ifndef mozilla_hwinference_HWInferenceModelChild_h
#define mozilla_hwinference_HWInferenceModelChild_h

#include "mozilla/hwinference/HWInferenceDeviceTypes.h"
#include "mozilla/hwinference/PHWInferenceModelChild.h"
#include "mozilla/ipc/FileDescriptor.h"

namespace mozilla::llama {
class LlamaModel;
}  // namespace mozilla::llama

namespace mozilla::hwinference {

// Utility-process side of one model: the weights, for the tasks opened on
// this actor to share.
class HWInferenceModelChild final : public PHWInferenceModelChild {
 public:
  NS_INLINE_DECL_THREADSAFE_REFCOUNTING(HWInferenceModelChild, override);

  HWInferenceModelChild();

  // Call once the actor is bound; reports the outcome with Ready.
  void Load(const ipc::FileDescriptor& aFile,
            const DevicePlacement& aPlacement);

  mozilla::ipc::IPCResult RecvNewTextEmbedding(
      Endpoint<PTextEmbeddingChild>&& aEndpoint,
      const TextEmbeddingOptions& aOptions);

  void ActorDestroy(ActorDestroyReason aReason) override;

 private:
  friend PHWInferenceModelChild;
  ~HWInferenceModelChild();

  // Null until loaded. Actor thread only.
  RefPtr<llama::LlamaModel> mModel;
};

}  // namespace mozilla::hwinference

#endif  // mozilla_hwinference_HWInferenceModelChild_h
