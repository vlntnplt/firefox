/* -*- Mode: C++; tab-width: 8; indent-tabs-mode: nil; c-basic-offset: 2 -*- */
/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

#ifndef mozilla_hwinference_TextEmbeddingChild_h
#define mozilla_hwinference_TextEmbeddingChild_h

#include "mozilla/Atomics.h"
#include "mozilla/UniquePtr.h"
#include "mozilla/hwinference/PTextEmbeddingChild.h"
#include "mozilla/hwinference/TextEmbeddingTypes.h"
#include "nsCOMPtr.h"
#include "nsIThread.h"

namespace mozilla::llama {
class LlamaEmbedder;
class LlamaModel;
}  // namespace mozilla::llama

namespace mozilla::hwinference {

// Utility-process side of one embedder: a LlamaEmbedder on a thread of its
// own, over the weights of the model it was opened on. Embedders run in
// parallel.
class TextEmbeddingChild final : public PTextEmbeddingChild {
 public:
  NS_INLINE_DECL_THREADSAFE_REFCOUNTING(TextEmbeddingChild, override);

  // aModel is null when the model has not loaded.
  TextEmbeddingChild(RefPtr<llama::LlamaModel> aModel,
                     const TextEmbeddingOptions& aOptions);

  // Call once the actor is bound; reports the outcome with Ready.
  void Initialize();

  mozilla::ipc::IPCResult RecvEmbed(nsTArray<nsCString>&& aTexts,
                                    EmbedResolver&& aResolve);

  void ActorDestroy(ActorDestroyReason aReason) override;

 private:
  friend PTextEmbeddingChild;
  ~TextEmbeddingChild();

  // Runs on mThread.
  EmbedderCreateResult CreateOnThread();
  EmbedResponse EmbedOnThread(const nsTArray<nsCString>& aTexts);

  const TextEmbeddingOptions mOptions;

  // The context is confined to this thread.
  const nsCOMPtr<nsIThread> mThread;
  // The utility main thread owns IPC; it never runs the backend.
  const nsCOMPtr<nsISerialEventTarget> mActorThread;

  // mThread only.
  RefPtr<llama::LlamaModel> mModel;
  UniquePtr<llama::LlamaEmbedder> mEmbedder;

  Atomic<bool> mShutdown{false};
};

}  // namespace mozilla::hwinference

#endif  // mozilla_hwinference_TextEmbeddingChild_h
