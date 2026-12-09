/* -*- Mode: C++; tab-width: 8; indent-tabs-mode: nil; c-basic-offset: 2 -*- */
/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

#include "TextEmbeddingChild.h"

#include "mozilla/hwinference/HWInferenceLog.h"
#include "mozilla/hwinference/HWInferenceResources.h"
#include "mozilla/llama/LlamaEmbedder.h"
#include "nsThreadUtils.h"

namespace mozilla::hwinference {

#define LOGD(fmt, ...) \
  MOZ_LOG_FMT(gHWInferenceLog, LogLevel::Debug, fmt, ##__VA_ARGS__)

static already_AddRefed<nsIThread> NewEmbedderThread() {
  nsCOMPtr<nsIThread> thread;
  MOZ_ALWAYS_SUCCEEDS(
      NS_NewNamedThread("TextEmbedder", getter_AddRefs(thread)));
  return thread.forget();
}

TextEmbeddingChild::TextEmbeddingChild(RefPtr<llama::LlamaModel> aModel,
                                       const TextEmbeddingOptions& aOptions)
    : mOptions(aOptions),
      mThread(NewEmbedderThread()),
      mActorThread(GetCurrentSerialEventTarget()),
      mModel(std::move(aModel)) {}

TextEmbeddingChild::~TextEmbeddingChild() = default;

void TextEmbeddingChild::Initialize() {
  MOZ_ASSERT(mActorThread->IsOnCurrentThread());
  MOZ_ALWAYS_SUCCEEDS(mThread->Dispatch(NS_NewRunnableFunction(
      "TextEmbeddingChild::Create", [self = RefPtr{this}] {
        EmbedderCreateResult result = self->CreateOnThread();
        MOZ_ALWAYS_SUCCEEDS(self->mActorThread->Dispatch(NS_NewRunnableFunction(
            "TextEmbeddingChild::Ready", [self, result = std::move(result)] {
              if (self->CanSend()) {
                (void)self->SendReady(result);
              }
            })));
      })));
}

EmbedderCreateResult TextEmbeddingChild::CreateOnThread() {
  MOZ_ASSERT(mThread->IsOnCurrentThread());
  if (!mModel) {
    return EmbedderError("TextEmbedder: the model is not loaded"_ns);
  }
  llama::LlamaEmbedderOptions options;
  options.mMaxTokens = mOptions.maxTokens();
  options.mNumThreads = mOptions.numThreads();
  auto created = llama::LlamaEmbedder::Create(mModel, options);
  if (created.isErr()) {
    return EmbedderError(created.unwrapErr().mMessage);
  }
  mEmbedder = created.unwrap();
  LOGD("[{} - {}] {} dimensions, {} tokens, {} threads", fmt::ptr(this),
       __func__, mEmbedder->Dimension(), mEmbedder->MaxTokens(),
       mOptions.numThreads());
  return EmbedderCreated(mEmbedder->Dimension());
}

EmbedResponse TextEmbeddingChild::EmbedOnThread(
    const nsTArray<nsCString>& aTexts) {
  MOZ_ASSERT(mThread->IsOnCurrentThread());
  if (!mEmbedder) {
    return EmbedderError("TextEmbedder: no context"_ns);
  }
  ResourceSnapshot resourcesBefore = SampleResources();
  nsTArray<Embedding> embeddings(aTexts.Length());
  for (const nsCString& text : aTexts) {
    if (mShutdown) {
      return EmbedderError("TextEmbedder: terminated"_ns);
    }
    auto embedding = mEmbedder->Embed(text);
    if (embedding.isErr()) {
      return EmbedderError(embedding.unwrapErr().mMessage);
    }
    embeddings.AppendElement(Embedding(embedding.unwrap()));
  }
  return EmbedResult(std::move(embeddings),
                     ResourceUsage(resourcesBefore, SampleResources()));
}

ipc::IPCResult TextEmbeddingChild::RecvEmbed(nsTArray<nsCString>&& aTexts,
                                             EmbedResolver&& aResolve) {
  MOZ_ASSERT(mActorThread->IsOnCurrentThread());
  LOGD("[{} - {}] {} text(s)", fmt::ptr(this), __func__, aTexts.Length());
  MOZ_ALWAYS_SUCCEEDS(mThread->Dispatch(NS_NewRunnableFunction(
      "TextEmbeddingChild::Embed",
      [self = RefPtr{this}, texts = std::move(aTexts),
       resolve = std::move(aResolve)]() mutable {
        EmbedResponse response = self->EmbedOnThread(texts);
        MOZ_ALWAYS_SUCCEEDS(self->mActorThread->Dispatch(
            NS_NewRunnableFunction("TextEmbeddingChild::EmbedReply",
                                   [self, response = std::move(response),
                                    resolve = std::move(resolve)] {
                                     if (self->CanSend()) {
                                       resolve(response);
                                     }
                                   })));
      })));
  return IPC_OK();
}

void TextEmbeddingChild::ActorDestroy(ActorDestroyReason aReason) {
  MOZ_ASSERT(mActorThread->IsOnCurrentThread());
  LOGD("[{} - {}]", fmt::ptr(this), __func__);
  mShutdown = true;
  // Freeing the context, and the weights if this is their last user, on the
  // actor thread would stall every actor in the process behind it.
  MOZ_ALWAYS_SUCCEEDS(mThread->Dispatch(NS_NewRunnableFunction(
      "TextEmbeddingChild::ReleaseEmbedder", [self = RefPtr{this}] {
        self->mEmbedder = nullptr;
        self->mModel = nullptr;
      })));
  mThread->AsyncShutdown();
}

#undef LOGD

}  // namespace mozilla::hwinference
