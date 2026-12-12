/* -*- Mode: C++; tab-width: 8; indent-tabs-mode: nil; c-basic-offset: 2 -*- */
/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

#include "TextEmbeddingChild.h"

#include "mozilla/hwinference/HWInferenceLog.h"
#include "mozilla/hwinference/HWInferenceResources.h"
#include "mozilla/hwinference/ThreadPlacement.h"
#include "mozilla/llama/LlamaEmbedder.h"
#include "mozilla/ml/MLProfilerMarkers.h"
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
      mModel(std::move(aModel)) {
  MOZ_ASSERT(mModel);
}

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
  llama::LlamaEmbedderOptions options;
  options.mNumThreads = mOptions.numThreads();
  options.mCpus = CpusToPin(mOptions.numThreads(), mOptions.cpus());
  mPinned = !options.mCpus.IsEmpty();
  auto created = llama::LlamaEmbedder::Create(mModel, options);
  if (created.isErr()) {
    llama::Error error = created.unwrapErr();
    return BackendError(error.mKind, error.mMessage);
  }
  mEmbedder = created.unwrap();
  LOGD("[{} - {}] {} dimensions, {} tokens, {} threads on {} CPUs",
       fmt::ptr(this), __func__, mEmbedder->Dimension(),
       mEmbedder->ContextSize(), mOptions.numThreads(), options.mCpus.Length());
  return EmbedderCreated(mEmbedder->Dimension());
}

EmbedResponse TextEmbeddingChild::EmbedOnThread(
    const nsTArray<nsCString>& aTexts, uint32_t aMaxTokens) {
  MOZ_ASSERT(mThread->IsOnCurrentThread());
  if (!mEmbedder) {
    return BackendError(llama::ErrorKind::Failed,
                        "TextEmbedder: no context"_ns);
  }
  ResourceSnapshot resourcesBefore = SampleResources();
  const TimeStamp start = TimeStamp::Now();
  nsTArray<Embedding> embeddings(aTexts.Length());
  uint32_t inputTokens = 0;
  for (const nsCString& text : aTexts) {
    if (mShutdown) {
      return BackendError(llama::ErrorKind::Failed,
                          "TextEmbedder: terminated"_ns);
    }
    uint32_t tokens = 0;
    auto embedding = mEmbedder->Embed(text, aMaxTokens, &tokens);
    if (embedding.isErr()) {
      llama::Error error = embedding.unwrapErr();
      return BackendError(error.mKind, error.mMessage);
    }
    embeddings.AppendElement(Embedding(embedding.unwrap()));
    inputTokens += tokens;
  }
  PROFILER_MARKER(ML_TEXT_EMBEDDING_TRACK, ML_INFERENCE,
                  MarkerTiming::IntervalUntilNowFrom(start), MLEmbedMarker,
                  ProfilerString8View(mOptions.purpose()),
                  static_cast<uint32_t>(aTexts.Length()), inputTokens,
                  mOptions.numThreads(), mPinned);
  return EmbedResult(std::move(embeddings), inputTokens,
                     ResourceUsage(resourcesBefore, SampleResources()));
}

ipc::IPCResult TextEmbeddingChild::RecvEmbed(nsTArray<nsCString>&& aTexts,
                                             uint32_t aMaxTokens,
                                             EmbedResolver&& aResolve) {
  MOZ_ASSERT(mActorThread->IsOnCurrentThread());
  LOGD("[{} - {}] {} text(s)", fmt::ptr(this), __func__, aTexts.Length());
  MOZ_ALWAYS_SUCCEEDS(mThread->Dispatch(NS_NewRunnableFunction(
      "TextEmbeddingChild::Embed",
      [self = RefPtr{this}, texts = std::move(aTexts), aMaxTokens,
       resolve = std::move(aResolve)]() mutable {
        EmbedResponse response = self->EmbedOnThread(texts, aMaxTokens);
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
  MOZ_ALWAYS_SUCCEEDS(mThread->Dispatch(NS_NewRunnableFunction(
      "TextEmbeddingChild::ReleaseEmbedder", [self = RefPtr{this}] {
        self->mEmbedder = nullptr;
        self->mModel = nullptr;
      })));
  mThread->AsyncShutdown();
}

#undef LOGD

}  // namespace mozilla::hwinference
