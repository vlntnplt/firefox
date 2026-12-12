/* -*- Mode: C++; tab-width: 8; indent-tabs-mode: nil; c-basic-offset: 2 -*- */
/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

#include "TextEmbedder.h"

#include "ggml.h"

#include "mozilla/dom/HWInferenceModel.h"
#include "mozilla/hwinference/HWInferenceModelParent.h"
#include "mozilla/dom/Promise.h"
#include "mozilla/dom/RootedDictionary.h"
#include "mozilla/dom/ScriptSettings.h"
#include "mozilla/dom/TypedArray.h"
#include "mozilla/hwinference/TextEmbeddingParent.h"
#include "mozilla/hwinference/ThreadPlacement.h"

using namespace mozilla::hwinference;

namespace mozilla::dom {

NS_IMPL_CYCLE_COLLECTING_ADDREF(TextEmbedder)
NS_IMPL_CYCLE_COLLECTING_RELEASE(TextEmbedder)
NS_IMPL_CYCLE_COLLECTION_WRAPPERCACHE(TextEmbedder, mGlobal)
NS_INTERFACE_MAP_BEGIN_CYCLE_COLLECTION(TextEmbedder)
  NS_WRAPPERCACHE_INTERFACE_MAP_ENTRY
  NS_INTERFACE_MAP_ENTRY(nsISupports)
NS_INTERFACE_MAP_END

static constexpr auto kProcessGone =
    "TextEmbedder: the inference process went away"_ns;

TextEmbedder::TextEmbedder(nsIGlobalObject* aGlobal,
                           RefPtr<TextEmbeddingParent> aActor)
    : mGlobal(aGlobal), mActor(std::move(aActor)) {}

TextEmbedder::~TextEmbedder() { Terminate(); }

JSObject* TextEmbedder::WrapObject(JSContext* aCx,
                                   JS::Handle<JSObject*> aGivenProto) {
  return TextEmbedder_Binding::Wrap(aCx, this, aGivenProto);
}

/* static */
already_AddRefed<Promise> TextEmbedder::Create(
    const GlobalObject& aGlobal, HWInferenceModel& aModel,
    const TextEmbedderOptions& aOptions, ErrorResult& aRv) {
  AssertIsOnMainThread();
  nsCOMPtr<nsIGlobalObject> global = do_QueryInterface(aGlobal.GetAsSupports());
  RefPtr<Promise> promise = Promise::Create(global, aRv);
  if (!promise) {
    return nullptr;
  }

  const uint32_t numThreads = aOptions.mNumThreads;
  if (numThreads == 0 || numThreads > GGML_MAX_N_THREADS) {
    promise->MaybeRejectWithTypeError(
        "TextEmbedder.create: thread count out of llama.cpp's range");
    return promise.forget();
  }
  HWInferenceModelParent* model = aModel.Actor();
  if (!model) {
    promise->MaybeRejectWithInvalidStateError(
        "TextEmbedder.create: the model is terminated");
    return promise.forget();
  }
  auto created = TextEmbeddingParent::Create(
      *model,
      TextEmbeddingOptions(numThreads, PerformanceCpus(), aOptions.mPurpose));
  if (created.isErr()) {
    created.unwrapErr().Reject(*promise);
    return promise.forget();
  }
  RefPtr<TextEmbeddingParent> actor = created.unwrap();

  RefPtr<TextEmbedder> embedder = new TextEmbedder(global, actor);
  actor->WhenReady()->Then(
      GetMainThreadSerialEventTarget(), __func__,
      [promise, embedder](const EmbedderCreated& aCreated) {
        embedder->mDimension = aCreated.dimension();
        promise->MaybeResolve(embedder);
      },
      [promise, embedder](const Failure& aFailure) {
        embedder->Terminate();
        aFailure.Reject(*promise);
      });
  return promise.forget();
}

already_AddRefed<Promise> TextEmbedder::Embed(const Sequence<nsCString>& aTexts,
                                              uint32_t aMaxTokens,
                                              ErrorResult& aRv) {
  AssertIsOnMainThread();
  RefPtr<Promise> promise = Promise::Create(mGlobal, aRv);
  if (!promise) {
    return nullptr;
  }
  if (!mActor) {
    promise->MaybeRejectWithInvalidStateError(
        "TextEmbedder.embed: the embedder is terminated");
    return promise.forget();
  }
  if (!mActor->CanSend()) {
    promise->MaybeRejectWithAbortError(kProcessGone);
    return promise.forget();
  }

  mActor->SendEmbed(aTexts, aMaxTokens)
      ->Then(
          GetMainThreadSerialEventTarget(), __func__,
          [promise, global = mGlobal](const EmbedResponse& aResponse) {
            if (aResponse.type() == EmbedResponse::TBackendError) {
              Failure::From(aResponse.get_BackendError()).Reject(*promise);
              return;
            }
            const EmbedResult& embedded = aResponse.get_EmbedResult();
            AutoJSAPI jsapi;
            if (!jsapi.Init(global)) {
              promise->MaybeRejectWithInvalidStateError(
                  "TextEmbedder.embed: the global is gone");
              return;
            }
            JSContext* cx = jsapi.cx();
            RootedDictionary<TextEmbeddingResult> result(cx);
            for (const Embedding& embedding : embedded.embeddings()) {
              IgnoredErrorResult rv;
              JS::Rooted<JSObject*> values(
                  cx, Float32Array::Create(cx, embedding.values(), rv));
              Float32Array* slot = result.mEmbeddings.AppendElement(fallible);
              if (rv.Failed() || !slot || !slot->Init(values)) {
                promise->MaybeRejectWithOperationError(
                    "TextEmbedder.embed: out of memory");
                return;
              }
            }
            result.mInputTokens = embedded.inputTokens();
            const ResourceUsage& resources = embedded.resources();
            result.mResources.mBefore.mCpuTimeMs =
                resources.before().cpuTimeMs();
            result.mResources.mBefore.mMemoryBytes =
                resources.before().memoryBytes();
            result.mResources.mAfter.mCpuTimeMs = resources.after().cpuTimeMs();
            result.mResources.mAfter.mMemoryBytes =
                resources.after().memoryBytes();
            promise->MaybeResolve(result);
          },
          [promise](mozilla::ipc::ResponseRejectReason) {
            promise->MaybeRejectWithAbortError(kProcessGone);
          });
  return promise.forget();
}

void TextEmbedder::Terminate() {
  RefPtr<TextEmbeddingParent> actor = std::move(mActor);
  if (actor && actor->CanSend()) {
    actor->Close();
  }
}

}  // namespace mozilla::dom
