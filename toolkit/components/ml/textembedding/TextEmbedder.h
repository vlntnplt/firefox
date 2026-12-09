/* -*- Mode: C++; tab-width: 8; indent-tabs-mode: nil; c-basic-offset: 2 -*- */
/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

#ifndef mozilla_dom_TextEmbedder_h
#define mozilla_dom_TextEmbedder_h

#include "mozilla/ErrorResult.h"
#include "mozilla/dom/BindingDeclarations.h"
#include "mozilla/dom/TextEmbedderBinding.h"
#include "nsCycleCollectionParticipant.h"
#include "nsIGlobalObject.h"
#include "nsWrapperCache.h"

namespace mozilla::hwinference {
class TextEmbeddingParent;
}  // namespace mozilla::hwinference

namespace mozilla::dom {

class HWInferenceModel;
class Promise;

// Chrome-JS wrapper over one PTextEmbedding actor. Main thread only.
class TextEmbedder final : public nsISupports, public nsWrapperCache {
 public:
  NS_DECL_CYCLE_COLLECTING_ISUPPORTS
  NS_DECL_CYCLE_COLLECTION_WRAPPERCACHE_CLASS(TextEmbedder)

  static already_AddRefed<Promise> Create(const GlobalObject& aGlobal,
                                          HWInferenceModel& aModel,
                                          const TextEmbedderOptions& aOptions,
                                          ErrorResult& aRv);

  already_AddRefed<Promise> Embed(const Sequence<nsCString>& aTexts,
                                  ErrorResult& aRv);

  void Terminate();

  uint32_t Dimension() const { return mDimension; }

  nsIGlobalObject* GetParentObject() const { return mGlobal; }
  JSObject* WrapObject(JSContext* aCx,
                       JS::Handle<JSObject*> aGivenProto) override;

 private:
  TextEmbedder(nsIGlobalObject* aGlobal,
               RefPtr<hwinference::TextEmbeddingParent> aActor);
  ~TextEmbedder();

  nsCOMPtr<nsIGlobalObject> mGlobal;
  // Null once terminated.
  RefPtr<hwinference::TextEmbeddingParent> mActor;
  uint32_t mDimension = 0;
};

}  // namespace mozilla::dom

#endif  // mozilla_dom_TextEmbedder_h
