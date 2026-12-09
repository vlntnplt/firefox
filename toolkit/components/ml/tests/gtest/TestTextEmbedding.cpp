/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

#include "EmbedderFixture.h"
#include "HWInferenceGTestUtils.h"
#include "gtest/gtest.h"
#include "mozilla/hwinference/HWInferenceModelParent.h"
#include "mozilla/hwinference/TextEmbeddingParent.h"

using namespace mozilla;
using namespace mozilla::hwinference;
using namespace mozilla::hwinference::test;

namespace {

using EmbedPromise = PTextEmbeddingParent::EmbedPromise;

RefPtr<HWInferenceModelParent> LoadModel(
    const DevicePlacement& aPlacement = DevicePlacement()) {
  RefPtr<HWInferenceModelParent> model = HWInferenceModelParent::Create(
      OpenModelFd(kEmbedderModelFile), aPlacement);
  if (model) {
    (void)WaitForOrTimeout(model->WhenReady(), kStepTimeoutSeconds);
  }
  return model;
}

// Null unless the context was created.
RefPtr<TextEmbeddingParent> CreateEmbedder(HWInferenceModelParent& aModel,
                                           uint32_t aMaxTokens) {
  RefPtr<TextEmbeddingParent> embedder = TextEmbeddingParent::Create(
      aModel, TextEmbeddingOptions(aMaxTokens, /* numThreads */ 2));
  if (!embedder) {
    return nullptr;
  }
  auto created = WaitForOrTimeout(embedder->WhenReady(), kStepTimeoutSeconds);
  if (created.isNothing() || created->isErr()) {
    embedder->Close();
    return nullptr;
  }
  return embedder;
}

nsTArray<nsCString> Texts(const EmbedderReference& aReference) {
  nsTArray<nsCString> texts;
  for (const EmbedderExample& example : aReference.mExamples) {
    texts.AppendElement(example.mText);
  }
  return texts;
}

// Empty unless the call resolved with embeddings.
nsTArray<Embedding> WaitForEmbeddings(RefPtr<EmbedPromise> aPromise) {
  auto response = WaitForOrTimeout(std::move(aPromise), kStepTimeoutSeconds);
  EXPECT_TRUE(response.isSome()) << "Embed timed out";
  if (response.isNothing() || response->isErr()) {
    return {};
  }
  EmbedResponse embedded = response->unwrap();
  if (embedded.type() != EmbedResponse::TEmbedResult) {
    printf_stderr("EmbedderError: %s\n",
                  embedded.get_EmbedderError().message().get());
    return {};
  }
  const ResourceUsage& resources = embedded.get_EmbedResult().resources();
  EXPECT_GT(resources.after().memoryBytes(), 0u);
  EXPECT_GE(resources.after().cpuTimeMs(), resources.before().cpuTimeMs());
  return std::move(embedded.get_EmbedResult().embeddings());
}

void ExpectMatchesReference(const nsTArray<Embedding>& aEmbeddings,
                            const EmbedderReference& aReference) {
  ASSERT_EQ(aEmbeddings.Length(), aReference.mExamples.Length());
  for (size_t i = 0; i < aEmbeddings.Length(); ++i) {
    const nsTArray<float>& values = aEmbeddings[i].values();
    const EmbedderExample& example = aReference.mExamples[i];
    ASSERT_EQ(values.Length(), size_t(aReference.mDimension));
    EXPECT_NEAR(Norm(values), 1.0, 1e-5) << example.mText.get();
    EXPECT_GT(Cosine(values, example.mEmbedding), kMinCosine)
        << example.mText.get();
  }
}

}  // namespace

class TextEmbeddingTest : public ZeroGraceTest {
 protected:
  void SetUp() override {
    ZeroGraceTest::SetUp();
    mReference = LoadEmbedderReference();
    ASSERT_TRUE(mReference);
  }

  Maybe<EmbedderReference> mReference;
};

TEST_F(TextEmbeddingTest, EmbedsTheReference) {
  RefPtr<HWInferenceModelParent> model = LoadModel();
  ASSERT_TRUE(model);
  RefPtr<TextEmbeddingParent> embedder =
      CreateEmbedder(*model, mReference->mMaxTokens);
  ASSERT_TRUE(embedder);

  ExpectMatchesReference(
      WaitForEmbeddings(embedder->SendEmbed(Texts(*mReference))), *mReference);
  EXPECT_TRUE(
      WaitForEmbeddings(embedder->SendEmbed(nsTArray<nsCString>())).IsEmpty());

  embedder->Close();
  model->Close();
  ExpectProcessGone("last embedder gone but the HWInference process survived");
}

TEST_F(TextEmbeddingTest, EmbeddersOnOneModelRunAtOnce) {
  RefPtr<HWInferenceModelParent> model = LoadModel();
  ASSERT_TRUE(model);
  RefPtr<TextEmbeddingParent> first =
      CreateEmbedder(*model, mReference->mMaxTokens);
  RefPtr<TextEmbeddingParent> second =
      CreateEmbedder(*model, mReference->mMaxTokens);
  ASSERT_TRUE(first);
  ASSERT_TRUE(second);

  RefPtr<EmbedPromise> fromFirst = first->SendEmbed(Texts(*mReference));
  RefPtr<EmbedPromise> fromSecond = second->SendEmbed(Texts(*mReference));
  ExpectMatchesReference(WaitForEmbeddings(fromSecond), *mReference);
  ExpectMatchesReference(WaitForEmbeddings(fromFirst), *mReference);

  first->Close();
  second->Close();
  model->Close();
  ExpectProcessGone("last embedder gone but the HWInference process survived");
}

TEST_F(TextEmbeddingTest, CallsOnOneEmbedderRunInOrder) {
  RefPtr<HWInferenceModelParent> model = LoadModel();
  ASSERT_TRUE(model);
  RefPtr<TextEmbeddingParent> embedder =
      CreateEmbedder(*model, mReference->mMaxTokens);
  ASSERT_TRUE(embedder);

  // The second call is the shorter one.
  bool firstSettled = false;
  embedder->SendEmbed(Texts(*mReference))
      ->Then(GetCurrentSerialEventTarget(), __func__,
             [&](const EmbedPromise::ResolveOrRejectValue&) {
               firstSettled = true;
             });
  nsTArray<nsCString> one;
  one.AppendElement(mReference->mExamples[0].mText);
  EXPECT_EQ(WaitForEmbeddings(embedder->SendEmbed(one)).Length(), 1u);
  EXPECT_TRUE(firstSettled) << "the first call must settle before the second";

  embedder->Close();
  model->Close();
  ExpectProcessGone("last embedder gone but the HWInference process survived");
}

TEST_F(TextEmbeddingTest, EmbedderOutlivesItsModel) {
  RefPtr<HWInferenceModelParent> model = LoadModel();
  ASSERT_TRUE(model);
  RefPtr<TextEmbeddingParent> embedder =
      CreateEmbedder(*model, mReference->mMaxTokens);
  ASSERT_TRUE(embedder);
  const Maybe<base::ProcessId> pid = ProcessPid();
  ASSERT_TRUE(pid.isSome());

  model->Close();
  ASSERT_TRUE(SpinUntil("Model closed", kStepTimeoutSeconds,
                        [&] { return !model->CanSend(); }));
  RefPtr<TextEmbeddingParent> late =
      TextEmbeddingParent::Create(*model, TextEmbeddingOptions(0, 1));
  EXPECT_FALSE(late) << "a closed model takes no more embedders";

  ExpectMatchesReference(
      WaitForEmbeddings(embedder->SendEmbed(Texts(*mReference))), *mReference);
  EXPECT_EQ(ProcessPid(), pid);

  embedder->Close();
  ExpectProcessGone("last embedder gone but the HWInference process survived");
}

TEST_F(TextEmbeddingTest, ModelThatDidNotLoadFailsTheCreation) {
  DevicePlacement placement;
  placement.devices().AppendElement("no-such-device"_ns);
  RefPtr<HWInferenceModelParent> model = LoadModel(placement);
  ASSERT_TRUE(model);

  RefPtr<TextEmbeddingParent> embedder =
      TextEmbeddingParent::Create(*model, TextEmbeddingOptions(0, 1));
  ASSERT_TRUE(embedder);
  auto created = WaitForOrTimeout(embedder->WhenReady(), kStepTimeoutSeconds);
  ASSERT_TRUE(created.isSome())
  << "Ready timed out";
  ASSERT_TRUE(created->isErr());
  EXPECT_EQ(created->inspectErr().cause, LoadFailure::Cause::Backend);

  embedder->Close();
  model->Close();
  ExpectProcessGone("last embedder gone but the HWInference process survived");
}

TEST_F(TextEmbeddingTest, ProcessDeathRejectsEmbed) {
  RefPtr<HWInferenceModelParent> model = LoadModel();
  ASSERT_TRUE(model);
  RefPtr<TextEmbeddingParent> embedder = CreateEmbedder(*model, 0);
  ASSERT_TRUE(embedder);
  const Maybe<base::ProcessId> pid = ProcessPid();
  ASSERT_TRUE(pid.isSome());

  // Long enough to still be running when the kill lands.
  nsTArray<nsCString> texts;
  for (size_t i = 0; i < 20000; ++i) {
    texts.AppendElement(mReference->mExamples[0].mText);
  }
  RefPtr<EmbedPromise> pending = embedder->SendEmbed(texts);
  Crash(*pid);

  auto response = WaitForOrTimeout(std::move(pending), kStepTimeoutSeconds);
  ASSERT_TRUE(response.isSome())
  << "Embed never settled after the crash";
  EXPECT_TRUE(response->isErr()) << "Embed must reject with its process";
  EXPECT_FALSE(embedder->CanSend());
  EXPECT_FALSE(model->CanSend());
}
