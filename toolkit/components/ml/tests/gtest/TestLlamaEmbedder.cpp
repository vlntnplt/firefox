/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

#include "EmbedderFixture.h"
#include "gtest/gtest.h"
#include "mozilla/RefPtr.h"
#include "mozilla/ScopeExit.h"
#include "mozilla/llama/LlamaEmbedder.h"

#include <stdio.h>
#include <thread>

using namespace mozilla;
using namespace mozilla::llama;
using namespace mozilla::hwinference::test;

namespace {

RefPtr<LlamaModel> LoadModel() {
  FILE* fp = fopen(kEmbedderModelFile, "rb");
  if (!fp) {
    return nullptr;
  }
  auto closeFp = MakeScopeExit([fp] { fclose(fp); });
  auto model = LlamaModel::Load(fp, dom::HWInferencePlacement());
  return model.isOk() ? model.unwrap() : nullptr;
}

UniquePtr<LlamaEmbedder> CreateEmbedder(LlamaModel* aModel,
                                        uint32_t aMaxTokens) {
  LlamaEmbedderOptions options;
  options.mMaxTokens = aMaxTokens;
  options.mNumThreads = 2;
  auto embedder = LlamaEmbedder::Create(aModel, options);
  return embedder.isOk() ? embedder.unwrap() : nullptr;
}

// The lowest cosine of an example to its reference, 0 if one fails.
double WorstCosine(LlamaEmbedder& aEmbedder,
                   const EmbedderReference& aReference) {
  double worst = 1.0;
  for (const EmbedderExample& example : aReference.mExamples) {
    auto embedding = aEmbedder.Embed(example.mText);
    if (embedding.isErr()) {
      return 0.0;
    }
    worst = std::min(worst, Cosine(embedding.inspect(), example.mEmbedding));
  }
  return worst;
}

}  // namespace

TEST(LlamaEmbedder, MatchesTheReference)
{
  Maybe<EmbedderReference> reference = LoadEmbedderReference();
  ASSERT_TRUE(reference);
  RefPtr<LlamaModel> model = LoadModel();
  ASSERT_TRUE(model);
  UniquePtr<LlamaEmbedder> embedder =
      CreateEmbedder(model, reference->mMaxTokens);
  ASSERT_TRUE(embedder);
  EXPECT_EQ(embedder->Dimension(), reference->mDimension);
  EXPECT_EQ(embedder->MaxTokens(), reference->mMaxTokens);

  for (const EmbedderExample& example : reference->mExamples) {
    auto result = embedder->Embed(example.mText);
    ASSERT_TRUE(result.isOk())
    << result.inspectErr().mMessage.get();
    nsTArray<float> embedding = result.unwrap();
    ASSERT_EQ(embedding.Length(), size_t(reference->mDimension));
    EXPECT_NEAR(Norm(embedding), 1.0, 1e-5) << example.mText.get();
    EXPECT_GT(Cosine(embedding, example.mEmbedding), kMinCosine)
        << example.mText.get();
  }
}

TEST(LlamaEmbedder, CutsTextsToTheTokenLimit)
{
  RefPtr<LlamaModel> model = LoadModel();
  ASSERT_TRUE(model);
  UniquePtr<LlamaEmbedder> whole = CreateEmbedder(model, 0);
  ASSERT_TRUE(whole);
  // The context the model was trained on.
  EXPECT_EQ(whole->MaxTokens(), 512u);
  UniquePtr<LlamaEmbedder> cut = CreateEmbedder(model, 8);
  ASSERT_TRUE(cut);
  EXPECT_EQ(cut->MaxTokens(), 8u);

  // The fixture's vocabulary has one token per letter: six tokens, eight with
  // the special ones, then tails the limit leaves out.
  constexpr auto kHead = "a b c d e f"_ns;
  const nsCString first = kHead + " g h i j"_ns;
  const nsCString second = kHead + " x y z w"_ns;

  nsTArray<float> cutFirst = cut->Embed(first).unwrap();
  EXPECT_GT(Cosine(cutFirst, cut->Embed(second).unwrap()), kMinCosine);
  EXPECT_GT(Cosine(cutFirst, whole->Embed(kHead).unwrap()), kMinCosine);
  EXPECT_LT(Cosine(cutFirst, whole->Embed(first).unwrap()), kMinCosine);
}

TEST(LlamaEmbedder, RejectsAThreadCountOfZero)
{
  RefPtr<LlamaModel> model = LoadModel();
  ASSERT_TRUE(model);
  LlamaEmbedderOptions options;
  options.mNumThreads = 0;
  EXPECT_TRUE(LlamaEmbedder::Create(model, options).isErr());
}

TEST(LlamaEmbedder, ContextsShareOneModelAcrossThreads)
{
  Maybe<EmbedderReference> reference = LoadEmbedderReference();
  ASSERT_TRUE(reference);
  RefPtr<LlamaModel> model = LoadModel();
  ASSERT_TRUE(model);

  constexpr size_t kThreads = 2;
  constexpr size_t kRounds = 20;
  double worst[kThreads] = {};
  std::thread threads[kThreads];
  for (size_t i = 0; i < kThreads; ++i) {
    threads[i] = std::thread([&, i] {
      UniquePtr<LlamaEmbedder> embedder =
          CreateEmbedder(model, reference->mMaxTokens);
      if (!embedder) {
        return;
      }
      worst[i] = 1.0;
      for (size_t round = 0; round < kRounds; ++round) {
        worst[i] = std::min(worst[i], WorstCosine(*embedder, *reference));
      }
    });
  }
  for (std::thread& thread : threads) {
    thread.join();
  }
  for (double cosine : worst) {
    EXPECT_GT(cosine, kMinCosine);
  }
}
