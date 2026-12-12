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

#ifdef XP_LINUX
#  include <sched.h>
#endif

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

UniquePtr<LlamaEmbedder> CreateEmbedder(LlamaModel* aModel) {
  LlamaEmbedderOptions options;
  options.mNumThreads = 2;
  auto embedder = LlamaEmbedder::Create(aModel, options);
  return embedder.isOk() ? embedder.unwrap() : nullptr;
}

double WorstCosine(LlamaEmbedder& aEmbedder,
                   const EmbedderReference& aReference) {
  double worst = 1.0;
  for (const EmbedderExample& example : aReference.mExamples) {
    auto embedding = aEmbedder.Embed(example.mText, aReference.mMaxTokens);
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
  UniquePtr<LlamaEmbedder> embedder = CreateEmbedder(model);
  ASSERT_TRUE(embedder);
  EXPECT_EQ(embedder->Dimension(), reference->mDimension);

  for (const EmbedderExample& example : reference->mExamples) {
    auto result = embedder->Embed(example.mText, reference->mMaxTokens);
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
  UniquePtr<LlamaEmbedder> embedder = CreateEmbedder(model);
  ASSERT_TRUE(embedder);
  EXPECT_EQ(embedder->ContextSize(), 512u);

  constexpr auto kHead = "a b c d e f"_ns;
  const nsCString first = kHead + " g h i j"_ns;
  const nsCString second = kHead + " x y z w"_ns;

  uint32_t inputTokens = 0;
  nsTArray<float> cutFirst = embedder->Embed(first, 8, &inputTokens).unwrap();
  EXPECT_GT(inputTokens, 8u) << "the count is taken before the cut";
  EXPECT_GT(Cosine(cutFirst, embedder->Embed(second, 8).unwrap()), kMinCosine);
  EXPECT_GT(Cosine(cutFirst, embedder->Embed(kHead).unwrap()), kMinCosine);
  EXPECT_LT(Cosine(cutFirst, embedder->Embed(first).unwrap()), kMinCosine);
}

TEST(LlamaEmbedder, GrowsToTheLongestText)
{
  RefPtr<LlamaModel> model = LoadModel();
  ASSERT_TRUE(model);
  UniquePtr<LlamaEmbedder> embedder = CreateEmbedder(model);
  ASSERT_TRUE(embedder);

  constexpr auto kShort = "a b c d e f"_ns;
  nsCString medium, full;
  for (uint32_t i = 0; i < 100; ++i) {
    medium.Append("a b "_ns);
  }
  for (uint32_t i = 0; i < 400; ++i) {
    full.Append("a b "_ns);
  }

  nsTArray<float> before = embedder->Embed(kShort).unwrap();
  nsTArray<float> grown = embedder->Embed(medium).unwrap();
  ASSERT_TRUE(embedder->Embed(full).isOk());
  EXPECT_GT(Cosine(before, embedder->Embed(kShort).unwrap()), kMinCosine);
  EXPECT_GT(Cosine(grown, embedder->Embed(medium).unwrap()), kMinCosine);

  UniquePtr<LlamaEmbedder> fresh = CreateEmbedder(model);
  ASSERT_TRUE(fresh);
  EXPECT_GT(Cosine(grown, fresh->Embed(medium).unwrap()), kMinCosine);
}

TEST(LlamaEmbedder, RejectsAThreadCountOfZero)
{
  RefPtr<LlamaModel> model = LoadModel();
  ASSERT_TRUE(model);
  LlamaEmbedderOptions options;
  options.mNumThreads = 0;
  EXPECT_TRUE(LlamaEmbedder::Create(model, options).isErr());
}

TEST(LlamaEmbedder, RejectsACpuOutOfRange)
{
  RefPtr<LlamaModel> model = LoadModel();
  ASSERT_TRUE(model);
  LlamaEmbedderOptions options;
  options.mCpus.AppendElement(GGML_MAX_N_THREADS);
  EXPECT_TRUE(LlamaEmbedder::Create(model, options).isErr());
}

#ifdef XP_LINUX
TEST(LlamaEmbedder, StaysOnItsCpus)
{
  RefPtr<LlamaModel> model = LoadModel();
  ASSERT_TRUE(model);

  cpu_set_t allowed;
  ASSERT_EQ(sched_getaffinity(0, sizeof(allowed), &allowed), 0);
  uint32_t cpu = 0;
  while (!CPU_ISSET(cpu, &allowed)) {
    cpu++;
  }

  bool embedded = false;
  cpu_set_t used;
  CPU_ZERO(&used);
  std::thread thread([&] {
    LlamaEmbedderOptions options;
    options.mCpus.AppendElement(cpu);
    auto embedder = LlamaEmbedder::Create(model, options);
    embedded = embedder.isOk() && embedder.inspect()->Embed("pinned"_ns).isOk();
    sched_getaffinity(0, sizeof(used), &used);
  });
  thread.join();

  EXPECT_TRUE(embedded);
  EXPECT_EQ(CPU_COUNT(&used), 1);
  EXPECT_TRUE(CPU_ISSET(cpu, &used));
}
#endif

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
      UniquePtr<LlamaEmbedder> embedder = CreateEmbedder(model);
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
