/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

#ifndef mozilla_ml_tests_embedder_fixture_h
#define mozilla_ml_tests_embedder_fixture_h

#include <cmath>
#include <fstream>

#include "json/json.h"
#include "mozilla/Maybe.h"
#include "mozilla/Span.h"
#include "nsString.h"
#include "nsTArray.h"

// The Mozilla/test-embedder fixture: a tiny BERT and the embeddings PyTorch
// computes on the same weights. See tests/tools/make_test_embedder.py.

namespace mozilla::hwinference::test {

constexpr char kEmbedderModelFile[] = "test-embedder.F32.gguf";
constexpr char kEmbedderReferenceFile[] = "test-embedder.reference.json";

// F32 weights against fp32 PyTorch.
constexpr double kMinCosine = 0.9999;

struct EmbedderExample {
  nsCString mText;
  nsTArray<float> mEmbedding;
};

struct EmbedderReference {
  uint32_t mDimension = 0;
  // The token limit the examples were cut to.
  uint32_t mMaxTokens = 0;
  nsTArray<EmbedderExample> mExamples;
};

inline Maybe<EmbedderReference> LoadEmbedderReference() {
  std::ifstream file(kEmbedderReferenceFile);
  Json::Value root;
  if (!file || !Json::Reader().parse(file, root)) {
    return Nothing();
  }
  EmbedderReference reference;
  reference.mDimension = root["dimension"].asUInt();
  reference.mMaxTokens = root["maxTokens"].asUInt();
  for (const Json::Value& example : root["examples"]) {
    EmbedderExample* out = reference.mExamples.AppendElement();
    out->mText = example["text"].asString().c_str();
    for (const Json::Value& value : example["embedding"]) {
      out->mEmbedding.AppendElement(value.asFloat());
    }
  }
  return Some(std::move(reference));
}

inline double Cosine(Span<const float> aA, Span<const float> aB) {
  if (aA.Length() != aB.Length()) {
    return 0.0;
  }
  double dot = 0.0, a = 0.0, b = 0.0;
  for (size_t i = 0; i < aA.Length(); ++i) {
    dot += double(aA[i]) * aB[i];
    a += double(aA[i]) * aA[i];
    b += double(aB[i]) * aB[i];
  }
  return dot / std::sqrt(a * b);
}

inline double Norm(Span<const float> aVector) {
  double squares = 0.0;
  for (float value : aVector) {
    squares += double(value) * value;
  }
  return std::sqrt(squares);
}

}  // namespace mozilla::hwinference::test

#endif
