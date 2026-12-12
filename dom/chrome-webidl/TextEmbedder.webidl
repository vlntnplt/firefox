/* -*- Mode: IDL; tab-width: 2; indent-tabs-mode: nil; c-basic-offset: 2 -*- */
/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

dictionary TextEmbedderOptions {
  required unsigned long numThreads;
  /** Names the embedder in profiler markers. */
  UTF8String purpose = "";
};

[GenerateConversionToJS]
dictionary TextEmbeddingResult {
  required sequence<Float32Array> embeddings;
  /** Summed over the texts, before any cut at maxTokens. */
  required unsigned long inputTokens;
  required HWInferenceResources resources;
};

/**
 * One context on a loaded model. Calls run in order. Rejections follow
 * HWInferenceModel. The threads prefer the performance cores of a machine
 * that has other cores too.
 */
[ChromeOnly, Exposed=Window]
interface TextEmbedder {
  [Throws]
  static Promise<TextEmbedder> create(HWInferenceModel model,
                                      TextEmbedderOptions options);

  [Throws]
  Promise<TextEmbeddingResult> embed(sequence<UTF8String> texts,
                                     optional unsigned long maxTokens = 0);

  undefined terminate();

  readonly attribute unsigned long dimension;
};
