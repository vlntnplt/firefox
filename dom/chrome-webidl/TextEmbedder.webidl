/* -*- Mode: IDL; tab-width: 2; indent-tabs-mode: nil; c-basic-offset: 2 -*- */
/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

dictionary TextEmbedderOptions {
  /** Each text is cut to this many tokens; 0 is the model's own limit. */
  unsigned long maxTokens = 0;
  /** 0 is every performance core. */
  unsigned long numThreads = 0;
};

[GenerateConversionToJS]
dictionary TextEmbeddingResult {
  /** One vector per text, in order: `dimension` values, of unit length. */
  required sequence<Float32Array> embeddings;
  required HWInferenceResources resources;
};

/**
 * One embedding context on a model, with a thread of its own in the browser
 * inference process. Embedders on one model run in parallel and share its
 * weights.
 */
[ChromeOnly, Exposed=Window]
interface TextEmbedder {
  /**
   * Rejects with InvalidStateError when the model is terminated,
   * NotSupportedError when the model cannot embed, and AbortError when the
   * inference process has gone away.
   */
  [Throws]
  static Promise<TextEmbedder> create(HWInferenceModel model,
                                      optional TextEmbedderOptions options = {});

  /**
   * Calls run in order. Rejects with InvalidStateError after terminate(), and
   * with AbortError when terminate() or the loss of the inference process
   * interrupts it.
   */
  [Throws]
  Promise<TextEmbeddingResult> embed(sequence<UTF8String> texts);

  /** Idempotent. */
  undefined terminate();

  readonly attribute unsigned long dimension;
};
