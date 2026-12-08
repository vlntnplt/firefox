/* -*- Mode: C++; tab-width: 8; indent-tabs-mode: nil; c-basic-offset: 2 -*- */
/* vim: set ts=8 sts=2 et sw=2 tw=80: */
/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

#ifndef LlamaChatCompletions_h_
#define LlamaChatCompletions_h_

#include <stddef.h>
#include <stdint.h>

#include "llama/llama.h"

// libxul's interface to libcommon. libxul calls it only through
// MozInferenceRuntimeLinker, which catches what it throws. Only C types and
// opaque handles cross it, and each Create or Apply has a matching Destroy.
struct common_chat_templates;
struct common_sampler;

namespace mozilla::llama {

common_chat_templates* CreateChatTemplates(const llama_model* aModel);

void DestroyChatTemplates(common_chat_templates* aTemplates);

struct ChatRequest {
  const llama_chat_message* mMessages;
  size_t mMessageCount;
  bool mAddAssistant;
  const char* mJsonSchema;
  size_t mJsonSchemaLength;
};

struct Chat;

Chat* ApplyChatTemplate(const common_chat_templates* aTemplates,
                        const ChatRequest* aRequest);

void DestroyChat(Chat* aChat);

// Valid while aChat lives.
const char* ChatPrompt(const Chat* aChat);

enum class SamplerStep : uint8_t { TopK, TopP, Temperature };

// The logit bias applies first, then mSteps in order, then dist.
struct SamplerSettings {
  const SamplerStep* mSteps;
  size_t mStepCount;
  int32_t mTopK;
  float mTopP;
  int32_t mMinKeep;
  float mTemp;
  uint32_t mSeed;
  const llama_logit_bias* mLogitBias;
  size_t mLogitBiasCount;
};

common_sampler* CreateSampler(const llama_model* aModel, const Chat* aChat,
                              const SamplerSettings* aSettings);

void DestroySampler(common_sampler* aSampler);

// Samples the next token, and advances the grammar past it.
llama_token SampleAndAccept(common_sampler* aSampler, llama_context* aContext);

}  // namespace mozilla::llama

#endif
