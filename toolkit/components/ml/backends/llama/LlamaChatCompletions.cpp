/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

#include "LlamaChatCompletions.h"

#include <cmath>
#include <memory>
#include <stdexcept>
#include <vector>

#include "chat.h"
#include "common.h"
#include "sampling.h"

namespace mozilla::llama {

common_chat_templates* CreateChatTemplates(const llama_model* aModel) {
  return common_chat_templates_init(aModel, "").release();
}

void DestroyChatTemplates(common_chat_templates* aTemplates) {
  common_chat_templates_free(aTemplates);
}

struct Chat {
  common_chat_params mParams;
};

Chat* ApplyChatTemplate(const common_chat_templates* aTemplates,
                        const ChatRequest* aRequest) {
  common_chat_templates_inputs inputs;
  for (size_t i = 0; i < aRequest->mMessageCount; i++) {
    common_chat_msg message;
    message.role = aRequest->mMessages[i].role;
    message.content = aRequest->mMessages[i].content;
    inputs.messages.push_back(std::move(message));
  }
  inputs.add_generation_prompt = aRequest->mAddAssistant;
  inputs.enable_thinking = false;

  auto chat = std::make_unique<Chat>();
  chat->mParams = common_chat_templates_apply(aTemplates, inputs);
  const common_chat_params& params = chat->mParams;
  if (!params.thinking_start_tag.empty() &&
      string_ends_with(string_strip(params.prompt),
                       params.thinking_start_tag)) {
    // Nothing would close this thought, and it would end up in the answer.
    throw std::invalid_argument(
        "the chat template opens a thought, and thinking is off");
  }
  return chat.release();
}

void DestroyChat(Chat* aChat) { delete aChat; }

const char* ChatPrompt(const Chat* aChat) {
  return aChat->mParams.prompt.c_str();
}

static common_sampler_type ToCommonSamplerType(SamplerStep aStep) {
  switch (aStep) {
    case SamplerStep::TopK:
      return COMMON_SAMPLER_TYPE_TOP_K;
    case SamplerStep::TopP:
      return COMMON_SAMPLER_TYPE_TOP_P;
    case SamplerStep::Temperature:
      return COMMON_SAMPLER_TYPE_TEMPERATURE;
  }
  throw std::invalid_argument("unknown sampler step");
}

common_sampler* CreateSampler(const llama_model* aModel, const Chat* aChat,
                              const SamplerSettings* aSettings) {
  const llama_vocab* vocab = llama_model_get_vocab(aModel);
  common_params_sampling params;
  params.seed = aSettings->mSeed;
  params.top_k = aSettings->mTopK;
  params.top_p = aSettings->mTopP;
  params.min_keep = aSettings->mMinKeep;
  params.temp = aSettings->mTemp;
  params.samplers.clear();
  for (size_t i = 0; i < aSettings->mStepCount; i++) {
    params.samplers.push_back(ToCommonSamplerType(aSettings->mSteps[i]));
  }
  params.logit_bias.assign(aSettings->mLogitBias,
                           aSettings->mLogitBias + aSettings->mLogitBiasCount);

  if (aChat) {
    const common_chat_params& chat = aChat->mParams;
    std::vector<llama_token> thinking =
        common_tokenize(vocab, chat.thinking_start_tag, false, true);
    // Bans the token that opens a thought. A multi-token tag is banned by its
    // first token only when that token is special: a plain-text one, like "<",
    // would ban ordinary text. On Gemma 4 this bans `<|channel>`, and with it
    // every channel.
    if (thinking.size() == 1 ||
        (!thinking.empty() &&
         llama_vocab_get_attr(vocab, thinking[0]) &
             (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED))) {
      params.logit_bias.push_back({thinking[0], -INFINITY});
    }
  }

  common_sampler* sampler = common_sampler_init(aModel, params);
  if (!sampler) {
    throw std::invalid_argument("llama.cpp cannot use the sampler settings");
  }
  return sampler;
}

void DestroySampler(common_sampler* aSampler) { common_sampler_free(aSampler); }

llama_token SampleAndAccept(common_sampler* aSampler, llama_context* aContext) {
  llama_token token = common_sampler_sample(aSampler, aContext, -1);
  common_sampler_accept(aSampler, token, true);
  return token;
}

}  // namespace mozilla::llama
