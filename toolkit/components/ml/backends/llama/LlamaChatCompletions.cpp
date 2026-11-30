/* -*- Mode: C++; tab-width: 8; indent-tabs-mode: nil; c-basic-offset: 2 -*- */
/* vim: set ts=8 sts=2 et sw=2 tw=80: */
/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

#include "LlamaChatCompletions.h"

#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>

#include "chat.h"
#include "json-schema-to-grammar.h"
#include "nlohmann/json.hpp"

namespace mozilla::llama {

char* JsonSchemaToGrammar(const char* aJsonSchema) {
  std::string grammar =
      json_schema_to_grammar(nlohmann::ordered_json::parse(aJsonSchema));
  return strdup(grammar.c_str());
}

void FreeString(char* aString) { free(aString); }

struct FormattedChat {
  common_chat_params mParams;
};

common_chat_templates* CreateChatTemplates(const llama_model* aModel) {
  return common_chat_templates_init(aModel, "").release();
}

void DestroyChatTemplates(common_chat_templates* aTemplates) {
  common_chat_templates_free(aTemplates);
}

FormattedChat* ApplyChatTemplate(const common_chat_templates* aTemplates,
                                 const llama_model* aModel,
                                 const llama_chat_message* aMessages,
                                 size_t aMessageCount,
                                 const ChatTemplateParams* aParams) {
  const llama_vocab* vocab = llama_model_get_vocab(aModel);
  common_chat_templates_inputs inputs;
  for (size_t i = 0; i < aMessageCount; i++) {
    common_chat_msg message;
    message.role = aMessages[i].role;
    message.content = aMessages[i].content;
    inputs.messages.push_back(std::move(message));
  }
  inputs.add_generation_prompt = aParams->mAddAssistant;
  inputs.add_bos = llama_vocab_get_add_bos(vocab);
  inputs.add_eos = llama_vocab_get_add_eos(vocab);
  inputs.enable_thinking = aParams->mReasoning;

  auto chat = std::make_unique<FormattedChat>();
  chat->mParams = common_chat_templates_apply(aTemplates, inputs);
  return chat.release();
}

void DestroyFormattedChat(FormattedChat* aChat) { delete aChat; }

const char* FormattedChatPrompt(const FormattedChat* aChat) {
  return aChat->mParams.prompt.c_str();
}

bool FormattedChatSupportsReasoning(const FormattedChat* aChat) {
  return aChat->mParams.supports_thinking &&
         !aChat->mParams.thinking_start_tag.empty() &&
         !aChat->mParams.thinking_end_tag.empty();
}

const char* FormattedChatReasoningStart(const FormattedChat* aChat) {
  return aChat->mParams.thinking_start_tag.c_str();
}

const char* FormattedChatReasoningEnd(const FormattedChat* aChat) {
  return aChat->mParams.thinking_end_tag.c_str();
}

bool FormattedChatReasoningIsOpen(const FormattedChat* aChat) {
  const std::string& start = aChat->mParams.thinking_start_tag;
  std::string prompt = aChat->mParams.prompt;
  prompt.erase(prompt.find_last_not_of(" \t\r\n") + 1);
  return !start.empty() && prompt.size() >= start.size() &&
         prompt.compare(prompt.size() - start.size(), start.size(), start) == 0;
}

}  // namespace mozilla::llama
