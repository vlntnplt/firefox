/* -*- Mode: C++; tab-width: 8; indent-tabs-mode: nil; c-basic-offset: 2 -*- */
/* vim: set ts=8 sts=2 et sw=2 tw=80: */
/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

#ifndef LlamaChatCompletions_h_
#define LlamaChatCompletions_h_

#include <stddef.h>

#include "llama/llama.h"

struct common_chat_templates;

namespace mozilla::llama {

char* JsonSchemaToGrammar(const char* aJsonSchema);

void FreeString(char* aString);

common_chat_templates* CreateChatTemplates(const llama_model* aModel);

void DestroyChatTemplates(common_chat_templates* aTemplates);

struct ChatTemplateParams {
  bool mAddAssistant;
  bool mReasoning;
};

struct FormattedChat;

FormattedChat* ApplyChatTemplate(const common_chat_templates* aTemplates,
                                 const llama_model* aModel,
                                 const llama_chat_message* aMessages,
                                 size_t aMessageCount,
                                 const ChatTemplateParams* aParams);

void DestroyFormattedChat(FormattedChat* aChat);

const char* FormattedChatPrompt(const FormattedChat* aChat);

// Whether the template can turn reasoning on, between two known tags.
bool FormattedChatSupportsReasoning(const FormattedChat* aChat);

const char* FormattedChatReasoningStart(const FormattedChat* aChat);
const char* FormattedChatReasoningEnd(const FormattedChat* aChat);

bool FormattedChatReasoningIsOpen(const FormattedChat* aChat);

}  // namespace mozilla::llama

#endif
