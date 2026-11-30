/* -*- Mode: C++; tab-width: 8; indent-tabs-mode: nil; c-basic-offset: 2 -*- */
/* vim: set ts=8 sts=2 et sw=2 tw=80: */
/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

// Replaces common/log.cpp and its worker thread, forwarding to llama_log_set().

#include <atomic>
#include <cstdarg>

#include "llama.h"
#include "log.h"
#include "mozilla/Sprintf.h"

struct common_log {};

// Only errors: common's warnings are about llama-server options.
static std::atomic<int> sVerbosityThreshold{LOG_LEVEL_ERROR};
static common_log sLog;

static int VerbosityForLevel(enum ggml_log_level aLevel) {
  switch (aLevel) {
    case GGML_LOG_LEVEL_DEBUG:
      return LOG_LEVEL_DEBUG;
    case GGML_LOG_LEVEL_INFO:
    case GGML_LOG_LEVEL_CONT:
      return LOG_LEVEL_TRACE;
    case GGML_LOG_LEVEL_WARN:
      return LOG_LEVEL_WARN;
    case GGML_LOG_LEVEL_ERROR:
      return LOG_LEVEL_ERROR;
    default:
      return LOG_LEVEL_OUTPUT;
  }
}

int common_log_get_verbosity_thold() { return sVerbosityThreshold; }

void common_log_set_verbosity_thold(int aVerbosity) {
  sVerbosityThreshold = aVerbosity;
}

void common_log_default_callback(enum ggml_log_level aLevel, const char* aText,
                                 void*) {
  if (VerbosityForLevel(aLevel) <= sVerbosityThreshold) {
    common_log_add(&sLog, aLevel, "%s", aText);
  }
}

common_log* common_log_init() { return &sLog; }
common_log* common_log_main() { return &sLog; }
void common_log_pause(common_log*) {}
void common_log_resume(common_log*) {}
void common_log_free(common_log*) {}

void common_log_add(common_log*, enum ggml_log_level aLevel, const char* aFmt,
                    ...) {
  ggml_log_callback callback = nullptr;
  void* userData = nullptr;
  llama_log_get(&callback, &userData);
  if (!callback) {
    return;
  }
  char buffer[1024];
  va_list args;
  va_start(args, aFmt);
  VsprintfLiteral(buffer, aFmt, args);
  va_end(args);
  callback(aLevel, buffer, userData);
}

void common_log_set_file(common_log*, const char*) {}
void common_log_set_colors(common_log*, log_colors) {}
void common_log_set_prefix(common_log*, bool) {}
void common_log_set_timestamps(common_log*, bool) {}
void common_log_flush(common_log*) {}
