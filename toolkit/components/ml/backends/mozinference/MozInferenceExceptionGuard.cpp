/* -*- Mode: C++; tab-width: 8; indent-tabs-mode: nil; c-basic-offset: 2 -*- */
/* vim: set ts=8 sts=2 et sw=2 tw=80: */
/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

#include "MozInferenceExceptionGuard.h"

#include <cstdio>
#include <exception>

#include "MozInferenceRuntimeLinker.h"
#include "llama-impl.h"
#ifdef XP_MACOSX
#  include "ggml-metal.h"
#endif

namespace {

struct Exception {
  bool mPending = false;
  char mMessage[256] = "";
};

Exception& LastException() {
  thread_local Exception sException;
  return sException;
}

void Caught(const char* aMessage) noexcept {
  Exception& exception = LastException();
  exception.mPending = true;
  snprintf(exception.mMessage, sizeof(exception.mMessage), "%s", aMessage);
  try {
    LLAMA_LOG_ERROR("libmozinference caught: %s\n", exception.mMessage);
  } catch (...) {
  }
}

template <auto Function>
struct Guarded;

template <typename Result, typename... Args, Result (*Function)(Args...)>
struct Guarded<Function> {
  static Result Call(Args... aArgs) {
    try {
      return Function(aArgs...);
    } catch (const std::exception& e) {
      Caught(e.what());
    } catch (...) {
      Caught("unknown exception");
    }
    return Result();
  }
};

}  // namespace

void MozInferenceLink(mozilla::mozinference::MozInferenceLib* aLib) {
  using namespace mozilla::llama;
  using namespace mozilla::mozinference;
#define GUARD_FUNCTION(ret, name, params) aLib->name = &Guarded<&name>::Call;
  MOZINFERENCE_FUNCTION_LIST(GUARD_FUNCTION)
#undef GUARD_FUNCTION
}

bool mozilla::mozinference::TakeException(char* aMessage, size_t aSize) {
  Exception& exception = LastException();
  if (!exception.mPending) {
    return false;
  }
  exception.mPending = false;
  if (aMessage && aSize) {
    snprintf(aMessage, aSize, "%s", exception.mMessage);
  }
  return true;
}
