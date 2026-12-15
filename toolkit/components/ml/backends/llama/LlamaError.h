/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

#ifndef mozilla_llama_error_h
#define mozilla_llama_error_h

#include <cstdint>

#include "nsString.h"

namespace mozilla::llama {

enum class ErrorKind : uint8_t {
  // The backend failed while doing the work.
  Failed,
  // llama.cpp, or the device asked for, is not available on this machine.
  Unavailable,
  // The file, model or text given cannot be used.
  BadData,
};

struct Error {
  nsCString mMessage;
  ErrorKind mKind = ErrorKind::Failed;
};

}  // namespace mozilla::llama

#endif
