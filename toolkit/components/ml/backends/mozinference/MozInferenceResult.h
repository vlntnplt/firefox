/* -*- Mode: C++; tab-width: 8; indent-tabs-mode: nil; c-basic-offset: 2 -*- */
/* vim: set ts=8 sts=2 et sw=2 tw=80: */
/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

#ifndef MozInferenceResult_h_
#define MozInferenceResult_h_

#include <stdio.h>
#include <type_traits>

#include "mozilla/Assertions.h"
#include "mozilla/Attributes.h"
#include "mozilla/Result.h"

namespace mozilla::mozinference {

// An error holds a default-constructed T, and its message truncated to 255
// bytes.
template <typename T>
class [[nodiscard]] MozInferenceResult {
 public:
  MOZ_IMPLICIT MozInferenceResult(T aValue) : mValue(aValue) {}

  static MozInferenceResult Err(const char* aMessage) {
    MozInferenceResult result{T()};
    result.mIsOk = false;
    snprintf(result.mMessage, sizeof(result.mMessage), "%s", aMessage);
    return result;
  }

  bool isOk() const { return mIsOk; }
  bool isErr() const { return !mIsOk; }

  T& operator*() & {
    MOZ_RELEASE_ASSERT(isOk());
    return mValue;
  }
  T operator*() && { return **this; }
  T* operator->() & { return &**this; }

  const char* Message() const {
    MOZ_RELEASE_ASSERT(isErr());
    return mMessage;
  }

 private:
  T mValue;
  bool mIsOk = true;
  char mMessage[256];
};

template <typename Ret>
using MozInferenceResultFor =
    MozInferenceResult<std::conditional_t<std::is_void_v<Ret>, Ok, Ret>>;

}  // namespace mozilla::mozinference

#endif
