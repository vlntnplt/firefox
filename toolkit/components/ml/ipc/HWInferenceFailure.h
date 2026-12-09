/* -*- Mode: C++; tab-width: 8; indent-tabs-mode: nil; c-basic-offset: 2 -*- */
/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

#ifndef mozilla_hwinference_HWInferenceFailure_h
#define mozilla_hwinference_HWInferenceFailure_h

#include <cstdint>

#include "nsString.h"

namespace mozilla::dom {
class Promise;
}  // namespace mozilla::dom

namespace mozilla::hwinference {

class BackendError;

// Why a model or a consumer of it failed. Reject() maps each cause to the
// DOMException HWInferenceModel.webidl documents for it.
struct Failure {
  enum class Cause : uint8_t {
    ProcessUnavailable,
    ProcessGone,
    RuntimeUnavailable,
    BadData,
    Backend,
  };

  static Failure From(const BackendError& aError);

  void Reject(dom::Promise& aPromise) const;

  Cause cause;
  nsCString message;
};

}  // namespace mozilla::hwinference

#endif  // mozilla_hwinference_HWInferenceFailure_h
