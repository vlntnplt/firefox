/* -*- Mode: C++; tab-width: 8; indent-tabs-mode: nil; c-basic-offset: 2 -*- */
/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

#include "HWInferenceFailure.h"

#include "mozilla/dom/Promise.h"
#include "mozilla/hwinference/HWInferenceErrorTypes.h"

namespace mozilla::hwinference {

/* static */
Failure Failure::From(const BackendError& aError) {
  switch (aError.kind()) {
    case llama::ErrorKind::Unavailable:
      return Failure{Cause::RuntimeUnavailable, aError.message()};
    case llama::ErrorKind::BadData:
      return Failure{Cause::BadData, aError.message()};
    case llama::ErrorKind::Failed:
      break;
  }
  return Failure{Cause::Backend, aError.message()};
}

void Failure::Reject(dom::Promise& aPromise) const {
  switch (cause) {
    case Cause::ProcessGone:
      aPromise.MaybeRejectWithAbortError(message);
      return;
    case Cause::RuntimeUnavailable:
      aPromise.MaybeRejectWithNotSupportedError(message);
      return;
    case Cause::BadData:
      aPromise.MaybeRejectWithDataError(message);
      return;
    case Cause::ProcessUnavailable:
    case Cause::Backend:
      aPromise.MaybeRejectWithOperationError(message);
      return;
  }
}

}  // namespace mozilla::hwinference
