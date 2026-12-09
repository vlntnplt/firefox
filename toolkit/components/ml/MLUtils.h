/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

#ifndef mozilla_ml_Utils_h
#define mozilla_ml_Utils_h

#include "nsIMLUtils.h"

namespace mozilla::ml {

class MLUtils final : public nsIMLUtils {
 public:
  NS_DECL_ISUPPORTS
  NS_DECL_NSIMLUTILS

  MLUtils() = default;

 private:
  ~MLUtils() = default;
};

// aRequested, or every performance core when it is 0.
uint32_t ResolveNumThreads(uint32_t aRequested);

}  // namespace mozilla::ml

#endif  // ifndef mozilla_ml_Utils_h
