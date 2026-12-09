/* -*- Mode: C++; tab-width: 8; indent-tabs-mode: nil; c-basic-offset: 2 -*- */
/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

#ifndef mozilla_hwinference_HWInferenceResources_h
#define mozilla_hwinference_HWInferenceResources_h

#include "mozilla/ProcInfo.h"
#include "mozilla/hwinference/HWInferenceResourceTypes.h"

namespace mozilla::hwinference {

// The current process, for a task to sample around a request.
inline ResourceSnapshot SampleResources() {
  uint64_t cpuTimeMs = 0;
  if (NS_FAILED(GetCpuTimeSinceProcessStartInMs(&cpuTimeMs))) {
    cpuTimeMs = 0;
  }
  uint64_t memoryBytes = 0;
  if (NS_FAILED(GetCurrentProcessMemoryUsage(&memoryBytes))) {
    memoryBytes = 0;
  }
  return ResourceSnapshot(cpuTimeMs, memoryBytes);
}

}  // namespace mozilla::hwinference

#endif  // mozilla_hwinference_HWInferenceResources_h
