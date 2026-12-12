/* -*- Mode: C++; tab-width: 8; indent-tabs-mode: nil; c-basic-offset: 2 -*- */
/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

#include "ThreadPlacement.h"

#ifdef XP_LINUX
#  include <sched.h>
#endif

namespace mozilla::hwinference {

nsTArray<uint32_t> PerformanceCpus(
    const Maybe<hal::HeterogeneousCpuInfo>& aInfo) {
  nsTArray<uint32_t> cpus;
  if (!aInfo ||
      (aInfo->mMediumCpus.IsEmpty() && aInfo->mLittleCpus.IsEmpty())) {
    return cpus;
  }
  for (uint32_t cpu = 0; cpu < hal::HeterogeneousCpuInfo::MAX_CPUS; cpu++) {
    if (aInfo->mBigCpus[cpu]) {
      cpus.AppendElement(cpu);
    }
  }
  return cpus;
}

nsTArray<uint32_t> CpusToPin(uint32_t aNumThreads,
                             const nsTArray<uint32_t>& aPreferred) {
  nsTArray<uint32_t> cpus = aPreferred.Clone();
#ifdef XP_LINUX
  cpu_set_t allowed;
  if (sched_getaffinity(0, sizeof(allowed), &allowed) == 0) {
    cpus.RemoveElementsBy([&](uint32_t aCpu) {
      return aCpu >= CPU_SETSIZE || !CPU_ISSET(aCpu, &allowed);
    });
  }
#endif
  if (cpus.Length() < aNumThreads) {
    cpus.Clear();
  }
  return cpus;
}

}  // namespace mozilla::hwinference
