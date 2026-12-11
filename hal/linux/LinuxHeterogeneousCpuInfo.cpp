/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

#include "Hal.h"
#include "HalTypes.h"

#include <fstream>

namespace mozilla::hal_impl {

using HeterogeneousCpuInfo = hal::HeterogeneousCpuInfo;

static size_t ReadCpuList(const char* aPath,
                          BitSet<HeterogeneousCpuInfo::MAX_CPUS>& aCpus) {
  static const size_t kMaxCpu = 4096;
  std::ifstream file(aPath);
  size_t count = 0;
  size_t first;
  while (file >> first) {
    size_t last = first;
    if (file.peek() == '-') {
      file.get();
      if (!(file >> last)) {
        return 0;
      }
    }
    if (last < first || last >= kMaxCpu) {
      return 0;
    }
    for (size_t cpu = first; cpu <= last; cpu++) {
      if (cpu < HeterogeneousCpuInfo::MAX_CPUS) {
        aCpus[cpu] = true;
      }
      count++;
    }
    if (file.peek() == ',') {
      file.get();
    }
  }
  return count;
}

static Maybe<HeterogeneousCpuInfo> CreateHeterogeneousCpuInfo() {
  HeterogeneousCpuInfo info;
  const size_t big = ReadCpuList("/sys/devices/cpu_core/cpus", info.mBigCpus);
  const size_t little =
      ReadCpuList("/sys/devices/cpu_atom/cpus", info.mLittleCpus) +
      ReadCpuList("/sys/devices/cpu_lowpower/cpus", info.mLittleCpus);
  if (!big || !little) {
    return Nothing();
  }
  info.mTotalNumCpus = big + little;
  return Some(info);
}

const Maybe<HeterogeneousCpuInfo>& GetHeterogeneousCpuInfo() {
  static const Maybe<HeterogeneousCpuInfo> cpuInfo =
      CreateHeterogeneousCpuInfo();
  return cpuInfo;
}

}  // namespace mozilla::hal_impl
