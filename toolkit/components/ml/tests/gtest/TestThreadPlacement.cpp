/* -*- Mode: C++; tab-width: 8; indent-tabs-mode: nil; c-basic-offset: 2 -*- */
/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

#include "gtest/gtest.h"
#include "mozilla/hwinference/ThreadPlacement.h"

#include <thread>

#ifdef XP_LINUX
#  include <sched.h>
#endif

using namespace mozilla;
using namespace mozilla::hwinference;

static Maybe<hal::HeterogeneousCpuInfo> Cpus(
    std::initializer_list<uint32_t> aBig,
    std::initializer_list<uint32_t> aMedium,
    std::initializer_list<uint32_t> aLittle) {
  hal::HeterogeneousCpuInfo info;
  info.mTotalNumCpus = aBig.size() + aMedium.size() + aLittle.size();
  for (uint32_t cpu : aBig) {
    info.mBigCpus[cpu] = true;
  }
  for (uint32_t cpu : aMedium) {
    info.mMediumCpus[cpu] = true;
  }
  for (uint32_t cpu : aLittle) {
    info.mLittleCpus[cpu] = true;
  }
  return Some(info);
}

TEST(ThreadPlacement, PerformanceCoresOfAHybridMachine)
{
  EXPECT_EQ(PerformanceCpus(Cpus({0, 1, 2, 3}, {}, {4, 5, 6, 7})),
            (nsTArray<uint32_t>{0, 1, 2, 3}));
  EXPECT_EQ(PerformanceCpus(Cpus({6, 7}, {2, 3, 4, 5}, {0, 1})),
            (nsTArray<uint32_t>{6, 7}));
  EXPECT_EQ(PerformanceCpus(Cpus({7}, {4, 5, 6}, {0, 1, 2, 3})),
            (nsTArray<uint32_t>{7}));
}

TEST(ThreadPlacement, NoPerformanceCoresWhenTheCoresAreAllAlike)
{
  EXPECT_TRUE(PerformanceCpus(Cpus({0, 1, 2, 3}, {}, {})).IsEmpty());
  EXPECT_TRUE(PerformanceCpus(Nothing()).IsEmpty());
}

#ifdef XP_LINUX
TEST(ThreadPlacement, ThreadsArePinnedOnlyToEnoughAllowedCpus)
{
  cpu_set_t allowed;
  ASSERT_EQ(sched_getaffinity(0, sizeof(allowed), &allowed), 0);
  nsTArray<uint32_t> cpus;
  for (uint32_t cpu = 0; cpu < CPU_SETSIZE && cpus.Length() < 2; cpu++) {
    if (CPU_ISSET(cpu, &allowed)) {
      cpus.AppendElement(cpu);
    }
  }
  if (cpus.Length() < 2) {
    return;
  }
  EXPECT_EQ(CpusToPin(2, cpus), cpus);
  EXPECT_EQ(CpusToPin(1, cpus), cpus);
  EXPECT_TRUE(CpusToPin(3, cpus).IsEmpty());
  EXPECT_TRUE(CpusToPin(2, nsTArray<uint32_t>()).IsEmpty());

  nsTArray<uint32_t> one;
  nsTArray<uint32_t> two;
  std::thread thread([&] {
    cpu_set_t restricted;
    CPU_ZERO(&restricted);
    CPU_SET(cpus[0], &restricted);
    sched_setaffinity(0, sizeof(restricted), &restricted);
    one = CpusToPin(1, cpus);
    two = CpusToPin(2, cpus);
  });
  thread.join();
  EXPECT_EQ(one, (nsTArray<uint32_t>{cpus[0]}));
  EXPECT_TRUE(two.IsEmpty()) << "two threads are not kept on one CPU";
}
#endif
