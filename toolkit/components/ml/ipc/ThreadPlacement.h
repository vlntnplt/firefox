/* -*- Mode: C++; tab-width: 8; indent-tabs-mode: nil; c-basic-offset: 2 -*- */
/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

#ifndef mozilla_hwinference_ThreadPlacement_h
#define mozilla_hwinference_ThreadPlacement_h

#include "mozilla/Hal.h"
#include "mozilla/HalTypes.h"
#include "mozilla/Maybe.h"
#include "nsTArray.h"

namespace mozilla::hwinference {

/**
 * The performance cores of a machine that has other cores too. Read in the
 * parent process, which knows the core types.
 */
nsTArray<uint32_t> PerformanceCpus(const Maybe<hal::HeterogeneousCpuInfo>&
                                       aInfo = hal::GetHeterogeneousCpuInfo());

/**
 * The CPUs to keep aNumThreads threads on: those of aPreferred the calling
 * thread may run on, when there are at least aNumThreads of them. Empty
 * leaves the threads to the scheduler.
 */
nsTArray<uint32_t> CpusToPin(uint32_t aNumThreads,
                             const nsTArray<uint32_t>& aPreferred);

}  // namespace mozilla::hwinference

#endif  // mozilla_hwinference_ThreadPlacement_h
