/* -*- Mode: C++; tab-width: 8; indent-tabs-mode: nil; c-basic-offset: 2 -*- */
/* vim: set ts=8 sts=2 et sw=2 tw=80: */
/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

#ifndef MozInferenceExceptionGuard_h_
#define MozInferenceExceptionGuard_h_

#include <stddef.h>

#include "mozilla/Types.h"

namespace mozilla::mozinference {

struct MozInferenceLib;

bool TakeException(char* aMessage, size_t aSize);

}  // namespace mozilla::mozinference

extern "C" {

MOZ_EXPORT void MozInferenceLink(mozilla::mozinference::MozInferenceLib* aLib);
}

#endif
