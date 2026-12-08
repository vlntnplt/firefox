/* -*- Mode: C++; tab-width: 8; indent-tabs-mode: nil; c-basic-offset: 2 -*- */
/* vim: set ts=8 sts=2 et sw=2 tw=80: */
/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

#include "MozInferenceExceptionGuard.h"

#include <exception>
#include <type_traits>

#include "MozInferenceRuntimeLinker.h"
#ifdef XP_MACOSX
#  include "ggml-metal.h"
#endif

namespace {

using mozilla::Ok;
using mozilla::mozinference::MozInferenceResultFor;

// Returns what Function throws as an error, so that no exception unwinds into
// libxul, which is built without exceptions.
template <auto Function>
struct Guarded;

template <typename Ret, typename... Args, Ret (*Function)(Args...)>
struct Guarded<Function> {
  static MozInferenceResultFor<Ret> Call(Args... aArgs) noexcept {
    try {
      if constexpr (std::is_void_v<Ret>) {
        Function(aArgs...);
        return Ok{};
      } else {
        return Function(aArgs...);
      }
    } catch (const std::exception& e) {
      return MozInferenceResultFor<Ret>::Err(e.what());
    } catch (...) {
      return MozInferenceResultFor<Ret>::Err("unknown exception");
    }
  }
};

}  // namespace

void MozInferenceLink(mozilla::mozinference::MozInferenceLib* aLib) {
  using namespace mozilla::llama;
#define GUARD_FUNCTION(ret, name, params) \
  aLib->fallible.name = &Guarded<&name>::Call;
  MOZINFERENCE_FUNCTION_LIST(GUARD_FUNCTION)
#undef GUARD_FUNCTION
}
