/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

#include "build-info.h"

int llama_build_number(void) { return 0; }

const char* llama_commit(void) { return "unknown"; }

const char* llama_compiler(void) { return ""; }

const char* llama_build_target(void) { return ""; }

const char* llama_build_info(void) { return "unknown"; }

void llama_print_build_info(void) {}
