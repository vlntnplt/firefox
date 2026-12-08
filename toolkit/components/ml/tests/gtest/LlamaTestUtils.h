/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

#ifndef LlamaTestUtils_h_
#define LlamaTestUtils_h_

#include <stdio.h>

#include "gtest/gtest.h"
#include "mozilla/RefPtr.h"
#include "mozilla/llama/LlamaBackend.h"

inline already_AddRefed<mozilla::llama::LlamaBackend> LoadLlamaBackend(
    const char* aFile) {
  FILE* fp = fopen(aFile, "rb");
  EXPECT_TRUE(fp) << aFile;
  if (!fp) {
    return nullptr;
  }
  mozilla::llama::LlamaModelOptions options;
  options.mUseMmap = false;
  options.mContext.mNThreads = 1;
  options.mContext.mNThreadsBatch = 1;
  RefPtr<mozilla::llama::LlamaBackend> backend =
      new mozilla::llama::LlamaBackend();
  auto loaded = backend->Reinitialize(options, fp);
  fclose(fp);
  EXPECT_TRUE(loaded.isOk());
  return loaded.isOk() ? backend.forget() : nullptr;
}

#endif
