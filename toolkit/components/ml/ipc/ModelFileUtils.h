/* -*- Mode: C++; tab-width: 8; indent-tabs-mode: nil; c-basic-offset: 2 -*- */
/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

#ifndef mozilla_hwinference_ModelFileUtils_h
#define mozilla_hwinference_ModelFileUtils_h

#include <cstdio>

#include "js/RootingAPI.h"
#include "js/TypeDecls.h"
#include "mozilla/Result.h"
#include "nsError.h"

namespace mozilla::dom {
class Blob;
}

namespace mozilla::ipc {
class FileDescriptor;
}

namespace mozilla::hwinference {

// Duplicates the Blob's descriptor; fails if the Blob is not file-backed.
nsresult BlobToFileDescriptor(dom::Blob& aBlob, ipc::FileDescriptor* aDesc);
nsresult BlobJSObjectToFileDescriptor(JSContext* aCx,
                                      JS::Handle<JS::Value> aValue,
                                      ipc::FileDescriptor* aDesc);

// The error names the step that failed.
Result<FILE*, const char*> OpenModelFile(const ipc::FileDescriptor& aFile);

}  // namespace mozilla::hwinference

#endif  // mozilla_hwinference_ModelFileUtils_h
