/* -*- Mode: C++; tab-width: 8; indent-tabs-mode: nil; c-basic-offset: 2 -*- */
/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

#include "ModelFileUtils.h"

#include "mozilla/ErrorNames.h"
#include "mozilla/ErrorResult.h"
#include "mozilla/Logging.h"
#include "mozilla/UniquePtrExtensions.h"
#include "mozilla/dom/BindingUtils.h"
#include "mozilla/dom/Blob.h"
#include "mozilla/dom/BlobBinding.h"
#include "mozilla/ipc/FileDescriptor.h"
#include "nsIFileStreams.h"
#include "nsIInputStream.h"
#include "prio.h"
#include "private/pprio.h"

#ifdef XP_WIN
#  include <fcntl.h>
#  include <io.h>
#else
#  include <unistd.h>
#endif

namespace mozilla::hwinference {

extern LazyLogModule gHWInferenceLog;
#define LOGE(...) MOZ_LOG_FMT(gHWInferenceLog, LogLevel::Error, __VA_ARGS__)

nsresult BlobToFileDescriptor(dom::Blob& aBlob, ipc::FileDescriptor* aDesc) {
  ErrorResult errorResult;
  nsCOMPtr<nsIInputStream> stream;
  aBlob.CreateInputStream(getter_AddRefs(stream), errorResult);
  if (errorResult.Failed()) {
    LOGE("{} - ERROR: Failed to create input stream from blob", __func__);
    errorResult.SuppressException();
    return NS_ERROR_UNEXPECTED;
  }

  nsCOMPtr<nsIFileMetadata> fileMetadata = do_QueryInterface(stream);
  if (!fileMetadata) {
    LOGE("{} - ERROR: Stream doesn't support nsIFileMetadata", __func__);
    return NS_ERROR_UNEXPECTED;
  }

  PRFileDesc* fileDesc;
  nsresult getRv = fileMetadata->GetFileDescriptor(&fileDesc);
  if (NS_FAILED(getRv)) {
    LOGE("{} - ERROR: GetFileDescriptor failed: {}", __func__, getRv);
    return getRv;
  }

  ipc::FileDescriptor fd(ipc::FileDescriptor::PlatformHandleType(
      PR_FileDesc2NativeHandle(fileDesc)));
  if (!fd.IsValid()) {
    LOGE("{} - ERROR: Failed to get native handle", __func__);
    return NS_ERROR_UNEXPECTED;
  }

  *aDesc = std::move(fd);
  return NS_OK;
}

nsresult BlobJSObjectToFileDescriptor(JSContext* aCx,
                                      JS::Handle<JS::Value> aValue,
                                      ipc::FileDescriptor* aDesc) {
  if (!aValue.isObject()) {
    return NS_ERROR_UNEXPECTED;
  }

  RefPtr<dom::Blob> blob;
  nsresult rv = UNWRAP_OBJECT(Blob, &aValue.toObject(), blob);
  if (NS_FAILED(rv)) {
    LOGE("BlobJSObjectToFileDescriptor - ERROR: Failed to unwrap Blob: {}", rv);
    return rv;
  }
  return BlobToFileDescriptor(*blob, aDesc);
}

Result<FILE*, const char*> OpenModelFile(const ipc::FileDescriptor& aFile) {
  if (!aFile.IsValid()) {
    return Err("invalid model file descriptor");
  }
  // fdopen()/_open_osfhandle() take ownership of the handle: pass a duplicate.
  UniqueFileHandle handle =
      DuplicateFileHandle(aFile.ClonePlatformHandle().get());
  if (!handle) {
    return Err("DuplicateFileHandle failed");
  }
#ifdef XP_WIN
  int fd = _open_osfhandle(handle.release(), _O_RDONLY);
  if (fd == -1) {
    return Err("_open_osfhandle failed");
  }
  FILE* fp = fdopen(fd, "rb");
  if (!fp) {
    _close(fd);
  }
#else
  int fd = handle.release();
  FILE* fp = fdopen(fd, "r");
  if (!fp) {
    close(fd);
  }
#endif
  if (!fp) {
    return Err("fdopen failed");
  }
  return fp;
}

#undef LOGE

}  // namespace mozilla::hwinference
