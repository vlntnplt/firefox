/* -*- Mode: IDL; tab-width: 2; indent-tabs-mode: nil; c-basic-offset: 2 -*- */
/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

dictionary HWInferenceModelOptions {
  HWInferencePlacement placement = {};
};

/**
 * A model loaded in the HWInference process.
 *
 * The promises of HWInferenceModel and of the interfaces that take one reject
 * with:
 *  - TypeError: an option is out of range.
 *  - DataError: the file, the model or a text cannot be used.
 *  - InvalidStateError: the model or the object was terminated.
 *  - NotSupportedError: llama.cpp, or the device asked for, is not available.
 *  - AbortError: the inference process went away. A new load can succeed.
 *  - OperationError: the inference process could not be started, or the
 *    backend failed.
 */
[ChromeOnly, Exposed=Window]
interface HWInferenceModel {
  [Throws]
  static Promise<HWInferenceModel> load(Blob file,
                                        optional HWInferenceModelOptions options = {});

  /**
   * Releases the handle. Objects created with the model keep the weights
   * loaded until the last of them is terminated.
   */
  undefined terminate();

  readonly attribute UTF8String device;
  readonly attribute HWInferenceDeviceKind deviceKind;
};
