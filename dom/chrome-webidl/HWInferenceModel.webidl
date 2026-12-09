/* -*- Mode: IDL; tab-width: 2; indent-tabs-mode: nil; c-basic-offset: 2 -*- */
/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

dictionary HWInferenceModelOptions {
  HWInferencePlacement placement = {};
};

/**
 * One model file loaded in the browser inference process, for tasks to run
 * on. The file and the placement identify a model.
 */
[ChromeOnly, Exposed=Window]
interface HWInferenceModel {
  /**
   * The Blob must be file-backed. Rejects with NotSupportedError when no
   * device of the placement can load the file, and with AbortError when the
   * inference process goes away first.
   */
  [Throws]
  static Promise<HWInferenceModel> load(Blob file,
                                        optional HWInferenceModelOptions options = {});

  /**
   * The weights are freed once the last task created on the model is
   * terminated too. Idempotent.
   */
  undefined terminate();

  /** Id of the device that loaded the model, see HWInferenceDevice. */
  readonly attribute UTF8String device;
  readonly attribute HWInferenceDeviceKind deviceKind;
};
