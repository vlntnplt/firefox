/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

import { XPCOMUtils } from "resource://gre/modules/XPCOMUtils.sys.mjs";

const lazy = XPCOMUtils.declareLazy({
  MLEngineParent:
    "moz-src:///toolkit/components/ml/actors/MLEngineParent.sys.mjs",
  generateUUID: "chrome://global/content/ml/Utils.sys.mjs",
});

/**
 * @typedef {object} ModelFileRequest
 * @property {string} modelId
 * @property {string} modelRevision
 * @property {string} modelFile
 * @property {string} taskName
 * @property {string} engineId
 * @property {string | null} [featureId]
 * @property {string | null} [purpose]
 * @property {string | null} [modelHubRootUrl]
 * @property {string | null} [modelHubUrlTemplate]
 */

/**
 * Gets a model file from the hub, downloading it when it is not cached, and
 * reports the download as complete.
 *
 * @param {ModelFileRequest} request
 * @param {object} [observers]
 * @param {Function} [observers.progressCallback]
 * @param {AbortSignal} [observers.abortSignal]
 * @returns {Promise<Blob>}
 */
export async function fetchModelFile(
  request,
  { progressCallback, abortSignal } = {}
) {
  const featureId = request.featureId ?? request.engineId;
  const hub = await lazy.MLEngineParent.createModelHub({
    rootUrl: request.modelHubRootUrl,
    urlTemplate: request.modelHubUrlTemplate,
  });
  const sessionId = lazy.generateUUID();
  try {
    const [blob] = await hub.getModelFileAsBlob({
      engineId: request.engineId,
      taskName: request.taskName,
      model: request.modelId,
      revision: request.modelRevision,
      file: request.modelFile,
      modelHubRootUrl: request.modelHubRootUrl,
      modelHubUrlTemplate: request.modelHubUrlTemplate,
      progressCallback,
      abortSignal,
      featureId,
      sessionId,
    });
    return blob;
  } finally {
    await hub.endDownloadSession({
      engineId: request.engineId,
      model: request.modelId,
      revision: request.modelRevision,
      featureId,
      purpose: request.purpose,
      sessionId,
    });
  }
}
