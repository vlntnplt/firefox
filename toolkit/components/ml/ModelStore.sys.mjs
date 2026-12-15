/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

/* global HWInferenceModel */

import { XPCOMUtils } from "resource://gre/modules/XPCOMUtils.sys.mjs";

const lazy = XPCOMUtils.declareLazy({
  MLTelemetry: "chrome://global/content/ml/MLTelemetry.sys.mjs",
  fetchModelFile: "moz-src:///toolkit/components/ml/ModelFetch.sys.mjs",
});

/**
 * @typedef {object} ModelFile
 * @property {string} id
 * @property {string} revision
 * @property {string} file
 * @property {string} [hubRootUrl]
 * @property {string} [hubUrlTemplate]
 */

/**
 * Who a model is loaded for. The hub records the download under it.
 *
 * @typedef {object} ModelRequester
 * @property {string} taskName
 * @property {string} featureId
 */

/** @param {ModelFile} model */
export const modelKey = ({ id, revision, file }) => `${id}/${revision}/${file}`;

/**
 * @param {ModelFile} model
 * @param {ModelRequester} requester
 * @returns {Promise<Blob>}
 */
async function fetchFile(model, requester) {
  try {
    return await lazy.fetchModelFile({
      modelId: model.id,
      modelRevision: model.revision,
      modelFile: model.file,
      modelHubRootUrl: model.hubRootUrl,
      modelHubUrlTemplate: model.hubUrlTemplate,
      taskName: requester.taskName,
      engineId: requester.featureId,
      featureId: requester.featureId,
    });
  } catch (error) {
    if (!lazy.MLTelemetry.failedStep(error)) {
      lazy.MLTelemetry.setFailedStep(error, "model-download");
    }
    throw error;
  }
}

/**
 * @param {ModelFile} model
 * @param {ModelRequester} requester
 * @returns {Promise<HWInferenceModel>}
 */
async function loadModel(model, requester) {
  const blob = await fetchFile(model, requester);
  try {
    return await HWInferenceModel.load(blob);
  } catch (error) {
    lazy.MLTelemetry.setFailedStep(
      error,
      /** @type {any} */ (error)?.name === "NotSupportedError"
        ? "runtime-load"
        : "model-load"
    );
    throw error;
  }
}

class LoadedModel {
  unloaded = false;
  /** @type {HWInferenceModel | null} */
  model = null;

  /**
   * @param {string} key
   * @param {ModelFile} file
   * @param {Promise<HWInferenceModel>} loading
   */
  constructor(key, file, loading) {
    this.key = key;
    this.file = file;
    this.loading = loading.then(model => (this.model = model));
  }

  unload() {
    this.unloaded = true;
    if (models.get(this.key) === this) {
      models.delete(this.key);
    }
    this.loading.then(
      model => model.terminate(),
      () => {}
    );
  }
}

/** @type {Map<string, LoadedModel>} */
const models = new Map();

/**
 * The models loaded in the HWInference process: one HWInferenceModel per
 * model file, handed to every caller that asks for the file. A model stays
 * loaded until the store is told to unload it.
 */
export const ModelStore = {
  /**
   * Leaves the model file on disk, downloading it when it is missing.
   *
   * @param {ModelFile} model
   * @param {ModelRequester} requester
   */
  async fetch(model, requester) {
    await fetchFile(model, requester);
  },

  /**
   * @param {ModelFile} model
   * @param {ModelRequester} requester
   * @returns {Promise<{ model: HWInferenceModel, loadMs: number | null }>}
   *   loadMs is how long the load took, for the call that started it.
   */
  async load(model, requester) {
    const start = ChromeUtils.now();
    const key = modelKey(model);
    let loaded = models.get(key);
    const starts = !loaded;
    if (!loaded) {
      loaded = new LoadedModel(key, model, loadModel(model, requester));
      models.set(key, loaded);
    }
    let handle;
    try {
      handle = await loaded.loading;
    } catch (error) {
      loaded.unload();
      throw error;
    }
    if (loaded.unloaded) {
      const error = new Error(
        "ModelStore: the model was unloaded while it loaded"
      );
      lazy.MLTelemetry.setFailedStep(error, "model-load");
      throw error;
    }
    return { model: handle, loadMs: starts ? ChromeUtils.now() - start : null };
  },

  /** @param {ModelFile} model */
  isLoaded(model) {
    return models.has(modelKey(model));
  },

  /**
   * Terminates the model. The next load() loads it again.
   *
   * @param {ModelFile} model
   * @param {HWInferenceModel} [lost]
   *   The handle of a model whose process went away. A model loaded since is
   *   left alone.
   */
  unload(model, lost) {
    const loaded = models.get(modelKey(model));
    if (loaded && (!lost || loaded.model === lost)) {
      loaded.unload();
    }
  },

  clear() {
    for (const loaded of Array.from(models.values())) {
      loaded.unload();
    }
  },

  /**
   * @returns {{
   *   id: string,
   *   revision: string,
   *   file: string,
   *   deviceKind: HWInferenceDeviceKind | null,
   * }[]}
   */
  snapshot() {
    return Array.from(models.values(), ({ file, model }) => ({
      id: file.id,
      revision: file.revision,
      file: file.file,
      deviceKind: model?.deviceKind ?? null,
    }));
  },
};
