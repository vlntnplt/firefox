/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

// HWInferenceModel is a ChromeOnly WebIDL interface (dom/chrome-webidl).
/* global HWInferenceModel */

/**
 * Inference for Firefox features, in the HWInference utility process. The
 * service owns every model loaded there: one copy of the weights per model
 * file, shared by the tasks that run on it and gone with the last of them.
 */

import { XPCOMUtils } from "resource://gre/modules/XPCOMUtils.sys.mjs";

/**
 * A GGUF on the model hub.
 *
 * @typedef {object} ModelFile
 * @property {string} id - "organization/name".
 * @property {string} revision
 * @property {string} file
 */

const lazy = XPCOMUtils.declareLazy({
  MLEngineParent:
    "moz-src:///toolkit/components/ml/actors/MLEngineParent.sys.mjs",
  generateUUID: "chrome://global/content/ml/Utils.sys.mjs",
  enabled: {
    pref: "browser.ml.enable",
    default: true,
    onUpdate: () => {
      if (!lazy.enabled) {
        GeckoAIService._unload();
      }
    },
  },
});

// The model hub files what the service downloads under this engine.
const HUB_ENGINE_ID = "gecko-ai-service";

function assertEnabled() {
  if (!lazy.enabled) {
    throw new Error("GeckoAIService is disabled. Check the browser.ml prefs.");
  }
}

/**
 * @param {ModelFile} model
 * @param {string} taskName
 * @returns {Promise<HWInferenceModel>}
 */
async function loadModel({ id, revision, file }, taskName) {
  const hub = await lazy.MLEngineParent.createModelHub();
  const sessionId = lazy.generateUUID();
  let blob;
  try {
    [blob] = await hub.getModelFileAsBlob({
      engineId: HUB_ENGINE_ID,
      taskName,
      model: id,
      revision,
      file,
      modelHubRootUrl: hub.rootUrl,
      modelHubUrlTemplate: hub.urlTemplate,
      featureId: HUB_ENGINE_ID,
      sessionId,
    });
  } finally {
    await hub.notifyModelDownloadComplete({
      engineId: HUB_ENGINE_ID,
      model: id,
      revision,
      featureId: HUB_ENGINE_ID,
      sessionId,
    });
  }
  return HWInferenceModel.load(blob);
}

/** One model in the inference process, and how many tasks hold it. */
class LoadedModel {
  users = 0;
  /** @type {HWInferenceModel | null} */
  model = null;

  /**
   * @param {string} key
   * @param {Promise<HWInferenceModel>} loading
   */
  constructor(key, loading) {
    this.key = key;
    this.loading = loading.then(model => (this.model = model));
  }

  terminate() {
    this.loading.then(
      model => model.terminate(),
      () => {}
    );
  }
}

export const GeckoAIService = {
  /**
   * The models handed out, by model file. Tests read it.
   *
   * @type {Map<string, LoadedModel>}
   */
  _models: new Map(),

  /**
   * Loads the model on first use and shares it from then on.
   *
   * @param {ModelFile} model
   * @param {string} taskName - The task the model hub files the model under.
   * @returns {Promise<LoadedModel>} To give back with _releaseModel().
   */
  async _acquireModel(model, taskName) {
    assertEnabled();
    const key = `${model.id}/${model.revision}/${model.file}`;
    let loaded = this._models.get(key);
    if (!loaded) {
      loaded = new LoadedModel(key, loadModel(model, taskName));
      this._models.set(key, loaded);
    }
    loaded.users++;
    try {
      await loaded.loading;
      assertEnabled();
    } catch (error) {
      // A failed load is not kept: the next call loads again.
      this._forgetModel(loaded);
      this._releaseModel(loaded);
      throw error;
    }
    return loaded;
  },

  /**
   * The weights go with their last user.
   *
   * @param {LoadedModel} loaded
   */
  _releaseModel(loaded) {
    if (--loaded.users > 0) {
      return;
    }
    this._forgetModel(loaded);
    loaded.terminate();
  },

  /**
   * Stops handing out a model whose process went away. Its users still
   * release it.
   *
   * @param {LoadedModel} loaded
   */
  _forgetModel(loaded) {
    if (this._models.get(loaded.key) === loaded) {
      this._models.delete(loaded.key);
    }
  },

  /** The kill switch: nothing stays loaded. */
  _unload() {
    for (const loaded of this._models.values()) {
      loaded.terminate();
    }
    this._models.clear();
  },
};
