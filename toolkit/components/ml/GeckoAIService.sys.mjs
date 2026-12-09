/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

// HWInferenceModel and TextEmbedder are ChromeOnly WebIDL interfaces
// (dom/chrome-webidl).
/* global HWInferenceModel, TextEmbedder */

/**
 * Inference for Firefox features, in the HWInference utility process. The
 * service owns every model and every context there: one copy of the weights
 * per model file, shared by the contexts that run on it and gone with the last
 * of them.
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

/**
 * @typedef {object} EmbedOptions
 * @property {ModelFile} model
 * @property {string} purpose - What the vectors are for, as
 *   "feature:use". Each purpose has a context of its own.
 * @property {number} [maxTokens] - Each text is cut to this many tokens.
 *   The model's own limit when left out.
 * @property {number} [numThreads] - The threads embedding takes, see
 *   embeddingThreads() when left out.
 * @property {number} [ttlMs] - How long the context may stay once this call
 *   is done, capped at MAX_TTL_MS.
 */

/**
 * What loading a model cost the call that started it.
 *
 * @typedef {object} ModelLoad
 * @property {number} durationMs - Getting the file from the model hub,
 *   starting the process when none runs, and reading the weights.
 */

/**
 * @typedef {object} EmbedResult
 * @property {Float32Array[]} embeddings - One vector per text: mean-pooled
 *   unless the model says otherwise, and of unit length.
 * @property {ModelLoad | null} load - Null when the model was loaded already.
 * @property {HWInferenceResources | null} resources - The inference process
 *   around the embedding. Null when there was no text.
 * @property {HWInferenceDeviceKind | null} deviceKind - Where the model is
 *   loaded. Null when there was no text.
 */

/**
 * @typedef {object} WarmupOptions
 * @property {string} [purpose] - Whom a download of the file is for.
 * @property {number} [ttlMs] - How long the model may stay without a context
 *   on it, capped at MAX_TTL_MS.
 */

/**
 * @typedef {object} WarmupResult
 * @property {ModelLoad | null} load - Null when the model was loaded already.
 * @property {HWInferenceDeviceKind} deviceKind - Where the model is loaded.
 */

const lazy = XPCOMUtils.declareLazy({
  MLEngineParent:
    "moz-src:///toolkit/components/ml/actors/MLEngineParent.sys.mjs",
  MLTelemetry: "chrome://global/content/ml/MLTelemetry.sys.mjs",
  clearTimeout: "resource://gre/modules/Timer.sys.mjs",
  generateUUID: "chrome://global/content/ml/Utils.sys.mjs",
  mlUtils: { service: "@mozilla.org/ml-utils;1", iid: Ci.nsIMLUtils },
  setTimeout: "resource://gre/modules/Timer.sys.mjs",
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

const EMBEDDING_TASK = "feature-extraction";

const MAX_TTL_MS = 10 * 60 * 1000;

function assertEnabled() {
  if (!lazy.enabled) {
    throw new Error("GeckoAIService is disabled. Check the browser.ml prefs.");
  }
}

/** @param {ModelFile} model */
const modelKey = ({ id, revision, file }) => `${id}/${revision}/${file}`;

/**
 * @param {ModelFile} model
 * @param {string} taskName
 * @param {string} [purpose] - Whom a download of the file is for.
 * @returns {Promise<HWInferenceModel>} A failure names its step, see
 *   MLTelemetry.failedStep().
 */
async function loadModel({ id, revision, file }, taskName, purpose) {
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
      purpose,
      sessionId,
    });
  }
  try {
    return await HWInferenceModel.load(blob);
  } catch (error) {
    lazy.MLTelemetry.setFailedStep(error, "model-load");
    throw error;
  }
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

/**
 * Four threads for a single text, half of the cores for a batch.
 *
 * @param {boolean} batch
 */
function embeddingThreads(batch) {
  const cores = Math.max(1, lazy.mlUtils.getOptimalCPUConcurrency());
  const single = Math.min(4, cores);
  return batch ? Math.max(single, Math.floor(cores / 2)) : single;
}

/**
 * One TextEmbedder, created by its first call. The calls in flight keep it,
 * then the time to live of the last one to finish.
 */
class EmbeddingContext {
  /**
   * @type {Promise<{
   *   loaded: LoadedModel,
   *   embedder: TextEmbedder,
   *   load: ModelLoad | null,
   * }> | null}
   */
  #opened = null;
  #calls = 0;
  #expiry = 0;

  /**
   * @param {ModelFile} model
   * @param {string} purpose
   * @param {TextEmbedderOptions} options
   * @param {() => void} onExpired
   */
  constructor(model, purpose, options, onExpired) {
    this.model = model;
    this.purpose = purpose;
    this.options = options;
    this.onExpired = onExpired;
  }

  /**
   * @param {string[]} texts
   * @param {number} ttlMs
   * @returns {Promise<EmbedResult>}
   */
  async embed(texts, ttlMs) {
    this.#calls++;
    lazy.clearTimeout(this.#expiry);
    try {
      return await this.#embed(texts, /* retry */ true);
    } finally {
      if (--this.#calls === 0) {
        this.#expiry = lazy.setTimeout(this.onExpired, ttlMs);
      }
    }
  }

  /**
   * @param {string[]} texts
   * @param {boolean} retry
   * @returns {Promise<EmbedResult>}
   */
  async #embed(texts, retry) {
    // Only the call that opens the context reports the load.
    const opens = !this.#opened;
    const opened = (this.#opened ??= this.#open());
    let loaded;
    try {
      let embedder, load;
      ({ loaded, embedder, load } = await opened);
      const { embeddings, resources } = await embedder.embed(texts);
      return {
        embeddings,
        load: opens ? load : null,
        resources,
        deviceKind: loaded.model.deviceKind,
      };
    } catch (error) {
      // An AbortError is how a model or an embedder reports that its process
      // went away.
      if (/** @type {any} */ (error)?.name !== "AbortError") {
        throw error;
      }
      if (loaded) {
        GeckoAIService._forgetModel(loaded);
      }
      if (this.#opened === opened) {
        this.close();
      }
      if (!retry) {
        throw error;
      }
      return this.#embed(texts, false);
    }
  }

  #open() {
    const opened = this.#create();
    // A failed creation is not kept: the next call creates again.
    opened.catch(() => {
      if (this.#opened === opened) {
        this.#opened = null;
      }
    });
    return opened;
  }

  async #create() {
    const { loaded, load } = await GeckoAIService._loadModel(
      this.model,
      EMBEDDING_TASK,
      this.purpose
    );
    try {
      const embedder = await TextEmbedder.create(loaded.model, this.options);
      return { loaded, embedder, load };
    } catch (error) {
      lazy.MLTelemetry.setFailedStep(error, "model-load");
      if (/** @type {any} */ (error)?.name === "AbortError") {
        GeckoAIService._forgetModel(loaded);
      }
      GeckoAIService._releaseModel(loaded);
      throw error;
    }
  }

  close() {
    lazy.clearTimeout(this.#expiry);
    const opened = this.#opened;
    this.#opened = null;
    opened?.then(
      ({ loaded, embedder }) => {
        embedder.terminate();
        GeckoAIService._releaseModel(loaded);
      },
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
   * The embedding contexts, by purpose, model and options. Tests read it.
   *
   * @type {Map<string, EmbeddingContext>}
   */
  _contexts: new Map(),

  /**
   * The models warmup() keeps, by model file. Tests read it.
   *
   * @type {Map<string, { loaded: LoadedModel, timer: number }>}
   */
  _warm: new Map(),

  /**
   * Loads a model ahead of the calls that run on it. Without it the first of
   * them loads the model, and reports the load the same way.
   *
   * @param {ModelFile} model
   * @param {WarmupOptions} [options]
   * @returns {Promise<WarmupResult>}
   */
  async warmup(model, { purpose, ttlMs = 0 } = {}) {
    const { loaded, load } = await this._loadModel(
      model,
      EMBEDDING_TASK,
      purpose
    );
    const { key } = loaded;
    const kept = this._warm.get(key);
    if (kept) {
      lazy.clearTimeout(kept.timer);
      this._releaseModel(kept.loaded);
    }
    const timer = lazy.setTimeout(
      () => {
        if (this._warm.get(key)?.timer === timer) {
          this._warm.delete(key);
          this._releaseModel(loaded);
        }
      },
      Math.min(ttlMs, MAX_TTL_MS)
    );
    this._warm.set(key, { loaded, timer });
    return { load, deviceKind: loaded.model.deviceKind };
  },

  /**
   * Embeds texts with a model of the model hub, in the HWInference process.
   * Calls with one purpose run in order; purposes run in parallel.
   *
   * @param {string[]} texts
   * @param {EmbedOptions} options
   * @returns {Promise<EmbedResult>}
   */
  async embed(
    texts,
    { model, purpose, maxTokens = 0, numThreads = 0, ttlMs = 0 }
  ) {
    if (!Array.isArray(texts) || texts.some(text => typeof text !== "string")) {
      throw new TypeError("GeckoAIService.embed: texts must be strings");
    }
    if (!purpose || typeof purpose !== "string") {
      throw new TypeError("GeckoAIService.embed: a purpose is required");
    }
    assertEnabled();
    if (!texts.length) {
      return { embeddings: [], load: null, resources: null, deviceKind: null };
    }

    const options = {
      maxTokens,
      numThreads: numThreads || embeddingThreads(texts.length > 1),
    };
    const key = JSON.stringify([
      purpose,
      model.id,
      model.revision,
      model.file,
      options,
    ]);
    let context = this._contexts.get(key);
    if (!context) {
      const created = new EmbeddingContext(model, purpose, options, () => {
        if (this._contexts.get(key) === created) {
          this._contexts.delete(key);
        }
        created.close();
      });
      this._contexts.set(key, created);
      context = created;
    }
    return context.embed(texts, Math.min(ttlMs, MAX_TTL_MS));
  },

  /**
   * Loads the model on first use and shares it from then on.
   *
   * @param {ModelFile} model
   * @param {string} taskName - The task the model hub files the model under.
   * @param {string} [purpose] - Whom a download of the file is for.
   * @returns {Promise<LoadedModel>} To give back with _releaseModel().
   */
  async _acquireModel(model, taskName, purpose) {
    assertEnabled();
    const key = modelKey(model);
    let loaded = this._models.get(key);
    if (!loaded) {
      loaded = new LoadedModel(key, loadModel(model, taskName, purpose));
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
   * _acquireModel(), timed for the call that starts the load.
   *
   * @param {ModelFile} model
   * @param {string} taskName
   * @param {string} [purpose]
   * @returns {Promise<{ loaded: LoadedModel, load: ModelLoad | null }>}
   */
  async _loadModel(model, taskName, purpose) {
    const start = ChromeUtils.now();
    const starts = !this._models.has(modelKey(model));
    const loaded = await this._acquireModel(model, taskName, purpose);
    return {
      loaded,
      load: starts ? { durationMs: ChromeUtils.now() - start } : null,
    };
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
    for (const context of this._contexts.values()) {
      context.close();
    }
    this._contexts.clear();
    for (const { timer } of this._warm.values()) {
      lazy.clearTimeout(timer);
    }
    this._warm.clear();
    for (const loaded of this._models.values()) {
      loaded.terminate();
    }
    this._models.clear();
  },
};
