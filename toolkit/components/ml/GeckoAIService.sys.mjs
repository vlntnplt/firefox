/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

/* global TextEmbedder */

import { XPCOMUtils } from "resource://gre/modules/XPCOMUtils.sys.mjs";

/**
 * @typedef {import("moz-src:///toolkit/components/ml/ModelStore.sys.mjs").ModelFile} ModelFile
 */

/**
 * @typedef {object} EmbedOptions
 * @property {ModelFile} model
 * @property {string} featureId
 *   The feature the call is made for. Telemetry and model downloads are
 *   attributed to it.
 * @property {string} purpose
 *   What the texts are embedded for, e.g. semantic-history:embed-query. Calls
 *   with the same purpose, model and thread count share a context and run in
 *   order. Different purposes run side by side on the same weights.
 * @property {number} numThreads
 *   Required, as it identifies the context: one purpose called with two
 *   counts has two contexts.
 * @property {number} [ttlMs]
 *   How long what the call needed stays in memory after it: nothing when
 *   omitted, ten minutes at most. A call extends the time an earlier call
 *   asked for and never shortens it.
 * @property {number} [maxTokens]
 *   Texts are cut at this many tokens. Zero is the model's limit.
 * @property {string | symbol} [flowId]
 */

/**
 * @typedef {object} EnsureOptions
 * @property {string} featureId
 * @property {number} [ttlMs]
 *   Omitted, the model file is left on disk. Otherwise the model is also
 *   loaded and kept that long, ten minutes at most.
 * @property {string | symbol} [flowId]
 */

/**
 * @typedef {object} ModelLoad
 * @property {number} durationMs
 */

/**
 * @typedef {object} EmbedResult
 * @property {Float32Array[]} embeddings
 *   Mean-pooled and normalized, one per text.
 * @property {ModelLoad | null} load
 *   Set when this call started the load of the model.
 * @property {HWInferenceResources} resources
 *   CPU time and memory of the HWInference process around the run.
 * @property {HWInferenceDeviceKind} deviceKind
 */

const lazy = XPCOMUtils.declareLazy({
  InferenceProcessCrash:
    "moz-src:///toolkit/components/ml/actors/MLEngineParent.sys.mjs",
  MLTelemetry: "chrome://global/content/ml/MLTelemetry.sys.mjs",
  ModelStore: "moz-src:///toolkit/components/ml/ModelStore.sys.mjs",
  clearTimeout: "resource://gre/modules/Timer.sys.mjs",
  modelKey: "moz-src:///toolkit/components/ml/ModelStore.sys.mjs",
  setTimeout: "resource://gre/modules/Timer.sys.mjs",
  enabled: {
    pref: "browser.ml.enable",
    default: true,
    onUpdate: () => {
      if (!lazy.enabled) {
        unloadAll();
      }
    },
  },
});

const BACKEND = "llama.cpp";
const EMBED_TASK_NAME = "feature-extraction";
const MAX_TTL_MS = 10 * 60 * 1000;

function assertEnabled() {
  if (!lazy.enabled) {
    throw new Error("GeckoAIService is disabled. Check the browser.ml prefs.");
  }
}

const REAL_CLOCK = {
  now: () => ChromeUtils.now(),
  setTimeout: (callback, ms) => lazy.setTimeout(callback, ms),
  clearTimeout: id => lazy.clearTimeout(id),
};

/**
 * What the lifetimes of models and contexts are measured with. Tests replace
 * it to make them expire when they choose.
 *
 * @type {{
 *   now: () => number,
 *   setTimeout: (callback: () => void, ms: number) => number,
 *   clearTimeout: (id: number) => void,
 * }}
 */
let clock = REAL_CLOCK;

const FETCH_STEPS = ["model-download", "model-cache"];

/**
 * Whether a call failed because the HWInference process went away. A new
 * process can serve the same call. The fetch of the file can be aborted too.
 *
 * @param {unknown} error
 */
const isProcessLost = error =>
  /** @type {any} */ (error)?.name === "AbortError" &&
  !FETCH_STEPS.includes(lazy.MLTelemetry.failedStep(error));

/**
 * @param {string} verb
 * @param {{ featureId: string, ttlMs: number, flowId?: string | symbol }} use
 */
function checkUse(verb, { featureId, ttlMs, flowId }) {
  if (!featureId || typeof featureId !== "string") {
    throw new TypeError(`GeckoAIService.${verb}: a featureId is required`);
  }
  if (!(ttlMs >= 0 && ttlMs <= MAX_TTL_MS)) {
    throw new RangeError(
      `GeckoAIService.${verb}: ttlMs is between 0 and ${MAX_TTL_MS}`
    );
  }
  lazy.MLTelemetry.checkRunFlowId(flowId);
  assertEnabled();
}

/**
 * @typedef {object} HeldModel
 * @property {HWInferenceModel} model
 * @property {number | null} loadMs
 *   How long the load took, for the call that started it.
 */

/**
 * @typedef {object} ContextObserver
 * @property {(loadMs: number, deviceKind: HWInferenceDeviceKind) => void} onLoaded
 * @property {(error: unknown) => void} onLost
 */

/**
 * Why a model is loaded: the contexts on it and the calls loading it, and the
 * time an ensure() asked to keep it until.
 */
class ModelUse {
  /** @type {Set<object>} */
  holders = new Set();
  keptUntil = 0;
  timer = 0;
}

/** @type {Map<string, ModelUse>} */
const uses = new Map();

/**
 * Loads the model for a holder, which keeps it loaded until releaseModel().
 *
 * @param {object} holder
 * @param {ModelFile} model
 * @param {string} featureId
 * @returns {Promise<HeldModel>}
 */
async function holdModel(holder, model, featureId) {
  assertEnabled();
  const key = lazy.modelKey(model);
  let use = uses.get(key);
  if (!use) {
    use = new ModelUse();
    uses.set(key, use);
  }
  use.holders.add(holder);
  return lazy.ModelStore.load(model, {
    taskName: EMBED_TASK_NAME,
    featureId,
  });
}

/**
 * Keeps a held model for ttlMs from now, or for as long as an earlier call
 * asked when that is later.
 *
 * @param {ModelFile} model
 * @param {number} ttlMs
 */
function keepModel(model, ttlMs) {
  const use = uses.get(lazy.modelKey(model));
  if (!use) {
    return;
  }
  const now = clock.now();
  use.keptUntil = Math.max(use.keptUntil, now + ttlMs);
  clock.clearTimeout(use.timer);
  use.timer = clock.setTimeout(() => {
    use.keptUntil = 0;
    unloadIfUnused(model);
  }, use.keptUntil - now);
}

/**
 * @param {object} holder
 * @param {ModelFile} model
 * @param {HWInferenceModel} [lost]
 *   The model the holder had when its process went away. Nothing keeps it.
 */
function releaseModel(holder, model, lost) {
  const use = uses.get(lazy.modelKey(model));
  if (!use) {
    return;
  }
  use.holders.delete(holder);
  if (lost) {
    lazy.ModelStore.unload(model, lost);
    clock.clearTimeout(use.timer);
    use.keptUntil = 0;
  }
  unloadIfUnused(model);
}

/**
 * The one place a model ends: it is unloaded once no holder is left and no
 * ensure() keeps it.
 *
 * @param {ModelFile} model
 */
function unloadIfUnused(model) {
  const key = lazy.modelKey(model);
  const use = uses.get(key);
  if (use && !use.holders.size && !use.keptUntil) {
    clock.clearTimeout(use.timer);
    uses.delete(key);
    lazy.ModelStore.unload(model);
  }
}

/**
 * One object created on a model, kept until the time its calls asked for has
 * passed.
 *
 * @template {{ terminate(): void }} Handle
 */
class ModelContext {
  /** @type {Promise<HeldModel> | null} */
  #held = null;
  /** @type {Promise<Handle> | null} */
  #handle = null;
  #calls = 0;
  #timer = 0;
  #expiresAt = 0;

  /**
   * @param {object} context
   * @param {() => Promise<HeldModel>} context.hold
   * @param {(lost?: HWInferenceModel) => void} context.release
   * @param {(model: HWInferenceModel) => Promise<Handle>} context.create
   * @param {() => void} context.onExpired
   * @param {object} context.about
   */
  constructor({ hold, release, create, onExpired, about }) {
    this.hold = hold;
    this.release = release;
    this.create = create;
    this.onExpired = onExpired;
    this.about = about;
  }

  /**
   * Runs `call` on the handle, after loading whatever is missing. A call that
   * loses the process is tried once more. A load the call started is reported
   * to `onLoaded` when it is done, and each loss to `onLost`.
   *
   * @template Value
   * @param {(handle: Handle) => Promise<Value>} call
   * @param {number} ttlMs
   * @param {ContextObserver} observer
   * @returns {Promise<{
   *   value: Value,
   *   loadMs: number | null,
   *   deviceKind: HWInferenceDeviceKind,
   * }>}
   */
  async run(call, ttlMs, observer) {
    this.#calls++;
    clock.clearTimeout(this.#timer);
    try {
      return await this.#attempt(call, observer);
    } finally {
      const now = clock.now();
      this.#expiresAt = Math.max(this.#expiresAt, now + ttlMs);
      if (--this.#calls === 0) {
        if (this.#held) {
          this.#timer = clock.setTimeout(this.onExpired, this.#expiresAt - now);
        } else {
          // The load failed: there is nothing to keep.
          this.onExpired();
        }
      }
    }
  }

  /**
   * @param {(handle: Handle) => Promise<any>} call
   * @param {ContextObserver} observer
   * @param {boolean} [retried]
   * @returns {Promise<{
   *   value: any,
   *   loadMs: number | null,
   *   deviceKind: HWInferenceDeviceKind,
   * }>}
   */
  async #attempt(call, observer, retried = false) {
    const starts = !this.#held;
    const holding = (this.#held ??= this.#hold());
    let held;
    try {
      held = await holding;
      const loadMs = starts ? held.loadMs : null;
      const { deviceKind } = held.model;
      if (loadMs !== null) {
        observer.onLoaded(loadMs, deviceKind);
      }
      return {
        value: await call(await this.#handleOn(held.model)),
        loadMs,
        deviceKind,
      };
    } catch (error) {
      if (!isProcessLost(error)) {
        throw error;
      }
      if (this.#held === holding) {
        this.close(held?.model);
      }
      observer.onLost(error);
      if (retried) {
        throw error;
      }
      return this.#attempt(call, observer, true);
    }
  }

  #hold() {
    const holding = this.hold();
    holding.catch(() => {
      if (this.#held === holding) {
        this.#held = null;
        this.release();
      }
    });
    return holding;
  }

  /** @param {HWInferenceModel} model */
  #handleOn(model) {
    if (!this.#handle) {
      const handle = this.create(model);
      handle.catch(() => {
        if (this.#handle === handle) {
          this.#handle = null;
        }
      });
      this.#handle = handle;
    }
    return this.#handle;
  }

  /**
   * @param {HWInferenceModel} [lost]
   *   The model of the context when its process went away.
   */
  close(lost) {
    clock.clearTimeout(this.#timer);
    const handle = this.#handle;
    const held = this.#held;
    this.#held = null;
    this.#handle = null;
    this.#expiresAt = 0;
    handle?.then(
      created => created.terminate(),
      () => {}
    );
    if (held) {
      this.release(lost);
    }
  }
}

/** @type {Map<string, ModelContext<TextEmbedder>>} */
const embedders = new Map();
/** @type {Map<string, InstanceType<typeof lazy.MLTelemetry>>} */
const telemetries = new Map();

function unloadAll() {
  for (const context of embedders.values()) {
    context.close();
  }
  embedders.clear();
  for (const use of uses.values()) {
    clock.clearTimeout(use.timer);
  }
  uses.clear();
  lazy.ModelStore.clear();
  telemetries.clear();
}

/**
 * Records the engine_creation and engine_run events of one call, as its
 * caller saw it. There is no engine: the events join on the model and the
 * flow.
 */
class CallRecorder {
  losses = 0;

  /**
   * @param {object} call
   * @param {string} call.featureId
   * @param {ModelFile} call.model
   * @param {string} call.purpose
   * @param {string | symbol} [call.flowId]
   */
  constructor({ featureId, model, purpose, flowId }) {
    let telemetry = telemetries.get(featureId);
    if (!telemetry) {
      telemetry = new lazy.MLTelemetry({
        featureId,
        hostProcess: "hwinference",
      });
      telemetries.set(featureId, telemetry);
    }
    this.telemetry = telemetry;
    this.identity = {
      modelId: model.id,
      backend: BACKEND,
      purpose,
    };
    this.flowId = flowId;
    // As with an engine, a creation is the feature's, whichever call led to it.
    this.creation = { ...this.identity, purpose: featureId, flowId };
    this.since = ChromeUtils.now();
  }

  /**
   * @param {ModelLoad | null} load
   * @param {HWInferenceDeviceKind | null} deviceKind
   */
  loaded(load, deviceKind) {
    if (load) {
      this.telemetry.recordEngineCreation({
        ...this.creation,
        duration: load.durationMs,
        deviceKind,
      });
      // The run of a call that lost its process covers the reload.
      if (!this.losses) {
        this.since += load.durationMs;
      }
    }
  }

  /** An attempt lost the process. */
  lost() {
    this.losses++;
  }

  /**
   * @param {TextEmbeddingResult} result
   * @param {HWInferenceDeviceKind} deviceKind
   */
  ran({ resources, inputTokens }, deviceKind) {
    this.telemetry.recordEngineRun({
      ...this.identity,
      beforeRun: this.since,
      resourcesBefore: {
        cpuTime: resources.before.cpuTimeMs,
        memory: resources.before.memoryBytes,
      },
      resourcesAfter: {
        cpuTime: resources.after.cpuTimeMs,
        memory: resources.after.memoryBytes,
      },
      inputTokens,
      deviceKind,
      flowId: this.flowId,
      processLosses: this.losses,
    });
  }

  /**
   * The call failed: at a step of the load, or while running.
   *
   * @param {unknown} error
   * @param {boolean} [ran]
   */
  failed(error, ran = true) {
    if (!lazy.enabled) {
      return;
    }
    const failedStep = lazy.MLTelemetry.failedStep(error);
    if (failedStep) {
      this.telemetry.recordEngineCreation({
        ...this.creation,
        duration: ChromeUtils.now() - this.since,
        error,
        failedStep,
      });
    } else if (ran) {
      this.telemetry.recordEngineRun({
        ...this.identity,
        beforeRun: this.since,
        resourcesBefore: null,
        resourcesAfter: null,
        flowId: this.flowId,
        processLosses: this.losses,
        error: isProcessLost(error)
          ? new lazy.InferenceProcessCrash(/** @type {Error} */ (error).message)
          : error,
      });
    }
  }
}

/**
 * Runs models in the HWInference process for the features of the browser.
 *
 * A caller makes a call and holds nothing: the service loads what the call
 * needs, keeps it for the time the call asked for, unloads it afterwards and
 * loads it again after the loss of the process. Every call is recorded as
 * firefox.ai.runtime events under its feature and purpose.
 */
export const GeckoAIService = {
  maxTtlMs: MAX_TTL_MS,

  /**
   * Makes a model available ahead of the calls that use it.
   *
   * @param {ModelFile} model
   * @param {EnsureOptions} options
   * @returns {Promise<{ load: ModelLoad | null }>}
   *   load is set when this call started the load of the model.
   */
  async ensure(model, { featureId, ttlMs = 0, flowId }) {
    checkUse("ensure", { featureId, ttlMs, flowId });

    const recorder = new CallRecorder({
      featureId,
      model,
      purpose: featureId,
      flowId,
    });
    const call = {};
    try {
      if (!ttlMs) {
        if (!lazy.ModelStore.isLoaded(model)) {
          await lazy.ModelStore.fetch(model, {
            taskName: EMBED_TASK_NAME,
            featureId,
          });
        }
        return { load: null };
      }
      const held = await holdModel(call, model, featureId);
      keepModel(model, ttlMs);
      const load = held.loadMs === null ? null : { durationMs: held.loadMs };
      recorder.loaded(load, held.model.deviceKind);
      return { load };
    } catch (error) {
      recorder.failed(error, false);
      throw error;
    } finally {
      releaseModel(call, model);
    }
  },

  /**
   * @param {string[]} texts
   * @param {EmbedOptions} options
   * @returns {Promise<EmbedResult>}
   */
  async embed(
    texts,
    { model, purpose, featureId, numThreads, maxTokens = 0, flowId, ttlMs = 0 }
  ) {
    if (!Array.isArray(texts) || texts.some(text => typeof text !== "string")) {
      throw new TypeError("GeckoAIService.embed: texts must be strings");
    }
    if (!purpose || typeof purpose !== "string") {
      throw new TypeError("GeckoAIService.embed: a purpose is required");
    }
    if (!Number.isInteger(numThreads) || numThreads < 1) {
      throw new TypeError("GeckoAIService.embed: numThreads is required");
    }
    checkUse("embed", { featureId, ttlMs, flowId });
    numThreads = Number(Services.env.get("MOZ_EMBED_THREADS")) || numThreads;

    const key = JSON.stringify([purpose, lazy.modelKey(model), numThreads]);
    let context = embedders.get(key);
    if (!context) {
      const created = new ModelContext({
        hold: () => holdModel(created, model, featureId),
        release: lost => releaseModel(created, model, lost),
        async create(loaded) {
          try {
            return await TextEmbedder.create(loaded, { numThreads, purpose });
          } catch (error) {
            lazy.MLTelemetry.setFailedStep(error, "context-create");
            throw error;
          }
        },
        onExpired() {
          if (embedders.get(key) === created) {
            embedders.delete(key);
          }
          created.close();
        },
        about: { purpose, model: lazy.modelKey(model), numThreads },
      });
      embedders.set(key, created);
      context = created;
    }

    const recorder = new CallRecorder({ featureId, model, purpose, flowId });
    try {
      const {
        value: result,
        loadMs,
        deviceKind,
      } = await context.run(
        embedder => embedder.embed(texts, maxTokens),
        ttlMs,
        {
          onLoaded: (durationMs, kind) => recorder.loaded({ durationMs }, kind),
          onLost: () => recorder.lost(),
        }
      );
      const load = loadMs === null ? null : { durationMs: loadMs };
      recorder.ran(result, deviceKind);
      return {
        embeddings: result.embeddings,
        load,
        resources: result.resources,
        deviceKind,
      };
    } catch (error) {
      recorder.failed(error);
      throw error;
    }
  },

  /**
   * What is loaded now.
   *
   * @returns {{
   *   models: ReturnType<typeof lazy.ModelStore.snapshot>,
   *   contexts: { purpose: string, model: string, numThreads: number }[],
   * }}
   */
  snapshot() {
    return {
      models: lazy.ModelStore.snapshot(),
      contexts: Array.from(
        embedders.values(),
        ({ about }) =>
          /** @type {{ purpose: string, model: string, numThreads: number }} */ ({
            ...about,
          })
      ),
    };
  },

  unloadForTesting() {
    unloadAll();
  },

  /**
   * Unloads everything, as the timers of the old clock would never fire.
   *
   * @param {typeof clock | null} testClock
   *   Measures lifetimes from now on, or the real clock again when null.
   */
  setClockForTesting(testClock) {
    unloadAll();
    clock = testClock ?? REAL_CLOCK;
  },
};
