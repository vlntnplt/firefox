/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

/**
 * MLEngine-shaped embedding engine over GeckoAIService. It names a model and
 * holds nothing: the service owns the weights and the contexts, and loads the
 * model when a run or warmup() asks for it. That load is the engine_creation
 * event.
 */

import { XPCOMUtils } from "resource://gre/modules/XPCOMUtils.sys.mjs";

/**
 * @typedef {import("chrome://global/content/ml/EngineProcess.sys.mjs").PipelineOptions} PipelineOptions
 */

/**
 * The feature-extraction request of the ONNX engine.
 *
 * @typedef {object} EmbeddingRequest
 * @property {[string | string[]]} args - One text or one batch of texts.
 * @property {object} options
 * @property {"mean"} options.pooling
 * @property {true} options.normalize
 * @property {number} [options.max_length] - Each text is cut to this many
 *   tokens. The model's own limit when left out.
 */

const lazy = XPCOMUtils.declareLazy({
  GeckoAIService: "moz-src:///toolkit/components/ml/GeckoAIService.sys.mjs",
  InferenceProcessCrash:
    "moz-src:///toolkit/components/ml/actors/MLEngineParent.sys.mjs",
  MLTelemetry: "chrome://global/content/ml/MLTelemetry.sys.mjs",
  cacheTimeoutMs: { pref: "browser.ml.modelCacheTimeout", default: 120000 },
});

/** @param {HWInferenceResourceSnapshot} snapshot */
const toEngineResources = snapshot => ({
  cpuTime: snapshot.cpuTimeMs,
  memory: snapshot.memoryBytes,
});

export class TextEmbeddingEngine {
  /** @type {string} */
  engineId;
  /** @type {PipelineOptions} */
  pipelineOptions;
  /** @type {"ready" | "closed"} */
  engineStatus = "ready";
  /** @type {InstanceType<typeof lazy.MLTelemetry>} */
  telemetry;

  get model() {
    return this.pipelineOptions.modelId;
  }

  /** @param {PipelineOptions} pipelineOptions */
  static shouldRoute(pipelineOptions) {
    return (
      pipelineOptions.backend === "llama.cpp" &&
      pipelineOptions.taskName === "feature-extraction"
    );
  }

  /** @param {PipelineOptions} pipelineOptions */
  static async create(pipelineOptions) {
    const { modelId, modelRevision, modelFile } = pipelineOptions;
    if (!modelId || !modelRevision || !modelFile) {
      throw new Error(
        "TextEmbeddingEngine: modelId, modelRevision and modelFile are required"
      );
    }
    return new TextEmbeddingEngine(pipelineOptions);
  }

  /** @param {PipelineOptions} pipelineOptions */
  constructor(pipelineOptions) {
    this.pipelineOptions = pipelineOptions;
    this.engineId = /** @type {string} */ (pipelineOptions.engineId);
    this.telemetry = new lazy.MLTelemetry({
      featureId: pipelineOptions.featureId,
      flowId: pipelineOptions.flowId,
      hostProcess: "hwinference",
    });
  }

  get #model() {
    const options = this.pipelineOptions;
    return {
      id: /** @type {string} */ (options.modelId),
      revision: /** @type {string} */ (options.modelRevision),
      file: /** @type {string} */ (options.modelFile),
    };
  }

  get #ttlMs() {
    const timeoutMS = this.pipelineOptions.timeoutMS ?? lazy.cacheTimeoutMs;
    // -1 asks the ONNX engine to never unload.
    return timeoutMS < 0 ? Infinity : timeoutMS;
  }

  /**
   * @param {object} creation
   * @param {number} creation.duration
   * @param {HWInferenceDeviceKind | null} [creation.deviceKind]
   * @param {unknown} [creation.error]
   */
  #recordCreation({ duration, deviceKind = null, error = null }) {
    const options = this.pipelineOptions;
    this.telemetry.recordEngineCreation({
      engineId: this.engineId,
      modelId: options.modelId,
      backend: options.backend,
      purpose: lazy.MLTelemetry.enginePurpose(options),
      duration,
      deviceKind,
      error,
      failedStep: lazy.MLTelemetry.failedStep(error),
    });
  }

  /**
   * Loads the model ahead of the first run. Every run goes through it, so a
   * model the service has unloaded since is loaded and recorded the same way.
   *
   * @returns {Promise<{ durationMs: number } | null>} What the load cost, null
   *   when the model was loaded already.
   */
  async warmup() {
    const start = ChromeUtils.now();
    try {
      const { load, deviceKind } = await lazy.GeckoAIService.warmup(
        this.#model,
        {
          purpose: lazy.MLTelemetry.enginePurpose(this.pipelineOptions),
          ttlMs: this.#ttlMs,
        }
      );
      if (load) {
        this.#recordCreation({ duration: load.durationMs, deviceKind });
      }
      return load;
    } catch (error) {
      this.#recordCreation({ duration: ChromeUtils.now() - start, error });
      throw error;
    }
  }

  /**
   * @param {EmbeddingRequest} request
   * @param {object} [options]
   * @param {string} [options.purpose] - The purpose of the run; runs with one
   *   purpose share a context.
   * @param {string | symbol} [options.flowId] - The flow of the run.
   *   MLTelemetry.NO_FLOW records none.
   * @returns {Promise<number[][]>} One vector per text. The array carries
   *   resourcesBefore and resourcesAfter, as an MLEngine response does.
   */
  async run(request, { purpose, flowId } = {}) {
    if (this.engineStatus !== "ready") {
      throw new Error("TextEmbeddingEngine: engine is closed");
    }
    lazy.MLTelemetry.checkRunFlowId(flowId);
    const { pooling, normalize, max_length } = request.options ?? {};
    if (pooling !== "mean" || normalize !== true) {
      throw new Error(
        "TextEmbeddingEngine: embeddings are mean-pooled and normalized"
      );
    }
    const options = this.pipelineOptions;
    purpose ??= lazy.MLTelemetry.enginePurpose(options) ?? this.engineId;
    await this.warmup();

    let beforeRun = ChromeUtils.now();
    /** @type {unknown} */
    let error = null;
    let resourcesBefore = null;
    let resourcesAfter = null;
    let deviceKind = null;
    try {
      const result = await lazy.GeckoAIService.embed([request.args[0]].flat(), {
        model: this.#model,
        purpose,
        maxTokens: max_length ?? 0,
        numThreads: this.pipelineOptions.numThreads ?? 0,
        ttlMs: this.#ttlMs,
      });
      const { embeddings, load, resources } = result;
      ({ deviceKind } = result);
      // The service loads again under a call whose process went away.
      if (load) {
        this.#recordCreation({ duration: load.durationMs, deviceKind });
        beforeRun += load.durationMs;
      }
      if (resources) {
        resourcesBefore = toEngineResources(resources.before);
        resourcesAfter = toEngineResources(resources.after);
      }
      return Object.assign(
        embeddings.map(embedding => Array.from(embedding)),
        { resourcesBefore, resourcesAfter }
      );
    } catch (e) {
      // The service reports the loss of its process with an AbortError.
      error =
        /** @type {any} */ (e)?.name === "AbortError"
          ? new lazy.InferenceProcessCrash(/** @type {Error} */ (e).message)
          : e;
      throw e;
    } finally {
      this.telemetry.recordEngineRun({
        beforeRun,
        engineId: this.engineId,
        modelId: options.modelId,
        backend: options.backend,
        resourcesBefore,
        resourcesAfter,
        deviceKind,
        purpose,
        flowId,
        error,
      });
    }
  }

  async terminate() {
    this.engineStatus = "closed";
  }
}
