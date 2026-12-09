/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

#include "LlamaModel.h"

#include "GeckoProfiler.h"
#include "mozilla/Logging.h"
#include "mozilla/Maybe.h"
#include "mozilla/dom/BindingUtils.h"
#include "mozilla/ml/MLProfilerMarkers.h"
#include "nsFmtString.h"

extern mozilla::LazyLogModule gLlamaBackendLog;

namespace mozilla::llama {

#define LOGD(fmt, ...) \
  MOZ_LOG_FMT(gLlamaBackendLog, LogLevel::Debug, fmt, ##__VA_ARGS__)
#define LOGW(fmt, ...) \
  MOZ_LOG_FMT(gLlamaBackendLog, LogLevel::Warning, fmt, ##__VA_ARGS__)
#define LOGE(fmt, ...) \
  MOZ_LOG_FMT(gLlamaBackendLog, LogLevel::Verbose, fmt, ##__VA_ARGS__)

void GgmlThreadpoolDeleter::operator()(struct ggml_threadpool* aTp) const {
  if (auto* lib = LlamaRuntimeLinker::Get()) {
    if (lib->ggml_threadpool_free) {
      lib->ggml_threadpool_free(aTp);
    }
  }
}

void LlamaModelDeleter::operator()(llama_model* aModel) const {
  if (auto* lib = LlamaRuntimeLinker::Get()) {
    if (lib->llama_model_free) {
      lib->llama_model_free(aModel);
    }
  }
}

void LlamaContextDeleter::operator()(llama_context* aCtx) const {
  if (auto* lib = LlamaRuntimeLinker::Get()) {
    if (lib->llama_free) {
      lib->llama_free(aCtx);
    }
  }
}

static const char* NonNull(const char* aStr) { return aStr ? aStr : ""; }

static const char* DeviceId(const ggml_backend_dev_props& aProps) {
  return NonNull(aProps.device_id ? aProps.device_id : aProps.name);
}

static dom::HWInferenceDeviceKind DeviceKind(enum ggml_backend_dev_type aType) {
  switch (aType) {
    case GGML_BACKEND_DEVICE_TYPE_CPU:
      return dom::HWInferenceDeviceKind::Cpu;
    case GGML_BACKEND_DEVICE_TYPE_GPU:
    case GGML_BACKEND_DEVICE_TYPE_IGPU:
      return dom::HWInferenceDeviceKind::Gpu;
    case GGML_BACKEND_DEVICE_TYPE_ACCEL:
      return dom::HWInferenceDeviceKind::Npu;
    case GGML_BACKEND_DEVICE_TYPE_META:
      break;
  }
  MOZ_CRASH("not a device");
}

// Initialises an accelerator for real and frees it; the CPU always passes.
static bool ProbeDevice(const LlamaLibWrapper* aLib,
                        ggml_backend_dev_t aDevice) {
  if (aLib->ggml_backend_dev_type(aDevice) == GGML_BACKEND_DEVICE_TYPE_CPU) {
    return true;
  }
  ggml_backend_t backend = aLib->ggml_backend_dev_init(aDevice, nullptr);
  if (!backend) {
    return false;
  }
  aLib->ggml_backend_free(backend);
  return true;
}

const nsTArray<Device>& Devices(const LlamaLibWrapper* aLib) {
  static const nsTArray<Device> sDevices = [aLib]() {
    nsTArray<Device> devices;
    for (size_t i = 0; i < aLib->ggml_backend_dev_count(); ++i) {
      ggml_backend_dev_t dev = aLib->ggml_backend_dev_get(i);
      ggml_backend_dev_props props;
      aLib->ggml_backend_dev_get_props(dev, &props);
      if (props.type == GGML_BACKEND_DEVICE_TYPE_META) {
        continue;
      }
      const TimeStamp probeStart = TimeStamp::Now();
      const bool usable = ProbeDevice(aLib, dev);
      PROFILER_MARKER(
          ML_MODEL_TRACK, ML_SETUP,
          MarkerTiming::IntervalUntilNowFrom(probeStart), MLDeviceProbeMarker,
          ProfilerString8View::WrapNullTerminatedString(props.name), usable);
      if (!usable) {
        LOGW("{}: {} failed to initialise, skipped", __PRETTY_FUNCTION__,
             props.name);
        continue;
      }
      Device* device = devices.AppendElement(Device{dev, DeviceId(props),
                                                    NonNull(props.description),
                                                    DeviceKind(props.type)});
      LOGD("{}: {}: {} ({})", __PRETTY_FUNCTION__, device->mId,
           device->mDescription, dom::GetEnumString(device->mKind));
    }
    return devices;
  }();
  return sDevices;
}

// The CPU device, found without probing the accelerators.
static const Device* CpuDevice(const LlamaLibWrapper* aLib) {
  static const Maybe<Device> sCpu = [aLib]() -> Maybe<Device> {
    for (size_t i = 0; i < aLib->ggml_backend_dev_count(); ++i) {
      ggml_backend_dev_t dev = aLib->ggml_backend_dev_get(i);
      ggml_backend_dev_props props;
      aLib->ggml_backend_dev_get_props(dev, &props);
      if (props.type == GGML_BACKEND_DEVICE_TYPE_CPU) {
        return Some(Device{dev, DeviceId(props), NonNull(props.description),
                           dom::HWInferenceDeviceKind::Cpu});
      }
    }
    return Nothing();
  }();
  return sCpu.ptrOr(nullptr);
}

// Devices in placement order: by id, or every device of each kind. An empty
// placement resolves to the CPU alone.
static nsTArray<const Device*> ResolvePlacement(
    const LlamaLibWrapper* aLib, const dom::HWInferencePlacement& aPlacement) {
  nsTArray<const Device*> candidates;
  if (aPlacement.mDevices.IsEmpty() && aPlacement.mKinds.IsEmpty()) {
    if (const Device* cpu = CpuDevice(aLib)) {
      candidates.AppendElement(cpu);
    }
    return candidates;
  }
  auto appendIf = [&](auto&& aMatches) {
    for (const Device& device : Devices(aLib)) {
      if (aMatches(device)) {
        candidates.AppendElement(&device);
      }
    }
  };
  if (!aPlacement.mDevices.IsEmpty()) {
    for (const nsCString& id : aPlacement.mDevices) {
      appendIf([&](const Device& aDevice) { return id.Equals(aDevice.mId); });
    }
  } else {
    for (dom::HWInferenceDeviceKind kind : aPlacement.mKinds) {
      appendIf([&](const Device& aDevice) { return aDevice.mKind == kind; });
    }
  }
  return candidates;
}

Result<LlamaModelUPtr, Error> LoadOnFirstDevice(
    const LlamaLibWrapper* aLib, const LlamaLoadOptions& aOptions, FILE* aFp,
    const Device** aDevice) {
  constexpr int32_t kNoGpuLayers = 0;
  constexpr int32_t kAllGpuLayers = -1;
  if (!aOptions.mPlacement.mDevices.IsEmpty() &&
      !aOptions.mPlacement.mKinds.IsEmpty()) {
    auto msg = nsFmtCString("{}: a placement takes devices or kinds, not both",
                            __PRETTY_FUNCTION__);
    LOGE("{}", msg);
    return mozilla::Err(Error{std::move(msg)});
  }
  nsTArray<const Device*> candidates =
      ResolvePlacement(aLib, aOptions.mPlacement);
  if (candidates.IsEmpty()) {
    auto msg = nsFmtCString("{}: no device matches the requested placement",
                            __PRETTY_FUNCTION__);
    LOGE("{}", msg);
    return mozilla::Err(Error{std::move(msg), ErrorKind::Unavailable});
  }
  llama_model_params params = aLib->llama_model_default_params();
  params.use_mmap = aOptions.mUseMmap;
  params.use_mlock = aOptions.mUseMlock;
  params.check_tensors = aOptions.mCheckTensors;
  for (const Device* device : candidates) {
    const bool cpu = device->mKind == dom::HWInferenceDeviceKind::Cpu;
    // An empty list keeps llama.cpp off every accelerator.
    ggml_backend_dev_t devices[2] = {cpu ? nullptr : device->mHandle, nullptr};
    params.devices = devices;
    params.n_gpu_layers = cpu ? kNoGpuLayers : kAllGpuLayers;
    rewind(aFp);
    const TimeStamp loadStart = TimeStamp::Now();
    LlamaModelUPtr model(aLib->llama_model_load_from_file_handle(aFp, params));
    PROFILER_MARKER(
        ML_MODEL_TRACK, ML_SETUP, MarkerTiming::IntervalUntilNowFrom(loadStart),
        MLDeviceLoadMarker,
        ProfilerString8View::WrapNullTerminatedString(device->mId), !!model);
    if (model) {
      *aDevice = device;
      return model;
    }
    LOGW("{}: {} could not load the model", __PRETTY_FUNCTION__,
         device->mDescription);
  }
  auto msg = nsFmtCString("{}: no device of the placement could load the model",
                          __PRETTY_FUNCTION__);
  LOGE("{}", msg);
  return mozilla::Err(Error{std::move(msg), ErrorKind::BadData});
}

LlamaModel::LlamaModel(LlamaModelUPtr aModel, const Device& aDevice)
    : mModel(std::move(aModel)),
      mDevice(aDevice.mId),
      mDeviceKind(aDevice.mKind) {}

/* static */
Result<RefPtr<LlamaModel>, Error> LlamaModel::Load(
    FILE* aFp, const dom::HWInferencePlacement& aPlacement) {
  LlamaLibWrapper* lib = LlamaRuntimeLinker::Get();
  if (!lib) {
    return Err(Error{"LlamaModel: llama.cpp is not available"_ns,
                     ErrorKind::Unavailable});
  }
  LlamaLoadOptions options;
  options.mUseMmap = false;
  options.mPlacement = aPlacement;
  const Device* device = nullptr;
  auto loaded = LoadOnFirstDevice(lib, options, aFp, &device);
  if (loaded.isErr()) {
    return loaded.propagateErr();
  }
  return RefPtr<LlamaModel>(new LlamaModel(loaded.unwrap(), *device));
}

#undef LOGE
#undef LOGW
#undef LOGD

}  // namespace mozilla::llama
