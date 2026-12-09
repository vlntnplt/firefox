/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

#include "EmbedderFixture.h"
#include "HWInferenceGTestUtils.h"
#include "gtest/gtest.h"
#include "mozilla/hwinference/HWInferenceModelParent.h"

using namespace mozilla;
using namespace mozilla::hwinference;
using namespace mozilla::hwinference::test;

namespace {

using LoadOutcome = Maybe<Result<ModelLoaded, LoadFailure>>;

// One fd per model: sending a FileDescriptor consumes its handle.
RefPtr<HWInferenceModelParent> LoadModel(
    const DevicePlacement& aPlacement = DevicePlacement()) {
  return HWInferenceModelParent::Create(OpenModelFd(kEmbedderModelFile),
                                        aPlacement);
}

LoadOutcome WaitForLoad(HWInferenceModelParent* aModel) {
  return WaitForOrTimeout(aModel->WhenReady(), kStepTimeoutSeconds);
}

}  // namespace

class HWInferenceModelTest : public ZeroGraceTest {};

TEST_F(HWInferenceModelTest, LoadsOnTheCpu) {
  RefPtr<HWInferenceModelParent> model = LoadModel();
  ASSERT_TRUE(model);
  LoadOutcome loaded = WaitForLoad(model);
  ASSERT_TRUE(loaded.isSome())
  << "Ready timed out";
  ASSERT_TRUE(loaded->isOk())
  << loaded->inspectErr().message.get();
  EXPECT_FALSE(loaded->inspect().device().IsEmpty());
  EXPECT_EQ(loaded->inspect().deviceKind(), dom::HWInferenceDeviceKind::Cpu);

  model->Close();
  ExpectProcessGone("last model gone but the HWInference process survived");
}

TEST_F(HWInferenceModelTest, ModelsShareTheProcess) {
  RefPtr<HWInferenceModelParent> first = LoadModel();
  ASSERT_TRUE(first);
  ASSERT_TRUE(WaitForLoad(first)->isOk());
  const Maybe<base::ProcessId> pid = ProcessPid();
  ASSERT_TRUE(pid.isSome());

  RefPtr<HWInferenceModelParent> second = LoadModel();
  ASSERT_TRUE(second);
  ASSERT_TRUE(WaitForLoad(second)->isOk());
  EXPECT_EQ(ProcessPid(), pid);

  first->Close();
  ASSERT_TRUE(SpinUntil("First model closed", kStepTimeoutSeconds,
                        [&] { return !first->CanSend(); }));
  EXPECT_EQ(ProcessPid(), pid) << "the process must outlive its first model";

  second->Close();
  ExpectProcessGone("last model gone but the HWInference process survived");
}

TEST_F(HWInferenceModelTest, UnknownDeviceFailsTheLoad) {
  DevicePlacement placement;
  placement.devices().AppendElement("no-such-device"_ns);
  RefPtr<HWInferenceModelParent> model = LoadModel(placement);
  ASSERT_TRUE(model);
  LoadOutcome loaded = WaitForLoad(model);
  ASSERT_TRUE(loaded.isSome())
  << "Ready timed out";
  ASSERT_TRUE(loaded->isErr());
  EXPECT_EQ(loaded->inspectErr().cause, LoadFailure::Cause::Backend);
  EXPECT_TRUE(model->CanSend()) << "a failed load leaves the closing to us";

  model->Close();
  ExpectProcessGone("failed model gone but the HWInference process survived");
}

TEST_F(HWInferenceModelTest, InvalidFdFailsTheLoad) {
  RefPtr<HWInferenceModelParent> model =
      HWInferenceModelParent::Create(ipc::FileDescriptor(), DevicePlacement());
  ASSERT_TRUE(model);
  LoadOutcome loaded = WaitForLoad(model);
  ASSERT_TRUE(loaded.isSome())
  << "Ready timed out";
  ASSERT_TRUE(loaded->isErr());
  EXPECT_EQ(loaded->inspectErr().cause, LoadFailure::Cause::Backend);

  model->Close();
  ExpectProcessGone("failed model gone but the HWInference process survived");
}

TEST_F(HWInferenceModelTest, CloseBeforeReadyRetiresTheProcess) {
  RefPtr<HWInferenceModelParent> model = LoadModel();
  ASSERT_TRUE(model);
  RefPtr<HWInferenceModelParent::ReadyPromise> ready = model->WhenReady();
  model->Close();

  LoadOutcome loaded = WaitForOrTimeout(ready, kStepTimeoutSeconds);
  ASSERT_TRUE(loaded.isSome())
  << "Ready never settled";
  ASSERT_TRUE(loaded->isErr());
  EXPECT_EQ(loaded->inspectErr().cause, LoadFailure::Cause::ActorGone);
  ExpectProcessGone("closed model gone but the HWInference process survived");
}

TEST_F(HWInferenceModelTest, ProcessDeathClosesTheModel) {
  RefPtr<HWInferenceModelParent> model = LoadModel();
  ASSERT_TRUE(model);
  ASSERT_TRUE(WaitForLoad(model)->isOk());
  const Maybe<base::ProcessId> pid = ProcessPid();
  ASSERT_TRUE(pid.isSome());

  Crash(*pid);
  ASSERT_TRUE(SpinUntil("Model closed", kStepTimeoutSeconds,
                        [&] { return !model->CanSend(); }));

  RefPtr<HWInferenceModelParent> next = LoadModel();
  ASSERT_TRUE(next);
  ASSERT_TRUE(WaitForLoad(next)->isOk());
  const Maybe<base::ProcessId> newPid = ProcessPid();
  ASSERT_TRUE(newPid.isSome());
  EXPECT_NE(*newPid, *pid);

  model = nullptr;
  EXPECT_EQ(ProcessPid(), newPid)
      << "a model of the dead process must not touch its replacement";
  next->Close();
  ExpectProcessGone("last model gone but the HWInference process survived");
}
