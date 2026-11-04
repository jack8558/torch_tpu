// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "csrc/common/device_utils.h"

#include "absl/status/status_matchers.h"
#include "csrc/common/error_utils.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"

namespace torch_tpu {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::HasSubstr;

TEST(DeviceUtilsTest, IsSingleDeviceSpecifiedAcceptsValidSingleIndices) {
  EXPECT_TRUE(IsSingleDeviceSpecified("0"));
  EXPECT_TRUE(IsSingleDeviceSpecified("1"));
  EXPECT_TRUE(IsSingleDeviceSpecified("7"));
  EXPECT_TRUE(IsSingleDeviceSpecified("42"));
}

TEST(DeviceUtilsTest, IsSingleDeviceSpecifiedRejectsInvalidOrMultipleDevices) {
  EXPECT_FALSE(IsSingleDeviceSpecified(""));
  EXPECT_FALSE(IsSingleDeviceSpecified("-1"));
  EXPECT_FALSE(IsSingleDeviceSpecified("0,1"));
  EXPECT_FALSE(IsSingleDeviceSpecified("0;1"));
  EXPECT_FALSE(IsSingleDeviceSpecified("0 1"));
  EXPECT_FALSE(IsSingleDeviceSpecified(" 0"));
  EXPECT_FALSE(IsSingleDeviceSpecified("0 "));
  EXPECT_FALSE(IsSingleDeviceSpecified("abc"));
}

TEST(DeviceUtilsTest, SelectLocalDeviceReturnsTheOnlyListedDevice) {
  EXPECT_THAT(SelectLocalDevice("3", 0), IsOkAndHolds("3"));
  EXPECT_THAT(SelectLocalDevice("0", 2), IsOkAndHolds("0"));
}

TEST(DeviceUtilsTest, SelectLocalDevicePicksListedDeviceAtLocalRank) {
  EXPECT_THAT(SelectLocalDevice("0,1", 0), IsOkAndHolds("0"));
  EXPECT_THAT(SelectLocalDevice("0,1,2,3", 2), IsOkAndHolds("2"));
  EXPECT_THAT(SelectLocalDevice("4,5,6,7", 0), IsOkAndHolds("4"));
  EXPECT_THAT(SelectLocalDevice("4,5,6,7", 2), IsOkAndHolds("6"));
}

TEST(DeviceUtilsTest, SelectLocalDeviceReturnsLocalRankIfAllDevicesAreVisible) {
  EXPECT_THAT(SelectLocalDevice("", 0), IsOkAndHolds("0"));
  EXPECT_THAT(SelectLocalDevice("", 2), IsOkAndHolds("2"));
  EXPECT_THAT(SelectLocalDevice("-1", 0), IsOkAndHolds("0"));
  EXPECT_THAT(SelectLocalDevice("invalid", 1), IsOkAndHolds("1"));
  EXPECT_THAT(SelectLocalDevice("4,a", 0), IsOkAndHolds("0"));
  EXPECT_THAT(SelectLocalDevice("4,,5", 0), IsOkAndHolds("0"));
}

TEST(DeviceUtilsTest, SelectLocalDeviceFailsIfTooFewDevicesAreListed) {
  EXPECT_THAT(SelectLocalDevice("4,5", 3),
              StatusIs(error::kInvalidArgument,
                       HasSubstr("local rank 3 has no device in visible "
                                 "devices \"4,5\"")));
}

}  // namespace
}  // namespace torch_tpu
