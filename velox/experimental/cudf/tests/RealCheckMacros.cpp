/*
 * Copyright (c) Facebook, Inc. and its affiliates.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "velox/experimental/cudf/tests/RealCheckMacros.h"

#include "velox/common/base/CheckedArithmetic.h"
#include "velox/common/base/Exceptions.h"

#include <cstdint>

namespace facebook::velox::cudf_velox::gpu_sfi::test {

std::string checkMacroName(CheckMacro macro) {
  switch (macro) {
    case CheckMacro::kCheck:
      return "VELOX_CHECK";
    case CheckMacro::kCheckEq:
      return "VELOX_CHECK_EQ";
    case CheckMacro::kCheckUnsupportedInputUncatchable:
      return "VELOX_CHECK_UNSUPPORTED_INPUT_UNCATCHABLE";
    case CheckMacro::kFail:
      return "VELOX_FAIL";
    case CheckMacro::kFailUnsupportedInputUncatchable:
      return "VELOX_FAIL_UNSUPPORTED_INPUT_UNCATCHABLE";
    case CheckMacro::kNyi:
      return "VELOX_NYI";
    case CheckMacro::kNyiCheck:
      return "VELOX_NYI_CHECK";
    case CheckMacro::kUnsupported:
      return "VELOX_UNSUPPORTED";
    case CheckMacro::kFileNotFoundError:
      return "VELOX_FILE_NOT_FOUND_ERROR";
    case CheckMacro::kTraceLimitExceeded:
      return "VELOX_TRACE_LIMIT_EXCEEDED";
    case CheckMacro::kUnreachable:
      return "VELOX_UNREACHABLE";
    case CheckMacro::kUserCheck:
      return "VELOX_USER_CHECK";
    case CheckMacro::kUserCheckEq:
      return "VELOX_USER_CHECK_EQ";
    case CheckMacro::kUserFail:
      return "VELOX_USER_FAIL";
    case CheckMacro::kArithmeticError:
      return "VELOX_ARITHMETIC_ERROR";
    case CheckMacro::kSchemaMismatchError:
      return "VELOX_SCHEMA_MISMATCH_ERROR";
  }
  VELOX_UNREACHABLE();
}

std::ostream& operator<<(std::ostream& out, const VeloxErrorFields& fields) {
  return out << fields.exceptionType << " source=" << fields.errorSource
             << " code=" << fields.errorCode
             << " retriable=" << (fields.isRetriable ? "true" : "false");
}

std::optional<VeloxErrorFields> veloxErrorOf(
    const std::function<void()>& call) {
  try {
    call();
  } catch (const VeloxUserError& error) {
    return VeloxErrorFields{
        "VeloxUserError",
        error.errorSource(),
        error.errorCode(),
        error.isRetriable()};
  } catch (const VeloxRuntimeError& error) {
    return VeloxErrorFields{
        "VeloxRuntimeError",
        error.errorSource(),
        error.errorCode(),
        error.isRetriable()};
  } catch (...) {
  }
  return std::nullopt;
}

// Keep each use in step with raiseInShadowUnit() in
// GpuFunctionSemanticsTest.cu, which compiles the same uses behind the shadow.
void raiseInRealUnit(CheckMacro macro) {
  const int64_t value{7};
  switch (macro) {
    case CheckMacro::kCheck:
      VELOX_CHECK(value < 0, "Value must be negative: {}", value);
      return;
    case CheckMacro::kCheckEq:
      VELOX_CHECK_EQ(value, 0, "Value must be zero");
      return;
    case CheckMacro::kCheckUnsupportedInputUncatchable:
      VELOX_CHECK_UNSUPPORTED_INPUT_UNCATCHABLE(
          value < 0, "Value must be negative: {}", value);
      return;
    case CheckMacro::kFail:
      VELOX_FAIL("Failed at {}", value);
      return;
    case CheckMacro::kFailUnsupportedInputUncatchable:
      VELOX_FAIL_UNSUPPORTED_INPUT_UNCATCHABLE("Unsupported input {}", value);
      return;
    case CheckMacro::kNyi:
      VELOX_NYI("Not implemented for {}", value);
      return;
    case CheckMacro::kNyiCheck:
      VELOX_NYI_CHECK(value < 0, "Not implemented for {}", value);
      return;
    case CheckMacro::kUnsupported:
      VELOX_UNSUPPORTED("Unsupported value {}", value);
      return;
    case CheckMacro::kFileNotFoundError:
      VELOX_FILE_NOT_FOUND_ERROR("No file for {}", value);
      return;
    case CheckMacro::kTraceLimitExceeded:
      VELOX_TRACE_LIMIT_EXCEEDED("Trace limit hit at {}", value);
      return;
    case CheckMacro::kUnreachable:
      VELOX_UNREACHABLE("Reached {}", value);
      return;
    case CheckMacro::kUserCheck:
      VELOX_USER_CHECK(value < 0, "Value must be negative: {}", value);
      return;
    case CheckMacro::kUserCheckEq:
      VELOX_USER_CHECK_EQ(value, 0, "Value must be zero");
      return;
    case CheckMacro::kUserFail:
      VELOX_USER_FAIL("Invalid value {}", value);
      return;
    case CheckMacro::kArithmeticError:
      VELOX_ARITHMETIC_ERROR("Overflow at {}", value);
      return;
    case CheckMacro::kSchemaMismatchError:
      VELOX_SCHEMA_MISMATCH_ERROR("Schema mismatch at {}", value);
      return;
  }
}

CheckedPlusPointer realCheckedPlus() {
  return &checkedPlus<int64_t>;
}

} // namespace facebook::velox::cudf_velox::gpu_sfi::test
