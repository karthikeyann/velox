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

#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <ostream>
#include <string>

/// Raises Velox's check macros from a real-Velox translation unit, and reads
/// the error a call throws there, so that the host side of a shadow-compiled
/// unit can be held to the real macros. Names only standard types, so it is
/// safe on both sides of the shadow include path.
namespace facebook::velox::cudf_velox::gpu_sfi::test {

/// A failing use of one check macro family the real Exceptions.h defines. The
/// DCHECK forms are left out: in a release build neither header checks them.
enum class CheckMacro {
  kCheck,
  kCheckEq,
  kCheckUnsupportedInputUncatchable,
  kFail,
  kFailUnsupportedInputUncatchable,
  kNyi,
  kNyiCheck,
  kUnsupported,
  kFileNotFoundError,
  kTraceLimitExceeded,
  kUnreachable,
  kUserCheck,
  kUserCheckEq,
  kUserFail,
  kArithmeticError,
  kSchemaMismatchError,
};

/// Every CheckMacro.
inline constexpr CheckMacro kAllCheckMacros[] = {
    CheckMacro::kCheck,
    CheckMacro::kCheckEq,
    CheckMacro::kCheckUnsupportedInputUncatchable,
    CheckMacro::kFail,
    CheckMacro::kFailUnsupportedInputUncatchable,
    CheckMacro::kNyi,
    CheckMacro::kNyiCheck,
    CheckMacro::kUnsupported,
    CheckMacro::kFileNotFoundError,
    CheckMacro::kTraceLimitExceeded,
    CheckMacro::kUnreachable,
    CheckMacro::kUserCheck,
    CheckMacro::kUserCheckEq,
    CheckMacro::kUserFail,
    CheckMacro::kArithmeticError,
    CheckMacro::kSchemaMismatchError,
};

/// Returns the name of the macro 'macro' uses, such as VELOX_ARITHMETIC_ERROR.
std::string checkMacroName(CheckMacro macro);

/// The fields of a VeloxException that decide how it is handled: whether a TRY
/// may turn it into a null, what a client is told, and whether it is retried.
struct VeloxErrorFields {
  /// VeloxUserError or VeloxRuntimeError.
  std::string exceptionType;

  /// VeloxException::errorSource(), such as USER or RUNTIME.
  std::string errorSource;

  /// VeloxException::errorCode(), such as ARITHMETIC_ERROR.
  std::string errorCode;

  /// VeloxException::isRetriable().
  bool isRetriable{false};

  bool operator==(const VeloxErrorFields& other) const = default;
};

/// Prints 'fields' for a test failure.
std::ostream& operator<<(std::ostream& out, const VeloxErrorFields& fields);

/// Runs 'call' and returns the fields of the VeloxException it throws, or
/// nullopt if it returns or throws anything else.
std::optional<VeloxErrorFields> veloxErrorOf(const std::function<void()>& call);

/// Raises 'macro' from this real-Velox unit.
void raiseInRealUnit(CheckMacro macro);

/// Points at a definition of checkedPlus<int64_t>.
using CheckedPlusPointer = int64_t (*)(int64_t, int64_t, const char*);

/// Returns the checkedPlus<int64_t> this real-Velox unit calls.
CheckedPlusPointer realCheckedPlus();

} // namespace facebook::velox::cudf_velox::gpu_sfi::test
