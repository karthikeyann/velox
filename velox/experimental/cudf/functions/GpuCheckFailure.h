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

#include "velox/common/base/Macros.h"

#include <cstdint>
#include <string>

/// What a failed VELOX_CHECK in a GPU-compiled Velox function body becomes:
/// its kind, which a kernel records per row, and the Velox error the host
/// raises for one. Names only standard types, so it is safe on both sides of
/// the shadow include path.
namespace facebook::velox::cudf_velox::gpu_sfi {

/// The class of error a declined row hit. The host re-evaluates the row through
/// Velox for the message and error code, so this carries only what decides
/// policy: whether a TRY may turn the row into a null, which EvalCtx::setStatus
/// allows for user errors and not for runtime errors.
enum class GpuErrorKind : uint8_t {
  kNone = 0,
  /// A VeloxUserError, which a TRY may swallow.
  kUserError = 1,
  /// A VeloxRuntimeError, which fails the query even under a TRY.
  kRuntimeError = 2,
};

/// The error a check macro raises, named after the velox::error_code it
/// carries. Each code goes with one exception type, error source and
/// retriability in the real Exceptions.h, so the code alone identifies the
/// error a shadow macro must throw on the host.
enum class GpuErrorCode : uint8_t {
  /// VELOX_USER_CHECK* and VELOX_USER_FAIL.
  kInvalidArgument,
  /// VELOX_ARITHMETIC_ERROR.
  kArithmeticError,
  /// VELOX_SCHEMA_MISMATCH_ERROR.
  kSchemaMismatch,
  /// VELOX_UNSUPPORTED.
  kUnsupported,
  /// VELOX_CHECK* and VELOX_FAIL.
  kInvalidState,
  /// VELOX_CHECK_UNSUPPORTED_INPUT_UNCATCHABLE and
  /// VELOX_FAIL_UNSUPPORTED_INPUT_UNCATCHABLE.
  kUnsupportedInputUncatchable,
  /// VELOX_NYI and VELOX_NYI_CHECK*.
  kNotImplemented,
  /// VELOX_UNREACHABLE.
  kUnreachableCode,
  /// VELOX_FILE_NOT_FOUND_ERROR.
  kFileNotFound,
  /// VELOX_TRACE_LIMIT_EXCEEDED.
  kTraceLimitExceeded,
};

/// Returns the class of the error 'code' raises: a user error for the codes
/// whose macros throw VeloxUserError, a runtime error for the rest.
VELOX_GPU_COMPATIBLE constexpr GpuErrorKind errorKind(GpuErrorCode code) {
  switch (code) {
    case GpuErrorCode::kInvalidArgument:
    case GpuErrorCode::kArithmeticError:
    case GpuErrorCode::kSchemaMismatch:
    case GpuErrorCode::kUnsupported:
      return GpuErrorKind::kUserError;
    default:
      return GpuErrorKind::kRuntimeError;
  }
}

/// Throws the Velox error the check macro for 'code' throws, with the message.
/// The host side of a shadow translation unit runs real function bodies in
/// initialize(), and a check they fail has to throw what the real macro would;
/// this is defined on the host, where VeloxException is reachable.
[[noreturn]] void throwCheckFailure(GpuErrorCode code, const std::string& text);

} // namespace facebook::velox::cudf_velox::gpu_sfi
