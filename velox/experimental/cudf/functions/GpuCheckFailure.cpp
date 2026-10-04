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

#include "velox/experimental/cudf/functions/GpuCheckFailure.h"

#include "velox/common/base/Exceptions.h"

namespace facebook::velox::cudf_velox::gpu_sfi {

// Throws through the real macro for each code, so the exception type, error
// source and retriability are the ones that macro sets.
void throwCheckFailure(GpuErrorCode code, const std::string& text) {
  switch (code) {
    case GpuErrorCode::kInvalidArgument:
      VELOX_USER_FAIL("{}", text);
    case GpuErrorCode::kArithmeticError:
      VELOX_ARITHMETIC_ERROR("{}", text);
    case GpuErrorCode::kSchemaMismatch:
      VELOX_SCHEMA_MISMATCH_ERROR("{}", text);
    case GpuErrorCode::kUnsupported:
      VELOX_UNSUPPORTED("{}", text);
    case GpuErrorCode::kInvalidState:
      VELOX_FAIL("{}", text);
    case GpuErrorCode::kUnsupportedInputUncatchable:
      VELOX_FAIL_UNSUPPORTED_INPUT_UNCATCHABLE("{}", text);
    case GpuErrorCode::kNotImplemented:
      VELOX_NYI("{}", text);
    case GpuErrorCode::kUnreachableCode:
      VELOX_UNREACHABLE("{}", text);
    case GpuErrorCode::kFileNotFound:
      VELOX_FILE_NOT_FOUND_ERROR("{}", text);
    case GpuErrorCode::kTraceLimitExceeded:
      VELOX_TRACE_LIMIT_EXCEEDED("{}", text);
  }
  VELOX_UNREACHABLE("Unknown GpuErrorCode: {}", static_cast<int>(code));
}

} // namespace facebook::velox::cudf_velox::gpu_sfi
