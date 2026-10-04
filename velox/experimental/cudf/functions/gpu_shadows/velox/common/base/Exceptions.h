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

// GPU shadow for velox/common/base/Exceptions.h.
//
// A kernel cannot throw. A failed check, conditional or not, records that its
// row was declined and ends its thread, as the real macro's throw ends the
// row's evaluation; see GpuErrorSink.cuh. The condition is evaluated on every
// row. The message is not formatted there: the host re-evaluates a declined row
// through Velox, which produces the real message and error code. What travels
// with the row is its class, user or runtime, which decides whether a TRY may
// swallow it. On the host side of the translation unit, where initialize() runs
// real function bodies, a failed check throws what the real macro throws: the
// same exception type, error source, error code and retriability, with its
// message. Each macro therefore names the velox::error_code of its real
// counterpart as a GpuErrorCode, and the device keeps only that code's class.
//
// Every macro the real header defines is defined here, so that a body reaches
// no wrongly defined one;
// velox/experimental/cudf/scripts/check-gpu-shadow-macros.py keeps the two
// lists equal. The DCHECK families follow NDEBUG as the real header does: real
// checks in a debug build, and in a release build nothing, evaluating neither
// the condition nor the message arguments. VELOX_DEBUG_ONLY marks a local that
// only a debug check reads.
//
// The macros are defined unconditionally, so if the real header is also
// included after this one, the compiler reports each redefinition instead of
// one set silently winning.
#pragma once

// The real header defines the same macros to throw. Reaching it first means the
// target does not put gpu_shadows/ ahead of the Velox source root.
#ifdef VELOX_CHECK
#error "The real Exceptions.h was included before its GPU shadow"
#endif

#include "velox/experimental/cudf/functions/GpuErrorSink.cuh"

// An unconditional failure raising the error of the real macro whose
// velox::error_code is `code`, a GpuErrorCode enumerator. Like the real macros,
// it does not return. The message arguments are passed on, so that a local
// computed only for a check is not reported as unused (nvcc warning #550-D for
// a FOLLY_ALWAYS_INLINE helper).
#define VELOX_GPU_SHADOW_FAIL_WITH(code, ...)                                \
  ::facebook::velox::cudf_velox::gpu_sfi::gpuRaiseAndStop(                   \
      ::facebook::velox::cudf_velox::gpu_sfi::GpuErrorCode::code __VA_OPT__( \
          , ) __VA_ARGS__)

// A condition that must hold. A failure does not return, as the real macro
// throws.
#define VELOX_GPU_SHADOW_CHECK_WITH(code, cond, ...)               \
  do {                                                             \
    if (!(cond)) {                                                 \
      VELOX_GPU_SHADOW_FAIL_WITH(code __VA_OPT__(, ) __VA_ARGS__); \
    }                                                              \
  } while (0)

// The binary-comparison forms. The operands are used by the condition, so only
// the message arguments go to gpuRaiseAndStop.
#define VELOX_GPU_SHADOW_CHECK_OP_WITH(code, a, b, op, ...) \
  VELOX_GPU_SHADOW_CHECK_WITH(code, (a)op(b) __VA_OPT__(, ) __VA_ARGS__)

// ---------------------------------------------------------------------------
// Runtime errors: VeloxRuntimeError on the real path, which a TRY must not
// swallow.
// ---------------------------------------------------------------------------

#define VELOX_CHECK(...) VELOX_GPU_SHADOW_CHECK_WITH(kInvalidState, __VA_ARGS__)
#define VELOX_CHECK_EQ(a, b, ...) \
  VELOX_GPU_SHADOW_CHECK_OP_WITH( \
      kInvalidState, a, b, == __VA_OPT__(, ) __VA_ARGS__)
#define VELOX_CHECK_NE(a, b, ...) \
  VELOX_GPU_SHADOW_CHECK_OP_WITH( \
      kInvalidState, a, b, != __VA_OPT__(, ) __VA_ARGS__)
#define VELOX_CHECK_LT(a, b, ...) \
  VELOX_GPU_SHADOW_CHECK_OP_WITH( \
      kInvalidState, a, b, < __VA_OPT__(, ) __VA_ARGS__)
#define VELOX_CHECK_LE(a, b, ...) \
  VELOX_GPU_SHADOW_CHECK_OP_WITH( \
      kInvalidState, a, b, <= __VA_OPT__(, ) __VA_ARGS__)
#define VELOX_CHECK_GT(a, b, ...) \
  VELOX_GPU_SHADOW_CHECK_OP_WITH( \
      kInvalidState, a, b, > __VA_OPT__(, ) __VA_ARGS__)
#define VELOX_CHECK_GE(a, b, ...) \
  VELOX_GPU_SHADOW_CHECK_OP_WITH( \
      kInvalidState, a, b, >= __VA_OPT__(, ) __VA_ARGS__)
#define VELOX_CHECK_NULL(p, ...) \
  VELOX_GPU_SHADOW_CHECK_WITH(   \
      kInvalidState, (p) == nullptr __VA_OPT__(, ) __VA_ARGS__)
#define VELOX_CHECK_NOT_NULL(p, ...) \
  VELOX_GPU_SHADOW_CHECK_WITH(       \
      kInvalidState, (p) != nullptr __VA_OPT__(, ) __VA_ARGS__)

// Checks ok() only: a status on the device carries no message.
#define VELOX_CHECK_OK(expr) \
  VELOX_GPU_SHADOW_CHECK_WITH(kInvalidState, (expr).ok(), #expr)

#define VELOX_CHECK_UNSUPPORTED_INPUT_UNCATCHABLE(...) \
  VELOX_GPU_SHADOW_CHECK_WITH(kUnsupportedInputUncatchable, __VA_ARGS__)

#define VELOX_FAIL(...) \
  VELOX_GPU_SHADOW_FAIL_WITH(kInvalidState __VA_OPT__(, ) __VA_ARGS__)
#define VELOX_FAIL_UNSUPPORTED_INPUT_UNCATCHABLE(...) \
  VELOX_GPU_SHADOW_FAIL_WITH(                         \
      kUnsupportedInputUncatchable __VA_OPT__(, ) __VA_ARGS__)

#define VELOX_NYI(...) \
  VELOX_GPU_SHADOW_FAIL_WITH(kNotImplemented __VA_OPT__(, ) __VA_ARGS__)
#define VELOX_NYI_CHECK(...) \
  VELOX_GPU_SHADOW_CHECK_WITH(kNotImplemented, __VA_ARGS__)
#define VELOX_NYI_CHECK_EQ(a, b, ...) \
  VELOX_GPU_SHADOW_CHECK_OP_WITH(     \
      kNotImplemented, a, b, == __VA_OPT__(, ) __VA_ARGS__)
#define VELOX_NYI_CHECK_NE(a, b, ...) \
  VELOX_GPU_SHADOW_CHECK_OP_WITH(     \
      kNotImplemented, a, b, != __VA_OPT__(, ) __VA_ARGS__)
#define VELOX_NYI_CHECK_LT(a, b, ...) \
  VELOX_GPU_SHADOW_CHECK_OP_WITH(     \
      kNotImplemented, a, b, < __VA_OPT__(, ) __VA_ARGS__)
#define VELOX_NYI_CHECK_LE(a, b, ...) \
  VELOX_GPU_SHADOW_CHECK_OP_WITH(     \
      kNotImplemented, a, b, <= __VA_OPT__(, ) __VA_ARGS__)
#define VELOX_NYI_CHECK_GT(a, b, ...) \
  VELOX_GPU_SHADOW_CHECK_OP_WITH(     \
      kNotImplemented, a, b, > __VA_OPT__(, ) __VA_ARGS__)
#define VELOX_NYI_CHECK_GE(a, b, ...) \
  VELOX_GPU_SHADOW_CHECK_OP_WITH(     \
      kNotImplemented, a, b, >= __VA_OPT__(, ) __VA_ARGS__)
#define VELOX_NYI_CHECK_NULL(p, ...) \
  VELOX_GPU_SHADOW_CHECK_WITH(       \
      kNotImplemented, (p) == nullptr __VA_OPT__(, ) __VA_ARGS__)
#define VELOX_NYI_CHECK_NOT_NULL(p, ...) \
  VELOX_GPU_SHADOW_CHECK_WITH(           \
      kNotImplemented, (p) != nullptr __VA_OPT__(, ) __VA_ARGS__)

#define VELOX_FILE_NOT_FOUND_ERROR(...) \
  VELOX_GPU_SHADOW_FAIL_WITH(kFileNotFound __VA_OPT__(, ) __VA_ARGS__)
// Retriable on the real path, and on the host here.
#define VELOX_TRACE_LIMIT_EXCEEDED(...) \
  VELOX_GPU_SHADOW_FAIL_WITH(kTraceLimitExceeded __VA_OPT__(, ) __VA_ARGS__)

// Ends its thread as the other failures do, so reaching it declines one row,
// where __builtin_unreachable() would make the whole launch undefined.
#define VELOX_UNREACHABLE(...) \
  VELOX_GPU_SHADOW_FAIL_WITH(kUnreachableCode __VA_OPT__(, ) __VA_ARGS__)

// ---------------------------------------------------------------------------
// User errors: VeloxUserError on the real path, which a TRY above the
// expression is allowed to turn into a null.
// ---------------------------------------------------------------------------

#define VELOX_USER_CHECK(...) \
  VELOX_GPU_SHADOW_CHECK_WITH(kInvalidArgument, __VA_ARGS__)
#define VELOX_USER_CHECK_EQ(a, b, ...) \
  VELOX_GPU_SHADOW_CHECK_OP_WITH(      \
      kInvalidArgument, a, b, == __VA_OPT__(, ) __VA_ARGS__)
#define VELOX_USER_CHECK_NE(a, b, ...) \
  VELOX_GPU_SHADOW_CHECK_OP_WITH(      \
      kInvalidArgument, a, b, != __VA_OPT__(, ) __VA_ARGS__)
#define VELOX_USER_CHECK_LT(a, b, ...) \
  VELOX_GPU_SHADOW_CHECK_OP_WITH(      \
      kInvalidArgument, a, b, < __VA_OPT__(, ) __VA_ARGS__)
#define VELOX_USER_CHECK_LE(a, b, ...) \
  VELOX_GPU_SHADOW_CHECK_OP_WITH(      \
      kInvalidArgument, a, b, <= __VA_OPT__(, ) __VA_ARGS__)
#define VELOX_USER_CHECK_GT(a, b, ...) \
  VELOX_GPU_SHADOW_CHECK_OP_WITH(      \
      kInvalidArgument, a, b, > __VA_OPT__(, ) __VA_ARGS__)
#define VELOX_USER_CHECK_GE(a, b, ...) \
  VELOX_GPU_SHADOW_CHECK_OP_WITH(      \
      kInvalidArgument, a, b, >= __VA_OPT__(, ) __VA_ARGS__)
#define VELOX_USER_CHECK_NULL(p, ...) \
  VELOX_GPU_SHADOW_CHECK_WITH(        \
      kInvalidArgument, (p) == nullptr __VA_OPT__(, ) __VA_ARGS__)
#define VELOX_USER_CHECK_NOT_NULL(p, ...) \
  VELOX_GPU_SHADOW_CHECK_WITH(            \
      kInvalidArgument, (p) != nullptr __VA_OPT__(, ) __VA_ARGS__)

#define VELOX_USER_FAIL(...) \
  VELOX_GPU_SHADOW_FAIL_WITH(kInvalidArgument __VA_OPT__(, ) __VA_ARGS__)

#define VELOX_UNSUPPORTED(...) \
  VELOX_GPU_SHADOW_FAIL_WITH(kUnsupported __VA_OPT__(, ) __VA_ARGS__)
#define VELOX_ARITHMETIC_ERROR(...) \
  VELOX_GPU_SHADOW_FAIL_WITH(kArithmeticError __VA_OPT__(, ) __VA_ARGS__)
#define VELOX_SCHEMA_MISMATCH_ERROR(...) \
  VELOX_GPU_SHADOW_FAIL_WITH(kSchemaMismatch __VA_OPT__(, ) __VA_ARGS__)

// ---------------------------------------------------------------------------
// Debug-only, following NDEBUG as the real header does. In a release build the
// real forms are VELOX_CHECK(true), which evaluates neither the condition nor
// the message arguments; these expand to nothing for the same reason.
// ---------------------------------------------------------------------------

#ifndef NDEBUG

#define VELOX_DCHECK(...) VELOX_CHECK(__VA_ARGS__)
#define VELOX_DCHECK_EQ(...) VELOX_CHECK_EQ(__VA_ARGS__)
#define VELOX_DCHECK_NE(...) VELOX_CHECK_NE(__VA_ARGS__)
#define VELOX_DCHECK_LT(...) VELOX_CHECK_LT(__VA_ARGS__)
#define VELOX_DCHECK_LE(...) VELOX_CHECK_LE(__VA_ARGS__)
#define VELOX_DCHECK_GT(...) VELOX_CHECK_GT(__VA_ARGS__)
#define VELOX_DCHECK_GE(...) VELOX_CHECK_GE(__VA_ARGS__)
#define VELOX_DCHECK_NULL(...) VELOX_CHECK_NULL(__VA_ARGS__)
#define VELOX_DCHECK_NOT_NULL(...) VELOX_CHECK_NOT_NULL(__VA_ARGS__)

#define VELOX_USER_DCHECK(...) VELOX_USER_CHECK(__VA_ARGS__)
#define VELOX_USER_DCHECK_EQ(...) VELOX_USER_CHECK_EQ(__VA_ARGS__)
#define VELOX_USER_DCHECK_NE(...) VELOX_USER_CHECK_NE(__VA_ARGS__)
#define VELOX_USER_DCHECK_LT(...) VELOX_USER_CHECK_LT(__VA_ARGS__)
#define VELOX_USER_DCHECK_LE(...) VELOX_USER_CHECK_LE(__VA_ARGS__)
#define VELOX_USER_DCHECK_GT(...) VELOX_USER_CHECK_GT(__VA_ARGS__)
#define VELOX_USER_DCHECK_GE(...) VELOX_USER_CHECK_GE(__VA_ARGS__)
#define VELOX_USER_DCHECK_NULL(...) VELOX_USER_CHECK_NULL(__VA_ARGS__)
#define VELOX_USER_DCHECK_NOT_NULL(...) VELOX_USER_CHECK_NOT_NULL(__VA_ARGS__)

#define VELOX_DEBUG_ONLY

#else // NDEBUG

#define VELOX_DCHECK(...)
#define VELOX_DCHECK_EQ(...)
#define VELOX_DCHECK_NE(...)
#define VELOX_DCHECK_LT(...)
#define VELOX_DCHECK_LE(...)
#define VELOX_DCHECK_GT(...)
#define VELOX_DCHECK_GE(...)
#define VELOX_DCHECK_NULL(...)
#define VELOX_DCHECK_NOT_NULL(...)

#define VELOX_USER_DCHECK(...)
#define VELOX_USER_DCHECK_EQ(...)
#define VELOX_USER_DCHECK_NE(...)
#define VELOX_USER_DCHECK_LT(...)
#define VELOX_USER_DCHECK_LE(...)
#define VELOX_USER_DCHECK_GT(...)
#define VELOX_USER_DCHECK_GE(...)
#define VELOX_USER_DCHECK_NULL(...)
#define VELOX_USER_DCHECK_NOT_NULL(...)

#define VELOX_DEBUG_ONLY [[maybe_unused]]

#endif // NDEBUG
