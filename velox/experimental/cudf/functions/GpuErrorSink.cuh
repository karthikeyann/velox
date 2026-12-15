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

#include "velox/experimental/cudf/functions/GpuCheckFailure.h"

#include <fmt/format.h>

#include <cstdint>
#include <string>

/// Where a failed VELOX_CHECK in a device-compiled Velox function body records
/// its error. A check site sits several frames below the kernel and is passed
/// nothing, so it can reach only its thread index and memory it can name
/// without a pointer. It finds the evaluation's error word through the block's
/// shared memory, which is per launch and per block, so concurrent launches on
/// different streams cannot collide as they would through one __device__
/// pointer per translation unit.
namespace facebook::velox::cudf_velox::gpu_sfi {

/// The evaluation's error word, which a failed check raises to the worst
/// GpuErrorKind any row hit, or null when the launch does not collect. Set by
/// gpuEnterBlock().
__device__ inline uint32_t*& gpuBlockWorstKind() {
  __shared__ uint32_t* blockWorstKind;
  return blockWorstKind;
}

/// Publishes `worstKind`, or null. A kernel that runs a Velox body calls it
/// from every thread of the block before any thread runs one, because it
/// synchronizes the block; the adapter does.
__device__ inline void gpuEnterBlock(uint32_t* worstKind) {
  if (threadIdx.x == 0) {
    gpuBlockWorstKind() = worstKind;
  }
  __syncthreads();
}

namespace detail {

/// A message argument as fmt can take it. fmt leaves __int128 unsupported in
/// a translation unit nvcc compiles, so the decimal checks' arguments are
/// spelled out here.
template <typename T>
const T& formattable(const T& value) {
  return value;
}

inline std::string formattable(unsigned __int128 value) {
  std::string digits;
  do {
    digits.insert(digits.begin(), static_cast<char>('0' + value % 10));
    value /= 10;
  } while (value != 0);
  return digits;
}

inline std::string formattable(__int128 value) {
  if (value < 0) {
    // Negated in two steps, since the most negative value has no positive.
    return "-" + formattable(static_cast<unsigned __int128>(-(value + 1)) + 1);
  }
  return formattable(static_cast<unsigned __int128>(value));
}

template <typename Format, typename... Args>
std::string formatMapped(const Format& format, const Args&... args) {
  return fmt::vformat(fmt::string_view(format), fmt::make_format_args(args...));
}

/// The message of a failed check, formatted as the real macro formats it: the
/// first argument is the format string. A check with no message has none.
inline std::string formatCheckMessage() {
  return {};
}

template <typename Format, typename... Args>
std::string formatCheckMessage(const Format& format, const Args&... args) {
  return formatMapped(format, formattable(args)...);
}

} // namespace detail

/// Declines this thread's row with `kind` and ends the thread, as the real
/// macro's throw ends the row's evaluation on the CPU. Running on would let the
/// body use the data a check rejected, and a body may end a value-returning
/// path in a failure. The row's value and validity are not written. A kernel
/// must therefore not wait on the rest of its block after calling into a body.
/// A warp vote is allowed: an exited thread takes no part in one.
///
/// The error word is raised with atomicMax, so it ends at the worst kind any
/// row hit; which rows failed is not recorded, since the owner re-evaluates
/// the whole batch on the CPU.
[[noreturn]] __device__ inline void gpuDeclineRowAndStop(GpuErrorKind kind) {
  if (auto* const worstKind = gpuBlockWorstKind(); worstKind != nullptr) {
    atomicMax(worstKind, static_cast<uint32_t>(kind));
  }
  // exit ends this thread alone; __trap() would fail the whole launch and the
  // launches after it. The clobber keeps the record above ahead of the exit,
  // which __builtin_unreachable() alone would let nvcc drop.
  asm volatile("exit;" ::: "memory");
  __builtin_unreachable();
}

/// Raises the error of a failed check, VELOX_CHECK, VELOX_ARITHMETIC_ERROR,
/// VELOX_UNREACHABLE and every other form, whose real macro carries `code`.
///
/// On the device it declines the row with the class of `code` and ends the
/// thread; see gpuDeclineRowAndStop(). The message arguments are not formatted
/// there: the host re-evaluates the row through Velox for the message and the
/// error code.
///
/// On the host, where initialize() runs real function bodies, it throws what
/// the real macro throws: the same exception type, error source, error code
/// and retriability, with the message.
template <typename... Args>
[[noreturn]] __host__ __device__ inline void gpuRaiseAndStop(
    GpuErrorCode code,
    const Args&... messageArguments) {
#ifdef __CUDA_ARCH__
  gpuDeclineRowAndStop(errorKind(code));
#else
  throwCheckFailure(code, detail::formatCheckMessage(messageArguments...));
#endif
}

} // namespace facebook::velox::cudf_velox::gpu_sfi
