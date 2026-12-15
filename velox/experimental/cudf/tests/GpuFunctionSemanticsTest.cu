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

// Runs GPU-registered functions on the device and checks their results.
// Compiled with gpu_shadows/ ahead of the Velox source root, so it instantiates
// the same functions GpuPrestoFunctions.cu registers.

#include "velox/experimental/cudf/functions/GpuLogicalFunctions.cuh"
#include "velox/experimental/cudf/functions/GpuSimpleFunctionAdapter.cuh"
#include "velox/experimental/cudf/tests/MapOnDevice.h"
#include "velox/experimental/cudf/tests/RealCheckMacros.h"
#include "velox/experimental/cudf/tests/StreamDelay.h"

// For FOLLY_ALWAYS_INLINE, which the checked-arithmetic structs carry.
#include "folly/CPortability.h"
// Bitwise.h calls bits::countBits without including BitUtil.h.
#include "velox/common/base/BitUtil.h"
#include "velox/common/base/CheckedArithmetic.h"
#include "velox/common/base/Exceptions.h"
#include "velox/common/base/Macros.h"
#include "velox/functions/lib/CheckedArithmetic.h"
#include "velox/functions/prestosql/Arithmetic.h"
#include "velox/functions/prestosql/Bitwise.h"

#include <cudf/detail/utilities/vector_factories.hpp>
#include <cudf/unary.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace facebook::velox::cudf_velox::gpu_sfi {
namespace {

using facebook::velox::cudf_velox::gpu_sfi::GpuExec;

// ---------------------------------------------------------------------------
// Kleene logic
// ---------------------------------------------------------------------------

/// -1 null, 0 false, 1 true, for both inputs and results.
struct Tristate {
  int8_t terms[3];
};

struct Conjunctions {
  int8_t conjunction;
  int8_t disjunction;
};

__global__ void
evaluateLogical(const Tristate* cases, Conjunctions* out, int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) {
    return;
  }
  // Three one-row columns, held per thread because each thread evaluates its
  // own combination.
  bool values[3];
  cudf::bitmask_type masks[3];
  GpuArgView arguments[3];
  for (int term = 0; term < 3; ++term) {
    values[term] = cases[i].terms[term] == 1;
    // Validity is carried by the mask, as in a cudf column.
    masks[term] = cases[i].terms[term] >= 0 ? 1u : 0u;
    arguments[term] =
        GpuArgView{&values[term], &masks[term], 0, /*isConstant=*/true};
  }

  GpuVariadicView<bool> terms{arguments, 3, 0};

  bool result{};
  out[i].conjunction =
      GpuAndFunction<GpuExec>{}.callNullable(result, terms) ? result : -1;
  out[i].disjunction =
      GpuOrFunction<GpuExec>{}.callNullable(result, terms) ? result : -1;
}

// Covers every true/false/null combination, including those where an input is
// null and the result is not: a single false decides a conjunction.
TEST(GpuFunctionSemanticsTest, kleeneLogicOverAllTristateCombinations) {
  std::vector<Tristate> cases;
  for (int8_t a = -1; a <= 1; ++a) {
    for (int8_t b = -1; b <= 1; ++b) {
      for (int8_t c = -1; c <= 1; ++c) {
        cases.push_back(Tristate{{a, b, c}});
      }
    }
  }
  ASSERT_EQ(cases.size(), 27u);

  const auto got = mapOnDevice<Tristate, Conjunctions>(
      cases, [](const Tristate* in, Conjunctions* out, int count) {
        evaluateLogical<<<1, 32>>>(in, out, count);
      });

  for (size_t i = 0; i < cases.size(); ++i) {
    const auto& terms = cases[i].terms;
    SCOPED_TRACE(fmt::format("({}, {}, {})", terms[0], terms[1], terms[2]));

    bool sawNull = false;
    bool sawFalse = false;
    bool sawTrue = false;
    for (int8_t term : terms) {
      sawNull |= term < 0;
      sawFalse |= term == 0;
      sawTrue |= term == 1;
    }

    const int8_t expectedAnd = sawFalse ? 0 : (sawNull ? -1 : 1);
    const int8_t expectedOr = sawTrue ? 1 : (sawNull ? -1 : 0);
    EXPECT_EQ(got[i].conjunction, expectedAnd);
    EXPECT_EQ(got[i].disjunction, expectedOr);
  }
}

// ---------------------------------------------------------------------------
// round and truncate
// ---------------------------------------------------------------------------

struct RoundCase {
  double value;
  int32_t decimals;
};

struct RoundResults {
  double rounded;
  double truncated;
};

__global__ void
roundAndTruncate(const RoundCase* cases, RoundResults* out, int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) {
    return;
  }
  functions::RoundFunction<void>{}.call(
      out[i].rounded, cases[i].value, cases[i].decimals);
  functions::TruncateFunction<void>{}.call(
      out[i].truncated, cases[i].value, cases[i].decimals);
}

// Both sides run the same Velox source, so this tests the floating-point
// environment: a device libm one ulp off, or a contracted multiply-add, would
// make the GPU disagree with the CPU. Results must be bit-identical.
TEST(GpuFunctionSemanticsTest, roundAndTruncateAgreeWithHostBitForBit) {
  std::vector<RoundCase> cases;
  for (double value :
       {0.0,
        -0.0,
        0.5,
        -0.5,
        1.5,
        2.5,
        -2.5,
        1.005,
        2.675,
        123.456789,
        -123.456789,
        0.000001234,
        1e15,
        -1e15,
        // Either side of the threshold where round() switches
        // from the factor path to splitting the number.
        17592186044415.5,
        17592186044416.5,
        1e300,
        3.14159265358979,
        -9.99999999}) {
    for (int32_t decimals : {-3, -1, 0, 1, 2, 3, 7, 15}) {
      cases.push_back(RoundCase{value, decimals});
    }
  }

  const auto got = mapOnDevice<RoundCase, RoundResults>(
      cases, [](const RoundCase* in, RoundResults* out, int count) {
        roundAndTruncate<<<(count + 127) / 128, 128>>>(in, out, count);
      });

  // Compared as bits, so -0.0 and NaN must match exactly too.
  auto bits = [](double value) {
    uint64_t pattern{};
    std::memcpy(&pattern, &value, sizeof(pattern));
    return pattern;
  };

  for (size_t i = 0; i < cases.size(); ++i) {
    SCOPED_TRACE(
        fmt::format("round({}, {})", cases[i].value, cases[i].decimals));

    double expectedRound{};
    functions::RoundFunction<void>{}.call(
        expectedRound, cases[i].value, cases[i].decimals);
    double expectedTruncate{};
    functions::TruncateFunction<void>{}.call(
        expectedTruncate, cases[i].value, cases[i].decimals);

    EXPECT_EQ(bits(got[i].rounded), bits(expectedRound));
    EXPECT_EQ(bits(got[i].truncated), bits(expectedTruncate));
  }
}

// ---------------------------------------------------------------------------
// Adapter
// ---------------------------------------------------------------------------

// The grid is sized in 64 bits: rounding the largest row count cudf allows up
// to whole blocks overflows a 32-bit sum.
TEST(GpuFunctionSemanticsTest, gridSizeForLargestRowCount) {
  EXPECT_EQ(
      detail::gridSize(std::numeric_limits<cudf::size_type>::max()), 8'388'608);
}

// launch() borrows the caller's argument descriptors only for the call, so it
// has to have read them by the time it returns. On CUDA 13 cudf copies from
// host memory in stream order, which a busy stream delays past the return.
TEST(GpuFunctionSemanticsTest, launchReadsArgumentsBeforeReturning) {
  using Holder =
      GpuUDFHolder<functions::NegateFunction<GpuExec>, double, double>;
  using Adapter = GpuSimpleFunctionAdapter<Holder, double, double>;

  const std::vector<double> values{1.5, -2.25, 0.5, 8.0};
  const std::vector<double> otherValues{100.0, 200.0, 300.0, 400.0};
  rmm::cuda_stream stream;
  auto mr = cudf::get_current_device_resource_ref();
  auto input = cudf::detail::make_device_uvector(values, stream, mr);
  auto other = cudf::detail::make_device_uvector(otherValues, stream, mr);

  std::vector<GpuArgView> arguments{
      GpuArgView{input.data(), nullptr, 0, /*isConstant=*/false}};
  delayStream(stream.value(), std::chrono::milliseconds{200});
  auto result = Adapter::launch(
      arguments,
      GpuFunctionInstance{},
      static_cast<cudf::size_type>(values.size()),
      cudf::data_type{cudf::type_id::FLOAT64},
      /*worstKind=*/nullptr,
      stream,
      mr);
  // The caller may reuse its descriptors as soon as launch() returns.
  arguments[0].data = other.data();

  const auto got = cudf::detail::make_std_vector(
      cudf::device_span<const double>{
          result->view().data<double>(), values.size()},
      stream);
  EXPECT_THAT(got, testing::ElementsAre(-1.5, 2.25, -0.5, -8.0));
}

// launch() writes the function's result type into a column of the type it is
// given, so a column with another element size is rejected rather than
// written out of bounds.
TEST(GpuFunctionSemanticsTest, launchRejectsAnOutputColumnOfAnotherSize) {
  using Holder =
      GpuUDFHolder<functions::NegateFunction<GpuExec>, double, double>;
  using Adapter = GpuSimpleFunctionAdapter<Holder, double, double>;

  const std::vector<double> values{1.5, -2.25};
  rmm::cuda_stream stream;
  auto mr = cudf::get_current_device_resource_ref();
  auto input = cudf::detail::make_device_uvector(values, stream, mr);
  const std::vector<GpuArgView> arguments{
      GpuArgView{input.data(), nullptr, 0, /*isConstant=*/false}};

  EXPECT_THAT(
      [&] {
        Adapter::launch(
            arguments,
            GpuFunctionInstance{},
            static_cast<cudf::size_type>(values.size()),
            cudf::data_type{cudf::type_id::INT32},
            /*worstKind=*/nullptr,
            stream,
            mr);
      },
      testing::ThrowsMessage<cudf::logic_error>(testing::HasSubstr(
          "Output column element size must match the function's result "
          "type")));
}

// A kernel would read a TIMESTAMP column as 16-byte GpuTimestamps, so
// registration refuses the type until a conversion exists.
TEST(GpuFunctionSemanticsTest, timestampDoesNotMatchItsColumnLayout) {
  static_assert(!detail::matchesColumnLayout<Timestamp>::value);
  static_assert(!detail::matchesColumnLayout<Variadic<Timestamp>>::value);
  static_assert(detail::matchesColumnLayout<int64_t>::value);
  static_assert(detail::matchesColumnLayout<Date>::value);
}

// A launch records validity only where a row's can be read. A function that
// returns void over arguments without nulls under a collector writes no mask,
// so the node needs no stream synchronization for a null count. Nulls in an
// argument reach the result row for row, across warps.
TEST(GpuFunctionSemanticsTest, validityIsRecordedOnlyWhereItCanBeRead) {
  using Holder =
      GpuUDFHolder<functions::NegateFunction<GpuExec>, double, double>;
  using Adapter = GpuSimpleFunctionAdapter<Holder, double, double>;

  constexpr cudf::size_type kNumRows{70};
  const std::vector<double> values(kNumRows, 2.0);
  const std::vector<cudf::size_type> nullRows{1, 33, 69};
  std::vector<cudf::bitmask_type> words(3, ~cudf::bitmask_type{0});
  for (const auto row : nullRows) {
    words[row / 32] &= ~(cudf::bitmask_type{1} << (row % 32));
  }

  rmm::cuda_stream stream;
  auto mr = cudf::get_current_device_resource_ref();
  auto input = cudf::detail::make_device_uvector(values, stream, mr);
  auto mask = cudf::detail::make_device_uvector(words, stream, mr);
  rmm::device_scalar<uint32_t> worstKind(stream, mr);
  worstKind.set_value_to_zero_async(stream);

  const auto launch = [&](const cudf::bitmask_type* nullMask) {
    const std::vector<GpuArgView> arguments{
        GpuArgView{input.data(), nullMask, 0, /*isConstant=*/false}};
    return Adapter::launch(
        arguments,
        GpuFunctionInstance{},
        kNumRows,
        cudf::data_type{cudf::type_id::FLOAT64},
        worstKind.data(),
        stream,
        mr);
  };

  EXPECT_FALSE(launch(/*nullMask=*/nullptr)->nullable());

  const auto withNulls = launch(mask.data());
  ASSERT_EQ(
      withNulls->null_count(), static_cast<cudf::size_type>(nullRows.size()));
  const auto isNull = cudf::is_null(withNulls->view(), stream, mr);
  const auto got = cudf::detail::make_std_vector(
      cudf::device_span<const uint8_t>{
          isNull->view().data<uint8_t>(), kNumRows},
      stream);
  for (cudf::size_type row = 0; row < kNumRows; ++row) {
    SCOPED_TRACE(row);
    EXPECT_EQ(
        got[row] != 0,
        std::find(nullRows.begin(), nullRows.end(), row) != nullRows.end());
  }
  EXPECT_EQ(worstKind.value(stream), 0u);
}

// Declares an initialize() that the registered types do not match, so Velox
// runs none.
struct WithUnmatchedInitialize {
  void initialize(int32_t /*unused*/) {}

  void call(double& result, double input) {
    result = input;
  }
};

// Declares only the initialize() overload that takes a MemoryPool*.
struct WithPoolInitialize {
  void initialize(
      const std::vector<TypePtr>& /*inputTypes*/,
      const core::QueryConfig& /*config*/,
      memory::MemoryPool* /*pool*/,
      const double* /*input*/) {}

  void call(double& result, double input) {
    result = input;
  }
};

// Registration runs the initialize() Velox runs without a pool, and rejects a
// function whose only match is the overload that takes a MemoryPool*. Velox
// runs none for an arity that no initialize() matches, such as round(x) over
// DOUBLE. Over INTEGER, RoundFunction's template deduces MemoryPool for its
// number, which is no pool overload, and round() returns an integer unchanged.
TEST(GpuFunctionSemanticsTest, detectsInitialize) {
  using Round =
      GpuUDFHolder<functions::RoundFunction<GpuExec>, double, double, int32_t>;
  static_assert(Round::hasInitialize);
  static_assert(!Round::hasPoolInitialize);

  using UnaryRound =
      GpuUDFHolder<functions::RoundFunction<GpuExec>, double, double>;
  static_assert(!UnaryRound::hasInitialize);
  static_assert(!UnaryRound::hasPoolInitialize);

  using UnaryIntegerRound =
      GpuUDFHolder<functions::RoundFunction<GpuExec>, int32_t, int32_t>;
  static_assert(!UnaryIntegerRound::hasInitialize);
  static_assert(!UnaryIntegerRound::hasPoolInitialize);

  using Unmatched = GpuUDFHolder<WithUnmatchedInitialize, double, double>;
  static_assert(!Unmatched::hasInitialize);
  static_assert(!Unmatched::hasPoolInitialize);

  using Pool = GpuUDFHolder<WithPoolInitialize, double, double>;
  static_assert(!Pool::hasInitialize);
  static_assert(Pool::hasPoolInitialize);

  using Negate =
      GpuUDFHolder<functions::NegateFunction<GpuExec>, double, double>;
  static_assert(!Negate::hasInitialize);
  static_assert(!Negate::hasPoolInitialize);
}

// A scale a host routine accepts. A negative one fails a VELOX_USER_CHECK, and
// one past 38 reaches the VELOX_FAIL that ends a value-returning path, as in
// Velox's helpers.
int32_t acceptedScale(int32_t scale) {
  VELOX_USER_CHECK_GE(scale, 0, "Scale must not be negative: {}", scale);
  if (scale <= 38) {
    return scale;
  }
  VELOX_FAIL("Scale must not exceed 38: {}", scale);
}

// In host code, where initialize() runs, a failed check throws the Velox error
// with its message, as the real macro does, so nothing after it runs.
TEST(GpuFunctionSemanticsTest, aFailedCheckStopsHostCode) {
  const auto messageOf = [](int32_t scale) -> std::string {
    try {
      acceptedScale(scale);
    } catch (const std::exception& error) {
      return error.what();
    }
    return "";
  };
  EXPECT_EQ(messageOf(2), "");
  EXPECT_THAT(
      messageOf(-1), testing::HasSubstr("Scale must not be negative: -1"));
  EXPECT_THAT(
      messageOf(39), testing::HasSubstr("Scale must not exceed 38: 39"));
}

// ---------------------------------------------------------------------------
// A check that fails
// ---------------------------------------------------------------------------

// An INT64 result read back to the host, with the worst class a row was
// declined with when the launch collected.
struct Int64Result {
  std::vector<int64_t> values;
  std::vector<uint8_t> isNull;
  GpuErrorKind worstKind{GpuErrorKind::kNone};
};

// Launches Adapter over INT64 columns without nulls and reads the result back.
// `collect` passes a zeroed error word, as an operator does.
template <typename Adapter>
Int64Result launchOverInt64Columns(
    const std::vector<std::vector<int64_t>>& columns,
    bool collect) {
  rmm::cuda_stream stream;
  auto mr = cudf::get_current_device_resource_ref();
  const auto numRows = columns.front().size();

  std::vector<rmm::device_uvector<int64_t>> deviceColumns;
  std::vector<GpuArgView> arguments;
  for (const auto& column : columns) {
    deviceColumns.push_back(
        cudf::detail::make_device_uvector(column, stream, mr));
    arguments.push_back(
        GpuArgView{
            deviceColumns.back().data(), nullptr, 0, /*isConstant=*/false});
  }
  rmm::device_scalar<uint32_t> worstKind(stream, mr);
  worstKind.set_value_to_zero_async(stream);

  const auto result = Adapter::launch(
      arguments,
      GpuFunctionInstance{},
      static_cast<cudf::size_type>(numRows),
      cudf::data_type{cudf::type_id::INT64},
      collect ? worstKind.data() : nullptr,
      stream,
      mr);
  const auto isNull = cudf::is_null(result->view(), stream, mr);

  Int64Result got;
  got.values = cudf::detail::make_std_vector(
      cudf::device_span<const int64_t>{
          result->view().template data<int64_t>(), numRows},
      stream);
  got.isNull = cudf::detail::make_std_vector(
      cudf::device_span<const uint8_t>{isNull->view().data<uint8_t>(), numRows},
      stream);
  got.worstKind = static_cast<GpuErrorKind>(worstKind.value(stream));
  return got;
}

// An overflow inside checkedPlus reaches VELOX_ARITHMETIC_ERROR, a user error
// on the CPU, so a TRY may swallow it. On the device it raises the error word
// to a user error, which tells the owner to re-evaluate the batch on the CPU.
// Without a collector the row is null; a clean row keeps its sum either way.
TEST(GpuFunctionSemanticsTest, aFailedCheckRaisesTheErrorWord) {
  using Holder = GpuUDFHolder<
      functions::CheckedPlusFunction<GpuExec>,
      int64_t,
      int64_t,
      int64_t>;
  using Adapter = GpuSimpleFunctionAdapter<Holder, int64_t, int64_t, int64_t>;
  constexpr int64_t kMax = std::numeric_limits<int64_t>::max();
  constexpr int64_t kMin = std::numeric_limits<int64_t>::min();
  const std::vector<int64_t> left{1, kMax, 3, kMin, kMax, -1};
  const std::vector<int64_t> right{2, 1, 4, -1, 0, -1};

  for (const bool collect : {true, false}) {
    SCOPED_TRACE(collect ? "collecting" : "not collecting");
    const auto got = launchOverInt64Columns<Adapter>({left, right}, collect);
    EXPECT_EQ(
        got.worstKind,
        collect ? GpuErrorKind::kUserError : GpuErrorKind::kNone);
    for (size_t i = 0; i < left.size(); ++i) {
      SCOPED_TRACE(fmt::format("row {}: {} + {}", i, left[i], right[i]));
      // The host's overflow test decides which rows must be declined.
      int64_t sum{};
      if (__builtin_add_overflow(left[i], right[i], &sum)) {
        if (!collect) {
          EXPECT_TRUE(got.isNull[i]);
        }
      } else {
        EXPECT_FALSE(got.isNull[i]);
        EXPECT_EQ(got.values[i], sum);
      }
    }
  }

  // A batch with no failing row leaves the word clear.
  const auto clean =
      launchOverInt64Columns<Adapter>({{1, 2}, {3, 4}}, /*collect=*/true);
  EXPECT_EQ(clean.worstKind, GpuErrorKind::kNone);
  EXPECT_THAT(clean.values, testing::ElementsAre(4, 6));
}

// Seconds per unit, for unit 0 (a second) or 1 (a minute). Each failure ends a
// value-returning path, as in Velox's date and time helpers, which nvcc
// rejects under --diag-error=940 unless the failure does not return.
VELOX_GPU_COMPATIBLE int64_t secondsPerUnit(int64_t unit) {
  switch (unit) {
    case 0:
      return 1;
    case 1:
      return 60;
    case -1:
      VELOX_UNREACHABLE();
    default:
      VELOX_USER_FAIL("Unsupported unit: {}", unit);
  }
}

struct SecondsPerUnitFunction {
  VELOX_GPU_COMPATIBLE void call(int64_t& result, int64_t unit) {
    result = secondsPerUnit(unit);
  }
};

// An unconditional failure ends only its own thread: the rows around it in
// every block keep their values, the error word ends at the worst class any row
// hit, and later launches run normally.
TEST(GpuFunctionSemanticsTest, unconditionalFailureEndsOnlyItsRow) {
  using Holder = GpuUDFHolder<SecondsPerUnitFunction, int64_t, int64_t>;
  using Adapter = GpuSimpleFunctionAdapter<Holder, int64_t, int64_t>;

  // Spans several blocks, with a user error and a runtime error in every warp.
  const std::vector<int64_t> cycle{0, 1, 7, -1};
  std::vector<int64_t> units;
  for (int32_t i = 0; i < 1'000; ++i) {
    units.push_back(cycle[i % cycle.size()]);
  }
  const auto succeeds = [](int64_t unit) { return unit == 0 || unit == 1; };

  for (const bool collect : {true, false}) {
    SCOPED_TRACE(collect ? "collecting" : "not collecting");
    const auto got = launchOverInt64Columns<Adapter>({units}, collect);
    EXPECT_EQ(
        got.worstKind,
        collect ? GpuErrorKind::kRuntimeError : GpuErrorKind::kNone);
    for (size_t i = 0; i < units.size(); ++i) {
      SCOPED_TRACE(fmt::format("row {}: unit {}", i, units[i]));
      if (succeeds(units[i])) {
        EXPECT_FALSE(got.isNull[i]);
        EXPECT_EQ(got.values[i], units[i] == 0 ? 1 : 60);
      } else if (!collect) {
        // Without a collector nothing raises the error, and the row is null,
        // since the body produced no value for it.
        EXPECT_TRUE(got.isNull[i]);
      }
    }
  }

  {
    // Only user errors: the word stays at the class a TRY may swallow.
    const auto got =
        launchOverInt64Columns<Adapter>({{7, 0, 9}}, /*collect=*/true);
    EXPECT_EQ(got.worstKind, GpuErrorKind::kUserError);
    EXPECT_EQ(got.values[1], 1);
  }

  {
    const auto got =
        launchOverInt64Columns<Adapter>({{1, 0}}, /*collect=*/true);
    EXPECT_THAT(got.values, testing::ElementsAre(60, 1));
    EXPECT_THAT(got.isNull, testing::ElementsAre(0, 0));
    EXPECT_EQ(got.worstKind, GpuErrorKind::kNone);
  }
}

// Raises 'macro' from this shadow-compiled unit: on the host it throws, and on
// the device it declines the thread's row. Keep each use in step with
// test::raiseInRealUnit(), which compiles the same uses against the real
// macros.
__host__ __device__ void raiseInShadowUnit(test::CheckMacro macro) {
  using test::CheckMacro;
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

// On the host, each shadow macro throws the error its real counterpart throws:
// the same exception type, error source, error code and retriability. A caller
// decides by those whether a TRY may null the row, what a client is told, and
// whether to retry, so a check that fails in initialize() must raise the error
// the CPU raises.
TEST(GpuFunctionSemanticsTest, hostChecksRaiseTheRealError) {
  for (const auto macro : test::kAllCheckMacros) {
    SCOPED_TRACE(test::checkMacroName(macro));
    const auto real =
        test::veloxErrorOf([macro] { test::raiseInRealUnit(macro); });
    const auto shadow =
        test::veloxErrorOf([macro] { raiseInShadowUnit(macro); });
    ASSERT_TRUE(real.has_value());
    ASSERT_TRUE(shadow.has_value());
    EXPECT_EQ(*shadow, *real);
  }
}

// Runs raiseInShadowUnit() on the device in one thread, which raises
// `worstKind` to the class the macro declines its row with.
__global__ void declineOneMacro(test::CheckMacro macro, uint32_t* worstKind) {
  gpuEnterBlock(worstKind);
  raiseInShadowUnit(macro);
}

// On the device, each macro declines its row with the class of the error its
// real counterpart throws, so a TRY turns into nulls the rows it would on the
// CPU and no others.
TEST(GpuFunctionSemanticsTest, deviceChecksDeclineWithTheRealClass) {
  rmm::cuda_stream stream;
  auto mr = cudf::get_current_device_resource_ref();
  for (const auto macro : test::kAllCheckMacros) {
    SCOPED_TRACE(test::checkMacroName(macro));
    rmm::device_scalar<uint32_t> worstKind(stream, mr);
    worstKind.set_value_to_zero_async(stream);
    declineOneMacro<<<1, 1, 0, stream.value()>>>(macro, worstKind.data());
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    const auto real =
        test::veloxErrorOf([macro] { test::raiseInRealUnit(macro); });
    ASSERT_TRUE(real.has_value());
    const auto expected = real->exceptionType == "VeloxUserError"
        ? GpuErrorKind::kUserError
        : GpuErrorKind::kRuntimeError;
    EXPECT_EQ(worstKind.value(stream), static_cast<uint32_t>(expected));
  }
}

// bit_count checks its width before counting that many bits of the one word
// that holds the number. A width outside 2..64 declines the row as a user
// error, as the CPU raises one: nothing is counted past the failed check, and
// without a collector the row is null.
TEST(GpuFunctionSemanticsTest, bitCountStopsAtAFailedWidthCheck) {
  using Holder = GpuUDFHolder<
      functions::BitCountFunction<GpuExec>,
      int64_t,
      int64_t,
      int64_t>;
  using Adapter = GpuSimpleFunctionAdapter<Holder, int64_t, int64_t, int64_t>;
  const std::vector<int64_t> numbers{9, 9, 9, -1, 9, 9};
  const std::vector<int64_t> widths{8, 100, 64, 64, 1, 65};
  const std::vector<bool> declines{false, true, false, false, true, true};
  const std::vector<int64_t> expectedCounts{2, 0, 2, 64, 0, 0};

  for (const bool collect : {true, false}) {
    SCOPED_TRACE(collect ? "collecting" : "not collecting");
    const auto got =
        launchOverInt64Columns<Adapter>({numbers, widths}, collect);
    EXPECT_EQ(
        got.worstKind,
        collect ? GpuErrorKind::kUserError : GpuErrorKind::kNone);
    for (size_t i = 0; i < numbers.size(); ++i) {
      SCOPED_TRACE(fmt::format("bit_count({}, {})", numbers[i], widths[i]));
      if (!declines[i]) {
        EXPECT_FALSE(got.isNull[i]);
        EXPECT_EQ(got.values[i], expectedCounts[i]);
      } else if (!collect) {
        EXPECT_TRUE(got.isNull[i]);
      }
    }
  }
}

// The same check failing on the host, where initialize() runs real function
// bodies, throws the Velox error with its message instead of recording a row.
TEST(GpuFunctionSemanticsTest, aFailedCheckThrowsOnTheHost) {
  int64_t value{-1};
  try {
    facebook::velox::functions::CheckedPlusFunction<GpuExec>{}.call(
        value, std::numeric_limits<int64_t>::max(), int64_t{1});
    FAIL() << "the overflow did not throw";
  } catch (const std::exception& error) {
    EXPECT_NE(
        std::string(error.what()).find("integer overflow"), std::string::npos)
        << error.what();
  }
}

// The checked arithmetic a shadow-compiled unit runs on the host is its own
// definition. Under the real name, the linker would keep one copy for both
// kinds of unit wherever a call is not inlined, and real Velox code could run
// the copy whose checks are the shadow macros.
TEST(GpuFunctionSemanticsTest, hostCheckedArithmeticIsNotTheRealDefinition) {
  const test::CheckedPlusPointer shadow = &checkedPlus<int64_t>;
  EXPECT_NE(shadow, test::realCheckedPlus());
}

} // namespace
} // namespace facebook::velox::cudf_velox::gpu_sfi
