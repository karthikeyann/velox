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

// GPU shadow for velox/common/base/CheckedArithmetic.h, which it includes: the
// checked functions are the real ones, under names no real translation unit
// defines.
//
// Their bodies raise through the shadow check macros, and host code here runs
// them wherever a function body runs on the host, as initialize() does. Under
// the real names, a copy that is not inlined, as in an -O0 build, would be
// interchangeable with the real one when the program links, and real Velox
// code could run the copy whose checks are the shadow macros. The macros stay
// defined, so every header parsed after this one, and its using-declarations,
// name the renamed functions.
#pragma once

#define checkedPlus gpuShadowCheckedPlus
#define checkedMinus gpuShadowCheckedMinus
#define checkedMultiply gpuShadowCheckedMultiply
#define checkedDivide gpuShadowCheckedDivide
#define checkedModulus gpuShadowCheckedModulus
#define checkedNegate gpuShadowCheckedNegate
#include_next "velox/common/base/CheckedArithmetic.h"
