/-
Copyright 2026 TOYOTA MOTOR CORPORATION.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-/

import PrivJail.Rules.AggNDArray.Proofs

namespace PrivJail

/-! Verified `PrivAggNDArray` receiver rules.

Operations belong here when their primary private input is a
`PrivAggNDArray`. Rules that produce an aggregate from a
`PrivNDArray` remain in the `NDArray` registry. -/

def aggNDArrayShapeRule :
    Rule [.privAggNDArray] (.pub (List Nat)) where
  impl := aggNDArrayShapeImpl
  sound := ⟨aggNDArrayShapeRuleSound⟩

def aggNDArrayLayoutRule :
    Rule [.privAggNDArray] (.pub AggNDArrayLayout) where
  impl := aggNDArrayLayoutImpl
  sound := ⟨aggNDArrayLayoutRuleSound⟩

def aggNDArrayDomainRule :
    Rule [.privAggNDArray] (.pub (List NDArrayDomain)) where
  impl := aggNDArrayDomainImpl
  sound := ⟨aggNDArrayDomainRuleSound⟩

def aggNDArrayBoundRule :
    Rule [.privAggNDArray] (.pub (List AggBound)) where
  impl := aggNDArrayBoundImpl
  sound := ⟨aggNDArrayBoundRuleSound⟩

def reshapeInt64AggNDArrayRule :
    Rule [.privAggNDArray, .pub (List Nat)] .privAggNDArray where
  impl := reshapeInt64AggNDArrayImpl
  sound := ⟨reshapeInt64AggNDArrayRuleSound⟩

def subScaledPublicAggNDArrayRule :
    Rule [.privAggNDArray, .pub (List ℤ), .pub ℕ, .pub ℕ]
      .privAggNDArray where
  impl := subScaledPublicAggNDArrayImpl
  sound := ⟨subScaledPublicAggNDArrayRuleSound⟩

def l1NormInt64AggNDArrayRule :
    Rule [.privAggNDArray] .privFloat where
  impl := l1NormInt64AggNDArrayImpl
  sound := ⟨l1NormInt64AggNDArrayRuleSound⟩

/-- Reverse zero-bound bridge: extract a public raw float64 NDArray
    from a zero-bound `PrivAggNDArray`. Used by
    `PrivAggNDArray.__getitem__` before invoking the public-table
    gather. -/
def zeroBoundAggNDArrayToPublicFloat64NDArrayRule :
    Rule [.privAggNDArray] (.pub (RawNDArray Float)) where
  impl := zeroBoundAggNDArrayToPublicFloat64NDArrayImpl
  sound := ⟨zeroBoundAggNDArrayToPublicFloat64NDArrayRuleSound⟩

/-- Verified Int64→Float64 descale rule for `PrivAggNDArray`.
    Composes with `sumRowsL1NDArrayRule`/`sumRowsL2NDArrayRule` to form the
    Float `sum(axis=0)` hourglass: `quantize → int sum → descale`. -/
def descaleInt64ToFloat64AggNDArrayRule :
    Rule [.privAggNDArray, .pub Int] .privAggNDArray where
  impl := descaleInt64ToFloat64AggNDArrayImpl
  sound := ⟨descaleInt64ToFloat64AggNDArrayRuleSound⟩

/-- Generic lift: public raw float64 NDArray → zero-bound
    `PrivAggNDArray`. -/
def publicFloat64NDArrayToZeroBoundAggNDArrayRule :
    Rule [.pub (RawNDArray Float)] .privAggNDArray where
  impl := publicFloat64NDArrayToZeroBoundAggNDArrayImpl
  sound := ⟨publicFloat64NDArrayToZeroBoundAggNDArrayRuleSound⟩

end PrivJail
