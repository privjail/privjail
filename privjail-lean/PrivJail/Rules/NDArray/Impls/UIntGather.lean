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

import PrivJail.RuleInterface
import PrivJail.Raw.Numpy
import PrivJail.Rules.NDArray.Impls.ValueOps

namespace PrivJail

/-! Executable uint64 clipping and public-table gather implementations. -/

-- `RawNDArray.clipUInt64_cell_bound` lives in `Derived.lean`.

@[python_unfold]
def clipUInt64NDArrayImpl :
    RuleImpl [.privNDArray, .pub ℕ] .privNDArray := fun env c =>
  let arr : PrivNDArray := env.lookup .here
  let K : ℕ := env.lookup (.there .here)
  match arr.value with
  | .uint64 raw =>
    if K ≤ 2 ^ 64 then
      (.ok {
        storage := .plain (.uint64 (RawNDArray.clipUInt64 raw K))
        pshape := arr.pshape
        align := arr.align
        bound := arr.bound
        domain := .uint64 (some (K - 1))
        maxRecords := arr.maxRecords },
       c)
    else
      (.error .valueError, c)
  | _ => (.error .domainMismatch, c)

/-! ### `clipUInt64WithIntBoundsNDArrayRule`: Int-facing wrapper.

    Python's `arr.clip(lo, hi)` on uint64 label arrays uses signed Python
    `int`. The verified subset is `lo = 0 ∧ hi ≥ 0`; under that guard we
    derive `K = hi.toNat + 1` and perform the same `RawNDArray.clipUInt64`
    operation as the Nat-indexed inner rule. Single Python-facing rule —
    no intermediate `.pub ℕ` exposed through `Program` composition, since
    the conversion has no privacy/metadata semantics. -/

@[python_unfold]
def clipUInt64WithIntBoundsNDArrayImpl :
    RuleImpl [.privNDArray, .pub ℤ, .pub ℤ] .privNDArray := fun env c =>
  let arr : PrivNDArray := env.lookup .here
  let lo : ℤ := env.lookup (.there .here)
  let hi : ℤ := env.lookup (.there (.there .here))
  if lo = 0 ∧ 0 ≤ hi then
    let K : ℕ := hi.toNat + 1
    if K ≤ 2 ^ 64 then
      match arr.domain with
      | .uint64 _ =>
        (.ok {
          storage := .plain (arr.value.clipUInt64 K)
          pshape := arr.pshape
          align := arr.align
          bound := arr.bound
          domain := .uint64 (some (K - 1))
          maxRecords := arr.maxRecords },
         c)
      | .int64 _ _ _ => (.error .domainMismatch, c)
      | .float64 _ _ _ _ => (.error .domainMismatch, c)
    else
      (.error .valueError, c)
  else
    (.error .valueError, c)

@[python_unfold]
def gatherPublicFloat64NDArrayImpl :
    RuleImpl [.pub (RawNDArray Float), .privNDArray] .privNDArray := fun env c =>
  let raw_table : RawNDArray Float := env.lookup .here
  let labels : PrivNDArray := env.lookup (.there .here)
  if raw_table.validBool then
    match raw_table.shape, labels.pshape with
    | [_K_rt, D], [.record] =>
      match labels.domain with
      | .uint64 (some Bmax) =>
        if Bmax + 1 ≤ _K_rt then
          (.ok {
            storage := .plain (labels.value.gatherRowsFloat raw_table D)
            pshape := [.record, .fixed D]
            align := labels.align
            bound := labels.bound
            domain := .float64 false none none none
            maxRecords := labels.maxRecords },
           c)
        else (.error .domainMismatch, c)
      | _ => (.error .domainMismatch, c)
    | _, _ => (.error .domainMismatch, c)
  else (.error .domainMismatch, c)


end PrivJail
