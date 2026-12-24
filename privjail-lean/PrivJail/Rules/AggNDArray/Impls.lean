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
import PrivJail.RuleHelpers.NDArray.Impls

namespace PrivJail

/-! ### Public aggregate-NDArray metadata getters

Aggregate NDArrays are non-record outputs. Their shape/layout/domain/bound
metadata is part of `PrivAggNDArray.ControlRel`, so these getters can be
exposed through egrpc without reading private values.
-/

@[reducible] def aggNDArrayShapeImpl :
    RuleImpl [.privAggNDArray] (.pub (List Nat)) :=
  fun env c => (.ok (env.lookup .here).shape, c)

@[reducible] def aggNDArrayLayoutImpl :
    RuleImpl [.privAggNDArray] (.pub AggNDArrayLayout) :=
  fun env c => (.ok (env.lookup .here).layout, c)

@[reducible] def aggNDArrayDomainImpl :
    RuleImpl [.privAggNDArray] (.pub (List NDArrayDomain)) :=
  fun env c => (.ok (env.lookup .here).domain, c)

@[reducible] def aggNDArrayBoundImpl :
    RuleImpl [.privAggNDArray] (.pub (List AggBound)) :=
  fun env c => (.ok (env.lookup .here).bound, c)

/-! ### Aggregate int64 reshape

Aggregate `flatten()` is just `reshape([shape.prod])`.  The verified
operation is the generic int64 aggregate reshape: it changes only public
shape metadata and lowers to numpy's `reshape` boundary on the raw buffer.
-/

@[reducible, python_unfold]
def reshapeInt64AggNDArrayImpl :
    RuleImpl [.privAggNDArray, .pub (List Nat)] .privAggNDArray := fun env c =>
  let v : PrivAggNDArray := env.lookup .here
  let newShape : List Nat := env.lookup (.there .here)
  if _h_size : newShape.natProd = v.shape.natProd then
    match v.layout with
    | .flat =>
        match v.domain with
        | [.int64 linf? l1? l2?] =>
            match v.bound with
            | [b] =>
                (.ok {
                  value := v.value.reshapeTo newShape,
                  shape := newShape,
                  layout := .flat,
                  domain := [.int64 linf? l1? l2?],
                  bound := [b] }, c)
            | _ =>
                (.error (.domainMismatch
                  (some "reshape requires a flat int64 aggregate")), c)
        | _ =>
            (.error (.domainMismatch
              (some "reshape requires a flat int64 aggregate")), c)
  else
    (.error .shapeMismatch, c)

/-! ### Aggregate int64 residual against a public vector

This is the verified `x - public_estimate` endpoint for AIM-style
workloads.  The Python wrapper quantizes the public vector to the same
integer lattice as the private aggregate.  The rule subtracts it as a
public translation and records the scaled L1 sensitivity as a dyadic
aggregate bound; `np.linalg.norm(..., 1)` can then consume the result via
the ordinary aggregate L1-norm rule below.
-/

@[reducible, python_unfold]
def intListAbsLe (E : Nat) (xs : List ℤ) : Bool :=
  xs.all (fun x => decide (x.natAbs ≤ E))

@[reducible, python_unfold]
def subScaledPublicAggNDArrayImpl :
    RuleImpl [.privAggNDArray, .pub (List ℤ), .pub ℕ, .pub ℕ]
      .privAggNDArray := fun env c =>
  let v : PrivAggNDArray := env.lookup .here
  let estimate : List ℤ := env.lookup (.there .here)
  let k : ℕ := env.lookup (.there (.there .here))
  let E : ℕ := env.lookup (.there (.there (.there .here)))
  if estimate.length == v.shape.natProd then
    if intListAbsLe E estimate then
      match v.layout with
      | .flat =>
          match v.domain with
          | (.int64 (some C) _ _) :: _ =>
              match v.bound with
              | b :: _ =>
                  match b.l1 with
                  | some (.nat B) =>
                      if k ≤ 62 then
                        if (2 ^ k) * C + E ≤ Int64.maxValue.toInt.natAbs then
                          (.ok {
                            value := .int64
                              (RawNDArray.subScaledInt64Public
                                v.value.toInt64 k estimate),
                            shape := v.shape,
                            layout := .flat,
                            domain := [.int64 none none none],
                            bound := [{
                              l0 := none,
                              l1 := some (.dyadic ((2 ^ k) * B) k),
                              linf := none,
                              l2 := none
                            }] }, c)
                        else
                          (.error (.valueError
                            (some "public residual scaling may overflow Int64")), c)
                      else
                        (.error (.valueError
                          (some "public residual scale exponent exceeds native Int64")), c)
                  | _ => (.error .domainUnbounded, c)
              | _ => (.error .domainMismatch, c)
          | (.int64 none _ _) :: _ =>
              (.error (.domainUnbounded
                (some "public residual requires an int64 linf domain bound")), c)
          | _ :: _ => (.error .domainMismatch, c)
          | _ => (.error .shapeMismatch, c)
    else
      (.error (.valueError
        (some "public residual estimate exceeds declared public bound")), c)
  else
    (.error .shapeMismatch, c)

/-! ### Aggregate int64 vector L1 norm

This is the verified `np.linalg.norm(x, 1)` endpoint for int64 aggregate
vectors, including fixed-point residual vectors whose L1 bound is stored
as `AggBoundScalar.dyadic n k`.
-/

@[reducible, python_unfold]
def l1NormInt64AggNDArrayImpl :
    RuleImpl [.privAggNDArray] .privFloat := fun env c =>
  let v : PrivAggNDArray := env.lookup .here
  match v.layout with
  | .flat =>
      match v.domain with
      | (.int64 _ _ _) :: _ =>
          match v.bound with
          | b :: _ =>
              match b.l1 with
              | some (.nat B) =>
                  (.ok {
                    valueInt := NDArrayScalarPrim.l1NormInt64Exact v.value.toInt64
                    k := 0
                    boundInt := B }, c)
              | some (.dyadic B k) =>
                  (.ok {
                    valueInt := NDArrayScalarPrim.l1NormInt64Exact v.value.toInt64
                    k := k
                    boundInt := B }, c)
              | _ => (.error .domainUnbounded, c)
          | _ => (.error .domainMismatch, c)
      | _ :: _ => (.error .domainMismatch, c)
      | _ => (.error .shapeMismatch, c)

/-! ### Reverse zero-bound→public bridge.

    `zeroBoundAggNDArrayToPublicFloat64NDArrayRule` converts a zero-bound `.float64`
    `PrivAggNDArray` back to a public raw float64 NDArray.
    `gatherNDArrayRule` consumes
    `.pub (RawNDArray Float)`, so `PrivAggNDArray.__getitem__` calls
    this bridge before invoking gather.

    Soundness uses the strengthened `PrivAggNDArray.ControlRel`'s
    `IsZeroBound v → v.value = v'.value` clause: when the runtime
    guard `IsZeroBound` passes, the output `.pub` requires raw value
    equality across runs, which is exactly what the clause provides. -/
@[python_unfold]
def zeroBoundAggNDArrayToPublicFloat64NDArrayImpl :
    RuleImpl [.privAggNDArray] (.pub (RawNDArray Float)) := fun env c =>
  let v : PrivAggNDArray := env.lookup .here
  if v.isZeroBoundBool then
    match v.domain with
    | [.float64 _ _ _ _] => (.ok v.value.toFloat64, c)
    | _ => (.error .domainMismatch, c)
  else (.error .domainMismatch, c)

/-! ### Verified Int64→Float64 descale.

    `descaleInt64ToFloat64AggNDArrayRule` takes an `.int64`-typed
    `PrivAggNDArray` (typically produced by `sumRowsL1NDArrayRule` /
    `sumRowsL2NDArrayRule` after a `quantizeFloatToInt64` cast) together
    with a public quantize scale `k : ℕ`, and emits the same aggregate
    descaled to `.float64`.

    Output bound shape: only `l1` and `l2` are forwarded as
    `.float64 (descaleNatBound n k)`; `l0` and `linf` are dropped to
    `none`. This makes the output never `IsZeroBound`, so the
    `ControlRel.zb` clause is vacuous. -/

-- `AggBoundScalar.descaleNatToFloat64`, `AggBound.descaleToFloat64`,
-- and their inversion lemmas (`_l0_none`, `_l{1,2}_match`) live in
-- `PrivJail/AggBound.lean`: they are aggregate-bound semantics, not
-- NDArray rule-local concepts.

/-- Extract the int64 Linf bound from a PrivAggNDArray's domain, if
    it is `.flat` with head `.int64 (some C) _ _` and `C ≤ 2^53`.
    Returns `none` if the domain is missing the bound or it exceeds
    the binary64 exact-cast threshold. -/
@[reducible, python_unfold]
def descaleDomainLinfOk (domain : List NDArrayDomain) : Option Nat :=
  match domain with
  | (NDArrayDomain.int64 (some linfC) _ _) :: _ =>
      if linfC ≤ exactBinary64IntBound then some linfC else none
  | _ => none

@[reducible, python_unfold]
def descaleInt64ToFloat64AggNDArrayImpl :
    RuleImpl [.privAggNDArray, .pub Int] .privAggNDArray := fun env c =>
  let v : PrivAggNDArray := env.lookup .here
  let kI : Int := env.lookup (.there .here)
  -- Python passes `k` as an Int-facing public value; reject negative
  -- scales before converting to ℕ.
  if 0 ≤ kI then
    let k : ℕ := kI.toNat
    -- The input aggregate's domain must expose an int64 Linf bound
    -- `C ≤ 2^53`. Combined with DomainValid, this guarantees every
    -- cell casts to Float exactly. ControlRel preserves the domain,
    -- so the guard is metadata-derived and agrees across env/env'.
    match v.domain with
    | .int64 _ _ _ :: _ =>
      match descaleDomainLinfOk v.domain with
      | some _ =>
        if k ≤ descaleScaleMax then
          match v.bound with
          | b :: _ =>
            match AggBound.descaleToFloat64 b k with
            | .ok bDescaled =>
              (.ok {
                value := .float64
                  (RawNDArray.descaleInt64ToFloat64 v.value.toInt64 k)
                shape := v.shape
                layout := .flat
                domain := [NDArrayDomain.float64 false none none none]
                bound := [bDescaled] }, c)
            | .error e => (.error e, c)
          | [] => (.error .shapeMismatch, c)
        else
          (.error (.domainUnbounded
            (some "descale: scale k > 52 exceeds binary64 exact-scaling budget")), c)
      | none =>
          (.error (.domainUnbounded
            (some "descale: domain lacks .int64 Linf bound ≤ 2^53")), c)
    | _ => (.error .domainMismatch, c)
  else
    (.error (.domainUnbounded
      (some "descale: scale k must be non-negative")), c)


/-! ### Generic public→zero-bound NDArray lift.

    `publicFloat64NDArrayToZeroBoundAggNDArrayRule` takes a public raw float64
    NDArray (`.pub (RawNDArray Float)`) and produces a zero-bound
    `PrivAggNDArray`. `pnp.eye(K)` is implemented as public
    `np.eye(K)` followed by this lift, so no eye-specific verified
    rule is needed.

    Runtime validity is guarded by `RawNDArray.validBool` (raw-layer
    bridge — see `RawNDArray.lean`). The Python extraction renders
    `validBool` against numpy's `.size` / `.shape` attributes
    (`np.asarray(_).size == math.prod(np.asarray(_).shape)`), which
    avoids the memoryview issue with numpy `.data`. The Lean proof
    uses `RawNDArray.validBool_eq_true_iff` to recover the
    `RawNDArray.Valid` invariant. -/
@[python_unfold]
def publicFloat64NDArrayToZeroBoundAggNDArrayImpl :
    RuleImpl [.pub (RawNDArray Float)] .privAggNDArray := fun env c =>
  let raw : RawNDArray Float := env.lookup .here
  if raw.validBool then
    (.ok {
      value := .float64 raw
      shape := raw.shape
      layout := .flat
      domain := [NDArrayDomain.float64 false none none none]
      bound := [AggBound.uniform 0] }, c)
  else (.error .shapeMismatch, c)

end PrivJail
