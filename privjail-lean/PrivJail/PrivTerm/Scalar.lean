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

import PrivJail.Metric
import PrivJail.PrivTerm.Common

/-! # Private scalar terms -/

namespace PrivJail

/-- Nonnegative privacy-tracked scalar: natural value plus sensitivity bound. -/
@[python_private_fields "value" "bound"]
structure PrivNat where
  value : ℕ
  bound : ℕ

attribute [python_ctor "PrivInt" "value" "bound"] PrivNat.mk

/-- Signed privacy-tracked scalar: integer value plus sensitivity bound.
    Its extracted Python runtime class is also reused for the Lean-only
    `PrivNat` term. -/
@[python_private_fields "value" "bound"]
structure PrivInt where
  value : ℤ
  bound : ℕ

/-- Fixed-point private scalar backed by an integer witness, a public
    dyadic scale, and an integer sensitivity bound at that scale. -/
@[python_private_fields "valueInt" "k" "boundInt"]
structure PrivFloat where
  valueInt : ℤ
  k : ℕ
  boundInt : ℕ

/-- Dimension-valued refinement of `PrivInt`, tied to a source alignment
    and a public reshape scale. -/
@[python_private_fields "base" "align" "scale"]
structure PrivDimInt where
  base : PrivInt
  align : Nat
  scale : Nat

/-! ### Scalar semantics -/

/-- DB-independent leaf-level output bound for `PrivNat`. -/
@[reducible] def PrivNat.OutputBounded (v v' : PrivNat) : Prop :=
  Metric.nat.dist v.value v'.value ≤ v.bound

/-- DB-free observed bound relation for `PrivNat`. -/
@[reducible] def PrivNat.BoundRel (v v' : PrivNat) : Prop :=
  v.bound = v'.bound ∧ Metric.nat.dist v.value v'.value ≤ v.bound

/-- DB-independent leaf-level output bound for `PrivInt`. -/
@[reducible] def PrivInt.OutputBounded (v v' : PrivInt) : Prop :=
  Metric.int.dist v.value v'.value ≤ v.bound

/-- DB-free observed bound relation for `PrivInt`. -/
@[reducible] def PrivInt.BoundRel (v v' : PrivInt) : Prop :=
  v.bound = v'.bound ∧ Metric.int.dist v.value v'.value ≤ v.bound

/-- Semantic float value as an exact rational, useful for specs and
documentation. Runtime Python exposes this as an ordinary `float`. -/
@[reducible] def PrivFloat.valueRat (v : PrivFloat) : Rat :=
  (v.valueInt : Rat) / ((2 ^ v.k : ℕ) : Rat)

/-- Semantic sensitivity as an exact rational. -/
@[reducible] def PrivFloat.boundRat (v : PrivFloat) : Rat :=
  (v.boundInt : Rat) / ((2 ^ v.k : ℕ) : Rat)

/-- DB-independent leaf-level output bound for `PrivFloat`. -/
@[reducible] def PrivFloat.OutputBounded (v v' : PrivFloat) : Prop :=
  v.k = v'.k ∧ Metric.int.dist v.valueInt v'.valueInt ≤ v.boundInt

/-- DB-free observed bound relation for `PrivFloat`. -/
@[reducible] def PrivFloat.BoundRel (v v' : PrivFloat) : Prop :=
  v.k = v'.k ∧ v.boundInt = v'.boundInt ∧
    Metric.int.dist v.valueInt v'.valueInt ≤ v.boundInt

/-- Forget the dim metadata, projecting to the underlying `PrivInt`. -/
@[reducible] def PrivDimInt.toPrivInt (v : PrivDimInt) : PrivInt := v.base

/-- DB-free observed bound relation for `PrivDimInt`: bases agree on
    `PrivInt.BoundRel` and the public `align` / `scale` fields are
    bit-identical (they are public scalar metadata). -/
@[reducible] def PrivDimInt.BoundRel (v v' : PrivDimInt) : Prop :=
  PrivInt.BoundRel v.base v'.base ∧ v.align = v'.align ∧ v.scale = v'.scale

end PrivJail
