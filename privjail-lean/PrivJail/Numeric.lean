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

import Mathlib.Data.Nat.Sqrt

/-!
Backend-independent scalar and list arithmetic shared by raw models and rule
proofs. Python lowering metadata is registered separately under
`PrivJail.Extractor.Python`.
-/

namespace PrivJail

namespace ScalarPrim

/-- Exact IEEE-754 bit projection. -/
def floatBitsExact (f : Float) : UInt64 := f.toBits

/-- Scalar binary64 ceiling. -/
def floatCeil (f : Float) : Float := Float.ceil f

/-- Scalar binary64 absolute value. -/
def floatAbs (f : Float) : Float := Float.abs f

/-- Scalar binary64 sign negation. -/
def floatNeg (f : Float) : Float := -f

/-- Truncate an admitted finite binary64 value to signed int64. -/
def floatToInt64 (f : Float) : Int64 := f.toInt64

/-- Exact bit length of a natural number. -/
def natBitLength (m : Nat) : Nat := if m = 0 then 0 else Nat.log2 m + 1

/-- Convert a natural number to binary64. -/
def natToFloat (n : Nat) : Float := n.toFloat

/-- Binary64 power-of-two factor `2^-k`. -/
def pow2NegNat (k : Nat) : Float :=
  Float.ofBinaryScientific 1 (-(k : Int))

/-- Exact floor square root of a natural number. -/
def natIsqrt (n : Nat) : Nat := n.sqrt

/-- Square root on its admitted nonnegative input domain. -/
def sqrtFloat (x : Float) : Float := Float.sqrt x

theorem floatBitsExact_eq (f : Float) : floatBitsExact f = f.toBits := rfl
theorem floatCeil_eq (f : Float) : floatCeil f = Float.ceil f := rfl
theorem floatAbs_eq (f : Float) : floatAbs f = Float.abs f := rfl
theorem floatNeg_eq (f : Float) : floatNeg f = -f := rfl
theorem floatToInt64_eq (f : Float) : floatToInt64 f = f.toInt64 := rfl
theorem natBitLength_eq (m : Nat) :
    natBitLength m = if m = 0 then 0 else Nat.log2 m + 1 := rfl
theorem natToFloat_eq (n : Nat) : natToFloat n = n.toFloat := rfl
theorem pow2NegNat_eq (k : Nat) :
    pow2NegNat k = Float.ofBinaryScientific 1 (-(k : Int)) := rfl
theorem natIsqrt_eq (n : Nat) : natIsqrt n = n.sqrt := rfl
theorem sqrtFloat_eq (x : Float) : sqrtFloat x = Float.sqrt x := rfl

end ScalarPrim

end PrivJail

namespace ListIntL1

/-- Total maximum of an integer list, with zero as the empty value. -/
def max0 : List Int → Int
  | [] => 0
  | x :: xs => max x (max0 xs)

end ListIntL1

/-- Stable bucketization by a public target order. -/
def bucketBy {α κ : Type*} [DecidableEq κ]
    (targets : List κ) (key : α → κ) (xs : List α) : List α :=
  targets.flatMap (fun target => xs.filter (fun x => decide (key x = target)))

/-- Number of occurrences of a category in a list. -/
def catCount {α : Type*} [DecidableEq α] (cat : α) (xs : List α) : Nat :=
  (xs.filter (fun x => decide (x = cat))).length

/-- Histogram in the public category order. -/
def catHist {α : Type*} [DecidableEq α] (cats : List α) (xs : List α) : List Nat :=
  cats.map (fun cat => catCount cat xs)

/-- Native int64 view of `catHist`. -/
def catHistInt64 {α : Type*} [DecidableEq α]
    (cats : List α) (xs : List α) : List Int64 :=
  (catHist cats xs).map Int64.ofNat

/-- Product of natural dimensions, including the empty product one. -/
def List.natProd : List Nat → Nat
  | [] => 1
  | n :: ns => n * ns.natProd

theorem List.natProd_cons (n : Nat) (ns : List Nat) :
    (n :: ns).natProd = n * ns.natProd := rfl

theorem List.natProd_append : ∀ (a b : List Nat),
    (a ++ b).natProd = a.natProd * b.natProd
  | [], b => by simp [List.natProd]
  | x :: xs, b => by
      simp [List.cons_append, List.natProd_cons, List.natProd_append xs b,
        Nat.mul_assoc]
