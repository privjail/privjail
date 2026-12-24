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

import PrivJail.PrivTerm
import PrivJail.Metric.UserBatch

/-!
  Closed PrivJail type universe.

  `CoreTy` enumerates all tracked value types and maps them to concrete
  Lean types via `.denote`.
  `DBSpec` enumerates input database specifications, with raw payloads
  in `.RawInput` and proof-carrying valid inputs in `.Input`.
-/

namespace PrivJail

/-! ### Core type universe -/

inductive CoreTy : Type 1 where
  | privNat
  | privInt
  | privFloat
  | privDimInt
  | privNDArray
  | privSeries
  | privDataFrame
  | privAggNDArray
  | privAggSeries
  | privAggDataFrame
  | pub (α : Type)
  | pair (a b : CoreTy)
  | list (a : CoreTy)

@[reducible] def CoreTy.denote : CoreTy → Type
  | .privNat => PrivNat
  | .privInt => PrivInt
  | .privFloat => PrivFloat
  | .privDimInt => PrivDimInt
  | .privNDArray => PrivNDArray
  | .privSeries => PrivSeries
  | .privDataFrame => PrivDataFrame
  | .privAggNDArray => PrivAggNDArray
  | .privAggSeries => PrivAggSeries
  | .privAggDataFrame => PrivAggDataFrame
  | .pub α => α
  | .pair a b => a.denote × b.denote
  | .list a => List a.denote

def CoreTy.plain : CoreTy → Type
  | .privNat => ℕ
  | .privInt => ℤ
  | .privFloat => Rat
  | .privDimInt => ℤ
  | .privNDArray => RawNDArrayValue
  | .privSeries => RawSeries
  | .privDataFrame => RawDataFrame
  | .privAggNDArray => RawNDArrayValue
  | .privAggSeries => RawSeries
  | .privAggDataFrame => RawDataFrame
  | .pub α => α
  | .pair a b => a.plain × b.plain
  | .list a => List a.plain

def CoreTy.erase : {ty : CoreTy} → CoreTy.denote ty → CoreTy.plain ty
  | .privNat, v => v.value
  | .privInt, v => v.value
  | .privFloat, v => v.valueRat
  | .privDimInt, v => v.base.value
  | .privNDArray, v => v.value
  | .privSeries, v => v.value
  | .privDataFrame, v => v.value
  | .privAggNDArray, v => v.value
  | .privAggSeries, v => v.value
  | .privAggDataFrame, v => v.value
  | .pub _, v => v
  | .pair _ _, v => (CoreTy.erase v.1, CoreTy.erase v.2)
  | .list _, v => v.map CoreTy.erase

inductive DBSpec : Type 1 where
  | ndArray (κ : NDArrayDType) (pshape : PrivShape) (maxRecords : Option ℕ)
  | dataFrame (unit : DFPrivacyUnit) (columns : List String) (schema : ProdDomain)
      (maxRecords : Option ℕ)

/-! ### DB specification: raw input + validity predicate + proof-carrying input

`DBSpec.Input` is a Subtype that bundles a raw DB value with a proof of
its validity. This means `IsBounded ∀ D₁ D₂ : db.Input`
automatically gives `D₁.valid` / `D₂.valid` to universal-D proofs, so
schema / shape / `maxRecords` constraints can be used inside rules'
universal soundness arguments (the basis for restoring Int64 L1 witnesses
in `valueCountsSeriesRule`, etc.). -/

/-- Raw DB type before adding the validity proof. -/
def DBSpec.RawInput : DBSpec → Type
  | .ndArray κ _ _ => RawNDArray κ.denote
  | .dataFrame _ _ _ _ => RawDataFrame

/-- Validity predicate on raw DB inputs. Requires `Valid` (buffer length
    = shape product) for ndarrays; requires the DataFrame's rows to
    satisfy the declared schema.

    DataFrame `.user key (some k)` is rejected at the DB-input layer:
    the universal-D `userBoundedBatch` clause in `PrivRel`/`BoundRel`
    can only be established constructively by `headByUserDataFrameRule`, never
    from a raw DB whose rows-list is unconstrained at "all other DB"
    inputs. Programs that want per-user max-frequency must call
    `headByUserDataFrameRule` explicitly on a `.user key none` (or `.row`) DB. -/
@[reducible] def DBSpec.ValidInput : (db : DBSpec) → db.RawInput → Prop
  | .ndArray _ ps maxRecords, D =>
      D.Valid ∧ shapeValid ps D.shape ∧ hasOneRecordAxis ps ∧
      recordsCappedBy maxRecords (D.recordsAlongBottom ps)
  | .dataFrame unit columns schema maxRecords, D =>
      ProdDomain.checkDataFrame schema D ∧ schema.length = columns.length ∧
      D.columns = columns ∧
      recordsCappedBy maxRecords D.rows ∧
      (match unit with
       | .row => True
       | .user _ none => True
       | .user _ (some _) => False) ∧
      -- Float cells of the loaded frame are finite. Enforced
      -- operationally by `loadDB`'s runtime `np.isfinite` check on
      -- float columns.
      (∀ row ∈ D.rows, ∀ cell ∈ row, RawValue.FiniteCell cell) ∧
      RawDataFrame.IndexValid D

/-- Proof-carrying valid input. Subtype gives Lean proof-irrelevance for
    the `valid` component out of the box. -/
def DBSpec.Input (db : DBSpec) : Type :=
  { D : db.RawInput // db.ValidInput D }

namespace DBSpec.Input

/-- Raw value of a valid input. -/
@[reducible] def value {db : DBSpec} (D : db.Input) : db.RawInput := D.val

/-- Validity proof of a valid input. -/
theorem valid {db : DBSpec} (D : db.Input) :
    db.ValidInput D.value := D.property

/-- Construct a valid input from raw data and an explicit validity proof. -/
@[reducible] def mk {db : DBSpec} (D : db.RawInput) (h : db.ValidInput D) :
    db.Input := ⟨D, h⟩

/-- Sugar: build a valid input with `by decide` (or supplied proof) when
    `ValidInput` is decidable. Intended for examples / smoke tests.
    Library proofs should use `mk` with an explicit witness. -/
@[reducible] def mk! {db : DBSpec} (D : db.RawInput)
    [Decidable (db.ValidInput D)] (h : db.ValidInput D := by decide) :
    db.Input := ⟨D, h⟩

end DBSpec.Input

noncomputable def DBSpec.metric : (db : DBSpec) → Metric db.Input
  | .ndArray _ ps _ => {
      dist := fun a b => Metric.lcs.dist (a.value.recordsAlongBottom ps) (b.value.recordsAlongBottom ps)
      dist_self := fun a => Metric.lcs.dist_self (a.value.recordsAlongBottom ps)
      dist_symm := fun a b => Metric.lcs.dist_symm (a.value.recordsAlongBottom ps) (b.value.recordsAlongBottom ps)
      dist_triangle := fun a b c =>
        Metric.lcs.dist_triangle (a.value.recordsAlongBottom ps) (b.value.recordsAlongBottom ps) (c.value.recordsAlongBottom ps) }
  | .dataFrame .row _ _ _ => {
      dist := fun a b => Metric.lcs.dist a.value.rows b.value.rows
      dist_self := fun a => Metric.lcs.dist_self a.value.rows
      dist_symm := fun a b => Metric.lcs.dist_symm a.value.rows b.value.rows
      dist_triangle := fun a b c => Metric.lcs.dist_triangle a.value.rows b.value.rows c.value.rows }
  | .dataFrame (.user key _) _ _ _ =>
      let lifted := Metric.userBatch key
      { dist := fun a b => lifted.dist a.value b.value
        dist_self := fun a => lifted.dist_self a.value
        dist_symm := fun a b => lifted.dist_symm a.value b.value
        dist_triangle := fun a b c => lifted.dist_triangle a.value b.value c.value }

def DBSpec.initTy : DBSpec → CoreTy
  | .ndArray _ _ _ => .privNDArray
  | .dataFrame _ _ _ _ => .privDataFrame

/-- Wrap a raw `RawNDArray κ.denote` value into the dtype-tagged
    `RawNDArrayValue` runtime payload. -/
def DBSpec.wrapNDArrayValue : (κ : NDArrayDType) → RawNDArray κ.denote → RawNDArrayValue
  | .int64, x => .int64 x
  | .float64, x => .float64 x
  | .uint64, x => .uint64 x

/-- Initial term-value for the database: takes the valid DB input plus
    the starting counter and returns a tagged term value with
    `align = c`, plus the next counter `c + 1`. Uses `D.value` to
    access the raw data; the validity proof is preserved separately
    via `D.valid`. -/
def DBSpec.initValue : (db : DBSpec) → db.Input → ℕ →
    CoreTy.denote db.initTy × ℕ
  | .ndArray κ ps maxRecords, D, c =>
      ({ storage := .plain (DBSpec.wrapNDArrayValue κ D.value),
         pshape := ps, align := c, bound := 1, domain := NDArrayDomain.top κ,
         maxRecords := maxRecords }, c + 1)
  | .dataFrame unit _columns schema maxRecords, D, c =>
      ({ value := D.value, domain := schema, unit := unit,
         maxRecords := maxRecords, align := c, bound := 1 }, c + 1)

end PrivJail
