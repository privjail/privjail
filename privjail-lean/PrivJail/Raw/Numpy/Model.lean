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

import PrivJail.Raw.Numpy.Basic

/-!
  Low-level list-model workers for raw ndarray boundaries. These definitions
  contain no Python extraction annotations and no operation soundness proofs.
  `Primitive.lean` imports this module to state the Lean semantics of atomic
  NumPy boundaries; `Derived.lean` and `Proofs.lean` build on the same model.
-/

namespace PrivJail

/-! ### Dtype-tagged value models -/

@[reducible] def RawNDArrayValue.reshapeModel (newShape : List Nat) :
    RawNDArrayValue → RawNDArrayValue
  | .float64 raw => .float64 ⟨newShape, raw.data⟩
  | .int64 raw => .int64 ⟨newShape, raw.data⟩
  | .uint64 raw => .uint64 ⟨newShape, raw.data⟩

@[reducible] def RawNDArrayValue.toInt64Model : RawNDArrayValue → RawNDArray Int64
  | .int64 x => x
  | .float64 _ => ⟨[], []⟩
  | .uint64 _ => ⟨[], []⟩

@[reducible] def RawNDArrayValue.toFloat64Model : RawNDArrayValue → RawNDArray Float
  | .float64 x => x
  | .int64 _ => ⟨[], []⟩
  | .uint64 _ => ⟨[], []⟩

@[reducible] def RawNDArrayValue.toUInt64Model : RawNDArrayValue → RawNDArray UInt64
  | .uint64 x => x
  | .int64 _ => ⟨[], []⟩
  | .float64 _ => ⟨[], []⟩

/-- Option projection used by dtype-dispatched verified rules. -/
def RawNDArrayValue.asInt64? : RawNDArrayValue → Option (RawNDArray Int64)
  | .int64 raw => some raw
  | .float64 _ => none
  | .uint64 _ => none

@[reducible] def RawNDArrayValue.rankAtLeast2Model : RawNDArrayValue → Bool
  | .int64 r => decide (2 ≤ r.shape.length)
  | .float64 r => decide (2 ≤ r.shape.length)
  | .uint64 r => decide (2 ≤ r.shape.length)

/-! ### Fixed-width integer proof view -/

/-- Mathematical view of a fixed-width int array. Executable paths stay on
    native int64 primitives and prove that their admitted envelopes agree with
    this pointwise `Int64.toInt` model. -/
@[reducible]
def RawNDArray.intView (x : RawNDArray Int64) : RawNDArray Int :=
  x.map Int64.toInt

/-- Total mathematical-int view; non-int64 arms are proof-only zero views. -/
def RawNDArrayValue.intView : RawNDArrayValue → RawNDArray Int
  | .int64 raw => raw.intView
  | .float64 raw => ⟨raw.shape, raw.data.map (fun _ => (0 : Int))⟩
  | .uint64 raw => ⟨raw.shape, raw.data.map (fun _ => (0 : Int))⟩

/-! ### Histogram model workers -/

def RawNDArray.histogramBinIndexInt64Aux
    (x : Int) (lo : Int) : List Int → Nat → Option Nat
  | [], _ => none
  | hi :: rest, i =>
      if lo ≤ x && (x < hi || (rest.isEmpty && x = hi)) then
        some i
      else
        RawNDArray.histogramBinIndexInt64Aux x hi rest (i + 1)

def RawNDArray.histogramBinIndexInt64 (edges : List Int) (x : Int64) :
    Option Nat :=
  match edges with
  | lo :: hi :: rest =>
      RawNDArray.histogramBinIndexInt64Aux x.toInt lo (hi :: rest) 0
  | _ => none

def RawNDArray.histogramDDKeyInt64 (edges : List (List Int))
    (row : RawNDArray Int64) : Option Nat :=
  let binsShape := edges.map (fun e => e.length - 1)
  let strides := PrivJail.strides binsShape
  let idxs := edges.zipWith RawNDArray.histogramBinIndexInt64 row.data
  if idxs.all Option.isSome then
    some (flatIndex (idxs.map (fun x => x.getD 0)) strides)
  else
    none

/-! ### Row model workers -/

/-- Pure list model shared by ndarray-to-scalar max interop and row reductions. -/
@[reducible]
def RawNDArray.maxFloatCellsModel (x : RawNDArray Float) : Float :=
  x.data.foldl
    (fun acc v =>
      if acc.isNaN then acc
      else if v.isNaN then v
      else if acc == 0 && v == 0 then acc + v
      else if acc < v then v else acc)
    (Float.ofBits 0xfff0000000000000)

/-- Pure list model shared by native int64 scalar and row reductions. -/
@[reducible]
def RawNDArray.sumIntCellsModel (x : RawNDArray Int64) : Int :=
  x.data.foldl (fun acc v => acc + v.toInt) 0

/-- Pure list model shared by float scalar and row reductions. -/
@[reducible]
def RawNDArray.sumFloatCellsModel (x : RawNDArray Float) : Float :=
  x.data.foldl (· + ·) 0

/-- Pure list model for bool ndarray reduction. -/
@[reducible]
def RawNDArray.allBoolCellsModel (x : RawNDArray Bool) : Bool :=
  x.data.all id

def RawNDArray.rowMaxKeepdimFloat (r : RawNDArray Float) : RawNDArray Float :=
  ⟨[1], [r.maxFloatCellsModel]⟩

def RawNDArray.rowSumKeepdimFloat (r : RawNDArray Float) : RawNDArray Float :=
  ⟨[1], [r.sumFloatCellsModel]⟩

/-- Apply a row function whose output rows have uniform shape `[M]`. -/
def RawNDArray.mapAxis0 (M : Nat) (f : RawNDArray α → RawNDArray α)
    (x : RawNDArray α) : RawNDArray α :=
  match x.shape with
  | n :: _ => ⟨[n, M], (x.splitAxis0.map f).flatMap (·.data)⟩
  | _ => x

/-- Reference per-row vector by matrix product in left-fold order. -/
def RawNDArray.vecMatFloat (w : RawNDArray Float) (row : RawNDArray Float) :
    RawNDArray Float :=
  let M := (w.shape[1]?).getD 0
  let D := (w.shape[0]?).getD 0
  ⟨[M], List.ofFn (n := M) fun j =>
    (List.range D).foldl (fun acc d =>
      acc + ((row.data[d]?).getD 0) * ((w.data[d * M + j.val]?).getD 0)) 0⟩

/-- Total by-left model for same-shape binary float boundaries. -/
def RawNDArray.zipWithByLeft (proj : Float → Float → Float)
    (a b : RawNDArray Float) : RawNDArray Float :=
  ⟨a.shape, List.ofFn (n := a.shape.natProd) fun i =>
    proj (a.data[i.val]?.getD 0) (b.data[i.val]?.getD 0)⟩

/-- Single-row broadcast outer product with row-major shape `[D, M]`. -/
def RawNDArray.singleRowBroadcastOuterAt (D M : Nat)
    (ra rb : RawNDArray Float) : RawNDArray Float :=
  ⟨[D, M], List.ofFn (n := D * M) fun i =>
    ((ra.data[i.val / M]?).getD 0) * ((rb.data[i.val % M]?).getD 0)⟩

/-- Rank-3 binary row map with uniform per-row shape `[D, M]`. -/
def RawNDArray.mapAxis0BinaryRank3 {α β γ : Type _} (D M : Nat)
    (f : RawNDArray α → RawNDArray β → RawNDArray γ)
    (a : RawNDArray α) (b : RawNDArray β) : RawNDArray γ :=
  ⟨[(List.zipWith f a.splitAxis0 b.splitAxis0).length, D, M],
    (List.zipWith f a.splitAxis0 b.splitAxis0).flatMap (·.data)⟩

/-- Binary row map with uniform per-row shape `[M]`. -/
def RawNDArray.mapAxis0Binary {α β γ : Type _} (M : Nat)
    (f : RawNDArray α → RawNDArray β → RawNDArray γ)
    (a : RawNDArray α) (b : RawNDArray β) : RawNDArray γ :=
  ⟨[(List.zipWith f a.splitAxis0 b.splitAxis0).length, M],
    (List.zipWith f a.splitAxis0 b.splitAxis0).flatMap (·.data)⟩

def RawNDArray.singleRowConcatAt (D1 D2 : Nat)
    (ra rb : RawNDArray Float) : RawNDArray Float :=
  ⟨[D1 + D2], List.ofFn (n := D1 + D2) fun i =>
    if i.val < D1 then (ra.data[i.val]?).getD 0
    else (rb.data[i.val - D1]?).getD 0⟩

def RawNDArray.singleRowSubKeepdimFloat (D : Nat)
    (row offsets : RawNDArray Float) : RawNDArray Float :=
  ⟨[D], List.ofFn (n := D) fun i =>
    ((row.data[i.val]?).getD 0) - ((offsets.data[0]?).getD 0)⟩

def RawNDArray.singleRowDivKeepdimFloat (D : Nat)
    (row denoms : RawNDArray Float) : RawNDArray Float :=
  let denom := (denoms.data[0]?).getD 0
  ⟨[D], List.ofFn (n := D) fun i =>
    let numerator := (row.data[i.val]?).getD 0
    if denom == 0.0 then numerator else numerator / denom⟩

/-- Select the `idx`-th row of width `D` from a row-major table. -/
def RawNDArray.gatherRow (table : RawNDArray Float) (D : Nat)
    (idx : UInt64) : List Float :=
  let i := idx.toNat
  (table.data.drop (i * D)).take D

/-! ### Models for compound ndarray boundaries

These helpers are the Lean-side meanings of the corresponding NumPy
boundaries.  They deliberately contain the list slicing and row construction
used by the reference model; the declarations in `Primitive.lean` only keep
the public NumPy annotations and delegate here.  In particular, no Python
list operation is inferred from these definitions.
-/

def RawNDArray.sumColumnsInt64Model (x : RawNDArray Int64) : RawNDArray Int64 :=
  match x.shape with
  | _ :: innerShape =>
      ⟨innerShape,
       (x.splitAxis0.map RawNDArray.data).foldl
         (fun acc rowData => acc.zipWith (· + ·) rowData)
         (List.replicate innerShape.natProd 0)⟩
  | [] => ⟨[], [0]⟩

def RawNDArray.histogramDDInt64Model
    (x : RawNDArray Int64) (edges : List (List Int)) : RawNDArray Int64 :=
  let binsShape := edges.map (fun e => e.length - 1)
  let targets := (List.range binsShape.natProd).map some
  { shape := binsShape,
    data := catHistInt64 targets
      ((x.splitAxis0).map (RawNDArray.histogramDDKeyInt64 edges)) }

def RawNDArray.sumRowsInt64Model (x : RawNDArray Int64) : RawNDArray Int :=
  match x.shape with
  | n :: inner =>
      let innerSize := inner.natProd
      ⟨[n], List.ofFn (n := n) fun i =>
        RawNDArray.sumIntCellsModel
          ⟨inner, x.data.drop (i.val * innerSize) |>.take innerSize⟩⟩
  | [] => ⟨[], []⟩

def RawNDArray.rowSelfDotInt64Model (x : RawNDArray Int64) : RawNDArray Int :=
  match x.shape with
  | n :: inner =>
      let innerSize := inner.natProd
      ⟨[n], List.ofFn (n := n) fun i =>
        RawNDArray.sumIntCellsModel
          ⟨inner,
            (x.data.drop (i.val * innerSize) |>.take innerSize).map
              (fun v => v * v)⟩⟩
  | [] => ⟨[], []⟩

def RawNDArray.sumRowsFloatModel (x : RawNDArray Float) : RawNDArray Float :=
  match x.shape with
  | n :: inner =>
      let innerSize := inner.natProd
      ⟨[n], List.ofFn (n := n) fun i =>
        RawNDArray.sumFloatCellsModel
          ⟨inner, x.data.drop (i.val * innerSize) |>.take innerSize⟩⟩
  | [] => ⟨[], []⟩

def RawNDArray.mulRowsIntModel (a b : RawNDArray Int) : RawNDArray Int :=
  ⟨a.shape, List.zipWith (· * ·) a.data b.data⟩

def RawNDArray.floorDivRowsIntModel (a b : RawNDArray Int) : RawNDArray Int :=
  ⟨a.shape, List.zipWith (fun x y => Int.fdiv x y) a.data b.data⟩

def RawNDArray.ltRowsIntModel (a b : RawNDArray Int) : RawNDArray Bool :=
  ⟨a.shape, List.zipWith (fun x y => decide (x < y)) a.data b.data⟩

def RawNDArray.leRowsIntModel (a b : RawNDArray Int) : RawNDArray Bool :=
  ⟨a.shape, List.zipWith (fun x y => decide (x ≤ y)) a.data b.data⟩

def RawNDArray.andRowsBoolModel (a b : RawNDArray Bool) : RawNDArray Bool :=
  ⟨a.shape, List.zipWith (· && ·) a.data b.data⟩

def RawNDArray.orRowsBoolModel (a b : RawNDArray Bool) : RawNDArray Bool :=
  ⟨a.shape, List.zipWith (· || ·) a.data b.data⟩

def RawNDArray.addRowsIntModel (a b : RawNDArray Int) : RawNDArray Int :=
  ⟨a.shape, List.zipWith (· + ·) a.data b.data⟩

def RawNDArray.whereRowsIntModel
    (cond : RawNDArray Bool) (thenRows elseRows : RawNDArray Int) :
    RawNDArray Int :=
  ⟨thenRows.shape,
    List.zipWith (fun c pair => if c then pair.1 else pair.2)
      cond.data (List.zip thenRows.data elseRows.data)⟩

def RawNDArray.floorDivBroadcastInt64Model
    (x : RawNDArray Int64) (denom : RawNDArray Int) : RawNDArray Int64 :=
  match x.shape with
  | n :: inner =>
      let innerSize := inner.natProd
      let outRows := List.ofFn (n := n) fun i =>
        let d := (denom.data[i.val]?).getD 1
        (⟨inner, (x.data.drop (i.val * innerSize) |>.take innerSize).map
          (fun v => Int64.ofInt (Int.fdiv v.toInt d))⟩ : RawNDArray Int64)
      ⟨n :: inner, outRows.flatMap (·.data)⟩
  | [] => x

def RawNDArray.floorDivBroadcastPositiveInt64Model
    (x : RawNDArray Int64) (denom : RawNDArray Int) : RawNDArray Int64 :=
  match x.shape with
  | n :: inner =>
      let innerSize := inner.natProd
      let outRows := List.ofFn (n := n) fun i =>
        let d := (denom.data[i.val]?).getD 1
        (⟨inner, (x.data.drop (i.val * innerSize) |>.take innerSize).map
          (fun v => Int64.ofInt (Int.fdiv v.toInt d))⟩ : RawNDArray Int64)
      ⟨n :: inner, outRows.flatMap (·.data)⟩
  | [] => x

def RawNDArray.floorDivBroadcastPositiveFloorWhereInt64Model
    (cond : RawNDArray Bool) (x : RawNDArray Int64) (denom : RawNDArray Int) :
    RawNDArray Int64 :=
  match x.shape with
  | n :: inner =>
      let innerSize := inner.natProd
      let outRows := List.ofFn (n := n) fun i =>
        let active := (cond.data[i.val]?).getD false
        let d := (denom.data[i.val]?).getD 0
        if active then
          (⟨inner, List.take innerSize
            (List.drop (i.val * innerSize)
              (x.data.map (fun v =>
                Int64.ofInt (Int.fdiv v.toInt (max d 0)))))⟩ :
            RawNDArray Int64)
        else (⟨inner, List.replicate innerSize 0⟩ : RawNDArray Int64)
      ⟨n :: inner, outRows.flatMap (·.data)⟩
  | [] => x

def RawNDArray.floorDivBroadcastPositiveFloorWhereElseInt64Model
    (cond : RawNDArray Bool) (x : RawNDArray Int64) (denom : RawNDArray Int)
    (elseX : RawNDArray Int64) : RawNDArray Int64 :=
  match x.shape with
  | n :: inner =>
      let innerSize := inner.natProd
      let outRows := List.ofFn (n := n) fun i =>
        let active := (cond.data[i.val]?).getD false
        let d := (denom.data[i.val]?).getD 0
        if active then
          (⟨inner, List.take innerSize
            (List.drop (i.val * innerSize)
              (x.data.map (fun v =>
                Int64.ofInt (Int.fdiv v.toInt (max d 0)))))⟩ :
            RawNDArray Int64)
        else (⟨inner, elseX.data.drop (i.val * innerSize) |>.take innerSize⟩ : RawNDArray Int64)
      ⟨n :: inner, outRows.flatMap (·.data)⟩
  | [] => elseX

def RawNDArray.mulElementwiseRowsInt64Model
    (a b : RawNDArray Int64) : RawNDArray Int64 :=
  match a.shape with
  | n :: inner =>
      let innerSize := inner.natProd
      let outRows := List.ofFn (n := n) fun i =>
        (⟨inner, List.zipWith (· * ·)
          (a.data.drop (i.val * innerSize) |>.take innerSize)
          (b.data.drop (i.val * innerSize) |>.take innerSize)⟩ : RawNDArray Int64)
      ⟨n :: inner, outRows.flatMap (·.data)⟩
  | [] => a

def RawNDArray.divBroadcastPositiveFloatModel
    (a b : RawNDArray Float) : RawNDArray Float :=
  match a.shape with
  | n :: inner =>
      let innerSize := inner.natProd
      let outRows := List.ofFn (n := n) fun i =>
        let s := (b.data[i.val]?).getD 1.0
        if 0 < s then
          (⟨inner, (a.data.drop (i.val * innerSize) |>.take innerSize).map
            (fun v => v / s)⟩ : RawNDArray Float)
        else (⟨inner, a.data.drop (i.val * innerSize) |>.take innerSize⟩ : RawNDArray Float)
      ⟨n :: inner, outRows.flatMap (·.data)⟩
  | [] => a

def RawNDArray.maxRowsFloatModel (x : RawNDArray Float) : RawNDArray Float :=
  match x.shape with
  | n :: inner =>
      ⟨[n], List.ofFn (n := n) fun i =>
        RawNDArray.maxFloatCellsModel
          ⟨inner, x.data.drop (i.val * inner.natProd) |>.take inner.natProd⟩⟩
  | [] => ⟨[], []⟩

def RawNDArray.subBroadcastFloatModel
    (a b : RawNDArray Float) : RawNDArray Float :=
  match a.shape with
  | n :: inner =>
      let innerSize := inner.natProd
      let outRows := List.ofFn (n := n) fun i =>
        let s := (b.data[i.val]?).getD 0.0
        (⟨inner, (a.data.drop (i.val * innerSize) |>.take innerSize).map
          (fun v => v - s)⟩ : RawNDArray Float)
      ⟨n :: inner, outRows.flatMap (·.data)⟩
  | [] => a

def RawNDArray.whereBroadcastInt64Model
    (cond : RawNDArray Bool) (thenX elseX : RawNDArray Int64) : RawNDArray Int64 :=
  match thenX.shape with
  | n :: inner =>
      let innerSize := inner.natProd
      let outRows := List.ofFn (n := n) fun i =>
        if (cond.data[i.val]?).getD false then
          (⟨inner, thenX.data.drop (i.val * innerSize) |>.take innerSize⟩ : RawNDArray Int64)
        else (⟨inner, elseX.data.drop (i.val * innerSize) |>.take innerSize⟩ : RawNDArray Int64)
      ⟨n :: inner, outRows.flatMap (·.data)⟩
  | [] => thenX

def RawNDArray.whereBroadcastFloatModel
    (cond : RawNDArray Bool) (thenX elseX : RawNDArray Float) : RawNDArray Float :=
  match thenX.shape with
  | n :: inner =>
      let innerSize := inner.natProd
      let outRows := List.ofFn (n := n) fun i =>
        if (cond.data[i.val]?).getD false then
          (⟨inner, thenX.data.drop (i.val * innerSize) |>.take innerSize⟩ : RawNDArray Float)
        else (⟨inner, elseX.data.drop (i.val * innerSize) |>.take innerSize⟩ : RawNDArray Float)
      ⟨n :: inner, outRows.flatMap (·.data)⟩
  | [] => thenX

def RawNDArray.matMulInt64LatticeModel
    (D M : Nat) (left right : RawNDArray Int64) : RawNDArray Int64 :=
  let N :=
    match left.shape, right.shape with
    | [_, N], [N', _] => if N = N' then N else 0
    | _, _ => 0
  ⟨[D, M], List.ofFn (n := D * M) fun idx =>
    let i := idx.val / M
    let j := idx.val % M
    Int64.ofInt <| (List.range N).foldl
      (fun acc k => acc +
        ((left.data.getD (i * N + k) 0).toInt *
          (right.data.getD (k * M + j) 0).toInt)) 0⟩

def RawNDArray.subFloatModel (a b : RawNDArray Float) : RawNDArray Float :=
  RawNDArray.zipWithByLeft (· - ·) a b

def RawNDArray.mulFloatModel (a b : RawNDArray Float) : RawNDArray Float :=
  RawNDArray.zipWithByLeft (· * ·) a b

def RawNDArray.broadcastMulRank3Model
    (a b : RawNDArray Float) : RawNDArray Float :=
  let D := (a.shape[1]?).getD 0
  let M := (b.shape[2]?).getD 0
  RawNDArray.mapAxis0BinaryRank3 D M
    (RawNDArray.singleRowBroadcastOuterAt D M) a b

def RawNDArray.concatAxis1FloatModel
    (a b : RawNDArray Float) : RawNDArray Float :=
  let D1 := (a.shape[1]?).getD 0
  let D2 := (b.shape[1]?).getD 0
  RawNDArray.mapAxis0Binary (D1 + D2) (RawNDArray.singleRowConcatAt D1 D2) a b

def RawNDArray.subByRowsKeepdimsFloatModel
    (a rows : RawNDArray Float) : RawNDArray Float :=
  let D := (a.shape[1]?).getD 0
  RawNDArray.mapAxis0Binary D (RawNDArray.singleRowSubKeepdimFloat D) a rows

def RawNDArray.divByRowsKeepdimsFloatModel
    (a rows : RawNDArray Float) : RawNDArray Float :=
  let D := (a.shape[1]?).getD 0
  RawNDArray.mapAxis0Binary D (RawNDArray.singleRowDivKeepdimFloat D) a rows

def RawNDArray.gatherRowsModel (table : RawNDArray Float) (D : Nat)
    (labels : RawNDArray UInt64) : RawNDArray Float :=
  ⟨[labels.data.length, D], labels.data.flatMap (RawNDArray.gatherRow table D)⟩

def RawNDArray.rowMaxsKeepdimsFloatModel
    (x : RawNDArray Float) : RawNDArray Float :=
  x.mapAxis0 1 RawNDArray.rowMaxKeepdimFloat

def RawNDArray.rowSumsKeepdimsFloatModel
    (x : RawNDArray Float) : RawNDArray Float :=
  x.mapAxis0 1 RawNDArray.rowSumKeepdimFloat

def RawNDArray.matMulRowsFloatModel
    (w : RawNDArray Float) (x : RawNDArray Float) : RawNDArray Float :=
  x.mapAxis0 ((w.shape[1]?).getD 0) (RawNDArray.vecMatFloat w)

/-! ### Representation and scalar-boundary models -/

namespace NDArrayListPrim

/-- Reference model for materializing a one-dimensional int64 ndarray. -/
def int64FromIntListModel (xs : List Int) : RawNDArray Int64 :=
  { shape := [xs.length]
    data := xs.map Int64.ofInt }

end NDArrayListPrim

namespace NDArrayScalarPrim

/-- Exact mathematical L1 norm of an int64 ndarray. -/
def l1NormInt64ExactModel (x : RawNDArray Int64) : Int :=
  Int.ofNat ((x.data.map (fun v => v.toInt.natAbs)).sum)

end NDArrayScalarPrim

attribute [reducible]
  RawNDArray.sumColumnsInt64Model
  RawNDArray.histogramDDInt64Model
  RawNDArray.sumRowsInt64Model
  RawNDArray.rowSelfDotInt64Model
  RawNDArray.sumRowsFloatModel
  RawNDArray.mulRowsIntModel
  RawNDArray.floorDivRowsIntModel
  RawNDArray.ltRowsIntModel
  RawNDArray.leRowsIntModel
  RawNDArray.andRowsBoolModel
  RawNDArray.orRowsBoolModel
  RawNDArray.addRowsIntModel
  RawNDArray.whereRowsIntModel
  RawNDArray.floorDivBroadcastInt64Model
  RawNDArray.floorDivBroadcastPositiveInt64Model
  RawNDArray.floorDivBroadcastPositiveFloorWhereInt64Model
  RawNDArray.floorDivBroadcastPositiveFloorWhereElseInt64Model
  RawNDArray.mulElementwiseRowsInt64Model
  RawNDArray.divBroadcastPositiveFloatModel
  RawNDArray.maxRowsFloatModel
  RawNDArray.subBroadcastFloatModel
  RawNDArray.whereBroadcastInt64Model
  RawNDArray.whereBroadcastFloatModel
  RawNDArray.matMulInt64LatticeModel
  RawNDArray.subFloatModel
  RawNDArray.mulFloatModel
  RawNDArray.broadcastMulRank3Model
  RawNDArray.concatAxis1FloatModel
  RawNDArray.subByRowsKeepdimsFloatModel
  RawNDArray.divByRowsKeepdimsFloatModel
  RawNDArray.gatherRowsModel
  RawNDArray.rowMaxsKeepdimsFloatModel
  RawNDArray.rowSumsKeepdimsFloatModel
  RawNDArray.matMulRowsFloatModel
  NDArrayListPrim.int64FromIntListModel
  NDArrayScalarPrim.l1NormInt64ExactModel

attribute [simp]
  RawNDArray.sumColumnsInt64Model
  RawNDArray.histogramDDInt64Model
  RawNDArray.sumRowsInt64Model
  RawNDArray.sumRowsFloatModel
  RawNDArray.mulRowsIntModel
  RawNDArray.floorDivRowsIntModel
  RawNDArray.ltRowsIntModel
  RawNDArray.leRowsIntModel
  RawNDArray.andRowsBoolModel
  RawNDArray.orRowsBoolModel
  RawNDArray.addRowsIntModel
  RawNDArray.whereRowsIntModel
  RawNDArray.floorDivBroadcastInt64Model
  RawNDArray.floorDivBroadcastPositiveInt64Model
  RawNDArray.floorDivBroadcastPositiveFloorWhereInt64Model
  RawNDArray.floorDivBroadcastPositiveFloorWhereElseInt64Model
  RawNDArray.mulElementwiseRowsInt64Model
  RawNDArray.divBroadcastPositiveFloatModel
  RawNDArray.maxRowsFloatModel
  RawNDArray.subBroadcastFloatModel
  RawNDArray.whereBroadcastInt64Model
  RawNDArray.whereBroadcastFloatModel
  RawNDArray.matMulInt64LatticeModel
  RawNDArray.subFloatModel
  RawNDArray.mulFloatModel
  RawNDArray.broadcastMulRank3Model
  RawNDArray.concatAxis1FloatModel
  RawNDArray.subByRowsKeepdimsFloatModel
  RawNDArray.divByRowsKeepdimsFloatModel
  RawNDArray.gatherRowsModel
  RawNDArray.rowMaxsKeepdimsFloatModel
  RawNDArray.rowSumsKeepdimsFloatModel
  RawNDArray.matMulRowsFloatModel

end PrivJail
