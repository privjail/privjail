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

import PrivJail.PrivTerm.NDArray

namespace PrivJail

/-! Operation-specific executable wrappers over `RawNDArrayValue`.

These definitions dispatch a verified NDArray operation through the runtime
dtype union. Representation-level projections and structural operations remain
in `PrivJail.PrivTerm.NDArray`; rule soundness proofs live under
`PrivJail.Rules.NDArray.Proofs`.
-/

/-- Value-level int64-to-float64 cast. PrivJail stores the raw numpy
    ndarray directly, so extraction unwraps the int64 payload, applies the
    single numpy `astype('float64')` boundary, and erases the constructor. -/
@[python_unfold]
def RawNDArrayValue.castInt64ToFloat64 (v : RawNDArrayValue) :
    RawNDArrayValue :=
  .float64 (RawNDArray.castInt64ToFloat64 v.toInt64)

/-- Value-level int64 column sum. Extraction unwraps the raw ndarray,
    applies the single numpy `sum(axis=0, dtype='int64')` boundary, and
    erases the constructor via `@[python_unwrap]`. -/
@[python_unfold]
def RawNDArrayValue.sumColumnsInt64 (v : RawNDArrayValue) :
    RawNDArrayValue :=
  .int64 (v.toInt64.sumColumnsInt64)

/-- Value-level int64-to-uint64 cast for label preparation. Extraction
    unwraps the int64 payload, applies the single numpy `astype('uint64')`
    boundary, and erases the constructor. -/
@[python_unfold]
def RawNDArrayValue.castInt64ToUInt64 (v : RawNDArrayValue) :
    RawNDArrayValue :=
  .uint64 (RawNDArray.castInt64ToUInt64 v.toInt64)

/-- Value-level uint64 clipping for public label-table gather. -/
@[python_unfold]
def RawNDArrayValue.clipUInt64 (K : Nat) (v : RawNDArrayValue) :
    RawNDArrayValue :=
  .uint64 (RawNDArray.clipUInt64 v.toUInt64 K)

/-- Value-level int64 clipping for lattice operations. -/
@[python_unfold]
def RawNDArrayValue.clipInt64 (lo hi : Int64) (v : RawNDArrayValue) :
    RawNDArrayValue :=
  .int64 (RawNDArray.clipInt64Cells lo hi v.toInt64)

/-- Value-level float64 exponential. Extraction unwraps the raw ndarray,
    applies the single numpy `np.exp` boundary, and erases the constructor
    with `@[python_unwrap]`. -/
@[python_unfold]
def RawNDArrayValue.expFloat (v : RawNDArrayValue) : RawNDArrayValue :=
  .float64 (v.toFloat64.expFloat)

/-- Value-level float64 scalar maximum. Extraction unwraps the raw ndarray,
    applies the single numpy `np.maximum` boundary, and erases the
    constructor with `@[python_unwrap]`. -/
@[python_unfold]
def RawNDArrayValue.maxConstFloat (a : Float) (v : RawNDArrayValue) :
    RawNDArrayValue :=
  .float64 (v.toFloat64.maxConstFloat a)

/-- Value-level float64 scalar greater-than mask. The result is a float64
    mask matching the existing rule semantics. -/
@[python_unfold]
def RawNDArrayValue.gtConstFloat (a : Float) (v : RawNDArrayValue) :
    RawNDArrayValue :=
  .float64 (v.toFloat64.gtConstFloat a)

/-- Value-level float64 scalar multiplication. -/
@[python_unfold]
def RawNDArrayValue.mulConstFloat (a : Float) (v : RawNDArrayValue) :
    RawNDArrayValue :=
  .float64 (v.toFloat64.mulConstFloat a)

/-- Value-level float64 scalar addition. -/
@[python_unfold]
def RawNDArrayValue.addConstFloat (a : Float) (v : RawNDArrayValue) :
    RawNDArrayValue :=
  .float64 (v.toFloat64.addConstFloat a)

/-- Value-level finite repair: replace every non-finite float64 cell
    with a public finite scalar. This is a visible operation; aggregate
    ingress must not rely on hidden quantize-side sanitization. -/
@[python_unfold]
def RawNDArrayValue.sanitizeFloat (a : Float) (v : RawNDArrayValue) :
    RawNDArrayValue :=
  .float64 (RawNDArray.sanitizeFloat a v.toFloat64)

/-- Value-level float64 scalar division. -/
@[python_unfold]
def RawNDArrayValue.divConstFloat (a : Float) (v : RawNDArrayValue) :
    RawNDArrayValue :=
  .float64 (v.toFloat64.divScalarFloat a)

/-- Value-level float64 element-wise subtraction. -/
@[python_unfold]
def RawNDArrayValue.subFloat
    (v1 v2 : RawNDArrayValue) : RawNDArrayValue :=
  .float64 (RawNDArray.subFloat v1.toFloat64 v2.toFloat64)

/-- Value-level float64 element-wise multiplication. -/
@[python_unfold]
def RawNDArrayValue.mulFloat
    (v1 v2 : RawNDArrayValue) : RawNDArrayValue :=
  .float64 (RawNDArray.mulFloat v1.toFloat64 v2.toFloat64)

@[python_unfold]
def RawNDArrayValue.rowMaxsKeepdimsFloat (v : RawNDArrayValue) :
    RawNDArrayValue :=
  .float64 (RawNDArray.rowMaxsKeepdimsFloat v.toFloat64)

@[python_unfold]
def RawNDArrayValue.rowSumsKeepdimsFloat (v : RawNDArrayValue) :
    RawNDArrayValue :=
  .float64 (RawNDArray.rowSumsKeepdimsFloat v.toFloat64)

@[python_unfold]
def RawNDArrayValue.subByRowsKeepdimsFloat
    (v rows : RawNDArrayValue) : RawNDArrayValue :=
  .float64 (RawNDArray.subByRowsKeepdimsFloat v.toFloat64 rows.toFloat64)

@[python_unfold]
def RawNDArrayValue.divByRowsKeepdimsFloat
    (v rows : RawNDArrayValue) : RawNDArrayValue :=
  .float64 (RawNDArray.divByRowsKeepdimsFloat v.toFloat64 rows.toFloat64)

@[python_unfold]
def RawNDArrayValue.clipFloat
    (lo hi : Float) (v : RawNDArrayValue) : RawNDArrayValue :=
  .float64 (RawNDArray.clipFloat lo hi v.toFloat64)

/-- Value-level float64 row-wise private-public matrix multiply. -/
@[python_unfold]
def RawNDArrayValue.matMulRowsFloat
    (w : RawNDArray Float) (v : RawNDArrayValue) : RawNDArrayValue :=
  .float64 (RawNDArray.matMulRowsFloat w v.toFloat64)

/-- Value-level float64 rank-3 broadcast multiplication. -/
@[python_unfold]
def RawNDArrayValue.broadcastMulRank3
    (v1 v2 : RawNDArrayValue) : RawNDArrayValue :=
  .float64 (RawNDArray.broadcastMulRank3 v1.toFloat64 v2.toFloat64)

/-- Value-level float64 concatenation along axis 1. -/
@[python_unfold]
def RawNDArrayValue.concatAxis1Float
    (v1 v2 : RawNDArrayValue) : RawNDArrayValue :=
  .float64 (RawNDArray.concatAxis1Float v1.toFloat64 v2.toFloat64)

/-- Value-level public table gather. `table` is public raw float64 and
    `labels` is a private uint64 ndarray value; extraction unwraps the
    labels and calls the raw numpy indexing boundary. -/
@[python_unfold]
def RawNDArrayValue.gatherRowsFloat
    (labels : RawNDArrayValue) (table : RawNDArray Float) (D : ℕ) :
    RawNDArrayValue :=
  .float64 (RawNDArray.gatherRows table D labels.toUInt64)

/-- Value-level float64 row-wise L2 normalization.

Extraction unfolds through `RawNDArray.l2NormalizeRowsFloat`, whose
body is a composition of named raw numpy boundaries. -/
@[python_unfold]
def RawNDArrayValue.normalizeFloat (v : RawNDArrayValue) : RawNDArrayValue :=
  .float64 (RawNDArray.l2NormalizeRowsFloat v.toFloat64)

/-- Value-level float64 row-wise softmax.

Extraction unfolds through `RawNDArray.softmaxRowsFloat`; the
value-wrapper itself is not a numpy pipeline boundary. -/
@[python_unfold]
def RawNDArrayValue.softmaxFloat (v : RawNDArrayValue) : RawNDArrayValue :=
  .float64 (RawNDArray.softmaxRowsFloat v.toFloat64)

/-- Value-level int64 row-wise L1 clip. The Python boundary unwraps the
    dtype wrapper (`toInt64`), runs the raw ndarray derived operation,
    and erases the constructor with `@[python_unwrap]`. -/
@[python_unfold]
def RawNDArrayValue.l1ClipRowsInt64 (C : Nat) (v : RawNDArrayValue) :
    RawNDArrayValue :=
  .int64 (v.toInt64.l1ClipRowsInt64FloorSlack C)

/-- Value-level int64 row-wise L2 clip. See
    `RawNDArrayValue.l1ClipRowsInt64` for the extraction boundary. -/
@[python_unfold]
def RawNDArrayValue.l2ClipRowsInt64 (C : Nat) (v : RawNDArrayValue) :
    RawNDArrayValue :=
  .int64 (v.toInt64.l2ClipRowsInt64FloorSlack C)

/-- Value-level L1 scale-to-radius core. Dividing by the exact row L1 sum
    makes this operation itself establish the requested L1 radius. -/
@[python_unfold]
def RawNDArrayValue.l1ScaleRowsToRadiusInt64 (C : Nat) (v : RawNDArrayValue) :
    RawNDArrayValue :=
  .int64 (v.toInt64.l1ScaleRowsToRadiusInt64 C)

/-- Value-level int64 row-wise L2 normalize. See
    `RawNDArrayValue.l1ClipRowsInt64` for the extraction boundary. -/
@[python_unfold]
def RawNDArrayValue.l2NormalizeRowsInt64 (C : Nat) (v : RawNDArrayValue) :
    RawNDArrayValue :=
  .int64 (v.toInt64.l2NormalizeRowsInt64 C)

/-! Proof-erased native execution entries. The rule guard supplies these
contracts from public domain/shape metadata; `MetadataValid` supplies the
corresponding private-cell and runtime-shape facts in soundness proofs. -/

@[reducible, python_unfold]
def RawNDArrayValue.l1ClipRowsInt64Admitted {B D : Nat}
    (C : Nat) (v : RawNDArrayValue)
    (_hfit : RawNDArray.NativeL1RowsFit B D C) : RawNDArrayValue :=
  v.l1ClipRowsInt64 C

@[reducible, python_unfold]
def RawNDArrayValue.l1ScaleRowsToRadiusInt64Admitted {B D : Nat}
    (C : Nat) (v : RawNDArrayValue)
    (_hfit : RawNDArray.NativeL1RowsFit B D C) : RawNDArrayValue :=
  v.l1ScaleRowsToRadiusInt64 C

@[reducible, python_unfold]
def RawNDArrayValue.l2ClipRowsInt64Admitted {B D : Nat}
    (C : Nat) (v : RawNDArrayValue)
    (_hfit : RawNDArray.NativeL2RowsFit B D C) : RawNDArrayValue :=
  v.l2ClipRowsInt64 C

@[reducible, python_unfold]
def RawNDArrayValue.l2NormalizeRowsInt64Admitted {B D : Nat}
    (C : Nat) (v : RawNDArrayValue)
    (_hfit : RawNDArray.NativeL2NormalizeRowsFit B D C) : RawNDArrayValue :=
  v.l2NormalizeRowsInt64 C

/-- Shape-guarded value-level axis swap. Dispatches per dtype to the
    fused raw kernels (`swapAxes01Int64?` / `swapAxes01Float64?`), so
    extraction sees one constructor match around the single
    `np.swapaxes(..., 0, 1)` raw operation per dtype. -/
@[python_unfold]
def RawNDArrayValue.swapAxes01? : RawNDArrayValue → Option RawNDArrayValue
  | .int64 r =>
      match r.swapAxes01Int64? with
      | some s => some (.int64 s)
      | none => none
  | .float64 r =>
      match r.swapAxes01Float64? with
      | some s => some (.float64 s)
      | none => none
  | .uint64 _ => none

end PrivJail
