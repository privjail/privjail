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
import PrivJail.Raw.Numpy.Model
import PrivJail.Extractor.Attributes

/-!
  Raw NDArray primitive layer: ndarray NumPy boundary
  primitives. This file contains `@[python_prim*]` definitions whose
  runtime lowering is normally one NumPy array operation. The small number
  of fused cast/terminal boundaries are documented at their declarations
  and covered individually by the primitive contract manifest.
  Structural facts are separated into `Proofs/PrimitiveFacts.lean` and
  `Proofs/Primitive.lean` so this file remains an execution-boundary inventory.

  Higher-level derived operations (row-wise clip, normalize,
  quantize, softmax, aggregate hourglass components) live in
  `PrivJail/Raw/Numpy/Derived.lean`. Material-heavy theorems
  (validity, sensitivity, Cauchy-Schwarz, EditPath, correspondence
  bridges beyond short structural companions, etc.) live in
  `PrivJail/Raw/Numpy/Proofs.lean`.
-/

namespace PrivJail

/-! ### Runtime representation observations -/

register_python_prim_inline RawNDArray.shape "{0}.shape"
register_python_prim_inline RawNDArray.validBool
  "(np.asarray({0}).size == math.prod(np.asarray({0}).shape))"

/-! ### Dtype-tagged value representation boundaries -/

@[reducible, python_prim_inline
  "({0}.shape[{1}] if {1} < len({0}.shape) else 0)"]
def RawNDArrayValue.shapeAtGetD (v : RawNDArrayValue) (idx : Nat) : Nat :=
  (v.shape[idx]?).getD 0

@[reducible, python_prim_inline "math.prod(np.asarray({0}).shape[1:])"]
def RawNDArrayValue.shapeTailNatProd (v : RawNDArrayValue) : Nat :=
  v.shape.tail.natProd

@[reducible, python_prim_inline
  "np.asarray({1}).reshape(tuple(int(s) for s in {0}))"]
def RawNDArrayValue.reshape (newShape : List Nat)
    (v : RawNDArrayValue) : RawNDArrayValue :=
  v.reshapeModel newShape

@[reducible, python_prim_inline
  "np.asarray({0}).reshape(tuple(int(s) for s in {1}))"]
def RawNDArrayValue.reshapeTo (v : RawNDArrayValue)
    (newShape : List Nat) : RawNDArrayValue :=
  v.reshape newShape

@[reducible, python_prim_inline "{0}"]
def RawNDArrayValue.toInt64 (v : RawNDArrayValue) : RawNDArray Int64 :=
  v.toInt64Model

@[reducible, python_prim_inline "{0}"]
def RawNDArrayValue.toFloat64 (v : RawNDArrayValue) : RawNDArray Float :=
  v.toFloat64Model

@[reducible, python_prim_inline "{0}"]
def RawNDArrayValue.toUInt64 (v : RawNDArrayValue) : RawNDArray UInt64 :=
  v.toUInt64Model

@[python_prim_inline "(2 <= len(np.asarray({0}).shape))"]
def RawNDArrayValue.rankAtLeast2 (v : RawNDArrayValue) : Bool :=
  v.rankAtLeast2Model

/-! ### Axis-0 column-wise sum primitive -/

/-- Column-wise sum (axis-0 reduction) on a rank-`≥1` `Int64` ndarray.
    Input shape `n :: inner` produces output shape `inner` with data
    `output[j] = sum_{i ∈ [0, n)} input.data[i * innerSize + j]`.
    Mirrors numpy's axis-0 reduction boundary. The Python lowering uses
    `sum(axis=0, dtype='int64')`: the dtype argument is intentional output
    dtype generation for the aggregate result, not an input re-interpretation.

    Fixed-width Int64: callers must establish an `N·Bmax ≤ Int64.max`
    overflow guard at the rule layer (sumRowsL1NDArrayRule precondition). -/
@[python_prim_inline
    "np.asarray({0}).sum(axis=0, dtype='int64')"]
def RawNDArray.sumColumnsInt64 (x : RawNDArray Int64) : RawNDArray Int64 :=
  RawNDArray.sumColumnsInt64Model x

/-! ### Reshape primitive (RawNDArray structure-level) -/

/-- Reshape: reinterpret data with a new shape.
    No data movement; caller must ensure `newShape.prod = x.size`. -/
@[python_prim_inline "np.asarray({0}).reshape({1})"]
def RawNDArray.reshape (x : RawNDArray α) (newShape : List Nat) : RawNDArray α :=
  ⟨newShape, x.data⟩

/-! ### Softmax array support primitives -/

/-- Broadcast subtraction by a scalar. Lowers to `({0} - {1})` (numpy
    broadcasts the scalar across the array). -/
@[python_prim_inline "({0} - {1})"]
def RawNDArray.subConstFloat (x : RawNDArray Float) (c : Float) :
    RawNDArray Float :=
  ⟨x.shape, x.data.map (fun v => v - c)⟩

/-! ### Histogram primitive -/

/-- Intentional fused ndarray/scalar-representation boundary for
    `np.histogramdd(...)[0].astype('int64')`.

    The Lean model and emitted value are both final `Int64` count arrays.
    Verified callers admit this boundary only under the public histogram
    guards: rank-2 int64 samples, strictly increasing signed-int64 edges,
    and a record cap at most `2^53`, so every binary64 count is exact and
    also fits signed int64. Out-of-range rows are ignored on both sides. -/
@[python_prim_inline
    "np.histogramdd(np.asarray({0}, dtype='int64'), bins={1})[0].astype('int64')"]
def RawNDArray.histogramDDInt64
    (x : RawNDArray Int64) (edges : List (List Int)) : RawNDArray Int64 :=
  RawNDArray.histogramDDInt64Model x edges

/-- One-op numpy dtype cast boundary. At the raw boundary the value is
    already an int64 ndarray; descale composes this cast with scalar
    multiplication in `Derived.lean`. -/
@[python_prim_inline "{0}.astype('float64')"]
def RawNDArray.castInt64ToFloat64 (x : RawNDArray Int64) : RawNDArray Float :=
  ⟨x.shape, x.data.map Int64.toFloat⟩

/-! ### Float repair/clamp and quantize raw primitives

Per-cell float64 / int64 boundary primitives composed by
`quantizeFloat64SeriesRule`, visible repair/clamp APIs, and
`RawNDArray.quantizeChainInt64`. Each lowers to a single numpy / Float
method call. NDArray quantize uses a fused scalar-multiply/cast ufunc
boundary followed by a separate int64 clamp; it no longer performs
hidden repair or float-side clipping. -/

/-- One-op finite mask boundary. -/
@[python_prim_inline "np.isfinite({0})"]
def RawNDArray.isFiniteFloat (x : RawNDArray Float) : RawNDArray Bool :=
  x.map Float.isFinite

/-- One-op `np.where(mask, x, scalar)` boundary. The scalar else branch
    uses numpy broadcasting inside the single `np.where` API call. -/
@[python_prim_inline "np.where(np.asarray({0}), np.asarray({1}), {2})"]
def RawNDArray.whereFloatConstElse
    (cond : RawNDArray Bool) (x : RawNDArray Float) (elseV : Float) :
    RawNDArray Float :=
  ⟨x.shape, List.zipWith (fun c v => if c then v else elseV) cond.data x.data⟩

@[python_prim_method "clip"]
def RawNDArray.clipFloat (lo hi : Float) (x : RawNDArray Float) :
    RawNDArray Float :=
  x.map (fun v => if v < lo then lo else if hi < v then hi else v)

@[python_eval_context "np.errstate(over='ignore', invalid='ignore', divide='ignore')",
  python_prim_inline "({1} * {0})"]
def RawNDArray.mulConstFloat (a : Float) (x : RawNDArray Float) :
    RawNDArray Float :=
  x.map (fun v => v * a)

/-- Multiply float64 cells by a public float scalar and cast each result to
    int64 in one numpy ufunc boundary. This is a general multiply/cast
    primitive; saturation remains a separate operation for callers that need
    it. With numpy 2.1.3 and `casting='unsafe'`, `multiply.resolve_dtypes` for
    `(float64, float64, int64)` selects the float64 loop and casts that result
    into the int64 output, matching `Float.toInt64 (v * scale)` on guarded
    finite inputs. Boundary tests pin that dtype-resolution premise. -/
@[python_eval_context "np.errstate(over='ignore', invalid='ignore', divide='ignore')",
  python_prim_inline "np.multiply(np.asarray({0}), {1}, out=np.empty_like(np.asarray({0}), dtype='int64'), casting='unsafe')"]
def RawNDArray.mulScalarFloatToInt64
    (x : RawNDArray Float) (scale : Float) : RawNDArray Int64 :=
  x.map (fun v => Float.toInt64 (v * scale))

@[python_prim_inline "({1} + {0})"]
def RawNDArray.addConstFloat (a : Float) (x : RawNDArray Float) :
    RawNDArray Float :=
  x.map (fun v => v + a)

@[python_prim_inline "np.floor({0})"]
def RawNDArray.floorFloat (x : RawNDArray Float) : RawNDArray Float :=
  x.map Float.floor

/-- Convert the internal native-int64 math view used by row normalization to
    float64. This is not an arbitrary unbounded-`Int` conversion: callers are
    confined to the admitted native row pipeline described above `intView`. -/
@[python_prim_inline "np.asarray({0}).astype('float64')"]
def RawNDArray.castRowsIntToFloat (x : RawNDArray Int) : RawNDArray Float :=
  x.map Float.ofInt

/-- Convert a float seed to the internal native-int64 math view. Values are
    range-checked by the enclosing row-normalization fit contract. -/
@[python_prim_inline "np.asarray({0}).astype('int64')"]
def RawNDArray.castRowsFloatToInt (x : RawNDArray Float) : RawNDArray Int :=
  x.map (fun v => v.toInt64.toInt)

/-- Int64-closed per-cell clamp (same cell function as the Series
    `SeriesPrim.clipInt64`, so `clipInt64_toInt_mem_interval`
    applies per cell). -/
@[python_prim_method "clip"]
def RawNDArray.clipInt64Cells (lo hi : Int64) (x : RawNDArray Int64) :
    RawNDArray Int64 :=
  x.map (fun n => if n < lo then lo else if hi < n then hi else n)

/-! ### Axis-swap primitives (one-op-per-primitive boundary) -/

/-- Python-facing dtype-polymorphic axis swap. This is the raw ndarray
    primitive boundary for `np.swapaxes(x, 0, 1)`: no explicit Lean list-model
    default leaks into extracted Python, and no dtype branch is required. -/
@[python_prim_inline "np.swapaxes({0}, 0, 1)"]
def RawNDArray.swapAxes01 (x : RawNDArray α) [Inhabited α] : RawNDArray α :=
  x.swapAxes01WithDefault default

/-! ### Elementwise float scalar/map primitives

`np.maximum(x, a)` selects the first NaN operand, otherwise the second NaN
operand. Its result for two zeros of opposite sign depends on the platform
(positive zero on arm64, the second operand on x86-64), so the mapping
computes `x + a` for zero pairs, which gives positive zero precedence on
every platform. The Lean cell function mirrors those rules before ordinary
comparison. The float max reductions below likewise return positive zero
when the maximum is zero and some maximal cell is positive zero.
`exp` and `softmax` carry the weakened value contract (libm/numpy
transcendentals are not correctly-rounded-identical to Lean's): values are
utility-only; outputs are claim-free except softmax's defining-property
declarations. -/

@[python_prim_inline "(lambda x, a: np.where((x == 0) & (a == 0), x + a, np.maximum(x, a)))({1}, {0})"]
def RawNDArray.maxConstFloat (a : Float) (x : RawNDArray Float) :
    RawNDArray Float :=
  x.map (fun v =>
    if v.isNaN then v
    else if a.isNaN then a
    else if v == 0 && a == 0 then v + a
    else if v < a then a else v)

/-- `arr > c` mask: per-cell, 1.0 where `arr[i] > c`, 0.0 otherwise.
    NaN comparison returns false on both Lean and numpy (`Float.lt`
    and numpy's `<` agree on NaN), so the mask output is
    bit-identical between the reference and runtime kernels. -/
@[python_prim_inline "np.where({1} > {0}, 1.0, 0.0)"]
def RawNDArray.gtConstFloat (a : Float) (x : RawNDArray Float) :
    RawNDArray Float :=
  x.map (fun v => if a < v then (1.0 : Float) else 0.0)

@[python_eval_context "np.errstate(over='ignore', invalid='ignore', divide='ignore')",
  python_prim_inline "np.exp({0})"]
def RawNDArray.expFloat (x : RawNDArray Float) : RawNDArray Float :=
  x.map Float.exp

/-! ### Int64 per-cell raw primitives (clip/scale decomposition)

One-op-per-primitive boundary wrappers used to decompose the
int64 row-wise clip and normalize kernels into native numpy ops without
a combined template helper. -/

/-- Element-wise absolute value on int64 cells, raw numpy `np.absolute`
    lowering. `np.absolute` matches Lean's `Int64.ofInt (·.toInt.natAbs : Int)`
    on all but the `Int64.minValue` cell (numpy returns the
    wrap-around value `Int64.minValue` whereas Lean's `natAbs`
    overflows on the round-trip). Soundness for the norm-clip rules
    comes from the same finite-`linf` guard `B < 2^63` that already
    prevents the `minValue` cell from appearing on the verified
    path. -/
@[python_prim_inline "np.absolute({0})"]
def RawNDArray.absInt64 (x : RawNDArray Int64) : RawNDArray Int64 :=
  ⟨x.shape, x.data.map (fun v => Int64.ofInt (v.toInt.natAbs : Int))⟩

/-- Element-wise sign on int64 cells, raw numpy `np.sign` lowering.
    Result is `1` / `0` / `-1` mirroring numpy. -/
@[python_prim_inline "np.sign({0})"]
def RawNDArray.signInt64 (x : RawNDArray Int64) : RawNDArray Int64 :=
  ⟨x.shape, x.data.map (fun v =>
    if v.toInt > 0 then (1 : Int64)
    else if v.toInt < 0 then (-1 : Int64)
    else (0 : Int64))⟩

/-- Element-wise square on int64 cells, raw numpy `np.square` lowering.
    Matches numpy's two's-complement behavior on overflow; soundness
    for the L2 path comes from the same `D·B² ≤ Int64.max` guard that
    already prevents overflow on the verified path. -/
@[python_prim_inline "np.square({0})"]
def RawNDArray.squareInt64 (x : RawNDArray Int64) : RawNDArray Int64 :=
  ⟨x.shape, x.data.map (fun v => v * v)⟩

/-- Per-cell multiplication by a Python-int scalar. Lowers to one
    raw numpy op (`*`); soundness under norm-clip guards
    (`B·C ≤ Int64.max`) which bound the intermediate magnitude. -/
@[python_prim_inline "({0} * {1})"]
def RawNDArray.mulScalarIntInt64 (C : Int) (x : RawNDArray Int64) :
    RawNDArray Int64 :=
  ⟨x.shape, x.data.map (fun v => Int64.ofInt (v.toInt * C))⟩

/-- Per-cell floor division by a Python-int scalar. Lean's `Int.fdiv _ 0`
    is total and returns `0`; the numpy lowering mirrors that with `out=0,
    where=denom != 0`. `Int64.ofInt` and numpy both wrap `Int64.min / -1`
    to `Int64.min`; the local error state makes the corresponding divide and
    overflow warnings non-observable. The scalar itself must fit signed int64:
    numpy rejects larger Python integers before division. Verified uses obtain
    that fact from the same native-row fit envelope that bounds row norms. -/
@[python_eval_context "np.errstate(over='ignore', invalid='ignore', divide='ignore')",
  python_prim_inline "np.floor_divide(np.asarray({0}), {1}, out=np.zeros_like(np.asarray({0}), dtype='int64'), where=({1} != 0))"]
def RawNDArray.floorDivScalarIntInt64 (x : RawNDArray Int64) (D : Int) :
    RawNDArray Int64 :=
  ⟨x.shape, x.data.map (fun v => Int64.ofInt (Int.fdiv v.toInt D))⟩

/-- Per-cell floor division by a positive Python-int scalar. This is
    intentionally separate from the zero-totalized
    `floorDivScalarIntInt64`. Callers must guarantee
    `0 < D ∧ D ≤ Int64.maxValue`; a zero denominator is not repaired here: public
    callers must reject it before calling this primitive, and private
    callers must place the division behind a branch whose condition proves
    denominator positivity. -/
@[python_prim_inline "np.floor_divide(np.asarray({0}), {1})"]
def RawNDArray.floorDivScalarPositiveFloorInt64 (x : RawNDArray Int64) (D : Nat) :
    RawNDArray Int64 :=
  ⟨x.shape, x.data.map (fun v => Int64.ofInt (v.toInt / (D : Int)))⟩

/-- Per-cell element-wise multiplication of two same-shape int64
    arrays. Lowers to one raw numpy op (`*`). The Lean def uses
    `List.zipWith` which truncates to the shorter list — runtime
    correctness relies on the rule supplying same-shape inputs. -/
@[python_prim_inline "({0} * {1})"]
def RawNDArray.mulElementwiseInt64 (a b : RawNDArray Int64) :
    RawNDArray Int64 :=
  ⟨a.shape, List.zipWith (· * ·) a.data b.data⟩

/-- Per-cell subtraction of two same-shape native int64 arrays. The Lean
    `zipWith` model and NumPy subtraction agree when the caller supplies equal
    valid shapes; arithmetic uses the same two's-complement int64 wrap. -/
@[python_prim_inline "({0} - {1})"]
def RawNDArray.subElementwiseInt64 (a b : RawNDArray Int64) :
    RawNDArray Int64 :=
  ⟨a.shape, List.zipWith (· - ·) a.data b.data⟩

/-! ### Float per-cell raw primitives for normalize-style composition

One-op-per-primitive boundary wrappers used to decompose row-wise
float operations. Each `@[python_prim_inline]` corresponds to a single
numpy / math op — no combined kernels. -/

/-- Element-wise absolute value on float cells. Lowers to
    `np.absolute({0})`. -/
@[python_prim_inline "np.absolute({0})"]
def RawNDArray.absFloat (x : RawNDArray Float) : RawNDArray Float :=
  ⟨x.shape, x.data.map Float.abs⟩

/-- Per-cell multiplication by a scalar `c : Float`. Lowers to ordinary
    numpy multiplication under an explicit evaluation context so the raw
    expression stays numpy-shaped without private-data-dependent FP warnings. -/
@[python_eval_context "np.errstate(over='ignore', invalid='ignore', divide='ignore')",
  python_prim_inline "({0} * {1})"]
def RawNDArray.mulScalarFloat (x : RawNDArray Float) (c : Float) :
    RawNDArray Float :=
  ⟨x.shape, x.data.map (fun v => v * c)⟩

/-- Element-wise square on float cells. Lowers to ordinary numpy square
    under an explicit evaluation context so the raw expression stays
    numpy-shaped without private-data-dependent FP warnings. -/
@[python_eval_context "np.errstate(over='ignore', invalid='ignore', divide='ignore')",
  python_prim_inline "np.square({0})"]
def RawNDArray.squareFloat (x : RawNDArray Float) : RawNDArray Float :=
  ⟨x.shape, x.data.map (fun v => v * v)⟩

/-- Per-cell division by a scalar `n : Float`. Lowers to numpy broadcasting
    division. The rule layer rejects zero/NaN public denominators; the eval
    context keeps floating-point warnings from becoming private-data-dependent
    control flow for overflow/invalid numerator cases. -/
@[python_eval_context "np.errstate(over='ignore', invalid='ignore', divide='ignore')",
  python_prim_inline "({0} / {1})"]
def RawNDArray.divScalarFloat (x : RawNDArray Float) (n : Float) :
    RawNDArray Float :=
  ⟨x.shape, x.data.map (fun v => v / n)⟩

/-! ### Native row reduction primitives

These are single raw numpy API boundaries used by derived row-wise
pipelines. Higher-level norms live in `Derived.lean` as compositions
of reshape, elementwise ops, axis-1 sum, and rowwise sqrt.

The two integer reductions physically return numpy int64 row vectors. Their
Lean `RawNDArray Int` result is the explicit math view used by the existing
exact-arithmetic proofs. They are not general `RawNDArray Int` constructors:
the only executable rule entries are the `*Admitted` row pipelines, whose
public `NativeL1RowsFit` / `NativeL2RowsFit` witnesses rule out wraparound.
Changing these signatures to `RawNDArray Int64` would require threading a
view conversion through every compare/divide/sqrt step; until that type split
is performed, this section is the single documented representation boundary. -/

/-- Native int64 axis-1 sum, exposed to Lean as the admitted mathematical row
    view. The public fit witness ensures the int64 reduction does not wrap. -/
@[python_prim_inline "np.asarray({0}).sum(axis=1, dtype='int64')"]
def RawNDArray.sumRowsInt64 (x : RawNDArray Int64) : RawNDArray Int :=
  RawNDArray.sumRowsInt64Model x

/-- Row self-dot for a rank-2 int64 matrix, returning the same admitted
    mathematical row view as `sumRowsInt64`. The Lean model is exactly the
    existing square-then-sum semantics, while numpy executes one `vecdot`
    primitive. Callers establish the rank-2 shape and the no-overflow guard;
    `rowL2SqSumsInt64` supplies the former by flattening records first. -/
@[python_prim_inline "np.vecdot(np.asarray({0}), np.asarray({0}), axis=1, dtype='int64')"]
def RawNDArray.rowSelfDotInt64 (x : RawNDArray Int64) : RawNDArray Int :=
  RawNDArray.sumRowsInt64 (RawNDArray.squareInt64 x)

@[python_prim_inline "np.asarray({0}).sum(axis=1)"]
def RawNDArray.sumRowsFloat (x : RawNDArray Float) : RawNDArray Float :=
  RawNDArray.sumRowsFloatModel x

@[python_prim_inline "np.sqrt(np.asarray({0}))"]
def RawNDArray.sqrtRowsFloat (x : RawNDArray Float) : RawNDArray Float :=
  x.map Float.sqrt

/-! ### Native row-vector primitives for row-wise clipping

These primitives are reusable ndarray-wide raw boundaries. They are
small numpy-shaped operations over an input ndarray and one value per
leading-axis row: row divisor construction, row-vector broadcast
division/multiplication, and row-predicate selection. The higher-level
clip algorithms in `Derived.lean` compose them; generic `mapRows`
remains proof-facing.

Every `RawNDArray Int` in this section is the same physical numpy-int64 math
view produced by the reductions above. Binary operations require equal shapes
(or the explicit row-broadcast reshape used by the derived layer), and scalar
arguments must fit signed int64. Both obligations are discharged by the
rank-2 metadata plus `NativeL1RowsFit` / `NativeL2RowsFit` at the only verified
runtime entries. These definitions must not be used as unbounded object-array
operations. -/

@[python_prim_inline "(np.asarray({0}) * np.asarray({1}))"]
def RawNDArray.mulRowsInt (a b : RawNDArray Int) : RawNDArray Int :=
  RawNDArray.mulRowsIntModel a b

/-- Element-wise floor division for the internal integer square-root search.
    Verified callers establish nonnegative int64-range rows before entering
    this native boundary. Zero divisors are totalized to zero. -/
@[python_eval_context "np.errstate(over='ignore', invalid='ignore', divide='ignore')",
  python_prim_inline "np.floor_divide(np.asarray({0}), np.asarray({1}), out=np.zeros_like(np.asarray({0}), dtype='int64'), where=(np.asarray({1}) != 0))"]
def RawNDArray.floorDivRowsInt (a b : RawNDArray Int) : RawNDArray Int :=
  RawNDArray.floorDivRowsIntModel a b

@[python_prim_inline "(np.asarray({0}) < np.asarray({1}))"]
def RawNDArray.ltRowsInt (a b : RawNDArray Int) : RawNDArray Bool :=
  RawNDArray.ltRowsIntModel a b

@[python_prim_inline "(np.asarray({0}) <= np.asarray({1}))"]
def RawNDArray.leRowsInt (a b : RawNDArray Int) : RawNDArray Bool :=
  RawNDArray.leRowsIntModel a b

@[python_prim_inline "(np.asarray({0}) > {1})"]
def RawNDArray.gtConstRowsInt (rows : RawNDArray Int) (C : Int) :
    RawNDArray Bool :=
  rows.map (fun v => decide (C < v))

@[python_prim_inline "np.logical_and(np.asarray({0}), np.asarray({1}))"]
def RawNDArray.andRowsBool (a b : RawNDArray Bool) : RawNDArray Bool :=
  RawNDArray.andRowsBoolModel a b

@[python_prim_inline "np.logical_or(np.asarray({0}), np.asarray({1}))"]
def RawNDArray.orRowsBool (a b : RawNDArray Bool) : RawNDArray Bool :=
  RawNDArray.orRowsBoolModel a b

@[python_prim_inline "np.asarray({0}).astype('int64')"]
def RawNDArray.boolToIntRows (rows : RawNDArray Bool) : RawNDArray Int :=
  ⟨rows.shape, rows.data.map (fun v => if v then 1 else 0)⟩

@[python_prim_inline "(np.asarray({0}) + np.asarray({1}))"]
def RawNDArray.addRowsInt (a b : RawNDArray Int) : RawNDArray Int :=
  RawNDArray.addRowsIntModel a b

@[python_prim_inline "(np.asarray({0}) + {1})"]
def RawNDArray.addConstRowsInt (rows : RawNDArray Int) (a : Int) :
    RawNDArray Int :=
  rows.map (fun v => v + a)

@[python_prim_inline "(np.asarray({0}) - {1})"]
def RawNDArray.subConstRowsInt (rows : RawNDArray Int) (a : Int) :
    RawNDArray Int :=
  rows.map (fun v => v - a)

/-- Scalar-denominator companion to `floorDivRowsInt`, with the same admitted
    native-int64 range and zero-to-zero totalization. Its verified executable
    caller is the integer-square-root midpoint step and passes the literal
    denominator `2`; arbitrary out-of-range `Int` scalars are outside this raw
    boundary's contract. -/
@[python_eval_context "np.errstate(over='ignore', invalid='ignore', divide='ignore')",
  python_prim_inline "np.floor_divide(np.asarray({0}), {1}, out=np.zeros_like(np.asarray({0}), dtype='int64'), where=({1} != 0))"]
def RawNDArray.floorDivConstRowsInt (rows : RawNDArray Int) (a : Int) :
    RawNDArray Int :=
  rows.map (fun v => Int.fdiv v a)

@[python_prim_inline "np.full_like(np.asarray({0}), {1}, dtype='int64')"]
def RawNDArray.constLikeRowsInt (rows : RawNDArray Int) (a : Int) :
    RawNDArray Int :=
  ⟨rows.shape, List.replicate rows.data.length a⟩

@[python_prim_inline "np.where(np.asarray({0}), np.asarray({1}), np.asarray({2}))"]
def RawNDArray.whereRowsInt
    (cond : RawNDArray Bool) (thenRows elseRows : RawNDArray Int) :
    RawNDArray Int :=
  RawNDArray.whereRowsIntModel cond thenRows elseRows

@[python_prim_inline "np.maximum(np.asarray({0}), {1})"]
def RawNDArray.maxConstRowsInt (rows : RawNDArray Int) (a : Int) :
    RawNDArray Int :=
  rows.map (fun v => max v a)

/-- Row-broadcast signed Int64 floor division. `floorDivScalarIntInt64`
    supplies modulo-2^64 result wrapping, including `Int64.min / -1`; the
    evaluation context makes numpy's corresponding overflow warning
    non-observable. Zero denominators produce zero. -/
@[python_eval_context "np.errstate(over='ignore', invalid='ignore', divide='ignore')",
  python_prim_inline "np.floor_divide(np.asarray({0}), np.asarray({1}), out=np.zeros_like(np.asarray({0}), dtype='int64'), where=(np.asarray({1}) != 0))"]
def RawNDArray.floorDivBroadcastInt64
    (x : RawNDArray Int64) (denom : RawNDArray Int) :
    RawNDArray Int64 :=
  RawNDArray.floorDivBroadcastInt64Model x denom

/-- Row-broadcast int64 division for callers that have already clamped
    denominators to a positive value. This avoids the generic zero-denominator
    `out/where` lowering used by `floorDivBroadcastInt64`; the stronger
    denominator precondition lives at the call site. -/
@[python_prim_inline "np.floor_divide(np.asarray({0}), np.asarray({1}))"]
def RawNDArray.floorDivBroadcastPositiveInt64
    (x : RawNDArray Int64) (denom : RawNDArray Int) :
    RawNDArray Int64 :=
  RawNDArray.floorDivBroadcastPositiveInt64Model x denom

/-- Row-broadcast floor division evaluated only where `cond` is true.
    This is the raw boundary used to lower lazy branch semantics into
    eager numpy. Callers must prove that every row with `cond = true` has
    a positive denominator. Rows with `cond = false` are defined as zero
    only as the inactive value of the lazy branch; the enclosing rule must
    ignore them with the same condition. This is not a generic
    divide-by-zero repair. -/
@[python_prim_inline "np.floor_divide(np.asarray({1}), np.asarray({2}), out=np.zeros_like(np.asarray({1}), dtype='int64'), where=np.asarray({0}))"]
def RawNDArray.floorDivBroadcastPositiveFloorWhereInt64
    (cond : RawNDArray Bool) (x : RawNDArray Int64) (denom : RawNDArray Int) :
    RawNDArray Int64 :=
  RawNDArray.floorDivBroadcastPositiveFloorWhereInt64Model cond x denom

/-- Row-broadcast floor division evaluated only where `cond` is true,
    preserving an explicit fallback value where it is false.

    This is the extraction boundary used by row clipping: numpy initializes
    `out` from `elseX` and overwrites only active rows. The Lean meaning is
    exact and does not rely on the inactive denominator. -/
@[python_prim_inline "np.floor_divide(np.asarray({1}), np.asarray({2}), out=np.array(np.asarray({3}), copy=True), where=np.asarray({0}))"]
def RawNDArray.floorDivBroadcastPositiveFloorWhereElseInt64
    (cond : RawNDArray Bool) (x : RawNDArray Int64) (denom : RawNDArray Int)
    (elseX : RawNDArray Int64) : RawNDArray Int64 :=
  RawNDArray.floorDivBroadcastPositiveFloorWhereElseInt64Model cond x denom elseX

@[python_prim_inline "({0} * {1})"]
def RawNDArray.mulElementwiseRowsInt64
    (a b : RawNDArray Int64) : RawNDArray Int64 :=
  RawNDArray.mulElementwiseRowsInt64Model a b

/-- Warning-free row-broadcast divide for normalization-style positive
    denominators. Rows whose denominator is not positive are left
    unchanged, matching the `np.divide(..., out=a, where=denom > 0)`
    lowering and the row-level reference definitions. -/
@[python_prim_inline "np.divide(np.asarray({0}), np.asarray({1}), out=np.array({0}, copy=True), where=(np.asarray({1}) > 0))"]
def RawNDArray.divBroadcastPositiveFloat
    (a b : RawNDArray Float) : RawNDArray Float :=
  RawNDArray.divBroadcastPositiveFloatModel a b

@[python_prim_inline "(np.asarray({0}) <= {1})"]
def RawNDArray.leConstRowsInt (rows : RawNDArray Int) (C : Int) :
    RawNDArray Bool :=
  rows.map (fun v => decide (v ≤ C))

@[python_prim_inline "(np.asarray({0}) > {1})"]
def RawNDArray.gtConstRowsFloat (rows : RawNDArray Float) (C : Float) :
    RawNDArray Bool :=
  rows.map (fun v => decide (C < v))

@[python_prim_inline "(lambda x: (lambda m: np.where(m == 0, np.where(np.any((x == 0) & ~np.signbit(x), axis=1), 0.0, -0.0), m))(x.max(axis=1, initial=-np.inf)))({0})"]
def RawNDArray.maxRowsFloat (x : RawNDArray Float) : RawNDArray Float :=
  match x.shape with
  | n :: inner =>
      ⟨[n], List.ofFn (n := n) fun i =>
        RawNDArray.maxFloatCellsModel
          ⟨inner, x.data.drop (i.val * inner.natProd) |>.take inner.natProd⟩⟩
  | [] => ⟨[], []⟩

@[python_prim_inline "(np.asarray({0}) - np.asarray({1}))"]
def RawNDArray.subBroadcastFloat
    (a b : RawNDArray Float) : RawNDArray Float :=
  match a.shape with
  | n :: inner =>
      let innerSize := inner.natProd
      let outRows := List.ofFn (n := n) fun i =>
        let s := (b.data[i.val]?).getD 0.0
        RawNDArray.subConstFloat
          ⟨inner, a.data.drop (i.val * innerSize) |>.take innerSize⟩ s
      ⟨n :: inner, outRows.flatMap (·.data)⟩
  | [] => a

@[python_prim_inline "np.where(np.asarray({0}), np.asarray({1}), np.asarray({2}))"]
def RawNDArray.whereBroadcastInt64
    (cond : RawNDArray Bool)
    (thenX elseX : RawNDArray Int64) : RawNDArray Int64 :=
  match thenX.shape with
  | n :: inner =>
      let innerSize := inner.natProd
      let outRows := List.ofFn (n := n) fun i =>
        if (cond.data[i.val]?).getD false then
          (⟨inner, thenX.data.drop (i.val * innerSize) |>.take innerSize⟩ : RawNDArray Int64)
        else (⟨inner, elseX.data.drop (i.val * innerSize) |>.take innerSize⟩ : RawNDArray Int64)
      ⟨n :: inner, outRows.flatMap (·.data)⟩
  | [] => thenX

@[python_prim_inline "np.where(np.asarray({0}), np.asarray({1}), np.asarray({2}))"]
def RawNDArray.whereBroadcastFloat
    (cond : RawNDArray Bool)
    (thenX elseX : RawNDArray Float) : RawNDArray Float :=
  match thenX.shape with
  | n :: inner =>
      let innerSize := inner.natProd
      let outRows := List.ofFn (n := n) fun i =>
        if (cond.data[i.val]?).getD false then
          (⟨inner, thenX.data.drop (i.val * innerSize) |>.take innerSize⟩ : RawNDArray Float)
        else (⟨inner, elseX.data.drop (i.val * innerSize) |>.take innerSize⟩ : RawNDArray Float)
      ⟨n :: inner, outRows.flatMap (·.data)⟩
  | [] => thenX

/-! ### Shape-changing row-wise map + float matmul

`mapAxis0 M f` applies a row function whose output rows have the
*uniform new* shape `[M]` (unlike `mapRows`, which keeps the input
row shape). Drives the row-wise priv@pub float matmul
`y_i = x_i @ W` (`[B, D] → [B, M]`, where `B` is the leading axis).

**Trusted-contract caveat**: the `matMulRowsFloat` kernel is numpy `@`
(BLAS), whose float accumulation order differs from the Lean reference
fold. The cell values are utility-only and carry no sensitivity claims;
every verified norm fact downstream is re-established at the integer
waist. The axis-0 structure, one output row per input row, is the part
the proofs rely on. This stays a primitive because `@` is the public
numpy matrix-multiply API boundary. -/

@[python_prim_inline "(lambda x: (lambda m: np.where(m == 0, np.where(np.any((x == 0) & ~np.signbit(x), axis=1, keepdims=True), 0.0, -0.0), m))(x.max(axis=1, keepdims=True, initial=-np.inf)))({0})"]
def RawNDArray.rowMaxsKeepdimsFloat (x : RawNDArray Float) : RawNDArray Float :=
  x.mapAxis0 1 RawNDArray.rowMaxKeepdimFloat

@[python_prim_inline "np.asarray({0}).sum(axis=1, keepdims=True)"]
def RawNDArray.rowSumsKeepdimsFloat (x : RawNDArray Float) : RawNDArray Float :=
  x.mapAxis0 1 RawNDArray.rowSumKeepdimFloat

@[python_prim_inline "({1} @ {0})"]
def RawNDArray.matMulRowsFloat (w : RawNDArray Float) (x : RawNDArray Float) :
    RawNDArray Float :=
  x.mapAxis0 ((w.shape[1]?).getD 0) (RawNDArray.vecMatFloat w)

/-! ### Int64 lattice matrix multiplication

This is the raw boundary for private-private aggregate matmul:
the runtime multiply is a single numpy `@` on float64 views of exact
integer lattice cells before casting back to int64. The Lean model is
exact integer matrix multiplication stored through `Int64.ofInt`;
rule-level guards establish shape compatibility and range safety. -/

/-- Exact integer matrix multiplication for raw int64 lattice matrices.
    The public dimensions `D` and `M` determine the output shape
    unconditionally, so metadata validity does not depend on private/raw
    shape compatibility. On matching raw shapes `[D, N]` and `[N, M]`,
    the data is the row-major integer matrix product `Σₖ left[i,k] *
    right[k,j]`, stored via `Int64.ofInt`. Incompatible raw shapes use
    a proof-junk contracted length and are unreachable from verified
    callers. -/
@[python_prim_inline
  "(np.asarray({2}).astype('float64') @ np.asarray({3}).astype('float64')).astype('int64')"]
def RawNDArray.matMulInt64Lattice
    (D M : Nat) (left right : RawNDArray Int64) : RawNDArray Int64 :=
  RawNDArray.matMulInt64LatticeModel D M left right

/-! ### Float binary cellwise kernels

Total same-shape-by-left kernel. Output shape is `a.shape`; output
data length is `a.shape.natProd` by construction (via `List.ofFn`),
so the kernel is unconditionally `Valid` — `metadata_sound` does not
need same-shape (which is undecidable from public control metadata
alone, since the leading-axis count varies between runs). The
`*_eq_zipWith` bridges (which use the general `RawNDArray.zipWith`
definition) relate this total kernel to the ordinary zip semantics. -/

/-- Element-wise float subtraction `a - b`. The Lean body remains total
    by-left for proof convenience; verified rule execution only reaches
    this raw boundary after same-shape checks, where it is ordinary numpy
    subtraction. -/
@[python_prim_inline "({0} - {1})"]
def RawNDArray.subFloat (a b : RawNDArray Float) : RawNDArray Float :=
  RawNDArray.subFloatModel a b

/-- Element-wise float multiplication `a * b`. The Lean body remains total
    by-left for proof convenience; verified rule execution only reaches
    this raw boundary after same-shape checks, where it is ordinary numpy
    multiplication. -/
@[python_eval_context "np.errstate(over='ignore', invalid='ignore', divide='ignore')",
  python_prim_inline "({0} * {1})"]
def RawNDArray.mulFloat (a b : RawNDArray Float) : RawNDArray Float :=
  RawNDArray.mulFloatModel a b

/-! ### Rank-3 axis-0 broadcast multiply

For rank-3 inputs of shapes `[B, D, 1]` and `[B, 1, M]`, the
broadcast-outer kernel produces `[B, D, M]`. Used by the row-wise
priv@pub float broadcast `out[b, i, j] = a[b, i, 0] * b[b, 0, j]`.
The `*_splitAxis0` bridge stays in the hub because it depends on
`flatten_block_extract` defined upstream. -/

/-- Per-row broadcast outer product NOT flattened. For rank-3
    inputs of shapes `[B, D, 1]` and `[B, 1, M]`, produces a rank-3
    output of shape `[B, D, M]` where row `b` is
    `(a[b].outerNotFlat b[b])`.

    Python kernel: numpy multiply broadcasts `(B, D, 1)` against
    `(B, 1, M)` to `(B, D, M)` natively — no separate kernel needed. -/
@[python_eval_context "np.errstate(over='ignore', invalid='ignore', divide='ignore')",
  python_prim_inline "({0} * {1})"]
def RawNDArray.broadcastMulRank3 (a b : RawNDArray Float) :
    RawNDArray Float :=
  let D := (a.shape[1]?).getD 0
  let M := (b.shape[2]?).getD 0
  RawNDArray.mapAxis0BinaryRank3 D M
    (RawNDArray.singleRowBroadcastOuterAt D M) a b

/-! ### Binary axis-0 map helpers + per-row feature-axis concat -/

/-! ### Per-row feature-axis concat -/

/-- Per-row feature-axis concat. Total by-left kernel (data length
    determined by `D1 + D2` per row via `List.ofFn`), unconditionally
    Valid. The Python boundary is exactly numpy `concatenate(axis=1)`;
    row-wise proof helpers model its axis-1 structure. -/
@[python_prim_inline "np.concatenate([{0}, {1}], axis=1)"]
def RawNDArray.concatAxis1Float (a b : RawNDArray Float) : RawNDArray Float :=
  let D1 := (a.shape[1]?).getD 0
  let D2 := (b.shape[1]?).getD 0
  RawNDArray.mapAxis0Binary (D1 + D2) (RawNDArray.singleRowConcatAt D1 D2) a b

/-- Numpy row-broadcast subtract for `[B, D] - [B, 1]`. -/
@[python_prim_inline "({0} - {1})"]
def RawNDArray.subByRowsKeepdimsFloat (a rows : RawNDArray Float) :
    RawNDArray Float :=
  let D := (a.shape[1]?).getD 0
  RawNDArray.mapAxis0Binary D (RawNDArray.singleRowSubKeepdimFloat D) a rows

/-- Warning-free row-broadcast divide for `[B, D] / [B, 1]`.
    Private zero denominators are totalized to the numerator row instead
    of raising/logging private-data-dependent divide warnings. -/
@[python_prim_inline "np.divide(np.asarray({0}), np.asarray({1}), out=np.array({0}, copy=True), where=(np.asarray({1}) != 0))"]
def RawNDArray.divByRowsKeepdimsFloat (a rows : RawNDArray Float) :
    RawNDArray Float :=
  let D := (a.shape[1]?).getD 0
  RawNDArray.mapAxis0Binary D (RawNDArray.singleRowDivKeepdimFloat D) a rows

/-! ### Int64 → UInt64 dtype cast

`np.ndarray.astype('uint64')` on int64 input. Per-cell mapping is
`Int64.toUInt64` (numpy wraparound semantics: negative int64 → large
uint64). This is a raw numpy boundary; the verified rule that wraps it
lives in `Rules/NDArray.lean`. -/

@[python_prim_inline "{0}.astype('uint64')"]
def RawNDArray.castInt64ToUInt64 (x : RawNDArray Int64) : RawNDArray UInt64 :=
  ⟨x.shape, x.data.map (fun c => c.toUInt64)⟩

/-- One-op uint64 upper clip with an erased native-range premise. The public
    total wrapper in `Derived.lean` returns the input unchanged when `upper`
    exceeds `UInt64.max`, keeping scalar saturation policy outside the raw
    NumPy boundary. -/
@[python_prim_inline "np.clip({0}, 0, {1})"]
def RawNDArray.clipUInt64UpperBounded (x : RawNDArray UInt64) (upper : ℕ)
    (_hupper : upper < UInt64.size) :
    RawNDArray UInt64 :=
  ⟨x.shape, x.data.map (fun c =>
    if c.toNat ≤ upper then c else UInt64.ofNat upper)⟩

/-! ### Row gather via uint64 labels

`out[i] = table[labels[i]]` — `np.ndarray.__getitem__` with an
integer-array index, producing a rank-2 buffer of shape
`[labels.data.length, D]`. This is the raw public-table gather
boundary used by the verified label gather rule. -/

/-- Build the gathered rank-2 buffer from a rank-2 `float64` table and
    a rank-1 `uint64` label buffer. Output shape is `[N, D]` where
    `N = labels.data.length` and `D` is supplied by the caller from
    the table's `pshape`. -/
@[python_prim_inline "{0}[{2}]"]
def RawNDArray.gatherRows (table : RawNDArray Float) (D : ℕ)
    (labels : RawNDArray UInt64) : RawNDArray Float :=
  RawNDArray.gatherRowsModel table D labels

/-! ### List and scalar representation boundaries -/

namespace NDArrayListPrim

/-- Materialize a one-dimensional native int64 ndarray from admitted ints. -/
@[python_prim_inline "np.asarray({0}, dtype='int64')"]
def int64FromIntList (xs : List Int) : RawNDArray Int64 :=
  int64FromIntListModel xs

end NDArrayListPrim

/-- Cell-wise max normalized to a Python float scalar. -/
@[python_prim_inline "float((lambda x: (lambda m: (0.0 if np.any((x == 0) & ~np.signbit(x)) else -0.0) if m == 0 else m)(x.max(initial=-np.inf)))({0}))"]
def RawNDArray.maxFloatCells (x : RawNDArray Float) : Float :=
  x.maxFloatCellsModel

/-- Native int64 sum normalized to an unbounded Python int. -/
@[python_prim_inline "int({0}.sum())"]
def RawNDArray.sumIntCells (x : RawNDArray Int64) : Int :=
  x.sumIntCellsModel

/-- Float64 sum normalized to a Python float. -/
@[python_prim_inline "float({0}.sum())"]
def RawNDArray.sumFloatCells (x : RawNDArray Float) : Float :=
  x.sumFloatCellsModel

/-- Boolean all reduction normalized to a Python bool. -/
@[python_prim_inline "np.asarray({0}).all().item()"]
def RawNDArray.allRowsBool (rows : RawNDArray Bool) : Bool :=
  rows.allBoolCellsModel

namespace NDArrayScalarPrim

/-- Exact mathematical L1 norm, widening native cells before summation. -/
@[python_prim_inline
  "sum(abs(int(_x)) for _x in np.asarray({0}, dtype='int64').flat)"]
def l1NormInt64Exact (x : RawNDArray Int64) : Int :=
  l1NormInt64ExactModel x

end NDArrayScalarPrim

attribute [reducible]
  RawNDArray.sumColumnsInt64
  RawNDArray.histogramDDInt64
  RawNDArray.sumRowsInt64
  RawNDArray.rowSelfDotInt64
  RawNDArray.sumRowsFloat
  RawNDArray.mulRowsInt
  RawNDArray.floorDivRowsInt
  RawNDArray.ltRowsInt
  RawNDArray.leRowsInt
  RawNDArray.andRowsBool
  RawNDArray.orRowsBool
  RawNDArray.addRowsInt
  RawNDArray.whereRowsInt
  RawNDArray.floorDivBroadcastInt64
  RawNDArray.floorDivBroadcastPositiveInt64
  RawNDArray.floorDivBroadcastPositiveFloorWhereInt64
  RawNDArray.floorDivBroadcastPositiveFloorWhereElseInt64
  RawNDArray.mulElementwiseRowsInt64
  RawNDArray.divBroadcastPositiveFloat
  RawNDArray.maxRowsFloat
  RawNDArray.subBroadcastFloat
  RawNDArray.whereBroadcastInt64
  RawNDArray.whereBroadcastFloat
  RawNDArray.matMulInt64Lattice
  RawNDArray.subFloat
  RawNDArray.mulFloat
  RawNDArray.broadcastMulRank3
  RawNDArray.concatAxis1Float
  RawNDArray.subByRowsKeepdimsFloat
  RawNDArray.divByRowsKeepdimsFloat
  RawNDArray.gatherRows

end PrivJail
