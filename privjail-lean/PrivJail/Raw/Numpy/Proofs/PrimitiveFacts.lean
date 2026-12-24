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

import PrivJail.Raw.Numpy.Primitive

/-!
  Minimal structural facts shared by RawNDArray proof modules.

  These direct shape/data-length theorems are kept under `Proofs/` so the raw
  module path contains executable boundaries and models only. More extensive
  primitive correspondence facts live in `Proofs/Primitive.lean`.
-/

namespace PrivJail

theorem RawNDArray.subConstFloat_data_length (x : RawNDArray Float) (c : Float) :
    (RawNDArray.subConstFloat x c).data.length = x.data.length := by
  show (x.data.map _).length = _; rw [List.length_map]

theorem RawNDArray.castInt64ToFloat64_data_length (x : RawNDArray Int64) :
    (RawNDArray.castInt64ToFloat64 x).data.length = x.data.length := by
  show (x.data.map _).length = _; rw [List.length_map]

theorem RawNDArray.absInt64_data_length (x : RawNDArray Int64) :
    (RawNDArray.absInt64 x).data.length = x.data.length := by
  show (x.data.map _).length = _; rw [List.length_map]

theorem RawNDArray.signInt64_data_length (x : RawNDArray Int64) :
    (RawNDArray.signInt64 x).data.length = x.data.length := by
  show (x.data.map _).length = _; rw [List.length_map]

theorem RawNDArray.mulScalarIntInt64_data_length (C : Int) (x : RawNDArray Int64) :
    (RawNDArray.mulScalarIntInt64 C x).data.length = x.data.length := by
  show (x.data.map _).length = _; rw [List.length_map]

theorem RawNDArray.floorDivScalarIntInt64_data_length (x : RawNDArray Int64) (D : Int) :
    (RawNDArray.floorDivScalarIntInt64 x D).data.length = x.data.length := by
  show (x.data.map _).length = _; rw [List.length_map]

theorem RawNDArray.mulElementwiseInt64_data_length_of_eq
    {a b : RawNDArray Int64} (hL : a.data.length = b.data.length) :
    (RawNDArray.mulElementwiseInt64 a b).data.length = a.data.length := by
  show (List.zipWith _ _ _).length = _
  rw [List.length_zipWith]; omega

theorem RawNDArray.divScalarFloat_shape (x : RawNDArray Float) (n : Float) :
    (RawNDArray.divScalarFloat x n).shape = x.shape := rfl

theorem RawNDArray.divScalarFloat_data_length (x : RawNDArray Float) (n : Float) :
    (RawNDArray.divScalarFloat x n).data.length = x.data.length := by
  show (x.data.map _).length = _; rw [List.length_map]

theorem RawNDArray.clipUInt64UpperBounded_shape
    (x : RawNDArray UInt64) (upper : ℕ) (hupper : upper < UInt64.size) :
    (RawNDArray.clipUInt64UpperBounded x upper hupper).shape = x.shape := rfl

end PrivJail
