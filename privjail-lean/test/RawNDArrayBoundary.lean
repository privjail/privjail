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

import PrivJail.Raw.Numpy

namespace PrivJail.Raw.NumpyBoundaryTest

private def signedCells : RawNDArray Int64 :=
  ⟨[3], [Int64.minValue, (-3 : Int64), (3 : Int64)]⟩

example :
    (RawNDArray.floorDivScalarIntInt64 signedCells (-1)).data =
      [Int64.minValue, (3 : Int64), (-3 : Int64)] := by
  native_decide

example :
    (RawNDArray.floorDivScalarIntInt64 signedCells 2).data =
      [Int64.ofInt (-4611686018427387904), (-2 : Int64), (1 : Int64)] := by
  native_decide

example :
    (RawNDArray.floorDivScalarIntInt64 signedCells (-2)).data =
      [Int64.ofInt 4611686018427387904, (1 : Int64), (-2 : Int64)] := by
  native_decide

example :
    (RawNDArray.floorDivScalarIntInt64 signedCells 0).data =
      [(0 : Int64), (0 : Int64), (0 : Int64)] := by
  native_decide

example :
    (RawNDArray.flattenRows (⟨[], [(7 : Int64)]⟩ : RawNDArray Int64)).shape = [] := by
  rfl

example :
    (RawNDArray.flattenRows (⟨[0, 3], []⟩ : RawNDArray Int64)).shape = [0, 3] := by
  rfl

example :
    (RawNDArray.flattenRows (⟨[2, 0, 4], []⟩ : RawNDArray Int64)).shape = [2, 0] := by
  rfl

example :
    (RawNDArray.maxFloatCells (⟨[], []⟩ : RawNDArray Float)).toBits =
      0xfff0000000000000 := by
  native_decide

example :
    (RawNDArray.maxFloatCells
      (⟨[2], [Float.ofBits 0x8000000000000000, 0.0]⟩ : RawNDArray Float)).toBits = 0 := by
  native_decide

example :
    (RawNDArray.maxFloatCells
      (⟨[2], [0.0, Float.ofBits 0x8000000000000000]⟩ : RawNDArray Float)).toBits = 0 := by
  native_decide

example :
    (RawNDArray.maxFloatCells
      (⟨[2], [Float.ofBits 0x8000000000000000,
        Float.ofBits 0x8000000000000000]⟩ : RawNDArray Float)).toBits =
      0x8000000000000000 := by
  native_decide

example :
    (RawNDArray.maxFloatCells
      (⟨[2], [1.0, Float.ofBits 0x7ff8000000000042]⟩ : RawNDArray Float)).isNaN := by
  native_decide

private def uintCells : RawNDArray UInt64 :=
  ⟨[2], [(0 : UInt64), UInt64.ofNat (UInt64.size - 1)]⟩

example :
    (RawNDArray.clipUInt64UpperBounded uintCells 0 (by native_decide)).data =
      [(0 : UInt64), (0 : UInt64)] := by
  native_decide

example :
    (RawNDArray.clipUInt64UpperBounded uintCells (UInt64.size - 1)
      (by native_decide)).data = uintCells.data := by
  native_decide

example :
    (RawNDArray.clipUInt64Upper uintCells UInt64.size).data =
      uintCells.data := by
  native_decide

example :
    (RawNDArray.constLikeRowsInt
      (⟨[0, 3], []⟩ : RawNDArray Int) Int64.maxValue.toInt).shape = [0, 3] := by
  rfl

example :
    (RawNDArray.constLikeRowsInt
      (⟨[2, 2], [-3, 0, 7, 11]⟩ : RawNDArray Int) Int64.maxValue.toInt).data =
      List.replicate 4 Int64.maxValue.toInt := by
  rfl

end PrivJail.Raw.NumpyBoundaryTest
