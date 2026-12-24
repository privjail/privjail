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

import PrivJail.Raw.Numpy.Proofs

/-!
  Dynamic-shape ndarray: flat buffer representation with runtime shape
  metadata.

  `RawNDArray α` is a flat list of elements together with a runtime
  shape (list of dimension sizes). Pure data carrier — privacy-axis
  bookkeeping lives in `PrivJail.PrivShape`; helpers that build the
  privjail-aware record view on top live in
  `PrivJail.NDArrayRecordView`. This module is privjail-oblivious
  and talks about leading-axis (axis-0) slices, rows, and batches —
  never about privacy records.

  This file is the public import hub for the split RawNDArray modules:
  `Basic` owns the carrier and core operations, `Model` owns low-level pure
  reference workers, `Primitive` owns reviewed NumPy boundaries,
  `Derived` owns executable compositions, and `Proofs` owns all theorem
  material, including the small shared `Proofs/PrimitiveFacts` layer. Most
  primitive boundaries are one NumPy operation; the few fused boundaries are
  identified individually where an intermediate runtime type is not a stable
  Lean boundary.
-/

namespace PrivJail

/-!
  This namespace intentionally defines no additional declarations.
  Importing `PrivJail.Raw.Numpy` gives downstream modules the raw
  model, primitive numpy boundaries, derived compositions, and proof
  lemmas through the split submodules imported above.

  Record-aware views such as `recordsAlongBottom` live in
  `PrivJail.NDArrayRecordView`, not in the raw layer. The raw
  layer remains privacy-oblivious: it reasons about flat buffers,
  shapes, axis-0 rows, and dtype-specific numpy operations.
-/

end PrivJail
