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

import PrivJail.NDArrayRecordView.Basic

noncomputable section

/-! Operation-neutral theorems for the ndarray record view. -/

namespace PrivJail

/-- Every cell of every record produced by `recordsAlongBottom` is a
    cell of the original buffer (records are drop/take or
    `extractRecord` slices of `data`). Drives per-cell domain facts
    (e.g. the quantize `linf` bound) from buffer-level facts. -/
theorem RawNDArray.recordsAlongBottom_cells_mem {α : Type} (ps : PrivShape)
    (x : RawNDArray α) :
    ∀ rec ∈ x.recordsAlongBottom ps, ∀ c ∈ rec.data, c ∈ x.data := by
  suffices h : ∀ (ps : PrivShape) (shape : List Nat) (data : List α)
      (os : Nat) (osh : List Nat),
      ∀ rec ∈ RawNDArray.recordsAlongBottom.go ps shape data os osh,
      ∀ c ∈ rec.data, c ∈ data from h ps x.shape x.data 1 []
  intro ps
  induction ps with
  | nil =>
      intro shape data os osh rec hrec
      simp [RawNDArray.recordsAlongBottom.go] at hrec
  | cons d rest ih =>
      intro shape data os osh rec hrec c hc
      cases d with
      | record =>
          cases shape with
          | nil => simp [RawNDArray.recordsAlongBottom.go] at hrec
          | cons n restShape =>
              simp only [RawNDArray.recordsAlongBottom.go] at hrec
              rw [List.mem_ofFn] at hrec
              obtain ⟨r, rfl⟩ := hrec
              by_cases hos : os = 1
              · rw [if_pos hos] at hc
                exact List.mem_of_mem_drop (List.mem_of_mem_take hc)
              · rw [if_neg hos] at hc
                -- extractRecord cells: flatten of drop/take slices
                unfold extractRecord at hc
                rw [List.mem_flatten] at hc
                obtain ⟨l, hl, hcl⟩ := hc
                rw [List.mem_ofFn] at hl
                obtain ⟨o, rfl⟩ := hl
                exact List.mem_of_mem_drop (List.mem_of_mem_take hcl)
      | fixed m =>
          cases shape with
          | nil => simp [RawNDArray.recordsAlongBottom.go] at hrec
          | cons dd restShape =>
              exact ih restShape data (os * dd) (osh ++ [dd]) rec hrec c hc

/-- When the record axis is at position 0, `recordsAlongBottom` collapses to `splitAxis0`. -/
theorem RawNDArray.recordsAlongBottom_record_head {rest : PrivShape} (x : RawNDArray α) :
    x.recordsAlongBottom (.record :: rest) = x.splitAxis0 := by
  unfold RawNDArray.recordsAlongBottom RawNDArray.splitAxis0 RawNDArray.recordsAlongBottom.go
  cases x.shape with
  | nil => rfl
  | cons _ _ => rfl

/-- `extractRecord data 1 _ inner r` reduces to the simple drop/take
    slice. The outer dimension is degenerate (single block) and the
    `flatten` of a singleton list is just its head. -/
private theorem extractRecord_outer_one {α : Type}
    (data : List α) (B inner r : ℕ) :
    extractRecord data 1 B inner r =
      (data.drop (r * inner)).take inner := by
  unfold extractRecord
  show (List.ofFn (n := 1) (fun o : Fin 1 =>
      (data.drop (o.val * B * inner + r * inner)).take inner)).flatten =
    (data.drop (r * inner)).take inner
  show ((data.drop (0 * B * inner + r * inner)).take inner :: []).flatten =
    (data.drop (r * inner)).take inner
  simp

/-- `recordsAlongBottom.go` for pshape `pre.map .fixed ++ .record ::
    post.map .fixed` and shape `pre ++ B :: post` reduces to a
    `List.ofFn` over `B` extracting records via `extractRecord`. Used
    by the reshape general-position bridge. Proof inducts on `pre`,
    threading the `os` / `osh` accumulator. -/
private theorem recordsAlongBottom_go_pre_record_post {α : Type}
    (pre : List ℕ) (B : ℕ) (post : List ℕ) (data : List α)
    (os : ℕ) (osh : List ℕ) :
    RawNDArray.recordsAlongBottom.go (α := α)
      (pre.map PrivDim.fixed ++ PrivDim.record :: post.map PrivDim.fixed)
      (pre ++ B :: post) data os osh =
      List.ofFn (n := B) fun r =>
        (⟨osh ++ pre ++ post,
           extractRecord data (os * pre.natProd) B post.natProd r.val⟩
          : RawNDArray α) := by
  induction pre generalizing os osh with
  | nil =>
      simp only [List.nil_append, List.map_nil]
      show RawNDArray.recordsAlongBottom.go (.record :: post.map PrivDim.fixed)
          (B :: post) data os osh =
        List.ofFn (n := B) fun r =>
          (⟨osh ++ [] ++ post, extractRecord data (os * 1) B post.natProd r.val⟩
            : RawNDArray α)
      unfold RawNDArray.recordsAlongBottom.go
      apply List.ext_getElem
      · simp [List.length_ofFn]
      · intro r hi₁ _
        rw [List.length_ofFn] at hi₁
        rw [List.getElem_ofFn, List.getElem_ofFn]
        simp only [List.append_nil, Nat.mul_one]
        by_cases hos : os = 1
        · rw [if_pos hos, hos]
          show (⟨osh ++ post,
              (data.drop (r * post.natProd)).take post.natProd⟩
              : RawNDArray α) = _
          rw [← extractRecord_outer_one data B post.natProd r]
        · rw [if_neg hos]
  | cons d rest ih =>
      show RawNDArray.recordsAlongBottom.go (α := α)
          ((d :: rest).map PrivDim.fixed ++ PrivDim.record :: post.map PrivDim.fixed)
          ((d :: rest) ++ B :: post) data os osh = _
      simp only [List.map_cons, List.cons_append]
      show RawNDArray.recordsAlongBottom.go
          (PrivDim.fixed d :: (rest.map PrivDim.fixed ++ PrivDim.record :: post.map PrivDim.fixed))
          (d :: (rest ++ B :: post)) data os osh = _
      unfold RawNDArray.recordsAlongBottom.go
      show RawNDArray.recordsAlongBottom.go
          (rest.map PrivDim.fixed ++ PrivDim.record :: post.map PrivDim.fixed)
          (rest ++ B :: post) data (os * d) (osh ++ [d]) = _
      rw [ih (os * d) (osh ++ [d])]
      apply List.ext_getElem
      · simp [List.length_ofFn]
      · intro r hi₁ _
        rw [List.length_ofFn] at hi₁
        rw [List.getElem_ofFn, List.getElem_ofFn]
        show (⟨(osh ++ [d]) ++ rest ++ post,
              extractRecord data ((os * d) * rest.natProd) B post.natProd r⟩
              : RawNDArray α)
            = ⟨osh ++ (d :: rest) ++ post,
              extractRecord data (os * (d :: rest).natProd) B post.natProd r⟩
        congr 1
        · -- shape: (osh ++ [d]) ++ rest ++ post = osh ++ (d :: rest) ++ post
          simp [List.append_assoc]
        · -- extractRecord: (os * d) * rest.natProd = os * (d :: rest).natProd
          congr 1
          show (os * d) * rest.natProd = os * (d :: rest).natProd
          show (os * d) * rest.natProd = os * (d * rest.natProd)
          ring

/-- General records-axis bridge: records along
    `mkGeneralPShape pre post` of `⟨pre ++ B :: post, data⟩` equal a
    `List.ofFn` over `B` extracting each record via `extractRecord`
    with `outerSize = pre.natProd`, `innerSize = post.natProd`. -/
theorem RawNDArray.recordsAlongBottom_general_axis {α : Type}
    (pre : List ℕ) (B : ℕ) (post : List ℕ) (data : List α) :
    RawNDArray.recordsAlongBottom (α := α)
      (pre.map PrivDim.fixed ++ PrivDim.record :: post.map PrivDim.fixed)
      ⟨pre ++ B :: post, data⟩ =
      List.ofFn (n := B) fun r =>
        (⟨pre ++ post,
           extractRecord data pre.natProd B post.natProd r.val⟩
          : RawNDArray α) := by
  unfold RawNDArray.recordsAlongBottom
  show RawNDArray.recordsAlongBottom.go _ _ _ 1 [] = _
  rw [recordsAlongBottom_go_pre_record_post pre B post data 1 []]
  simp [List.nil_append]

/-- recordsAlongBottom commutes with element-wise `map` for any pshape.
    The map only rewrites data buffer contents; it preserves slicing structure. -/
theorem RawNDArray.recordsAlongBottom_map (ps : PrivShape) {f : α → β} (x : RawNDArray α) :
    (x.map f).recordsAlongBottom ps = (x.recordsAlongBottom ps).map (RawNDArray.map f) := by
  unfold RawNDArray.recordsAlongBottom
  rw [show (x.map f).shape = x.shape from rfl, show (x.map f).data = x.data.map f from rfl]
  generalize hps : ps = ps' at *
  generalize hsh : x.shape = sh at *
  generalize houter : (1 : Nat) = outerSize at *
  generalize hOuterShape : ([] : List Nat) = outerShape at *
  clear hps hsh houter hOuterShape
  induction ps' generalizing sh outerSize outerShape with
  | nil => rfl
  | cons d restPs ih =>
      cases d with
      | record =>
          cases sh with
          | nil => rfl
          | cons n restShape =>
              simp only [RawNDArray.recordsAlongBottom.go, List.map_ofFn]
              congr 1; funext r
              by_cases h : outerSize = 1
              · simp only [if_pos h]
                show (⟨_, (x.data.map f).drop _ |>.take _⟩ : RawNDArray β) =
                     ⟨_, (x.data.drop _ |>.take _).map f⟩
                congr 1; rw [← List.map_drop, ← List.map_take]
              · simp only [if_neg h]
                show (⟨_, extractRecord (x.data.map f) outerSize n restShape.natProd r.val⟩ :
                       RawNDArray β) =
                     ⟨_, (extractRecord x.data outerSize n restShape.natProd r.val).map f⟩
                congr 1
                unfold extractRecord
                rw [List.map_flatten, List.map_ofFn]
                congr 2
                funext o
                show List.take _ (List.drop _ (List.map f x.data)) = List.map f _
                rw [List.map_take, List.map_drop]
      | fixed _ =>
          cases sh with
          | nil => rfl
          | cons d restShape =>
              show RawNDArray.recordsAlongBottom.go restPs restShape (x.data.map f) _ _ =
                   (RawNDArray.recordsAlongBottom.go restPs restShape x.data _ _).map _
              exact ih restShape _ _

/-- Helper: when every dim in `ps` is `.fixed`, `payloadShape ps` equals the
    runtime shape that `shapeValid` validates against. -/
private theorem payloadShape_eq_shape_of_all_fixed :
    ∀ {ps : PrivShape} {shape : List Nat},
      shapeValid ps shape →
      ps.all (· matches .fixed _) →
      payloadShape ps = shape
  | [], [], _, _ => rfl
  | .fixed _ :: rest, _ :: ns, h, hall => by
      simp only [shapeValid] at h
      obtain ⟨rfl, hrest⟩ := h
      simp only [List.all_cons, Bool.and_eq_true, true_and] at hall
      show _ :: payloadShape rest = _ :: ns
      rw [payloadShape_eq_shape_of_all_fixed hrest hall]
  | .record :: _, _, _, hall => by
      simp only [List.all_cons, Bool.and_eq_true] at hall
      exact absurd hall.1 (by decide)
  | [], _ :: _, h, _ => h.elim
  | .fixed _ :: _, [], h, _ => h.elim

/-- Length of an `extractRecord` slice under a valid flat-buffer size. -/
theorem RawNDArray.extractRecord_length {α : Type}
    (data : List α) (outerSize recSize innerSize recIdx : Nat)
    (hData : data.length = outerSize * recSize * innerSize)
    (hRec : recIdx < recSize) :
    (extractRecord data outerSize recSize innerSize recIdx).length
      = outerSize * innerSize := by
  unfold extractRecord
  rw [List.length_flatten]
  have hMap : List.map List.length (List.ofFn (n := outerSize)
        fun o : Fin outerSize =>
          (data.drop (o.val * recSize * innerSize + recIdx * innerSize)).take innerSize)
        = List.replicate outerSize innerSize := by
    apply List.ext_getElem (by simp)
    intros i hi _
    rw [List.getElem_map, List.getElem_ofFn, List.getElem_replicate,
        List.length_take, List.length_drop]
    have hi' : i < outerSize := by simpa using hi
    have hBound : i * recSize * innerSize + recIdx * innerSize + innerSize
                  ≤ data.length := by
      rw [hData]
      calc i * recSize * innerSize + recIdx * innerSize + innerSize
          = (i * recSize + recIdx + 1) * innerSize := by ring
        _ ≤ outerSize * recSize * innerSize := by
            apply Nat.mul_le_mul_right
            calc i * recSize + recIdx + 1
                ≤ i * recSize + recSize := by omega
              _ = (i + 1) * recSize := by ring
              _ ≤ outerSize * recSize := Nat.mul_le_mul_right _ hi'
    -- Abbreviate products so omega sees opaque atoms.
    set A := i * recSize * innerSize with _hA_def
    set B := recIdx * innerSize with _hB_def
    -- hBound : A + B + innerSize ≤ data.length
    exact Nat.min_eq_left (by omega)
  rw [hMap, List.sum_replicate_nat, Nat.mul_comm]

/-- Records have data length equal to payloadShape.natProd, given parent Valid. -/
theorem RawNDArray.recordsAlongBottom_record_data_length (ps : PrivShape) (x : RawNDArray α)
    (hValid : x.Valid) (hsv : shapeValid ps x.shape) (hone : hasOneRecordAxis ps) :
    ∀ r ∈ x.recordsAlongBottom ps, r.data.length = (payloadShape ps).natProd := by
  unfold RawNDArray.recordsAlongBottom
  suffices ∀ (ps : PrivShape) (shape : List Nat) (data : List α)
      (outerSize : Nat) (outerShape : List Nat),
      shapeValid ps shape →
      hasOneRecordAxis ps →
      data.length = outerSize * shape.natProd →
      outerSize = outerShape.natProd →
      ∀ r ∈ RawNDArray.recordsAlongBottom.go ps shape data outerSize outerShape,
        r.data.length = (outerShape ++ payloadShape ps).natProd by
    intro r hr
    have hLen : x.data.length = 1 * x.shape.natProd := by simpa using hValid
    have := this ps x.shape x.data 1 [] hsv hone hLen rfl r hr
    simpa using this
  intro ps shape data outerSize outerShape hsv hone hData hOuter
  induction ps generalizing shape data outerSize outerShape with
  | nil => cases shape <;> exact fun _ hr => nomatch hr
  | cons d restPs ih =>
      cases shape with
      | nil => cases d <;> exact fun _ hr => hsv.elim
      | cons n restShape =>
          cases d with
          | record =>
              simp only [hasOneRecordAxis] at hone
              simp only [RawNDArray.recordsAlongBottom.go]
              intro r hr
              obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hr
              have hPayload : payloadShape restPs = restShape :=
                payloadShape_eq_shape_of_all_fixed hsv hone
              have hInner : restShape.natProd = (payloadShape (.record :: restPs)).natProd := by
                show restShape.natProd = (payloadShape restPs).natProd
                rw [hPayload]
              have hDataLen : data.length = outerSize * (n * restShape.natProd) := by
                rw [hData]; simp [List.natProd]
              by_cases hOS : outerSize = 1
              · -- Branch: outerSize = 1, record = drop ∘ take innerSize
                simp only [if_pos hOS]
                show ((data.drop (i.val * restShape.natProd)).take restShape.natProd).length
                     = (outerShape ++ payloadShape (.record :: restPs)).natProd
                rw [List.length_take, List.length_drop, hDataLen, hOS, Nat.one_mul]
                rw [List.natProd_append, ← hInner]
                rw [show outerShape.natProd = 1 from by rw [← hOuter, hOS]]
                rw [Nat.one_mul]
                have hi : i.val < n := i.isLt
                have hBound : i.val * restShape.natProd + restShape.natProd
                              ≤ n * restShape.natProd := by
                  calc i.val * restShape.natProd + restShape.natProd
                      = (i.val + 1) * restShape.natProd := by ring
                    _ ≤ n * restShape.natProd := Nat.mul_le_mul_right _ hi
                omega
              · -- Branch: outerSize ≠ 1, record = extractRecord
                simp only [if_neg hOS]
                show (extractRecord data outerSize n restShape.natProd i.val).length
                     = (outerShape ++ payloadShape (.record :: restPs)).natProd
                have hData' : data.length = outerSize * n * restShape.natProd := by
                  rw [hDataLen]; ring
                rw [RawNDArray.extractRecord_length data outerSize n restShape.natProd i.val
                      hData' i.isLt]
                rw [List.natProd_append, ← hInner, ← hOuter]
          | fixed k =>
              simp only [shapeValid] at hsv
              obtain ⟨rfl, hrest⟩ := hsv
              simp only [hasOneRecordAxis] at hone
              simp only [RawNDArray.recordsAlongBottom.go]
              -- Recurse: data.length should remain consistent for the new outerSize.
              have hData' : data.length = outerSize * k * restShape.natProd := by
                rw [hData]; simp [List.natProd]; ring
              have hOuter' : outerSize * k = (outerShape ++ [k]).natProd := by
                rw [List.natProd_append, ← hOuter]; simp [List.natProd]
              intro r hr
              have := ih restShape data (outerSize * k) (outerShape ++ [k])
                hrest hone hData' hOuter' r hr
              -- payloadShape (.fixed k :: restPs) = k :: payloadShape restPs
              show r.data.length = (outerShape ++ payloadShape (.fixed k :: restPs)).natProd
              show r.data.length = (outerShape ++ (k :: payloadShape restPs)).natProd
              rw [this]
              -- (outerShape ++ [k] ++ payloadShape restPs).natProd
              --   = (outerShape ++ (k :: payloadShape restPs)).natProd
              rw [show outerShape ++ k :: payloadShape restPs
                    = (outerShape ++ [k]) ++ payloadShape restPs from by simp]

/-- Every record produced by `recordsAlongBottom` has shape `payloadShape ps`
    (the pshape with the `.record` axis removed). Requires `shapeValid` and
    `hasOneRecordAxis` so the record axis is uniquely located. -/
theorem RawNDArray.recordsAlongBottom_record_shape (ps : PrivShape) (x : RawNDArray α)
    (hsv : shapeValid ps x.shape) (hone : hasOneRecordAxis ps) :
    ∀ r ∈ x.recordsAlongBottom ps, r.shape = payloadShape ps := by
  unfold RawNDArray.recordsAlongBottom
  suffices ∀ (ps : PrivShape) (shape : List Nat) (data : List α)
      (outerSize : Nat) (outerShape prefixFixed : List Nat),
      shapeValid ps shape →
      hasOneRecordAxis ps →
      outerShape = prefixFixed →
      ∀ r ∈ RawNDArray.recordsAlongBottom.go ps shape data outerSize outerShape,
        r.shape = prefixFixed ++ payloadShape ps by
    intro r hr
    have := this ps x.shape x.data 1 [] [] hsv hone rfl r hr
    simpa using this
  intro ps shape data outerSize outerShape prefixFixed hsv hone hOuter
  induction ps generalizing shape data outerSize outerShape prefixFixed with
  | nil => cases shape <;> exact fun _ hr => nomatch hr
  | cons d restPs ih =>
      cases shape with
      | nil => cases d <;> exact fun _ hr => hsv.elim
      | cons n restShape =>
          cases d with
          | record =>
              simp only [hasOneRecordAxis] at hone
              simp only [RawNDArray.recordsAlongBottom.go]
              intro r hr
              obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hr
              have hpayload : payloadShape restPs = restShape :=
                payloadShape_eq_shape_of_all_fixed hsv hone
              split <;> {
                show outerShape ++ restShape = prefixFixed ++ payloadShape (.record :: restPs)
                rw [hOuter, ← hpayload]
                show prefixFixed ++ payloadShape restPs =
                  prefixFixed ++ payloadShape (.record :: restPs)
                rfl
              }
          | fixed k =>
              simp only [shapeValid] at hsv
              obtain ⟨rfl, hrest⟩ := hsv
              simp only [hasOneRecordAxis] at hone
              simp only [RawNDArray.recordsAlongBottom.go]
              intro r hr
              have hOuter' : outerShape ++ [k] = prefixFixed ++ [k] := by rw [hOuter]
              have hrec := ih restShape data (outerSize * k) (outerShape ++ [k]) (prefixFixed ++ [k])
                hrest hone hOuter' r hr
              show r.shape = prefixFixed ++ payloadShape (.fixed k :: restPs)
              show r.shape = prefixFixed ++ (k :: payloadShape restPs)
              rw [hrec]; rw [List.append_assoc]; rfl
/-! ### General records bridge for binary same-shape zipWith -/

/-- `List.zipWith` distributes over `flatten` when the inner blocks
    have matching lengths pairwise. Proven by induction on the outer
    lists; the cons/cons case rewrites
    `zipWith f (x ++ xs.flatten) (y ++ ys.flatten)` into
    `zipWith f x y ++ zipWith f xs.flatten ys.flatten` via
    `List.zipWith_append` (requires `x.length = y.length`). -/
private theorem List.zipWith_flatten_of_pairwise_lengths
    {α β γ : Type _} (f : α → β → γ)
    (xss : List (List α)) (yss : List (List β))
    (hblocks : ∀ i (_ : i < xss.length) (_ : i < yss.length),
      (xss[i]).length = (yss[i]).length) :
    (List.zipWith (fun xs ys => List.zipWith f xs ys) xss yss).flatten =
      List.zipWith f xss.flatten yss.flatten := by
  induction xss generalizing yss with
  | nil => simp
  | cons x xs ih =>
      cases yss with
      | nil => simp
      | cons y ys =>
          have hxy : x.length = y.length := by
            have := hblocks 0 (by simp) (by simp)
            simpa using this
          have htail : ∀ i (_ : i < xs.length) (_ : i < ys.length),
              (xs[i]).length = (ys[i]).length := by
            intro i hx hy
            have := hblocks (i + 1) (by simpa using hx) (by simpa using hy)
            simpa using this
          simp only [List.zipWith_cons_cons, List.flatten_cons]
          rw [List.zipWith_append hxy, ih ys htail]

/-- `extractRecord` distributes over `List.zipWith` when both buffers
    have the same length. Uses `drop_zipWith` and `take_zipWith` per
    block, then `zipWith_flatten_of_pairwise_lengths` to merge. -/
private theorem RawNDArray.extractRecord_zipWith
    {α β γ : Type _} (f : α → β → γ)
    (dataA : List α) (dataB : List β)
    (outerSize recSize innerSize recIdx : Nat)
    (hlen : dataA.length = dataB.length) :
    extractRecord (List.zipWith f dataA dataB) outerSize recSize innerSize recIdx =
      List.zipWith f
        (extractRecord dataA outerSize recSize innerSize recIdx)
        (extractRecord dataB outerSize recSize innerSize recIdx) := by
  unfold extractRecord
  conv_lhs =>
    rw [show (List.ofFn (n := outerSize) fun o : Fin outerSize =>
            ((List.zipWith f dataA dataB).drop
                (o.val * recSize * innerSize + recIdx * innerSize)).take innerSize) =
          (List.zipWith (fun xs ys => List.zipWith f xs ys)
            (List.ofFn (n := outerSize) fun o : Fin outerSize =>
              (dataA.drop (o.val * recSize * innerSize + recIdx * innerSize)).take innerSize)
            (List.ofFn (n := outerSize) fun o : Fin outerSize =>
              (dataB.drop (o.val * recSize * innerSize + recIdx * innerSize)).take innerSize))
          from by
            apply List.ext_getElem
            · simp [List.length_ofFn, List.length_zipWith]
            · intro i hi _
              rw [List.length_ofFn] at hi
              simp only [List.getElem_ofFn, List.getElem_zipWith,
                List.getElem_ofFn]
              rw [List.drop_zipWith, List.take_zipWith]]
  apply List.zipWith_flatten_of_pairwise_lengths
  intro i hxA _hxB
  rw [List.length_ofFn] at hxA
  simp only [List.getElem_ofFn, List.length_take, List.length_drop, hlen]

/-- recordsAlongBottom commutes with same-shape element-wise zipWith
    for any pshape. Mirrors `recordsAlongBottom_map`; the `.record`
    arm with `outerSize ≠ 1` uses `extractRecord_zipWith`. -/
theorem RawNDArray.recordsAlongBottom_zipWith {α β γ : Type _}
    (ps : PrivShape) (f : α → β → γ) (a : RawNDArray α) (b : RawNDArray β)
    (ha : a.Valid) (hb : b.Valid) (hsh : a.shape = b.shape) :
    (a.zipWith f b).recordsAlongBottom ps =
      List.zipWith (fun ra rb => ra.zipWith f rb)
        (a.recordsAlongBottom ps) (b.recordsAlongBottom ps) := by
  unfold RawNDArray.recordsAlongBottom
  rw [show (a.zipWith f b).shape = a.shape from rfl,
      show (a.zipWith f b).data = a.data.zipWith f b.data from rfl,
      hsh]
  have hlen : a.data.length = b.data.length := by
    rw [show a.data.length = a.shape.natProd from ha,
        show b.data.length = b.shape.natProd from hb, hsh]
  suffices h : ∀ (ps' : PrivShape) (shape : List Nat) (outerSize : Nat) (outerShape : List Nat),
      RawNDArray.recordsAlongBottom.go ps' shape (a.data.zipWith f b.data)
          outerSize outerShape
        = List.zipWith (fun ra rb => ra.zipWith f rb)
            (RawNDArray.recordsAlongBottom.go ps' shape a.data outerSize outerShape)
            (RawNDArray.recordsAlongBottom.go ps' shape b.data outerSize outerShape) by
    exact h ps b.shape 1 []
  intro ps' shape
  induction ps' generalizing shape with
  | nil => intros; cases shape <;> rfl
  | cons d restPs ih =>
      intro outerSize outerShape
      cases d with
      | record =>
          cases hbsh : shape with
          | nil => rfl
          | cons n restShape =>
              simp only [RawNDArray.recordsAlongBottom.go]
              apply List.ext_getElem
              · simp [List.length_ofFn, List.length_zipWith]
              · intro r hr _
                rw [List.length_ofFn] at hr
                simp only [List.getElem_ofFn, List.getElem_zipWith,
                  List.getElem_ofFn]
                by_cases hoz : outerSize = 1
                · simp only [if_pos hoz]
                  show (⟨_, (a.data.zipWith f b.data).drop _ |>.take _⟩ :
                         RawNDArray γ) =
                       RawNDArray.zipWith f
                         ⟨_, a.data.drop _ |>.take _⟩
                         ⟨_, b.data.drop _ |>.take _⟩
                  unfold RawNDArray.zipWith
                  rw [List.drop_zipWith, List.take_zipWith]
                · simp only [if_neg hoz]
                  show (⟨_, extractRecord (a.data.zipWith f b.data) outerSize n restShape.natProd r⟩ :
                         RawNDArray γ) =
                       RawNDArray.zipWith f
                         ⟨_, extractRecord a.data outerSize n restShape.natProd r⟩
                         ⟨_, extractRecord b.data outerSize n restShape.natProd r⟩
                  unfold RawNDArray.zipWith
                  congr 1
                  exact RawNDArray.extractRecord_zipWith f a.data b.data outerSize n
                    restShape.natProd r hlen
      | fixed _ =>
          cases hbsh : shape with
          | nil => rfl
          | cons d2 restShape =>
              show RawNDArray.recordsAlongBottom.go restPs restShape (a.data.zipWith f b.data) _ _ =
                   List.zipWith _
                     (RawNDArray.recordsAlongBottom.go restPs restShape a.data _ _)
                     (RawNDArray.recordsAlongBottom.go restPs restShape b.data _ _)
              exact ih restShape _ _

/-- `recordsAlongBottom ps x` has length equal to `recordCount ps x.shape`
    whenever the shape is valid against the pshape. Used to derive
    runtime record counts from `SourceAlignInv`-aligned shared sources. -/
theorem RawNDArray.recordsAlongBottom_length (ps : PrivShape) (x : RawNDArray α)
    (h : shapeValid ps x.shape) :
    (x.recordsAlongBottom ps).length = recordCount ps x.shape := by
  unfold RawNDArray.recordsAlongBottom
  suffices ∀ (ps : PrivShape) (shape : List Nat) (data : List α)
      (outerSize : Nat) (outerShape : List Nat),
      shapeValid ps shape →
      (RawNDArray.recordsAlongBottom.go ps shape data outerSize outerShape).length =
        recordCount ps shape from this ps x.shape x.data 1 [] h
  intro ps shape data outerSize outerShape hsv
  induction ps generalizing shape data outerSize outerShape with
  | nil =>
      cases shape with
      | nil => simp [RawNDArray.recordsAlongBottom.go, recordCount]
      | cons _ _ => exact hsv.elim
  | cons d restPs ih =>
      cases shape with
      | nil => cases d <;> exact hsv.elim
      | cons n restShape =>
          cases d with
          | record => simp [RawNDArray.recordsAlongBottom.go, recordCount]
          | fixed k =>
              simp only [shapeValid] at hsv
              obtain ⟨_, hrest⟩ := hsv
              simp only [RawNDArray.recordsAlongBottom.go, recordCount]
              exact ih restShape data (outerSize * n) (outerShape ++ [n]) hrest

/-- `(raw.map proj).recordsAlongBottom ps` has the same length as
    `raw.recordsAlongBottom ps`. -/
theorem RawNDArray.map_recordsAlongBottom_length
    {α β : Type} (ps : PrivShape) (proj : α → β) (raw : RawNDArray α) :
    ((raw.map proj).recordsAlongBottom ps).length =
      (raw.recordsAlongBottom ps).length := by
  rw [RawNDArray.recordsAlongBottom_map, List.length_map]

/-- `(raw.mapRows f).recordsAlongBottom ps` has the same length as
    `raw.recordsAlongBottom ps`, provided the input's shape is
    `shapeValid` against `ps`. -/
theorem RawNDArray.mapRows_recordsAlongBottom_length
    {α : Type} (ps : PrivShape) (f : RawNDArray α → RawNDArray α)
    (raw : RawNDArray α) (hsv : shapeValid ps raw.shape) :
    ((raw.mapRows f).recordsAlongBottom ps).length =
      (raw.recordsAlongBottom ps).length := by
  have hshape : (raw.mapRows f).shape = raw.shape := RawNDArray.mapRows_shape
  rw [RawNDArray.recordsAlongBottom_length _ _ (hshape ▸ hsv : shapeValid ps (raw.mapRows f).shape),
      RawNDArray.recordsAlongBottom_length _ _ hsv, hshape]

end PrivJail
