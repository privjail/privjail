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

import PrivJail.Rules.NDArray.Impls.Transpose
import PrivJail.Rules.NDArray.Proofs.Structural
import PrivJail.NDArrayRecordView.Proofs

noncomputable section

namespace PrivJail

/-! ### Rank-2 transpose theorems

These theorems handle the two rank-2 cases where pshape changes under
`swapAxes01`. A non-empty higher-rank pshape suffix requires a distinct
record decomposition argument.

The proofs use data-explicit worker theorems to avoid `x.shape` rewrites
under `swapAxes01`'s dependent match. -/

/-- Length of the rank-2 swap buffer is `n * m`. -/
theorem RawNDArray.swapAxes01Data_rank2_length
    {α : Type} (m n : Nat) (data : List α) (default : α) :
    (RawNDArray.swapAxes01Data m n 1 data default).length = n * m := by
  unfold RawNDArray.swapAxes01Data
  rw [List.length_ofFn, Nat.mul_one]

/-- Rank-2 swap index identity expressed via `getD`: with `innerSize = 1`,
    the swapped buffer at position `k` (for `k < n * m`) reads from the
    original at position `(k % m) * n + k / m` via `getD ... default`. -/
theorem RawNDArray.swapAxes01Data_rank2_get
    {α : Type} (m n : Nat) (data : List α) (default : α)
    (k : Nat) (hk : k < n * m) :
    (RawNDArray.swapAxes01Data m n 1 data default)[k]'(by
      rw [RawNDArray.swapAxes01Data_rank2_length]; exact hk) =
    data.getD ((k % m) * n + k / m) default := by
  unfold RawNDArray.swapAxes01Data
  rw [List.getElem_ofFn]
  show data.getD (k % (m * 1) / 1 * (n * 1) + k / (m * 1) * 1 + k % (m * 1) % 1) default
       = data.getD (k % m * n + k / m) default
  congr 1
  simp [Nat.div_one, Nat.mod_one]

/-- Normal form: for `[.record, .fixed n]` pshape over `⟨[m, n], data⟩`,
    records are simple drop+take slices. -/
private theorem RawNDArray.recordsAlongBottom_record_fixed_normal
    {α : Type} (m n : Nat) (data : List α) :
    RawNDArray.recordsAlongBottom [.record, .fixed n] ⟨[m, n], data⟩ =
    List.ofFn (n := m) fun r =>
      (⟨[n], data.drop (r.val * n) |>.take n⟩ : RawNDArray α) := by
  show RawNDArray.recordsAlongBottom.go [.record, .fixed n] [m, n] data 1 [] = _
  simp only [RawNDArray.recordsAlongBottom.go, List.natProd, Nat.mul_one, List.nil_append, if_true]

/-- Normal form: the unfolded `recordsAlongBottom` for `[.fixed n, .record]`
    on a rank-2 buffer `⟨[n, m], newData⟩` is `List.ofFn m`-many records
    whose data is either `newData.drop(r).take 1` (when `n = 1`) or
    `extractRecord newData n m 1 r` (when `n ≠ 1`). -/
private theorem RawNDArray.recordsAlongBottom_fixed_record_normal
    {α : Type} (m n : Nat) (newData : List α) :
    RawNDArray.recordsAlongBottom [.fixed n, .record] ⟨[n, m], newData⟩ =
    List.ofFn (n := m) fun r =>
      (if n = 1
       then (⟨[n], newData.drop r.val |>.take 1⟩ : RawNDArray α)
       else ⟨[n], extractRecord newData n m 1 r.val⟩) := by
  show RawNDArray.recordsAlongBottom.go [.fixed n, .record] [n, m] newData 1 [] = _
  unfold RawNDArray.recordsAlongBottom.go
  show RawNDArray.recordsAlongBottom.go [.record] [m] newData (1 * n) ([] ++ [n]) = _
  simp only [List.nil_append]
  show RawNDArray.recordsAlongBottom.go [.record] [m] newData (1 * n) [n] = _
  unfold RawNDArray.recordsAlongBottom.go
  simp only [List.natProd, Nat.mul_one, Nat.one_mul, List.append_nil]

theorem RawNDArray.recordsAlongBottom_record_fixed_rank2
    {α : Type} (m n : Nat) (data : List α) :
    RawNDArray.recordsAlongBottom [.record, .fixed n] ⟨[m, n], data⟩ =
    List.ofFn (n := m) fun r =>
      (⟨[n], data.drop (r.val * n) |>.take n⟩ : RawNDArray α) :=
  RawNDArray.recordsAlongBottom_record_fixed_normal m n data

theorem RawNDArray.recordsAlongBottom_fixed_record_rank2
    {α : Type} (m n : Nat) (data : List α) :
    RawNDArray.recordsAlongBottom [.fixed n, .record] ⟨[n, m], data⟩ =
    List.ofFn (n := m) fun r =>
      (if n = 1
       then (⟨[n], data.drop r.val |>.take 1⟩ : RawNDArray α)
       else ⟨[n], extractRecord data n m 1 r.val⟩) :=
  RawNDArray.recordsAlongBottom_fixed_record_normal m n data

/-- `take 1` of `drop k` is the singleton list `[l[k]]` (when `k` is in bounds). -/
private theorem List.take_one_drop_eq_singleton {α : Type} (l : List α) (k : Nat)
    (hk : k < l.length) :
    (l.drop k).take 1 = [l[k]'hk] := by
  apply List.ext_getElem
  · rw [List.length_take, List.length_drop, List.length_singleton]
    apply Nat.min_eq_left; omega
  · intro i hi _
    rw [List.length_take, List.length_drop] at hi
    have h1 : i < 1 := by
      have : i < min 1 (l.length - k) := hi
      omega
    have hi0 : i = 0 := by omega
    subst hi0
    rw [List.getElem_take, List.getElem_drop, List.getElem_singleton]
    show l[k + 0]'_ = l[k]'_
    simp

/-- Flatten of an `ofFn n (fun o => [x o])` (singletons) equals
    `ofFn n (fun o => x o)`. Pure list lemma — induction on `n`. -/
private theorem List.flatten_ofFn_singleton {α : Type} (n : Nat)
    (f : Fin n → α) :
    (List.ofFn (n := n) fun o : Fin n => [f o]).flatten =
    List.ofFn (n := n) f := by
  induction n with
  | zero => simp
  | succ N ih =>
      rw [List.ofFn_succ, List.flatten_cons, List.singleton_append,
          List.ofFn_succ]
      congr 1
      exact ih (fun o => f ⟨o.val + 1, by omega⟩)

/-- `take n (drop k l)` characterized as `ofFn n` getElem when in bounds. -/
private theorem List.take_drop_eq_ofFn {α : Type} (l : List α) (k n : Nat)
    (h : k + n ≤ l.length) :
    (l.drop k).take n =
    List.ofFn (n := n) fun i : Fin n => l[k + i.val]'(by
      have : i.val < n := i.isLt
      omega) := by
  apply List.ext_getElem
  · rw [List.length_take, List.length_drop, List.length_ofFn]
    apply Nat.min_eq_left; omega
  · intro i hi _
    rw [List.length_take, List.length_drop] at hi
    rw [List.getElem_take, List.getElem_drop, List.getElem_ofFn]

/-- For rank-2 with `n = 1`, the swap buffer equals `data.take m` element-wise. -/
private theorem RawNDArray.swapAxes01Data_n_eq_one
    {α : Type} (m : Nat) (data : List α) (default : α)
    (hvalid : data.length = m * 1) :
    RawNDArray.swapAxes01Data m 1 1 data default = data.take m := by
  apply List.ext_getElem
  · rw [RawNDArray.swapAxes01Data_rank2_length, List.length_take, hvalid]
    rw [Nat.one_mul, Nat.mul_one, Nat.min_self]
  · intro k h₁ _
    rw [RawNDArray.swapAxes01Data_rank2_length] at h₁
    have hk : k < m := by rw [Nat.one_mul] at h₁; exact h₁
    have hidx_lt : k < 1 * m := by rw [Nat.one_mul]; exact hk
    have key := RawNDArray.swapAxes01Data_rank2_get m 1 data default k hidx_lt
    rw [List.getElem_take]
    have hbd_d : k < data.length := by rw [hvalid]; omega
    have h2 : data[k]'hbd_d = data.getD k default := List.getElem_eq_getD default
    rw [key, h2]
    have hmod : k % m = k := Nat.mod_eq_of_lt hk
    have hdiv : k / m = 0 := Nat.div_eq_of_lt hk
    rw [hmod, hdiv]; simp

/-- Per-r data equality: for each `r < m`, the LHS-side data list (extracted
    via `swapAxes01Data` + record extraction on `[.fixed n, .record]`)
    equals the RHS-side data list (`data.drop(r*n).take n`).

    Closure sketch:
    - Case `n = 1`: both sides equal `[data[r]]` via
      `swapAxes01Data_rank2_get` (with k=r, % m = r, / m = 0).
    - Case `n ≠ 1`: extractRecord yields `flatten (ofFn n fun o => [newData[o*m + r]])`
      where `newData[o*m + r] = data[r*n + o]` (rank2_get with k=o*m+r,
      % m = r, / m = o). Flatten of singletons via induction on n gives
      `ofFn n fun o => data[r*n + o]`, and `take n (drop (r*n) data)`
      also equals this via `List.ext_getElem`. -/
private theorem RawNDArray.swap_record_data_eq
    {α : Type} (m n : Nat) (data : List α) (default : α)
    (hvalid : data.length = m * n) (r : Nat) (hr : r < m) :
    (if n = 1
     then List.take 1 (List.drop r (RawNDArray.swapAxes01Data m n 1 data default))
     else extractRecord (RawNDArray.swapAxes01Data m n 1 data default) n m 1 r) =
    List.take n (List.drop (r * n) data) := by
  have hm : 0 < m := by
    rcases Nat.eq_zero_or_pos m with h | h
    · subst h; simp at hr
    · exact h
  have hndlen : (RawNDArray.swapAxes01Data m n 1 data default).length = n * m :=
    RawNDArray.swapAxes01Data_rank2_length m n data default
  by_cases hn : n = 1
  · subst hn
    rw [if_pos rfl, Nat.mul_one]
    -- newData (for n = 1) = data.take m
    rw [RawNDArray.swapAxes01Data_n_eq_one m data default hvalid]
    -- (data.take m).drop r |>.take 1 = data.drop r |>.take 1
    have hrm : r + 1 ≤ m := hr
    rw [List.drop_take, List.take_take]
    rw [Nat.min_eq_left (by omega : 1 ≤ m - r)]
  · rw [if_neg hn]
    -- Strategy: both sides equal `List.ofFn (n := n) fun k => data[r*n + k]`.
    -- Bound r*n + k < data.length for k < n.
    have hrk_bd : ∀ k : Fin n, r * n + k.val < data.length := by
      intro k
      have hkn : k.val < n := k.isLt
      have h2 : (r + 1) * n ≤ m * n := Nat.mul_le_mul_right _ hr
      have h3 : (r + 1) * n = r * n + n := by rw [Nat.add_mul, Nat.one_mul]
      rw [hvalid]; omega
    -- RHS = ofFn via List.take_drop_eq_ofFn
    have hrhs : (data.drop (r * n)).take n =
                List.ofFn (n := n) fun k : Fin n => data[r * n + k.val]'(hrk_bd k) := by
      have h_le : r * n + n ≤ data.length := by
        have h2 : (r + 1) * n ≤ m * n := Nat.mul_le_mul_right _ hr
        have h3 : (r + 1) * n = r * n + n := by rw [Nat.add_mul, Nat.one_mul]
        rw [hvalid]; omega
      exact List.take_drop_eq_ofFn data (r * n) n h_le
    rw [hrhs]
    -- LHS: extractRecord = flatten of singletons via take_one_drop_eq_singleton.
    unfold extractRecord
    -- chunk index bound
    have hchunk_bd : ∀ o : Fin n,
        o.val * m + r < (RawNDArray.swapAxes01Data m n 1 data default).length := by
      intro o
      have ho : o.val < n := o.isLt
      have h2 : (o.val + 1) * m ≤ n * m := Nat.mul_le_mul_right _ ho
      have h3 : (o.val + 1) * m = o.val * m + m := by rw [Nat.add_mul, Nat.one_mul]
      rw [hndlen]; omega
    -- Each chunk is a singleton.
    have hchunk : ∀ o : Fin n,
        ((RawNDArray.swapAxes01Data m n 1 data default).drop (o.val * m * 1 + r * 1)).take 1
        = [(RawNDArray.swapAxes01Data m n 1 data default)[o.val * m + r]'(hchunk_bd o)] := by
      intro o
      rw [Nat.mul_one, Nat.mul_one]
      exact List.take_one_drop_eq_singleton _ _ (hchunk_bd o)
    -- Replace chunks with singletons.
    have hofFn_eq : (List.ofFn (n := n) fun o : Fin n =>
            ((RawNDArray.swapAxes01Data m n 1 data default).drop
              (o.val * m * 1 + r * 1)).take 1) =
          List.ofFn (n := n) fun o : Fin n =>
            [(RawNDArray.swapAxes01Data m n 1 data default)[o.val * m + r]'(hchunk_bd o)] := by
      congr 1; funext o; exact hchunk o
    rw [hofFn_eq, List.flatten_ofFn_singleton]
    -- Now: ofFn n (fun o => newData[o*m + r]) = ofFn n (fun k => data[r*n + k])
    apply List.ext_getElem
    · simp
    · intro k hk _
      simp only [List.getElem_ofFn, List.length_ofFn] at hk ⊢
      -- Goal: newData[k*m + r] = data[r*n + k]
      have key := RawNDArray.swapAxes01Data_rank2_get m n data default (k * m + r)
        (by
          have : (k + 1) * m ≤ n * m := Nat.mul_le_mul_right _ hk
          have heq : (k + 1) * m = k * m + m := by rw [Nat.add_mul, Nat.one_mul]
          omega)
      have hmod : (k * m + r) % m = r := by
        rw [Nat.add_comm, Nat.add_mul_mod_self_right]; exact Nat.mod_eq_of_lt hr
      have hdiv : (k * m + r) / m = k := by
        rw [Nat.add_comm, Nat.add_mul_div_right _ _ hm, Nat.div_eq_of_lt hr]; omega
      rw [hmod, hdiv] at key
      have h_data_eq : data[r * n + k]'(hrk_bd ⟨k, hk⟩) = data.getD (r * n + k) default :=
        List.getElem_eq_getD default
      rw [h_data_eq, key]

/-- Data-explicit version: `(swapAxes01 ⟨[m,n], data⟩).recordsAlongBottom [.fixed n, .record]`
    equals `⟨[m,n], data⟩.recordsAlongBottom [.record, .fixed n]`. -/
private theorem RawNDArray.recordsAlongBottom_swapAxes01_record_fixed_data
    {α : Type} (m n : Nat) (data : List α) (default : α)
    (hvalid : data.length = m * n) :
    RawNDArray.recordsAlongBottom [.fixed n, .record]
      (RawNDArray.swapAxes01WithDefault ⟨[m, n], data⟩ default) =
    RawNDArray.recordsAlongBottom [.record, .fixed n] ⟨[m, n], data⟩ := by
  have hswap : RawNDArray.swapAxes01WithDefault ⟨[m, n], data⟩ default =
      ⟨[n, m], RawNDArray.swapAxes01Data m n 1 data default⟩ := rfl
  rw [hswap, RawNDArray.recordsAlongBottom_fixed_record_normal,
      RawNDArray.recordsAlongBottom_record_fixed_normal]
  congr 1; funext r
  -- Goal: (if n = 1 then ⟨[n], ...⟩ else ⟨[n], ...⟩) = ⟨[n], ...⟩
  -- Step 1: push the if inside the struct constructor (data list only)
  have hpush : (if n = 1
       then (⟨[n], (RawNDArray.swapAxes01Data m n 1 data default).drop r.val |>.take 1⟩
              : RawNDArray α)
       else ⟨[n], extractRecord (RawNDArray.swapAxes01Data m n 1 data default) n m 1 r.val⟩) =
       (⟨[n], if n = 1
              then List.take 1 (List.drop r.val (RawNDArray.swapAxes01Data m n 1 data default))
              else extractRecord (RawNDArray.swapAxes01Data m n 1 data default) n m 1 r.val⟩
              : RawNDArray α) := by
    by_cases hn : n = 1
    · simp only [if_pos hn]
    · simp only [if_neg hn]
  rw [hpush]
  -- Goal: ⟨[n], if_expr⟩ = ⟨[n], data.drop(r*n).take n⟩
  congr 1
  exact RawNDArray.swap_record_data_eq m n data default hvalid r.val r.isLt

/-- Dual per-r data equality: swap is on the take/drop side, direct extraction
    on the extractRecord side. Symmetric to `swap_record_data_eq`. -/
theorem RawNDArray.swap_record_data_eq_dual
    {α : Type} (n m : Nat) (data : List α) (default : α)
    (hvalid : data.length = n * m) (r : Nat) (hr : r < m) :
    List.take n (List.drop (r * n) (RawNDArray.swapAxes01Data n m 1 data default)) =
    (if n = 1
     then List.take 1 (List.drop r data)
     else extractRecord data n m 1 r) := by
  have hm : 0 < m := by
    rcases Nat.eq_zero_or_pos m with h | h
    · subst h; simp at hr
    · exact h
  -- length of swap (with m_arg=n, n_arg=m): output length = m * n
  have hndlen : (RawNDArray.swapAxes01Data n m 1 data default).length = m * n :=
    RawNDArray.swapAxes01Data_rank2_length n m data default
  by_cases hn : n = 1
  · subst hn
    rw [if_pos rfl, Nat.mul_one]
    -- LHS: take 1 (drop r newData) where newData = swapAxes01Data 1 m 1 data default
    --      length(newData) = m * 1 = m. For r < m: newData[r] = data[r].
    -- RHS: take 1 (drop r data). Both equal [data[r]].
    have hbd_nd : r < (RawNDArray.swapAxes01Data 1 m 1 data default).length := by
      rw [hndlen]; omega
    have hbd_d : r < data.length := by rw [hvalid]; omega
    rw [List.take_one_drop_eq_singleton _ _ hbd_nd,
        List.take_one_drop_eq_singleton _ _ hbd_d]
    congr 1
    -- newData[r] = data[r]
    have hidx_lt : r < m * 1 := by omega
    have key := RawNDArray.swapAxes01Data_rank2_get 1 m data default r hidx_lt
    -- key: newData[r] = data.getD ((r%1)*m + r/1) default = data.getD (0+r) default = data.getD r default
    have h_data_eq : data[r]'hbd_d = data.getD r default := List.getElem_eq_getD default
    rw [h_data_eq, key]
    show data.getD (r % 1 * m + r / 1) default = data.getD r default
    rw [Nat.mod_one, Nat.div_one]; simp
  · rw [if_neg hn]
    -- Strategy: both sides equal `List.ofFn n (fun k => data[k*m + r])`.
    -- Bound k*m + r < data.length for k < n.
    have hkr_bd : ∀ k : Fin n, k.val * m + r < data.length := by
      intro k
      have hkn : k.val < n := k.isLt
      have h2 : (k.val + 1) * m ≤ n * m := Nat.mul_le_mul_right _ hkn
      have h3 : (k.val + 1) * m = k.val * m + m := by rw [Nat.add_mul, Nat.one_mul]
      have hnm : n * m = m * n := Nat.mul_comm n m
      rw [hvalid]; omega
    -- RHS: extractRecord data n m 1 r = flatten of singletons
    -- Each chunk = [data[o*m + r]]
    have hchunk_rhs : ∀ o : Fin n,
        (data.drop (o.val * m * 1 + r * 1)).take 1 =
        [data[o.val * m + r]'(hkr_bd o)] := by
      intro o
      rw [Nat.mul_one, Nat.mul_one]
      exact List.take_one_drop_eq_singleton _ _ (hkr_bd o)
    -- LHS: take n (drop (r*n) newData) — directly an ofFn via List.take_drop_eq_ofFn
    have hrn_le : r * n + n ≤ (RawNDArray.swapAxes01Data n m 1 data default).length := by
      rw [hndlen]
      have h2 : (r + 1) * n ≤ m * n := Nat.mul_le_mul_right _ hr
      have h3 : (r + 1) * n = r * n + n := by rw [Nat.add_mul, Nat.one_mul]
      omega
    rw [List.take_drop_eq_ofFn (RawNDArray.swapAxes01Data n m 1 data default) (r*n) n hrn_le]
    -- LHS is now: List.ofFn n (fun k : Fin n => newData[r*n + k.val])
    -- For each k: newData[r*n + k] = data[k*m + r] (via swap_get with m_arg=n, n_arg=m)
    --   (r*n + k) % n = k (for k < n)
    --   (r*n + k) / n = r
    --   newData[r*n + k] = data.getD ((k)*m + r) default
    -- RHS: extractRecord -> flatten singletons -> ofFn n (fun k => data[k*m + r])
    unfold extractRecord
    -- Rewrite each chunk of extractRecord to singleton
    have hofFn_eq : (List.ofFn (n := n) fun o : Fin n =>
            (data.drop (o.val * m * 1 + r * 1)).take 1) =
          List.ofFn (n := n) fun o : Fin n =>
            [data[o.val * m + r]'(hkr_bd o)] := by
      congr 1; funext o; exact hchunk_rhs o
    rw [hofFn_eq, List.flatten_ofFn_singleton]
    -- Now: ofFn n (fun k => newData[r*n + k]) = ofFn n (fun k => data[k*m + r])
    apply List.ext_getElem
    · simp
    · intro k hk _
      simp only [List.getElem_ofFn, List.length_ofFn] at hk ⊢
      -- Goal: newData[r * n + k] = data[k * m + r]
      -- Need bound on r * n + k
      have hrnk_in : r * n + k < m * n := by
        have h2 : (r + 1) * n ≤ m * n := Nat.mul_le_mul_right _ hr
        have h3 : (r + 1) * n = r * n + n := by rw [Nat.add_mul, Nat.one_mul]
        omega
      have key := RawNDArray.swapAxes01Data_rank2_get n m data default (r * n + k) hrnk_in
      -- key: newData[r*n + k] = data.getD ((r*n+k) % m_n * m + (r*n+k) / m_n) default
      -- where the first m here is n_arg (which is m in helper signature with m_arg=n, n_arg=m)
      -- Wait let me re-read swapAxes01Data_rank2_get signature
      -- swapAxes01Data_rank2_get m n data default k hk:
      --   (swapAxes01Data m n 1 data default)[k] = data.getD ((k%m)*n + k/m) default
      -- So with m_arg=n, n_arg=m, k=r*n+k:
      --   (swap n m 1 data default)[r*n+k] = data.getD (((r*n+k)%n)*m + (r*n+k)/n) default
      have hn_pos : 0 < n := by
        rcases Nat.eq_zero_or_pos n with h | h
        · subst h; simp at hrnk_in
        · exact h
      have hmod : (r * n + k) % n = k := by
        rw [Nat.add_comm (r * n) k, Nat.add_mul_mod_self_right]; exact Nat.mod_eq_of_lt hk
      have hdiv : (r * n + k) / n = r := by
        rw [Nat.add_comm (r * n) k, Nat.add_mul_div_right _ _ hn_pos, Nat.div_eq_of_lt hk]
        omega
      rw [hmod, hdiv] at key
      have h_data_eq : data[k * m + r]'(hkr_bd ⟨k, hk⟩) = data.getD (k * m + r) default :=
        List.getElem_eq_getD default
      rw [h_data_eq, key]

/-- Data-explicit version: dual direction. -/
private theorem RawNDArray.recordsAlongBottom_swapAxes01_fixed_record_data
    {α : Type} (n m : Nat) (data : List α) (default : α)
    (hvalid : data.length = n * m) :
    RawNDArray.recordsAlongBottom [.record, .fixed n]
      (RawNDArray.swapAxes01WithDefault ⟨[n, m], data⟩ default) =
    RawNDArray.recordsAlongBottom [.fixed n, .record] ⟨[n, m], data⟩ := by
  have hswap : RawNDArray.swapAxes01WithDefault ⟨[n, m], data⟩ default =
      ⟨[m, n], RawNDArray.swapAxes01Data n m 1 data default⟩ := rfl
  rw [hswap, RawNDArray.recordsAlongBottom_record_fixed_normal,
      RawNDArray.recordsAlongBottom_fixed_record_normal]
  congr 1; funext r
  have hpush : (if n = 1
       then (⟨[n], data.drop r.val |>.take 1⟩ : RawNDArray α)
       else ⟨[n], extractRecord data n m 1 r.val⟩) =
       (⟨[n], if n = 1
              then List.take 1 (List.drop r.val data)
              else extractRecord data n m 1 r.val⟩ : RawNDArray α) := by
    by_cases hn : n = 1
    · simp only [if_pos hn]
    · simp only [if_neg hn]
  rw [hpush]
  congr 1
  exact RawNDArray.swap_record_data_eq_dual n m data default hvalid r.val r.isLt

/-- Rank-2 transpose, record at position 0 → position 1:
    For `x` of shape `[m, n]` with pshape `[.record, .fixed n]`,
    the records of the transposed array under pshape `[.fixed n, .record]`
    are the same list as the records of the original. -/
theorem RawNDArray.recordsAlongBottom_swapAxes01_record_fixed
    {x : RawNDArray α} {default : α} {m n : Nat}
    (hvalid : x.Valid) (hsh : x.shape = [m, n]) :
    (x.swapAxes01WithDefault default).recordsAlongBottom [.fixed n, .record] =
    x.recordsAlongBottom [.record, .fixed n] := by
  cases x with | mk shape data =>
  cases hsh
  have hd : data.length = m * n := by
    show data.length = m * n
    have := hvalid
    simp only [Valid, List.natProd, Nat.mul_one] at this
    exact this
  exact recordsAlongBottom_swapAxes01_record_fixed_data m n data default hd

/-- Rank-2 transpose, record at position 1 → position 0. Dual of the above. -/
theorem RawNDArray.recordsAlongBottom_swapAxes01_fixed_record
    {x : RawNDArray α} {default : α} {n m : Nat}
    (hvalid : x.Valid) (hsh : x.shape = [n, m]) :
    (x.swapAxes01WithDefault default).recordsAlongBottom [.record, .fixed n] =
    x.recordsAlongBottom [.fixed n, .record] := by
  cases x with | mk shape data =>
  cases hsh
  have hd : data.length = n * m := by
    show data.length = n * m
    have := hvalid
    simp only [Valid, List.natProd, Nat.mul_one] at this
    exact this
  exact recordsAlongBottom_swapAxes01_fixed_record_data n m data default hd



/-! ### Verified rank-2 transpose rule -/

structure TransposeNDArrayOk (v : PrivNDArray) (out : PrivNDArray) : Type where
  d₁ : PrivDim
  d₂ : PrivDim
  hps : v.pshape = [d₁, d₂]
  hRank : v.value.rankAtLeast2 = true
  hOut : out = transposeNDArrayOutput v d₁ d₂

def transposeNDArrayResult_ok_inv {v : PrivNDArray} {out : PrivNDArray}
    (h : transposeNDArrayResult v = .ok out) : TransposeNDArrayOk v out := by
  unfold transposeNDArrayResult at h
  cases hps : v.pshape with
  | nil => rw [hps] at h; cases h
  | cons d₁ rest =>
      cases rest with
      | nil => rw [hps] at h; cases h
      | cons d₂ rest' =>
          cases rest' with
          | cons _ _ => rw [hps] at h; cases h
          | nil =>
              simp only [hps] at h
              cases hRank : v.value.rankAtLeast2 with
              | false => simp only [hRank] at h; cases h
              | true =>
                  simp only [hRank] at h
                  cases h
                  exact ⟨d₁, d₂, hps, hRank, rfl⟩

/-- Under `hasOneRecordAxis [d₁, d₂]` and rank-2 `shapeValid` constraint
    `shapeValid [d₁, d₂] [s₁, s₂]`, the dim pattern is either
    `(record, fixed s₂)` or `(fixed s₁, record)`. -/
private theorem rank2_record_pattern {d₁ d₂ : PrivDim} {s₁ s₂ : Nat}
    (hsh : shapeValid [d₁, d₂] [s₁, s₂]) (hone : hasOneRecordAxis [d₁, d₂]) :
    (d₁ = .record ∧ d₂ = .fixed s₂) ∨ (d₁ = .fixed s₁ ∧ d₂ = .record) := by
  cases d₁ with
  | record =>
      cases d₂ with
      | record => simp [hasOneRecordAxis] at hone
      | fixed nf2 =>
          left
          refine ⟨rfl, ?_⟩
          -- shapeValid [.record, .fixed nf2] [s₁, s₂] unfolds to (nf2 = s₂) ∧ True
          have : nf2 = s₂ := hsh.1
          rw [this]
  | fixed nf1 =>
      cases d₂ with
      | fixed _ => simp [hasOneRecordAxis] at hone
      | record =>
          right
          refine ⟨?_, rfl⟩
          have : nf1 = s₁ := hsh.1
          rw [this]

theorem RawNDArrayValue.swapAxes01_valid {v : RawNDArrayValue}
    (h : v.Valid) : v.swapAxes01.Valid := by
  cases v <;> exact RawNDArray.swapAxes01_valid_public h

theorem RawNDArrayValue.swapAxes01_shape_swap {v : RawNDArrayValue}
    {m n : Nat} (h : v.shape = [m, n]) :
    v.swapAxes01.shape = [n, m] := by
  cases v <;> exact RawNDArray.swapAxes01_shape_swap_public h

@[simp] theorem RawNDArrayValue.swapAxes01_dtype (v : RawNDArrayValue) :
    v.swapAxes01.dtype = v.dtype := by
  cases v <;> rfl

/-- Records along `[.fixed n, .record]` after a rank-2 axis swap are the
    original records along `[.record, .fixed n]`. -/
theorem RawNDArrayValue.recordsAlongBottom_swapAxes01_record_fixed
    {v : RawNDArrayValue} {m n : Nat}
    (hvalid : v.Valid) (hsh : v.shape = [m, n]) :
    v.swapAxes01.recordsAlongBottom [.fixed n, .record] =
      v.recordsAlongBottom [.record, .fixed n] := by
  cases v with
  | int64 r =>
      show ((r.swapAxes01WithDefault default).recordsAlongBottom _).map _ =
        (r.recordsAlongBottom _).map _
      rw [RawNDArray.recordsAlongBottom_swapAxes01_record_fixed hvalid hsh]
  | float64 r =>
      show ((r.swapAxes01WithDefault default).recordsAlongBottom _).map _ =
        (r.recordsAlongBottom _).map _
      rw [RawNDArray.recordsAlongBottom_swapAxes01_record_fixed hvalid hsh]
  | uint64 r =>
      show ((r.swapAxes01WithDefault default).recordsAlongBottom _).map _ =
        (r.recordsAlongBottom _).map _
      rw [RawNDArray.recordsAlongBottom_swapAxes01_record_fixed hvalid hsh]

/-- Records along `[.record, .fixed n]` after a rank-2 axis swap are the
    original records along `[.fixed n, .record]`. -/
theorem RawNDArrayValue.recordsAlongBottom_swapAxes01_fixed_record
    {v : RawNDArrayValue} {n m : Nat}
    (hvalid : v.Valid) (hsh : v.shape = [n, m]) :
    v.swapAxes01.recordsAlongBottom [.record, .fixed n] =
      v.recordsAlongBottom [.fixed n, .record] := by
  cases v with
  | int64 r =>
      show ((r.swapAxes01WithDefault default).recordsAlongBottom _).map _ =
        (r.recordsAlongBottom _).map _
      rw [RawNDArray.recordsAlongBottom_swapAxes01_fixed_record hvalid hsh]
  | float64 r =>
      show ((r.swapAxes01WithDefault default).recordsAlongBottom _).map _ =
        (r.recordsAlongBottom _).map _
      rw [RawNDArray.recordsAlongBottom_swapAxes01_fixed_record hvalid hsh]
  | uint64 r =>
      show ((r.swapAxes01WithDefault default).recordsAlongBottom _).map _ =
        (r.recordsAlongBottom _).map _
      rw [RawNDArray.recordsAlongBottom_swapAxes01_fixed_record hvalid hsh]

@[simp] theorem PrivNDArrayStorage.swapAxes01_plain (raw : RawNDArrayValue) :
    (PrivNDArrayStorage.plain raw).swapAxes01 = .plain raw.swapAxes01 := rfl

@[simp] theorem PrivNDArrayStorage.swapAxes01_latticeFloat64
    (raw : RawNDArray Int64) (p : NDArrayFloat64LatticeProvenance) :
    (PrivNDArrayStorage.latticeFloat64 raw p).swapAxes01 =
      .latticeFloat64 raw.swapAxes01 p := rfl

theorem PrivNDArrayStorage.swapAxes01_value
    {storage : PrivNDArrayStorage} {m n : Nat}
    (hvalid : storage.value.Valid) (hshape : storage.value.shape = [m, n]) :
    storage.swapAxes01.value = storage.value.swapAxes01 := by
  cases storage with
  | plain raw => rfl
  | latticeFloat64 raw p =>
      have hraw_valid : raw.Valid :=
        RawNDArray.valid_of_descaleInt64ToFloat64_valid hvalid
      have hraw_shape : raw.shape = [m, n] := by
        have h := hshape
        rw [PrivNDArrayStorage.value_latticeFloat64,
          RawNDArrayValue.shape_float64,
          RawNDArray.descaleInt64ToFloat64_shape] at h
        exact h
      simp [PrivNDArrayStorage.value,
        RawNDArrayValue.swapAxes01,
        RawNDArray.descaleInt64ToFloat64_swapAxes01 raw p.k hraw_valid hraw_shape]

theorem PrivNDArrayStorage.records_swapAxes01_record_fixed
    (storage : PrivNDArrayStorage) {m n : Nat}
    (hvalid : storage.value.Valid) (hshape : storage.value.shape = [m, n]) :
    storage.swapAxes01.records [.fixed n, .record] =
      storage.records [.record, .fixed n] := by
  cases storage with
  | plain raw =>
      exact RawNDArrayValue.recordsAlongBottom_swapAxes01_record_fixed hvalid hshape
  | latticeFloat64 raw p =>
      have hraw_valid : raw.Valid :=
        RawNDArray.valid_of_descaleInt64ToFloat64_valid hvalid
      have hraw_shape : raw.shape = [m, n] := by
        have h := hshape
        rw [PrivNDArrayStorage.value_latticeFloat64,
          RawNDArrayValue.shape_float64,
          RawNDArray.descaleInt64ToFloat64_shape] at h
        exact h
      simp [PrivNDArrayStorage.records]
      exact congrArg (List.map RawNDArrayValue.int64)
        (RawNDArray.recordsAlongBottom_swapAxes01_record_fixed hraw_valid hraw_shape)

theorem PrivNDArrayStorage.records_swapAxes01_fixed_record
    (storage : PrivNDArrayStorage) {m n : Nat}
    (hvalid : storage.value.Valid) (hshape : storage.value.shape = [m, n]) :
    storage.swapAxes01.records [.record, .fixed m] =
      storage.records [.fixed m, .record] := by
  cases storage with
  | plain raw =>
      exact RawNDArrayValue.recordsAlongBottom_swapAxes01_fixed_record hvalid hshape
  | latticeFloat64 raw p =>
      have hraw_valid : raw.Valid :=
        RawNDArray.valid_of_descaleInt64ToFloat64_valid hvalid
      have hraw_shape : raw.shape = [m, n] := by
        have h := hshape
        rw [PrivNDArrayStorage.value_latticeFloat64,
          RawNDArrayValue.shape_float64,
          RawNDArray.descaleInt64ToFloat64_shape] at h
        exact h
      simp [PrivNDArrayStorage.records]
      exact congrArg (List.map RawNDArrayValue.int64)
        (RawNDArray.recordsAlongBottom_swapAxes01_fixed_record hraw_valid hraw_shape)

theorem PrivNDArrayStorage.swapAxes01_controlRel
    {storage storage' : PrivNDArrayStorage}
    (h : PrivNDArrayStorage.ControlRel storage storage') :
    PrivNDArrayStorage.ControlRel storage.swapAxes01 storage'.swapAxes01 := by
  cases storage with
  | plain raw =>
      cases storage' with
      | plain raw' => trivial
      | latticeFloat64 raw' p' => simp [PrivNDArrayStorage.ControlRel] at h
  | latticeFloat64 raw p =>
      cases storage' with
      | plain raw' => simp [PrivNDArrayStorage.ControlRel] at h
      | latticeFloat64 raw' p' =>
          simp [PrivNDArrayStorage.ControlRel] at h ⊢
          exact h

def transposeNDArrayRuleSound :
    RuleSoundness transposeNDArrayImpl where
  counter_sound := counter_sound_same (fun _ _ => rfl)
  control_sound := control_sound_same_counter (fun _ _ => rfl) (by
    intro env env' k ctx
    obtain ⟨hps_eq, halign, hdom, hbound, hmaxRecords, hstorage⟩ :=
      ctx.control.lookup .here
    show ResultControlRel .privNDArray
            (transposeNDArrayResult (env.lookup .here))
            (transposeNDArrayResult (env'.lookup .here))
    unfold transposeNDArrayResult
    rw [hps_eq]
    cases hps' : (env'.lookup .here).pshape with
    | nil => rfl
    | cons d₁ rest =>
        cases rest with
        | nil => rfl
        | cons d₂ rest' =>
            cases rest' with
            | cons _ _ => rfl
            | nil =>
                have hsh : shapeValid [d₁, d₂] (env.lookup .here).value.shape := by
                  have h := (ctx.valid.metadata (ty := .privNDArray) .here).shape.2.1
                  rw [hps_eq, hps'] at h
                  exact h
                have hsh' : shapeValid [d₁, d₂] (env'.lookup .here).value.shape := by
                  have h := (ctx.valid'.metadata (ty := .privNDArray) .here).shape.2.1
                  rw [hps'] at h
                  exact h
                obtain ⟨s₁, s₂, hshape⟩ := shapeValid_rank2_eq hsh
                obtain ⟨s₁', s₂', hshape'⟩ := shapeValid_rank2_eq hsh'
                have hRank : (env.lookup .here).value.rankAtLeast2 = true := by
                  cases hvalue : (env.lookup .here).value <;>
                    simp [RawNDArrayValue.rankAtLeast2, hvalue] at hshape ⊢ <;>
                    simp [hshape]
                have hRank' : (env'.lookup .here).value.rankAtLeast2 = true := by
                  cases hvalue' : (env'.lookup .here).value <;>
                    simp [RawNDArrayValue.rankAtLeast2, hvalue'] at hshape' ⊢ <;>
                    simp [hshape']
                simp [hRank, hRank', ResultControlRel]
                exact ⟨rfl, halign, hdom, hbound, hmaxRecords,
                  PrivNDArrayStorage.swapAxes01_controlRel hstorage⟩)
  metadata_sound := by
    intro env w c c' envVal happly
    refine ⟨?_, ?_, ?_, ?_⟩
    · -- shape
      have ⟨hvalid₀, hsh₀, hone, hdtc₀⟩ :=
        (envVal.metadata (ty := .privNDArray) .here).shape
      simp only [transposeNDArrayImpl, Prod.mk.injEq] at happly
      obtain ⟨hres, _⟩ := happly
      obtain ⟨d₁, d₂, hps, _hRank, hw⟩ := transposeNDArrayResult_ok_inv hres
      rw [hps] at hsh₀ hone
      obtain ⟨s₁, s₂, hshape⟩ := shapeValid_rank2_eq hsh₀
      subst hw
      have hswap :=
        PrivNDArrayStorage.swapAxes01_value
          (storage := (env.lookup .here).storage) hvalid₀ hshape
      change
        (env.lookup .here).storage.swapAxes01.value.Valid ∧
        shapeValid [d₂, d₁] (env.lookup .here).storage.swapAxes01.value.shape ∧
        hasOneRecordAxis [d₂, d₁] ∧
        (env.lookup .here).storage.swapAxes01.value.dtype =
          (env.lookup .here).domain.dtype
      rw [hswap]
      refine ⟨?_, ?_, ?_, ?_⟩
      · exact RawNDArrayValue.swapAxes01_valid hvalid₀
      · show shapeValid [d₂, d₁] (env.lookup .here).value.swapAxes01.shape
        rw [RawNDArrayValue.swapAxes01_shape_swap hshape]
        exact shapeValid_swap (hshape ▸ hsh₀)
      · exact hasOneRecordAxis_swap hone
      · rw [RawNDArrayValue.swapAxes01_dtype]
        exact hdtc₀
    · -- domain
      have ⟨hvalid₀, hsh₀, hone, hdtc₀⟩ :=
        (envVal.metadata (ty := .privNDArray) .here).shape
      have hdom : MetadataComponent.DomainValid .privNDArray (env.lookup .here) :=
        (envVal.metadata .here).domain
      simp only [transposeNDArrayImpl, Prod.mk.injEq] at happly
      obtain ⟨hres, _⟩ := happly
      obtain ⟨d₁, d₂, hps, _hRank, hw⟩ := transposeNDArrayResult_ok_inv hres
      rw [hps] at hsh₀ hone
      obtain ⟨s₁, s₂, hshape⟩ := shapeValid_rank2_eq hsh₀
      subst hw
      have hswap :=
        PrivNDArrayStorage.swapAxes01_value
          (storage := (env.lookup .here).storage) hvalid₀ hshape
      intro rec hrec
      change rec ∈
        (env.lookup .here).storage.swapAxes01.value.recordsAlongBottom [d₂, d₁]
        at hrec
      rw [hswap] at hrec
      change (∀ rec ∈ (env.lookup .here).value.recordsAlongBottom (env.lookup .here).pshape,
               NDArrayDomain.checkRawRecord (env.lookup .here).domain rec) at hdom
      rcases rank2_record_pattern (hshape ▸ hsh₀) hone with ⟨hd₁, hd₂⟩ | ⟨hd₁, hd₂⟩
      · -- d₁ = .record, d₂ = .fixed s₂
        subst hd₁; subst hd₂
        rw [RawNDArrayValue.recordsAlongBottom_swapAxes01_record_fixed hvalid₀ hshape] at hrec
        rw [hps] at hdom
        exact hdom rec hrec
      · -- d₁ = .fixed s₁, d₂ = .record
        subst hd₁; subst hd₂
        rw [RawNDArrayValue.recordsAlongBottom_swapAxes01_fixed_record hvalid₀ hshape] at hrec
        rw [hps] at hdom
        exact hdom rec hrec
    · -- size: swapAxes01 maps records via per-dtype bridge (same length)
      have ⟨hvalid₀, hsh₀, hone, hdtc₀⟩ :=
        (envVal.metadata (ty := .privNDArray) .here).shape
      simp only [transposeNDArrayImpl, Prod.mk.injEq] at happly
      obtain ⟨hres, _⟩ := happly
      obtain ⟨d₁, d₂, hps, _hRank, hw⟩ := transposeNDArrayResult_ok_inv hres
      rw [hps] at hsh₀ hone
      obtain ⟨s₁, s₂, hshape⟩ := shapeValid_rank2_eq hsh₀
      subst hw
      have hswap :=
        PrivNDArrayStorage.swapAxes01_value
          (storage := (env.lookup .here).storage) hvalid₀ hshape
      have hsz : (env.lookup .here).SizeValid := (envVal.metadata .here).size
      unfold PrivNDArray.SizeValid at hsz ⊢
      change recordsCappedBy (env.lookup .here).maxRecords
        ((env.lookup .here).storage.swapAxes01.value.recordsAlongBottom [d₂, d₁])
      rw [hswap]
      show recordsCappedBy (env.lookup .here).maxRecords _
      apply recordsCappedBy_of_length_eq hsz
      rcases rank2_record_pattern (hshape ▸ hsh₀) hone with ⟨hd₁, hd₂⟩ | ⟨hd₁, hd₂⟩
      · -- d₁ = .record, d₂ = .fixed s₂ → output [.fixed s₂, .record]
        subst hd₁; subst hd₂
        rw [RawNDArrayValue.recordsAlongBottom_swapAxes01_record_fixed hvalid₀ hshape,
            ← hps]
      · -- d₁ = .fixed s₁, d₂ = .record → output [.record, .fixed s₁]
        subst hd₁; subst hd₂
        rw [RawNDArrayValue.recordsAlongBottom_swapAxes01_fixed_record hvalid₀ hshape,
            ← hps]
    · -- provenance: swapAxes01 only reindexes records.
      simp only [transposeNDArrayImpl, Prod.mk.injEq] at happly
      obtain ⟨hres, _⟩ := happly
      obtain ⟨d₁, d₂, hps, _hRank, hw⟩ :=
        transposeNDArrayResult_ok_inv hres
      have ⟨hvalid₀, hsh₀, hone, _hdtc₀⟩ :=
        (envVal.metadata (ty := .privNDArray) .here).shape
      have hstor : (env.lookup .here).ProvenanceValid :=
        (envVal.metadata .here).provenance
      rw [hps] at hsh₀ hone
      obtain ⟨s₁, s₂, hshape⟩ := shapeValid_rank2_eq hsh₀
      subst hw
      rcases rank2_record_pattern (hshape ▸ hsh₀) hone with ⟨hd₁, hd₂⟩ | ⟨hd₁, hd₂⟩
      · subst hd₁; subst hd₂
        unfold PrivNDArray.ProvenanceValid PrivNDArray.StorageValid at hstor ⊢
        cases hs : (env.lookup .here).storage with
        | plain raw =>
            simp [PrivNDArrayStorage.swapAxes01, hs]
        | latticeFloat64 raw p =>
            rw [hs] at hstor
            change (env.lookup .here).storage.value.Valid at hvalid₀
            change (env.lookup .here).storage.value.shape = [s₁, s₂] at hshape
            rw [hs] at hvalid₀ hshape
            simp [PrivNDArrayStorage.swapAxes01, hs] at hstor ⊢
            intro rec hrec
            have hraw_valid :=
              RawNDArray.valid_of_descaleInt64ToFloat64_valid hvalid₀
            have hraw_shape : raw.shape = [s₁, s₂] := by
              simpa [PrivNDArrayStorage.value, RawNDArrayValue.shape_float64,
                RawNDArray.descaleInt64ToFloat64_shape] using hshape
            change rec ∈ RawNDArray.recordsAlongBottom [.fixed s₂, .record]
              (raw.swapAxes01WithDefault default) at hrec
            rw [RawNDArray.recordsAlongBottom_swapAxes01_record_fixed
              hraw_valid hraw_shape] at hrec
            rw [hps] at hstor
            exact hstor rec hrec
      · subst hd₁; subst hd₂
        unfold PrivNDArray.ProvenanceValid PrivNDArray.StorageValid at hstor ⊢
        cases hs : (env.lookup .here).storage with
        | plain raw =>
            simp [PrivNDArrayStorage.swapAxes01, hs]
        | latticeFloat64 raw p =>
            rw [hs] at hstor
            change (env.lookup .here).storage.value.Valid at hvalid₀
            change (env.lookup .here).storage.value.shape = [s₁, s₂] at hshape
            rw [hs] at hvalid₀ hshape
            simp [PrivNDArrayStorage.swapAxes01, hs] at hstor ⊢
            intro rec hrec
            have hraw_valid :=
              RawNDArray.valid_of_descaleInt64ToFloat64_valid hvalid₀
            have hraw_shape : raw.shape = [s₁, s₂] := by
              simpa [PrivNDArrayStorage.value, RawNDArrayValue.shape_float64,
                RawNDArray.descaleInt64ToFloat64_shape] using hshape
            change rec ∈ RawNDArray.recordsAlongBottom [.record, .fixed s₁]
              (raw.swapAxes01WithDefault default) at hrec
            rw [RawNDArray.recordsAlongBottom_swapAxes01_fixed_record
              hraw_valid hraw_shape] at hrec
            rw [hps] at hstor
            exact hstor rec hrec
  bound_sound := by
    intro env env' w w' c c' hinv hrun hrun' hout
    have happly₁ := hrun
    have happly₂ := hrun'
    have ⟨hvalid₀, hsh₀, hone, _⟩ :=
      (hinv.valid.metadata (ty := .privNDArray) .here).shape
    have ⟨hvalid₀', hsh₀', _⟩ :=
      (hinv.valid'.metadata (ty := .privNDArray) .here).shape
    simp only [transposeNDArrayImpl, Prod.mk.injEq] at happly₁ happly₂
    obtain ⟨hres₁, _⟩ := happly₁
    obtain ⟨hres₂, _⟩ := happly₂
    obtain ⟨d₁, d₂, hps, _hRank, hw⟩ := transposeNDArrayResult_ok_inv hres₁
    obtain ⟨d₁', d₂', hps', _hRank', hw'⟩ := transposeNDArrayResult_ok_inv hres₂
    rw [hps] at hsh₀ hone
    rw [hps'] at hsh₀'
    have hpseq : d₁ = d₁' ∧ d₂ = d₂' := by
      have h := hinv.control.lookup (ty := .privNDArray) .here |>.1
      rw [hps, hps'] at h
      injection h with h1 hRest
      injection hRest with h2 _
      exact ⟨h1, h2⟩
    obtain ⟨hd_eq₁, hd_eq₂⟩ := hpseq
    subst hd_eq₁; subst hd_eq₂
    obtain ⟨s₁, s₂, hshape⟩ := shapeValid_rank2_eq hsh₀
    obtain ⟨s₁', s₂', hshape'⟩ := shapeValid_rank2_eq hsh₀'
    subst hw; subst hw'
    obtain ⟨_, hdist⟩ := hinv.bound.boundRel (ty := .privNDArray) .here
    refine ⟨PrivNDArray.ControlRel.bound_eq hout, ?_⟩
    rcases rank2_record_pattern (hshape ▸ hsh₀) hone with ⟨hd₁, hd₂⟩ | ⟨hd₁, hd₂⟩
    · -- d₁ = .record, d₂ = .fixed s₂; output pshape = [.fixed s₂, .record]
      subst hd₁; subst hd₂
      have hs₂_eq : s₂' = s₂ := by
        rw [hshape'] at hsh₀'
        exact hsh₀'.1.symm
      have hshape'_inst : (env'.lookup .here).value.shape = [s₁', s₂] := by
        rw [hshape', hs₂_eq]
      change lcsDist
        ((env.lookup .here).storage.swapAxes01.records [.fixed s₂, .record])
        ((env'.lookup .here).storage.swapAxes01.records [.fixed s₂, .record]) ≤
          (env.lookup .here).bound
      rw [PrivNDArrayStorage.records_swapAxes01_record_fixed
            (storage := (env.lookup .here).storage) hvalid₀ hshape,
          PrivNDArrayStorage.records_swapAxes01_record_fixed
            (storage := (env'.lookup .here).storage) hvalid₀' hshape'_inst]
      simpa [PrivNDArray.records, hps, hps'] using hdist
    · -- d₁ = .fixed s₁, d₂ = .record; output pshape = [.record, .fixed s₁]
      subst hd₁; subst hd₂
      have hs₁_eq : s₁' = s₁ := by
        rw [hshape'] at hsh₀'
        exact hsh₀'.1.symm
      have hshape'_inst : (env'.lookup .here).value.shape = [s₁, s₂'] := by
        rw [hshape', hs₁_eq]
      change lcsDist
        ((env.lookup .here).storage.swapAxes01.records [.record, .fixed s₁])
        ((env'.lookup .here).storage.swapAxes01.records [.record, .fixed s₁]) ≤
          (env.lookup .here).bound
      rw [PrivNDArrayStorage.records_swapAxes01_fixed_record
            (storage := (env.lookup .here).storage) hvalid₀ hshape,
          PrivNDArrayStorage.records_swapAxes01_fixed_record
            (storage := (env'.lookup .here).storage) hvalid₀' hshape'_inst]
      simpa [PrivNDArray.records, hps, hps'] using hdist
  align_sound := (by
    intro env env' w w' k k' hinv hrun hrun' _hout hmono
    have hvalid := hinv.valid
    have h₁ := hrun
    have h₂ := hrun'
    have ⟨hvalid₀, hsh₀, hone, _⟩ :=
      (hvalid.metadata (ty := .privNDArray) .here).shape
    have ⟨hvalid₀', hsh₀', _⟩ :=
      (hinv.valid'.metadata (ty := .privNDArray) .here).shape
    simp only [transposeNDArrayImpl, Prod.mk.injEq] at h₁ h₂
    obtain ⟨hres₁, hc₁⟩ := h₁
    obtain ⟨hres₂, hc₂⟩ := h₂
    cases hc₁; cases hc₂
    obtain ⟨d₁, d₂, hps, _hRank, hw⟩ := transposeNDArrayResult_ok_inv hres₁
    obtain ⟨d₁', d₂', hps', _hRank', hw'⟩ := transposeNDArrayResult_ok_inv hres₂
    rw [hps] at hsh₀ hone
    rw [hps'] at hsh₀'
    have hpseq : d₁ = d₁' ∧ d₂ = d₂' := by
      have h := hinv.control.lookup (ty := .privNDArray) .here |>.1
      rw [hps, hps'] at h
      injection h with h1 hRest
      injection hRest with h2 _
      exact ⟨h1, h2⟩
    obtain ⟨hd_eq₁, hd_eq₂⟩ := hpseq
    subst hd_eq₁; subst hd_eq₂
    obtain ⟨s₁, s₂, hshape⟩ := shapeValid_rank2_eq hsh₀
    obtain ⟨s₁', s₂', hshape'⟩ := shapeValid_rank2_eq hsh₀'
    subst hw; subst hw'
    refine alignPreserved hinv.sourceAlign .here
      .privNDArray .privNDArray id
      rfl rfl ?_hcr ?_hcr'
      (Nat.le_refl _) rfl
      (fun xs ys => by
        simp)
      (fun {σ} (kind : RecordMetricSpec σ) proj Valid _hcoh => by
        simp [RecordMetricSpec.UserMapCoherentOn])
      (fun {σ} (kind : RecordMetricSpec σ) _hmeta => by
        simp [RecordMetricSpec.UserMetadataCoherent])
      hmono trivial
    case _hcr =>
      rcases rank2_record_pattern (hshape ▸ hsh₀) hone with ⟨hd₁, hd₂⟩ | ⟨hd₁, hd₂⟩
      · subst hd₁; subst hd₂
        change (env.lookup .here).storage.swapAxes01.records [.fixed s₂, .record] =
          (env.lookup .here).records.map id
        rw [PrivNDArrayStorage.records_swapAxes01_record_fixed
            (storage := (env.lookup .here).storage) hvalid₀ hshape,
          ← hps]
        simp [PrivNDArray.records]
      · subst hd₁; subst hd₂
        change (env.lookup .here).storage.swapAxes01.records [.record, .fixed s₁] =
          (env.lookup .here).records.map id
        rw [PrivNDArrayStorage.records_swapAxes01_fixed_record
            (storage := (env.lookup .here).storage) hvalid₀ hshape,
          ← hps]
        simp [PrivNDArray.records]
    case _hcr' =>
      rcases rank2_record_pattern (hshape ▸ hsh₀) hone with ⟨hd₁, hd₂⟩ | ⟨hd₁, hd₂⟩
      · have hd₂_inst : (env'.lookup .here).value.shape = [s₁', s₂] := by
          have hh := hsh₀'
          subst hd₁; subst hd₂
          rw [hshape'] at hh
          have hs₂' : s₂ = s₂' := hh.1
          rw [← hs₂'] at hshape'
          exact hshape'
        subst hd₁; subst hd₂
        change (env'.lookup .here).storage.swapAxes01.records [.fixed s₂, .record] =
          (env'.lookup .here).records.map id
        rw [PrivNDArrayStorage.records_swapAxes01_record_fixed
            (storage := (env'.lookup .here).storage) hvalid₀' hd₂_inst,
          ← hps']
        simp [PrivNDArray.records]
      · have hd₁_inst : (env'.lookup .here).value.shape = [s₁, s₂'] := by
          have hh := hsh₀'
          subst hd₁; subst hd₂
          rw [hshape'] at hh
          have hs₁' : s₁ = s₁' := hh.1
          rw [← hs₁'] at hshape'
          exact hshape'
        subst hd₁; subst hd₂
        change (env'.lookup .here).storage.swapAxes01.records [.record, .fixed s₁] =
          (env'.lookup .here).records.map id
        rw [PrivNDArrayStorage.records_swapAxes01_fixed_record
            (storage := (env'.lookup .here).storage) hvalid₀' hd₁_inst,
          ← hps']
        simp [PrivNDArray.records])


end PrivJail
