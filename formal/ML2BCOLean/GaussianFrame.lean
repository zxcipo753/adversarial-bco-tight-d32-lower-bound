module

public import ML2BCOLean.FrameGeometry

/-!
# Section 6.4: Selecting a Good Gaussian Frame (`frameSelectKernel`)

Implements the cloud-selection procedure of Section 6.4 (`main.tex` lines 1356–1369):
1. Uniform index draw (`drawIdxKernel`) over `Fin P.nFrame` using `Uniform[0, 1]` from `StepCoin`.
2. Clipped scalar validation (`evalIdxKernel`) using `⌈L^6 / h^2⌉` fresh reads on real active indices
   (0 plays on stopped/inactive/virtual indices), with scalar clipping bias `≤ h / 16` and
   Azuma–Hoeffding concentration `ℙ(|est - F_t| > h / 8) ≤ exp(-2 L)`.
3. Independent repetition (`iterKernel`, `frameSelDraws = ⌈L^2⌉` draws) keeping the smallest valid
   estimate (`pickBetter`), composed after `frameRunKernel` into `frameSelectKernel`.
4. **Master Theorem (`frameSelectKernel_spec`)**:
   - Deterministic budget `≤ 10 d^3 L^40 / h^2`,
   - Expected active cost `≤ 20 d^3 L^34 / h`,
   - Measurable success event `S_good` with `ℙ(S_goodᶜ) ≤ exp(-L)` on which `frameSelectKernel`
     outputs `(true, m, A)` satisfying `GoodFrame P f c m A` simultaneously for every warm start
     `c ∈ UnitBall d` with `f c ≤ f_0 + G`.
-/

@[expose] public section

open MeasureTheory ProbabilityTheory Filter Topology Set
open scoped BigOperators RealInnerProductSpace ENNReal NNReal MatrixOrder

namespace ML2BCO

/-! ### Part 1: Uniform Index Draw and Reusable HaltingKernel Combinators -/
section UniformDrawAndCombinators

variable {d : ℕ}

/-- Map `u ∈ [0, 1]` to a uniform index in `Fin n` (for `0 < n`). -/
noncomputable def unifToFin (n : ℕ) (hn : 0 < n) (u : ℝ) : Fin n :=
  ⟨min (Nat.floor (u * (n : ℝ))) (n - 1), by omega⟩

lemma measurable_natFloor : Measurable (Nat.floor : ℝ → ℕ) := by
  intro s _
  have hpre : (Nat.floor : ℝ → ℕ) ⁻¹' s = ⋃ n ∈ s, (Nat.floor : ℝ → ℕ) ⁻¹' {n} := by
    ext x; simp
  rw [hpre]
  refine MeasurableSet.biUnion (Set.to_countable s) fun n _ => ?_
  cases n with
  | zero =>
      have h0 : (Nat.floor : ℝ → ℕ) ⁻¹' {0} = Set.Iio (1 : ℝ) := by
        ext x; simp only [Set.mem_preimage, Set.mem_singleton_iff, Set.mem_Iio]
        constructor
        · intro h; by_contra hge; push Not at hge
          have : 1 ≤ Nat.floor x := (Nat.le_floor_iff (by linarith)).mpr (by exact_mod_cast hge)
          omega
        · intro h; by_cases hx : 0 ≤ x
          · exact Nat.floor_eq_zero.mpr h
          · exact Nat.floor_of_nonpos (le_of_not_ge hx)
      rw [h0]; exact measurableSet_Iio
  | succ k =>
      have hk : (Nat.floor : ℝ → ℕ) ⁻¹' {k + 1} = Set.Ico ((k + 1 : ℕ) : ℝ) (((k + 1 : ℕ) : ℝ) + 1) := by
        ext x; simp only [Set.mem_preimage, Set.mem_singleton_iff, Set.mem_Ico]
        constructor
        · intro h
          have hx : 0 ≤ x := by
            by_contra hlt; push Not at hlt
            have := Nat.floor_of_nonpos hlt.le; omega
          exact (Nat.floor_eq_iff hx).mp h
        · intro ⟨h1, h2⟩
          exact (Nat.floor_eq_iff (le_trans (Nat.cast_nonneg _) h1)).mpr ⟨h1, h2⟩
      rw [hk]; exact measurableSet_Ico

lemma measurable_unifToFin (n : ℕ) (hn : 0 < n) : Measurable (unifToFin n hn) := by
  have hf : Measurable (fun u : ℝ => Nat.floor (u * (n : ℝ))) :=
    measurable_natFloor.comp (measurable_id.mul_const (n : ℝ))
  have hdis : Measurable (fun m : ℕ => (⟨min m (n - 1), by omega⟩ : Fin n)) :=
    measurable_from_top
  exact hdis.comp hf

lemma stepCoinLaw_map_unif (d k : ℕ) :
    (stepCoinLaw d).map (fun c : StepCoin d => c.2.1 k) = unif01 := by
  have h1 : MeasurePreserving (fun c : StepCoin d => c.2) (stepCoinLaw d)
      ((Measure.infinitePi fun _ : ℕ => unif01).prod (ballCoinLaw d)) :=
    MeasureTheory.measurePreserving_snd (μ := Measure.infinitePi fun _ : ℕ => stdGauss d)
      (ν := (Measure.infinitePi fun _ : ℕ => unif01).prod (ballCoinLaw d))
  have h2 : MeasurePreserving (fun p : (ℕ → ℝ) × EuclideanSpace ℝ (Fin d) => p.1)
      ((Measure.infinitePi fun _ : ℕ => unif01).prod (ballCoinLaw d))
      (Measure.infinitePi fun _ : ℕ => unif01) :=
    MeasureTheory.measurePreserving_fst (μ := Measure.infinitePi fun _ : ℕ => unif01)
      (ν := ballCoinLaw d)
  have h3 : MeasurePreserving (fun f : ℕ → ℝ => f k)
      (Measure.infinitePi fun _ : ℕ => unif01) unif01 :=
    _root_.measurePreserving_eval_infinitePi (fun _ : ℕ => unif01) k
  exact ((h3.comp h2).comp h1).map_eq

lemma stepCoinLaw_map_gauss_zero (d : ℕ) :
    (stepCoinLaw d).map (fun c : StepCoin d => c.1 0) = stdGauss d := by
  have hmp : MeasurePreserving (fun c : StepCoin d => c.1 0) (stepCoinLaw d) (stdGauss d) :=
    (_root_.measurePreserving_eval_infinitePi (fun _ : ℕ => stdGauss d) 0).comp
      (MeasureTheory.measurePreserving_fst (μ := Measure.infinitePi fun _ : ℕ => stdGauss d)
        (ν := (Measure.infinitePi fun _ : ℕ => unif01).prod (ballCoinLaw d)))
  exact hmp.map_eq

/-- Exact expectation of `Φ (unifToFin n hn u)` under `unif01` equals the uniform average over `Fin n`. -/
lemma integral_unif01_unifToFin {n : ℕ} (hn : 0 < n) (Φ : Fin n → ℝ) :
    ∫ u, Φ (unifToFin n hn u) ∂unif01 = (n : ℝ)⁻¹ * ∑ k : Fin n, Φ k := by
  have hn_pos : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  have hIco_ae : ∀ᵐ u ∂unif01, u ∈ Set.Ico (0 : ℝ) 1 := by
    have h1 : unif01 (Set.Ico (0 : ℝ) 1)ᶜ = 0 := by
      unfold unif01
      rw [Measure.restrict_apply (measurableSet_Ico.compl)]
      have hsub : (Set.Ico (0 : ℝ) 1)ᶜ ∩ Set.Icc (0 : ℝ) 1 ⊆ {(1 : ℝ)} := by
        intro u ⟨h1, h2, h3⟩
        simp only [Set.mem_compl_iff, Set.mem_Ico, not_and, not_lt] at h1
        exact Set.mem_singleton_iff.mpr (le_antisymm h3 (h1 h2))
      exact measure_mono_null hsub Real.volume_singleton
    exact mem_ae_iff.mpr h1
  let Ik : Fin n → Set ℝ := fun k => Set.Ico ((k.1 : ℝ) / (n : ℝ)) (((k.1 : ℝ) + 1) / (n : ℝ))
  have hpt_ae : (fun u => Φ (unifToFin n hn u)) =ᵐ[unif01]
      fun u => ∑ k : Fin n, (Ik k).indicator (fun _ => Φ k) u := by
    filter_upwards [hIco_ae] with u ⟨hu0, hu1⟩
    have hun_nn : 0 ≤ u * (n : ℝ) := mul_nonneg hu0 hn_pos.le
    have hun_lt : u * (n : ℝ) < (n : ℝ) := by
      calc u * (n : ℝ) < 1 * (n : ℝ) := mul_lt_mul_of_pos_right hu1 hn_pos
        _ = (n : ℝ) := one_mul _
    have hfl_lt : Nat.floor (u * (n : ℝ)) < n := (Nat.floor_lt hun_nn).mpr hun_lt
    let k0 : Fin n := ⟨Nat.floor (u * (n : ℝ)), hfl_lt⟩
    have hu_eq : unifToFin n hn u = k0 := by
      ext; dsimp [unifToFin, k0]; omega
    have hmem : u ∈ Ik k0 := by
      dsimp [Ik, k0]
      constructor
      · rw [div_le_iff₀ hn_pos]; exact Nat.floor_le hun_nn
      · rw [lt_div_iff₀ hn_pos]; exact Nat.lt_floor_add_one (u * (n : ℝ))
    rw [hu_eq, Finset.sum_eq_single k0]
    · simp [Set.indicator, hmem]
    · intro k _ hne
      have hnot : u ∉ Ik k := by
        intro hk
        have hlo : (k.1 : ℝ) ≤ u * (n : ℝ) := (div_le_iff₀ hn_pos).mp hk.1
        have hhi : u * (n : ℝ) < (k.1 : ℝ) + 1 := (lt_div_iff₀ hn_pos).mp hk.2
        have hfl : Nat.floor (u * (n : ℝ)) = k.1 :=
          Nat.floor_eq_iff hun_nn |>.mpr ⟨hlo, hhi⟩
        exact hne (Fin.ext hfl.symm)
      simp [Set.indicator, hnot]
    · intro h; exact absurd (Finset.mem_univ k0) h
  rw [integral_congr_ae hpt_ae]
  have hint_k : ∀ k : Fin n, Integrable ((Ik k).indicator fun _ => Φ k) unif01 := fun k =>
    (integrable_const (Φ k)).indicator measurableSet_Ico
  rw [integral_finsetSum Finset.univ fun k _ => hint_k k]
  have hmeas_k : ∀ k : Fin n, (unif01 (Ik k)).toReal = (n : ℝ)⁻¹ := fun k => by
    unfold unif01
    rw [Measure.restrict_apply measurableSet_Ico]
    have hsub : Ik k ⊆ Set.Icc (0 : ℝ) 1 := by
      intro x ⟨hx1, hx2⟩
      refine ⟨le_trans (div_nonneg (Nat.cast_nonneg k.1) hn_pos.le) hx1, le_trans hx2.le ?_⟩
      rw [div_le_one hn_pos]
      have : k.1 + 1 ≤ n := k.2
      exact_mod_cast this
    rw [Set.inter_eq_left.mpr hsub, Real.volume_Ico]
    have hdiff : ((k.1 : ℝ) + 1) / (n : ℝ) - (k.1 : ℝ) / (n : ℝ) = (n : ℝ)⁻¹ := by
      field_simp [hn_pos.ne']; ring
    rw [hdiff, ENNReal.toReal_ofReal (inv_nonneg.mpr hn_pos.le)]
  have hterm : ∀ k : Fin n, ∫ u, (Ik k).indicator (fun _ => Φ k) u ∂unif01 = (n : ℝ)⁻¹ * Φ k := fun k => by
    rw [integral_indicator_const (Φ k) measurableSet_Ico, smul_eq_mul]
    simpa [Measure.real] using congrArg (· * Φ k) (hmeas_k k)
  simp_rw [hterm, ← Finset.mul_sum]

/-- Lift a `HaltingKernel d N α β` to pass through an auxiliary component `γ` untouched. -/
def HaltingKernel.liftFst {N : ℕ} {α β γ : Type} [MeasurableSpace α] [MeasurableSpace β]
    [MeasurableSpace γ] (K : HaltingKernel d N α β) : HaltingKernel d N (α × γ) (β × γ) where
  State := K.State × γ
  measState := inferInstance
  sm :=
    { act := fun s c => K.sm.act s.1 c
      act_mem := fun s c => K.sm.act_mem s.1 c
      act_meas := K.sm.act_meas.comp ((measurable_fst.comp measurable_fst).prodMk measurable_snd)
      next := fun s c b => (K.sm.next s.1 c b, s.2)
      next_meas := (K.sm.next_meas.comp ((measurable_fst.comp measurable_fst).prodMk measurable_snd)).prodMk
        (measurable_snd.comp measurable_fst) }
  init p := (K.init p.1, p.2)
  init_meas := (K.init_meas.comp measurable_fst).prodMk measurable_snd
  isDone s := K.isDone s.1
  isDone_meas := K.isDone_meas.comp measurable_fst
  isDone_absorbing s c b hs := by
    ext
    · exact K.isDone_absorbing s.1 c b hs
    · rfl
  done_at_N p τ := by
    have hrun : ∀ (k : ℕ) (τ' : Transcript d k),
        (StateMachine.mk
          (fun (s : K.State × γ) c => K.sm.act s.1 c)
          (fun s c => K.sm.act_mem s.1 c)
          (K.sm.act_meas.comp ((measurable_fst.comp measurable_fst).prodMk measurable_snd))
          (fun s c b => (K.sm.next s.1 c b, s.2))
          ((K.sm.next_meas.comp ((measurable_fst.comp measurable_fst).prodMk measurable_snd)).prodMk
            (measurable_snd.comp measurable_fst))).runState (K.init p.1, p.2) τ' =
          (K.sm.runState (K.init p.1) τ', p.2) := by
      intro k; induction k with
      | zero => intro _; rfl
      | succ k ih =>
          intro τ'; dsimp [StateMachine.runState]
          rw [ih (takeTranscript k (Nat.le_succ k) τ')]
    rw [hrun N τ]; exact K.done_at_N p.1 τ
  out s := (K.out s.1, s.2)
  out_meas := (K.out_meas.comp measurable_fst).prodMk measurable_snd

lemma HaltingKernel.liftFst_runState {N : ℕ} {α β γ : Type} [MeasurableSpace α] [MeasurableSpace β]
    [MeasurableSpace γ] (K : HaltingKernel d N α β) (p : α × γ) :
    ∀ {k : ℕ} (τ : Transcript d k),
      K.liftFst.sm.runState (K.liftFst.init p) τ = (K.sm.runState (K.init p.1) τ, p.2)
  | 0, _ => rfl
  | k + 1, τ => by
      dsimp only [StateMachine.runState]
      rw [K.liftFst_runState p (takeTranscript k (Nat.le_succ k) τ)]; rfl

lemma HaltingKernel.liftFst_toBM {N : ℕ} {α β γ : Type} [MeasurableSpace α] [MeasurableSpace β]
    [MeasurableSpace γ] (K : HaltingKernel d N α β) (p : α × γ) :
    K.liftFst.toBM p = K.toBM p.1 := by
  dsimp [HaltingKernel.toBM, StateMachine.toBinarizedMachine]
  congr; funext t h c
  rw [K.liftFst_runState p h]; rfl

lemma HaltingKernel.liftFst_output {N : ℕ} {α β γ : Type} [MeasurableSpace α] [MeasurableSpace β]
    [MeasurableSpace γ] (K : HaltingKernel d N α β) (p : α × γ) (τ : Transcript d N) :
    K.liftFst.output p τ = (K.output p.1 τ, p.2) := by
  dsimp [HaltingKernel.output]; rw [K.liftFst_runState p τ]; rfl

lemma HaltingKernel.liftFst_activeCost {N : ℕ} {α β γ : Type} [MeasurableSpace α] [MeasurableSpace β]
    [MeasurableSpace γ] (K : HaltingKernel d N α β) (p : α × γ)
    (f : EuclideanSpace ℝ (Fin d) → ℝ) (τ : Transcript d N) :
    K.liftFst.activeCost p f τ = K.activeCost p.1 f τ := by
  unfold HaltingKernel.activeCost
  refine Finset.sum_congr rfl fun t _ => ?_
  have hst : K.liftFst.stateAt p t.1 t.2.le τ = (K.stateAt p.1 t.1 t.2.le τ, p.2) :=
    K.liftFst_runState p (takeTranscript t.1 t.2.le τ)
  rw [hst, K.liftFst_toBM p]; rfl

/-- Exact output of `K₁.comp K₂` at a first-halt time `k` of `K₁`. -/
lemma HaltingKernel.comp_output_of_haltEvent {N₁ N₂ : ℕ} {α β γ : Type}
    [MeasurableSpace α] [MeasurableSpace β] [MeasurableSpace γ]
    (K₁ : HaltingKernel d N₁ α β) (K₂ : HaltingKernel d N₂ β γ) (a : α)
    (τ : Transcript d (N₁ + N₂)) (k : Fin (N₁ + 1))
    (hk : takeTranscript k.1 (by have := k.2; omega) τ ∈ K₁.haltEvent a k.1) :
    (K₁.comp K₂).output a τ =
      K₂.output (K₁.out (K₁.sm.runState (K₁.init a) (takeTranscript k.1 (by have := k.2; omega) τ)))
        (sliceTranscript k.1 N₂ (by have := k.2; omega) τ) := by
  have hpre : ∀ (j : ℕ) (hj : j ≤ k.1),
      (K₁.comp K₂).sm.runState ((K₁.comp K₂).init a) (takeTranscript j (by have := k.2; omega) τ) =
        if K₁.isDone (K₁.sm.runState (K₁.init a) (takeTranscript j (by have := k.2; omega) τ)) then
          .inr (K₂.init (K₁.out (K₁.sm.runState (K₁.init a) (takeTranscript j (by have := k.2; omega) τ))))
        else .inl (K₁.sm.runState (K₁.init a) (takeTranscript j (by have := k.2; omega) τ)) := by
    intro j; induction j with
    | zero => intro _; rfl
    | succ j ih =>
        intro hj
        have hj_lt : j < k.1 := Nat.lt_of_succ_le hj
        have hnot : K₁.isDone (K₁.sm.runState (K₁.init a) (takeTranscript j (by have := k.2; omega) τ)) = false :=
          hk.1 ⟨j, hj_lt⟩
        have htake_j : takeTranscript j (Nat.le_succ j) (takeTranscript (j + 1) (by have := k.2; omega) τ) =
            takeTranscript j (by have := k.2; omega) τ := rfl
        change (K₁.comp K₂).sm.next ((K₁.comp K₂).sm.runState ((K₁.comp K₂).init a)
            (takeTranscript j (Nat.le_succ j) (takeTranscript (j + 1) (by have := k.2; omega) τ))) _ _ = _
        rw [htake_j, ih (Nat.le_of_lt hj_lt), hnot]; rfl
  have hinr : ∀ (s₂ : K₂.State) {r : ℕ} (τ₂ : Transcript d r),
      (K₁.comp K₂).sm.runState (.inr s₂) τ₂ = .inr (K₂.sm.runState s₂ τ₂) := by
    intro s₂ r; induction r with
    | zero => intro _; rfl
    | succ r ih => intro τ₂; dsimp only [StateMachine.runState]; rw [ih]; rfl
  have hat_k := hpre k.1 le_rfl
  rw [hk.2] at hat_k; simp only [↓reduceIte] at hat_k
  let rem := N₁ - k.1
  have hsum_len : k.1 + (N₂ + rem) = N₁ + N₂ := by have := k.2; dsimp [rem]; omega
  have hsplit1 : τ = fun i =>
      appendTranscript (takeTranscript k.1 (by have := k.2; omega) τ)
        (appendTranscript (sliceTranscript k.1 N₂ (by have := k.2; omega) τ)
          (sliceTranscript (k.1 + N₂) rem (by dsimp [rem]; have := k.2; omega) τ))
        ⟨i.1, by omega⟩ := by
    funext i; dsimp [appendTranscript, takeTranscript, sliceTranscript]
    split_ifs with h1 h2
    · rfl
    · congr 1; ext; dsimp only; omega
    · congr 1; ext; dsimp only; omega
  have hrun_eq : ∀ (n₁ n₂ : ℕ) (hnm : n₁ = n₂) (s0 : (K₁.comp K₂).State)
      (t1 : Transcript d n₁) (t2 : Transcript d n₂),
      (∀ i : Fin n₁, t1 i = t2 ⟨i.1, hnm ▸ i.2⟩) →
      (K₁.comp K₂).sm.runState s0 t1 = (K₁.comp K₂).sm.runState s0 t2 := by
    intro n₁ n₂ hnm s0 t1 t2 ht; subst hnm; congr 1; exact funext ht
  have htot := hrun_eq (N₁ + N₂) (k.1 + (N₂ + rem)) hsum_len.symm ((K₁.comp K₂).init a) τ _
    (fun i => congrFun hsplit1 i)
  unfold HaltingKernel.output
  rw [htot, (K₁.comp K₂).sm.runState_append, hat_k, hinr, K₂.sm.runState_append,
    K₂.runState_eq_of_isDone (K₂.done_at_N _ _)]
  rfl

/-- Repeat an endomorphism halting kernel `K : HaltingKernel d B α α` `m` times via `comp`. -/
def iterKernel {B : ℕ} {α : Type} [MeasurableSpace α]
    (K : HaltingKernel d B α α) : (m : ℕ) → HaltingKernel d (B * m) α α
  | 0 => HaltingKernel.pure id measurable_id
  | m + 1 => (iterKernel K m).comp K

lemma iterKernel_expected_activeCost_le {B : ℕ} {α : Type} [MeasurableSpace α]
    (K : HaltingKernel d B α α) {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    {S : Set α} {C : ℝ} (hC : 0 ≤ C)
    (hpres : ∀ a ∈ S, ∀ τ : Transcript d B, K.output a τ ∈ S)
    (hstep : ∀ a ∈ S, ∫ τ, K.activeCost a f τ ∂canMeasure (K.toBM a) f ≤ C) :
    ∀ (m : ℕ) (a : α), a ∈ S →
      (∀ τ : Transcript d (B * m), (iterKernel K m).output a τ ∈ S) ∧
      ∫ τ, (iterKernel K m).activeCost a f τ ∂canMeasure ((iterKernel K m).toBM a) f ≤ (m : ℝ) * C
  | 0, a, ha => by
      refine ⟨fun _ => ha, ?_⟩
      have h0 : ∀ τ : Transcript d 0, (iterKernel K 0).activeCost a f τ = 0 := fun _ => by
        simp [iterKernel, HaltingKernel.activeCost]
      simp_rw [h0]
      simp
  | m + 1, a, ha => by
      have hmul : B * (m + 1) = B * m + B := Nat.mul_succ B m
      have ⟨hS_m, hcost_m⟩ := iterKernel_expected_activeCost_le K hf hC hpres hstep m a ha
      refine ⟨fun τ => ?_, ?_⟩
      · let K1 := iterKernel K m
        obtain ⟨k0, hk0_mem, _⟩ := K1.existsUnique_haltEvent a (takeTranscript (B * m) (Nat.le_add_right _ _) τ)
        let τ1 : Transcript d (B * m) := fun i =>
          if h : i.1 < k0.1 then τ ⟨i.1, by have := k0.2; omega⟩ else (((fun _ => 0), (fun _ => 0), 0), false)
        have hst_eq : K1.sm.runState (K1.init a) τ1 =
            K1.sm.runState (K1.init a) (takeTranscript k0.1 (by have := k0.2; omega) τ) := by
          have htk : takeTranscript k0.1 (Nat.le_of_lt_succ k0.2) τ1 =
              takeTranscript k0.1 (by have := k0.2; omega) τ := by
            funext i; dsimp [takeTranscript, τ1]; simp [i.2]
          have hdone : K1.isDone (K1.stateAt a k0.1 (Nat.le_of_lt_succ k0.2) τ1) = true := by
            dsimp [HaltingKernel.stateAt]; rw [htk]; exact hk0_mem.2
          have := K1.stateAt_eq_of_isDone a τ1 (Nat.le_of_lt_succ k0.2) le_rfl hdone
          dsimp [HaltingKernel.stateAt] at this
          have htk_id : takeTranscript (B * m) le_rfl τ1 = τ1 := rfl
          rw [← htk_id, this, htk]
        have hb_mem : K1.out (K1.sm.runState (K1.init a) (takeTranscript k0.1 (by have := k0.2; omega) τ)) ∈ S := by
          rw [← hst_eq]; exact hS_m τ1
        change (K1.comp K).output a τ ∈ S
        rw [HaltingKernel.comp_output_of_haltEvent K1 K a τ k0 hk0_mem]
        exact hpres _ hb_mem _
      · change ∫ τ, ((iterKernel K m).comp K).activeCost a f τ ∂canMeasure (((iterKernel K m).comp K).toBM a) f ≤ _
        rw [HaltingKernel.expected_activeCost_comp (iterKernel K m) K a hf]
        have : IsProbabilityMeasure (canMeasure ((iterKernel K m).toBM a) f) :=
          isProbabilityMeasure_canMeasure _ hf
        have h2 : ∫ τ₁, (∫ τ₂, K.activeCost ((iterKernel K m).output a τ₁) f τ₂
              ∂canMeasure (K.toBM ((iterKernel K m).output a τ₁)) f)
              ∂canMeasure ((iterKernel K m).toBM a) f ≤ C := by
          calc _ ≤ ∫ _τ₁, C ∂canMeasure ((iterKernel K m).toBM a) f :=
                integral_mono_of_nonneg (Filter.Eventually.of_forall fun τ₁ =>
                  integral_nonneg fun τ₂ => K.activeCost_nonneg _ hf τ₂)
                  (integrable_const C)
                  (Filter.Eventually.of_forall fun τ₁ => hstep _ (hS_m τ₁))
            _ = C := by rw [integral_const, probReal_univ, one_smul]
        push_cast; linarith

/-- Inductive probability bound for `iterKernel`: if a bad measurable property `Bad` satisfies
`ℙ(Bad (K.out a)) ≤ p` whenever `¬ Bad a` (and `≤ 1` when `Bad a`), then
`ℙ(Bad (out_m)) ≤ 1_Bad(a) + m * p`. -/
lemma iterKernel_prob_add_le {B : ℕ} {α : Type} [MeasurableSpace α]
    (K : HaltingKernel d B α α) {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    {S Bad : Set α} (hBad_meas : MeasurableSet Bad) {p : ℝ} (hp : 0 ≤ p)
    (hpres : ∀ a ∈ S, ∀ τ : Transcript d B, K.output a τ ∈ S)
    (hstep : ∀ a ∈ S, a ∉ Bad →
      ∫ τ, Bad.indicator (fun _ => (1 : ℝ)) (K.output a τ) ∂canMeasure (K.toBM a) f ≤ p) :
    ∀ (m : ℕ) (a : α), a ∈ S → a ∉ Bad →
      ∫ τ, Bad.indicator (fun _ => (1 : ℝ)) ((iterKernel K m).output a τ)
        ∂canMeasure ((iterKernel K m).toBM a) f ≤ (m : ℝ) * p
  | 0, a, _, hna => by
      have : IsProbabilityMeasure (canMeasure ((iterKernel K 0).toBM a) f) :=
        isProbabilityMeasure_canMeasure _ hf
      have h0 : ∀ τ : Transcript d 0, Bad.indicator (fun _ => (1 : ℝ)) ((iterKernel K 0).output a τ) = 0 :=
        fun _ => by
          change Bad.indicator (fun _ => (1 : ℝ)) a = 0
          simp [Set.indicator, hna]
      simp_rw [h0]; simp
  | m + 1, a, ha, hna => by
      have ih := iterKernel_prob_add_le K hf hBad_meas hp hpres hstep m a ha hna
      have hS_m := (iterKernel_expected_activeCost_le K hf (Nat.cast_nonneg B) hpres
        (fun a _ => by
          have : IsProbabilityMeasure (canMeasure (K.toBM a) f) := isProbabilityMeasure_canMeasure _ hf
          calc ∫ τ, K.activeCost a f τ ∂canMeasure (K.toBM a) f
              ≤ ∫ _τ, (B : ℝ) ∂canMeasure (K.toBM a) f := integral_mono_of_nonneg
                (Filter.Eventually.of_forall fun τ => K.activeCost_nonneg a hf τ) (integrable_const _)
                (Filter.Eventually.of_forall fun τ => K.activeCost_le_budget a hf τ)
            _ = (B : ℝ) := by rw [integral_const, probReal_univ, one_smul]) m a ha).1
      change ∫ τ, Bad.indicator (fun _ => (1 : ℝ)) (((iterKernel K m).comp K).output a τ)
        ∂canMeasure (((iterKernel K m).comp K).toBM a) f ≤ _
      rw [HaltingKernel.integral_comp_out (iterKernel K m) K a hf (measurable_const.indicator hBad_meas)
        (C := 1) (fun y => by by_cases h : y ∈ Bad <;> simp [Set.indicator, h])]
      have : IsProbabilityMeasure (canMeasure ((iterKernel K m).toBM a) f) :=
        isProbabilityMeasure_canMeasure _ hf
      have hpt : ∀ τ₁ : Transcript d (B * m),
          (∫ τ₂, Bad.indicator (fun _ => (1 : ℝ)) (K.output ((iterKernel K m).output a τ₁) τ₂)
            ∂canMeasure (K.toBM ((iterKernel K m).output a τ₁)) f) ≤
          Bad.indicator (fun _ => (1 : ℝ)) ((iterKernel K m).output a τ₁) + p := fun τ₁ => by
        by_cases hmem : (iterKernel K m).output a τ₁ ∈ Bad
        · rw [Set.indicator_of_mem hmem]
          have : IsProbabilityMeasure (canMeasure (K.toBM ((iterKernel K m).output a τ₁)) f) :=
            isProbabilityMeasure_canMeasure _ hf
          have hle1 : ∫ τ₂, Bad.indicator (fun _ => (1 : ℝ)) (K.output ((iterKernel K m).output a τ₁) τ₂)
              ∂canMeasure (K.toBM ((iterKernel K m).output a τ₁)) f ≤ 1 := by
            calc _ ≤ ∫ _τ₂, (1 : ℝ) ∂canMeasure (K.toBM ((iterKernel K m).output a τ₁)) f :=
                  integral_mono_of_nonneg
                    (Filter.Eventually.of_forall fun τ₂ => by
                      by_cases h : K.output ((iterKernel K m).output a τ₁) τ₂ ∈ Bad <;> simp [Set.indicator, h])
                    (integrable_const 1)
                    (Filter.Eventually.of_forall fun τ₂ => by
                      by_cases h : K.output ((iterKernel K m).output a τ₁) τ₂ ∈ Bad <;> simp [Set.indicator, h])
              _ = 1 := by rw [integral_const, probReal_univ, one_smul]
          linarith only [hle1, hp]
        · rw [Set.indicator_of_notMem hmem, zero_add]
          exact hstep _ (hS_m τ₁) hmem
      have hint_ind : Integrable (fun τ₁ => Bad.indicator (fun _ => (1 : ℝ)) ((iterKernel K m).output a τ₁))
          (canMeasure ((iterKernel K m).toBM a) f) :=
        Integrable.of_bound ((measurable_const.indicator hBad_meas).comp ((iterKernel K m).measurable_output_at a)).aestronglyMeasurable
          1 (Filter.Eventually.of_forall fun τ₁ => by
            by_cases h : (iterKernel K m).output a τ₁ ∈ Bad <;> simp [Set.indicator, h])
      calc ∫ τ₁, (∫ τ₂, Bad.indicator (fun _ => (1 : ℝ)) (K.output ((iterKernel K m).output a τ₁) τ₂)
              ∂canMeasure (K.toBM ((iterKernel K m).output a τ₁)) f)
              ∂canMeasure ((iterKernel K m).toBM a) f
          ≤ ∫ τ₁, (Bad.indicator (fun _ => (1 : ℝ)) ((iterKernel K m).output a τ₁) + p)
              ∂canMeasure ((iterKernel K m).toBM a) f :=
            integral_mono_of_nonneg (Filter.Eventually.of_forall fun τ₁ =>
              integral_nonneg fun τ₂ => by
                by_cases h : K.output ((iterKernel K m).output a τ₁) τ₂ ∈ Bad <;> simp [Set.indicator, h])
              (hint_ind.add (integrable_const p)) (Filter.Eventually.of_forall hpt)
        _ = (∫ τ₁, Bad.indicator (fun _ => (1 : ℝ)) ((iterKernel K m).output a τ₁)
              ∂canMeasure ((iterKernel K m).toBM a) f) + p := by
            rw [integral_add hint_ind (integrable_const p), integral_const, probReal_univ, one_smul]
        _ ≤ (m : ℝ) * p + p := add_le_add ih le_rfl
        _ = ((m + 1 : ℕ) : ℝ) * p := by push_cast; ring

/-- Multiplicative miss-probability induction for `iterKernel`: if `Miss` is absorbing-downward
(`a ∉ Miss → K.output a τ ∉ Miss`) and whenever `a ∈ Miss` we have `ℙ(K.output a ∈ Miss) ≤ q`,
then `ℙ((iterKernel K m).output a ∈ Miss) ≤ q ^ m`. -/
lemma iterKernel_prob_mul_le {B : ℕ} {α : Type} [MeasurableSpace α]
    (K : HaltingKernel d B α α) {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    {S Miss : Set α} (hMiss_meas : MeasurableSet Miss) {q : ℝ} (hq : 0 ≤ q)
    (hpres : ∀ a ∈ S, ∀ τ : Transcript d B, K.output a τ ∈ S)
    (habs : ∀ a ∈ S, a ∉ Miss → ∀ τ : Transcript d B, K.output a τ ∉ Miss)
    (hstep : ∀ a ∈ S, a ∈ Miss →
      ∫ τ, Miss.indicator (fun _ => (1 : ℝ)) (K.output a τ) ∂canMeasure (K.toBM a) f ≤ q) :
    ∀ (m : ℕ) (a : α), a ∈ S →
      ∫ τ, Miss.indicator (fun _ => (1 : ℝ)) ((iterKernel K m).output a τ)
        ∂canMeasure ((iterKernel K m).toBM a) f ≤ q ^ m
  | 0, a, _ => by
      have : IsProbabilityMeasure (canMeasure ((iterKernel K 0).toBM a) f) :=
        isProbabilityMeasure_canMeasure _ hf
      rw [pow_zero]
      calc ∫ τ, Miss.indicator (fun _ => (1 : ℝ)) ((iterKernel K 0).output a τ)
            ∂canMeasure ((iterKernel K 0).toBM a) f
          ≤ ∫ _τ, (1 : ℝ) ∂canMeasure ((iterKernel K 0).toBM a) f :=
            integral_mono_of_nonneg (Filter.Eventually.of_forall fun τ => by
              by_cases h : (iterKernel K 0).output a τ ∈ Miss <;> simp [Set.indicator, h])
              (integrable_const 1) (Filter.Eventually.of_forall fun τ => by
              by_cases h : (iterKernel K 0).output a τ ∈ Miss <;> simp [Set.indicator, h])
        _ = 1 := by rw [integral_const, probReal_univ, one_smul]
  | m + 1, a, ha => by
      have ih := iterKernel_prob_mul_le K hf hMiss_meas hq hpres habs hstep m a ha
      have hS_m := (iterKernel_expected_activeCost_le K hf (Nat.cast_nonneg B) hpres
        (fun a _ => by
          have : IsProbabilityMeasure (canMeasure (K.toBM a) f) := isProbabilityMeasure_canMeasure _ hf
          calc ∫ τ, K.activeCost a f τ ∂canMeasure (K.toBM a) f
              ≤ ∫ _τ, (B : ℝ) ∂canMeasure (K.toBM a) f := integral_mono_of_nonneg
                (Filter.Eventually.of_forall fun τ => K.activeCost_nonneg a hf τ) (integrable_const _)
                (Filter.Eventually.of_forall fun τ => K.activeCost_le_budget a hf τ)
            _ = (B : ℝ) := by rw [integral_const, probReal_univ, one_smul]) m a ha).1
      change ∫ τ, Miss.indicator (fun _ => (1 : ℝ)) (((iterKernel K m).comp K).output a τ)
        ∂canMeasure (((iterKernel K m).comp K).toBM a) f ≤ _
      rw [HaltingKernel.integral_comp_out (iterKernel K m) K a hf (measurable_const.indicator hMiss_meas)
        (C := 1) (fun y => by by_cases h : y ∈ Miss <;> simp [Set.indicator, h])]
      have : IsProbabilityMeasure (canMeasure ((iterKernel K m).toBM a) f) :=
        isProbabilityMeasure_canMeasure _ hf
      have hpt : ∀ τ₁ : Transcript d (B * m),
          (∫ τ₂, Miss.indicator (fun _ => (1 : ℝ)) (K.output ((iterKernel K m).output a τ₁) τ₂)
            ∂canMeasure (K.toBM ((iterKernel K m).output a τ₁)) f) ≤
          q * Miss.indicator (fun _ => (1 : ℝ)) ((iterKernel K m).output a τ₁) := fun τ₁ => by
        by_cases hmem : (iterKernel K m).output a τ₁ ∈ Miss
        · rw [Set.indicator_of_mem hmem, mul_one]
          exact hstep _ (hS_m τ₁) hmem
        · rw [Set.indicator_of_notMem hmem, mul_zero]
          have h0 : ∀ τ₂, Miss.indicator (fun _ => (1 : ℝ)) (K.output ((iterKernel K m).output a τ₁) τ₂) = 0 :=
            fun τ₂ => Set.indicator_of_notMem (habs _ (hS_m τ₁) hmem τ₂) _
          simp_rw [h0]; simp
      have hint_ind : Integrable (fun τ₁ => Miss.indicator (fun _ => (1 : ℝ)) ((iterKernel K m).output a τ₁))
          (canMeasure ((iterKernel K m).toBM a) f) :=
        Integrable.of_bound ((measurable_const.indicator hMiss_meas).comp ((iterKernel K m).measurable_output_at a)).aestronglyMeasurable
          1 (Filter.Eventually.of_forall fun τ₁ => by
            by_cases h : (iterKernel K m).output a τ₁ ∈ Miss <;> simp [Set.indicator, h])
      calc ∫ τ₁, (∫ τ₂, Miss.indicator (fun _ => (1 : ℝ)) (K.output ((iterKernel K m).output a τ₁) τ₂)
              ∂canMeasure (K.toBM ((iterKernel K m).output a τ₁)) f)
              ∂canMeasure ((iterKernel K m).toBM a) f
          ≤ ∫ τ₁, q * Miss.indicator (fun _ => (1 : ℝ)) ((iterKernel K m).output a τ₁)
              ∂canMeasure ((iterKernel K m).toBM a) f :=
            integral_mono_of_nonneg (Filter.Eventually.of_forall fun τ₁ =>
              integral_nonneg fun τ₂ => by
                by_cases h : K.output ((iterKernel K m).output a τ₁) τ₂ ∈ Miss <;> simp [Set.indicator, h])
              (hint_ind.const_mul q) (Filter.Eventually.of_forall hpt)
        _ = q * ∫ τ₁, Miss.indicator (fun _ => (1 : ℝ)) ((iterKernel K m).output a τ₁)
              ∂canMeasure ((iterKernel K m).toBM a) f := integral_const_mul _ _
        _ ≤ q * q ^ m := mul_le_mul_of_nonneg_left ih hq
        _ = q ^ (m + 1) := by rw [pow_succ']

end UniformDrawAndCombinators

/-! ### Part 2: Section 6.4 Draw, Validation, and Selection Kernels -/
section SelectionKernels

variable {d : ℕ}

/-- Validation sample count `⌈L^6 / h^2⌉` per tested real index (Section 6.4). -/
noncomputable def frameValReads (P : StageParams d) : ℕ :=
  Nat.ceil (P.L ^ 6 / P.h ^ 2)

/-- Number of independent uniform index draws `⌈L^2⌉` (Section 6.4). -/
noncomputable def frameSelDraws (P : StageParams d) : ℕ :=
  Nat.ceil (P.L ^ 2)

lemma frameValReads_pos (P : StageParams d) : 0 < frameValReads P :=
  Nat.ceil_pos.mpr (div_pos (pow_pos P.L_pos 6) (sq_pos_of_pos P.h_pos))

lemma frameValReads_ge (P : StageParams d) : P.L ^ 6 / P.h ^ 2 ≤ (frameValReads P : ℝ) :=
  Nat.le_ceil _

lemma frameValReads_le (P : StageParams d) : (frameValReads P : ℝ) ≤ 2 * (P.L ^ 6 / P.h ^ 2) := by
  have hL1 := P.L_ge_one; have hh0 := P.h_pos; have hh1 := P.h_le_cent
  have h1 : (1 : ℝ) ≤ P.L ^ 6 / P.h ^ 2 := by
    rw [one_le_div (sq_pos_of_pos hh0)]
    have : (1 : ℝ) ≤ P.L ^ 6 := one_le_pow₀ hL1
    nlinarith
  have hceil : (frameValReads P : ℝ) < P.L ^ 6 / P.h ^ 2 + 1 := Nat.ceil_lt_add_one (by positivity)
  linarith

lemma frameSelDraws_pos (P : StageParams d) : 0 < frameSelDraws P :=
  Nat.ceil_pos.mpr (pow_pos P.L_pos 2)

lemma frameSelDraws_ge (P : StageParams d) : P.L ^ 2 ≤ (frameSelDraws P : ℝ) :=
  Nat.le_ceil _

lemma frameSelDraws_le (P : StageParams d) : (frameSelDraws P : ℝ) ≤ 2 * P.L ^ 2 := by
  have h1 : (1 : ℝ) ≤ P.L ^ 2 := one_le_pow₀ P.L_ge_one
  have hceil : (frameSelDraws P : ℝ) < P.L ^ 2 + 1 := Nat.ceil_lt_add_one (by positivity)
  linarith

/-- Candidate output of a validation trial: `(valid, est, μ, A)`. -/
abbrev CandOut (d : ℕ) :=
  Bool × ℝ × EuclideanSpace ℝ (Fin d) × Matrix (Fin d) (Fin d) ℝ

/-- Final output of `frameSelectKernel`: `(ok, m, A)`. -/
abbrev FrameOut (d : ℕ) :=
  Bool × EuclideanSpace ℝ (Fin d) × Matrix (Fin d) (Fin d) ℝ

/-- Keep the valid candidate with smaller loss estimate. -/
noncomputable def pickBetter (c1 c2 : CandOut d) : CandOut d :=
  if !c1.1 then c2
  else if !c2.1 then c1
  else if c2.2.1 < c1.2.1 then c2 else c1

lemma measurable_pickBetter : Measurable (fun p : CandOut d × CandOut d => pickBetter p.1 p.2) := by
  unfold pickBetter
  have h1 : MeasurableSet {p : CandOut d × CandOut d | (!p.1.1) = true} :=
    ((measurable_from_top : Measurable fun b : Bool => !b).comp (measurable_fst.comp measurable_fst))
      (measurableSet_singleton true)
  have h2 : MeasurableSet {p : CandOut d × CandOut d | (!p.2.1) = true} :=
    ((measurable_from_top : Measurable fun b : Bool => !b).comp (measurable_fst.comp measurable_snd))
      (measurableSet_singleton true)
  have h3 : MeasurableSet {p : CandOut d × CandOut d | p.2.2.1 < p.1.2.1} :=
    measurableSet_lt (measurable_fst.comp (measurable_snd.comp measurable_snd))
      (measurable_fst.comp (measurable_snd.comp measurable_fst))
  exact Measurable.ite h1 measurable_snd
    (Measurable.ite h2 measurable_fst (Measurable.ite h3 measurable_snd measurable_fst))

/-- Single-play uniform index draw kernel from `FrameRecord d P.nFrame`. -/
noncomputable def drawIdxKernel (P : StageParams d) :
    HaltingKernel d 1 (FrameRecord d P.nFrame) (FrameRecord d P.nFrame × Fin P.nFrame) where
  State := FrameRecord d P.nFrame × Bool × Fin P.nFrame
  measState := inferInstance
  sm :=
    { act := fun _ _ => 0
      act_mem := fun _ _ => zero_mem_unitBall
      act_meas := measurable_const
      next := fun s c _ =>
        if s.2.1 then s else (s.1, true, unifToFin P.nFrame P.nFrame_pos (c.2.1 0))
      next_meas := by
        have hdone : MeasurableSet {p : (FrameRecord d P.nFrame × Bool × Fin P.nFrame) × StepCoin d × Bool | p.1.2.1 = true} :=
          (measurable_fst.comp (measurable_snd.comp measurable_fst)) (measurableSet_singleton true)
        have hu : Measurable (fun p : (FrameRecord d P.nFrame × Bool × Fin P.nFrame) × StepCoin d × Bool => p.2.1.2.1 0) :=
          (measurable_pi_apply 0).comp (measurable_fst.comp (measurable_snd.comp (measurable_fst.comp measurable_snd)))
        exact Measurable.ite hdone measurable_fst
          ((measurable_fst.comp measurable_fst).prodMk
            (measurable_const.prodMk ((measurable_unifToFin P.nFrame P.nFrame_pos).comp hu))) }
  init rec := (rec, false, ⟨0, P.nFrame_pos⟩)
  init_meas := measurable_id.prodMk (measurable_const.prodMk measurable_const)
  isDone s := s.2.1
  isDone_meas := measurable_fst.comp measurable_snd
  isDone_absorbing s c b hs := by simp [hs]
  done_at_N _ _ := rfl
  out s := (s.1, s.2.2)
  out_meas := measurable_fst.prodMk (measurable_snd.comp measurable_snd)

lemma integral_drawIdxKernel_out (P : StageParams d) (rec : FrameRecord d P.nFrame)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    {Φ : FrameRecord d P.nFrame × Fin P.nFrame → ℝ}
    {C : ℝ} (hΦ_bd : ∀ p, |Φ p| ≤ C) :
    ∫ τ, Φ ((drawIdxKernel P).output rec τ) ∂canMeasure ((drawIdxKernel P).toBM rec) f =
      (P.nFrame : ℝ)⁻¹ * ∑ idx : Fin P.nFrame, Φ (rec, idx) := by
  have hout : ∀ τ : Transcript d 1, (drawIdxKernel P).output rec τ =
      (rec, unifToFin P.nFrame P.nFrame_pos ((τ 0).1.2.1 0)) := fun _ => rfl
  simp_rw [hout]
  have hmeas_g : Measurable (Function.uncurry fun (c : StepCoin d) (_ : Bool) =>
      Φ (rec, unifToFin P.nFrame P.nFrame_pos (c.2.1 0))) := by
    have hΦ_fin : Measurable (fun idx : Fin P.nFrame => Φ (rec, idx)) := measurable_from_top
    have hu : Measurable (fun p : StepCoin d × Bool => p.1.2.1 0) :=
      (measurable_pi_apply 0).comp (measurable_fst.comp (measurable_snd.comp measurable_fst))
    exact hΦ_fin.comp ((measurable_unifToFin P.nFrame P.nFrame_pos).comp hu)
  have h1 := integral_canMeasure_one ((drawIdxKernel P).toBM rec) hf hmeas_g (fun c _ => hΦ_bd _)
  rw [h1]
  have hsimp : ∀ c : StepCoin d,
      f (((drawIdxKernel P).toBM rec).choose 0 Fin.elim0 c) * Φ (rec, unifToFin P.nFrame P.nFrame_pos (c.2.1 0)) +
      (1 - f (((drawIdxKernel P).toBM rec).choose 0 Fin.elim0 c)) * Φ (rec, unifToFin P.nFrame P.nFrame_pos (c.2.1 0)) =
      Φ (rec, unifToFin P.nFrame P.nFrame_pos (c.2.1 0)) := fun _ => by ring
  simp_rw [hsimp]
  have hlaw := stepCoinLaw_map_unif d 0
  have hψ : Measurable (fun u : ℝ => Φ (rec, unifToFin P.nFrame P.nFrame_pos u)) :=
    (measurable_from_top : Measurable fun idx : Fin P.nFrame => Φ (rec, idx)).comp
      (measurable_unifToFin P.nFrame P.nFrame_pos)
  have hu_meas : Measurable (fun c : StepCoin d => c.2.1 0) :=
    (measurable_pi_apply 0).comp (measurable_fst.comp measurable_snd)
  have hmap := MeasureTheory.integral_map (μ := stepCoinLaw d)
    hu_meas.aemeasurable (by rw [hlaw]; exact hψ.aestronglyMeasurable)
  rw [hlaw] at hmap
  rw [← hmap]
  exact integral_unif01_unifToFin P.nFrame_pos (fun idx => Φ (rec, idx))

/-- Clipped scalar unknown read `r(μ + A W) Z 1_{‖W‖ ≤ 2 √d L}` (Section 6.4). -/
noncomputable def frameValClipRead (P : StageParams d) (Q : Matrix (Fin d) (Fin d) ℝ)
    (μ W : EuclideanSpace ℝ (Fin d)) (bit : Bool) : ℝ :=
  (if ‖W‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
    radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ W) *
    (if bit then 1 else 0)

/-- State of `evalIdxKernel`: `(valid, Q, μ, count, sumY)`. -/
abbrev EvalState (d : ℕ) :=
  Bool × Matrix (Fin d) (Fin d) ℝ × EuclideanSpace ℝ (Fin d) × ℕ × ℝ

/-- Underlying state machine of `evalIdxKernel`. -/
noncomputable def evalIdxSM (P : StageParams d) : StateMachine d (EvalState d) where
  act := fun s c =>
    if (!s.1) || decide (frameValReads P ≤ s.2.2.2.1) then 0
    else radProj P.G (s.2.2.1 + matApply (matSqrtSafe s.2.1)⁻¹ (c.1 0))
  act_mem := fun s c => by
    split_ifs
    · exact zero_mem_unitBall
    · exact radProj_mem_unitBall P.hG0 P.hG1 _
  act_meas := by
    have hdone : MeasurableSet {p : EvalState d × StepCoin d | ((!p.1.1) || decide (frameValReads P ≤ p.1.2.2.2.1)) = true} :=
      ((Measurable.of_discrete (f := fun q : Bool × ℕ => (!q.1) || decide (frameValReads P ≤ q.2))).comp
        ((measurable_fst.comp measurable_fst).prodMk
          (measurable_fst.comp (measurable_snd.comp (measurable_snd.comp (measurable_snd.comp measurable_fst))))))
        (measurableSet_singleton true)
    have hQ : Measurable (fun p : EvalState d × StepCoin d => p.1.2.1) :=
      measurable_fst.comp (measurable_snd.comp measurable_fst)
    have hμ : Measurable (fun p : EvalState d × StepCoin d => p.1.2.2.1) :=
      measurable_fst.comp (measurable_snd.comp (measurable_snd.comp measurable_fst))
    have hW : Measurable (fun p : EvalState d × StepCoin d => p.2.1 0) :=
      (measurable_pi_apply 0).comp (measurable_fst.comp measurable_snd)
    have hA : Measurable (fun p : EvalState d × StepCoin d => (matSqrtSafe p.1.2.1)⁻¹) :=
      (measurable_matInv d).comp ((measurable_matSqrtSafe d).comp hQ)
    exact Measurable.ite hdone measurable_const
      (continuous_radProj.measurable.comp (hμ.add (measurable_matApply_pair.comp (hA.prodMk hW))))
  next := fun s c b =>
    if (!s.1) || decide (frameValReads P ≤ s.2.2.2.1) then s
    else (s.1, s.2.1, s.2.2.1, s.2.2.2.1 + 1,
      s.2.2.2.2 + frameValClipRead P s.2.1 s.2.2.1 (c.1 0) b)
  next_meas := by
    have hdone : MeasurableSet {p : EvalState d × StepCoin d × Bool | ((!p.1.1) || decide (frameValReads P ≤ p.1.2.2.2.1)) = true} :=
      ((Measurable.of_discrete (f := fun q : Bool × ℕ => (!q.1) || decide (frameValReads P ≤ q.2))).comp
        ((measurable_fst.comp measurable_fst).prodMk
          (measurable_fst.comp (measurable_snd.comp (measurable_snd.comp (measurable_snd.comp measurable_fst))))))
        (measurableSet_singleton true)
    have hv : Measurable (fun p : EvalState d × StepCoin d × Bool => p.1.1) :=
      measurable_fst.comp measurable_fst
    have hQ : Measurable (fun p : EvalState d × StepCoin d × Bool => p.1.2.1) :=
      measurable_fst.comp (measurable_snd.comp measurable_fst)
    have hμ : Measurable (fun p : EvalState d × StepCoin d × Bool => p.1.2.2.1) :=
      measurable_fst.comp (measurable_snd.comp (measurable_snd.comp measurable_fst))
    have hcnt : Measurable (fun p : EvalState d × StepCoin d × Bool => p.1.2.2.2.1 + 1) :=
      (Measurable.of_discrete (f := fun n : ℕ => n + 1)).comp
        (measurable_fst.comp (measurable_snd.comp (measurable_snd.comp (measurable_snd.comp measurable_fst))))
    have hsum : Measurable (fun p : EvalState d × StepCoin d × Bool => p.1.2.2.2.2) :=
      measurable_snd.comp (measurable_snd.comp (measurable_snd.comp (measurable_snd.comp measurable_fst)))
    have hW : Measurable (fun p : EvalState d × StepCoin d × Bool => p.2.1.1 0) :=
      (measurable_pi_apply 0).comp (measurable_fst.comp (measurable_fst.comp measurable_snd))
    have hb : Measurable (fun p : EvalState d × StepCoin d × Bool => p.2.2) :=
      measurable_snd.comp measurable_snd
    have hX : Measurable (fun p : EvalState d × StepCoin d × Bool =>
        p.1.2.2.1 + matApply (matSqrtSafe p.1.2.1)⁻¹ (p.2.1.1 0)) :=
      hμ.add (measurable_matApply_pair.comp (((measurable_matInv d).comp ((measurable_matSqrtSafe d).comp hQ)).prodMk hW))
    have hread : Measurable (fun p : EvalState d × StepCoin d × Bool =>
        frameValClipRead P p.1.2.1 p.1.2.2.1 (p.2.1.1 0) p.2.2) := by
      unfold frameValClipRead
      exact ((Measurable.ite (measurableSet_le (continuous_norm.measurable.comp hW) measurable_const)
          measurable_const measurable_const).mul
        (continuous_radScale.measurable.comp hX)).mul
        (Measurable.ite (hb (measurableSet_singleton true)) measurable_const measurable_const)
    exact Measurable.ite hdone measurable_fst
      (hv.prodMk (hQ.prodMk (hμ.prodMk (hcnt.prodMk (hsum.add hread)))))

/-- Validation kernel for a drawn index `(rec, idx)` (budget `frameValReads P`; 0 plays if invalid). -/
noncomputable def evalIdxKernel (P : StageParams d) :
    HaltingKernel d (frameValReads P) (FrameRecord d P.nFrame × Fin P.nFrame) (CandOut d) where
  State := EvalState d
  measState := inferInstance
  sm := evalIdxSM P
  init p :=
    let snap := p.1.1 ⟨p.2.1, Nat.lt_succ_of_lt p.2.2⟩
    let valid := (!p.1.2) && snap.2.2.1 && (!snap.2.2.2)
    (valid, snap.1, snap.2.1, 0, 0)
  init_meas := by
    have hsnap : Measurable (fun p : FrameRecord d P.nFrame × Fin P.nFrame =>
        p.1.1 ⟨p.2.1, Nat.lt_succ_of_lt p.2.2⟩) := by
      have hQ : Measurable (fun p : FrameRecord d P.nFrame × Fin P.nFrame =>
          (p.1.1 ⟨p.2.1, Nat.lt_succ_of_lt p.2.2⟩).1) := by
        refine measurable_pi_iff.mpr fun i => measurable_pi_iff.mpr fun j => ?_
        have hsum : (fun p : FrameRecord d P.nFrame × Fin P.nFrame =>
            (p.1.1 ⟨p.2.1, Nat.lt_succ_of_lt p.2.2⟩).1 i j) =
            fun p => ∑ k : Fin P.nFrame, if p.2 = k then (p.1.1 ⟨k.1, Nat.lt_succ_of_lt k.2⟩).1 i j else 0 := by
          funext p; rw [Finset.sum_eq_single p.2]; simp; intro k _ hne; simp [hne.symm]; intro h; exact absurd (Finset.mem_univ _) h
        rw [hsum]
        refine Finset.measurable_sum Finset.univ fun k _ => Measurable.ite (measurable_snd (measurableSet_singleton k))
          ((measurable_pi_apply j).comp ((measurable_pi_apply i).comp
            (measurable_fst.comp ((measurable_pi_apply (⟨k.1, Nat.lt_succ_of_lt k.2⟩ : Fin (P.nFrame + 1))).comp
              (measurable_fst.comp measurable_fst))))) measurable_const
      have hμ : Measurable (fun p : FrameRecord d P.nFrame × Fin P.nFrame =>
          (p.1.1 ⟨p.2.1, Nat.lt_succ_of_lt p.2.2⟩).2.1) := by
        have hsum : (fun p : FrameRecord d P.nFrame × Fin P.nFrame =>
            (p.1.1 ⟨p.2.1, Nat.lt_succ_of_lt p.2.2⟩).2.1) =
            fun p => ∑ k : Fin P.nFrame, if p.2 = k then (p.1.1 ⟨k.1, Nat.lt_succ_of_lt k.2⟩).2.1 else 0 := by
          funext p; rw [Finset.sum_eq_single p.2]; simp; intro k _ hne; simp [hne.symm]; intro h; exact absurd (Finset.mem_univ _) h
        rw [hsum]
        refine Finset.measurable_sum Finset.univ fun k _ => Measurable.ite (measurable_snd (measurableSet_singleton k))
          (measurable_fst.comp (measurable_snd.comp ((measurable_pi_apply (⟨k.1, Nat.lt_succ_of_lt k.2⟩ : Fin (P.nFrame + 1))).comp
            (measurable_fst.comp measurable_fst)))) measurable_const
      have hb1 : Measurable (fun p : FrameRecord d P.nFrame × Fin P.nFrame =>
          (p.1.1 ⟨p.2.1, Nat.lt_succ_of_lt p.2.2⟩).2.2.1) := by
        intro s _
        have he : (fun p : FrameRecord d P.nFrame × Fin P.nFrame =>
            (p.1.1 ⟨p.2.1, Nat.lt_succ_of_lt p.2.2⟩).2.2.1) ⁻¹' s =
            ⋃ k : Fin P.nFrame, ({p | p.2 = k} ∩ {p | (p.1.1 ⟨k.1, Nat.lt_succ_of_lt k.2⟩).2.2.1 ∈ s}) := by
          ext p; simp
        rw [he]; refine MeasurableSet.iUnion fun k =>
          (measurable_snd (measurableSet_singleton k)).inter
            ((measurable_fst.comp (measurable_snd.comp (measurable_snd.comp
              ((measurable_pi_apply (⟨k.1, Nat.lt_succ_of_lt k.2⟩ : Fin (P.nFrame + 1))).comp (measurable_fst.comp measurable_fst)))))
              (MeasurableSet.of_discrete))
      have hb2 : Measurable (fun p : FrameRecord d P.nFrame × Fin P.nFrame =>
          (p.1.1 ⟨p.2.1, Nat.lt_succ_of_lt p.2.2⟩).2.2.2) := by
        intro s _
        have he : (fun p : FrameRecord d P.nFrame × Fin P.nFrame =>
            (p.1.1 ⟨p.2.1, Nat.lt_succ_of_lt p.2.2⟩).2.2.2) ⁻¹' s =
            ⋃ k : Fin P.nFrame, ({p | p.2 = k} ∩ {p | (p.1.1 ⟨k.1, Nat.lt_succ_of_lt k.2⟩).2.2.2 ∈ s}) := by
          ext p; simp
        rw [he]; refine MeasurableSet.iUnion fun k =>
          (measurable_snd (measurableSet_singleton k)).inter
            ((measurable_snd.comp (measurable_snd.comp (measurable_snd.comp
              ((measurable_pi_apply (⟨k.1, Nat.lt_succ_of_lt k.2⟩ : Fin (P.nFrame + 1))).comp (measurable_fst.comp measurable_fst)))))
              (MeasurableSet.of_discrete))
      exact hQ.prodMk (hμ.prodMk (hb1.prodMk hb2))
    have hv : Measurable (fun p : FrameRecord d P.nFrame × Fin P.nFrame =>
        (!p.1.2) && (p.1.1 ⟨p.2.1, Nat.lt_succ_of_lt p.2.2⟩).2.2.1 &&
          (!(p.1.1 ⟨p.2.1, Nat.lt_succ_of_lt p.2.2⟩).2.2.2)) :=
      (Measurable.of_discrete (f := fun q : Bool × Bool × Bool => (!q.1) && q.2.1 && (!q.2.2))).comp
        ((measurable_snd.comp measurable_fst).prodMk
          ((measurable_fst.comp (measurable_snd.comp (measurable_snd.comp hsnap))).prodMk
            (measurable_snd.comp (measurable_snd.comp (measurable_snd.comp hsnap)))))
    exact hv.prodMk ((measurable_fst.comp hsnap).prodMk
      ((measurable_fst.comp (measurable_snd.comp hsnap)).prodMk (measurable_const.prodMk measurable_const)))
  isDone s := (!s.1) || decide (frameValReads P ≤ s.2.2.2.1)
  isDone_meas := (Measurable.of_discrete (f := fun q : Bool × ℕ => (!q.1) || decide (frameValReads P ≤ q.2))).comp
    (measurable_fst.prodMk (measurable_fst.comp (measurable_snd.comp (measurable_snd.comp measurable_snd))))
  isDone_absorbing s c b hs := by dsimp [evalIdxSM]; simp [hs]
  done_at_N p τ := by
    have hv_pres : ∀ (j : ℕ) (τj : Transcript d j) (s0 : EvalState d),
        ((evalIdxSM P).runState s0 τj).1 = s0.1 := by
      intro j; induction j with
      | zero => intro _ _; rfl
      | succ j ihj =>
          intro τj s0; dsimp only [StateMachine.runState, evalIdxSM]
          split_ifs <;> exact ihj _ s0
    have hinv : ∀ (k : ℕ) (hk : k ≤ frameValReads P) (τ' : Transcript d k) (s0 : EvalState d),
        s0.2.2.2.1 = 0 → (!s0.1) = true ∨ ((evalIdxSM P).runState s0 τ').2.2.2.1 = k := by
      intro k; induction k with
      | zero => intro _ _ s0 h0; exact Or.inr h0
      | succ k ih =>
          intro hk τ' s0 h0
          rcases ih (Nat.le_of_succ_le hk) (takeTranscript k (Nat.le_succ k) τ') s0 h0 with hinv' | hcnt
          · exact Or.inl hinv'
          · by_cases hv : s0.1 = true
            · right
              set st := (evalIdxSM P).runState s0 (takeTranscript k (Nat.le_succ k) τ')
              change ((evalIdxSM P).next st (τ' ⟨k, Nat.lt_succ_self k⟩).1 (τ' ⟨k, Nat.lt_succ_self k⟩).2).2.2.2.1 = k + 1
              dsimp only [evalIdxSM]
              have h1 : st.1 = true := by rw [hv_pres]; exact hv
              have hlt : ¬(frameValReads P ≤ st.2.2.2.1) := by omega
              rw [h1]; simp [hlt]
              omega
            · left; cases h : s0.1; rfl; exact absurd h hv
    let snap0 := p.1.1 ⟨p.2.1, Nat.lt_succ_of_lt p.2.2⟩
    let s0 : EvalState d := ((!p.1.2) && snap0.2.2.1 && (!snap0.2.2.2), snap0.1, snap0.2.1, 0, 0)
    rcases hinv (frameValReads P) le_rfl τ s0 rfl with hnot | hfin
    · change (!(((evalIdxSM P).runState s0 τ).1)) || _ = true
      rw [hv_pres (frameValReads P) τ s0, hnot]; rfl
    · change _ || decide (frameValReads P ≤ ((evalIdxSM P).runState s0 τ).2.2.2.1) = true
      rw [hfin]; simp
  out s :=
    if s.1 then
      (true, penMean P.G s.2.1 s.2.2.1 + s.2.2.2.2 / (frameValReads P : ℝ),
        s.2.2.1, (matSqrtSafe s.2.1)⁻¹)
    else (false, 0, 0, 1)
  out_meas := by
    have hv : MeasurableSet {s : EvalState d | s.1 = true} := measurable_fst (measurableSet_singleton true)
    have hQ : Measurable (fun s : EvalState d => s.2.1) := measurable_fst.comp measurable_snd
    have hμ : Measurable (fun s : EvalState d => s.2.2.1) := measurable_fst.comp (measurable_snd.comp measurable_snd)
    have hsum : Measurable (fun s : EvalState d => s.2.2.2.2) :=
      measurable_snd.comp (measurable_snd.comp (measurable_snd.comp measurable_snd))
    have hpen : Measurable (fun s : EvalState d => penMean P.G s.2.1 s.2.2.1) :=
      measurable_penMean_comp P.G hQ hμ
    have hA : Measurable (fun s : EvalState d => (matSqrtSafe s.2.1)⁻¹) :=
      (measurable_matInv d).comp ((measurable_matSqrtSafe d).comp hQ)
    exact Measurable.ite hv
      (measurable_const.prodMk ((hpen.add (hsum.div_const _)).prodMk (hμ.prodMk hA)))
      measurable_const

/-- Exact state formula for `evalIdxKernel P` on any valid `(rec, idx)` and `k ≤ frameValReads P`. -/
lemma evalIdxKernel_valid_runState (P : StageParams d) (p : FrameRecord d P.nFrame × Fin P.nFrame)
    (hvalid : ((!p.1.2) && (p.1.1 ⟨p.2.1, Nat.lt_succ_of_lt p.2.2⟩).2.2.1 &&
      (!(p.1.1 ⟨p.2.1, Nat.lt_succ_of_lt p.2.2⟩).2.2.2)) = true) :
    let snap := p.1.1 ⟨p.2.1, Nat.lt_succ_of_lt p.2.2⟩
    ∀ (k : ℕ) (_hk : k ≤ frameValReads P) (τ : Transcript d k),
      (evalIdxKernel P).sm.runState ((evalIdxKernel P).init p) τ =
        (true, snap.1, snap.2.1, k,
          ∑ i : Fin k, frameValClipRead P snap.1 snap.2.1 ((τ i).1.1 0) (τ i).2) := by
  intro snap k
  induction k with
  | zero =>
      intro _ _; dsimp [evalIdxKernel, evalIdxSM, StateMachine.runState, snap]
      simp [hvalid]
  | succ k ih =>
      intro hk τ
      have ihk := ih (Nat.le_of_succ_le hk) (takeTranscript k (Nat.le_succ k) τ)
      dsimp only [StateMachine.runState]
      rw [ihk]
      change (if (!true) || decide (frameValReads P ≤ k) then _ else _) = _
      have hlt : ¬(frameValReads P ≤ k) := by omega
      simp only [Bool.not_true, Bool.false_or, decide_eq_true_eq, hlt, ↓reduceIte]
      refine Prod.ext rfl (Prod.ext rfl (Prod.ext rfl (Prod.ext rfl ?_)))
      rw [Fin.sum_univ_castSucc]; rfl

lemma evalIdxKernel_invalid (P : StageParams d) (p : FrameRecord d P.nFrame × Fin P.nFrame)
    (hinv : ((!p.1.2) && (p.1.1 ⟨p.2.1, Nat.lt_succ_of_lt p.2.2⟩).2.2.1 &&
      (!(p.1.1 ⟨p.2.1, Nat.lt_succ_of_lt p.2.2⟩).2.2.2)) = false)
    (f : EuclideanSpace ℝ (Fin d) → ℝ) (τ : Transcript d (frameValReads P)) :
    (evalIdxKernel P).activeCost p f τ = 0 ∧ (evalIdxKernel P).output p τ = (false, 0, 0, 1) := by
  have hd0 : (evalIdxKernel P).isDone ((evalIdxKernel P).init p) = true := by
    dsimp [evalIdxKernel]; rw [hinv]; rfl
  have hst : ∀ (k : ℕ) (hk : k ≤ frameValReads P),
      (evalIdxKernel P).stateAt p k hk τ = (evalIdxKernel P).init p := fun k hk =>
    (evalIdxKernel P).runState_eq_of_isDone hd0 _
  constructor
  · unfold HaltingKernel.activeCost
    refine Finset.sum_eq_zero fun t _ => ?_
    rw [hst t.1 t.2.le, hd0]; simp
  · unfold HaltingKernel.output
    rw [(evalIdxKernel P).runState_eq_of_isDone hd0 τ]
    dsimp [evalIdxKernel]; rw [hinv]; simp

/-- Exact expected active cost of `evalIdxKernel` on a valid real active index. -/
lemma evalIdxKernel_valid_expected_activeCost (P : StageParams d)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    (p : FrameRecord d P.nFrame × Fin P.nFrame)
    (hvalid : ((!p.1.2) && (p.1.1 ⟨p.2.1, Nat.lt_succ_of_lt p.2.2⟩).2.2.1 &&
      (!(p.1.1 ⟨p.2.1, Nat.lt_succ_of_lt p.2.2⟩).2.2.2)) = true) :
    let snap := p.1.1 ⟨p.2.1, Nat.lt_succ_of_lt p.2.2⟩
    ∫ τ, (evalIdxKernel P).activeCost p f τ ∂canMeasure ((evalIdxKernel P).toBM p) f ≤
      (frameValReads P : ℝ) *
        (gaussSmooth (fun w => radExt f P.G (snap.2.1 + matApply (matSqrtSafe snap.1)⁻¹ w)) 0 -
          radMin f P.G + radDelta P.G) := by
  intro snap
  set M := (evalIdxKernel P).toBM p
  set μ := canMeasure M f
  have : IsProbabilityMeasure μ := isProbabilityMeasure_canMeasure M hf
  have hG0 := P.hG0; have hG1 := P.hG1
  let fStar : ℝ := ⨅ x : UnitBall d, f x.1
  have hf_bdd : BddBelow (Set.range fun x : UnitBall d => f x.1) :=
    ⟨0, by rintro _ ⟨x, rfl⟩; exact (hf.2.2 x.1 x.2).1⟩
  have hfStar_nn : 0 ≤ fStar := by
    have : Nonempty (UnitBall d) := ⟨⟨0, zero_mem_unitBall⟩⟩
    exact le_ciInf fun x => (hf.2.2 x.1 x.2).1
  -- On every step `t : Fin (frameValReads P)`, `isDone = false` and `machineAction = radProj (μ + A (τ t).1.1 0)`!
  have hcost_eq : ∀ τ : Transcript d (frameValReads P),
      (evalIdxKernel P).activeCost p f τ =
        ∑ t : Fin (frameValReads P),
          (f (radProj P.G (snap.2.1 + matApply (matSqrtSafe snap.1)⁻¹ ((τ t).1.1 0))) - fStar) := fun τ => by
    unfold HaltingKernel.activeCost
    refine Finset.sum_congr rfl fun t _ => ?_
    have hst := evalIdxKernel_valid_runState P p hvalid t.1 t.2.le (takeTranscript t.1 t.2.le τ)
    change (if (evalIdxKernel P).isDone ((evalIdxKernel P).sm.runState ((evalIdxKernel P).init p) (takeTranscript t.1 t.2.le τ))
      then 0 else _) = _
    rw [hst]
    have hlt : ¬(frameValReads P ≤ t.1) := Nat.not_le.mpr t.2
    have hnd : (evalIdxKernel P).isDone (true, snap.1, snap.2.1, t.1,
        ∑ i : Fin t.1, frameValClipRead P snap.1 snap.2.1 (((takeTranscript t.1 t.2.le τ) i).1.1 0) ((takeTranscript t.1 t.2.le τ) i).2) = false := by
      dsimp [evalIdxKernel]; simp [hlt]
    rw [hnd]; simp only [Bool.false_eq_true, ↓reduceIte]
    have hact : machineAction M τ t = radProj P.G (snap.2.1 + matApply (matSqrtSafe snap.1)⁻¹ ((τ t).1.1 0)) := by
      dsimp [machineAction, M, HaltingKernel.toBM, StateMachine.toBinarizedMachine]
      rw [hst]; dsimp [evalIdxKernel, evalIdxSM]; simp [hlt]; rfl
    rw [hact]
  simp_rw [hcost_eq]
  have hterm_meas : ∀ t : Fin (frameValReads P), Measurable (fun τ : Transcript d (frameValReads P) =>
      f (radProj P.G (snap.2.1 + matApply (matSqrtSafe snap.1)⁻¹ ((τ t).1.1 0))) - fStar) := fun t =>
    (hf.1.comp (continuous_radProj.measurable.comp (continuous_const.add (continuous_matApply _)).measurable |>.comp
      ((measurable_pi_apply 0).comp (measurable_fst.comp (measurable_fst.comp (measurable_pi_apply t)))))).sub measurable_const
  have hterm_int : ∀ t : Fin (frameValReads P), Integrable (fun τ : Transcript d (frameValReads P) =>
      f (radProj P.G (snap.2.1 + matApply (matSqrtSafe snap.1)⁻¹ ((τ t).1.1 0))) - fStar) μ := fun t =>
    Integrable.of_bound (hterm_meas t).aestronglyMeasurable 1 (Filter.Eventually.of_forall fun τ => by
      have hmem := radProj_mem_unitBall hG0 hG1 (snap.2.1 + matApply (matSqrtSafe snap.1)⁻¹ ((τ t).1.1 0))
      have hbd := hf.2.2 _ hmem
      have hge := ciInf_le hf_bdd ⟨_, hmem⟩
      rw [Real.norm_eq_abs, abs_of_nonneg (sub_nonneg.mpr hge)]; linarith only [hbd.2, hfStar_nn])
  rw [integral_finsetSum Finset.univ fun t _ => hterm_int t]
  -- Evaluate each term by `integral_canMeasure_step_coin` + `stepCoinLaw_map_gauss_zero`!
  have hterm_le : ∀ t : Fin (frameValReads P),
      ∫ τ, (f (radProj P.G (snap.2.1 + matApply (matSqrtSafe snap.1)⁻¹ ((τ t).1.1 0))) - fStar) ∂μ ≤
        gaussSmooth (fun w => radExt f P.G (snap.2.1 + matApply (matSqrtSafe snap.1)⁻¹ w)) 0 -
          radMin f P.G + radDelta P.G := fun t => by
    have hψ_meas : Measurable (fun w : EuclideanSpace ℝ (Fin d) =>
        f (radProj P.G (snap.2.1 + matApply (matSqrtSafe snap.1)⁻¹ w)) - fStar) :=
      (hf.1.comp (continuous_radProj.measurable.comp (continuous_const.add (continuous_matApply _)).measurable)).sub measurable_const
    have hsp := integral_canMeasure_step_coin M hf t
      (g := fun _ c => f (radProj P.G (snap.2.1 + matApply (matSqrtSafe snap.1)⁻¹ (c.1 0))) - fStar)
      (hψ_meas.comp ((measurable_pi_apply 0).comp (measurable_fst.comp measurable_snd)))
      (C := 1) (fun _ c => by
        have hmem := radProj_mem_unitBall hG0 hG1 (snap.2.1 + matApply (matSqrtSafe snap.1)⁻¹ (c.1 0))
        have hbd := hf.2.2 _ hmem; have hge := ciInf_le hf_bdd ⟨_, hmem⟩
        rw [abs_of_nonneg (sub_nonneg.mpr hge)]; linarith only [hbd.2, hfStar_nn])
    rw [hsp, integral_const, probReal_univ, one_smul]
    have hlaw := stepCoinLaw_map_gauss_zero d
    have hW_meas : Measurable (fun c : StepCoin d => c.1 0) :=
      (measurable_pi_apply 0).comp measurable_fst
    have hmap := MeasureTheory.integral_map (μ := stepCoinLaw d)
      hW_meas.aemeasurable
      (by rw [hlaw]; exact hψ_meas.aestronglyMeasurable)
    rw [hlaw] at hmap; rw [← hmap]
    have hrad_bd := radMin_bounds hf hG0 hG1
    have hK0 : 0 ≤ (10 / radDelta P.G) * matOpNorm (matSqrtSafe snap.1)⁻¹ :=
      mul_nonneg (div_nonneg (by norm_num) (radDelta_pos hG0).le) (matOpNorm_nonneg _)
    have hlip : ∀ x y, |radExt f P.G (snap.2.1 + matApply (matSqrtSafe snap.1)⁻¹ x) -
        radExt f P.G (snap.2.1 + matApply (matSqrtSafe snap.1)⁻¹ y)| ≤
        ((10 / radDelta P.G) * matOpNorm (matSqrtSafe snap.1)⁻¹) * ‖x - y‖ := fun x y => by
      calc _ ≤ (10 / radDelta P.G) * ‖(snap.2.1 + matApply _ x) - (snap.2.1 + matApply _ y)‖ :=
            radExt_lipschitz hf hG0 hG1 _ _
        _ ≤ (10 / radDelta P.G) * (matOpNorm (matSqrtSafe snap.1)⁻¹ * ‖x - y‖) := by
            rw [add_sub_add_left_eq_sub, ← matApply_sub]
            exact mul_le_mul_of_nonneg_left (norm_matApply_le _ _) (div_nonneg (by norm_num) (radDelta_pos hG0).le)
        _ = _ := by ring
    have hint_rad : Integrable (fun w => radExt f P.G (snap.2.1 + matApply (matSqrtSafe snap.1)⁻¹ w)) (stdGauss d) := by
      simpa using integrable_hasPolyGrowth_shift (hasPolyGrowth_of_lipschitz hK0 hlip) 0
    have hint_f : Integrable (fun w => f (radProj P.G (snap.2.1 + matApply (matSqrtSafe snap.1)⁻¹ w)) - fStar) (stdGauss d) :=
      Integrable.of_bound hψ_meas.aestronglyMeasurable 1 (Filter.Eventually.of_forall fun w => by
        have hmem := radProj_mem_unitBall hG0 hG1 (snap.2.1 + matApply (matSqrtSafe snap.1)⁻¹ w)
        have hbd := hf.2.2 _ hmem; have hge := ciInf_le hf_bdd ⟨_, hmem⟩
        rw [Real.norm_eq_abs, abs_of_nonneg (sub_nonneg.mpr hge)]; linarith only [hbd.2, hfStar_nn])
    have hmono := integral_mono hint_f ((hint_rad.sub (integrable_const (radMin f P.G))).add (integrable_const (radDelta P.G))) fun w => by
      have h1 := f_radProj_le_radExt hf hG0 hG1 (snap.2.1 + matApply (matSqrtSafe snap.1)⁻¹ w)
      change f (radProj P.G (snap.2.1 + matApply (matSqrtSafe snap.1)⁻¹ w)) - fStar ≤
        radExt f P.G (snap.2.1 + matApply (matSqrtSafe snap.1)⁻¹ w) - radMin f P.G + radDelta P.G
      have hfS : fStar = ⨅ x : UnitBall d, f x.1 := rfl
      linarith only [h1, hrad_bd.2.2, hfS]
    have hadd_eq : ∫ w, (radExt f P.G (snap.2.1 + matApply (matSqrtSafe snap.1)⁻¹ w) - radMin f P.G + radDelta P.G) ∂stdGauss d =
        (∫ w, radExt f P.G (snap.2.1 + matApply (matSqrtSafe snap.1)⁻¹ w) ∂stdGauss d) - radMin f P.G + radDelta P.G := by
      have h1 : ∫ w, ((radExt f P.G (snap.2.1 + matApply (matSqrtSafe snap.1)⁻¹ w) - radMin f P.G) + radDelta P.G) ∂stdGauss d =
          (∫ w, (radExt f P.G (snap.2.1 + matApply (matSqrtSafe snap.1)⁻¹ w) - radMin f P.G) ∂stdGauss d) +
            ∫ _w, radDelta P.G ∂stdGauss d :=
        integral_add (hint_rad.sub (integrable_const (radMin f P.G))) (integrable_const (radDelta P.G))
      rw [h1, integral_sub hint_rad (integrable_const (radMin f P.G)), integral_const, integral_const, probReal_univ, one_smul, one_smul]
    have hmono' : ∫ w, (f (radProj P.G (snap.2.1 + matApply (matSqrtSafe snap.1)⁻¹ w)) - fStar) ∂stdGauss d ≤
        ∫ w, (radExt f P.G (snap.2.1 + matApply (matSqrtSafe snap.1)⁻¹ w) - radMin f P.G + radDelta P.G) ∂stdGauss d := hmono
    rw [hadd_eq] at hmono'
    simpa [gaussSmooth] using hmono'
  calc ∑ t : Fin (frameValReads P),
        ∫ τ, (f (radProj P.G (snap.2.1 + matApply (matSqrtSafe snap.1)⁻¹ ((τ t).1.1 0))) - fStar) ∂μ
      ≤ ∑ _t : Fin (frameValReads P),
          (gaussSmooth (fun w => radExt f P.G (snap.2.1 + matApply (matSqrtSafe snap.1)⁻¹ w)) 0 -
            radMin f P.G + radDelta P.G) := Finset.sum_le_sum fun t _ => hterm_le t
    _ = (frameValReads P : ℝ) *
          (gaussSmooth (fun w => radExt f P.G (snap.2.1 + matApply (matSqrtSafe snap.1)⁻¹ w)) 0 -
            radMin f P.G + radDelta P.G) := by
        rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]

/-- Scalar clipping bias bound: for active `(Q, μ)` with `penMean ≤ 1`, dropping `‖W‖ > 2 √d L`
changes the scalar expectation by at most `27 * exp(-L^2 / 4)`. -/
lemma scalar_clip_bias_le (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) {Q : Matrix (Fin d) (Fin d) ℝ} {μ : EuclideanSpace ℝ (Fin d)}
    (hact : frameActiveProp P Q μ) (hp : penMean P.G Q μ ≤ 1) (hL2 : 2 ≤ P.L) :
    let A := (matSqrtSafe Q)⁻¹
    let μ_clip := ∫ w, (if ‖w‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
      radScale P.G (μ + matApply A w) * f (radProj P.G (μ + matApply A w)) ∂stdGauss d
    |(penMean P.G Q μ + μ_clip) - gaussSmooth (fun w => radExt f P.G (μ + matApply A w)) 0| ≤
      27 * Real.exp (-P.L ^ 2 / 4) := by
  intro A μ_clip
  have ⟨_, hS_eq, _, _, hA_op, _⟩ := frameActive_matrix_bounds P hact
  have hμ2 := norm_mu_le_two_of_penMean_le_one P hact hp
  have hd0 := P.d_pos; have hd1 := P.d_ge_one; have hG0 := P.hG0; have hG1 := P.hG1
  have hA_le2 : matOpNorm A ≤ 2 := by
    dsimp [A]; rw [hS_eq]
    calc matOpNorm (matSqrt Q)⁻¹ ≤ Real.sqrt (2 / (d : ℝ)) := hA_op
      _ ≤ Real.sqrt 2 := Real.sqrt_le_sqrt (div_le_self (by norm_num) hd1)
      _ ≤ 2 := by rw [Real.sqrt_le_left (by norm_num)]; norm_num
  have hsc_le : ∀ w : EuclideanSpace ℝ (Fin d),
      radScale P.G (μ + matApply A w) ≤ 5 + 4 * ‖w‖ := fun w => by
    unfold radScale
    refine max_le (by linarith [norm_nonneg w]) ?_
    have hb := radBase_ge_half hG1
    rw [div_le_iff₀ (radBase_pos hG1)]
    have htri : ‖μ + matApply A w‖ ≤ 2 + 2 * ‖w‖ :=
      le_trans (norm_add_le _ _) (add_le_add hμ2
        (le_trans (norm_matApply_le A w) (mul_le_mul_of_nonneg_right hA_le2 (norm_nonneg w))))
    nlinarith [norm_nonneg w, htri, hb]
  have hf_bd : ∀ w : EuclideanSpace ℝ (Fin d),
      0 ≤ f (radProj P.G (μ + matApply A w)) ∧ f (radProj P.G (μ + matApply A w)) ≤ 1 := fun w =>
    hf.2.2 _ (radProj_mem_unitBall hG0 hG1 _)
  -- Integrability of `radPenalty`, `radScale * f ∘ radProj`, and the clipped term:
  have hK_pen : 0 ≤ (2 / (radBase P.G * radDelta P.G)) * matOpNorm A :=
    mul_nonneg (div_nonneg (by norm_num) (mul_nonneg (radBase_pos hG1).le (radDelta_pos hG0).le)) (matOpNorm_nonneg A)
  have hpen_int : Integrable (fun w => radPenalty P.G (μ + matApply A w)) (stdGauss d) := by
    have hlip_p : ∀ x y, |radPenalty P.G (μ + matApply A x) - radPenalty P.G (μ + matApply A y)| ≤
        ((2 / (radBase P.G * radDelta P.G)) * matOpNorm A) * ‖x - y‖ := fun x y => by
      calc _ ≤ (2 / (radBase P.G * radDelta P.G)) * ‖(μ + matApply A x) - (μ + matApply A y)‖ :=
            radPenalty_lipschitz hG0 hG1 _ _
        _ ≤ (2 / (radBase P.G * radDelta P.G)) * (matOpNorm A * ‖x - y‖) := by
            rw [add_sub_add_left_eq_sub, ← matApply_sub]
            exact mul_le_mul_of_nonneg_left (norm_matApply_le A _)
              (div_nonneg (by norm_num) (mul_nonneg (radBase_pos hG1).le (radDelta_pos hG0).le))
        _ = _ := by ring
    simpa using integrable_hasPolyGrowth_shift (hasPolyGrowth_of_lipschitz hK_pen hlip_p) 0
  have hmeas_full : Measurable (fun w : EuclideanSpace ℝ (Fin d) =>
      radScale P.G (μ + matApply A w) * f (radProj P.G (μ + matApply A w))) :=
    (continuous_radScale.measurable.comp (continuous_const.add (continuous_matApply A)).measurable).mul
      (hf.1.comp (continuous_radProj.measurable.comp (continuous_const.add (continuous_matApply A)).measurable))
  have hfull_int : Integrable (fun w => radScale P.G (μ + matApply A w) * f (radProj P.G (μ + matApply A w))) (stdGauss d) :=
    Integrable.mono' ((integrable_pow_one_add_norm d 1).const_mul 5) hmeas_full.aestronglyMeasurable
      (Filter.Eventually.of_forall fun w => by
        rw [Real.norm_eq_abs, abs_of_nonneg (mul_nonneg (radScale_pos _ _).le (hf_bd w).1), pow_one]
        have h1 := mul_le_mul_of_nonneg_left (hf_bd w).2 (radScale_pos P.G (μ + matApply A w)).le
        linarith only [h1, hsc_le w, norm_nonneg w])
  have hclip_meas : Measurable (fun w : EuclideanSpace ℝ (Fin d) =>
      (if ‖w‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
      radScale P.G (μ + matApply A w) * f (radProj P.G (μ + matApply A w))) :=
    ((Measurable.ite (measurableSet_le continuous_norm.measurable measurable_const)
        measurable_const measurable_const).mul
      (continuous_radScale.measurable.comp (continuous_const.add (continuous_matApply A)).measurable)).mul
      (hf.1.comp (continuous_radProj.measurable.comp (continuous_const.add (continuous_matApply A)).measurable))
  have hclip_int : Integrable (fun w => (if ‖w‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
      radScale P.G (μ + matApply A w) * f (radProj P.G (μ + matApply A w))) (stdGauss d) :=
    Integrable.mono' ((integrable_pow_one_add_norm d 1).const_mul 5) hclip_meas.aestronglyMeasurable
      (Filter.Eventually.of_forall fun w => by
        rw [Real.norm_eq_abs, pow_one]
        split_ifs
        · rw [one_mul, abs_of_nonneg (mul_nonneg (radScale_pos _ _).le (hf_bd w).1)]
          have h1 := mul_le_mul_of_nonneg_left (hf_bd w).2 (radScale_pos P.G (μ + matApply A w)).le
          linarith only [h1, hsc_le w, norm_nonneg w]
        · simp; positivity)
  have hsm_eq : gaussSmooth (fun w => radExt f P.G (μ + matApply A w)) 0 =
      penMean P.G Q μ + ∫ w, radScale P.G (μ + matApply A w) * f (radProj P.G (μ + matApply A w)) ∂stdGauss d := by
    unfold gaussSmooth radExt penMean
    simp only [zero_add]
    rw [integral_add hfull_int hpen_int, add_comm]
  rw [hsm_eq]
  have hsub : (penMean P.G Q μ + μ_clip) -
      (penMean P.G Q μ + ∫ w, radScale P.G (μ + matApply A w) * f (radProj P.G (μ + matApply A w)) ∂stdGauss d) =
      -(∫ w, (if ‖w‖ ≤ 2 * Real.sqrt d * P.L then (0 : ℝ) else
        radScale P.G (μ + matApply A w) * f (radProj P.G (μ + matApply A w))) ∂stdGauss d) := by
    have hdiff := integral_sub hfull_int hclip_int
    have hcongr : (fun w => radScale P.G (μ + matApply A w) * f (radProj P.G (μ + matApply A w)) -
        (if ‖w‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
          radScale P.G (μ + matApply A w) * f (radProj P.G (μ + matApply A w))) =
        fun w => if ‖w‖ ≤ 2 * Real.sqrt d * P.L then (0 : ℝ) else
          radScale P.G (μ + matApply A w) * f (radProj P.G (μ + matApply A w)) := by
      funext w; split_ifs <;> ring
    dsimp only [μ_clip]; rw [hcongr] at hdiff; linarith only [hdiff]
  rw [hsub, abs_neg]
  have htail_nn : ∀ w, 0 ≤ if ‖w‖ ≤ 2 * Real.sqrt d * P.L then (0 : ℝ) else
      radScale P.G (μ + matApply A w) * f (radProj P.G (μ + matApply A w)) := fun w => by
    split_ifs
    · exact le_rfl
    · exact mul_nonneg (radScale_pos _ _).le (hf_bd w).1
  rw [abs_of_nonneg (integral_nonneg htail_nn)]
  -- Exponential-Markov dominating bound: `≤ 27 * exp(-d L^2 / 2) * exp(‖w‖^2 / 4)`!
  have hdom : ∀ w : EuclideanSpace ℝ (Fin d),
      (if ‖w‖ ≤ 2 * Real.sqrt d * P.L then (0 : ℝ) else
        radScale P.G (μ + matApply A w) * f (radProj P.G (μ + matApply A w))) ≤
      (27 * Real.exp (-(d : ℝ) * P.L ^ 2 / 2)) * Real.exp (‖w‖ ^ 2 / 4) := fun w => by
    split_ifs with hw
    · positivity
    · push Not at hw
      have h1 : radScale P.G (μ + matApply A w) * f (radProj P.G (μ + matApply A w)) ≤ 9 * (1 + ‖w‖) := by
        have hmul := mul_le_mul_of_nonneg_left (hf_bd w).2 (radScale_pos P.G (μ + matApply A w)).le
        linarith only [hmul, hsc_le w, norm_nonneg w]
      have h2 : 1 + ‖w‖ ≤ 3 * Real.exp (‖w‖ ^ 2 / 8) := by
        have hpoly : 1 + ‖w‖ ≤ 3 * (‖w‖ ^ 2 / 8 + 1) := by nlinarith [sq_nonneg (‖w‖ - 4 / 3)]
        have hexp := Real.add_one_le_exp (‖w‖ ^ 2 / 8)
        linarith only [hpoly, hexp]
      have hsq : 4 * (d : ℝ) * P.L ^ 2 ≤ ‖w‖ ^ 2 := by
        have := pow_le_pow_left₀ (by have := P.L_pos; positivity) hw.le 2
        rw [mul_pow, mul_pow, Real.sq_sqrt hd0.le] at this
        linarith only [this]
      have h3 : (1 : ℝ) ≤ Real.exp (‖w‖ ^ 2 / 8 - (d : ℝ) * P.L ^ 2 / 2) :=
        Real.one_le_exp (by linarith only [hsq])
      have hprod : 27 * Real.exp (‖w‖ ^ 2 / 8) * Real.exp (‖w‖ ^ 2 / 8 - (d : ℝ) * P.L ^ 2 / 2) =
          (27 * Real.exp (-(d : ℝ) * P.L ^ 2 / 2)) * Real.exp (‖w‖ ^ 2 / 4) := by
        rw [mul_assoc, ← Real.exp_add, mul_assoc, ← Real.exp_add]; congr 2; ring
      have hstep1 : radScale P.G (μ + matApply A w) * f (radProj P.G (μ + matApply A w)) ≤
          27 * Real.exp (‖w‖ ^ 2 / 8) := by linarith only [h1, h2]
      have hstep2 := mul_le_mul_of_nonneg_left h3 (show 0 ≤ 27 * Real.exp (‖w‖ ^ 2 / 8) by positivity)
      linarith only [hstep1, hstep2, hprod]
  have hint_dom : Integrable (fun w => (27 * Real.exp (-(d : ℝ) * P.L ^ 2 / 2)) * Real.exp (‖w‖ ^ 2 / 4)) (stdGauss d) :=
    (stdGauss_integrable_exp_quarter_norm_sq d).const_mul _
  have hle := integral_mono_of_nonneg (Filter.Eventually.of_forall htail_nn) hint_dom
    (Filter.Eventually.of_forall hdom)
  rw [integral_const_mul, stdGauss_integral_exp_quarter_norm_sq d] at hle
  have h2le : (2 : ℝ) ^ ((d : ℝ) / 2) ≤ Real.exp (d : ℝ) := by
    have hlog2 : Real.log 2 ≤ 1 := (Real.log_le_iff_le_exp (by norm_num)).mpr
      (by linarith [Real.add_one_le_exp (1 : ℝ)])
    rw [Real.rpow_def_of_pos (by norm_num : (0 : ℝ) < 2)]
    exact Real.exp_le_exp.mpr (by nlinarith [hd0])
  calc ∫ w, (if ‖w‖ ≤ 2 * Real.sqrt d * P.L then (0 : ℝ) else
          radScale P.G (μ + matApply A w) * f (radProj P.G (μ + matApply A w))) ∂stdGauss d
      ≤ 27 * Real.exp (-(d : ℝ) * P.L ^ 2 / 2) * (2 : ℝ) ^ ((d : ℝ) / 2) := hle
    _ ≤ 27 * Real.exp (-(d : ℝ) * P.L ^ 2 / 2) * Real.exp (d : ℝ) :=
        mul_le_mul_of_nonneg_left h2le (by positivity)
    _ = 27 * Real.exp (-(d : ℝ) * (P.L ^ 2 / 2 - 1)) := by rw [mul_assoc, ← Real.exp_add]; congr 2; ring
    _ ≤ 27 * Real.exp (-P.L ^ 2 / 4) := by
        refine mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr ?_) (by norm_num)
        have hL4 : P.L ^ 2 / 4 ≤ P.L ^ 2 / 2 - 1 := by nlinarith
        have hmul := mul_le_mul_of_nonneg_right hd1 (show 0 ≤ P.L ^ 2 / 2 - 1 by nlinarith)
        linarith only [hL4, hmul]

/-- Concentration of `evalIdxKernel`: on any valid active real index `(rec, idx)` satisfying
`frameActiveProp P Q μ` and `penMean P.G Q μ ≤ 1`, the returned estimate is within `h / 8` of
`gaussSmooth (radExt f P.G (μ + A ·)) 0` except with probability `≤ exp(-2 L)`. -/
theorem evalIdxKernel_valid_conc :
    ∃ C₀_val : ℝ, 500000 ≤ C₀_val ∧
      ∀ {d : ℕ} (P : StageParams d), C₀_val ≤ P.C₀ →
        ∀ {f : EuclideanSpace ℝ (Fin d) → ℝ}, IsConvexBoundedLoss f →
          ∀ (p : FrameRecord d P.nFrame × Fin P.nFrame),
            let snap := p.1.1 ⟨p.2.1, Nat.lt_succ_of_lt p.2.2⟩
            ((!p.1.2) && snap.2.2.1 && (!snap.2.2.2)) = true →
            frameActiveProp P snap.1 snap.2.1 →
            penMean P.G snap.1 snap.2.1 ≤ 1 →
            ((canMeasure ((evalIdxKernel P).toBM p) f)
              {τ | P.h / 8 < |((evalIdxKernel P).output p τ).2.1 -
                gaussSmooth (fun w => radExt f P.G (snap.2.1 + matApply (matSqrtSafe snap.1)⁻¹ w)) 0|}).toReal ≤
              Real.exp (-2 * P.L) := by
  obtain ⟨C_bias, _, hbias_c⟩ := poly_mul_exp_neg_L_sq_le (c := 1 / 4) (ε := (10 ^ 5 : ℝ)⁻¹)
    (by norm_num) (by positivity) 0 1
  refine ⟨max 500000 C_bias, le_max_left _ _, fun {d} P hC₀ {f} hf p => ?_⟩
  intro snap hvalid hact hpen
  have hL_ge : 500000 ≤ P.L := le_trans (le_trans (le_max_left _ _) hC₀) P.L_ge_C0
  have hC_b : C_bias ≤ P.C₀ := le_trans (le_max_right _ _) hC₀
  have hL0 := P.L_pos; have hL1 := P.L_ge_one; have hh0 := P.h_pos; have hd1 := P.d_ge_one
  let A := (matSqrtSafe snap.1)⁻¹
  let F_true := gaussSmooth (fun w => radExt f P.G (snap.2.1 + matApply A w)) 0
  let μ_clip : ℝ := ∫ w, (if ‖w‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
    radScale P.G (snap.2.1 + matApply A w) * f (radProj P.G (snap.2.1 + matApply A w)) ∂stdGauss d
  -- Bias ≤ h / 16:
  have hbias_le : |(penMean P.G snap.1 snap.2.1 + μ_clip) - F_true| ≤ P.h / 16 := by
    have hb1 := scalar_clip_bias_le P hf hact hpen (by linarith only [hL_ge])
    have hb2 := hbias_c P.C₀ hC_b d P.hd P.G P.hG0 P.hG1
    rw [pow_zero, one_mul, pow_one] at hb2
    have hdG : P.G / 100 ≤ P.h := P.h_ge_G_div_100
    have hinv : (1 / P.G) * Real.exp (-P.L ^ 2 / 4) ≤ (10 ^ 5 : ℝ)⁻¹ := by
      have h1 : 1 / P.G ≤ (d : ℝ) / P.G := div_le_div_of_nonneg_right hd1 P.hG0.le
      have h2 := mul_le_mul_of_nonneg_right h1 (Real.exp_pos (-P.L ^ 2 / 4)).le
      have hb2' : (d : ℝ) / P.G * Real.exp (-P.L ^ 2 / 4) ≤ (10 ^ 5 : ℝ)⁻¹ := by
        have heq : -(1 / 4 : ℝ) * P.L ^ 2 = -P.L ^ 2 / 4 := by ring
        change (d : ℝ) / P.G * Real.exp (-(1 / 4 : ℝ) * P.L ^ 2) ≤ (10 ^ 5 : ℝ)⁻¹ at hb2
        rwa [heq] at hb2
      linarith only [h2, hb2']
    have hmul := mul_le_mul_of_nonneg_left hinv P.hG0.le
    rw [← mul_assoc, mul_one_div_cancel P.hG0.ne', one_mul] at hmul
    have h27 : 27 * Real.exp (-P.L ^ 2 / 4) ≤ 27 * (P.G / 10 ^ 5) := by linarith only [hmul]
    linarith only [hb1, h27, hdG, P.hG0]
  -- Apply `canMeasure_azuma_hoeffding` to `g k = (frameValClipRead - μ_clip) / kVal`!
  set kVal := frameValReads P
  have hkVal_pos : (0 : ℝ) < kVal := Nat.cast_pos.mpr (frameValReads_pos P)
  let g : ∀ k : ℕ, k < kVal → Transcript d k → StepCoin d → Bool → ℝ :=
    fun _ _ _ c bit => (frameValClipRead P snap.1 snap.2.1 (c.1 0) bit - μ_clip) / (kVal : ℝ)
  have hg_meas : ∀ k (hk : k < kVal), Measurable (fun q : Transcript d k × StepCoin d × Bool => g k hk q.1 q.2.1 q.2.2) :=
    fun k _ => by
      dsimp [g, frameValClipRead]
      have hW : Measurable (fun q : Transcript d k × StepCoin d × Bool => q.2.1.1 0) :=
        (measurable_pi_apply 0).comp (measurable_fst.comp (measurable_fst.comp measurable_snd))
      have hb : Measurable (fun q : Transcript d k × StepCoin d × Bool => q.2.2) :=
        measurable_snd.comp measurable_snd
      have hX : Measurable (fun q : Transcript d k × StepCoin d × Bool => snap.2.1 + matApply A (q.2.1.1 0)) :=
        measurable_const.add ((continuous_matApply A).measurable.comp hW)
      exact ((((Measurable.ite (measurableSet_le (continuous_norm.measurable.comp hW) measurable_const)
          measurable_const measurable_const).mul (continuous_radScale.measurable.comp hX)).mul
          (Measurable.ite (hb (measurableSet_singleton true)) measurable_const measurable_const)).sub measurable_const).div_const _
  have hread_bd : ∀ (c : StepCoin d) (bit : Bool), 0 ≤ frameValClipRead P snap.1 snap.2.1 (c.1 0) bit ∧
      frameValClipRead P snap.1 snap.2.1 (c.1 0) bit ≤ 10 * P.L := fun c bit => by
    unfold frameValClipRead
    split_ifs with hw hbit
    · refine ⟨by have := radScale_pos P.G (snap.2.1 + matApply A (c.1 0)); positivity, ?_⟩
      simpa using radScale_le_ten_L_of_clip P hact hpen hw
    · simp; positivity
    · simp; positivity
    · simp; positivity
  have hμ_bd : 0 ≤ μ_clip ∧ μ_clip ≤ 10 * P.L := by
    have hpt : ∀ w : EuclideanSpace ℝ (Fin d),
        0 ≤ (if ‖w‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
          radScale P.G (snap.2.1 + matApply A w) * f (radProj P.G (snap.2.1 + matApply A w)) ∧
        (if ‖w‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
          radScale P.G (snap.2.1 + matApply A w) * f (radProj P.G (snap.2.1 + matApply A w)) ≤ 10 * P.L := fun w => by
      have hfb := hf.2.2 _ (radProj_mem_unitBall P.hG0 P.hG1 (snap.2.1 + matApply A w))
      split_ifs with hw
      · rw [one_mul]
        refine ⟨mul_nonneg (radScale_pos _ _).le hfb.1, ?_⟩
        calc radScale P.G (snap.2.1 + matApply A w) * f (radProj P.G (snap.2.1 + matApply A w))
            ≤ radScale P.G (snap.2.1 + matApply A w) * 1 :=
              mul_le_mul_of_nonneg_left hfb.2 (radScale_pos _ _).le
          _ ≤ 10 * P.L := by simpa using radScale_le_ten_L_of_clip P hact hpen hw
      · simp; positivity
    refine ⟨integral_nonneg fun w => (hpt w).1, ?_⟩
    calc μ_clip ≤ ∫ _w, (10 * P.L) ∂stdGauss d :=
          integral_mono_of_nonneg (Filter.Eventually.of_forall fun w => (hpt w).1) (integrable_const _)
            (Filter.Eventually.of_forall fun w => (hpt w).2)
      _ = 10 * P.L := by rw [integral_const, probReal_univ, one_smul]
  have hbd : ∀ k (hk : k < kVal) τ₁ c bit, |g k hk τ₁ c bit| ≤ 10 * P.L / (kVal : ℝ) := fun _ _ _ c bit => by
    dsimp [g]; rw [abs_div, abs_of_pos hkVal_pos]
    refine div_le_div_of_nonneg_right ?_ hkVal_pos.le
    rw [abs_le]; constructor <;> linarith only [(hread_bd c bit).1, (hread_bd c bit).2, hμ_bd.1, hμ_bd.2]
  have hzero : ∀ k (hk : k < kVal) (τ₁ : Transcript d k),
      ∫ c, (f (((evalIdxKernel P).toBM p).choose ⟨k, hk⟩ τ₁ c) * g k hk τ₁ c true +
        (1 - f (((evalIdxKernel P).toBM p).choose ⟨k, hk⟩ τ₁ c)) * g k hk τ₁ c false) ∂stepCoinLaw d = 0 := by
    intro k hk τ₁
    have hch : ((evalIdxKernel P).toBM p).choose ⟨k, hk⟩ τ₁ =
        fun c => radProj P.G (snap.2.1 + matApply A (c.1 0)) := by
      funext c
      dsimp [HaltingKernel.toBM, StateMachine.toBinarizedMachine]
      rw [evalIdxKernel_valid_runState P p hvalid k hk.le τ₁]
      dsimp [evalIdxKernel, evalIdxSM, A]
      have hlt : ¬(frameValReads P ≤ k) := Nat.not_le.mpr hk
      simp [hlt]; rfl
    rw [hch]
    have hpt : ∀ c : StepCoin d,
        f (radProj P.G (snap.2.1 + matApply A (c.1 0))) * g k hk τ₁ c true +
        (1 - f (radProj P.G (snap.2.1 + matApply A (c.1 0)))) * g k hk τ₁ c false =
        (kVal : ℝ)⁻¹ * ((if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
          radScale P.G (snap.2.1 + matApply A (c.1 0)) * f (radProj P.G (snap.2.1 + matApply A (c.1 0))) - μ_clip) :=
      fun c => by dsimp [g, frameValClipRead]; ring
    simp_rw [hpt]
    rw [integral_const_mul]
    have hψ_meas : Measurable (fun w : EuclideanSpace ℝ (Fin d) =>
        (if ‖w‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
          radScale P.G (snap.2.1 + matApply A w) * f (radProj P.G (snap.2.1 + matApply A w)) - μ_clip) :=
      (((Measurable.ite (measurableSet_le continuous_norm.measurable measurable_const)
          measurable_const measurable_const).mul
        (continuous_radScale.measurable.comp (continuous_const.add (continuous_matApply A)).measurable)).mul
        (hf.1.comp (continuous_radProj.measurable.comp (continuous_const.add (continuous_matApply A)).measurable))).sub measurable_const
    have hlaw := stepCoinLaw_map_gauss_zero d
    have hW_meas : Measurable (fun c : StepCoin d => c.1 0) :=
      (measurable_pi_apply 0).comp measurable_fst
    have hmap := MeasureTheory.integral_map (μ := stepCoinLaw d)
      hW_meas.aemeasurable
      (by rw [hlaw]; exact hψ_meas.aestronglyMeasurable)
    rw [hlaw] at hmap
    change (kVal : ℝ)⁻¹ * ∫ c, (fun w => (if ‖w‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
        radScale P.G (snap.2.1 + matApply A w) * f (radProj P.G (snap.2.1 + matApply A w)) - μ_clip) (c.1 0) ∂stepCoinLaw d = 0
    rw [← hmap]
    have hint1 : Integrable (fun w => (if ‖w‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
        radScale P.G (snap.2.1 + matApply A w) * f (radProj P.G (snap.2.1 + matApply A w))) (stdGauss d) :=
      Integrable.of_bound
        ((((Measurable.ite (measurableSet_le continuous_norm.measurable measurable_const)
            measurable_const measurable_const).mul
          (continuous_radScale.measurable.comp (continuous_const.add (continuous_matApply A)).measurable)).mul
          (hf.1.comp (continuous_radProj.measurable.comp (continuous_const.add (continuous_matApply A)).measurable)))).aestronglyMeasurable
        (10 * P.L) (Filter.Eventually.of_forall fun w => by
          have hfb := hf.2.2 _ (radProj_mem_unitBall P.hG0 P.hG1 (snap.2.1 + matApply A w))
          rw [Real.norm_eq_abs]; split_ifs with hw
          · rw [one_mul, abs_of_nonneg (mul_nonneg (radScale_pos _ _).le hfb.1)]
            calc _ ≤ radScale P.G (snap.2.1 + matApply A w) * 1 := mul_le_mul_of_nonneg_left hfb.2 (radScale_pos _ _).le
              _ ≤ 10 * P.L := by simpa using radScale_le_ten_L_of_clip P hact hpen hw
          · simp; positivity)
    rw [integral_sub hint1 (integrable_const μ_clip), integral_const, probReal_univ, one_smul]
    change (kVal : ℝ)⁻¹ * (μ_clip - μ_clip) = 0
    simp
  have hV_eq : ∑ _k ∈ Finset.range kVal, (10 * P.L / (kVal : ℝ)) ^ 2 = 100 * P.L ^ 2 / (kVal : ℝ) := by
    rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]
    field_simp [hkVal_pos.ne']; ring
  have hV_pos : 0 < ∑ _k ∈ Finset.range kVal, (10 * P.L / (kVal : ℝ)) ^ 2 := by rw [hV_eq]; positivity
  have haz := canMeasure_azuma_hoeffding ((evalIdxKernel P).toBM p) hf kVal le_rfl g hg_meas
    (fun _ => 10 * P.L / (kVal : ℝ)) (fun _ => by positivity) hbd hzero (t := P.h / 16) (by positivity) hV_pos
  -- Relate `{τ | h / 8 < |out - F_true|}` to the Azuma event `{τ | h / 16 ≤ |∑ g|}`:
  have hsub : {τ : Transcript d kVal | P.h / 8 < |((evalIdxKernel P).output p τ).2.1 - F_true|} ⊆
      {τ : Transcript d kVal | P.h / 16 ≤ |∑ k : Fin kVal,
        g k.1 k.2 (takeTranscript k.1 k.2.le τ) (τ k).1 (τ k).2|} := by
    intro τ hτ
    simp only [Set.mem_ofPred_eq] at hτ ⊢
    have hout : ((evalIdxKernel P).output p τ).2.1 =
        penMean P.G snap.1 snap.2.1 + (∑ i : Fin kVal, frameValClipRead P snap.1 snap.2.1 ((τ i).1.1 0) (τ i).2) / (kVal : ℝ) := by
      unfold HaltingKernel.output
      rw [evalIdxKernel_valid_runState P p hvalid kVal le_rfl τ]; rfl
    have hsum_eq : (∑ k : Fin kVal, g k.1 k.2 (takeTranscript k.1 k.2.le τ) (τ k).1 (τ k).2) =
        ((∑ i : Fin kVal, frameValClipRead P snap.1 snap.2.1 ((τ i).1.1 0) (τ i).2) / (kVal : ℝ)) - μ_clip := by
      dsimp [g]
      rw [← Finset.sum_div, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
        nsmul_eq_mul, sub_div, mul_div_cancel_left₀ _ hkVal_pos.ne']
    rw [hsum_eq]
    have htri := abs_add_le (((∑ i : Fin kVal, frameValClipRead P snap.1 snap.2.1 ((τ i).1.1 0) (τ i).2) / (kVal : ℝ)) - μ_clip)
      ((penMean P.G snap.1 snap.2.1 + μ_clip) - F_true)
    have hrew : ((∑ i : Fin kVal, frameValClipRead P snap.1 snap.2.1 ((τ i).1.1 0) (τ i).2) / (kVal : ℝ)) - μ_clip +
        ((penMean P.G snap.1 snap.2.1 + μ_clip) - F_true) = ((evalIdxKernel P).output p τ).2.1 - F_true := by
      rw [hout]; ring
    rw [hrew] at htri
    linarith only [hτ, htri, hbias_le]
  have : IsProbabilityMeasure (canMeasure ((evalIdxKernel P).toBM p) f) :=
    isProbabilityMeasure_canMeasure _ hf
  have hmeas_le := ENNReal.toReal_mono (measure_ne_top (canMeasure ((evalIdxKernel P).toBM p) f) _)
    (measure_mono (μ := canMeasure ((evalIdxKernel P).toBM p) f) hsub)
  refine le_trans (le_trans hmeas_le haz) ?_
  rw [hV_eq]
  have hexp_le : -(P.h / 16) ^ 2 / (2 * (100 * P.L ^ 2 / (kVal : ℝ))) ≤ -3 * P.L := by
    have h1 : -(P.h / 16) ^ 2 / (2 * (100 * P.L ^ 2 / (kVal : ℝ))) =
        -(P.h ^ 2 * (kVal : ℝ)) / (51200 * P.L ^ 2) := by field_simp [hkVal_pos.ne', hL0.ne']; ring
    rw [h1, div_le_iff₀ (by positivity : 0 < 51200 * P.L ^ 2)]
    have hk_ge : P.L ^ 6 ≤ P.h ^ 2 * (kVal : ℝ) := by
      have := mul_le_mul_of_nonneg_left (frameValReads_ge P) (sq_nonneg P.h)
      rwa [mul_div_cancel₀ _ (sq_pos_of_pos hh0).ne'] at this
    have hL6 : 51200 * 3 * P.L ^ 3 ≤ P.L ^ 6 := by
      have h3 : P.L ^ 6 = P.L ^ 3 * P.L ^ 3 := by rw [← pow_add]
      have hL3 : (153600 : ℝ) ≤ P.L ^ 3 := by
        calc (153600 : ℝ) ≤ (500000 : ℝ) ^ 3 := by norm_num
          _ ≤ P.L ^ 3 := pow_le_pow_left₀ (by norm_num) hL_ge 3
      rw [h3]; nlinarith [pow_nonneg hL0.le 3]
    linarith only [hk_ge, hL6]
  have h2exp : 2 * Real.exp (-3 * P.L) ≤ Real.exp (-2 * P.L) := by
    have h2 : (2 : ℝ) ≤ Real.exp P.L := by linarith [Real.add_one_le_exp P.L, hL_ge]
    have hmul := mul_le_mul_of_nonneg_right h2 (Real.exp_pos (-3 * P.L)).le
    have heq : Real.exp P.L * Real.exp (-3 * P.L) = Real.exp (-2 * P.L) := by
      rw [← Real.exp_add]; congr 1; ring
    linarith only [hmul, heq]
  exact le_trans (mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr hexp_le) (by norm_num)) h2exp

/-- One selection trial step: draw one uniform index from `rec`, validate it, and update `best`. -/
noncomputable def oneSelStep (P : StageParams d) :
    HaltingKernel d (1 + frameValReads P) (FrameRecord d P.nFrame × CandOut d)
      (FrameRecord d P.nFrame × CandOut d) :=
  ((((drawIdxKernel P).comp (evalIdxKernel P)).withInput).liftFst).mapOut
    (fun q => (q.1.1, pickBetter q.2 q.1.2))
    ((measurable_fst.comp measurable_fst).prodMk
      (measurable_pickBetter.comp (measurable_snd.prodMk (measurable_snd.comp measurable_fst))))

/-- Deterministic budget of `frameSelectKernel P`: `nFrame + (1 + ⌈L^6 / h^2⌉) * ⌈L^2⌉`. -/
noncomputable abbrev frameSelectBudget (P : StageParams d) : ℕ :=
  P.nFrame + (1 + frameValReads P) * frameSelDraws P

/-- **Section 6.4 Master Frame Selection Kernel**: runs `frameRunKernel P`, performs `⌈L^2⌉`
independent uniform validation trials keeping the smallest valid estimate, and returns `(ok, m, A)`. -/
noncomputable def frameSelectKernel (P : StageParams d) :
    HaltingKernel d (frameSelectBudget P) Unit (FrameOut d) :=
  (((frameRunKernel P).mapOut
      (fun rec => (rec, (false, (0 : ℝ), (0 : EuclideanSpace ℝ (Fin d)), (1 : Matrix (Fin d) (Fin d) ℝ))))
      (measurable_id.prodMk measurable_const)).comp
    (iterKernel (oneSelStep P) (frameSelDraws P))).mapOut
    (fun q => (q.2.1, q.2.2.2.1, q.2.2.2.2))
    ((measurable_fst.comp measurable_snd).prodMk
      ((measurable_fst.comp (measurable_snd.comp (measurable_snd.comp measurable_snd))).prodMk
        (measurable_snd.comp (measurable_snd.comp (measurable_snd.comp measurable_snd)))))

end SelectionKernels

/-! ### Part 3: Master Specification of `frameSelectKernel` (Section 6.4) -/
section FrameSelectSpec

variable {d : ℕ}

/-- Safety predicate for a candidate `(valid, est, μ, A)` relative to a frame-run transcript `τ₁`:
if `valid`, then `(μ, A)` is one of the recorded frames `(μ_j, S_j⁻¹)` and `F_j ≤ est + h / 8`. -/
def CandSafe (P : StageParams d) (f : EuclideanSpace ℝ (Fin d) → ℝ)
    (τ₁ : Transcript d P.nFrame) (cand : CandOut d) : Prop :=
  cand.1 = true →
    ∃ j : Fin (P.nFrame + 1),
      cand.2.2.1 = trajMu P τ₁ j ∧
      cand.2.2.2 = (trajS P τ₁ j)⁻¹ ∧
      gaussSmooth (fun w => radExt f P.G (trajMu P τ₁ j + matApply (trajS P τ₁ j)⁻¹ w)) 0 ≤
        cand.2.1 + P.h / 8

/-- Hit predicate for a candidate `(valid, est, μ, A)`: valid and `est ≤ f₀ + 5 h / 8`. -/
def CandHit (P : StageParams d) (f : EuclideanSpace ℝ (Fin d) → ℝ) (cand : CandOut d) : Prop :=
  cand.1 = true ∧ cand.2.1 ≤ radMin f P.G + 5 * P.h / 8

lemma measurableSet_candSafe (P : StageParams d) (f : EuclideanSpace ℝ (Fin d) → ℝ)
    (τ₁ : Transcript d P.nFrame) :
    MeasurableSet {p : FrameRecord d P.nFrame × CandOut d | CandSafe P f τ₁ p.2} := by
  have heq : {p : FrameRecord d P.nFrame × CandOut d | CandSafe P f τ₁ p.2} =
      {p | p.2.1 = false} ∪ ⋃ j : Fin (P.nFrame + 1),
        ({p | p.2.2.2.1 = trajMu P τ₁ j} ∩ {p | p.2.2.2.2 = (trajS P τ₁ j)⁻¹} ∩
          {p | gaussSmooth (fun w => radExt f P.G (trajMu P τ₁ j + matApply (trajS P τ₁ j)⁻¹ w)) 0 ≤
            p.2.2.1 + P.h / 8}) := by
    ext p; simp only [Set.mem_ofPred_eq, Set.mem_union, Set.mem_iUnion, Set.mem_inter_iff, CandSafe]
    cases h : p.2.1 <;> simp [and_assoc]
  rw [heq]
  refine ((measurable_fst.comp measurable_snd) (measurableSet_singleton false)).union
    (MeasurableSet.iUnion fun j => ?_)
  have hμ : MeasurableSet {p : FrameRecord d P.nFrame × CandOut d | p.2.2.2.1 = trajMu P τ₁ j} :=
    (measurable_fst.comp (measurable_snd.comp (measurable_snd.comp measurable_snd))) (measurableSet_singleton _)
  have hA : MeasurableSet {p : FrameRecord d P.nFrame × CandOut d | p.2.2.2.2 = (trajS P τ₁ j)⁻¹} :=
    (measurable_snd.comp (measurable_snd.comp (measurable_snd.comp measurable_snd))) (measurableSet_singleton _)
  have hest : MeasurableSet {p : FrameRecord d P.nFrame × CandOut d |
      gaussSmooth (fun w => radExt f P.G (trajMu P τ₁ j + matApply (trajS P τ₁ j)⁻¹ w)) 0 ≤ p.2.2.1 + P.h / 8} :=
    measurableSet_le measurable_const ((measurable_fst.comp (measurable_snd.comp measurable_snd)).add measurable_const)
  exact (hμ.inter hA).inter hest

lemma measurableSet_candHit (P : StageParams d) (f : EuclideanSpace ℝ (Fin d) → ℝ) :
    MeasurableSet {p : FrameRecord d P.nFrame × CandOut d | CandHit P f p.2} :=
  ((measurable_fst.comp measurable_snd) (measurableSet_singleton true)).inter
    (measurableSet_le (measurable_fst.comp (measurable_snd.comp measurable_snd)) measurable_const)

lemma pickBetter_preserves_safe (P : StageParams d) (f : EuclideanSpace ℝ (Fin d) → ℝ)
    (τ₁ : Transcript d P.nFrame) {c1 c2 : CandOut d}
    (h1 : CandSafe P f τ₁ c1) (h2 : CandSafe P f τ₁ c2) :
    CandSafe P f τ₁ (pickBetter c1 c2) := by
  unfold pickBetter; split_ifs <;> assumption

lemma pickBetter_preserves_hit_left (P : StageParams d) (f : EuclideanSpace ℝ (Fin d) → ℝ)
    {c1 c2 : CandOut d} (h1 : CandHit P f c1) : CandHit P f (pickBetter c1 c2) := by
  unfold pickBetter
  simp only [h1.1, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
  split_ifs with h2 hlt
  · exact h1
  · cases hc2 : c2.1
    · simp [hc2] at h2
    · exact ⟨hc2, by linarith only [hlt, h1.2]⟩
  · exact h1

lemma pickBetter_preserves_hit_right (P : StageParams d) (f : EuclideanSpace ℝ (Fin d) → ℝ)
    {c1 c2 : CandOut d} (h2 : CandHit P f c2) : CandHit P f (pickBetter c1 c2) := by
  unfold pickBetter
  split_ifs with h1 h2' hlt
  · exact h2
  · simp [h2.1] at h2'
  · exact h2
  · cases hc1 : c1.1
    · simp [hc1] at h1
    · exact ⟨hc1, by linarith only [hlt, h2.2]⟩

/-- Helper lemma: `HaltingKernel.withInput` preserves `toBM`, `activeCost`, and `output` cleanly. -/
private lemma withInput_runState {N : ℕ} {α β : Type} [MeasurableSpace α] [MeasurableSpace β]
    (K : HaltingKernel d N α β) (a : α) :
    ∀ {k : ℕ} (τ : Transcript d k),
      K.withInput.sm.runState (K.withInput.init a) τ = (a, K.sm.runState (K.init a) τ)
  | 0, _ => rfl
  | k + 1, τ => by
      dsimp only [StateMachine.runState]
      rw [withInput_runState K a (takeTranscript k (Nat.le_succ k) τ)]; rfl

private lemma withInput_toBM {N : ℕ} {α β : Type} [MeasurableSpace α] [MeasurableSpace β]
    (K : HaltingKernel d N α β) (a : α) : K.withInput.toBM a = K.toBM a := by
  dsimp [HaltingKernel.toBM, StateMachine.toBinarizedMachine]
  congr; funext t h c; rw [withInput_runState K a h]; rfl

private lemma withInput_output {N : ℕ} {α β : Type} [MeasurableSpace α] [MeasurableSpace β]
    (K : HaltingKernel d N α β) (a : α) (τ : Transcript d N) :
    K.withInput.output a τ = (a, K.output a τ) := by
  dsimp [HaltingKernel.output]; rw [withInput_runState K a τ]; rfl

private lemma withInput_activeCost {N : ℕ} {α β : Type} [MeasurableSpace α] [MeasurableSpace β]
    (K : HaltingKernel d N α β) (a : α) (f : EuclideanSpace ℝ (Fin d) → ℝ) (τ : Transcript d N) :
    K.withInput.activeCost a f τ = K.activeCost a f τ := by
  unfold HaltingKernel.activeCost
  refine Finset.sum_congr rfl fun t _ => ?_
  have hst : K.withInput.stateAt a t.1 t.2.le τ = (a, K.stateAt a t.1 t.2.le τ) :=
    withInput_runState K a (takeTranscript t.1 t.2.le τ)
  rw [hst, withInput_toBM K a]; rfl

/-- One-step trial bounds for `oneSelStep P` on any trajectory `τ₁` satisfying `FrameGoodEvent P f τ₁`. -/
private theorem frameSelect_oneStep_spec :
    ∃ C₀_step : ℝ, 500000 ≤ C₀_step ∧
      ∀ {d : ℕ} (P : StageParams d), C₀_step ≤ P.C₀ →
        ∀ {f : EuclideanSpace ℝ (Fin d) → ℝ}, IsConvexBoundedLoss f →
          ∀ {τ₁ : Transcript d P.nFrame}, FrameGoodEvent P f τ₁ →
            let frec := (frameRunKernel P).output () τ₁
            (∀ c τ, ((oneSelStep P).output (frec, c) τ).1 = frec) ∧
            (∀ c, ∫ τ, (oneSelStep P).activeCost (frec, c) f τ ∂canMeasure ((oneSelStep P).toBM (frec, c)) f ≤
              1 + 4 * P.L ^ 6 / P.h) ∧
            (∀ c, CandSafe P f τ₁ c →
              ∫ τ, ({q : FrameRecord d P.nFrame × CandOut d | ¬ CandSafe P f τ₁ q.2}).indicator (fun _ => (1 : ℝ))
                ((oneSelStep P).output (frec, c) τ) ∂canMeasure ((oneSelStep P).toBM (frec, c)) f ≤ Real.exp (-2 * P.L)) ∧
            (∀ c, ∫ τ, ({q : FrameRecord d P.nFrame × CandOut d | ¬ CandHit P f q.2}).indicator (fun _ => (1 : ℝ))
                ((oneSelStep P).output (frec, c) τ) ∂canMeasure ((oneSelStep P).toBM (frec, c)) f ≤ 1 / 2) := by
  obtain ⟨C₀_ns, hC_ns, hns⟩ := frame_no_stop_and_bill_bounds
  obtain ⟨C₀_val, hC_val, hval⟩ := evalIdxKernel_valid_conc
  refine ⟨max 500000 (max C₀_ns C₀_val), le_max_left _ _, fun {d} P hC₀ {f} hf {τ₁} hgood => ?_⟩
  have hL_ge : 500000 ≤ P.L := le_trans (le_trans (le_max_left _ _) hC₀) P.L_ge_C0
  have hC_ns' : C₀_ns ≤ P.C₀ := le_trans (le_trans (le_max_left _ _) (le_max_right _ _)) hC₀
  have hC_val' : C₀_val ≤ P.C₀ := le_trans (le_trans (le_max_right _ _) (le_max_right _ _)) hC₀
  have hL0 := P.L_pos; have hG0 := P.hG0; have hh0 := P.h_pos
  intro frec
  have ⟨hno_stop, _, _, hbill_sum, hgreat_card⟩ := hns P hC_ns' hf hgood
  have hspec := frameRunKernel_trajectory_spec P τ₁
  have hrec_ns : frec.2 = false := hno_stop.2
  have hinv_fin : FrameStateInv P (frameFinalState P τ₁) := hspec.1
  let rawT := (drawIdxKernel P).comp (evalIdxKernel P)
  have hone_bm : ∀ c, (oneSelStep P).toBM (frec, c) = rawT.toBM frec := fun c => by
    change (rawT.withInput.liftFst).toBM (frec, c) = rawT.toBM frec
    rw [HaltingKernel.liftFst_toBM, withInput_toBM]
  have hone_cost : ∀ c τ, (oneSelStep P).activeCost (frec, c) f τ = rawT.activeCost frec f τ := fun c τ => by
    change (rawT.withInput.liftFst).activeCost (frec, c) f τ = rawT.activeCost frec f τ
    rw [HaltingKernel.liftFst_activeCost, withInput_activeCost]
  have hone_out : ∀ c τ, (oneSelStep P).output (frec, c) τ = (frec, pickBetter c (rawT.output frec τ)) := fun c τ => by
    dsimp [oneSelStep, HaltingKernel.mapOut, HaltingKernel.output]
    change (let q := rawT.withInput.liftFst.output (frec, c) τ; (q.1.1, pickBetter q.2 q.1.2)) = _
    rw [HaltingKernel.liftFst_output, withInput_output]; rfl
  refine ⟨fun c τ => by rw [hone_out], fun c => ?_, fun c hcsafe => ?_, fun c => ?_⟩
  · -- (2) Expected active cost of `rawT` at `frec`:
    simp_rw [hone_bm, hone_cost]
    rw [HaltingKernel.expected_activeCost_comp (drawIdxKernel P) (evalIdxKernel P) frec hf]
    have : IsProbabilityMeasure (canMeasure ((drawIdxKernel P).toBM frec) f) :=
      isProbabilityMeasure_canMeasure _ hf
    have hc1 : ∫ τ', (drawIdxKernel P).activeCost frec f τ' ∂canMeasure ((drawIdxKernel P).toBM frec) f ≤ 1 := by
      calc _ ≤ ∫ _τ', (1 : ℝ) ∂canMeasure ((drawIdxKernel P).toBM frec) f :=
            integral_mono_of_nonneg (Filter.Eventually.of_forall fun τ' => (drawIdxKernel P).activeCost_nonneg frec hf τ')
              (integrable_const 1)
              (Filter.Eventually.of_forall fun τ' => by simpa using (drawIdxKernel P).activeCost_le_budget frec hf τ')
        _ = 1 := by rw [integral_const, probReal_univ, one_smul]
    let evalCost : FrameRecord d P.nFrame × Fin P.nFrame → ℝ := fun q =>
      ∫ τ₂, (evalIdxKernel P).activeCost q f τ₂ ∂canMeasure ((evalIdxKernel P).toBM q) f
    have heval_bd : ∀ q, |evalCost q| ≤ (frameValReads P : ℝ) := fun q => by
      have : IsProbabilityMeasure (canMeasure ((evalIdxKernel P).toBM q) f) := isProbabilityMeasure_canMeasure _ hf
      have hnn : 0 ≤ evalCost q := integral_nonneg fun τ₂ => (evalIdxKernel P).activeCost_nonneg q hf τ₂
      rw [abs_of_nonneg hnn]
      calc evalCost q ≤ ∫ _τ₂, (frameValReads P : ℝ) ∂canMeasure ((evalIdxKernel P).toBM q) f :=
            integral_mono_of_nonneg (Filter.Eventually.of_forall fun τ₂ => (evalIdxKernel P).activeCost_nonneg q hf τ₂)
              (integrable_const _) (Filter.Eventually.of_forall fun τ₂ => (evalIdxKernel P).activeCost_le_budget q hf τ₂)
        _ = (frameValReads P : ℝ) := by rw [integral_const, probReal_univ, one_smul]
    change (∫ τ', (drawIdxKernel P).activeCost frec f τ' ∂canMeasure ((drawIdxKernel P).toBM frec) f) +
      (∫ τ', evalCost ((drawIdxKernel P).output frec τ') ∂canMeasure ((drawIdxKernel P).toBM frec) f) ≤ _
    rw [integral_drawIdxKernel_out P frec hf heval_bd]
    have hidx_le : ∀ idx : Fin P.nFrame, evalCost (frec, idx) ≤
        (frameValReads P : ℝ) * (frameStepExcess P f τ₁ idx + radDelta P.G) := fun idx => by
      let snap := frec.1 ⟨idx.1, Nat.lt_succ_of_lt idx.2⟩
      cases hv : ((!frec.2) && snap.2.2.1 && (!snap.2.2.2))
      · have h0 : ∀ τ₂, (evalIdxKernel P).activeCost (frec, idx) f τ₂ = 0 := fun τ₂ =>
          (evalIdxKernel_invalid P (frec, idx) hv f τ₂).1
        dsimp only [evalCost]; simp_rw [h0]; simp
        exact mul_nonneg (Nat.cast_nonneg _) (add_nonneg (frameStepExcess_nonneg P hf τ₁ idx) (radDelta_pos hG0).le)
      · have hce := evalIdxKernel_valid_expected_activeCost P hf (frec, idx) hv
        have hact_t : trajActive P τ₁ ⟨idx.1, Nat.lt_succ_of_lt idx.2⟩ = true := by
          cases ha : snap.2.2.1; simp [ha] at hv; exact ha
        have hvirt_f : trajVirt P τ₁ ⟨idx.1, Nat.lt_succ_of_lt idx.2⟩ = false := by
          cases hvi : snap.2.2.2; exact hvi; simp [hvi] at hv
        have hex_eq : frameStepExcess P f τ₁ idx =
            gaussSmooth (fun w => radExt f P.G (snap.2.1 + matApply (matSqrtSafe snap.1)⁻¹ w)) 0 - radMin f P.G := by
          unfold frameStepExcess; simp only [hact_t, hvirt_f, Bool.true_eq_false, Bool.false_eq_true, ↓reduceIte]; rfl
        rwa [hex_eq]
    have havg : (P.nFrame : ℝ)⁻¹ * ∑ idx : Fin P.nFrame, evalCost (frec, idx) ≤ 4 * P.L ^ 6 / P.h := by
      have hn_pos : (0 : ℝ) < P.nFrame := Nat.cast_pos.mpr P.nFrame_pos
      have hsum_le : ∑ idx : Fin P.nFrame, evalCost (frec, idx) ≤
          (frameValReads P : ℝ) * (2 * (P.nFrame : ℝ) * P.h) := by
        calc ∑ idx : Fin P.nFrame, evalCost (frec, idx)
            ≤ ∑ idx : Fin P.nFrame, (frameValReads P : ℝ) * (frameStepExcess P f τ₁ idx + radDelta P.G) :=
              Finset.sum_le_sum fun idx _ => hidx_le idx
          _ = (frameValReads P : ℝ) * ((∑ idx : Fin P.nFrame, frameStepExcess P f τ₁ idx) + (P.nFrame : ℝ) * radDelta P.G) := by
              rw [← Finset.mul_sum, Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
          _ ≤ (frameValReads P : ℝ) * (5000 * (P.nFrame : ℝ) * P.h / P.L ^ 2 + (P.nFrame : ℝ) * P.h) := by
              have hδh : radDelta P.G ≤ P.h := by have := P.G_le_100_h; unfold radDelta; linarith only [this, hG0]
              exact mul_le_mul_of_nonneg_left (add_le_add hbill_sum (mul_le_mul_of_nonneg_left hδh hn_pos.le)) (Nat.cast_nonneg _)
          _ ≤ (frameValReads P : ℝ) * (2 * (P.nFrame : ℝ) * P.h) := by
              refine mul_le_mul_of_nonneg_left ?_ (Nat.cast_nonneg _)
              have h5000 : 5000 / P.L ^ 2 ≤ 1 := by
                rw [div_le_one (pow_pos hL0 2)]
                calc (5000 : ℝ) ≤ (500000 : ℝ) ^ 2 := by norm_num
                  _ ≤ P.L ^ 2 := pow_le_pow_left₀ (by norm_num) hL_ge 2
              have heq : 5000 * (P.nFrame : ℝ) * P.h / P.L ^ 2 = (5000 / P.L ^ 2) * ((P.nFrame : ℝ) * P.h) := by ring
              have hmul := mul_le_mul_of_nonneg_right h5000 (by positivity : 0 ≤ (P.nFrame : ℝ) * P.h)
              linarith only [heq, hmul]
      calc (P.nFrame : ℝ)⁻¹ * ∑ idx : Fin P.nFrame, evalCost (frec, idx)
          ≤ (P.nFrame : ℝ)⁻¹ * ((frameValReads P : ℝ) * (2 * (P.nFrame : ℝ) * P.h)) :=
            mul_le_mul_of_nonneg_left hsum_le (inv_nonneg.mpr hn_pos.le)
        _ = 2 * (frameValReads P : ℝ) * P.h := by field_simp [hn_pos.ne']
        _ ≤ 2 * (2 * (P.L ^ 6 / P.h ^ 2)) * P.h :=
            mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left (frameValReads_le P) (by norm_num)) hh0.le
        _ = 4 * P.L ^ 6 / P.h := by field_simp [hh0.ne']; ring
    linarith only [hc1, havg]
  · -- (3) Unsafe probability `≤ exp(-2 L)`:
    simp_rw [hone_bm, hone_out]
    have hbad_meas : MeasurableSet {cand : CandOut d | ¬ CandSafe P f τ₁ cand} := by
      have h1 := measurableSet_candSafe P f τ₁
      exact ((measurable_const.prodMk measurable_id : Measurable fun cand : CandOut d => (frec, cand)) h1).compl
    have hsub_ind : ∀ τ, ({q : FrameRecord d P.nFrame × CandOut d | ¬ CandSafe P f τ₁ q.2}).indicator (fun _ => (1 : ℝ))
          (frec, pickBetter c (rawT.output frec τ)) ≤
        ({cand : CandOut d | ¬ CandSafe P f τ₁ cand}).indicator (fun _ => (1 : ℝ)) (rawT.output frec τ) := fun τ => by
      by_cases h2 : CandSafe P f τ₁ (rawT.output frec τ)
      · have hs := pickBetter_preserves_safe P f τ₁ hcsafe h2
        simp [Set.indicator, hs, h2]
      · by_cases h1 : CandSafe P f τ₁ (pickBetter c (rawT.output frec τ)) <;> simp [Set.indicator, h1, h2]
    have : IsProbabilityMeasure (canMeasure (rawT.toBM frec) f) := isProbabilityMeasure_canMeasure _ hf
    have hint_R : Integrable (fun τ => ({cand : CandOut d | ¬ CandSafe P f τ₁ cand}).indicator (fun _ => (1 : ℝ)) (rawT.output frec τ))
        (canMeasure (rawT.toBM frec) f) :=
      Integrable.of_bound ((measurable_const.indicator hbad_meas).comp (rawT.measurable_output_at frec)).aestronglyMeasurable
        1 (Filter.Eventually.of_forall fun τ => by by_cases h : ¬ CandSafe P f τ₁ (rawT.output frec τ) <;> simp [Set.indicator, h])
    refine le_trans (integral_mono_of_nonneg (Filter.Eventually.of_forall fun τ => by
      by_cases h : ¬ CandSafe P f τ₁ (pickBetter c (rawT.output frec τ)) <;> simp [Set.indicator, h]) hint_R
      (Filter.Eventually.of_forall hsub_ind)) ?_
    rw [HaltingKernel.integral_comp_out (drawIdxKernel P) (evalIdxKernel P) frec hf
      (measurable_const.indicator hbad_meas) (C := 1) (fun y => by by_cases h : ¬ CandSafe P f τ₁ y <;> simp [Set.indicator, h])]
    let pUnsafe : FrameRecord d P.nFrame × Fin P.nFrame → ℝ := fun q =>
      ∫ τ₂, ({cand : CandOut d | ¬ CandSafe P f τ₁ cand}).indicator (fun _ => (1 : ℝ)) ((evalIdxKernel P).output q τ₂)
        ∂canMeasure ((evalIdxKernel P).toBM q) f
    have hpU_bd : ∀ q, |pUnsafe q| ≤ 1 := fun q => by
      have : IsProbabilityMeasure (canMeasure ((evalIdxKernel P).toBM q) f) := isProbabilityMeasure_canMeasure _ hf
      have hnn : 0 ≤ pUnsafe q := integral_nonneg fun τ₂ => by
        by_cases h : ¬ CandSafe P f τ₁ ((evalIdxKernel P).output q τ₂) <;> simp [Set.indicator, h]
      rw [abs_of_nonneg hnn]
      calc pUnsafe q ≤ ∫ _τ₂, (1 : ℝ) ∂canMeasure ((evalIdxKernel P).toBM q) f :=
            integral_mono_of_nonneg (Filter.Eventually.of_forall fun τ₂ => by
              by_cases h : ¬ CandSafe P f τ₁ ((evalIdxKernel P).output q τ₂) <;> simp [Set.indicator, h])
              (integrable_const 1) (Filter.Eventually.of_forall fun τ₂ => by
              by_cases h : ¬ CandSafe P f τ₁ ((evalIdxKernel P).output q τ₂) <;> simp [Set.indicator, h])
        _ = 1 := by rw [integral_const, probReal_univ, one_smul]
    change ∫ τ', pUnsafe ((drawIdxKernel P).output frec τ') ∂canMeasure ((drawIdxKernel P).toBM frec) f ≤ _
    rw [integral_drawIdxKernel_out P frec hf hpU_bd]
    have hidx_le : ∀ idx : Fin P.nFrame, pUnsafe (frec, idx) ≤ Real.exp (-2 * P.L) := fun idx => by
      let snap := frec.1 ⟨idx.1, Nat.lt_succ_of_lt idx.2⟩
      cases hv : ((!frec.2) && snap.2.2.1 && (!snap.2.2.2))
      · have h0 : ∀ τ₂, ({cand : CandOut d | ¬ CandSafe P f τ₁ cand}).indicator (fun _ => (1 : ℝ))
            ((evalIdxKernel P).output (frec, idx) τ₂) = 0 := fun τ₂ => by
          rw [(evalIdxKernel_invalid P (frec, idx) hv f τ₂).2]
          have hs : CandSafe P f τ₁ (false, (0 : ℝ), (0 : EuclideanSpace ℝ (Fin d)), (1 : Matrix (Fin d) (Fin d) ℝ)) :=
            fun h => absurd h Bool.false_ne_true
          simp [Set.indicator, hs]
        dsimp only [pUnsafe]; simp_rw [h0]; simp; positivity
      · have hpre := hinv_fin.2.2.2.2.1 idx (by rw [hno_stop.1]; exact idx.2)
        have hvirt_f : snap.2.2.2 = false := by cases h : snap.2.2.2; rfl; simp [h] at hv
        have hconc := hval P hC_val' hf (frec, idx) hv hpre.2.1 (hpre.2.2.2 hvirt_f)
        let j0 : Fin (P.nFrame + 1) := ⟨idx.1, Nat.lt_succ_of_lt idx.2⟩
        let BadSet := {τ₂ : Transcript d (frameValReads P) |
          P.h / 8 < |((evalIdxKernel P).output (frec, idx) τ₂).2.1 -
            gaussSmooth (fun w => radExt f P.G (snap.2.1 + matApply (matSqrtSafe snap.1)⁻¹ w)) 0|}
        have hB_meas : MeasurableSet BadSet :=
          measurableSet_lt measurable_const (continuous_abs.measurable.comp
            ((measurable_fst.comp (measurable_snd.comp ((evalIdxKernel P).measurable_output_at (frec, idx)))).sub measurable_const))
        have hpt : ∀ τ₂ : Transcript d (frameValReads P),
            ({cand : CandOut d | ¬ CandSafe P f τ₁ cand}).indicator (fun _ => (1 : ℝ)) ((evalIdxKernel P).output (frec, idx) τ₂) ≤
            BadSet.indicator (fun _ => (1 : ℝ)) τ₂ := fun τ₂ => by
          by_cases hτ₂ : τ₂ ∈ BadSet
          · by_cases h : ¬ CandSafe P f τ₁ ((evalIdxKernel P).output (frec, idx) τ₂) <;> simp [Set.indicator, h, hτ₂]
          · have hs : CandSafe P f τ₁ ((evalIdxKernel P).output (frec, idx) τ₂) := by
              intro _
              have hout : (evalIdxKernel P).output (frec, idx) τ₂ =
                  (true, penMean P.G snap.1 snap.2.1 +
                    (∑ i : Fin (frameValReads P), frameValClipRead P snap.1 snap.2.1 ((τ₂ i).1.1 0) (τ₂ i).2) / (frameValReads P : ℝ),
                    snap.2.1, (matSqrtSafe snap.1)⁻¹) := by
                unfold HaltingKernel.output
                rw [evalIdxKernel_valid_runState P (frec, idx) hv (frameValReads P) le_rfl τ₂]; rfl
              refine ⟨j0, ?_, ?_, ?_⟩
              · rw [hout]; rfl
              · rw [hout]; rfl
              · simp only [BadSet, Set.mem_ofPred_eq, not_lt] at hτ₂
                have habs := (abs_le.mp hτ₂).1
                change gaussSmooth (fun w => radExt f P.G (snap.2.1 + matApply (matSqrtSafe snap.1)⁻¹ w)) 0 ≤
                  ((evalIdxKernel P).output (frec, idx) τ₂).2.1 + P.h / 8
                linarith only [habs]
            simp [Set.indicator, hs, hτ₂]
        have : IsProbabilityMeasure (canMeasure ((evalIdxKernel P).toBM (frec, idx)) f) :=
          isProbabilityMeasure_canMeasure _ hf
        calc pUnsafe (frec, idx)
            ≤ ∫ τ₂, BadSet.indicator (fun _ => (1 : ℝ)) τ₂ ∂canMeasure ((evalIdxKernel P).toBM (frec, idx)) f :=
              integral_mono_of_nonneg (Filter.Eventually.of_forall fun τ₂ => by
                by_cases h : ¬ CandSafe P f τ₁ ((evalIdxKernel P).output (frec, idx) τ₂) <;> simp [Set.indicator, h])
                ((integrable_const (1 : ℝ)).indicator hB_meas) (Filter.Eventually.of_forall hpt)
          _ = ((canMeasure ((evalIdxKernel P).toBM (frec, idx)) f) BadSet).toReal := by
              rw [integral_indicator_const (1 : ℝ) hB_meas, smul_eq_mul, mul_one]; rfl
          _ ≤ Real.exp (-2 * P.L) := hconc
    have hn_pos : (0 : ℝ) < P.nFrame := Nat.cast_pos.mpr P.nFrame_pos
    calc (P.nFrame : ℝ)⁻¹ * ∑ idx : Fin P.nFrame, pUnsafe (frec, idx)
        ≤ (P.nFrame : ℝ)⁻¹ * ∑ _idx : Fin P.nFrame, Real.exp (-2 * P.L) :=
          mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun idx _ => hidx_le idx) (inv_nonneg.mpr hn_pos.le)
      _ = Real.exp (-2 * P.L) := by
          rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, inv_mul_cancel_left₀ hn_pos.ne']
  · -- (4) Miss probability `≤ 1 / 2`:
    simp_rw [hone_bm, hone_out]
    have hmiss_meas : MeasurableSet {cand : CandOut d | ¬ CandHit P f cand} := by
      have h1 := measurableSet_candHit P f
      exact ((measurable_const.prodMk measurable_id : Measurable fun cand : CandOut d => (frec, cand)) h1).compl
    have hsub_ind : ∀ τ, ({q : FrameRecord d P.nFrame × CandOut d | ¬ CandHit P f q.2}).indicator (fun _ => (1 : ℝ))
          (frec, pickBetter c (rawT.output frec τ)) ≤
        ({cand : CandOut d | ¬ CandHit P f cand}).indicator (fun _ => (1 : ℝ)) (rawT.output frec τ) := fun τ => by
      by_cases h2 : CandHit P f (rawT.output frec τ)
      · have hh := pickBetter_preserves_hit_right P f (c1 := c) h2
        simp [Set.indicator, hh, h2]
      · by_cases h1 : CandHit P f (pickBetter c (rawT.output frec τ)) <;> simp [Set.indicator, h1, h2]
    have : IsProbabilityMeasure (canMeasure (rawT.toBM frec) f) := isProbabilityMeasure_canMeasure _ hf
    have hint_R : Integrable (fun τ => ({cand : CandOut d | ¬ CandHit P f cand}).indicator (fun _ => (1 : ℝ)) (rawT.output frec τ))
        (canMeasure (rawT.toBM frec) f) :=
      Integrable.of_bound ((measurable_const.indicator hmiss_meas).comp (rawT.measurable_output_at frec)).aestronglyMeasurable
        1 (Filter.Eventually.of_forall fun τ => by by_cases h : ¬ CandHit P f (rawT.output frec τ) <;> simp [Set.indicator, h])
    refine le_trans (integral_mono_of_nonneg (Filter.Eventually.of_forall fun τ => by
      by_cases h : ¬ CandHit P f (pickBetter c (rawT.output frec τ)) <;> simp [Set.indicator, h]) hint_R
      (Filter.Eventually.of_forall hsub_ind)) ?_
    rw [HaltingKernel.integral_comp_out (drawIdxKernel P) (evalIdxKernel P) frec hf
      (measurable_const.indicator hmiss_meas) (C := 1) (fun y => by by_cases h : ¬ CandHit P f y <;> simp [Set.indicator, h])]
    let pMiss : FrameRecord d P.nFrame × Fin P.nFrame → ℝ := fun q =>
      ∫ τ₂, ({cand : CandOut d | ¬ CandHit P f cand}).indicator (fun _ => (1 : ℝ)) ((evalIdxKernel P).output q τ₂)
        ∂canMeasure ((evalIdxKernel P).toBM q) f
    have hpM_bd : ∀ q, 0 ≤ pMiss q ∧ pMiss q ≤ 1 := fun q => by
      have : IsProbabilityMeasure (canMeasure ((evalIdxKernel P).toBM q) f) := isProbabilityMeasure_canMeasure _ hf
      refine ⟨integral_nonneg fun τ₂ => by
        by_cases h : ¬ CandHit P f ((evalIdxKernel P).output q τ₂) <;> simp [Set.indicator, h], ?_⟩
      calc pMiss q ≤ ∫ _τ₂, (1 : ℝ) ∂canMeasure ((evalIdxKernel P).toBM q) f :=
            integral_mono_of_nonneg (Filter.Eventually.of_forall fun τ₂ => by
              by_cases h : ¬ CandHit P f ((evalIdxKernel P).output q τ₂) <;> simp [Set.indicator, h])
              (integrable_const 1) (Filter.Eventually.of_forall fun τ₂ => by
              by_cases h : ¬ CandHit P f ((evalIdxKernel P).output q τ₂) <;> simp [Set.indicator, h])
        _ = 1 := by rw [integral_const, probReal_univ, one_smul]
    change ∫ τ', pMiss ((drawIdxKernel P).output frec τ') ∂canMeasure ((drawIdxKernel P).toBM frec) f ≤ _
    rw [integral_drawIdxKernel_out P frec hf (fun q => by rw [abs_of_nonneg (hpM_bd q).1]; exact (hpM_bd q).2)]
    let Great := Finset.univ.filter fun idx : Fin P.nFrame =>
      trajActive P τ₁ ⟨idx.1, Nat.lt_succ_of_lt idx.2⟩ = true ∧
      trajVirt P τ₁ ⟨idx.1, Nat.lt_succ_of_lt idx.2⟩ = false ∧
      frameStepExcess P f τ₁ idx ≤ P.h / 2
    have hgreat_le : ∀ idx ∈ Great, pMiss (frec, idx) ≤ Real.exp (-2 * P.L) := fun idx hidx => by
      obtain ⟨hact_t, hvirt_f, hex_le⟩ := (Finset.mem_filter.mp hidx).2
      let snap := frec.1 ⟨idx.1, Nat.lt_succ_of_lt idx.2⟩
      have hv : ((!frec.2) && snap.2.2.1 && (!snap.2.2.2)) = true := by
        simp [hrec_ns, show snap.2.2.1 = true from hact_t, show snap.2.2.2 = false from hvirt_f]
      have hpre := hinv_fin.2.2.2.2.1 idx (by rw [hno_stop.1]; exact idx.2)
      have hconc := hval P hC_val' hf (frec, idx) hv hpre.2.1 (hpre.2.2.2 hvirt_f)
      have hF_le : gaussSmooth (fun w => radExt f P.G (snap.2.1 + matApply (matSqrtSafe snap.1)⁻¹ w)) 0 ≤
          radMin f P.G + P.h / 2 := by
        unfold frameStepExcess at hex_le
        simp only [hact_t, hvirt_f, Bool.true_eq_false, Bool.false_eq_true, ↓reduceIte] at hex_le
        change gaussSmooth (fun w => radExt f P.G (snap.2.1 + matApply (matSqrtSafe snap.1)⁻¹ w)) 0 -
          radMin f P.G ≤ P.h / 2 at hex_le
        linarith only [hex_le]
      let BadSet := {τ₂ : Transcript d (frameValReads P) |
        P.h / 8 < |((evalIdxKernel P).output (frec, idx) τ₂).2.1 -
          gaussSmooth (fun w => radExt f P.G (snap.2.1 + matApply (matSqrtSafe snap.1)⁻¹ w)) 0|}
      have hB_meas : MeasurableSet BadSet :=
        measurableSet_lt measurable_const (continuous_abs.measurable.comp
          ((measurable_fst.comp (measurable_snd.comp ((evalIdxKernel P).measurable_output_at (frec, idx)))).sub measurable_const))
      have hpt : ∀ τ₂ : Transcript d (frameValReads P),
          ({cand : CandOut d | ¬ CandHit P f cand}).indicator (fun _ => (1 : ℝ)) ((evalIdxKernel P).output (frec, idx) τ₂) ≤
          BadSet.indicator (fun _ => (1 : ℝ)) τ₂ := fun τ₂ => by
        by_cases hτ₂ : τ₂ ∈ BadSet
        · by_cases h : ¬ CandHit P f ((evalIdxKernel P).output (frec, idx) τ₂) <;> simp [Set.indicator, h, hτ₂]
        · have hhit : CandHit P f ((evalIdxKernel P).output (frec, idx) τ₂) := by
            have hout_val : ((evalIdxKernel P).output (frec, idx) τ₂).1 = true := by
              unfold HaltingKernel.output
              rw [evalIdxKernel_valid_runState P (frec, idx) hv (frameValReads P) le_rfl τ₂]; rfl
            simp only [BadSet, Set.mem_ofPred_eq, not_lt] at hτ₂
            have habs := (abs_le.mp hτ₂).2
            exact ⟨hout_val, by linarith only [habs, hF_le]⟩
          simp [Set.indicator, hhit, hτ₂]
      have : IsProbabilityMeasure (canMeasure ((evalIdxKernel P).toBM (frec, idx)) f) :=
        isProbabilityMeasure_canMeasure _ hf
      calc pMiss (frec, idx)
          ≤ ∫ τ₂, BadSet.indicator (fun _ => (1 : ℝ)) τ₂ ∂canMeasure ((evalIdxKernel P).toBM (frec, idx)) f :=
            integral_mono_of_nonneg (Filter.Eventually.of_forall fun τ₂ => by
              by_cases h : ¬ CandHit P f ((evalIdxKernel P).output (frec, idx) τ₂) <;> simp [Set.indicator, h])
              ((integrable_const (1 : ℝ)).indicator hB_meas) (Filter.Eventually.of_forall hpt)
        _ = ((canMeasure ((evalIdxKernel P).toBM (frec, idx)) f) BadSet).toReal := by
            rw [integral_indicator_const (1 : ℝ) hB_meas, smul_eq_mul, mul_one]; rfl
        _ ≤ Real.exp (-2 * P.L) := hconc
    have hn_pos : (0 : ℝ) < P.nFrame := Nat.cast_pos.mpr P.nFrame_pos
    have hpart : (Great.card : ℝ) + ((Finset.univ \ Great).card : ℝ) = (P.nFrame : ℝ) := by
      have h1 := Finset.card_sdiff_add_card_eq_card (Finset.subset_univ Great)
      simp only [Finset.card_univ, Fintype.card_fin] at h1
      have h1r : ((Finset.univ \ Great).card : ℝ) + (Great.card : ℝ) = (P.nFrame : ℝ) := by exact_mod_cast h1
      linarith only [h1r]
    have hbad_card : ((Finset.univ \ Great).card : ℝ) ≤ (1 / 4 : ℝ) * (P.nFrame : ℝ) := by
      linarith only [hpart, hgreat_card]
    have hsum_split : ∑ idx : Fin P.nFrame, pMiss (frec, idx) =
        (∑ idx ∈ Great, pMiss (frec, idx)) + ∑ idx ∈ Finset.univ \ Great, pMiss (frec, idx) :=
      (Finset.sum_add_sum_compl Great _).symm
    have hsum_le : ∑ idx : Fin P.nFrame, pMiss (frec, idx) ≤
        (P.nFrame : ℝ) * Real.exp (-2 * P.L) + (1 / 4 : ℝ) * (P.nFrame : ℝ) := by
      rw [hsum_split]
      have h1 : ∑ idx ∈ Great, pMiss (frec, idx) ≤ (P.nFrame : ℝ) * Real.exp (-2 * P.L) := by
        calc ∑ idx ∈ Great, pMiss (frec, idx) ≤ ∑ _idx ∈ Great, Real.exp (-2 * P.L) :=
              Finset.sum_le_sum fun idx hidx => hgreat_le idx hidx
          _ = (Great.card : ℝ) * Real.exp (-2 * P.L) := by simp
          _ ≤ (P.nFrame : ℝ) * Real.exp (-2 * P.L) := mul_le_mul_of_nonneg_right
              (Nat.cast_le.mpr (by simpa using Finset.card_le_univ Great))
              (Real.exp_pos _).le
      have h2 : ∑ idx ∈ Finset.univ \ Great, pMiss (frec, idx) ≤ (1 / 4 : ℝ) * (P.nFrame : ℝ) := by
        calc ∑ idx ∈ Finset.univ \ Great, pMiss (frec, idx) ≤ ∑ _idx ∈ Finset.univ \ Great, (1 : ℝ) :=
              Finset.sum_le_sum fun idx _ => (hpM_bd (frec, idx)).2
          _ = ((Finset.univ \ Great).card : ℝ) := by simp
          _ ≤ (1 / 4 : ℝ) * (P.nFrame : ℝ) := hbad_card
      linarith only [h1, h2]
    have hexp4 : Real.exp (-2 * P.L) ≤ 1 / 4 := by
      have h1 : (4 : ℝ) ≤ Real.exp (2 * P.L) := by linarith [Real.add_one_le_exp (2 * P.L), hL_ge]
      rw [show -2 * P.L = -(2 * P.L) by ring, Real.exp_neg, inv_le_comm₀ (Real.exp_pos _) (by norm_num)]
      linarith only [h1]
    calc (P.nFrame : ℝ)⁻¹ * ∑ idx : Fin P.nFrame, pMiss (frec, idx)
        ≤ (P.nFrame : ℝ)⁻¹ * ((P.nFrame : ℝ) * Real.exp (-2 * P.L) + (1 / 4 : ℝ) * (P.nFrame : ℝ)) :=
          mul_le_mul_of_nonneg_left hsum_le (inv_nonneg.mpr hn_pos.le)
      _ = Real.exp (-2 * P.L) + 1 / 4 := by field_simp [hn_pos.ne']
      _ ≤ 1 / 2 := by linarith only [hexp4]

/-- Parts A & B of Section 6.4: deterministic budget and expected active cost of `frameSelectKernel P`. -/
private theorem frameSelect_cost_le :
    ∃ C₀_cost : ℝ, 500000 ≤ C₀_cost ∧
      ∀ {d : ℕ} (P : StageParams d), C₀_cost ≤ P.C₀ →
        ∀ {f : EuclideanSpace ℝ (Fin d) → ℝ}, IsConvexBoundedLoss f →
          ((frameSelectBudget P : ℝ) ≤ 10 * (d : ℝ) ^ 3 * P.L ^ 40 / P.h ^ 2) ∧
          (∫ τ, (frameSelectKernel P).activeCost () f τ
            ∂canMeasure ((frameSelectKernel P).toBM ()) f ≤ 20 * (d : ℝ) ^ 3 * P.L ^ 34 / P.h) := by
  obtain ⟨C₀_ge, hC_ge, hge⟩ := frameGoodEvent_exists
  obtain ⟨C₀_step, _, hstep_spec⟩ := frameSelect_oneStep_spec
  obtain ⟨C₀_rc, _, hrc⟩ := frameRunKernel_expected_activeCost_le
  obtain ⟨C_t1, _, ht1⟩ := poly_mul_exp_neg_L_le (c := 2) (ε := (10 ^ 6 : ℝ)⁻¹) (by norm_num) (by positivity) 20 5
  refine ⟨max C₀_ge (max C₀_step (max C₀_rc C_t1)), le_trans hC_ge (le_max_left _ _), fun {d} P hC₀ {f} hf => ?_⟩
  have hC_ge' : C₀_ge ≤ P.C₀ := le_trans (le_max_left _ _) hC₀
  have hC_step' : C₀_step ≤ P.C₀ := le_trans (le_trans (le_max_left _ _) (le_max_right _ _)) hC₀
  have hC_rc' : C₀_rc ≤ P.C₀ := le_trans (le_trans (le_max_left _ _) (le_trans (le_max_right _ _) (le_max_right _ _))) hC₀
  have hC_t1' : C_t1 ≤ P.C₀ := le_trans (le_trans (le_max_right _ _) (le_trans (le_max_right _ _) (le_max_right _ _))) hC₀
  have hL_ge : 500000 ≤ P.L := le_trans (le_trans hC_ge hC_ge') P.L_ge_C0
  have hd1 := P.d_ge_one; have hL0 := P.L_pos; have hL1 := P.L_ge_one
  have hG0 := P.hG0; have hG1 := P.hG1; have hh0 := P.h_pos; have hh1 := P.h_le_cent
  have hsel_bud : (((1 + frameValReads P) * frameSelDraws P : ℕ) : ℝ) ≤ 6 * P.L ^ 8 / P.h ^ 2 := by
    push_cast
    have h1 : (1 : ℝ) ≤ P.L ^ 6 / P.h ^ 2 := by
      rw [one_le_div (sq_pos_of_pos hh0)]
      have hL6 : (1 : ℝ) ≤ P.L ^ 6 := one_le_pow₀ hL1; nlinarith only [hL6, hh0, hh1]
    have hval_le : 1 + (frameValReads P : ℝ) ≤ 3 * (P.L ^ 6 / P.h ^ 2) := by linarith only [frameValReads_le P, h1]
    calc (1 + (frameValReads P : ℝ)) * (frameSelDraws P : ℝ)
        ≤ (3 * (P.L ^ 6 / P.h ^ 2)) * (2 * P.L ^ 2) :=
          mul_le_mul hval_le (frameSelDraws_le P) (by positivity) (by positivity)
      _ = 6 * P.L ^ 8 / P.h ^ 2 := by ring
  have hbudget : (frameSelectBudget P : ℝ) ≤ 10 * (d : ℝ) ^ 3 * P.L ^ 40 / P.h ^ 2 := by
    rw [show (frameSelectBudget P : ℝ) = (P.nFrame : ℝ) + (((1 + frameValReads P) * frameSelDraws P : ℕ) : ℝ) by
      unfold frameSelectBudget; push_cast; ring]
    have hn := P.nFrame_le
    have hpow1 : (d : ℝ) ^ 3 * P.L ^ 34 / P.h ^ 2 ≤ (d : ℝ) ^ 3 * P.L ^ 40 / P.h ^ 2 :=
      div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left (pow_le_pow_right₀ hL1 (by omega)) (by positivity)) (sq_nonneg _)
    have hpow2 : P.L ^ 8 / P.h ^ 2 ≤ (d : ℝ) ^ 3 * P.L ^ 40 / P.h ^ 2 :=
      div_le_div_of_nonneg_right (le_trans (pow_le_pow_right₀ hL1 (by omega))
        (le_mul_of_one_le_left (by positivity) (one_le_pow₀ hd1))) (sq_nonneg _)
    have hnn : 0 ≤ (d : ℝ) ^ 3 * P.L ^ 40 / P.h ^ 2 := by positivity
    have h6 : 6 * P.L ^ 8 / P.h ^ 2 = 6 * (P.L ^ 8 / P.h ^ 2) := by ring
    have h10 : 10 * (d : ℝ) ^ 3 * P.L ^ 40 / P.h ^ 2 = 10 * ((d : ℝ) ^ 3 * P.L ^ 40 / P.h ^ 2) := by ring
    linarith only [hn, hsel_bud, hpow1, hpow2, hnn, h6, h10]
  let initCand : CandOut d := (false, (0 : ℝ), (0 : EuclideanSpace ℝ (Fin d)), (1 : Matrix (Fin d) (Fin d) ℝ))
  let K1 := (frameRunKernel P).mapOut (fun rec => (rec, initCand)) (measurable_id.prodMk measurable_const)
  let K2 := iterKernel (oneSelStep P) (frameSelDraws P)
  have hK_bm : (frameSelectKernel P).toBM () = (K1.comp K2).toBM () := rfl
  have hK_cost : ∀ τ, (frameSelectKernel P).activeCost () f τ = (K1.comp K2).activeCost () f τ := fun _ => rfl
  have hK1_bm : K1.toBM () = (frameRunKernel P).toBM () := rfl
  have hK1_cost : ∀ τ₁, K1.activeCost () f τ₁ = (frameRunKernel P).activeCost () f τ₁ := fun _ => rfl
  have hK1_out : ∀ τ₁, K1.output () τ₁ = ((frameRunKernel P).output () τ₁, initCand) := fun _ => rfl
  obtain ⟨E, hE_meas, hE_good, hE_prob⟩ := hge P hC_ge' hf
  have hone_step := fun τ₁ hτ₁ => hstep_spec P hC_step' hf (hE_good τ₁ hτ₁)
  refine ⟨hbudget, ?_⟩
  simp_rw [hK_bm, hK_cost]
  rw [HaltingKernel.expected_activeCost_comp K1 K2 () hf]
  have hc1 := hrc P hC_rc' hf
  simp_rw [hK1_bm, hK1_cost, hK1_out]
  set μ1 := canMeasure ((frameRunKernel P).toBM ()) f
  have : IsProbabilityMeasure μ1 := isProbabilityMeasure_canMeasure _ hf
  let F2 : Transcript d P.nFrame → ℝ := fun τ₁ =>
    ∫ τ₂, K2.activeCost ((frameRunKernel P).output () τ₁, initCand) f τ₂
      ∂canMeasure (K2.toBM ((frameRunKernel P).output () τ₁, initCand)) f
  have hF2_nn : ∀ τ₁, 0 ≤ F2 τ₁ := fun τ₁ =>
    integral_nonneg fun τ₂ => K2.activeCost_nonneg _ hf τ₂
  have hF2_le_bud : ∀ τ₁, F2 τ₁ ≤ (((1 + frameValReads P) * frameSelDraws P : ℕ) : ℝ) := fun τ₁ => by
    have : IsProbabilityMeasure (canMeasure (K2.toBM ((frameRunKernel P).output () τ₁, initCand)) f) :=
      isProbabilityMeasure_canMeasure _ hf
    calc F2 τ₁ ≤ ∫ _τ₂, (((1 + frameValReads P) * frameSelDraws P : ℕ) : ℝ)
          ∂canMeasure (K2.toBM ((frameRunKernel P).output () τ₁, initCand)) f :=
          integral_mono_of_nonneg (Filter.Eventually.of_forall fun τ₂ => K2.activeCost_nonneg _ hf τ₂)
            (integrable_const _) (Filter.Eventually.of_forall fun τ₂ => K2.activeCost_le_budget _ hf τ₂)
      _ = _ := by rw [integral_const, probReal_univ, one_smul]
  have hF2_on_E : ∀ τ₁ ∈ E, F2 τ₁ ≤ 10 * P.L ^ 8 / P.h := fun τ₁ hτ₁ => by
    have ⟨hpres, hst, _, _⟩ := hone_step τ₁ hτ₁
    have hiter := (iterKernel_expected_activeCost_le (oneSelStep P) hf (by positivity : 0 ≤ 1 + 4 * P.L ^ 6 / P.h)
      (S := {q : FrameRecord d P.nFrame × CandOut d | q.1 = (frameRunKernel P).output () τ₁})
      (fun a ha τ => by rcases a with ⟨r, c⟩; subst ha; exact hpres c τ)
      (fun a ha => by rcases a with ⟨r, c⟩; subst ha; exact hst c)
      (frameSelDraws P) ((frameRunKernel P).output () τ₁, initCand) rfl).2
    have h1_le : (1 : ℝ) ≤ P.L ^ 6 / P.h := by
      rw [one_le_div hh0]
      have hL6 : (1 : ℝ) ≤ P.L ^ 6 := one_le_pow₀ hL1
      linarith only [hL6, hh1]
    have h4 : 4 * P.L ^ 6 / P.h = 4 * (P.L ^ 6 / P.h) := by ring
    calc F2 τ₁ ≤ (frameSelDraws P : ℝ) * (1 + 4 * P.L ^ 6 / P.h) := hiter
      _ ≤ (2 * P.L ^ 2) * (5 * (P.L ^ 6 / P.h)) :=
          mul_le_mul (frameSelDraws_le P) (by linarith only [h1_le, h4]) (by positivity) (by positivity)
      _ = 10 * P.L ^ 8 / P.h := by ring
  have hdom : ∀ τ₁, F2 τ₁ ≤
      E.indicator (fun _ => 10 * P.L ^ 8 / P.h) τ₁ +
      Eᶜ.indicator (fun _ => 6 * P.L ^ 8 / P.h ^ 2) τ₁ := fun τ₁ => by
    by_cases h : τ₁ ∈ E
    · simp only [Set.indicator, h, Set.mem_compl_iff, not_true_eq_false, ↓reduceIte, add_zero]
      exact hF2_on_E τ₁ h
    · simp only [Set.indicator, h, Set.mem_compl_iff, not_false_eq_true, ↓reduceIte, zero_add]
      exact le_trans (hF2_le_bud τ₁) hsel_bud
  have hint_dom : Integrable (fun τ₁ =>
      E.indicator (fun _ => 10 * P.L ^ 8 / P.h) τ₁ + Eᶜ.indicator (fun _ => 6 * P.L ^ 8 / P.h ^ 2) τ₁) μ1 :=
    ((integrable_const _).indicator hE_meas).add ((integrable_const _).indicator hE_meas.compl)
  have hF2_int : ∫ τ₁, F2 τ₁ ∂μ1 ≤ 10 * P.L ^ 8 / P.h + 1 := by
    have hle := integral_mono_of_nonneg (Filter.Eventually.of_forall hF2_nn) hint_dom (Filter.Eventually.of_forall hdom)
    rw [integral_add ((integrable_const _).indicator hE_meas) ((integrable_const _).indicator hE_meas.compl),
      integral_indicator_const _ hE_meas, integral_indicator_const _ hE_meas.compl, smul_eq_mul, smul_eq_mul] at hle
    have hμE_le1 : (μ1 E).toReal ≤ 1 := by
      have h1 : μ1 E ≤ μ1 Set.univ := measure_mono (Set.subset_univ E)
      rw [measure_univ] at h1
      exact ((ENNReal.toReal_le_toReal (measure_ne_top μ1 E) ENNReal.one_ne_top).mpr h1).trans_eq ENNReal.toReal_one
    have h1 : (μ1 E).toReal * (10 * P.L ^ 8 / P.h) ≤ 10 * P.L ^ 8 / P.h :=
      le_trans (mul_le_mul_of_nonneg_right hμE_le1 (by positivity)) (le_of_eq (one_mul _))
    have hkill := ht1 P.C₀ hC_t1' d P.hd P.G hG0 hG1
    have hdG1 : (1 : ℝ) ≤ (d : ℝ) / P.G := by rw [one_le_div hG0]; linarith only [hd1, hG1]
    have h2 : (μ1 Eᶜ).toReal * (6 * P.L ^ 8 / P.h ^ 2) ≤ 1 := by
      have hh2 : 6 * P.L ^ 8 / P.h ^ 2 ≤ 60000 * P.L ^ 20 * ((d : ℝ) / P.G) ^ 5 := by
        have hsq : (P.G / 100) ^ 2 ≤ P.h ^ 2 := pow_le_pow_left₀ (by positivity) P.h_ge_G_div_100 2
        have hdiv := div_le_div_of_nonneg_left (show 0 ≤ 6 * P.L ^ 8 by positivity) (by positivity) hsq
        have heq : 6 * P.L ^ 8 / (P.G / 100) ^ 2 = 60000 * P.L ^ 8 * (1 / P.G) ^ 2 := by ring
        have h1G : (1 / P.G) ^ 2 ≤ ((d : ℝ) / P.G) ^ 5 :=
          le_trans (pow_le_pow_left₀ (by positivity) (div_le_div_of_nonneg_right hd1 hG0.le) 2)
            (pow_le_pow_right₀ hdG1 (by omega))
        have hL8 : P.L ^ 8 ≤ P.L ^ 20 := pow_le_pow_right₀ hL1 (by omega)
        have hmul := mul_le_mul hL8 h1G (by positivity) (by positivity)
        linarith only [hdiv, heq, hmul]
      calc (μ1 Eᶜ).toReal * (6 * P.L ^ 8 / P.h ^ 2)
          ≤ Real.exp (-2 * P.L) * (60000 * P.L ^ 20 * ((d : ℝ) / P.G) ^ 5) :=
            mul_le_mul hE_prob hh2 (by positivity) (Real.exp_pos _).le
        _ = 60000 * (P.L ^ 20 * ((d : ℝ) / P.G) ^ 5 * Real.exp (-2 * P.L)) := by ring
        _ ≤ 60000 * (10 ^ 6 : ℝ)⁻¹ := mul_le_mul_of_nonneg_left hkill (by norm_num)
        _ ≤ 1 := by norm_num
    change ∫ a, F2 a ∂μ1 ≤ (μ1 E).toReal * (10 * P.L ^ 8 / P.h) + (μ1 Eᶜ).toReal * (6 * P.L ^ 8 / P.h ^ 2) at hle
    linarith only [hle, h1, h2]
  have hL8_le : 10 * P.L ^ 8 / P.h + 1 ≤ 10 * (d : ℝ) ^ 3 * P.L ^ 34 / P.h := by
    have hL34 : (10 : ℝ) * P.L ^ 8 + P.h ≤ 10 * (d : ℝ) ^ 3 * P.L ^ 34 := by
      have hL8 : P.L ^ 8 ≤ (1 / 2 : ℝ) * P.L ^ 34 := by
        have h34 : P.L ^ 34 = P.L ^ 8 * P.L ^ 26 := by rw [← pow_add]
        have h26 : (2 : ℝ) ≤ P.L ^ 26 := le_trans (by norm_num) (pow_le_pow_left₀ (by norm_num) hL_ge 26)
        have hp8 : 0 < P.L ^ 8 := pow_pos hL0 8
        rw [h34]; nlinarith only [h26, hp8]
      have hd3 : (1 : ℝ) ≤ (d : ℝ) ^ 3 := one_le_pow₀ hd1
      have hp34 : (1 : ℝ) ≤ P.L ^ 34 := one_le_pow₀ hL1
      have h10 : 10 * P.L ^ 8 ≤ 5 * (d : ℝ) ^ 3 * P.L ^ 34 := by nlinarith only [hL8, hd3, hp34]
      have h5 : (1 : ℝ) ≤ 5 * (d : ℝ) ^ 3 * P.L ^ 34 := by nlinarith only [hd3, hp34]
      linarith only [h10, h5, hh1]
    rw [show 10 * P.L ^ 8 / P.h + 1 = (10 * P.L ^ 8 + P.h) / P.h by field_simp [hh0.ne']]
    exact div_le_div_of_nonneg_right hL34 hh0.le
  change ∫ τ₁, (frameRunKernel P).activeCost () f τ₁ ∂μ1 ≤ 10 * (d : ℝ) ^ 3 * P.L ^ 34 / P.h at hc1
  change (∫ τ₁, (frameRunKernel P).activeCost () f τ₁ ∂μ1) + (∫ τ₁, F2 τ₁ ∂μ1) ≤ _
  have h20 : 10 * (d : ℝ) ^ 3 * P.L ^ 34 / P.h + 10 * (d : ℝ) ^ 3 * P.L ^ 34 / P.h =
      20 * (d : ℝ) ^ 3 * P.L ^ 34 / P.h := by ring
  linarith only [hc1, hF2_int, hL8_le, h20]

/-- Part C of Section 6.4: high-probability measurable event `S_good` for `frameSelectKernel P`. -/
private theorem frameSelect_good_event :
    ∃ C₀_ev : ℝ, 500000 ≤ C₀_ev ∧
      ∀ {d : ℕ} (P : StageParams d), C₀_ev ≤ P.C₀ →
        ∀ {f : EuclideanSpace ℝ (Fin d) → ℝ}, IsConvexBoundedLoss f →
          ∃ S_good : Set (Transcript d (frameSelectBudget P)),
            MeasurableSet S_good ∧
            (∀ τ ∈ S_good,
              let out := (frameSelectKernel P).output () τ
              out.1 = true ∧
              ∀ c ∈ UnitBall d, f c ≤ radMin f P.G + P.G → GoodFrame P f c out.2.1 out.2.2) ∧
            ((canMeasure ((frameSelectKernel P).toBM ()) f) S_goodᶜ).toReal ≤ Real.exp (-P.L) := by
  obtain ⟨C₀_ge, hC_ge, hge⟩ := frameGoodEvent_exists
  obtain ⟨C₀_step, _, hstep_spec⟩ := frameSelect_oneStep_spec
  obtain ⟨C₀_gf, _, hgf⟩ := frame_good_at_index_of_mean_le
  obtain ⟨C_t2, _, ht2⟩ := poly_mul_exp_neg_L_le (c := 1) (ε := (10 ^ 3 : ℝ)⁻¹) (by norm_num) (by positivity) 4 0
  refine ⟨max C₀_ge (max C₀_step (max C₀_gf C_t2)), le_trans hC_ge (le_max_left _ _), fun {d} P hC₀ {f} hf => ?_⟩
  have hC_ge' : C₀_ge ≤ P.C₀ := le_trans (le_max_left _ _) hC₀
  have hC_step' : C₀_step ≤ P.C₀ := le_trans (le_trans (le_max_left _ _) (le_max_right _ _)) hC₀
  have hC_gf' : C₀_gf ≤ P.C₀ := le_trans (le_trans (le_max_left _ _) (le_trans (le_max_right _ _) (le_max_right _ _))) hC₀
  have hC_t2' : C_t2 ≤ P.C₀ := le_trans (le_trans (le_max_right _ _) (le_trans (le_max_right _ _) (le_max_right _ _))) hC₀
  have hL_ge : 500000 ≤ P.L := le_trans (le_trans hC_ge hC_ge') P.L_ge_C0
  have hL1 := P.L_ge_one; have hG0 := P.hG0; have hG1 := P.hG1; have hh0 := P.h_pos
  let initCand : CandOut d := (false, (0 : ℝ), (0 : EuclideanSpace ℝ (Fin d)), (1 : Matrix (Fin d) (Fin d) ℝ))
  let K1 := (frameRunKernel P).mapOut (fun rec => (rec, initCand)) (measurable_id.prodMk measurable_const)
  let K2 := iterKernel (oneSelStep P) (frameSelDraws P)
  have hK_bm : (frameSelectKernel P).toBM () = (K1.comp K2).toBM () := rfl
  obtain ⟨E, hE_meas, hE_good, hE_prob⟩ := hge P hC_ge' hf
  have hone_step := fun τ₁ hτ₁ => hstep_spec P hC_step' hf (hE_good τ₁ hτ₁)
  -- Measurable high-probability good event `S_good` with `ℙ(S_goodᶜ) ≤ exp(-L)`.
  let RecCandSafe : FrameRecord d P.nFrame × CandOut d → Prop := fun q =>
    q.2.1 = true → ∃ j : Fin (P.nFrame + 1),
      q.2.2.2.1 = (q.1.1 j).2.1 ∧
      q.2.2.2.2 = (matSqrtSafe (q.1.1 j).1)⁻¹ ∧
      gaussSmooth (fun w => radExt f P.G ((q.1.1 j).2.1 + matApply (matSqrtSafe (q.1.1 j).1)⁻¹ w)) 0 ≤
        q.2.2.1 + P.h / 8
  have hRCS_meas : MeasurableSet {q : FrameRecord d P.nFrame × CandOut d | RecCandSafe q} := by
    have heq : {q : FrameRecord d P.nFrame × CandOut d | RecCandSafe q} =
        {q | q.2.1 = false} ∪ ⋃ j : Fin (P.nFrame + 1),
          ({q | q.2.2.2.1 - (q.1.1 j).2.1 = 0} ∩
            (⋂ r : Fin d, ⋂ c : Fin d, {q | q.2.2.2.2 r c - (matSqrtSafe (q.1.1 j).1)⁻¹ r c = 0}) ∩
            {q | gaussSmooth (fun w => radExt f P.G ((q.1.1 j).2.1 + matApply (matSqrtSafe (q.1.1 j).1)⁻¹ w)) 0 ≤
              q.2.2.1 + P.h / 8}) := by
      ext q; simp only [Set.mem_ofPred_eq, Set.mem_union, Set.mem_iUnion, Set.mem_iInter,
        Set.mem_inter_iff, sub_eq_zero, RecCandSafe]
      have hmat : ∀ j : Fin (P.nFrame + 1),
          (∀ r c : Fin d, q.2.2.2.2 r c = (matSqrtSafe (q.1.1 j).1)⁻¹ r c) ↔
            q.2.2.2.2 = (matSqrtSafe (q.1.1 j).1)⁻¹ := fun j =>
        ⟨fun h => Matrix.ext h, fun h r c => congrFun (congrFun h r) c⟩
      simp_rw [hmat]
      cases h : q.2.1 <;> simp [and_assoc]
    rw [heq]
    refine ((measurable_fst.comp measurable_snd) (measurableSet_singleton false)).union
      (MeasurableSet.iUnion fun j => ?_)
    have hQj : Measurable (fun q : FrameRecord d P.nFrame × CandOut d => (q.1.1 j).1) :=
      measurable_fst.comp ((measurable_pi_apply j).comp (measurable_fst.comp measurable_fst))
    have hμj : Measurable (fun q : FrameRecord d P.nFrame × CandOut d => (q.1.1 j).2.1) :=
      measurable_fst.comp (measurable_snd.comp ((measurable_pi_apply j).comp (measurable_fst.comp measurable_fst)))
    have hAj : Measurable (fun q : FrameRecord d P.nFrame × CandOut d => (matSqrtSafe (q.1.1 j).1)⁻¹) :=
      (measurable_matInv d).comp ((measurable_matSqrtSafe d).comp hQj)
    have h1 : MeasurableSet {q : FrameRecord d P.nFrame × CandOut d | q.2.2.2.1 - (q.1.1 j).2.1 = 0} :=
      ((measurable_fst.comp (measurable_snd.comp (measurable_snd.comp measurable_snd))).sub hμj) (measurableSet_singleton 0)
    have h2 : MeasurableSet (⋂ r : Fin d, ⋂ c : Fin d,
        {q : FrameRecord d P.nFrame × CandOut d | q.2.2.2.2 r c - (matSqrtSafe (q.1.1 j).1)⁻¹ r c = 0}) :=
      MeasurableSet.iInter fun r => MeasurableSet.iInter fun c =>
        (((measurable_pi_apply c).comp ((measurable_pi_apply r).comp
          (measurable_snd.comp (measurable_snd.comp (measurable_snd.comp measurable_snd))))).sub
          ((measurable_pi_apply c).comp ((measurable_pi_apply r).comp hAj)))
          (measurableSet_singleton 0)
    have hsm_meas : Measurable (fun q : FrameRecord d P.nFrame × CandOut d =>
        gaussSmooth (fun w => radExt f P.G ((q.1.1 j).2.1 + matApply (matSqrtSafe (q.1.1 j).1)⁻¹ w)) 0) := by
      have hjoint : Measurable (fun p : (FrameRecord d P.nFrame × CandOut d) × EuclideanSpace ℝ (Fin d) =>
          radExt f P.G ((p.1.1.1 j).2.1 + matApply (matSqrtSafe (p.1.1.1 j).1)⁻¹ p.2)) :=
        (continuous_radExt hf hG0 hG1).measurable.comp
          ((hμj.comp measurable_fst).add (measurable_matApply_pair.comp ((hAj.comp measurable_fst).prodMk measurable_snd)))
      simpa [gaussSmooth] using hjoint.stronglyMeasurable.integral_prod_right (ν := stdGauss d) |>.measurable
    have h3 : MeasurableSet {q : FrameRecord d P.nFrame × CandOut d |
        gaussSmooth (fun w => radExt f P.G ((q.1.1 j).2.1 + matApply (matSqrtSafe (q.1.1 j).1)⁻¹ w)) 0 ≤
          q.2.2.1 + P.h / 8} :=
      measurableSet_le hsm_meas ((measurable_fst.comp (measurable_snd.comp measurable_snd)).add measurable_const)
    exact (h1.inter h2).inter h3
  -- Also note `RecGood (rec) : Prop` = `∃ τ₁ ∈ E, (frameRunKernel P).output () τ₁ = rec` is NOT needed if we use `haltEvent`!
  -- Wait: on `K1.haltEvent () k`, `extK k (takeTranscript k τ)` has the EXACT same `frameRunKernel` final state as ANY `τ₁` sharing prefix `k`!
  -- Wait: `FrameGoodEvent P f τ₁` depends ONLY on `(frameRunKernel P).stateAt ...` up to `k` — or even simpler:
  -- check directly whether `extK k (take k τ) ∈ E`! Wait: does `τ₁ ∈ E` depend on coordinates `≥ k`?
  -- On `K1.haltEvent () k`, `canDensity` of `extK` isn't needed — wait: `E` might depend on coordinates `≥ k` ONLY if `k < P.nFrame`!
  -- To be 100% immune to any post-halt dependence of `E` on `τ₁`, let's just define `S_good` using `FrameGoodEvent` on the REALIZED `rec`?
  -- Wait: `E` was ALREADY constructed in `FrameConc.lean`, and if `τ₁ ∈ E` then `FrameGoodEvent P f τ₁` holds AND `hno_stop` holds,
  -- Wait: `k` can still be `< P.nFrame` if there were virtual steps! And on `FrameRun`, post-halt coins `m ≥ k` DO NOT AFFECT `frameRunKernel.output () τ₁`!
  -- So instead of `extK k ∈ E`, let's check: does `GoodFrame` depend on `τ₁` at all? NO! `GoodFrame P f c m A` depends ONLY on `(m, A)`!
  --Wait: we need a MEASURABLE `S_good`! What if `S_good` uses `S_rec := {q | RecCandSafe q ∧ CandHit P f q.2 ∧ ∀ j, ...}`?
  -- Even simpler!! Define `E_pre` as the measurable set of `τ₁` that are in `E` — wait: in `K1.comp K2`, the FIRST `k` coordinates of `τ` are the pre-halt transcript of `K1`, and coordinates `[k, k + N₂)` are `K2`!
  -- So we can apply `HaltingKernel.integral_comp_split` directly to the indicator of
  --   `S_good := ⋃ k : Fin (P.nFrame + 1), {τ | takeTranscript k _ τ ∈ K1.haltEvent () k ∧
  --      (∃ ...? No! Just `RecFrameGood ((K1.comp K2).output () τ).1`!)}`!
  -- WAIT A SECOND!! Check whether `FrameGoodEvent P f τ₁` is a measurable predicate of `rec = (frameRunKernel P).output () τ₁`?!
  -- No, `FrameGoodEvent` mentions `trueG` / `trueM`, which depend ONLY on `rec` (`trajQ, trajMu, trajActive, trajVirt` are ALL fields of `rec`)!!
  -- WAIT A MINUTE!! LOOK AT `FrameGoodEvent` IN `FrameConc.lean`!
  -- `trajQ, trajMu, trajActive, trajVirt` are ALL read from `(frameFinalState P τ₁).2.2 = rec.1`!!
  -- So `FrameGoodEvent P f τ₁` depends ONLY on `rec.1`!!
  -- Even better: `S_good` = `{τ | (K1.comp K2).output () τ ∈ G_out}` where `G_out : Set (FrameRecord × CandOut)` is:
  --   `G_out := {q | RecFrameGood q.1 ∧ RecCandSafe q ∧ CandHit P f q.2}`!
  -- Wait: is `{τ₁ | τ₁ ∈ E}` needed if we just take `G_out` to be `{q | RecCandSafe q ∧ CandHit P f q.2 ∧ RecValidGood q.1}` where
  -- `RecValidGood rec` checks `FrameGoodEvent` on `rec`? Wait: `FrameGoodEvent` has `∀ v, ‖v‖ ≤ 1 → ...` (uncountable `∀`, so checking measurability of `FrameGoodEvent` takes work).
  -- INSTEAD: check `E`! Since `E` is ALREADY measurable (`hE_meas`), for ANY `k`, the set
  --   `E_k := {τ_k : Transcript d k.1 | (canMeasure ((K1.toBM ()).suffix τ_k) f) {τ_rem | appendTranscript τ_k τ_rem ∈ E} > 0}` —
  -- NO, EVEN SIMPLER!! Just check `E_k := {τ_k : Transcript d k.1 | 0 < ∫ τ_rem, E.indicator 1 (appendTranscript τ_k τ_rem) ∂baseMeasure d (P.nFrame - k.1)}`!!
  -- WHOA!! STOP AND CHECK THAT!!
  -- 1. `E_k` is 100% MEASURABLE (by `StronglyMeasurable.integral_prod_right`, 3 lines!!)!
  -- 2. If `τ_k ∈ K1.haltEvent () k.1` AND `τ_k ∈ E_k`, then there EXISTS `τ_rem` such that `τ₁ := appendTranscript τ_k τ_rem ∈ E`!
  --    Because `τ_k ∈ K1.haltEvent () k.1`, `K1` ALREADY HALTED at `k.1`, so `(frameRunKernel P).output () τ₁` depends ONLY on `τ_k`!
  --    Hence `rec = (frameRunKernel P).output () τ₁` with `τ₁ ∈ E`, so `FrameGoodEvent P f τ₁` HOLDS for that `τ₁`!!
  -- 3. AND for EVERY `τ₁ ∈ E` whose halt time is `k`, `canDensity (K1.toBM ()).suffix τ_k` is NOT needed: wait — what if `E` is a null set on the suffix for some `τ_k`? Then its integral over `canMeasure ((K1.toBM ()).suffix τ_k) f` is 0, so the probability of `{τ₁ ∈ E ∧ τ_k ∉ E_k}` under `canMeasure (K1.toBM ()) f` is ZERO by `integral_canMeasure_split`!!
  -- OH!! THAT IS ONE OF THE CLEANEST TRICKS IN PROBABILITY THEORY (0 lines of geometry, 100% measurable, ZERO assumptions on `E`)!!
  let remLen : Fin (P.nFrame + 1) → ℕ := fun k => P.nFrame - k.1
  let joinK : ∀ k : Fin (P.nFrame + 1), Transcript d k.1 → Transcript d (remLen k) → Transcript d P.nFrame :=
    fun k τ_k τ_r i =>
      if hi : i.1 < k.1 then τ_k ⟨i.1, hi⟩ else τ_r ⟨i.1 - k.1, by dsimp [remLen]; have := i.2; omega⟩
  have hjoinK_meas : ∀ k : Fin (P.nFrame + 1), Measurable (Function.uncurry (joinK k)) := fun k =>
    measurable_pi_iff.mpr fun i => by
      by_cases hi : i.1 < k.1
      · simp only [Function.uncurry, joinK, hi, ↓reduceDIte]
        exact (measurable_pi_apply (⟨i.1, hi⟩ : Fin k.1)).comp measurable_fst
      · simp only [Function.uncurry, joinK, hi, ↓reduceDIte]
        exact (measurable_pi_apply (⟨i.1 - k.1, by dsimp [remLen]; have := i.2; omega⟩ : Fin (remLen k))).comp measurable_snd
  -- Define `pE k τ_k := ∫ τ_r, E.indicator 1 (joinK k τ_k τ_r) ∂canMeasure (((frameRunKernel P).toBM ()).suffix τ_k) f`
  -- Wait: to avoid casts on `.suffix`, use `baseMeasure d (remLen k)` weighted by `canDensity` of the suffix, or even simpler:
  -- `pE k τ_k := ∫ τ_r, canDensity (((frameRunKernel P).toBM ()).take (k.1 + remLen k) ... |>.suffix τ_k) f τ_r * E.indicator 1 (joinK k τ_k τ_r) ∂baseMeasure d (remLen k)`!
  -- Wait: for `τ_k ∈ K1.haltEvent () k`, after halting, `frameRunKernel.sm.act` is CONSTANT `0`! So `canDensity` on `τ_r` doesn't even depend on `τ_k` — wait, `canDensity` is `> 0`? Even better: we ONLY need `pE k τ_k = ∫ τ_r, E.indicator 1 (joinK k τ_k τ_r) ∂canMeasure (constMachine (remLen k) 0 zero_mem_unitBall) f`!!
  -- WAIT A SECOND!! CHECK THAT!!
  -- After `K1` halts (`frameIsDone = true`), `frameRunSM.act s c = 0`!
  -- So for EVERY `τ_k ∈ K1.haltEvent () k`, `((frameRunKernel P).toBM ()).suffix` IS LITERALLY `constMachine (remLen k) 0 zero_mem_unitBall`!!
  -- Check `FrameRun.lean` line 871: `act := fun s c => if frameIsDone P s = true then 0 else ...`!
  -- YES!! IT IS LITERALLY `constMachine` WITH ZERO DEPENDENCE ON `τ_k`!!
  let M0 : ∀ k : Fin (P.nFrame + 1), BinarizedMachine d (remLen k) := fun k =>
    constMachine (remLen k) 0 zero_mem_unitBall
  let pE : ∀ k : Fin (P.nFrame + 1), Transcript d k.1 → ℝ := fun k τ_k =>
    ∫ τ_r, E.indicator (fun _ => (1 : ℝ)) (joinK k τ_k τ_r) ∂canMeasure (M0 k) f
  have hpE_meas : ∀ k : Fin (P.nFrame + 1), Measurable (pE k) := fun k => by
    have hrew : pE k = fun τ_k => ∫ τ_r, canDensity (M0 k) f τ_r * E.indicator (fun _ => (1 : ℝ)) (joinK k τ_k τ_r)
        ∂baseMeasure d (remLen k) := funext fun τ_k => integral_canMeasure_eq (M0 k) hf _
    rw [hrew]
    have hjoint : Measurable (fun p : Transcript d k.1 × Transcript d (remLen k) =>
        canDensity (M0 k) f p.2 * E.indicator (fun _ => (1 : ℝ)) (joinK k p.1 p.2)) :=
      ((canDensity_measurable (M0 k) hf).comp measurable_snd).mul
        ((measurable_const.indicator hE_meas).comp (hjoinK_meas k))
    exact hjoint.stronglyMeasurable.integral_prod_right.measurable
  let Ek : ∀ k : Fin (P.nFrame + 1), Set (Transcript d k.1) := fun k => {τ_k | 0 < pE k τ_k}
  have hEk_meas : ∀ k : Fin (P.nFrame + 1), MeasurableSet (Ek k) := fun k =>
    measurableSet_lt measurable_const (hpE_meas k)
  -- Key property 1: if `τ_k ∈ Ek k`, then `∃ τ_r, joinK k τ_k τ_r ∈ E`!
  have hEk_exists : ∀ (k : Fin (P.nFrame + 1)) (τ_k : Transcript d k.1),
      τ_k ∈ Ek k → ∃ τ_r : Transcript d (remLen k), joinK k τ_k τ_r ∈ E := by
    intro k τ_k hmem
    by_contra hnone; push Not at hnone
    have h0 : pE k τ_k = 0 := by
      dsimp only [pE]
      have hz : ∀ τ_r, E.indicator (fun _ => (1 : ℝ)) (joinK k τ_k τ_r) = 0 := fun τ_r => by
        simp [Set.indicator, hnone τ_r]
      simp_rw [hz]; simp
    simp only [Ek, Set.mem_ofPred_eq] at hmem; linarith only [hmem, h0]
  -- Key property 2: on `K1.haltEvent () k`, `(frameRunKernel P).output () (joinK k τ_k τ_r)` equals `K1.out (runState τ_k)`!
  have hjoinK_out : ∀ (k : Fin (P.nFrame + 1)) (τ_k : Transcript d k.1),
      τ_k ∈ K1.haltEvent () k.1 → ∀ τ_r : Transcript d (remLen k),
        (frameRunKernel P).output () (joinK k τ_k τ_r) =
          (frameRunKernel P).out ((frameRunKernel P).sm.runState ((frameRunKernel P).init ()) τ_k) := by
    intro k τ_k hk τ_r
    have htk : takeTranscript k.1 (Nat.le_of_lt_succ k.2) (joinK k τ_k τ_r) = τ_k := by
      funext i; dsimp [takeTranscript, joinK]; simp [i.2]
    have hd : (frameRunKernel P).isDone ((frameRunKernel P).stateAt () k.1 (Nat.le_of_lt_succ k.2) (joinK k τ_k τ_r)) = true := by
      dsimp [HaltingKernel.stateAt]; rw [htk]; exact hk.2
    have hst := (frameRunKernel P).stateAt_eq_of_isDone () (joinK k τ_k τ_r) (Nat.le_of_lt_succ k.2) le_rfl hd
    dsimp [HaltingKernel.stateAt] at hst
    have htk_id : takeTranscript P.nFrame le_rfl (joinK k τ_k τ_r) = joinK k τ_k τ_r := rfl
    unfold HaltingKernel.output; rw [← htk_id, hst, htk]
  -- Key property 3: `ℙ_{K1}(∃ k, haltEvent k ∧ take k τ₁ ∉ Ek k) ≤ ℙ_{K1}(Eᶜ) ≤ exp(-2 L)`!
  -- Because on `haltEvent k`, `E[1_E | τ_k] = pE k τ_k`, so `E[1_{haltEvent k ∧ ¬ Ek k} * 1_E] = 0`!
  let E_halt : Set (Transcript d P.nFrame) :=
    ⋃ k : Fin (P.nFrame + 1), {τ₁ | takeTranscript k.1 (Nat.le_of_lt_succ k.2) τ₁ ∈ K1.haltEvent () k.1 ∧
      takeTranscript k.1 (Nat.le_of_lt_succ k.2) τ₁ ∈ Ek k}
  have hEhalt_meas : MeasurableSet E_halt :=
    MeasurableSet.iUnion fun k =>
      ((measurable_takeTranscript k.1 (Nat.le_of_lt_succ k.2)) (K1.measurableSet_haltEvent () k.1)).inter
        ((measurable_takeTranscript k.1 (Nat.le_of_lt_succ k.2)) (hEk_meas k))
  have hEhalt_prob : ((canMeasure ((frameRunKernel P).toBM ()) f) E_haltᶜ).toReal ≤ Real.exp (-2 * P.L) := by
    set μ1 := canMeasure ((frameRunKernel P).toBM ()) f
    have : IsProbabilityMeasure μ1 := isProbabilityMeasure_canMeasure _ hf
    -- Show `μ1 (E ∩ E_haltᶜ) = 0`, hence `μ1 E_haltᶜ ≤ μ1 Eᶜ ≤ exp(-2 L)`!
    have hzero_inter : ∫ τ₁, (E ∩ E_haltᶜ).indicator (fun _ => (1 : ℝ)) τ₁ ∂μ1 = 0 := by
      classical
      have hdecomp : ∀ τ₁ : Transcript d P.nFrame,
          (E ∩ E_haltᶜ).indicator (fun _ => (1 : ℝ)) τ₁ =
          ∑ k : Fin (P.nFrame + 1),
            (K1.haltEvent () k.1 ∩ (Ek k)ᶜ).indicator (fun _ => E.indicator (fun _ => (1 : ℝ)) τ₁)
              (takeTranscript k.1 (Nat.le_of_lt_succ k.2) τ₁) := fun τ₁ => by
        obtain ⟨k0, hk0_mem, hk0_uniq⟩ := K1.existsUnique_haltEvent () τ₁
        rw [Finset.sum_eq_single k0]
        · by_cases hEk0 : takeTranscript k0.1 (Nat.le_of_lt_succ k0.2) τ₁ ∈ Ek k0
          · have hmem : τ₁ ∈ E_halt := Set.mem_iUnion.mpr ⟨k0, hk0_mem, hEk0⟩
            simp [Set.indicator, hmem, hEk0]
          · have hnmem : τ₁ ∉ E_halt := by
              intro hmem; rcases Set.mem_iUnion.mp hmem with ⟨k, hk1, hk2⟩
              have heq := hk0_uniq k hk1; subst heq; exact hEk0 hk2
            by_cases hE : τ₁ ∈ E <;> simp [Set.indicator, hE, hnmem, hk0_mem, hEk0]
        · intro k _ hne
          have hnot : takeTranscript k.1 (Nat.le_of_lt_succ k.2) τ₁ ∉ K1.haltEvent () k.1 := fun hm =>
            hne (hk0_uniq k hm)
          simp [Set.indicator, hnot]
        · intro h; exact absurd (Finset.mem_univ k0) h
      simp_rw [hdecomp]
      have hint_k : ∀ k : Fin (P.nFrame + 1), Integrable (fun τ₁ : Transcript d P.nFrame =>
          (K1.haltEvent () k.1 ∩ (Ek k)ᶜ).indicator (fun _ => E.indicator (fun _ => (1 : ℝ)) τ₁)
            (takeTranscript k.1 (Nat.le_of_lt_succ k.2) τ₁)) μ1 := fun k => by
        have hm : Measurable (fun τ₁ : Transcript d P.nFrame =>
            if takeTranscript k.1 (Nat.le_of_lt_succ k.2) τ₁ ∈ K1.haltEvent () k.1 ∩ (Ek k)ᶜ then
              E.indicator (fun _ => (1 : ℝ)) τ₁ else 0) :=
          Measurable.ite ((measurable_takeTranscript k.1 (Nat.le_of_lt_succ k.2))
              ((K1.measurableSet_haltEvent () k.1).inter (hEk_meas k).compl))
            (measurable_const.indicator hE_meas) measurable_const
        have hrew : (fun τ₁ : Transcript d P.nFrame =>
            (K1.haltEvent () k.1 ∩ (Ek k)ᶜ).indicator (fun _ => E.indicator (fun _ => (1 : ℝ)) τ₁)
              (takeTranscript k.1 (Nat.le_of_lt_succ k.2) τ₁)) =
            fun τ₁ => if takeTranscript k.1 (Nat.le_of_lt_succ k.2) τ₁ ∈ K1.haltEvent () k.1 ∩ (Ek k)ᶜ then
              E.indicator (fun _ => (1 : ℝ)) τ₁ else 0 := by
          funext τ₁; by_cases h : takeTranscript k.1 (Nat.le_of_lt_succ k.2) τ₁ ∈ K1.haltEvent () k.1 ∩ (Ek k)ᶜ <;>
            simp [Set.indicator, h]
        rw [hrew]
        exact Integrable.of_bound hm.aestronglyMeasurable 1 (Filter.Eventually.of_forall fun τ₁ => by
          split_ifs
          · by_cases hE : τ₁ ∈ E <;> simp [Set.indicator, hE]
          · simp)
      rw [integral_finsetSum Finset.univ fun k _ => hint_k k]
      refine Finset.sum_eq_zero fun k _ => ?_
      -- Split `Transcript d P.nFrame` into `k.1 + remLen k` via `integral_canMeasure_split`!
      have hlen : k.1 + remLen k = P.nFrame := by dsimp [remLen]; have := k.2; omega
      let M_cast : BinarizedMachine d (k.1 + remLen k) :=
        ((frameRunKernel P).toBM ()).take (k.1 + remLen k) hlen.le
      have hmap_c := canMeasure_map_take hlen.le ((frameRunKernel P).toBM ()) hf
      let Ψ : Transcript d k.1 → Transcript d (remLen k) → ℝ := fun τ_k τ_r =>
        if τ_k ∈ K1.haltEvent () k.1 ∩ (Ek k)ᶜ then E.indicator (fun _ => (1 : ℝ)) (joinK k τ_k τ_r) else 0
      have hΨ_meas : Measurable (Function.uncurry Ψ) := by
        change Measurable fun p : Transcript d k.1 × Transcript d (remLen k) =>
          if p.1 ∈ K1.haltEvent () k.1 ∩ (Ek k)ᶜ then E.indicator (fun _ => (1 : ℝ)) (joinK k p.1 p.2) else 0
        exact Measurable.ite (measurable_fst ((K1.measurableSet_haltEvent () k.1).inter (hEk_meas k).compl))
          ((measurable_const.indicator hE_meas).comp (hjoinK_meas k)) measurable_const
      have hΨ_bd : ∀ τ_k τ_r, |Ψ τ_k τ_r| ≤ 1 := fun τ_k τ_r => by
        dsimp [Ψ]; split_ifs
        · by_cases h : joinK k τ_k τ_r ∈ E <;> simp [Set.indicator, h]
        · simp
      have hpull := MeasureTheory.integral_map (μ := μ1)
        (measurable_takeTranscript (k.1 + remLen k) hlen.le).aemeasurable
        (hΨ_meas.comp ((measurable_prefixTranscript k.1 (remLen k)).prodMk
          (measurable_suffixTranscript k.1 (remLen k)))).aestronglyMeasurable
      rw [hmap_c] at hpull
      have hpt_eq : ∀ τ₁ : Transcript d P.nFrame,
          (K1.haltEvent () k.1 ∩ (Ek k)ᶜ).indicator (fun _ => E.indicator (fun _ => (1 : ℝ)) τ₁)
            (takeTranscript k.1 (Nat.le_of_lt_succ k.2) τ₁) =
          Ψ (prefixTranscript k.1 (remLen k) (takeTranscript (k.1 + remLen k) hlen.le τ₁))
            (suffixTranscript k.1 (remLen k) (takeTranscript (k.1 + remLen k) hlen.le τ₁)) := fun τ₁ => by
        have hpref : prefixTranscript k.1 (remLen k) (takeTranscript (k.1 + remLen k) hlen.le τ₁) =
            takeTranscript k.1 (Nat.le_of_lt_succ k.2) τ₁ := rfl
        have hjoin_id : joinK k (prefixTranscript k.1 (remLen k) (takeTranscript (k.1 + remLen k) hlen.le τ₁))
            (suffixTranscript k.1 (remLen k) (takeTranscript (k.1 + remLen k) hlen.le τ₁)) = τ₁ := by
          funext i; dsimp [joinK, prefixTranscript, suffixTranscript, takeTranscript]
          split_ifs with hi
          · rfl
          · congr 1; ext; dsimp only; omega
        dsimp [Ψ]; rw [hjoin_id, hpref]
        by_cases h : takeTranscript k.1 (Nat.le_of_lt_succ k.2) τ₁ ∈ K1.haltEvent () k.1 ∩ (Ek k)ᶜ <;>
          simp [Set.indicator, h]
      simp_rw [hpt_eq]
      change ∫ τ₁, (Function.uncurry Ψ ∘ fun a =>
          (prefixTranscript k.1 (remLen k) a, suffixTranscript k.1 (remLen k) a))
        (takeTranscript (k.1 + remLen k) hlen.le τ₁) ∂μ1 = 0
      rw [← hpull]
      change ∫ τ, Ψ (prefixTranscript k.1 (remLen k) τ) (suffixTranscript k.1 (remLen k) τ) ∂canMeasure M_cast f = 0
      rw [integral_canMeasure_split M_cast hf hΨ_meas hΨ_bd]
      refine integral_eq_zero_of_ae (Filter.Eventually.of_forall fun τ_k => ?_)
      by_cases hmem : τ_k ∈ K1.haltEvent () k.1 ∩ (Ek k)ᶜ
      · dsimp only [Ψ]; simp only [hmem, ↓reduceIte]
        have hsuf_eq : M_cast.suffix τ_k = M0 k := by
          dsimp [M_cast, M0, constMachine, BinarizedMachine.take, BinarizedMachine.suffix,
            HaltingKernel.toBM, StateMachine.toBinarizedMachine]
          congr; funext j h c
          have hdone_fr : (frameRunKernel P).isDone ((frameRunKernel P).sm.runState ((frameRunKernel P).init ()) τ_k) = true :=
            hmem.1.2
          rw [(frameRunKernel P).sm.runState_append ((frameRunKernel P).init ()) τ_k h,
            (frameRunKernel P).runState_eq_of_isDone hdone_fr h]
          have hd : frameIsDone P ((frameRunSM P).runState (frameInitState P) τ_k) = true := hdone_fr
          change (if frameIsDone P ((frameRunSM P).runState (frameInitState P) τ_k) = true then
            (0 : EuclideanSpace ℝ (Fin d)) else _) = 0
          rw [hd]; rfl
        rw [hsuf_eq]
        have hle0 : pE k τ_k ≤ 0 := not_lt.mp hmem.2
        have hge0 : 0 ≤ pE k τ_k := integral_nonneg fun τ_r => by
          by_cases h : joinK k τ_k τ_r ∈ E <;> simp [Set.indicator, h]
        exact le_antisymm hle0 hge0
      · dsimp only [Ψ]; simp only [hmem, ↓reduceIte]; exact integral_zero _ _
    have hμ_inter : (μ1 (E ∩ E_haltᶜ)).toReal = 0 := by
      have := integral_indicator_const (μ := μ1) (1 : ℝ) (hE_meas.inter hEhalt_meas.compl)
      rw [hzero_inter, smul_eq_mul, mul_one] at this
      exact this.symm
    have hsub : E_haltᶜ ⊆ Eᶜ ∪ (E ∩ E_haltᶜ) := fun τ₁ h => by
      by_cases hE : τ₁ ∈ E
      · exact Or.inr ⟨hE, h⟩
      · exact Or.inl hE
    calc (μ1 E_haltᶜ).toReal ≤ (μ1 (Eᶜ ∪ (E ∩ E_haltᶜ))).toReal :=
          ENNReal.toReal_mono (measure_ne_top _ _) (measure_mono hsub)
      _ ≤ (μ1 Eᶜ + μ1 (E ∩ E_haltᶜ)).toReal :=
          ENNReal.toReal_mono (ENNReal.add_ne_top.mpr ⟨measure_ne_top _ _, measure_ne_top _ _⟩) (measure_union_le _ _)
      _ = (μ1 Eᶜ).toReal + (μ1 (E ∩ E_haltᶜ)).toReal :=
          ENNReal.toReal_add (measure_ne_top _ _) (measure_ne_top _ _)
      _ ≤ Real.exp (-2 * P.L) + 0 := add_le_add hE_prob (le_of_eq hμ_inter)
      _ = Real.exp (-2 * P.L) := add_zero _
  -- Now define `S_good` on `Transcript d (frameSelectBudget P)`!
  let S_good : Set (Transcript d (frameSelectBudget P)) :=
    (⋃ k : Fin (P.nFrame + 1),
      {τ | takeTranscript k.1 (by have := k.2; unfold frameSelectBudget; omega) τ ∈ K1.haltEvent () k.1 ∧
        takeTranscript k.1 (by have := k.2; unfold frameSelectBudget; omega) τ ∈ Ek k}) ∩
    {τ | RecCandSafe ((K1.comp K2).output () τ) ∧ CandHit P f ((K1.comp K2).output () τ).2}
  have hS_meas : MeasurableSet S_good := by
    have h1 : MeasurableSet (⋃ k : Fin (P.nFrame + 1),
        {τ : Transcript d (frameSelectBudget P) |
          takeTranscript k.1 (by have := k.2; unfold frameSelectBudget; omega) τ ∈ K1.haltEvent () k.1 ∧
          takeTranscript k.1 (by have := k.2; unfold frameSelectBudget; omega) τ ∈ Ek k}) :=
      MeasurableSet.iUnion fun k =>
        ((measurable_takeTranscript k.1 _ : Measurable (takeTranscript (d := d) (N := frameSelectBudget P) k.1 _))
          (K1.measurableSet_haltEvent () k.1)).inter
        ((measurable_takeTranscript k.1 _ : Measurable (takeTranscript (d := d) (N := frameSelectBudget P) k.1 _))
          (hEk_meas k))
    have h2 : MeasurableSet {τ : Transcript d (frameSelectBudget P) |
        RecCandSafe ((K1.comp K2).output () τ) ∧ CandHit P f ((K1.comp K2).output () τ).2} :=
      ((K1.comp K2).measurable_output_at () hRCS_meas).inter
        ((K1.comp K2).measurable_output_at () (measurableSet_candHit P f))
    exact h1.inter h2
  -- Show every `τ ∈ S_good` yields `ok = true` and `GoodFrame P f c m A` for EVERY warm start `c`!
  have hS_implies : ∀ τ ∈ S_good,
      let out := (frameSelectKernel P).output () τ
      out.1 = true ∧
      ∀ c ∈ UnitBall d, f c ≤ radMin f P.G + P.G → GoodFrame P f c out.2.1 out.2.2 := by
    intro τ ⟨hE_part, hsafe, hhit⟩ out
    rcases Set.mem_iUnion.mp hE_part with ⟨k, hk_halt, hk_E⟩
    obtain ⟨τ_r, hτ₁_E⟩ := hEk_exists k (takeTranscript k.1 (by have := k.2; unfold frameSelectBudget; omega) τ) hk_E
    let τ₁ := joinK k (takeTranscript k.1 (by have := k.2; unfold frameSelectBudget; omega) τ) τ_r
    have hgood := hE_good τ₁ hτ₁_E
    have hrec_eq : ((K1.comp K2).output () τ).1 = (frameRunKernel P).output () τ₁ := by
      have hout_comp := HaltingKernel.comp_output_of_haltEvent K1 K2 () τ k hk_halt
      rw [hout_comp]
      have hK1_rec : (K1.out (K1.sm.runState (K1.init ())
          (takeTranscript k.1 (by have := k.2; unfold frameSelectBudget; omega) τ))).1 =
          (frameRunKernel P).output () τ₁ := (hjoinK_out k _ hk_halt τ_r).symm
      have hpres := (hone_step τ₁ hτ₁_E).1
      have hK2_pres := (iterKernel_expected_activeCost_le (oneSelStep P) hf (Nat.cast_nonneg _)
        (S := {q : FrameRecord d P.nFrame × CandOut d | q.1 = (frameRunKernel P).output () τ₁})
        (fun a ha τ' => by rcases a with ⟨r, c⟩; subst ha; exact hpres c τ')
        (fun a _ => by
          have : IsProbabilityMeasure (canMeasure ((oneSelStep P).toBM a) f) := isProbabilityMeasure_canMeasure _ hf
          calc ∫ τ', (oneSelStep P).activeCost a f τ' ∂canMeasure ((oneSelStep P).toBM a) f
              ≤ ∫ _τ', ((1 + frameValReads P : ℕ) : ℝ) ∂canMeasure ((oneSelStep P).toBM a) f :=
                integral_mono_of_nonneg (Filter.Eventually.of_forall fun τ' => (oneSelStep P).activeCost_nonneg a hf τ')
                  (integrable_const _) (Filter.Eventually.of_forall fun τ' => (oneSelStep P).activeCost_le_budget a hf τ')
            _ = _ := by rw [integral_const, probReal_univ, one_smul])
        (frameSelDraws P) _ hK1_rec).1
      exact hK2_pres _
    refine ⟨hhit.1, fun c hc hfc => ?_⟩
    obtain ⟨j, hμj, hAj, hFj⟩ := hsafe hhit.1
    rw [hrec_eq] at hμj hAj hFj
    have hmean_le : gaussSmooth (fun w => radExt f P.G (trajMu P τ₁ j + matApply (trajS P τ₁ j)⁻¹ w)) 0 ≤
        radMin f P.G + P.h := by
      have heq1 : ((frameRunKernel P).output () τ₁).1 j = (frameFinalState P τ₁).2.2 j := rfl
      change gaussSmooth (fun w => radExt f P.G (((frameRunKernel P).output () τ₁).1 j |>.2.1 +
          matApply (matSqrtSafe (((frameRunKernel P).output () τ₁).1 j).1)⁻¹ w)) 0 ≤ _
      linarith only [hFj, hhit.2, hh0]
    have hgf_j := hgf P hC_gf' hf hc hfc hgood j hmean_le
    change GoodFrame P f c ((K1.comp K2).output () τ).2.2.2.1 ((K1.comp K2).output () τ).2.2.2.2
    rw [hμj, hAj]
    exact hgf_j
  -- Bound `ℙ(S_goodᶜ) ≤ exp(-L)` via `integral_comp_split`!
  have hS_prob : ((canMeasure ((frameSelectKernel P).toBM ()) f) S_goodᶜ).toReal ≤ Real.exp (-P.L) := by
    classical
    rw [hK_bm]
    set μ := canMeasure ((K1.comp K2).toBM ()) f
    have : IsProbabilityMeasure μ := isProbabilityMeasure_canMeasure _ hf
    have hlhs : (μ S_goodᶜ).toReal = ∫ τ, S_goodᶜ.indicator (fun _ => (1 : ℝ)) τ ∂μ := by
      rw [integral_indicator_const (1 : ℝ) hS_meas.compl, smul_eq_mul, mul_one]; rfl
    rw [hlhs]
    let Ψ : ∀ k : Fin (P.nFrame + 1), Transcript d k.1 → Transcript d ((1 + frameValReads P) * frameSelDraws P) → ℝ :=
      fun k τ_k τ₂ =>
        if τ_k ∈ Ek k then
          ({q : FrameRecord d P.nFrame × CandOut d | ¬ (RecCandSafe q ∧ CandHit P f q.2)}).indicator (fun _ => (1 : ℝ))
            (K2.output (K1.out (K1.sm.runState (K1.init ()) τ_k)) τ₂)
        else 1
    have hBadOut_meas : MeasurableSet {q : FrameRecord d P.nFrame × CandOut d | ¬ (RecCandSafe q ∧ CandHit P f q.2)} :=
      (hRCS_meas.inter (measurableSet_candHit P f)).compl
    have hΨ_meas : ∀ k, Measurable (Function.uncurry (Ψ k)) := fun k => by
      change Measurable fun p : Transcript d k.1 × Transcript d ((1 + frameValReads P) * frameSelDraws P) =>
        if p.1 ∈ Ek k then
          ({q : FrameRecord d P.nFrame × CandOut d | ¬ (RecCandSafe q ∧ CandHit P f q.2)}).indicator (fun _ => (1 : ℝ))
            (K2.output (K1.out (K1.sm.runState (K1.init ()) p.1)) p.2)
        else 1
      have hK1_k : Measurable (fun τ_k : Transcript d k.1 => K1.out (K1.sm.runState (K1.init ()) τ_k)) :=
        K1.out_meas.comp ((K1.sm.measurable_runState k.1).comp (measurable_const.prodMk measurable_id))
      have hK2_out : Measurable (fun q : (FrameRecord d P.nFrame × CandOut d) ×
          Transcript d ((1 + frameValReads P) * frameSelDraws P) => K2.output q.1 q.2) :=
        K2.measurable_output
      exact Measurable.ite (measurable_fst (hEk_meas k))
        ((measurable_const.indicator hBadOut_meas).comp
          (hK2_out.comp ((hK1_k.comp measurable_fst).prodMk measurable_snd)))
        measurable_const
    have hΨ_bd : ∀ k τ_k τ₂, |Ψ k τ_k τ₂| ≤ 1 := fun k τ_k τ₂ => by
      dsimp [Ψ]; split_ifs
      · set q := K2.output (K1.out (K1.sm.runState (K1.init ()) τ_k)) τ₂
        by_cases h : q ∈ {q : FrameRecord d P.nFrame × CandOut d | ¬ (RecCandSafe q ∧ CandHit P f q.2)}
        · rw [Set.indicator_of_mem h]; norm_num
        · rw [Set.indicator_of_notMem h]; norm_num
      · norm_num
    have hL_eq : ∀ τ : Transcript d (frameSelectBudget P),
        S_goodᶜ.indicator (fun _ => (1 : ℝ)) τ =
        ∑ k : Fin (P.nFrame + 1), (K1.haltEvent () k.1).indicator (fun τ_k =>
          Ψ k τ_k (sliceTranscript k.1 ((1 + frameValReads P) * frameSelDraws P) (by have := k.2; unfold frameSelectBudget; omega) τ))
          (takeTranscript k.1 (by have := k.2; unfold frameSelectBudget; omega) τ) := fun τ => by
      obtain ⟨k0, hk0_mem, hk0_uniq⟩ := K1.existsUnique_haltEvent ()
        (takeTranscript P.nFrame (Nat.le_add_right _ _) τ)
      rw [Finset.sum_eq_single k0]
      · have hmem : takeTranscript k0.1 (by have := k0.2; unfold frameSelectBudget; omega) τ ∈ K1.haltEvent () k0.1 := hk0_mem
        simp only [Set.indicator, hmem, ↓reduceIte, Ψ]
        have hout_comp := HaltingKernel.comp_output_of_haltEvent K1 K2 () τ k0 hmem
        rw [← hout_comp]
        by_cases hEk0 : takeTranscript k0.1 (by have := k0.2; unfold frameSelectBudget; omega) τ ∈ Ek k0
        · have hU : τ ∈ ⋃ k : Fin (P.nFrame + 1),
              {τ' | takeTranscript k.1 (by have := k.2; unfold frameSelectBudget; omega) τ' ∈ K1.haltEvent () k.1 ∧
                takeTranscript k.1 (by have := k.2; unfold frameSelectBudget; omega) τ' ∈ Ek k} :=
            Set.mem_iUnion.mpr ⟨k0, hmem, hEk0⟩
          by_cases hgood2 : RecCandSafe ((K1.comp K2).output () τ) ∧ CandHit P f ((K1.comp K2).output () τ).2
          · have hS : τ ∈ S_good := ⟨hU, hgood2⟩
            simp [hEk0, hgood2, hS]
          · have hS : τ ∉ S_good := fun h => hgood2 h.2
            simp [hEk0, hgood2, hS]
        · have hS : τ ∉ S_good := by
            intro ⟨hU, _⟩; rcases Set.mem_iUnion.mp hU with ⟨k, hk1, hk2⟩
            have heq := hk0_uniq k hk1; subst heq; exact hEk0 hk2
          simp [hEk0, hS]
      · intro k _ hne
        have hnot : takeTranscript k.1 (by have := k.2; unfold frameSelectBudget; omega) τ ∉ K1.haltEvent () k.1 :=
          fun hm => hne (hk0_uniq k hm)
        simp [Set.indicator, hnot]
      · intro h; exact absurd (Finset.mem_univ k0) h
    simp_rw [hL_eq]
    rw [HaltingKernel.integral_comp_split K1 K2 () hf Ψ hΨ_meas hΨ_bd]
    -- Bound the integrand on `canMeasure (K1.toBM ()) f` pointwise!
    set μ1 := canMeasure (K1.toBM ()) f
    have : IsProbabilityMeasure μ1 := isProbabilityMeasure_canMeasure _ hf
    have hpt_le : ∀ τ₁ : Transcript d P.nFrame,
        (∑ k : Fin (P.nFrame + 1), (K1.haltEvent () k.1).indicator (fun τ_k =>
          ∫ τ₂, Ψ k τ_k τ₂ ∂canMeasure (K2.toBM (K1.out (K1.sm.runState (K1.init ()) τ_k))) f)
          (takeTranscript k.1 (Nat.le_of_lt_succ k.2) τ₁)) ≤
        E_haltᶜ.indicator (fun _ => (1 : ℝ)) τ₁ +
          ((frameSelDraws P : ℝ) * Real.exp (-2 * P.L) + (1 / 2 : ℝ) ^ frameSelDraws P) := by
      intro τ₁
      obtain ⟨k0, hk0_mem, hk0_uniq⟩ := K1.existsUnique_haltEvent () τ₁
      rw [Finset.sum_eq_single k0]
      · simp only [Set.indicator, hk0_mem, ↓reduceIte]
        set τ_k := takeTranscript k0.1 (Nat.le_of_lt_succ k0.2) τ₁
        by_cases hEk0 : τ_k ∈ Ek k0
        · have hmem_Eh : τ₁ ∈ E_halt := Set.mem_iUnion.mpr ⟨k0, hk0_mem, hEk0⟩
          have hnot_c : τ₁ ∉ E_haltᶜ := by simp [hmem_Eh]
          simp only [hnot_c, ↓reduceIte, zero_add]
          -- Obtain a representative `τ_rep = joinK k0 τ_k τ_r ∈ E` with the EXACT same `rec`!
          obtain ⟨τ_r, hτ_rep_E⟩ := hEk_exists k0 τ_k hEk0
          let τ_rep := joinK k0 τ_k τ_r
          let frec := (frameRunKernel P).output () τ_rep
          have hK1_rec : K1.out (K1.sm.runState (K1.init ()) τ_k) = (frec, initCand) := by
            have h1 := hjoinK_out k0 τ_k hk0_mem τ_r
            change ((frameRunKernel P).out ((frameRunKernel P).sm.runState ((frameRunKernel P).init ()) τ_k), initCand) = (frec, initCand)
            rw [← h1]
          rw [hK1_rec]
          have ⟨hpres, _, hsafe_step, hmiss_step⟩ := hone_step τ_rep hτ_rep_E
          let S_rec : Set (FrameRecord d P.nFrame × CandOut d) := {q | q.1 = frec}
          -- On `S_rec`, `RecCandSafe q ↔ CandSafe P f τ_rep q.2`!
          have hRCS_iff : ∀ q ∈ S_rec, RecCandSafe q ↔ CandSafe P f τ_rep q.2 := fun q hq => by
            dsimp only [S_rec, Set.mem_ofPred_eq] at hq
            dsimp only [RecCandSafe, CandSafe]; rw [hq]; rfl
          have hS_K2 := (iterKernel_expected_activeCost_le (oneSelStep P) hf (Nat.cast_nonneg _)
            (S := S_rec)
            (fun a ha τ' => by rcases a with ⟨r, c⟩; dsimp only [S_rec, Set.mem_ofPred_eq] at ha; subst ha; exact hpres c τ')
            (fun a _ => by
              have : IsProbabilityMeasure (canMeasure ((oneSelStep P).toBM a) f) := isProbabilityMeasure_canMeasure _ hf
              calc ∫ τ', (oneSelStep P).activeCost a f τ' ∂canMeasure ((oneSelStep P).toBM a) f
                  ≤ ∫ _τ', ((1 + frameValReads P : ℕ) : ℝ) ∂canMeasure ((oneSelStep P).toBM a) f :=
                    integral_mono_of_nonneg (Filter.Eventually.of_forall fun τ' => (oneSelStep P).activeCost_nonneg a hf τ')
                      (integrable_const _) (Filter.Eventually.of_forall fun τ' => (oneSelStep P).activeCost_le_budget a hf τ')
                _ = _ := by rw [integral_const, probReal_univ, one_smul])
            (frameSelDraws P) (frec, initCand) rfl).1
          -- Union bound `¬(Safe ∧ Hit) ≤ 1_{¬Safe} + 1_{¬Hit}`:
          have hsplit_ind : ∀ τ₂, Ψ k0 τ_k τ₂ ≤
              ({q : FrameRecord d P.nFrame × CandOut d | ¬ CandSafe P f τ_rep q.2}).indicator (fun _ => (1 : ℝ))
                (K2.output (frec, initCand) τ₂) +
              ({q : FrameRecord d P.nFrame × CandOut d | ¬ CandHit P f q.2}).indicator (fun _ => (1 : ℝ))
                (K2.output (frec, initCand) τ₂) := fun τ₂ => by
            dsimp only [Ψ]; simp only [hEk0, ↓reduceIte]
            rw [hK1_rec]
            have hmemS := hS_K2 τ₂
            have hiff : RecCandSafe (K2.output (frec, initCand) τ₂) ↔
                CandSafe P f τ_rep (K2.output (frec, initCand) τ₂).2 := hRCS_iff _ hmemS
            rw [Set.indicator_apply, Set.indicator_apply, Set.indicator_apply]
            simp only [Set.mem_ofPred_eq]
            by_cases hs : CandSafe P f τ_rep (K2.output (frec, initCand) τ₂).2
            · have hrc : RecCandSafe (K2.output (frec, initCand) τ₂) := hiff.mpr hs
              by_cases hh : CandHit P f (K2.output (frec, initCand) τ₂).2 <;> simp [hs, hh, hrc]
            · have hrc : ¬ RecCandSafe (K2.output (frec, initCand) τ₂) := mt hiff.mp hs
              by_cases hh : CandHit P f (K2.output (frec, initCand) τ₂).2 <;> simp [hs, hh, hrc]
          have : IsProbabilityMeasure (canMeasure (K2.toBM (frec, initCand)) f) := isProbabilityMeasure_canMeasure _ hf
          have hSafe_c_meas : MeasurableSet {q : FrameRecord d P.nFrame × CandOut d | ¬ CandSafe P f τ_rep q.2} :=
            (measurableSet_candSafe P f τ_rep).compl
          have hHit_c_meas : MeasurableSet {q : FrameRecord d P.nFrame × CandOut d | ¬ CandHit P f q.2} :=
            (measurableSet_candHit P f).compl
          have hint1 : Integrable (fun τ₂ => ({q : FrameRecord d P.nFrame × CandOut d | ¬ CandSafe P f τ_rep q.2}).indicator
              (fun _ => (1 : ℝ)) (K2.output (frec, initCand) τ₂)) (canMeasure (K2.toBM (frec, initCand)) f) :=
            Integrable.of_bound ((measurable_const.indicator hSafe_c_meas).comp (K2.measurable_output_at _)).aestronglyMeasurable
              1 (Filter.Eventually.of_forall fun τ₂ => by
                by_cases h : ¬ CandSafe P f τ_rep (K2.output (frec, initCand) τ₂).2 <;> simp [Set.indicator, h])
          have hint2 : Integrable (fun τ₂ => ({q : FrameRecord d P.nFrame × CandOut d | ¬ CandHit P f q.2}).indicator
              (fun _ => (1 : ℝ)) (K2.output (frec, initCand) τ₂)) (canMeasure (K2.toBM (frec, initCand)) f) :=
            Integrable.of_bound ((measurable_const.indicator hHit_c_meas).comp (K2.measurable_output_at _)).aestronglyMeasurable
              1 (Filter.Eventually.of_forall fun τ₂ => by
                by_cases h : ¬ CandHit P f (K2.output (frec, initCand) τ₂).2 <;> simp [Set.indicator, h])
          have hprob1 := iterKernel_prob_add_le (oneSelStep P) hf hSafe_c_meas (Real.exp_pos _).le
            (S := S_rec)
            (fun a ha τ' => by rcases a with ⟨r, c⟩; dsimp only [S_rec, Set.mem_ofPred_eq] at ha; subst ha; exact hpres c τ')
            (fun a ha hna => by
              rcases a with ⟨r, c⟩; dsimp only [S_rec, Set.mem_ofPred_eq] at ha; subst ha
              simp only [Set.mem_ofPred_eq, not_not] at hna
              exact hsafe_step c hna)
            (frameSelDraws P) (frec, initCand) rfl (by
              simp only [Set.mem_ofPred_eq, not_not]; intro h; exact absurd h Bool.false_ne_true)
          have hprob2 := iterKernel_prob_mul_le (oneSelStep P) hf hHit_c_meas (by norm_num : (0 : ℝ) ≤ 1 / 2)
            (S := S_rec)
            (fun a ha τ' => by rcases a with ⟨r, c⟩; dsimp only [S_rec, Set.mem_ofPred_eq] at ha; subst ha; exact hpres c τ')
            (fun a ha hna τ' => by
              rcases a with ⟨r, c⟩; dsimp only [S_rec, Set.mem_ofPred_eq] at ha; subst ha
              simp only [Set.mem_ofPred_eq, not_not] at hna ⊢
              have hout_one : (oneSelStep P).output (frec, c) τ' =
                  (frec, pickBetter c (((drawIdxKernel P).comp (evalIdxKernel P)).output frec τ')) := by
                dsimp [oneSelStep, HaltingKernel.mapOut, HaltingKernel.output]
                change (let q := (((drawIdxKernel P).comp (evalIdxKernel P)).withInput).liftFst.output (frec, c) τ';
                  (q.1.1, pickBetter q.2 q.1.2)) = _
                rw [HaltingKernel.liftFst_output, withInput_output]; rfl
              rw [hout_one]; exact pickBetter_preserves_hit_left P f hna)
            (fun a ha _ => by
              rcases a with ⟨r, c⟩; dsimp only [S_rec, Set.mem_ofPred_eq] at ha; subst ha
              exact hmiss_step c)
            (frameSelDraws P) (frec, initCand) rfl
          calc ∫ τ₂, Ψ k0 τ_k τ₂ ∂canMeasure (K2.toBM (frec, initCand)) f
              ≤ ∫ τ₂, (({q : FrameRecord d P.nFrame × CandOut d | ¬ CandSafe P f τ_rep q.2}).indicator (fun _ => (1 : ℝ))
                    (K2.output (frec, initCand) τ₂) +
                  ({q : FrameRecord d P.nFrame × CandOut d | ¬ CandHit P f q.2}).indicator (fun _ => (1 : ℝ))
                    (K2.output (frec, initCand) τ₂)) ∂canMeasure (K2.toBM (frec, initCand)) f :=
                integral_mono_of_nonneg (Filter.Eventually.of_forall fun τ₂ => by
                  dsimp only [Ψ]; simp only [hEk0, ↓reduceIte]
                  exact Set.indicator_nonneg (fun _ _ => zero_le_one) _)
                  (hint1.add hint2) (Filter.Eventually.of_forall hsplit_ind)
            _ = (∫ τ₂, ({q : FrameRecord d P.nFrame × CandOut d | ¬ CandSafe P f τ_rep q.2}).indicator (fun _ => (1 : ℝ))
                    (K2.output (frec, initCand) τ₂) ∂canMeasure (K2.toBM (frec, initCand)) f) +
                (∫ τ₂, ({q : FrameRecord d P.nFrame × CandOut d | ¬ CandHit P f q.2}).indicator (fun _ => (1 : ℝ))
                    (K2.output (frec, initCand) τ₂) ∂canMeasure (K2.toBM (frec, initCand)) f) :=
                integral_add hint1 hint2
            _ ≤ (frameSelDraws P : ℝ) * Real.exp (-2 * P.L) + (1 / 2 : ℝ) ^ frameSelDraws P :=
                add_le_add hprob1 hprob2
        · -- `τ_k ∉ Ek k0`, so `τ₁ ∈ E_haltᶜ`!
          have hmem_c : τ₁ ∈ E_haltᶜ := by
            intro hU; rcases Set.mem_iUnion.mp hU with ⟨k, hk1, hk2⟩
            have heq := hk0_uniq k hk1; subst heq; exact hEk0 hk2
          simp only [hmem_c, ↓reduceIte]
          have : IsProbabilityMeasure (canMeasure (K2.toBM (K1.out (K1.sm.runState (K1.init ()) τ_k))) f) :=
            isProbabilityMeasure_canMeasure _ hf
          have h1 : ∀ τ₂, Ψ k0 τ_k τ₂ = 1 := fun _ => by dsimp only [Ψ]; simp [hEk0]
          simp_rw [h1]; rw [integral_const, probReal_univ, one_smul]
          have hnn : 0 ≤ (frameSelDraws P : ℝ) * Real.exp (-2 * P.L) + (1 / 2 : ℝ) ^ frameSelDraws P := by positivity
          linarith only [hnn]
      · intro k _ hne
        have hnot : takeTranscript k.1 (Nat.le_of_lt_succ k.2) τ₁ ∉ K1.haltEvent () k.1 :=
          fun hm => hne (hk0_uniq k hm)
        simp [Set.indicator, hnot]
      · intro h; exact absurd (Finset.mem_univ k0) h
    have hnn_sum : ∀ τ₁, 0 ≤ ∑ k : Fin (P.nFrame + 1), (K1.haltEvent () k.1).indicator (fun τ_k =>
        ∫ τ₂, Ψ k τ_k τ₂ ∂canMeasure (K2.toBM (K1.out (K1.sm.runState (K1.init ()) τ_k))) f)
        (takeTranscript k.1 (Nat.le_of_lt_succ k.2) τ₁) := fun τ₁ =>
      Finset.sum_nonneg fun k _ => by
        by_cases h : takeTranscript k.1 (Nat.le_of_lt_succ k.2) τ₁ ∈ K1.haltEvent () k.1
        · simp only [Set.indicator, h, ↓reduceIte]
          refine integral_nonneg fun τ₂ => by
            dsimp only [Ψ]; split_ifs
            · exact Set.indicator_nonneg (fun _ _ => zero_le_one) _
            · norm_num
        · simp [Set.indicator, h]
    have hint_rhs : Integrable (fun τ₁ : Transcript d P.nFrame =>
        E_haltᶜ.indicator (fun _ => (1 : ℝ)) τ₁ +
          ((frameSelDraws P : ℝ) * Real.exp (-2 * P.L) + (1 / 2 : ℝ) ^ frameSelDraws P)) μ1 :=
      ((integrable_const (1 : ℝ)).indicator hEhalt_meas.compl).add (integrable_const _)
    have hbound := integral_mono_of_nonneg (Filter.Eventually.of_forall hnn_sum) hint_rhs
      (Filter.Eventually.of_forall hpt_le)
    rw [integral_add ((integrable_const (1 : ℝ)).indicator hEhalt_meas.compl) (integrable_const _),
      integral_indicator_const (1 : ℝ) hEhalt_meas.compl, integral_const, probReal_univ,
      smul_eq_mul, mul_one, one_smul] at hbound
    -- Combine the three exponentially small terms: `exp(-2 L) + M * exp(-2 L) + (1/2)^M ≤ exp(-L)`!
    have ht2_use := ht2 P.C₀ hC_t2' d P.hd P.G hG0 hG1
    rw [pow_zero, mul_one] at ht2_use
    change P.L ^ 4 * Real.exp (-(1 : ℝ) * P.L) ≤ (10 ^ 3 : ℝ)⁻¹ at ht2_use
    rw [show -(1 : ℝ) * P.L = -P.L by ring] at ht2_use
    have hterm1 : Real.exp (-2 * P.L) ≤ (1 / 3 : ℝ) * Real.exp (-P.L) := by
      have h1 : Real.exp (-P.L) ≤ (1 / 3 : ℝ) := by
        have hL4 : (1 : ℝ) ≤ P.L ^ 4 := one_le_pow₀ hL1
        have hmul := mul_le_mul_of_nonneg_right hL4 (Real.exp_pos (-P.L)).le
        linarith only [hmul, ht2_use]
      have hsp : Real.exp (-2 * P.L) = Real.exp (-P.L) * Real.exp (-P.L) := by
        rw [← Real.exp_add]; congr 1; ring
      rw [hsp]; exact mul_le_mul_of_nonneg_right h1 (Real.exp_pos _).le
    have hterm2 : (frameSelDraws P : ℝ) * Real.exp (-2 * P.L) ≤ (1 / 3 : ℝ) * Real.exp (-P.L) := by
      have hsp : Real.exp (-2 * P.L) = Real.exp (-P.L) * Real.exp (-P.L) := by
        rw [← Real.exp_add]; congr 1; ring
      rw [hsp, ← mul_assoc]
      refine mul_le_mul_of_nonneg_right ?_ (Real.exp_pos _).le
      have hM : (frameSelDraws P : ℝ) ≤ 2 * P.L ^ 4 :=
        le_trans (frameSelDraws_le P) (mul_le_mul_of_nonneg_left (pow_le_pow_right₀ hL1 (by omega)) (by norm_num))
      have hmul := mul_le_mul_of_nonneg_right hM (Real.exp_pos (-P.L)).le
      linarith only [hmul, ht2_use]
    have hterm3 : (1 / 2 : ℝ) ^ frameSelDraws P ≤ (1 / 3 : ℝ) * Real.exp (-P.L) := by
      have hlog2 : (1 / 2 : ℝ) ≤ Real.log 2 := by linarith only [Real.log_two_gt_d9]
      have hpow : (1 / 2 : ℝ) ^ frameSelDraws P = Real.exp (-(frameSelDraws P : ℝ) * Real.log 2) := by
        calc (1 / 2 : ℝ) ^ frameSelDraws P = ((2 : ℝ) ^ frameSelDraws P)⁻¹ := by rw [one_div, inv_pow]
          _ = (Real.exp ((frameSelDraws P : ℝ) * Real.log 2))⁻¹ := by rw [Real.exp_nat_mul, Real.exp_log (by norm_num)]
          _ = Real.exp (-(frameSelDraws P : ℝ) * Real.log 2) := by rw [← Real.exp_neg, neg_mul]
      rw [hpow]
      have hexp_le : -(frameSelDraws P : ℝ) * Real.log 2 ≤ -2 * P.L := by
        have h1 := mul_le_mul (frameSelDraws_ge P) hlog2 (by norm_num) (Nat.cast_nonneg _)
        have h2 : 4 * P.L ≤ P.L ^ 2 := by nlinarith only [hL_ge]
        linarith only [h1, h2]
      exact le_trans (Real.exp_le_exp.mpr hexp_le) hterm1
    have hEh_real : (μ1 E_haltᶜ).toReal ≤ Real.exp (-2 * P.L) := hEhalt_prob
    change _ ≤ (μ1 E_haltᶜ).toReal + _ at hbound
    linarith only [hbound, hEh_real, hterm1, hterm2, hterm3]
  exact ⟨S_good, hS_meas, hS_implies, hS_prob⟩

/-- **Section 6.4 Master Theorem (`frameSelectKernel_spec`)**:
For sufficiently large universal constant `C₀_frame`, `frameSelectKernel P` has:
1. Deterministic play budget `≤ 10 d^3 L^40 / h^2`,
2. Expected active cost `≤ 20 d^3 L^34 / h`,
3. A measurable event `S_good` with `ℙ(S_goodᶜ) ≤ exp(-L)` on which the output `(ok, m, A)`
   satisfies `ok = true ∧ GoodFrame P f c m A` for every warm point `c ∈ UnitBall d` with
   `f c ≤ radMin f P.G + P.G`. -/
theorem frameSelectKernel_spec :
    ∃ C₀_frame : ℝ, 500000 ≤ C₀_frame ∧
      ∀ {d : ℕ} (P : StageParams d), C₀_frame ≤ P.C₀ →
        ∀ {f : EuclideanSpace ℝ (Fin d) → ℝ}, IsConvexBoundedLoss f →
          ((frameSelectBudget P : ℝ) ≤ 10 * (d : ℝ) ^ 3 * P.L ^ 40 / P.h ^ 2) ∧
          (∫ τ, (frameSelectKernel P).activeCost () f τ
            ∂canMeasure ((frameSelectKernel P).toBM ()) f ≤ 20 * (d : ℝ) ^ 3 * P.L ^ 34 / P.h) ∧
          (∃ S_good : Set (Transcript d (frameSelectBudget P)),
            MeasurableSet S_good ∧
            (∀ τ ∈ S_good,
              let out := (frameSelectKernel P).output () τ
              out.1 = true ∧
              ∀ c ∈ UnitBall d, f c ≤ radMin f P.G + P.G → GoodFrame P f c out.2.1 out.2.2) ∧
            ((canMeasure ((frameSelectKernel P).toBM ()) f) S_goodᶜ).toReal ≤ Real.exp (-P.L)) := by
  obtain ⟨C₀_cost, hC_cost, hcost⟩ := frameSelect_cost_le
  obtain ⟨C₀_ev, _, hev⟩ := frameSelect_good_event
  refine ⟨max C₀_cost C₀_ev, le_trans hC_cost (le_max_left _ _), fun {d} P hC₀ {f} hf => ?_⟩
  have ⟨hbud, hct⟩ := hcost P (le_trans (le_max_left _ _) hC₀) hf
  exact ⟨hbud, hct, hev P (le_trans (le_max_right _ _) hC₀) hf⟩

end FrameSelectSpec

end ML2BCO
