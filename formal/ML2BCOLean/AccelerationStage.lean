module

public import ML2BCOLean.PerspectiveFilter

/-!
# Section 9 & Lemma 11: Acceleration Loop, Large-Scale OGD Stage, and Unified One-Stage Improvement

Formalizes Section 9 (`sec:loop`) and Lemma 11 (`lem:stage`) of `main.tex`:
1. **Gated halting-kernel combinator** (`HaltingKernel.gate`): executes `K` when `cond a = true`
   and halts immediately at `0` active plays returning `fallback a` when `cond a = false`.
2. **Large-scale Gaussian 1-point OGD stage** (`d^{-1/6} < G ≤ 1`, `ogdStageKernel`):
   Gaussian-smoothed radial-extension 1-point OGD using `stdGauss` coins directly, achieving
   `E[f(x_out) - f_*] ≤ G / 10`, `P(f(x_out) - f_* > G / 2) ≤ 1 / 3`, and expected active cost
   `≤ 2 * 10^{26} * d^{17/6} / G` with ZERO log factors.
3. **Small-scale accelerated stage** (`G ≤ d^{-1/6}`, `smallScaleStageKernel`):
   - `accelStepKernel` + `accelLoopKernel` (`N = 400 K`, `A₀ = K²`, `a = K/4`, `A_N = 101 K²`),
   - Potential `V_t = A_t J(ξ_t) + (1/2) ‖z_t - u‖² + charge_t` (`eq:potential`),
   - Deterministic bounds (`eq:drift`, `eq:exception`: `0 ≤ V_t ≤ C K⁴`,
     and `V_t < A_N → ‖g_y‖ < 300`),
   - Conditional drift `E[V_{t+1}] ≤ E[V_t] + a J(u) + 2·10⁻⁴ K` and stage cost `eq:cost`
     `≤ C * d^{17/6} * L²²⁰ / G`.
4. **Unified Lemma 11 (`stageKernel` & `lem_one_stage`)**: covers ALL `d ≥ 1` and ALL `0 < G ≤ 1`.
-/

@[expose] public section

open MeasureTheory ProbabilityTheory Filter Topology Set
open scoped BigOperators RealInnerProductSpace ENNReal NNReal MatrixOrder Matrix

namespace ML2BCO

/-! ### Part 1: Gated Halting-Kernel Combinator `HaltingKernel.gate` -/

section GatedKernel

variable {d : ℕ}

/-- Underlying state machine for `HaltingKernel.gate`. -/
noncomputable def gateSM {N : ℕ} {α β : Type} [MeasurableSpace α] [MeasurableSpace β]
    (K : HaltingKernel d N α β) : StateMachine d (K.State × (α × Bool)) where
  act s c := K.sm.act s.1 c
  act_mem s c := K.sm.act_mem s.1 c
  act_meas := K.sm.act_meas.comp ((measurable_fst.comp measurable_fst).prodMk measurable_snd)
  next s c b := if s.2.2 = true then s else (K.sm.next s.1 c b, s.2)
  next_meas := by
    have hskip : Measurable (fun p : (K.State × (α × Bool)) × StepCoin d × Bool => p.1.2.2) :=
      measurable_snd.comp (measurable_snd.comp measurable_fst)
    have hnxt : Measurable (fun p : (K.State × (α × Bool)) × StepCoin d × Bool => K.sm.next p.1.1 p.2.1 p.2.2) :=
      K.sm.next_meas.comp ((measurable_fst.comp measurable_fst).prodMk measurable_snd)
    exact Measurable.ite (hskip (measurableSet_singleton true)) measurable_fst
      (hnxt.prodMk (measurable_snd.comp measurable_fst))

lemma gateSM_runState {N : ℕ} {α β : Type} [MeasurableSpace α] [MeasurableSpace β]
    (K : HaltingKernel d N α β) (s₀ : K.State) (a : α) (skip : Bool) :
    ∀ (k : ℕ) (σ : Transcript d k),
      (gateSM K).runState (s₀, (a, skip)) σ =
        if skip = true then (s₀, (a, true)) else (K.sm.runState s₀ σ, (a, false))
  | 0, _ => by cases skip <;> rfl
  | k + 1, σ => by
      dsimp only [StateMachine.runState]
      rw [gateSM_runState K s₀ a skip k (takeTranscript k (Nat.le_succ k) σ)]
      cases skip <;> rfl

/-- Gated halting kernel: when `cond a = true`, executes `K` identically; when `cond a = false`,
starts already halted (`isDone = true`), uses `0` active plays, and outputs `fallback a`. -/
noncomputable def HaltingKernel.gate {N : ℕ} {α β : Type} [MeasurableSpace α] [MeasurableSpace β]
    (K : HaltingKernel d N α β) (cond : α → Bool) (hcond : Measurable cond)
    (fallback : α → β) (hfb : Measurable fallback) : HaltingKernel d N α β where
  State := K.State × (α × Bool)
  measState := inferInstance
  sm := gateSM K
  init := fun a => (K.init a, (a, !cond a))
  init_meas := K.init_meas.prodMk (measurable_id.prodMk ((Measurable.of_discrete (f := Bool.not)).comp hcond))
  isDone := fun s => s.2.2 || K.isDone s.1
  isDone_meas := (Measurable.of_discrete (f := fun p : Bool × Bool => p.1 || p.2)).comp
    ((measurable_snd.comp measurable_snd).prodMk (K.isDone_meas.comp measurable_fst))
  isDone_absorbing := fun s c b h => by
    dsimp only [gateSM]
    by_cases hs : s.2.2 = true
    · simp [hs]
    · simp only [hs, Bool.false_or] at h
      simp [hs, K.isDone_absorbing s.1 c b h]
  done_at_N := fun a τ => by
    rw [gateSM_runState]
    cases hc : cond a
    · simp
    · simp [K.done_at_N a τ]
  out := fun s => if s.2.2 = true then fallback s.2.1 else K.out s.1
  out_meas := Measurable.ite ((measurable_snd.comp measurable_snd) (measurableSet_singleton true))
    (hfb.comp (measurable_fst.comp measurable_snd)) (K.out_meas.comp measurable_fst)

lemma HaltingKernel.toBM_gate_true {N : ℕ} {α β : Type} [MeasurableSpace α] [MeasurableSpace β]
    (K : HaltingKernel d N α β) (cond : α → Bool) (hcond : Measurable cond)
    (fallback : α → β) (hfb : Measurable fallback) {a : α} (ha : cond a = true) :
    (K.gate cond hcond fallback hfb).toBM a = K.toBM a := by
  unfold HaltingKernel.toBM StateMachine.toBinarizedMachine HaltingKernel.gate
  congr
  funext t h c
  change K.sm.act ((gateSM K).runState (K.init a, a, !cond a) h).1 c =
    K.sm.act (K.sm.runState (K.init a) h) c
  rw [gateSM_runState]
  simp [ha]

lemma HaltingKernel.output_gate_true {N : ℕ} {α β : Type} [MeasurableSpace α] [MeasurableSpace β]
    (K : HaltingKernel d N α β) (cond : α → Bool) (hcond : Measurable cond)
    (fallback : α → β) (hfb : Measurable fallback) {a : α} (ha : cond a = true) (τ : Transcript d N) :
    (K.gate cond hcond fallback hfb).output a τ = K.output a τ := by
  unfold HaltingKernel.output HaltingKernel.gate
  dsimp only
  rw [gateSM_runState]
  simp [ha]

lemma HaltingKernel.output_gate_false {N : ℕ} {α β : Type} [MeasurableSpace α] [MeasurableSpace β]
    (K : HaltingKernel d N α β) (cond : α → Bool) (hcond : Measurable cond)
    (fallback : α → β) (hfb : Measurable fallback) {a : α} (ha : cond a = false) (τ : Transcript d N) :
    (K.gate cond hcond fallback hfb).output a τ = fallback a := by
  unfold HaltingKernel.output HaltingKernel.gate
  dsimp only
  rw [gateSM_runState]
  simp [ha]

lemma HaltingKernel.activeCost_gate_true {N : ℕ} {α β : Type} [MeasurableSpace α] [MeasurableSpace β]
    (K : HaltingKernel d N α β) (cond : α → Bool) (hcond : Measurable cond)
    (fallback : α → β) (hfb : Measurable fallback) {a : α} (ha : cond a = true)
    (f : EuclideanSpace ℝ (Fin d) → ℝ) (τ : Transcript d N) :
    (K.gate cond hcond fallback hfb).activeCost a f τ = K.activeCost a f τ := by
  unfold HaltingKernel.activeCost
  rw [HaltingKernel.toBM_gate_true K cond hcond fallback hfb ha]
  refine Finset.sum_congr rfl fun t _ => ?_
  have hst : (K.gate cond hcond fallback hfb).stateAt a t.1 t.2.le τ =
      (K.stateAt a t.1 t.2.le τ, (a, false)) := by
    unfold HaltingKernel.stateAt HaltingKernel.gate
    change (gateSM K).runState (K.init a, a, !cond a) (takeTranscript t.1 t.2.le τ) = _
    rw [gateSM_runState]; simp [ha]
  rw [hst]
  rfl

lemma HaltingKernel.activeCost_gate_false {N : ℕ} {α β : Type} [MeasurableSpace α] [MeasurableSpace β]
    (K : HaltingKernel d N α β) (cond : α → Bool) (hcond : Measurable cond)
    (fallback : α → β) (hfb : Measurable fallback) {a : α} (ha : cond a = false)
    (f : EuclideanSpace ℝ (Fin d) → ℝ) (τ : Transcript d N) :
    (K.gate cond hcond fallback hfb).activeCost a f τ = 0 := by
  unfold HaltingKernel.activeCost
  refine Finset.sum_eq_zero fun t _ => ?_
  have hst : (K.gate cond hcond fallback hfb).stateAt a t.1 t.2.le τ = (K.init a, (a, true)) := by
    unfold HaltingKernel.stateAt HaltingKernel.gate
    change (gateSM K).runState (K.init a, a, !cond a) (takeTranscript t.1 t.2.le τ) = _
    rw [gateSM_runState]; simp [ha]
  rw [hst]
  simp [HaltingKernel.gate]

/-- First-halt output decomposition for zero-wasted-play sequential composition `K₁.comp K₂`. -/
lemma HaltingKernel.exists_output_comp {N₁ N₂ : ℕ} {α β γ : Type}
    [MeasurableSpace α] [MeasurableSpace β] [MeasurableSpace γ]
    (K₁ : HaltingKernel d N₁ α β) (K₂ : HaltingKernel d N₂ β γ)
    (a : α) (τ : Transcript d (N₁ + N₂)) :
    ∃ (τ₁ : Transcript d N₁) (τ₂ : Transcript d N₂),
      (K₁.comp K₂).output a τ = K₂.output (K₁.output a τ₁) τ₂ := by
  obtain ⟨k, hk, _⟩ := K₁.existsUnique_haltEvent a (takeTranscript N₁ (Nat.le_add_right N₁ N₂) τ)
  have hk' : takeTranscript k.1 (by have := k.2; omega) τ ∈ K₁.haltEvent a k.1 := hk
  refine ⟨takeTranscript N₁ (Nat.le_add_right N₁ N₂) τ,
    sliceTranscript k.1 N₂ (by have := k.2; omega) τ, ?_⟩
  rw [HaltingKernel.comp_output_of_haltEvent K₁ K₂ a τ k hk']
  congr 1
  unfold HaltingKernel.output
  have hN₁ : takeTranscript N₁ (Nat.le_add_right N₁ N₂) τ =
      fun i => appendTranscript (takeTranscript k.1 (by have := k.2; omega) τ)
        (sliceTranscript k.1 (N₁ - k.1) (by have := k.2; omega) τ) ⟨i.1, by have := k.2; omega⟩ := by
    funext i; dsimp [appendTranscript, takeTranscript, sliceTranscript]
    split_ifs with h
    · rfl
    · congr 1; ext; dsimp only; omega
  have hrun_eq : ∀ (n₁ n₂ : ℕ) (hnm : n₁ = n₂) (t1 : Transcript d n₁) (t2 : Transcript d n₂),
      (∀ i : Fin n₁, t1 i = t2 ⟨i.1, hnm ▸ i.2⟩) →
      K₁.sm.runState (K₁.init a) t1 = K₁.sm.runState (K₁.init a) t2 := by
    intro n₁ n₂ hnm t1 t2 ht; subst hnm; congr 1; exact funext ht
  rw [hrun_eq N₁ (k.1 + (N₁ - k.1)) (by have := k.2; omega) _ _ (fun i => congrFun hN₁ i),
    K₁.sm.runState_append, K₁.runState_eq_of_isDone hk'.2]

/-- Transfer any predicate on outputs of `K₂` across sequential composition `K₁.comp K₂`. -/
lemma HaltingKernel.output_comp_mem {N₁ N₂ : ℕ} {α β γ : Type}
    [MeasurableSpace α] [MeasurableSpace β] [MeasurableSpace γ]
    {K₁ : HaltingKernel d N₁ α β} {K₂ : HaltingKernel d N₂ β γ}
    {P : γ → Prop} (hP : ∀ b τ₂, P (K₂.output b τ₂))
    (a : α) (τ : Transcript d (N₁ + N₂)) :
    P ((K₁.comp K₂).output a τ) := by
  obtain ⟨τ₁, τ₂, h⟩ := HaltingKernel.exists_output_comp K₁ K₂ a τ
  rw [h]; exact hP _ _

end GatedKernel

/-! ### Part 2: Large-Scale Gaussian 1-Point OGD Stage (`d^{-1/6} < G ≤ 1`) -/

section LargeScaleOGD

variable {d : ℕ}

/-- Smoothing radius `δ = G² / (2·10⁹ √d)` for large-scale 1-point OGD (`d^{-1/6} < G ≤ 1`). -/
noncomputable def ogdDelta (d : ℕ) (G : ℝ) : ℝ :=
  G ^ 2 / (2 * 10 ^ 9 * Real.sqrt (d : ℝ))

/-- Number of OGD steps `T₀ = ⌈10²⁶ d² / G⁶⌉`. -/
noncomputable def ogdSteps (d : ℕ) (G : ℝ) : ℕ :=
  Nat.ceil ((10 : ℝ) ^ (26 : ℕ) * (d : ℝ) ^ 2 / G ^ 6)

/-- OGD step size `η = (√T₀ · 2·10¹¹ d / G²)⁻¹`. -/
noncomputable def ogdEta (d : ℕ) (G : ℝ) : ℝ :=
  1 / (Real.sqrt (ogdSteps d G : ℝ) * (2 * 10 ^ 11 * (d : ℝ) / G ^ 2))

lemma ogdDelta_pos {hd : 1 ≤ d} {G : ℝ} (hG0 : 0 < G) : 0 < ogdDelta d G := by
  have hd0 : (0 : ℝ) < d := Nat.cast_pos.mpr (by omega)
  unfold ogdDelta; positivity

lemma ogdSteps_pos {hd : 1 ≤ d} {G : ℝ} (hG0 : 0 < G) : 0 < ogdSteps d G := by
  have hd0 : (0 : ℝ) < d := Nat.cast_pos.mpr (by omega)
  unfold ogdSteps; exact Nat.ceil_pos.mpr (by positivity)

lemma ogdEta_pos {hd : 1 ≤ d} {G : ℝ} (hG0 : 0 < G) : 0 < ogdEta d G := by
  have hd0 : (0 : ℝ) < d := Nat.cast_pos.mpr (by omega)
  have hT0 : (0 : ℝ) < (ogdSteps d G : ℝ) := Nat.cast_pos.mpr (ogdSteps_pos (hd := hd) hG0)
  unfold ogdEta; positivity

/-- 1-point Gaussian-smoothed gradient estimator on `radExt f G`. -/
noncomputable def ogdGradEst (G δ : ℝ) (x W : EuclideanSpace ℝ (Fin d)) (b : Bool) :
    EuclideanSpace ℝ (Fin d) :=
  ((radScale G (x + δ • W) * (if b then (1 : ℝ) else 0) + radPenalty G (x + δ • W)) / δ) • W

/-- State type for large-scale 1-point OGD: `(k, x_k, xbar_k)`. -/
abbrev OgdState (d : ℕ) := ℕ × EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d)

/-- Single-step Gaussian 1-point OGD state machine on `(k, x_k, xbar_k)`. -/
noncomputable def ogdStepSM (d : ℕ) (G : ℝ) : GaussStepMachine d (OgdState d) where
  act s W := radBallProj 1 (radProj G (s.2.1 + ogdDelta d G • W))
  active _ := True
  upd s W b :=
    let k := s.1
    let x := s.2.1
    let xbar := s.2.2
    let x' := radBallProj (max (1 / 2) (radBase G)) (x - ogdEta d G • ogdGradEst G (ogdDelta d G) x W b)
    let xbar' := ((k : ℝ) / ((k : ℝ) + 1)) • xbar + (1 / ((k : ℝ) + 1)) • x
    (k + 1, x', xbar')
  act_mem s W := by
    simp only [UnitBall, Metric.mem_closedBall, dist_zero_right]
    exact norm_radBallProj_le zero_le_one _
  act_meas := by
    have hX : Measurable (fun p : OgdState d × EuclideanSpace ℝ (Fin d) => p.1.2.1 + ogdDelta d G • p.2) :=
      (measurable_fst.comp (measurable_snd.comp measurable_fst)).add (measurable_snd.const_smul (ogdDelta d G))
    exact (continuous_radBallProj zero_lt_one).measurable.comp (continuous_radProj.measurable.comp hX)
  active_meas := MeasurableSet.univ
  upd_meas := by
    let S := (OgdState d × EuclideanSpace ℝ (Fin d)) × Bool
    have hk : Measurable (fun p : S => p.1.1.1) := measurable_fst.comp (measurable_fst.comp measurable_fst)
    have hx : Measurable (fun p : S => p.1.1.2.1) :=
      measurable_fst.comp (measurable_snd.comp (measurable_fst.comp measurable_fst))
    have hxbar : Measurable (fun p : S => p.1.1.2.2) :=
      measurable_snd.comp (measurable_snd.comp (measurable_fst.comp measurable_fst))
    have hW : Measurable (fun p : S => p.1.2) := measurable_snd.comp measurable_fst
    have hb : Measurable (fun p : S => p.2) := measurable_snd
    have hX : Measurable (fun p : S => p.1.1.2.1 + ogdDelta d G • p.1.2) :=
      hx.add (hW.const_smul (ogdDelta d G))
    have hrad : Measurable (fun p : S => radScale G (p.1.1.2.1 + ogdDelta d G • p.1.2)) :=
      measurable_const.max (hX.norm.div_const (radBase G))
    have hpen : Measurable (fun p : S => radPenalty G (p.1.1.2.1 + ogdDelta d G • p.1.2)) :=
      ((hrad.sub measurable_const).const_mul 2).div_const (radDelta G)
    have hbR : Measurable (fun p : S => if p.2 then (1 : ℝ) else 0) :=
      Measurable.ite (hb (measurableSet_singleton true)) measurable_const measurable_const
    have hg : Measurable (fun p : S => ogdGradEst G (ogdDelta d G) p.1.1.2.1 p.1.2 p.2) := by
      unfold ogdGradEst
      exact (((hrad.mul hbR).add hpen).div_const (ogdDelta d G)).smul hW
    have hx' : Measurable (fun p : S =>
        radBallProj (max (1 / 2) (radBase G)) (p.1.1.2.1 - ogdEta d G • ogdGradEst G (ogdDelta d G) p.1.1.2.1 p.1.2 p.2)) :=
      (continuous_radBallProj (lt_of_lt_of_le (by norm_num : (0 : ℝ) < 1 / 2) (le_max_left _ _))).measurable.comp
        (hx.sub (hg.const_smul (ogdEta d G)))
    have hcoef1 : Measurable (fun p : S => (p.1.1.1 : ℝ) / ((p.1.1.1 : ℝ) + 1)) :=
      (Measurable.of_discrete (f := fun k : ℕ => (k : ℝ) / ((k : ℝ) + 1))).comp hk
    have hcoef2 : Measurable (fun p : S => (1 : ℝ) / ((p.1.1.1 : ℝ) + 1)) :=
      (Measurable.of_discrete (f := fun k : ℕ => (1 : ℝ) / ((k : ℝ) + 1))).comp hk
    have hxbar' : Measurable (fun p : S =>
        ((p.1.1.1 : ℝ) / ((p.1.1.1 : ℝ) + 1)) • p.1.1.2.2 + (1 / ((p.1.1.1 : ℝ) + 1)) • p.1.1.2.1) :=
      (hcoef1.smul hxbar).add (hcoef2.smul hx)
    have hk' : Measurable (fun p : S => p.1.1.1 + 1) := (Measurable.of_discrete (f := fun k : ℕ => k + 1)).comp hk
    exact hk'.prodMk (hx'.prodMk hxbar')

/-- Full large-scale OGD stage halting kernel (`1 * ogdSteps d G` plays). -/
noncomputable def ogdStageKernel (d : ℕ) (G : ℝ) :
    HaltingKernel d (1 * ogdSteps d G) (EuclideanSpace ℝ (Fin d)) (EuclideanSpace ℝ (Fin d)) :=
  ((iterKernel (ogdStepSM d G).toHaltingKernel (ogdSteps d G)).comapIn
    (fun _ : EuclideanSpace ℝ (Fin d) => ((0 : ℕ), (0 : EuclideanSpace ℝ (Fin d)), (0 : EuclideanSpace ℝ (Fin d))))
    measurable_const).mapOut
    (fun st => radBallProj 1 st.2.2)
    ((continuous_radBallProj zero_lt_one).measurable.comp (measurable_snd.comp measurable_snd))

/-- Large-scale Gaussian-smoothed radial extension `F_δ(x) = E_W[radExt f G (x + δ W)]`. -/
private noncomputable def ogdSmoothF (f : EuclideanSpace ℝ (Fin d) → ℝ) (G δ : ℝ)
    (x : EuclideanSpace ℝ (Fin d)) : ℝ :=
  ∫ W, radExt f G (x + δ • W) ∂stdGauss d

/-- Gradient `∇ F_δ(x) = E_W[(radExt f G (x + δ W) / δ) • W]`. -/
private noncomputable def ogdSmoothGrad (f : EuclideanSpace ℝ (Fin d) → ℝ) (G δ : ℝ)
    (x : EuclideanSpace ℝ (Fin d)) : EuclideanSpace ℝ (Fin d) :=
  ∫ W, (radExt f G (x + δ • W) / δ) • W ∂stdGauss d

private lemma ogdSmoothF_properties {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    {G δ : ℝ} (hG0 : 0 < G) (hG1 : G ≤ 1) (hδ : 0 < δ) :
    (∀ x, HasFDerivAt (ogdSmoothF f G δ) (innerSL ℝ (ogdSmoothGrad f G δ x)) x) ∧
    ConvexOn ℝ Set.univ (ogdSmoothF f G δ) ∧
    (∀ x, radExt f G x ≤ ogdSmoothF f G δ x) ∧
    (∀ x, ogdSmoothF f G δ x ≤ radExt f G x + (10 / radDelta G) * δ * Real.sqrt (d : ℝ)) := by
  have hpoly : HasPolyGrowth (fun u : EuclideanSpace ℝ (Fin d) => radExt f G (δ • u)) := by
    refine hasPolyGrowth_of_lipschitz (K := (10 / radDelta G) * δ)
      (mul_nonneg (div_nonneg (by norm_num) (radDelta_pos hG0).le) hδ.le) fun x y => ?_
    calc |radExt f G (δ • x) - radExt f G (δ • y)|
        ≤ (10 / radDelta G) * ‖δ • x - δ • y‖ := radExt_lipschitz hf hG0 hG1 _ _
      _ = (10 / radDelta G) * (δ * ‖x - y‖) := by rw [← smul_sub, norm_smul, Real.norm_eq_abs, abs_of_pos hδ]
      _ = (10 / radDelta G) * δ * ‖x - y‖ := by ring
  have hF_eq : ogdSmoothF f G δ = fun x => gaussSmooth (fun u => radExt f G (δ • u)) (δ⁻¹ • x) :=
    funext fun x => by
      unfold ogdSmoothF gaussSmooth
      refine integral_congr_ae (Filter.Eventually.of_forall fun W => ?_)
      dsimp only
      rw [smul_add, smul_smul, mul_inv_cancel₀ hδ.ne', one_smul]
  have hG_eq : ∀ x, ogdSmoothGrad f G δ x = δ⁻¹ • gaussGrad (fun u => radExt f G (δ • u)) (δ⁻¹ • x) := fun x => by
    unfold ogdSmoothGrad gaussGrad
    rw [← integral_smul]
    refine integral_congr_ae (Filter.Eventually.of_forall fun W => ?_)
    dsimp only
    rw [smul_add, smul_smul δ δ⁻¹, mul_inv_cancel₀ hδ.ne', one_smul, smul_smul, div_eq_inv_mul]
  have hfd : ∀ x, HasFDerivAt (ogdSmoothF f G δ) (innerSL ℝ (ogdSmoothGrad f G δ x)) x := fun x => by
    rw [hF_eq]
    have h1 := hasFDerivAt_gaussSmooth hpoly (δ⁻¹ • x)
    have hlin : HasFDerivAt (fun z : EuclideanSpace ℝ (Fin d) => δ⁻¹ • z)
        (δ⁻¹ • ContinuousLinearMap.id ℝ (EuclideanSpace ℝ (Fin d))) x :=
      (hasFDerivAt_id x).const_smul δ⁻¹
    refine (h1.comp x hlin).congr_fderiv ?_
    ext v; rw [hG_eq x]
    simp only [ContinuousLinearMap.comp_apply, smul_apply, ContinuousLinearMap.id_apply,
      innerSL_apply_apply, real_inner_smul_left, real_inner_smul_right]
  have hconv : ConvexOn ℝ Set.univ (ogdSmoothF f G δ) := by
    have hconv_g : ConvexOn ℝ Set.univ (fun u : EuclideanSpace ℝ (Fin d) => radExt f G (δ • u)) := by
      refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
      simp only [smul_add, smul_comm δ a, smul_comm δ b]
      exact (radExt_convexOn hf hG0 hG1).2 (Set.mem_univ _) (Set.mem_univ _) ha hb hab
    have hsm := gaussSmooth_convexOn hpoly hconv_g
    rw [hF_eq]
    refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
    dsimp only
    rw [smul_add, smul_comm δ⁻¹ a, smul_comm δ⁻¹ b]
    exact hsm.2 (Set.mem_univ _) (Set.mem_univ _) ha hb hab
  have hlo : ∀ x, radExt f G x ≤ ogdSmoothF f G δ x := fun x => by
    have h1 := convex_lip_le_stdGauss_integral (radExt_convexOn hf hG0 hG1)
      (fun u v => radExt_lipschitz hf hG0 hG1 u v) x (δ • (1 : Matrix (Fin d) (Fin d) ℝ))
    have heq : ∫ W, radExt f G (x + matApply (δ • (1 : Matrix (Fin d) (Fin d) ℝ)) W) ∂stdGauss d =
        ogdSmoothF f G δ x := by
      unfold ogdSmoothF
      refine integral_congr_ae (Filter.Eventually.of_forall fun W => ?_)
      dsimp only
      rw [matApply_mat_smul, matApply_one]
    rwa [heq] at h1
  have hhi : ∀ x, ogdSmoothF f G δ x ≤ radExt f G x + (10 / radDelta G) * δ * Real.sqrt (d : ℝ) := fun x => by
    have hlip_pt : ∀ W : EuclideanSpace ℝ (Fin d),
        radExt f G (x + δ • W) ≤ radExt f G x + (10 / radDelta G) * δ * ‖W‖ := fun W => by
      have h1 := radExt_lipschitz hf hG0 hG1 (x + δ • W) x
      rw [add_sub_cancel_left, norm_smul, Real.norm_eq_abs, abs_of_pos hδ] at h1
      linarith [(abs_le.mp h1).2]
    have hn1 : Integrable (fun W : EuclideanSpace ℝ (Fin d) => ‖W‖) (stdGauss d) :=
      (stdGauss_integrable_norm_pow d 1).congr (Filter.Eventually.of_forall fun W => by simp)
    have hcont : Continuous (fun W : EuclideanSpace ℝ (Fin d) => radExt f G (x + δ • W)) := by
      rw [Metric.continuous_iff]; intro u ε hε
      set C := (10 / radDelta G) * δ
      have hC0 : 0 ≤ C := mul_nonneg (div_nonneg (by norm_num) (radDelta_pos hG0).le) hδ.le
      refine ⟨ε / (C + 1), by positivity, fun v hv => ?_⟩
      rw [Real.dist_eq]; rw [dist_eq_norm] at hv
      have h1 := radExt_lipschitz hf hG0 hG1 (x + δ • v) (x + δ • u)
      rw [add_sub_add_left_eq_sub, ← smul_sub, norm_smul, Real.norm_eq_abs, abs_of_pos hδ] at h1
      have h2 : C * ‖v - u‖ < (C + 1) * (ε / (C + 1)) := by nlinarith [norm_nonneg (v - u)]
      rw [mul_div_cancel₀ ε (by positivity)] at h2; dsimp [C] at h2; linarith
    have hint_lhs : Integrable (fun W => radExt f G (x + δ • W)) (stdGauss d) := by
      refine Integrable.mono' ((integrable_const |radExt f G x|).add (hn1.const_mul ((10 / radDelta G) * δ)))
        hcont.aestronglyMeasurable (Filter.Eventually.of_forall fun W => ?_)
      dsimp only [Pi.add_apply]; rw [Real.norm_eq_abs]
      have h1 := radExt_lipschitz hf hG0 hG1 (x + δ • W) x
      rw [add_sub_cancel_left, norm_smul, Real.norm_eq_abs, abs_of_pos hδ] at h1
      have h2 := abs_add_le (radExt f G x) (radExt f G (x + δ • W) - radExt f G x)
      rw [add_sub_cancel] at h2; linarith
    have hmono := integral_mono hint_lhs ((integrable_const (radExt f G x)).add (hn1.const_mul ((10 / radDelta G) * δ))) hlip_pt
    change ogdSmoothF f G δ x ≤
      ∫ W, (radExt f G x + (10 / radDelta G) * δ * ‖W‖) ∂stdGauss d at hmono
    rw [integral_add (integrable_const _) (hn1.const_mul _), integral_const, probReal_univ, one_smul,
      integral_const_mul] at hmono
    have hnorm_le : ∫ W : EuclideanSpace ℝ (Fin d), ‖W‖ ∂stdGauss d ≤ Real.sqrt (d : ℝ) := by
      have hsq := sq_integral_le_integral_sq (P := stdGauss d) (f := fun W : EuclideanSpace ℝ (Fin d) => ‖W‖)
        hn1 (by simpa using stdGauss_integrable_norm_pow d 2)
      rw [stdGauss_integral_norm_sq d] at hsq
      have hnn : 0 ≤ ∫ W : EuclideanSpace ℝ (Fin d), ‖W‖ ∂stdGauss d := integral_nonneg fun _ => norm_nonneg _
      have := Real.sqrt_le_sqrt hsq
      rwa [Real.sqrt_sq hnn] at this
    have hC0 : 0 ≤ (10 / radDelta G) * δ := mul_nonneg (div_nonneg (by norm_num) (radDelta_pos hG0).le) hδ.le
    nlinarith
  exact ⟨hfd, hconv, hlo, hhi⟩

/-- One-step expected Lyapunov drift for large-scale 1-point Gaussian OGD. -/
private lemma ogdStage_1step_drift {hd : 1 ≤ d} {G : ℝ} (hG0 : 0 < G) (hG1 : G ≤ 1)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    {x₀ : EuclideanSpace ℝ (Fin d)} (hx₀_norm : ‖x₀‖ ≤ radBase G)
    (hF_fd : ∀ x, HasFDerivAt (ogdSmoothF f G (ogdDelta d G)) (innerSL ℝ (ogdSmoothGrad f G (ogdDelta d G) x)) x)
    (hF_conv : ConvexOn ℝ Set.univ (ogdSmoothF f G (ogdDelta d G)))
    (hF_lo : ∀ x, radExt f G x ≤ ogdSmoothF f G (ogdDelta d G) x)
    (hS_pres : ∀ k, ∀ st : OgdState d,
      (st.1 = k ∧ ‖st.2.1‖ ≤ radBase G ∧ ‖st.2.2‖ ≤ radBase G) →
      ∀ τ : Transcript d 1,
        let st' := (ogdStepSM d G).toHaltingKernel.output st τ
        st'.1 = k + 1 ∧ ‖st'.2.1‖ ≤ radBase G ∧ ‖st'.2.2‖ ≤ radBase G)
    (hΨ_meas : ∀ k : ℕ, Measurable (fun st : OgdState d =>
      (k : ℝ) * (f st.2.2 - ogdSmoothF f G (ogdDelta d G) x₀) +
        (1 / (2 * ogdEta d G)) * ‖st.2.1 - x₀‖ ^ 2))
    (hΨ_bd : ∀ k : ℕ, ∀ st : OgdState d,
      (st.1 = k ∧ ‖st.2.1‖ ≤ radBase G ∧ ‖st.2.2‖ ≤ radBase G) →
      |(k : ℝ) * (f st.2.2 - ogdSmoothF f G (ogdDelta d G) x₀) +
        (1 / (2 * ogdEta d G)) * ‖st.2.1 - x₀‖ ^ 2| ≤ (k : ℝ) * 3 + 2 / ogdEta d G)
    (k : ℕ) (st : OgdState d)
    (hst : st.1 = k ∧ ‖st.2.1‖ ≤ radBase G ∧ ‖st.2.2‖ ≤ radBase G) :
    let δ := ogdDelta d G
    let η := ogdEta d G
    let M_grad : ℝ := 2 * 10 ^ 11 * (d : ℝ) / G ^ 2
    let Ks := (ogdStepSM d G).toHaltingKernel
    let Ψ : ℕ → OgdState d → ℝ := fun k st =>
      (k : ℝ) * (f st.2.2 - ogdSmoothF f G δ x₀) + (1 / (2 * η)) * ‖st.2.1 - x₀‖ ^ 2
    ∫ τ, Ψ (k + 1) (Ks.output st τ) ∂canMeasure (Ks.toBM st) f ≤ Ψ k st + (η / 2) * M_grad ^ 2 := by
  intro δ η M_grad Ks Ψ
  have hd0 : (0 : ℝ) < d := Nat.cast_pos.mpr (by omega)
  have hδ0 : 0 < δ := ogdDelta_pos (hd := hd) hG0
  have hη0 : 0 < η := ogdEta_pos (hd := hd) hG0
  have hb_half : 1 / 2 ≤ radBase G := radBase_ge_half hG1
  have hb_pos : 0 < radBase G := radBase_pos hG1
  have hb_le1 : radBase G ≤ 1 := (radBase_lt_one hG0).le
  have hmax_rb : max (1 / 2 : ℝ) (radBase G) = radBase G := max_eq_right hb_half
  -- Gradient estimator pointwise bound:
  have hg_pt_bd : ∀ {x W : EuclideanSpace ℝ (Fin d)} (_hx : ‖x‖ ≤ radBase G) (b : Bool),
      ‖ogdGradEst G δ x W b‖ ≤ ((1 + 2 * ‖W‖ / Real.sqrt (d : ℝ)) / δ) * ‖W‖ := fun {x W} hx b => by
    unfold ogdGradEst
    have hsc_le : radScale G (x + δ • W) ≤ 1 + 2 * δ * ‖W‖ := by
      unfold radScale
      refine max_le (by linarith [mul_nonneg (mul_nonneg (by norm_num : (0 : ℝ) ≤ 2) hδ0.le) (norm_nonneg W)]) ?_
      rw [div_le_iff₀ hb_pos]
      have htri : ‖x + δ • W‖ ≤ radBase G + δ * ‖W‖ :=
        le_trans (norm_add_le _ _) (by rw [norm_smul, Real.norm_eq_abs, abs_of_pos hδ0]; linarith)
      have hmul : δ * ‖W‖ ≤ 2 * δ * ‖W‖ * radBase G := by
        nlinarith only [hb_half, mul_nonneg hδ0.le (norm_nonneg W)]
      linarith only [htri, hmul]
    have hpen_le : radPenalty G (x + δ • W) ≤ ‖W‖ / Real.sqrt (d : ℝ) := by
      unfold radPenalty
      have h1 : 2 * (radScale G (x + δ • W) - 1) / radDelta G ≤ 4 * δ * ‖W‖ / radDelta G :=
        div_le_div_of_nonneg_right (by linarith) (radDelta_pos hG0).le
      have h2 : 4 * δ / radDelta G = (2 * (10 : ℝ) ^ (-4 : ℤ)) * G / Real.sqrt (d : ℝ) := by
        dsimp [δ]; unfold ogdDelta radDelta
        have hsq : Real.sqrt (d : ℝ) ≠ 0 := (Real.sqrt_pos.mpr hd0).ne'
        field_simp [hG0.ne', hsq]; ring
      have h3 : (2 * (10 : ℝ) ^ (-4 : ℤ)) * G / Real.sqrt (d : ℝ) ≤ 1 / Real.sqrt (d : ℝ) := by
        refine div_le_div_of_nonneg_right ?_ (Real.sqrt_nonneg _)
        norm_num; linarith
      calc 2 * (radScale G (x + δ • W) - 1) / radDelta G ≤ (4 * δ / radDelta G) * ‖W‖ := by
            linarith [h1, show 4 * δ * ‖W‖ / radDelta G = (4 * δ / radDelta G) * ‖W‖ by ring]
        _ ≤ (1 / Real.sqrt (d : ℝ)) * ‖W‖ := mul_le_mul_of_nonneg_right (by rw [h2]; exact h3) (norm_nonneg W)
        _ = ‖W‖ / Real.sqrt (d : ℝ) := by ring
    have h2δ_le : 2 * δ * ‖W‖ ≤ ‖W‖ / Real.sqrt (d : ℝ) := by
      have h1 : 2 * δ ≤ 1 / Real.sqrt (d : ℝ) := by
        dsimp [δ]; unfold ogdDelta
        rw [show 2 * (G ^ 2 / (2 * 10 ^ 9 * Real.sqrt (d : ℝ))) = G ^ 2 / (10 ^ 9 * Real.sqrt (d : ℝ)) by ring]
        rw [div_le_div_iff₀ (by positivity) (Real.sqrt_pos.mpr hd0)]
        have hG2 : G ^ 2 ≤ 1 := by nlinarith
        nlinarith [Real.sqrt_pos.mpr hd0]
      have := mul_le_mul_of_nonneg_right h1 (norm_nonneg W)
      linarith [show 1 / Real.sqrt (d : ℝ) * ‖W‖ = ‖W‖ / Real.sqrt (d : ℝ) by ring]
    have hnum_nn : 0 ≤ radScale G (x + δ • W) * (if b then (1 : ℝ) else 0) + radPenalty G (x + δ • W) :=
      add_nonneg (mul_nonneg (radScale_pos G _).le (by cases b <;> norm_num)) (radPenalty_nonneg hG0 _)
    have hnum_le : radScale G (x + δ • W) * (if b then (1 : ℝ) else 0) + radPenalty G (x + δ • W) ≤
        1 + 2 * ‖W‖ / Real.sqrt (d : ℝ) := by
      have hb1 : (if b then (1 : ℝ) else 0) ≤ 1 := by cases b <;> norm_num
      have hsc_b : radScale G (x + δ • W) * (if b then (1 : ℝ) else 0) ≤ radScale G (x + δ • W) :=
        mul_le_of_le_one_right (radScale_pos G _).le hb1
      have h2w : 2 * ‖W‖ / Real.sqrt (d : ℝ) = ‖W‖ / Real.sqrt (d : ℝ) + ‖W‖ / Real.sqrt (d : ℝ) := by ring
      linarith
    rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (div_nonneg hnum_nn hδ0.le)]
    exact mul_le_mul_of_nonneg_right (div_le_div_of_nonneg_right hnum_le hδ0.le) (norm_nonneg W)
  set x := st.2.1; set xbar := st.2.2
  have hx_ball : ‖x‖ ≤ radBase G := hst.2.1
  have hxbar_ball : ‖xbar‖ ≤ radBase G := hst.2.2
  have hx_ub : x ∈ UnitBall d := by simp only [UnitBall, Metric.mem_closedBall, dist_zero_right]; exact le_trans hx_ball hb_le1
  have hxbar_ub : xbar ∈ UnitBall d := by simp only [UnitBall, Metric.mem_closedBall, dist_zero_right]; exact le_trans hxbar_ball hb_le1
  let g_step : EuclideanSpace ℝ (Fin d) → Bool → ℝ := fun W b =>
    (k : ℝ) * (f xbar - ogdSmoothF f G δ x₀) + (ogdSmoothF f G δ x - ogdSmoothF f G δ x₀) +
      (1 / (2 * η)) * ‖x - x₀‖ ^ 2 - inner ℝ (ogdGradEst G δ x W b) (x - x₀) +
      (η / 2) * ‖ogdGradEst G δ x W b‖ ^ 2
  have hpt : ∀ τ : Transcript d 1, Ψ (k + 1) (Ks.output st τ) ≤ g_step ((τ 0).1.1 0) (τ 0).2 := fun τ => by
    have hout := (ogdStepSM d G).toHaltingKernel_output_active (s := st) trivial τ
    change Ks.output st τ = (ogdStepSM d G).upd st ((τ 0).1.1 0) (τ 0).2 at hout
    rw [hout]; dsimp only [Ψ, ogdStepSM, g_step]
    rw [hst.1]
    have hk1 : (0 : ℝ) < (k : ℝ) + 1 := by positivity
    have hconv_bar := hf.2.1.2 hxbar_ub hx_ub
      (show (0 : ℝ) ≤ (k : ℝ) / ((k : ℝ) + 1) by positivity)
      (show (0 : ℝ) ≤ (1 : ℝ) / ((k : ℝ) + 1) by positivity)
      (by field_simp [hk1.ne'])
    simp only [smul_eq_mul] at hconv_bar
    have hbar_mul : ((k : ℝ) + 1) * f (((k : ℝ) / ((k : ℝ) + 1)) • xbar + (1 / ((k : ℝ) + 1)) • x) ≤
        (k : ℝ) * f xbar + f x := by
      have h1 := mul_le_mul_of_nonneg_left hconv_bar hk1.le
      have h2 : ((k : ℝ) + 1) * ((k : ℝ) / ((k : ℝ) + 1) * f xbar + 1 / ((k : ℝ) + 1) * f x) =
          (k : ℝ) * f xbar + f x := by field_simp [hk1.ne']
      linarith
    have hfx_le_F : f x ≤ ogdSmoothF f G δ x := by
      have hsc : radScale G x = 1 := by unfold radScale; exact max_eq_left ((div_le_one hb_pos).mpr hx_ball)
      have hrad : radExt f G x = f x := by unfold radExt radProj radPenalty; rw [hsc]; simp
      rw [← hrad]; exact hF_lo x
    have hne := radBallProj_nonexp hb_pos hx₀_norm (x - η • ogdGradEst G δ x ((τ 0).1.1 0) (τ 0).2)
    rw [hmax_rb]
    have hsq_ne : ‖radBallProj (radBase G) (x - η • ogdGradEst G δ x ((τ 0).1.1 0) (τ 0).2) - x₀‖ ^ 2 ≤
        ‖x - η • ogdGradEst G δ x ((τ 0).1.1 0) (τ 0).2 - x₀‖ ^ 2 :=
      pow_le_pow_left₀ (norm_nonneg _) hne 2
    have hexp : ‖x - η • ogdGradEst G δ x ((τ 0).1.1 0) (τ 0).2 - x₀‖ ^ 2 =
        ‖x - x₀‖ ^ 2 - 2 * η * inner ℝ (ogdGradEst G δ x ((τ 0).1.1 0) (τ 0).2) (x - x₀) +
          η ^ 2 * ‖ogdGradEst G δ x ((τ 0).1.1 0) (τ 0).2‖ ^ 2 := by
      rw [show x - η • ogdGradEst G δ x ((τ 0).1.1 0) (τ 0).2 - x₀ =
          (x - x₀) - η • ogdGradEst G δ x ((τ 0).1.1 0) (τ 0).2 by abel,
        norm_sub_sq_real, norm_smul, Real.norm_eq_abs, abs_of_pos hη0, mul_pow,
        real_inner_smul_right, real_inner_comm (x - x₀)]
      ring
    have hmul_ne := mul_le_mul_of_nonneg_left (le_trans hsq_ne hexp.le) (by positivity : (0 : ℝ) ≤ 1 / (2 * η))
    have halg : (1 / (2 * η)) * (‖x - x₀‖ ^ 2 - 2 * η * inner ℝ (ogdGradEst G δ x ((τ 0).1.1 0) (τ 0).2) (x - x₀) +
        η ^ 2 * ‖ogdGradEst G δ x ((τ 0).1.1 0) (τ 0).2‖ ^ 2) =
        (1 / (2 * η)) * ‖x - x₀‖ ^ 2 - inner ℝ (ogdGradEst G δ x ((τ 0).1.1 0) (τ 0).2) (x - x₀) +
        (η / 2) * ‖ogdGradEst G δ x ((τ 0).1.1 0) (τ 0).2‖ ^ 2 := by field_simp [hη0.ne']
    push_cast
    linarith
  have hg_meas : Measurable (fun p : EuclideanSpace ℝ (Fin d) × Bool => ogdGradEst G δ x p.1 p.2) := by
    unfold ogdGradEst
    have hX : Measurable (fun p : EuclideanSpace ℝ (Fin d) × Bool => x + δ • p.1) :=
      measurable_const.add (measurable_fst.const_smul δ)
    have hrad : Measurable (fun p : EuclideanSpace ℝ (Fin d) × Bool => radScale G (x + δ • p.1)) :=
      measurable_const.max (hX.norm.div_const (radBase G))
    have hpen : Measurable (fun p : EuclideanSpace ℝ (Fin d) × Bool => radPenalty G (x + δ • p.1)) :=
      ((hrad.sub measurable_const).const_mul 2).div_const (radDelta G)
    have hbR : Measurable (fun p : EuclideanSpace ℝ (Fin d) × Bool => if p.2 then (1 : ℝ) else 0) :=
      Measurable.ite (measurable_snd (measurableSet_singleton true)) measurable_const measurable_const
    exact (((hrad.mul hbR).add hpen).div_const δ).smul measurable_fst
  have hg_step_m : Measurable (Function.uncurry g_step) := by
    have hin_m : Measurable (fun p : EuclideanSpace ℝ (Fin d) × Bool => inner ℝ (ogdGradEst G δ x p.1 p.2) (x - x₀)) := by
      have heq : (fun p : EuclideanSpace ℝ (Fin d) × Bool => inner ℝ (ogdGradEst G δ x p.1 p.2) (x - x₀)) =
          fun p => (innerSL ℝ (x - x₀)) (ogdGradEst G δ x p.1 p.2) :=
        funext fun p => by rw [innerSL_apply_apply, real_inner_comm]
      rw [heq]; exact (innerSL ℝ (x - x₀)).continuous.measurable.comp hg_meas
    exact (measurable_const.sub hin_m).add ((hg_meas.norm.pow_const 2).const_mul (η / 2))
  have hg_step_m_b : ∀ b : Bool, Measurable (fun W : EuclideanSpace ℝ (Fin d) => g_step W b) := fun b => by
    have hgb : Measurable (fun W : EuclideanSpace ℝ (Fin d) => ogdGradEst G δ x W b) := by
      unfold ogdGradEst
      have hX : Measurable (fun W : EuclideanSpace ℝ (Fin d) => x + δ • W) :=
        measurable_const.add (measurable_id.const_smul δ)
      have hrad : Measurable (fun W : EuclideanSpace ℝ (Fin d) => radScale G (x + δ • W)) :=
        measurable_const.max (hX.norm.div_const (radBase G))
      have hpen : Measurable (fun W : EuclideanSpace ℝ (Fin d) => radPenalty G (x + δ • W)) :=
        ((hrad.sub measurable_const).const_mul 2).div_const (radDelta G)
      exact (((hrad.mul measurable_const).add hpen).div_const δ).smul measurable_id
    have hin_b : Measurable (fun W : EuclideanSpace ℝ (Fin d) => inner ℝ (ogdGradEst G δ x W b) (x - x₀)) := by
      have heq : (fun W : EuclideanSpace ℝ (Fin d) => inner ℝ (ogdGradEst G δ x W b) (x - x₀)) =
          fun W => (innerSL ℝ (x - x₀)) (ogdGradEst G δ x W b) :=
        funext fun W => by rw [innerSL_apply_apply, real_inner_comm]
      rw [heq]; exact (innerSL ℝ (x - x₀)).continuous.measurable.comp hgb
    exact (measurable_const.sub hin_b).add ((hgb.norm.pow_const 2).const_mul (η / 2))
  have hnorm_g_sq_le : ∀ W b, ‖ogdGradEst G δ x W b‖ ^ 2 ≤ (2 / δ ^ 2) * ‖W‖ ^ 2 + (8 / ((d : ℝ) * δ ^ 2)) * ‖W‖ ^ 4 := fun W b => by
    have h1 := pow_le_pow_left₀ (norm_nonneg _) (hg_pt_bd (W := W) hx_ball b) 2
    have h2 : (1 + 2 * ‖W‖ / Real.sqrt (d : ℝ)) ^ 2 ≤ 2 + 8 * ‖W‖ ^ 2 / (d : ℝ) := by
      set s := 2 * ‖W‖ / Real.sqrt (d : ℝ)
      have hsq : s ^ 2 = 4 * ‖W‖ ^ 2 / (d : ℝ) := by
        dsimp [s]; rw [div_pow, mul_pow, Real.sq_sqrt hd0.le]; ring
      have h2a : (1 + s) ^ 2 ≤ 2 + 2 * s ^ 2 := by nlinarith only [sq_nonneg (1 - s)]
      rw [hsq] at h2a
      linarith only [h2a, show 2 * (4 * ‖W‖ ^ 2 / (d : ℝ)) = 8 * ‖W‖ ^ 2 / (d : ℝ) by ring]
    have h3 : (((1 + 2 * ‖W‖ / Real.sqrt (d : ℝ)) / δ) * ‖W‖) ^ 2 =
        (1 + 2 * ‖W‖ / Real.sqrt (d : ℝ)) ^ 2 * (‖W‖ ^ 2 / δ ^ 2) := by ring
    rw [h3] at h1
    have h4 := mul_le_mul_of_nonneg_right h2 (by positivity : 0 ≤ ‖W‖ ^ 2 / δ ^ 2)
    have h5 : (2 + 8 * ‖W‖ ^ 2 / (d : ℝ)) * (‖W‖ ^ 2 / δ ^ 2) =
        (2 / δ ^ 2) * ‖W‖ ^ 2 + (8 / ((d : ℝ) * δ ^ 2)) * ‖W‖ ^ 4 := by field_simp [hd0.ne', hδ0.ne']
    exact le_trans h1 (le_trans h4 h5.le)
  have hg_step_intW : Integrable (fun W : EuclideanSpace ℝ (Fin d) => |g_step W true| + |g_step W false|) (stdGauss d) := by
    set C0 : ℝ := |(k : ℝ) * (f xbar - ogdSmoothF f G δ x₀) + (ogdSmoothF f G δ x - ogdSmoothF f G δ x₀) +
      (1 / (2 * η)) * ‖x - x₀‖ ^ 2| + 1
    have hdom : Integrable (fun W : EuclideanSpace ℝ (Fin d) =>
        2 * C0 + (2 * (1 + η / 2) * (2 / δ ^ 2)) * ‖W‖ ^ 2 + (2 * (1 + η / 2) * (8 / ((d : ℝ) * δ ^ 2))) * ‖W‖ ^ 4) (stdGauss d) :=
      ((integrable_const _).add ((stdGauss_integrable_norm_pow d 2).const_mul _)).add
        ((stdGauss_integrable_norm_pow d 4).const_mul _)
    have hm : Measurable (fun W : EuclideanSpace ℝ (Fin d) => |g_step W true| + |g_step W false|) :=
      (continuous_abs.measurable.comp (hg_step_m_b true)).add
        (continuous_abs.measurable.comp (hg_step_m_b false))
    refine hdom.mono' hm.aestronglyMeasurable (Filter.Eventually.of_forall fun W => ?_)
    have hxx0 : ‖x - x₀‖ ≤ 2 := le_trans (norm_sub_le _ _) (by linarith [hx_ball, hx₀_norm])
    have hone : ∀ b : Bool, |g_step W b| ≤
        C0 + (1 + η / 2) * ((2 / δ ^ 2) * ‖W‖ ^ 2 + (8 / ((d : ℝ) * δ ^ 2)) * ‖W‖ ^ 4) := fun b => by
      dsimp only [g_step]
      have hin : |inner ℝ (ogdGradEst G δ x W b) (x - x₀)| ≤ 1 + ‖ogdGradEst G δ x W b‖ ^ 2 := by
        have hcs := abs_real_inner_le_norm (ogdGradEst G δ x W b) (x - x₀)
        have h2 : ‖ogdGradEst G δ x W b‖ * ‖x - x₀‖ ≤ ‖ogdGradEst G δ x W b‖ * 2 :=
          mul_le_mul_of_nonneg_left hxx0 (norm_nonneg _)
        nlinarith only [hcs, h2, sq_nonneg (‖ogdGradEst G δ x W b‖ - 1)]
      have htri1 := abs_add_le
        ((k : ℝ) * (f xbar - ogdSmoothF f G δ x₀) + (ogdSmoothF f G δ x - ogdSmoothF f G δ x₀) +
          (1 / (2 * η)) * ‖x - x₀‖ ^ 2 - inner ℝ (ogdGradEst G δ x W b) (x - x₀))
        ((η / 2) * ‖ogdGradEst G δ x W b‖ ^ 2)
      have htri2 := abs_sub
        ((k : ℝ) * (f xbar - ogdSmoothF f G δ x₀) + (ogdSmoothF f G δ x - ogdSmoothF f G δ x₀) +
          (1 / (2 * η)) * ‖x - x₀‖ ^ 2)
        (inner ℝ (ogdGradEst G δ x W b) (x - x₀))
      have habs_sq : |(η / 2) * ‖ogdGradEst G δ x W b‖ ^ 2| = (η / 2) * ‖ogdGradEst G δ x W b‖ ^ 2 :=
        abs_of_nonneg (by positivity)
      have hnsq := hnorm_g_sq_le W b
      nlinarith only [htri1, htri2, hin, habs_sq, hnsq, hη0]
    rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
    linarith [hone true, hone false]
  have : IsProbabilityMeasure (canMeasure (Ks.toBM st) f) := isProbabilityMeasure_canMeasure _ hf
  have hΨ_int : Integrable (fun τ => Ψ (k + 1) (Ks.output st τ)) (canMeasure (Ks.toBM st) f) :=
    Integrable.of_bound ((hΨ_meas (k + 1)).comp (Ks.measurable_output_at st)).aestronglyMeasurable
      (((k + 1 : ℕ) : ℝ) * 3 + 2 / η) (Filter.Eventually.of_forall fun τ => by
        rw [Real.norm_eq_abs]; exact hΨ_bd (k + 1) _ (hS_pres k st hst τ))
  have hg_step_int_can : Integrable (fun τ : Transcript d 1 => g_step ((τ 0).1.1 0) (τ 0).2) (canMeasure (Ks.toBM st) f) := by
    have harg : Measurable (fun τ : Transcript d 1 => ((τ 0).1.1 0, (τ 0).2)) :=
      ((measurable_pi_apply (0 : ℕ)).comp (measurable_fst.comp (measurable_fst.comp (measurable_pi_apply (0 : Fin 1))))).prodMk
        (measurable_snd.comp (measurable_pi_apply (0 : Fin 1)))
    have hdom_can : Integrable (fun τ : Transcript d 1 => |g_step ((τ 0).1.1 0) true| + |g_step ((τ 0).1.1 0) false|)
        (canMeasure (Ks.toBM st) f) := by
      have hm_dom : Measurable (fun τ : Transcript d 1 => |g_step ((τ 0).1.1 0) true| + |g_step ((τ 0).1.1 0) false|) :=
        ((continuous_abs.measurable.comp (hg_step_m_b true)).add
          (continuous_abs.measurable.comp (hg_step_m_b false))).comp
          ((measurable_pi_apply (0 : ℕ)).comp (measurable_fst.comp (measurable_fst.comp (measurable_pi_apply (0 : Fin 1)))))
      refine ⟨hm_dom.aestronglyMeasurable, ?_⟩
      rw [hasFiniteIntegral_iff_ofReal (Filter.Eventually.of_forall fun _ => by positivity)]
      have hmp_g := measurePreserving_stepCoin_gauss0 d
      have hdom_c : Integrable (fun c : StepCoin d => |g_step (c.1 0) true| + |g_step (c.1 0) false|) (stepCoinLaw d) :=
        (MeasureTheory.integrable_map_measure (μ := stepCoinLaw d) (f := fun c : StepCoin d => c.1 0)
          (g := fun W => |g_step W true| + |g_step W false|)
          (by rw [hmp_g.map_eq]; exact hg_step_intW.aestronglyMeasurable) hmp_g.measurable.aemeasurable).mp
          (by rwa [hmp_g.map_eq])
      let e : Transcript d 1 ≃ᵐ StepCoin d × Bool := MeasurableEquiv.piUnique (fun _ : Fin 1 => StepCoin d × Bool)
      have he_mp : MeasurePreserving e (baseMeasure d 1) ((stepCoinLaw d).prod (Measure.count : Measure Bool)) :=
        MeasureTheory.measurePreserving_piUnique (fun _ : Fin 1 => (stepCoinLaw d).prod (Measure.count : Measure Bool))
      have hbase_dom : Integrable (fun τ : Transcript d 1 => |g_step ((τ 0).1.1 0) true| + |g_step ((τ 0).1.1 0) false|)
          (baseMeasure d 1) :=
        (he_mp.integrable_comp_emb e.measurableEmbedding (g := fun p : StepCoin d × Bool =>
          |g_step (p.1.1 0) true| + |g_step (p.1.1 0) false|)).mpr (hdom_c.comp_fst Measure.count)
      have hle_base : ∫⁻ τ, ENNReal.ofReal (|g_step ((τ 0).1.1 0) true| + |g_step ((τ 0).1.1 0) false|)
          ∂canMeasure (Ks.toBM st) f ≤
          ∫⁻ τ, ENNReal.ofReal (|g_step ((τ 0).1.1 0) true| + |g_step ((τ 0).1.1 0) false|) ∂baseMeasure d 1 := by
        unfold canMeasure
        rw [MeasureTheory.lintegral_withDensity_eq_lintegral_mul _
          (canDensity_measurable (Ks.toBM st) hf).ennreal_ofReal hm_dom.ennreal_ofReal]
        refine MeasureTheory.lintegral_mono fun τ => ?_
        have h1 : ENNReal.ofReal (canDensity (Ks.toBM st) f τ) ≤ 1 := by
          rw [← ENNReal.ofReal_one]; exact ENNReal.ofReal_le_ofReal (canDensity_le_one (Ks.toBM st) hf τ)
        calc ENNReal.ofReal (canDensity (Ks.toBM st) f τ) * _ ≤ 1 * _ := mul_le_mul_of_nonneg_right h1 bot_le
          _ = _ := one_mul _
      have hfin_base := hbase_dom.2
      rw [hasFiniteIntegral_iff_ofReal (Filter.Eventually.of_forall fun _ => by positivity)] at hfin_base
      exact lt_of_le_of_lt hle_base hfin_base
    refine hdom_can.mono' (hg_step_m.comp harg).aestronglyMeasurable
      (Filter.Eventually.of_forall fun τ => ?_)
    rw [Real.norm_eq_abs]; cases (τ 0).2
    · linarith [abs_nonneg (g_step ((τ 0).1.1 0) true)]
    · linarith [abs_nonneg (g_step ((τ 0).1.1 0) false)]
  have hmono := integral_mono hΨ_int hg_step_int_can hpt
  rw [(ogdStepSM d G).toHaltingKernel_integral_of_integrable st hf hg_step_m hg_step_intW] at hmono
  have hact_eq : ∀ W, (ogdStepSM d G).act st W = radProj G (x + δ • W) := fun W => by
    change radBallProj 1 (radProj G (x + δ • W)) = radProj G (x + δ • W)
    unfold radBallProj
    have hmem : ‖radProj G (x + δ • W)‖ ≤ 1 := by
      simpa [UnitBall, Metric.mem_closedBall, dist_zero_right] using radProj_mem_unitBall hG0 hG1 (x + δ • W)
    simp only [hmem, ↓reduceIte]
  have hpt_W : ∀ W : EuclideanSpace ℝ (Fin d),
      f ((ogdStepSM d G).act st W) * g_step W true + (1 - f ((ogdStepSM d G).act st W)) * g_step W false ≤
      ((k : ℝ) * (f xbar - ogdSmoothF f G δ x₀) + (ogdSmoothF f G δ x - ogdSmoothF f G δ x₀) +
        (1 / (2 * η)) * ‖x - x₀‖ ^ 2) -
      inner ℝ ((radExt f G (x + δ • W) / δ) • W) (x - x₀) +
      (η / 2) * ((2 / δ ^ 2) * ‖W‖ ^ 2 + (8 / ((d : ℝ) * δ ^ 2)) * ‖W‖ ^ 4) := fun W => by
    rw [hact_eq W]; dsimp only [g_step]
    have hfb := hf.2.2 _ (radProj_mem_unitBall hG0 hG1 (x + δ • W))
    have hcomb_g : f (radProj G (x + δ • W)) * inner ℝ (ogdGradEst G δ x W true) (x - x₀) +
        (1 - f (radProj G (x + δ • W))) * inner ℝ (ogdGradEst G δ x W false) (x - x₀) =
        inner ℝ ((radExt f G (x + δ • W) / δ) • W) (x - x₀) := by
      unfold ogdGradEst radExt
      simp only [↓reduceIte, Bool.false_eq_true, mul_one, mul_zero, zero_add, real_inner_smul_left]
      ring
    have hsq_mix : f (radProj G (x + δ • W)) * ((η / 2) * ‖ogdGradEst G δ x W true‖ ^ 2) +
        (1 - f (radProj G (x + δ • W))) * ((η / 2) * ‖ogdGradEst G δ x W false‖ ^ 2) ≤
        (η / 2) * ((2 / δ ^ 2) * ‖W‖ ^ 2 + (8 / ((d : ℝ) * δ ^ 2)) * ‖W‖ ^ 4) := by
      have ht := mul_le_mul_of_nonneg_left (hnorm_g_sq_le W true) (by positivity : 0 ≤ η / 2)
      have hf' := mul_le_mul_of_nonneg_left (hnorm_g_sq_le W false) (by positivity : 0 ≤ η / 2)
      nlinarith only [hfb.1, hfb.2, ht, hf']
    linarith
  have hint_L : Integrable (fun W : EuclideanSpace ℝ (Fin d) =>
      f ((ogdStepSM d G).act st W) * g_step W true + (1 - f ((ogdStepSM d G).act st W)) * g_step W false) (stdGauss d) := by
    have hm : Measurable (fun W : EuclideanSpace ℝ (Fin d) =>
        f ((ogdStepSM d G).act st W) * g_step W true + (1 - f ((ogdStepSM d G).act st W)) * g_step W false) :=
      ((hf.1.comp ((ogdStepSM d G).act_meas.comp (measurable_const.prodMk measurable_id))).mul (hg_step_m_b true)).add
        ((measurable_const.sub (hf.1.comp ((ogdStepSM d G).act_meas.comp (measurable_const.prodMk measurable_id)))).mul
          (hg_step_m_b false))
    refine hg_step_intW.mono' hm.aestronglyMeasurable (Filter.Eventually.of_forall fun W => ?_)
    have hfb := hf.2.2 _ ((ogdStepSM d G).act_mem st W)
    rw [Real.norm_eq_abs]
    have h1 := abs_add_le (f ((ogdStepSM d G).act st W) * g_step W true)
      ((1 - f ((ogdStepSM d G).act st W)) * g_step W false)
    have h1m : 0 ≤ 1 - f ((ogdStepSM d G).act st W) := by linarith [hfb.2]
    rw [abs_mul, abs_mul, abs_of_nonneg hfb.1, abs_of_nonneg h1m] at h1
    nlinarith only [h1, hfb.1, hfb.2, abs_nonneg (g_step W true), abs_nonneg (g_step W false)]
  have hint_grad : Integrable (fun W : EuclideanSpace ℝ (Fin d) => (radExt f G (x + δ • W) / δ) • W) (stdGauss d) := by
    have hcont_g : Continuous (fun W : EuclideanSpace ℝ (Fin d) => (radExt f G (x + δ • W) / δ) • W) := by
      have hcr : Continuous (fun W : EuclideanSpace ℝ (Fin d) => radExt f G (x + δ • W)) := by
        rw [Metric.continuous_iff]; intro u ε hε
        set C := (10 / radDelta G) * δ
        have hC0 : 0 ≤ C := mul_nonneg (div_nonneg (by norm_num) (radDelta_pos hG0).le) hδ0.le
        refine ⟨ε / (C + 1), by positivity, fun v hv => ?_⟩
        rw [Real.dist_eq]; rw [dist_eq_norm] at hv
        have h1 := radExt_lipschitz hf hG0 hG1 (x + δ • v) (x + δ • u)
        rw [add_sub_add_left_eq_sub, ← smul_sub, norm_smul, Real.norm_eq_abs, abs_of_pos hδ0] at h1
        have h2 : C * ‖v - u‖ < (C + 1) * (ε / (C + 1)) := by nlinarith only [norm_nonneg (v - u), hC0, hv, hε]
        rw [mul_div_cancel₀ ε (by positivity)] at h2; dsimp [C] at h2; linarith
      exact (hcr.div_const δ).smul continuous_id
    have hn1 : Integrable (fun W : EuclideanSpace ℝ (Fin d) => ‖W‖) (stdGauss d) :=
      (stdGauss_integrable_norm_pow d 1).congr (Filter.Eventually.of_forall fun W => by simp)
    refine ((hn1.const_mul (|radExt f G x| / δ)).add
      ((stdGauss_integrable_norm_pow d 2).const_mul (10 / radDelta G))).mono' hcont_g.aestronglyMeasurable
      (Filter.Eventually.of_forall fun W => ?_)
    rw [norm_smul, Real.norm_eq_abs, abs_div, abs_of_pos hδ0]
    have h1 := radExt_lipschitz hf hG0 hG1 (x + δ • W) x
    rw [add_sub_cancel_left, norm_smul, Real.norm_eq_abs, abs_of_pos hδ0] at h1
    have h2 := abs_add_le (radExt f G x) (radExt f G (x + δ • W) - radExt f G x)
    rw [add_sub_cancel] at h2
    have h3 : |radExt f G (x + δ • W)| / δ * ‖W‖ ≤ (|radExt f G x| / δ) * ‖W‖ + (10 / radDelta G) * ‖W‖ ^ 2 := by
      have h4 := div_le_div_of_nonneg_right (by linarith : |radExt f G (x + δ • W)| ≤ |radExt f G x| + 10 / radDelta G * (δ * ‖W‖)) hδ0.le
      have h5 : (|radExt f G x| + 10 / radDelta G * (δ * ‖W‖)) / δ = |radExt f G x| / δ + (10 / radDelta G) * ‖W‖ := by
        field_simp [hδ0.ne']
      have h6 := mul_le_mul_of_nonneg_right (h5 ▸ h4) (norm_nonneg W)
      linarith [show (|radExt f G x| / δ + 10 / radDelta G * ‖W‖) * ‖W‖ = |radExt f G x| / δ * ‖W‖ + 10 / radDelta G * ‖W‖ ^ 2 by ring]
    dsimp only [Pi.add_apply]; exact h3
  have hint_in : Integrable (fun W : EuclideanSpace ℝ (Fin d) =>
      inner ℝ ((radExt f G (x + δ • W) / δ) • W) (x - x₀)) (stdGauss d) := by
    have hcomm : (fun W => inner ℝ ((radExt f G (x + δ • W) / δ) • W) (x - x₀)) =
        fun W => (innerSL ℝ (x - x₀)) ((radExt f G (x + δ • W) / δ) • W) :=
      funext fun W => by rw [innerSL_apply_apply, real_inner_comm]
    rw [hcomm]; exact (innerSL ℝ (x - x₀)).integrable_comp hint_grad
  have hint_var : Integrable (fun W : EuclideanSpace ℝ (Fin d) =>
      (η / 2) * ((2 / δ ^ 2) * ‖W‖ ^ 2 + (8 / ((d : ℝ) * δ ^ 2)) * ‖W‖ ^ 4)) (stdGauss d) :=
    (((stdGauss_integrable_norm_pow d 2).const_mul _).add ((stdGauss_integrable_norm_pow d 4).const_mul _)).const_mul _
  have hint_sub : Integrable (fun W : EuclideanSpace ℝ (Fin d) =>
      ((k : ℝ) * (f xbar - ogdSmoothF f G δ x₀) + (ogdSmoothF f G δ x - ogdSmoothF f G δ x₀) +
        (1 / (2 * η)) * ‖x - x₀‖ ^ 2) -
        inner ℝ ((radExt f G (x + δ • W) / δ) • W) (x - x₀)) (stdGauss d) :=
    (integrable_const _).sub hint_in
  have hmono2 := integral_mono hint_L (hint_sub.add hint_var) hpt_W
  change ∫ W, _ ∂stdGauss d ≤
    ∫ W, (((k : ℝ) * (f xbar - ogdSmoothF f G δ x₀) + (ogdSmoothF f G δ x - ogdSmoothF f G δ x₀) +
      (1 / (2 * η)) * ‖x - x₀‖ ^ 2) -
      inner ℝ ((radExt f G (x + δ • W) / δ) • W) (x - x₀) +
      (η / 2) * ((2 / δ ^ 2) * ‖W‖ ^ 2 + (8 / ((d : ℝ) * δ ^ 2)) * ‖W‖ ^ 4)) ∂stdGauss d at hmono2
  rw [integral_add hint_sub hint_var,
    integral_sub (integrable_const _) hint_in, integral_const, probReal_univ, one_smul] at hmono2
  have hin_eq : ∫ W, inner ℝ ((radExt f G (x + δ • W) / δ) • W) (x - x₀) ∂stdGauss d =
      inner ℝ (ogdSmoothGrad f G δ x) (x - x₀) := by
    have h1 := ContinuousLinearMap.integral_comp_comm (innerSL ℝ (x - x₀)) hint_grad
    simp only [innerSL_apply_apply] at h1
    have h2 : (fun W => inner ℝ (x - x₀) ((radExt f G (x + δ • W) / δ) • W)) =
        fun W => inner ℝ ((radExt f G (x + δ • W) / δ) • W) (x - x₀) :=
      funext fun W => real_inner_comm _ _
    rw [h2] at h1; rw [h1, real_inner_comm]; rfl
  have hsubg : ogdSmoothF f G δ x - ogdSmoothF f G δ x₀ ≤ inner ℝ (ogdSmoothGrad f G δ x) (x - x₀) := by
    have h1 := convex_hasFDerivAt_subgrad hF_conv hF_fd x x₀
    rw [show x₀ - x = -(x - x₀) by abel, inner_neg_right] at h1; linarith
  have hvar_le : ∫ W, (η / 2) * ((2 / δ ^ 2) * ‖W‖ ^ 2 + (8 / ((d : ℝ) * δ ^ 2)) * ‖W‖ ^ 4) ∂stdGauss d ≤
      (η / 2) * M_grad ^ 2 := by
    rw [integral_const_mul, integral_add ((stdGauss_integrable_norm_pow d 2).const_mul _)
      ((stdGauss_integrable_norm_pow d 4).const_mul _), integral_const_mul, integral_const_mul,
      stdGauss_integral_norm_sq d]
    refine mul_le_mul_of_nonneg_left ?_ (by positivity)
    have h4 := stdGauss_integral_norm_pow4_le d
    have h802 : (2 / δ ^ 2) * (d : ℝ) + (8 / ((d : ℝ) * δ ^ 2)) * (100 * (d : ℝ) ^ 2) = 802 * (d : ℝ) / δ ^ 2 := by
      field_simp [hd0.ne', hδ0.ne']; ring
    have h802_M : 802 * (d : ℝ) / δ ^ 2 ≤ M_grad ^ 2 := by
      have hsq : Real.sqrt (d : ℝ) ^ 2 = (d : ℝ) := Real.sq_sqrt hd0.le
      have h_eq : 802 * (d : ℝ) / δ ^ 2 = 3208 * (10 : ℝ) ^ (18 : ℕ) * (d : ℝ) ^ 2 / G ^ 4 := by
        dsimp [δ]; unfold ogdDelta
        rw [div_pow, mul_pow, hsq]
        field_simp [hG0.ne']; ring
      have hM_eq : M_grad ^ 2 = 4 * (10 : ℝ) ^ (22 : ℕ) * (d : ℝ) ^ 2 / G ^ 4 := by
        dsimp [M_grad]; ring
      rw [h_eq, hM_eq]
      refine div_le_div_of_nonneg_right ?_ (by positivity)
      have : (0 : ℝ) ≤ (d : ℝ) ^ 2 := sq_nonneg _
      nlinarith only [this, show (3208 : ℝ) * 10 ^ (18 : ℕ) ≤ 4 * 10 ^ (22 : ℕ) by norm_num]
    have hmul4 := mul_le_mul_of_nonneg_left h4 (by positivity : 0 ≤ 8 / ((d : ℝ) * δ ^ 2))
    linarith
  rw [hin_eq] at hmono2
  dsimp only [Ψ]
  linarith

/-- **Large-Scale 1-Point OGD Stage Specification (`d^{-1/6} < G ≤ 1`)**:
Achieves `E[f(out) - f_*] ≤ G / 10`, `P(f(out) - f_* > G / 2) ≤ 1 / 3`, and
`E[activeCost] ≤ 2·10²⁶ · d^{17/6} / G` with ZERO logarithmic factors! -/
theorem ogdStageKernel_spec {hd : 1 ≤ d} {G : ℝ} (hG0 : 0 < G) (hG1 : G ≤ 1)
    (hG_large : (d : ℝ) ^ (-(1 / 6 : ℝ)) < G)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    (c : EuclideanSpace ℝ (Fin d)) :
    let K := ogdStageKernel d G
    let μ := canMeasure (K.toBM c) f
    (∀ τ, K.output c τ ∈ UnitBall d) ∧
    (∫ τ, (f (K.output c τ) - ⨅ x : UnitBall d, f x.1) ∂μ ≤ G / 10) ∧
    ((μ {τ | G / 2 < f (K.output c τ) - ⨅ x : UnitBall d, f x.1}).toReal ≤ 1 / 3) ∧
    (∫ τ, K.activeCost c f τ ∂μ ≤ 2 * (10 : ℝ) ^ (26 : ℕ) * (d : ℝ) ^ ((17 : ℝ) / 6) / G) := by
  intro K μ
  have hd0 : (0 : ℝ) < d := Nat.cast_pos.mpr (by omega)
  have hd1 : (1 : ℝ) ≤ (d : ℝ) := Nat.one_le_cast.mpr hd
  have hδ0 : 0 < ogdDelta d G := ogdDelta_pos (hd := hd) hG0
  have hT0_nat : 0 < ogdSteps d G := ogdSteps_pos (hd := hd) hG0
  have hT0 : (0 : ℝ) < (ogdSteps d G : ℝ) := Nat.cast_pos.mpr hT0_nat
  have hη0 : 0 < ogdEta d G := ogdEta_pos (hd := hd) hG0
  have hb_half : 1 / 2 ≤ radBase G := radBase_ge_half hG1
  have hb_pos : 0 < radBase G := radBase_pos hG1
  have hb_le1 : radBase G ≤ 1 := (radBase_lt_one hG0).le
  have hmax_rb : max (1 / 2 : ℝ) (radBase G) = radBase G := max_eq_right hb_half
  let δ := ogdDelta d G
  let T₀ := ogdSteps d G
  let η := ogdEta d G
  let M_grad : ℝ := 2 * 10 ^ 11 * (d : ℝ) / G ^ 2
  have hM0 : 0 < M_grad := by dsimp [M_grad]; positivity
  -- Obtain minimizer `x₀ ∈ closedBall 0 (radBase G)` attaining `radMin f G`:
  obtain ⟨x₀, hx₀_ball, hx₀_min⟩ := radMin_attained hf hG0 hG1
  have hx₀_norm : ‖x₀‖ ≤ radBase G := by simpa [Metric.mem_closedBall, dist_zero_right] using hx₀_ball
  have ⟨hF_fd, hF_conv, hF_lo, hF_hi⟩ := ogdSmoothF_properties hf hG0 hG1 hδ0
  have hbdd : BddBelow (Set.range fun x : UnitBall d => f x.1) :=
    ⟨0, by rintro _ ⟨x, rfl⟩; exact (hf.2.2 x.1 x.2).1⟩
  have hinf0 : 0 ≤ ⨅ x : UnitBall d, f x.1 := Real.iInf_nonneg fun x => (hf.2.2 x.1 x.2).1
  have hinf1 : ⨅ x : UnitBall d, f x.1 ≤ 1 :=
    le_trans (ciInf_le hbdd ⟨0, zero_mem_unitBall⟩) (hf.2.2 0 zero_mem_unitBall).2
  have hF_x0_le : ogdSmoothF f G δ x₀ ≤ (⨅ x : UnitBall d, f x.1) + G / 1000 := by
    have hrad_x0 : radExt f G x₀ = radMin f G := by
      have hsc : radScale G x₀ = 1 := by unfold radScale; exact max_eq_left ((div_le_one hb_pos).mpr hx₀_norm)
      unfold radExt radProj radPenalty; rw [hsc]; simp [hx₀_min]
    have hbias : (10 / radDelta G) * δ * Real.sqrt (d : ℝ) = G / 2000 := by
      dsimp [δ]; unfold ogdDelta radDelta
      have hsq : Real.sqrt (d : ℝ) ≠ 0 := (Real.sqrt_pos.mpr hd0).ne'
      field_simp [hG0.ne', hsq]; ring
    have hrad_gap := (radMin_bounds hf hG0 hG1).2.2
    have h1 := hF_hi x₀
    rw [hrad_x0, hbias] at h1
    unfold radDelta at hrad_gap; linarith
  -- (1) Output always lies in `UnitBall d`:
  have hout_mem : ∀ τ, K.output c τ ∈ UnitBall d := fun τ => by
    change (ogdStageKernel d G).output c τ ∈ UnitBall d
    unfold ogdStageKernel
    rw [HaltingKernel.output_mapOut]
    simp only [UnitBall, Metric.mem_closedBall, dist_zero_right]
    exact norm_radBallProj_le zero_le_one _
  -- (2) Expected output cost `≤ G / 10` via recursive running-average Lyapunov potential `Ψ`:
  let Ks := (ogdStepSM d G).toHaltingKernel
  let S_ogd : ℕ → Set (OgdState d) := fun k => {st | st.1 = k ∧ ‖st.2.1‖ ≤ radBase G ∧ ‖st.2.2‖ ≤ radBase G}
  have hS0 : ((0 : ℕ), (0 : EuclideanSpace ℝ (Fin d)), (0 : EuclideanSpace ℝ (Fin d))) ∈ S_ogd 0 :=
    ⟨rfl, by rw [norm_zero]; exact hb_pos.le, by rw [norm_zero]; exact hb_pos.le⟩
  have hS_pres : ∀ k, ∀ st ∈ S_ogd k, ∀ τ : Transcript d 1, Ks.output st τ ∈ S_ogd (k + 1) := fun k st hst τ => by
    have hout := (ogdStepSM d G).toHaltingKernel_output_active (s := st) trivial τ
    change Ks.output st τ = (ogdStepSM d G).upd st ((τ 0).1.1 0) (τ 0).2 at hout
    rw [hout]; dsimp only [ogdStepSM]
    refine ⟨by have := hst.1; omega, ?_, ?_⟩
    · rw [hmax_rb]; exact norm_radBallProj_le hb_pos.le _
    · have hk1 : (0 : ℝ) < (st.1 : ℝ) + 1 := by positivity
      calc ‖((st.1 : ℝ) / ((st.1 : ℝ) + 1)) • st.2.2 + (1 / ((st.1 : ℝ) + 1)) • st.2.1‖
          ≤ ‖((st.1 : ℝ) / ((st.1 : ℝ) + 1)) • st.2.2‖ + ‖(1 / ((st.1 : ℝ) + 1)) • st.2.1‖ := norm_add_le _ _
        _ = ((st.1 : ℝ) / ((st.1 : ℝ) + 1)) * ‖st.2.2‖ + (1 / ((st.1 : ℝ) + 1)) * ‖st.2.1‖ := by
            rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs,
              abs_of_nonneg (by positivity), abs_of_nonneg (by positivity)]
        _ ≤ ((st.1 : ℝ) / ((st.1 : ℝ) + 1)) * radBase G + (1 / ((st.1 : ℝ) + 1)) * radBase G :=
            add_le_add (mul_le_mul_of_nonneg_left hst.2.2 (by positivity))
              (mul_le_mul_of_nonneg_left hst.2.1 (by positivity))
        _ = radBase G := by field_simp [hk1.ne']
  -- Lyapunov potential `Ψ k st := (k : ℝ) * (f st.2.2 - ogdSmoothF f G δ x₀) + (1 / (2 * η)) * ‖st.2.1 - x₀‖²`:
  let Ψ : ℕ → OgdState d → ℝ := fun k st =>
    (k : ℝ) * (f st.2.2 - ogdSmoothF f G δ x₀) + (1 / (2 * η)) * ‖st.2.1 - x₀‖ ^ 2
  have hΨ_meas : ∀ k, Measurable (Ψ k) := fun k =>
    ((hf.1.comp (measurable_snd.comp measurable_snd)).sub measurable_const).const_mul (k : ℝ) |>.add
      ((((measurable_fst.comp measurable_snd).sub measurable_const).norm.pow_const 2).const_mul (1 / (2 * η)))
  have hΨ_bd : ∀ k, ∀ st ∈ S_ogd k, |Ψ k st| ≤ (k : ℝ) * 3 + (2 / η) := fun k st hst => by
    have hfb := hf.2.2 st.2.2 (by simp only [UnitBall, Metric.mem_closedBall, dist_zero_right]; exact le_trans hst.2.2 hb_le1)
    have hF_lo0 : 0 ≤ ogdSmoothF f G δ x₀ := by
      have hrad0 : 0 ≤ radExt f G x₀ := by
        unfold radExt
        exact add_nonneg (mul_nonneg (radScale_pos G _).le (hf.2.2 _ (radProj_mem_unitBall hG0 hG1 _)).1) (radPenalty_nonneg hG0 _)
      linarith [hF_lo x₀]
    have hF_hi2 : ogdSmoothF f G δ x₀ ≤ 2 := by linarith [hF_x0_le]
    have hxn : ‖st.2.1 - x₀‖ ≤ 2 := le_trans (norm_sub_le _ _) (by linarith [hst.2.1, hx₀_norm])
    have hxsq : ‖st.2.1 - x₀‖ ^ 2 ≤ 4 := by nlinarith [norm_nonneg (st.2.1 - x₀)]
    dsimp only [Ψ]
    have ht1 : |(k : ℝ) * (f st.2.2 - ogdSmoothF f G δ x₀)| ≤ (k : ℝ) * 3 := by
      rw [abs_mul, abs_of_nonneg (Nat.cast_nonneg k)]
      refine mul_le_mul_of_nonneg_left ?_ (Nat.cast_nonneg k)
      rw [abs_le]; constructor <;> linarith
    have ht2 : |(1 / (2 * η)) * ‖st.2.1 - x₀‖ ^ 2| ≤ 2 / η := by
      rw [abs_of_nonneg (by positivity)]
      calc (1 / (2 * η)) * ‖st.2.1 - x₀‖ ^ 2 ≤ (1 / (2 * η)) * 4 := mul_le_mul_of_nonneg_left hxsq (by positivity)
        _ = 2 / η := by ring
    exact le_trans (abs_add_le _ _) (add_le_add ht1 ht2)
  -- 1-step conditional drift via extracted lemma:
  have h1step : ∀ k, ∀ st ∈ S_ogd k,
      ∫ τ, Ψ (k + 1) (Ks.output st τ) ∂canMeasure (Ks.toBM st) f ≤ Ψ k st + (η / 2) * M_grad ^ 2 :=
    fun k st hst => ogdStage_1step_drift (hd := hd) hG0 hG1 hf hx₀_norm hF_fd hF_conv hF_lo hS_pres hΨ_meas hΨ_bd k st hst
  -- Telescoping induction on `m` steps of `iterKernel Ks m`:
  have htele : ∀ m : ℕ,
      ∫ τ, Ψ m ((iterKernel Ks m).output (0, 0, 0) τ) ∂canMeasure ((iterKernel Ks m).toBM (0, 0, 0)) f ≤
        Ψ 0 (0, 0, 0) + (m : ℝ) * ((η / 2) * M_grad ^ 2) := by
    intro m; induction m with
    | zero =>
        have : IsProbabilityMeasure (canMeasure ((iterKernel Ks 0).toBM (0, 0, 0)) f) :=
          isProbabilityMeasure_canMeasure _ hf
        have h0 : ∀ τ : Transcript d 0, (iterKernel Ks 0).output (0, 0, 0) τ = (0, 0, 0) := fun _ => rfl
        simp_rw [h0]; simp
    | succ m ih =>
        have hcomp := HaltingKernel.integral_comp_out (iterKernel Ks m) Ks (0, 0, 0) hf
          (Φ := fun st => min (((m + 1 : ℕ) : ℝ) * 3 + 2 / η) (max (-(((m + 1 : ℕ) : ℝ) * 3 + 2 / η)) (Ψ (m + 1) st)))
          (measurable_const.min (measurable_const.max (hΨ_meas (m + 1))))
          (C := ((m + 1 : ℕ) : ℝ) * 3 + 2 / η)
          (fun st => by
            rw [abs_le]; constructor
            · exact le_min (by linarith [show (0 : ℝ) ≤ ((m + 1 : ℕ) : ℝ) * 3 + 2 / η by positivity]) (le_max_left _ _)
            · exact min_le_left _ _)
        have hcl_L : ∀ τ, min (((m + 1 : ℕ) : ℝ) * 3 + 2 / η)
              (max (-(((m + 1 : ℕ) : ℝ) * 3 + 2 / η)) (Ψ (m + 1) (((iterKernel Ks m).comp Ks).output (0, 0, 0) τ))) =
            Ψ (m + 1) (((iterKernel Ks m).comp Ks).output (0, 0, 0) τ) := fun τ => by
          have hmem : (((iterKernel Ks m).comp Ks).output (0, 0, 0) τ) ∈ S_ogd (m + 1) :=
            iterKernel_preserves_indexed Ks S_ogd hS_pres (m + 1) (0, 0, 0) hS0 τ
          have ⟨hlo', hhi'⟩ := abs_le.mp (hΨ_bd (m + 1) _ hmem)
          rw [max_eq_right hlo', min_eq_right hhi']
        simp_rw [hcl_L] at hcomp
        change ∫ τ, Ψ (m + 1) (((iterKernel Ks m).comp Ks).output (0, 0, 0) τ)
            ∂canMeasure (((iterKernel Ks m).comp Ks).toBM (0, 0, 0)) f ≤ _
        rw [hcomp]
        have hinner : ∀ τ₁, ∫ τ₂, min (((m + 1 : ℕ) : ℝ) * 3 + 2 / η)
              (max (-(((m + 1 : ℕ) : ℝ) * 3 + 2 / η)) (Ψ (m + 1) (Ks.output ((iterKernel Ks m).output (0, 0, 0) τ₁) τ₂)))
              ∂canMeasure (Ks.toBM ((iterKernel Ks m).output (0, 0, 0) τ₁)) f ≤
            Ψ m ((iterKernel Ks m).output (0, 0, 0) τ₁) + (η / 2) * M_grad ^ 2 := fun τ₁ => by
          have hst_m := iterKernel_preserves_indexed Ks S_ogd hS_pres m (0, 0, 0) hS0 τ₁
          have hcl_R : ∀ τ₂, min (((m + 1 : ℕ) : ℝ) * 3 + 2 / η)
                (max (-(((m + 1 : ℕ) : ℝ) * 3 + 2 / η)) (Ψ (m + 1) (Ks.output ((iterKernel Ks m).output (0, 0, 0) τ₁) τ₂))) =
              Ψ (m + 1) (Ks.output ((iterKernel Ks m).output (0, 0, 0) τ₁) τ₂) := fun τ₂ => by
            have ⟨hlo', hhi'⟩ := abs_le.mp (hΨ_bd (m + 1) _ (hS_pres m _ hst_m τ₂))
            rw [max_eq_right hlo', min_eq_right hhi']
          simp_rw [hcl_R]
          exact h1step m _ hst_m
        have : IsProbabilityMeasure (canMeasure ((iterKernel Ks m).toBM (0, 0, 0)) f) :=
          isProbabilityMeasure_canMeasure _ hf
        have hLHS_int : Integrable (fun τ₁ => ∫ τ₂, min (((m + 1 : ℕ) : ℝ) * 3 + 2 / η)
              (max (-(((m + 1 : ℕ) : ℝ) * 3 + 2 / η)) (Ψ (m + 1) (Ks.output ((iterKernel Ks m).output (0, 0, 0) τ₁) τ₂)))
              ∂canMeasure (Ks.toBM ((iterKernel Ks m).output (0, 0, 0) τ₁)) f)
            (canMeasure ((iterKernel Ks m).toBM (0, 0, 0)) f) := by
          have hm_ex : Measurable (fun st => ∫ τ₂, min (((m + 1 : ℕ) : ℝ) * 3 + 2 / η)
              (max (-(((m + 1 : ℕ) : ℝ) * 3 + 2 / η)) (Ψ (m + 1) (Ks.output st τ₂))) ∂canMeasure (Ks.toBM st) f) :=
            Ks.measurable_expected_fn hf (fun p => min (((m + 1 : ℕ) : ℝ) * 3 + 2 / η)
              (max (-(((m + 1 : ℕ) : ℝ) * 3 + 2 / η)) (Ψ (m + 1) p.2)))
              (measurable_const.min (measurable_const.max ((hΨ_meas (m + 1)).comp measurable_snd)))
          refine Integrable.of_bound (hm_ex.comp ((iterKernel Ks m).measurable_output_at (0, 0, 0))).aestronglyMeasurable
            (((m + 1 : ℕ) : ℝ) * 3 + 2 / η) (Filter.Eventually.of_forall fun τ₁ => ?_)
          have : IsProbabilityMeasure (canMeasure (Ks.toBM ((iterKernel Ks m).output (0, 0, 0) τ₁)) f) :=
            isProbabilityMeasure_canMeasure _ hf
          rw [Real.norm_eq_abs]
          calc |∫ τ₂, _ ∂_| ≤ ∫ τ₂, |_| ∂_ := abs_integral_le_integral_abs
            _ ≤ ∫ _τ₂, (((m + 1 : ℕ) : ℝ) * 3 + 2 / η) ∂_ := integral_mono_of_nonneg
                  (Filter.Eventually.of_forall fun _ => abs_nonneg _) (integrable_const _)
                  (Filter.Eventually.of_forall fun _ => by
                    rw [abs_le]
                    exact ⟨le_min (by linarith [show (0 : ℝ) ≤ ((m + 1 : ℕ) : ℝ) * 3 + 2 / η by positivity]) (le_max_left _ _),
                      min_le_left _ _⟩)
            _ = _ := by simp
        have hΨm_int : Integrable (fun τ₁ => Ψ m ((iterKernel Ks m).output (0, 0, 0) τ₁))
            (canMeasure ((iterKernel Ks m).toBM (0, 0, 0)) f) :=
          Integrable.of_bound ((hΨ_meas m).comp ((iterKernel Ks m).measurable_output_at _)).aestronglyMeasurable
            ((m : ℝ) * 3 + 2 / η) (Filter.Eventually.of_forall fun τ₁ => by
              rw [Real.norm_eq_abs]; exact hΨ_bd m _ (iterKernel_preserves_indexed Ks S_ogd hS_pres m (0, 0, 0) hS0 τ₁))
        have hmono_m := integral_mono hLHS_int (hΨm_int.add (integrable_const _)) hinner
        dsimp only [Pi.add_apply] at hmono_m
        rw [integral_add hΨm_int (integrable_const _), integral_const, probReal_univ, one_smul] at hmono_m
        have hdist : (((m + 1 : ℕ) : ℝ)) * ((η / 2) * M_grad ^ 2) =
            (m : ℝ) * ((η / 2) * M_grad ^ 2) + (η / 2) * M_grad ^ 2 := by push_cast; ring
        exact le_trans hmono_m (le_trans (add_le_add ih le_rfl) (by linarith only [hdist]))
  have htele_T0 := htele T₀
  have hΨ0_le : Ψ 0 (0, 0, 0) ≤ 1 / (2 * η) := by
    dsimp only [Ψ]; simp only [Nat.cast_zero, zero_mul, zero_add, zero_sub, norm_neg]
    have hx0_sq : ‖x₀‖ ^ 2 ≤ 1 := by nlinarith [norm_nonneg x₀, hx₀_norm, hb_le1]
    calc (1 / (2 * η)) * ‖x₀‖ ^ 2 ≤ (1 / (2 * η)) * 1 := mul_le_mul_of_nonneg_left hx0_sq (by positivity)
      _ = 1 / (2 * η) := mul_one _
  have hη_bal : 1 / (2 * η) + (T₀ : ℝ) * ((η / 2) * M_grad ^ 2) = M_grad * Real.sqrt (T₀ : ℝ) := by
    have hsq_pos : 0 < Real.sqrt (T₀ : ℝ) := Real.sqrt_pos.mpr hT0
    have hsq2 : Real.sqrt (T₀ : ℝ) ^ 2 = (T₀ : ℝ) := Real.sq_sqrt hT0.le
    have hη_eq : η = 1 / (Real.sqrt (T₀ : ℝ) * M_grad) := rfl
    rw [hη_eq]
    field_simp [hsq_pos.ne', hM0.ne']
    nlinarith [hsq2]
  have hM_div_sq : M_grad / Real.sqrt (T₀ : ℝ) ≤ 0.02 * G := by
    have hT_ge : (10 : ℝ) ^ (26 : ℕ) * (d : ℝ) ^ 2 / G ^ 6 ≤ (T₀ : ℝ) := Nat.le_ceil _
    have hsq_ge : (10 : ℝ) ^ (13 : ℕ) * (d : ℝ) / G ^ 3 ≤ Real.sqrt (T₀ : ℝ) := by
      have h1 := Real.sqrt_le_sqrt hT_ge
      have heq : (10 : ℝ) ^ (26 : ℕ) * (d : ℝ) ^ 2 / G ^ 6 = ((10 : ℝ) ^ (13 : ℕ) * (d : ℝ) / G ^ 3) ^ 2 := by ring
      rw [heq, Real.sqrt_sq (by positivity)] at h1; exact h1
    rw [div_le_iff₀ (Real.sqrt_pos.mpr hT0)]
    have hprod : 0.02 * G * ((10 : ℝ) ^ (13 : ℕ) * (d : ℝ) / G ^ 3) = M_grad := by
      dsimp [M_grad]; field_simp [hG0.ne']; norm_num
    calc M_grad = 0.02 * G * ((10 : ℝ) ^ (13 : ℕ) * (d : ℝ) / G ^ 3) := hprod.symm
      _ ≤ 0.02 * G * Real.sqrt (T₀ : ℝ) := mul_le_mul_of_nonneg_left hsq_ge (by positivity)
  have htoBM_K : K.toBM c = (iterKernel Ks T₀).toBM (0, 0, 0) := by
    change (ogdStageKernel d G).toBM c = _
    unfold ogdStageKernel; rw [HaltingKernel.toBM_mapOut, HaltingKernel.toBM_comapIn]
  have hout_K : ∀ τ, K.output c τ = ((iterKernel Ks T₀).output (0, 0, 0) τ).2.2 := fun τ => by
    change (ogdStageKernel d G).output c τ = _
    unfold ogdStageKernel; rw [HaltingKernel.output_mapOut, HaltingKernel.output_comapIn]
    have hmem := iterKernel_preserves_indexed Ks S_ogd hS_pres T₀ (0, 0, 0) hS0 τ
    change radBallProj 1 ((iterKernel Ks T₀).output (0, 0, 0) τ).2.2 = _
    unfold radBallProj; simp only [le_trans hmem.2.2 hb_le1, ↓reduceIte]
  have hout_cost : ∫ τ, (f (K.output c τ) - ⨅ x : UnitBall d, f x.1) ∂μ ≤ G / 10 := by
    have : IsProbabilityMeasure μ := isProbabilityMeasure_canMeasure _ hf
    have hμ_eq : μ = canMeasure ((iterKernel Ks T₀).toBM (0, 0, 0)) f := by
      change canMeasure (K.toBM c) f = _; rw [htoBM_K]
    rw [hμ_eq]
    have : IsProbabilityMeasure (canMeasure ((iterKernel Ks T₀).toBM (0, 0, 0)) f) :=
      isProbabilityMeasure_canMeasure _ hf
    simp_rw [hout_K]
    have hpt_f : ∀ τ, (T₀ : ℝ) * (f ((iterKernel Ks T₀).output (0, 0, 0) τ).2.2 - ogdSmoothF f G δ x₀) ≤
        Ψ T₀ ((iterKernel Ks T₀).output (0, 0, 0) τ) := fun τ => by
      dsimp only [Ψ]; linarith [mul_nonneg (by positivity : (0 : ℝ) ≤ 1 / (2 * η)) (sq_nonneg ‖((iterKernel Ks T₀).output (0, 0, 0) τ).2.1 - x₀‖)]
    have h_f_int : Integrable (fun τ => f ((iterKernel Ks T₀).output (0, 0, 0) τ).2.2 - ogdSmoothF f G δ x₀)
        (canMeasure ((iterKernel Ks T₀).toBM (0, 0, 0)) f) := by
      have hm : Measurable (fun τ => f ((iterKernel Ks T₀).output (0, 0, 0) τ).2.2 - ogdSmoothF f G δ x₀) :=
        (hf.1.comp ((measurable_snd.comp measurable_snd).comp ((iterKernel Ks T₀).measurable_output_at _))).sub measurable_const
      refine Integrable.of_bound hm.aestronglyMeasurable 3 (Filter.Eventually.of_forall fun τ => ?_)
      have hmem := iterKernel_preserves_indexed Ks S_ogd hS_pres T₀ (0, 0, 0) hS0 τ
      have hfb := hf.2.2 _ (by simp only [UnitBall, Metric.mem_closedBall, dist_zero_right]; exact le_trans hmem.2.2 hb_le1)
      have hF_lo0 : 0 ≤ ogdSmoothF f G δ x₀ := by
        have hrad0 : 0 ≤ radExt f G x₀ := by
          unfold radExt
          exact add_nonneg (mul_nonneg (radScale_pos G _).le (hf.2.2 _ (radProj_mem_unitBall hG0 hG1 _)).1) (radPenalty_nonneg hG0 _)
        linarith [hF_lo x₀]
      rw [Real.norm_eq_abs, abs_le]; constructor <;> linarith [hF_x0_le]
    have hΨ_T0_int : Integrable (fun τ => Ψ T₀ ((iterKernel Ks T₀).output (0, 0, 0) τ))
        (canMeasure ((iterKernel Ks T₀).toBM (0, 0, 0)) f) :=
      Integrable.of_bound ((hΨ_meas T₀).comp ((iterKernel Ks T₀).measurable_output_at _)).aestronglyMeasurable
        ((T₀ : ℝ) * 3 + 2 / η) (Filter.Eventually.of_forall fun τ => by
          rw [Real.norm_eq_abs]; exact hΨ_bd T₀ _ (iterKernel_preserves_indexed Ks S_ogd hS_pres T₀ (0, 0, 0) hS0 τ))
    have h1 := integral_mono (h_f_int.const_mul (T₀ : ℝ)) hΨ_T0_int hpt_f
    rw [integral_const_mul] at h1
    have h2 : ∫ τ, (f ((iterKernel Ks T₀).output (0, 0, 0) τ).2.2 - ogdSmoothF f G δ x₀)
        ∂canMeasure ((iterKernel Ks T₀).toBM (0, 0, 0)) f ≤ M_grad / Real.sqrt (T₀ : ℝ) := by
      have hle : (T₀ : ℝ) * ∫ τ, (f ((iterKernel Ks T₀).output (0, 0, 0) τ).2.2 - ogdSmoothF f G δ x₀)
          ∂canMeasure ((iterKernel Ks T₀).toBM (0, 0, 0)) f ≤ M_grad * Real.sqrt (T₀ : ℝ) := by linarith
      have hdiv := (le_div_iff₀' hT0).mpr hle
      have heq : M_grad * Real.sqrt (T₀ : ℝ) / (T₀ : ℝ) = M_grad / Real.sqrt (T₀ : ℝ) := by
        have hsq_pos := Real.sqrt_pos.mpr hT0
        have hsq2 : Real.sqrt (T₀ : ℝ) * Real.sqrt (T₀ : ℝ) = (T₀ : ℝ) := Real.mul_self_sqrt hT0.le
        rw [div_eq_div_iff hT0.ne' hsq_pos.ne']
        calc M_grad * Real.sqrt (T₀ : ℝ) * Real.sqrt (T₀ : ℝ) = M_grad * (Real.sqrt (T₀ : ℝ) * Real.sqrt (T₀ : ℝ)) := by ring
          _ = M_grad * (T₀ : ℝ) := by rw [hsq2]
      rwa [heq] at hdiv
    have hshift : ∫ τ, (f ((iterKernel Ks T₀).output (0, 0, 0) τ).2.2 - ⨅ x : UnitBall d, f x.1)
          ∂canMeasure ((iterKernel Ks T₀).toBM (0, 0, 0)) f =
        (∫ τ, (f ((iterKernel Ks T₀).output (0, 0, 0) τ).2.2 - ogdSmoothF f G δ x₀)
          ∂canMeasure ((iterKernel Ks T₀).toBM (0, 0, 0)) f) +
        (ogdSmoothF f G δ x₀ - ⨅ x : UnitBall d, f x.1) := by
      have hrew : (fun τ => f ((iterKernel Ks T₀).output (0, 0, 0) τ).2.2 - ⨅ x : UnitBall d, f x.1) =
          fun τ => (f ((iterKernel Ks T₀).output (0, 0, 0) τ).2.2 - ogdSmoothF f G δ x₀) +
            (ogdSmoothF f G δ x₀ - ⨅ x : UnitBall d, f x.1) := funext fun _ => by ring
      rw [hrew, integral_add h_f_int (integrable_const _), integral_const, probReal_univ, one_smul]
    rw [hshift]; linarith [h2, hM_div_sq, hF_x0_le]
  -- (3) Markov tail bound `P(f(out) - f_* > G / 2) ≤ (G / 10) / (G / 2) = 1 / 5 ≤ 1 / 3`:
  have hmarkov : (μ {τ | G / 2 < f (K.output c τ) - ⨅ x : UnitBall d, f x.1}).toReal ≤ 1 / 3 := by
    have : IsProbabilityMeasure μ := isProbabilityMeasure_canMeasure _ hf
    have hnn : ∀ τ, 0 ≤ f (K.output c τ) - ⨅ x : UnitBall d, f x.1 := fun τ =>
      sub_nonneg.mpr (ciInf_le hbdd ⟨K.output c τ, hout_mem τ⟩)
    have hint_c : Integrable (fun τ => f (K.output c τ) - ⨅ x : UnitBall d, f x.1) μ :=
      Integrable.of_bound ((hf.1.comp (K.measurable_output_at c)).sub measurable_const).aestronglyMeasurable 2
        (Filter.Eventually.of_forall fun τ => by
          have hfb := hf.2.2 _ (hout_mem τ)
          rw [Real.norm_eq_abs, abs_of_nonneg (hnn τ)]; linarith)
    have hmk := mul_meas_ge_le_integral_of_nonneg (Filter.Eventually.of_forall hnn) hint_c (G / 2)
    have hsub : {τ | G / 2 < f (K.output c τ) - ⨅ x : UnitBall d, f x.1} ⊆
        {τ | G / 2 ≤ f (K.output c τ) - ⨅ x : UnitBall d, f x.1} := fun τ h =>
      le_of_lt (show G / 2 < f (K.output c τ) - ⨅ x : UnitBall d, f x.1 from h)
    have hle := ENNReal.toReal_mono (measure_ne_top μ _) (measure_mono hsub)
    have hmul : (G / 2) * (μ {τ | G / 2 < f (K.output c τ) - ⨅ x : UnitBall d, f x.1}).toReal ≤ G / 10 := by
      have h1 := mul_le_mul_of_nonneg_left hle (by positivity : (0 : ℝ) ≤ G / 2)
      exact le_trans h1 (le_trans hmk hout_cost)
    nlinarith
  -- (4) Active cost `≤ T₀ ≤ 2 * 10²⁶ * d^{17/6} / G` (using `G > d^{-1/6}` => `G^{-5} < d^{5/6}`)!
  have hcost : ∫ τ, K.activeCost c f τ ∂μ ≤ 2 * (10 : ℝ) ^ (26 : ℕ) * (d : ℝ) ^ ((17 : ℝ) / 6) / G := by
    have : IsProbabilityMeasure μ := isProbabilityMeasure_canMeasure _ hf
    have hbud_le : (T₀ : ℝ) ≤ 2 * (10 : ℝ) ^ (26 : ℕ) * (d : ℝ) ^ 2 / G ^ 6 := by
      have h1 : (T₀ : ℝ) ≤ (10 : ℝ) ^ (26 : ℕ) * (d : ℝ) ^ 2 / G ^ 6 + 1 :=
        (Nat.ceil_lt_add_one (by positivity)).le
      have hge1 : 1 ≤ (10 : ℝ) ^ (26 : ℕ) * (d : ℝ) ^ 2 / G ^ 6 := by
        rw [one_le_div (by positivity)]
        have hG6 : G ^ 6 ≤ 1 := pow_le_one₀ hG0.le hG1
        have hd2 : (1 : ℝ) ≤ (d : ℝ) ^ 2 := by nlinarith only [hd1]
        have h10 : (1 : ℝ) ≤ (10 : ℝ) ^ (26 : ℕ) := by norm_num
        nlinarith only [hG6, hd2, h10]
      linarith only [h1, hge1, show 2 * (10 : ℝ) ^ (26 : ℕ) * (d : ℝ) ^ 2 / G ^ 6 =
        (10 : ℝ) ^ (26 : ℕ) * (d : ℝ) ^ 2 / G ^ 6 + (10 : ℝ) ^ (26 : ℕ) * (d : ℝ) ^ 2 / G ^ 6 by ring]
    have hG5 : (d : ℝ) ^ 2 / G ^ 6 ≤ (d : ℝ) ^ ((17 : ℝ) / 6) / G := by
      have hinv : G⁻¹ ≤ (d : ℝ) ^ ((1 / 6 : ℝ)) := by
        have h1 : (d : ℝ) ^ (-(1 / 6 : ℝ)) = ((d : ℝ) ^ ((1 / 6 : ℝ)))⁻¹ := Real.rpow_neg hd0.le (1 / 6)
        rw [h1] at hG_large
        exact (inv_le_comm₀ (Real.rpow_pos_of_pos hd0 _) hG0).mp hG_large.le
      have h5 : (G⁻¹) ^ 5 ≤ ((d : ℝ) ^ ((1 / 6 : ℝ))) ^ 5 := pow_le_pow_left₀ (by positivity) hinv 5
      have hrp5 : ((d : ℝ) ^ ((1 / 6 : ℝ))) ^ 5 = (d : ℝ) ^ ((5 : ℝ) / 6) := by
        rw [← Real.rpow_natCast, ← Real.rpow_mul hd0.le]; norm_num
      rw [hrp5] at h5
      have hmul := mul_le_mul_of_nonneg_left h5 (div_nonneg (sq_nonneg (d : ℝ)) hG0.le)
      have hL : (d : ℝ) ^ 2 / G * (G⁻¹) ^ 5 = (d : ℝ) ^ 2 / G ^ 6 := by field_simp [hG0.ne']
      have hR : (d : ℝ) ^ 2 / G * (d : ℝ) ^ ((5 : ℝ) / 6) = (d : ℝ) ^ ((17 : ℝ) / 6) / G := by
        rw [div_mul_eq_mul_div, show (d : ℝ) ^ 2 = (d : ℝ) ^ ((2 : ℝ)) by norm_cast,
          ← Real.rpow_add hd0]; norm_num
      rwa [hL, hR] at hmul
    have hpt_c : ∀ τ, K.activeCost c f τ ≤ (T₀ : ℝ) := fun τ => by
      simpa using K.activeCost_le_budget c hf τ
    calc ∫ τ, K.activeCost c f τ ∂μ
        ≤ ∫ _τ, (T₀ : ℝ) ∂μ := integral_mono_of_nonneg
            (Filter.Eventually.of_forall fun τ => K.activeCost_nonneg c hf τ) (integrable_const _)
            (Filter.Eventually.of_forall hpt_c)
      _ = (T₀ : ℝ) := by simp
      _ ≤ 2 * (10 : ℝ) ^ (26 : ℕ) * (d : ℝ) ^ 2 / G ^ 6 := hbud_le
      _ = 2 * (10 : ℝ) ^ (26 : ℕ) * ((d : ℝ) ^ 2 / G ^ 6) := by ring
      _ ≤ 2 * (10 : ℝ) ^ (26 : ℕ) * ((d : ℝ) ^ ((17 : ℝ) / 6) / G) :=
          mul_le_mul_of_nonneg_left hG5 (by positivity)
      _ = 2 * (10 : ℝ) ^ (26 : ℕ) * (d : ℝ) ^ ((17 : ℝ) / 6) / G := by ring
  exact ⟨hout_mem, hout_cost, hmarkov, hcost⟩

end LargeScaleOGD

/-! ### Part 3: Small-Scale Accelerated Stage (`G ≤ d^{-1/6}`, Section 9) -/

section SmallScaleAccel

variable {d : ℕ}

/-- Number of acceleration iterations `N = 400 K` (`main.tex` line 1958). -/
noncomputable def accelN (P : StageParams d) : ℕ := 400 * P.K

/-- Step weight `a = K / 4` (`main.tex` line 1958). -/
noncomputable def accelStepW (P : StageParams d) : ℝ := (P.K : ℝ) / 4

/-- Accumulated weight `A_t = K² + t · (K / 4)` (`A_0 = K²`, `A_N = 101 K²`, `main.tex` line 1958). -/
noncomputable def accelA (P : StageParams d) (t : ℕ) : ℝ :=
  (P.K : ℝ) ^ 2 + (t : ℝ) * accelStepW P

/-- Query point `y_t = (A_t ξ_t + a z_t) / A_{t+1}` (`main.tex` line 1962). -/
noncomputable def accelY (P : StageParams d) (t : ℕ)
    (ξ z : EuclideanSpace ℝ (Fin d)) : EuclideanSpace ℝ (Fin d) :=
  (accelA P (t + 1))⁻¹ • (accelA P t • ξ + accelStepW P • z)

lemma accelA_zero (P : StageParams d) : accelA P 0 = (P.K : ℝ) ^ 2 := by
  unfold accelA; simp

lemma accelA_succ (P : StageParams d) (t : ℕ) : accelA P (t + 1) = accelA P t + accelStepW P := by
  unfold accelA; push_cast; ring

lemma accelA_end (P : StageParams d) : accelA P (accelN P) = 101 * (P.K : ℝ) ^ 2 := by
  unfold accelA accelN accelStepW; push_cast; ring

lemma accelA_ge_Ksq (P : StageParams d) (t : ℕ) : (P.K : ℝ) ^ 2 ≤ accelA P t := by
  unfold accelA accelStepW
  have : 0 ≤ (t : ℝ) * ((P.K : ℝ) / 4) := by positivity
  linarith

lemma accelA_pos (P : StageParams d) (t : ℕ) : 0 < accelA P t :=
  lt_of_lt_of_le (sq_pos_of_pos (stageK_pos P)) (accelA_ge_Ksq P t)

lemma accelA_le_end (P : StageParams d) {t : ℕ} (ht : t ≤ accelN P) :
    accelA P t ≤ 101 * (P.K : ℝ) ^ 2 := by
  rw [← accelA_end P]; unfold accelA accelStepW
  have htR : (t : ℝ) ≤ (accelN P : ℝ) := Nat.cast_le.mpr ht
  nlinarith [stageK_pos P]

/-- Immutable stage context `(m, A, f_r, c)`. -/
abbrev AccelCtx (d : ℕ) :=
  EuclideanSpace ℝ (Fin d) × Matrix (Fin d) (Fin d) ℝ × ℝ × EuclideanSpace ℝ (Fin d)

/-- Acceleration loop state `(ctx, (t, alive, ξ, z, charge))`. -/
abbrev AccelState (d : ℕ) :=
  AccelCtx d × (ℕ × Bool × EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) × ℝ)

/-- Step 1–2 of Section 9: gated potential sampler producing `(st, a_y)` (`0` plays if already dead). -/
noncomputable def accelSampKernel (P : StageParams d) :
    HaltingKernel d (samplerBudget P) (AccelState d) (AccelState d × EuclideanSpace ℝ (Fin d)) :=
  let K_in : HaltingKernel d (samplerBudget P) (AccelState d) (AccelState d × EuclideanSpace ℝ (Fin d)) :=
    ((samplerKernel P).comapIn
      (fun st : AccelState d =>
        (st.1.1, st.1.2.1, accelY P st.2.1 st.2.2.2.1 st.2.2.2.2.1))
      (by
        have hm : Measurable (fun st : AccelState d => st.1.1) := measurable_fst.comp measurable_fst
        have hA : Measurable (fun st : AccelState d => st.1.2.1) := measurable_fst.comp (measurable_snd.comp measurable_fst)
        have ht : Measurable (fun st : AccelState d => st.2.1) := measurable_fst.comp measurable_snd
        have hξ : Measurable (fun st : AccelState d => st.2.2.2.1) :=
          measurable_fst.comp (measurable_snd.comp (measurable_snd.comp measurable_snd))
        have hz : Measurable (fun st : AccelState d => st.2.2.2.2.1) :=
          measurable_fst.comp (measurable_snd.comp (measurable_snd.comp (measurable_snd.comp measurable_snd)))
        have hy : Measurable (fun st : AccelState d => accelY P st.2.1 st.2.2.2.1 st.2.2.2.2.1) := by
          unfold accelY
          exact ((Measurable.of_discrete (f := fun t => (accelA P (t + 1))⁻¹)).comp ht).smul
            ((((Measurable.of_discrete (f := fun t => accelA P t)).comp ht).smul hξ).add (hz.const_smul (accelStepW P)))
        exact hm.prodMk (hA.prodMk hy))).withInput
  K_in.gate
    (fun st : AccelState d => st.2.2.1)
    (measurable_fst.comp (measurable_snd.comp measurable_snd))
    (fun st : AccelState d => (st, (0 : EuclideanSpace ℝ (Fin d))))
    (measurable_id.prodMk measurable_const)

/-- Step 3 of Section 9: gated perspective filter + primal/dual update (`0` plays on abort or dead). -/
noncomputable def accelFltKernel (P : StageParams d) :
    HaltingKernel d (filterBudget P) (AccelState d × EuclideanSpace ℝ (Fin d)) (AccelState d) :=
  let K_raw : HaltingKernel d (filterBudget P) (AccelState d × EuclideanSpace ℝ (Fin d)) (AccelState d) :=
    (((filterKernel P).comapIn
      (fun q : AccelState d × EuclideanSpace ℝ (Fin d) =>
        (q.1.1.1, q.1.1.2.1, q.1.1.2.2.1, dirUnit q.1.2.2.2.2.1, q.2))
      (by
        have hm : Measurable (fun q : AccelState d × EuclideanSpace ℝ (Fin d) => q.1.1.1) :=
          measurable_fst.comp (measurable_fst.comp measurable_fst)
        have hA : Measurable (fun q : AccelState d × EuclideanSpace ℝ (Fin d) => q.1.1.2.1) :=
          measurable_fst.comp (measurable_snd.comp (measurable_fst.comp measurable_fst))
        have hfr : Measurable (fun q : AccelState d × EuclideanSpace ℝ (Fin d) => q.1.1.2.2.1) :=
          measurable_fst.comp (measurable_snd.comp (measurable_snd.comp (measurable_fst.comp measurable_fst)))
        have hz : Measurable (fun q : AccelState d × EuclideanSpace ℝ (Fin d) => q.1.2.2.2.2.1) :=
          measurable_fst.comp (measurable_snd.comp (measurable_snd.comp (measurable_snd.comp (measurable_snd.comp measurable_fst))))
        exact hm.prodMk (hA.prodMk (hfr.prodMk ((measurable_dirUnit.comp hz).prodMk measurable_snd))))).withInput).mapOut
      (fun p =>
        let st := p.1.1
        let vhat := p.2
        let y := accelY P st.2.1 st.2.2.2.1 st.2.2.2.2.1
        let ξ' := y + (1 / 2 : ℝ) • vhat
        let z' := radBallProj (P.K : ℝ) (st.2.2.2.2.1 + accelStepW P • vhat)
        let ch' := st.2.2.2.2.2 + ((P.K : ℝ) ^ 2 / 64) * ‖vhat‖ ^ 2
        (st.1, (st.2.1 + 1, true, ξ', z', ch')))
      (by
        let Q := (AccelState d × EuclideanSpace ℝ (Fin d)) × EuclideanSpace ℝ (Fin d)
        have hst : Measurable (fun p : Q => p.1.1) := measurable_fst.comp measurable_fst
        have hv : Measurable (fun p : Q => p.2) := measurable_snd
        have hctx : Measurable (fun p : Q => p.1.1.1) := measurable_fst.comp hst
        have ht : Measurable (fun p : Q => p.1.1.2.1) := measurable_fst.comp (measurable_snd.comp hst)
        have hξ : Measurable (fun p : Q => p.1.1.2.2.2.1) :=
          measurable_fst.comp (measurable_snd.comp (measurable_snd.comp (measurable_snd.comp hst)))
        have hz : Measurable (fun p : Q => p.1.1.2.2.2.2.1) :=
          measurable_fst.comp (measurable_snd.comp (measurable_snd.comp (measurable_snd.comp (measurable_snd.comp hst))))
        have hch : Measurable (fun p : Q => p.1.1.2.2.2.2.2) :=
          measurable_snd.comp (measurable_snd.comp (measurable_snd.comp (measurable_snd.comp (measurable_snd.comp hst))))
        have hy : Measurable (fun p : Q => accelY P p.1.1.2.1 p.1.1.2.2.2.1 p.1.1.2.2.2.2.1) := by
          unfold accelY
          exact ((Measurable.of_discrete (f := fun t => (accelA P (t + 1))⁻¹)).comp ht).smul
            ((((Measurable.of_discrete (f := fun t => accelA P t)).comp ht).smul hξ).add (hz.const_smul (accelStepW P)))
        have hξ' := hy.add (hv.const_smul (1 / 2 : ℝ))
        have hz' := (continuous_radBallProj (stageK_pos P)).measurable.comp (hz.add (hv.const_smul (accelStepW P)))
        have hch' := hch.add ((hv.norm.pow_const 2).const_mul ((P.K : ℝ) ^ 2 / 64))
        have ht' := (Measurable.of_discrete (f := fun t : ℕ => t + 1)).comp ht
        exact hctx.prodMk (ht'.prodMk (measurable_const.prodMk (hξ'.prodMk (hz'.prodMk hch')))))
  K_raw.gate
    (fun q : AccelState d × EuclideanSpace ℝ (Fin d) =>
      q.1.2.2.1 && @decide (‖q.2‖ ≤ fltMa) (Classical.propDecidable _))
    (by
      have hal : Measurable (fun q : AccelState d × EuclideanSpace ℝ (Fin d) => q.1.2.2.1) :=
        measurable_fst.comp (measurable_snd.comp (measurable_snd.comp measurable_fst))
      have hbd : Measurable (fun q : AccelState d × EuclideanSpace ℝ (Fin d) =>
          @decide (‖q.2‖ ≤ fltMa) (Classical.propDecidable _)) := by
        have heq : (fun q : AccelState d × EuclideanSpace ℝ (Fin d) =>
            @decide (‖q.2‖ ≤ fltMa) (Classical.propDecidable _)) =
            fun q => if ‖q.2‖ ≤ fltMa then true else false :=
          funext fun q => by by_cases h : ‖q.2‖ ≤ fltMa <;> simp [h]
        rw [heq]; exact Measurable.ite (measurableSet_le measurable_snd.norm measurable_const) measurable_const measurable_const
      exact (Measurable.of_discrete (f := fun p : Bool × Bool => p.1 && p.2)).comp (hal.prodMk hbd))
    (fun q : AccelState d × EuclideanSpace ℝ (Fin d) =>
      (q.1.1, (q.1.2.1 + 1, false, q.1.2.2.2.1, q.1.2.2.2.2.1, q.1.2.2.2.2.2)))
    (by
      have hst : Measurable (fun q : AccelState d × EuclideanSpace ℝ (Fin d) => q.1) := measurable_fst
      have hctx := measurable_fst.comp hst
      have ht := measurable_fst.comp (measurable_snd.comp hst)
      have hξ := measurable_fst.comp (measurable_snd.comp (measurable_snd.comp (measurable_snd.comp hst)))
      have hz := measurable_fst.comp (measurable_snd.comp (measurable_snd.comp (measurable_snd.comp (measurable_snd.comp hst))))
      have hch := measurable_snd.comp (measurable_snd.comp (measurable_snd.comp (measurable_snd.comp (measurable_snd.comp hst))))
      exact hctx.prodMk (((Measurable.of_discrete (f := fun t : ℕ => t + 1)).comp ht).prodMk
        (measurable_const.prodMk (hξ.prodMk (hz.prodMk hch)))))

/-- Single acceleration step kernel (`samplerBudget P + filterBudget P` plays). -/
noncomputable def accelStepKernel (P : StageParams d) :
    HaltingKernel d (samplerBudget P + filterBudget P) (AccelState d) (AccelState d) :=
  (accelSampKernel P).comp (accelFltKernel P)

/-- Step 4 of Section 9: gated final averaging (`finalAvgKernel P` if alive, `radBallProj 1 c` if aborted). -/
noncomputable def accelFinalKernel (P : StageParams d) :
    HaltingKernel d (samplerBudget P) (AccelState d) (EuclideanSpace ℝ (Fin d)) :=
  ((finalAvgKernel P).comapIn
    (fun st : AccelState d => (st.1.1, st.1.2.1, st.2.2.2.1))
    ((measurable_fst.comp measurable_fst).prodMk
      ((measurable_fst.comp (measurable_snd.comp measurable_fst)).prodMk
        (measurable_fst.comp (measurable_snd.comp (measurable_snd.comp measurable_snd)))))).gate
    (fun st : AccelState d => st.2.2.1)
    (measurable_fst.comp (measurable_snd.comp measurable_snd))
    (fun st : AccelState d => radBallProj 1 st.1.2.2.2)
    ((continuous_radBallProj zero_lt_one).measurable.comp
      (measurable_snd.comp (measurable_snd.comp (measurable_snd.comp measurable_fst))))

/-- Play budget of the acceleration loop + final averaging. -/
noncomputable def smallLoopBudget (P : StageParams d) : ℕ :=
  (samplerBudget P + filterBudget P) * accelN P + samplerBudget P

/-- Total play budget of `smallScaleStageKernel P`. -/
noncomputable def smallStageBudget (P : StageParams d) : ℕ :=
  (frameSelectBudget P + 1 * refSteps P) + smallLoopBudget P

/-- Full small-scale accelerated stage halting kernel (`G ≤ d^{-1/6}`, Section 9). -/
noncomputable def smallScaleStageKernel (P : StageParams d) :
    HaltingKernel d (smallStageBudget P) (EuclideanSpace ℝ (Fin d)) (EuclideanSpace ℝ (Fin d)) :=
  let K₁ : HaltingKernel d (frameSelectBudget P) (EuclideanSpace ℝ (Fin d)) (EuclideanSpace ℝ (Fin d) × FrameOut d) :=
    ((frameSelectKernel P).comapIn (fun _ : EuclideanSpace ℝ (Fin d) => ()) measurable_const).withInput
  let K₂ : HaltingKernel d (1 * refSteps P) (EuclideanSpace ℝ (Fin d) × FrameOut d)
      ((EuclideanSpace ℝ (Fin d) × FrameOut d) × ℝ) :=
    (((refEstKernel P).comapIn (fun q : EuclideanSpace ℝ (Fin d) × FrameOut d => (q.2.2.1, q.2.2.2))
      ((measurable_fst.comp (measurable_snd.comp measurable_snd)).prodMk
        (measurable_snd.comp (measurable_snd.comp measurable_snd)))).withInput).gate
      (fun q => q.2.1)
      (measurable_fst.comp measurable_snd)
      (fun q => (q, (0 : ℝ)))
      (measurable_id.prodMk measurable_const)
  let K_loop :=
    ((iterKernel (accelStepKernel P) (accelN P)).comp (accelFinalKernel P)).comapIn
      (fun q : (EuclideanSpace ℝ (Fin d) × FrameOut d) × ℝ =>
        let c := q.1.1; let m := q.1.2.2.1; let A := q.1.2.2.2; let f_r := q.2
        ((m, A, f_r, c), ((0 : ℕ), true, stageStartXi0 P c m A, (0 : EuclideanSpace ℝ (Fin d)), (0 : ℝ))))
      (by
        let Q := (EuclideanSpace ℝ (Fin d) × FrameOut d) × ℝ
        have hc : Measurable (fun q : Q => q.1.1) := measurable_fst.comp measurable_fst
        have hm : Measurable (fun q : Q => q.1.2.2.1) :=
          measurable_fst.comp (measurable_snd.comp (measurable_snd.comp measurable_fst))
        have hA : Measurable (fun q : Q => q.1.2.2.2) :=
          measurable_snd.comp (measurable_snd.comp (measurable_snd.comp measurable_fst))
        have hfr : Measurable (fun q : Q => q.2) := measurable_snd
        have hAinv : Measurable (fun q : Q => q.1.2.2.2⁻¹) := (measurable_matInv d).comp hA
        have hxi0 : Measurable (fun q : Q => stageStartXi0 P q.1.1 q.1.2.2.1 q.1.2.2.2) := by
          unfold stageStartXi0
          exact (measurable_matApply_pair.comp
            (hAinv.prodMk ((hc.const_smul (radBase P.G)).sub hm))).const_smul ((1 - 1 / P.κ) / P.R)
        exact (hm.prodMk (hA.prodMk (hfr.prodMk hc))).prodMk
          (measurable_const.prodMk (measurable_const.prodMk (hxi0.prodMk (measurable_const.prodMk measurable_const)))))
  ((K₁.comp K₂).comp (K_loop.gate (fun q => q.1.2.1) (measurable_fst.comp (measurable_snd.comp measurable_fst))
    (fun q => radBallProj 1 q.1.1) ((continuous_radBallProj zero_lt_one).measurable.comp (measurable_fst.comp measurable_fst))))

lemma filterKernel_output_norm_le (P : StageParams d) (inp : FltIn d)
    (τ : Transcript d (filterBudget P)) :
    ‖(filterKernel P).output inp τ‖ ≤ 5000 := by
  unfold filterKernel
  change ‖radBallProj 5000 _‖ ≤ 5000
  exact norm_radBallProj_le (by norm_num) _

lemma accelFinalKernel_output_mem (P : StageParams d) (st : AccelState d)
    (τ : Transcript d (samplerBudget P)) :
    (accelFinalKernel P).output st τ ∈ UnitBall d := by
  unfold accelFinalKernel
  cases hal : st.2.2.1
  · rw [HaltingKernel.output_gate_false]
    · simpa [UnitBall, Metric.mem_closedBall, dist_zero_right] using norm_radBallProj_le zero_le_one st.1.2.2.2
    · exact hal
  · rw [HaltingKernel.output_gate_true]
    · rw [HaltingKernel.output_comapIn]
      exact finalAvgKernel_out_mem P _
    · exact hal

lemma smallScaleStageKernel_output_mem (P : StageParams d) (c : EuclideanSpace ℝ (Fin d))
    (τ : Transcript d (smallStageBudget P)) :
    (smallScaleStageKernel P).output c τ ∈ UnitBall d := by
  unfold smallScaleStageKernel; dsimp only
  refine HaltingKernel.output_comp_mem
    (fun q (τ₃ : Transcript d ((samplerBudget P + filterBudget P) * accelN P + samplerBudget P)) => ?_) c τ
  cases hok : q.1.2.1
  · rw [HaltingKernel.output_gate_false]
    · simpa [UnitBall, Metric.mem_closedBall, dist_zero_right] using norm_radBallProj_le zero_le_one q.1.1
    · exact hok
  · rw [HaltingKernel.output_gate_true]
    · rw [HaltingKernel.output_comapIn]
      exact HaltingKernel.output_comp_mem (fun st τ₅ => accelFinalKernel_output_mem P st τ₅) _ τ₃
    · exact hok

/-- Polynomial play-budget bound on `smallStageBudget P` (`main.tex` Section 9). -/
lemma smallStageBudget_poly_bound :
    ∃ C₀_bud : ℝ, 500000 ≤ C₀_bud ∧
      ∀ {d : ℕ} (P : StageParams d), C₀_bud ≤ P.C₀ →
        (smallStageBudget P : ℝ) ≤ (10 : ℝ) ^ (35 : ℕ) * ((d : ℝ) / P.G) ^ 5 * P.L ^ 220 := by
  obtain ⟨C₀_fr, hC_fr, hfr⟩ := frameSelectKernel_spec
  refine ⟨C₀_fr, hC_fr, fun {d} P hC₀ => ?_⟩
  have hL500 : 500000 ≤ P.L := le_trans (le_trans hC_fr hC₀) P.L_ge_C0
  have hd0 : (0 : ℝ) < d := Nat.cast_pos.mpr (by have := P.hd; omega)
  have hd1 : (1 : ℝ) ≤ (d : ℝ) := Nat.one_le_cast.mpr P.hd
  have hG0 := P.hG0; have hG1 := P.hG1; have hL0 := P.L_pos; have hL1 := P.L_ge_one
  have hh0 := P.h_pos
  have hdG1 : 1 ≤ (d : ℝ) / P.G := by rw [one_le_div hG0]; linarith
  have hd_le_dG : (d : ℝ) ≤ (d : ℝ) / P.G := by rw [le_div_iff₀ hG0]; nlinarith
  have hsq_le_dG : Real.sqrt (d : ℝ) ≤ (d : ℝ) / P.G :=
    le_trans (Real.sqrt_le_iff.mpr ⟨by positivity, by nlinarith⟩) hd_le_dG
  have h0loss : IsConvexBoundedLoss (fun _ : EuclideanSpace ℝ (Fin d) => (0 : ℝ)) :=
    ⟨measurable_const, convexOn_const _ (convex_closedBall _ _), fun _ _ => ⟨le_rfl, zero_le_one⟩⟩
  have hfr_bud : (frameSelectBudget P : ℝ) ≤ 10 * (d : ℝ) ^ 3 * P.L ^ 40 / P.h ^ 2 :=
    (hfr P hC₀ h0loss).1
  have h1_div_h : 1 / P.h ≤ 100 / P.G := by
    unfold StageParams.h
    have hd16 : 1 ≤ (d : ℝ) ^ ((1 / 6 : ℝ)) := Real.one_le_rpow hd1 (by norm_num)
    rw [div_le_div_iff₀ (by positivity) hG0]
    nlinarith [hG0]
  have h1_div_h2 : 1 / P.h ^ 2 ≤ 10000 / P.G ^ 2 := by
    have hsq := pow_le_pow_left₀ (by positivity) h1_div_h 2
    rw [div_pow, div_pow, one_pow] at hsq
    linarith [show (100 : ℝ) ^ 2 / P.G ^ 2 = 10000 / P.G ^ 2 by ring]
  have hfr_poly : (frameSelectBudget P : ℝ) ≤ (10 : ℝ) ^ (5 : ℕ) * ((d : ℝ) / P.G) ^ 5 * P.L ^ 220 := by
    have h1 : 10 * (d : ℝ) ^ 3 * P.L ^ 40 / P.h ^ 2 = 10 * (d : ℝ) ^ 3 * P.L ^ 40 * (1 / P.h ^ 2) := by ring
    have h2 : (d : ℝ) ^ 3 / P.G ^ 2 ≤ ((d : ℝ) / P.G) ^ 5 := by
      have ha : (d : ℝ) ^ 3 / P.G ^ 2 = (d : ℝ) * ((d : ℝ) / P.G) ^ 2 := by ring
      rw [ha]
      have h3 : (d : ℝ) * ((d : ℝ) / P.G) ^ 2 ≤ ((d : ℝ) / P.G) ^ 3 := by nlinarith [hd_le_dG, sq_nonneg ((d : ℝ) / P.G)]
      exact le_trans h3 (pow_le_pow_right₀ hdG1 (by norm_num))
    have hL40 : P.L ^ 40 ≤ P.L ^ 220 := pow_le_pow_right₀ hL1 (by norm_num)
    rw [h1] at hfr_bud
    calc (frameSelectBudget P : ℝ) ≤ 10 * (d : ℝ) ^ 3 * P.L ^ 40 * (10000 / P.G ^ 2) :=
          le_trans hfr_bud (mul_le_mul_of_nonneg_left h1_div_h2 (by positivity))
      _ = (10 : ℝ) ^ (5 : ℕ) * ((d : ℝ) ^ 3 / P.G ^ 2) * P.L ^ 40 := by ring
      _ ≤ (10 : ℝ) ^ (5 : ℕ) * ((d : ℝ) / P.G) ^ 5 * P.L ^ 220 := by
          refine mul_le_mul (mul_le_mul_of_nonneg_left h2 (by positivity)) hL40 (by positivity) (by positivity)
  have href_poly : (refSteps P : ℝ) ≤ (10 : ℝ) ^ (5 : ℕ) * ((d : ℝ) / P.G) ^ 5 * P.L ^ 220 := by
    have hr := refSteps_le P
    have h1 : 2 * P.L ^ 6 / P.h ^ 2 = 2 * P.L ^ 6 * (1 / P.h ^ 2) := by ring
    have hG2 : 1 / P.G ^ 2 ≤ ((d : ℝ) / P.G) ^ 5 := by
      have ha : 1 / P.G ^ 2 ≤ ((d : ℝ) / P.G) ^ 2 := by
        rw [div_pow]; exact div_le_div_of_nonneg_right (by nlinarith) (sq_nonneg P.G)
      exact le_trans ha (pow_le_pow_right₀ hdG1 (by norm_num))
    have hL6 : P.L ^ 6 ≤ P.L ^ 220 := pow_le_pow_right₀ hL1 (by norm_num)
    rw [h1] at hr
    calc (refSteps P : ℝ) ≤ 2 * P.L ^ 6 * (10000 / P.G ^ 2) :=
          le_trans hr (mul_le_mul_of_nonneg_left h1_div_h2 (by positivity))
      _ = 20000 * (1 / P.G ^ 2) * P.L ^ 6 := by ring
      _ ≤ (10 : ℝ) ^ (5 : ℕ) * ((d : ℝ) / P.G) ^ 5 * P.L ^ 220 := by
          have h20 : (20000 : ℝ) ≤ (10 : ℝ) ^ (5 : ℕ) := by norm_num
          exact mul_le_mul (mul_le_mul h20 hG2 (by positivity) (by positivity)) hL6 (by positivity) (by positivity)
  have hsamp_poly : (samplerBudget P : ℝ) ≤ (10 : ℝ) ^ (8 : ℕ) * ((d : ℝ) / P.G) ^ 3 * P.L ^ 208 := by
    unfold samplerBudget
    rw [Nat.cast_mul, gradEstBudget_eq]
    have hm_le : ((majM0 P + 1 : ℕ) : ℝ) ≤ 5 * P.L ^ 6 := by
      rw [Nat.cast_add, Nat.cast_one]
      have h4 := majM0_le_two_pow P; have hL6 : (1 : ℝ) ≤ P.L ^ 6 := one_le_pow₀ hL1; linarith only [h4, hL6]
    have hs_le : (samplerSteps P : ℝ) ≤ 2 * (10 : ℝ) ^ (6 : ℕ) * ((d : ℝ) / P.G) ^ 3 * P.L ^ 202 := by
      have h1 := samplerSteps_le_explicit P
      have hA := fineA_le_1000_d P
      have hA2 : fineA P ^ 2 ≤ (10 : ℝ) ^ (6 : ℕ) * (d : ℝ) ^ 2 := by
        have hsq := pow_le_pow_left₀ (fineA_pos P).le hA 2
        linarith [show (1000 * (d : ℝ)) ^ 2 = (10 : ℝ) ^ (6 : ℕ) * (d : ℝ) ^ 2 by ring]
      have hG3 : (d : ℝ) ^ 3 / P.G ^ 2 ≤ ((d : ℝ) / P.G) ^ 3 := by
        rw [div_pow]; exact div_le_div_of_nonneg_left (pow_nonneg hd0.le 3) (pow_pos hG0 3) (by nlinarith [hG0, hG1])
      calc (samplerSteps P : ℝ) ≤ 2 * (d : ℝ) * ((10 : ℝ) ^ (6 : ℕ) * (d : ℝ) ^ 2) * P.L ^ 202 / P.G ^ 2 := by
            refine le_trans h1 (div_le_div_of_nonneg_right ?_ (sq_nonneg P.G))
            exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hA2 (by positivity)) (by positivity)
        _ = 2 * (10 : ℝ) ^ (6 : ℕ) * ((d : ℝ) ^ 3 / P.G ^ 2) * P.L ^ 202 := by ring
        _ ≤ 2 * (10 : ℝ) ^ (6 : ℕ) * ((d : ℝ) / P.G) ^ 3 * P.L ^ 202 :=
            mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hG3 (by positivity)) (by positivity)
    calc ((majM0 P + 1 : ℕ) : ℝ) * (samplerSteps P : ℝ)
        ≤ (5 * P.L ^ 6) * (2 * (10 : ℝ) ^ (6 : ℕ) * ((d : ℝ) / P.G) ^ 3 * P.L ^ 202) :=
          mul_le_mul hm_le hs_le (Nat.cast_nonneg _) (by positivity)
      _ = (10 : ℝ) ^ (7 : ℕ) * ((d : ℝ) / P.G) ^ 3 * P.L ^ 208 := by ring
      _ ≤ (10 : ℝ) ^ (8 : ℕ) * ((d : ℝ) / P.G) ^ 3 * P.L ^ 208 := by
          have : (10 : ℝ) ^ (7 : ℕ) ≤ (10 : ℝ) ^ (8 : ℕ) := by norm_num
          nlinarith [show (0 : ℝ) ≤ ((d : ℝ) / P.G) ^ 3 * P.L ^ 208 by positivity]
  have hflt_poly : (filterBudget P : ℝ) ≤ (10 : ℝ) ^ (30 : ℕ) * ((d : ℝ) / P.G) ^ 4 * P.L ^ 208 := by
    have h1 := filterBudget_poly_bound P hL500
    have hL150 : P.L ^ 150 ≤ P.L ^ 208 := pow_le_pow_right₀ hL1 (by norm_num)
    exact le_trans h1 (mul_le_mul_of_nonneg_left hL150 (by positivity))
  have hK_poly : (P.K : ℝ) ≤ 2 * ((d : ℝ) / P.G) * P.L ^ 6 := by
    calc (P.K : ℝ) ≤ 2 * Real.sqrt (d : ℝ) * P.L ^ 6 := stageK_le_two_sqrt_d_L6 P
      _ ≤ 2 * ((d : ℝ) / P.G) * P.L ^ 6 := by
          have : 0 ≤ P.L ^ 6 := by positivity
          nlinarith [hsq_le_dG]
  have hloop_poly : (smallLoopBudget P : ℝ) ≤ 2 * (10 : ℝ) ^ (33 : ℕ) * ((d : ℝ) / P.G) ^ 5 * P.L ^ 220 := by
    unfold smallLoopBudget accelN
    push_cast
    have hs4 : (samplerBudget P : ℝ) ≤ (10 : ℝ) ^ (30 : ℕ) * ((d : ℝ) / P.G) ^ 4 * P.L ^ 208 := by
      have hp34 : ((d : ℝ) / P.G) ^ 3 ≤ ((d : ℝ) / P.G) ^ 4 := pow_le_pow_right₀ hdG1 (by norm_num)
      have hc : (10 : ℝ) ^ (8 : ℕ) ≤ (10 : ℝ) ^ (30 : ℕ) := by norm_num
      exact le_trans hsamp_poly (mul_le_mul_of_nonneg_right (mul_le_mul hc hp34 (by positivity) (by positivity)) (by positivity))
    have hsum : (samplerBudget P : ℝ) + (filterBudget P : ℝ) ≤
        2 * (10 : ℝ) ^ (30 : ℕ) * ((d : ℝ) / P.G) ^ 4 * P.L ^ 208 := by linarith
    have h400K : 400 * (P.K : ℝ) ≤ 800 * ((d : ℝ) / P.G) * P.L ^ 6 := by linarith
    have hterm1 : ((samplerBudget P : ℝ) + (filterBudget P : ℝ)) * (400 * (P.K : ℝ)) ≤
        1600 * (10 : ℝ) ^ (30 : ℕ) * ((d : ℝ) / P.G) ^ 5 * P.L ^ 214 := by
      calc _ ≤ (2 * (10 : ℝ) ^ (30 : ℕ) * ((d : ℝ) / P.G) ^ 4 * P.L ^ 208) *
            (800 * ((d : ℝ) / P.G) * P.L ^ 6) := mul_le_mul hsum h400K (by positivity) (by positivity)
        _ = 1600 * (10 : ℝ) ^ (30 : ℕ) * ((d : ℝ) / P.G) ^ 5 * P.L ^ 214 := by ring
    have hL214 : P.L ^ 214 ≤ P.L ^ 220 := pow_le_pow_right₀ hL1 (by norm_num)
    have hL208 : P.L ^ 208 ≤ P.L ^ 220 := pow_le_pow_right₀ hL1 (by norm_num)
    have hp45 : ((d : ℝ) / P.G) ^ 4 ≤ ((d : ℝ) / P.G) ^ 5 := pow_le_pow_right₀ hdG1 (by norm_num)
    have hs5 : (samplerBudget P : ℝ) ≤ (10 : ℝ) ^ (30 : ℕ) * ((d : ℝ) / P.G) ^ 5 * P.L ^ 220 :=
      le_trans hs4 (mul_le_mul (mul_le_mul_of_nonneg_left hp45 (by positivity)) hL208 (by positivity) (by positivity))
    have ht1' : ((samplerBudget P : ℝ) + (filterBudget P : ℝ)) * (400 * (P.K : ℝ)) ≤
        1600 * (10 : ℝ) ^ (30 : ℕ) * ((d : ℝ) / P.G) ^ 5 * P.L ^ 220 :=
      le_trans hterm1 (mul_le_mul_of_nonneg_left hL214 (by positivity))
    have hbig : 1600 * (10 : ℝ) ^ (30 : ℕ) + (10 : ℝ) ^ (30 : ℕ) ≤ 2 * (10 : ℝ) ^ (33 : ℕ) := by norm_num
    nlinarith [show (0 : ℝ) ≤ ((d : ℝ) / P.G) ^ 5 * P.L ^ 220 by positivity]
  have hsb_eq : (smallStageBudget P : ℝ) = (frameSelectBudget P : ℝ) + (refSteps P : ℝ) + (smallLoopBudget P : ℝ) := by
    unfold smallStageBudget
    rw [Nat.cast_add, Nat.cast_add, Nat.cast_mul, Nat.cast_one, one_mul]
  rw [hsb_eq]
  have hcoef : (10 : ℝ) ^ (5 : ℕ) + (10 : ℝ) ^ (5 : ℕ) + 2 * (10 : ℝ) ^ (33 : ℕ) ≤ (10 : ℝ) ^ (35 : ℕ) := by norm_num
  have hsum_all : (frameSelectBudget P : ℝ) + (refSteps P : ℝ) + (smallLoopBudget P : ℝ) ≤
      ((10 : ℝ) ^ (5 : ℕ) + (10 : ℝ) ^ (5 : ℕ) + 2 * (10 : ℝ) ^ (33 : ℕ)) * (((d : ℝ) / P.G) ^ 5 * P.L ^ 220) := by
    linarith [hfr_poly, href_poly, hloop_poly]
  have hmul := mul_le_mul_of_nonneg_right hcoef (show (0 : ℝ) ≤ ((d : ℝ) / P.G) ^ 5 * P.L ^ 220 by positivity)
  linarith [hsum_all, hmul]

/-- Exponential absorption bounds for Section 9 (`smallStageBudget`, `K⁴`, `P.G`). -/
lemma stage_exp_crush :
    ∃ C₀_cr : ℝ, (10 : ℝ) ^ (14 : ℕ) ≤ C₀_cr ∧
      ∀ {d : ℕ} (P : StageParams d), C₀_cr ≤ P.C₀ →
        2 * Real.exp (-P.L) ≤ P.G / 100 ∧
        (10 : ℝ) ^ (15 : ℕ) * (P.K : ℝ) ^ 4 * Real.exp (-P.L) ≤ (10 : ℝ) ^ (-4 : ℤ) * (P.K : ℝ) ∧
        2 * ((smallStageBudget P : ℝ) * Real.exp (-P.L)) ≤ 1 := by
  obtain ⟨C₀_bud, hC_bud, hbud⟩ := smallStageBudget_poly_bound
  obtain ⟨C1, _, h1⟩ := poly_mul_exp_neg_L_le (c := 1) (ε := 1 / 200) zero_lt_one (by norm_num) 0 1
  obtain ⟨C2, _, h2⟩ := poly_mul_exp_neg_L_le (c := 1) (ε := (10 : ℝ) ^ (-22 : ℤ)) zero_lt_one (by positivity) 24 4
  obtain ⟨C3, _, h3⟩ := poly_mul_exp_neg_L_le (c := 1) (ε := (10 : ℝ) ^ (-36 : ℤ)) zero_lt_one (by positivity) 220 5
  refine ⟨max ((10 : ℝ) ^ (14 : ℕ)) (max C₀_bud (max C1 (max C2 C3))), le_max_left _ _, fun {d} P hC₀ => ?_⟩
  have hCb : C₀_bud ≤ P.C₀ := le_trans (le_trans (le_max_left _ _) (le_max_right _ _)) hC₀
  have hC1 : C1 ≤ P.C₀ := le_trans (le_trans (le_max_left _ _) (le_trans (le_max_right _ _) (le_max_right _ _))) hC₀
  have hC2 : C2 ≤ P.C₀ := le_trans (le_trans (le_max_left _ _) (le_trans (le_max_right _ _) (le_trans (le_max_right _ _) (le_max_right _ _)))) hC₀
  have hC3 : C3 ≤ P.C₀ := le_trans (le_trans (le_max_right _ _) (le_trans (le_max_right _ _) (le_trans (le_max_right _ _) (le_max_right _ _)))) hC₀
  have hd1 : (1 : ℝ) ≤ (d : ℝ) := Nat.one_le_cast.mpr P.hd
  have hG0 := P.hG0; have hG1 := P.hG1; have hK1 := stageK_ge_one P
  have hb1 := h1 P.C₀ hC1 d P.hd P.G hG0 hG1
  have hb2 := h2 P.C₀ hC2 d P.hd P.G hG0 hG1
  have hb3 := h3 P.C₀ hC3 d P.hd P.G hG0 hG1
  change P.L ^ 0 * ((d : ℝ) / P.G) ^ 1 * Real.exp (-1 * P.L) ≤ 1 / 200 at hb1
  change P.L ^ 24 * ((d : ℝ) / P.G) ^ 4 * Real.exp (-1 * P.L) ≤ (10 : ℝ) ^ (-22 : ℤ) at hb2
  change P.L ^ 220 * ((d : ℝ) / P.G) ^ 5 * Real.exp (-1 * P.L) ≤ (10 : ℝ) ^ (-36 : ℤ) at hb3
  simp only [pow_zero, one_mul, pow_one, neg_one_mul] at hb1
  rw [neg_one_mul] at hb2 hb3
  refine ⟨?_, ?_, ?_⟩
  · have hinv : 1 / P.G * Real.exp (-P.L) ≤ 1 / 200 := by
      calc 1 / P.G * Real.exp (-P.L) ≤ (d : ℝ) / P.G * Real.exp (-P.L) :=
            mul_le_mul_of_nonneg_right (div_le_div_of_nonneg_right hd1 hG0.le) (Real.exp_pos _).le
        _ ≤ 1 / 200 := hb1
    have hmul := mul_le_mul_of_nonneg_left hinv hG0.le
    rw [show P.G * (1 / P.G * Real.exp (-P.L)) = Real.exp (-P.L) by field_simp [hG0.ne']] at hmul
    linarith
  · have hK_le : (P.K : ℝ) ≤ 2 * ((d : ℝ) / P.G) * P.L ^ 6 := by
      have hsq_d : Real.sqrt (d : ℝ) ≤ (d : ℝ) := by
        nlinarith [Real.sq_sqrt (by linarith : (0 : ℝ) ≤ d), Real.sqrt_nonneg (d : ℝ), hd1]
      have hd_dG : (d : ℝ) ≤ (d : ℝ) / P.G := by rw [le_div_iff₀ hG0]; nlinarith [hd1, hG1]
      have hsq : Real.sqrt (d : ℝ) ≤ (d : ℝ) / P.G := le_trans hsq_d hd_dG
      calc (P.K : ℝ) ≤ 2 * Real.sqrt (d : ℝ) * P.L ^ 6 := stageK_le_two_sqrt_d_L6 P
        _ ≤ 2 * ((d : ℝ) / P.G) * P.L ^ 6 := by nlinarith [show 0 ≤ P.L ^ 6 by positivity]
    have hK4 : (P.K : ℝ) ^ 4 ≤ 16 * ((d : ℝ) / P.G) ^ 4 * P.L ^ 24 := by
      have h4 := pow_le_pow_left₀ (stageK_pos P).le hK_le 4
      linarith [show (2 * ((d : ℝ) / P.G) * P.L ^ 6) ^ 4 = 16 * ((d : ℝ) / P.G) ^ 4 * P.L ^ 24 by ring]
    calc (10 : ℝ) ^ (15 : ℕ) * (P.K : ℝ) ^ 4 * Real.exp (-P.L)
        ≤ (10 : ℝ) ^ (15 : ℕ) * (16 * ((d : ℝ) / P.G) ^ 4 * P.L ^ 24) * Real.exp (-P.L) :=
          mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hK4 (by positivity)) (Real.exp_pos _).le
      _ = 16 * (10 : ℝ) ^ (15 : ℕ) * (P.L ^ 24 * ((d : ℝ) / P.G) ^ 4 * Real.exp (-P.L)) := by ring
      _ ≤ 16 * (10 : ℝ) ^ (15 : ℕ) * (10 : ℝ) ^ (-22 : ℤ) :=
          mul_le_mul_of_nonneg_left hb2 (by positivity)
      _ ≤ (10 : ℝ) ^ (-4 : ℤ) := by norm_num
      _ ≤ (10 : ℝ) ^ (-4 : ℤ) * (P.K : ℝ) := le_mul_of_one_le_right (by positivity) hK1
  · have hsb := hbud P hCb
    calc 2 * ((smallStageBudget P : ℝ) * Real.exp (-P.L))
        ≤ 2 * (((10 : ℝ) ^ (35 : ℕ) * ((d : ℝ) / P.G) ^ 5 * P.L ^ 220) * Real.exp (-P.L)) :=
          mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right hsb (Real.exp_pos _).le) (by norm_num)
      _ = 2 * (10 : ℝ) ^ (35 : ℕ) * (P.L ^ 220 * ((d : ℝ) / P.G) ^ 5 * Real.exp (-P.L)) := by ring
      _ ≤ 2 * (10 : ℝ) ^ (35 : ℕ) * (10 : ℝ) ^ (-36 : ℤ) :=
          mul_le_mul_of_nonneg_left hb3 (by positivity)
      _ ≤ 1 := by norm_num

/-- Lyapunov potential `V_t = A_t J(ξ_t) + (1/2) ‖z_t - u‖² + charge_t` when alive, `A_N` when aborted. -/
noncomputable def accelPot (P : StageParams d) (H₁ : EuclideanSpace ℝ (Fin d) → ℝ)
    (u : EuclideanSpace ℝ (Fin d)) (st : AccelState d) : ℝ :=
  if st.2.2.1 then
    accelA P st.2.1 * potJ H₁ (potTheta P) st.2.2.2.1 +
      (1 / 2 : ℝ) * ‖st.2.2.2.2.1 - u‖ ^ 2 + st.2.2.2.2.2
  else
    accelA P (accelN P)

lemma measurable_accelPot (P : StageParams d) {H₁ : EuclideanSpace ℝ (Fin d) → ℝ}
    {gH₁ : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d)} {L₁ L₂ : ℝ}
    (hObj : SmoothConvexObj H₁ gH₁ L₁ L₂) (u : EuclideanSpace ℝ (Fin d)) :
    Measurable (accelPot P H₁ u) := by
  unfold accelPot
  have hJ_cont : Continuous (potJ H₁ (potTheta P)) :=
    continuous_iff_continuousAt.mpr fun z => (hasFDerivAt_potJ hObj (potTheta_pos P) z).continuousAt
  have hal : Measurable (fun st : AccelState d => st.2.2.1) :=
    measurable_fst.comp (measurable_snd.comp measurable_snd)
  have ht : Measurable (fun st : AccelState d => st.2.1) := measurable_fst.comp measurable_snd
  have hξ : Measurable (fun st : AccelState d => st.2.2.2.1) :=
    measurable_fst.comp (measurable_snd.comp (measurable_snd.comp measurable_snd))
  have hz : Measurable (fun st : AccelState d => st.2.2.2.2.1) :=
    measurable_fst.comp (measurable_snd.comp (measurable_snd.comp (measurable_snd.comp measurable_snd)))
  have hch : Measurable (fun st : AccelState d => st.2.2.2.2.2) :=
    measurable_snd.comp (measurable_snd.comp (measurable_snd.comp (measurable_snd.comp measurable_snd)))
  exact Measurable.ite (hal (measurableSet_singleton true))
    (((((Measurable.of_discrete (f := accelA P)).comp ht).mul (hJ_cont.measurable.comp hξ)).add
      ((((hz.sub measurable_const).norm.pow_const 2).const_mul (1 / 2 : ℝ)))).add hch)
    measurable_const

/-- Deterministic loop invariant preserved at every step `t` of `accelStepKernel P`. -/
def AccelInv (P : StageParams d) (c m : EuclideanSpace ℝ (Fin d))
    (A : Matrix (Fin d) (Fin d) ℝ) (f_r : ℝ) (t : ℕ) (st : AccelState d) : Prop :=
  st.1 = (m, A, f_r, c) ∧
  st.2.1 = t ∧
  ‖st.2.2.2.2.1‖ ≤ (P.K : ℝ) ∧
  0 ≤ st.2.2.2.2.2 ∧
  st.2.2.2.2.2 ≤ (t : ℝ) * ((P.K : ℝ) ^ 2 / 64) * 5000 ^ 2 ∧
  ‖st.2.2.2.1‖ ≤ (P.K : ℝ) + 2500 * (t : ℝ) ∧
  (max 0 (‖st.2.2.2.1‖ - (P.K : ℝ))) ^ 2 ≤ (16 * (t : ℝ) / (P.K : ℝ) ^ 2) * st.2.2.2.2.2

lemma accelFltKernel_preserves_inv (P : StageParams d) (c m : EuclideanSpace ℝ (Fin d))
    (A : Matrix (Fin d) (Fin d) ℝ) (f_r : ℝ) :
    ∀ t st, AccelInv P c m A f_r t st →
      ∀ (a_y : EuclideanSpace ℝ (Fin d)) (τ₂ : Transcript d (filterBudget P)),
        AccelInv P c m A f_r (t + 1) ((accelFltKernel P).output (st, a_y) τ₂) := by
  intro t st hinv a_y τ₂
  rcases hinv with ⟨hctx, ht_eq, hz_le, hch_nn, hch_le, hξ_le, hrad_sq⟩
  have hK0 : (0 : ℝ) < P.K := stageK_pos P
  unfold accelFltKernel; dsimp only
  by_cases hgate : (st.2.2.1 && @decide (‖a_y‖ ≤ fltMa) (Classical.propDecidable _)) = true
  · rw [HaltingKernel.output_gate_true]; swap; exact hgate
    rw [HaltingKernel.output_mapOut, HaltingKernel.output_withInput, HaltingKernel.output_comapIn]
    set vhat := (filterKernel P).output (st.1.1, st.1.2.1, st.1.2.2.1, dirUnit st.2.2.2.2.1, a_y) τ₂
    have hv_le : ‖vhat‖ ≤ 5000 := filterKernel_output_norm_le P _ _
    set y := accelY P st.2.1 st.2.2.2.1 st.2.2.2.2.1
    set ξ' := y + (1 / 2 : ℝ) • vhat
    set z' := radBallProj (P.K : ℝ) (st.2.2.2.2.1 + accelStepW P • vhat)
    set ch' := st.2.2.2.2.2 + ((P.K : ℝ) ^ 2 / 64) * ‖vhat‖ ^ 2
    have hAt0 : 0 < accelA P st.2.1 := accelA_pos P _
    have hAt10 : 0 < accelA P (st.2.1 + 1) := accelA_pos P _
    have ha0 : 0 < accelStepW P := by unfold accelStepW; linarith
    have hA_sum : accelA P st.2.1 + accelStepW P = accelA P (st.2.1 + 1) := (accelA_succ P _).symm
    have hy_norm : ‖y‖ ≤ (accelA P st.2.1 / accelA P (st.2.1 + 1)) * ‖st.2.2.2.1‖ +
        (accelStepW P / accelA P (st.2.1 + 1)) * (P.K : ℝ) := by
      dsimp only [y]; unfold accelY
      rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hAt10)]
      have htri := norm_add_le (accelA P st.2.1 • st.2.2.2.1) (accelStepW P • st.2.2.2.2.1)
      rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs, abs_of_pos hAt0, abs_of_pos ha0] at htri
      have hmul := mul_le_mul_of_nonneg_left (le_trans htri (add_le_add le_rfl (mul_le_mul_of_nonneg_left hz_le ha0.le)))
        (inv_nonneg.mpr hAt10.le)
      linarith [show (accelA P (st.2.1 + 1))⁻¹ * (accelA P st.2.1 * ‖st.2.2.2.1‖ + accelStepW P * (P.K : ℝ)) =
        (accelA P st.2.1 / accelA P (st.2.1 + 1)) * ‖st.2.2.2.1‖ + (accelStepW P / accelA P (st.2.1 + 1)) * (P.K : ℝ) by ring]
    have hfrac1 : accelA P st.2.1 / accelA P (st.2.1 + 1) + accelStepW P / accelA P (st.2.1 + 1) = 1 := by
      field_simp [hAt10.ne']; linarith
    have hfrac_le1 : accelA P st.2.1 / accelA P (st.2.1 + 1) ≤ 1 := by
      rw [div_le_one hAt10]; linarith
    dsimp only [AccelInv]
    refine ⟨hctx, by omega, norm_radBallProj_le hK0.le _, by positivity, ?_, ?_, ?_⟩
    · have hv2 : ‖vhat‖ ^ 2 ≤ 5000 ^ 2 := pow_le_pow_left₀ (norm_nonneg _) hv_le 2
      dsimp only [ch']; push_cast; nlinarith only [hch_le, hv2, show 0 ≤ (P.K : ℝ) ^ 2 / 64 by positivity]
    · have hy_le : ‖y‖ ≤ (P.K : ℝ) + 2500 * (t : ℝ) := by
        have h1 : (accelA P st.2.1 / accelA P (st.2.1 + 1)) * ‖st.2.2.2.1‖ ≤
            (accelA P st.2.1 / accelA P (st.2.1 + 1)) * ((P.K : ℝ) + 2500 * (t : ℝ)) :=
          mul_le_mul_of_nonneg_left hξ_le (by positivity)
        have h2 : (accelStepW P / accelA P (st.2.1 + 1)) * (P.K : ℝ) ≤
            (accelStepW P / accelA P (st.2.1 + 1)) * ((P.K : ℝ) + 2500 * (t : ℝ)) :=
          mul_le_mul_of_nonneg_left (by linarith [Nat.cast_nonneg (α := ℝ) t]) (by positivity)
        have h3 : (accelA P st.2.1 / accelA P (st.2.1 + 1)) * ((P.K : ℝ) + 2500 * (t : ℝ)) +
            (accelStepW P / accelA P (st.2.1 + 1)) * ((P.K : ℝ) + 2500 * (t : ℝ)) = (P.K : ℝ) + 2500 * (t : ℝ) := by
          rw [← add_mul, hfrac1, one_mul]
        linarith
      have hξ'_le : ‖ξ'‖ ≤ ‖y‖ + (1 / 2 : ℝ) * ‖vhat‖ := by
        dsimp only [ξ']
        calc ‖y + (1 / 2 : ℝ) • vhat‖ ≤ ‖y‖ + ‖(1 / 2 : ℝ) • vhat‖ := norm_add_le _ _
          _ = ‖y‖ + (1 / 2 : ℝ) * ‖vhat‖ := by rw [norm_smul, Real.norm_eq_abs, abs_of_pos (by norm_num)]
      push_cast; linarith
    · set r := max (0 : ℝ) (‖st.2.2.2.1‖ - (P.K : ℝ))
      set r' := max (0 : ℝ) (‖ξ'‖ - (P.K : ℝ))
      have hr_nn : 0 ≤ r := le_max_left _ _
      have hr'_nn : 0 ≤ r' := le_max_left _ _
      have hy_r : ‖y‖ ≤ (P.K : ℝ) + r := by
        have hξ_r : ‖st.2.2.2.1‖ ≤ (P.K : ℝ) + r := by linarith [le_max_right (0 : ℝ) (‖st.2.2.2.1‖ - (P.K : ℝ))]
        have h1 : (accelA P st.2.1 / accelA P (st.2.1 + 1)) * ‖st.2.2.2.1‖ ≤
            (accelA P st.2.1 / accelA P (st.2.1 + 1)) * ((P.K : ℝ) + r) :=
          mul_le_mul_of_nonneg_left hξ_r (by positivity)
        have h2 : (accelA P st.2.1 / accelA P (st.2.1 + 1)) * (P.K : ℝ) +
            (accelStepW P / accelA P (st.2.1 + 1)) * (P.K : ℝ) = (P.K : ℝ) := by rw [← add_mul, hfrac1, one_mul]
        have h3 : (accelA P st.2.1 / accelA P (st.2.1 + 1)) * r ≤ r := mul_le_of_le_one_left hr_nn hfrac_le1
        nlinarith [hy_norm, h1, h2, h3]
      have hr'_le : r' ≤ r + (1 / 2 : ℝ) * ‖vhat‖ := by
        have hξ'_le : ‖ξ'‖ ≤ ‖y‖ + (1 / 2 : ℝ) * ‖vhat‖ := by
          dsimp only [ξ']
          calc ‖y + (1 / 2 : ℝ) • vhat‖ ≤ ‖y‖ + ‖(1 / 2 : ℝ) • vhat‖ := norm_add_le _ _
            _ = ‖y‖ + (1 / 2 : ℝ) * ‖vhat‖ := by rw [norm_smul, Real.norm_eq_abs, abs_of_pos (by norm_num)]
        exact max_le (by positivity) (by linarith)
      have hr'_sq : r' ^ 2 ≤ (r + (1 / 2 : ℝ) * ‖vhat‖) ^ 2 := pow_le_pow_left₀ hr'_nn hr'_le 2
      cases t with
      | zero =>
          simp only [Nat.cast_zero, mul_zero, zero_div, zero_mul] at hrad_sq
          have hr0 : r = 0 := le_antisymm (by nlinarith [sq_nonneg r]) hr_nn
          rw [hr0, zero_add] at hr'_sq
          have heq : (16 * (((0 + 1 : ℕ) : ℝ)) / (P.K : ℝ) ^ 2) * ch' =
              (16 / (P.K : ℝ) ^ 2) * st.2.2.2.2.2 + ((1 / 2 : ℝ) * ‖vhat‖) ^ 2 := by
            dsimp [ch']; push_cast; field_simp [hK0.ne']; ring
          rw [heq]; linarith [mul_nonneg (by positivity : (0 : ℝ) ≤ 16 / (P.K : ℝ) ^ 2) hch_nn]
      | succ t' =>
          have htpos : (0 : ℝ) < (t'.succ : ℝ) := Nat.cast_pos.mpr (Nat.succ_pos t')
          have hcs : (r + (1 / 2 : ℝ) * ‖vhat‖) ^ 2 ≤
              (((t'.succ + 1 : ℕ) : ℝ) / (t'.succ : ℝ)) * r ^ 2 +
                ((t'.succ + 1 : ℕ) : ℝ) * ((1 / 4 : ℝ) * ‖vhat‖ ^ 2) := by
            have hsq_nn : 0 ≤ (r / Real.sqrt (t'.succ : ℝ) - Real.sqrt (t'.succ : ℝ) * ((1 / 2 : ℝ) * ‖vhat‖)) ^ 2 :=
              sq_nonneg _
            have hsr : Real.sqrt (t'.succ : ℝ) ^ 2 = (t'.succ : ℝ) := Real.sq_sqrt htpos.le
            have hsr_ne : Real.sqrt (t'.succ : ℝ) ≠ 0 := (Real.sqrt_pos.mpr htpos).ne'
            have hcross : r * ‖vhat‖ ≤ r ^ 2 / (t'.succ : ℝ) + (t'.succ : ℝ) * ((1 / 4 : ℝ) * ‖vhat‖ ^ 2) := by
              have hexp : (r / Real.sqrt (t'.succ : ℝ) - Real.sqrt (t'.succ : ℝ) * ((1 / 2 : ℝ) * ‖vhat‖)) ^ 2 =
                  r ^ 2 / (t'.succ : ℝ) - r * ‖vhat‖ + (t'.succ : ℝ) * ((1 / 4 : ℝ) * ‖vhat‖ ^ 2) := by
                field_simp [hsr_ne]; rw [hsr]; ring
              linarith
            rw [Nat.cast_add, Nat.cast_one]
            have hrhs : (((t'.succ : ℝ) + 1) / (t'.succ : ℝ)) * r ^ 2 + ((t'.succ : ℝ) + 1) * ((1 / 4 : ℝ) * ‖vhat‖ ^ 2) =
                r ^ 2 + r ^ 2 / (t'.succ : ℝ) + (t'.succ : ℝ) * ((1 / 4 : ℝ) * ‖vhat‖ ^ 2) + (1 / 4 : ℝ) * ‖vhat‖ ^ 2 := by
              field_simp [htpos.ne']; ring
            rw [hrhs]
            nlinarith [hcross]
          have hmul1 : (((t'.succ + 1 : ℕ) : ℝ) / (t'.succ : ℝ)) * r ^ 2 ≤
              (16 * ((t'.succ + 1 : ℕ) : ℝ) / (P.K : ℝ) ^ 2) * st.2.2.2.2.2 := by
            have h1 := mul_le_mul_of_nonneg_left hrad_sq (by positivity : (0 : ℝ) ≤ ((t'.succ + 1 : ℕ) : ℝ) / (t'.succ : ℝ))
            have heq : (((t'.succ + 1 : ℕ) : ℝ) / (t'.succ : ℝ)) * ((16 * (t'.succ : ℝ) / (P.K : ℝ) ^ 2) * st.2.2.2.2.2) =
                (16 * ((t'.succ + 1 : ℕ) : ℝ) / (P.K : ℝ) ^ 2) * st.2.2.2.2.2 := by
              field_simp [htpos.ne', hK0.ne']
            rwa [heq] at h1
          have heq2 : (16 * ((t'.succ + 1 : ℕ) : ℝ) / (P.K : ℝ) ^ 2) * ch' =
              (16 * ((t'.succ + 1 : ℕ) : ℝ) / (P.K : ℝ) ^ 2) * st.2.2.2.2.2 +
                ((t'.succ + 1 : ℕ) : ℝ) * ((1 / 4 : ℝ) * ‖vhat‖ ^ 2) := by
            dsimp [ch']; field_simp [hK0.ne']; ring
          rw [heq2]; linarith
  · have hgf : (st.2.2.1 && @decide (‖a_y‖ ≤ fltMa) (Classical.propDecidable _)) = false :=
      Bool.eq_false_iff.mpr hgate
    rw [HaltingKernel.output_gate_false]
    · dsimp only [AccelInv]
      refine ⟨hctx, by omega, hz_le, hch_nn, ?_, ?_, ?_⟩
      · push_cast; nlinarith [hch_le, show 0 ≤ ((P.K : ℝ) ^ 2 / 64) * 5000 ^ 2 by positivity]
      · push_cast; linarith
      · have h1 : 16 * (t : ℝ) / (P.K : ℝ) ^ 2 ≤ 16 * ((t + 1 : ℕ) : ℝ) / (P.K : ℝ) ^ 2 := by
          apply div_le_div_of_nonneg_right _ (sq_nonneg _); push_cast; linarith
        exact le_trans hrad_sq (mul_le_mul_of_nonneg_right h1 hch_nn)
    · exact hgf

lemma accelStepKernel_preserves_inv (P : StageParams d) (c m : EuclideanSpace ℝ (Fin d))
    (A : Matrix (Fin d) (Fin d) ℝ) (f_r : ℝ) :
    ∀ t st, AccelInv P c m A f_r t st →
      ∀ τ, AccelInv P c m A f_r (t + 1) ((accelStepKernel P).output st τ) := by
  intro t st hinv τ
  unfold accelStepKernel
  obtain ⟨τ₁, τ₂, hcomp⟩ := HaltingKernel.exists_output_comp (accelSampKernel P) (accelFltKernel P) st τ
  rw [hcomp]
  have hq1 : ((accelSampKernel P).output st τ₁).1 = st := by
    unfold accelSampKernel; dsimp only
    cases hal : st.2.2.1
    · rw [HaltingKernel.output_gate_false]
      exact hal
    · rw [HaltingKernel.output_gate_true]
      · rw [HaltingKernel.output_withInput]
      · exact hal
  have hpair : (accelSampKernel P).output st τ₁ = (st, ((accelSampKernel P).output st τ₁).2) :=
    Prod.ext hq1 rfl
  rw [hpair]
  exact accelFltKernel_preserves_inv P c m A f_r t st hinv _ τ₂

/-- Deterministic nonnegativity and polynomial cap on `accelPot` from `AccelInv`. -/
private lemma accel_det_bounds_cap (P : StageParams d)
    {H₁ : EuclideanSpace ℝ (Fin d) → ℝ} {gH₁ : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d)} {L₁ L₂ : ℝ}
    (hObj : SmoothConvexObj H₁ gH₁ L₁ L₂)
    {c m u ξ₀ : EuclideanSpace ℝ (Fin d)} {A : Matrix (Fin d) (Fin d) ℝ} {f_r : ℝ}
    (hu_norm : ‖u‖ ≤ (P.K : ℝ)) (hξ₀_norm : ‖ξ₀‖ ≤ (P.K : ℝ))
    (hJξ₀ : potJ H₁ (potTheta P) ξ₀ ≤ 1.01)
    {t : ℕ} (ht : t ≤ accelN P) {st : AccelState d} (hinv : AccelInv P c m A f_r t st) :
    0 ≤ accelPot P H₁ u st ∧
    accelPot P H₁ u st ≤ (10 : ℝ) ^ (15 : ℕ) * (P.K : ℝ) ^ 4 := by
  rcases hinv with ⟨_, ht_eq, hz_le, hch_nn, hch_le, hξ_le, _⟩
  have hK1 : (1 : ℝ) ≤ P.K := stageK_ge_one P
  have hθ0 := potTheta_pos P
  have hJ_nn : ∀ x, 0 ≤ potJ H₁ (potTheta P) x := fun x => potJ_nonneg hObj hθ0 x
  have htR : (t : ℝ) ≤ 400 * (P.K : ℝ) := by
    have : (t : ℝ) ≤ (accelN P : ℝ) := Nat.cast_le.mpr ht
    unfold accelN at this; push_cast at this; exact this
  have hJ_quad_glob : ∀ x : EuclideanSpace ℝ (Fin d), potJ H₁ (potTheta P) x ≤ 4 + ‖x - ξ₀‖ ^ 2 := fun x => by
    have hq := potJ_quad_upper hObj hθ0 ξ₀ (x - ξ₀)
    rw [add_sub_cancel] at hq
    have hgn := norm_grad_potJ_sq_le hObj hθ0 ξ₀
    have hgn2 : ‖ξ₀ - gibbsMean H₁ (potTheta P) ξ₀‖ ≤ 2 := by
      have h1 := Real.sqrt_le_sqrt (by linarith : ‖ξ₀ - gibbsMean H₁ (potTheta P) ξ₀‖ ^ 2 ≤ 4)
      rw [Real.sqrt_sq (norm_nonneg _)] at h1
      linarith [show Real.sqrt 4 = 2 by rw [show (4 : ℝ) = 2 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]]
    have hin : inner ℝ (ξ₀ - gibbsMean H₁ (potTheta P) ξ₀) (x - ξ₀) ≤ 2 + (1 / 2 : ℝ) * ‖x - ξ₀‖ ^ 2 := by
      have hcs := real_inner_le_norm (ξ₀ - gibbsMean H₁ (potTheta P) ξ₀) (x - ξ₀)
      have hmul : ‖ξ₀ - gibbsMean H₁ (potTheta P) ξ₀‖ * ‖x - ξ₀‖ ≤ 2 * ‖x - ξ₀‖ :=
        mul_le_mul_of_nonneg_right hgn2 (norm_nonneg _)
      nlinarith [sq_nonneg (‖x - ξ₀‖ - 2)]
    linarith
  refine ⟨?_, ?_⟩
  · unfold accelPot; split_ifs
    · have := accelA_pos P st.2.1; have := hJ_nn st.2.2.2.1; positivity
    · exact (accelA_pos P _).le
  · unfold accelPot; split_ifs
    · have hAt_le : accelA P st.2.1 ≤ 101 * (P.K : ℝ) ^ 2 := by rw [ht_eq]; exact accelA_le_end P ht
      have hdiff : ‖st.2.2.2.1 - ξ₀‖ ≤ 2 * (10 : ℝ) ^ (6 : ℕ) * (P.K : ℝ) := by
        have htri := norm_sub_le st.2.2.2.1 ξ₀
        nlinarith [htR, hξ_le, hξ₀_norm, hK1]
      have hJξ : potJ H₁ (potTheta P) st.2.2.2.1 ≤ 5 * (10 : ℝ) ^ (12 : ℕ) * (P.K : ℝ) ^ 2 := by
        have hsq := pow_le_pow_left₀ (norm_nonneg _) hdiff 2
        have h4 : (4 : ℝ) ≤ (10 : ℝ) ^ (12 : ℕ) * (P.K : ℝ) ^ 2 := by nlinarith [hK1]
        linarith [hJ_quad_glob st.2.2.2.1, hsq, show (2 * (10 : ℝ) ^ (6 : ℕ) * (P.K : ℝ)) ^ 2 = 4 * (10 : ℝ) ^ (12 : ℕ) * (P.K : ℝ) ^ 2 by ring]
      have ht1 : accelA P st.2.1 * potJ H₁ (potTheta P) st.2.2.2.1 ≤ 6 * (10 : ℝ) ^ (14 : ℕ) * (P.K : ℝ) ^ 4 := by
        have h1 := mul_le_mul hAt_le hJξ (hJ_nn _) (by positivity)
        linarith [show 101 * (P.K : ℝ) ^ 2 * (5 * (10 : ℝ) ^ (12 : ℕ) * (P.K : ℝ) ^ 2) = 505 * (10 : ℝ) ^ (12 : ℕ) * (P.K : ℝ) ^ 4 by ring,
          show (505 : ℝ) * (10 : ℝ) ^ (12 : ℕ) ≤ 6 * (10 : ℝ) ^ (14 : ℕ) by norm_num,
          show (0 : ℝ) ≤ (P.K : ℝ) ^ 4 by positivity]
      have ht2 : (1 / 2 : ℝ) * ‖st.2.2.2.2.1 - u‖ ^ 2 ≤ 2 * (P.K : ℝ) ^ 2 := by
        have hzu : ‖st.2.2.2.2.1 - u‖ ≤ 2 * (P.K : ℝ) := le_trans (norm_sub_le _ _) (by linarith)
        have hsq := pow_le_pow_left₀ (norm_nonneg _) hzu 2
        nlinarith
      have ht3 : st.2.2.2.2.2 ≤ 2 * (10 : ℝ) ^ (8 : ℕ) * (P.K : ℝ) ^ 3 := by
        have h1 := le_trans hch_le (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right htR (by positivity)) (by positivity))
        linarith [show 400 * (P.K : ℝ) * ((P.K : ℝ) ^ 2 / 64) * 5000 ^ 2 = 156250000 * (P.K : ℝ) ^ 3 by ring,
          show (0 : ℝ) ≤ (P.K : ℝ) ^ 3 by positivity]
      have hK24 : (P.K : ℝ) ^ 2 ≤ (P.K : ℝ) ^ 4 := pow_le_pow_right₀ hK1 (by norm_num)
      have hK34 : (P.K : ℝ) ^ 3 ≤ (P.K : ℝ) ^ 4 := pow_le_pow_right₀ hK1 (by norm_num)
      nlinarith [ht1, ht2, ht3, hK24, hK34, show (0 : ℝ) ≤ (P.K : ℝ) ^ 4 by positivity]
    · rw [accelA_end]
      have hK24 : (P.K : ℝ) ^ 2 ≤ (P.K : ℝ) ^ 4 := pow_le_pow_right₀ hK1 (by norm_num)
      nlinarith [hK24, show (0 : ℝ) ≤ (P.K : ℝ) ^ 4 by positivity]

/-- Deterministic `J(y)` and `‖g_y‖ < 500` bounds from `AccelInv`. -/
private lemma accel_det_bounds_y (P : StageParams d)
    {H₁ : EuclideanSpace ℝ (Fin d) → ℝ} {gH₁ : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d)} {L₁ L₂ : ℝ}
    (hObj : SmoothConvexObj H₁ gH₁ L₁ L₂)
    {c m u : EuclideanSpace ℝ (Fin d)} {A : Matrix (Fin d) (Fin d) ℝ} {f_r : ℝ}
    {t : ℕ} (ht : t < accelN P) {st : AccelState d} (hinv : AccelInv P c m A f_r t st)
    (halive : st.2.2.1 = true) :
    let y := accelY P t st.2.2.2.1 st.2.2.2.2.1
    potJ H₁ (potTheta P) y ≤ 1 / 2 + (802 / (P.K : ℝ) ^ 2) * accelPot P H₁ u st ∧
    (accelPot P H₁ u st < accelA P (accelN P) →
      ‖gibbsMean H₁ (potTheta P) y - y‖ < 500) := by
  intro y
  rcases hinv with ⟨_, ht_eq, hz_le, hch_nn, _, _, hrad_sq⟩
  have hK0 : (0 : ℝ) < P.K := stageK_pos P
  have hK1 : (1 : ℝ) ≤ P.K := stageK_ge_one P
  have hθ0 := potTheta_pos P
  have hJ_nn : ∀ x, 0 ≤ potJ H₁ (potTheta P) x := fun x => potJ_nonneg hObj hθ0 x
  have htR : (t : ℝ) ≤ 400 * (P.K : ℝ) := by
    have : (t : ℝ) ≤ (accelN P : ℝ) := Nat.cast_le.mpr ht.le
    unfold accelN at this; push_cast at this; exact this
  have hV_eq : accelPot P H₁ u st =
      accelA P t * potJ H₁ (potTheta P) st.2.2.2.1 + (1 / 2 : ℝ) * ‖st.2.2.2.2.1 - u‖ ^ 2 + st.2.2.2.2.2 := by
    unfold accelPot; simp only [halive, ↓reduceIte, ht_eq]
  have hJξ_le : potJ H₁ (potTheta P) st.2.2.2.1 ≤ accelPot P H₁ u st / (P.K : ℝ) ^ 2 := by
    rw [le_div_iff₀ (sq_pos_of_pos hK0)]
    have h1 : (P.K : ℝ) ^ 2 * potJ H₁ (potTheta P) st.2.2.2.1 ≤ accelA P t * potJ H₁ (potTheta P) st.2.2.2.1 :=
      mul_le_mul_of_nonneg_right (accelA_ge_Ksq P t) (hJ_nn _)
    linarith [hV_eq, sq_nonneg ‖st.2.2.2.2.1 - u‖, hch_nn]
  have hch_leV : st.2.2.2.2.2 ≤ accelPot P H₁ u st := by
    linarith [hV_eq, mul_nonneg (accelA_pos P t).le (hJ_nn st.2.2.2.1), sq_nonneg ‖st.2.2.2.2.1 - u‖]
  have hy_sub : y - st.2.2.2.1 = (accelStepW P / accelA P (t + 1)) • (st.2.2.2.2.1 - st.2.2.2.1) := by
    dsimp only [y]; unfold accelY
    have hA1 := (accelA_pos P (t + 1)).ne'
    have hAs : accelA P (t + 1) = accelA P t + accelStepW P := accelA_succ P t
    calc (accelA P (t + 1))⁻¹ • (accelA P t • st.2.2.2.1 + accelStepW P • st.2.2.2.2.1) - st.2.2.2.1
        = (accelA P (t + 1))⁻¹ • (accelA P t • st.2.2.2.1 + accelStepW P • st.2.2.2.2.1) -
            ((accelA P (t + 1))⁻¹ * accelA P (t + 1)) • st.2.2.2.1 := by rw [inv_mul_cancel₀ hA1, one_smul]
      _ = (accelA P (t + 1))⁻¹ • ((accelA P t • st.2.2.2.1 + accelStepW P • st.2.2.2.2.1) -
            (accelA P t + accelStepW P) • st.2.2.2.1) := by rw [hAs, mul_smul, smul_sub]
      _ = (accelA P (t + 1))⁻¹ • (accelStepW P • (st.2.2.2.2.1 - st.2.2.2.1)) := by
            congr 1; rw [add_smul, smul_sub]; abel
      _ = (accelStepW P / accelA P (t + 1)) • (st.2.2.2.2.1 - st.2.2.2.1) := by rw [smul_smul, div_eq_inv_mul]
  set r := max (0 : ℝ) (‖st.2.2.2.1‖ - (P.K : ℝ))
  have hr_nn : 0 ≤ r := le_max_left _ _
  have hcoeff : accelStepW P / accelA P (t + 1) ≤ 1 / (4 * (P.K : ℝ)) := by
    unfold accelStepW
    rw [div_le_div_iff₀ (accelA_pos P (t + 1)) (by positivity)]
    have := accelA_ge_Ksq P (t + 1)
    nlinarith only [this, hK0]
  have hyξ_norm : ‖y - st.2.2.2.1‖ ≤ 1 / 2 + r / (4 * (P.K : ℝ)) := by
    rw [hy_sub, norm_smul, Real.norm_eq_abs, abs_of_pos (div_pos (by unfold accelStepW; linarith) (accelA_pos P (t + 1)))]
    have hdiff_le : ‖st.2.2.2.2.1 - st.2.2.2.1‖ ≤ 2 * (P.K : ℝ) + r := by
      have htri := norm_sub_le st.2.2.2.2.1 st.2.2.2.1
      have hξr : ‖st.2.2.2.1‖ ≤ (P.K : ℝ) + r := by linarith only [le_max_right (0 : ℝ) (‖st.2.2.2.1‖ - (P.K : ℝ))]
      linarith only [htri, hz_le, hξr]
    calc (accelStepW P / accelA P (t + 1)) * ‖st.2.2.2.2.1 - st.2.2.2.1‖
        ≤ (1 / (4 * (P.K : ℝ))) * (2 * (P.K : ℝ) + r) := mul_le_mul hcoeff hdiff_le (norm_nonneg _) (by positivity)
      _ = 1 / 2 + r / (4 * (P.K : ℝ)) := by field_simp [hK0.ne']; ring
  have hyξ_sq : ‖y - st.2.2.2.1‖ ^ 2 ≤ 1 / 2 + (800 / (P.K : ℝ) ^ 2) * accelPot P H₁ u st := by
    have h1 := pow_le_pow_left₀ (norm_nonneg _) hyξ_norm 2
    have h2 : (1 / 2 + r / (4 * (P.K : ℝ))) ^ 2 ≤ 1 / 2 + r ^ 2 / (8 * (P.K : ℝ) ^ 2) := by
      set s := r / (4 * (P.K : ℝ))
      have hs2 : s ^ 2 = r ^ 2 / (16 * (P.K : ℝ) ^ 2) := by dsimp [s]; ring
      have h2a : (1 / 2 + s) ^ 2 ≤ 1 / 2 + 2 * s ^ 2 := by nlinarith only [sq_nonneg (1 / 2 - s)]
      rw [hs2] at h2a
      linarith only [h2a, show 2 * (r ^ 2 / (16 * (P.K : ℝ) ^ 2)) = r ^ 2 / (8 * (P.K : ℝ) ^ 2) by ring]
    have h3 : r ^ 2 / (8 * (P.K : ℝ) ^ 2) ≤ (800 / (P.K : ℝ) ^ 2) * st.2.2.2.2.2 := by
      have hr_bd : r ^ 2 ≤ (6400 / (P.K : ℝ)) * st.2.2.2.2.2 := by
        have ht_m : 16 * (t : ℝ) / (P.K : ℝ) ^ 2 ≤ 6400 / (P.K : ℝ) := by
          rw [div_le_div_iff₀ (sq_pos_of_pos hK0) hK0]; nlinarith only [htR, hK0]
        exact le_trans hrad_sq (mul_le_mul_of_nonneg_right ht_m hch_nn)
      calc r ^ 2 / (8 * (P.K : ℝ) ^ 2) ≤ ((6400 / (P.K : ℝ)) * st.2.2.2.2.2) / (8 * (P.K : ℝ) ^ 2) :=
            div_le_div_of_nonneg_right hr_bd (by positivity)
        _ = (800 / ((P.K : ℝ) ^ 2 * (P.K : ℝ))) * st.2.2.2.2.2 := by field_simp [hK0.ne']; ring
        _ ≤ (800 / (P.K : ℝ) ^ 2) * st.2.2.2.2.2 := by
            refine mul_le_mul_of_nonneg_right ?_ hch_nn
            exact div_le_div_of_nonneg_left (by norm_num) (sq_pos_of_pos hK0) (by nlinarith only [hK1, sq_nonneg (P.K : ℝ)])
    have h4 : (800 / (P.K : ℝ) ^ 2) * st.2.2.2.2.2 ≤ (800 / (P.K : ℝ) ^ 2) * accelPot P H₁ u st :=
      mul_le_mul_of_nonneg_left hch_leV (by positivity)
    linarith only [h1, h2, h3, h4]
  have hJy_le : potJ H₁ (potTheta P) y ≤ 1 / 2 + (802 / (P.K : ℝ) ^ 2) * accelPot P H₁ u st := by
    have hq := potJ_quad_upper hObj hθ0 st.2.2.2.1 (y - st.2.2.2.1)
    rw [add_sub_cancel] at hq
    have hgn := norm_grad_potJ_sq_le hObj hθ0 st.2.2.2.1
    have hin : inner ℝ (st.2.2.2.1 - gibbsMean H₁ (potTheta P) st.2.2.2.1) (y - st.2.2.2.1) ≤
        potJ H₁ (potTheta P) st.2.2.2.1 + (1 / 2 : ℝ) * ‖y - st.2.2.2.1‖ ^ 2 := by
      have hcs := real_inner_le_norm (st.2.2.2.1 - gibbsMean H₁ (potTheta P) st.2.2.2.1) (y - st.2.2.2.1)
      nlinarith only [hcs, sq_nonneg (‖st.2.2.2.1 - gibbsMean H₁ (potTheta P) st.2.2.2.1‖ - ‖y - st.2.2.2.1‖), hgn]
    have h2J : 2 * potJ H₁ (potTheta P) st.2.2.2.1 ≤ (2 / (P.K : ℝ) ^ 2) * accelPot P H₁ u st := by
      linarith only [hJξ_le, show (2 / (P.K : ℝ) ^ 2) * accelPot P H₁ u st = 2 * (accelPot P H₁ u st / (P.K : ℝ) ^ 2) by ring]
    linarith only [hq, hin, h2J, hyξ_sq,
      show (2 / (P.K : ℝ) ^ 2) * accelPot P H₁ u st + (800 / (P.K : ℝ) ^ 2) * accelPot P H₁ u st =
        (802 / (P.K : ℝ) ^ 2) * accelPot P H₁ u st by ring]
  refine ⟨hJy_le, fun hV_lt => ?_⟩
  rw [accelA_end] at hV_lt
  have hJy_num : potJ H₁ (potTheta P) y < 81003 := by
    have h1 : (802 / (P.K : ℝ) ^ 2) * accelPot P H₁ u st < (802 / (P.K : ℝ) ^ 2) * (101 * (P.K : ℝ) ^ 2) :=
      mul_lt_mul_of_pos_left hV_lt (by positivity)
    rw [show (802 / (P.K : ℝ) ^ 2) * (101 * (P.K : ℝ) ^ 2) = 81002 by field_simp [hK0.ne']; ring] at h1
    linarith only [hJy_le, h1]
  have hgn_y := norm_grad_potJ_sq_le hObj hθ0 y
  rw [norm_sub_rev] at hgn_y
  have hsq_lt : ‖gibbsMean H₁ (potTheta P) y - y‖ ^ 2 < 500 ^ 2 := by linarith only [hgn_y, hJy_num]
  nlinarith only [hsq_lt, norm_nonneg (gibbsMean H₁ (potTheta P) y - y)]

/-- Deterministic bounds on `accelPot`, `J(y)`, and `‖g_y‖` from `AccelInv` (`main.tex` lines 1995–2018). -/
lemma accel_det_bounds (P : StageParams d)
    {H₁ : EuclideanSpace ℝ (Fin d) → ℝ} {gH₁ : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d)} {L₁ L₂ : ℝ}
    (hObj : SmoothConvexObj H₁ gH₁ L₁ L₂)
    {c m u ξ₀ : EuclideanSpace ℝ (Fin d)} {A : Matrix (Fin d) (Fin d) ℝ} {f_r : ℝ}
    (hu_norm : ‖u‖ ≤ (P.K : ℝ)) (hξ₀_norm : ‖ξ₀‖ ≤ (P.K : ℝ))
    (hJξ₀ : potJ H₁ (potTheta P) ξ₀ ≤ 1.01)
    {t : ℕ} (ht : t ≤ accelN P) {st : AccelState d} (hinv : AccelInv P c m A f_r t st) :
    0 ≤ accelPot P H₁ u st ∧
    accelPot P H₁ u st ≤ (10 : ℝ) ^ (15 : ℕ) * (P.K : ℝ) ^ 4 ∧
    (st.2.2.1 = true → t < accelN P →
      let y := accelY P t st.2.2.2.1 st.2.2.2.2.1
      potJ H₁ (potTheta P) y ≤ 1 / 2 + (802 / (P.K : ℝ) ^ 2) * accelPot P H₁ u st ∧
      (accelPot P H₁ u st < accelA P (accelN P) →
        ‖gibbsMean H₁ (potTheta P) y - y‖ < 500)) :=
  have ⟨h1, h2⟩ := accel_det_bounds_cap P hObj hu_norm hξ₀_norm hJξ₀ ht hinv
  ⟨h1, h2, fun hal ht_lt => accel_det_bounds_y P hObj ht_lt hinv hal⟩

/-- Exact orthogonality `⟨a - fltExactV ... (dirUnit z) a, z⟩ = 0`. -/
lemma inner_sub_fltExactV_z_eq_zero (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (m : EuclideanSpace ℝ (Fin d)) (A : Matrix (Fin d) (Fin d) ℝ) (f_r : ℝ)
    (z a : EuclideanSpace ℝ (Fin d)) :
    inner ℝ (a - fltExactV P f m A f_r (dirUnit z) a) z = 0 := by
  by_cases hz : z = 0
  · subst hz; simp
  · have hu : IsUnitOrZero (dirUnit z) := dirUnit_isUnitOrZero z
    have hzu : z = ‖z‖ • dirUnit z := by
      unfold dirUnit; simp only [hz, ↓reduceIte]; rw [smul_smul, mul_inv_cancel₀ (norm_ne_zero_iff.mpr hz), one_smul]
    have hdiff : a - fltExactV P f m A f_r (dirUnit z) a =
        projPerp (dirUnit z) (a - (fltExactStar P f m A f_r (dirUnit z) a).1) := by
      unfold fltExactV projPerp
      rw [projU_sub]; abel
    rw [hdiff]
    set v₀ := projPerp (dirUnit z) (a - (fltExactStar P f m A f_r (dirUnit z) a).1)
    have h0 : inner ℝ v₀ (dirUnit z) = 0 := by
      have hpu : projU (dirUnit z) (dirUnit z) = dirUnit z := by
        unfold projU; rcases hu with h | h
        · simp [h]
        · rw [real_inner_self_eq_norm_sq, h, one_pow, one_smul]
      rw [show inner ℝ v₀ (dirUnit z) = inner ℝ v₀ (projU (dirUnit z) (dirUnit z)) by rw [hpu]]
      exact inner_projPerp_projU hu _ _
    rw [hzu, real_inner_smul_right, h0, mul_zero]

/-- **One-step filter potential drift on a good force estimate `a_y`** (`main.tex` lines 1995–2040). -/
lemma accel_1step_filter_drift (P : StageParams d)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    {c m u x₀ : EuclideanSpace ℝ (Fin d)} {A : Matrix (Fin d) (Fin d) ℝ} {f_r : ℝ}
    {H₁ : EuclideanSpace ℝ (Fin d) → ℝ} {gH₁ : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d)} {L₁ L₂ : ℝ}
    (hObj : SmoothConvexObj H₁ gH₁ L₁ L₂)
    (hu_norm : ‖u‖ ≤ (P.K : ℝ)) (hJu : potJ H₁ (potTheta P) u ≤ 0.001)
    (h0_dom : (0 : EuclideanSpace ℝ (Fin d)) ∈ filterDom P m A)
    (hpsi0 : |filterPsi P f m A f_r 0| ≤ 1 / 4)
    (hu2_dom : (1 / 2 : ℝ) • u ∈ filterDom P m A)
    (hu2_psi : filterPsi P f m A f_r ((1 / 2 : ℝ) • u) ≤ 2)
    {t : ℕ} (ht : t < accelN P) {st : AccelState d} (hinv : AccelInv P c m A f_r t st)
    (halive : st.2.2.1 = true)
    (a_y : EuclideanSpace ℝ (Fin d)) (ha_le : ‖a_y‖ ≤ fltMa)
    (hfilt_mean : ‖(∫ τ₂, (filterKernel P).output (m, A, f_r, dirUnit st.2.2.2.2.1, a_y) τ₂
        ∂canMeasure ((filterKernel P).toBM (m, A, f_r, dirUnit st.2.2.2.2.1, a_y)) f) -
        fltExactV P f m A f_r (dirUnit st.2.2.2.2.1) a_y‖ ≤ (10 : ℝ) ^ (-13 : ℤ) / (P.K : ℝ))
    (hfilt_var : ∫ τ₂, ‖(filterKernel P).output (m, A, f_r, dirUnit st.2.2.2.2.1, a_y) τ₂ -
        fltExactV P f m A f_r (dirUnit st.2.2.2.2.1) a_y‖ ^ 2
        ∂canMeasure ((filterKernel P).toBM (m, A, f_r, dirUnit st.2.2.2.2.1, a_y)) f ≤
        (10 : ℝ) ^ (-13 : ℤ) / (P.K : ℝ))
    (herr_n : ‖a_y - (gibbsMean H₁ (potTheta P) (accelY P t st.2.2.2.1 st.2.2.2.2.1) -
        accelY P t st.2.2.2.1 st.2.2.2.2.1)‖ ≤ 1)
    (herr_u : (P.K : ℝ) * |inner ℝ (dirUnit st.2.2.2.2.1) (a_y -
        (gibbsMean H₁ (potTheta P) (accelY P t st.2.2.2.1 st.2.2.2.2.1) -
          accelY P t st.2.2.2.1 st.2.2.2.2.1))| ≤ (10 : ℝ) ^ (-13 : ℤ))
    (herr_S0 : symmSuppFunc (filterS0 P f m A f_r) (a_y -
        (gibbsMean H₁ (potTheta P) (accelY P t st.2.2.2.1 st.2.2.2.2.1) -
          accelY P t st.2.2.2.1 st.2.2.2.2.1)) ≤ (10 : ℝ) ^ (-13 : ℤ)) :
    ∫ τ₂, accelPot P H₁ u ((accelFltKernel P).output (st, a_y) τ₂)
        ∂canMeasure ((accelFltKernel P).toBM (st, a_y)) f ≤
      accelPot P H₁ u st + 3 * (10 : ℝ) ^ (-4 : ℤ) * (P.K : ℝ) := by
  have _ := x₀
  rcases hinv with ⟨hctx, ht_eq, hz_le, hch_nn, _, _, _⟩
  have hK0 : (0 : ℝ) < P.K := stageK_pos P
  have hK1 : (1 : ℝ) ≤ P.K := stageK_ge_one P
  have hθ0 := potTheta_pos P
  set ξ := st.2.2.2.1
  set z := st.2.2.2.2.1
  set ch := st.2.2.2.2.2
  set y := accelY P t ξ z
  set g_y := gibbsMean H₁ (potTheta P) y - y
  set u_dir := dirUnit z
  set inp : FltIn d := (m, A, f_r, u_dir, a_y)
  set μ := canMeasure ((filterKernel P).toBM inp) f
  have : IsProbabilityMeasure μ := isProbabilityMeasure_canMeasure _ hf
  set v := fltExactV P f m A f_r u_dir a_y
  set vbar := ∫ τ₂, (filterKernel P).output inp τ₂ ∂μ
  set a := accelStepW P
  set At := accelA P t
  set At1 := accelA P (t + 1)
  have hAt0 : 0 < At := accelA_pos P t
  have hAt10 : 0 < At1 := accelA_pos P (t + 1)
  have hAt1_ge : (P.K : ℝ) ^ 2 ≤ At1 := accelA_ge_Ksq P (t + 1)
  have hAt1_le : At1 ≤ 101 * (P.K : ℝ) ^ 2 := accelA_le_end P (Nat.succ_le_of_lt ht)
  have ha0 : 0 < a := by dsimp [a]; unfold accelStepW; linarith
  have hgate : (st.2.2.1 && @decide (‖a_y‖ ≤ fltMa) (Classical.propDecidable _)) = true := by
    rw [halive, @decide_eq_true (‖a_y‖ ≤ fltMa) (Classical.propDecidable _) ha_le]; rfl
  have htoBM_eq : (accelFltKernel P).toBM (st, a_y) = (filterKernel P).toBM inp := by
    unfold accelFltKernel; dsimp only
    rw [HaltingKernel.toBM_gate_true]
    · rw [HaltingKernel.toBM_mapOut, HaltingKernel.toBM_withInput, HaltingKernel.toBM_comapIn]
      have hinp_eq : (st.1.1, st.1.2.1, st.1.2.2.1, dirUnit st.2.2.2.2.1, a_y) = inp := by
        dsimp only [inp, u_dir, z]; rw [hctx]
      rw [hinp_eq]
    · exact hgate
  have hout_eq : ∀ τ₂, accelPot P H₁ u ((accelFltKernel P).output (st, a_y) τ₂) =
      At1 * potJ H₁ (potTheta P) (y + (1 / 2 : ℝ) • (filterKernel P).output inp τ₂) +
        (1 / 2 : ℝ) * ‖radBallProj (P.K : ℝ) (z + a • (filterKernel P).output inp τ₂) - u‖ ^ 2 +
        (ch + ((P.K : ℝ) ^ 2 / 64) * ‖(filterKernel P).output inp τ₂‖ ^ 2) := fun τ₂ => by
    unfold accelFltKernel; dsimp only
    rw [HaltingKernel.output_gate_true]
    · rw [HaltingKernel.output_mapOut, HaltingKernel.output_withInput, HaltingKernel.output_comapIn]
      have hinp_eq : (st.1.1, st.1.2.1, st.1.2.2.1, dirUnit st.2.2.2.2.1, a_y) = inp := by
        dsimp only [inp, u_dir, z]; rw [hctx]
      rw [hinp_eq]
      unfold accelPot; simp only [↓reduceIte, ht_eq]; rfl
    · exact hgate
  rw [htoBM_eq]; simp_rw [hout_eq]
  -- Exact filter deterministic properties at `(u_dir, a_y)`:
  have ⟨_, _, hv_lt4000, _, hav_half, halign, _⟩ :=
    fltExact_properties P hf m A f_r (dirUnit_isUnitOrZero z) ha_le h0_dom hpsi0
  -- Key convexity combination `At1 * J(y) ≤ At * J(ξ) + a * J(u) + a * ⟨g_y, u - z⟩`:
  have hJy_comb : At1 * potJ H₁ (potTheta P) y ≤
      At * potJ H₁ (potTheta P) ξ + a * potJ H₁ (potTheta P) u + a * inner ℝ g_y (u - z) := by
    have hsub1 := (potJ_convexOn hObj hθ0).2 y ξ
    have hsub2 := (potJ_convexOn hObj hθ0).2 y u
    have hneg_g : y - gibbsMean H₁ (potTheta P) y = -g_y := by dsimp [g_y]; abel
    rw [hneg_g, inner_neg_left] at hsub1 hsub2
    have hm1 := mul_le_mul_of_nonneg_left hsub1 hAt0.le
    have hm2 := mul_le_mul_of_nonneg_left hsub2 ha0.le
    have hcomb_vec : At • (ξ - y) + a • (u - y) = a • (u - z) := by
      have hAy : At1 • y = At • ξ + a • z := by
        dsimp only [y, At, At1, a]; unfold accelY
        rw [smul_smul, mul_inv_cancel₀ hAt10.ne', one_smul]
      have hAs : At + a = At1 := (accelA_succ P t).symm
      calc At • (ξ - y) + a • (u - y)
          = (At • ξ + a • u) - (At + a) • y := by rw [smul_sub, smul_sub, add_smul]; abel
        _ = (At • ξ + a • u) - (At • ξ + a • z) := by rw [hAs, hAy]
        _ = a • (u - z) := by rw [smul_sub]; abel
    have hin_sum : At * inner ℝ g_y (ξ - y) + a * inner ℝ g_y (u - y) = a * inner ℝ g_y (u - z) := by
      rw [← real_inner_smul_right, ← real_inner_smul_right, ← inner_add_right, hcomb_vec, real_inner_smul_right]
    have hAs : At + a = At1 := (accelA_succ P t).symm
    linarith [hm1, hm2, hin_sum,
      show At1 * potJ H₁ (potTheta P) y = At * potJ H₁ (potTheta P) y + a * potJ H₁ (potTheta P) y by rw [← hAs]; ring]
  -- Pointwise upper bound for every `τ₂`:
  set vhat : Transcript d (filterBudget P) → EuclideanSpace ℝ (Fin d) := fun τ₂ => (filterKernel P).output inp τ₂
  have hpt : ∀ τ₂,
      At1 * potJ H₁ (potTheta P) (y + (1 / 2 : ℝ) • vhat τ₂) +
        (1 / 2 : ℝ) * ‖radBallProj (P.K : ℝ) (z + a • vhat τ₂) - u‖ ^ 2 +
        (ch + ((P.K : ℝ) ^ 2 / 64) * ‖vhat τ₂‖ ^ 2) ≤
      accelPot P H₁ u st + a * potJ H₁ (potTheta P) u + a * inner ℝ g_y (u - z) -
        (At1 / 2) * inner ℝ g_y (vhat τ₂) - a * inner ℝ (vhat τ₂) (u - z) +
        ((11 / 64 : ℝ) * At1) * ‖vhat τ₂‖ ^ 2 := fun τ₂ => by
    have hqJ := potJ_quad_upper hObj hθ0 y ((1 / 2 : ℝ) • vhat τ₂)
    have hneg_g : y - gibbsMean H₁ (potTheta P) y = -g_y := by dsimp [g_y]; abel
    rw [hneg_g, inner_neg_left, real_inner_smul_right, norm_smul, Real.norm_eq_abs, abs_of_pos (by norm_num : (0 : ℝ) < 1 / 2)] at hqJ
    have hAt1_qJ := mul_le_mul_of_nonneg_left hqJ hAt10.le
    have hproj : ‖radBallProj (P.K : ℝ) (z + a • vhat τ₂) - u‖ ^ 2 ≤
        ‖z - u‖ ^ 2 - 2 * a * inner ℝ (vhat τ₂) (u - z) + a ^ 2 * ‖vhat τ₂‖ ^ 2 := by
      have hne := radBallProj_nonexp hK0 hu_norm (z + a • vhat τ₂)
      have hsq := pow_le_pow_left₀ (norm_nonneg _) hne 2
      have hsp : z + a • vhat τ₂ - u = (z - u) + a • vhat τ₂ := by abel
      rw [hsp, norm_add_sq_real, norm_smul, Real.norm_eq_abs, abs_of_pos ha0, real_inner_smul_right] at hsq
      have hneg_uz : inner ℝ (z - u) (vhat τ₂) = -inner ℝ (vhat τ₂) (u - z) := by
        rw [real_inner_comm, show z - u = -(u - z) by abel, inner_neg_right]
      rw [hneg_uz] at hsq; linarith
    have hcoef_sq : At1 / 8 + a ^ 2 / 2 + (P.K : ℝ) ^ 2 / 64 ≤ (11 / 64 : ℝ) * At1 := by
      have ha2 : a ^ 2 / 2 = (P.K : ℝ) ^ 2 / 32 := by dsimp [a]; unfold accelStepW; ring
      rw [ha2]; linarith [hAt1_ge]
    have hV_eq : accelPot P H₁ u st = At * potJ H₁ (potTheta P) ξ + (1 / 2 : ℝ) * ‖z - u‖ ^ 2 + ch := by
      unfold accelPot; simp only [halive, ↓reduceIte, ht_eq]; rfl
    have hsq_m := mul_le_mul_of_nonneg_right hcoef_sq (sq_nonneg ‖vhat τ₂‖)
    have hqJ_alg : At1 * (potJ H₁ (potTheta P) y + -(1 / 2 * inner ℝ g_y (vhat τ₂)) +
        1 / 2 * (1 / 2 * ‖vhat τ₂‖) ^ 2) =
        At1 * potJ H₁ (potTheta P) y - (At1 / 2) * inner ℝ g_y (vhat τ₂) + (At1 / 8) * ‖vhat τ₂‖ ^ 2 := by ring
    have hproj_alg : (1 / 2 : ℝ) * (‖z - u‖ ^ 2 - 2 * a * inner ℝ (vhat τ₂) (u - z) + a ^ 2 * ‖vhat τ₂‖ ^ 2) =
        (1 / 2 : ℝ) * ‖z - u‖ ^ 2 - a * inner ℝ (vhat τ₂) (u - z) + (a ^ 2 / 2) * ‖vhat τ₂‖ ^ 2 := by ring
    have hsq_alg : (At1 / 8 + a ^ 2 / 2 + (P.K : ℝ) ^ 2 / 64) * ‖vhat τ₂‖ ^ 2 =
        (At1 / 8) * ‖vhat τ₂‖ ^ 2 + (a ^ 2 / 2) * ‖vhat τ₂‖ ^ 2 + ((P.K : ℝ) ^ 2 / 64) * ‖vhat τ₂‖ ^ 2 := by ring
    linarith only [hAt1_qJ, hqJ_alg, hJy_comb, hproj, hproj_alg, hV_eq, hsq_m, hsq_alg]
  -- Integrability of LHS and RHS (everything bounded because `‖vhat τ₂‖ ≤ 5000`!):
  have hvhat_meas : Measurable vhat := (filterKernel P).measurable_output_at inp
  have hvhat_int : Integrable vhat μ :=
    Integrable.of_bound hvhat_meas.aestronglyMeasurable 5000
      (Filter.Eventually.of_forall fun τ₂ => filterKernel_output_norm_le P inp τ₂)
  have hLHS_int : Integrable (fun τ₂ =>
      At1 * potJ H₁ (potTheta P) (y + (1 / 2 : ℝ) • vhat τ₂) +
        (1 / 2 : ℝ) * ‖radBallProj (P.K : ℝ) (z + a • vhat τ₂) - u‖ ^ 2 +
        (ch + ((P.K : ℝ) ^ 2 / 64) * ‖vhat τ₂‖ ^ 2)) μ := by
    have hJ_cont : Continuous (potJ H₁ (potTheta P)) :=
      continuous_iff_continuousAt.mpr fun w => (hasFDerivAt_potJ hObj hθ0 w).continuousAt
    have hm1 : Measurable (fun τ₂ => At1 * potJ H₁ (potTheta P) (y + (1 / 2 : ℝ) • vhat τ₂)) :=
      (hJ_cont.measurable.comp (measurable_const.add (hvhat_meas.const_smul (1 / 2 : ℝ)))).const_mul At1
    have hm2 : Measurable (fun τ₂ => (1 / 2 : ℝ) * ‖radBallProj (P.K : ℝ) (z + a • vhat τ₂) - u‖ ^ 2) :=
      ((((continuous_radBallProj hK0).measurable.comp (measurable_const.add (hvhat_meas.const_smul a))).sub measurable_const).norm.pow_const 2).const_mul (1 / 2 : ℝ)
    have hm3 : Measurable (fun τ₂ => ch + ((P.K : ℝ) ^ 2 / 64) * ‖vhat τ₂‖ ^ 2) :=
      measurable_const.add ((hvhat_meas.norm.pow_const 2).const_mul ((P.K : ℝ) ^ 2 / 64))
    have hm : Measurable (fun τ₂ =>
        At1 * potJ H₁ (potTheta P) (y + (1 / 2 : ℝ) • vhat τ₂) +
          (1 / 2 : ℝ) * ‖radBallProj (P.K : ℝ) (z + a • vhat τ₂) - u‖ ^ 2 +
          (ch + ((P.K : ℝ) ^ 2 / 64) * ‖vhat τ₂‖ ^ 2)) :=
      (hm1.add hm2).add hm3
    set C_bd := At1 * (potJ H₁ (potTheta P) y + ‖y - gibbsMean H₁ (potTheta P) y‖ * 2500 + 2500 ^ 2) +
        2 * (P.K : ℝ) ^ 2 + (ch + ((P.K : ℝ) ^ 2 / 64) * 5000 ^ 2)
    refine Integrable.of_bound hm.aestronglyMeasurable C_bd (Filter.Eventually.of_forall fun τ₂ => ?_)
    have hv5 := filterKernel_output_norm_le P inp τ₂
    have hJ_nn := potJ_nonneg hObj hθ0 (y + (1 / 2 : ℝ) • vhat τ₂)
    have hJq := potJ_quad_upper hObj hθ0 y ((1 / 2 : ℝ) • vhat τ₂)
    have hnorm_half : ‖(1 / 2 : ℝ) • vhat τ₂‖ ≤ 2500 := by
      rw [norm_smul, Real.norm_eq_abs, abs_of_pos (by norm_num : (0 : ℝ) < 1 / 2)]; linarith
    have hin_q : inner ℝ (y - gibbsMean H₁ (potTheta P) y) ((1 / 2 : ℝ) • vhat τ₂) ≤
        ‖y - gibbsMean H₁ (potTheta P) y‖ * 2500 :=
      le_trans (real_inner_le_norm _ _) (mul_le_mul_of_nonneg_left hnorm_half (norm_nonneg _))
    have hpr_bd : ‖radBallProj (P.K : ℝ) (z + a • vhat τ₂) - u‖ ^ 2 ≤ 4 * (P.K : ℝ) ^ 2 := by
      have h1 : ‖radBallProj (P.K : ℝ) (z + a • vhat τ₂) - u‖ ≤ 2 * (P.K : ℝ) :=
        le_trans (norm_sub_le _ _) (by linarith [norm_radBallProj_le hK0.le (z + a • vhat τ₂), hu_norm])
      have h2 := pow_le_pow_left₀ (norm_nonneg _) h1 2
      linarith [show (2 * (P.K : ℝ)) ^ 2 = 4 * (P.K : ℝ) ^ 2 by ring]
    have hvsq : ‖vhat τ₂‖ ^ 2 ≤ 5000 ^ 2 := pow_le_pow_left₀ (norm_nonneg _) hv5 2
    rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
    have h1 := mul_le_mul_of_nonneg_left (by nlinarith only [hJq, hin_q, hnorm_half, norm_nonneg ((1 / 2 : ℝ) • vhat τ₂)] :
      potJ H₁ (potTheta P) (y + (1 / 2 : ℝ) • vhat τ₂) ≤
        potJ H₁ (potTheta P) y + ‖y - gibbsMean H₁ (potTheta P) y‖ * 2500 + 2500 ^ 2) hAt10.le
    have hK64 : 0 ≤ (P.K : ℝ) ^ 2 / 64 := by positivity
    dsimp only [C_bd]
    nlinarith only [h1, hpr_bd, hvsq, hK64]
  have hint_in1 : Integrable (fun τ₂ => inner ℝ g_y (vhat τ₂)) μ := (innerSL ℝ g_y).integrable_comp hvhat_int
  have hint_in2 : Integrable (fun τ₂ => inner ℝ (vhat τ₂) (u - z)) μ := by
    have heq : (fun τ₂ => inner ℝ (vhat τ₂) (u - z)) = fun τ₂ => (innerSL ℝ (u - z)) (vhat τ₂) :=
      funext fun τ₂ => by rw [innerSL_apply_apply, real_inner_comm]
    rw [heq]; exact (innerSL ℝ (u - z)).integrable_comp hvhat_int
  have hint_sq : Integrable (fun τ₂ => ‖vhat τ₂‖ ^ 2) μ :=
    Integrable.of_bound (hvhat_meas.norm.pow_const 2).aestronglyMeasurable (5000 ^ 2)
      (Filter.Eventually.of_forall fun τ₂ => by
        rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
        exact pow_le_pow_left₀ (norm_nonneg _) (filterKernel_output_norm_le P inp τ₂) 2)
  have hRHS_int1 : Integrable (fun τ₂ =>
      accelPot P H₁ u st + a * potJ H₁ (potTheta P) u + a * inner ℝ g_y (u - z) -
        (At1 / 2) * inner ℝ g_y (vhat τ₂)) μ :=
    (integrable_const _).sub (hint_in1.const_mul _)
  have hRHS_int2 : Integrable (fun τ₂ =>
      accelPot P H₁ u st + a * potJ H₁ (potTheta P) u + a * inner ℝ g_y (u - z) -
        (At1 / 2) * inner ℝ g_y (vhat τ₂) - a * inner ℝ (vhat τ₂) (u - z)) μ :=
    hRHS_int1.sub (hint_in2.const_mul _)
  have hRHS_int : Integrable (fun τ₂ =>
      accelPot P H₁ u st + a * potJ H₁ (potTheta P) u + a * inner ℝ g_y (u - z) -
        (At1 / 2) * inner ℝ g_y (vhat τ₂) - a * inner ℝ (vhat τ₂) (u - z) +
        ((11 / 64 : ℝ) * At1) * ‖vhat τ₂‖ ^ 2) μ :=
    hRHS_int2.add (hint_sq.const_mul _)
  have hmono := integral_mono hLHS_int hRHS_int hpt
  rw [integral_add hRHS_int2 (hint_sq.const_mul _),
    integral_sub hRHS_int1 (hint_in2.const_mul _),
    integral_sub (integrable_const _) (hint_in1.const_mul _),
    integral_const, probReal_univ, one_smul, integral_const_mul, integral_const_mul, integral_const_mul] at hmono
  -- Evaluate the linear and quadratic integrals in terms of `vbar` and `v`:
  have hin1_eq : ∫ τ₂, inner ℝ g_y (vhat τ₂) ∂μ = inner ℝ g_y vbar :=
    ContinuousLinearMap.integral_comp_comm (innerSL ℝ g_y) hvhat_int
  have hin2_eq : ∫ τ₂, inner ℝ (vhat τ₂) (u - z) ∂μ = inner ℝ vbar (u - z) := by
    have h1 := ContinuousLinearMap.integral_comp_comm (innerSL ℝ (u - z)) hvhat_int
    simp only [innerSL_apply_apply] at h1
    have h2 : (fun τ₂ => inner ℝ (u - z) (vhat τ₂)) = fun τ₂ => inner ℝ (vhat τ₂) (u - z) :=
      funext fun τ₂ => real_inner_comm _ _
    rw [h2] at h1; rw [h1, real_inner_comm]
  have hsq_eq : ∫ τ₂, ‖vhat τ₂‖ ^ 2 ∂μ = ‖v‖ ^ 2 + 2 * inner ℝ v (vbar - v) + ∫ τ₂, ‖vhat τ₂ - v‖ ^ 2 ∂μ := by
    have hpt_sq : ∀ τ₂, ‖vhat τ₂‖ ^ 2 = ‖v‖ ^ 2 + 2 * inner ℝ v (vhat τ₂ - v) + ‖vhat τ₂ - v‖ ^ 2 := fun τ₂ => by
      have hsp : vhat τ₂ = v + (vhat τ₂ - v) := by abel
      conv_lhs => rw [hsp]
      rw [norm_add_sq_real]
    simp_rw [hpt_sq]
    have hdiff_int : Integrable (fun τ₂ => vhat τ₂ - v) μ := hvhat_int.sub (integrable_const v)
    have hlin_int : Integrable (fun τ₂ => 2 * inner ℝ v (vhat τ₂ - v)) μ :=
      ((innerSL ℝ v).integrable_comp hdiff_int).const_mul 2
    have hvar_int : Integrable (fun τ₂ => ‖vhat τ₂ - v‖ ^ 2) μ :=
      Integrable.of_bound ((hvhat_meas.sub measurable_const).norm.pow_const 2).aestronglyMeasurable (9000 ^ 2)
        (Filter.Eventually.of_forall fun τ₂ => by
          rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
          have h1 : ‖vhat τ₂ - v‖ ≤ 9000 :=
            le_trans (norm_sub_le _ _) (by linarith [filterKernel_output_norm_le P inp τ₂, hv_lt4000])
          exact pow_le_pow_left₀ (norm_nonneg _) h1 2)
    have hsum_int : Integrable (fun τ₂ => ‖v‖ ^ 2 + 2 * inner ℝ v (vhat τ₂ - v)) μ :=
      (integrable_const _).add hlin_int
    rw [integral_add hsum_int hvar_int,
      integral_add (integrable_const _) hlin_int, integral_const, probReal_univ, one_smul, integral_const_mul]
    have hc : ∫ τ₂, inner ℝ v (vhat τ₂ - v) ∂μ = inner ℝ v (vbar - v) := by
      have h1 := ContinuousLinearMap.integral_comp_comm (innerSL ℝ v) hdiff_int
      have h2 : ∫ τ₂, (vhat τ₂ - v) ∂μ = vbar - v := by
        rw [integral_sub hvhat_int (integrable_const v), integral_const, probReal_univ, one_smul]
      rwa [h2] at h1
    rw [hc]
  rw [hin1_eq, hin2_eq, hsq_eq] at hmono
  -- Now bound each error term cleanly!
  have hg_norm : ‖g_y‖ ≤ 1001 := by
    have h1 := norm_sub_le a_y (a_y - g_y)
    rw [sub_sub_cancel] at h1
    unfold fltMa at ha_le; linarith [herr_n]
  have hterm_align : inner ℝ g_y v ≥ ‖v‖ ^ 2 - (5 + fltMa) * (10 : ℝ) ^ (-13 : ℤ) / (P.K : ℝ) :=
    halign g_y herr_u herr_S0
  have hterm_g_bias : |inner ℝ g_y (vbar - v)| ≤ 1001 * (10 : ℝ) ^ (-13 : ℤ) / (P.K : ℝ) := by
    calc |inner ℝ g_y (vbar - v)| ≤ ‖g_y‖ * ‖vbar - v‖ := abs_real_inner_le_norm _ _
      _ ≤ 1001 * ((10 : ℝ) ^ (-13 : ℤ) / (P.K : ℝ)) := mul_le_mul hg_norm hfilt_mean (norm_nonneg _) (by norm_num)
      _ = 1001 * (10 : ℝ) ^ (-13 : ℤ) / (P.K : ℝ) := by ring
  have hterm_v_bias : |inner ℝ v (vbar - v)| ≤ 4000 * (10 : ℝ) ^ (-13 : ℤ) / (P.K : ℝ) := by
    calc |inner ℝ v (vbar - v)| ≤ ‖v‖ * ‖vbar - v‖ := abs_real_inner_le_norm _ _
      _ ≤ 4000 * ((10 : ℝ) ^ (-13 : ℤ) / (P.K : ℝ)) := mul_le_mul hv_lt4000.le hfilt_mean (norm_nonneg _) (by norm_num)
      _ = 4000 * (10 : ℝ) ^ (-13 : ℤ) / (P.K : ℝ) := by ring
  have hterm_gv : -(At1 / 2) * inner ℝ g_y vbar + ((11 / 64 : ℝ) * At1) *
        (‖v‖ ^ 2 + 2 * inner ℝ v (vbar - v) + ∫ τ₂, ‖vhat τ₂ - v‖ ^ 2 ∂μ) ≤
      (10 : ℝ) ^ (-5 : ℤ) * (P.K : ℝ) := by
    have hsp : inner ℝ g_y vbar = inner ℝ g_y v + inner ℝ g_y (vbar - v) := by
      rw [← inner_add_right, add_sub_cancel]
    rw [hsp]
    have hneg_v2 : (-(At1 / 2) + (11 / 64 : ℝ) * At1) * ‖v‖ ^ 2 ≤ 0 := by nlinarith only [hAt10, sq_nonneg ‖v‖]
    have h1 : -(At1 / 2) * inner ℝ g_y v ≤ -(At1 / 2) * ‖v‖ ^ 2 + (At1 / 2) * (1005 * (10 : ℝ) ^ (-13 : ℤ) / (P.K : ℝ)) := by
      unfold fltMa at hterm_align; nlinarith only [hAt10, hterm_align]
    have h2 : -(At1 / 2) * inner ℝ g_y (vbar - v) ≤ (At1 / 2) * (1001 * (10 : ℝ) ^ (-13 : ℤ) / (P.K : ℝ)) := by
      have hb := (abs_le.mp hterm_g_bias).1; nlinarith only [hAt10, hb]
    have h3 : ((11 / 64 : ℝ) * At1) * (2 * inner ℝ v (vbar - v) + ∫ τ₂, ‖vhat τ₂ - v‖ ^ 2 ∂μ) ≤
        ((11 / 64 : ℝ) * At1) * (8001 * (10 : ℝ) ^ (-13 : ℤ) / (P.K : ℝ)) := by
      have := (abs_le.mp hterm_v_bias).2
      refine mul_le_mul_of_nonneg_left ?_ (by positivity)
      linarith [hfilt_var, show 2 * (4000 * (10 : ℝ) ^ (-13 : ℤ) / (P.K : ℝ)) + (10 : ℝ) ^ (-13 : ℤ) / (P.K : ℝ) =
        8001 * (10 : ℝ) ^ (-13 : ℤ) / (P.K : ℝ) by ring]
    have hAt1_div : At1 / (P.K : ℝ) ≤ 101 * (P.K : ℝ) := by
      rw [div_le_iff₀ hK0]; linarith [hAt1_le]
    have hnum : (At1 / 2) * (1005 * (10 : ℝ) ^ (-13 : ℤ) / (P.K : ℝ)) +
        (At1 / 2) * (1001 * (10 : ℝ) ^ (-13 : ℤ) / (P.K : ℝ)) +
        ((11 / 64 : ℝ) * At1) * (8001 * (10 : ℝ) ^ (-13 : ℤ) / (P.K : ℝ)) ≤ (10 : ℝ) ^ (-5 : ℤ) * (P.K : ℝ) := by
      have hre : (At1 / 2) * (1005 * (10 : ℝ) ^ (-13 : ℤ) / (P.K : ℝ)) +
          (At1 / 2) * (1001 * (10 : ℝ) ^ (-13 : ℤ) / (P.K : ℝ)) +
          ((11 / 64 : ℝ) * At1) * (8001 * (10 : ℝ) ^ (-13 : ℤ) / (P.K : ℝ)) =
          (At1 / (P.K : ℝ)) * ((1005 / 2 + 1001 / 2 + 11 / 64 * 8001) * (10 : ℝ) ^ (-13 : ℤ)) := by ring
      rw [hre]
      have hle_c : 101 * ((1005 / 2 + 1001 / 2 + 11 / 64 * 8001) * (10 : ℝ) ^ (-13 : ℤ)) ≤ (10 : ℝ) ^ (-5 : ℤ) := by norm_num
      have hpos_c : (0 : ℝ) ≤ (1005 / 2 + 1001 / 2 + 11 / 64 * 8001) * (10 : ℝ) ^ (-13 : ℤ) := by norm_num
      nlinarith only [hAt1_div, hle_c, hpos_c, hK0]
    linarith only [hneg_v2, h1, h2, h3, hnum]
  -- Coupling term `a * (⟨g_y, u - z⟩ - ⟨vbar, u - z⟩) = a * ⟨g_y - vbar, u - z⟩`:
  have hcouple : a * inner ℝ g_y (u - z) - a * inner ℝ vbar (u - z) ≤ (10 : ℝ) ^ (-5 : ℤ) * (P.K : ℝ) := by
    have hsp : inner ℝ g_y (u - z) - inner ℝ vbar (u - z) =
        inner ℝ (g_y - a_y) u - inner ℝ (g_y - a_y) z +
        inner ℝ (a_y - v) u - inner ℝ (a_y - v) z +
        inner ℝ (v - vbar) (u - z) := by
      rw [← inner_sub_left, show g_y - vbar = (g_y - a_y) + (a_y - v) + (v - vbar) by abel,
        inner_add_left, inner_add_left, inner_sub_right, inner_sub_right]
      ring
    have hc1 : inner ℝ (g_y - a_y) u ≤ 2 * (10 : ℝ) ^ (-13 : ℤ) := by
      have hu2_S0 : (1 / 2 : ℝ) • u ∈ filterS0 P f m A f_r := ⟨hu2_dom, by linarith⟩
      have hS0_bd : ∀ w ∈ filterS0 P f m A f_r, ‖w‖ ≤ (P.K : ℝ) := fun w hw => hw.1.1
      have h1 := abs_inner_le_symmSuppFunc hS0_bd hu2_S0 (a_y - g_y)
      have h2 : inner ℝ (g_y - a_y) u = -2 * inner ℝ (a_y - g_y) ((1 / 2 : ℝ) • u) := by
        rw [real_inner_smul_right, show g_y - a_y = -(a_y - g_y) by abel, inner_neg_left]; ring
      rw [h2]; have := (abs_le.mp (le_trans h1 herr_S0)).1; rw [real_inner_comm] at this; linarith
    have hc2 : -inner ℝ (g_y - a_y) z ≤ (10 : ℝ) ^ (-13 : ℤ) := by
      by_cases hz0 : z = 0
      · rw [hz0]; simp
      · have hzu : z = ‖z‖ • u_dir := by
          dsimp [u_dir]; unfold dirUnit; simp only [hz0, ↓reduceIte]; rw [smul_smul, mul_inv_cancel₀ (norm_ne_zero_iff.mpr hz0), one_smul]
        rw [hzu, real_inner_smul_right, show g_y - a_y = -(a_y - g_y) by abel, inner_neg_left, mul_neg, neg_neg, real_inner_comm]
        calc ‖z‖ * inner ℝ u_dir (a_y - g_y) ≤ ‖z‖ * |inner ℝ u_dir (a_y - g_y)| :=
              mul_le_mul_of_nonneg_left (le_abs_self _) (norm_nonneg _)
          _ ≤ (P.K : ℝ) * |inner ℝ u_dir (a_y - g_y)| := mul_le_mul_of_nonneg_right hz_le (abs_nonneg _)
          _ ≤ (10 : ℝ) ^ (-13 : ℤ) := herr_u
    have hc3 : inner ℝ (a_y - v) u ≤ 4 * (10 : ℝ) ^ (-6 : ℤ) := by
      have h1 := hav_half ((1 / 2 : ℝ) • u) hu2_dom hu2_psi
      change inner ℝ (a_y - v) ((1 / 2 : ℝ) • u) ≤ 2 * (10 : ℝ) ^ (-6 : ℤ) at h1
      rw [real_inner_smul_right] at h1
      calc inner ℝ (a_y - v) u = 2 * ((1 / 2 : ℝ) * inner ℝ (a_y - v) u) := by ring
        _ ≤ 2 * (2 * (10 : ℝ) ^ (-6 : ℤ)) := mul_le_mul_of_nonneg_left h1 (by norm_num)
        _ = 4 * (10 : ℝ) ^ (-6 : ℤ) := by ring
    have hc4 : inner ℝ (a_y - v) z = 0 := inner_sub_fltExactV_z_eq_zero P m A f_r z a_y
    have hc5 : inner ℝ (v - vbar) (u - z) ≤ 2 * (10 : ℝ) ^ (-13 : ℤ) := by
      have h1 : ‖u - z‖ ≤ 2 * (P.K : ℝ) := le_trans (norm_sub_le _ _) (by linarith)
      calc inner ℝ (v - vbar) (u - z) ≤ ‖v - vbar‖ * ‖u - z‖ := real_inner_le_norm _ _
        _ = ‖vbar - v‖ * ‖u - z‖ := by rw [norm_sub_rev]
        _ ≤ ((10 : ℝ) ^ (-13 : ℤ) / (P.K : ℝ)) * (2 * (P.K : ℝ)) := mul_le_mul hfilt_mean h1 (norm_nonneg _) (by positivity)
        _ = 2 * (10 : ℝ) ^ (-13 : ℤ) := by field_simp [hK0.ne']
    have hsum_c : inner ℝ g_y (u - z) - inner ℝ vbar (u - z) ≤ 5 * (10 : ℝ) ^ (-6 : ℤ) := by
      rw [hsp, hc4]; norm_num at hc1 hc2 hc3 hc5 ⊢; linarith
    have ha_eq : a = (P.K : ℝ) / 4 := rfl
    have hnum_c : (5 : ℝ) * (10 : ℝ) ^ (-6 : ℤ) / 4 ≤ (10 : ℝ) ^ (-5 : ℤ) := by norm_num
    have hmul_a := mul_le_mul_of_nonneg_left hsum_c ha0.le
    rw [mul_sub, ha_eq] at hmul_a
    rw [ha_eq]
    have hsc : (P.K : ℝ) / 4 * (5 * (10 : ℝ) ^ (-6 : ℤ)) ≤ (10 : ℝ) ^ (-5 : ℤ) * (P.K : ℝ) := by
      have heq : (P.K : ℝ) / 4 * (5 * (10 : ℝ) ^ (-6 : ℤ)) = ((5 : ℝ) * (10 : ℝ) ^ (-6 : ℤ) / 4) * (P.K : ℝ) := by ring
      rw [heq]; exact mul_le_mul_of_nonneg_right hnum_c hK0.le
    exact le_trans hmul_a hsc
  have haJ : a * potJ H₁ (potTheta P) u ≤ 2.5 * (10 : ℝ) ^ (-4 : ℤ) * (P.K : ℝ) := by
    have ha_eq : a = (P.K : ℝ) / 4 := rfl
    have hnum_J : (0.001 : ℝ) / 4 = 2.5 * (10 : ℝ) ^ (-4 : ℤ) := by norm_num
    nlinarith only [hJu, hK0, ha_eq, hnum_J]
  have hsum_rhs : (10 : ℝ) ^ (-5 : ℤ) * (P.K : ℝ) + (10 : ℝ) ^ (-5 : ℤ) * (P.K : ℝ) +
      2.5 * (10 : ℝ) ^ (-4 : ℤ) * (P.K : ℝ) ≤ 3 * (10 : ℝ) ^ (-4 : ℤ) * (P.K : ℝ) := by
    have hnum_tot : (10 : ℝ) ^ (-5 : ℤ) + (10 : ℝ) ^ (-5 : ℤ) + 2.5 * (10 : ℝ) ^ (-4 : ℤ) ≤
        3 * (10 : ℝ) ^ (-4 : ℤ) := by norm_num
    have heq : (10 : ℝ) ^ (-5 : ℤ) * (P.K : ℝ) + (10 : ℝ) ^ (-5 : ℤ) * (P.K : ℝ) +
        2.5 * (10 : ℝ) ^ (-4 : ℤ) * (P.K : ℝ) =
        ((10 : ℝ) ^ (-5 : ℤ) + (10 : ℝ) ^ (-5 : ℤ) + 2.5 * (10 : ℝ) ^ (-4 : ℤ)) * (P.K : ℝ) := by ring
    rw [heq]; exact mul_le_mul_of_nonneg_right hnum_tot hK0.le
  change ∫ τ₂, (At1 * potJ H₁ (potTheta P) (y + (1 / 2 : ℝ) • vhat τ₂) +
      (1 / 2 : ℝ) * ‖radBallProj (P.K : ℝ) (z + a • vhat τ₂) - u‖ ^ 2 +
      (ch + ((P.K : ℝ) ^ 2 / 64) * ‖vhat τ₂‖ ^ 2)) ∂μ ≤ _
  have hre : accelPot P H₁ u st + a * potJ H₁ (potTheta P) u + a * inner ℝ g_y (u - z) -
        (At1 / 2) * inner ℝ g_y vbar - a * inner ℝ vbar (u - z) +
        ((11 / 64 : ℝ) * At1) * (‖v‖ ^ 2 + 2 * inner ℝ v (vbar - v) + ∫ τ₂, ‖vhat τ₂ - v‖ ^ 2 ∂μ) =
      accelPot P H₁ u st + a * potJ H₁ (potTheta P) u + (a * inner ℝ g_y (u - z) - a * inner ℝ vbar (u - z)) +
        (-(At1 / 2) * inner ℝ g_y vbar + ((11 / 64 : ℝ) * At1) *
          (‖v‖ ^ 2 + 2 * inner ℝ v (vbar - v) + ∫ τ₂, ‖vhat τ₂ - v‖ ^ 2 ∂μ)) := by ring
  rw [hre] at hmono
  have hsum_step : accelPot P H₁ u st + a * potJ H₁ (potTheta P) u + (a * inner ℝ g_y (u - z) - a * inner ℝ vbar (u - z)) +
        (-(At1 / 2) * inner ℝ g_y vbar + ((11 / 64 : ℝ) * At1) *
          (‖v‖ ^ 2 + 2 * inner ℝ v (vbar - v) + ∫ τ₂, ‖vhat τ₂ - v‖ ^ 2 ∂μ)) ≤
      accelPot P H₁ u st + 2.5 * (10 : ℝ) ^ (-4 : ℤ) * (P.K : ℝ) +
        (10 : ℝ) ^ (-5 : ℤ) * (P.K : ℝ) + (10 : ℝ) ^ (-5 : ℤ) * (P.K : ℝ) :=
    add_le_add (add_le_add (add_le_add le_rfl haJ) hcouple) hterm_gv
  exact le_trans hmono (le_trans hsum_step (by linarith only [hsum_rhs]))

/-- **One-step combined potential drift and active-cost bound for `accelStepKernel P`** (`main.tex` lines 2041–2056). -/
lemma accel_1step_drift_and_cost :
    ∃ C₀_st : ℝ, (10 : ℝ) ^ (14 : ℕ) ≤ C₀_st ∧
      ∀ {d : ℕ} (P : StageParams d), C₀_st ≤ P.C₀ →
        ∀ {f : EuclideanSpace ℝ (Fin d) → ℝ}, IsConvexBoundedLoss f →
          ∀ {c m x₀ : EuclideanSpace ℝ (Fin d)} {A : Matrix (Fin d) (Fin d) ℝ} {f_r : ℝ},
            GoodFrame P f c m A →
            c ∈ UnitBall d → f c ≤ (⨅ x : UnitBall d, f x.1) + P.G →
            x₀ ∈ Metric.closedBall (0 : EuclideanSpace ℝ (Fin d)) (radBase P.G) →
            f x₀ = radMin f P.G →
            GoodRef P f m A f_r →
            ∀ {t : ℕ}, t < accelN P →
              ∀ {st : AccelState d}, AccelInv P c m A f_r t st →
                let H₁ := cutoffH1 P f m A
                let u := stageTargetU P x₀ m A
                let μ := canMeasure ((accelStepKernel P).toBM st) f
                (∫ τ, accelPot P H₁ u ((accelStepKernel P).output st τ) ∂μ ≤
                  accelPot P H₁ u st + 4 * (10 : ℝ) ^ (-4 : ℤ) * (P.K : ℝ)) ∧
                (∫ τ, (accelStepKernel P).activeCost st f τ ∂μ ≤
                  12 * (d : ℝ) * P.R ^ 2 * P.κ ^ 2 * P.L ^ 208 / P.G *
                    (3 / 2 + (802 / (P.K : ℝ) ^ 2) * accelPot P H₁ u st) +
                  (10 : ℝ) ^ (26 : ℕ) * (P.K : ℝ) * (d : ℝ) * P.R ^ 2 * P.L ^ 112 / P.h) := by
  obtain ⟨C₀_cut, _, hcut⟩ := cutoffH_properties
  obtain ⟨C₀_cs, _, hcs⟩ := comparison_set_properties
  obtain ⟨C₀_sp, _, hsp⟩ := samplerKernel_spec
  obtain ⟨C₀_flt, _, hflt⟩ := filterKernel_spec
  obtain ⟨C₀_cr, hC_cr14, hcr⟩ := stage_exp_crush
  refine ⟨max C₀_cr (max C₀_cut (max C₀_cs (max C₀_sp C₀_flt))), le_trans hC_cr14 (le_max_left _ _),
    fun {d} P hC₀ {f} hf {c m x₀} {A} {f_r} hgf hc_ball hfc hx₀_ball hx₀_min href {t} ht {st} hinv => ?_⟩
  intro H₁ u μ
  have hC_cr : C₀_cr ≤ P.C₀ := le_trans (le_max_left _ _) hC₀
  have hC_cut : C₀_cut ≤ P.C₀ := le_trans (le_trans (le_max_left _ _) (le_max_right _ _)) hC₀
  have hC_cs : C₀_cs ≤ P.C₀ := le_trans (le_trans (le_max_left _ _) (le_trans (le_max_right _ _) (le_max_right _ _))) hC₀
  have hC_sp : C₀_sp ≤ P.C₀ := le_trans (le_trans (le_max_left _ _) (le_trans (le_max_right _ _) (le_trans (le_max_right _ _) (le_max_right _ _)))) hC₀
  have hC_flt : C₀_flt ≤ P.C₀ := le_trans (le_trans (le_max_right _ _) (le_trans (le_max_right _ _) (le_trans (le_max_right _ _) (le_max_right _ _)))) hC₀
  have ⟨_, _, _, _, _, hf0, hfd, hconv, hgn, hgl⟩ := hcut P hC_cut hf hgf
  have hObj := cutoffH1_smoothConvexObj P hf0 hfd hconv hgn hgl
  have ⟨hu_norm, hξ₀_norm, hJu, hJξ₀, _, h0_dom, h0_S0, hpsi0, _, _, hfr_abs, hu2_dom, hu2_psi, hS0_w⟩ :=
    hcs P hC_cs hf hgf hc_ball hfc hx₀_ball hx₀_min href
  have ⟨_, hK4_exp, _⟩ := hcr P hC_cr
  have hK0 : (0 : ℝ) < P.K := stageK_pos P
  have ⟨hV_nn, hV_cap, hJy_imp⟩ := accel_det_bounds P hObj hu_norm hξ₀_norm hJξ₀ ht.le hinv
  have : IsProbabilityMeasure μ := isProbabilityMeasure_canMeasure _ hf
  -- Handle already-dead state (`alive = false`) immediately:
  by_cases hal : st.2.2.1 = true
  · -- Alive state: decompose `accelStepKernel = accelSampKernel.comp accelFltKernel`!
    set K1 := accelSampKernel P
    set K2 := accelFltKernel P
    set M_cap : ℝ := (10 : ℝ) ^ (15 : ℕ) * (P.K : ℝ) ^ 4
    have hV_cl : ∀ st', AccelInv P c m A f_r (t + 1) st' →
        min M_cap (max 0 (accelPot P H₁ u st')) = accelPot P H₁ u st' := fun st' hinv' => by
      have ⟨hnn', hcap', _⟩ := accel_det_bounds P hObj hu_norm hξ₀_norm hJξ₀ (Nat.succ_le_of_lt ht) hinv'
      rw [max_eq_right hnn', min_eq_right hcap']
    have hΦ_m : Measurable (fun st' : AccelState d => min M_cap (max 0 (accelPot P H₁ u st'))) :=
      measurable_const.min (measurable_const.max (measurable_accelPot P hObj u))
    have hcomp := HaltingKernel.integral_comp_out K1 K2 st hf hΦ_m (C := M_cap)
      (fun st' => by
        rw [abs_of_nonneg (le_min (by positivity) (le_max_left _ _))]
        exact min_le_left _ _)
    have hcl_L : ∀ τ, min M_cap (max 0 (accelPot P H₁ u ((K1.comp K2).output st τ))) =
        accelPot P H₁ u ((K1.comp K2).output st τ) := fun τ =>
      hV_cl _ (accelStepKernel_preserves_inv P c m A f_r t st hinv τ)
    simp_rw [hcl_L] at hcomp
    -- Evaluate `K1` at `st` (since `hal : st.2.2.1 = true`):
    set y := accelY P t st.2.2.2.1 st.2.2.2.2.1
    set g_y := gibbsMean H₁ (potTheta P) y - y
    set u_dir := dirUnit st.2.2.2.2.1
    have hK1_bm : K1.toBM st = (samplerKernel P).toBM (m, A, y) := by
      dsimp [K1]; unfold accelSampKernel; dsimp only
      rw [HaltingKernel.toBM_gate_true]
      · rw [HaltingKernel.toBM_withInput, HaltingKernel.toBM_comapIn]
        have : (st.1.1, st.1.2.1, accelY P st.2.1 st.2.2.2.1 st.2.2.2.2.1) = (m, A, y) := by
          dsimp [y]; rw [hinv.1, hinv.2.1]
        rw [this]
      · exact hal
    have hK1_out : ∀ τ₁, K1.output st τ₁ = (st, (samplerKernel P).output (m, A, y) τ₁) := fun τ₁ => by
      dsimp [K1]; unfold accelSampKernel; dsimp only
      rw [HaltingKernel.output_gate_true]
      · rw [HaltingKernel.output_withInput, HaltingKernel.output_comapIn]
        have : (st.1.1, st.1.2.1, accelY P st.2.1 st.2.2.2.1 st.2.2.2.2.1) = (m, A, y) := by
          dsimp [y]; rw [hinv.1, hinv.2.1]
        rw [this]
      · exact hal
    have hS0_bd : ∀ w ∈ filterS0 P f m A f_r, ‖w‖ ≤ (P.K : ℝ) := fun w hw => hw.1.1
    have hS0_w10 : gaussWidth (filterS0 P f m A f_r) ≤ Real.sqrt (d : ℝ) * P.L ^ 10 := by
      have hL610 : P.L ^ 6 ≤ P.L ^ 10 := pow_le_pow_right₀ P.L_ge_one (by norm_num)
      exact le_trans hS0_w (mul_le_mul_of_nonneg_left hL610 (Real.sqrt_nonneg _))
    have hu_n1 : ‖u_dir‖ ≤ 1 := by
      rcases dirUnit_isUnitOrZero st.2.2.2.2.1 with h | h
      · dsimp [u_dir]; rw [h, norm_zero]; exact zero_le_one
      · exact h.le
    have ⟨hsp_tail, hsp_cost⟩ := hsp P hC_sp hf hgf y (filterS0 P f m A f_r) h0_S0 hS0_bd hS0_w10 u_dir hu_n1
    set μ1 := canMeasure ((samplerKernel P).toBM (m, A, y)) f
    have : IsProbabilityMeasure μ1 := isProbabilityMeasure_canMeasure _ hf
    set GoodS : Set (Transcript d (samplerBudget P)) :=
      {τ₁ | ‖(samplerKernel P).output (m, A, y) τ₁ - g_y‖ ≤ 1 ∧
        (P.K : ℝ) * |inner ℝ u_dir ((samplerKernel P).output (m, A, y) τ₁ - g_y)| ≤ (10 : ℝ) ^ (-13 : ℤ) ∧
        symmSuppFunc (filterS0 P f m A f_r) ((samplerKernel P).output (m, A, y) τ₁ - g_y) ≤ (10 : ℝ) ^ (-13 : ℤ)}
    have hGoodS_meas : MeasurableSet GoodS := by
      have herr_m : Measurable (fun τ₁ => (samplerKernel P).output (m, A, y) τ₁ - g_y) :=
        ((samplerKernel P).measurable_output_at _).sub measurable_const
      have h1 : MeasurableSet {τ₁ | ‖(samplerKernel P).output (m, A, y) τ₁ - g_y‖ ≤ 1} :=
        measurableSet_le herr_m.norm measurable_const
      have h2 : MeasurableSet {τ₁ | (P.K : ℝ) * |inner ℝ u_dir ((samplerKernel P).output (m, A, y) τ₁ - g_y)| ≤ (10 : ℝ) ^ (-13 : ℤ)} :=
        measurableSet_le ((continuous_abs.measurable.comp ((innerSL ℝ u_dir).continuous.measurable.comp herr_m)).const_mul _) measurable_const
      have h3 : MeasurableSet {τ₁ | symmSuppFunc (filterS0 P f m A f_r) ((samplerKernel P).output (m, A, y) τ₁ - g_y) ≤ (10 : ℝ) ^ (-13 : ℤ)} := by
        have hcont_ss : Continuous (symmSuppFunc (filterS0 P f m A f_r)) := by
          rw [Metric.continuous_iff]; intro v₁ ε hε
          refine ⟨ε / ((P.K : ℝ) + 1), by positivity, fun v₂ hv => ?_⟩
          rw [Real.dist_eq]; rw [dist_eq_norm] at hv
          have hne : (filterS0 P f m A f_r ∪ (fun w => -w) '' filterS0 P f m A f_r).Nonempty :=
            ⟨0, Or.inl h0_S0⟩
          have hbd_u : ∀ w ∈ filterS0 P f m A f_r ∪ (fun w' => -w') '' filterS0 P f m A f_r, ‖w‖ ≤ (P.K : ℝ) := by
            rintro w (hw | ⟨w', hw', rfl⟩)
            · exact hS0_bd w hw
            · rw [norm_neg]; exact hS0_bd w' hw'
          have hm : |symmSuppFunc (filterS0 P f m A f_r) v₂ - symmSuppFunc (filterS0 P f m A f_r) v₁| ≤
              (P.K : ℝ) * ‖v₂ - v₁‖ := suppFunc_lipschitz hne hbd_u v₂ v₁
          have hlt : (P.K : ℝ) * ‖v₂ - v₁‖ < ((P.K : ℝ) + 1) * (ε / ((P.K : ℝ) + 1)) := by
            nlinarith only [norm_nonneg (v₂ - v₁), hK0, hv, hε]
          rw [mul_div_cancel₀ ε (by positivity)] at hlt; linarith only [hm, hlt]
        exact measurableSet_le (hcont_ss.measurable.comp herr_m) measurable_const
      exact h1.inter (h2.inter h3)
    -- Bound inner expectation of `accelPot` on `GoodS` and on `GoodSᶜ`:
    set innerV : Transcript d (samplerBudget P) → ℝ := fun τ₁ =>
      ∫ τ₂, min M_cap (max 0 (accelPot P H₁ u (K2.output (st, (samplerKernel P).output (m, A, y) τ₁) τ₂)))
        ∂canMeasure (K2.toBM (st, (samplerKernel P).output (m, A, y) τ₁)) f
    have hinnerV_meas : Measurable innerV := by
      have hm_ex := K2.measurable_expected_fn hf (fun p => min M_cap (max 0 (accelPot P H₁ u p.2)))
        (hΦ_m.comp measurable_snd)
      exact hm_ex.comp (measurable_const.prodMk ((samplerKernel P).measurable_output_at _))
    have hinnerV_le_cap : ∀ τ₁, innerV τ₁ ≤ M_cap := fun τ₁ => by
      have : IsProbabilityMeasure (canMeasure (K2.toBM (st, (samplerKernel P).output (m, A, y) τ₁)) f) :=
        isProbabilityMeasure_canMeasure _ hf
      calc innerV τ₁ ≤ ∫ _τ₂, M_cap ∂_ := integral_mono_of_nonneg
            (Filter.Eventually.of_forall fun _ => le_min (by positivity) (le_max_left _ _))
            (integrable_const _) (Filter.Eventually.of_forall fun _ => min_le_left _ _)
        _ = M_cap := by simp
    have hinnerV_nn : ∀ τ₁, 0 ≤ innerV τ₁ := fun τ₁ =>
      integral_nonneg fun _ => le_min (by positivity) (le_max_left _ _)
    have hinnerV_good : ∀ τ₁ ∈ GoodS, innerV τ₁ ≤ accelPot P H₁ u st + 3 * (10 : ℝ) ^ (-4 : ℤ) * (P.K : ℝ) := fun τ₁ hτ₁ => by
      set a_y := (samplerKernel P).output (m, A, y) τ₁
      by_cases ha_le : ‖a_y‖ ≤ fltMa
      · -- Filter runs (`‖a_y‖ ≤ 1000`): apply `accel_1step_filter_drift`!
        have ⟨_, hfm, hfv, _⟩ := hflt P hC_flt hf hgf href hfr_abs (dirUnit_isUnitOrZero st.2.2.2.2.1) ha_le
        have : IsProbabilityMeasure (canMeasure (K2.toBM (st, a_y)) f) := isProbabilityMeasure_canMeasure _ hf
        have hle_raw : innerV τ₁ ≤ ∫ τ₂, accelPot P H₁ u (K2.output (st, a_y) τ₂) ∂canMeasure (K2.toBM (st, a_y)) f := by
          have hint_raw : Integrable (fun τ₂ => accelPot P H₁ u (K2.output (st, a_y) τ₂)) (canMeasure (K2.toBM (st, a_y)) f) := by
            refine Integrable.of_bound ((measurable_accelPot P hObj u).comp (K2.measurable_output_at _)).aestronglyMeasurable
              M_cap (Filter.Eventually.of_forall fun τ₂ => ?_)
            have hcat := accelFltKernel_preserves_inv P c m A f_r t st hinv a_y τ₂
            have ⟨hnn', hcap', _⟩ := accel_det_bounds P hObj hu_norm hξ₀_norm hJξ₀ (Nat.succ_le_of_lt ht) hcat
            rw [Real.norm_eq_abs, abs_of_nonneg hnn']; exact hcap'
          refine integral_mono (Integrable.of_bound (hΦ_m.comp (K2.measurable_output_at _)).aestronglyMeasurable M_cap
            (Filter.Eventually.of_forall fun _ => by rw [Real.norm_eq_abs, abs_of_nonneg (le_min (by positivity) (le_max_left _ _))]; exact min_le_left _ _))
            hint_raw fun τ₂ => ?_
          have hcat := accelFltKernel_preserves_inv P c m A f_r t st hinv a_y τ₂
          have ⟨hnn', _, _⟩ := accel_det_bounds P hObj hu_norm hξ₀_norm hJξ₀ (Nat.succ_le_of_lt ht) hcat
          rw [max_eq_right hnn']; exact min_le_right _ _
        exact le_trans hle_raw (accel_1step_filter_drift P hf hObj (x₀ := x₀) hu_norm hJu h0_dom hpsi0 hu2_dom hu2_psi
          ht hinv hal a_y ha_le hfm hfv hτ₁.1 hτ₁.2.1 hτ₁.2.2)
      · -- Abort (`‖a_y‖ > fltMa = 1000`): on `GoodS` we MUST have `accelPot st ≥ A_N`, so `V(st') = A_N ≤ V(st)`!
        have hV_ge : accelA P (accelN P) ≤ accelPot P H₁ u st := by
          by_contra hlt
          push Not at hlt
          have hg500 := (hJy_imp hal ht).2 hlt
          have htri := norm_sub_le (a_y - g_y) (-g_y)
          rw [sub_neg_eq_add, sub_add_cancel, norm_neg] at htri
          unfold fltMa at ha_le
          linarith [hτ₁.1, hg500]
        have hgate_f : (st.2.2.1 && @decide (‖a_y‖ ≤ fltMa) (Classical.propDecidable _)) = false := by
          rw [hal, @decide_eq_false (‖a_y‖ ≤ fltMa) (Classical.propDecidable _) ha_le]; rfl
        have hout_ab : ∀ τ₂, K2.output (st, a_y) τ₂ =
            (st.1, (st.2.1 + 1, false, st.2.2.2.1, st.2.2.2.2.1, st.2.2.2.2.2)) := fun τ₂ => by
          dsimp [K2]; unfold accelFltKernel; dsimp only; rw [HaltingKernel.output_gate_false]; exact hgate_f
        have hpot_ab : ∀ τ₂, accelPot P H₁ u (K2.output (st, a_y) τ₂) = accelA P (accelN P) := fun τ₂ => by
          rw [hout_ab]; unfold accelPot; simp
        have : IsProbabilityMeasure (canMeasure (K2.toBM (st, a_y)) f) := isProbabilityMeasure_canMeasure _ hf
        dsimp only [innerV]
        change ∫ τ₂, min M_cap (max 0 (accelPot P H₁ u (K2.output (st, a_y) τ₂))) ∂canMeasure (K2.toBM (st, a_y)) f ≤ _
        simp_rw [hpot_ab]
        rw [integral_const, probReal_univ, one_smul]
        have hle_AN : min M_cap (max 0 (accelA P (accelN P))) ≤ accelA P (accelN P) := by
          rw [max_eq_right (accelA_pos P _).le]; exact min_le_right _ _
        linarith [hle_AN, hV_ge, show (0 : ℝ) ≤ 3 * (10 : ℝ) ^ (-4 : ℤ) * (P.K : ℝ) by positivity]
    refine ⟨?_, ?_⟩
    · -- (1) Potential drift:
      change ∫ τ, accelPot P H₁ u ((K1.comp K2).output st τ) ∂canMeasure ((K1.comp K2).toBM st) f ≤ _
      rw [hcomp, hK1_bm]
      simp_rw [hK1_out]
      change ∫ τ₁, innerV τ₁ ∂μ1 ≤ _
      have hpt_1 : ∀ τ₁, innerV τ₁ ≤
          (accelPot P H₁ u st + 3 * (10 : ℝ) ^ (-4 : ℤ) * (P.K : ℝ)) +
            GoodSᶜ.indicator (fun _ => M_cap) τ₁ := fun τ₁ => by
        by_cases h : τ₁ ∈ GoodS
        · rw [Set.indicator_of_notMem (Set.notMem_compl_iff.mpr h), add_zero]
          exact hinnerV_good τ₁ h
        · rw [Set.indicator_of_mem (Set.mem_compl h)]
          linarith [hinnerV_le_cap τ₁, hV_nn, show (0 : ℝ) ≤ 3 * (10 : ℝ) ^ (-4 : ℤ) * (P.K : ℝ) by positivity]
      have hinnerV_int : Integrable innerV μ1 :=
        Integrable.of_bound hinnerV_meas.aestronglyMeasurable M_cap
          (Filter.Eventually.of_forall fun τ₁ => by rw [Real.norm_eq_abs, abs_of_nonneg (hinnerV_nn τ₁)]; exact hinnerV_le_cap τ₁)
      have hind_int : Integrable (GoodSᶜ.indicator (fun _ : Transcript d (samplerBudget P) => M_cap)) μ1 :=
        (integrable_const M_cap).indicator hGoodS_meas.compl
      have h1 := integral_mono hinnerV_int ((integrable_const _).add hind_int) hpt_1
      dsimp only [Pi.add_apply] at h1
      rw [integral_add (integrable_const _) hind_int, integral_const, probReal_univ, one_smul,
        integral_indicator_const _ hGoodS_meas.compl, smul_eq_mul, Measure.real_def] at h1
      have hbad_le : (μ1 GoodSᶜ).toReal * M_cap ≤ (10 : ℝ) ^ (-4 : ℤ) * (P.K : ℝ) := by
        have hcomp_eq : GoodSᶜ = {τ₁ | ¬(‖(samplerKernel P).output (m, A, y) τ₁ - g_y‖ ≤ 1 ∧
            (P.K : ℝ) * |inner ℝ u_dir ((samplerKernel P).output (m, A, y) τ₁ - g_y)| ≤ (10 : ℝ) ^ (-13 : ℤ) ∧
            symmSuppFunc (filterS0 P f m A f_r) ((samplerKernel P).output (m, A, y) τ₁ - g_y) ≤ (10 : ℝ) ^ (-13 : ℤ))} := rfl
        rw [hcomp_eq]
        calc (μ1 _).toReal * M_cap ≤ Real.exp (-P.L) * M_cap := mul_le_mul_of_nonneg_right hsp_tail (by positivity)
          _ = (10 : ℝ) ^ (15 : ℕ) * (P.K : ℝ) ^ 4 * Real.exp (-P.L) := by dsimp [M_cap]; ring
          _ ≤ (10 : ℝ) ^ (-4 : ℤ) * (P.K : ℝ) := hK4_exp
      linarith
    · -- (2) Active cost via `expected_activeCost_comp`!
      change ∫ τ, (K1.comp K2).activeCost st f τ ∂canMeasure ((K1.comp K2).toBM st) f ≤ _
      rw [HaltingKernel.expected_activeCost_comp K1 K2 st hf]
      have hc1 : ∫ τ₁, K1.activeCost st f τ₁ ∂canMeasure (K1.toBM st) f ≤
          12 * (d : ℝ) * P.R ^ 2 * P.κ ^ 2 * P.L ^ 208 / P.G *
            (3 / 2 + (802 / (P.K : ℝ) ^ 2) * accelPot P H₁ u st) := by
        have hact1 : ∀ τ₁, K1.activeCost st f τ₁ = (samplerKernel P).activeCost (m, A, y) f τ₁ := fun τ₁ => by
          dsimp [K1]; unfold accelSampKernel; dsimp only
          rw [HaltingKernel.activeCost_gate_true]
          · rw [HaltingKernel.activeCost_withInput, HaltingKernel.activeCost_comapIn]
            have : (st.1.1, st.1.2.1, accelY P st.2.1 st.2.2.2.1 st.2.2.2.2.1) = (m, A, y) := by
              dsimp [y]; rw [hinv.1, hinv.2.1]
            rw [this]
          · exact hal
        rw [hK1_bm]; simp_rw [hact1]
        have hJy := (hJy_imp hal ht).1
        have hcoef_nn : 0 ≤ 12 * (d : ℝ) * P.R ^ 2 * P.κ ^ 2 * P.L ^ 208 / P.G := by
          have := P.R_pos; have := P.κ_ge_1000; have := P.L_pos; have := P.hG0; positivity
        exact le_trans hsp_cost (mul_le_mul_of_nonneg_left (by linarith) hcoef_nn)
      have hc2 : ∫ τ₁, (∫ τ₂, K2.activeCost (K1.output st τ₁) f τ₂ ∂canMeasure (K2.toBM (K1.output st τ₁)) f)
            ∂canMeasure (K1.toBM st) f ≤
          (10 : ℝ) ^ (26 : ℕ) * (P.K : ℝ) * (d : ℝ) * P.R ^ 2 * P.L ^ 112 / P.h := by
        rw [hK1_bm]; simp_rw [hK1_out]
        have hpt_c2 : ∀ τ₁, ∫ τ₂, K2.activeCost (st, (samplerKernel P).output (m, A, y) τ₁) f τ₂
              ∂canMeasure (K2.toBM (st, (samplerKernel P).output (m, A, y) τ₁)) f ≤
            (10 : ℝ) ^ (26 : ℕ) * (P.K : ℝ) * (d : ℝ) * P.R ^ 2 * P.L ^ 112 / P.h := fun τ₁ => by
          set a_y := (samplerKernel P).output (m, A, y) τ₁
          by_cases ha_le : ‖a_y‖ ≤ fltMa
          · have hgate : (st.2.2.1 && @decide (‖a_y‖ ≤ fltMa) (Classical.propDecidable _)) = true := by
              rw [hal, @decide_eq_true (‖a_y‖ ≤ fltMa) (Classical.propDecidable _) ha_le]; rfl
            have hbm2 : K2.toBM (st, a_y) = (filterKernel P).toBM (m, A, f_r, u_dir, a_y) := by
              dsimp [K2]; unfold accelFltKernel; dsimp only
              rw [HaltingKernel.toBM_gate_true]
              · rw [HaltingKernel.toBM_mapOut, HaltingKernel.toBM_withInput, HaltingKernel.toBM_comapIn]
                have : (st.1.1, st.1.2.1, st.1.2.2.1, dirUnit st.2.2.2.2.1, a_y) = (m, A, f_r, u_dir, a_y) := by
                  dsimp [u_dir]; rw [hinv.1]
                rw [this]
              · exact hgate
            have hact2 : ∀ τ₂, K2.activeCost (st, a_y) f τ₂ = (filterKernel P).activeCost (m, A, f_r, u_dir, a_y) f τ₂ := fun τ₂ => by
              dsimp [K2]; unfold accelFltKernel; dsimp only
              rw [HaltingKernel.activeCost_gate_true]
              · rw [HaltingKernel.activeCost_mapOut, HaltingKernel.activeCost_withInput, HaltingKernel.activeCost_comapIn]
                have : (st.1.1, st.1.2.1, st.1.2.2.1, dirUnit st.2.2.2.2.1, a_y) = (m, A, f_r, u_dir, a_y) := by
                  dsimp [u_dir]; rw [hinv.1]
                rw [this]
              · exact hgate
            rw [hbm2]; simp_rw [hact2]
            exact (hflt P hC_flt hf hgf href hfr_abs (dirUnit_isUnitOrZero st.2.2.2.2.1) ha_le).2.2.2
          · have hgate_f : (st.2.2.1 && @decide (‖a_y‖ ≤ fltMa) (Classical.propDecidable _)) = false := by
              rw [hal, @decide_eq_false (‖a_y‖ ≤ fltMa) (Classical.propDecidable _) ha_le]; rfl
            have hact0 : ∀ τ₂, K2.activeCost (st, a_y) f τ₂ = 0 := fun τ₂ => by
              dsimp [K2]; unfold accelFltKernel; dsimp only
              rw [HaltingKernel.activeCost_gate_false]; exact hgate_f
            simp_rw [hact0]; simp
            have := P.R_pos; have := P.L_pos; have := P.h_pos; positivity
        calc ∫ τ₁, _ ∂μ1 ≤ ∫ _τ₁, ((10 : ℝ) ^ (26 : ℕ) * (P.K : ℝ) * (d : ℝ) * P.R ^ 2 * P.L ^ 112 / P.h) ∂μ1 :=
              integral_mono_of_nonneg
                (Filter.Eventually.of_forall fun τ₁ => integral_nonneg fun τ₂ => K2.activeCost_nonneg _ hf τ₂)
                (integrable_const _) (Filter.Eventually.of_forall hpt_c2)
          _ = _ := by simp
      linarith
  · -- Already dead (`alive = false`): `0` plays and `V(st') = A_N = V(st)`!
    have half : st.2.2.1 = false := Bool.eq_false_iff.mpr hal
    refine ⟨?_, ?_⟩
    · have hpot_eq : ∀ τ, accelPot P H₁ u ((accelStepKernel P).output st τ) = accelPot P H₁ u st := fun τ => by
        unfold accelStepKernel
        obtain ⟨τ₁, τ₂, hcomp⟩ := HaltingKernel.exists_output_comp (accelSampKernel P) (accelFltKernel P) st τ
        rw [hcomp]
        have hq : (accelSampKernel P).output st τ₁ = (st, 0) := by
          unfold accelSampKernel; dsimp only; rw [HaltingKernel.output_gate_false]; exact half
        rw [hq]
        have hgf' : (st.2.2.1 && @decide (‖(0 : EuclideanSpace ℝ (Fin d))‖ ≤ fltMa) (Classical.propDecidable _)) = false := by
          rw [half]; rfl
        unfold accelFltKernel; dsimp only
        rw [HaltingKernel.output_gate_false]
        · unfold accelPot; simp [half]
        · exact hgf'
      simp_rw [hpot_eq]; rw [integral_const, probReal_univ, one_smul]
      linarith [show (0 : ℝ) ≤ 4 * (10 : ℝ) ^ (-4 : ℤ) * (P.K : ℝ) by positivity]
    · change ∫ τ, ((accelSampKernel P).comp (accelFltKernel P)).activeCost st f τ
          ∂canMeasure (((accelSampKernel P).comp (accelFltKernel P)).toBM st) f ≤ _
      rw [HaltingKernel.expected_activeCost_comp (accelSampKernel P) (accelFltKernel P) st hf]
      have hc1 : ∀ τ₁, (accelSampKernel P).activeCost st f τ₁ = 0 := fun τ₁ => by
        unfold accelSampKernel; dsimp only; rw [HaltingKernel.activeCost_gate_false]; exact half
      have hc2 : ∀ τ₁ τ₂, (accelFltKernel P).activeCost ((accelSampKernel P).output st τ₁) f τ₂ = 0 := fun τ₁ τ₂ => by
        have hq : (accelSampKernel P).output st τ₁ = (st, 0) := by
          unfold accelSampKernel; dsimp only; rw [HaltingKernel.output_gate_false]; exact half
        rw [hq]
        have hgf' : (st.2.2.1 && @decide (‖(0 : EuclideanSpace ℝ (Fin d))‖ ≤ fltMa) (Classical.propDecidable _)) = false := by
          rw [half]; rfl
        unfold accelFltKernel; dsimp only; rw [HaltingKernel.activeCost_gate_false]; exact hgf'
      simp_rw [hc1, hc2]; simp
      have h1 : 0 ≤ 12 * (d : ℝ) * P.R ^ 2 * P.κ ^ 2 * P.L ^ 208 / P.G *
          (3 / 2 + (802 / (P.K : ℝ) ^ 2) * accelPot P H₁ u st) := by
        have := P.R_pos; have := P.κ_ge_1000; have := P.L_pos; have := P.hG0; positivity
      have h2 : 0 ≤ (10 : ℝ) ^ (26 : ℕ) * (P.K : ℝ) * (d : ℝ) * P.R ^ 2 * P.L ^ 112 / P.h := by
        have := P.R_pos; have := P.L_pos; have := P.h_pos; positivity
      linarith

/-- **Full small-scale acceleration loop + final averaging spec** (`main.tex` lines 2045–2088). -/
lemma accel_loop_and_final_spec :
    ∃ C₀_lp : ℝ, (10 : ℝ) ^ (14 : ℕ) ≤ C₀_lp ∧
      ∀ {d : ℕ} (P : StageParams d), C₀_lp ≤ P.C₀ →
        ∀ {f : EuclideanSpace ℝ (Fin d) → ℝ}, IsConvexBoundedLoss f →
          ∀ {c m : EuclideanSpace ℝ (Fin d)} {A : Matrix (Fin d) (Fin d) ℝ} {f_r : ℝ},
            GoodFrame P f c m A →
            c ∈ UnitBall d → f c ≤ (⨅ x : UnitBall d, f x.1) + P.G →
            GoodRef P f m A f_r →
            let st₀ : AccelState d := ((m, A, f_r, c), (0, true, stageStartXi0 P c m A, 0, 0))
            let K_lf := (iterKernel (accelStepKernel P) (accelN P)).comp (accelFinalKernel P)
            let μ := canMeasure (K_lf.toBM st₀) f
            (∫ τ, (f (K_lf.output st₀ τ) - ⨅ x : UnitBall d, f x.1) ∂μ ≤ 0.02 * P.G) ∧
            (∫ τ, K_lf.activeCost st₀ f τ ∂μ ≤ (10 : ℝ) ^ (32 : ℕ) * (d : ℝ) ^ ((17 : ℝ) / 6) * P.L ^ 214 / P.G) := by
  obtain ⟨C₀_st, hC_st14, hstep_all⟩ := accel_1step_drift_and_cost
  obtain ⟨C₀_cut, _, hcut⟩ := cutoffH_properties
  obtain ⟨C₀_cs, _, hcs⟩ := comparison_set_properties
  obtain ⟨C₀_fa, _, hfa⟩ := finalAvgKernel_spec
  refine ⟨max C₀_st (max C₀_cut (max C₀_cs C₀_fa)), le_trans hC_st14 (le_max_left _ _),
    fun {d} P hC₀ {f} hf {c m} {A} {f_r} hgf hc_ball hfc href => ?_⟩
  intro st₀ K_lf μ
  have hC_st : C₀_st ≤ P.C₀ := le_trans (le_max_left _ _) hC₀
  have hC_cut : C₀_cut ≤ P.C₀ := le_trans (le_trans (le_max_left _ _) (le_max_right _ _)) hC₀
  have hC_cs : C₀_cs ≤ P.C₀ := le_trans (le_trans (le_max_left _ _) (le_trans (le_max_right _ _) (le_max_right _ _))) hC₀
  have hC_fa : C₀_fa ≤ P.C₀ := le_trans (le_trans (le_max_right _ _) (le_trans (le_max_right _ _) (le_max_right _ _))) hC₀
  obtain ⟨x₀, hx₀_ball, hx₀_min⟩ := radMin_attained hf P.hG0 P.hG1
  have ⟨_, _, _, _, _, hf0, hfd, hconv, hgn, hgl⟩ := hcut P hC_cut hf hgf
  have hObj := cutoffH1_smoothConvexObj P hf0 hfd hconv hgn hgl
  have ⟨hu_norm, hξ₀_norm, _, hJξ₀, _, _, _, _, _, _, _, _, _, _⟩ :=
    hcs P hC_cs hf hgf hc_ball hfc hx₀_ball hx₀_min href
  set H₁ := cutoffH1 P f m A
  set u := stageTargetU P x₀ m A
  set Ks := accelStepKernel P
  set N := accelN P
  have hK0 : (0 : ℝ) < P.K := stageK_pos P
  have hK1 : (1 : ℝ) ≤ P.K := stageK_ge_one P
  have hL1 := P.L_ge_one; have hG0 := P.hG0
  have hd0 : (0 : ℝ) < d := Nat.cast_pos.mpr (by have := P.hd; omega)
  have hd1 : (1 : ℝ) ≤ (d : ℝ) := Nat.one_le_cast.mpr P.hd
  -- Initial invariant at `st₀`:
  have hinv0 : AccelInv P c m A f_r 0 st₀ := by
    dsimp only [AccelInv, st₀]
    refine ⟨rfl, rfl, by simp [hK0.le], le_rfl, by simp, by simpa using hξ₀_norm, ?_⟩
    have hmax0 : max (0 : ℝ) (‖stageStartXi0 P c m A‖ - (P.K : ℝ)) = 0 := max_eq_left (by linarith)
    rw [hmax0]; simp
  have hinv_m : ∀ k τ, AccelInv P c m A f_r k ((iterKernel Ks k).output st₀ τ) := fun k τ =>
    iterKernel_preserves_indexed Ks (AccelInv P c m A f_r)
      (accelStepKernel_preserves_inv P c m A f_r) k st₀ hinv0 τ
  set M_cap : ℝ := (10 : ℝ) ^ (15 : ℕ) * (P.K : ℝ) ^ 4
  have hΦ_m : Measurable (fun st : AccelState d => min M_cap (max 0 (accelPot P H₁ u st))) :=
    measurable_const.min (measurable_const.max (measurable_accelPot P hObj u))
  -- Telescoping potential bound `∀ k ≤ N, E[V_k] ≤ 1.51 K² + k * (4 * 10⁻⁴ K)`:
  have htele : ∀ k : ℕ, k ≤ N →
      ∫ τ, accelPot P H₁ u ((iterKernel Ks k).output st₀ τ)
          ∂canMeasure ((iterKernel Ks k).toBM st₀) f ≤
        1.51 * (P.K : ℝ) ^ 2 + (k : ℝ) * (4 * (10 : ℝ) ^ (-4 : ℤ) * (P.K : ℝ)) := by
    intro k; induction k with
    | zero =>
        intro _
        have : IsProbabilityMeasure (canMeasure ((iterKernel Ks 0).toBM st₀) f) :=
          isProbabilityMeasure_canMeasure _ hf
        have h0 : ∀ τ : Transcript d ((samplerBudget P + filterBudget P) * 0), (iterKernel Ks 0).output st₀ τ = st₀ := fun _ => rfl
        simp_rw [h0]; rw [integral_const, probReal_univ, one_smul]
        unfold accelPot; dsimp only [st₀]
        simp only [↓reduceIte, accelA_zero, zero_sub, norm_neg, add_zero]
        have hu2 : ‖u‖ ^ 2 ≤ (P.K : ℝ) ^ 2 := pow_le_pow_left₀ (norm_nonneg _) hu_norm 2
        nlinarith [hJξ₀, hu2, sq_nonneg (P.K : ℝ)]
    | succ k ih =>
        intro hk_le
        have hk_lt : k < N := Nat.lt_of_succ_le hk_le
        have hcomp := HaltingKernel.integral_comp_out (iterKernel Ks k) Ks st₀ hf hΦ_m (C := M_cap)
          (fun st => by rw [abs_of_nonneg (le_min (by positivity) (le_max_left _ _))]; exact min_le_left _ _)
        have hcl_L : ∀ τ, min M_cap (max 0 (accelPot P H₁ u (((iterKernel Ks k).comp Ks).output st₀ τ))) =
            accelPot P H₁ u (((iterKernel Ks k).comp Ks).output st₀ τ) := fun τ => by
          have hinv_k1 : AccelInv P c m A f_r (k + 1) (((iterKernel Ks k).comp Ks).output st₀ τ) := hinv_m (k + 1) τ
          have ⟨hnn, hcap, _⟩ := accel_det_bounds P hObj hu_norm hξ₀_norm hJξ₀ hk_le hinv_k1
          rw [max_eq_right hnn, min_eq_right hcap]
        simp_rw [hcl_L] at hcomp
        change ∫ τ, accelPot P H₁ u (((iterKernel Ks k).comp Ks).output st₀ τ)
            ∂canMeasure (((iterKernel Ks k).comp Ks).toBM st₀) f ≤ _
        rw [hcomp]
        have hinner : ∀ τ₁, ∫ τ₂, min M_cap (max 0 (accelPot P H₁ u (Ks.output ((iterKernel Ks k).output st₀ τ₁) τ₂)))
              ∂canMeasure (Ks.toBM ((iterKernel Ks k).output st₀ τ₁)) f ≤
            accelPot P H₁ u ((iterKernel Ks k).output st₀ τ₁) + 4 * (10 : ℝ) ^ (-4 : ℤ) * (P.K : ℝ) := fun τ₁ => by
          have hst := hinv_m k τ₁
          have hcl_R : ∀ τ₂, min M_cap (max 0 (accelPot P H₁ u (Ks.output ((iterKernel Ks k).output st₀ τ₁) τ₂))) =
              accelPot P H₁ u (Ks.output ((iterKernel Ks k).output st₀ τ₁) τ₂) := fun τ₂ => by
            have ⟨hnn, hcap, _⟩ := accel_det_bounds P hObj hu_norm hξ₀_norm hJξ₀ hk_le
              (accelStepKernel_preserves_inv P c m A f_r k _ hst τ₂)
            rw [max_eq_right hnn, min_eq_right hcap]
          simp_rw [hcl_R]
          exact (hstep_all P hC_st hf hgf hc_ball hfc hx₀_ball hx₀_min href hk_lt hst).1
        have : IsProbabilityMeasure (canMeasure ((iterKernel Ks k).toBM st₀) f) :=
          isProbabilityMeasure_canMeasure _ hf
        have hLHS_i : Integrable (fun τ₁ => ∫ τ₂, min M_cap (max 0 (accelPot P H₁ u (Ks.output ((iterKernel Ks k).output st₀ τ₁) τ₂)))
              ∂canMeasure (Ks.toBM ((iterKernel Ks k).output st₀ τ₁)) f)
            (canMeasure ((iterKernel Ks k).toBM st₀) f) := by
          have hm_ex := Ks.measurable_expected_fn hf (fun p => min M_cap (max 0 (accelPot P H₁ u p.2)))
            (hΦ_m.comp measurable_snd)
          refine Integrable.of_bound (hm_ex.comp ((iterKernel Ks k).measurable_output_at st₀)).aestronglyMeasurable
            M_cap (Filter.Eventually.of_forall fun τ₁ => ?_)
          have : IsProbabilityMeasure (canMeasure (Ks.toBM ((iterKernel Ks k).output st₀ τ₁)) f) :=
            isProbabilityMeasure_canMeasure _ hf
          rw [Real.norm_eq_abs, abs_of_nonneg (integral_nonneg fun _ => le_min (by positivity) (le_max_left _ _))]
          calc _ ≤ ∫ _τ₂, M_cap ∂_ := integral_mono_of_nonneg
                (Filter.Eventually.of_forall fun _ => le_min (by positivity) (le_max_left _ _))
                (integrable_const _) (Filter.Eventually.of_forall fun _ => min_le_left _ _)
            _ = M_cap := by simp
        have hVm_int : Integrable (fun τ₁ => accelPot P H₁ u ((iterKernel Ks k).output st₀ τ₁))
            (canMeasure ((iterKernel Ks k).toBM st₀) f) :=
          Integrable.of_bound ((measurable_accelPot P hObj u).comp ((iterKernel Ks k).measurable_output_at st₀)).aestronglyMeasurable
            M_cap (Filter.Eventually.of_forall fun τ₁ => by
              have ⟨hnn, hcap, _⟩ := accel_det_bounds P hObj hu_norm hξ₀_norm hJξ₀ hk_lt.le (hinv_m k τ₁)
              rw [Real.norm_eq_abs, abs_of_nonneg hnn]; exact hcap)
        have hmono := integral_mono hLHS_i (hVm_int.add (integrable_const _)) hinner
        dsimp only [Pi.add_apply] at hmono
        rw [integral_add hVm_int (integrable_const _), integral_const, probReal_univ, one_smul] at hmono
        have hih := ih hk_lt.le
        have hdist : (((k + 1 : ℕ) : ℝ)) * (4 * (10 : ℝ) ^ (-4 : ℤ) * (P.K : ℝ)) =
            (k : ℝ) * (4 * (10 : ℝ) ^ (-4 : ℤ) * (P.K : ℝ)) + 4 * (10 : ℝ) ^ (-4 : ℤ) * (P.K : ℝ) := by
          push_cast; ring
        exact le_trans hmono (le_trans (add_le_add hih (le_rfl : 4 * (10 : ℝ) ^ (-4 : ℤ) * (P.K : ℝ) ≤ _))
          (by rw [hdist, add_assoc]))
  have hVN_le : ∀ k ≤ N, ∫ τ, accelPot P H₁ u ((iterKernel Ks k).output st₀ τ)
        ∂canMeasure ((iterKernel Ks k).toBM st₀) f ≤ 1.67 * (P.K : ℝ) ^ 2 := fun k hk => by
    have h1 := htele k hk
    have hkR : (k : ℝ) ≤ 400 * (P.K : ℝ) := by
      have : (k : ℝ) ≤ (N : ℝ) := Nat.cast_le.mpr hk
      dsimp [N] at this; unfold accelN at this; push_cast at this; exact this
    nlinarith [h1, hkR, hK0]
  -- Telescoping active cost of `iterKernel Ks k`:
  set C_step : ℝ := 12 * (d : ℝ) * P.R ^ 2 * P.κ ^ 2 * P.L ^ 208 / P.G * (3 / 2 + 802 * 1.67) +
      (10 : ℝ) ^ (26 : ℕ) * (P.K : ℝ) * (d : ℝ) * P.R ^ 2 * P.L ^ 112 / P.h
  have hcost_m : ∀ k : ℕ, k ≤ N →
      ∫ τ, (iterKernel Ks k).activeCost st₀ f τ ∂canMeasure ((iterKernel Ks k).toBM st₀) f ≤ (k : ℝ) * C_step := by
    intro k; induction k with
    | zero =>
        intro _
        have h0 : ∀ τ : Transcript d ((samplerBudget P + filterBudget P) * 0), (iterKernel Ks 0).activeCost st₀ f τ = 0 := fun _ => by
          unfold HaltingKernel.activeCost; simp
        simp_rw [h0]; simp
    | succ k ih =>
        intro hk_le
        have hk_lt : k < N := Nat.lt_of_succ_le hk_le
        change ∫ τ, ((iterKernel Ks k).comp Ks).activeCost st₀ f τ
            ∂canMeasure (((iterKernel Ks k).comp Ks).toBM st₀) f ≤ _
        rw [HaltingKernel.expected_activeCost_comp (iterKernel Ks k) Ks st₀ hf]
        have : IsProbabilityMeasure (canMeasure ((iterKernel Ks k).toBM st₀) f) :=
          isProbabilityMeasure_canMeasure _ hf
        have hVm_int : Integrable (fun τ₁ => accelPot P H₁ u ((iterKernel Ks k).output st₀ τ₁))
            (canMeasure ((iterKernel Ks k).toBM st₀) f) :=
          Integrable.of_bound ((measurable_accelPot P hObj u).comp ((iterKernel Ks k).measurable_output_at st₀)).aestronglyMeasurable
            M_cap (Filter.Eventually.of_forall fun τ₁ => by
              have ⟨hnn, hcap, _⟩ := accel_det_bounds P hObj hu_norm hξ₀_norm hJξ₀ hk_lt.le (hinv_m k τ₁)
              rw [Real.norm_eq_abs, abs_of_nonneg hnn]; exact hcap)
        set B_s : ℝ := 12 * (d : ℝ) * P.R ^ 2 * P.κ ^ 2 * P.L ^ 208 / P.G
        set B_f : ℝ := (10 : ℝ) ^ (26 : ℕ) * (P.K : ℝ) * (d : ℝ) * P.R ^ 2 * P.L ^ 112 / P.h
        have hB_s_nn : 0 ≤ B_s := by have := P.R_pos; have := P.κ_ge_1000; positivity
        have hRHS_in : Integrable (fun τ₁ => 3 / 2 + (802 / (P.K : ℝ) ^ 2) * accelPot P H₁ u ((iterKernel Ks k).output st₀ τ₁))
            (canMeasure ((iterKernel Ks k).toBM st₀) f) :=
          (integrable_const _).add (hVm_int.const_mul _)
        have hRHS_int : Integrable (fun τ₁ => B_s * (3 / 2 + (802 / (P.K : ℝ) ^ 2) * accelPot P H₁ u ((iterKernel Ks k).output st₀ τ₁)) + B_f)
            (canMeasure ((iterKernel Ks k).toBM st₀) f) :=
          (hRHS_in.const_mul B_s).add (integrable_const B_f)
        have hstep_c : ∫ τ₁, (∫ τ₂, Ks.activeCost ((iterKernel Ks k).output st₀ τ₁) f τ₂
              ∂canMeasure (Ks.toBM ((iterKernel Ks k).output st₀ τ₁)) f)
              ∂canMeasure ((iterKernel Ks k).toBM st₀) f ≤ C_step := by
          have h1 := integral_mono_of_nonneg
            (Filter.Eventually.of_forall fun τ₁ => integral_nonneg fun τ₂ => Ks.activeCost_nonneg _ hf τ₂)
            hRHS_int (Filter.Eventually.of_forall fun τ₁ =>
              (hstep_all P hC_st hf hgf hc_ball hfc hx₀_ball hx₀_min href hk_lt (hinv_m k τ₁)).2)
          rw [integral_add (hRHS_in.const_mul B_s) (integrable_const B_f),
            integral_const_mul, integral_add (integrable_const _) (hVm_int.const_mul _),
            integral_const, probReal_univ, one_smul, integral_const_mul, integral_const, probReal_univ, one_smul] at h1
          have hVm_le := hVN_le k hk_lt.le
          have hmulV : (802 / (P.K : ℝ) ^ 2) * ∫ τ₁, accelPot P H₁ u ((iterKernel Ks k).output st₀ τ₁)
                ∂canMeasure ((iterKernel Ks k).toBM st₀) f ≤ 802 * 1.67 := by
            calc _ ≤ (802 / (P.K : ℝ) ^ 2) * (1.67 * (P.K : ℝ) ^ 2) := mul_le_mul_of_nonneg_left hVm_le (by positivity)
              _ = 802 * 1.67 := by field_simp [hK0.ne']
          have h2 := mul_le_mul_of_nonneg_left (by linarith only [hmulV] :
            3 / 2 + (802 / (P.K : ℝ) ^ 2) * ∫ τ₁, accelPot P H₁ u ((iterKernel Ks k).output st₀ τ₁)
              ∂canMeasure ((iterKernel Ks k).toBM st₀) f ≤ 3 / 2 + 802 * 1.67) hB_s_nn
          change _ ≤ B_s * (3 / 2 + 802 * 1.67) + B_f
          linarith only [h1, h2]
        have hih := ih hk_lt.le
        have hdist : (((k + 1 : ℕ) : ℝ)) * C_step = (k : ℝ) * C_step + C_step := by push_cast; ring
        exact le_trans (add_le_add hih hstep_c) (by linarith only [hdist])
  -- Now compose with `accelFinalKernel P` for BOTH output suboptimality and final activeCost!
  set μN := canMeasure ((iterKernel Ks N).toBM st₀) f
  have : IsProbabilityMeasure μN := isProbabilityMeasure_canMeasure _ hf
  have hVN_int : Integrable (fun τ₁ => accelPot P H₁ u ((iterKernel Ks N).output st₀ τ₁)) μN :=
    Integrable.of_bound ((measurable_accelPot P hObj u).comp ((iterKernel Ks N).measurable_output_at st₀)).aestronglyMeasurable
      M_cap (Filter.Eventually.of_forall fun τ₁ => by
        have ⟨hnn, hcap, _⟩ := accel_det_bounds P hObj hu_norm hξ₀_norm hJξ₀ le_rfl (hinv_m N τ₁)
        rw [Real.norm_eq_abs, abs_of_nonneg hnn]; exact hcap)
  have hbdd_f : BddBelow (Set.range fun x : UnitBall d => f x.1) :=
    ⟨0, by rintro _ ⟨x, rfl⟩; exact (hf.2.2 x.1 x.2).1⟩
  have hinf_nn : 0 ≤ ⨅ x : UnitBall d, f x.1 := Real.iInf_nonneg fun x => (hf.2.2 x.1 x.2).1
  refine ⟨?_, ?_⟩
  · -- (1) Output suboptimality `≤ 0.02 * P.G`:
    have hcomp_out := HaltingKernel.integral_comp_out (iterKernel Ks N) (accelFinalKernel P) st₀ hf
      (Φ := fun x => min 1 (max 0 (f x - ⨅ y : UnitBall d, f y.1)))
      (measurable_const.min (measurable_const.max (hf.1.sub measurable_const)))
      (C := 1) (fun x => by rw [abs_of_nonneg (le_min zero_le_one (le_max_left _ _))]; exact min_le_left _ _)
    have hcl_out : ∀ x ∈ UnitBall d, min 1 (max 0 (f x - ⨅ y : UnitBall d, f y.1)) = f x - ⨅ y : UnitBall d, f y.1 := fun x hx => by
      have hnn : 0 ≤ f x - ⨅ y : UnitBall d, f y.1 := sub_nonneg.mpr (ciInf_le hbdd_f ⟨x, hx⟩)
      have hle1 : f x - ⨅ y : UnitBall d, f y.1 ≤ 1 := by linarith [(hf.2.2 x hx).2]
      rw [max_eq_right hnn, min_eq_right hle1]
    have hcl_L : ∀ τ, min 1 (max 0 (f (((iterKernel Ks N).comp (accelFinalKernel P)).output st₀ τ) - ⨅ y : UnitBall d, f y.1)) =
        f (((iterKernel Ks N).comp (accelFinalKernel P)).output st₀ τ) - ⨅ y : UnitBall d, f y.1 := fun τ => by
      apply hcl_out
      obtain ⟨τ₁, τ₂, h⟩ := HaltingKernel.exists_output_comp (iterKernel Ks N) (accelFinalKernel P) st₀ τ
      rw [h]; exact accelFinalKernel_output_mem P _ _
    simp_rw [hcl_L] at hcomp_out
    change ∫ τ, (f (((iterKernel Ks N).comp (accelFinalKernel P)).output st₀ τ) - ⨅ x : UnitBall d, f x.1)
        ∂canMeasure (((iterKernel Ks N).comp (accelFinalKernel P)).toBM st₀) f ≤ _
    rw [hcomp_out]
    have hpt_f : ∀ τ₁, ∫ τ₂, min 1 (max 0 (f ((accelFinalKernel P).output ((iterKernel Ks N).output st₀ τ₁) τ₂) -
            ⨅ y : UnitBall d, f y.1)) ∂canMeasure ((accelFinalKernel P).toBM ((iterKernel Ks N).output st₀ τ₁)) f ≤
        P.G * ((1 + (10 : ℝ) ^ (-4 : ℤ)) * (accelPot P H₁ u ((iterKernel Ks N).output st₀ τ₁) / (101 * (P.K : ℝ) ^ 2)) +
          (10 : ℝ) ^ (-4 : ℤ)) := fun τ₁ => by
      set stN := (iterKernel Ks N).output st₀ τ₁
      have hinvN := hinv_m N τ₁
      have hcl_R : ∀ τ₂, min 1 (max 0 (f ((accelFinalKernel P).output stN τ₂) - ⨅ y : UnitBall d, f y.1)) =
          f ((accelFinalKernel P).output stN τ₂) - ⨅ y : UnitBall d, f y.1 := fun τ₂ =>
        hcl_out _ (accelFinalKernel_output_mem P stN τ₂)
      simp_rw [hcl_R]
      cases hal : stN.2.2.1
      · -- Aborted: outputs `radBallProj 1 c = c` with `f c - f_* ≤ P.G` and `accelPot stN = 101 K²`!
        have : IsProbabilityMeasure (canMeasure ((accelFinalKernel P).toBM stN) f) := isProbabilityMeasure_canMeasure _ hf
        have hout_c : ∀ τ₂, (accelFinalKernel P).output stN τ₂ = c := fun τ₂ => by
          unfold accelFinalKernel
          rw [HaltingKernel.output_gate_false]
          · rw [hinvN.1]; unfold radBallProj
            have hc1 : ‖c‖ ≤ 1 := by simpa [UnitBall, Metric.mem_closedBall, dist_zero_right] using hc_ball
            simp [hc1]
          · exact hal
        simp_rw [hout_c]; rw [integral_const, probReal_univ, one_smul]
        have hpot_N : accelPot P H₁ u stN = 101 * (P.K : ℝ) ^ 2 := by
          unfold accelPot; simp only [hal, Bool.false_eq_true, ↓reduceIte, accelA_end]
        rw [hpot_N, div_self (by positivity)]
        have h10 : (0 : ℝ) ≤ (10 : ℝ) ^ (-4 : ℤ) := by norm_num
        nlinarith only [hfc, hG0, h10]
      · -- Alive: calls `finalAvgKernel P`!
        have hbm_fa : (accelFinalKernel P).toBM stN = (finalAvgKernel P).toBM (m, A, stN.2.2.2.1) := by
          unfold accelFinalKernel
          rw [HaltingKernel.toBM_gate_true]
          · rw [HaltingKernel.toBM_comapIn]
            have : (stN.1.1, stN.1.2.1, stN.2.2.2.1) = (m, A, stN.2.2.2.1) := by rw [hinvN.1]
            rw [this]
          · exact hal
        have hout_fa : ∀ τ₂, (accelFinalKernel P).output stN τ₂ = (finalAvgKernel P).output (m, A, stN.2.2.2.1) τ₂ := fun τ₂ => by
          unfold accelFinalKernel
          rw [HaltingKernel.output_gate_true]
          · rw [HaltingKernel.output_comapIn]
            have : (stN.1.1, stN.1.2.1, stN.2.2.2.1) = (m, A, stN.2.2.2.1) := by rw [hinvN.1]
            rw [this]
          · exact hal
        rw [hbm_fa]; simp_rw [hout_fa]
        have hfa_bd := (hfa P hC_fa hf hgf stN.2.2.2.1).2.1
        have hJ_le_V : potJ H₁ (potTheta P) stN.2.2.2.1 ≤ accelPot P H₁ u stN / (101 * (P.K : ℝ) ^ 2) := by
          rw [le_div_iff₀ (by positivity)]
          have hN_eq : stN.2.1 = accelN P := hinvN.2.1
          have hpot_N : accelPot P H₁ u stN =
              101 * (P.K : ℝ) ^ 2 * potJ H₁ (potTheta P) stN.2.2.2.1 + (1 / 2 : ℝ) * ‖stN.2.2.2.2.1 - u‖ ^ 2 + stN.2.2.2.2.2 := by
            unfold accelPot; rw [hal, hN_eq]; simp only [↓reduceIte, accelA_end]
          linarith only [hpot_N, sq_nonneg ‖stN.2.2.2.2.1 - u‖, hinvN.2.2.2.1]
        have h10 : (0 : ℝ) ≤ (10 : ℝ) ^ (-4 : ℤ) := by norm_num
        exact le_trans hfa_bd (mul_le_mul_of_nonneg_left (by nlinarith only [hJ_le_V, h10]) hG0.le)
    have hRHS_int : Integrable (fun τ₁ =>
        P.G * ((1 + (10 : ℝ) ^ (-4 : ℤ)) * (accelPot P H₁ u ((iterKernel Ks N).output st₀ τ₁) / (101 * (P.K : ℝ) ^ 2)) +
          (10 : ℝ) ^ (-4 : ℤ))) μN :=
      (((hVN_int.div_const _).const_mul _).add (integrable_const _)).const_mul _
    have hmono := integral_mono_of_nonneg
      (Filter.Eventually.of_forall fun τ₁ => integral_nonneg fun τ₂ => le_min zero_le_one (le_max_left _ _))
      hRHS_int (Filter.Eventually.of_forall hpt_f)
    rw [integral_const_mul, integral_add ((hVN_int.div_const _).const_mul _) (integrable_const _),
      integral_const_mul, integral_div, integral_const, probReal_univ, one_smul] at hmono
    have hdiv_le : (∫ τ₁, accelPot P H₁ u ((iterKernel Ks N).output st₀ τ₁) ∂μN) / (101 * (P.K : ℝ) ^ 2) ≤ 1.67 / 101 := by
      calc _ ≤ (1.67 * (P.K : ℝ) ^ 2) / (101 * (P.K : ℝ) ^ 2) := div_le_div_of_nonneg_right (hVN_le N le_rfl) (by positivity)
        _ = 1.67 / 101 := by field_simp [hK0.ne']
    have hnum : (1 + (10 : ℝ) ^ (-4 : ℤ)) * (1.67 / 101) + (10 : ℝ) ^ (-4 : ℤ) ≤ 0.02 := by norm_num
    have h10 : (0 : ℝ) ≤ (10 : ℝ) ^ (-4 : ℤ) := by norm_num
    calc _ ≤ P.G * ((1 + (10 : ℝ) ^ (-4 : ℤ)) * (1.67 / 101) + (10 : ℝ) ^ (-4 : ℤ)) :=
          le_trans hmono (mul_le_mul_of_nonneg_left (by nlinarith only [hdiv_le, h10]) hG0.le)
      _ ≤ P.G * 0.02 := mul_le_mul_of_nonneg_left hnum hG0.le
      _ = 0.02 * P.G := by ring
  · -- (2) Total loop + final active cost `≤ 10^{32} d^{17/6} L^{214} / G`:
    change ∫ τ, ((iterKernel Ks N).comp (accelFinalKernel P)).activeCost st₀ f τ
        ∂canMeasure (((iterKernel Ks N).comp (accelFinalKernel P)).toBM st₀) f ≤ _
    rw [HaltingKernel.expected_activeCost_comp (iterKernel Ks N) (accelFinalKernel P) st₀ hf]
    have hloop_c := hcost_m N le_rfl
    have hfinal_c : ∫ τ₁, (∫ τ₂, (accelFinalKernel P).activeCost ((iterKernel Ks N).output st₀ τ₁) f τ₂
          ∂canMeasure ((accelFinalKernel P).toBM ((iterKernel Ks N).output st₀ τ₁)) f) ∂μN ≤
        12 * (d : ℝ) * P.R ^ 2 * P.κ ^ 2 * P.L ^ 208 / P.G * 2 := by
      set B_s : ℝ := 12 * (d : ℝ) * P.R ^ 2 * P.κ ^ 2 * P.L ^ 208 / P.G
      have hB_nn : 0 ≤ B_s := by have := P.R_pos; have := P.κ_ge_1000; positivity
      have hpt_fc : ∀ τ₁, ∫ τ₂, (accelFinalKernel P).activeCost ((iterKernel Ks N).output st₀ τ₁) f τ₂
            ∂canMeasure ((accelFinalKernel P).toBM ((iterKernel Ks N).output st₀ τ₁)) f ≤
          B_s * (1 + accelPot P H₁ u ((iterKernel Ks N).output st₀ τ₁) / (101 * (P.K : ℝ) ^ 2)) := fun τ₁ => by
        set stN := (iterKernel Ks N).output st₀ τ₁
        have hinvN := hinv_m N τ₁
        cases hal : stN.2.2.1
        · have h0 : ∀ τ₂, (accelFinalKernel P).activeCost stN f τ₂ = 0 := fun τ₂ => by
            unfold accelFinalKernel; rw [HaltingKernel.activeCost_gate_false]; exact hal
          simp_rw [h0]; simp
          have ⟨hnn, _, _⟩ := accel_det_bounds P hObj hu_norm hξ₀_norm hJξ₀ le_rfl hinvN
          exact mul_nonneg hB_nn (by positivity)
        · have hbm_fa : (accelFinalKernel P).toBM stN = (finalAvgKernel P).toBM (m, A, stN.2.2.2.1) := by
            unfold accelFinalKernel
            rw [HaltingKernel.toBM_gate_true]
            · rw [HaltingKernel.toBM_comapIn]
              have : (stN.1.1, stN.1.2.1, stN.2.2.2.1) = (m, A, stN.2.2.2.1) := by rw [hinvN.1]
              rw [this]
            · exact hal
          have hact_fa : ∀ τ₂, (accelFinalKernel P).activeCost stN f τ₂ = (finalAvgKernel P).activeCost (m, A, stN.2.2.2.1) f τ₂ := fun τ₂ => by
            unfold accelFinalKernel
            rw [HaltingKernel.activeCost_gate_true]
            · rw [HaltingKernel.activeCost_comapIn]
              have : (stN.1.1, stN.1.2.1, stN.2.2.2.1) = (m, A, stN.2.2.2.1) := by rw [hinvN.1]
              rw [this]
            · exact hal
          rw [hbm_fa]; simp_rw [hact_fa]
          have hJ_le_V : potJ H₁ (potTheta P) stN.2.2.2.1 ≤ accelPot P H₁ u stN / (101 * (P.K : ℝ) ^ 2) := by
            rw [le_div_iff₀ (by positivity)]
            have hN_eq : stN.2.1 = accelN P := hinvN.2.1
            have hpot_N : accelPot P H₁ u stN =
                101 * (P.K : ℝ) ^ 2 * potJ H₁ (potTheta P) stN.2.2.2.1 + (1 / 2 : ℝ) * ‖stN.2.2.2.2.1 - u‖ ^ 2 + stN.2.2.2.2.2 := by
              unfold accelPot; rw [hal, hN_eq]; simp only [↓reduceIte, accelA_end]
            linarith only [hpot_N, sq_nonneg ‖stN.2.2.2.2.1 - u‖, hinvN.2.2.2.1]
          exact le_trans (hfa P hC_fa hf hgf stN.2.2.2.1).2.2 (mul_le_mul_of_nonneg_left (by linarith only [hJ_le_V]) hB_nn)
      have hRHS_i : Integrable (fun τ₁ => B_s * (1 + accelPot P H₁ u ((iterKernel Ks N).output st₀ τ₁) / (101 * (P.K : ℝ) ^ 2))) μN :=
        ((integrable_const _).add (hVN_int.div_const _)).const_mul _
      have hmono := integral_mono_of_nonneg
        (Filter.Eventually.of_forall fun τ₁ => integral_nonneg fun τ₂ => (accelFinalKernel P).activeCost_nonneg _ hf τ₂)
        hRHS_i (Filter.Eventually.of_forall hpt_fc)
      rw [integral_const_mul, integral_add (integrable_const _) (hVN_int.div_const _),
        integral_const, probReal_univ, one_smul, integral_div] at hmono
      have hdiv_le : (∫ τ₁, accelPot P H₁ u ((iterKernel Ks N).output st₀ τ₁) ∂μN) / (101 * (P.K : ℝ) ^ 2) ≤ 1 := by
        calc _ ≤ (1.67 * (P.K : ℝ) ^ 2) / (101 * (P.K : ℝ) ^ 2) := div_le_div_of_nonneg_right (hVN_le N le_rfl) (by positivity)
          _ = 1.67 / 101 := by field_simp [hK0.ne']
          _ ≤ 1 := by norm_num
      exact le_trans hmono (mul_le_mul_of_nonneg_left (by linarith) hB_nn)
    -- Simplify powers of `d`, `R`, `κ`, `K`, `h`, `L` cleanly into `d^{17/6} L^{214} / G`!
    have hR2 : P.R ^ 2 = (d : ℝ) := Real.sq_sqrt hd0.le
    have hκ2 : P.κ ^ 2 = (10 : ℝ) ^ (6 : ℕ) * (d : ℝ) ^ ((1 : ℝ) / 3) := by
      unfold StageParams.κ
      rw [mul_pow, ← Real.rpow_natCast ((d : ℝ) ^ ((1 : ℝ) / 6)) 2, ← Real.rpow_mul hd0.le]
      norm_num
    have hK_le := stageK_le_two_sqrt_d_L6 P
    have hK2_le : (P.K : ℝ) ^ 2 ≤ 4 * (d : ℝ) * P.L ^ 12 := by
      have hsq := pow_le_pow_left₀ hK0.le hK_le 2
      rw [mul_pow, mul_pow, Real.sq_sqrt hd0.le] at hsq
      linarith [show 2 ^ 2 * (d : ℝ) * (P.L ^ 6) ^ 2 = 4 * (d : ℝ) * P.L ^ 12 by ring]
    have hterm_sp_base : (d : ℝ) * P.R ^ 2 * P.κ ^ 2 * Real.sqrt (d : ℝ) = (10 : ℝ) ^ (6 : ℕ) * (d : ℝ) ^ ((17 : ℝ) / 6) := by
      rw [hR2, hκ2, Real.sqrt_eq_rpow]
      calc (d : ℝ) * (d : ℝ) * ((10 : ℝ) ^ (6 : ℕ) * (d : ℝ) ^ ((1 : ℝ) / 3)) * (d : ℝ) ^ ((1 : ℝ) / 2)
          = (10 : ℝ) ^ (6 : ℕ) * ((d : ℝ) ^ (1 : ℝ) * (d : ℝ) ^ (1 : ℝ) * (d : ℝ) ^ ((1 : ℝ) / 3) * (d : ℝ) ^ ((1 : ℝ) / 2)) := by
            rw [Real.rpow_one]; ring
        _ = (10 : ℝ) ^ (6 : ℕ) * (d : ℝ) ^ ((1 : ℝ) + 1 + 1 / 3 + 1 / 2) := by
            rw [← Real.rpow_add hd0, ← Real.rpow_add hd0, ← Real.rpow_add hd0]
        _ = (10 : ℝ) ^ (6 : ℕ) * (d : ℝ) ^ ((17 : ℝ) / 6) := by norm_num
    have hterm_flt_base : (d : ℝ) * (d : ℝ) * P.R ^ 2 / P.h = 100 * (d : ℝ) ^ ((17 : ℝ) / 6) / P.G := by
      rw [hR2]; unfold StageParams.h
      have hsub : (d : ℝ) ^ (3 : ℝ) / (d : ℝ) ^ ((1 : ℝ) / 6) = (d : ℝ) ^ ((17 : ℝ) / 6) := by
        rw [← Real.rpow_sub hd0]; norm_num
      have hd3 : (d : ℝ) * (d : ℝ) * (d : ℝ) = (d : ℝ) ^ (3 : ℝ) := by
        rw [show (3 : ℝ) = ((3 : ℕ) : ℝ) by norm_num, Real.rpow_natCast]; ring
      rw [hd3]
      calc (d : ℝ) ^ (3 : ℝ) / ((d : ℝ) ^ ((1 : ℝ) / 6) * P.G / 100)
          = 100 * ((d : ℝ) ^ (3 : ℝ) / (d : ℝ) ^ ((1 : ℝ) / 6)) / P.G := by
            have h1 := (Real.rpow_pos_of_pos hd0 ((1 : ℝ) / 6)).ne'
            field_simp [h1, hG0.ne']
        _ = 100 * (d : ℝ) ^ ((17 : ℝ) / 6) / P.G := by rw [hsub]
    have hL124 : P.L ^ 124 ≤ P.L ^ 214 := pow_le_pow_right₀ hL1 (by norm_num)
    have hL208 : P.L ^ 208 ≤ P.L ^ 214 := pow_le_pow_right₀ hL1 (by norm_num)
    have hsq1 : 1 ≤ Real.sqrt (d : ℝ) := Real.one_le_sqrt.mpr hd1
    have hN_sp : (N : ℝ) * (12 * (d : ℝ) * P.R ^ 2 * P.κ ^ 2 * P.L ^ 208 / P.G * (3 / 2 + 802 * 1.67)) ≤
        (10 : ℝ) ^ (14 : ℕ) * (d : ℝ) ^ ((17 : ℝ) / 6) * P.L ^ 214 / P.G := by
      have hN_le : (N : ℝ) ≤ 800 * Real.sqrt (d : ℝ) * P.L ^ 6 := by
        dsimp [N]; unfold accelN; push_cast; linarith
      calc _ ≤ (800 * Real.sqrt (d : ℝ) * P.L ^ 6) *
            (12 * (d : ℝ) * P.R ^ 2 * P.κ ^ 2 * P.L ^ 208 / P.G * (3 / 2 + 802 * 1.67)) :=
          mul_le_mul_of_nonneg_right hN_le (by have := P.R_pos; have := P.κ_ge_1000; positivity)
        _ = (800 * 12 * (3 / 2 + 802 * 1.67)) * ((d : ℝ) * P.R ^ 2 * P.κ ^ 2 * Real.sqrt (d : ℝ)) * P.L ^ 214 / P.G := by ring
        _ = (800 * 12 * (3 / 2 + 802 * 1.67) * (10 : ℝ) ^ (6 : ℕ)) * (d : ℝ) ^ ((17 : ℝ) / 6) * P.L ^ 214 / P.G := by
            rw [hterm_sp_base]; ring
        _ ≤ (10 : ℝ) ^ (14 : ℕ) * (d : ℝ) ^ ((17 : ℝ) / 6) * P.L ^ 214 / P.G := by
            refine div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right (by norm_num) (by positivity)) (by positivity)) hG0.le
    have hN_flt : (N : ℝ) * ((10 : ℝ) ^ (26 : ℕ) * (P.K : ℝ) * (d : ℝ) * P.R ^ 2 * P.L ^ 112 / P.h) ≤
        2 * (10 : ℝ) ^ (31 : ℕ) * (d : ℝ) ^ ((17 : ℝ) / 6) * P.L ^ 214 / P.G := by
      have hNK : (N : ℝ) * (P.K : ℝ) = 400 * (P.K : ℝ) ^ 2 := by dsimp [N]; unfold accelN; push_cast; ring
      calc (N : ℝ) * ((10 : ℝ) ^ (26 : ℕ) * (P.K : ℝ) * (d : ℝ) * P.R ^ 2 * P.L ^ 112 / P.h)
          = (10 : ℝ) ^ (26 : ℕ) * ((N : ℝ) * (P.K : ℝ)) * (d : ℝ) * P.R ^ 2 * P.L ^ 112 / P.h := by ring
        _ = 400 * (10 : ℝ) ^ (26 : ℕ) * (P.K : ℝ) ^ 2 * (d : ℝ) * P.R ^ 2 * P.L ^ 112 / P.h := by rw [hNK]; ring
        _ ≤ 400 * (10 : ℝ) ^ (26 : ℕ) * (4 * (d : ℝ) * P.L ^ 12) * (d : ℝ) * P.R ^ 2 * P.L ^ 112 / P.h := by
            refine div_le_div_of_nonneg_right ?_ P.h_pos.le
            exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right
              (mul_le_mul_of_nonneg_left hK2_le (by positivity)) hd0.le) (sq_nonneg _)) (by positivity)
        _ = 1600 * (10 : ℝ) ^ (26 : ℕ) * ((d : ℝ) * (d : ℝ) * P.R ^ 2 / P.h) * P.L ^ 124 := by ring
        _ = 1600 * (10 : ℝ) ^ (26 : ℕ) * (100 * (d : ℝ) ^ ((17 : ℝ) / 6) / P.G) * P.L ^ 124 := by rw [hterm_flt_base]
        _ = 160000 * (10 : ℝ) ^ (26 : ℕ) * (d : ℝ) ^ ((17 : ℝ) / 6) * P.L ^ 124 / P.G := by ring
        _ ≤ 2 * (10 : ℝ) ^ (31 : ℕ) * (d : ℝ) ^ ((17 : ℝ) / 6) * P.L ^ 214 / P.G := by
            refine div_le_div_of_nonneg_right ?_ hG0.le
            exact mul_le_mul (mul_le_mul_of_nonneg_right (by norm_num) (by positivity)) hL124 (by positivity) (by positivity)
    have hfin_sp : 12 * (d : ℝ) * P.R ^ 2 * P.κ ^ 2 * P.L ^ 208 / P.G * 2 ≤
        (10 : ℝ) ^ (9 : ℕ) * (d : ℝ) ^ ((17 : ℝ) / 6) * P.L ^ 214 / P.G := by
      calc 12 * (d : ℝ) * P.R ^ 2 * P.κ ^ 2 * P.L ^ 208 / P.G * 2
          = 24 * ((d : ℝ) * P.R ^ 2 * P.κ ^ 2) * P.L ^ 208 / P.G := by ring
        _ ≤ 24 * ((d : ℝ) * P.R ^ 2 * P.κ ^ 2 * Real.sqrt (d : ℝ)) * P.L ^ 214 / P.G := by
            refine div_le_div_of_nonneg_right ?_ hG0.le
            have h1 : (d : ℝ) * P.R ^ 2 * P.κ ^ 2 ≤ (d : ℝ) * P.R ^ 2 * P.κ ^ 2 * Real.sqrt (d : ℝ) :=
              le_mul_of_one_le_right (by have := P.R_pos; have := P.κ_ge_1000; positivity) hsq1
            have h2 := mul_le_mul h1 hL208 (by positivity) (by have := P.R_pos; have := P.κ_ge_1000; positivity)
            nlinarith only [h2]
        _ = 24 * (10 : ℝ) ^ (6 : ℕ) * (d : ℝ) ^ ((17 : ℝ) / 6) * P.L ^ 214 / P.G := by rw [hterm_sp_base]; ring
        _ ≤ (10 : ℝ) ^ (9 : ℕ) * (d : ℝ) ^ ((17 : ℝ) / 6) * P.L ^ 214 / P.G := by
            refine div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right (by norm_num) (by positivity)) (by positivity)) hG0.le
    have hN_C : (N : ℝ) * C_step = (N : ℝ) * (12 * (d : ℝ) * P.R ^ 2 * P.κ ^ 2 * P.L ^ 208 / P.G * (3 / 2 + 802 * 1.67)) +
        (N : ℝ) * ((10 : ℝ) ^ (26 : ℕ) * (P.K : ℝ) * (d : ℝ) * P.R ^ 2 * P.L ^ 112 / P.h) := by dsimp [C_step]; ring
    set X := (d : ℝ) ^ ((17 : ℝ) / 6) * P.L ^ 214 / P.G
    have hnn_X : 0 ≤ X := by dsimp [X]; positivity
    have htot_sum : (N : ℝ) * C_step + 12 * (d : ℝ) * P.R ^ 2 * P.κ ^ 2 * P.L ^ 208 / P.G * 2 ≤
        (10 : ℝ) ^ (32 : ℕ) * (d : ℝ) ^ ((17 : ℝ) / 6) * P.L ^ 214 / P.G := by
      have ha : (10 : ℝ) ^ (14 : ℕ) * (d : ℝ) ^ ((17 : ℝ) / 6) * P.L ^ 214 / P.G = (10 : ℝ) ^ (14 : ℕ) * X := by dsimp [X]; ring
      have hb : 2 * (10 : ℝ) ^ (31 : ℕ) * (d : ℝ) ^ ((17 : ℝ) / 6) * P.L ^ 214 / P.G = (2 * (10 : ℝ) ^ (31 : ℕ)) * X := by dsimp [X]; ring
      have hc : (10 : ℝ) ^ (9 : ℕ) * (d : ℝ) ^ ((17 : ℝ) / 6) * P.L ^ 214 / P.G = (10 : ℝ) ^ (9 : ℕ) * X := by dsimp [X]; ring
      have hd_eq : (10 : ℝ) ^ (32 : ℕ) * (d : ℝ) ^ ((17 : ℝ) / 6) * P.L ^ 214 / P.G = (10 : ℝ) ^ (32 : ℕ) * X := by dsimp [X]; ring
      have htot_c : (10 : ℝ) ^ (14 : ℕ) + 2 * (10 : ℝ) ^ (31 : ℕ) + (10 : ℝ) ^ (9 : ℕ) ≤ (10 : ℝ) ^ (32 : ℕ) := by norm_num
      nlinarith only [hN_C, hN_sp, hN_flt, hfin_sp, ha, hb, hc, hd_eq, htot_c, hnn_X]
    exact le_trans (add_le_add hloop_c hfinal_c) htot_sum

/-- **Small-scale stage theorem (`G ≤ d^{-1/6}`, Section 9)** (`main.tex` Lemma `lem:stage`). -/
theorem smallScaleStageKernel_spec :
    ∃ C₀_sm : ℝ, (10 : ℝ) ^ (14 : ℕ) ≤ C₀_sm ∧
      ∀ {d : ℕ} (P : StageParams d), C₀_sm ≤ P.C₀ →
        ∀ {f : EuclideanSpace ℝ (Fin d) → ℝ}, IsConvexBoundedLoss f →
          ∀ {c : EuclideanSpace ℝ (Fin d)}, c ∈ UnitBall d →
            f c ≤ (⨅ x : UnitBall d, f x.1) + P.G →
            let K := smallScaleStageKernel P
            let μ := canMeasure (K.toBM c) f
            (∀ τ, K.output c τ ∈ UnitBall d) ∧
            (∫ τ, (f (K.output c τ) - ⨅ x : UnitBall d, f x.1) ∂μ ≤ P.G / 10) ∧
            ((μ {τ | P.G / 2 < f (K.output c τ) - ⨅ x : UnitBall d, f x.1}).toReal ≤ 1 / 3) ∧
            (∫ τ, K.activeCost c f τ ∂μ ≤ 2 * (10 : ℝ) ^ (32 : ℕ) * (d : ℝ) ^ ((17 : ℝ) / 6) * P.L ^ 214 / P.G) := by
  obtain ⟨C₀_fr, _, hfr⟩ := frameSelectKernel_spec
  obtain ⟨C₀_lp, hC_lp14, hlp⟩ := accel_loop_and_final_spec
  obtain ⟨C₀_cr, _, hcr⟩ := stage_exp_crush
  refine ⟨max C₀_lp (max C₀_fr C₀_cr), le_trans hC_lp14 (le_max_left _ _),
    fun {d} P hC₀ {f} hf {c} hc_ball hfc => ?_⟩
  intro K μ
  have hC_lp : C₀_lp ≤ P.C₀ := le_trans (le_max_left _ _) hC₀
  have hC_fr : C₀_fr ≤ P.C₀ := le_trans (le_trans (le_max_left _ _) (le_max_right _ _)) hC₀
  have hC_cr : C₀_cr ≤ P.C₀ := le_trans (le_trans (le_max_right _ _) (le_max_right _ _)) hC₀
  have hL14 : (10 : ℝ) ^ (14 : ℕ) ≤ P.L := le_trans (le_trans hC_lp14 hC_lp) P.L_ge_C0
  have hL500 : 500000 ≤ P.L := by linarith
  have hL1 := P.L_ge_one; have hG0 := P.hG0; have hG1 := P.hG1
  have hd0 : (0 : ℝ) < d := Nat.cast_pos.mpr (by have := P.hd; omega)
  have hd1 : (1 : ℝ) ≤ (d : ℝ) := Nat.one_le_cast.mpr P.hd
  have ⟨_, hfr_cost, S_good, hS_meas, hS_ok, hS_tail⟩ := hfr P hC_fr hf
  have ⟨hexp_G, _, hbud_exp⟩ := hcr P hC_cr
  have hfc_rad : f c ≤ radMin f P.G + P.G := by linarith [(radMin_bounds hf hG0 hG1).2.1]
  have : IsProbabilityMeasure μ := isProbabilityMeasure_canMeasure _ hf
  -- Unpack the 3 sub-kernels of `smallScaleStageKernel P`:
  let K₁ : HaltingKernel d (frameSelectBudget P) (EuclideanSpace ℝ (Fin d)) (EuclideanSpace ℝ (Fin d) × FrameOut d) :=
    ((frameSelectKernel P).comapIn (fun _ : EuclideanSpace ℝ (Fin d) => ()) measurable_const).withInput
  let K₂ : HaltingKernel d (1 * refSteps P) (EuclideanSpace ℝ (Fin d) × FrameOut d)
      ((EuclideanSpace ℝ (Fin d) × FrameOut d) × ℝ) :=
    (((refEstKernel P).comapIn (fun q : EuclideanSpace ℝ (Fin d) × FrameOut d => (q.2.2.1, q.2.2.2))
      ((measurable_fst.comp (measurable_snd.comp measurable_snd)).prodMk
        (measurable_snd.comp (measurable_snd.comp measurable_snd)))).withInput).gate
      (fun q => q.2.1)
      (measurable_fst.comp measurable_snd)
      (fun q => (q, (0 : ℝ)))
      (measurable_id.prodMk measurable_const)
  let K_loop :=
    ((iterKernel (accelStepKernel P) (accelN P)).comp (accelFinalKernel P)).comapIn
      (fun q : (EuclideanSpace ℝ (Fin d) × FrameOut d) × ℝ =>
        let c' := q.1.1; let m := q.1.2.2.1; let A := q.1.2.2.2; let f_r := q.2
        ((m, A, f_r, c'), ((0 : ℕ), true, stageStartXi0 P c' m A, (0 : EuclideanSpace ℝ (Fin d)), (0 : ℝ))))
      (by
        let Q := (EuclideanSpace ℝ (Fin d) × FrameOut d) × ℝ
        have hc' : Measurable (fun q : Q => q.1.1) := measurable_fst.comp measurable_fst
        have hm' : Measurable (fun q : Q => q.1.2.2.1) :=
          measurable_fst.comp (measurable_snd.comp (measurable_snd.comp measurable_fst))
        have hA' : Measurable (fun q : Q => q.1.2.2.2) :=
          measurable_snd.comp (measurable_snd.comp (measurable_snd.comp measurable_fst))
        have hfr' : Measurable (fun q : Q => q.2) := measurable_snd
        have hAinv' : Measurable (fun q : Q => q.1.2.2.2⁻¹) := (measurable_matInv d).comp hA'
        have hxi0' : Measurable (fun q : Q => stageStartXi0 P q.1.1 q.1.2.2.1 q.1.2.2.2) := by
          unfold stageStartXi0
          exact (measurable_matApply_pair.comp
            (hAinv'.prodMk ((hc'.const_smul (radBase P.G)).sub hm'))).const_smul ((1 - 1 / P.κ) / P.R)
        exact (hm'.prodMk (hA'.prodMk (hfr'.prodMk hc'))).prodMk
          (measurable_const.prodMk (measurable_const.prodMk (hxi0'.prodMk (measurable_const.prodMk measurable_const)))))
  let K₃ :=
    K_loop.gate (fun q => q.1.2.1) (measurable_fst.comp (measurable_snd.comp measurable_fst))
      (fun q => radBallProj 1 q.1.1) ((continuous_radBallProj zero_lt_one).measurable.comp (measurable_fst.comp measurable_fst))
  have hK_def : K = (K₁.comp K₂).comp K₃ := rfl
  have hK₁_bm : K₁.toBM c = (frameSelectKernel P).toBM () := by
    dsimp [K₁]; rw [HaltingKernel.toBM_withInput, HaltingKernel.toBM_comapIn]
  have hK₁_out : ∀ τ₁, K₁.output c τ₁ = (c, (frameSelectKernel P).output () τ₁) := fun τ₁ => by
    dsimp [K₁]; rw [HaltingKernel.output_withInput, HaltingKernel.output_comapIn]
  set μ1 := canMeasure ((frameSelectKernel P).toBM ()) f
  have : IsProbabilityMeasure μ1 := isProbabilityMeasure_canMeasure _ hf
  have hbdd_f : BddBelow (Set.range fun x : UnitBall d => f x.1) :=
    ⟨0, by rintro _ ⟨x, rfl⟩; exact (hf.2.2 x.1 x.2).1⟩
  have hinf_nn : 0 ≤ ⨅ x : UnitBall d, f x.1 := Real.iInf_nonneg fun x => (hf.2.2 x.1 x.2).1
  have hcl_out : ∀ x ∈ UnitBall d, min 1 (max 0 (f x - ⨅ y : UnitBall d, f y.1)) = f x - ⨅ y : UnitBall d, f y.1 := fun x hx => by
    have hnn : 0 ≤ f x - ⨅ y : UnitBall d, f y.1 := sub_nonneg.mpr (ciInf_le hbdd_f ⟨x, hx⟩)
    have hle1 : f x - ⨅ y : UnitBall d, f y.1 ≤ 1 := by linarith [(hf.2.2 x hx).2]
    rw [max_eq_right hnn, min_eq_right hle1]
  have hexp_sq : Real.exp (-P.L ^ 2) ≤ Real.exp (-P.L) := Real.exp_le_exp.mpr (by nlinarith [hL1])
  -- Helper: for any bounded measurable `Ψ : ((EuclideanSpace ℝ (Fin d) × FrameOut d) × ℝ) → ℝ` with `0 ≤ Ψ q ≤ M`
  -- and `Ψ ((c, (true, m, A)), f_r) ≤ good_val` whenever `GoodFrame P f c m A ∧ GoodRef P f m A f_r`,
  -- we get `∫ τ₁₂, Ψ ((K₁.comp K₂).output c τ₁₂) ≤ good_val + 2 * M * exp(-P.L)`!
  have h12_bound : ∀ (Ψ : ((EuclideanSpace ℝ (Fin d) × FrameOut d) × ℝ) → ℝ) (M good_val : ℝ),
      Measurable Ψ → 0 ≤ M → 0 ≤ good_val →
      (∀ q, 0 ≤ Ψ q ∧ Ψ q ≤ M) →
      (∀ m A f_r, GoodFrame P f c m A → GoodRef P f m A f_r → Ψ ((c, (true, m, A)), f_r) ≤ good_val) →
      ∫ τ₁₂, Ψ ((K₁.comp K₂).output c τ₁₂) ∂canMeasure ((K₁.comp K₂).toBM c) f ≤
        good_val + 2 * M * Real.exp (-P.L) := by
    intro Ψ M good_val hΨ_m hM0 hgv0 hΨ_bd hΨ_good
    have hcomp := HaltingKernel.integral_comp_out K₁ K₂ c hf hΨ_m (C := M)
      (fun q => by rw [abs_of_nonneg (hΨ_bd q).1]; exact (hΨ_bd q).2)
    rw [hcomp, hK₁_bm]; simp_rw [hK₁_out]
    have hinner_bd : ∀ τ₁, ∫ τ₂, Ψ (K₂.output (c, (frameSelectKernel P).output () τ₁) τ₂)
          ∂canMeasure (K₂.toBM (c, (frameSelectKernel P).output () τ₁)) f ≤
        (good_val + M * Real.exp (-P.L)) + S_goodᶜ.indicator (fun _ => M) τ₁ := fun τ₁ => by
      set out₁ := (frameSelectKernel P).output () τ₁
      have : IsProbabilityMeasure (canMeasure (K₂.toBM (c, out₁)) f) := isProbabilityMeasure_canMeasure _ hf
      by_cases hτ₁ : τ₁ ∈ S_good
      · rw [Set.indicator_of_notMem (Set.notMem_compl_iff.mpr hτ₁), add_zero]
        have ⟨hok, hgf_fn⟩ := hS_ok τ₁ hτ₁
        have hgf : GoodFrame P f c out₁.2.1 out₁.2.2 := hgf_fn c hc_ball hfc_rad
        have hbm2 : K₂.toBM (c, out₁) = (refEstKernel P).toBM (out₁.2.1, out₁.2.2) := by
          dsimp [K₂]; rw [HaltingKernel.toBM_gate_true]
          · rw [HaltingKernel.toBM_withInput, HaltingKernel.toBM_comapIn]
          · exact hok
        have hout2 : ∀ τ₂, K₂.output (c, out₁) τ₂ = ((c, out₁), (refEstKernel P).output (out₁.2.1, out₁.2.2) τ₂) := fun τ₂ => by
          dsimp [K₂]; rw [HaltingKernel.output_gate_true]
          · rw [HaltingKernel.output_withInput, HaltingKernel.output_comapIn]
          · exact hok
        rw [hbm2]; simp_rw [hout2]
        set μ2 := canMeasure ((refEstKernel P).toBM (out₁.2.1, out₁.2.2)) f
        have : IsProbabilityMeasure μ2 := isProbabilityMeasure_canMeasure _ hf
        have href_tail := (refEstKernel_spec P hL500 hf hgf).1
        set BadR : Set (Transcript d (1 * refSteps P)) := {τ₂ | ¬GoodRef P f out₁.2.1 out₁.2.2 ((refEstKernel P).output (out₁.2.1, out₁.2.2) τ₂)}
        have hBadR_m : MeasurableSet BadR := by
          unfold BadR GoodRef
          exact (measurableSet_le (continuous_abs.measurable.comp
            (((refEstKernel P).measurable_output_at _).sub measurable_const)) measurable_const).compl
        have hpt2 : ∀ τ₂, Ψ ((c, out₁), (refEstKernel P).output (out₁.2.1, out₁.2.2) τ₂) ≤
            good_val + BadR.indicator (fun _ => M) τ₂ := fun τ₂ => by
          by_cases hr : GoodRef P f out₁.2.1 out₁.2.2 ((refEstKernel P).output (out₁.2.1, out₁.2.2) τ₂)
          · rw [Set.indicator_of_notMem (by simpa [BadR] using hr), add_zero]
            have hout_eq : out₁ = (true, out₁.2.1, out₁.2.2) := Prod.ext hok rfl
            rw [hout_eq]; exact hΨ_good _ _ _ hgf hr
          · rw [Set.indicator_of_mem hr]
            linarith [(hΨ_bd ((c, out₁), (refEstKernel P).output (out₁.2.1, out₁.2.2) τ₂)).2, hgv0]
        have hmono2 := integral_mono_of_nonneg (μ := μ2) (Filter.Eventually.of_forall fun _ => (hΨ_bd _).1)
          ((integrable_const good_val).add ((integrable_const M).indicator hBadR_m))
          (Filter.Eventually.of_forall hpt2)
        dsimp only [Pi.add_apply] at hmono2
        rw [integral_add (integrable_const _) ((integrable_const _).indicator hBadR_m),
          integral_const, probReal_univ, one_smul, integral_indicator_const _ hBadR_m, smul_eq_mul, Measure.real_def] at hmono2
        have hmul : (μ2 BadR).toReal * M ≤ M * Real.exp (-P.L) := by
          calc (μ2 BadR).toReal * M ≤ Real.exp (-P.L ^ 2) * M := mul_le_mul_of_nonneg_right href_tail hM0
            _ ≤ Real.exp (-P.L) * M := mul_le_mul_of_nonneg_right hexp_sq hM0
            _ = M * Real.exp (-P.L) := by ring
        linarith
      · rw [Set.indicator_of_mem (Set.mem_compl hτ₁)]
        have hM_le : ∫ τ₂, Ψ (K₂.output (c, out₁) τ₂) ∂canMeasure (K₂.toBM (c, out₁)) f ≤ M := by
          calc _ ≤ ∫ _τ₂, M ∂_ := integral_mono_of_nonneg (Filter.Eventually.of_forall fun _ => (hΨ_bd _).1)
                (integrable_const _) (Filter.Eventually.of_forall fun _ => (hΨ_bd _).2)
            _ = M := by simp
        linarith [mul_nonneg hM0 (Real.exp_pos (-P.L)).le]
    have hmono1 := integral_mono_of_nonneg (μ := μ1)
      (Filter.Eventually.of_forall fun τ₁ => integral_nonneg fun τ₂ => (hΨ_bd _).1)
      ((integrable_const _).add ((integrable_const M).indicator hS_meas.compl))
      (Filter.Eventually.of_forall hinner_bd)
    dsimp only [Pi.add_apply] at hmono1
    rw [integral_add (integrable_const _) ((integrable_const _).indicator hS_meas.compl),
      integral_const, probReal_univ, one_smul, integral_indicator_const _ hS_meas.compl, smul_eq_mul, Measure.real_def] at hmono1
    have hmul1 : (μ1 S_goodᶜ).toReal * M ≤ M * Real.exp (-P.L) := by
      calc (μ1 S_goodᶜ).toReal * M ≤ Real.exp (-P.L) * M := mul_le_mul_of_nonneg_right hS_tail hM0
        _ = M * Real.exp (-P.L) := by ring
    linarith
  -- (1) Output membership:
  have hout_mem : ∀ τ, K.output c τ ∈ UnitBall d := smallScaleStageKernel_output_mem P c
  -- (2) Output expected suboptimality `≤ P.G / 10`:
  have hout_subopt : ∫ τ, (f (K.output c τ) - ⨅ x : UnitBall d, f x.1) ∂μ ≤ P.G / 10 := by
    rw [hK_def]
    have hcomp := HaltingKernel.integral_comp_out (K₁.comp K₂) K₃ c hf
      (Φ := fun x => min 1 (max 0 (f x - ⨅ y : UnitBall d, f y.1)))
      (measurable_const.min (measurable_const.max (hf.1.sub measurable_const)))
      (C := 1) (fun x => by rw [abs_of_nonneg (le_min zero_le_one (le_max_left _ _))]; exact min_le_left _ _)
    have hcl_L : ∀ τ, min 1 (max 0 (f (((K₁.comp K₂).comp K₃).output c τ) - ⨅ y : UnitBall d, f y.1)) =
        f (((K₁.comp K₂).comp K₃).output c τ) - ⨅ y : UnitBall d, f y.1 := fun τ => hcl_out _ (hout_mem τ)
    simp_rw [hcl_L] at hcomp
    change ∫ τ, (f (((K₁.comp K₂).comp K₃).output c τ) - ⨅ y : UnitBall d, f y.1)
        ∂canMeasure (((K₁.comp K₂).comp K₃).toBM c) f ≤ _
    rw [hcomp]
    set Ψ_out : ((EuclideanSpace ℝ (Fin d) × FrameOut d) × ℝ) → ℝ := fun q =>
      ∫ τ₃, min 1 (max 0 (f (K₃.output q τ₃) - ⨅ y : UnitBall d, f y.1)) ∂canMeasure (K₃.toBM q) f
    have hΨ_m : Measurable Ψ_out :=
      K₃.measurable_expected_fn hf (fun p => min 1 (max 0 (f p.2 - ⨅ y : UnitBall d, f y.1)))
        (measurable_const.min (measurable_const.max ((hf.1.comp measurable_snd).sub measurable_const)))
    have hΨ_bd : ∀ q, 0 ≤ Ψ_out q ∧ Ψ_out q ≤ 1 := fun q => by
      have : IsProbabilityMeasure (canMeasure (K₃.toBM q) f) := isProbabilityMeasure_canMeasure _ hf
      refine ⟨integral_nonneg fun _ => le_min zero_le_one (le_max_left _ _), ?_⟩
      calc Ψ_out q ≤ ∫ _τ₃, (1 : ℝ) ∂_ := integral_mono_of_nonneg
            (Filter.Eventually.of_forall fun _ => le_min zero_le_one (le_max_left _ _))
            (integrable_const _) (Filter.Eventually.of_forall fun _ => min_le_left _ _)
        _ = 1 := by simp
    have hΨ_good : ∀ m A f_r, GoodFrame P f c m A → GoodRef P f m A f_r →
        Ψ_out ((c, (true, m, A)), f_r) ≤ 0.02 * P.G := fun m A f_r hgf href => by
      dsimp only [Ψ_out]
      have hbm3 : K₃.toBM ((c, (true, m, A)), f_r) =
          ((iterKernel (accelStepKernel P) (accelN P)).comp (accelFinalKernel P)).toBM
            ((m, A, f_r, c), (0, true, stageStartXi0 P c m A, 0, 0)) := by
        dsimp [K₃, K_loop]; rw [HaltingKernel.toBM_gate_true]
        · rw [HaltingKernel.toBM_comapIn]
        · rfl
      have hout3 : ∀ τ₃, K₃.output ((c, (true, m, A)), f_r) τ₃ =
          ((iterKernel (accelStepKernel P) (accelN P)).comp (accelFinalKernel P)).output
            ((m, A, f_r, c), (0, true, stageStartXi0 P c m A, 0, 0)) τ₃ := fun τ₃ => by
        dsimp [K₃, K_loop]; rw [HaltingKernel.output_gate_true]
        · rw [HaltingKernel.output_comapIn]
        · rfl
      rw [hbm3]; simp_rw [hout3]
      have hcl3 : ∀ τ₃, min 1 (max 0 (f (((iterKernel (accelStepKernel P) (accelN P)).comp (accelFinalKernel P)).output
              ((m, A, f_r, c), (0, true, stageStartXi0 P c m A, 0, 0)) τ₃) - ⨅ y : UnitBall d, f y.1)) =
          f (((iterKernel (accelStepKernel P) (accelN P)).comp (accelFinalKernel P)).output
              ((m, A, f_r, c), (0, true, stageStartXi0 P c m A, 0, 0)) τ₃) - ⨅ y : UnitBall d, f y.1 := fun τ₃ => by
        apply hcl_out
        exact HaltingKernel.output_comp_mem (fun st τb => accelFinalKernel_output_mem P st τb) _ τ₃
      simp_rw [hcl3]
      exact (hlp P hC_lp hf hgf hc_ball hfc href).1
    have hbd := h12_bound Ψ_out 1 (0.02 * P.G) hΨ_m zero_le_one (by positivity) hΨ_bd hΨ_good
    linarith [hbd, hexp_G]
  -- (3) Markov tail bound `P(f(out) - f_* > P.G / 2) ≤ 1 / 3`:
  have hmarkov : (μ {τ | P.G / 2 < f (K.output c τ) - ⨅ x : UnitBall d, f x.1}).toReal ≤ 1 / 3 := by
    have hnn : ∀ τ, 0 ≤ f (K.output c τ) - ⨅ x : UnitBall d, f x.1 := fun τ =>
      sub_nonneg.mpr (ciInf_le hbdd_f ⟨K.output c τ, hout_mem τ⟩)
    have hint_c : Integrable (fun τ => f (K.output c τ) - ⨅ x : UnitBall d, f x.1) μ :=
      Integrable.of_bound ((hf.1.comp (K.measurable_output_at c)).sub measurable_const).aestronglyMeasurable 2
        (Filter.Eventually.of_forall fun τ => by
          rw [Real.norm_eq_abs, abs_of_nonneg (hnn τ)]; linarith [(hf.2.2 _ (hout_mem τ)).2])
    have hmk := mul_meas_ge_le_integral_of_nonneg (Filter.Eventually.of_forall hnn) hint_c (P.G / 2)
    have hsub : {τ | P.G / 2 < f (K.output c τ) - ⨅ x : UnitBall d, f x.1} ⊆
        {τ | P.G / 2 ≤ f (K.output c τ) - ⨅ x : UnitBall d, f x.1} := fun τ h =>
      le_of_lt (show P.G / 2 < f (K.output c τ) - ⨅ x : UnitBall d, f x.1 from h)
    have hle := ENNReal.toReal_mono (measure_ne_top μ _) (measure_mono hsub)
    have hmul : (P.G / 2) * (μ {τ | P.G / 2 < f (K.output c τ) - ⨅ x : UnitBall d, f x.1}).toReal ≤ P.G / 10 :=
      le_trans (mul_le_mul_of_nonneg_left hle (by positivity)) (le_trans hmk hout_subopt)
    nlinarith
  -- (4) Expected active cost `≤ 2 * 10^{32} d^{17/6} L^{214} / G`:
  have hcost : ∫ τ, K.activeCost c f τ ∂μ ≤ 2 * (10 : ℝ) ^ (32 : ℕ) * (d : ℝ) ^ ((17 : ℝ) / 6) * P.L ^ 214 / P.G := by
    change ∫ τ, ((K₁.comp K₂).comp K₃).activeCost c f τ ∂canMeasure (((K₁.comp K₂).comp K₃).toBM c) f ≤ _
    rw [HaltingKernel.expected_activeCost_comp (K₁.comp K₂) K₃ c hf,
      HaltingKernel.expected_activeCost_comp K₁ K₂ c hf]
    -- Piece 1: `frameSelectKernel` cost:
    have hc1 : ∫ τ₁, K₁.activeCost c f τ₁ ∂canMeasure (K₁.toBM c) f ≤
        2000 * (d : ℝ) ^ ((17 : ℝ) / 6) * P.L ^ 214 / P.G := by
      have hact1 : ∀ τ₁, K₁.activeCost c f τ₁ = (frameSelectKernel P).activeCost () f τ₁ := fun τ₁ => by
        dsimp [K₁]; rw [HaltingKernel.activeCost_withInput, HaltingKernel.activeCost_comapIn]
      rw [hK₁_bm]; simp_rw [hact1]
      have hd_div : (d : ℝ) ^ 3 / P.h = 100 * (d : ℝ) ^ ((17 : ℝ) / 6) / P.G := by
        unfold StageParams.h
        have hsub : (d : ℝ) ^ (3 : ℝ) / (d : ℝ) ^ ((1 : ℝ) / 6) = (d : ℝ) ^ ((17 : ℝ) / 6) := by
          rw [← Real.rpow_sub hd0]; norm_num
        have hd3 : (d : ℝ) ^ (3 : ℕ) = (d : ℝ) ^ (3 : ℝ) := by
          rw [show (3 : ℝ) = ((3 : ℕ) : ℝ) by norm_num, Real.rpow_natCast]
        rw [hd3]
        calc (d : ℝ) ^ (3 : ℝ) / ((d : ℝ) ^ ((1 : ℝ) / 6) * P.G / 100)
            = 100 * ((d : ℝ) ^ (3 : ℝ) / (d : ℝ) ^ ((1 : ℝ) / 6)) / P.G := by
              have h1 := (Real.rpow_pos_of_pos hd0 ((1 : ℝ) / 6)).ne'
              field_simp [h1, hG0.ne']
          _ = 100 * (d : ℝ) ^ ((17 : ℝ) / 6) / P.G := by rw [hsub]
      have hL34 : P.L ^ 34 ≤ P.L ^ 214 := pow_le_pow_right₀ hL1 (by norm_num)
      calc _ ≤ 20 * (d : ℝ) ^ 3 * P.L ^ 34 / P.h := hfr_cost
        _ = 20 * ((d : ℝ) ^ 3 / P.h) * P.L ^ 34 := by ring
        _ = 2000 * (d : ℝ) ^ ((17 : ℝ) / 6) * P.L ^ 34 / P.G := by rw [hd_div]; ring
        _ ≤ 2000 * (d : ℝ) ^ ((17 : ℝ) / 6) * P.L ^ 214 / P.G :=
            div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left hL34 (by positivity)) hG0.le
    -- Piece 2: `refEstKernel` cost:
    have hc2 : ∫ τ₁, (∫ τ₂, K₂.activeCost (K₁.output c τ₁) f τ₂ ∂canMeasure (K₂.toBM (K₁.output c τ₁)) f)
          ∂canMeasure (K₁.toBM c) f ≤ 400 * (d : ℝ) ^ ((17 : ℝ) / 6) * P.L ^ 214 / P.G + 1 := by
      rw [hK₁_bm]; simp_rw [hK₁_out]
      have hpt2 : ∀ τ₁, ∫ τ₂, K₂.activeCost (c, (frameSelectKernel P).output () τ₁) f τ₂
            ∂canMeasure (K₂.toBM (c, (frameSelectKernel P).output () τ₁)) f ≤
          4 * P.L ^ 6 / P.h + S_goodᶜ.indicator (fun _ => (refSteps P : ℝ)) τ₁ := fun τ₁ => by
        set out₁ := (frameSelectKernel P).output () τ₁
        have : IsProbabilityMeasure (canMeasure (K₂.toBM (c, out₁)) f) := isProbabilityMeasure_canMeasure _ hf
        by_cases hτ₁ : τ₁ ∈ S_good
        · rw [Set.indicator_of_notMem (Set.notMem_compl_iff.mpr hτ₁), add_zero]
          have ⟨hok, hgf_fn⟩ := hS_ok τ₁ hτ₁
          have hgf : GoodFrame P f c out₁.2.1 out₁.2.2 := hgf_fn c hc_ball hfc_rad
          have hbm2 : K₂.toBM (c, out₁) = (refEstKernel P).toBM (out₁.2.1, out₁.2.2) := by
            dsimp [K₂]; rw [HaltingKernel.toBM_gate_true]
            · rw [HaltingKernel.toBM_withInput, HaltingKernel.toBM_comapIn]
            · exact hok
          have hact2 : ∀ τ₂, K₂.activeCost (c, out₁) f τ₂ = (refEstKernel P).activeCost (out₁.2.1, out₁.2.2) f τ₂ := fun τ₂ => by
            dsimp [K₂]; rw [HaltingKernel.activeCost_gate_true]
            · rw [HaltingKernel.activeCost_withInput, HaltingKernel.activeCost_comapIn]
            · exact hok
          rw [hbm2]; simp_rw [hact2]
          exact (refEstKernel_spec P hL500 hf hgf).2
        · rw [Set.indicator_of_mem (Set.mem_compl hτ₁)]
          have hle_b : ∫ τ₂, K₂.activeCost (c, out₁) f τ₂ ∂canMeasure (K₂.toBM (c, out₁)) f ≤ (refSteps P : ℝ) := by
            calc _ ≤ ∫ _τ₂, ((1 * refSteps P : ℕ) : ℝ) ∂_ := integral_mono_of_nonneg
                  (Filter.Eventually.of_forall fun τ₂ => K₂.activeCost_nonneg _ hf τ₂)
                  (integrable_const _) (Filter.Eventually.of_forall fun τ₂ => K₂.activeCost_le_budget _ hf τ₂)
              _ = (refSteps P : ℝ) := by simp
          have h4_nn : (0 : ℝ) ≤ 4 * P.L ^ 6 / P.h := by have := P.h_pos; positivity
          linarith
      have hmono2 := integral_mono_of_nonneg (μ := μ1)
        (Filter.Eventually.of_forall fun τ₁ => integral_nonneg fun τ₂ => K₂.activeCost_nonneg _ hf τ₂)
        ((integrable_const _).add ((integrable_const (refSteps P : ℝ)).indicator hS_meas.compl))
        (Filter.Eventually.of_forall hpt2)
      dsimp only [Pi.add_apply] at hmono2
      rw [integral_add (integrable_const _) ((integrable_const _).indicator hS_meas.compl),
        integral_const, probReal_univ, one_smul, integral_indicator_const _ hS_meas.compl, smul_eq_mul, Measure.real_def] at hmono2
      have htail2 : (μ1 S_goodᶜ).toReal * (refSteps P : ℝ) ≤ 1 := by
        have hle_sb : (refSteps P : ℝ) ≤ (smallStageBudget P : ℝ) := by
          have hsb_eq : (smallStageBudget P : ℝ) = (frameSelectBudget P : ℝ) + (refSteps P : ℝ) + (smallLoopBudget P : ℝ) := by
            unfold smallStageBudget; rw [Nat.cast_add, Nat.cast_add, Nat.cast_mul, Nat.cast_one, one_mul]
          rw [hsb_eq]; linarith [Nat.cast_nonneg (α := ℝ) (frameSelectBudget P), Nat.cast_nonneg (α := ℝ) (smallLoopBudget P)]
        calc (μ1 S_goodᶜ).toReal * (refSteps P : ℝ) ≤ Real.exp (-P.L) * (smallStageBudget P : ℝ) :=
              mul_le_mul hS_tail hle_sb (Nat.cast_nonneg _) (Real.exp_pos _).le
          _ ≤ 1 := by linarith [hbud_exp, mul_nonneg (Nat.cast_nonneg (α := ℝ) (smallStageBudget P)) (Real.exp_pos (-P.L)).le]
      have h4_le : 4 * P.L ^ 6 / P.h ≤ 400 * (d : ℝ) ^ ((17 : ℝ) / 6) * P.L ^ 214 / P.G := by
        have h1_h : 1 / P.h ≤ 100 / P.G := by
          unfold StageParams.h
          have hd16 : 1 ≤ (d : ℝ) ^ ((1 / 6 : ℝ)) := Real.one_le_rpow hd1 (by norm_num)
          rw [div_le_div_iff₀ (by positivity) hG0]; nlinarith [hG0]
        have hd17 : 1 ≤ (d : ℝ) ^ ((17 : ℝ) / 6) := Real.one_le_rpow hd1 (by norm_num)
        have hL6 : P.L ^ 6 ≤ P.L ^ 214 := pow_le_pow_right₀ hL1 (by norm_num)
        have hh_pos := P.h_pos
        calc 4 * P.L ^ 6 / P.h = 4 * P.L ^ 6 * (1 / P.h) := by ring
          _ ≤ 4 * P.L ^ 214 * (100 / P.G) := mul_le_mul (mul_le_mul_of_nonneg_left hL6 (by norm_num)) h1_h (by positivity) (by positivity)
          _ = 400 * 1 * P.L ^ 214 / P.G := by ring
          _ ≤ 400 * (d : ℝ) ^ ((17 : ℝ) / 6) * P.L ^ 214 / P.G :=
              div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hd17 (by norm_num)) (by positivity)) hG0.le
      linarith
    -- Piece 3: `K₃` (loop + final) cost via `h12_bound`!
    have hc3 : ∫ τ₁₂, (∫ τ₃, K₃.activeCost ((K₁.comp K₂).output c τ₁₂) f τ₃
          ∂canMeasure (K₃.toBM ((K₁.comp K₂).output c τ₁₂)) f)
          ∂canMeasure ((K₁.comp K₂).toBM c) f ≤
        (10 : ℝ) ^ (32 : ℕ) * (d : ℝ) ^ ((17 : ℝ) / 6) * P.L ^ 214 / P.G + 1 := by
      set Ψ_c : ((EuclideanSpace ℝ (Fin d) × FrameOut d) × ℝ) → ℝ := fun q =>
        ∫ τ₃, K₃.activeCost q f τ₃ ∂canMeasure (K₃.toBM q) f
      have hΨ_m : Measurable Ψ_c := K₃.measurable_expected_activeCost hf
      have hΨ_bd : ∀ q, 0 ≤ Ψ_c q ∧ Ψ_c q ≤ (smallLoopBudget P : ℝ) := fun q => by
        have : IsProbabilityMeasure (canMeasure (K₃.toBM q) f) := isProbabilityMeasure_canMeasure _ hf
        refine ⟨integral_nonneg fun τ₃ => K₃.activeCost_nonneg q hf τ₃, ?_⟩
        calc Ψ_c q ≤ ∫ _τ₃, (smallLoopBudget P : ℝ) ∂_ := integral_mono_of_nonneg
              (Filter.Eventually.of_forall fun τ₃ => K₃.activeCost_nonneg q hf τ₃)
              (integrable_const _) (Filter.Eventually.of_forall fun τ₃ => K₃.activeCost_le_budget q hf τ₃)
          _ = (smallLoopBudget P : ℝ) := by rw [integral_const, probReal_univ, one_smul]
      have hΨ_good : ∀ m A f_r, GoodFrame P f c m A → GoodRef P f m A f_r →
          Ψ_c ((c, (true, m, A)), f_r) ≤ (10 : ℝ) ^ (32 : ℕ) * (d : ℝ) ^ ((17 : ℝ) / 6) * P.L ^ 214 / P.G := fun m A f_r hgf href => by
        dsimp only [Ψ_c]
        have hbm3 : K₃.toBM ((c, (true, m, A)), f_r) =
            ((iterKernel (accelStepKernel P) (accelN P)).comp (accelFinalKernel P)).toBM
              ((m, A, f_r, c), (0, true, stageStartXi0 P c m A, 0, 0)) := by
          dsimp [K₃, K_loop]; rw [HaltingKernel.toBM_gate_true]
          · rw [HaltingKernel.toBM_comapIn]
          · rfl
        have hact3 : ∀ τ₃, K₃.activeCost ((c, (true, m, A)), f_r) f τ₃ =
            ((iterKernel (accelStepKernel P) (accelN P)).comp (accelFinalKernel P)).activeCost
              ((m, A, f_r, c), (0, true, stageStartXi0 P c m A, 0, 0)) f τ₃ := fun τ₃ => by
          dsimp [K₃, K_loop]; rw [HaltingKernel.activeCost_gate_true]
          · rw [HaltingKernel.activeCost_comapIn]
          · rfl
        rw [hbm3]; simp_rw [hact3]
        exact (hlp P hC_lp hf hgf hc_ball hfc href).2
      have hbd3 := h12_bound Ψ_c (smallLoopBudget P : ℝ)
        ((10 : ℝ) ^ (32 : ℕ) * (d : ℝ) ^ ((17 : ℝ) / 6) * P.L ^ 214 / P.G)
        hΨ_m (Nat.cast_nonneg _) (by positivity) hΨ_bd hΨ_good
      have hle_sb : (smallLoopBudget P : ℝ) ≤ (smallStageBudget P : ℝ) := by
        have hsb_eq : (smallStageBudget P : ℝ) = (frameSelectBudget P : ℝ) + (refSteps P : ℝ) + (smallLoopBudget P : ℝ) := by
          unfold smallStageBudget; rw [Nat.cast_add, Nat.cast_add, Nat.cast_mul, Nat.cast_one, one_mul]
        rw [hsb_eq]; linarith only [Nat.cast_nonneg (α := ℝ) (frameSelectBudget P), Nat.cast_nonneg (α := ℝ) (refSteps P)]
      have htail3 : 2 * (smallLoopBudget P : ℝ) * Real.exp (-P.L) ≤ 1 := by
        calc 2 * (smallLoopBudget P : ℝ) * Real.exp (-P.L)
            ≤ 2 * ((smallStageBudget P : ℝ) * Real.exp (-P.L)) := by
              nlinarith only [hle_sb, Real.exp_pos (-P.L)]
          _ ≤ 1 := hbud_exp
      linarith only [hbd3, htail3]
    have hge1 : 1 ≤ (d : ℝ) ^ ((17 : ℝ) / 6) * P.L ^ 214 / P.G := by
      rw [one_le_div hG0]
      have hd17 : 1 ≤ (d : ℝ) ^ ((17 : ℝ) / 6) := Real.one_le_rpow hd1 (by norm_num)
      have hL214 : 1 ≤ P.L ^ 214 := one_le_pow₀ hL1
      nlinarith only [hd17, hL214, hG1]
    have htot_cost : (2000 * (d : ℝ) ^ ((17 : ℝ) / 6) * P.L ^ 214 / P.G) +
        (400 * (d : ℝ) ^ ((17 : ℝ) / 6) * P.L ^ 214 / P.G + 1) +
        ((10 : ℝ) ^ (32 : ℕ) * (d : ℝ) ^ ((17 : ℝ) / 6) * P.L ^ 214 / P.G + 1) ≤
        2 * (10 : ℝ) ^ (32 : ℕ) * (d : ℝ) ^ ((17 : ℝ) / 6) * P.L ^ 214 / P.G := by
      have hsum_c : (2000 : ℝ) + 400 + (10 : ℝ) ^ (32 : ℕ) + 2 ≤ 2 * (10 : ℝ) ^ (32 : ℕ) := by norm_num
      calc (2000 * (d : ℝ) ^ ((17 : ℝ) / 6) * P.L ^ 214 / P.G) +
            (400 * (d : ℝ) ^ ((17 : ℝ) / 6) * P.L ^ 214 / P.G + 1) +
            ((10 : ℝ) ^ (32 : ℕ) * (d : ℝ) ^ ((17 : ℝ) / 6) * P.L ^ 214 / P.G + 1)
          = (2000 + 400 + (10 : ℝ) ^ (32 : ℕ)) * ((d : ℝ) ^ ((17 : ℝ) / 6) * P.L ^ 214 / P.G) + 2 := by ring
        _ ≤ (2000 + 400 + (10 : ℝ) ^ (32 : ℕ)) * ((d : ℝ) ^ ((17 : ℝ) / 6) * P.L ^ 214 / P.G) +
            2 * ((d : ℝ) ^ ((17 : ℝ) / 6) * P.L ^ 214 / P.G) := by linarith only [hge1]
        _ = (2000 + 400 + (10 : ℝ) ^ (32 : ℕ) + 2) * ((d : ℝ) ^ ((17 : ℝ) / 6) * P.L ^ 214 / P.G) := by ring
        _ ≤ (2 * (10 : ℝ) ^ (32 : ℕ)) * ((d : ℝ) ^ ((17 : ℝ) / 6) * P.L ^ 214 / P.G) :=
            mul_le_mul_of_nonneg_right hsum_c (by linarith only [hge1])
        _ = 2 * (10 : ℝ) ^ (32 : ℕ) * (d : ℝ) ^ ((17 : ℝ) / 6) * P.L ^ 214 / P.G := by ring
    exact le_trans (add_le_add (add_le_add hc1 hc2) hc3) htot_cost
  exact ⟨hout_mem, hout_subopt, hmarkov, hcost⟩

end SmallScaleAccel

/-! ### Part 4: Master One-Stage Lemma (`lem:stage`, `main.tex` lines 1005–1010) -/

section MasterStage

/-- Unified stage play budget selecting OGD (`G > d^{-1/6}`) or accelerated stage (`G ≤ d^{-1/6}`). -/
noncomputable def stageBudget (d : ℕ) (G C₀ : ℝ) : ℕ :=
  if h : 1 ≤ d ∧ 0 < G ∧ G ≤ (d : ℝ) ^ (-(1 / 6 : ℝ)) ∧ 1 ≤ C₀ then
    smallStageBudget ⟨G, C₀, h.1, h.2.1, h.2.2.1, h.2.2.2⟩
  else
    1 * ogdSteps d G

/-- Unified `f`-independent one-stage halting kernel (`main.tex` Lemma `lem:stage`). -/
noncomputable def stageKernel (d : ℕ) (G C₀ : ℝ) :
    HaltingKernel d (stageBudget d G C₀) (EuclideanSpace ℝ (Fin d)) (EuclideanSpace ℝ (Fin d)) :=
  dite (1 ≤ d ∧ 0 < G ∧ G ≤ (d : ℝ) ^ (-(1 / 6 : ℝ)) ∧ 1 ≤ C₀)
    (fun h => (show smallStageBudget ⟨G, C₀, h.1, h.2.1, h.2.2.1, h.2.2.2⟩ = stageBudget d G C₀ by
      unfold stageBudget; rw [dite_eq_left_of_eq_true (eq_true h)]) ▸ smallScaleStageKernel ⟨G, C₀, h.1, h.2.1, h.2.2.1, h.2.2.2⟩)
    (fun h => (show 1 * ogdSteps d G = stageBudget d G C₀ by
      unfold stageBudget; rw [dite_eq_right_of_eq_false (eq_false h)]) ▸ ogdStageKernel d G)

private lemma stageKernel_spec_of_eqRec {d N₁ N₂ : ℕ} (hN : N₁ = N₂)
    (K₁ : HaltingKernel d N₁ (EuclideanSpace ℝ (Fin d)) (EuclideanSpace ℝ (Fin d)))
    {G B : ℝ} {f : EuclideanSpace ℝ (Fin d) → ℝ} {c : EuclideanSpace ℝ (Fin d)}
    (h : (∀ τ, K₁.output c τ ∈ UnitBall d) ∧
      (∫ τ, (f (K₁.output c τ) - ⨅ x : UnitBall d, f x.1) ∂canMeasure (K₁.toBM c) f ≤ G / 10) ∧
      (((canMeasure (K₁.toBM c) f) {τ | G / 2 < f (K₁.output c τ) - ⨅ x : UnitBall d, f x.1}).toReal ≤ 1 / 3) ∧
      (∫ τ, K₁.activeCost c f τ ∂canMeasure (K₁.toBM c) f ≤ B)) :
    let K₂ : HaltingKernel d N₂ (EuclideanSpace ℝ (Fin d)) (EuclideanSpace ℝ (Fin d)) := hN ▸ K₁
    (∀ τ, K₂.output c τ ∈ UnitBall d) ∧
    (∫ τ, (f (K₂.output c τ) - ⨅ x : UnitBall d, f x.1) ∂canMeasure (K₂.toBM c) f ≤ G / 10) ∧
    (((canMeasure (K₂.toBM c) f) {τ | G / 2 < f (K₂.output c τ) - ⨅ x : UnitBall d, f x.1}).toReal ≤ 1 / 3) ∧
    (∫ τ, K₂.activeCost c f τ ∂canMeasure (K₂.toBM c) f ≤ B) := by
  subst hN; exact h

/-- **Lemma `lem:stage` (`main.tex` lines 1005–1010)**:
There exist universal constants `C₀ ≥ 10^{14}` and `C_st > 0` such that for every dimension `d ≥ 1`,
every target scale `G ∈ (0, 1]`, every convex bounded loss `f : ℝ^d → ℝ`, and every warm start
`c ∈ UnitBall d` with `f c ≤ f_* + G`, the `f`-independent halting kernel `stageKernel d G C₀` returns
a point `out ∈ UnitBall d` satisfying:
1. `E[f(out) - f_*] ≤ G / 10`,
2. `P(f(out) - f_* > G / 2) ≤ 1 / 3`,
3. `E[activeCost] ≤ C_st * d^{17/6} * (log(e d / G)) ^ 214 / G`! -/
theorem lem_one_stage :
    ∃ C₀ C_st : ℝ, (10 : ℝ) ^ (14 : ℕ) ≤ C₀ ∧ 0 < C_st ∧
      ∀ {d : ℕ}, 1 ≤ d → ∀ {G : ℝ}, 0 < G → G ≤ 1 →
        ∀ {f : EuclideanSpace ℝ (Fin d) → ℝ}, IsConvexBoundedLoss f →
          ∀ {c : EuclideanSpace ℝ (Fin d)}, c ∈ UnitBall d →
            f c ≤ (⨅ x : UnitBall d, f x.1) + G →
            let K := stageKernel d G C₀
            let μ := canMeasure (K.toBM c) f
            (∀ τ, K.output c τ ∈ UnitBall d) ∧
            (∫ τ, (f (K.output c τ) - ⨅ x : UnitBall d, f x.1) ∂μ ≤ G / 10) ∧
            ((μ {τ | G / 2 < f (K.output c τ) - ⨅ x : UnitBall d, f x.1}).toReal ≤ 1 / 3) ∧
            (∫ τ, K.activeCost c f τ ∂μ ≤
              C_st * (d : ℝ) ^ ((17 : ℝ) / 6) * (Real.log (Real.exp 1 * (d : ℝ) / G)) ^ 214 / G) := by
  obtain ⟨C₀, hC₀14, hsm⟩ := smallScaleStageKernel_spec
  set C_st : ℝ := max (2 * (10 : ℝ) ^ (26 : ℕ)) (2 * (10 : ℝ) ^ (32 : ℕ) * C₀ ^ 214)
  have hC₀_pos : 0 < C₀ := by linarith
  have hC₀_ge1 : 1 ≤ C₀ := by linarith
  have hC_st_pos : 0 < C_st := lt_of_lt_of_le (by positivity) (le_max_left _ _)
  refine ⟨C₀, C_st, hC₀14, hC_st_pos, fun {d} hd {G} hG0 hG1 {f} hf {c} hc_ball hfc => ?_⟩
  have hd1 : (1 : ℝ) ≤ (d : ℝ) := Nat.one_le_cast.mpr hd
  have hlog1 : 1 ≤ Real.log (Real.exp 1 * (d : ℝ) / G) := by
    have he : Real.exp 1 ≤ Real.exp 1 * (d : ℝ) / G := by
      rw [le_div_iff₀ hG0]
      have h1 : Real.exp 1 * G ≤ Real.exp 1 * 1 := mul_le_mul_of_nonneg_left hG1 (Real.exp_pos 1).le
      have h2 : Real.exp 1 * 1 ≤ Real.exp 1 * (d : ℝ) := mul_le_mul_of_nonneg_left hd1 (Real.exp_pos 1).le
      linarith
    calc (1 : ℝ) = Real.log (Real.exp 1) := (Real.log_exp 1).symm
      _ ≤ Real.log (Real.exp 1 * (d : ℝ) / G) := Real.log_le_log (Real.exp_pos 1) he
  have hlog214 : 1 ≤ (Real.log (Real.exp 1 * (d : ℝ) / G)) ^ 214 := one_le_pow₀ hlog1
  by_cases h : 1 ≤ d ∧ 0 < G ∧ G ≤ (d : ℝ) ^ (-(1 / 6 : ℝ)) ∧ 1 ≤ C₀
  · let P : StageParams d := ⟨G, C₀, h.1, h.2.1, h.2.2.1, h.2.2.2⟩
    have ⟨hmem, hsub, hmk, hcost⟩ := hsm P le_rfl hf hc_ball hfc
    have hcost' : ∫ τ, (smallScaleStageKernel P).activeCost c f τ ∂canMeasure ((smallScaleStageKernel P).toBM c) f ≤
        C_st * (d : ℝ) ^ ((17 : ℝ) / 6) * (Real.log (Real.exp 1 * (d : ℝ) / G)) ^ 214 / G := by
      have hL_eq : P.L ^ 214 = C₀ ^ 214 * (Real.log (Real.exp 1 * (d : ℝ) / G)) ^ 214 := by
        change (stageL d G C₀) ^ 214 = _
        unfold stageL; rw [mul_pow]
      rw [hL_eq] at hcost
      have hC_ge : 2 * (10 : ℝ) ^ (32 : ℕ) * C₀ ^ 214 ≤ C_st := le_max_right _ _
      calc _ ≤ 2 * (10 : ℝ) ^ (32 : ℕ) * (d : ℝ) ^ ((17 : ℝ) / 6) *
            (C₀ ^ 214 * (Real.log (Real.exp 1 * (d : ℝ) / G)) ^ 214) / G := hcost
        _ = (2 * (10 : ℝ) ^ (32 : ℕ) * C₀ ^ 214) * (d : ℝ) ^ ((17 : ℝ) / 6) *
            (Real.log (Real.exp 1 * (d : ℝ) / G)) ^ 214 / G := by ring
        _ ≤ C_st * (d : ℝ) ^ ((17 : ℝ) / 6) * (Real.log (Real.exp 1 * (d : ℝ) / G)) ^ 214 / G := by
            refine div_le_div_of_nonneg_right ?_ hG0.le
            exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right hC_ge (by positivity)) (by positivity)
    dsimp only; unfold stageKernel; rw [dite_eq_left_of_eq_true (eq_true h)]
    exact stageKernel_spec_of_eqRec _ (smallScaleStageKernel P) ⟨hmem, hsub, hmk, hcost'⟩
  · have hG_large : (d : ℝ) ^ (-(1 / 6 : ℝ)) < G := by
      by_contra hle; push Not at hle; exact h ⟨hd, hG0, hle, hC₀_ge1⟩
    have ⟨hmem, hsub, hmk, hcost⟩ := ogdStageKernel_spec (hd := hd) hG0 hG1 hG_large hf c
    have hcost' : ∫ τ, (ogdStageKernel d G).activeCost c f τ ∂canMeasure ((ogdStageKernel d G).toBM c) f ≤
        C_st * (d : ℝ) ^ ((17 : ℝ) / 6) * (Real.log (Real.exp 1 * (d : ℝ) / G)) ^ 214 / G := by
      have hC_ge : 2 * (10 : ℝ) ^ (26 : ℕ) ≤ C_st := le_max_left _ _
      have hnn_d : 0 ≤ (d : ℝ) ^ ((17 : ℝ) / 6) := by positivity
      calc _ ≤ 2 * (10 : ℝ) ^ (26 : ℕ) * (d : ℝ) ^ ((17 : ℝ) / 6) / G := hcost
        _ = (2 * (10 : ℝ) ^ (26 : ℕ) * (d : ℝ) ^ ((17 : ℝ) / 6)) * 1 / G := by ring
        _ ≤ (C_st * (d : ℝ) ^ ((17 : ℝ) / 6)) * (Real.log (Real.exp 1 * (d : ℝ) / G)) ^ 214 / G := by
            refine div_le_div_of_nonneg_right ?_ hG0.le
            exact mul_le_mul (mul_le_mul_of_nonneg_right hC_ge hnn_d) hlog214 zero_le_one (by positivity)
        _ = C_st * (d : ℝ) ^ ((17 : ℝ) / 6) * (Real.log (Real.exp 1 * (d : ℝ) / G)) ^ 214 / G := by ring
    dsimp only; unfold stageKernel; rw [dite_eq_right_of_eq_false (eq_false h)]
    exact stageKernel_spec_of_eqRec _ (ogdStageKernel d G) ⟨hmem, hsub, hmk, hcost'⟩

end MasterStage

end ML2BCO
