module

public import ML2BCOLean.GradEstimator
public import ML2BCOLean.PotentialJ
public import ML2BCOLean.GaussianComparison

/-!
# Sections 7.3c & 7.4: Langevin Potential Sampler, Read-Error Coupling, Cost, and Final Point

Formalizes `main.tex` lines 1536–1556 (`eq:iterate`, `eq:force`) and 1649–1692 (`sec:samplerprice`):
1. Reusable `HaltingKernel` tools (`comapIn`, `lintegral_comp_out`, `hoeffding_1step_mgf`,
   and step-indexed `iterKernel_exp_mgf_le` / `iterKernel_martingale_tail_le`).
2. `f`-independent sampler parameters and kernels:
   - `potTheta P = 1 / (d L^{100})`, `samplerTau P = 2 θ / B_g²`, `samplerSteps P = ⌈L² / τ⌉`,
     `samplerErrRad P = L² √θ`,
   - `samplerStepKernel P n`, `samplerTraceKernel P`, `samplerKernel P` (outputs `a_y = X_{n_s} - y`),
   - `finalAvgKernel P` (outputs `x_out = π(m + A R X̄) ∈ UnitBall d`).
3. Analysis-only synchronous coupling to the pure Langevin chain (`langChain`) driven by `-Z₀`:
   - Exact joint Gaussian innovation law `gaussPi d (samplerSteps P)`,
   - Stopped geometrically-weighted martingale tail `P(∃ k ≤ n_s, ‖X_k - Y_k‖ > r_*) ≤ n_s exp(-L⁴ / 1024)`,
   - Combined force guarantee (`eq:force`) with failure probability `≤ exp(-L)` (`samplerKernel_spec`).
4. Section 7.4 energy recursion (`E[n_s⁻¹ ∑ H₁(X_i)] ≤ (1 + 10⁻⁵) J(y) + 10⁻⁵`),
   expected active play cost `≤ 12 d R² κ² L^{208} / G * (1 + J(y))`, and expected final output
   suboptimality `E[f(x_out) - f_*] ≤ G ((1 + 10⁻⁴) J(y) + 10⁻⁴)` (`finalAvgKernel_spec`).
-/

@[expose] public section

open MeasureTheory ProbabilityTheory Filter Topology Set
open scoped BigOperators RealInnerProductSpace ENNReal NNReal MatrixOrder Matrix

namespace ML2BCO

/-! ### Part 1: Reusable `HaltingKernel` Composition, `lintegral`, and Martingale MGF Tools -/

section KernelMartingaleTools

variable {d : ℕ}

private lemma meas_comp_eq {α β γ : Type*} [MeasurableSpace α] [MeasurableSpace β] [MeasurableSpace γ]
    {g : β → γ} {f : α → β} {h : α → γ} (hg : Measurable g) (hf : Measurable f)
    (heq : ∀ x, h x = g (f x)) : Measurable h :=
  (show h = g ∘ f from funext heq) ▸ hg.comp hf

/-- Measurability of `a ↦ ∫ τ, K.activeCost a f τ ∂canMeasure (K.toBM a) f`. -/
lemma HaltingKernel.measurable_expected_activeCost {N : ℕ} {α β : Type}
    [MeasurableSpace α] [MeasurableSpace β] (K : HaltingKernel d N α β)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f) :
    Measurable (fun a : α => ∫ τ, K.activeCost a f τ ∂canMeasure (K.toBM a) f) := by
  have hrew : (fun a : α => ∫ τ, K.activeCost a f τ ∂canMeasure (K.toBM a) f) =
      fun a => ∫ τ, canDensity (K.toBM a) f τ * K.activeCost a f τ ∂baseMeasure d N :=
    funext fun a => integral_canMeasure_eq _ hf _
  rw [hrew]
  have hdens : Measurable (fun p : α × Transcript d N => canDensity (K.toBM p.1) f p.2) := by
    refine Finset.measurable_prod Finset.univ fun j _ => ?_
    have hact : Measurable (fun p : α × Transcript d N => machineAction (K.toBM p.1) p.2 j) :=
      K.sm.act_meas.comp (((K.sm.measurable_runState j.1).comp
        ((K.init_meas.comp measurable_fst).prodMk ((measurable_takeTranscript j.1 j.2.le).comp measurable_snd))).prodMk
        (measurable_fst.comp ((measurable_pi_apply j).comp measurable_snd)))
    have hfy := hf.1.comp hact
    have hb : Measurable (fun p : α × Transcript d N => (p.2 j).2) :=
      measurable_snd.comp ((measurable_pi_apply j).comp measurable_snd)
    have hbf : (fun p : α × Transcript d N => bernFactor f (machineAction (K.toBM p.1) p.2 j) (p.2 j).2) =
        fun p => if (p.2 j).2 = true then f (machineAction (K.toBM p.1) p.2 j)
        else 1 - f (machineAction (K.toBM p.1) p.2 j) :=
      funext fun p => by cases (p.2 j).2 <;> simp [bernFactor]
    rw [hbf]; exact Measurable.ite (hb (measurableSet_singleton true)) hfy (measurable_const.sub hfy)
  have hcost : Measurable (fun p : α × Transcript d N => K.activeCost p.1 f p.2) := by
    unfold HaltingKernel.activeCost
    refine Finset.measurable_sum Finset.univ fun j _ => ?_
    have hdone : Measurable (fun p : α × Transcript d N => K.isDone (K.stateAt p.1 j.1 j.2.le p.2)) :=
      K.isDone_meas.comp (K.measurable_stateAt j.1 j.2.le)
    have hact : Measurable (fun p : α × Transcript d N => machineAction (K.toBM p.1) p.2 j) :=
      K.sm.act_meas.comp (((K.sm.measurable_runState j.1).comp
        ((K.init_meas.comp measurable_fst).prodMk ((measurable_takeTranscript j.1 j.2.le).comp measurable_snd))).prodMk
        (measurable_fst.comp ((measurable_pi_apply j).comp measurable_snd)))
    exact Measurable.ite (hdone (measurableSet_singleton true)) measurable_const ((hf.1.comp hact).sub measurable_const)
  exact ((show Measurable (Function.uncurry fun a τ => canDensity (K.toBM a) f τ * K.activeCost a f τ) from
    hdens.mul hcost).stronglyMeasurable.integral_prod_right (ν := baseMeasure d N)).measurable

/-- Pre-compose a `HaltingKernel` with a measurable input map `g : α → β` (zero extra plays,
exact same budget `N`, `toBM`, `output`, and `activeCost`!). -/
def HaltingKernel.comapIn {N : ℕ} {α β γ : Type} [MeasurableSpace α] [MeasurableSpace β] [MeasurableSpace γ]
    (K : HaltingKernel d N β γ) (g : α → β) (hg : Measurable g) : HaltingKernel d N α γ where
  State := K.State
  measState := K.measState
  sm := K.sm
  init a := K.init (g a)
  init_meas := K.init_meas.comp hg
  isDone := K.isDone
  isDone_meas := K.isDone_meas
  isDone_absorbing := K.isDone_absorbing
  done_at_N a τ := K.done_at_N (g a) τ
  out := K.out
  out_meas := K.out_meas

lemma HaltingKernel.toBM_comapIn {N : ℕ} {α β γ : Type} [MeasurableSpace α] [MeasurableSpace β] [MeasurableSpace γ]
    (K : HaltingKernel d N β γ) (g : α → β) (hg : Measurable g) (a : α) :
    (K.comapIn g hg).toBM a = K.toBM (g a) := rfl

lemma HaltingKernel.output_comapIn {N : ℕ} {α β γ : Type} [MeasurableSpace α] [MeasurableSpace β] [MeasurableSpace γ]
    (K : HaltingKernel d N β γ) (g : α → β) (hg : Measurable g) (a : α) (τ : Transcript d N) :
    (K.comapIn g hg).output a τ = K.output (g a) τ := rfl

lemma HaltingKernel.activeCost_comapIn {N : ℕ} {α β γ : Type} [MeasurableSpace α] [MeasurableSpace β] [MeasurableSpace γ]
    (K : HaltingKernel d N β γ) (g : α → β) (hg : Measurable g) (a : α)
    (f : EuclideanSpace ℝ (Fin d) → ℝ) (τ : Transcript d N) :
    (K.comapIn g hg).activeCost a f τ = K.activeCost (g a) f τ := rfl

lemma HaltingKernel.toBM_mapOut {N : ℕ} {α β γ : Type} [MeasurableSpace α] [MeasurableSpace β] [MeasurableSpace γ]
    (K : HaltingKernel d N α β) (g : β → γ) (hg : Measurable g) (a : α) :
    (K.mapOut g hg).toBM a = K.toBM a := rfl

lemma HaltingKernel.output_mapOut {N : ℕ} {α β γ : Type} [MeasurableSpace α] [MeasurableSpace β] [MeasurableSpace γ]
    (K : HaltingKernel d N α β) (g : β → γ) (hg : Measurable g) (a : α) (τ : Transcript d N) :
    (K.mapOut g hg).output a τ = g (K.output a τ) := rfl

lemma HaltingKernel.activeCost_mapOut {N : ℕ} {α β γ : Type} [MeasurableSpace α] [MeasurableSpace β] [MeasurableSpace γ]
    (K : HaltingKernel d N α β) (g : β → γ) (hg : Measurable g) (a : α)
    (f : EuclideanSpace ℝ (Fin d) → ℝ) (τ : Transcript d N) :
    (K.mapOut g hg).activeCost a f τ = K.activeCost a f τ := rfl

private lemma HaltingKernel.withInput_runState {N : ℕ} {α β : Type} [MeasurableSpace α] [MeasurableSpace β]
    (K : HaltingKernel d N α β) (a : α) :
    ∀ {m : ℕ} (τ : Transcript d m), (K.withInput).sm.runState (K.withInput.init a) τ = (a, K.sm.runState (K.init a) τ)
  | 0, _ => rfl
  | m + 1, τ => by
      dsimp only [StateMachine.runState]
      rw [K.withInput_runState a (takeTranscript m (Nat.le_succ m) τ)]
      rfl

lemma HaltingKernel.toBM_withInput {N : ℕ} {α β : Type} [MeasurableSpace α] [MeasurableSpace β]
    (K : HaltingKernel d N α β) (a : α) :
    (K.withInput).toBM a = K.toBM a := by
  cases h1 : (K.withInput).toBM a with
  | mk ch1 mem1 meas1 =>
  cases h2 : K.toBM a with
  | mk ch2 mem2 meas2 =>
  have hch : ch1 = ch2 := by
    funext t τ c
    have ha1 := congrFun (congrFun (congrFun (congrArg BinarizedMachine.choose h1) t) τ) c
    have ha2 := congrFun (congrFun (congrFun (congrArg BinarizedMachine.choose h2) t) τ) c
    dsimp [HaltingKernel.toBM, StateMachine.toBinarizedMachine] at ha1 ha2
    rw [← ha1, ← ha2, K.withInput_runState a τ]; rfl
  subst hch; rfl

lemma HaltingKernel.output_withInput {N : ℕ} {α β : Type} [MeasurableSpace α] [MeasurableSpace β]
    (K : HaltingKernel d N α β) (a : α) (τ : Transcript d N) :
    (K.withInput).output a τ = (a, K.output a τ) := by
  unfold HaltingKernel.output
  rw [K.withInput_runState a τ]; rfl

lemma HaltingKernel.activeCost_withInput {N : ℕ} {α β : Type} [MeasurableSpace α] [MeasurableSpace β]
    (K : HaltingKernel d N α β) (a : α) (f : EuclideanSpace ℝ (Fin d) → ℝ) (τ : Transcript d N) :
    (K.withInput).activeCost a f τ = K.activeCost a f τ := by
  unfold HaltingKernel.activeCost
  refine Finset.sum_congr rfl fun t _ => ?_
  have hst : (K.withInput).stateAt a t.1 t.2.le τ = (a, K.stateAt a t.1 t.2.le τ) :=
    K.withInput_runState a (takeTranscript t.1 t.2.le τ)
  have hact : machineAction ((K.withInput).toBM a) τ t = machineAction (K.toBM a) τ t := by
    rw [K.toBM_withInput a]
  rw [hst, hact]; rfl

/-- Step-indexed invariant preservation for `iterKernel`. -/
lemma iterKernel_preserves_indexed {B : ℕ} {α : Type} [MeasurableSpace α]
    (K : HaltingKernel d B α α) (S : ℕ → Set α)
    (hpres : ∀ k, ∀ a ∈ S k, ∀ τ : Transcript d B, K.output a τ ∈ S (k + 1)) :
    ∀ (m : ℕ) (a₀ : α), a₀ ∈ S 0 →
      ∀ τ : Transcript d (B * m), (iterKernel K m).output a₀ τ ∈ S m
  | 0, _, ha₀, _ => ha₀
  | m + 1, a₀, ha₀, τ => by
      have ih := iterKernel_preserves_indexed K S hpres m a₀ ha₀
      let K1 := iterKernel K m
      obtain ⟨k0, hk0_mem, _⟩ := K1.existsUnique_haltEvent a₀ (takeTranscript (B * m) (Nat.le_add_right _ _) τ)
      have hBm_le : B * m ≤ B * (m + 1) := Nat.mul_le_mul_left B (Nat.le_succ m)
      let τ1 : Transcript d (B * m) := fun i =>
        if h : i.1 < k0.1 then τ ⟨i.1, by have := k0.2; omega⟩ else (((fun _ => 0), (fun _ => 0), 0), false)
      have hst_eq : K1.output a₀ τ1 =
          K1.out (K1.sm.runState (K1.init a₀) (takeTranscript k0.1 (by have := k0.2; omega) τ)) := by
        have htk : takeTranscript k0.1 (Nat.le_of_lt_succ k0.2) τ1 =
            takeTranscript k0.1 (by have := k0.2; omega) τ := by
          funext i; dsimp [takeTranscript, τ1]; simp [i.2]
        have hdone : K1.isDone (K1.stateAt a₀ k0.1 (Nat.le_of_lt_succ k0.2) τ1) = true := by
          dsimp [HaltingKernel.stateAt]; rw [htk]; exact hk0_mem.2
        have hst := K1.stateAt_eq_of_isDone a₀ τ1 (Nat.le_of_lt_succ k0.2) le_rfl hdone
        dsimp [HaltingKernel.stateAt] at hst
        have htk_id : takeTranscript (B * m) le_rfl τ1 = τ1 := rfl
        unfold HaltingKernel.output; rw [← htk_id, hst, htk]
      change (K1.comp K).output a₀ τ ∈ S (m + 1)
      rw [HaltingKernel.comp_output_of_haltEvent K1 K a₀ τ k0 hk0_mem, ← hst_eq]
      exact hpres m _ (ih τ1) _

/-- Exact Markov `lintegral` composition identity for ANY nonnegative measurable `Φ : γ → ℝ`
(even UNBOUNDED functions such as `‖X_k - v‖²` and `H₁(X_k)`!), proved from
`HaltingKernel.integral_comp_out` via Monotone Convergence (`M : ℕ ↦ min (Φ y) M`). -/
theorem HaltingKernel.lintegral_comp_out {N₁ N₂ : ℕ} {α β γ : Type}
    [MeasurableSpace α] [MeasurableSpace β] [MeasurableSpace γ]
    (K₁ : HaltingKernel d N₁ α β) (K₂ : HaltingKernel d N₂ β γ) (a : α)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    {Φ : γ → ℝ} (hΦ_meas : Measurable Φ) (hΦ_nn : ∀ y, 0 ≤ Φ y) :
    ∫⁻ τ, ENNReal.ofReal (Φ ((K₁.comp K₂).output a τ)) ∂canMeasure ((K₁.comp K₂).toBM a) f =
      ∫⁻ τ₁, (∫⁻ τ₂, ENNReal.ofReal (Φ (K₂.output (K₁.output a τ₁) τ₂))
          ∂canMeasure (K₂.toBM (K₁.output a τ₁)) f)
        ∂canMeasure (K₁.toBM a) f := by
  have : IsProbabilityMeasure (canMeasure ((K₁.comp K₂).toBM a) f) := isProbabilityMeasure_canMeasure _ hf
  have : IsProbabilityMeasure (canMeasure (K₁.toBM a) f) := isProbabilityMeasure_canMeasure _ hf
  let ΦM : ℕ → γ → ℝ := fun M y => min (Φ y) (M : ℝ)
  have hΦM_meas : ∀ M, Measurable (ΦM M) := fun M => hΦ_meas.min measurable_const
  have hΦM_nn : ∀ M y, 0 ≤ ΦM M y := fun M y => le_min (hΦ_nn y) (Nat.cast_nonneg M)
  have hΦM_bd : ∀ M y, |ΦM M y| ≤ (M : ℝ) := fun M y => by
    rw [abs_of_nonneg (hΦM_nn M y)]; exact min_le_right _ _
  have hΦM_mono : ∀ y, Monotone (fun M => ENNReal.ofReal (ΦM M y)) := fun y M₁ M₂ hle =>
    ENNReal.ofReal_le_ofReal (min_le_min_left (Φ y) (Nat.cast_le.mpr hle))
  have hΦM_sup : ∀ y, (⨆ M : ℕ, ENNReal.ofReal (ΦM M y)) = ENNReal.ofReal (Φ y) := fun y => by
    refine le_antisymm (iSup_le fun M => ENNReal.ofReal_le_ofReal (min_le_left _ _)) ?_
    obtain ⟨M, hM⟩ := exists_nat_ge (Φ y)
    refine le_trans ?_ (le_iSup (fun M : ℕ => ENNReal.ofReal (ΦM M y)) M)
    dsimp [ΦM]; rw [min_eq_left hM]
  have hdens_meas : Measurable (fun p : Transcript d N₁ × Transcript d N₂ =>
      canDensity (K₂.toBM (K₁.output a p.1)) f p.2) := by
    refine Finset.measurable_prod Finset.univ fun j _ => ?_
    have hinit2 : Measurable (fun τ₁ : Transcript d N₁ => K₂.init (K₁.output a τ₁)) :=
      K₂.init_meas.comp (K₁.measurable_output_at a)
    have hact2 : Measurable (fun p : Transcript d N₁ × Transcript d N₂ =>
        machineAction (K₂.toBM (K₁.output a p.1)) p.2 j) :=
      K₂.sm.act_meas.comp (((K₂.sm.measurable_runState j.1).comp
        ((hinit2.comp measurable_fst).prodMk ((measurable_takeTranscript j.1 j.2.le).comp measurable_snd))).prodMk
        (measurable_fst.comp ((measurable_pi_apply j).comp measurable_snd)))
    have hfy := hf.1.comp hact2
    have hb : Measurable (fun p : Transcript d N₁ × Transcript d N₂ => (p.2 j).2) :=
      measurable_snd.comp ((measurable_pi_apply j).comp measurable_snd)
    have hbf : (fun p : Transcript d N₁ × Transcript d N₂ =>
        bernFactor f (machineAction (K₂.toBM (K₁.output a p.1)) p.2 j) (p.2 j).2) =
        fun p => if (p.2 j).2 = true then f (machineAction (K₂.toBM (K₁.output a p.1)) p.2 j)
        else 1 - f (machineAction (K₂.toBM (K₁.output a p.1)) p.2 j) :=
      funext fun p => by cases (p.2 j).2 <;> simp [bernFactor]
    rw [hbf]; exact Measurable.ite (hb (measurableSet_singleton true)) hfy (measurable_const.sub hfy)
  have hR_meas_real : ∀ M : ℕ, Measurable (fun τ₁ : Transcript d N₁ =>
      ∫ τ₂, ΦM M (K₂.output (K₁.output a τ₁) τ₂) ∂canMeasure (K₂.toBM (K₁.output a τ₁)) f) := fun M => by
    have hrew : (fun τ₁ : Transcript d N₁ =>
        ∫ τ₂, ΦM M (K₂.output (K₁.output a τ₁) τ₂) ∂canMeasure (K₂.toBM (K₁.output a τ₁)) f) =
        fun τ₁ => ∫ τ₂, canDensity (K₂.toBM (K₁.output a τ₁)) f τ₂ *
          ΦM M (K₂.output (K₁.output a τ₁) τ₂) ∂baseMeasure d N₂ :=
      funext fun τ₁ => integral_canMeasure_eq _ hf _
    rw [hrew]
    have hjoint : Measurable (fun p : Transcript d N₁ × Transcript d N₂ =>
        canDensity (K₂.toBM (K₁.output a p.1)) f p.2 * ΦM M (K₂.output (K₁.output a p.1) p.2)) :=
      hdens_meas.mul ((hΦM_meas M).comp (K₂.measurable_output.comp
        (((K₁.measurable_output_at a).comp measurable_fst).prodMk measurable_snd)))
    exact ((show Measurable (Function.uncurry fun τ₁ τ₂ =>
        canDensity (K₂.toBM (K₁.output a τ₁)) f τ₂ * ΦM M (K₂.output (K₁.output a τ₁) τ₂)) from hjoint).stronglyMeasurable.integral_prod_right
      (ν := baseMeasure d N₂)).measurable
  have hinner_ofReal : ∀ (M : ℕ) (τ₁ : Transcript d N₁),
      ENNReal.ofReal (∫ τ₂, ΦM M (K₂.output (K₁.output a τ₁) τ₂) ∂canMeasure (K₂.toBM (K₁.output a τ₁)) f) =
        ∫⁻ τ₂, ENNReal.ofReal (ΦM M (K₂.output (K₁.output a τ₁) τ₂))
          ∂canMeasure (K₂.toBM (K₁.output a τ₁)) f := fun M τ₁ => by
    have : IsProbabilityMeasure (canMeasure (K₂.toBM (K₁.output a τ₁)) f) := isProbabilityMeasure_canMeasure _ hf
    have hi : Integrable (fun τ₂ => ΦM M (K₂.output (K₁.output a τ₁) τ₂))
        (canMeasure (K₂.toBM (K₁.output a τ₁)) f) :=
      Integrable.of_bound ((hΦM_meas M).comp (K₂.measurable_output_at _)).aestronglyMeasurable (M : ℝ)
        (Filter.Eventually.of_forall fun τ₂ => by rw [Real.norm_eq_abs]; exact hΦM_bd M _)
    exact ofReal_integral_eq_lintegral_ofReal hi (Filter.Eventually.of_forall fun τ₂ => hΦM_nn M _)
  have hM_eq : ∀ M : ℕ,
      ∫⁻ τ, ENNReal.ofReal (ΦM M ((K₁.comp K₂).output a τ)) ∂canMeasure ((K₁.comp K₂).toBM a) f =
        ∫⁻ τ₁, (∫⁻ τ₂, ENNReal.ofReal (ΦM M (K₂.output (K₁.output a τ₁) τ₂))
            ∂canMeasure (K₂.toBM (K₁.output a τ₁)) f)
          ∂canMeasure (K₁.toBM a) f := fun M => by
    have hcomp := HaltingKernel.integral_comp_out K₁ K₂ a hf (hΦM_meas M) (hΦM_bd M)
    have hL_int : Integrable (fun τ => ΦM M ((K₁.comp K₂).output a τ)) (canMeasure ((K₁.comp K₂).toBM a) f) :=
      Integrable.of_bound ((hΦM_meas M).comp ((K₁.comp K₂).measurable_output_at a)).aestronglyMeasurable (M : ℝ)
        (Filter.Eventually.of_forall fun τ => by rw [Real.norm_eq_abs]; exact hΦM_bd M _)
    have hL := ofReal_integral_eq_lintegral_ofReal hL_int (Filter.Eventually.of_forall fun τ => hΦM_nn M _)
    have hR_int : Integrable (fun τ₁ : Transcript d N₁ =>
        ∫ τ₂, ΦM M (K₂.output (K₁.output a τ₁) τ₂) ∂canMeasure (K₂.toBM (K₁.output a τ₁)) f)
        (canMeasure (K₁.toBM a) f) :=
      Integrable.of_bound (hR_meas_real M).aestronglyMeasurable (M : ℝ) (Filter.Eventually.of_forall fun τ₁ => by
        have : IsProbabilityMeasure (canMeasure (K₂.toBM (K₁.output a τ₁)) f) := isProbabilityMeasure_canMeasure _ hf
        rw [Real.norm_eq_abs, abs_of_nonneg (integral_nonneg fun τ₂ => hΦM_nn M _)]
        calc _ ≤ ∫ _τ₂, (M : ℝ) ∂canMeasure (K₂.toBM (K₁.output a τ₁)) f :=
              integral_mono_of_nonneg (Filter.Eventually.of_forall fun τ₂ => hΦM_nn M _)
                (integrable_const _) (Filter.Eventually.of_forall fun τ₂ => min_le_right _ _)
          _ = (M : ℝ) := by rw [integral_const, probReal_univ, one_smul])
    have hR := ofReal_integral_eq_lintegral_ofReal hR_int
      (Filter.Eventually.of_forall fun τ₁ => integral_nonneg fun τ₂ => hΦM_nn M _)
    simp_rw [← hinner_ofReal M]
    rw [← hL, ← hR, hcomp]
  have hLHS_sup : ∫⁻ τ, ENNReal.ofReal (Φ ((K₁.comp K₂).output a τ)) ∂canMeasure ((K₁.comp K₂).toBM a) f =
      ⨆ M : ℕ, ∫⁻ τ, ENNReal.ofReal (ΦM M ((K₁.comp K₂).output a τ)) ∂canMeasure ((K₁.comp K₂).toBM a) f := by
    rw [← lintegral_iSup (f := fun M τ => ENNReal.ofReal (ΦM M ((K₁.comp K₂).output a τ)))
      (fun M => ((hΦM_meas M).comp ((K₁.comp K₂).measurable_output_at a)).ennreal_ofReal)
      (fun M₁ M₂ hle τ => hΦM_mono _ hle)]
    exact lintegral_congr fun τ => (hΦM_sup _).symm
  have hR_meas_enn : ∀ M : ℕ, Measurable (fun τ₁ : Transcript d N₁ =>
      ∫⁻ τ₂, ENNReal.ofReal (ΦM M (K₂.output (K₁.output a τ₁) τ₂)) ∂canMeasure (K₂.toBM (K₁.output a τ₁)) f) := fun M => by
    simp_rw [← hinner_ofReal M]
    exact (hR_meas_real M).ennreal_ofReal
  have hRHS_sup : ∫⁻ τ₁, (∫⁻ τ₂, ENNReal.ofReal (Φ (K₂.output (K₁.output a τ₁) τ₂))
        ∂canMeasure (K₂.toBM (K₁.output a τ₁)) f) ∂canMeasure (K₁.toBM a) f =
      ⨆ M : ℕ, ∫⁻ τ₁, (∫⁻ τ₂, ENNReal.ofReal (ΦM M (K₂.output (K₁.output a τ₁) τ₂))
        ∂canMeasure (K₂.toBM (K₁.output a τ₁)) f) ∂canMeasure (K₁.toBM a) f := by
    rw [← lintegral_iSup hR_meas_enn (fun M₁ M₂ hle τ₁ =>
      lintegral_mono fun τ₂ => hΦM_mono _ hle)]
    refine lintegral_congr fun τ₁ => ?_
    rw [← lintegral_iSup (f := fun M τ₂ => ENNReal.ofReal (ΦM M (K₂.output (K₁.output a τ₁) τ₂)))
      (fun M => ((hΦM_meas M).comp (K₂.measurable_output_at _)).ennreal_ofReal)
      (fun M₁ M₂ hle τ₂ => hΦM_mono _ hle)]
    exact lintegral_congr fun τ₂ => (hΦM_sup _).symm
  rw [hLHS_sup, hRHS_sup]
  exact iSup_congr hM_eq

/-- Convert a finite `ENNReal.ofReal` `lintegral` bound on a nonnegative measurable function into
both `Integrable` and a real Bochner `integral` bound. -/
lemma integrable_and_integral_le_of_lintegral_ofReal_le {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    {g : Ω → ℝ} (hg_meas : Measurable g) (hg_nn : ∀ ω, 0 ≤ g ω) {B : ℝ} (hB : 0 ≤ B)
    (hle : ∫⁻ ω, ENNReal.ofReal (g ω) ∂μ ≤ ENNReal.ofReal B) :
    Integrable g μ ∧ ∫ ω, g ω ∂μ ≤ B := by
  have hint : Integrable g μ := by
    refine ⟨hg_meas.aestronglyMeasurable, ?_⟩
    rw [hasFiniteIntegral_iff_ofReal (Filter.Eventually.of_forall hg_nn)]
    exact lt_of_le_of_lt hle ENNReal.ofReal_lt_top
  refine ⟨hint, ?_⟩
  have hof := ofReal_integral_eq_lintegral_ofReal hint (Filter.Eventually.of_forall hg_nn)
  rw [← hof] at hle
  exact (ENNReal.ofReal_le_ofReal_iff hB).mp hle

/-- One-step Hoeffding MGF lemma: if `|X| ≤ b` (`0 ≤ b`) and `∫ X dμ = 0`, then
`∫ exp(s * X) dμ ≤ exp(s² / 2 * b²)`. -/
lemma hoeffding_1step_mgf {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
    {X : Ω → ℝ} (hX_meas : Measurable X) {b : ℝ} (hb : 0 ≤ b)
    (hX_bd : ∀ ω, |X ω| ≤ b) (hX_zero : ∫ ω, X ω ∂μ = 0) (s : ℝ) :
    ∫ ω, Real.exp (s * X ω) ∂μ ≤ Real.exp (s ^ 2 / 2 * b ^ 2) := by
  by_cases hb0 : b = 0
  · have h0 : ∀ ω, X ω = 0 := fun ω => abs_nonpos_iff.mp (hb0 ▸ hX_bd ω)
    simp_rw [h0, mul_zero, Real.exp_zero, hb0]; norm_num
  · have hb_pos : 0 < b := lt_of_le_of_ne hb (Ne.symm hb0)
    have hpt : ∀ ω, Real.exp (s * X ω) ≤ Real.cosh (s * b) + (Real.sinh (s * b) / b) * X ω := fun ω => by
      have hlo : -b ≤ X ω := (abs_le.mp (hX_bd ω)).1
      have hhi : X ω ≤ b := (abs_le.mp (hX_bd ω)).2
      set α := (b + X ω) / (2 * b)
      set β := (b - X ω) / (2 * b)
      have hα : 0 ≤ α := div_nonneg (by linarith) (by positivity)
      have hβ : 0 ≤ β := div_nonneg (by linarith) (by positivity)
      have hαβ : α + β = 1 := by dsimp [α, β]; field_simp [hb_pos.ne']; ring
      have hcomb : s * X ω = α * (s * b) + β * (-(s * b)) := by dsimp [α, β]; field_simp [hb_pos.ne']; ring
      have hconv := convexOn_exp.2 (Set.mem_univ (s * b)) (Set.mem_univ (-(s * b))) hα hβ hαβ
      simp only [smul_eq_mul] at hconv; rw [← hcomb] at hconv
      have hrhs : α * Real.exp (s * b) + β * Real.exp (-(s * b)) =
          Real.cosh (s * b) + (Real.sinh (s * b) / b) * X ω := by
        rw [Real.cosh_eq, Real.sinh_eq]; dsimp [α, β]; field_simp [hb_pos.ne']; ring
      linarith
    have hX_int : Integrable X μ :=
      Integrable.of_bound hX_meas.aestronglyMeasurable b (Filter.Eventually.of_forall fun ω => by
        rw [Real.norm_eq_abs]; exact hX_bd ω)
    have hexp_int : Integrable (fun ω => Real.exp (s * X ω)) μ :=
      Integrable.of_bound (Real.continuous_exp.measurable.comp (measurable_const.mul hX_meas)).aestronglyMeasurable
        (Real.exp (|s| * b)) (Filter.Eventually.of_forall fun ω => by
          rw [Real.norm_eq_abs, abs_of_pos (Real.exp_pos _)]
          refine Real.exp_le_exp.mpr ?_
          calc s * X ω ≤ |s * X ω| := le_abs_self _
            _ = |s| * |X ω| := abs_mul _ _
            _ ≤ |s| * b := mul_le_mul_of_nonneg_left (hX_bd ω) (abs_nonneg _))
    calc ∫ ω, Real.exp (s * X ω) ∂μ
        ≤ ∫ ω, (Real.cosh (s * b) + (Real.sinh (s * b) / b) * X ω) ∂μ :=
          integral_mono hexp_int ((integrable_const _).add (hX_int.const_mul _)) hpt
      _ = Real.cosh (s * b) + (Real.sinh (s * b) / b) * ∫ ω, X ω ∂μ := by
          rw [integral_add (integrable_const _) (hX_int.const_mul _),
            integral_const, probReal_univ, one_smul, integral_const_mul]
      _ = Real.cosh (s * b) := by rw [hX_zero, mul_zero, add_zero]
      _ ≤ Real.exp (s ^ 2 / 2 * b ^ 2) := by
          have := cosh_le_exp_half_sq (s * b)
          exact le_trans this (le_of_eq (by congr 1; ring))

/-- **Reusable Step-Indexed `iterKernel` Martingale MGF Bound**:
If `K : HaltingKernel d B α α` maps `S k` into `S (k + 1)` and `Φ : ℕ → α → ℝ` is a measurable
martingale on `S` with step bounds `|Φ (k+1) (K.output a τ) - Φ k a| ≤ b k` and conditional mean `0`,
then for every `m` and `s : ℝ`:
`E[exp(s * (Φ m (out_m) - Φ 0 a₀))] ≤ exp(s² / 2 * ∑_{k < m} (b k)²)`! -/
theorem iterKernel_exp_mgf_le {B : ℕ} {α : Type} [MeasurableSpace α]
    (K : HaltingKernel d B α α) {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    (S : ℕ → Set α) (hpres : ∀ k, ∀ a ∈ S k, ∀ τ : Transcript d B, K.output a τ ∈ S (k + 1))
    (Φ : ℕ → α → ℝ) (hΦ_meas : ∀ k, Measurable (Φ k))
    (b : ℕ → ℝ) (hb : ∀ k, 0 ≤ b k) (s : ℝ) :
    ∀ (m : ℕ) (a₀ : α), a₀ ∈ S 0 →
      (∀ k < m, ∀ a ∈ S k, ∀ τ : Transcript d B, |Φ (k + 1) (K.output a τ) - Φ k a| ≤ b k) →
      (∀ k < m, ∀ a ∈ S k, ∫ τ, (Φ (k + 1) (K.output a τ) - Φ k a) ∂canMeasure (K.toBM a) f = 0) →
      ∫⁻ τ, ENNReal.ofReal (Real.exp (s * (Φ m ((iterKernel K m).output a₀ τ) - Φ 0 a₀)))
        ∂canMeasure ((iterKernel K m).toBM a₀) f ≤
      ENNReal.ofReal (Real.exp (s ^ 2 / 2 * ∑ k ∈ Finset.range m, (b k) ^ 2))
  | 0, a₀, _, _, _ => by
      have : IsProbabilityMeasure (canMeasure ((iterKernel K 0).toBM a₀) f) := isProbabilityMeasure_canMeasure _ hf
      have h0 : ∀ τ : Transcript d 0, (iterKernel K 0).output a₀ τ = a₀ := fun _ => rfl
      simp_rw [h0, sub_self, mul_zero, Real.exp_zero, Finset.range_zero, Finset.sum_empty, mul_zero, Real.exp_zero]
      simp
  | m + 1, a₀, ha₀, hbd, hzero => by
      have ih := iterKernel_exp_mgf_le K hf S hpres Φ hΦ_meas b hb s m a₀ ha₀
        (fun k hk => hbd k (Nat.lt_succ_of_lt hk))
        (fun k hk => hzero k (Nat.lt_succ_of_lt hk))
      have hS_m : ∀ τ : Transcript d (B * m), (iterKernel K m).output a₀ τ ∈ S m :=
        iterKernel_preserves_indexed K S hpres m a₀ ha₀
      change ∫⁻ τ, ENNReal.ofReal (Real.exp (s * (Φ (m + 1) (((iterKernel K m).comp K).output a₀ τ) - Φ 0 a₀)))
        ∂canMeasure (((iterKernel K m).comp K).toBM a₀) f ≤ _
      have hcomp := HaltingKernel.lintegral_comp_out (iterKernel K m) K a₀ hf
        (Φ := fun x => Real.exp (s * (Φ (m + 1) x - Φ 0 a₀)))
        (Real.continuous_exp.measurable.comp (measurable_const.mul ((hΦ_meas (m + 1)).sub measurable_const)))
        (fun _ => (Real.exp_pos _).le)
      rw [hcomp]
      have hstep : ∀ τ₁ : Transcript d (B * m),
          ∫⁻ τ₂, ENNReal.ofReal (Real.exp (s * (Φ (m + 1) (K.output ((iterKernel K m).output a₀ τ₁) τ₂) - Φ 0 a₀)))
            ∂canMeasure (K.toBM ((iterKernel K m).output a₀ τ₁)) f ≤
          ENNReal.ofReal (Real.exp (s ^ 2 / 2 * (b m) ^ 2)) *
            ENNReal.ofReal (Real.exp (s * (Φ m ((iterKernel K m).output a₀ τ₁) - Φ 0 a₀))) := fun τ₁ => by
        set a := (iterKernel K m).output a₀ τ₁
        have haS : a ∈ S m := hS_m τ₁
        have : IsProbabilityMeasure (canMeasure (K.toBM a) f) := isProbabilityMeasure_canMeasure _ hf
        have hsplit : ∀ τ₂, ENNReal.ofReal (Real.exp (s * (Φ (m + 1) (K.output a τ₂) - Φ 0 a₀))) =
            ENNReal.ofReal (Real.exp (s * (Φ m a - Φ 0 a₀))) *
              ENNReal.ofReal (Real.exp (s * (Φ (m + 1) (K.output a τ₂) - Φ m a))) := fun τ₂ => by
          rw [← ENNReal.ofReal_mul (Real.exp_pos _).le, ← Real.exp_add]; congr 2; ring
        simp_rw [hsplit]
        rw [lintegral_const_mul' _ _ ENNReal.ofReal_ne_top]
        rw [mul_comm]
        refine mul_le_mul' ?_ le_rfl
        have h1step := hoeffding_1step_mgf (μ := canMeasure (K.toBM a) f)
          (((hΦ_meas (m + 1)).comp (K.measurable_output_at a)).sub measurable_const)
          (hb m) (hbd m (Nat.lt_succ_self m) a haS) (hzero m (Nat.lt_succ_self m) a haS) s
        have hexp_int : Integrable (fun τ₂ => Real.exp (s * (Φ (m + 1) (K.output a τ₂) - Φ m a))) (canMeasure (K.toBM a) f) :=
          Integrable.of_bound (Real.continuous_exp.measurable.comp
            (measurable_const.mul (((hΦ_meas (m + 1)).comp (K.measurable_output_at a)).sub measurable_const))).aestronglyMeasurable
            (Real.exp (|s| * b m)) (Filter.Eventually.of_forall fun τ₂ => by
              rw [Real.norm_eq_abs, abs_of_pos (Real.exp_pos _)]
              refine Real.exp_le_exp.mpr ?_
              calc s * (Φ (m + 1) (K.output a τ₂) - Φ m a) ≤ |s * (Φ (m + 1) (K.output a τ₂) - Φ m a)| := le_abs_self _
                _ = |s| * |Φ (m + 1) (K.output a τ₂) - Φ m a| := abs_mul _ _
                _ ≤ |s| * b m := mul_le_mul_of_nonneg_left (hbd m (Nat.lt_succ_self m) a haS τ₂) (abs_nonneg _))
        rw [← ofReal_integral_eq_lintegral_ofReal hexp_int (Filter.Eventually.of_forall fun _ => (Real.exp_pos _).le)]
        exact ENNReal.ofReal_le_ofReal h1step
      calc _ ≤ ∫⁻ τ₁, (ENNReal.ofReal (Real.exp (s ^ 2 / 2 * (b m) ^ 2)) *
              ENNReal.ofReal (Real.exp (s * (Φ m ((iterKernel K m).output a₀ τ₁) - Φ 0 a₀))))
            ∂canMeasure ((iterKernel K m).toBM a₀) f := lintegral_mono hstep
        _ = ENNReal.ofReal (Real.exp (s ^ 2 / 2 * (b m) ^ 2)) *
              ∫⁻ τ₁, ENNReal.ofReal (Real.exp (s * (Φ m ((iterKernel K m).output a₀ τ₁) - Φ 0 a₀)))
            ∂canMeasure ((iterKernel K m).toBM a₀) f :=
            lintegral_const_mul _ ((Real.continuous_exp.measurable.comp
              (measurable_const.mul (((hΦ_meas m).comp ((iterKernel K m).measurable_output_at a₀)).sub measurable_const))).ennreal_ofReal)
        _ ≤ ENNReal.ofReal (Real.exp (s ^ 2 / 2 * (b m) ^ 2)) *
              ENNReal.ofReal (Real.exp (s ^ 2 / 2 * ∑ k ∈ Finset.range m, (b k) ^ 2)) :=
            mul_le_mul' le_rfl ih
        _ = ENNReal.ofReal (Real.exp (s ^ 2 / 2 * ∑ k ∈ Finset.range (m + 1), (b k) ^ 2)) := by
            rw [← ENNReal.ofReal_mul (Real.exp_pos _).le, ← Real.exp_add, Finset.sum_range_succ]; congr 2; ring

/-- Reusable one-sided Azuma–Hoeffding tail for step-indexed `iterKernel` martingales! -/
theorem iterKernel_martingale_tail_le {B : ℕ} {α : Type} [MeasurableSpace α]
    (K : HaltingKernel d B α α) {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    (S : ℕ → Set α) (hpres : ∀ k, ∀ a ∈ S k, ∀ τ : Transcript d B, K.output a τ ∈ S (k + 1))
    (Φ : ℕ → α → ℝ) (hΦ_meas : ∀ k, Measurable (Φ k))
    (b : ℕ → ℝ) (hb : ∀ k, 0 ≤ b k) (m : ℕ) (a₀ : α) (ha₀ : a₀ ∈ S 0)
    (hbd : ∀ k < m, ∀ a ∈ S k, ∀ τ : Transcript d B, |Φ (k + 1) (K.output a τ) - Φ k a| ≤ b k)
    (hzero : ∀ k < m, ∀ a ∈ S k, ∫ τ, (Φ (k + 1) (K.output a τ) - Φ k a) ∂canMeasure (K.toBM a) f = 0)
    {u V : ℝ} (hu : 0 ≤ u) (hV : 0 < V) (hsum_le : ∑ k ∈ Finset.range m, (b k) ^ 2 ≤ V) :
    ((canMeasure ((iterKernel K m).toBM a₀) f)
      {τ | u ≤ Φ m ((iterKernel K m).output a₀ τ) - Φ 0 a₀}).toReal ≤
      Real.exp (-u ^ 2 / (2 * V)) := by
  have : IsProbabilityMeasure (canMeasure ((iterKernel K m).toBM a₀) f) := isProbabilityMeasure_canMeasure _ hf
  let s := u / V
  have hs : 0 ≤ s := div_nonneg hu hV.le
  have hmgf := iterKernel_exp_mgf_le K hf S hpres Φ hΦ_meas b hb s m a₀ ha₀ hbd hzero
  set A : Set (Transcript d (B * m)) := {τ | u ≤ Φ m ((iterKernel K m).output a₀ τ) - Φ 0 a₀}
  have hA_meas : MeasurableSet A :=
    measurableSet_le measurable_const (((hΦ_meas m).comp ((iterKernel K m).measurable_output_at a₀)).sub measurable_const)
  have hmarkov : ENNReal.ofReal (Real.exp (s * u)) * (canMeasure ((iterKernel K m).toBM a₀) f) A ≤
      ∫⁻ τ, ENNReal.ofReal (Real.exp (s * (Φ m ((iterKernel K m).output a₀ τ) - Φ 0 a₀)))
        ∂canMeasure ((iterKernel K m).toBM a₀) f := by
    calc ENNReal.ofReal (Real.exp (s * u)) * (canMeasure ((iterKernel K m).toBM a₀) f) A
        = ∫⁻ τ, A.indicator (fun _ => ENNReal.ofReal (Real.exp (s * u))) τ
            ∂canMeasure ((iterKernel K m).toBM a₀) f := by
          rw [lintegral_indicator hA_meas, setLIntegral_const]
      _ ≤ ∫⁻ τ, ENNReal.ofReal (Real.exp (s * (Φ m ((iterKernel K m).output a₀ τ) - Φ 0 a₀)))
            ∂canMeasure ((iterKernel K m).toBM a₀) f := by
          refine lintegral_mono fun τ => ?_
          by_cases hτ : τ ∈ A
          · simp only [Set.indicator, hτ, ↓reduceIte]
            exact ENNReal.ofReal_le_ofReal (Real.exp_le_exp.mpr (mul_le_mul_of_nonneg_left hτ hs))
          · simp [Set.indicator, hτ]
  have hle_tot : ENNReal.ofReal (Real.exp (s * u)) * (canMeasure ((iterKernel K m).toBM a₀) f) A ≤
      ENNReal.ofReal (Real.exp (s ^ 2 / 2 * V)) :=
    le_trans (le_trans hmarkov hmgf) (ENNReal.ofReal_le_ofReal (Real.exp_le_exp.mpr
      (mul_le_mul_of_nonneg_left hsum_le (by positivity))))
  have hreal := ENNReal.toReal_mono ENNReal.ofReal_ne_top hle_tot
  rw [ENNReal.toReal_mul, ENNReal.toReal_ofReal (Real.exp_pos _).le,
    ENNReal.toReal_ofReal (Real.exp_pos _).le] at hreal
  have hdiv : ((canMeasure ((iterKernel K m).toBM a₀) f) A).toReal ≤
      Real.exp (s ^ 2 / 2 * V) / Real.exp (s * u) :=
    (le_div_iff₀' (Real.exp_pos _)).mpr hreal
  refine le_trans hdiv (le_of_eq ?_)
  rw [← Real.exp_sub]; congr 1
  dsimp [s]; field_simp [hV.ne']; ring

/-- If a bounded measurable functional `ψ : α → ℝ` is invariant under `K` along every step `k`
with `m ≤ k < nMax` on a step-indexed invariant `S`, then `E[ψ (iterKernel K n)] = E[ψ (iterKernel K m)]`
for all `m ≤ n ≤ nMax`. -/
lemma iterKernel_integral_prefix_invariant {α : Type} [MeasurableSpace α] {N : ℕ}
    (K : HaltingKernel d N α α) {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    (S : ℕ → Set α)
    (hpres : ∀ k, ∀ st ∈ S k, ∀ τ : Transcript d N, K.output st τ ∈ S (k + 1))
    {m nMax : ℕ} {ψ : α → ℝ} (hψ_meas : Measurable ψ) {C : ℝ} (hψ_bd : ∀ a, |ψ a| ≤ C)
    (hinv : ∀ k, m ≤ k → k < nMax → ∀ st ∈ S k, ∀ τ : Transcript d N, ψ (K.output st τ) = ψ st)
    (s₀ : α) (hs₀ : s₀ ∈ S 0) :
    ∀ r : ℕ, m + r ≤ nMax →
      ∫ τ, ψ ((iterKernel K (m + r)).output s₀ τ) ∂canMeasure ((iterKernel K (m + r)).toBM s₀) f =
      ∫ τ, ψ ((iterKernel K m).output s₀ τ) ∂canMeasure ((iterKernel K m).toBM s₀) f
  | 0, _ => rfl
  | r + 1, hr => by
      have hmr_lt : m + r < nMax := by omega
      have hmr_le : m + r ≤ nMax := by omega
      change ∫ τ, ψ (((iterKernel K (m + r)).comp K).output s₀ τ)
        ∂canMeasure (((iterKernel K (m + r)).comp K).toBM s₀) f = _
      rw [HaltingKernel.integral_comp_out (iterKernel K (m + r)) K s₀ hf hψ_meas hψ_bd]
      have hinner : ∀ τ₁ : Transcript d (N * (m + r)),
          ∫ τ₂, ψ (K.output ((iterKernel K (m + r)).output s₀ τ₁) τ₂)
            ∂canMeasure (K.toBM ((iterKernel K (m + r)).output s₀ τ₁)) f =
          ψ ((iterKernel K (m + r)).output s₀ τ₁) := fun τ₁ => by
        have : IsProbabilityMeasure (canMeasure (K.toBM ((iterKernel K (m + r)).output s₀ τ₁)) f) :=
          isProbabilityMeasure_canMeasure _ hf
        have hst : (iterKernel K (m + r)).output s₀ τ₁ ∈ S (m + r) :=
          iterKernel_preserves_indexed K S hpres (m + r) s₀ hs₀ τ₁
        have hcon : ∀ τ₂, ψ (K.output ((iterKernel K (m + r)).output s₀ τ₁) τ₂) =
            ψ ((iterKernel K (m + r)).output s₀ τ₁) :=
          fun τ₂ => hinv (m + r) (Nat.le_add_right m r) hmr_lt _ hst τ₂
        simp_rw [hcon, integral_const, probReal_univ, one_smul]
      simp_rw [hinner]
      exact iterKernel_integral_prefix_invariant K hf S hpres hψ_meas hψ_bd hinv s₀ hs₀ r hmr_le

/-- Probability specialization of `iterKernel_integral_prefix_invariant`. -/
lemma iterKernel_prob_prefix_invariant {α : Type} [MeasurableSpace α] {N : ℕ}
    (K : HaltingKernel d N α α) {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    (S : ℕ → Set α)
    (hpres : ∀ k, ∀ st ∈ S k, ∀ τ : Transcript d N, K.output st τ ∈ S (k + 1))
    {m n : ℕ} (hmn : m ≤ n) {E : Set α} (hE_meas : MeasurableSet E)
    (hinv : ∀ k, m ≤ k → k < n → ∀ st ∈ S k, ∀ τ : Transcript d N, K.output st τ ∈ E ↔ st ∈ E)
    (s₀ : α) (hs₀ : s₀ ∈ S 0) :
    ((canMeasure ((iterKernel K n).toBM s₀) f) {τ | (iterKernel K n).output s₀ τ ∈ E}).toReal =
    ((canMeasure ((iterKernel K m).toBM s₀) f) {τ | (iterKernel K m).output s₀ τ ∈ E}).toReal := by
  let ψ : α → ℝ := E.indicator (fun _ => (1 : ℝ))
  have hψ_meas : Measurable ψ := measurable_const.indicator hE_meas
  have hψ_bd : ∀ a, |ψ a| ≤ 1 := fun a => by
    by_cases ha : a ∈ E <;> simp [ψ, ha]
  have hψ_inv : ∀ k, m ≤ k → k < n → ∀ st ∈ S k, ∀ τ, ψ (K.output st τ) = ψ st := fun k hmk hkn st hst τ => by
    by_cases ha : st ∈ E
    · have ha' : K.output st τ ∈ E := (hinv k hmk hkn st hst τ).mpr ha
      simp [ψ, ha, ha']
    · have ha' : K.output st τ ∉ E := fun h => ha ((hinv k hmk hkn st hst τ).mp h)
      simp [ψ, ha, ha']
  have heq := iterKernel_integral_prefix_invariant K hf S hpres (nMax := n) hψ_meas hψ_bd hψ_inv s₀ hs₀ (n - m) (by omega)
  have hnm : m + (n - m) = n := by omega
  have hL : ∀ (k : ℕ),
      ∫ τ, ψ ((iterKernel K k).output s₀ τ) ∂canMeasure ((iterKernel K k).toBM s₀) f =
        ((canMeasure ((iterKernel K k).toBM s₀) f) {τ | (iterKernel K k).output s₀ τ ∈ E}).toReal := fun k => by
    have hpre : MeasurableSet {τ | (iterKernel K k).output s₀ τ ∈ E} :=
      ((iterKernel K k).measurable_output_at s₀) hE_meas
    have hind : (fun τ => ψ ((iterKernel K k).output s₀ τ)) =
        ({τ | (iterKernel K k).output s₀ τ ∈ E}).indicator (fun _ => (1 : ℝ)) := by
      funext τ; by_cases h : (iterKernel K k).output s₀ τ ∈ E <;> simp [ψ, h]
    rw [hind, integral_indicator_const _ hpre, smul_eq_mul, mul_one]; rfl
  rw [hL (m + (n - m)), hL m, hnm] at heq
  exact heq

end KernelMartingaleTools

/-! ### Part 2: Sampler Parameters, Scale Bounds, and `f`-Independent Kernels -/

section SamplerDefs

variable {d : ℕ}

/-- Temperature parameter `θ = 1 / (d L^{100})` (`main.tex` line 1500). -/
noncomputable def potTheta (P : StageParams d) : ℝ :=
  1 / ((d : ℝ) * P.L ^ 100)

/-- Discretization step size `τ = 2 θ / B_g²` (`main.tex` line 1538). -/
noncomputable def samplerTau (P : StageParams d) : ℝ :=
  2 * potTheta P / gradBg P ^ 2

/-- Number of Langevin iterations `n_s = ⌈L² / τ⌉` (`main.tex` line 1538). -/
noncomputable def samplerSteps (P : StageParams d) : ℕ :=
  Nat.ceil (P.L ^ 2 / samplerTau P)

/-- Coupling error threshold `r_* = L² √θ` (`main.tex` line 1654). -/
noncomputable def samplerErrRad (P : StageParams d) : ℝ :=
  P.L ^ 2 * Real.sqrt (potTheta P)

lemma potTheta_pos (P : StageParams d) : 0 < potTheta P := by
  unfold potTheta
  have hd : (0 : ℝ) < d := Nat.cast_pos.mpr (by have := P.hd; omega)
  exact div_pos zero_lt_one (mul_pos hd (pow_pos P.L_pos 100))

lemma samplerTau_pos (P : StageParams d) : 0 < samplerTau P :=
  div_pos (mul_pos (by norm_num) (potTheta_pos P)) (sq_pos_of_pos (gradBg_pos P))

lemma samplerSteps_pos (P : StageParams d) : 0 < samplerSteps P :=
  Nat.ceil_pos.mpr (div_pos (sq_pos_of_pos P.L_pos) (samplerTau_pos P))

lemma samplerErrRad_pos (P : StageParams d) : 0 < samplerErrRad P :=
  mul_pos (sq_pos_of_pos P.L_pos) (Real.sqrt_pos.mpr (potTheta_pos P))

lemma sampler_sqrt_two_tau_theta (P : StageParams d) :
    Real.sqrt (2 * samplerTau P * potTheta P) = samplerTau P * gradBg P := by
  have hτ0 := samplerTau_pos P
  have hBg0 := gradBg_pos P
  have heq : 2 * samplerTau P * potTheta P = (samplerTau P * gradBg P) ^ 2 := by
    unfold samplerTau; field_simp [hBg0.ne']
  rw [heq, Real.sqrt_sq (mul_nonneg hτ0.le hBg0.le)]

lemma samplerTau_eq_explicit (P : StageParams d) :
    samplerTau P = 2 * P.G ^ 2 / ((d : ℝ) * fineA P ^ 2 * P.L ^ 200) := by
  unfold samplerTau potTheta gradBg
  have hd : (d : ℝ) ≠ 0 := (Nat.cast_pos.mpr (by have := P.hd; omega)).ne'
  have hA : fineA P ≠ 0 := (fineA_pos P).ne'
  have hL : P.L ≠ 0 := P.L_pos.ne'
  have hG : P.G ≠ 0 := P.hG0.ne'
  field_simp [hd, hA, hL, hG]

lemma samplerTau_le_inv_L200 (P : StageParams d) :
    samplerTau P ≤ 2 / ((d : ℝ) * P.L ^ 200) := by
  rw [samplerTau_eq_explicit]
  have hd : (0 : ℝ) < d := Nat.cast_pos.mpr (by have := P.hd; omega)
  have hG2 : P.G ^ 2 ≤ 1 := by nlinarith [P.hG0, P.hG1]
  have hA2 : 1 ≤ fineA P ^ 2 := one_le_pow₀ (fineA_ge_one P)
  have hden : (d : ℝ) * P.L ^ 200 ≤ (d : ℝ) * fineA P ^ 2 * P.L ^ 200 := by
    have : 0 ≤ (d : ℝ) * P.L ^ 200 := by positivity
    nlinarith
  calc 2 * P.G ^ 2 / ((d : ℝ) * fineA P ^ 2 * P.L ^ 200)
      ≤ 2 * 1 / ((d : ℝ) * fineA P ^ 2 * P.L ^ 200) :=
        div_le_div_of_nonneg_right (by linarith) (by positivity)
    _ ≤ 2 / ((d : ℝ) * P.L ^ 200) := by
        rw [mul_one]; exact div_le_div_of_nonneg_left (by norm_num) (mul_pos hd (pow_pos P.L_pos 200)) hden

lemma samplerTau_mul_M_le (P : StageParams d) (hL500 : 500000 ≤ P.L) :
    samplerTau P * (1 + 500 * fineA P ^ 2 * P.L ^ 10 / P.G) ≤
      1002 / ((d : ℝ) * P.L ^ 190) ∧
    samplerTau P * (1 + 500 * fineA P ^ 2 * P.L ^ 10 / P.G) ≤ 1 / 4 := by
  have hd : (0 : ℝ) < d := Nat.cast_pos.mpr (by have := P.hd; omega)
  have hd1 : (1 : ℝ) ≤ (d : ℝ) := Nat.one_le_cast.mpr P.hd
  have hA1 := fineA_ge_one P; have hA0 := fineA_pos P
  have hL1 := P.L_ge_one; have hL0 := P.L_pos
  have hG0 := P.hG0; have hG1 := P.hG1
  have h1le : 1 ≤ fineA P ^ 2 * P.L ^ 10 / P.G := by
    rw [one_le_div hG0]
    have : 1 ≤ fineA P ^ 2 * P.L ^ 10 := by nlinarith [one_le_pow₀ hA1 (n := 2), one_le_pow₀ hL1 (n := 10)]
    linarith
  have hM_le : 1 + 500 * fineA P ^ 2 * P.L ^ 10 / P.G ≤ 501 * fineA P ^ 2 * P.L ^ 10 / P.G := by
    linarith [show fineA P ^ 2 * P.L ^ 10 / P.G + 500 * fineA P ^ 2 * P.L ^ 10 / P.G =
      501 * fineA P ^ 2 * P.L ^ 10 / P.G by ring]
  have hbound : samplerTau P * (1 + 500 * fineA P ^ 2 * P.L ^ 10 / P.G) ≤ 1002 / ((d : ℝ) * P.L ^ 190) := by
    calc samplerTau P * (1 + 500 * fineA P ^ 2 * P.L ^ 10 / P.G)
        ≤ samplerTau P * (501 * fineA P ^ 2 * P.L ^ 10 / P.G) :=
          mul_le_mul_of_nonneg_left hM_le (samplerTau_pos P).le
      _ = 1002 * P.G / ((d : ℝ) * P.L ^ 190) := by
          rw [samplerTau_eq_explicit]
          have hAne : fineA P ≠ 0 := hA0.ne'; have hLne : P.L ≠ 0 := hL0.ne'
          field_simp [hd.ne', hAne, hLne, hG0.ne']; ring
      _ ≤ 1002 / ((d : ℝ) * P.L ^ 190) :=
          div_le_div_of_nonneg_right (by linarith) (by positivity)
  refine ⟨hbound, le_trans hbound ?_⟩
  rw [div_le_div_iff₀ (by positivity) (by norm_num)]
  have hL190 : 500000 ≤ P.L ^ 190 := le_trans hL500 (le_self_pow₀ hL1 (by norm_num))
  nlinarith

lemma samplerSteps_mul_tau_ge (P : StageParams d) :
    P.L ^ 2 ≤ (samplerSteps P : ℝ) * samplerTau P :=
  (div_le_iff₀ (samplerTau_pos P)).mp (Nat.le_ceil _)

lemma samplerSteps_le_explicit (P : StageParams d) :
    (samplerSteps P : ℝ) ≤ 2 * (d : ℝ) * fineA P ^ 2 * P.L ^ 202 / P.G ^ 2 := by
  have hd1 : (1 : ℝ) ≤ (d : ℝ) := Nat.one_le_cast.mpr P.hd
  have hA1 := fineA_ge_one P; have hL1 := P.L_ge_one
  have hG0 := P.hG0; have hG1 := P.hG1
  have hceil : (samplerSteps P : ℝ) ≤ P.L ^ 2 / samplerTau P + 1 :=
    (Nat.ceil_lt_add_one (div_nonneg (sq_nonneg P.L) (samplerTau_pos P).le)).le
  have hdiv : P.L ^ 2 / samplerTau P = (d : ℝ) * fineA P ^ 2 * P.L ^ 202 / (2 * P.G ^ 2) := by
    rw [samplerTau_eq_explicit]
    have hd0 : (d : ℝ) ≠ 0 := (by linarith : (0 : ℝ) < d).ne'
    have hA0 : fineA P ≠ 0 := (fineA_pos P).ne'
    have hL0 : P.L ≠ 0 := P.L_pos.ne'
    field_simp [hd0, hA0, hL0, hG0.ne']
  have h1le : 1 ≤ (d : ℝ) * fineA P ^ 2 * P.L ^ 202 / P.G ^ 2 := by
    rw [one_le_div (sq_pos_of_pos hG0)]
    have hG2 : P.G ^ 2 ≤ 1 := by nlinarith
    have hnum : 1 ≤ (d : ℝ) * fineA P ^ 2 * P.L ^ 202 := by
      have ha2 : 1 ≤ fineA P ^ 2 := one_le_pow₀ hA1
      have hL202 : 1 ≤ P.L ^ 202 := one_le_pow₀ hL1
      calc (1 : ℝ) = 1 * 1 * 1 := by norm_num
        _ ≤ (d : ℝ) * fineA P ^ 2 * P.L ^ 202 :=
            mul_le_mul (mul_le_mul hd1 ha2 zero_le_one (by positivity)) hL202 zero_le_one (by positivity)
    linarith
  rw [hdiv] at hceil
  have hnn : 0 ≤ (d : ℝ) * fineA P ^ 2 * P.L ^ 202 / P.G ^ 2 := by positivity
  have hhalf : (d : ℝ) * fineA P ^ 2 * P.L ^ 202 / (2 * P.G ^ 2) =
      (1 / 2 : ℝ) * ((d : ℝ) * fineA P ^ 2 * P.L ^ 202 / P.G ^ 2) := by ring
  have h2eq : 2 * (d : ℝ) * fineA P ^ 2 * P.L ^ 202 / P.G ^ 2 =
      2 * ((d : ℝ) * fineA P ^ 2 * P.L ^ 202 / P.G ^ 2) := by ring
  rw [hhalf] at hceil; rw [h2eq]; linarith

lemma fineA_le_1000_d (P : StageParams d) : fineA P ≤ 1000 * (d : ℝ) := by
  unfold fineA StageParams.R StageParams.κ
  have hd1 : (1 : ℝ) ≤ (d : ℝ) := Nat.one_le_cast.mpr P.hd
  have hd0 : (0 : ℝ) < d := by linarith
  rw [Real.sqrt_eq_rpow]
  have hprod : (d : ℝ) ^ (1 / 2 : ℝ) * (1000 * (d : ℝ) ^ (1 / 6 : ℝ)) = 1000 * (d : ℝ) ^ (2 / 3 : ℝ) := by
    rw [mul_left_comm, ← Real.rpow_add hd0]; norm_num
  rw [hprod]
  have hrp : (d : ℝ) ^ (2 / 3 : ℝ) ≤ (d : ℝ) ^ (1 : ℝ) := Real.rpow_le_rpow_of_exponent_le hd1 (by norm_num)
  rw [Real.rpow_one] at hrp; linarith

lemma stageK_le_two_sqrt_d_L6 (P : StageParams d) :
    (P.K : ℝ) ≤ 2 * Real.sqrt (d : ℝ) * P.L ^ 6 := by
  unfold StageParams.K StageParams.D StageParams.R
  have hd0 : (0 : ℝ) < d := Nat.cast_pos.mpr (by have := P.hd; omega)
  have hd1 : (1 : ℝ) ≤ (d : ℝ) := Nat.one_le_cast.mpr P.hd
  have hsq1 : 1 ≤ Real.sqrt (d : ℝ) := Real.one_le_sqrt.mpr hd1
  have hL6 : 1 ≤ P.L ^ 6 := one_le_pow₀ P.L_ge_one
  have hdiv : (d : ℝ) * P.L ^ 6 / Real.sqrt (d : ℝ) = Real.sqrt (d : ℝ) * P.L ^ 6 := by
    have hne : Real.sqrt (d : ℝ) ≠ 0 := (Real.sqrt_pos.mpr hd0).ne'
    rw [div_eq_iff hne]
    calc (d : ℝ) * P.L ^ 6 = (Real.sqrt (d : ℝ) * Real.sqrt (d : ℝ)) * P.L ^ 6 := by rw [Real.mul_self_sqrt hd0.le]
      _ = Real.sqrt (d : ℝ) * P.L ^ 6 * Real.sqrt (d : ℝ) := by ring
  have hceil : (Nat.ceil ((d : ℝ) * P.L ^ 6 / Real.sqrt (d : ℝ)) : ℝ) ≤ (d : ℝ) * P.L ^ 6 / Real.sqrt (d : ℝ) + 1 :=
    (Nat.ceil_lt_add_one (by positivity)).le
  have h1le : 1 ≤ Real.sqrt (d : ℝ) * P.L ^ 6 := by simpa using mul_le_mul hsq1 hL6 zero_le_one (Real.sqrt_nonneg _)
  rw [hdiv] at hceil ⊢; linarith

lemma majM0_add_one_le (P : StageParams d) :
    ((majM0 P : ℝ) + 1) ≤ 5 * P.L ^ 6 := by
  unfold majM0 majHalf
  have hL6 : 1 ≤ P.L ^ 6 := one_le_pow₀ P.L_ge_one
  have hc : (Nat.ceil (P.L ^ 6 / 2) : ℝ) ≤ P.L ^ 6 / 2 + 1 := (Nat.ceil_lt_add_one (by positivity)).le
  push_cast; linarith

/-- Full `f`-independent trace state carried across `n` Langevin steps:
`((m, A, y), X_k, sumX_k, k, hist)` where `hist[i] = (X_i, (D_i, I_i, v_i))` for `i < k`. -/
abbrev SamplerTrace (d n : ℕ) :=
  GradIn d × EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) × ℕ ×
    (Fin n → EuclideanSpace ℝ (Fin d) × GradOut d)

/-- Initial trace state at frozen `(m, A, y)`: `X₀ = y`, `sumX₀ = 0`, `k = 0`. -/
def samplerInit (n : ℕ) (a : GradIn d) : SamplerTrace d n :=
  (a, a.2.2, 0, 0, fun _ => (0, (0, false, 0)))

lemma measurable_samplerInit (n : ℕ) : Measurable (samplerInit (d := d) n) :=
  measurable_id.prodMk ((measurable_snd.comp measurable_snd).prodMk
    (measurable_const.prodMk (measurable_const.prodMk measurable_const)))

/-- Deterministic state update for one Langevin step (`eq:iterate`):
`X_{k+1} = X_k - τ (X_k - y + D_k)`, `sumX_{k+1} = sumX_k + X_k`, `k' = k + 1`,
`hist'[k] = (X_k, out_k)`. -/
noncomputable def samplerStepUpdate (P : StageParams d) (n : ℕ)
    (p : SamplerTrace d n × GradOut d) : SamplerTrace d n :=
  let st := p.1
  let out := p.2
  let y := st.1.2.2
  let x := st.2.1
  let sumX := st.2.2.1
  let k := st.2.2.2.1
  let hist := st.2.2.2.2
  (st.1, x - samplerTau P • (x - y + out.1), sumX + x, k + 1,
    fun i => if i.1 = k then (x, out) else hist i)

lemma measurable_samplerStepUpdate (P : StageParams d) (n : ℕ) :
    Measurable (samplerStepUpdate P n) := by
  let S := SamplerTrace d n × GradOut d
  have ha : Measurable (fun p : S => p.1.1) := measurable_fst.comp measurable_fst
  have hy : Measurable (fun p : S => p.1.1.2.2) := measurable_snd.comp (measurable_snd.comp ha)
  have hx : Measurable (fun p : S => p.1.2.1) := measurable_fst.comp (measurable_snd.comp measurable_fst)
  have hsum : Measurable (fun p : S => p.1.2.2.1) :=
    measurable_fst.comp (measurable_snd.comp (measurable_snd.comp measurable_fst))
  have hk : Measurable (fun p : S => p.1.2.2.2.1) :=
    measurable_fst.comp (measurable_snd.comp (measurable_snd.comp (measurable_snd.comp measurable_fst)))
  have hhist : Measurable (fun p : S => p.1.2.2.2.2) :=
    measurable_snd.comp (measurable_snd.comp (measurable_snd.comp (measurable_snd.comp measurable_fst)))
  have hout : Measurable (fun p : S => p.2) := measurable_snd
  have hD : Measurable (fun p : S => p.2.1) := measurable_fst.comp hout
  have hx' : Measurable (fun p : S => p.1.2.1 - samplerTau P • (p.1.2.1 - p.1.1.2.2 + p.2.1)) :=
    hx.sub (((hx.sub hy).add hD).const_smul (samplerTau P))
  have hsum' : Measurable (fun p : S => p.1.2.2.1 + p.1.2.1) := hsum.add hx
  have hk' : Measurable (fun p : S => p.1.2.2.2.1 + 1) :=
    (Measurable.of_discrete (f := fun j : ℕ => j + 1)).comp hk
  have hhist' : Measurable (fun p : S => fun i : Fin n =>
      if i.1 = p.1.2.2.2.1 then (p.1.2.1, p.2) else p.1.2.2.2.2 i) :=
    measurable_pi_iff.mpr fun i =>
      Measurable.ite (hk (measurableSet_singleton i.1))
        (hx.prodMk hout) ((measurable_pi_apply i).comp hhist)
  exact ha.prodMk (hx'.prodMk (hsum'.prodMk (hk'.prodMk hhist')))

/-- Single Langevin step halting kernel wrapping `gradEstKernel P` (`0` extra plays). -/
noncomputable def samplerStepKernel (P : StageParams d) (n : ℕ) :
    HaltingKernel d (gradEstBudget P) (SamplerTrace d n) (SamplerTrace d n) :=
  (((gradEstKernel P).comapIn (fun st : SamplerTrace d n => (st.1.1, st.1.2.1, st.2.1))
    ((measurable_fst.comp measurable_fst).prodMk
      ((measurable_fst.comp (measurable_snd.comp measurable_fst)).prodMk
        (measurable_fst.comp measurable_snd)))).withInput).mapOut
    (samplerStepUpdate P n) (measurable_samplerStepUpdate P n)

lemma samplerStepKernel_toBM (P : StageParams d) (n : ℕ) (st : SamplerTrace d n) :
    (samplerStepKernel P n).toBM st = (gradEstKernel P).toBM (st.1.1, st.1.2.1, st.2.1) := by
  unfold samplerStepKernel
  rw [HaltingKernel.toBM_mapOut, HaltingKernel.toBM_withInput, HaltingKernel.toBM_comapIn]

lemma samplerStepKernel_output (P : StageParams d) (n : ℕ) (st : SamplerTrace d n)
    (τ : Transcript d (gradEstBudget P)) :
    (samplerStepKernel P n).output st τ =
      samplerStepUpdate P n (st, (gradEstKernel P).output (st.1.1, st.1.2.1, st.2.1) τ) := by
  unfold samplerStepKernel
  rw [HaltingKernel.output_mapOut, HaltingKernel.output_withInput, HaltingKernel.output_comapIn]

lemma samplerStepKernel_activeCost (P : StageParams d) (n : ℕ) (st : SamplerTrace d n)
    (f : EuclideanSpace ℝ (Fin d) → ℝ) (τ : Transcript d (gradEstBudget P)) :
    (samplerStepKernel P n).activeCost st f τ =
      (gradEstKernel P).activeCost (st.1.1, st.1.2.1, st.2.1) f τ := by
  unfold samplerStepKernel
  rw [HaltingKernel.activeCost_mapOut, HaltingKernel.activeCost_withInput, HaltingKernel.activeCost_comapIn]

/-- Budget of a single sampler run (`gradEstBudget P * samplerSteps P`). -/
noncomputable def samplerBudget (P : StageParams d) : ℕ :=
  gradEstBudget P * samplerSteps P

/-- Full `n_s`-step Langevin trace kernel (`f`-independent). -/
noncomputable def samplerTraceKernel (P : StageParams d) :
    HaltingKernel d (samplerBudget P) (SamplerTrace d (samplerSteps P)) (SamplerTrace d (samplerSteps P)) :=
  iterKernel (samplerStepKernel P (samplerSteps P)) (samplerSteps P)

/-- Force sampler kernel (`main.tex` line 1543): takes `(m, A, y)`, runs `n_s` steps of
`eq:iterate` from `X₀ = y`, and outputs `a_y = X_{n_s} - y`. -/
noncomputable def samplerKernel (P : StageParams d) :
    HaltingKernel d (samplerBudget P) (GradIn d) (EuclideanSpace ℝ (Fin d)) :=
  ((samplerTraceKernel P).comapIn (samplerInit (samplerSteps P)) (measurable_samplerInit _)).mapOut
    (fun st => st.2.1 - st.1.2.2)
    ((measurable_fst.comp measurable_snd).sub (measurable_snd.comp (measurable_snd.comp measurable_fst)))

/-- Final averaging kernel (`main.tex` line 1689): runs the same `n_s`-step chain from `X₀ = y`
and returns `π(m + A R X̄) ∈ UnitBall d` where `X̄ = n_s⁻¹ ∑_{i < n_s} X_i`. -/
noncomputable def finalAvgKernel (P : StageParams d) :
    HaltingKernel d (samplerBudget P) (GradIn d) (EuclideanSpace ℝ (Fin d)) :=
  ((samplerTraceKernel P).comapIn (samplerInit (samplerSteps P)) (measurable_samplerInit _)).mapOut
    (fun st => radProj P.G (st.1.1 + matApply st.1.2.1 (P.R • (((samplerSteps P : ℝ)⁻¹) • st.2.2.1))))
    (continuous_radProj.measurable.comp
      ((measurable_fst.comp measurable_fst).add
        (measurable_matApply_pair.comp
          ((measurable_fst.comp (measurable_snd.comp measurable_fst)).prodMk
            ((((measurable_fst.comp (measurable_snd.comp measurable_snd)).const_smul
              ((samplerSteps P : ℝ)⁻¹)).const_smul P.R))))))

lemma finalAvgKernel_out_mem (P : StageParams d) (s : (finalAvgKernel P).State) :
    (finalAvgKernel P).out s ∈ UnitBall d :=
  radProj_mem_unitBall P.hG0 P.hG1 _

private lemma samplerSteps_le_poly (P : StageParams d) :
    (samplerSteps P : ℝ) ≤ (2 * 10 ^ 6) * ((d : ℝ) / P.G) ^ 3 * P.L ^ 202 := by
  have hd0 : (0 : ℝ) < d := Nat.cast_pos.mpr (by have := P.hd; omega)
  have hsteps := samplerSteps_le_explicit P
  have hA_le := fineA_le_1000_d P
  have hA2 : fineA P ^ 2 ≤ 10 ^ 6 * (d : ℝ) ^ 2 := by
    have := pow_le_pow_left₀ (fineA_pos P).le hA_le 2
    linarith [show (1000 * (d : ℝ)) ^ 2 = 10 ^ 6 * (d : ℝ) ^ 2 by ring]
  have hdG : (d : ℝ) ^ 3 / P.G ^ 2 ≤ ((d : ℝ) / P.G) ^ 3 := by
    rw [div_pow, div_le_div_iff₀ (sq_pos_of_pos P.hG0) (pow_pos P.hG0 3)]
    exact mul_le_mul_of_nonneg_left (by nlinarith [P.hG0, P.hG1]) (pow_nonneg hd0.le 3)
  calc (samplerSteps P : ℝ) ≤ 2 * (d : ℝ) * fineA P ^ 2 * P.L ^ 202 / P.G ^ 2 := hsteps
    _ ≤ 2 * (d : ℝ) * (10 ^ 6 * (d : ℝ) ^ 2) * P.L ^ 202 / P.G ^ 2 :=
        div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_right
          (mul_le_mul_of_nonneg_left hA2 (by positivity)) (by positivity)) (sq_nonneg P.G)
    _ = (2 * 10 ^ 6) * ((d : ℝ) ^ 3 / P.G ^ 2) * P.L ^ 202 := by ring
    _ ≤ (2 * 10 ^ 6) * ((d : ℝ) / P.G) ^ 3 * P.L ^ 202 :=
        mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hdG (by norm_num)) (by positivity)

lemma samplerBudget_poly_bound (P : StageParams d) :
    (samplerBudget P : ℝ) ≤ 10 ^ 7 * ((d : ℝ) / P.G) ^ 3 * P.L ^ 208 := by
  have hgb : (gradEstBudget P : ℝ) = (majM0 P : ℝ) + 1 := by
    unfold gradEstBudget; push_cast; ring
  have h1 : (majM0 P : ℝ) + 1 ≤ 5 * P.L ^ 6 := by
    have hL6 : (1 : ℝ) ≤ P.L ^ 6 := one_le_pow₀ P.L_ge_one
    linarith [majM0_le_two_pow P]
  have hsteps := samplerSteps_le_poly P
  unfold samplerBudget
  rw [Nat.cast_mul, hgb]
  calc ((majM0 P : ℝ) + 1) * (samplerSteps P : ℝ)
      ≤ (5 * P.L ^ 6) * (2 * 10 ^ 6 * ((d : ℝ) / P.G) ^ 3 * P.L ^ 202) :=
        mul_le_mul h1 hsteps (Nat.cast_nonneg _) (by positivity)
    _ = 10 ^ 7 * ((d : ℝ) / P.G) ^ 3 * P.L ^ 208 := by ring

/-- Deterministic trace invariant after `k ≤ n` steps starting from `samplerInit n a₀`. -/
def SamplerInv (P : StageParams d) (n : ℕ) (a₀ : GradIn d) (k : ℕ) (st : SamplerTrace d n) : Prop :=
  st.1 = a₀ ∧ st.2.2.2.1 = k ∧
    st.2.2.1 = (∑ i : Fin n, if i.1 < k then (st.2.2.2.2 i).1 else 0) ∧
    (∀ i : Fin n, i.1 < k →
      (if h : i.1 + 1 < k ∧ i.1 + 1 < n then (st.2.2.2.2 ⟨i.1 + 1, h.2⟩).1 else st.2.1) =
        (st.2.2.2.2 i).1 - samplerTau P • ((st.2.2.2.2 i).1 - a₀.2.2 + (st.2.2.2.2 i).2.1)) ∧
    (k = 0 → st.2.1 = a₀.2.2) ∧
    (0 < k → ∀ h0 : 0 < n, (st.2.2.2.2 ⟨0, h0⟩).1 = a₀.2.2)

private lemma samplerStepUpdate_inv (P : StageParams d) {n k : ℕ} (hkn : k < n) (a₀ : GradIn d)
    {st : SamplerTrace d n} (hst : SamplerInv P n a₀ k st) (out : GradOut d) :
    SamplerInv P n a₀ (k + 1) (samplerStepUpdate P n (st, out)) := by
  rcases hst with ⟨ha, hk, hsum, hrec, h0eq, h0hist⟩
  refine ⟨ha, by dsimp [samplerStepUpdate]; omega, ?_, ?_, fun h => by omega, fun _ h0n => ?_⟩
  · dsimp only [samplerStepUpdate]
    rw [hsum, hk]
    have hsplit : ∑ i : Fin n, (if i.1 < k + 1 then (if i.1 = k then (st.2.1, out) else st.2.2.2.2 i).1 else 0) =
        (∑ i : Fin n, if i.1 < k then (st.2.2.2.2 i).1 else 0) +
        (∑ i : Fin n, if i.1 = k then st.2.1 else 0) := by
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun i _ => ?_
      by_cases hlt : i.1 < k
      · have hne : i.1 ≠ k := by omega
        have hlt1 : i.1 < k + 1 := by omega
        simp [hlt, hne, hlt1]
      · by_cases heq : i.1 = k
        · have hlt1 : i.1 < k + 1 := by omega
          simp [heq]
        · have hnot : ¬(i.1 < k + 1) := by omega
          simp [hnot, hlt, heq]
    rw [hsplit]
    have hsingle : ∑ i : Fin n, (if i.1 = k then st.2.1 else 0) = st.2.1 := by
      rw [Finset.sum_eq_single (⟨k, hkn⟩ : Fin n)]
      · simp
      · intro i _ hne
        have : i.1 ≠ k := fun h => hne (Fin.ext h)
        simp [this]
      · intro h; exact absurd (Finset.mem_univ _) h
    rw [hsingle]
  · intro i hi
    dsimp only [samplerStepUpdate]
    rw [hk, ha]
    by_cases hilt : i.1 < k
    · have hine : i.1 ≠ k := by omega
      simp only [hine, ↓reduceIte]
      by_cases h1 : i.1 + 1 < k
      · have h1ne : i.1 + 1 ≠ k := by omega
        have h1' : i.1 + 1 < k + 1 ∧ i.1 + 1 < n := ⟨by omega, by omega⟩
        have h1_old : i.1 + 1 < k ∧ i.1 + 1 < n := ⟨h1, by omega⟩
        rw [dite_eq_left h1']; simp only [h1ne, ↓reduceIte]
        have hr := hrec i hilt; rw [dite_eq_left h1_old] at hr; exact hr
      · have heq1 : i.1 + 1 = k := by omega
        have h1' : i.1 + 1 < k + 1 ∧ i.1 + 1 < n := ⟨by omega, by omega⟩
        have h1_old : ¬(i.1 + 1 < k ∧ i.1 + 1 < n) := fun h => h1 h.1
        rw [dite_eq_left h1']; simp only [heq1, ↓reduceIte]
        have hr := hrec i hilt; rw [dite_eq_right h1_old] at hr; exact hr
    · have hieq : i.1 = k := by omega
      have hnot1 : ¬(i.1 + 1 < k + 1 ∧ i.1 + 1 < n) := by omega
      rw [dite_eq_right hnot1]; simp only [hieq, ↓reduceIte]
  · dsimp only [samplerStepUpdate]
    rw [hk]
    by_cases hk0 : k = 0
    · simp [hk0, h0eq hk0]
    · have hne : ¬((0 : ℕ) = k) := Ne.symm hk0
      simp only [hne, ↓reduceIte]
      exact h0hist (by omega) h0n

private lemma iterKernel_sampler_inv (P : StageParams d) (n : ℕ) (a₀ : GradIn d) :
    ∀ (k : ℕ), k ≤ n → ∀ (τ : Transcript d (gradEstBudget P * k)),
      SamplerInv P n a₀ k ((iterKernel (samplerStepKernel P n) k).output (samplerInit n a₀) τ) := by
  intro k hk
  let S : ℕ → Set (SamplerTrace d n) := fun j => {st | j ≤ n → SamplerInv P n a₀ j st}
  have h0 : samplerInit n a₀ ∈ S 0 := fun _ =>
    ⟨rfl, rfl, by simp [samplerInit], fun _ hi => by omega, fun _ => rfl, fun h => by omega⟩
  have hpres : ∀ j, ∀ st ∈ S j, ∀ τ : Transcript d (gradEstBudget P),
      (samplerStepKernel P n).output st τ ∈ S (j + 1) := fun j st hst τ hj1 => by
    rw [samplerStepKernel_output]
    exact samplerStepUpdate_inv P (Nat.lt_of_succ_le hj1) a₀ (hst (Nat.le_of_succ_le hj1)) _
  intro τ
  exact iterKernel_preserves_indexed (samplerStepKernel P n) S hpres k (samplerInit n a₀) h0 τ hk

end SamplerDefs

/-! ### Part 3: Synchronous Coupling to Pure Langevin Chain & Force Concentration (`eq:force`) -/

section SamplerCoupling

variable {d : ℕ}

/-- Mean zero of `stdGauss d` as a Bochner integral. -/
private lemma stdGauss_integral_id_zero (d : ℕ) :
    ∫ w : EuclideanSpace ℝ (Fin d), w ∂stdGauss d = 0 := by
  have hn1 : Integrable (fun w : EuclideanSpace ℝ (Fin d) => ‖w‖) (stdGauss d) :=
    (stdGauss_integrable_norm_pow d 1).congr (Filter.Eventually.of_forall fun w => by simp)
  have hint : Integrable (fun w : EuclideanSpace ℝ (Fin d) => w) (stdGauss d) :=
    Integrable.mono' hn1 continuous_id.aestronglyMeasurable (Filter.Eventually.of_forall fun _ => le_rfl)
  ext i
  have hproj := (EuclideanSpace.proj i).integral_comp_comm hint
  change (EuclideanSpace.proj i) (∫ w, w ∂stdGauss d) = 0
  rw [← hproj]
  have hcoord : ∀ w : EuclideanSpace ℝ (Fin d), (EuclideanSpace.proj i) w = inner ℝ (EuclideanSpace.single i (1 : ℝ)) w :=
    fun w => by simp [EuclideanSpace.inner_single_left]
  simp_rw [hcoord]
  exact stdGauss_integral_inner _

/-- Extract the `k`-step coupled standard normal innovation vector `W_i = -Z₀^{(i)}` (`i < k`)
from a `SamplerTrace d n` (`k ≤ n`). -/
noncomputable def traceNoises (P : StageParams d) (f : EuclideanSpace ℝ (Fin d) → ℝ)
    (n k : ℕ) (hk : k ≤ n) (st : SamplerTrace d n) : Fin k → EuclideanSpace ℝ (Fin d) :=
  fun i =>
    let ent := st.2.2.2.2 ⟨i.1, lt_of_lt_of_le i.2 hk⟩;
    -(coupledGauss P f (st.1.1, st.1.2.1, ent.1) ent.2.2.1 ent.2.2.2)

private lemma measurable_traceNoises (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) (n k : ℕ) (hk : k ≤ n) :
    Measurable (traceNoises P f n k hk) := by
  refine measurable_pi_iff.mpr fun i => ?_
  let idx : Fin n := ⟨i.1, lt_of_lt_of_le i.2 hk⟩
  have hrec : Measurable (fun st : SamplerTrace d n => st.2.2.2.2 idx) :=
    (measurable_pi_apply idx).comp (measurable_snd.comp (measurable_snd.comp (measurable_snd.comp measurable_snd)))
  have ha : Measurable (fun st : SamplerTrace d n => (st.1.1, st.1.2.1, (st.2.2.2.2 idx).1)) :=
    (measurable_fst.comp measurable_fst).prodMk
      ((measurable_fst.comp (measurable_snd.comp measurable_fst)).prodMk (measurable_fst.comp hrec))
  have hI : Measurable (fun st : SamplerTrace d n => (st.2.2.2.2 idx).2.2.1) :=
    measurable_fst.comp (measurable_snd.comp (measurable_snd.comp hrec))
  have hv : Measurable (fun st : SamplerTrace d n => (st.2.2.2.2 idx).2.2.2) :=
    measurable_snd.comp (measurable_snd.comp (measurable_snd.comp hrec))
  exact (meas_comp_eq (measurable_coupledGauss_joint P hf) ((ha.prodMk hI).prodMk hv) (fun _ => rfl)).neg

/-- Exact pushforward law of `traceNoises P f n k hk`: under `iterKernel (samplerStepKernel P n) k`,
the coupled innovations `(W_0, ..., W_{k-1})` are EXACTLY i.i.d. `stdGauss d` (`gaussPi d k`)! -/
private theorem samplerTrace_noises_law (P : StageParams d)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    {m_f y : EuclideanSpace ℝ (Fin d)} {A : Matrix (Fin d) (Fin d) ℝ}
    (hlaw : ∀ z : EuclideanSpace ℝ (Fin d),
      let a : GradIn d := (m_f, A, z)
      let out := (gradEstKernel P).output a
      (canMeasure ((gradEstKernel P).toBM a) f).map
        (fun τ => coupledGauss P f a (out τ).2.1 (out τ).2.2) = stdGauss d) (n : ℕ) :
    ∀ (k : ℕ) (hk : k ≤ n) {Φ : (Fin k → EuclideanSpace ℝ (Fin d)) → ℝ}
      (_hΦ_meas : Measurable Φ) {C : ℝ} (_hΦ_bd : ∀ W, |Φ W| ≤ C),
      ∫ τ, Φ (traceNoises P f n k hk ((iterKernel (samplerStepKernel P n) k).output (samplerInit n (m_f, A, y)) τ))
        ∂canMeasure ((iterKernel (samplerStepKernel P n) k).toBM (samplerInit n (m_f, A, y))) f =
      ∫ W, Φ W ∂gaussPi d k
  | 0, _, Φ, _, _, _ => by
      have : IsProbabilityMeasure (canMeasure ((iterKernel (samplerStepKernel P n) 0).toBM (samplerInit n (m_f, A, y))) f) :=
        isProbabilityMeasure_canMeasure _ hf
      have hconst : ∀ W : Fin 0 → EuclideanSpace ℝ (Fin d), W = Fin.elim0 := fun W => funext fun i => i.elim0
      have hL : ∀ τ : Transcript d (gradEstBudget P * 0),
          Φ (traceNoises P f n 0 (Nat.zero_le n) ((iterKernel (samplerStepKernel P n) 0).output (samplerInit n (m_f, A, y)) τ)) =
          Φ Fin.elim0 := fun _ => congrArg Φ (hconst _)
      have hR : ∀ W : Fin 0 → EuclideanSpace ℝ (Fin d), Φ W = Φ Fin.elim0 := fun W => congrArg Φ (hconst W)
      simp_rw [hL, hR]; simp
  | k + 1, hk, Φ, hΦ_meas, C, hΦ_bd => by
      have hkn : k < n := Nat.lt_of_succ_le hk
      let Kk := iterKernel (samplerStepKernel P n) k
      let Ks := samplerStepKernel P n
      let s₀ := samplerInit n (m_f, A, y)
      change ∫ τ, Φ (traceNoises P f n (k + 1) hk ((Kk.comp Ks).output s₀ τ))
        ∂canMeasure ((Kk.comp Ks).toBM s₀) f = _
      have hcomp := HaltingKernel.integral_comp_out Kk Ks s₀ hf
        (Φ := fun st => Φ (traceNoises P f n (k + 1) hk st))
        (hΦ_meas.comp (measurable_traceNoises P hf n (k + 1) hk)) (fun _ => hΦ_bd _)
      rw [hcomp]
      let eS : (Fin (k + 1) → EuclideanSpace ℝ (Fin d)) ≃ᵐ
          (Fin k → EuclideanSpace ℝ (Fin d)) × EuclideanSpace ℝ (Fin d) :=
        (MeasurableEquiv.piFinSuccAbove (fun _ => EuclideanSpace ℝ (Fin d)) (Fin.last k)).trans MeasurableEquiv.prodComm
      have hmpS : MeasurePreserving eS (gaussPi d (k + 1)) ((gaussPi d k).prod (stdGauss d)) :=
        Measure.measurePreserving_swap.comp
          (MeasureTheory.measurePreserving_piFinSuccAbove (fun _ : Fin (k + 1) => stdGauss d) (Fin.last k))
      let Ψ : (Fin k → EuclideanSpace ℝ (Fin d)) → ℝ := fun W₁ =>
        ∫ w, Φ (eS.symm (W₁, w)) ∂stdGauss d
      have hΨ_meas : Measurable Ψ := by
        have hjoint : Measurable (Function.uncurry fun (W₁ : Fin k → EuclideanSpace ℝ (Fin d)) (w : EuclideanSpace ℝ (Fin d)) =>
            Φ (eS.symm (W₁, w))) := hΦ_meas.comp eS.symm.measurable
        exact (hjoint.stronglyMeasurable.integral_prod_right (ν := stdGauss d)).measurable
      have hΨ_bd : ∀ W₁, |Ψ W₁| ≤ max C 0 := fun W₁ => by
        calc |∫ w, Φ (eS.symm (W₁, w)) ∂stdGauss d|
            ≤ ∫ w, |Φ (eS.symm (W₁, w))| ∂stdGauss d := abs_integral_le_integral_abs
          _ ≤ ∫ _w, max C 0 ∂stdGauss d := integral_mono_of_nonneg (Filter.Eventually.of_forall fun _ => abs_nonneg _)
                (integrable_const _) (Filter.Eventually.of_forall fun w => le_trans (hΦ_bd _) (le_max_left _ _))
          _ = max C 0 := by simp
      have hneg_law : (stdGauss d).map (fun w : EuclideanSpace ℝ (Fin d) => -w) = stdGauss d :=
        stdGauss_map_linearIsometryEquiv (LinearIsometryEquiv.neg ℝ (E := EuclideanSpace ℝ (Fin d)))
      have hinner : ∀ τ₁ : Transcript d (gradEstBudget P * k),
          ∫ τ₂, Φ (traceNoises P f n (k + 1) hk (Ks.output (Kk.output s₀ τ₁) τ₂))
            ∂canMeasure (Ks.toBM (Kk.output s₀ τ₁)) f =
          Ψ (traceNoises P f n k hkn.le (Kk.output s₀ τ₁)) := fun τ₁ => by
        set st := Kk.output s₀ τ₁
        have hinv := iterKernel_sampler_inv P n (m_f, A, y) k hkn.le τ₁
        have hst1 : st.1 = (m_f, A, y) := hinv.1
        have hstk : st.2.2.2.1 = k := hinv.2.1
        let a_cur : GradIn d := (st.1.1, st.1.2.1, st.2.1)
        have ha_eq : a_cur = (m_f, A, st.2.1) := by dsimp [a_cur]; rw [hst1]
        have hlaw_z0 : (canMeasure ((gradEstKernel P).toBM a_cur) f).map
            (fun τ₂ => coupledGauss P f a_cur ((gradEstKernel P).output a_cur τ₂).2.1
              ((gradEstKernel P).output a_cur τ₂).2.2) = stdGauss d := by
          rw [ha_eq]; exact hlaw st.2.1
        have hm1 : Measurable (fun τ₂ => coupledGauss P f a_cur ((gradEstKernel P).output a_cur τ₂).2.1
            ((gradEstKernel P).output a_cur τ₂).2.2) :=
          meas_comp_eq (measurable_coupledGauss_joint P hf)
            ((measurable_const.prodMk (measurable_fst.comp (measurable_snd.comp ((gradEstKernel P).measurable_output_at a_cur)))).prodMk
              (measurable_snd.comp (measurable_snd.comp ((gradEstKernel P).measurable_output_at a_cur))))
            (fun _ => rfl)
        have hlaw_W : (canMeasure ((gradEstKernel P).toBM a_cur) f).map
            (fun τ₂ => -coupledGauss P f a_cur ((gradEstKernel P).output a_cur τ₂).2.1
              ((gradEstKernel P).output a_cur τ₂).2.2) = stdGauss d := by
          rw [show (fun τ₂ => -coupledGauss P f a_cur ((gradEstKernel P).output a_cur τ₂).2.1
              ((gradEstKernel P).output a_cur τ₂).2.2) = (fun w => -w) ∘
              (fun τ₂ => coupledGauss P f a_cur ((gradEstKernel P).output a_cur τ₂).2.1
                ((gradEstKernel P).output a_cur τ₂).2.2) from rfl,
            ← Measure.map_map continuous_neg.measurable hm1, hlaw_z0, hneg_law]
        have hvec_eq : ∀ τ₂ : Transcript d (gradEstBudget P),
            traceNoises P f n (k + 1) hk (Ks.output st τ₂) =
              eS.symm (traceNoises P f n k hkn.le st,
                -coupledGauss P f a_cur ((gradEstKernel P).output a_cur τ₂).2.1
                  ((gradEstKernel P).output a_cur τ₂).2.2) := fun τ₂ => by
          funext j
          dsimp only [Ks]
          rw [samplerStepKernel_output]
          change traceNoises P f n (k + 1) hk (samplerStepUpdate P n (st, (gradEstKernel P).output a_cur τ₂)) j =
            Fin.insertNth (α := fun _ => EuclideanSpace ℝ (Fin d)) (Fin.last k)
              (-coupledGauss P f a_cur ((gradEstKernel P).output a_cur τ₂).2.1
                ((gradEstKernel P).output a_cur τ₂).2.2) (traceNoises P f n k hkn.le st) j
          by_cases hj : j.1 < k
          · have hj_eq : j = (Fin.last k).succAbove ⟨j.1, hj⟩ := by ext; simp [Fin.succAbove_last]
            rw [hj_eq, Fin.insertNth_apply_succAbove]
            unfold traceNoises samplerStepUpdate
            dsimp only
            rw [hstk]
            have hne' : ((Fin.last k).succAbove ⟨j.1, hj⟩ : Fin (k + 1)).1 ≠ k := by simp [Fin.succAbove_last]; omega
            simp only [hne', ↓reduceIte]
            have hfin : (⟨((Fin.last k).succAbove ⟨j.1, hj⟩ : Fin (k + 1)).1,
                lt_of_lt_of_le ((Fin.last k).succAbove ⟨j.1, hj⟩).2 hk⟩ : Fin n) = ⟨j.1, lt_of_lt_of_le hj hkn.le⟩ := by
              ext; simp [Fin.succAbove_last]
            rw [hfin]
          · have hjeq : j = Fin.last k := by ext; have := j.2; dsimp [Fin.last]; omega
            subst hjeq
            rw [Fin.insertNth_apply_same]
            unfold traceNoises samplerStepUpdate
            dsimp only [Fin.last]
            rw [hstk]
            simp [a_cur]
        simp_rw [hvec_eq]
        dsimp only [Ks]; rw [samplerStepKernel_toBM]
        have hmΦw : Measurable (fun w : EuclideanSpace ℝ (Fin d) =>
            Φ (eS.symm (traceNoises P f n k hkn.le st, w))) :=
          hΦ_meas.comp (eS.symm.measurable.comp (measurable_const.prodMk measurable_id))
        have hm1_neg : Measurable (fun τ₂ => -coupledGauss P f a_cur ((gradEstKernel P).output a_cur τ₂).2.1
            ((gradEstKernel P).output a_cur τ₂).2.2) :=
          continuous_neg.measurable.comp hm1
        have hmap := MeasureTheory.integral_map (μ := canMeasure ((gradEstKernel P).toBM a_cur) f)
          hm1_neg.aemeasurable (by rw [hlaw_W]; exact hmΦw.aestronglyMeasurable)
          (f := fun w => Φ (eS.symm (traceNoises P f n k hkn.le st, w)))
        rw [hlaw_W] at hmap
        exact hmap.symm
      simp_rw [hinner]
      rw [samplerTrace_noises_law P hf hlaw n k hkn.le hΨ_meas hΨ_bd]
      have hΦ_prod_int : Integrable (fun p : (Fin k → EuclideanSpace ℝ (Fin d)) × EuclideanSpace ℝ (Fin d) =>
          Φ (eS.symm p)) ((gaussPi d k).prod (stdGauss d)) :=
        Integrable.of_bound (hΦ_meas.comp eS.symm.measurable).aestronglyMeasurable (max C 0)
          (Filter.Eventually.of_forall fun p => by rw [Real.norm_eq_abs]; exact le_trans (hΦ_bd _) (le_max_left _ _))
      rw [← MeasureTheory.integral_prod _ hΦ_prod_int]
      have hmapS := MeasureTheory.integral_map (μ := gaussPi d (k + 1)) eS.measurable.aemeasurable
        (by rw [hmpS.map_eq]; exact hΦ_prod_int.aestronglyMeasurable) (f := fun p => Φ (eS.symm p))
      rw [hmpS.map_eq] at hmapS
      rw [hmapS]; refine integral_congr_ae (Filter.Eventually.of_forall fun W => by simp)

/-- Coupled pure Langevin iterate `Y_j` at step `j ≤ n` computed deterministically from `st : SamplerTrace d n`. -/
noncomputable def coupledY (P : StageParams d) (f : EuclideanSpace ℝ (Fin d) → ℝ)
    (m_f y : EuclideanSpace ℝ (Fin d)) (A : Matrix (Fin d) (Fin d) ℝ)
    (n j : ℕ) (hj : j ≤ n) (st : SamplerTrace d n) : EuclideanSpace ℝ (Fin d) :=
  langChain (cutoffH1Grad P f m_f A) y (potTheta P) (samplerTau P) j y (traceNoises P f n j hj st)

private lemma measurable_coupledY (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) {m_f y : EuclideanSpace ℝ (Fin d)} {A : Matrix (Fin d) (Fin d) ℝ}
    {L₁ L₂ : ℝ} (hObj : SmoothConvexObj (cutoffH1 P f m_f A) (cutoffH1Grad P f m_f A) L₁ L₂)
    (n j : ℕ) (hj : j ≤ n) :
    Measurable (coupledY P f m_f y A n j hj) :=
  ((langChain_continuous hObj y (potTheta P) (samplerTau P) j).comp
    (continuous_const.prodMk continuous_id)).measurable.comp (measurable_traceNoises P hf n j hj)

/-- Iterate `X_j` at step `j ≤ n` extracted from `st : SamplerTrace d n`:
`(hist j).1` when `j < k` (and `j < n`), else `st.2.1`. -/
def traceXAt (n j : ℕ) (st : SamplerTrace d n) : EuclideanSpace ℝ (Fin d) :=
  if h : j < st.2.2.2.1 ∧ j < n then (st.2.2.2.2 ⟨j, h.2⟩).1 else st.2.1

private lemma measurable_traceXAt (n j : ℕ) : Measurable (traceXAt (d := d) n j) := by
  unfold traceXAt
  by_cases hjn : j < n
  · have hrew : (fun st : SamplerTrace d n => if h : j < st.2.2.2.1 ∧ j < n then (st.2.2.2.2 ⟨j, h.2⟩).1 else st.2.1) =
        fun st => if j < st.2.2.2.1 then (st.2.2.2.2 ⟨j, hjn⟩).1 else st.2.1 :=
      funext fun st => by by_cases h : j < st.2.2.2.1 <;> simp [h, hjn]
    rw [hrew]
    have hk : Measurable (fun st : SamplerTrace d n => st.2.2.2.1) :=
      measurable_fst.comp (measurable_snd.comp (measurable_snd.comp measurable_snd))
    exact Measurable.ite (hk (MeasurableSet.of_discrete))
      (measurable_fst.comp ((measurable_pi_apply (⟨j, hjn⟩ : Fin n)).comp
        (measurable_snd.comp (measurable_snd.comp (measurable_snd.comp measurable_snd)))))
      (measurable_fst.comp measurable_snd)
  · have hrew : (fun st : SamplerTrace d n => if h : j < st.2.2.2.1 ∧ j < n then (st.2.2.2.2 ⟨j, h.2⟩).1 else st.2.1) =
        fun st => st.2.1 := funext fun st => by simp [hjn]
    rw [hrew]; exact measurable_fst.comp measurable_snd

/-- Bounded coupling residual vector `e_z(out) = -(D - ∇ H₁(z) - B_g Z₀)`. -/
noncomputable def samplerResVec (P : StageParams d) (f : EuclideanSpace ℝ (Fin d) → ℝ)
    (m_f : EuclideanSpace ℝ (Fin d)) (A : Matrix (Fin d) (Fin d) ℝ)
    (z : EuclideanSpace ℝ (Fin d)) (out : GradOut d) : EuclideanSpace ℝ (Fin d) :=
  -(out.1 - cutoffH1Grad P f m_f A z - gradBg P • coupledGauss P f (m_f, A, z) out.2.1 out.2.2)

private lemma measurable_samplerResVec (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) {m_f : EuclideanSpace ℝ (Fin d)} {A : Matrix (Fin d) (Fin d) ℝ}
    {L₁ L₂ : ℝ} (hObj : SmoothConvexObj (cutoffH1 P f m_f A) (cutoffH1Grad P f m_f A) L₁ L₂) :
    Measurable (fun p : EuclideanSpace ℝ (Fin d) × GradOut d => samplerResVec P f m_f A p.1 p.2) := by
  have hz : Measurable (fun p : EuclideanSpace ℝ (Fin d) × GradOut d => p.1) := measurable_fst
  have hD : Measurable (fun p : EuclideanSpace ℝ (Fin d) × GradOut d => p.2.1) := measurable_fst.comp measurable_snd
  have hI : Measurable (fun p : EuclideanSpace ℝ (Fin d) × GradOut d => p.2.2.1) :=
    measurable_fst.comp (measurable_snd.comp measurable_snd)
  have hv : Measurable (fun p : EuclideanSpace ℝ (Fin d) × GradOut d => p.2.2.2) :=
    measurable_snd.comp (measurable_snd.comp measurable_snd)
  have ha : Measurable (fun p : EuclideanSpace ℝ (Fin d) × GradOut d => (m_f, A, p.1)) :=
    measurable_const.prodMk (measurable_const.prodMk hz)
  have hZ : Measurable (fun p : EuclideanSpace ℝ (Fin d) × GradOut d => coupledGauss P f (m_f, A, p.1) p.2.2.1 p.2.2.2) :=
    meas_comp_eq (measurable_coupledGauss_joint P hf) ((ha.prodMk hI).prodMk hv) (fun _ => rfl)
  exact ((hD.sub (hObj.continuous_grad.measurable.comp hz)).sub (hZ.const_smul (gradBg P))).neg

/-- Mean of the bounded residual `E[e_z]` at query point `z`. -/
noncomputable def samplerResMean (P : StageParams d) (f : EuclideanSpace ℝ (Fin d) → ℝ)
    (m_f : EuclideanSpace ℝ (Fin d)) (A : Matrix (Fin d) (Fin d) ℝ)
    (z : EuclideanSpace ℝ (Fin d)) : EuclideanSpace ℝ (Fin d) :=
  ∫ τ, samplerResVec P f m_f A z ((gradEstKernel P).output (m_f, A, z) τ)
    ∂canMeasure ((gradEstKernel P).toBM (m_f, A, z)) f

/-- Polymorphic measurability of `a ↦ ∫ τ, Φ (a, K.output a τ) ∂canMeasure (K.toBM a) f`,
avoiding `whnf` unfolding of concrete halting kernels. -/
lemma HaltingKernel.measurable_expected_fn {N : ℕ} {α β : Type} [MeasurableSpace α] [MeasurableSpace β]
    (K : HaltingKernel d N α β) {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    (Φ : α × β → ℝ) (hΦ_m : Measurable Φ) :
    Measurable (fun a => ∫ τ, Φ (a, K.output a τ) ∂canMeasure (K.toBM a) f) := by
  have heq : (fun a => ∫ τ, Φ (a, K.output a τ) ∂canMeasure (K.toBM a) f) =
      fun a => ∫ τ, canDensity (K.toBM a) f τ * Φ (a, K.output a τ) ∂baseMeasure d N :=
    funext fun a => integral_canMeasure_eq (K.toBM a) hf (fun τ => Φ (a, K.output a τ))
  rw [heq]
  have hdens : Measurable (fun p : α × Transcript d N => canDensity (K.toBM p.1) f p.2) := by
    refine Finset.measurable_prod Finset.univ fun j _ => ?_
    have hact : Measurable (fun p : α × Transcript d N => machineAction (K.toBM p.1) p.2 j) :=
      K.sm.act_meas.comp (((K.sm.measurable_runState j.1).comp
        ((K.init_meas.comp measurable_fst).prodMk ((measurable_takeTranscript j.1 j.2.le).comp measurable_snd))).prodMk
        (measurable_fst.comp ((measurable_pi_apply j).comp measurable_snd)))
    have hfy := hf.1.comp hact
    have hb : Measurable (fun p : α × Transcript d N => (p.2 j).2) :=
      measurable_snd.comp ((measurable_pi_apply j).comp measurable_snd)
    have hbf : (fun p : α × Transcript d N => bernFactor f (machineAction (K.toBM p.1) p.2 j) (p.2 j).2) =
        fun p => if (p.2 j).2 = true then f (machineAction (K.toBM p.1) p.2 j)
        else 1 - f (machineAction (K.toBM p.1) p.2 j) :=
      funext fun p => by cases (p.2 j).2 <;> simp [bernFactor]
    rw [hbf]; exact Measurable.ite (hb (measurableSet_singleton true)) hfy (measurable_const.sub hfy)
  have hΦ_p : Measurable (fun p : α × Transcript d N => Φ (p.1, K.output p.1 p.2)) :=
    hΦ_m.comp (measurable_fst.prodMk K.measurable_output)
  exact ((hdens.mul hΦ_p).stronglyMeasurable.integral_prod_right (ν := baseMeasure d N)).measurable

private lemma measurable_samplerResMean (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) {m_f : EuclideanSpace ℝ (Fin d)} {A : Matrix (Fin d) (Fin d) ℝ}
    {L₁ L₂ : ℝ} (hObj : SmoothConvexObj (cutoffH1 P f m_f A) (cutoffH1Grad P f m_f A) L₁ L₂)
    (hres_bd : ∀ z τ, ‖samplerResVec P f m_f A z ((gradEstKernel P).output (m_f, A, z) τ)‖ ≤ 3 * gradBg P) :
    Measurable (samplerResMean P f m_f A) := by
  have hcoord : ∀ i : Fin d, Measurable (fun z : EuclideanSpace ℝ (Fin d) => (samplerResMean P f m_f A z) i) := fun i => by
    let Φi : GradIn d × GradOut d → ℝ := fun p => (samplerResVec P f m_f A p.1.2.2 p.2) i
    have hΦi_m : Measurable Φi :=
      (EuclideanSpace.proj i).continuous.measurable.comp
        (meas_comp_eq (measurable_samplerResVec P hf hObj)
          ((measurable_snd.comp (measurable_snd.comp measurable_fst)).prodMk measurable_snd) (fun _ => rfl))
    have hbase := (gradEstKernel P).measurable_expected_fn hf Φi hΦi_m
    have ha_m : Measurable (fun z : EuclideanSpace ℝ (Fin d) => (m_f, A, z)) :=
      measurable_const.prodMk (measurable_const.prodMk measurable_id)
    have hcomp := hbase.comp ha_m
    have heq : (fun z : EuclideanSpace ℝ (Fin d) => (samplerResMean P f m_f A z) i) =
        (fun a : GradIn d => ∫ τ, Φi (a, (gradEstKernel P).output a τ) ∂canMeasure ((gradEstKernel P).toBM a) f) ∘
          (fun z => (m_f, A, z)) := by
      funext z
      have : IsProbabilityMeasure (canMeasure ((gradEstKernel P).toBM (m_f, A, z)) f) := isProbabilityMeasure_canMeasure _ hf
      have hint : Integrable (fun τ => samplerResVec P f m_f A z ((gradEstKernel P).output (m_f, A, z) τ))
          (canMeasure ((gradEstKernel P).toBM (m_f, A, z)) f) :=
        Integrable.of_bound (meas_comp_eq (measurable_samplerResVec P hf hObj)
          (measurable_const.prodMk ((gradEstKernel P).measurable_output_at (m_f, A, z))) (fun _ => rfl)).aestronglyMeasurable
          (3 * gradBg P) (Filter.Eventually.of_forall fun τ => hres_bd z τ)
      have hcomm := (EuclideanSpace.proj i).integral_comp_comm hint
      exact hcomm.symm
    rw [heq]; exact hcomp
  have hcomp : samplerResMean P f m_f A =
      (EuclideanSpace.equiv (Fin d) ℝ).symm ∘ fun z i => (samplerResMean P f m_f A z) i :=
    funext fun z => by ext i; rfl
  rw [hcomp]
  exact (EuclideanSpace.equiv (Fin d) ℝ).symm.continuous.measurable.comp (measurable_pi_iff.mpr hcoord)

private lemma norm_samplerResMean_le (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) {m_f : EuclideanSpace ℝ (Fin d)} {A : Matrix (Fin d) (Fin d) ℝ}
    (z : EuclideanSpace ℝ (Fin d))
    (hlaw : let a : GradIn d := (m_f, A, z); let out := (gradEstKernel P).output a
      (canMeasure ((gradEstKernel P).toBM a) f).map
        (fun τ => coupledGauss P f a (out τ).2.1 (out τ).2.2) = stdGauss d)
    (hcoup : ∀ τ, ‖((gradEstKernel P).output (m_f, A, z) τ).1 - cutoffH1Grad P f m_f A z -
      gradBg P • coupledGauss P f (m_f, A, z) ((gradEstKernel P).output (m_f, A, z) τ).2.1
        ((gradEstKernel P).output (m_f, A, z) τ).2.2‖ ≤ 3 * gradBg P)
    (hbias : ‖(∫ τ, ((gradEstKernel P).output (m_f, A, z) τ).1 ∂canMeasure ((gradEstKernel P).toBM (m_f, A, z)) f) -
      cutoffH1Grad P f m_f A z‖ ≤ Real.exp (-P.L ^ 2 / 32)) :
    ‖samplerResMean P f m_f A z‖ ≤ Real.exp (-P.L ^ 2 / 32) := by
  let a : GradIn d := (m_f, A, z)
  let μ := canMeasure ((gradEstKernel P).toBM a) f
  have : IsProbabilityMeasure μ := isProbabilityMeasure_canMeasure _ hf
  let Z₀ : Transcript d (gradEstBudget P) → EuclideanSpace ℝ (Fin d) :=
    fun τ => coupledGauss P f a ((gradEstKernel P).output a τ).2.1 ((gradEstKernel P).output a τ).2.2
  have hZ_meas : Measurable Z₀ :=
    meas_comp_eq (measurable_coupledGauss_joint P hf)
      ((measurable_const.prodMk (measurable_fst.comp (measurable_snd.comp ((gradEstKernel P).measurable_output_at a)))).prodMk
        (measurable_snd.comp (measurable_snd.comp ((gradEstKernel P).measurable_output_at a))))
      (fun _ => rfl)
  have hZ_int : Integrable Z₀ μ := by
    have hn1 : Integrable (fun w : EuclideanSpace ℝ (Fin d) => ‖w‖) (stdGauss d) :=
      (stdGauss_integrable_norm_pow d 1).congr (Filter.Eventually.of_forall fun w => by simp)
    have hid : Integrable (fun w : EuclideanSpace ℝ (Fin d) => w) (stdGauss d) :=
      Integrable.mono' hn1 continuous_id.aestronglyMeasurable (Filter.Eventually.of_forall fun _ => le_rfl)
    exact (MeasureTheory.integrable_map_measure (by rw [hlaw]; exact continuous_id.aestronglyMeasurable)
      hZ_meas.aemeasurable).mp (by rwa [hlaw])
  have hZ_zero : ∫ τ, Z₀ τ ∂μ = 0 := by
    have hmap := MeasureTheory.integral_map (μ := μ) hZ_meas.aemeasurable
      (by rw [hlaw]; exact continuous_id.aestronglyMeasurable) (f := id)
    rw [hlaw] at hmap
    change ∫ τ, id (Z₀ τ) ∂μ = 0
    rw [← hmap]; exact stdGauss_integral_id_zero d
  have hD_int : Integrable (fun τ => ((gradEstKernel P).output a τ).1) μ := by
    have hres_int : Integrable (fun τ => ((gradEstKernel P).output a τ).1 - cutoffH1Grad P f m_f A z - gradBg P • Z₀ τ) μ :=
      Integrable.of_bound
        ((((measurable_fst.comp ((gradEstKernel P).measurable_output_at a)).sub measurable_const).sub
          (hZ_meas.const_smul (gradBg P)))).aestronglyMeasurable
        (3 * gradBg P) (Filter.Eventually.of_forall fun τ => hcoup τ)
    have hsum := (hres_int.add (hZ_int.smul (gradBg P))).add (integrable_const (cutoffH1Grad P f m_f A z))
    exact hsum.congr (Filter.Eventually.of_forall fun τ => by
      change (((gradEstKernel P).output a τ).1 - cutoffH1Grad P f m_f A z - gradBg P • Z₀ τ) +
        gradBg P • Z₀ τ + cutoffH1Grad P f m_f A z = ((gradEstKernel P).output a τ).1
      abel)
  have heq : samplerResMean P f m_f A z =
      -((∫ τ, ((gradEstKernel P).output a τ).1 ∂μ) - cutoffH1Grad P f m_f A z) := by
    have hsub1 : Integrable (fun τ => ((gradEstKernel P).output a τ).1 - cutoffH1Grad P f m_f A z) μ :=
      hD_int.sub (integrable_const _)
    have hsm : Integrable (fun τ => gradBg P • Z₀ τ) μ := hZ_int.smul (gradBg P)
    change ∫ τ, -(((gradEstKernel P).output a τ).1 - cutoffH1Grad P f m_f A z - gradBg P • Z₀ τ) ∂μ = _
    rw [integral_neg, integral_sub hsub1 hsm,
      integral_sub hD_int (integrable_const _), integral_const, probReal_univ, one_smul,
      integral_smul, hZ_zero, smul_zero, sub_zero]
  rw [heq, norm_neg]; exact hbias

/-- Read-error coupling concentration (`main.tex` lines 1649–1662):
`P(r_* < ‖X_{n_s} - Y_{n_s}‖) ≤ n_s * exp(-L⁴ / 1024)`. -/
private theorem samplerTrace_coupled_dist_tail (P : StageParams d) (hL500 : 500000 ≤ P.L)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    {m_f y : EuclideanSpace ℝ (Fin d)} {A : Matrix (Fin d) (Fin d) ℝ}
    {L₁ L₂ : ℝ} (hObj : SmoothConvexObj (cutoffH1 P f m_f A) (cutoffH1Grad P f m_f A) L₁ L₂)
    (hτM : samplerTau P * (1 + L₂) ≤ 1 / 4)
    (hge : ∀ z : EuclideanSpace ℝ (Fin d),
      let a : GradIn d := (m_f, A, z)
      let μ := canMeasure ((gradEstKernel P).toBM a) f
      let out := (gradEstKernel P).output a
      let Z₀ := fun τ => coupledGauss P f a (out τ).2.1 (out τ).2.2
      μ.map Z₀ = stdGauss d ∧
      (∀ τ, ‖(out τ).1 - cutoffH1Grad P f m_f A z - gradBg P • Z₀ τ‖ ≤ 3 * gradBg P) ∧
      ‖(∫ τ, (out τ).1 ∂μ) - cutoffH1Grad P f m_f A z‖ ≤ Real.exp (-P.L ^ 2 / 32)) :
    let n := samplerSteps P
    let s₀ := samplerInit n (m_f, A, y)
    ((canMeasure ((samplerTraceKernel P).toBM s₀) f)
      {τ | samplerErrRad P < ‖((samplerTraceKernel P).output s₀ τ).2.1 -
        coupledY P f m_f y A n n le_rfl ((samplerTraceKernel P).output s₀ τ)‖}).toReal ≤
      (n : ℝ) * Real.exp (-P.L ^ 4 / 1024) := by
  intro n s₀
  let gH₁ := cutoffH1Grad P f m_f A
  let θ := potTheta P
  let τ := samplerTau P
  let rStar := samplerErrRad P
  let Bg := gradBg P
  have hθ0 : 0 < θ := potTheta_pos P
  have hτ0 : 0 < τ := samplerTau_pos P
  have hBg0 : 0 < Bg := gradBg_pos P
  have hBg1 : 1 ≤ Bg := gradBg_ge_one P
  have hτ4 : τ ≤ 1 / 4 := by nlinarith [hObj.hL₂]
  have h1τ : 0 ≤ 1 - τ := by linarith
  have h1τ_le1 : 1 - τ ≤ 1 := by linarith
  have hrStar0 : 0 < rStar := samplerErrRad_pos P
  have hres_bd : ∀ z σ, ‖samplerResVec P f m_f A z ((gradEstKernel P).output (m_f, A, z) σ)‖ ≤ 3 * Bg :=
    fun z σ => by unfold samplerResVec; rw [norm_neg]; exact (hge z).2.1 σ
  have hres_mean_bd : ∀ z, ‖samplerResMean P f m_f A z‖ ≤ Real.exp (-P.L ^ 2 / 32) := fun z =>
    norm_samplerResMean_le P hf z (hge z).1 (hge z).2.1 (hge z).2.2
  have hres_mean_meas : Measurable (samplerResMean P f m_f A) :=
    measurable_samplerResMean P hf hObj hres_bd
  -- Deterministic step identity: if `SamplerInv P n (m_f, A, y) k st` (`k ≤ n`), then for EVERY `j < k`:
  -- `d_{j+1} = (langMap gH₁ y τ X_j - langMap gH₁ y τ Y_j) + τ • e_j`!
  have hd_rec : ∀ {k : ℕ} (hk : k ≤ n) {st : SamplerTrace d n}, SamplerInv P n (m_f, A, y) k st →
      ∀ (j : ℕ) (hjk : j < k),
        let hj : j ≤ n := le_trans hjk.le hk
        let hj1 : j + 1 ≤ n := le_trans hjk hk
        let xj := traceXAt n j st
        let yj := coupledY P f m_f y A n j hj st
        let ent := st.2.2.2.2 ⟨j, lt_of_lt_of_le hjk hk⟩
        traceXAt n (j + 1) st - coupledY P f m_f y A n (j + 1) hj1 st =
          (langMap gH₁ y τ xj - langMap gH₁ y τ yj) + τ • samplerResVec P f m_f A xj ent.2 := by
    intro k hk st hinv j hjk hj hj1 xj yj ent
    rcases hinv with ⟨ha, hcnt, _, hrec, _, _⟩
    have hjn : j < n := lt_of_lt_of_le hjk hk
    have hxj : xj = ent.1 := by
      dsimp only [xj, traceXAt, ent]
      have hcond : j < st.2.2.2.1 ∧ j < n := ⟨by omega, hjn⟩
      rw [dite_eq_left hcond]
    have hxj1 : traceXAt n (j + 1) st = xj - τ • (xj - y + ent.2.1) := by
      have hr := hrec ⟨j, hjn⟩ hjk
      dsimp only at hr
      rw [hxj]
      dsimp only [traceXAt]
      by_cases h1 : j + 1 < k
      · have h1n : j + 1 < n := lt_of_lt_of_le h1 hk
        have hc1 : j + 1 < st.2.2.2.1 ∧ j + 1 < n := ⟨by omega, h1n⟩
        have hc2 : j + 1 < k ∧ j + 1 < n := ⟨h1, h1n⟩
        rw [dite_eq_left hc1]; rw [dite_eq_left hc2] at hr; exact hr
      · have hc1 : ¬(j + 1 < st.2.2.2.1 ∧ j + 1 < n) := by omega
        have hc2 : ¬(j + 1 < k ∧ j + 1 < n) := by omega
        rw [dite_eq_right hc1]; rw [dite_eq_right hc2] at hr; exact hr
    have hyj1 : coupledY P f m_f y A n (j + 1) hj1 st =
        langMap gH₁ y τ yj + (τ * Bg) • (-coupledGauss P f (m_f, A, xj) ent.2.2.1 ent.2.2.2) := by
      unfold coupledY langChain
      dsimp only [τ, Bg]
      rw [← sampler_sqrt_two_tau_theta P]
      have hpref : (fun i : Fin j => traceNoises P f n (j + 1) hj1 st ⟨i.1, Nat.lt_succ_of_lt i.2⟩) =
          traceNoises P f n j hj st := funext fun i => by unfold traceNoises; rfl
      have hlast : traceNoises P f n (j + 1) hj1 st ⟨j, Nat.lt_succ_self j⟩ =
          -coupledGauss P f (m_f, A, xj) ent.2.2.1 ent.2.2.2 := by
        unfold traceNoises; dsimp only; rw [ha, hxj]
      rw [hpref, hlast]; rfl
    rw [hxj1, hyj1]
    unfold langMap potVGrad samplerResVec
    rw [smul_neg, mul_smul]; module
  -- Check `c_det / τ ≤ rStar^2 / 2` where `c_det := 2 * τ * rStar * exp(-L^2 / 32) + 9 * τ^2 * Bg^2`:
  let cDet : ℝ := 2 * τ * rStar * Real.exp (-P.L ^ 2 / 32) + 9 * τ ^ 2 * Bg ^ 2
  have hcDet_le : cDet / τ ≤ rStar ^ 2 / 2 := by
    have h1 : cDet / τ = 2 * rStar * Real.exp (-P.L ^ 2 / 32) + 18 * θ := by
      have hτBg : τ * Bg ^ 2 = 2 * θ := by
        dsimp [τ, Bg, θ]; unfold samplerTau; exact div_mul_cancel₀ _ (pow_ne_zero 2 hBg0.ne')
      calc cDet / τ = 2 * rStar * Real.exp (-P.L ^ 2 / 32) + 9 * (τ * Bg ^ 2) := by
            dsimp [cDet]; field_simp [hτ0.ne']
        _ = 2 * rStar * Real.exp (-P.L ^ 2 / 32) + 18 * θ := by rw [hτBg]; ring
    rw [h1]
    have hexp_le : 2 * rStar * Real.exp (-P.L ^ 2 / 32) ≤ θ := by
      -- Since `L ≥ 500000`, `L^2 / 32 ≥ 100 * L` and `rStar = L^2 √θ`, wait: `θ = 1 / (d L^{100})`, so
      -- `2 * rStar * exp(-L^2 / 32) / θ = 2 * L^2 * √(d L^{100}) * exp(-L^2 / 32)`?
      -- Even simpler without `d`! `2 * rStar * exp(-L^2/32)` vs `rStar^2 / 4`:
      -- Wait: `rStar^2 = L^4 θ`, and `rStar = L^2 √θ`! We only need `2 * rStar * exp(-L^2/32) + 18 θ ≤ L^4 θ / 2`!
      -- No: `2 * rStar * exp(-L^2/32) ≤ rStar^2 / 4` iff `8 * exp(-L^2/32) ≤ rStar = L^2 / (√d L^{50})` — wait,
      -- `rStar` HAS `√d` in denominator! Does `exp(-L^2/32)` beat `√d`? YES because `L ≥ C₀ log(e d / G) ≥ log d`!
      have hd0 : (0 : ℝ) < d := Nat.cast_pos.mpr (by have := P.hd; omega)
      have hlogd : Real.log (d : ℝ) ≤ P.L := by
        have h1 : (d : ℝ) ≤ Real.exp 1 * (d : ℝ) / P.G := by
          rw [le_div_iff₀ P.hG0]
          have he : (1 : ℝ) ≤ Real.exp 1 := Real.one_le_exp zero_le_one
          nlinarith [P.hG1]
        have h2 : Real.log (d : ℝ) ≤ Real.log (Real.exp 1 * (d : ℝ) / P.G) := Real.log_le_log hd0 h1
        have h3 : Real.log (Real.exp 1 * (d : ℝ) / P.G) ≤ P.L := by
          unfold StageParams.L stageL
          have hlog1 := log_ed_div_G_ge_one P.hd P.hG0 P.hG1
          nlinarith [P.hC0]
        linarith
      have hd_le_exp : (d : ℝ) ≤ Real.exp P.L := by
        calc (d : ℝ) = Real.exp (Real.log (d : ℝ)) := (Real.exp_log hd0).symm
          _ ≤ Real.exp P.L := Real.exp_le_exp.mpr hlogd
      have hL54 : P.L ^ 52 ≤ Real.exp (P.L / 2) := by
        have hp := pow_le_mul_exp (x := P.L) (c := 1 / 2) P.L_pos.le (by norm_num) 52
        -- Better: `2 * 52 = 104`, `(P.L / 104)^52 ≤ ...` -> use `P.L ^ 52 * exp(-P.L^2/64)`:
        -- Actually check directly: `P.L / 104 ≥ 1`, `exp(P.L / 2) ≥ (P.L / 2)^52 / 52!`? Even simpler:
        -- `Real.log (P.L) ≤ P.L / 1000` (since `log x ≤ x / 1000` for `x ≥ 500000`? Wait: `log(x/1000) ≤ x/1000` -> `log x ≤ log 1000 + x/1000 ≤ x/100`!)
        have hlogL : Real.log P.L ≤ P.L / 200 := by
          have h1 : P.L / 1000 ≤ Real.exp (P.L / 1000) := by linarith [Real.add_one_le_exp (P.L / 1000)]
          have h2 : Real.log (P.L / 1000) ≤ P.L / 1000 := (Real.log_le_iff_le_exp (by positivity)).mpr h1
          rw [Real.log_div P.L_pos.ne' (by norm_num)] at h2
          have hlog1000 : Real.log 1000 ≤ 1000 := by linarith [Real.log_le_sub_one_of_pos (by norm_num : (0 : ℝ) < 1000)]
          linarith
        have h52 : (52 : ℝ) * Real.log P.L ≤ P.L / 2 := by linarith
        have heq : P.L ^ 52 = Real.exp (((52 : ℕ) : ℝ) * Real.log P.L) := by rw [Real.exp_nat_mul, Real.exp_log P.L_pos]
        rw [heq]; exact Real.exp_le_exp.mpr (by push_cast; linarith)
      have hprod : 2 * Real.sqrt (d : ℝ) * P.L ^ 52 * Real.exp (-P.L ^ 2 / 32) ≤ 1 := by
        have hsqd : Real.sqrt (d : ℝ) ≤ (d : ℝ) := by
          have hd1 : (1 : ℝ) ≤ (d : ℝ) := Nat.one_le_cast.mpr P.hd
          exact Real.sqrt_le_iff.mpr ⟨by positivity, by nlinarith⟩
        have h2e : (2 : ℝ) ≤ Real.exp 1 := by linarith [Real.add_one_le_exp (1 : ℝ)]
        calc 2 * Real.sqrt (d : ℝ) * P.L ^ 52 * Real.exp (-P.L ^ 2 / 32)
            ≤ Real.exp 1 * Real.exp P.L * Real.exp (P.L / 2) * Real.exp (-P.L ^ 2 / 32) := by
              have h12 : 2 * Real.sqrt (d : ℝ) ≤ Real.exp 1 * Real.exp P.L :=
                mul_le_mul h2e (le_trans hsqd hd_le_exp) (Real.sqrt_nonneg _) (Real.exp_pos _).le
              have h123 : 2 * Real.sqrt (d : ℝ) * P.L ^ 52 ≤ Real.exp 1 * Real.exp P.L * Real.exp (P.L / 2) :=
                mul_le_mul h12 hL54 (by positivity) (by positivity)
              exact mul_le_mul_of_nonneg_right h123 (Real.exp_pos _).le
          _ = Real.exp (1 + P.L + P.L / 2 - P.L ^ 2 / 32) := by
              rw [← Real.exp_add, ← Real.exp_add, ← Real.exp_add]; congr 1; ring
          _ ≤ Real.exp 0 := Real.exp_le_exp.mpr (by nlinarith)
          _ = 1 := Real.exp_zero
      have hrew : 2 * rStar * Real.exp (-P.L ^ 2 / 32) =
          (2 * Real.sqrt (d : ℝ) * P.L ^ 52 * Real.exp (-P.L ^ 2 / 32)) * θ := by
        dsimp [rStar, θ]; unfold samplerErrRad potTheta
        rw [Real.sqrt_div zero_le_one, Real.sqrt_one, Real.sqrt_mul hd0.le,
          show P.L ^ 100 = (P.L ^ 50) ^ 2 by ring, Real.sqrt_sq (pow_nonneg P.L_pos.le 50)]
        have hsq := Real.mul_self_sqrt hd0.le
        have hne1 : Real.sqrt (d : ℝ) ≠ 0 := (Real.sqrt_pos.mpr hd0).ne'
        have hne2 : P.L ≠ 0 := P.L_pos.ne'
        field_simp [hd0.ne', hne1, hne2]
        nlinarith [hsq]
      rw [hrew]; exact mul_le_of_le_one_left hθ0.le hprod
    have hrSq : rStar ^ 2 = P.L ^ 4 * θ := by
      dsimp [rStar, θ]; unfold samplerErrRad; rw [mul_pow, Real.sq_sqrt hθ0.le]; ring
    rw [hrSq]
    have hL4 : 38 ≤ P.L ^ 4 := by
      calc (38 : ℝ) ≤ (500000 : ℝ) ^ 4 := by norm_num
        _ ≤ P.L ^ 4 := pow_le_pow_left₀ (by norm_num) hL500 4
    nlinarith [hexp_le, hθ0]
  -- Define for EVERY target step `m ∈ {1, ..., n}` the stopped geometrically-weighted martingale `Φ_m k st`!
  let aliveAt : ∀ (j : ℕ), j ≤ n → SamplerTrace d n → Prop := fun j hj st =>
    ∀ r : Fin (j + 1), ‖traceXAt n r.1 st - coupledY P f m_f y A n r.1 (le_trans (Nat.le_of_lt_succ r.2) hj) st‖ ≤ rStar
  have hAlive_meas : ∀ (j : ℕ) (hj : j ≤ n), MeasurableSet {st : SamplerTrace d n | aliveAt j hj st} := fun j hj => by
    have heq : {st : SamplerTrace d n | aliveAt j hj st} =
        ⋂ r : Fin (j + 1), {st | ‖traceXAt n r.1 st - coupledY P f m_f y A n r.1 (le_trans (Nat.le_of_lt_succ r.2) hj) st‖ ≤ rStar} := by
      ext st; simp [aliveAt]
    rw [heq]
    refine MeasurableSet.iInter fun r => measurableSet_le
      (((measurable_traceXAt n r.1).sub (measurable_coupledY P hf hObj n r.1 _)).norm) measurable_const
  -- For fixed `m ≤ n`, bound the probability of first exit at step `m` (`aliveAt (m-1) ∧ rStar < ‖d_m‖`)!
  have hfirst_exit_prob : ∀ (m : ℕ) (hm0 : 1 ≤ m) (hmn : m ≤ n),
      ((canMeasure ((samplerTraceKernel P).toBM s₀) f)
        {σ | aliveAt (m - 1) (by omega) ((samplerTraceKernel P).output s₀ σ) ∧
          rStar < ‖traceXAt n m ((samplerTraceKernel P).output s₀ σ) -
            coupledY P f m_f y A n m hmn ((samplerTraceKernel P).output s₀ σ)‖}).toReal ≤
        Real.exp (-P.L ^ 4 / 1024) := fun m hm0 hmn => by
    classical
    -- Define the step-`i` centered martingale increment extracted from `st` (`i < m`):
    let term : ∀ (i : ℕ), i < m → SamplerTrace d n → ℝ := fun i him st =>
      let hin : i < n := lt_of_lt_of_le him hmn
      let xi := traceXAt n i st
      let yi := coupledY P f m_f y A n i hin.le st
      let vi := langMap gH₁ y τ xi - langMap gH₁ y τ yi
      let ei := samplerResVec P f m_f A xi (st.2.2.2.2 ⟨i, hin⟩).2
      if aliveAt i hin.le st then
        (1 - τ) ^ (m - 1 - i) * (2 * τ * inner ℝ vi (ei - samplerResMean P f m_f A xi))
      else 0
    have hterm_meas : ∀ (i : ℕ) (him : i < m), Measurable (term i him) := fun i him => by
      let hin : i < n := lt_of_lt_of_le him hmn
      have hxi : Measurable (traceXAt (d := d) n i) := measurable_traceXAt n i
      have hyi : Measurable (coupledY P f m_f y A n i hin.le) := measurable_coupledY P hf hObj n i hin.le
      have hvi : Measurable (fun st => langMap gH₁ y τ (traceXAt n i st) - langMap gH₁ y τ (coupledY P f m_f y A n i hin.le st)) :=
        ((continuous_langMap hObj y τ).measurable.comp hxi).sub ((continuous_langMap hObj y τ).measurable.comp hyi)
      have houti : Measurable (fun st : SamplerTrace d n => (st.2.2.2.2 ⟨i, hin⟩).2) :=
        measurable_snd.comp ((measurable_pi_apply (⟨i, hin⟩ : Fin n)).comp
          (measurable_snd.comp (measurable_snd.comp (measurable_snd.comp measurable_snd))))
      have hei : Measurable (fun st => samplerResVec P f m_f A (traceXAt n i st) (st.2.2.2.2 ⟨i, hin⟩).2) :=
        meas_comp_eq (measurable_samplerResVec P hf hObj) (hxi.prodMk houti) (fun _ => rfl)
      have hmi : Measurable (fun st => samplerResMean P f m_f A (traceXAt n i st)) :=
        hres_mean_meas.comp hxi
      have hin_m : Measurable (fun st => (1 - τ) ^ (m - 1 - i) *
          (2 * τ * inner ℝ (langMap gH₁ y τ (traceXAt n i st) - langMap gH₁ y τ (coupledY P f m_f y A n i hin.le st))
            (samplerResVec P f m_f A (traceXAt n i st) (st.2.2.2.2 ⟨i, hin⟩).2 - samplerResMean P f m_f A (traceXAt n i st)))) :=
        measurable_const.mul (measurable_const.mul (continuous_inner.measurable.comp (hvi.prodMk (hei.sub hmi))))
      exact Measurable.ite (hAlive_meas i hin.le) hin_m measurable_const
    let Φ : ℕ → SamplerTrace d n → ℝ := fun k st =>
      ∑ i : Fin m, if i.1 < k then term i.1 i.2 st else 0
    have hΦ_meas : ∀ k, Measurable (Φ k) := fun k =>
      Finset.measurable_sum Finset.univ fun i _ => by
        by_cases h : i.1 < k
        · simp only [h, ↓reduceIte]; exact hterm_meas i.1 i.2
        · simp only [h, ↓reduceIte]; exact measurable_const
    -- Define the step-indexed invariant `S k` tracking BOTH `SamplerInv` and the pointwise `3 Bg` residual bound!
    let S : ℕ → Set (SamplerTrace d n) := fun k =>
      {st | (k ≤ n → SamplerInv P n (m_f, A, y) k st) ∧
            (k ≤ n → ∀ i : Fin n, i.1 < k → ‖samplerResVec P f m_f A (st.2.2.2.2 i).1 (st.2.2.2.2 i).2‖ ≤ 3 * Bg)}
    have hS0 : s₀ ∈ S 0 := ⟨fun _ =>
      ⟨rfl, rfl, by simp [s₀, samplerInit], fun _ hi => by omega, fun _ => rfl, fun h => by omega⟩,
      fun _ _ hi => by omega⟩
    have hS_pres : ∀ k, ∀ st ∈ S k, ∀ τ₂ : Transcript d (gradEstBudget P),
        (samplerStepKernel P n).output st τ₂ ∈ S (k + 1) := fun k st hst τ₂ => by
      rw [samplerStepKernel_output]
      refine ⟨fun hk1 => samplerStepUpdate_inv P (Nat.lt_of_succ_le hk1) (m_f, A, y) (hst.1 (Nat.le_of_succ_le hk1)) _,
        fun hk1 i hi => ?_⟩
      have hkn : k ≤ n := Nat.le_of_succ_le hk1
      have hinv := hst.1 hkn
      by_cases hik : i.1 < k
      · have hne : i.1 ≠ k := by omega
        dsimp only [samplerStepUpdate]; rw [hinv.2.1]; simp only [hne, ↓reduceIte]
        exact hst.2 hkn i hik
      · have hieq : i.1 = k := by omega
        dsimp only [samplerStepUpdate]; rw [hinv.2.1, hieq, hinv.1]
        simp only [↓reduceIte]
        exact hres_bd st.2.1 τ₂
    -- Helper: for any `k < n`, `st ∈ S k`, and `st' := step.output st τ₂`, ALL prefix coordinates `r ≤ k` are preserved!
    have hprefix_pres : ∀ (k : ℕ) (hkn : k < n) (st : SamplerTrace d n), st ∈ S k →
        ∀ τ₂ : Transcript d (gradEstBudget P),
          let st' := (samplerStepKernel P n).output st τ₂
          (∀ r ≤ k, traceXAt n r st' = traceXAt n r st) ∧
          (∀ (r : ℕ) (hrk : r ≤ k),
            traceNoises P f n r (le_trans hrk hkn.le) st' = traceNoises P f n r (le_trans hrk hkn.le) st) ∧
          (∀ (r : ℕ) (hrk : r ≤ k),
            coupledY P f m_f y A n r (le_trans hrk hkn.le) st' = coupledY P f m_f y A n r (le_trans hrk hkn.le) st) ∧
          (∀ (i : ℕ) (hik : i ≤ k),
            aliveAt i (le_trans hik hkn.le) st' ↔ aliveAt i (le_trans hik hkn.le) st) := fun k hkn st hst τ₂ => by
      have hinv : SamplerInv P n (m_f, A, y) k st := hst.1 hkn.le
      set st' := (samplerStepKernel P n).output st τ₂
      have hst'_eq : st' = samplerStepUpdate P n (st, (gradEstKernel P).output (m_f, A, st.2.1) τ₂) := by
        dsimp [st']; rw [samplerStepKernel_output, hinv.1]
      have hX_pres : ∀ r ≤ k, traceXAt n r st' = traceXAt n r st := fun r hrk => by
        rw [hst'_eq]; dsimp only [traceXAt, samplerStepUpdate]
        have hrn : r < n := lt_of_le_of_lt hrk hkn
        have hst_k : st.2.2.2.1 = k := hinv.2.1
        have hc1 : r < st.2.2.2.1 + 1 ∧ r < n := ⟨by omega, hrn⟩
        rw [dite_eq_left hc1]
        by_cases hlt : r < k
        · have hne : r ≠ st.2.2.2.1 := by omega
          have hc2 : r < st.2.2.2.1 ∧ r < n := ⟨by omega, hrn⟩
          rw [dite_eq_left hc2]; simp only [hne, ↓reduceIte]
        · have heq : r = st.2.2.2.1 := by omega
          have hc2 : ¬(r < st.2.2.2.1 ∧ r < n) := by omega
          rw [dite_eq_right hc2]; simp only [heq, ↓reduceIte]
      have hN_pres : ∀ (r : ℕ) (hrk : r ≤ k),
          traceNoises P f n r (le_trans hrk hkn.le) st' = traceNoises P f n r (le_trans hrk hkn.le) st := fun r hrk => by
        funext j; rw [hst'_eq]; dsimp only [traceNoises, samplerStepUpdate]
        have hne : j.1 ≠ st.2.2.2.1 := by have := j.2; have := hinv.2.1; omega
        simp only [hne, ↓reduceIte]
      have hY_pres : ∀ (r : ℕ) (hrk : r ≤ k),
          coupledY P f m_f y A n r (le_trans hrk hkn.le) st' = coupledY P f m_f y A n r (le_trans hrk hkn.le) st := fun r hrk => by
        unfold coupledY; rw [hN_pres r hrk]
      have hA_pres : ∀ (i : ℕ) (hik : i ≤ k),
          aliveAt i (le_trans hik hkn.le) st' ↔ aliveAt i (le_trans hik hkn.le) st := fun i hik => by
        unfold aliveAt
        refine forall_congr' fun r => ?_
        have hrk : r.1 ≤ k := le_trans (Nat.le_of_lt_succ r.2) hik
        rw [hX_pres r.1 hrk, hY_pres r.1 hrk]
      exact ⟨hX_pres, hN_pres, hY_pres, hA_pres⟩
    -- Key step preservation: for `st ∈ S k` (`k < m`) and `st' := step.output st τ₂`,
    -- `Φ (k + 1) st' - Φ k st` depends ONLY on `i = k`!
    have hdiff_eq : ∀ (k : ℕ) (hkm : k < m) (st : SamplerTrace d n), st ∈ S k →
        ∀ τ₂ : Transcript d (gradEstBudget P),
          let st' := (samplerStepKernel P n).output st τ₂
          let hkn : k < n := lt_of_lt_of_le hkm hmn
          let xk := st.2.1
          let yk := coupledY P f m_f y A n k hkn.le st
          let vk := langMap gH₁ y τ xk - langMap gH₁ y τ yk
          let outk := (gradEstKernel P).output (m_f, A, xk) τ₂
          Φ (k + 1) st' - Φ k st =
            if aliveAt k hkn.le st then
              (1 - τ) ^ (m - 1 - k) * (2 * τ * inner ℝ vk (samplerResVec P f m_f A xk outk - samplerResMean P f m_f A xk))
            else 0 := fun k hkm st hst τ₂ => by
      have hkn : k < n := lt_of_lt_of_le hkm hmn
      have hinv : SamplerInv P n (m_f, A, y) k st := hst.1 hkn.le
      set st' := (samplerStepKernel P n).output st τ₂
      have hst'_eq : st' = samplerStepUpdate P n (st, (gradEstKernel P).output (m_f, A, st.2.1) τ₂) := by
        dsimp [st']; rw [samplerStepKernel_output, hinv.1]
      have ⟨hX_pres, _, hY_pres, hA_pres⟩ := hprefix_pres k hkn st hst τ₂
      have hterm_prev : ∀ (i : Fin m), i.1 < k → term i.1 i.2 st' = term i.1 i.2 st := fun i hik => by
        dsimp only [term]
        have hhist_eq : st'.2.2.2.2 ⟨i.1, lt_of_lt_of_le i.2 hmn⟩ = st.2.2.2.2 ⟨i.1, lt_of_lt_of_le i.2 hmn⟩ := by
          rw [hst'_eq]; dsimp only [samplerStepUpdate]; have hne : i.1 ≠ st.2.2.2.1 := by have := hinv.2.1; omega
          simp only [hne, ↓reduceIte]
        rw [hX_pres i.1 hik.le, hY_pres i.1 hik.le, hhist_eq]
        by_cases ha : aliveAt i.1 (lt_of_lt_of_le i.2 hmn).le st
        · have ha' : aliveAt i.1 (lt_of_lt_of_le i.2 hmn).le st' := (hA_pres i.1 hik.le).mpr ha
          simp [ha, ha']
        · have ha' : ¬aliveAt i.1 (lt_of_lt_of_le i.2 hmn).le st' := fun h => ha ((hA_pres i.1 hik.le).mp h)
          simp [ha, ha']
      have hterm_k : term k hkm st' =
          if aliveAt k hkn.le st then
            (1 - τ) ^ (m - 1 - k) * (2 * τ * inner ℝ (langMap gH₁ y τ st.2.1 - langMap gH₁ y τ (coupledY P f m_f y A n k hkn.le st))
              (samplerResVec P f m_f A st.2.1 ((gradEstKernel P).output (m_f, A, st.2.1) τ₂) - samplerResMean P f m_f A st.2.1))
          else 0 := by
        dsimp only [term]
        have hXk : traceXAt n k st = st.2.1 := by
          unfold traceXAt; exact dite_eq_right (by have := hinv.2.1; omega)
        have hXk' : traceXAt n k st' = st.2.1 := by rw [hX_pres k le_rfl, hXk]
        have hhistk : (st'.2.2.2.2 ⟨k, hkn⟩).2 = (gradEstKernel P).output (m_f, A, st.2.1) τ₂ := by
          rw [hst'_eq]; dsimp only [samplerStepUpdate]; have heq : k = st.2.2.2.1 := hinv.2.1.symm; simp only [heq, ↓reduceIte]
        rw [hXk', hY_pres k le_rfl, hhistk]
        by_cases ha : aliveAt k hkn.le st
        · have ha' : aliveAt k hkn.le st' := (hA_pres k le_rfl).mpr ha
          simp [ha, ha']
        · have ha' : ¬aliveAt k hkn.le st' := fun h => ha ((hA_pres k le_rfl).mp h)
          simp [ha, ha']
      dsimp only [Φ]
      rw [← Finset.sum_sub_distrib, Finset.sum_eq_single (⟨k, hkm⟩ : Fin m)]
      · simp only [lt_self_iff_false, ↓reduceIte, sub_zero, Nat.lt_succ_self, hterm_k]
      · intro i _ hne
        have hine : i.1 ≠ k := fun h => hne (Fin.ext h)
        by_cases hik : i.1 < k
        · have hik1 : i.1 < k + 1 := by omega
          simp only [hik, hik1, ↓reduceIte, hterm_prev i hik, sub_self]
        · have hnot1 : ¬(i.1 < k + 1) := by omega
          simp [hik, hnot1]
      · intro h; exact absurd (Finset.mem_univ _) h
    -- Bounds `b k := (1 - τ) ^ (m - 1 - k) * (8 * τ * Bg * rStar)` and zero conditional mean:
    let b : ℕ → ℝ := fun k => (1 - τ) ^ (m - 1 - k) * (8 * τ * Bg * rStar)
    have hb_nn : ∀ k, 0 ≤ b k := fun k => mul_nonneg (pow_nonneg h1τ _) (by positivity)
    have hbd_step : ∀ k < m, ∀ st ∈ S k, ∀ τ₂ : Transcript d (gradEstBudget P),
        |Φ (k + 1) ((samplerStepKernel P n).output st τ₂) - Φ k st| ≤ b k := fun k hkm st hst τ₂ => by
      have hkn : k < n := lt_of_lt_of_le hkm hmn
      have hinv := hst.1 hkn.le
      rw [hdiff_eq k hkm st hst τ₂]
      split_ifs with ha
      · have hXk : traceXAt n k st = st.2.1 := by
          unfold traceXAt; exact dite_eq_right (by have := hinv.2.1; omega)
        have hdk : ‖st.2.1 - coupledY P f m_f y A n k hkn.le st‖ ≤ rStar := by
          have := ha ⟨k, Nat.lt_succ_self k⟩; rwa [hXk] at this
        have hvk : ‖langMap gH₁ y τ st.2.1 - langMap gH₁ y τ (coupledY P f m_f y A n k hkn.le st)‖ ≤ rStar :=
          le_trans (langMap_lip hObj hτ0.le hτM y _ _)
            (le_trans (mul_le_of_le_one_left (norm_nonneg _) h1τ_le1) hdk)
        have hres4 : ‖samplerResVec P f m_f A st.2.1 ((gradEstKernel P).output (m_f, A, st.2.1) τ₂) -
            samplerResMean P f m_f A st.2.1‖ ≤ 4 * Bg := by
          have htri := norm_sub_le (samplerResVec P f m_f A st.2.1 ((gradEstKernel P).output (m_f, A, st.2.1) τ₂))
            (samplerResMean P f m_f A st.2.1)
          have h1 := hres_bd st.2.1 τ₂
          have h2 : Real.exp (-P.L ^ 2 / 32) ≤ 1 := Real.exp_le_one_iff.mpr (by nlinarith [sq_nonneg P.L])
          linarith [hres_mean_bd st.2.1, hBg1]
        rw [abs_mul, abs_mul, abs_of_nonneg (pow_nonneg h1τ _), abs_of_pos (by positivity : 0 < 2 * τ)]
        refine mul_le_mul_of_nonneg_left ?_ (pow_nonneg h1τ _)
        have hin := le_trans (abs_real_inner_le_norm _ _) (mul_le_mul hvk hres4 (norm_nonneg _) hrStar0.le)
        nlinarith [hin, hτ0]
      · rw [abs_zero]; exact hb_nn k
    have hzero_step : ∀ k < m, ∀ st ∈ S k,
        ∫ τ₂, (Φ (k + 1) ((samplerStepKernel P n).output st τ₂) - Φ k st)
          ∂canMeasure ((samplerStepKernel P n).toBM st) f = 0 := fun k hkm st hst => by
      have hkn : k < n := lt_of_lt_of_le hkm hmn
      have hinv := hst.1 hkn.le
      rw [samplerStepKernel_toBM, hinv.1]
      simp_rw [hdiff_eq k hkm st hst]
      split_ifs with ha
      · set xk := st.2.1
        set vk := langMap gH₁ y τ xk - langMap gH₁ y τ (coupledY P f m_f y A n k hkn.le st)
        let μk := canMeasure ((gradEstKernel P).toBM (m_f, A, xk)) f
        have : IsProbabilityMeasure μk := isProbabilityMeasure_canMeasure _ hf
        have hres_int : Integrable (fun τ₂ => samplerResVec P f m_f A xk ((gradEstKernel P).output (m_f, A, xk) τ₂)) μk :=
          Integrable.of_bound ((measurable_samplerResVec P hf hObj).comp
            (measurable_const.prodMk ((gradEstKernel P).measurable_output_at (m_f, A, xk)))).aestronglyMeasurable
            (3 * Bg) (Filter.Eventually.of_forall fun τ₂ => hres_bd xk τ₂)
        have hsub_int : Integrable (fun τ₂ => samplerResVec P f m_f A xk ((gradEstKernel P).output (m_f, A, xk) τ₂) -
            samplerResMean P f m_f A xk) μk := hres_int.sub (integrable_const _)
        have hcomm := (innerSL ℝ vk).integral_comp_comm hsub_int
        change ∫ τ₂, (1 - τ) ^ (m - 1 - k) * (2 * τ * inner ℝ vk
            (samplerResVec P f m_f A xk ((gradEstKernel P).output (m_f, A, xk) τ₂) - samplerResMean P f m_f A xk)) ∂μk = 0
        rw [integral_const_mul, integral_const_mul]
        change (1 - τ) ^ (m - 1 - k) * (2 * τ * ∫ τ₂, (innerSL ℝ vk)
            (samplerResVec P f m_f A xk ((gradEstKernel P).output (m_f, A, xk) τ₂) - samplerResMean P f m_f A xk) ∂μk) = 0
        rw [hcomm, integral_sub hres_int (integrable_const _), integral_const, probReal_univ, one_smul]
        change (1 - τ) ^ (m - 1 - k) * (2 * τ * (innerSL ℝ vk) (samplerResMean P f m_f A xk - samplerResMean P f m_f A xk)) = 0
        rw [sub_self, map_zero, mul_zero, mul_zero]
      · simp
    -- Variance sum bound `∑_{k < m} (b k)^2 ≤ 128 θ rStar^2`:
    have hV_sum : ∑ k ∈ Finset.range m, (b k) ^ 2 ≤ 128 * θ * rStar ^ 2 := by
      have hgeom : ∑ k ∈ Finset.range m, ((1 - τ) ^ (m - 1 - k)) ^ 2 ≤ τ⁻¹ := by
        have h1 : ∑ k ∈ Finset.range m, ((1 - τ) ^ (m - 1 - k)) ^ 2 = ∑ k ∈ Finset.range m, ((1 - τ) ^ 2) ^ (m - 1 - k) :=
          Finset.sum_congr rfl fun k _ => by rw [← pow_mul, mul_comm, pow_mul]
        rw [h1, ← Fin.sum_univ_eq_sum_range (fun k => ((1 - τ) ^ 2) ^ (m - 1 - k)) m]
        have hrev := Fintype.sum_equiv (Fin.revPerm (n := m))
          (fun i : Fin m => ((1 - τ) ^ 2) ^ (m - 1 - i.1))
          (fun j : Fin m => ((1 - τ) ^ 2) ^ j.1)
          (fun i => by congr 1; simp [Fin.revPerm, Fin.rev]; omega)
        rw [hrev, Fin.sum_univ_eq_sum_range (fun j => ((1 - τ) ^ 2) ^ j) m, geom_sum_eq (by nlinarith : (1 - τ) ^ 2 ≠ 1)]
        have hneg : (((1 - τ) ^ 2) ^ m - 1) / ((1 - τ) ^ 2 - 1) = (1 - ((1 - τ) ^ 2) ^ m) / (1 - (1 - τ) ^ 2) := by
          rw [← neg_div_neg_eq]; ring_nf
        rw [hneg]
        calc (1 - ((1 - τ) ^ 2) ^ m) / (1 - (1 - τ) ^ 2)
            ≤ 1 / (1 - (1 - τ) ^ 2) := div_le_div_of_nonneg_right (by linarith [pow_nonneg (sq_nonneg (1 - τ)) m]) (by nlinarith)
          _ ≤ 1 / τ := one_div_le_one_div_of_le hτ0 (by nlinarith)
          _ = τ⁻¹ := one_div τ
      have hrew : ∑ k ∈ Finset.range m, (b k) ^ 2 = (∑ k ∈ Finset.range m, ((1 - τ) ^ (m - 1 - k)) ^ 2) * (8 * τ * Bg * rStar) ^ 2 := by
        rw [Finset.sum_mul]; refine Finset.sum_congr rfl fun k _ => by dsimp [b]; rw [mul_pow]
      rw [hrew]
      have hτBg2 : τ * Bg ^ 2 = 2 * θ := by
        dsimp only [τ, Bg, θ]; unfold samplerTau
        have hBgne : gradBg P ≠ 0 := (gradBg_pos P).ne'
        field_simp [hBgne]
      calc _ ≤ τ⁻¹ * (8 * τ * Bg * rStar) ^ 2 := mul_le_mul_of_nonneg_right hgeom (sq_nonneg _)
        _ = 64 * (τ * Bg ^ 2) * rStar ^ 2 := by field_simp [hτ0.ne']; ring
        _ = 128 * θ * rStar ^ 2 := by rw [hτBg2]; ring
    -- Apply `iterKernel_martingale_tail_le` at step `m`!
    have htail_m := iterKernel_martingale_tail_le (samplerStepKernel P n) hf S hS_pres Φ hΦ_meas b hb_nn m s₀ hS0
      hbd_step hzero_step (u := rStar ^ 2 / 2) (V := 128 * θ * rStar ^ 2) (by positivity) (by positivity) hV_sum
    have hexp_simp : -(rStar ^ 2 / 2) ^ 2 / (2 * (128 * θ * rStar ^ 2)) = -P.L ^ 4 / 1024 := by
      have hrSq : rStar ^ 2 = P.L ^ 4 * θ := by
        dsimp [rStar, θ]; unfold samplerErrRad; rw [mul_pow, Real.sq_sqrt hθ0.le]; ring
      have hne : rStar ^ 2 ≠ 0 := (sq_pos_of_pos hrStar0).ne'
      calc -(rStar ^ 2 / 2) ^ 2 / (2 * (128 * θ * rStar ^ 2))
          = -rStar ^ 2 / (1024 * θ) := by field_simp [hθ0.ne', hne]; ring
        _ = -(P.L ^ 4 * θ) / (1024 * θ) := by rw [hrSq]
        _ = -P.L ^ 4 / 1024 := by field_simp [hθ0.ne']
    rw [hexp_simp] at htail_m
    -- Deterministic first-exit implication on `st ∈ S m`:
    -- If `aliveAt (m - 1) st` and `rStar < ‖d_m‖`, then `rStar^2 / 2 ≤ Φ m st - Φ 0 s₀`!
    have hΦ0 : Φ 0 s₀ = 0 := by simp [Φ]
    have hdet_imp : ∀ st : SamplerTrace d n, st ∈ S m →
        aliveAt (m - 1) (by omega) st →
        rStar < ‖traceXAt n m st - coupledY P f m_f y A n m hmn st‖ →
        rStar ^ 2 / 2 ≤ Φ m st - Φ 0 s₀ := fun st hst halive hgt => by
      have hinv : SamplerInv P n (m_f, A, y) m st := hst.1 hmn
      have hsq_unroll : ∀ (j : ℕ) (hjm : j ≤ m),
          ‖traceXAt n j st - coupledY P f m_f y A n j (le_trans hjm hmn) st‖ ^ 2 ≤
            (∑ i ∈ Finset.range j, (1 - τ) ^ (j - 1 - i) * cDet) +
            ∑ i : Fin m, if i.1 < j then
              (1 - τ) ^ (j - 1 - i.1) * (2 * τ * inner ℝ
                (langMap gH₁ y τ (traceXAt n i.1 st) - langMap gH₁ y τ (coupledY P f m_f y A n i.1 (lt_of_lt_of_le i.2 hmn).le st))
                (samplerResVec P f m_f A (traceXAt n i.1 st) (st.2.2.2.2 ⟨i.1, lt_of_lt_of_le i.2 hmn⟩).2 -
                  samplerResMean P f m_f A (traceXAt n i.1 st)))
            else 0 := by
        intro j; induction j with
        | zero =>
            intro _
            have h0x : traceXAt n 0 st = y := by
              unfold traceXAt
              have hn0 : 0 < n := by omega
              have hm_pos : 0 < m := by omega
              have hcond : 0 < st.2.2.2.1 ∧ 0 < n := ⟨by have := hinv.2.1; omega, hn0⟩
              rw [dite_eq_left hcond]
              exact hinv.2.2.2.2.2 hm_pos hn0
            have h0y : coupledY P f m_f y A n 0 (Nat.zero_le n) st = y := rfl
            rw [h0x, h0y, sub_self, norm_zero, zero_pow (by norm_num)]
            simp
        | succ j ihj =>
            intro hj1m
            have hjm : j < m := Nat.lt_of_succ_le hj1m
            have hjn : j < n := lt_of_lt_of_le hjm hmn
            have ih := ihj hjm.le
            have hdj_le : ‖traceXAt n j st - coupledY P f m_f y A n j hjn.le st‖ ≤ rStar := by
              exact halive ⟨j, by omega⟩
            have hstep_vec := hd_rec hmn hinv j hjm
            dsimp only at hstep_vec
            set xj := traceXAt n j st
            set yj := coupledY P f m_f y A n j hjn.le st
            set vj := langMap gH₁ y τ xj - langMap gH₁ y τ yj
            set ej := samplerResVec P f m_f A xj (st.2.2.2.2 ⟨j, hjn⟩).2
            set μj := samplerResMean P f m_f A xj
            have hxj_eq : xj = (st.2.2.2.2 ⟨j, hjn⟩).1 := by
              dsimp only [xj, traceXAt]
              exact dite_eq_left ⟨by have := hinv.2.1; omega, hjn⟩
            have hej_le : ‖ej‖ ≤ 3 * Bg := by
              dsimp [ej]; rw [hxj_eq]; exact hst.2 hmn ⟨j, hjn⟩ hjm
            have hvj_le_d : ‖vj‖ ≤ (1 - τ) * ‖xj - yj‖ := langMap_lip hObj hτ0.le hτM y xj yj
            have hvj_sq : ‖vj‖ ^ 2 ≤ (1 - τ) * ‖xj - yj‖ ^ 2 := by
              have h1 := pow_le_pow_left₀ (norm_nonneg vj) hvj_le_d 2
              rw [mul_pow] at h1
              have hsq : (1 - τ) ^ 2 ≤ 1 - τ := by nlinarith
              calc ‖vj‖ ^ 2 ≤ (1 - τ) ^ 2 * ‖xj - yj‖ ^ 2 := h1
                _ ≤ (1 - τ) * ‖xj - yj‖ ^ 2 := mul_le_mul_of_nonneg_right hsq (sq_nonneg _)
            have hvj_le_r : ‖vj‖ ≤ rStar :=
              le_trans hvj_le_d (le_trans (mul_le_of_le_one_left (norm_nonneg _) h1τ_le1) hdj_le)
            have hstep_sq : ‖traceXAt n (j + 1) st - coupledY P f m_f y A n (j + 1) (le_trans hj1m hmn) st‖ ^ 2 ≤
                (1 - τ) * ‖xj - yj‖ ^ 2 + cDet + 2 * τ * inner ℝ vj (ej - μj) := by
              rw [hstep_vec, norm_add_sq_real, norm_smul, Real.norm_eq_abs, abs_of_pos hτ0,
                real_inner_smul_right, mul_pow]
              have hsplit_in : inner ℝ vj ej = inner ℝ vj μj + inner ℝ vj (ej - μj) := by
                rw [inner_sub_right]; ring
              have hbias_in : inner ℝ vj μj ≤ rStar * Real.exp (-P.L ^ 2 / 32) :=
                le_trans (real_inner_le_norm vj μj)
                  (mul_le_mul hvj_le_r (hres_mean_bd xj) (norm_nonneg μj) hrStar0.le)
              have hej_sq : ‖ej‖ ^ 2 ≤ 9 * Bg ^ 2 := by
                have := pow_le_pow_left₀ (norm_nonneg ej) hej_le 2; linarith [show (3 * Bg) ^ 2 = 9 * Bg ^ 2 by ring]
              have hτe : τ ^ 2 * ‖ej‖ ^ 2 ≤ 9 * τ ^ 2 * Bg ^ 2 := by
                have := mul_le_mul_of_nonneg_left hej_sq (sq_nonneg τ); linarith
              rw [hsplit_in]; dsimp [cDet]
              nlinarith only [hvj_sq, hbias_in, hτe, hτ0]
            have hmul_ih := mul_le_mul_of_nonneg_left ih h1τ
            have hsum_det : (1 - τ) * (∑ i ∈ Finset.range j, (1 - τ) ^ (j - 1 - i) * cDet) + cDet =
                ∑ i ∈ Finset.range (j + 1), (1 - τ) ^ (j - i) * cDet := by
              rw [Finset.sum_range_succ, Nat.sub_self, pow_zero, one_mul, Finset.mul_sum]
              congr 1; refine Finset.sum_congr rfl fun i hi => ?_
              have hij : i < j := Finset.mem_range.mp hi
              have hexp : j - i = (j - 1 - i) + 1 := by omega
              rw [hexp, pow_succ']; ring
            have hsum_mart : (1 - τ) * (∑ i : Fin m, if i.1 < j then
                  (1 - τ) ^ (j - 1 - i.1) * (2 * τ * inner ℝ
                    (langMap gH₁ y τ (traceXAt n i.1 st) - langMap gH₁ y τ (coupledY P f m_f y A n i.1 (lt_of_lt_of_le i.2 hmn).le st))
                    (samplerResVec P f m_f A (traceXAt n i.1 st) (st.2.2.2.2 ⟨i.1, lt_of_lt_of_le i.2 hmn⟩).2 -
                      samplerResMean P f m_f A (traceXAt n i.1 st))) else 0) +
                2 * τ * inner ℝ vj (ej - μj) =
                ∑ i : Fin m, if i.1 < j + 1 then
                  (1 - τ) ^ (j - i.1) * (2 * τ * inner ℝ
                    (langMap gH₁ y τ (traceXAt n i.1 st) - langMap gH₁ y τ (coupledY P f m_f y A n i.1 (lt_of_lt_of_le i.2 hmn).le st))
                    (samplerResVec P f m_f A (traceXAt n i.1 st) (st.2.2.2.2 ⟨i.1, lt_of_lt_of_le i.2 hmn⟩).2 -
                      samplerResMean P f m_f A (traceXAt n i.1 st))) else 0 := by
              rw [Finset.mul_sum]
              have hterm_j : 2 * τ * inner ℝ vj (ej - μj) =
                  ∑ i : Fin m, if i.1 = j then (1 - τ) ^ (j - i.1) * (2 * τ * inner ℝ
                    (langMap gH₁ y τ (traceXAt n i.1 st) - langMap gH₁ y τ (coupledY P f m_f y A n i.1 (lt_of_lt_of_le i.2 hmn).le st))
                    (samplerResVec P f m_f A (traceXAt n i.1 st) (st.2.2.2.2 ⟨i.1, lt_of_lt_of_le i.2 hmn⟩).2 -
                      samplerResMean P f m_f A (traceXAt n i.1 st))) else 0 := by
                rw [Finset.sum_eq_single (⟨j, hjm⟩ : Fin m)]
                · simp [xj, yj, vj, ej, μj]
                · intro i _ hne; have : i.1 ≠ j := fun h => hne (Fin.ext h); simp [this]
                · intro h; exact absurd (Finset.mem_univ _) h
              rw [hterm_j, ← Finset.sum_add_distrib]
              refine Finset.sum_congr rfl fun i _ => ?_
              by_cases hij : i.1 < j
              · have hij1 : i.1 < j + 1 := by omega
                have hne : i.1 ≠ j := by omega
                have hexp : j - i.1 = (j - 1 - i.1) + 1 := by omega
                simp only [hij, hij1, hne, ↓reduceIte, add_zero]
                rw [hexp, pow_succ']; ring
              · by_cases heq : i.1 = j
                · simp [heq]
                · have hnot1 : ¬(i.1 < j + 1) := by omega
                  simp [hij, heq, hnot1]
            have hj1_sub : j + 1 - 1 = j := Nat.add_sub_cancel j 1
            simp_rw [hj1_sub]
            linarith only [hstep_sq, hmul_ih, hsum_det, hsum_mart]
      have hfinal := hsq_unroll m le_rfl
      -- Geometric bound on deterministic sum `≤ cDet / τ ≤ rStar^2 / 2`:
      have hdet_sum : ∑ i ∈ Finset.range m, (1 - τ) ^ (m - 1 - i) * cDet ≤ rStar ^ 2 / 2 := by
        have hcDet_nn : 0 ≤ cDet := by dsimp [cDet]; positivity
        have hgeom1 : ∑ i ∈ Finset.range m, (1 - τ) ^ (m - 1 - i) ≤ τ⁻¹ := by
          rw [← Fin.sum_univ_eq_sum_range (fun i => (1 - τ) ^ (m - 1 - i)) m]
          have hrev := Fintype.sum_equiv (Fin.revPerm (n := m))
            (fun i : Fin m => (1 - τ) ^ (m - 1 - i.1))
            (fun j : Fin m => (1 - τ) ^ j.1)
            (fun i => by congr 1; simp [Fin.revPerm, Fin.rev]; omega)
          rw [hrev, Fin.sum_univ_eq_sum_range (fun j => (1 - τ) ^ j) m, geom_sum_eq (by linarith : 1 - τ ≠ 1)]
          have hneg : ((1 - τ) ^ m - 1) / ((1 - τ) - 1) = (1 - (1 - τ) ^ m) / τ := by
            rw [← neg_div_neg_eq]; ring_nf
          rw [hneg]
          calc (1 - (1 - τ) ^ m) / τ ≤ 1 / τ := div_le_div_of_nonneg_right (by linarith [pow_nonneg h1τ m]) hτ0.le
            _ = τ⁻¹ := one_div τ
        rw [← Finset.sum_mul]
        calc (∑ i ∈ Finset.range m, (1 - τ) ^ (m - 1 - i)) * cDet
            ≤ τ⁻¹ * cDet := mul_le_mul_of_nonneg_right hgeom1 hcDet_nn
          _ = cDet / τ := by rw [div_eq_inv_mul]
          _ ≤ rStar ^ 2 / 2 := hcDet_le
      -- Second sum equals `Φ m st` because `aliveAt (m - 1) st` implies `aliveAt i.1 st` for ALL `i : Fin m`:
      have hmart_eq : (∑ i : Fin m, if i.1 < m then
            (1 - τ) ^ (m - 1 - i.1) * (2 * τ * inner ℝ
              (langMap gH₁ y τ (traceXAt n i.1 st) - langMap gH₁ y τ (coupledY P f m_f y A n i.1 (lt_of_lt_of_le i.2 hmn).le st))
              (samplerResVec P f m_f A (traceXAt n i.1 st) (st.2.2.2.2 ⟨i.1, lt_of_lt_of_le i.2 hmn⟩).2 -
                samplerResMean P f m_f A (traceXAt n i.1 st))) else 0) = Φ m st := by
        dsimp only [Φ]
        refine Finset.sum_congr rfl fun i _ => ?_
        have hi : i.1 < m := i.2
        have ha_i : aliveAt i.1 (lt_of_lt_of_le hi hmn).le st := fun r => halive ⟨r.1, by have := r.2; omega⟩
        simp only [hi, ↓reduceIte, term, ha_i]
      have hsq_gt : rStar ^ 2 < ‖traceXAt n m st - coupledY P f m_f y A n m hmn st‖ ^ 2 :=
        sq_lt_sq' (by linarith [norm_nonneg (traceXAt n m st - coupledY P f m_f y A n m hmn st)]) hgt
      rw [hΦ0, sub_zero]
      linarith only [hfinal, hdet_sum, hmart_eq, hsq_gt]
    -- Step 1: Transfer first-exit event probability from `iterKernel n` (`samplerTraceKernel`) to `iterKernel m`!
    let Em : Set (SamplerTrace d n) :=
      {st | aliveAt (m - 1) (by omega) st ∧ rStar < ‖traceXAt n m st - coupledY P f m_f y A n m hmn st‖}
    have hEm_meas : MeasurableSet Em :=
      (hAlive_meas (m - 1) (by omega)).inter
        (measurableSet_lt measurable_const (((measurable_traceXAt n m).sub (measurable_coupledY P hf hObj n m hmn)).norm))
    have hEm_inv : ∀ k, m ≤ k → k < n → ∀ st ∈ S k, ∀ τ₂,
        (samplerStepKernel P n).output st τ₂ ∈ Em ↔ st ∈ Em := fun k hmk hkn st hst τ₂ => by
      have ⟨hX_p, _, hY_p, hA_p⟩ := hprefix_pres k hkn st hst τ₂
      change (aliveAt (m - 1) (by omega) ((samplerStepKernel P n).output st τ₂) ∧
          rStar < ‖traceXAt n m ((samplerStepKernel P n).output st τ₂) -
            coupledY P f m_f y A n m hmn ((samplerStepKernel P n).output st τ₂)‖) ↔
        (aliveAt (m - 1) (by omega) st ∧ rStar < ‖traceXAt n m st - coupledY P f m_f y A n m hmn st‖)
      rw [hA_p (m - 1) (by omega), hX_p m hmk, hY_p m hmk]
    have hprob_eq := iterKernel_prob_prefix_invariant (samplerStepKernel P n) hf S hS_pres hmn hEm_meas hEm_inv s₀ hS0
    -- Step 2: On `iterKernel m`, `Em` is contained in `{σ | rStar^2 / 2 ≤ Φ m (output s₀ σ) - Φ 0 s₀}`!
    have hsub_m : {σ : Transcript d (gradEstBudget P * m) | (iterKernel (samplerStepKernel P n) m).output s₀ σ ∈ Em} ⊆
        {σ | rStar ^ 2 / 2 ≤ Φ m ((iterKernel (samplerStepKernel P n) m).output s₀ σ) - Φ 0 s₀} := fun σ hσ => by
      have hst : (iterKernel (samplerStepKernel P n) m).output s₀ σ ∈ S m :=
        iterKernel_preserves_indexed (samplerStepKernel P n) S hS_pres m s₀ hS0 σ
      exact hdet_imp _ hst hσ.1 hσ.2
    change ((canMeasure ((iterKernel (samplerStepKernel P n) n).toBM s₀) f)
      {σ | (iterKernel (samplerStepKernel P n) n).output s₀ σ ∈ Em}).toReal ≤ _
    rw [hprob_eq]
    have : IsProbabilityMeasure (canMeasure ((iterKernel (samplerStepKernel P n) m).toBM s₀) f) :=
      isProbabilityMeasure_canMeasure _ hf
    exact le_trans (ENNReal.toReal_mono (measure_ne_top _ _) (measure_mono hsub_m)) htail_m
  -- Union bound over first exit step `m ∈ Finset.Icc 1 n`!
  classical
  have hsub_union : {σ : Transcript d (gradEstBudget P * n) |
      rStar < ‖((samplerTraceKernel P).output s₀ σ).2.1 -
        coupledY P f m_f y A n n le_rfl ((samplerTraceKernel P).output s₀ σ)‖} ⊆
      ⋃ m ∈ Finset.Icc 1 n,
        {σ | ∃ (hmn : m ≤ n), aliveAt (m - 1) (by omega) ((samplerTraceKernel P).output s₀ σ) ∧
          rStar < ‖traceXAt n m ((samplerTraceKernel P).output s₀ σ) -
            coupledY P f m_f y A n m hmn ((samplerTraceKernel P).output s₀ σ)‖} := by
    intro σ hσ
    set st := (samplerTraceKernel P).output s₀ σ
    have hinv := iterKernel_sampler_inv P n (m_f, A, y) n le_rfl σ
    have hXn : traceXAt n n st = st.2.1 := by unfold traceXAt; simp
    have hex : ∃ j : ℕ, ∃ hj : j ≤ n, rStar < ‖traceXAt n j st - coupledY P f m_f y A n j hj st‖ :=
      ⟨n, le_rfl, by simpa [hXn] using hσ⟩
    set m := Nat.find hex
    have hm_spec := Nat.find_spec hex
    obtain ⟨hmn, hm_gt⟩ := hm_spec
    have hm_ne0 : m ≠ 0 := by
      intro hm0
      have h0x : traceXAt n 0 st = y := by
        unfold traceXAt
        have hn0 : 0 < n := samplerSteps_pos P
        have hst_n : st.2.2.2.1 = n := hinv.2.1
        rw [dite_eq_left ⟨by omega, hn0⟩]
        exact hinv.2.2.2.2.2 hn0 hn0
      have h0y : coupledY P f m_f y A n 0 (Nat.zero_le n) st = y := rfl
      have hex0 : ∃ h0 : 0 ≤ n, rStar < ‖traceXAt n 0 st - coupledY P f m_f y A n 0 h0 st‖ := by
        rw [← hm0]; exact ⟨hmn, hm_gt⟩
      obtain ⟨_, hgt0⟩ := hex0
      rw [h0x, h0y, sub_self, norm_zero] at hgt0
      linarith
    have hm_mem : m ∈ Finset.Icc 1 n := Finset.mem_Icc.mpr ⟨by omega, hmn⟩
    refine Set.mem_biUnion hm_mem ⟨hmn, fun r => ?_, hm_gt⟩
    have hr_lt : r.1 < m := by have := r.2; omega
    have hmin := Nat.find_min hex hr_lt
    push Not at hmin
    exact hmin (le_trans (Nat.le_of_lt_succ r.2) (by omega))
  let μn := canMeasure ((samplerTraceKernel P).toBM s₀) f
  have : IsProbabilityMeasure μn := isProbabilityMeasure_canMeasure _ hf
  have hle_sum : (μn {σ | rStar < ‖((samplerTraceKernel P).output s₀ σ).2.1 -
      coupledY P f m_f y A n n le_rfl ((samplerTraceKernel P).output s₀ σ)‖}).toReal ≤
      ∑ m ∈ Finset.Icc 1 n, (μn {σ | ∃ (hmn : m ≤ n),
        aliveAt (m - 1) (by omega) ((samplerTraceKernel P).output s₀ σ) ∧
        rStar < ‖traceXAt n m ((samplerTraceKernel P).output s₀ σ) -
          coupledY P f m_f y A n m hmn ((samplerTraceKernel P).output s₀ σ)‖}).toReal := by
    have h1 := measure_mono (μ := μn) hsub_union
    have h2 := measure_biUnion_finset_le (μ := μn) (Finset.Icc 1 n)
      (fun m => {σ | ∃ (hmn : m ≤ n),
        aliveAt (m - 1) (by omega) ((samplerTraceKernel P).output s₀ σ) ∧
        rStar < ‖traceXAt n m ((samplerTraceKernel P).output s₀ σ) -
          coupledY P f m_f y A n m hmn ((samplerTraceKernel P).output s₀ σ)‖})
    have hfin : ∑ m ∈ Finset.Icc 1 n, μn {σ | ∃ (hmn : m ≤ n),
        aliveAt (m - 1) (by omega) ((samplerTraceKernel P).output s₀ σ) ∧
        rStar < ‖traceXAt n m ((samplerTraceKernel P).output s₀ σ) -
          coupledY P f m_f y A n m hmn ((samplerTraceKernel P).output s₀ σ)‖} ≠ ⊤ :=
      (ENNReal.sum_lt_top.mpr fun m _ => measure_lt_top _ _).ne
    have h3 := ENNReal.toReal_mono hfin (le_trans h1 h2)
    rwa [ENNReal.toReal_sum (fun m _ => measure_ne_top _ _)] at h3
  refine le_trans hle_sum ?_
  calc ∑ m ∈ Finset.Icc 1 n, (μn {σ | ∃ (hmn : m ≤ n),
        aliveAt (m - 1) (by omega) ((samplerTraceKernel P).output s₀ σ) ∧
        rStar < ‖traceXAt n m ((samplerTraceKernel P).output s₀ σ) -
          coupledY P f m_f y A n m hmn ((samplerTraceKernel P).output s₀ σ)‖}).toReal
      ≤ ∑ _m ∈ Finset.Icc 1 n, Real.exp (-P.L ^ 4 / 1024) := by
        refine Finset.sum_le_sum fun m hm => ?_
        have ⟨hm1, hmn⟩ := Finset.mem_Icc.mp hm
        have hset : {σ : Transcript d (gradEstBudget P * n) | ∃ (hmn' : m ≤ n),
            aliveAt (m - 1) (by omega) ((samplerTraceKernel P).output s₀ σ) ∧
            rStar < ‖traceXAt n m ((samplerTraceKernel P).output s₀ σ) -
              coupledY P f m_f y A n m hmn' ((samplerTraceKernel P).output s₀ σ)‖} =
            {σ | aliveAt (m - 1) (by omega) ((samplerTraceKernel P).output s₀ σ) ∧
              rStar < ‖traceXAt n m ((samplerTraceKernel P).output s₀ σ) -
                coupledY P f m_f y A n m hmn ((samplerTraceKernel P).output s₀ σ)‖} := by
          ext σ; constructor
          · rintro ⟨_, ha, hg⟩; exact ⟨ha, hg⟩
          · intro ⟨ha, hg⟩; exact ⟨hmn, ha, hg⟩
        have hfp := hfirst_exit_prob m hm1 hmn
        rwa [← hset] at hfp
    _ = (n : ℝ) * Real.exp (-P.L ^ 4 / 1024) := by
        rw [Finset.sum_const, Nat.card_Icc, Nat.add_sub_cancel, nsmul_eq_mul]

/-- Helper: `log(d / G) ≤ L` and `P.L ^ k ≤ exp(P.L)` elementary scale inequalities for `L ≥ 500000`. -/
lemma stageL_exp_dom (P : StageParams d) (hL500 : 500000 ≤ P.L) :
    (d : ℝ) / P.G ≤ Real.exp P.L ∧
    (d : ℝ) ≤ Real.exp P.L ∧
    P.L ^ 202 ≤ Real.exp P.L ∧
    (2 * 10 ^ 6 : ℝ) ≤ Real.exp P.L := by
  have hd0 : (0 : ℝ) < d := Nat.cast_pos.mpr (by have := P.hd; omega)
  have hG0 := P.hG0; have hG1 := P.hG1
  have hlog_dG : Real.log ((d : ℝ) / P.G) ≤ P.L := by
    have h1 : (d : ℝ) / P.G ≤ Real.exp 1 * (d : ℝ) / P.G := by
      have he : (1 : ℝ) ≤ Real.exp 1 := Real.one_le_exp zero_le_one
      rw [div_le_div_iff_of_pos_right hG0]; nlinarith
    have h2 : Real.log ((d : ℝ) / P.G) ≤ Real.log (Real.exp 1 * (d : ℝ) / P.G) :=
      Real.log_le_log (by positivity) h1
    have h3 : Real.log (Real.exp 1 * (d : ℝ) / P.G) ≤ P.L := by
      unfold StageParams.L stageL
      have hlog1 := log_ed_div_G_ge_one P.hd hG0 hG1
      nlinarith [P.hC0]
    linarith
  have hdG_exp : (d : ℝ) / P.G ≤ Real.exp P.L := by
    calc (d : ℝ) / P.G = Real.exp (Real.log ((d : ℝ) / P.G)) := (Real.exp_log (by positivity)).symm
      _ ≤ Real.exp P.L := Real.exp_le_exp.mpr hlog_dG
  have hd_exp : (d : ℝ) ≤ Real.exp P.L := by
    have : (d : ℝ) ≤ (d : ℝ) / P.G := by rw [le_div_iff₀ hG0]; nlinarith
    linarith
  have hlogL : Real.log P.L ≤ P.L / 250 := by
    have h1 : P.L / 1000 ≤ Real.exp (P.L / 1000) := by linarith [Real.add_one_le_exp (P.L / 1000)]
    have h2 : Real.log (P.L / 1000) ≤ P.L / 1000 := (Real.log_le_iff_le_exp (by positivity)).mpr h1
    rw [Real.log_div P.L_pos.ne' (by norm_num)] at h2
    have hlog1000 : Real.log 1000 ≤ 1000 := by linarith [Real.log_le_sub_one_of_pos (by norm_num : (0 : ℝ) < 1000)]
    linarith
  have hL202 : P.L ^ 202 ≤ Real.exp P.L := by
    have heq : P.L ^ 202 = Real.exp (((202 : ℕ) : ℝ) * Real.log P.L) := by
      rw [Real.exp_nat_mul, Real.exp_log P.L_pos]
    rw [heq]; exact Real.exp_le_exp.mpr (by push_cast; linarith)
  have h2e6 : (2 * 10 ^ 6 : ℝ) ≤ Real.exp P.L := by
    have hsq : P.L ^ 2 / 2 ≤ Real.exp P.L := by
      have h := Real.sum_le_exp_of_nonneg P.L_pos.le 3
      simp [Finset.sum_range_succ, Nat.factorial] at h
      nlinarith [P.L_pos]
    nlinarith
  exact ⟨hdG_exp, hd_exp, hL202, h2e6⟩

/-- Deterministic Langevin mean bias `‖langMean - gibbsMean‖ ≤ 2 / (√d L^48)`. -/
private lemma sampler_langMean_bias_le (P : StageParams d) (hL500 : 500000 ≤ P.L)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} {m_f y : EuclideanSpace ℝ (Fin d)}
    {A : Matrix (Fin d) (Fin d) ℝ}
    (hObj : SmoothConvexObj (cutoffH1 P f m_f A) (cutoffH1Grad P f m_f A)
      (20 * fineA P * P.L / P.G) (500 * fineA P ^ 2 * P.L ^ 10 / P.G)) :
    ‖langMean (cutoffH1Grad P f m_f A) y (potTheta P) (samplerTau P) (samplerSteps P) y -
      gibbsMean (cutoffH1 P f m_f A) (potTheta P) y‖ ≤ 2 / (Real.sqrt (d : ℝ) * P.L ^ 48) := by
  let n := samplerSteps P
  let θ := potTheta P
  let τ := samplerTau P
  have hd0 : (0 : ℝ) < d := Nat.cast_pos.mpr (by have := P.hd; omega)
  have hd1 : (1 : ℝ) ≤ d := Nat.one_le_cast.mpr P.hd
  have hsqd0 : 0 < Real.sqrt (d : ℝ) := Real.sqrt_pos.mpr hd0
  have hL0 : 0 < P.L := P.L_pos
  have hL1 : 1 ≤ P.L := P.L_ge_one
  have hG0 : 0 < P.G := P.hG0
  have hA0 : 0 < fineA P := fineA_pos P
  have hθ0 : 0 < θ := potTheta_pos P
  have hτ0 : 0 < τ := samplerTau_pos P
  have ⟨hτM_bd, hτM⟩ := samplerTau_mul_M_le P hL500
  have hbias := norm_langMean_sub_gibbsMean_le hObj hθ0 hτ0 hτM y n
  have ⟨hdG_exp, hd_exp, hL202, _⟩ := stageL_exp_dom P hL500
  have h1_le : (1 - τ) ^ n * (20 * fineA P * P.L / P.G + Real.sqrt (2 * θ * (d : ℝ))) ≤
      1 / (Real.sqrt (d : ℝ) * P.L ^ 48) := by
    have hτ4 : τ ≤ 1 / 4 := by
      have hM1 : (1 : ℝ) ≤ 1 + 500 * fineA P ^ 2 * P.L ^ 10 / P.G := by
        have : 0 ≤ 500 * fineA P ^ 2 * P.L ^ 10 / P.G := by positivity
        linarith
      nlinarith
    have h1τ : (1 - τ) ^ n ≤ Real.exp (-P.L ^ 2) := by
      have h1 : 1 - τ ≤ Real.exp (-τ) := by linarith [Real.add_one_le_exp (-τ)]
      calc (1 - τ) ^ n ≤ (Real.exp (-τ)) ^ n := pow_le_pow_left₀ (by linarith) h1 n
        _ = Real.exp (-((n : ℝ) * τ)) := by rw [← Real.exp_nat_mul]; congr 1; ring
        _ ≤ Real.exp (-P.L ^ 2) := Real.exp_le_exp.mpr (by linarith [samplerSteps_mul_tau_ge P])
    have hA_le : fineA P ≤ 1000 * (d : ℝ) := fineA_le_1000_d P
    have hsq2θd : Real.sqrt (2 * θ * (d : ℝ)) ≤ 2 := by
      have h1 : 2 * θ * (d : ℝ) ≤ 4 := by
        dsimp [θ]; unfold potTheta
        have hL100 : (1 : ℝ) ≤ P.L ^ 100 := one_le_pow₀ hL1
        have heq : 2 * (1 / ((d : ℝ) * P.L ^ 100)) * (d : ℝ) = 2 / P.L ^ 100 := by field_simp [hd0.ne']
        rw [heq]; rw [div_le_iff₀ (by positivity)]; linarith
      exact Real.sqrt_le_iff.mpr ⟨by norm_num, by linarith⟩
    have hL1_le : 20 * fineA P * P.L / P.G + Real.sqrt (2 * θ * (d : ℝ)) ≤ 20002 * ((d : ℝ) / P.G) * P.L := by
      have h1 : 20 * fineA P * P.L / P.G ≤ 20000 * ((d : ℝ) / P.G) * P.L := by
        have := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hA_le (by norm_num : (0 : ℝ) ≤ 20)) hL0.le
        have h2 := div_le_div_of_nonneg_right this P.hG0.le
        linarith [show 20 * (1000 * (d : ℝ)) * P.L / P.G = 20000 * ((d : ℝ) / P.G) * P.L by ring]
      have hdG1 : 1 ≤ (d : ℝ) / P.G := by rw [one_le_div P.hG0]; linarith [P.hG1]
      nlinarith [h1, hsq2θd, hdG1, hL1]
    have hprod_le : Real.sqrt (d : ℝ) * P.L ^ 48 * (20002 * ((d : ℝ) / P.G) * P.L) * Real.exp (-P.L ^ 2) ≤ 1 := by
      have hsqd_d : Real.sqrt (d : ℝ) ≤ (d : ℝ) := Real.sqrt_le_iff.mpr ⟨by positivity, by nlinarith⟩
      have hL49 : P.L ^ 49 ≤ P.L ^ 202 := pow_le_pow_right₀ hL1 (by norm_num)
      have h20002 : (20002 : ℝ) ≤ Real.exp P.L := by linarith [Real.add_one_le_exp P.L]
      have hrew : Real.sqrt (d : ℝ) * P.L ^ 48 * (20002 * ((d : ℝ) / P.G) * P.L) =
          20002 * Real.sqrt (d : ℝ) * ((d : ℝ) / P.G) * P.L ^ 49 := by ring
      rw [hrew]
      calc 20002 * Real.sqrt (d : ℝ) * ((d : ℝ) / P.G) * P.L ^ 49 * Real.exp (-P.L ^ 2)
          ≤ Real.exp P.L * Real.exp P.L * Real.exp P.L * Real.exp P.L * Real.exp (-P.L ^ 2) := by
            have h12 : 20002 * Real.sqrt (d : ℝ) ≤ Real.exp P.L * Real.exp P.L :=
              mul_le_mul h20002 (le_trans hsqd_d hd_exp) (Real.sqrt_nonneg _) (Real.exp_pos _).le
            have h123 : 20002 * Real.sqrt (d : ℝ) * ((d : ℝ) / P.G) ≤ Real.exp P.L * Real.exp P.L * Real.exp P.L :=
              mul_le_mul h12 hdG_exp (by positivity) (by positivity)
            have h1234 : 20002 * Real.sqrt (d : ℝ) * ((d : ℝ) / P.G) * P.L ^ 49 ≤
                Real.exp P.L * Real.exp P.L * Real.exp P.L * Real.exp P.L :=
              mul_le_mul h123 (le_trans hL49 hL202) (by positivity) (by positivity)
            exact mul_le_mul_of_nonneg_right h1234 (Real.exp_pos _).le
        _ = Real.exp (4 * P.L - P.L ^ 2) := by
            rw [← Real.exp_add, ← Real.exp_add, ← Real.exp_add, ← Real.exp_add]; congr 1; ring
        _ ≤ Real.exp 0 := Real.exp_le_exp.mpr (by nlinarith)
        _ = 1 := Real.exp_zero
    rw [le_div_iff₀ (by positivity)]
    have h12 : (1 - τ) ^ n * (20 * fineA P * P.L / P.G + Real.sqrt (2 * θ * (d : ℝ))) ≤
        Real.exp (-P.L ^ 2) * (20002 * ((d : ℝ) / P.G) * P.L) :=
      mul_le_mul h1τ hL1_le (by positivity) (Real.exp_pos _).le
    calc _ ≤ (Real.exp (-P.L ^ 2) * (20002 * ((d : ℝ) / P.G) * P.L)) * (Real.sqrt (d : ℝ) * P.L ^ 48) :=
          mul_le_mul_of_nonneg_right h12 (by positivity)
      _ = Real.sqrt (d : ℝ) * P.L ^ 48 * (20002 * ((d : ℝ) / P.G) * P.L) * Real.exp (-P.L ^ 2) := by ring
      _ ≤ 1 := hprod_le
  have h2_le : 12 * Real.sqrt (τ * (1 + 500 * fineA P ^ 2 * P.L ^ 10 / P.G) * θ * (d : ℝ)) ≤
      1 / (Real.sqrt (d : ℝ) * P.L ^ 48) := by
    have hinside : τ * (1 + 500 * fineA P ^ 2 * P.L ^ 10 / P.G) * θ * (d : ℝ) ≤
        1002 / ((d : ℝ) * P.L ^ 290) := by
      have hθd : θ * (d : ℝ) = 1 / P.L ^ 100 := by dsimp [θ]; unfold potTheta; field_simp [hd0.ne']
      rw [mul_assoc, hθd]
      calc τ * (1 + 500 * fineA P ^ 2 * P.L ^ 10 / P.G) * (1 / P.L ^ 100)
          ≤ (1002 / ((d : ℝ) * P.L ^ 190)) * (1 / P.L ^ 100) :=
            mul_le_mul_of_nonneg_right hτM_bd (by positivity)
        _ = 1002 / ((d : ℝ) * P.L ^ 290) := by ring
    have hsq : Real.sqrt (τ * (1 + 500 * fineA P ^ 2 * P.L ^ 10 / P.G) * θ * (d : ℝ)) ≤
        Real.sqrt 1002 / (Real.sqrt (d : ℝ) * P.L ^ 145) := by
      calc _ ≤ Real.sqrt (1002 / ((d : ℝ) * P.L ^ 290)) := Real.sqrt_le_sqrt hinside
        _ = Real.sqrt 1002 / (Real.sqrt (d : ℝ) * P.L ^ 145) := by
            rw [Real.sqrt_div (by norm_num), Real.sqrt_mul hd0.le,
              show P.L ^ 290 = (P.L ^ 145) ^ 2 by ring, Real.sqrt_sq (pow_nonneg hL0.le 145)]
    have h12 : 12 * Real.sqrt 1002 ≤ P.L ^ 97 := by
      have h32 : Real.sqrt 1002 ≤ 32 := Real.sqrt_le_iff.mpr ⟨by norm_num, by norm_num⟩
      have hL97 : 500000 ≤ P.L ^ 97 := le_trans hL500 (le_self_pow₀ hL1 (by norm_num))
      linarith
    calc 12 * Real.sqrt (τ * (1 + 500 * fineA P ^ 2 * P.L ^ 10 / P.G) * θ * (d : ℝ))
        ≤ 12 * (Real.sqrt 1002 / (Real.sqrt (d : ℝ) * P.L ^ 145)) := mul_le_mul_of_nonneg_left hsq (by norm_num)
      _ = (12 * Real.sqrt 1002) / (Real.sqrt (d : ℝ) * P.L ^ 145) := by ring
      _ ≤ P.L ^ 97 / (Real.sqrt (d : ℝ) * P.L ^ 145) := div_le_div_of_nonneg_right h12 (by positivity)
      _ = 1 / (Real.sqrt (d : ℝ) * P.L ^ 48) := by field_simp [hsqd0.ne', hL0.ne']
  calc _ ≤ _ := hbias
    _ ≤ 1 / (Real.sqrt (d : ℝ) * P.L ^ 48) + 1 / (Real.sqrt (d : ℝ) * P.L ^ 48) := add_le_add h1_le h2_le
    _ = 2 / (Real.sqrt (d : ℝ) * P.L ^ 48) := by ring

/-- Force concentration (`eq:force`, `main.tex` lines 1545–1553):
with probability `≥ 1 - exp(-L)`, `err = a_y - g_y` satisfies `‖err‖ ≤ 1`,
`K * |⟨u_dir, err⟩| ≤ 10⁻¹³`, and `sup_{v ∈ S₀} |⟨err, v⟩| ≤ 10⁻¹³`. -/
private theorem samplerKernel_force_spec (P : StageParams d) (hL500 : 500000 ≤ P.L)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    {m_f y : EuclideanSpace ℝ (Fin d)} {A : Matrix (Fin d) (Fin d) ℝ}
    (hObj : SmoothConvexObj (cutoffH1 P f m_f A) (cutoffH1Grad P f m_f A)
      (20 * fineA P * P.L / P.G) (500 * fineA P ^ 2 * P.L ^ 10 / P.G))
    (hge : ∀ z : EuclideanSpace ℝ (Fin d),
      let a : GradIn d := (m_f, A, z)
      let μ := canMeasure ((gradEstKernel P).toBM a) f
      let out := (gradEstKernel P).output a
      let Z₀ := fun τ => coupledGauss P f a (out τ).2.1 (out τ).2.2
      μ.map Z₀ = stdGauss d ∧
      (∀ τ, ‖(out τ).1 - cutoffH1Grad P f m_f A z - gradBg P • Z₀ τ‖ ≤ 3 * gradBg P) ∧
      ‖(∫ τ, (out τ).1 ∂μ) - cutoffH1Grad P f m_f A z‖ ≤ Real.exp (-P.L ^ 2 / 32))
    {S₀ : Set (EuclideanSpace ℝ (Fin d))}
    (h0S : (0 : EuclideanSpace ℝ (Fin d)) ∈ S₀)
    (hS₀_bd : ∀ v ∈ S₀, ‖v‖ ≤ (P.K : ℝ))
    (hS₀_w : gaussWidth S₀ ≤ Real.sqrt (d : ℝ) * P.L ^ 10)
    {u_dir : EuclideanSpace ℝ (Fin d)} (hu_dir : ‖u_dir‖ ≤ 1) :
    let a : GradIn d := (m_f, A, y)
    let μ := canMeasure ((samplerKernel P).toBM a) f
    let g_y := gibbsMean (cutoffH1 P f m_f A) (potTheta P) y - y
    let err : Transcript d (samplerBudget P) → EuclideanSpace ℝ (Fin d) :=
      fun τ => (samplerKernel P).output a τ - g_y
    (μ {τ | ¬(‖err τ‖ ≤ 1 ∧ (P.K : ℝ) * |inner ℝ u_dir (err τ)| ≤ (10 : ℝ) ^ (-13 : ℤ) ∧
        symmSuppFunc S₀ (err τ) ≤ (10 : ℝ) ^ (-13 : ℤ))}).toReal ≤ Real.exp (-P.L) := by
  intro a μ g_y err
  let n := samplerSteps P
  let s₀ := samplerInit n a
  let gH₁ := cutoffH1Grad P f m_f A
  let θ := potTheta P
  let τ := samplerTau P
  let rStar := samplerErrRad P
  have hd0 : (0 : ℝ) < d := Nat.cast_pos.mpr (by have := P.hd; omega)
  have hd1 : (1 : ℝ) ≤ d := Nat.one_le_cast.mpr P.hd
  have hsqd0 : 0 < Real.sqrt (d : ℝ) := Real.sqrt_pos.mpr hd0
  have hsqd1 : 1 ≤ Real.sqrt (d : ℝ) := Real.one_le_sqrt.mpr hd1
  have hL0 : 0 < P.L := P.L_pos
  have hL1 : 1 ≤ P.L := P.L_ge_one
  have hG0 : 0 < P.G := P.hG0
  have hθ0 : 0 < θ := potTheta_pos P
  have hτ0 : 0 < τ := samplerTau_pos P
  have ⟨_, hτM⟩ := samplerTau_mul_M_le P hL500
  have hK_pos : 0 < (P.K : ℝ) := by
    have : 0 < P.K := by
      unfold StageParams.K StageParams.D StageParams.R
      exact Nat.ceil_pos.mpr (div_pos (mul_pos hd0 (pow_pos hL0 6)) hsqd0)
    exact Nat.cast_pos.mpr this
  have hK_le : (P.K : ℝ) ≤ 2 * Real.sqrt (d : ℝ) * P.L ^ 6 := stageK_le_two_sqrt_d_L6 P
  have hsqθ_eq : Real.sqrt θ = 1 / (Real.sqrt (d : ℝ) * P.L ^ 50) := by
    dsimp [θ]; unfold potTheta
    rw [Real.sqrt_div zero_le_one, Real.sqrt_one, Real.sqrt_mul hd0.le,
      show P.L ^ 100 = (P.L ^ 50) ^ 2 by ring, Real.sqrt_sq (pow_nonneg hL0.le 50)]
  have hrStar_eq : rStar = 1 / (Real.sqrt (d : ℝ) * P.L ^ 48) := by
    dsimp [rStar]; unfold samplerErrRad; rw [hsqθ_eq]
    field_simp [hsqd0.ne', hL0.ne']
  have hμ_eq : μ = canMeasure ((samplerTraceKernel P).toBM s₀) f := by
    dsimp [μ, samplerKernel, s₀]; rw [HaltingKernel.toBM_mapOut, HaltingKernel.toBM_comapIn]
  have herr_eq : ∀ σ, err σ = ((samplerTraceKernel P).output s₀ σ).2.1 - gibbsMean (cutoffH1 P f m_f A) θ y := fun σ => by
    dsimp [err, samplerKernel, g_y, s₀]; rw [HaltingKernel.output_mapOut, HaltingKernel.output_comapIn]
    have hinv1 : ((samplerTraceKernel P).output s₀ σ).1 = a := (iterKernel_sampler_inv P n a n le_rfl σ).1
    change ((samplerTraceKernel P).output s₀ σ).2.1 - ((samplerTraceKernel P).output s₀ σ).1.2.2 -
      (gibbsMean (cutoffH1 P f m_f A) θ y - y) = _
    rw [hinv1]; abel
  set e₃ := langMean gH₁ y θ τ n y - gibbsMean (cutoffH1 P f m_f A) θ y
  have he₃_le : ‖e₃‖ ≤ 2 / (Real.sqrt (d : ℝ) * P.L ^ 48) := sampler_langMean_bias_le P hL500 hObj
  -- Define the 4 bad events on transcripts `σ : Transcript d (samplerBudget P)`:
  let μn := canMeasure ((samplerTraceKernel P).toBM s₀) f
  have : IsProbabilityMeasure μn := isProbabilityMeasure_canMeasure _ hf
  let W_tr : Transcript d (samplerBudget P) → (Fin n → EuclideanSpace ℝ (Fin d)) :=
    fun σ => traceNoises P f n n le_rfl ((samplerTraceKernel P).output s₀ σ)
  let Y_tr : (Fin n → EuclideanSpace ℝ (Fin d)) → EuclideanSpace ℝ (Fin d) :=
    fun W => langChain gH₁ y θ τ n y W - langMean gH₁ y θ τ n y
  have hY_cont : Continuous Y_tr :=
    ((langChain_continuous hObj y θ τ n).comp (continuous_const.prodMk continuous_id)).sub continuous_const
  let B_coup : Set (Transcript d (samplerBudget P)) :=
    {σ | rStar < ‖((samplerTraceKernel P).output s₀ σ).2.1 -
      coupledY P f m_f y A n n le_rfl ((samplerTraceKernel P).output s₀ σ)‖}
  let E_norm : Set (Fin n → EuclideanSpace ℝ (Fin d)) :=
    {W | 4 * Real.sqrt (2 * θ) * Real.sqrt (d : ℝ) + 8 * Real.sqrt θ * P.L ≤ ‖Y_tr W‖}
  let E_dir : Set (Fin n → EuclideanSpace ℝ (Fin d)) :=
    {W | 4 * Real.sqrt (2 * θ) + 8 * Real.sqrt θ * P.L ≤ |inner ℝ u_dir (Y_tr W)|}
  let E_supp : Set (Fin n → EuclideanSpace ℝ (Fin d)) :=
    {W | 4 * Real.sqrt (2 * θ) * gaussWidth S₀ + 8 * Real.sqrt θ * (P.K : ℝ) * P.L ≤ symmSuppFunc S₀ (Y_tr W)}
  -- Pushforward probability helper for `W_tr`:
  have hW_prob : ∀ {E : Set (Fin n → EuclideanSpace ℝ (Fin d))}, MeasurableSet E →
      (μn {σ | W_tr σ ∈ E}).toReal = (gaussPi d n E).toReal := fun {E} hE => by
    let Φ : (Fin n → EuclideanSpace ℝ (Fin d)) → ℝ := E.indicator (fun _ => (1 : ℝ))
    have hΦ_m : Measurable Φ := measurable_const.indicator hE
    have hΦ_b : ∀ W, |Φ W| ≤ 1 := fun W => by by_cases h : W ∈ E <;> simp [Φ, h]
    have hlaw := samplerTrace_noises_law P hf (y := y) (fun z => (hge z).1) n n le_rfl hΦ_m hΦ_b
    have hpre : MeasurableSet {σ | W_tr σ ∈ E} :=
      ((measurable_traceNoises P hf n n le_rfl).comp ((samplerTraceKernel P).measurable_output_at s₀)) hE
    have hL : ∫ σ, Φ (W_tr σ) ∂μn = (μn {σ | W_tr σ ∈ E}).toReal := by
      have heq : (fun σ => Φ (W_tr σ)) = ({σ | W_tr σ ∈ E}).indicator (fun _ => (1 : ℝ)) := by
        funext σ; by_cases h : W_tr σ ∈ E <;> simp [Φ, h]
      rw [heq, integral_indicator_const _ hpre, smul_eq_mul, mul_one]; rfl
    have hR : ∫ W, Φ W ∂gaussPi d n = (gaussPi d n E).toReal := by
      rw [integral_indicator_const _ hE, smul_eq_mul, mul_one]; rfl
    rw [← hL, ← hR]; exact hlaw
  -- Tail bounds on each of the 4 bad sets:
  have hP_coup : (μn B_coup).toReal ≤ Real.exp (-P.L ^ 2) := by
    have h1 := samplerTrace_coupled_dist_tail P hL500 hf hObj hτM hge (y := y)
    have ⟨hdG_exp, _, hL202, h2e6⟩ := stageL_exp_dom P hL500
    have hn_le : (n : ℝ) ≤ Real.exp (5 * P.L) := by
      have hn_poly := samplerSteps_le_poly P
      have hcube : ((d : ℝ) / P.G) ^ 3 ≤ Real.exp (3 * P.L) := by
        calc ((d : ℝ) / P.G) ^ 3 ≤ (Real.exp P.L) ^ 3 := pow_le_pow_left₀ (by positivity) hdG_exp 3
          _ = Real.exp (3 * P.L) := by rw [← Real.exp_nat_mul]; norm_num
      calc (n : ℝ) ≤ (2 * 10 ^ 6) * ((d : ℝ) / P.G) ^ 3 * P.L ^ 202 := hn_poly
        _ ≤ Real.exp P.L * Real.exp (3 * P.L) * Real.exp P.L :=
            mul_le_mul (mul_le_mul h2e6 hcube (by positivity) (Real.exp_pos _).le) hL202 (by positivity) (by positivity)
        _ = Real.exp (5 * P.L) := by rw [← Real.exp_add, ← Real.exp_add]; congr 1; ring
    have hL4 : 5 * P.L - P.L ^ 4 / 1024 ≤ -P.L ^ 2 := by
      have h1 : P.L ^ 2 ≥ 25 * 10 ^ 10 := by nlinarith
      nlinarith [show P.L ^ 4 = P.L ^ 2 * P.L ^ 2 by ring]
    calc (μn B_coup).toReal ≤ (n : ℝ) * Real.exp (-P.L ^ 4 / 1024) := h1
      _ ≤ Real.exp (5 * P.L) * Real.exp (-P.L ^ 4 / 1024) := mul_le_mul_of_nonneg_right hn_le (Real.exp_pos _).le
      _ = Real.exp (5 * P.L - P.L ^ 4 / 1024) := by rw [← Real.exp_add]; ring_nf
      _ ≤ Real.exp (-P.L ^ 2) := Real.exp_le_exp.mpr hL4
  have hP_norm : (μn {σ | W_tr σ ∈ E_norm}).toReal ≤ Real.exp (-P.L ^ 2) := by
    have hEm : MeasurableSet E_norm := measurableSet_le measurable_const hY_cont.norm.measurable
    rw [hW_prob hEm]
    have ht := langChain_fluctuation_norm_tail hObj hθ0 hτ0 hτM y y n (u := 8 * Real.sqrt θ * P.L) (by positivity)
    have hexp : -(8 * Real.sqrt θ * P.L) ^ 2 / (64 * θ) = -P.L ^ 2 := by
      rw [mul_pow, mul_pow, Real.sq_sqrt hθ0.le]; field_simp [hθ0.ne']; ring
    rwa [hexp] at ht
  have hP_dir : (μn {σ | W_tr σ ∈ E_dir}).toReal ≤ Real.exp (-P.L ^ 2) := by
    have hEm : MeasurableSet E_dir :=
      measurableSet_le measurable_const (continuous_abs.comp ((innerSL ℝ u_dir).continuous.comp hY_cont)).measurable
    rw [hW_prob hEm]
    have ht := langChain_fluctuation_dir_tail hObj hθ0 hτ0 hτM y y n hu_dir (u := 8 * Real.sqrt θ * P.L) (by positivity)
    have hexp : -(8 * Real.sqrt θ * P.L) ^ 2 / (64 * θ) = -P.L ^ 2 := by
      rw [mul_pow, mul_pow, Real.sq_sqrt hθ0.le]; field_simp [hθ0.ne']; ring
    rwa [hexp] at ht
  have hP_supp : (μn {σ | W_tr σ ∈ E_supp}).toReal ≤ Real.exp (-P.L ^ 2) := by
    have hsymm_cont : Continuous (symmSuppFunc S₀) := by
      rw [Metric.continuous_iff]; intro x ε hε
      refine ⟨ε / ((P.K : ℝ) + 1), by positivity, fun v hv => ?_⟩
      rw [Real.dist_eq]; rw [dist_eq_norm] at hv
      calc |symmSuppFunc S₀ v - symmSuppFunc S₀ x| ≤ (P.K : ℝ) * ‖v - x‖ := symmSuppFunc_lipschitz ⟨0, h0S⟩ hS₀_bd v x
        _ < ((P.K : ℝ) + 1) * (ε / ((P.K : ℝ) + 1)) := by nlinarith [norm_nonneg (v - x)]
        _ = ε := mul_div_cancel₀ ε (by positivity)
    have hEm : MeasurableSet E_supp := measurableSet_le measurable_const (hsymm_cont.comp hY_cont).measurable
    rw [hW_prob hEm]
    have ht := langChain_fluctuation_supp_tail hObj hθ0 hτ0 hτM y y n hK_pos h0S hS₀_bd
      (u := 8 * Real.sqrt θ * (P.K : ℝ) * P.L) (by positivity)
    have hexp : -(8 * Real.sqrt θ * (P.K : ℝ) * P.L) ^ 2 / (64 * θ * (P.K : ℝ) ^ 2) = -P.L ^ 2 := by
      rw [mul_pow, mul_pow, mul_pow, Real.sq_sqrt hθ0.le]; field_simp [hθ0.ne', hK_pos.ne']; ring
    rwa [hexp] at ht
  -- Deterministic implication: outside `B_coup ∪ {W ∈ E_norm} ∪ {W ∈ E_dir} ∪ {W ∈ E_supp}`, ALL 3 inequalities of `eq:force` hold!
  have hsub_bad : {σ | ¬(‖err σ‖ ≤ 1 ∧ (P.K : ℝ) * |inner ℝ u_dir (err σ)| ≤ (10 : ℝ) ^ (-13 : ℤ) ∧
        symmSuppFunc S₀ (err σ) ≤ (10 : ℝ) ^ (-13 : ℤ))} ⊆
      B_coup ∪ ({σ | W_tr σ ∈ E_norm} ∪ ({σ | W_tr σ ∈ E_dir} ∪ {σ | W_tr σ ∈ E_supp})) := by
    intro σ hbad
    by_contra hnone
    simp only [Set.mem_union, not_or] at hnone
    rcases hnone with ⟨hnc, hnn, hnd, hns⟩
    apply hbad
    set e₁ := ((samplerTraceKernel P).output s₀ σ).2.1 - coupledY P f m_f y A n n le_rfl ((samplerTraceKernel P).output s₀ σ)
    set e₂ := Y_tr (W_tr σ)
    have herr_sp : err σ = e₂ + (e₁ + e₃) := by
      rw [herr_eq σ]; dsimp [e₁, e₂, e₃, Y_tr, W_tr, coupledY]; abel
    have he₁_le : ‖e₁‖ ≤ 1 / (Real.sqrt (d : ℝ) * P.L ^ 48) := by
      have : ¬(rStar < ‖e₁‖) := hnc
      rw [← hrStar_eq]; exact not_lt.mp this
    have he₁₃_le : ‖e₁ + e₃‖ ≤ 3 / (Real.sqrt (d : ℝ) * P.L ^ 48) := by
      calc ‖e₁ + e₃‖ ≤ ‖e₁‖ + ‖e₃‖ := norm_add_le _ _
        _ ≤ 1 / (Real.sqrt (d : ℝ) * P.L ^ 48) + 2 / (Real.sqrt (d : ℝ) * P.L ^ 48) := add_le_add he₁_le he₃_le
        _ = 3 / (Real.sqrt (d : ℝ) * P.L ^ 48) := by ring
    have hKe₁₃_le : (P.K : ℝ) * ‖e₁ + e₃‖ ≤ (10 : ℝ) ^ (-14 : ℤ) := by
      have hL42 : (6 : ℝ) * 10 ^ 14 ≤ P.L ^ 42 := by
        have h1 : (500000 : ℝ) ^ 3 ≤ P.L ^ 3 := pow_le_pow_left₀ (by norm_num) hL500 3
        have h2 : P.L ^ 3 ≤ P.L ^ 42 := pow_le_pow_right₀ hL1 (by norm_num)
        have h3 : (6 : ℝ) * 10 ^ 14 ≤ (500000 : ℝ) ^ 3 := by norm_num
        linarith only [h1, h2, h3]
      calc (P.K : ℝ) * ‖e₁ + e₃‖
          ≤ (2 * Real.sqrt (d : ℝ) * P.L ^ 6) * (3 / (Real.sqrt (d : ℝ) * P.L ^ 48)) :=
            mul_le_mul hK_le he₁₃_le (norm_nonneg _) (by positivity)
        _ = 6 / P.L ^ 42 := by field_simp [hsqd0.ne', hL0.ne']; ring
        _ ≤ 6 / (6 * 10 ^ 14) := div_le_div_of_nonneg_left (by norm_num) (by positivity) hL42
        _ = (10 : ℝ) ^ (-14 : ℤ) := by norm_num
    have hsq2_le : Real.sqrt 2 ≤ 2 := Real.sqrt_le_iff.mpr ⟨by norm_num, by norm_num⟩
    have hsq2θ_eq : Real.sqrt (2 * θ) = Real.sqrt 2 / (Real.sqrt (d : ℝ) * P.L ^ 50) := by
      rw [Real.sqrt_mul (by norm_num), hsqθ_eq]; ring
    have hL40 : (10 : ℝ) ^ 16 ≤ P.L ^ 40 := by
      have h1 : (500000 : ℝ) ^ 3 ≤ P.L ^ 3 := pow_le_pow_left₀ (by norm_num) hL500 3
      have h2 : P.L ^ 3 ≤ P.L ^ 40 := pow_le_pow_right₀ hL1 (by norm_num)
      have h3 : (10 : ℝ) ^ 16 ≤ (500000 : ℝ) ^ 3 := by norm_num
      linarith only [h1, h2, h3]
    have hL43 : (10 : ℝ) ^ 16 ≤ P.L ^ 43 := le_trans hL40 (pow_le_pow_right₀ hL1 (by norm_num))
    have hL48 : (10 : ℝ) ^ 16 ≤ P.L ^ 48 := le_trans hL40 (pow_le_pow_right₀ hL1 (by norm_num))
    have hL49 : (10 : ℝ) ^ 16 ≤ P.L ^ 49 := le_trans hL40 (pow_le_pow_right₀ hL1 (by norm_num))
    have hL50 : (10 : ℝ) ^ 16 ≤ P.L ^ 50 := le_trans hL40 (pow_le_pow_right₀ hL1 (by norm_num))
    refine ⟨?_, ?_, ?_⟩
    · -- (1) `‖err σ‖ ≤ 1`:
      have he₂_lt : ‖e₂‖ < 4 * Real.sqrt (2 * θ) * Real.sqrt (d : ℝ) + 8 * Real.sqrt θ * P.L := not_le.mp hnn
      have ht1 : 4 * Real.sqrt (2 * θ) * Real.sqrt (d : ℝ) ≤ 1 / 4 := by
        rw [hsq2θ_eq, show 4 * (Real.sqrt 2 / (Real.sqrt (d : ℝ) * P.L ^ 50)) * Real.sqrt (d : ℝ) =
          4 * Real.sqrt 2 / P.L ^ 50 by field_simp [hsqd0.ne']]
        rw [div_le_iff₀ (pow_pos hL0 50)]
        have h32 : (32 : ℝ) ≤ (10 : ℝ) ^ 16 := by norm_num
        linarith only [hsq2_le, hL50, h32]
      have ht2 : 8 * Real.sqrt θ * P.L ≤ 1 / 4 := by
        rw [hsqθ_eq, show 8 * (1 / (Real.sqrt (d : ℝ) * P.L ^ 50)) * P.L =
          8 / (Real.sqrt (d : ℝ) * P.L ^ 49) by field_simp [hsqd0.ne', hL0.ne']]
        rw [div_le_iff₀ (mul_pos hsqd0 (pow_pos hL0 49))]
        have h32 : (32 : ℝ) ≤ Real.sqrt (d : ℝ) * P.L ^ 49 := by
          have hc : (32 : ℝ) ≤ (10 : ℝ) ^ 16 := by norm_num
          nlinarith only [hsqd1, hL49, hc]
        linarith only [h32]
      have ht3 : ‖e₁ + e₃‖ ≤ 1 / 4 := by
        refine le_trans he₁₃_le ?_
        rw [div_le_iff₀ (mul_pos hsqd0 (pow_pos hL0 48))]
        have h12 : (12 : ℝ) ≤ Real.sqrt (d : ℝ) * P.L ^ 48 := by
          have hc : (12 : ℝ) ≤ (10 : ℝ) ^ 16 := by norm_num
          nlinarith only [hsqd1, hL48, hc]
        linarith only [h12]
      rw [herr_sp]; linarith only [norm_add_le e₂ (e₁ + e₃), he₂_lt, ht1, ht2, ht3]
    · -- (2) `K * |⟨u_dir, err σ⟩| ≤ 10⁻¹³`:
      have hd_lt : |inner ℝ u_dir e₂| < 4 * Real.sqrt (2 * θ) + 8 * Real.sqrt θ * P.L := not_le.mp hnd
      have hK_dir2 : (P.K : ℝ) * |inner ℝ u_dir e₂| ≤ 2 * (10 : ℝ) ^ (-14 : ℤ) := by
        have h1 : (P.K : ℝ) * (4 * Real.sqrt (2 * θ) + 8 * Real.sqrt θ * P.L) ≤ 32 / P.L ^ 43 := by
          rw [hsq2θ_eq, hsqθ_eq]
          have hrew : (2 * Real.sqrt (d : ℝ) * P.L ^ 6) *
              (4 * (Real.sqrt 2 / (Real.sqrt (d : ℝ) * P.L ^ 50)) + 8 * (1 / (Real.sqrt (d : ℝ) * P.L ^ 50)) * P.L) =
              (8 * Real.sqrt 2 + 16 * P.L) / P.L ^ 44 := by field_simp [hsqd0.ne', hL0.ne']; ring
          have hmul := mul_le_mul_of_nonneg_right hK_le (by positivity :
            0 ≤ 4 * (Real.sqrt 2 / (Real.sqrt (d : ℝ) * P.L ^ 50)) + 8 * (1 / (Real.sqrt (d : ℝ) * P.L ^ 50)) * P.L)
          rw [hrew] at hmul
          refine le_trans hmul ?_
          rw [div_le_div_iff₀ (pow_pos hL0 44) (pow_pos hL0 43)]
          have hL44 : P.L ^ 44 = P.L * P.L ^ 43 := by ring
          rw [hL44]; nlinarith only [hL1, hsq2_le, pow_pos hL0 43]
        have h2 : 32 / P.L ^ 43 ≤ 2 * (10 : ℝ) ^ (-14 : ℤ) := by
          calc 32 / P.L ^ 43 ≤ 32 / (10 : ℝ) ^ 16 := div_le_div_of_nonneg_left (by norm_num) (by positivity) hL43
            _ ≤ 2 * (10 : ℝ) ^ (-14 : ℤ) := by norm_num
        have h3 := mul_le_mul_of_nonneg_left hd_lt.le hK_pos.le
        exact le_trans (le_trans h3 h1) h2
      have hK_dir13 : (P.K : ℝ) * |inner ℝ u_dir (e₁ + e₃)| ≤ (10 : ℝ) ^ (-14 : ℤ) := by
        have hin : |inner ℝ u_dir (e₁ + e₃)| ≤ ‖e₁ + e₃‖ :=
          le_trans (abs_real_inner_le_norm u_dir (e₁ + e₃)) (mul_le_of_le_one_left (norm_nonneg _) hu_dir)
        exact le_trans (mul_le_mul_of_nonneg_left hin hK_pos.le) hKe₁₃_le
      rw [herr_sp, inner_add_right]
      have htri := abs_add_le (inner ℝ u_dir e₂) (inner ℝ u_dir (e₁ + e₃))
      have hmul := mul_le_mul_of_nonneg_left htri hK_pos.le
      rw [mul_add] at hmul
      have h14 : (10 : ℝ) ^ (-14 : ℤ) = 1 / 10 ^ 14 := by norm_num
      have h13 : (10 : ℝ) ^ (-13 : ℤ) = 1 / 10 ^ 13 := by norm_num
      rw [h14] at hK_dir2 hK_dir13; rw [h13]
      linarith only [hmul, hK_dir2, hK_dir13]
    · -- (3) `symmSuppFunc S₀ (err σ) ≤ 10⁻¹³`:
      have hs_lt : symmSuppFunc S₀ e₂ < 4 * Real.sqrt (2 * θ) * gaussWidth S₀ + 8 * Real.sqrt θ * (P.K : ℝ) * P.L :=
        not_le.mp hns
      have hlip := symmSuppFunc_lipschitz ⟨0, h0S⟩ hS₀_bd (e₂ + (e₁ + e₃)) e₂
      rw [add_sub_cancel_left] at hlip
      have hdiff : symmSuppFunc S₀ (e₂ + (e₁ + e₃)) - symmSuppFunc S₀ e₂ ≤ (P.K : ℝ) * ‖e₁ + e₃‖ :=
        le_trans (le_abs_self _) hlip
      have hw1 : 4 * Real.sqrt (2 * θ) * gaussWidth S₀ ≤ (10 : ℝ) ^ (-14 : ℤ) := by
        have h1 : 4 * Real.sqrt (2 * θ) * gaussWidth S₀ ≤ 4 * Real.sqrt (2 * θ) * (Real.sqrt (d : ℝ) * P.L ^ 10) :=
          mul_le_mul_of_nonneg_left hS₀_w (by positivity)
        conv_rhs at h1 => rw [hsq2θ_eq]
        have hrew : 4 * (Real.sqrt 2 / (Real.sqrt (d : ℝ) * P.L ^ 50)) * (Real.sqrt (d : ℝ) * P.L ^ 10) =
            4 * Real.sqrt 2 / P.L ^ 40 := by field_simp [hsqd0.ne', hL0.ne']
        rw [hrew] at h1
        calc 4 * Real.sqrt (2 * θ) * gaussWidth S₀ ≤ 4 * Real.sqrt 2 / P.L ^ 40 := h1
          _ ≤ 8 / (10 : ℝ) ^ 16 := div_le_div₀ (by norm_num) (by linarith only [hsq2_le]) (by positivity) hL40
          _ ≤ (10 : ℝ) ^ (-14 : ℤ) := by norm_num
      have hw2 : 8 * Real.sqrt θ * (P.K : ℝ) * P.L ≤ (10 : ℝ) ^ (-14 : ℤ) := by
        have h1 : 8 * Real.sqrt θ * (P.K : ℝ) * P.L ≤ 8 * Real.sqrt θ * (2 * Real.sqrt (d : ℝ) * P.L ^ 6) * P.L :=
          mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hK_le (by positivity)) hL0.le
        conv_rhs at h1 => rw [hsqθ_eq]
        have hrew : 8 * (1 / (Real.sqrt (d : ℝ) * P.L ^ 50)) * (2 * Real.sqrt (d : ℝ) * P.L ^ 6) * P.L =
            16 / P.L ^ 43 := by field_simp [hsqd0.ne', hL0.ne']; ring
        rw [hrew] at h1
        calc 8 * Real.sqrt θ * (P.K : ℝ) * P.L ≤ 16 / P.L ^ 43 := h1
          _ ≤ 16 / (10 : ℝ) ^ 16 := div_le_div_of_nonneg_left (by norm_num) (by positivity) hL43
          _ ≤ (10 : ℝ) ^ (-14 : ℤ) := by norm_num
      rw [herr_sp]
      have h14 : (10 : ℝ) ^ (-14 : ℤ) = 1 / 10 ^ 14 := by norm_num
      have h13 : (10 : ℝ) ^ (-13 : ℤ) = 1 / 10 ^ 13 := by norm_num
      rw [h14] at hKe₁₃_le hw1 hw2; rw [h13]
      linarith only [hs_lt, hdiff, hKe₁₃_le, hw1, hw2]
  -- 4-way union bound: `≤ 4 * exp(-L²) ≤ exp(-L)`!
  rw [hμ_eq]
  have h1 := measure_mono (μ := μn) hsub_bad
  have h2 : μn (B_coup ∪ ({σ | W_tr σ ∈ E_norm} ∪ ({σ | W_tr σ ∈ E_dir} ∪ {σ | W_tr σ ∈ E_supp}))) ≤
      μn B_coup + μn {σ | W_tr σ ∈ E_norm} + μn {σ | W_tr σ ∈ E_dir} + μn {σ | W_tr σ ∈ E_supp} := by
    calc _ ≤ μn B_coup + μn ({σ | W_tr σ ∈ E_norm} ∪ ({σ | W_tr σ ∈ E_dir} ∪ {σ | W_tr σ ∈ E_supp})) :=
            measure_union_le _ _
      _ ≤ μn B_coup + (μn {σ | W_tr σ ∈ E_norm} + μn ({σ | W_tr σ ∈ E_dir} ∪ {σ | W_tr σ ∈ E_supp})) :=
            add_le_add le_rfl (measure_union_le _ _)
      _ ≤ μn B_coup + (μn {σ | W_tr σ ∈ E_norm} + (μn {σ | W_tr σ ∈ E_dir} + μn {σ | W_tr σ ∈ E_supp})) :=
            add_le_add le_rfl (add_le_add le_rfl (measure_union_le _ _))
      _ = _ := by ring
  have hfin : μn B_coup + μn {σ | W_tr σ ∈ E_norm} + μn {σ | W_tr σ ∈ E_dir} + μn {σ | W_tr σ ∈ E_supp} ≠ ⊤ :=
    ENNReal.add_ne_top.mpr ⟨ENNReal.add_ne_top.mpr ⟨ENNReal.add_ne_top.mpr
      ⟨measure_ne_top _ _, measure_ne_top _ _⟩, measure_ne_top _ _⟩, measure_ne_top _ _⟩
  have hto := ENNReal.toReal_mono hfin (le_trans h1 h2)
  rw [ENNReal.toReal_add (ENNReal.add_ne_top.mpr ⟨ENNReal.add_ne_top.mpr
      ⟨measure_ne_top _ _, measure_ne_top _ _⟩, measure_ne_top _ _⟩) (measure_ne_top _ _),
    ENNReal.toReal_add (ENNReal.add_ne_top.mpr ⟨measure_ne_top _ _, measure_ne_top _ _⟩) (measure_ne_top _ _),
    ENNReal.toReal_add (measure_ne_top _ _) (measure_ne_top _ _)] at hto
  have h4exp : 4 * Real.exp (-P.L ^ 2) ≤ Real.exp (-P.L) := by
    have h4 : (4 : ℝ) ≤ Real.exp P.L := by linarith [Real.add_one_le_exp P.L]
    calc 4 * Real.exp (-P.L ^ 2) ≤ Real.exp P.L * Real.exp (-P.L ^ 2) :=
          mul_le_mul_of_nonneg_right h4 (Real.exp_pos _).le
      _ = Real.exp (P.L - P.L ^ 2) := by rw [← Real.exp_add]; ring_nf
      _ ≤ Real.exp (-P.L) := Real.exp_le_exp.mpr (by nlinarith)
  linarith [hto, hP_coup, hP_norm, hP_dir, hP_supp, h4exp]

end SamplerCoupling

/-! ### Part 4: Section 7.4 — Energy Recursion, Expected Active Cost, and Final Averaged Point -/

section SamplerCostAndFinal

variable {d : ℕ}

/-- One-step conditional energy descent (`main.tex` lines 1668–1686) at `v = gibbsMean H₁ θ y`:
for any `x : ℝ^d`, `E[‖X' - v‖²] + 2 τ H₁(x) ≤ ‖x - v‖² + C_step`, where
`C_step = 2 τ V_y(v) + 2 τ exp(-L²/16) + 4 τ² ‖v - y‖² + 80 τ² d B_g²`. -/
private lemma samplerStep_one_step_energy (P : StageParams d) (hL500 : 500000 ≤ P.L)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    {m_f y : EuclideanSpace ℝ (Fin d)} {A : Matrix (Fin d) (Fin d) ℝ}
    {L₁ L₂ : ℝ} (hObj : SmoothConvexObj (cutoffH1 P f m_f A) (cutoffH1Grad P f m_f A) L₁ L₂)
    (x : EuclideanSpace ℝ (Fin d))
    (hge_x : let a : GradIn d := (m_f, A, x)
      let μ := canMeasure ((gradEstKernel P).toBM a) f
      let out := (gradEstKernel P).output a
      let Z₀ := fun τ => coupledGauss P f a (out τ).2.1 (out τ).2.2
      μ.map Z₀ = stdGauss d ∧
      (∀ τ, ‖(out τ).1 - cutoffH1Grad P f m_f A x - gradBg P • Z₀ τ‖ ≤ 3 * gradBg P) ∧
      ‖(∫ τ, (out τ).1 ∂μ) - cutoffH1Grad P f m_f A x‖ ≤ Real.exp (-P.L ^ 2 / 32) ∧
      ∫ τ, ‖(out τ).1‖ ^ 2 ∂μ ≤ 40 * (d : ℝ) * gradBg P ^ 2) :
    let H₁ := cutoffH1 P f m_f A
    let τ := samplerTau P
    let v := gibbsMean H₁ (potTheta P) y
    let μ := canMeasure ((gradEstKernel P).toBM (m_f, A, x)) f
    let X' : Transcript d (gradEstBudget P) → EuclideanSpace ℝ (Fin d) :=
      fun σ => x - τ • (x - y + ((gradEstKernel P).output (m_f, A, x) σ).1)
    let C_step : ℝ := 2 * τ * potV H₁ y v + 2 * τ * Real.exp (-P.L ^ 2 / 16) +
      4 * τ ^ 2 * ‖v - y‖ ^ 2 + 80 * τ ^ 2 * (d : ℝ) * gradBg P ^ 2
    Integrable (fun σ => ‖X' σ - v‖ ^ 2) μ ∧
    (∫ σ, ‖X' σ - v‖ ^ 2 ∂μ) + 2 * τ * H₁ x ≤ ‖x - v‖ ^ 2 + C_step := by
  intro H₁ τ v μ X' C_step
  have : IsProbabilityMeasure μ := isProbabilityMeasure_canMeasure _ hf
  have hτ0 : 0 < τ := samplerTau_pos P
  have hτ8 : τ ≤ 1 / 8 := by
    have h1 := samplerTau_le_inv_L200 P
    have hd1 : (1 : ℝ) ≤ d := Nat.one_le_cast.mpr P.hd
    have hL200 : (16 : ℝ) ≤ P.L ^ 200 := le_trans (by linarith : (16 : ℝ) ≤ P.L) (le_self_pow₀ P.L_ge_one (by norm_num))
    refine le_trans h1 ?_
    rw [div_le_div_iff₀ (by positivity) (by norm_num)]; nlinarith
  have hBg0 : 0 < gradBg P := gradBg_pos P
  rcases hge_x with ⟨hlaw, hcoup, hbias, hsec⟩
  let a : GradIn d := (m_f, A, x)
  let D : Transcript d (gradEstBudget P) → EuclideanSpace ℝ (Fin d) :=
    fun σ => ((gradEstKernel P).output a σ).1
  let Z₀ : Transcript d (gradEstBudget P) → EuclideanSpace ℝ (Fin d) :=
    fun σ => coupledGauss P f a ((gradEstKernel P).output a σ).2.1 ((gradEstKernel P).output a σ).2.2
  have hD_meas : Measurable D := measurable_fst.comp ((gradEstKernel P).measurable_output_at a)
  have hZ_meas : Measurable Z₀ :=
    meas_comp_eq (measurable_coupledGauss_joint P hf)
      ((measurable_const.prodMk (measurable_fst.comp (measurable_snd.comp ((gradEstKernel P).measurable_output_at a)))).prodMk
        (measurable_snd.comp (measurable_snd.comp ((gradEstKernel P).measurable_output_at a))))
      (fun _ => rfl)
  -- Integrability of `‖Z₀‖²`, `‖D‖²`, `D`, and `‖X' - v‖²` under `μ`:
  have hZ2_int : Integrable (fun σ => ‖Z₀ σ‖ ^ 2) μ := by
    change Integrable ((fun w : EuclideanSpace ℝ (Fin d) => ‖w‖ ^ 2) ∘ Z₀) μ
    exact (MeasureTheory.integrable_map_measure (by rw [hlaw]; exact (continuous_norm.pow 2).aestronglyMeasurable)
      hZ_meas.aemeasurable).mp (by rw [hlaw]; exact stdGauss_integrable_norm_pow d 2)
  have hD2_int : Integrable (fun σ => ‖D σ‖ ^ 2) μ := by
    let B0 : ℝ := 3 * gradBg P + ‖cutoffH1Grad P f m_f A x‖
    refine Integrable.mono' ((integrable_const (2 * B0 ^ 2)).add (hZ2_int.const_mul (2 * gradBg P ^ 2)))
      (hD_meas.norm.pow_const 2).aestronglyMeasurable (Filter.Eventually.of_forall fun σ => ?_)
    dsimp only [Pi.add_apply]
    rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
    have htri : ‖D σ‖ ≤ B0 + gradBg P * ‖Z₀ σ‖ := by
      have hsp : D σ = (D σ - cutoffH1Grad P f m_f A x - gradBg P • Z₀ σ) +
          cutoffH1Grad P f m_f A x + gradBg P • Z₀ σ := by abel
      calc ‖D σ‖ = ‖(D σ - cutoffH1Grad P f m_f A x - gradBg P • Z₀ σ) +
              cutoffH1Grad P f m_f A x + gradBg P • Z₀ σ‖ := congrArg norm hsp
        _ ≤ ‖D σ - cutoffH1Grad P f m_f A x - gradBg P • Z₀ σ‖ +
              ‖cutoffH1Grad P f m_f A x‖ + ‖gradBg P • Z₀ σ‖ :=
            le_trans (norm_add_le _ _) (add_le_add (norm_add_le _ _) le_rfl)
        _ ≤ 3 * gradBg P + ‖cutoffH1Grad P f m_f A x‖ + gradBg P * ‖Z₀ σ‖ := by
            rw [norm_smul, Real.norm_eq_abs, abs_of_pos hBg0]; linarith [hcoup σ]
    have hsq := pow_le_pow_left₀ (norm_nonneg (D σ)) htri 2
    nlinarith [hsq, sq_nonneg (B0 - gradBg P * ‖Z₀ σ‖)]
  have hD_int : Integrable D μ := by
    refine Integrable.mono' ((integrable_const (1 : ℝ)).add hD2_int) hD_meas.aestronglyMeasurable
      (Filter.Eventually.of_forall fun σ => by dsimp only [Pi.add_apply]; nlinarith [sq_nonneg (‖D σ‖ - 1)])
  have hX'_int : Integrable (fun σ => ‖X' σ - v‖ ^ 2) μ := by
    have hbd : ∀ σ, ‖X' σ - v‖ ^ 2 ≤ (2 * ‖x - v‖ ^ 2 + 4 * τ ^ 2 * ‖x - y‖ ^ 2) + 4 * τ ^ 2 * ‖D σ‖ ^ 2 := fun σ => by
      have hsp : X' σ - v = (x - v) - τ • (x - y + D σ) := by dsimp [X', D]; module
      rw [hsp]
      have h1 : ‖(x - v) - τ • (x - y + D σ)‖ ^ 2 ≤ 2 * ‖x - v‖ ^ 2 + 2 * τ ^ 2 * ‖x - y + D σ‖ ^ 2 := by
        have htri := norm_sub_le (x - v) (τ • (x - y + D σ))
        rw [norm_smul, Real.norm_eq_abs, abs_of_pos hτ0] at htri
        have hsq := pow_le_pow_left₀ (norm_nonneg _) htri 2
        nlinarith [hsq, sq_nonneg (‖x - v‖ - τ * ‖x - y + D σ‖)]
      have h2 : ‖x - y + D σ‖ ^ 2 ≤ 2 * ‖x - y‖ ^ 2 + 2 * ‖D σ‖ ^ 2 := by
        have hsq := pow_le_pow_left₀ (norm_nonneg _) (norm_add_le (x - y) (D σ)) 2
        nlinarith [hsq, sq_nonneg (‖x - y‖ - ‖D σ‖)]
      nlinarith [h1, h2, sq_nonneg τ]
    refine Integrable.mono' ((integrable_const _).add (hD2_int.const_mul (4 * τ ^ 2)))
      (((measurable_const.sub ((measurable_const.add hD_meas).const_smul τ)).sub measurable_const).norm.pow_const 2).aestronglyMeasurable
      (Filter.Eventually.of_forall fun σ => by rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]; exact hbd σ)
  -- Pointwise quadratic expansion of `‖X' σ - v‖²`:
  have hpt : ∀ σ, ‖X' σ - v‖ ^ 2 ≤
      (‖x - v‖ ^ 2 - 2 * τ * inner ℝ (x - v) (x - y) + 4 * τ ^ 2 * ‖x - v‖ ^ 2 + 4 * τ ^ 2 * ‖v - y‖ ^ 2) -
      2 * τ * inner ℝ (x - v) (D σ) + 2 * τ ^ 2 * ‖D σ‖ ^ 2 := fun σ => by
    have hsp : X' σ - v = (x - v) - τ • (x - y + D σ) := by dsimp [X', D]; module
    rw [hsp, norm_sub_sq_real, norm_smul, Real.norm_eq_abs, abs_of_pos hτ0,
      real_inner_smul_right, inner_add_right, mul_pow]
    have hxyD : ‖x - y + D σ‖ ^ 2 ≤ 2 * ‖x - y‖ ^ 2 + 2 * ‖D σ‖ ^ 2 := by
      have hsq := pow_le_pow_left₀ (norm_nonneg _) (norm_add_le (x - y) (D σ)) 2
      nlinarith [hsq, sq_nonneg (‖x - y‖ - ‖D σ‖)]
    have hxy : ‖x - y‖ ^ 2 ≤ 2 * ‖x - v‖ ^ 2 + 2 * ‖v - y‖ ^ 2 := by
      have h1 : x - y = (x - v) + (v - y) := by abel
      rw [h1]
      have hsq := pow_le_pow_left₀ (norm_nonneg _) (norm_add_le (x - v) (v - y)) 2
      nlinarith [hsq, sq_nonneg (‖x - v‖ - ‖v - y‖)]
    nlinarith [hxyD, hxy, sq_nonneg τ]
  -- Integrate `hpt` over `μ`:
  have hinD_int : Integrable (fun σ => inner ℝ (x - v) (D σ)) μ :=
    ((innerSL ℝ (x - v)).integrable_comp hD_int).congr (Filter.Eventually.of_forall fun _ => rfl)
  have hinD_eq : ∫ σ, inner ℝ (x - v) (D σ) ∂μ = inner ℝ (x - v) (∫ σ, D σ ∂μ) :=
    (innerSL ℝ (x - v)).integral_comp_comm hD_int
  have hrhs_int : Integrable (fun σ =>
      (‖x - v‖ ^ 2 - 2 * τ * inner ℝ (x - v) (x - y) + 4 * τ ^ 2 * ‖x - v‖ ^ 2 + 4 * τ ^ 2 * ‖v - y‖ ^ 2) -
      2 * τ * inner ℝ (x - v) (D σ) + 2 * τ ^ 2 * ‖D σ‖ ^ 2) μ :=
    ((integrable_const _).sub (hinD_int.const_mul (2 * τ))).add (hD2_int.const_mul (2 * τ ^ 2))
  have hrhs_eq : (∫ σ,
      ((‖x - v‖ ^ 2 - 2 * τ * inner ℝ (x - v) (x - y) + 4 * τ ^ 2 * ‖x - v‖ ^ 2 + 4 * τ ^ 2 * ‖v - y‖ ^ 2) -
      2 * τ * inner ℝ (x - v) (D σ) + 2 * τ ^ 2 * ‖D σ‖ ^ 2) ∂μ) =
      (‖x - v‖ ^ 2 - 2 * τ * inner ℝ (x - v) (x - y) + 4 * τ ^ 2 * ‖x - v‖ ^ 2 + 4 * τ ^ 2 * ‖v - y‖ ^ 2) -
      2 * τ * inner ℝ (x - v) (∫ σ, D σ ∂μ) + 2 * τ ^ 2 * ∫ σ, ‖D σ‖ ^ 2 ∂μ := by
    have h1 : Integrable (fun σ => (‖x - v‖ ^ 2 - 2 * τ * inner ℝ (x - v) (x - y) + 4 * τ ^ 2 * ‖x - v‖ ^ 2 + 4 * τ ^ 2 * ‖v - y‖ ^ 2) -
        2 * τ * inner ℝ (x - v) (D σ)) μ := (integrable_const _).sub (hinD_int.const_mul (2 * τ))
    have h2 : Integrable (fun σ => 2 * τ ^ 2 * ‖D σ‖ ^ 2) μ := hD2_int.const_mul (2 * τ ^ 2)
    rw [integral_add h1 h2, integral_sub (integrable_const _) (hinD_int.const_mul (2 * τ)),
      integral_const, probReal_univ, one_smul, integral_const_mul, integral_const_mul, hinD_eq]
  have hint_le := integral_mono hX'_int hrhs_int hpt
  rw [hrhs_eq] at hint_le
  -- Convexity + quadratic identity:
  have hsubg : H₁ x - H₁ v ≤ inner ℝ (x - v) (cutoffH1Grad P f m_f A x) := by
    have h1 := hObj.subgrad x v
    rw [show v - x = -(x - v) by abel, inner_neg_right, real_inner_comm] at h1
    linarith
  have hquad_id : inner ℝ (x - v) (x - y) = (1 / 2 : ℝ) * ‖x - y‖ ^ 2 - (1 / 2 : ℝ) * ‖v - y‖ ^ 2 + (1 / 2 : ℝ) * ‖x - v‖ ^ 2 := by
    have h1 : ‖v - y‖ ^ 2 = ‖(x - y) - (x - v)‖ ^ 2 := by congr 1; abel_nf
    conv_rhs at h1 => rw [norm_sub_sq_real, real_inner_comm (x - v) (x - y)]
    linarith
  -- Bias absorption: `-2 τ ⟨x - v, E[D] - ∇ H₁(x)⟩ ≤ (τ / 2) ‖x - v‖² + 2 τ exp(-L²/16)`:
  have hbias_term : -2 * τ * inner ℝ (x - v) ((∫ σ, D σ ∂μ) - cutoffH1Grad P f m_f A x) ≤
      (τ / 2) * ‖x - v‖ ^ 2 + 2 * τ * Real.exp (-P.L ^ 2 / 16) := by
    have hin := le_trans (abs_real_inner_le_norm (x - v) ((∫ σ, D σ ∂μ) - cutoffH1Grad P f m_f A x))
      (mul_le_mul_of_nonneg_left hbias (norm_nonneg _))
    have hneg : -inner ℝ (x - v) ((∫ σ, D σ ∂μ) - cutoffH1Grad P f m_f A x) ≤ ‖x - v‖ * Real.exp (-P.L ^ 2 / 32) :=
      le_trans (neg_le_abs _) hin
    have hamgm : 2 * (‖x - v‖ * Real.exp (-P.L ^ 2 / 32)) ≤ (1 / 2 : ℝ) * ‖x - v‖ ^ 2 + 2 * (Real.exp (-P.L ^ 2 / 32)) ^ 2 := by
      nlinarith only [sq_nonneg ((1 / 2 : ℝ) * ‖x - v‖ - Real.exp (-P.L ^ 2 / 32))]
    have hexp2 : (Real.exp (-P.L ^ 2 / 32)) ^ 2 = Real.exp (-P.L ^ 2 / 16) := by
      rw [sq, ← Real.exp_add]; congr 1; ring
    rw [hexp2] at hamgm
    have hmul := mul_le_mul_of_nonneg_left (le_trans (by linarith : -2 * inner ℝ (x - v) ((∫ σ, D σ ∂μ) - cutoffH1Grad P f m_f A x) ≤
      2 * (‖x - v‖ * Real.exp (-P.L ^ 2 / 32))) hamgm) hτ0.le
    linarith [hmul]
  have hsplit_ED : inner ℝ (x - v) (∫ σ, D σ ∂μ) =
      inner ℝ (x - v) (cutoffH1Grad P f m_f A x) + inner ℝ (x - v) ((∫ σ, D σ ∂μ) - cutoffH1Grad P f m_f A x) := by
    rw [inner_sub_right]; ring
  have h4τ2 : 4 * τ ^ 2 * ‖x - v‖ ^ 2 ≤ (τ / 2) * ‖x - v‖ ^ 2 :=
    mul_le_mul_of_nonneg_right (by nlinarith) (sq_nonneg _)
  have h2τ2_sec : 2 * τ ^ 2 * (∫ σ, ‖D σ‖ ^ 2 ∂μ) ≤ 80 * τ ^ 2 * (d : ℝ) * gradBg P ^ 2 := by
    have := mul_le_mul_of_nonneg_left hsec (by positivity : 0 ≤ 2 * τ ^ 2)
    linarith [show 2 * τ ^ 2 * (40 * (d : ℝ) * gradBg P ^ 2) = 80 * τ ^ 2 * (d : ℝ) * gradBg P ^ 2 by ring]
  refine ⟨hX'_int, ?_⟩
  rw [hsplit_ED] at hint_le
  have hV_def : potV H₁ y v = H₁ v + (1 / 2 : ℝ) * ‖v - y‖ ^ 2 := rfl
  have hxy_nn : 0 ≤ ‖x - y‖ ^ 2 := sq_nonneg _
  dsimp only [C_step]
  nlinarith only [hint_le, hsubg, hquad_id, hbias_term, h4τ2, h2τ2_sec, hV_def, hxy_nn, hτ0]

/-- Shared Section 7.4 telescoping bounds for `samplerTraceKernel P`:
1. Expected average `H₁`: `E[n⁻¹ ∑_{i < n} H₁(X_i)] ≤ (1 + 10⁻⁵) J(y) + 10⁻⁵`,
2. Expected active cost: `E[activeCost] ≤ 12 d R² κ² L^{208} / G * (1 + J(y))`. -/
private theorem samplerTrace_energy_and_cost (P : StageParams d) (hL500 : 500000 ≤ P.L)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    {m_f y : EuclideanSpace ℝ (Fin d)} {A : Matrix (Fin d) (Fin d) ℝ}
    {L₁ L₂ : ℝ} (hObj : SmoothConvexObj (cutoffH1 P f m_f A) (cutoffH1Grad P f m_f A) L₁ L₂)
    (hge : ∀ z : EuclideanSpace ℝ (Fin d),
      let a : GradIn d := (m_f, A, z)
      let μ := canMeasure ((gradEstKernel P).toBM a) f
      let out := (gradEstKernel P).output a
      let Z₀ := fun τ => coupledGauss P f a (out τ).2.1 (out τ).2.2
      μ.map Z₀ = stdGauss d ∧
      (∀ τ, ‖(out τ).1 - cutoffH1Grad P f m_f A z - gradBg P • Z₀ τ‖ ≤ 3 * gradBg P) ∧
      ‖(∫ τ, (out τ).1 ∂μ) - cutoffH1Grad P f m_f A z‖ ≤ Real.exp (-P.L ^ 2 / 32) ∧
      ∫ τ, ‖(out τ).1‖ ^ 2 ∂μ ≤ 40 * (d : ℝ) * gradBg P ^ 2 ∧
      ∫ τ, (gradEstKernel P).activeCost a f τ ∂μ ≤
        ((majM0 P : ℝ) + 1) * (P.G * cutoffH1 P f m_f A z + radDelta P.G)) :
    let n := samplerSteps P
    let s₀ := samplerInit n (m_f, A, y)
    let μn := canMeasure ((samplerTraceKernel P).toBM s₀) f
    let H₁ := cutoffH1 P f m_f A
    let J := potJ H₁ (potTheta P) y
    (∫ σ, ((n : ℝ)⁻¹ * ∑ i : Fin n, H₁ (((samplerTraceKernel P).output s₀ σ).2.2.2.2 i).1) ∂μn ≤
      (1 + (10 : ℝ) ^ (-5 : ℤ)) * J + (10 : ℝ) ^ (-5 : ℤ)) ∧
    (Integrable (fun σ => (n : ℝ)⁻¹ * ∑ i : Fin n, H₁ (((samplerTraceKernel P).output s₀ σ).2.2.2.2 i).1) μn) ∧
    (∫ σ, (samplerTraceKernel P).activeCost s₀ f σ ∂μn ≤
      12 * (d : ℝ) * P.R ^ 2 * P.κ ^ 2 * P.L ^ 208 / P.G * (1 + J)) := by
  intro n s₀ μn H₁ J
  let Ks := samplerStepKernel P n
  let τ := samplerTau P
  let θ := potTheta P
  let v := gibbsMean H₁ θ y
  let C_step : ℝ := 2 * τ * potV H₁ y v + 2 * τ * Real.exp (-P.L ^ 2 / 16) +
    4 * τ ^ 2 * ‖v - y‖ ^ 2 + 80 * τ ^ 2 * (d : ℝ) * gradBg P ^ 2
  have hτ0 : 0 < τ := samplerTau_pos P
  have hθ0 : 0 < θ := potTheta_pos P
  have hn0 : 0 < n := samplerSteps_pos P
  have hn_pos : (0 : ℝ) < n := Nat.cast_pos.mpr hn0
  have hJ_nn : 0 ≤ J := by
    have h1 := potJ_entropy_lower hObj hθ0 y
    have h2 : 0 ≤ potV H₁ y v := by unfold potV; linarith [hObj.nonneg v, sq_nonneg ‖v - y‖]
    linarith
  have hV_le_J : potV H₁ y v ≤ J := potJ_entropy_lower hObj hθ0 y
  have hvy_le_2J : ‖v - y‖ ^ 2 ≤ 2 * J := by
    rw [norm_sub_rev]; exact norm_grad_potJ_sq_le hObj hθ0 y
  have hC_step_nn : 0 ≤ C_step := by
    have hV_nn : 0 ≤ potV H₁ y v := by unfold potV; linarith [hObj.nonneg v, sq_nonneg ‖v - y‖]
    dsimp [C_step]; positivity
  -- Key scalar bound `‖y - v‖² / (2 τ n) + C_step / (2 τ) ≤ (1 + 10⁻⁵) J + 10⁻⁵`:
  have hscalar_bd : ‖y - v‖ ^ 2 / (2 * τ * (n : ℝ)) + C_step / (2 * τ) ≤
      (1 + (10 : ℝ) ^ (-5 : ℤ)) * J + (10 : ℝ) ^ (-5 : ℤ) := by
    have hC_div : C_step / (2 * τ) =
        potV H₁ y v + Real.exp (-P.L ^ 2 / 16) + 2 * τ * ‖v - y‖ ^ 2 + 80 * (d : ℝ) * θ := by
      have hτBg2 : τ * gradBg P ^ 2 = 2 * θ := by
        dsimp [τ, θ]; unfold samplerTau; field_simp [(gradBg_pos P).ne']
      dsimp [C_step]
      have hne : τ ≠ 0 := hτ0.ne'
      calc (2 * τ * potV H₁ y v + 2 * τ * Real.exp (-P.L ^ 2 / 16) +
              4 * τ ^ 2 * ‖v - y‖ ^ 2 + 80 * τ ^ 2 * (d : ℝ) * gradBg P ^ 2) / (2 * τ)
          = potV H₁ y v + Real.exp (-P.L ^ 2 / 16) + 2 * τ * ‖v - y‖ ^ 2 + 40 * (d : ℝ) * (τ * gradBg P ^ 2) := by
              field_simp [hne]; ring
        _ = potV H₁ y v + Real.exp (-P.L ^ 2 / 16) + 2 * τ * ‖v - y‖ ^ 2 + 80 * (d : ℝ) * θ := by
              rw [hτBg2]; ring
    have h1_inv : 1 / ((n : ℝ) * τ) ≤ 1 / P.L ^ 2 :=
      one_div_le_one_div_of_le (sq_pos_of_pos P.L_pos) (samplerSteps_mul_tau_ge P)
    have hL2_inv : 1 / P.L ^ 2 ≤ (10 : ℝ) ^ (-6 : ℤ) := by
      have h10 : (10 : ℝ) ^ (-6 : ℤ) = 1 / (10 : ℝ) ^ 6 := by norm_num
      rw [h10, div_le_div_iff₀ (sq_pos_of_pos P.L_pos) (by positivity)]
      nlinarith
    have hτ_tiny : 4 * τ ≤ (10 : ℝ) ^ (-6 : ℤ) := by
      have h1 := samplerTau_le_inv_L200 P
      have hd1 : (1 : ℝ) ≤ d := Nat.one_le_cast.mpr P.hd
      have hL200 : 8 * (10 : ℝ) ^ 6 ≤ P.L ^ 200 := by
        have h2 : P.L ^ 2 ≤ P.L ^ 200 := pow_le_pow_right₀ P.L_ge_one (by norm_num)
        nlinarith
      calc 4 * τ ≤ 4 * (2 / ((d : ℝ) * P.L ^ 200)) := mul_le_mul_of_nonneg_left h1 (by norm_num)
        _ = 8 / ((d : ℝ) * P.L ^ 200) := by ring
        _ ≤ 8 / (8 * (10 : ℝ) ^ 6) := div_le_div_of_nonneg_left (by norm_num) (by positivity) (by nlinarith)
        _ = (10 : ℝ) ^ (-6 : ℤ) := by norm_num
    have hexp_tiny : Real.exp (-P.L ^ 2 / 16) ≤ (10 : ℝ) ^ (-6 : ℤ) := by
      have h1 : (10 : ℝ) ^ 6 ≤ Real.exp (P.L ^ 2 / 16) := by
        have h := Real.add_one_le_exp (P.L ^ 2 / 16); nlinarith
      calc Real.exp (-P.L ^ 2 / 16) = (Real.exp (P.L ^ 2 / 16))⁻¹ := by rw [← Real.exp_neg]; congr 1; ring
        _ ≤ ((10 : ℝ) ^ 6)⁻¹ := inv_anti₀ (by positivity) h1
        _ = (10 : ℝ) ^ (-6 : ℤ) := by norm_num
    have h80_tiny : 80 * (d : ℝ) * θ ≤ (10 : ℝ) ^ (-6 : ℤ) := by
      have hd0 : (0 : ℝ) < d := Nat.cast_pos.mpr (by have := P.hd; omega)
      have heq : 80 * (d : ℝ) * θ = 80 / P.L ^ 100 := by dsimp [θ]; unfold potTheta; field_simp [hd0.ne']
      rw [heq]
      have hL100 : 80 * (10 : ℝ) ^ 6 ≤ P.L ^ 100 := by
        have h2 : P.L ^ 2 ≤ P.L ^ 100 := pow_le_pow_right₀ P.L_ge_one (by norm_num)
        nlinarith
      calc 80 / P.L ^ 100 ≤ 80 / (80 * (10 : ℝ) ^ 6) := div_le_div_of_nonneg_left (by norm_num) (by positivity) hL100
        _ = (10 : ℝ) ^ (-6 : ℤ) := by norm_num
    have hy_term : ‖y - v‖ ^ 2 / (2 * τ * (n : ℝ)) ≤ (10 : ℝ) ^ (-6 : ℤ) * J := by
      rw [norm_sub_rev]
      calc ‖v - y‖ ^ 2 / (2 * τ * (n : ℝ)) = (1 / ((n : ℝ) * τ)) * (‖v - y‖ ^ 2 / 2) := by ring
        _ ≤ (10 : ℝ) ^ (-6 : ℤ) * J := mul_le_mul (le_trans h1_inv hL2_inv) (by linarith) (by positivity) (by positivity)
    have h2τv : 2 * τ * ‖v - y‖ ^ 2 ≤ (10 : ℝ) ^ (-6 : ℤ) * J := by
      calc 2 * τ * ‖v - y‖ ^ 2 ≤ 2 * τ * (2 * J) := mul_le_mul_of_nonneg_left hvy_le_2J (by positivity)
        _ = (4 * τ) * J := by ring
        _ ≤ (10 : ℝ) ^ (-6 : ℤ) * J := mul_le_mul_of_nonneg_right hτ_tiny hJ_nn
    rw [hC_div]
    have h10_6 : (10 : ℝ) ^ (-6 : ℤ) = 1 / 1000000 := by norm_num
    have h10_5 : (10 : ℝ) ^ (-5 : ℤ) = 1 / 100000 := by norm_num
    rw [h10_6] at hy_term h2τv hexp_tiny h80_tiny
    rw [h10_5]
    linarith only [hV_le_J, hy_term, h2τv, hexp_tiny, h80_tiny, hJ_nn]
  -- (A) Energy telescoping via `HaltingKernel.lintegral_comp_out`:
  let energyPot : ℕ → SamplerTrace d n → ℝ := fun k st =>
    ‖st.2.1 - v‖ ^ 2 + 2 * τ * (∑ i : Fin n, if i.1 < k then H₁ (st.2.2.2.2 i).1 else 0)
  have henergy_nn : ∀ k st, 0 ≤ energyPot k st := fun k st =>
    add_nonneg (sq_nonneg _) (mul_nonneg (by positivity) (Finset.sum_nonneg fun i _ => by
      split_ifs; exact hObj.nonneg _; exact le_rfl))
  have henergy_meas : ∀ k, Measurable (energyPot k) := fun k => by
    refine (((measurable_fst.comp measurable_snd).sub measurable_const).norm.pow_const 2).add
      ((Finset.measurable_sum Finset.univ fun i _ => ?_).const_mul (2 * τ))
    by_cases h : i.1 < k
    · simp only [h, ↓reduceIte]
      exact hObj.continuous.measurable.comp (measurable_fst.comp ((measurable_pi_apply i).comp
        (measurable_snd.comp (measurable_snd.comp (measurable_snd.comp measurable_snd)))))
    · simp only [h, ↓reduceIte]; exact measurable_const
  have henergy_ind : ∀ (k : ℕ), k ≤ n →
      ∫⁻ σ, ENNReal.ofReal (energyPot k ((iterKernel Ks k).output s₀ σ))
        ∂canMeasure ((iterKernel Ks k).toBM s₀) f ≤
        ENNReal.ofReal (‖y - v‖ ^ 2 + (k : ℝ) * C_step) := by
    intro k; induction k with
    | zero =>
        intro _
        have : IsProbabilityMeasure (canMeasure ((iterKernel Ks 0).toBM s₀) f) := isProbabilityMeasure_canMeasure _ hf
        have h0 : ∀ σ, energyPot 0 ((iterKernel Ks 0).output s₀ σ) = ‖y - v‖ ^ 2 := fun _ => by
          change ‖y - v‖ ^ 2 + 2 * τ * (∑ i : Fin n, if i.1 < 0 then _ else 0) = ‖y - v‖ ^ 2
          simp
        simp_rw [h0, lintegral_const, measure_univ, mul_one, Nat.cast_zero, zero_mul, add_zero]
        exact le_rfl
    | succ k ihk =>
        intro hk1
        have hkn : k < n := Nat.lt_of_succ_le hk1
        change ∫⁻ σ, ENNReal.ofReal (energyPot (k + 1) (((iterKernel Ks k).comp Ks).output s₀ σ))
          ∂canMeasure (((iterKernel Ks k).comp Ks).toBM s₀) f ≤ _
        rw [HaltingKernel.lintegral_comp_out (iterKernel Ks k) Ks s₀ hf
          (henergy_meas (k + 1)) (henergy_nn (k + 1))]
        have hinner : ∀ σ₁ : Transcript d (gradEstBudget P * k),
            ∫⁻ σ₂, ENNReal.ofReal (energyPot (k + 1) (Ks.output ((iterKernel Ks k).output s₀ σ₁) σ₂))
              ∂canMeasure (Ks.toBM ((iterKernel Ks k).output s₀ σ₁)) f ≤
            ENNReal.ofReal (energyPot k ((iterKernel Ks k).output s₀ σ₁)) + ENNReal.ofReal C_step := fun σ₁ => by
          set st := (iterKernel Ks k).output s₀ σ₁
          have hinv := iterKernel_sampler_inv P n (m_f, A, y) k hkn.le σ₁
          have hst1 : st.1 = (m_f, A, y) := hinv.1
          have hstk : st.2.2.2.1 = k := hinv.2.1
          dsimp only [Ks]; rw [samplerStepKernel_toBM, hst1]
          let μx := canMeasure ((gradEstKernel P).toBM (m_f, A, st.2.1)) f
          have : IsProbabilityMeasure μx := isProbabilityMeasure_canMeasure _ hf
          have ⟨hX'_int, h1step⟩ := samplerStep_one_step_energy P hL500 hf (y := y) hObj st.2.1
            ⟨(hge st.2.1).1, (hge st.2.1).2.1, (hge st.2.1).2.2.1, (hge st.2.1).2.2.2.1⟩
          set tailSum := 2 * τ * (∑ i : Fin n, if i.1 < k then H₁ (st.2.2.2.2 i).1 else 0)
          have htail_nn : 0 ≤ tailSum := mul_nonneg (by positivity) (Finset.sum_nonneg fun i _ => by
            split_ifs; exact hObj.nonneg _; exact le_rfl)
          have heq_pt : ∀ σ₂, energyPot (k + 1) ((samplerStepKernel P n).output st σ₂) =
              ‖st.2.1 - τ • (st.2.1 - y + ((gradEstKernel P).output (m_f, A, st.2.1) σ₂).1) - v‖ ^ 2 +
                (2 * τ * H₁ st.2.1 + tailSum) := fun σ₂ => by
            rw [samplerStepKernel_output]
            dsimp only [energyPot, samplerStepUpdate, tailSum]; rw [hst1, hstk]
            have hsum_sp : ∑ i : Fin n, (if i.1 < k + 1 then
                  H₁ (if i.1 = k then (st.2.1, (gradEstKernel P).output (m_f, A, st.2.1) σ₂) else st.2.2.2.2 i).1 else 0) =
                H₁ st.2.1 + ∑ i : Fin n, (if i.1 < k then H₁ (st.2.2.2.2 i).1 else 0) := by
              have h1 : ∑ i : Fin n, (if i.1 = k then H₁ st.2.1 else 0) = H₁ st.2.1 := by
                rw [Finset.sum_eq_single (⟨k, hkn⟩ : Fin n)]
                · simp
                · intro i _ hne; have : i.1 ≠ k := fun h => hne (Fin.ext h); simp [this]
                · intro h; exact absurd (Finset.mem_univ _) h
              rw [← h1, ← Finset.sum_add_distrib]
              refine Finset.sum_congr rfl fun i _ => ?_
              by_cases hik : i.1 < k
              · have hik1 : i.1 < k + 1 := by omega
                have hne : i.1 ≠ k := by omega
                simp [hik, hik1, hne]
              · by_cases heq : i.1 = k
                · have hik1 : i.1 < k + 1 := by omega
                  simp [heq]
                · have hnot1 : ¬(i.1 < k + 1) := by omega
                  simp [hik, heq, hnot1]
            rw [hsum_sp]; ring
          simp_rw [heq_pt]
          have hsum_int : Integrable (fun σ₂ =>
              ‖st.2.1 - τ • (st.2.1 - y + ((gradEstKernel P).output (m_f, A, st.2.1) σ₂).1) - v‖ ^ 2 +
                (2 * τ * H₁ st.2.1 + tailSum)) μx := hX'_int.add (integrable_const _)
          rw [← MeasureTheory.ofReal_integral_eq_lintegral_ofReal hsum_int
            (Filter.Eventually.of_forall fun σ₂ => add_nonneg (sq_nonneg _) (add_nonneg (mul_nonneg (by positivity) (hObj.nonneg _)) htail_nn)),
            integral_add hX'_int (integrable_const _), integral_const, probReal_univ, one_smul,
            ← ENNReal.ofReal_add (henergy_nn k st) hC_step_nn]
          refine ENNReal.ofReal_le_ofReal ?_
          dsimp only [energyPot, tailSum] at *
          linarith only [h1step]
        have : IsProbabilityMeasure (canMeasure ((iterKernel Ks k).toBM s₀) f) := isProbabilityMeasure_canMeasure _ hf
        calc _ ≤ ∫⁻ σ₁, (ENNReal.ofReal (energyPot k ((iterKernel Ks k).output s₀ σ₁)) + ENNReal.ofReal C_step)
              ∂canMeasure ((iterKernel Ks k).toBM s₀) f := lintegral_mono hinner
          _ = (∫⁻ σ₁, ENNReal.ofReal (energyPot k ((iterKernel Ks k).output s₀ σ₁))
                ∂canMeasure ((iterKernel Ks k).toBM s₀) f) + ENNReal.ofReal C_step := by
              rw [lintegral_add_right _ measurable_const, lintegral_const, measure_univ, mul_one]
          _ ≤ ENNReal.ofReal (‖y - v‖ ^ 2 + (k : ℝ) * C_step) + ENNReal.ofReal C_step :=
              add_le_add (ihk hkn.le) le_rfl
          _ = ENNReal.ofReal (‖y - v‖ ^ 2 + ((k + 1 : ℕ) : ℝ) * C_step) := by
              rw [← ENNReal.ofReal_add (by positivity) hC_step_nn]
              congr 1; push_cast; ring
  -- Extract integrability and expectation of `n⁻¹ ∑ H₁(X_i)` at `k = n`:
  let avgH₁ : Transcript d (samplerBudget P) → ℝ :=
    fun σ => (n : ℝ)⁻¹ * ∑ i : Fin n, H₁ (((samplerTraceKernel P).output s₀ σ).2.2.2.2 i).1
  have havg_meas : Measurable avgH₁ :=
    (Finset.measurable_sum Finset.univ fun i _ =>
      hObj.continuous.measurable.comp (measurable_fst.comp ((measurable_pi_apply i).comp
        (measurable_snd.comp (measurable_snd.comp (measurable_snd.comp
          (measurable_snd.comp ((samplerTraceKernel P).measurable_output_at s₀)))))))).const_mul _
  have havg_nn : ∀ σ, 0 ≤ avgH₁ σ := fun σ =>
    mul_nonneg (inv_nonneg.mpr hn_pos.le) (Finset.sum_nonneg fun i _ => hObj.nonneg _)
  have havg_lint : ∫⁻ σ, ENNReal.ofReal (avgH₁ σ) ∂μn ≤
      ENNReal.ofReal (‖y - v‖ ^ 2 / (2 * τ * (n : ℝ)) + C_step / (2 * τ)) := by
    have hpt : ∀ σ, ENNReal.ofReal (avgH₁ σ) ≤
        ENNReal.ofReal ((2 * τ * (n : ℝ))⁻¹) * ENNReal.ofReal (energyPot n ((samplerTraceKernel P).output s₀ σ)) := fun σ => by
      rw [← ENNReal.ofReal_mul (by positivity)]
      refine ENNReal.ofReal_le_ofReal ?_
      dsimp only [avgH₁, energyPot]
      have hif : ∑ i : Fin n, (if i.1 < n then H₁ (((samplerTraceKernel P).output s₀ σ).2.2.2.2 i).1 else 0) =
          ∑ i : Fin n, H₁ (((samplerTraceKernel P).output s₀ σ).2.2.2.2 i).1 :=
        Finset.sum_congr rfl fun i _ => by simp [i.2]
      rw [hif]
      have hsq_nn : 0 ≤ ‖((samplerTraceKernel P).output s₀ σ).2.1 - v‖ ^ 2 := sq_nonneg _
      have hmul : (2 * τ * (n : ℝ))⁻¹ * (2 * τ * ∑ i : Fin n, H₁ (((samplerTraceKernel P).output s₀ σ).2.2.2.2 i).1) =
          (n : ℝ)⁻¹ * ∑ i : Fin n, H₁ (((samplerTraceKernel P).output s₀ σ).2.2.2.2 i).1 := by
        field_simp [hτ0.ne', hn_pos.ne']
      rw [mul_add, hmul]
      linarith [mul_nonneg (inv_nonneg.mpr (by positivity : 0 ≤ 2 * τ * (n : ℝ))) hsq_nn]
    calc ∫⁻ σ, ENNReal.ofReal (avgH₁ σ) ∂μn
        ≤ ∫⁻ σ, ENNReal.ofReal ((2 * τ * (n : ℝ))⁻¹) * ENNReal.ofReal (energyPot n ((samplerTraceKernel P).output s₀ σ)) ∂μn :=
          lintegral_mono hpt
      _ = ENNReal.ofReal ((2 * τ * (n : ℝ))⁻¹) * ∫⁻ σ, ENNReal.ofReal (energyPot n ((samplerTraceKernel P).output s₀ σ)) ∂μn :=
          lintegral_const_mul _ (ENNReal.measurable_ofReal.comp ((henergy_meas n).comp ((samplerTraceKernel P).measurable_output_at s₀)))
      _ ≤ ENNReal.ofReal ((2 * τ * (n : ℝ))⁻¹) * ENNReal.ofReal (‖y - v‖ ^ 2 + (n : ℝ) * C_step) :=
          mul_le_mul' le_rfl (henergy_ind n le_rfl)
      _ = ENNReal.ofReal (‖y - v‖ ^ 2 / (2 * τ * (n : ℝ)) + C_step / (2 * τ)) := by
          rw [← ENNReal.ofReal_mul (by positivity)]
          congr 1; field_simp [hτ0.ne', hn_pos.ne']
  have ⟨havg_int, havg_le⟩ := integrable_and_integral_le_of_lintegral_ofReal_le havg_meas havg_nn (by positivity) havg_lint
  -- (B) Lyapunov active-cost induction (`c_sc = ((m₀ + 1) * G) / (2 τ)` cancels `H₁(X_k)` identically!):
  let c_sc : ℝ := ((majM0 P : ℝ) + 1) * P.G / (2 * τ)
  have hc_sc_pos : 0 < c_sc := by dsimp [c_sc]; have := P.hG0; positivity
  let c_inc : ℝ := c_sc * C_step + ((majM0 P : ℝ) + 1) * radDelta P.G
  have hc_inc_nn : 0 ≤ c_inc := by
    have : 0 ≤ radDelta P.G := by unfold radDelta; linarith [P.hG0]
    dsimp [c_inc]; positivity
  have hcost_ind : ∀ (k : ℕ), k ≤ n →
      ENNReal.ofReal (∫ σ, (iterKernel Ks k).activeCost s₀ f σ ∂canMeasure ((iterKernel Ks k).toBM s₀) f) +
        ∫⁻ σ, ENNReal.ofReal (c_sc * ‖((iterKernel Ks k).output s₀ σ).2.1 - v‖ ^ 2)
          ∂canMeasure ((iterKernel Ks k).toBM s₀) f ≤
        ENNReal.ofReal (c_sc * ‖y - v‖ ^ 2 + (k : ℝ) * c_inc) := by
    intro k; induction k with
    | zero =>
        intro _
        have : IsProbabilityMeasure (canMeasure ((iterKernel Ks 0).toBM s₀) f) := isProbabilityMeasure_canMeasure _ hf
        have h0c : ∀ σ : Transcript d (gradEstBudget P * 0), (iterKernel Ks 0).activeCost s₀ f σ = 0 := fun _ => by
          simp [iterKernel, HaltingKernel.activeCost]
        have h0x : ∀ σ : Transcript d (gradEstBudget P * 0), ((iterKernel Ks 0).output s₀ σ).2.1 = y := fun _ => rfl
        simp_rw [h0c, integral_zero, ENNReal.ofReal_zero, zero_add, h0x, lintegral_const, measure_univ, mul_one,
          Nat.cast_zero, zero_mul, add_zero]
        exact le_rfl
    | succ k ihk =>
        intro hk1
        have hkn : k < n := Nat.lt_of_succ_le hk1
        let μk := canMeasure ((iterKernel Ks k).toBM s₀) f
        have : IsProbabilityMeasure μk := isProbabilityMeasure_canMeasure _ hf
        change ENNReal.ofReal (∫ σ, ((iterKernel Ks k).comp Ks).activeCost s₀ f σ
              ∂canMeasure (((iterKernel Ks k).comp Ks).toBM s₀) f) +
            ∫⁻ σ, ENNReal.ofReal (c_sc * ‖(((iterKernel Ks k).comp Ks).output s₀ σ).2.1 - v‖ ^ 2)
              ∂canMeasure (((iterKernel Ks k).comp Ks).toBM s₀) f ≤ _
        rw [HaltingKernel.expected_activeCost_comp (iterKernel Ks k) Ks s₀ hf,
          HaltingKernel.lintegral_comp_out (iterKernel Ks k) Ks s₀ hf
            (Φ := fun st => c_sc * ‖st.2.1 - v‖ ^ 2)
            (measurable_const.mul (((measurable_fst.comp measurable_snd).sub measurable_const).norm.pow_const 2))
            (fun _ => mul_nonneg hc_sc_pos.le (sq_nonneg _))]
        have hprev_nn : 0 ≤ ∫ σ₁, (iterKernel Ks k).activeCost s₀ f σ₁ ∂μk :=
          integral_nonneg fun σ₁ => (iterKernel Ks k).activeCost_nonneg s₀ hf σ₁
        have hstep_cost_nn : ∀ σ₁, 0 ≤ ∫ σ₂, Ks.activeCost ((iterKernel Ks k).output s₀ σ₁) f σ₂
            ∂canMeasure (Ks.toBM ((iterKernel Ks k).output s₀ σ₁)) f := fun σ₁ =>
          integral_nonneg fun σ₂ => Ks.activeCost_nonneg _ hf σ₂
        have hstep_cost_bd : ∀ σ₁, ∫ σ₂, Ks.activeCost ((iterKernel Ks k).output s₀ σ₁) f σ₂
            ∂canMeasure (Ks.toBM ((iterKernel Ks k).output s₀ σ₁)) f ≤ (gradEstBudget P : ℝ) := fun σ₁ => by
          have : IsProbabilityMeasure (canMeasure (Ks.toBM ((iterKernel Ks k).output s₀ σ₁)) f) :=
            isProbabilityMeasure_canMeasure _ hf
          calc _ ≤ ∫ _σ₂, (gradEstBudget P : ℝ) ∂canMeasure (Ks.toBM ((iterKernel Ks k).output s₀ σ₁)) f :=
                integral_mono_of_nonneg (Filter.Eventually.of_forall fun σ₂ => Ks.activeCost_nonneg _ hf σ₂)
                  (integrable_const _) (Filter.Eventually.of_forall fun σ₂ => Ks.activeCost_le_budget _ hf σ₂)
            _ = (gradEstBudget P : ℝ) := by simp
        have hstep_cost_int : Integrable (fun σ₁ => ∫ σ₂, Ks.activeCost ((iterKernel Ks k).output s₀ σ₁) f σ₂
            ∂canMeasure (Ks.toBM ((iterKernel Ks k).output s₀ σ₁)) f) μk :=
          Integrable.of_bound
            ((HaltingKernel.measurable_expected_activeCost Ks hf).comp ((iterKernel Ks k).measurable_output_at s₀)).aestronglyMeasurable
            (gradEstBudget P : ℝ) (Filter.Eventually.of_forall fun σ₁ => by
              rw [Real.norm_eq_abs, abs_of_nonneg (hstep_cost_nn σ₁)]; exact hstep_cost_bd σ₁)
        rw [ENNReal.ofReal_add hprev_nn (integral_nonneg hstep_cost_nn),
          MeasureTheory.ofReal_integral_eq_lintegral_ofReal hstep_cost_int (Filter.Eventually.of_forall hstep_cost_nn),
          add_assoc]
        have hadd_lint : (∫⁻ σ₁, ENNReal.ofReal (∫ σ₂, Ks.activeCost ((iterKernel Ks k).output s₀ σ₁) f σ₂
              ∂canMeasure (Ks.toBM ((iterKernel Ks k).output s₀ σ₁)) f) ∂μk) +
            (∫⁻ τ₁, (∫⁻ τ₂, ENNReal.ofReal (c_sc * ‖(Ks.output ((iterKernel Ks k).output s₀ τ₁) τ₂).2.1 - v‖ ^ 2)
              ∂canMeasure (Ks.toBM ((iterKernel Ks k).output s₀ τ₁)) f) ∂μk) =
            ∫⁻ σ₁, (ENNReal.ofReal (∫ σ₂, Ks.activeCost ((iterKernel Ks k).output s₀ σ₁) f σ₂
                ∂canMeasure (Ks.toBM ((iterKernel Ks k).output s₀ σ₁)) f) +
              (∫⁻ σ₂, ENNReal.ofReal (c_sc * ‖(Ks.output ((iterKernel Ks k).output s₀ σ₁) σ₂).2.1 - v‖ ^ 2)
                ∂canMeasure (Ks.toBM ((iterKernel Ks k).output s₀ σ₁)) f)) ∂μk :=
          (lintegral_add_left (ENNReal.measurable_ofReal.comp
            ((HaltingKernel.measurable_expected_activeCost Ks hf).comp ((iterKernel Ks k).measurable_output_at s₀))) _).symm
        change ENNReal.ofReal (∫ σ₁, (iterKernel Ks k).activeCost s₀ f σ₁ ∂μk) +
          ((∫⁻ σ₁, ENNReal.ofReal (∫ σ₂, Ks.activeCost ((iterKernel Ks k).output s₀ σ₁) f σ₂
              ∂canMeasure (Ks.toBM ((iterKernel Ks k).output s₀ σ₁)) f) ∂μk) +
            (∫⁻ τ₁, (∫⁻ τ₂, ENNReal.ofReal (c_sc * ‖(Ks.output ((iterKernel Ks k).output s₀ τ₁) τ₂).2.1 - v‖ ^ 2)
              ∂canMeasure (Ks.toBM ((iterKernel Ks k).output s₀ τ₁)) f) ∂μk)) ≤ _
        rw [hadd_lint]
        have hcomb : ∀ σ₁ : Transcript d (gradEstBudget P * k),
            ENNReal.ofReal (∫ σ₂, Ks.activeCost ((iterKernel Ks k).output s₀ σ₁) f σ₂
                ∂canMeasure (Ks.toBM ((iterKernel Ks k).output s₀ σ₁)) f) +
              (∫⁻ σ₂, ENNReal.ofReal (c_sc * ‖(Ks.output ((iterKernel Ks k).output s₀ σ₁) σ₂).2.1 - v‖ ^ 2)
                ∂canMeasure (Ks.toBM ((iterKernel Ks k).output s₀ σ₁)) f) ≤
            ENNReal.ofReal (c_sc * ‖((iterKernel Ks k).output s₀ σ₁).2.1 - v‖ ^ 2) + ENNReal.ofReal c_inc := fun σ₁ => by
          set st := (iterKernel Ks k).output s₀ σ₁
          have hinv := iterKernel_sampler_inv P n (m_f, A, y) k hkn.le σ₁
          have hst1 : st.1 = (m_f, A, y) := hinv.1
          dsimp only [Ks]; rw [samplerStepKernel_toBM, hst1]
          let μx := canMeasure ((gradEstKernel P).toBM (m_f, A, st.2.1)) f
          have : IsProbabilityMeasure μx := isProbabilityMeasure_canMeasure _ hf
          have ⟨hX'_int, h1step⟩ := samplerStep_one_step_energy P hL500 hf (y := y) hObj st.2.1
            ⟨(hge st.2.1).1, (hge st.2.1).2.1, (hge st.2.1).2.2.1, (hge st.2.1).2.2.2.1⟩
          have hcost_x : ∫ σ₂, (samplerStepKernel P n).activeCost st f σ₂ ∂μx ≤
              ((majM0 P : ℝ) + 1) * (P.G * H₁ st.2.1 + radDelta P.G) := by
            have heq : ∀ σ₂, (samplerStepKernel P n).activeCost st f σ₂ =
                (gradEstKernel P).activeCost (m_f, A, st.2.1) f σ₂ := fun σ₂ => by
              rw [samplerStepKernel_activeCost, hst1]
            simp_rw [heq]; exact (hge st.2.1).2.2.2.2
          have hX'_eq : ∀ σ₂, ((samplerStepKernel P n).output st σ₂).2.1 =
              st.2.1 - τ • (st.2.1 - y + ((gradEstKernel P).output (m_f, A, st.2.1) σ₂).1) := fun σ₂ => by
            rw [samplerStepKernel_output]; dsimp only [samplerStepUpdate]; rw [hst1]
          simp_rw [hX'_eq]
          rw [← MeasureTheory.ofReal_integral_eq_lintegral_ofReal (hX'_int.const_mul c_sc)
            (Filter.Eventually.of_forall fun _ => mul_nonneg hc_sc_pos.le (sq_nonneg _)),
            integral_const_mul,
            ← ENNReal.ofReal_add (integral_nonneg fun σ₂ => (samplerStepKernel P n).activeCost_nonneg st hf σ₂)
              (mul_nonneg hc_sc_pos.le (integral_nonneg fun _ => sq_nonneg _)),
            ← ENNReal.ofReal_add (mul_nonneg hc_sc_pos.le (sq_nonneg _)) hc_inc_nn]
          refine ENNReal.ofReal_le_ofReal ?_
          have hmul_e := mul_le_mul_of_nonneg_left h1step hc_sc_pos.le
          have hcancel : c_sc * (2 * τ * H₁ st.2.1) = ((majM0 P : ℝ) + 1) * P.G * H₁ st.2.1 := by
            dsimp [c_sc]; field_simp [hτ0.ne']
          dsimp only [c_inc]
          linarith only [hcost_x, hmul_e, hcancel,
            show ((majM0 P : ℝ) + 1) * (P.G * H₁ st.2.1 + radDelta P.G) =
              ((majM0 P : ℝ) + 1) * P.G * H₁ st.2.1 + ((majM0 P : ℝ) + 1) * radDelta P.G by ring]
        calc _ ≤ ENNReal.ofReal (∫ σ₁, (iterKernel Ks k).activeCost s₀ f σ₁ ∂μk) +
              ∫⁻ σ₁, (ENNReal.ofReal (c_sc * ‖((iterKernel Ks k).output s₀ σ₁).2.1 - v‖ ^ 2) + ENNReal.ofReal c_inc) ∂μk :=
              add_le_add le_rfl (lintegral_mono hcomb)
          _ = ENNReal.ofReal (∫ σ₁, (iterKernel Ks k).activeCost s₀ f σ₁ ∂μk) +
              (∫⁻ σ₁, ENNReal.ofReal (c_sc * ‖((iterKernel Ks k).output s₀ σ₁).2.1 - v‖ ^ 2) ∂μk) + ENNReal.ofReal c_inc := by
              rw [lintegral_add_right _ measurable_const, lintegral_const, measure_univ, mul_one, add_assoc]
          _ ≤ ENNReal.ofReal (c_sc * ‖y - v‖ ^ 2 + (k : ℝ) * c_inc) + ENNReal.ofReal c_inc :=
              add_le_add (ihk hkn.le) le_rfl
          _ = ENNReal.ofReal (c_sc * ‖y - v‖ ^ 2 + ((k + 1 : ℕ) : ℝ) * c_inc) := by
              rw [← ENNReal.ofReal_add (by positivity) hc_inc_nn]; congr 1; push_cast; ring
  have hcost_n_enn : ENNReal.ofReal (∫ σ, (samplerTraceKernel P).activeCost s₀ f σ ∂μn) ≤
      ENNReal.ofReal (c_sc * ‖y - v‖ ^ 2 + (n : ℝ) * c_inc) :=
    le_trans le_self_add (hcost_ind n le_rfl)
  have hcost_n : ∫ σ, (samplerTraceKernel P).activeCost s₀ f σ ∂μn ≤
      c_sc * ‖y - v‖ ^ 2 + (n : ℝ) * c_inc :=
    (ENNReal.ofReal_le_ofReal_iff (by positivity)).mp hcost_n_enn
  -- Simplify `c_sc * ‖y - v‖² + n * c_inc ≤ 12 d R² κ² L^{208} / G * (1 + J)`:
  have hcost_final : c_sc * ‖y - v‖ ^ 2 + (n : ℝ) * c_inc ≤
      12 * (d : ℝ) * P.R ^ 2 * P.κ ^ 2 * P.L ^ 208 / P.G * (1 + J) := by
    have hfactor : c_sc * ‖y - v‖ ^ 2 + (n : ℝ) * c_inc =
        (((majM0 P : ℝ) + 1) * P.G * (n : ℝ)) *
          (‖y - v‖ ^ 2 / (2 * τ * (n : ℝ)) + C_step / (2 * τ) + radDelta P.G / P.G) := by
      dsimp [c_inc, c_sc]; field_simp [hτ0.ne', hn_pos.ne', P.hG0.ne']; ring
    have hrad : radDelta P.G / P.G = (10 : ℝ) ^ (-5 : ℤ) := by
      unfold radDelta; field_simp [P.hG0.ne']; norm_num
    have hbrack : ‖y - v‖ ^ 2 / (2 * τ * (n : ℝ)) + C_step / (2 * τ) + radDelta P.G / P.G ≤
        (12 / 10 : ℝ) * (1 + J) := by
      have h10 : (10 : ℝ) ^ (-5 : ℤ) = 1 / 100000 := by norm_num
      rw [hrad, h10]; rw [h10] at hscalar_bd; linarith only [hscalar_bd, hJ_nn]
    have hpref : ((majM0 P : ℝ) + 1) * P.G * (n : ℝ) ≤
        10 * (d : ℝ) * P.R ^ 2 * P.κ ^ 2 * P.L ^ 208 / P.G := by
      have hm1 := majM0_add_one_le P
      have hn1 := samplerSteps_le_explicit P
      have hfine : fineA P ^ 2 = P.R ^ 2 * P.κ ^ 2 := by unfold fineA; rw [mul_pow]
      rw [hfine] at hn1
      have hG0 := P.hG0; have hL0 := P.L_pos; have hR0 := P.R_pos
      have hκ0 : 0 < P.κ := by unfold StageParams.κ; have := P.d_pos; positivity
      calc ((majM0 P : ℝ) + 1) * P.G * (n : ℝ)
          ≤ (5 * P.L ^ 6) * P.G * (2 * (d : ℝ) * (P.R ^ 2 * P.κ ^ 2) * P.L ^ 202 / P.G ^ 2) :=
            mul_le_mul (mul_le_mul_of_nonneg_right hm1 P.hG0.le) hn1 (Nat.cast_nonneg _) (by positivity)
        _ = 10 * (d : ℝ) * P.R ^ 2 * P.κ ^ 2 * P.L ^ 208 / P.G := by field_simp [P.hG0.ne']; ring
    rw [hfactor]
    have hG0 := P.hG0; have hL0 := P.L_pos; have hR0 := P.R_pos
    have hκ0 : 0 < P.κ := by unfold StageParams.κ; have := P.d_pos; positivity
    calc _ ≤ (10 * (d : ℝ) * P.R ^ 2 * P.κ ^ 2 * P.L ^ 208 / P.G) * ((12 / 10 : ℝ) * (1 + J)) :=
          mul_le_mul hpref hbrack (by rw [hrad]; positivity) (by positivity)
      _ = 12 * (d : ℝ) * P.R ^ 2 * P.κ ^ 2 * P.L ^ 208 / P.G * (1 + J) := by ring
  exact ⟨le_trans havg_le hscalar_bd, havg_int, le_trans hcost_n hcost_final⟩

end SamplerCostAndFinal

/-! ### Part 5: Master Public Theorems (`cutoffH1_smoothConvexObj`, `samplerKernel_spec`, `finalAvgKernel_spec`) -/

section MasterSamplerTheorems

variable {d : ℕ}

/-- Convenience constructor packaging `cutoffH_properties` + `cutoffH1_properties` into a
`SmoothConvexObj` for `cutoffH1 P f m_f A`. -/
lemma cutoffH1_smoothConvexObj (P : StageParams d)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} {m_f : EuclideanSpace ℝ (Fin d)} {A : Matrix (Fin d) (Fin d) ℝ}
    (hf0 : ∀ z, radMin f P.G ≤ cutoffH P f m_f A z)
    (hfd : ∀ z, HasFDerivAt (cutoffH P f m_f A) (innerSL ℝ (cutoffHGrad P f m_f A z)) z)
    (hconv : ConvexOn ℝ Set.univ (cutoffH P f m_f A))
    (hgn : ∀ z, ‖cutoffHGrad P f m_f A z‖ ≤ 20 * fineA P * P.L)
    (hgl : ∀ z₁ z₂, ‖cutoffHGrad P f m_f A z₁ - cutoffHGrad P f m_f A z₂‖ ≤
      500 * fineA P ^ 2 * P.L ^ 10 * ‖z₁ - z₂‖) :
    SmoothConvexObj (cutoffH1 P f m_f A) (cutoffH1Grad P f m_f A)
      (20 * fineA P * P.L / P.G) (500 * fineA P ^ 2 * P.L ^ 10 / P.G) := by
  have ⟨hnn, hfd1, hconv1, hgn1, hgl1⟩ := cutoffH1_properties hf0 hfd hconv hgn hgl
  have hA0 := fineA_pos P; have hL0 := P.L_pos; have hG0 := P.hG0
  exact ⟨by positivity, by positivity, hnn, hfd1, hconv1, hgn1, hgl1⟩

/-- **Master Section 7.3–7.4 Force-Sampler Specification (`samplerKernel_spec`, `main.tex` Eqs. `eq:force` & Sec. 7.4)**:
For a universal constant `C₀_sp ≥ 500000`, on ANY `GoodFrame P f c m_f A`, for EVERY center `y : ℝ^d`,
EVERY bounded set `S₀ ∋ 0` of radius `≤ K` with Gaussian width `w(S₀) ≤ √d L¹⁰`, and EVERY unit/sub-unit
direction `u_dir` (`‖u_dir‖ ≤ 1`), letting `g_y = x̄_y - y = -∇ J(y)` and `err = a_y - g_y`:
1. With conditional probability `≥ 1 - exp(-L)`:
   `‖err‖ ≤ 1`, `K |⟨u_dir, err⟩| ≤ 10⁻¹³`, and `sup_{v ∈ S₀} |⟨err, v⟩| ≤ 10⁻¹³`,
2. Expected active play cost is at most `12 d R² κ² L^{208} / G * (1 + J(y))`. -/
theorem samplerKernel_spec :
    ∃ C₀_sp : ℝ, 500000 ≤ C₀_sp ∧
      ∀ {d : ℕ} (P : StageParams d), C₀_sp ≤ P.C₀ →
        ∀ {f : EuclideanSpace ℝ (Fin d) → ℝ}, IsConvexBoundedLoss f →
          ∀ {c m_f : EuclideanSpace ℝ (Fin d)} {A : Matrix (Fin d) (Fin d) ℝ},
            GoodFrame P f c m_f A →
              ∀ (y : EuclideanSpace ℝ (Fin d))
                (S₀ : Set (EuclideanSpace ℝ (Fin d))),
                (0 : EuclideanSpace ℝ (Fin d)) ∈ S₀ →
                (∀ v ∈ S₀, ‖v‖ ≤ (P.K : ℝ)) →
                gaussWidth S₀ ≤ Real.sqrt (d : ℝ) * P.L ^ 10 →
                ∀ (u_dir : EuclideanSpace ℝ (Fin d)), ‖u_dir‖ ≤ 1 →
                  let a : GradIn d := (m_f, A, y)
                  let μ := canMeasure ((samplerKernel P).toBM a) f
                  let g_y := gibbsMean (cutoffH1 P f m_f A) (potTheta P) y - y
                  let err : Transcript d (samplerBudget P) → EuclideanSpace ℝ (Fin d) :=
                    fun τ => (samplerKernel P).output a τ - g_y
                  (μ {τ | ¬(‖err τ‖ ≤ 1 ∧ (P.K : ℝ) * |inner ℝ u_dir (err τ)| ≤ (10 : ℝ) ^ (-13 : ℤ) ∧
                      symmSuppFunc S₀ (err τ) ≤ (10 : ℝ) ^ (-13 : ℤ))}).toReal ≤ Real.exp (-P.L) ∧
                  ∫ τ, (samplerKernel P).activeCost a f τ ∂μ ≤
                    12 * (d : ℝ) * P.R ^ 2 * P.κ ^ 2 * P.L ^ 208 / P.G *
                      (1 + potJ (cutoffH1 P f m_f A) (potTheta P) y) := by
  obtain ⟨C₀_cut, hC_cut5, hcut⟩ := cutoffH_properties
  obtain ⟨C₀_ge, hC_ge5, hge_all⟩ := gradEstKernel_spec
  refine ⟨max C₀_cut C₀_ge, le_trans hC_cut5 (le_max_left _ _),
    fun {d} P hC₀ {f} hf {c m_f} {A} hgf y S₀ h0S hS₀_bd hS₀_w u_dir hu_dir => ?_⟩
  have hC_cut : C₀_cut ≤ P.C₀ := le_trans (le_max_left _ _) hC₀
  have hC_ge : C₀_ge ≤ P.C₀ := le_trans (le_max_right _ _) hC₀
  have hL500 : 500000 ≤ P.L := le_trans (le_trans hC_cut5 hC_cut) P.L_ge_C0
  have ⟨_, _, _, _, _, hf0, hfd, hconv, hgn, hgl⟩ := hcut P hC_cut hf hgf
  have hObj := cutoffH1_smoothConvexObj P hf0 hfd hconv hgn hgl
  have hge := hge_all P hC_ge hf hgf
  refine ⟨samplerKernel_force_spec P hL500 hf hObj (fun z => ⟨(hge z).1, (hge z).2.1, (hge z).2.2.1⟩)
      h0S hS₀_bd hS₀_w hu_dir, ?_⟩
  have htoBM : (samplerKernel P).toBM (m_f, A, y) = (samplerTraceKernel P).toBM (samplerInit (samplerSteps P) (m_f, A, y)) := by
    unfold samplerKernel; rw [HaltingKernel.toBM_mapOut, HaltingKernel.toBM_comapIn]
  have hcost_eq : ∀ τ, (samplerKernel P).activeCost (m_f, A, y) f τ =
      (samplerTraceKernel P).activeCost (samplerInit (samplerSteps P) (m_f, A, y)) f τ := fun τ => by
    unfold samplerKernel; rw [HaltingKernel.activeCost_mapOut, HaltingKernel.activeCost_comapIn]
  simp_rw [htoBM, hcost_eq]
  exact (samplerTrace_energy_and_cost P hL500 hf hObj hge).2.2

/-- **Master Section 7.4 Final Averaging Point Specification (`finalAvgKernel_spec`, `main.tex` lines 1688–1691)**:
Running `finalAvgKernel P` from `(m_f, A, y)` on any `GoodFrame P f c m_f A` outputs a point in `UnitBall d`
satisfying:
1. Expected suboptimality `E[f(x_out) - f_*] ≤ G ((1 + 10⁻⁴) J(y) + 10⁻⁴)`,
2. Expected active play cost `≤ 12 d R² κ² L^{208} / G * (1 + J(y))`. -/
theorem finalAvgKernel_spec :
    ∃ C₀_fa : ℝ, 500000 ≤ C₀_fa ∧
      ∀ {d : ℕ} (P : StageParams d), C₀_fa ≤ P.C₀ →
        ∀ {f : EuclideanSpace ℝ (Fin d) → ℝ}, IsConvexBoundedLoss f →
          ∀ {c m_f : EuclideanSpace ℝ (Fin d)} {A : Matrix (Fin d) (Fin d) ℝ},
            GoodFrame P f c m_f A →
              ∀ y : EuclideanSpace ℝ (Fin d),
                let a : GradIn d := (m_f, A, y)
                let μ := canMeasure ((finalAvgKernel P).toBM a) f
                (∀ τ, (finalAvgKernel P).output a τ ∈ UnitBall d) ∧
                (∫ τ, (f ((finalAvgKernel P).output a τ) - ⨅ x : UnitBall d, f x.1) ∂μ ≤
                  P.G * ((1 + (10 : ℝ) ^ (-4 : ℤ)) * potJ (cutoffH1 P f m_f A) (potTheta P) y +
                    (10 : ℝ) ^ (-4 : ℤ))) ∧
                (∫ τ, (finalAvgKernel P).activeCost a f τ ∂μ ≤
                  12 * (d : ℝ) * P.R ^ 2 * P.κ ^ 2 * P.L ^ 208 / P.G *
                    (1 + potJ (cutoffH1 P f m_f A) (potTheta P) y)) := by
  obtain ⟨C₀_cut, hC_cut5, hcut⟩ := cutoffH_properties
  obtain ⟨C₀_ge, hC_ge5, hge_all⟩ := gradEstKernel_spec
  refine ⟨max C₀_cut C₀_ge, le_trans hC_cut5 (le_max_left _ _),
    fun {d} P hC₀ {f} hf {c m_f} {A} hgf y => ?_⟩
  have hC_cut : C₀_cut ≤ P.C₀ := le_trans (le_max_left _ _) hC₀
  have hC_ge : C₀_ge ≤ P.C₀ := le_trans (le_max_right _ _) hC₀
  have hL500 : 500000 ≤ P.L := le_trans (le_trans hC_cut5 hC_cut) P.L_ge_C0
  have ⟨_, _, _, _, h_ge_f, hf0, hfd, hconv, hgn, hgl⟩ := hcut P hC_cut hf hgf
  have hObj := cutoffH1_smoothConvexObj P hf0 hfd hconv hgn hgl
  have hge := hge_all P hC_ge hf hgf
  let n := samplerSteps P
  let s₀ := samplerInit n (m_f, A, y)
  have htoBM : (finalAvgKernel P).toBM (m_f, A, y) = (samplerTraceKernel P).toBM s₀ := by
    unfold finalAvgKernel; rw [HaltingKernel.toBM_mapOut, HaltingKernel.toBM_comapIn]
  have hcost_eq : ∀ τ, (finalAvgKernel P).activeCost (m_f, A, y) f τ =
      (samplerTraceKernel P).activeCost s₀ f τ := fun τ => by
    unfold finalAvgKernel; rw [HaltingKernel.activeCost_mapOut, HaltingKernel.activeCost_comapIn]
  have ⟨havg_le, havg_int, hcost_le⟩ := samplerTrace_energy_and_cost P hL500 hf (y := y) hObj hge
  refine ⟨fun τ => finalAvgKernel_out_mem P _, ?_, ?_⟩
  · -- Suboptimality via Jensen on `cutoffH1` + `h_ge_f` + `radMin_bounds`:
    let μn := canMeasure ((samplerTraceKernel P).toBM s₀) f
    have : IsProbabilityMeasure μn := isProbabilityMeasure_canMeasure _ hf
    have hn_pos : (0 : ℝ) < n := Nat.cast_pos.mpr (samplerSteps_pos P)
    have hpt_sub : ∀ τ, f ((finalAvgKernel P).output (m_f, A, y) τ) - (⨅ x : UnitBall d, f x.1) ≤
        P.G * ((n : ℝ)⁻¹ * ∑ i : Fin n, cutoffH1 P f m_f A (((samplerTraceKernel P).output s₀ τ).2.2.2.2 i).1) +
          radDelta P.G := fun τ => by
      set st := (samplerTraceKernel P).output s₀ τ
      have hinv : SamplerInv P n (m_f, A, y) n st := iterKernel_sampler_inv P n (m_f, A, y) n le_rfl τ
      have hout : (finalAvgKernel P).output (m_f, A, y) τ =
          radProj P.G (m_f + matApply A (P.R • ((n : ℝ)⁻¹ • st.2.2.1))) := by
        unfold finalAvgKernel
        rw [HaltingKernel.output_mapOut, HaltingKernel.output_comapIn]
        change radProj P.G (st.1.1 + matApply st.1.2.1 (P.R • ((n : ℝ)⁻¹ • st.2.2.1))) = _
        rw [hinv.1]
      rw [hout]
      set xbar := (n : ℝ)⁻¹ • st.2.2.1
      have hxbar_sum : xbar = ∑ i : Fin n, (n : ℝ)⁻¹ • (st.2.2.2.2 i).1 := by
        dsimp [xbar]; rw [hinv.2.2.1, Finset.smul_sum]
        refine Finset.sum_congr rfl fun i _ => by simp [i.2]
      have hjens : cutoffH1 P f m_f A xbar ≤
          (n : ℝ)⁻¹ * ∑ i : Fin n, cutoffH1 P f m_f A (st.2.2.2.2 i).1 := by
        rw [hxbar_sum]
        have h1 := hObj.convex.map_sum_le (t := Finset.univ)
          (w := fun _ : Fin n => (n : ℝ)⁻¹) (p := fun i : Fin n => (st.2.2.2.2 i).1)
          (fun _ _ => inv_nonneg.mpr hn_pos.le)
          (by simp [hn_pos.ne'])
          (fun _ _ => Set.mem_univ _)
        simpa [Finset.mul_sum] using h1
      have hH_eq : cutoffH P f m_f A xbar = P.G * cutoffH1 P f m_f A xbar + radMin f P.G := by
        unfold cutoffH1; field_simp [P.hG0.ne']; ring
      have hf_le : f (radProj P.G (m_f + matApply A (P.R • xbar))) ≤ P.G * cutoffH1 P f m_f A xbar + radMin f P.G := by
        rw [← hH_eq]; exact h_ge_f xbar
      have hrad_gap := (radMin_bounds hf P.hG0 P.hG1).2.2
      have hG_j := mul_le_mul_of_nonneg_left hjens P.hG0.le
      linarith only [hf_le, hrad_gap, hG_j]
    have hgap_int : Integrable (fun τ => f ((finalAvgKernel P).output (m_f, A, y) τ) - ⨅ x : UnitBall d, f x.1) μn := by
      have hm : Measurable (fun τ => f ((finalAvgKernel P).output (m_f, A, y) τ) - ⨅ x : UnitBall d, f x.1) :=
        (hf.1.comp ((finalAvgKernel P).measurable_output_at (m_f, A, y))).sub measurable_const
      refine Integrable.of_bound hm.aestronglyMeasurable 2 (Filter.Eventually.of_forall fun τ => ?_)
      have hfb := hf.2.2 _ (show (finalAvgKernel P).output (m_f, A, y) τ ∈ UnitBall d from finalAvgKernel_out_mem P _)
      have hbdd : BddBelow (Set.range fun x : UnitBall d => f x.1) :=
        ⟨0, by rintro _ ⟨x, rfl⟩; exact (hf.2.2 x.1 x.2).1⟩
      have hinf0 : 0 ≤ ⨅ x : UnitBall d, f x.1 := Real.iInf_nonneg fun x => (hf.2.2 x.1 x.2).1
      have hinf1 : ⨅ x : UnitBall d, f x.1 ≤ 1 := le_trans (ciInf_le hbdd ⟨0, zero_mem_unitBall⟩) (hf.2.2 0 zero_mem_unitBall).2
      rw [Real.norm_eq_abs, abs_le]; constructor <;> linarith
    change ∫ τ, (f ((finalAvgKernel P).output (m_f, A, y) τ) - ⨅ x : UnitBall d, f x.1)
        ∂canMeasure ((finalAvgKernel P).toBM (m_f, A, y)) f ≤ _
    rw [htoBM]
    calc ∫ τ, (f ((finalAvgKernel P).output (m_f, A, y) τ) - ⨅ x : UnitBall d, f x.1) ∂μn
        ≤ ∫ τ, (P.G * ((n : ℝ)⁻¹ * ∑ i : Fin n, cutoffH1 P f m_f A (((samplerTraceKernel P).output s₀ τ).2.2.2.2 i).1) +
            radDelta P.G) ∂μn := integral_mono hgap_int ((havg_int.const_mul P.G).add (integrable_const _)) hpt_sub
      _ = P.G * (∫ τ, ((n : ℝ)⁻¹ * ∑ i : Fin n, cutoffH1 P f m_f A (((samplerTraceKernel P).output s₀ τ).2.2.2.2 i).1) ∂μn) +
            radDelta P.G := by
          rw [integral_add (havg_int.const_mul P.G) (integrable_const _), integral_const_mul,
            integral_const, probReal_univ, one_smul]
      _ ≤ P.G * ((1 + (10 : ℝ) ^ (-5 : ℤ)) * potJ (cutoffH1 P f m_f A) (potTheta P) y + (10 : ℝ) ^ (-5 : ℤ)) +
            P.G / 100000 := by
          have h1 := mul_le_mul_of_nonneg_left havg_le P.hG0.le
          unfold radDelta; linarith
      _ ≤ P.G * ((1 + (10 : ℝ) ^ (-4 : ℤ)) * potJ (cutoffH1 P f m_f A) (potTheta P) y + (10 : ℝ) ^ (-4 : ℤ)) := by
          have hJ_nn : 0 ≤ potJ (cutoffH1 P f m_f A) (potTheta P) y := by
            have h1 := potJ_entropy_lower hObj (potTheta_pos P) y
            unfold potV at h1; linarith [hObj.nonneg (gibbsMean (cutoffH1 P f m_f A) (potTheta P) y),
              sq_nonneg ‖gibbsMean (cutoffH1 P f m_f A) (potTheta P) y - y‖]
          have h1 : (1 + (10 : ℝ) ^ (-5 : ℤ)) * potJ (cutoffH1 P f m_f A) (potTheta P) y + (10 : ℝ) ^ (-5 : ℤ) + 1 / 100000 ≤
              (1 + (10 : ℝ) ^ (-4 : ℤ)) * potJ (cutoffH1 P f m_f A) (potTheta P) y + (10 : ℝ) ^ (-4 : ℤ) := by
            norm_num at *; linarith
          have h2 := mul_le_mul_of_nonneg_left h1 P.hG0.le
          linarith [show P.G * ((1 + (10 : ℝ) ^ (-5 : ℤ)) * potJ (cutoffH1 P f m_f A) (potTheta P) y + (10 : ℝ) ^ (-5 : ℤ)) +
              P.G / 100000 = P.G * ((1 + (10 : ℝ) ^ (-5 : ℤ)) * potJ (cutoffH1 P f m_f A) (potTheta P) y + (10 : ℝ) ^ (-5 : ℤ) + 1 / 100000) by ring]
  · simp_rw [htoBM, hcost_eq]; exact hcost_le

end MasterSamplerTheorems

end ML2BCO
