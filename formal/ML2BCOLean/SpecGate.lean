module

public import ML2BCOLean.StochasticMain
public import ML2BCOLean.ShortHorizon

/-!
# Native `rfl` Specification Gates for All Headline Theorems

This file provides a zero-smuggling, raw-Mathlib specification firewall for every headline theorem
in *"A Dimension Gap in Bandit Convex Optimization: Stochastic versus Adversarial Regret"*
(Qian Peng & Peiwei Wu):

1. **Part 1 (23 `rfl` Primitive Unfolding Gates)**: Verifies by definitional equality (`rfl`) that
   every domain, loss-class, transcript-recursion, regret, and minimax definition (`UnitBall`,
   `IsConvexBoundedLoss`, `IsOneEighthLipschitz`, `HasCommonMinimizer`, `IsObliviousSeq`,
   `IsRestrictedObliviousSeq`, `playPrefix` (base & step), `playAction`, `playObs`, `histPrefix`
   (base & step), `histAction`, `stepAction`, `staticRegret`, `expectedObliviousRegret`,
   `adversarialMinimax`, `adversarialMinimaxRestricted`, `IsRestrictedLossLaw`,
   `expectedStochasticRegret`, `stochasticMinimax`, `stochasticMinimaxRestricted`,
   `expectedPseudoRegret`) expands verbatim to raw Mathlib terms.
2. **Part 2 (Direct Kernel `isDefEq` Headline Bindings & Exported Theorems)**: Restates every
   headline theorem directly against raw Mathlib types (with minimax/regret primitives locked by
   Part 1 `rfl` gates and key definitions unfolded inline) and binds each directly to the proven
   term in `LowerBounds`, `ShortHorizon`, and `StochasticMain` via kernel `isDefEq` (plus an
   explicit `rfl` type-equality gate `specGate_eq_thm_main_law`), exported for 4-kernel checking.
-/

@[expose] public section

open MeasureTheory ProbabilityTheory Filter Topology
open scoped BigOperators

namespace ML2BCOSpecGate

open ML2BCO

/-! ### Part 1: Definitional (`rfl`) Unfolding of All Game & Regret Primitives -/

theorem gate_def_UnitBall (d : ℕ) :
    UnitBall d = Metric.closedBall (0 : EuclideanSpace ℝ (Fin d)) 1 := rfl

theorem gate_def_IsConvexBoundedLoss {d : ℕ} (f : EuclideanSpace ℝ (Fin d) → ℝ) :
    IsConvexBoundedLoss f =
      (Measurable f ∧
       ConvexOn ℝ (Metric.closedBall (0 : EuclideanSpace ℝ (Fin d)) 1) f ∧
       ∀ x ∈ Metric.closedBall (0 : EuclideanSpace ℝ (Fin d)) 1, 0 ≤ f x ∧ f x ≤ 1) := rfl

theorem gate_def_IsOneEighthLipschitz {d : ℕ} (f : EuclideanSpace ℝ (Fin d) → ℝ) :
    IsOneEighthLipschitz f =
      (∀ x ∈ Metric.closedBall (0 : EuclideanSpace ℝ (Fin d)) 1,
       ∀ y ∈ Metric.closedBall (0 : EuclideanSpace ℝ (Fin d)) 1,
         |f x - f y| ≤ (1 / 8 : ℝ) * ‖x - y‖) := rfl

theorem gate_def_HasCommonMinimizer {d T : ℕ} (f : Fin T → EuclideanSpace ℝ (Fin d) → ℝ) :
    HasCommonMinimizer f =
      (∃ xStar ∈ Metric.closedBall (0 : EuclideanSpace ℝ (Fin d)) 1,
        ∀ t : Fin T, ∀ x ∈ Metric.closedBall (0 : EuclideanSpace ℝ (Fin d)) 1,
          f t xStar ≤ f t x) := rfl

theorem gate_def_IsObliviousSeq {d T : ℕ} (f : Fin T → EuclideanSpace ℝ (Fin d) → ℝ) :
    IsObliviousSeq f =
      (∀ t : Fin T,
        Measurable (f t) ∧
        ConvexOn ℝ (Metric.closedBall (0 : EuclideanSpace ℝ (Fin d)) 1) (f t) ∧
        ∀ x ∈ Metric.closedBall (0 : EuclideanSpace ℝ (Fin d)) 1, 0 ≤ f t x ∧ f t x ≤ 1) := rfl

theorem gate_def_IsRestrictedObliviousSeq {d T : ℕ} (f : Fin T → EuclideanSpace ℝ (Fin d) → ℝ) :
    IsRestrictedObliviousSeq f =
      ((∀ t : Fin T,
          Measurable (f t) ∧
          ConvexOn ℝ (Metric.closedBall (0 : EuclideanSpace ℝ (Fin d)) 1) (f t) ∧
          ∀ x ∈ Metric.closedBall (0 : EuclideanSpace ℝ (Fin d)) 1, 0 ≤ f t x ∧ f t x ≤ 1) ∧
       (∀ t : Fin T,
          ∀ x ∈ Metric.closedBall (0 : EuclideanSpace ℝ (Fin d)) 1,
          ∀ y ∈ Metric.closedBall (0 : EuclideanSpace ℝ (Fin d)) 1,
            |f t x - f t y| ≤ (1 / 8 : ℝ) * ‖x - y‖) ∧
       (∃ xStar ∈ Metric.closedBall (0 : EuclideanSpace ℝ (Fin d)) 1,
          ∀ t : Fin T, ∀ x ∈ Metric.closedBall (0 : EuclideanSpace ℝ (Fin d)) 1,
            f t xStar ≤ f t x)) := rfl

theorem gate_def_staticRegret {d T : ℕ} (f : Fin T → EuclideanSpace ℝ (Fin d) → ℝ)
    (Y : Fin T → EuclideanSpace ℝ (Fin d)) :
    staticRegret f Y =
      (∑ t : Fin T, f t (Y t)) -
        ⨅ x : Metric.closedBall (0 : EuclideanSpace ℝ (Fin d)) 1, ∑ t : Fin T, f t x.1 := rfl

theorem gate_def_expectedObliviousRegret {d T : ℕ} (π : Policy d T)
    (f : Fin T → EuclideanSpace ℝ (Fin d) → ℝ) :
    expectedObliviousRegret π f =
      (letI := π.measSeed
       ∫ s, ((∑ t : Fin T, f t (playAction π f s t)) -
         ⨅ x : Metric.closedBall (0 : EuclideanSpace ℝ (Fin d)) 1, ∑ t : Fin T, f t x.1)
         ∂π.seedLaw) := rfl

theorem gate_def_adversarialMinimax (d T : ℕ) :
    adversarialMinimax d T =
      ⨅ π : Policy d T,
        ⨆ f : { f : Fin T → EuclideanSpace ℝ (Fin d) → ℝ // IsObliviousSeq f },
          letI := π.measSeed
          ∫ s, ((∑ t : Fin T, f.1 t (playAction π f.1 s t)) -
            ⨅ x : Metric.closedBall (0 : EuclideanSpace ℝ (Fin d)) 1, ∑ t : Fin T, f.1 t x.1)
            ∂π.seedLaw := rfl

theorem gate_def_adversarialMinimaxRestricted (d T : ℕ) :
    adversarialMinimaxRestricted d T =
      ⨅ π : Policy d T,
        ⨆ f : { f : Fin T → EuclideanSpace ℝ (Fin d) → ℝ // IsRestrictedObliviousSeq f },
          letI := π.measSeed
          ∫ s, ((∑ t : Fin T, f.1 t (playAction π f.1 s t)) -
            ⨅ x : Metric.closedBall (0 : EuclideanSpace ℝ (Fin d)) 1, ∑ t : Fin T, f.1 t x.1)
            ∂π.seedLaw := rfl

theorem gate_def_IsRestrictedLossLaw {d : ℕ} (D : LossLaw d) :
    IsRestrictedLossLaw D =
      (letI := D.measSample
       (∀ᵐ ω ∂D.law,
         ∀ x ∈ Metric.closedBall (0 : EuclideanSpace ℝ (Fin d)) 1,
         ∀ y ∈ Metric.closedBall (0 : EuclideanSpace ℝ (Fin d)) 1,
           |D.loss ω x - D.loss ω y| ≤ (1 / 8 : ℝ) * ‖x - y‖) ∧
       ∃ xStar ∈ Metric.closedBall (0 : EuclideanSpace ℝ (Fin d)) 1,
         ∀ᵐ ω ∂D.law, ∀ x ∈ Metric.closedBall (0 : EuclideanSpace ℝ (Fin d)) 1,
           D.loss ω xStar ≤ D.loss ω x) := rfl

theorem gate_def_expectedStochasticRegret {d T : ℕ} (π : Policy d T) (D : LossLaw d) :
    expectedStochasticRegret π D =
      (letI := π.measSeed
       letI := D.measSample
       letI := π.isProb
       letI := D.isProb
       ∫ p : π.Seed × (Fin T → D.Sample),
         ((∑ t : Fin T, D.loss (p.2 t) (playAction π (fun s => D.loss (p.2 s)) p.1 t)) -
           ⨅ x : Metric.closedBall (0 : EuclideanSpace ℝ (Fin d)) 1,
             ∑ t : Fin T, D.loss (p.2 t) x.1)
         ∂(π.seedLaw.prod (Measure.pi fun _ : Fin T => D.law))) := rfl

theorem gate_def_stochasticMinimax (d T : ℕ) :
    stochasticMinimax d T =
      ⨅ π : Policy d T, ⨆ D : LossLaw d,
        letI := π.measSeed
        letI := D.measSample
        letI := π.isProb
        letI := D.isProb
        ∫ p : π.Seed × (Fin T → D.Sample),
          ((∑ t : Fin T, D.loss (p.2 t) (playAction π (fun s => D.loss (p.2 s)) p.1 t)) -
            ⨅ x : Metric.closedBall (0 : EuclideanSpace ℝ (Fin d)) 1,
              ∑ t : Fin T, D.loss (p.2 t) x.1)
          ∂(π.seedLaw.prod (Measure.pi fun _ : Fin T => D.law)) := rfl

theorem gate_def_stochasticMinimaxRestricted (d T : ℕ) :
    stochasticMinimaxRestricted d T =
      ⨅ π : Policy d T, ⨆ D : { D : LossLaw d // IsRestrictedLossLaw D },
        letI := π.measSeed
        letI := D.1.measSample
        letI := π.isProb
        letI := D.1.isProb
        ∫ p : π.Seed × (Fin T → D.1.Sample),
          ((∑ t : Fin T, D.1.loss (p.2 t) (playAction π (fun s => D.1.loss (p.2 s)) p.1 t)) -
            ⨅ x : Metric.closedBall (0 : EuclideanSpace ℝ (Fin d)) 1,
              ∑ t : Fin T, D.1.loss (p.2 t) x.1)
          ∂(π.seedLaw.prod (Measure.pi fun _ : Fin T => D.1.law)) := rfl

theorem gate_def_expectedPseudoRegret {d T : ℕ} {π : StepPolicy d T}
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (run : ScalarOracleRun π f) :
    expectedPseudoRegret run =
      (letI := run.measΩ
       ∫ ω, ∑ t : Fin T,
         (f (stepAction π (fun s => run.preCoin s ω) (fun s => run.postCoin s ω)
           (fun s => run.obs s ω) t) -
           ⨅ x : Metric.closedBall (0 : EuclideanSpace ℝ (Fin d)) 1, f x.1)
         ∂run.P) := rfl

theorem gate_def_playPrefix_zero {d T : ℕ} (π : Policy d T)
    (f : Fin T → EuclideanSpace ℝ (Fin d) → ℝ) (s : π.Seed) (h0 : 0 ≤ T) :
    playPrefix π f s 0 h0 = fun i => Fin.elim0 i := rfl

theorem gate_def_playPrefix_succ {d T : ℕ} (π : Policy d T)
    (f : Fin T → EuclideanSpace ℝ (Fin d) → ℝ) (s : π.Seed) (n : ℕ) (hn : n + 1 ≤ T) :
    playPrefix π f s (n + 1) hn =
      (let prev := playPrefix π f s n (Nat.le_of_succ_le hn)
       let t : Fin T := ⟨n, hn⟩
       let y := π.choose t s prev
       let z := f t y
       fun i => if hi : i.1 < n then prev ⟨i.1, hi⟩ else (y, z)) := rfl

theorem gate_def_playAction {d T : ℕ} (π : Policy d T)
    (f : Fin T → EuclideanSpace ℝ (Fin d) → ℝ) (s : π.Seed) (t : Fin T) :
    playAction π f s t = (playPrefix π f s T le_rfl t).1 := rfl

theorem gate_def_playObs {d T : ℕ} (π : Policy d T)
    (f : Fin T → EuclideanSpace ℝ (Fin d) → ℝ) (s : π.Seed) (t : Fin T) :
    playObs π f s t = (playPrefix π f s T le_rfl t).2 := rfl

theorem gate_def_histPrefix_zero {d T : ℕ} (π : Policy d T)
    (s : π.Seed) (z : Fin T → ℝ) (h0 : 0 ≤ T) :
    histPrefix π s z 0 h0 = fun i => Fin.elim0 i := rfl

theorem gate_def_histPrefix_succ {d T : ℕ} (π : Policy d T)
    (s : π.Seed) (z : Fin T → ℝ) (n : ℕ) (hn : n + 1 ≤ T) :
    histPrefix π s z (n + 1) hn =
      (let prev := histPrefix π s z n (Nat.le_of_succ_le hn)
       let t : Fin T := ⟨n, hn⟩
       let y := π.choose t s prev
       fun i => if hi : i.1 < n then prev ⟨i.1, hi⟩ else (y, z t)) := rfl

theorem gate_def_histAction {d T : ℕ} (π : Policy d T)
    (s : π.Seed) (z : Fin T → ℝ) (t : Fin T) :
    histAction π s z t = (histPrefix π s z T le_rfl t).1 := rfl

theorem gate_def_stepAction {d T : ℕ} (π : StepPolicy d T)
    (C : ∀ t : Fin T, π.PreCoin t) (U : ∀ t : Fin T, π.PostCoin t) (Z : Fin T → ℝ)
    (t : Fin T) :
    stepAction π C U Z t =
      π.stepChoose t (fun i =>
        let ti : Fin T := ⟨i.1, Nat.lt_trans i.2 t.2⟩
        (C ti, Z ti, U ti)) (C t) := rfl

/-! ### Part 2: Fully-Unfolded Headline Spec-Gate Statements & `rfl` Verification -/

/-- Raw-Mathlib unfolding of Theorem 1 (single-law Bayes form). -/
def Spec_thm_main_law : Prop :=
  ∀ {η : ℝ}, 0 < η → η ≤ 1 →
    ∀ {d T : ℕ}, 4096 ≤ d → 256 / η ≤ (d : ℝ) → Nat.ceil ((d : ℝ) ^ (4 + η)) ≤ T →
      ∃ (Θ : Type) (_ : MeasurableSpace Θ) (ν : Measure Θ) (_ : IsProbabilityMeasure ν)
        (F : Θ → Fin T → EuclideanSpace ℝ (Fin d) → ℝ),
        (∀ θ, IsRestrictedObliviousSeq (F θ)) ∧
        (∀ t, Measurable (fun p : Θ × EuclideanSpace ℝ (Fin d) => F p.1 t p.2)) ∧
        (∀ π : Policy d T,
          ((1 / 10000 : ℝ) / 192) * Real.sqrt η * (d : ℝ) ^ ((3 : ℝ) / 2) * Real.sqrt (T : ℝ) ≤
            ∫ θ, (letI := π.measSeed
              ∫ s, ((∑ t : Fin T, F θ t (playAction π (F θ) s t)) -
                ⨅ x : Metric.closedBall (0 : EuclideanSpace ℝ (Fin d)) 1, ∑ t : Fin T, F θ t x.1)
                ∂π.seedLaw) ∂ν)

theorem specGate_thm_main_law : Spec_thm_main_law := @ML2BCO.thm_main_law

theorem specGate_eq_thm_main_law :
    (∀ {η : ℝ}, 0 < η → η ≤ 1 →
      ∀ {d T : ℕ}, 4096 ≤ d → 256 / η ≤ (d : ℝ) → Nat.ceil ((d : ℝ) ^ (4 + η)) ≤ T →
        ∃ (Θ : Type) (_ : MeasurableSpace Θ) (ν : Measure Θ) (_ : IsProbabilityMeasure ν)
          (F : Θ → Fin T → EuclideanSpace ℝ (Fin d) → ℝ),
          (∀ θ, IsRestrictedObliviousSeq (F θ)) ∧
          (∀ t, Measurable (fun p : Θ × EuclideanSpace ℝ (Fin d) => F p.1 t p.2)) ∧
          (∀ π : Policy d T,
            ((1 / 10000 : ℝ) / 192) * Real.sqrt η * (d : ℝ) ^ ((3 : ℝ) / 2) * Real.sqrt (T : ℝ) ≤
              ∫ θ, expectedObliviousRegret π (F θ) ∂ν)) = Spec_thm_main_law := rfl

/-- Raw-Mathlib unfolding of Theorem 1 (minimax form, Eq. (2)). -/
def Spec_thm_main : Prop :=
  ∀ {η : ℝ}, 0 < η → η ≤ 1 →
    ∀ {d T : ℕ}, 4096 ≤ d → 256 / η ≤ (d : ℝ) → Nat.ceil ((d : ℝ) ^ (4 + η)) ≤ T →
      ((1 / 10000 : ℝ) / 192) * Real.sqrt η * (d : ℝ) ^ ((3 : ℝ) / 2) * Real.sqrt (T : ℝ) ≤
        adversarialMinimaxRestricted d T ∧
      ((1 / 10000 : ℝ) / 192) * Real.sqrt η * (d : ℝ) ^ ((3 : ℝ) / 2) * Real.sqrt (T : ℝ) ≤
        adversarialMinimax d T

theorem specGate_thm_main : Spec_thm_main := @ML2BCO.thm_main

/-- Raw-Mathlib unfolding of Theorem 2, Part 1 (all horizons, Eq. (3)). -/
def Spec_thm_all : Prop :=
  ∀ {d T : ℕ}, 4096 ≤ d → 1 ≤ T →
    let rhs := ((1 / 10000 : ℝ) / (12 * Real.sqrt 128)) *
      min (T : ℝ) (min (Real.sqrt (d : ℝ) * (T : ℝ) ^ ((3 : ℝ) / 4))
        ((d : ℝ) ^ ((3 : ℝ) / 2) * Real.sqrt (T : ℝ) / Real.sqrt (Real.log (2 * (d : ℝ)))))
    rhs ≤ adversarialMinimaxRestricted d T ∧ rhs ≤ adversarialMinimax d T

theorem specGate_thm_all : Spec_thm_all := @ML2BCO.thm_all

/-- Raw-Mathlib unfolding of Theorem 2, Part 2 (excess-horizon transition, Eq. (4)). -/
def Spec_thm_transition : Prop :=
  ∀ {d T : ℕ}, 4096 ≤ d → 1 ≤ T →
    1 ≤ Real.sqrt (T : ℝ) / ((d : ℝ) * ((d : ℝ) / (64 * Real.log (2 * (d : ℝ))))) →
      let M : ℝ := (d : ℝ) / (64 * Real.log (2 * (d : ℝ)))
      let z : ℝ := Real.sqrt (T : ℝ) / ((d : ℝ) * M)
      let rhs := ((1 / 10000 : ℝ) / 12) * (d : ℝ) *
        Real.sqrt ((T : ℝ) * min ((d : ℝ) / 256) (M * (1 + Real.log z) / 8))
      rhs ≤ adversarialMinimaxRestricted d T ∧ rhs ≤ adversarialMinimax d T

theorem specGate_thm_transition : Spec_thm_transition := @ML2BCO.thm_transition

/-- Raw-Mathlib unfolding of Theorem 2, Part 3 (fourth-power horizon `T = d^4`, Eq. (5)). -/
def Spec_thm_fourth : Prop :=
  ∃ c : ℝ, 0 < c ∧ ∀ d : ℕ, 4096 ≤ d →
    let rhs := c * (d : ℝ) ^ ((7 : ℝ) / 2) *
      Real.sqrt (Real.log (Real.log (d : ℝ)) / Real.log (d : ℝ))
    rhs ≤ adversarialMinimaxRestricted d (d ^ 4) ∧ rhs ≤ adversarialMinimax d (d ^ 4)

theorem specGate_thm_fourth : Spec_thm_fourth := ML2BCO.thm_fourth

/-- Raw-Mathlib unfolding of Theorem 3 (short horizons, Eq. (6)). -/
def Spec_thm_short : Prop :=
  ∀ {d T : ℕ}, 1 ≤ d → 1 ≤ T →
    adversarialMinimax d T ≤ min (T : ℝ) (4 * Real.sqrt (d : ℝ) * (T : ℝ) ^ ((3 : ℝ) / 4))

theorem specGate_thm_short : Spec_thm_short := @ML2BCO.thm_short

def Spec_thm_short_restricted : Prop :=
  ∀ {d T : ℕ}, 1 ≤ d → 1 ≤ T →
    adversarialMinimaxRestricted d T ≤ min (T : ℝ) (4 * Real.sqrt (d : ℝ) * (T : ℝ) ^ ((3 : ℝ) / 4))

theorem specGate_thm_short_restricted : Spec_thm_short_restricted := @ML2BCO.thm_short_restricted

/-- Raw-Mathlib unfolding of Theorem 3 consequence: `A_d(d^3) = Θ(d^{11/4})`. -/
def Spec_thm_short_d3_order : Prop :=
  ∃ c₁ c₂ : ℝ, 0 < c₁ ∧ 0 < c₂ ∧ ∀ d : ℕ, 4096 ≤ d →
    c₁ * (d : ℝ) ^ ((11 : ℝ) / 4) ≤ adversarialMinimaxRestricted d (d ^ 3) ∧
    adversarialMinimaxRestricted d (d ^ 3) ≤ adversarialMinimax d (d ^ 3) ∧
    adversarialMinimax d (d ^ 3) ≤ c₂ * (d : ℝ) ^ ((11 : ℝ) / 4)

theorem specGate_thm_short_d3_order : Spec_thm_short_d3_order := ML2BCO.thm_short_d3_order

/-- Raw-Mathlib unfolding of Theorem 3 consequence: `A_d(d^3) = o(d^{3/2} √(d^3))`. -/
def Spec_thm_short_d3_little_o : Prop :=
  Tendsto (fun d : ℕ => adversarialMinimax d (d ^ 3) /
      ((d : ℝ) ^ ((3 : ℝ) / 2) * Real.sqrt ((d ^ 3 : ℕ) : ℝ))) atTop (nhds 0) ∧
  Tendsto (fun d : ℕ => adversarialMinimaxRestricted d (d ^ 3) /
      ((d : ℝ) ^ ((3 : ℝ) / 2) * Real.sqrt ((d ^ 3 : ℕ) : ℝ))) atTop (nhds 0)

theorem specGate_thm_short_d3_little_o : Spec_thm_short_d3_little_o := ML2BCO.thm_short_d3_little_o

/-- Raw-Mathlib unfolding of Theorem 4 (scalar-oracle expected pseudo-regret). -/
def Spec_thm_stoch_scalar_oracle : Prop :=
  ∃ (C_pr : ℝ), 0 < C_pr ∧
    ∀ {d T : ℕ}, 1 ≤ d → 1 ≤ T →
      ∃ π : StepPolicy d T,
        ∀ {f : EuclideanSpace ℝ (Fin d) → ℝ},
          (Measurable f ∧
           ConvexOn ℝ (Metric.closedBall (0 : EuclideanSpace ℝ (Fin d)) 1) f ∧
           ∀ x ∈ Metric.closedBall (0 : EuclideanSpace ℝ (Fin d)) 1, 0 ≤ f x ∧ f x ≤ 1) →
          ∀ (run : ScalarOracleRun π f),
            (letI := run.measΩ
             ∫ ω, ∑ t : Fin T,
               (f (stepAction π (fun s => run.preCoin s ω) (fun s => run.postCoin s ω)
                 (fun s => run.obs s ω) t) -
                 ⨅ x : Metric.closedBall (0 : EuclideanSpace ℝ (Fin d)) 1, f x.1) ∂run.P) ≤
              min (T : ℝ) (C_pr * (d : ℝ) ^ ((17 : ℝ) / 12) * Real.sqrt (T : ℝ) *
                (Real.log (2 * (d : ℝ) * (T : ℝ))) ^ (216 : ℕ))

theorem specGate_thm_stoch_scalar_oracle : Spec_thm_stoch_scalar_oracle :=
  ML2BCO.thm_stoch_scalar_oracle

/-- Raw-Mathlib unfolding of Theorem 4 (bounded stochastic losses, Eq. (7) / `thm:stoch`). -/
def Spec_thm_stoch : Prop :=
  ∃ (C s : ℝ), 0 < C ∧ 0 < s ∧
    ∀ {d T : ℕ}, 1 ≤ d → 1 ≤ T →
      let rhs := min (T : ℝ) (C * (d : ℝ) ^ ((17 : ℝ) / 12) * Real.sqrt (T : ℝ) *
        (Real.log (2 * (d : ℝ) * (T : ℝ))) ^ s)
      stochasticMinimaxRestricted d T ≤ rhs ∧
      stochasticMinimax d T ≤ rhs ∧
      (∃ π : StepPolicy d T,
        ∀ {f : EuclideanSpace ℝ (Fin d) → ℝ},
          (Measurable f ∧
           ConvexOn ℝ (Metric.closedBall (0 : EuclideanSpace ℝ (Fin d)) 1) f ∧
           ∀ x ∈ Metric.closedBall (0 : EuclideanSpace ℝ (Fin d)) 1, 0 ≤ f x ∧ f x ≤ 1) →
          ∀ (run : ScalarOracleRun π f),
            (letI := run.measΩ
             ∫ ω, ∑ t : Fin T,
               (f (stepAction π (fun s => run.preCoin s ω) (fun s => run.postCoin s ω)
                 (fun s => run.obs s ω) t) -
                 ⨅ x : Metric.closedBall (0 : EuclideanSpace ℝ (Fin d)) 1, f x.1) ∂run.P) ≤ rhs)

theorem specGate_thm_stoch : Spec_thm_stoch := ML2BCO.thm_stoch

/-- Raw-Mathlib unfolding of Corollary 5, Part 1 (`T = d^5`, Eq. (8)). -/
def Spec_cor_gap_d5 : Prop :=
  ∃ (C s : ℝ), 0 < C ∧ 0 < s ∧
    (∀ {d : ℕ}, 4096 ≤ d →
      0 ≤ stochasticMinimax d (d ^ 5) / adversarialMinimax d (d ^ 5) ∧
      stochasticMinimax d (d ^ 5) / adversarialMinimax d (d ^ 5) ≤
        C * (d : ℝ) ^ (-(1 : ℝ) / 12) * (Real.log (2 * (d : ℝ))) ^ s ∧
      0 ≤ stochasticMinimaxRestricted d (d ^ 5) / adversarialMinimaxRestricted d (d ^ 5) ∧
      stochasticMinimaxRestricted d (d ^ 5) / adversarialMinimaxRestricted d (d ^ 5) ≤
        C * (d : ℝ) ^ (-(1 : ℝ) / 12) * (Real.log (2 * (d : ℝ))) ^ s) ∧
    Tendsto (fun d : ℕ => stochasticMinimax d (d ^ 5) / adversarialMinimax d (d ^ 5))
      atTop (nhds 0) ∧
    Tendsto (fun d : ℕ => stochasticMinimaxRestricted d (d ^ 5) / adversarialMinimaxRestricted d (d ^ 5))
      atTop (nhds 0)

theorem specGate_cor_gap_d5 : Spec_cor_gap_d5 := ML2BCO.cor_gap_d5

/-- Raw-Mathlib unfolding of Corollary 5, Part 2 (`d^{11/3 + ε} ≤ T ≤ d^p`, Eq. (9), uniform `O_p`). -/
def Spec_cor_gap_poly : Prop :=
  ∃ s : ℝ, 0 < s ∧
    ∀ {p : ℝ}, (11 : ℝ) / 3 < p →
      ∃ C_p : ℝ, 0 < C_p ∧
        ∀ {ε : ℝ}, 0 < ε → (11 : ℝ) / 3 + ε ≤ p →
          (∀ {d T : ℕ}, 4096 ≤ d → (d : ℝ) ^ ((11 : ℝ) / 3 + ε) ≤ (T : ℝ) → (T : ℝ) ≤ (d : ℝ) ^ p →
            0 ≤ stochasticMinimax d T / adversarialMinimax d T ∧
            stochasticMinimax d T / adversarialMinimax d T ≤
              C_p * (d : ℝ) ^ (-min (ε / 4) ((1 : ℝ) / 12)) * (Real.log (2 * (d : ℝ))) ^ (s + 1 / 2) ∧
            0 ≤ stochasticMinimaxRestricted d T / adversarialMinimaxRestricted d T ∧
            stochasticMinimaxRestricted d T / adversarialMinimaxRestricted d T ≤
              C_p * (d : ℝ) ^ (-min (ε / 4) ((1 : ℝ) / 12)) * (Real.log (2 * (d : ℝ))) ^ (s + 1 / 2)) ∧
          Tendsto (fun d : ℕ =>
            C_p * (d : ℝ) ^ (-min (ε / 4) ((1 : ℝ) / 12)) * (Real.log (2 * (d : ℝ))) ^ (s + 1 / 2))
            atTop (nhds 0)

theorem specGate_cor_gap_poly : Spec_cor_gap_poly := ML2BCO.cor_gap_poly

end ML2BCOSpecGate
