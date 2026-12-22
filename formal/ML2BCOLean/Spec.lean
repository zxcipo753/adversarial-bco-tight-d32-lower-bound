module

public import Mathlib.Analysis.InnerProductSpace.PiL2
public import Mathlib.Analysis.Convex.Function
public import Mathlib.MeasureTheory.Constructions.BorelSpace.Basic
public import Mathlib.MeasureTheory.Measure.Haar.InnerProductSpace
public import Mathlib.MeasureTheory.Measure.ProbabilityMeasure
public import Mathlib.MeasureTheory.Constructions.Pi
public import Mathlib.MeasureTheory.Function.ConditionalExpectation.Basic
public import Mathlib.Probability.Independence.Basic
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Mathlib.Analysis.SpecialFunctions.Log.Basic

@[expose] public section

/-!
# Bandit Convex Optimization Game Model & Headline Specifications

Defines the exact one-point Bandit Convex Optimization (BCO) game on the Euclidean unit ball
`B = Metric.closedBall (0 : EuclideanSpace ℝ (Fin d)) 1` from Section 1 of:
*"A Dimension Gap in Bandit Convex Optimization: Stochastic versus Adversarial Regret"*
(Qian Peng & Peiwei Wu).
-/

namespace ML2BCO

open MeasureTheory ProbabilityTheory Filter Topology

/-- The Euclidean unit ball `B_2^d = {x ∈ ℝ^d : ‖x‖ ≤ 1}`. -/
abbrev UnitBall (d : ℕ) : Set (EuclideanSpace ℝ (Fin d)) :=
  Metric.closedBall (0 : EuclideanSpace ℝ (Fin d)) 1

/-- A valid loss function `f : B → [0, 1]` is Borel measurable, convex on `B`, and `[0, 1]`-valued
on `B`. -/
def IsConvexBoundedLoss {d : ℕ} (f : EuclideanSpace ℝ (Fin d) → ℝ) : Prop :=
  Measurable f ∧
  ConvexOn ℝ (UnitBall d) f ∧
  ∀ x ∈ UnitBall d, 0 ≤ f x ∧ f x ≤ 1

/-- A loss function is `1/8`-Lipschitz on the unit Euclidean ball. -/
def IsOneEighthLipschitz {d : ℕ} (f : EuclideanSpace ℝ (Fin d) → ℝ) : Prop :=
  ∀ x ∈ UnitBall d, ∀ y ∈ UnitBall d, |f x - f y| ≤ (1 / 8 : ℝ) * ‖x - y‖

/-- A deterministic sequence of losses has a common minimizer in `B`. -/
def HasCommonMinimizer {d T : ℕ} (f : Fin T → EuclideanSpace ℝ (Fin d) → ℝ) : Prop :=
  ∃ xStar ∈ UnitBall d, ∀ t : Fin T, ∀ x ∈ UnitBall d, f t xStar ≤ f t x

/-- An oblivious loss sequence of length `T` on `B_2^d`. -/
def IsObliviousSeq {d T : ℕ} (f : Fin T → EuclideanSpace ℝ (Fin d) → ℝ) : Prop :=
  ∀ t : Fin T, IsConvexBoundedLoss (f t)

/-- Restricted oblivious loss sequence: convex, `[0, 1]`-valued, `1/8`-Lipschitz, common minimizer. -/
def IsRestrictedObliviousSeq {d T : ℕ} (f : Fin T → EuclideanSpace ℝ (Fin d) → ℝ) : Prop :=
  IsObliviousSeq f ∧ (∀ t : Fin T, IsOneEighthLipschitz (f t)) ∧ HasCommonMinimizer f

/-- A randomized one-point BCO policy on `B_2^d` over horizon `T`.
It owns an independent private random seed space `(Seed, seedLaw)` (any probability space in
`Type`) and chooses each action `Y_t ∈ B` as a jointly measurable function of the seed and the
prior history `(Y_i, Z_i)_{i < t}`. -/
structure Policy (d T : ℕ) where
  Seed : Type
  measSeed : MeasurableSpace Seed
  seedLaw : @Measure Seed measSeed
  isProb : @IsProbabilityMeasure Seed measSeed seedLaw
  choose : ∀ t : Fin T, Seed → (Fin t.1 → EuclideanSpace ℝ (Fin d) × ℝ) →
    EuclideanSpace ℝ (Fin d)
  choose_mem : ∀ t s h, choose t s h ∈ UnitBall d
  choose_measurable : ∀ t,
    @Measurable (Seed × (Fin t.1 → EuclideanSpace ℝ (Fin d) × ℝ))
      (EuclideanSpace ℝ (Fin d))
      (@Prod.instMeasurableSpace _ _ measSeed _) _
      (Function.uncurry (choose t))

/-- Prefix of realized `(Y_i, Z_i)` pairs produced by policy `π` against loss sequence `f`
with private seed `s`. -/
def playPrefix {d T : ℕ} (π : Policy d T) (f : Fin T → EuclideanSpace ℝ (Fin d) → ℝ)
    (s : π.Seed) : ∀ n : ℕ, n ≤ T → (Fin n → EuclideanSpace ℝ (Fin d) × ℝ)
  | 0, _ => fun i => Fin.elim0 i
  | n + 1, hn =>
    let prev := playPrefix π f s n (Nat.le_of_succ_le hn)
    let t : Fin T := ⟨n, hn⟩
    let y := π.choose t s prev
    let z := f t y
    fun i => if hi : i.1 < n then prev ⟨i.1, hi⟩ else (y, z)

/-- The action `Y_t` chosen by policy `π` against loss sequence `f` with seed `s`. -/
def playAction {d T : ℕ} (π : Policy d T) (f : Fin T → EuclideanSpace ℝ (Fin d) → ℝ)
    (s : π.Seed) (t : Fin T) : EuclideanSpace ℝ (Fin d) :=
  (playPrefix π f s T le_rfl t).1

/-- The feedback `Z_t = f_t(Y_t)` observed by policy `π` against loss sequence `f` with seed `s`. -/
def playObs {d T : ℕ} (π : Policy d T) (f : Fin T → EuclideanSpace ℝ (Fin d) → ℝ)
    (s : π.Seed) (t : Fin T) : ℝ :=
  (playPrefix π f s T le_rfl t).2

/-- Prefix of `(Y_i, z_i)` driven by an externally supplied feedback transcript `z : Fin T → ℝ`. -/
def histPrefix {d T : ℕ} (π : Policy d T) (s : π.Seed) (z : Fin T → ℝ) :
    ∀ n : ℕ, n ≤ T → (Fin n → EuclideanSpace ℝ (Fin d) × ℝ)
  | 0, _ => fun i => Fin.elim0 i
  | n + 1, hn =>
    let prev := histPrefix π s z n (Nat.le_of_succ_le hn)
    let t : Fin T := ⟨n, hn⟩
    let y := π.choose t s prev
    fun i => if hi : i.1 < n then prev ⟨i.1, hi⟩ else (y, z t)

/-- The action `Y_t` as a measurable function of seed `s` and feedback transcript `z`. -/
def histAction {d T : ℕ} (π : Policy d T) (s : π.Seed) (z : Fin T → ℝ) (t : Fin T) :
    EuclideanSpace ℝ (Fin d) :=
  (histPrefix π s z T le_rfl t).1

/-- Realized static regret `R_T = ∑_{t=1}^T f_t(Y_t) - inf_{x ∈ B} ∑_{t=1}^T f_t(x)`. -/
noncomputable def staticRegret {d T : ℕ} (f : Fin T → EuclideanSpace ℝ (Fin d) → ℝ)
    (Y : Fin T → EuclideanSpace ℝ (Fin d)) : ℝ :=
  (∑ t : Fin T, f t (Y t)) -
    ⨅ x : UnitBall d, ∑ t : Fin T, f t x.1

/-- Expected static regret of policy `π` against deterministic oblivious sequence `f`. -/
noncomputable def expectedObliviousRegret {d T : ℕ} (π : Policy d T)
    (f : Fin T → EuclideanSpace ℝ (Fin d) → ℝ) : ℝ :=
  letI := π.measSeed
  ∫ s, staticRegret f (playAction π f s) ∂π.seedLaw

/-- Adversarial (oblivious) minimax expected static regret `A_d(T)`. -/
noncomputable def adversarialMinimax (d T : ℕ) : ℝ :=
  ⨅ π : Policy d T,
    ⨆ f : { f : Fin T → EuclideanSpace ℝ (Fin d) → ℝ // IsObliviousSeq f },
      expectedObliviousRegret π f.1

/-- Adversarial minimax regret restricted to `1/8`-Lipschitz losses sharing a common minimizer. -/
noncomputable def adversarialMinimaxRestricted (d T : ℕ) : ℝ :=
  ⨅ π : Policy d T,
    ⨆ f : { f : Fin T → EuclideanSpace ℝ (Fin d) → ℝ // IsRestrictedObliviousSeq f },
      expectedObliviousRegret π f.1

/-- An i.i.d. stochastic loss law `𝒟` on convex `[0, 1]`-valued losses on `B_2^d`, with jointly
measurable evaluation `(ω, x) ↦ loss ω x`. -/
structure LossLaw (d : ℕ) where
  Sample : Type
  measSample : MeasurableSpace Sample
  law : @Measure Sample measSample
  isProb : @IsProbabilityMeasure Sample measSample law
  loss : Sample → EuclideanSpace ℝ (Fin d) → ℝ
  loss_measurable :
    @Measurable (Sample × EuclideanSpace ℝ (Fin d)) ℝ
      (@Prod.instMeasurableSpace _ _ measSample _) _
      (Function.uncurry loss)
  loss_convex : ∀ ω, ConvexOn ℝ (UnitBall d) (loss ω)
  loss_range : ∀ ω, ∀ x ∈ UnitBall d, 0 ≤ loss ω x ∧ loss ω x ≤ 1

/-- Restricted stochastic loss law: `1/8`-Lipschitz a.s. with one fixed point minimizing a draw a.s. -/
def IsRestrictedLossLaw {d : ℕ} (D : LossLaw d) : Prop :=
  letI := D.measSample
  (∀ᵐ ω ∂D.law, IsOneEighthLipschitz (D.loss ω)) ∧
  ∃ xStar ∈ UnitBall d, ∀ᵐ ω ∂D.law, ∀ x ∈ UnitBall d, D.loss ω xStar ≤ D.loss ω x

/-- Expected static regret (against the realized comparator) of policy `π` under `D^{\otimes T}`. -/
noncomputable def expectedStochasticRegret {d T : ℕ} (π : Policy d T) (D : LossLaw d) : ℝ :=
  letI := π.measSeed
  letI := D.measSample
  letI := π.isProb
  letI := D.isProb
  ∫ p : π.Seed × (Fin T → D.Sample),
    staticRegret (fun t => D.loss (p.2 t)) (playAction π (fun t => D.loss (p.2 t)) p.1)
    ∂(π.seedLaw.prod (Measure.pi fun _ : Fin T => D.law))

/-- Stochastic minimax expected static regret `S_d(T)`. -/
noncomputable def stochasticMinimax (d T : ℕ) : ℝ :=
  ⨅ π : Policy d T, ⨆ D : LossLaw d, expectedStochasticRegret π D

/-- Stochastic minimax regret restricted to `1/8`-Lipschitz a.s. laws with a common a.s. minimizer. -/
noncomputable def stochasticMinimaxRestricted (d T : ℕ) : ℝ :=
  ⨅ π : Policy d T, ⨆ D : { D : LossLaw d // IsRestrictedLossLaw D },
    expectedStochasticRegret π D.1

/-- Sequential randomized policy with explicit per-round pre-query coins `PreCoin t` and
post-observation coins `PostCoin t` (for the scalar oracle filtration in Theorem 4). -/
structure StepPolicy (d T : ℕ) where
  PreCoin : Fin T → Type
  measPre : ∀ t, MeasurableSpace (PreCoin t)
  preLaw : ∀ t, @Measure (PreCoin t) (measPre t)
  preIsProb : ∀ t, @IsProbabilityMeasure (PreCoin t) (measPre t) (preLaw t)
  PostCoin : Fin T → Type
  measPost : ∀ t, MeasurableSpace (PostCoin t)
  postLaw : ∀ t, @Measure (PostCoin t) (measPost t)
  postIsProb : ∀ t, @IsProbabilityMeasure (PostCoin t) (measPost t) (postLaw t)
  stepChoose : ∀ t : Fin T,
    (∀ i : Fin t.1, PreCoin ⟨i.1, Nat.lt_trans i.2 t.2⟩ × ℝ ×
      PostCoin ⟨i.1, Nat.lt_trans i.2 t.2⟩) →
    PreCoin t → EuclideanSpace ℝ (Fin d)
  stepChoose_mem : ∀ t h c, stepChoose t h c ∈ UnitBall d
  stepChoose_measurable : ∀ (t : Fin T),
    letI : ∀ i : Fin t.1, MeasurableSpace
        (PreCoin ⟨i.1, Nat.lt_trans i.2 t.2⟩ × ℝ × PostCoin ⟨i.1, Nat.lt_trans i.2 t.2⟩) :=
      fun i =>
        @Prod.instMeasurableSpace _ _ (measPre ⟨i.1, Nat.lt_trans i.2 t.2⟩)
          (@Prod.instMeasurableSpace _ _ inferInstance (measPost ⟨i.1, Nat.lt_trans i.2 t.2⟩))
    letI : MeasurableSpace (PreCoin t) := measPre t
    Measurable (Function.uncurry (stepChoose t))

/-- Realized actions of a `StepPolicy` given per-round coins `C, U` and responses `Z`. -/
def stepAction {d T : ℕ} (π : StepPolicy d T)
    (C : ∀ t : Fin T, π.PreCoin t) (U : ∀ t : Fin T, π.PostCoin t) (Z : Fin T → ℝ)
    (t : Fin T) : EuclideanSpace ℝ (Fin d) :=
  π.stepChoose t (fun i =>
    let ti : Fin T := ⟨i.1, Nat.lt_trans i.2 t.2⟩
    (C ti, Z ti, U ti)) (C t)

/-- An admissible scalar-oracle execution of `StepPolicy π` against a fixed convex bounded
function `f : B → [0, 1]`, matching Theorem 4 verbatim:
`Z_t ∈ [0, 1]`, `E[Z_t | 𝒢_t] = f(Y_t)` a.s., `𝒢_t` contains all coins and observations through
the choice of `Y_t`, and each new coin drawn after `Z_t` is independent of the entire preceding
history including `Z_t`. -/
structure ScalarOracleRun {d T : ℕ} (π : StepPolicy d T) (f : EuclideanSpace ℝ (Fin d) → ℝ) where
  Ω : Type
  measΩ : MeasurableSpace Ω
  P : @Measure Ω measΩ
  isProb : @IsProbabilityMeasure Ω measΩ P
  filt : Fin T → MeasurableSpace Ω
  filt_le : ∀ t, filt t ≤ measΩ
  filt_mono : ∀ ⦃t₁ t₂ : Fin T⦄, t₁ ≤ t₂ → filt t₁ ≤ filt t₂
  preCoin : ∀ t : Fin T, Ω → π.PreCoin t
  postCoin : ∀ t : Fin T, Ω → π.PostCoin t
  obs : Fin T → Ω → ℝ
  preCoin_meas : ∀ t, @Measurable Ω (π.PreCoin t) (filt t) (π.measPre t) (preCoin t)
  obs_meas_next : ∀ t (ht : t.1 + 1 < T),
    @Measurable Ω ℝ (filt ⟨t.1 + 1, ht⟩) inferInstance (obs t)
  obs_meas : ∀ t, @Measurable Ω ℝ measΩ inferInstance (obs t)
  postCoin_meas_next : ∀ t (ht : t.1 + 1 < T),
    @Measurable Ω (π.PostCoin t) (filt ⟨t.1 + 1, ht⟩) (π.measPost t) (postCoin t)
  postCoin_meas : ∀ t, @Measurable Ω (π.PostCoin t) measΩ (π.measPost t) (postCoin t)
  preCoin_law : ∀ t, @Measure.map Ω (π.PreCoin t) measΩ (π.measPre t) (preCoin t) P = π.preLaw t
  postCoin_law : ∀ t,
    @Measure.map Ω (π.PostCoin t) measΩ (π.measPost t) (postCoin t) P = π.postLaw t
  postCoin_indep : ∀ t,
    @Indep Ω (MeasurableSpace.comap (postCoin t) (π.measPost t))
      (filt t ⊔ MeasurableSpace.comap (obs t) inferInstance) measΩ P
  preCoin_indep : ∀ (t : Fin T), 0 < t.1 →
    let prev : Fin T := ⟨t.1 - 1, Nat.lt_of_le_of_lt (Nat.sub_le _ _) t.2⟩
    @Indep Ω (MeasurableSpace.comap (preCoin t) (π.measPre t))
      (filt prev ⊔ MeasurableSpace.comap (obs prev) inferInstance ⊔
        MeasurableSpace.comap (postCoin prev) (π.measPost prev)) measΩ P
  obs_range : ∀ t ω, 0 ≤ obs t ω ∧ obs t ω ≤ 1
  obs_condExp : ∀ t,
    letI := measΩ
    P[obs t | filt t] =ᵐ[P] fun ω =>
      f (stepAction π (fun s => preCoin s ω) (fun s => postCoin s ω) (fun s => obs s ω) t)

/-- Expected pseudo-regret `E[∑_{t=1}^T (f(Y_t) - inf_B f)]` under a scalar oracle run. -/
noncomputable def expectedPseudoRegret {d T : ℕ} {π : StepPolicy d T}
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (run : ScalarOracleRun π f) : ℝ :=
  letI := run.measΩ
  ∫ ω, ∑ t : Fin T,
    (f (stepAction π (fun s => run.preCoin s ω) (fun s => run.postCoin s ω)
      (fun s => run.obs s ω) t) - ⨅ x : UnitBall d, f x.1) ∂run.P

end ML2BCO
