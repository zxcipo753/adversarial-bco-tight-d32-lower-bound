module

public import ML2BCOLean.OracleMachine
public import ML2BCOLean.Concentration
public import ML2BCOLean.RadialExtension
public import ML2BCOLean.MatrixTools
public import ML2BCOLean.HermiteChebyshev

/-!
# Shared Stage Infrastructure: Halting Kernels, Canonical Martingales, and Stage Scales

This module provides the unified compositional infrastructure for Sections 5–10 of `main.tex`:
1. **`HaltingKernel d N α β`**: variable-length, early-stopping, zero-wasted-play state machines
   with sequential composition (`HaltingKernel.comp`), exact Markov output law
   (`integral_comp_out`), exact additive active cost (`expected_activeCost_comp`),
   and top-level exploitation bridge (`haltToExploit`, `expectedPseudoRegret_haltToExploit_le`).
2. **Martingale concentration on `canMeasure M f`**: exact canonical filtration `canFilt`,
   conditional expectation identity `condExp_canMeasure_step`, and turnkey
   `canMeasure_azuma_hoeffding` and `canMeasure_bernstein_subexp`.
3. **`StageParams` and `poly_mul_exp_neg_L_le`**: exact Section 5 scales (`eq:scales`) and
   large-`C₀` asymptotic absorption lemmas for `exp(-c L)` and `exp(-c L²)`.
-/

@[expose] public section

open MeasureTheory ProbabilityTheory Filter Topology Set
open scoped BigOperators RealInnerProductSpace ENNReal NNReal

namespace ML2BCO

/-! ### Part 1: Halting Kernels (`HaltingKernel`) -/
section HaltingKernels

/-- A measurable stopping-time state machine mapping input `a : α` to output `b : β` in at most
`N` oracle plays, with absorbing halt predicate `isDone` and zero wasted plays upon composition. -/
structure HaltingKernel (d N : ℕ) (α β : Type) [MeasurableSpace α] [MeasurableSpace β] where
  State : Type
  measState : MeasurableSpace State
  sm : @StateMachine d State measState
  init : α → State
  init_meas : @Measurable α State _ measState init
  isDone : State → Bool
  isDone_meas : @Measurable State Bool measState _ isDone
  isDone_absorbing : ∀ s c b, isDone s = true → sm.next s c b = s
  done_at_N : ∀ (a : α) (τ : Transcript d N), isDone (sm.runState (init a) τ) = true
  out : State → β
  out_meas : @Measurable State β measState _ out

attribute [instance] HaltingKernel.measState

namespace HaltingKernel

variable {d N : ℕ} {α β : Type} [MeasurableSpace α] [MeasurableSpace β]

/-- Compile a `HaltingKernel` at input `a` into a fixed-budget `BinarizedMachine d N`. -/
def toBM (K : HaltingKernel d N α β) (a : α) : BinarizedMachine d N :=
  K.sm.toBinarizedMachine (K.init a) N

/-- State of `K` after `k ≤ N` steps of transcript `τ : Transcript d N`. -/
def stateAt (K : HaltingKernel d N α β) (a : α) (k : ℕ) (hk : k ≤ N) (τ : Transcript d N) : K.State :=
  K.sm.runState (K.init a) (takeTranscript k hk τ)

/-- Final output of `K` on a length-`N` transcript. -/
def output (K : HaltingKernel d N α β) (a : α) (τ : Transcript d N) : β :=
  K.out (K.sm.runState (K.init a) τ)

lemma measurable_stateAt (K : HaltingKernel d N α β) (k : ℕ) (hk : k ≤ N) :
    Measurable (fun p : α × Transcript d N => K.stateAt p.1 k hk p.2) :=
  (K.sm.measurable_runState k).comp ((K.init_meas.comp measurable_fst).prodMk
    ((measurable_takeTranscript k hk).comp measurable_snd))

lemma measurable_output (K : HaltingKernel d N α β) :
    Measurable (fun p : α × Transcript d N => K.output p.1 p.2) :=
  K.out_meas.comp ((K.sm.measurable_runState N).comp ((K.init_meas.comp measurable_fst).prodMk measurable_snd))

lemma measurable_output_at (K : HaltingKernel d N α β) (a : α) :
    Measurable (K.output a) :=
  K.measurable_output.comp (measurable_const.prodMk measurable_id)

/-- Active play cost (regret relative to `f_*`) summed ONLY over pre-halt steps `isDone = false`. -/
noncomputable def activeCost (K : HaltingKernel d N α β) (a : α)
    (f : EuclideanSpace ℝ (Fin d) → ℝ) (τ : Transcript d N) : ℝ :=
  ∑ t : Fin N, if K.isDone (K.stateAt a t.1 t.2.le τ) then 0 else
    (f (machineAction (K.toBM a) τ t) - ⨅ x : UnitBall d, f x.1)

lemma measurable_activeCost (K : HaltingKernel d N α β) (a : α)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f) :
    Measurable (K.activeCost a f) := by
  refine Finset.measurable_sum Finset.univ fun t _ => ?_
  have hst : Measurable (fun τ : Transcript d N => K.isDone (K.stateAt a t.1 t.2.le τ)) :=
    K.isDone_meas.comp ((K.measurable_stateAt t.1 t.2.le).comp (measurable_const.prodMk measurable_id))
  exact Measurable.ite (hst (measurableSet_singleton true)) measurable_const
    ((hf.1.comp (machineAction_measurable (K.toBM a) t)).sub measurable_const)

lemma activeCost_nonneg (K : HaltingKernel d N α β) (a : α)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f) (τ : Transcript d N) :
    0 ≤ K.activeCost a f τ := by
  have hbdd : BddBelow (Set.range fun x : UnitBall d => f x.1) :=
    ⟨0, by rintro _ ⟨x, rfl⟩; exact (hf.2.2 x.1 x.2).1⟩
  refine Finset.sum_nonneg fun t _ => ?_
  split_ifs
  · exact le_rfl
  · exact sub_nonneg.mpr (ciInf_le hbdd ⟨machineAction (K.toBM a) τ t, machineAction_mem _ τ t⟩)

lemma activeCost_le_budget (K : HaltingKernel d N α β) (a : α)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f) (τ : Transcript d N) :
    K.activeCost a f τ ≤ (N : ℝ) := by
  have hinf_nn : 0 ≤ ⨅ x : UnitBall d, f x.1 := by
    have : Nonempty (UnitBall d) := ⟨⟨0, zero_mem_unitBall⟩⟩
    exact le_ciInf fun x => (hf.2.2 x.1 x.2).1
  calc K.activeCost a f τ
      ≤ ∑ _t : Fin N, (1 : ℝ) := Finset.sum_le_sum fun t _ => by
        split_ifs
        · exact zero_le_one
        · have hbd := hf.2.2 _ (machineAction_mem (K.toBM a) τ t)
          linarith
    _ = (N : ℝ) := by simp

lemma runState_eq_of_isDone (K : HaltingKernel d N α β) {s : K.State}
    (hs : K.isDone s = true) :
    ∀ {m : ℕ} (τ : Transcript d m), K.sm.runState s τ = s
  | 0, _ => rfl
  | m + 1, τ => by
      dsimp [StateMachine.runState]
      rw [K.runState_eq_of_isDone hs (takeTranscript m (Nat.le_succ m) τ), K.isDone_absorbing s _ _ hs]

lemma stateAt_eq_of_isDone (K : HaltingKernel d N α β) (a : α) (τ : Transcript d N)
    {k m : ℕ} (hkm : k ≤ m) (hm : m ≤ N)
    (hd : K.isDone (K.stateAt a k (le_trans hkm hm) τ) = true) :
    K.stateAt a m hm τ = K.stateAt a k (le_trans hkm hm) τ := by
  obtain ⟨r, rfl⟩ := Nat.exists_eq_add_of_le hkm
  have hsplit : takeTranscript (k + r) hm τ =
      appendTranscript (takeTranscript k (le_trans hkm hm) τ) (sliceTranscript k r hm τ) := by
    funext i
    dsimp [takeTranscript, appendTranscript, sliceTranscript]
    split_ifs with hi
    · rfl
    · congr 1; ext; dsimp only; omega
  dsimp [stateAt] at hd ⊢
  rw [hsplit, K.sm.runState_append, K.runState_eq_of_isDone hd]

/-- First-halt event at step `k ≤ N`: not done before `k`, done at `k`. -/
def haltEvent (K : HaltingKernel d N α β) (a : α) (k : ℕ) : Set (Transcript d k) :=
  {τ₁ | (∀ j : Fin k, K.isDone (K.sm.runState (K.init a) (takeTranscript j.1 j.2.le τ₁)) = false) ∧
    K.isDone (K.sm.runState (K.init a) τ₁) = true}

lemma measurableSet_haltEvent (K : HaltingKernel d N α β) (a : α) (k : ℕ) :
    MeasurableSet (K.haltEvent a k) := by
  have h1 : MeasurableSet {τ₁ : Transcript d k |
      ∀ j : Fin k, K.isDone (K.sm.runState (K.init a) (takeTranscript j.1 j.2.le τ₁)) = false} := by
    have heq : {τ₁ : Transcript d k |
        ∀ j : Fin k, K.isDone (K.sm.runState (K.init a) (takeTranscript j.1 j.2.le τ₁)) = false} =
        ⋂ j : Fin k, {τ₁ | K.isDone (K.sm.runState (K.init a) (takeTranscript j.1 j.2.le τ₁)) = false} := by
      ext τ₁; simp
    rw [heq]
    refine MeasurableSet.iInter fun j => ?_
    have hm : Measurable (fun τ₁ : Transcript d k =>
        K.isDone (K.sm.runState (K.init a) (takeTranscript j.1 j.2.le τ₁))) :=
      K.isDone_meas.comp ((K.sm.measurable_runState j.1).comp
        (measurable_const.prodMk (measurable_takeTranscript j.1 j.2.le)))
    exact hm (measurableSet_singleton false)
  have h2 : MeasurableSet {τ₁ : Transcript d k | K.isDone (K.sm.runState (K.init a) τ₁) = true} :=
    (K.isDone_meas.comp ((K.sm.measurable_runState k).comp (measurable_const.prodMk measurable_id)))
      (measurableSet_singleton true)
  exact h1.inter h2

lemma existsUnique_haltEvent (K : HaltingKernel d N α β) (a : α) (τ : Transcript d N) :
    ∃! k : Fin (N + 1), takeTranscript k.1 (Nat.le_of_lt_succ k.2) τ ∈ K.haltEvent a k.1 := by
  classical
  have hex : ∃ k : ℕ, ∃ hk : k ≤ N, K.isDone (K.stateAt a k hk τ) = true :=
    ⟨N, le_rfl, K.done_at_N a τ⟩
  let k0 := Nat.find hex
  have hk0_spec : ∃ hk : k0 ≤ N, K.isDone (K.stateAt a k0 hk τ) = true := Nat.find_spec hex
  obtain ⟨hk0_le, hk0_done⟩ := hk0_spec
  refine ⟨⟨k0, Nat.lt_succ_of_le hk0_le⟩, ⟨fun j => ?_, hk0_done⟩, ?_⟩
  · have hnot : ¬ ∃ hk : j.1 ≤ N, K.isDone (K.stateAt a j.1 hk τ) = true :=
      Nat.find_min hex j.2
    push Not at hnot
    have hneq := hnot (le_trans j.2.le hk0_le)
    have htake : takeTranscript j.1 j.2.le (takeTranscript k0 hk0_le τ) =
        takeTranscript j.1 (le_trans j.2.le hk0_le) τ := rfl
    rw [htake]
    cases hb : K.isDone (K.stateAt a j.1 (le_trans j.2.le hk0_le) τ)
    · exact hb
    · exact absurd hb hneq
  · intro k' ⟨hprev', hdone'⟩
    ext
    dsimp only
    by_contra hne
    rcases lt_or_gt_of_ne hne with hlt | hgt
    · have hnot : ¬ ∃ hk : k'.1 ≤ N, K.isDone (K.stateAt a k'.1 hk τ) = true :=
        Nat.find_min hex hlt
      exact hnot ⟨Nat.le_of_lt_succ k'.2, hdone'⟩
    · have hf := hprev' ⟨k0, hgt⟩
      have htake : takeTranscript k0 (Nat.le_of_lt hgt) (takeTranscript k'.1 (Nat.le_of_lt_succ k'.2) τ) =
          takeTranscript k0 hk0_le τ := rfl
      rw [htake] at hf
      exact Bool.false_ne_true (hf.symm.trans hk0_done)

/-- Deterministic zero-play halting kernel `a ↦ g a`. -/
def pure (g : α → β) (hg : Measurable g) : HaltingKernel d 0 α β where
  State := β
  measState := inferInstance
  sm :=
    { act := fun _ _ => 0
      act_mem := fun _ _ => zero_mem_unitBall
      act_meas := measurable_const
      next := fun s _ _ => s
      next_meas := measurable_fst }
  init := g
  init_meas := hg
  isDone _ := true
  isDone_meas := measurable_const
  isDone_absorbing _ _ _ _ := rfl
  done_at_N _ _ := rfl
  out := id
  out_meas := measurable_id

/-- Post-compose the output of a halting kernel with a measurable function `g : β → γ`. -/
def mapOut {γ : Type} [MeasurableSpace γ] (K : HaltingKernel d N α β)
    (g : β → γ) (hg : Measurable g) : HaltingKernel d N α γ where
  State := K.State
  measState := K.measState
  sm := K.sm
  init := K.init
  init_meas := K.init_meas
  isDone := K.isDone
  isDone_meas := K.isDone_meas
  isDone_absorbing := K.isDone_absorbing
  done_at_N := K.done_at_N
  out s := g (K.out s)
  out_meas := hg.comp K.out_meas

/-- Keep input `a` alongside the output of `K`. -/
def withInput (K : HaltingKernel d N α β) : HaltingKernel d N α (α × β) where
  State := α × K.State
  measState := inferInstance
  sm :=
    { act := fun s c => K.sm.act s.2 c
      act_mem := fun s c => K.sm.act_mem s.2 c
      act_meas := K.sm.act_meas.comp ((measurable_snd.comp measurable_fst).prodMk measurable_snd)
      next := fun s c b => (s.1, K.sm.next s.2 c b)
      next_meas := (measurable_fst.comp measurable_fst).prodMk
        (K.sm.next_meas.comp ((measurable_snd.comp measurable_fst).prodMk measurable_snd)) }
  init a := (a, K.init a)
  init_meas := measurable_id.prodMk K.init_meas
  isDone s := K.isDone s.2
  isDone_meas := K.isDone_meas.comp measurable_snd
  isDone_absorbing s c b hs := by
    ext
    · rfl
    · exact K.isDone_absorbing s.2 c b hs
  done_at_N a τ := by
    have hrun : ∀ (k : ℕ) (τ' : Transcript d k),
        (StateMachine.mk
          (fun (s : α × K.State) c => K.sm.act s.2 c)
          (fun s c => K.sm.act_mem s.2 c)
          (K.sm.act_meas.comp ((measurable_snd.comp measurable_fst).prodMk measurable_snd))
          (fun s c b => (s.1, K.sm.next s.2 c b))
          ((measurable_fst.comp measurable_fst).prodMk
            (K.sm.next_meas.comp ((measurable_snd.comp measurable_fst).prodMk measurable_snd)))).runState
          (a, K.init a) τ' = (a, K.sm.runState (K.init a) τ') := by
      intro k
      induction k with
      | zero => intro _; rfl
      | succ k ih =>
          intro τ'
          dsimp [StateMachine.runState]
          rw [ih (takeTranscript k (Nat.le_succ k) τ')]
    rw [hrun N τ]
    exact K.done_at_N a τ
  out s := (s.1, K.out s.2)
  out_meas := measurable_fst.prodMk (K.out_meas.comp measurable_snd)

/-- Sequential composition of two halting kernels with ZERO wasted plays. -/
def comp {N₁ N₂ : ℕ} {γ : Type} [MeasurableSpace γ]
    (K₁ : HaltingKernel d N₁ α β) (K₂ : HaltingKernel d N₂ β γ) :
    HaltingKernel d (N₁ + N₂) α γ where
  State := Sum K₁.State K₂.State
  measState := inferInstance
  sm :=
    { act := fun s c =>
        match s with
        | .inl s₁ => K₁.sm.act s₁ c
        | .inr s₂ => K₂.sm.act s₂ c
      act_mem := fun s c => by
        cases s with
        | inl s₁ => exact K₁.sm.act_mem s₁ c
        | inr s₂ => exact K₂.sm.act_mem s₂ c
      act_meas := by
        have hcomp : (fun p : Sum K₁.State K₂.State × StepCoin d =>
            match p.1 with
            | .inl s₁ => K₁.sm.act s₁ p.2
            | .inr s₂ => K₂.sm.act s₂ p.2) =
            Sum.elim (fun p : K₁.State × StepCoin d => K₁.sm.act p.1 p.2)
              (fun p : K₂.State × StepCoin d => K₂.sm.act p.1 p.2) ∘
            (MeasurableEquiv.sumProdDistrib K₁.State K₂.State (StepCoin d)) := by
          funext p; rcases p with ⟨s, c⟩; cases s <;> rfl
        rw [hcomp]
        exact (Measurable.sumElim K₁.sm.act_meas K₂.sm.act_meas).comp
          (MeasurableEquiv.sumProdDistrib K₁.State K₂.State (StepCoin d)).measurable
      next := fun s c b =>
        match s with
        | .inl s₁ =>
            let s₁' := K₁.sm.next s₁ c b
            if K₁.isDone s₁' then .inr (K₂.init (K₁.out s₁')) else .inl s₁'
        | .inr s₂ => .inr (K₂.sm.next s₂ c b)
      next_meas := by
        have h1 : Measurable (fun p : K₁.State × StepCoin d × Bool =>
            if K₁.isDone (K₁.sm.next p.1 p.2.1 p.2.2) then
              (Sum.inr (K₂.init (K₁.out (K₁.sm.next p.1 p.2.1 p.2.2))) : Sum K₁.State K₂.State)
            else Sum.inl (K₁.sm.next p.1 p.2.1 p.2.2)) :=
          Measurable.ite ((K₁.isDone_meas.comp K₁.sm.next_meas) (measurableSet_singleton true))
            (measurable_inr.comp (K₂.init_meas.comp (K₁.out_meas.comp K₁.sm.next_meas)))
            (measurable_inl.comp K₁.sm.next_meas)
        have h2 : Measurable (fun p : K₂.State × StepCoin d × Bool =>
            (Sum.inr (K₂.sm.next p.1 p.2.1 p.2.2) : Sum K₁.State K₂.State)) :=
          measurable_inr.comp K₂.sm.next_meas
        have hcomp : (fun p : Sum K₁.State K₂.State × StepCoin d × Bool =>
            match p.1 with
            | .inl s₁ =>
                let s₁' := K₁.sm.next s₁ p.2.1 p.2.2
                if K₁.isDone s₁' then (Sum.inr (K₂.init (K₁.out s₁')) : Sum K₁.State K₂.State)
                else Sum.inl s₁'
            | .inr s₂ => Sum.inr (K₂.sm.next s₂ p.2.1 p.2.2)) =
            Sum.elim
              (fun p : K₁.State × StepCoin d × Bool =>
                if K₁.isDone (K₁.sm.next p.1 p.2.1 p.2.2) then
                  Sum.inr (K₂.init (K₁.out (K₁.sm.next p.1 p.2.1 p.2.2)))
                else Sum.inl (K₁.sm.next p.1 p.2.1 p.2.2))
              (fun p : K₂.State × StepCoin d × Bool => Sum.inr (K₂.sm.next p.1 p.2.1 p.2.2)) ∘
            (MeasurableEquiv.sumProdDistrib K₁.State K₂.State (StepCoin d × Bool)) := by
          funext p; rcases p with ⟨s, cb⟩; cases s <;> rfl
        rw [hcomp]
        exact (Measurable.sumElim h1 h2).comp
          (MeasurableEquiv.sumProdDistrib K₁.State K₂.State (StepCoin d × Bool)).measurable }
  init a := if K₁.isDone (K₁.init a) then .inr (K₂.init (K₁.out (K₁.init a))) else .inl (K₁.init a)
  init_meas := Measurable.ite ((K₁.isDone_meas.comp K₁.init_meas) (measurableSet_singleton true))
    (measurable_inr.comp (K₂.init_meas.comp (K₁.out_meas.comp K₁.init_meas)))
    (measurable_inl.comp K₁.init_meas)
  isDone s :=
    match s with
    | .inl _ => false
    | .inr s₂ => K₂.isDone s₂
  isDone_meas := Measurable.sumElim measurable_const K₂.isDone_meas
  isDone_absorbing s c b hs := by
    cases s with
    | inl s₁ => exact absurd hs Bool.false_ne_true
    | inr s₂ => dsimp only at hs ⊢; rw [K₂.isDone_absorbing s₂ c b hs]
  done_at_N a τ := by
    -- Let `k ≤ N₁` be the unique first-halt time of `K₁` on `take N₁ τ`.
    obtain ⟨k, hk_mem, -⟩ := K₁.existsUnique_haltEvent a (takeTranscript N₁ (Nat.le_add_right N₁ N₂) τ)
    -- Helper: runState of `comp` starting at `.inr s₂` stays `.inr (K₂.sm.runState s₂ _)`.
    let smC := (StateMachine.mk
      (fun (s : Sum K₁.State K₂.State) c => match s with | .inl s₁ => K₁.sm.act s₁ c | .inr s₂ => K₂.sm.act s₂ c)
      (fun s c => by cases s with | inl s₁ => exact K₁.sm.act_mem s₁ c | inr s₂ => exact K₂.sm.act_mem s₂ c)
      (by
        have hcomp : (fun p : Sum K₁.State K₂.State × StepCoin d =>
            match p.1 with | .inl s₁ => K₁.sm.act s₁ p.2 | .inr s₂ => K₂.sm.act s₂ p.2) =
            Sum.elim (fun p : K₁.State × StepCoin d => K₁.sm.act p.1 p.2)
              (fun p : K₂.State × StepCoin d => K₂.sm.act p.1 p.2) ∘
            (MeasurableEquiv.sumProdDistrib K₁.State K₂.State (StepCoin d)) := by
          funext p; rcases p with ⟨s, c⟩; cases s <;> rfl
        rw [hcomp]
        exact (Measurable.sumElim K₁.sm.act_meas K₂.sm.act_meas).comp
          (MeasurableEquiv.sumProdDistrib K₁.State K₂.State (StepCoin d)).measurable)
      (fun s c b => match s with
        | .inl s₁ => let s₁' := K₁.sm.next s₁ c b; if K₁.isDone s₁' then .inr (K₂.init (K₁.out s₁')) else .inl s₁'
        | .inr s₂ => .inr (K₂.sm.next s₂ c b))
      (by
        have h1 : Measurable (fun p : K₁.State × StepCoin d × Bool =>
            if K₁.isDone (K₁.sm.next p.1 p.2.1 p.2.2) then
              (Sum.inr (K₂.init (K₁.out (K₁.sm.next p.1 p.2.1 p.2.2))) : Sum K₁.State K₂.State)
            else Sum.inl (K₁.sm.next p.1 p.2.1 p.2.2)) :=
          Measurable.ite ((K₁.isDone_meas.comp K₁.sm.next_meas) (measurableSet_singleton true))
            (measurable_inr.comp (K₂.init_meas.comp (K₁.out_meas.comp K₁.sm.next_meas)))
            (measurable_inl.comp K₁.sm.next_meas)
        have h2 : Measurable (fun p : K₂.State × StepCoin d × Bool =>
            (Sum.inr (K₂.sm.next p.1 p.2.1 p.2.2) : Sum K₁.State K₂.State)) :=
          measurable_inr.comp K₂.sm.next_meas
        have hcomp : (fun p : Sum K₁.State K₂.State × StepCoin d × Bool =>
            match p.1 with
            | .inl s₁ => let s₁' := K₁.sm.next s₁ p.2.1 p.2.2
                if K₁.isDone s₁' then (Sum.inr (K₂.init (K₁.out s₁')) : Sum K₁.State K₂.State) else Sum.inl s₁'
            | .inr s₂ => Sum.inr (K₂.sm.next s₂ p.2.1 p.2.2)) =
            Sum.elim
              (fun p : K₁.State × StepCoin d × Bool =>
                if K₁.isDone (K₁.sm.next p.1 p.2.1 p.2.2) then
                  Sum.inr (K₂.init (K₁.out (K₁.sm.next p.1 p.2.1 p.2.2)))
                else Sum.inl (K₁.sm.next p.1 p.2.1 p.2.2))
              (fun p : K₂.State × StepCoin d × Bool => Sum.inr (K₂.sm.next p.1 p.2.1 p.2.2)) ∘
            (MeasurableEquiv.sumProdDistrib K₁.State K₂.State (StepCoin d × Bool)) := by
          funext p; rcases p with ⟨s, cb⟩; cases s <;> rfl
        rw [hcomp]
        exact (Measurable.sumElim h1 h2).comp
          (MeasurableEquiv.sumProdDistrib K₁.State K₂.State (StepCoin d × Bool)).measurable))
    have hinr : ∀ (s₂ : K₂.State) {m : ℕ} (τ₂ : Transcript d m),
        smC.runState (.inr s₂) τ₂ = .inr (K₂.sm.runState s₂ τ₂) := by
      intro s₂ m
      induction m with
      | zero => intro _; rfl
      | succ m ih =>
          intro τ₂
          dsimp [StateMachine.runState]
          rw [ih (takeTranscript m (Nat.le_succ m) τ₂)]
    have hpre : ∀ (j : ℕ) (hj : j ≤ k.1),
        let τj := takeTranscript j (by have := k.2; omega) τ
        smC.runState (if K₁.isDone (K₁.init a) then .inr (K₂.init (K₁.out (K₁.init a))) else .inl (K₁.init a)) τj =
          if K₁.isDone (K₁.sm.runState (K₁.init a) τj) then
            .inr (K₂.init (K₁.out (K₁.sm.runState (K₁.init a) τj)))
          else .inl (K₁.sm.runState (K₁.init a) τj) := by
      intro j
      induction j with
      | zero => intro _; rfl
      | succ j ih =>
          intro hj
          have hj_lt : j < k.1 := Nat.lt_of_succ_le hj
          have ihj := ih (Nat.le_of_lt hj_lt)
          have hnot_j : K₁.isDone (K₁.sm.runState (K₁.init a)
              (takeTranscript j (by have := k.2; omega) τ)) = false :=
            hk_mem.1 ⟨j, hj_lt⟩
          have htake_j : takeTranscript j (Nat.le_succ j) (takeTranscript (j + 1) (by have := k.2; omega) τ) =
              takeTranscript j (by have := k.2; omega) τ := rfl
          have hlast_j : takeTranscript (j + 1) (by have := k.2; omega) τ ⟨j, Nat.lt_succ_self j⟩ =
              τ ⟨j, by have := k.2; omega⟩ := rfl
          change smC.next (smC.runState _ (takeTranscript j (Nat.le_succ j) (takeTranscript (j + 1) (by have := k.2; omega) τ)))
              (takeTranscript (j + 1) (by have := k.2; omega) τ ⟨j, Nat.lt_succ_self j⟩).1
              (takeTranscript (j + 1) (by have := k.2; omega) τ ⟨j, Nat.lt_succ_self j⟩).2 = _
          rw [htake_j, ihj, hnot_j]
          rfl
    have hat_k : smC.runState
        (if K₁.isDone (K₁.init a) then .inr (K₂.init (K₁.out (K₁.init a))) else .inl (K₁.init a))
        (takeTranscript k.1 (by have := k.2; omega) τ) =
        .inr (K₂.init (K₁.out (K₁.sm.runState (K₁.init a) (takeTranscript k.1 (by have := k.2; omega) τ)))) := by
      rw [hpre k.1 le_rfl]
      have hd : K₁.isDone (K₁.sm.runState (K₁.init a) (takeTranscript k.1 (by have := k.2; omega) τ)) = true :=
        hk_mem.2
      simp [hd]
    -- Split `τ` at `k.1` and then at `N₂`!
    let rem : ℕ := N₁ - k.1
    have hsum_len : k.1 + (N₂ + rem) = N₁ + N₂ := by have := k.2; dsimp [rem]; omega
    have hsplit1 : τ = fun i =>
        appendTranscript (takeTranscript k.1 (by have := k.2; omega) τ)
          (appendTranscript (sliceTranscript k.1 N₂ (by have := k.2; omega) τ)
            (sliceTranscript (k.1 + N₂) rem (by dsimp [rem]; have := k.2; omega) τ))
          ⟨i.1, by omega⟩ := by
      funext i
      dsimp [appendTranscript, takeTranscript, sliceTranscript]
      split_ifs with h1 h2
      · rfl
      · congr 1; ext; dsimp only; omega
      · congr 1; ext; dsimp only; omega
    have hrun_eq : ∀ (n m : ℕ) (hnm : n = m) (s0 : Sum K₁.State K₂.State)
        (t1 : Transcript d n) (t2 : Transcript d m),
        (∀ i : Fin n, t1 i = t2 ⟨i.1, hnm ▸ i.2⟩) →
        smC.runState s0 t1 = smC.runState s0 t2 := by
      intro n m hnm s0 t1 t2 ht
      subst hnm; congr 1; exact funext ht
    have htot := hrun_eq (N₁ + N₂) (k.1 + (N₂ + rem)) hsum_len.symm
      (if K₁.isDone (K₁.init a) then .inr (K₂.init (K₁.out (K₁.init a))) else .inl (K₁.init a))
      τ (appendTranscript (takeTranscript k.1 (by have := k.2; omega) τ)
          (appendTranscript (sliceTranscript k.1 N₂ (by have := k.2; omega) τ)
            (sliceTranscript (k.1 + N₂) rem (by dsimp [rem]; have := k.2; omega) τ)))
      (fun i => congrFun hsplit1 i)
    change (match smC.runState _ τ with | .inl _ => false | .inr s₂ => K₂.isDone s₂) = true
    rw [htot, smC.runState_append, hat_k, hinr, K₂.sm.runState_append]
    have hdone2 : K₂.isDone (K₂.sm.runState
        (K₂.init (K₁.out (K₁.sm.runState (K₁.init a) (takeTranscript k.1 (by have := k.2; omega) τ))))
        (sliceTranscript k.1 N₂ (by have := k.2; omega) τ)) = true :=
      K₂.done_at_N _ _
    rw [K₂.runState_eq_of_isDone hdone2]
    exact hdone2
  out s :=
    match s with
    | .inl s₁ => K₂.out (K₂.init (K₁.out s₁))
    | .inr s₂ => K₂.out s₂
  out_meas := Measurable.sumElim (K₂.out_meas.comp (K₂.init_meas.comp K₁.out_meas)) K₂.out_meas

/-- Helper lemma: runState of `K₁.comp K₂` on `.inr s₂` stays `.inr (K₂.sm.runState s₂ _)`. -/
private lemma comp_runState_inr {N₁ N₂ : ℕ} {γ : Type} [MeasurableSpace γ]
    (K₁ : HaltingKernel d N₁ α β) (K₂ : HaltingKernel d N₂ β γ) (s₂ : K₂.State) :
    ∀ {m : ℕ} (τ₂ : Transcript d m),
      (K₁.comp K₂).sm.runState (.inr s₂) τ₂ = .inr (K₂.sm.runState s₂ τ₂)
  | 0, _ => rfl
  | m + 1, τ₂ => by
      dsimp only [StateMachine.runState]
      rw [comp_runState_inr K₁ K₂ s₂ (takeTranscript m (Nat.le_succ m) τ₂)]
      rfl

/-- Helper lemma: runState of `K₁.comp K₂` up to first halt of `K₁`. -/
private lemma comp_runState_before_halt {N₁ N₂ : ℕ} {γ : Type} [MeasurableSpace γ]
    (K₁ : HaltingKernel d N₁ α β) (K₂ : HaltingKernel d N₂ β γ) (a : α) :
    ∀ {k : ℕ} (τ₁ : Transcript d k),
      (∀ j : Fin k, K₁.isDone (K₁.sm.runState (K₁.init a) (takeTranscript j.1 j.2.le τ₁)) = false) →
      (K₁.comp K₂).sm.runState ((K₁.comp K₂).init a) τ₁ =
        if K₁.isDone (K₁.sm.runState (K₁.init a) τ₁) then
          .inr (K₂.init (K₁.out (K₁.sm.runState (K₁.init a) τ₁)))
        else .inl (K₁.sm.runState (K₁.init a) τ₁)
  | 0, _, _ => rfl
  | k + 1, τ₁, hprev => by
      have ih := comp_runState_before_halt K₁ K₂ a (takeTranscript k (Nat.le_succ k) τ₁) (fun j => by
        have h := hprev ⟨j.1, Nat.lt_trans j.2 (Nat.lt_succ_self k)⟩
        exact h)
      have hnot_k : K₁.isDone (K₁.sm.runState (K₁.init a) (takeTranscript k (Nat.le_succ k) τ₁)) = false :=
        hprev ⟨k, Nat.lt_succ_self k⟩
      dsimp [StateMachine.runState]
      rw [ih, hnot_k]
      rfl

/-- Helper lemma: on `K₁.haltEvent a k`, the density of `(K₁.comp K₂).take k` equals that of `K₁.take k`. -/
private lemma comp_canDensity_eq_on_haltEvent {N₁ N₂ : ℕ} {γ : Type} [MeasurableSpace γ]
    (K₁ : HaltingKernel d N₁ α β) (K₂ : HaltingKernel d N₂ β γ) (a : α)
    {f : EuclideanSpace ℝ (Fin d) → ℝ}
    {k : ℕ} (hk : k ≤ N₁) {τ₁ : Transcript d k} (hτ₁ : τ₁ ∈ K₁.haltEvent a k) :
    canDensity (((K₁.comp K₂).toBM a).take k (le_trans hk (Nat.le_add_right N₁ N₂))) f τ₁ =
      canDensity ((K₁.toBM a).take k hk) f τ₁ := by
  unfold canDensity
  refine Finset.prod_congr rfl fun j _ => ?_
  have hj_not : K₁.isDone (K₁.sm.runState (K₁.init a) (takeTranscript j.1 j.2.le τ₁)) = false :=
    hτ₁.1 j
  have hst := comp_runState_before_halt K₁ K₂ a (takeTranscript j.1 j.2.le τ₁) (fun i => by
    have h := hτ₁.1 ⟨i.1, Nat.lt_trans i.2 j.2⟩
    exact h)
  rw [hj_not] at hst
  simp only [Bool.false_eq_true, ↓reduceIte] at hst
  have hact : machineAction (((K₁.comp K₂).toBM a).take k (le_trans hk (Nat.le_add_right N₁ N₂))) τ₁ j =
      machineAction ((K₁.toBM a).take k hk) τ₁ j := by
    dsimp [machineAction, BinarizedMachine.take, toBM, StateMachine.toBinarizedMachine]
    rw [hst]; rfl
  rw [hact]

/-- Helper: exact transition bridge for `(K₁.comp K₂)` on any bounded measurable `Φ (τ₁, τ₂)`
depending on the pre-halt transcript of `K₁` and the `N₂`-step execution of `K₂`. -/
theorem integral_comp_split {N₁ N₂ : ℕ} {γ : Type} [MeasurableSpace γ]
    (K₁ : HaltingKernel d N₁ α β) (K₂ : HaltingKernel d N₂ β γ) (a : α)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    (Ψ : ∀ k : Fin (N₁ + 1), Transcript d k.1 → Transcript d N₂ → ℝ)
    (hΨ_meas : ∀ k, Measurable (Function.uncurry (Ψ k)))
    {C : ℝ} (hΨ_bd : ∀ k τ₁ τ₂, |Ψ k τ₁ τ₂| ≤ C) :
    ∫ τ, ∑ k : Fin (N₁ + 1), (K₁.haltEvent a k.1).indicator (fun τ₁ =>
        Ψ k τ₁ (sliceTranscript k.1 N₂ (by have := k.2; omega) τ))
        (takeTranscript k.1 (by have := k.2; omega) τ)
      ∂canMeasure ((K₁.comp K₂).toBM a) f =
    ∫ τ₁, ∑ k : Fin (N₁ + 1), (K₁.haltEvent a k.1).indicator (fun τ_k =>
        ∫ τ₂, Ψ k τ_k τ₂ ∂canMeasure (K₂.toBM (K₁.out (K₁.sm.runState (K₁.init a) τ_k))) f)
        (takeTranscript k.1 (Nat.le_of_lt_succ k.2) τ₁)
      ∂canMeasure (K₁.toBM a) f := by
  classical
  have : IsProbabilityMeasure (canMeasure ((K₁.comp K₂).toBM a) f) := isProbabilityMeasure_canMeasure _ hf
  have : IsProbabilityMeasure (canMeasure (K₁.toBM a) f) := isProbabilityMeasure_canMeasure _ hf
  -- Swap `∫` and `∑` on BOTH sides!
  have hmeasL : ∀ k : Fin (N₁ + 1), Measurable (fun τ : Transcript d (N₁ + N₂) =>
      (K₁.haltEvent a k.1).indicator (fun τ₁ =>
        Ψ k τ₁ (sliceTranscript k.1 N₂ (by have := k.2; omega) τ))
        (takeTranscript k.1 (by have := k.2; omega) τ)) := fun k => by
    have heq : (fun τ : Transcript d (N₁ + N₂) =>
        (K₁.haltEvent a k.1).indicator (fun τ₁ =>
          Ψ k τ₁ (sliceTranscript k.1 N₂ (by have := k.2; omega) τ))
          (takeTranscript k.1 (by have := k.2; omega) τ)) =
        fun τ => if takeTranscript k.1 (by have := k.2; omega) τ ∈ K₁.haltEvent a k.1 then
          Ψ k (takeTranscript k.1 (by have := k.2; omega) τ) (sliceTranscript k.1 N₂ (by have := k.2; omega) τ)
        else 0 := by
      funext τ; by_cases h : takeTranscript k.1 (by have := k.2; omega) τ ∈ K₁.haltEvent a k.1 <;>
        simp [Set.indicator, h]
    rw [heq]
    exact Measurable.ite ((measurable_takeTranscript k.1 (by have := k.2; omega)) (K₁.measurableSet_haltEvent a k.1))
      ((hΨ_meas k).comp ((measurable_takeTranscript k.1 (by have := k.2; omega)).prodMk
        (measurable_sliceTranscript k.1 N₂ (by have := k.2; omega))))
      measurable_const
  have hintL : ∀ k : Fin (N₁ + 1), Integrable (fun τ : Transcript d (N₁ + N₂) =>
      (K₁.haltEvent a k.1).indicator (fun τ₁ =>
        Ψ k τ₁ (sliceTranscript k.1 N₂ (by have := k.2; omega) τ))
        (takeTranscript k.1 (by have := k.2; omega) τ))
      (canMeasure ((K₁.comp K₂).toBM a) f) := fun k =>
    Integrable.of_bound (hmeasL k).aestronglyMeasurable (max C 0)
      (Filter.Eventually.of_forall fun τ => by
        by_cases h : takeTranscript k.1 (by have := k.2; omega) τ ∈ K₁.haltEvent a k.1
        · simp only [Set.indicator, h, ↓reduceIte, Real.norm_eq_abs]
          exact le_trans (hΨ_bd k _ _) (le_max_left _ _)
        · simp [Set.indicator, h])
  rw [integral_finsetSum Finset.univ fun k _ => hintL k]
  -- For each fixed `k : Fin (N₁ + 1)`, apply `integral_canMeasure_restart_at_stopping` with `inp = id`!
  have hstep : ∀ k : Fin (N₁ + 1),
      ∫ τ, (K₁.haltEvent a k.1).indicator (fun τ₁ =>
        Ψ k τ₁ (sliceTranscript k.1 N₂ (by have := k.2; omega) τ))
        (takeTranscript k.1 (by have := k.2; omega) τ) ∂canMeasure ((K₁.comp K₂).toBM a) f =
      ∫ τ₁, (K₁.haltEvent a k.1).indicator (fun τ_k =>
        ∫ τ₂, Ψ k τ_k τ₂ ∂canMeasure (K₂.toBM (K₁.out (K₁.sm.runState (K₁.init a) τ_k))) f)
        (takeTranscript k.1 (Nat.le_of_lt_succ k.2) τ₁) ∂canMeasure (K₁.toBM a) f := by
    intro k
    have hk_le : k.1 ≤ N₁ := Nat.le_of_lt_succ k.2
    have hk_add : k.1 + N₂ ≤ N₁ + N₂ := Nat.add_le_add_right hk_le N₂
    -- Direct split on `((K₁.comp K₂).toBM a).take (k.1 + N₂) hk_add`!
    let M_kb := ((K₁.comp K₂).toBM a).take (k.1 + N₂) hk_add
    have hmap_kb := canMeasure_map_take hk_add ((K₁.comp K₂).toBM a) hf
    have hsub_eq : ∀ τ_k ∈ K₁.haltEvent a k.1,
        M_kb.suffix τ_k = K₂.toBM (K₁.out (K₁.sm.runState (K₁.init a) τ_k)) := fun τ_k hτ => by
      dsimp [M_kb, BinarizedMachine.take, BinarizedMachine.suffix, toBM, StateMachine.toBinarizedMachine]
      congr
      funext j h c
      have hst := comp_runState_before_halt K₁ K₂ a τ_k hτ.1
      rw [hτ.2] at hst
      simp only [↓reduceIte] at hst
      rw [(K₁.comp K₂).sm.runState_append, hst, comp_runState_inr K₁ K₂]
      rfl
    have hL_fmeas : Measurable (fun τ : Transcript d (k.1 + N₂) =>
        (K₁.haltEvent a k.1).indicator (fun τ_k => Ψ k τ_k (suffixTranscript k.1 N₂ τ))
          (prefixTranscript k.1 N₂ τ)) := by
      have heq : (fun τ : Transcript d (k.1 + N₂) =>
          (K₁.haltEvent a k.1).indicator (fun τ_k => Ψ k τ_k (suffixTranscript k.1 N₂ τ))
            (prefixTranscript k.1 N₂ τ)) =
          fun τ => if prefixTranscript k.1 N₂ τ ∈ K₁.haltEvent a k.1 then
            Ψ k (prefixTranscript k.1 N₂ τ) (suffixTranscript k.1 N₂ τ) else 0 := by
        funext τ; by_cases h : prefixTranscript k.1 N₂ τ ∈ K₁.haltEvent a k.1 <;> simp [Set.indicator, h]
      rw [heq]
      exact Measurable.ite ((measurable_prefixTranscript k.1 N₂) (K₁.measurableSet_haltEvent a k.1))
        ((hΨ_meas k).comp ((measurable_prefixTranscript k.1 N₂).prodMk (measurable_suffixTranscript k.1 N₂)))
        measurable_const
    have hL_map := MeasureTheory.integral_map (μ := canMeasure ((K₁.comp K₂).toBM a) f)
      (measurable_takeTranscript (k.1 + N₂) hk_add).aemeasurable hL_fmeas.aestronglyMeasurable
    rw [hmap_kb] at hL_map
    change ∫ τ, (fun τ' : Transcript d (k.1 + N₂) =>
        (K₁.haltEvent a k.1).indicator (fun τ_k => Ψ k τ_k (suffixTranscript k.1 N₂ τ'))
          (prefixTranscript k.1 N₂ τ')) (takeTranscript (k.1 + N₂) hk_add τ)
      ∂canMeasure ((K₁.comp K₂).toBM a) f = _
    rw [← hL_map]
    have hsp := integral_canMeasure_split M_kb hf
      (Φ := fun τ_k τ₂ => (K₁.haltEvent a k.1).indicator (fun τ_k => Ψ k τ_k τ₂) τ_k)
      (by
        have heq : Function.uncurry (fun τ_k τ₂ => (K₁.haltEvent a k.1).indicator (fun τ_k => Ψ k τ_k τ₂) τ_k) =
            fun p => if p.1 ∈ K₁.haltEvent a k.1 then Ψ k p.1 p.2 else 0 := by
          funext p; dsimp [Function.uncurry]; by_cases h : p.1 ∈ K₁.haltEvent a k.1 <;> simp [Set.indicator, h]
        rw [heq]
        exact Measurable.ite (measurable_fst (K₁.measurableSet_haltEvent a k.1))
          (hΨ_meas k) measurable_const)
      (C := max C 0) (fun τ_k τ₂ => by
        by_cases h : τ_k ∈ K₁.haltEvent a k.1
        · simp only [Set.indicator, h, ↓reduceIte]; exact le_trans (hΨ_bd k _ _) (le_max_left _ _)
        · simp [Set.indicator, h])
    rw [hsp]
    -- Replace `M_kb.suffix τ_k` by `K₂.toBM ...` on `haltEvent` and switch outer measure from `comp` to `K₁`!
    have hcongr_in : (fun τ_k : Transcript d k.1 =>
        ∫ τ₂, (K₁.haltEvent a k.1).indicator (fun τ_k => Ψ k τ_k τ₂) τ_k ∂canMeasure (M_kb.suffix τ_k) f) =
        fun τ_k => (K₁.haltEvent a k.1).indicator (fun τ_k =>
          ∫ τ₂, Ψ k τ_k τ₂ ∂canMeasure (K₂.toBM (K₁.out (K₁.sm.runState (K₁.init a) τ_k))) f) τ_k := by
      funext τ_k
      by_cases h : τ_k ∈ K₁.haltEvent a k.1
      · simp only [Set.indicator, h, ↓reduceIte, hsub_eq τ_k h]
      · simp [Set.indicator, h]
    rw [hcongr_in]
    -- Show the `baseMeasure d k.1` density integral matches `(K₁.toBM a).take k.1 hk_le`!
    have htake_eq : M_kb.take k.1 (Nat.le_add_right _ _) =
        ((K₁.comp K₂).toBM a).take k.1 (le_trans hk_le (Nat.le_add_right N₁ N₂)) := rfl
    rw [htake_eq, integral_canMeasure_eq _ hf]
    have hdens_eq : ∀ τ_k : Transcript d k.1,
        canDensity (((K₁.comp K₂).toBM a).take k.1 (le_trans hk_le (Nat.le_add_right N₁ N₂))) f τ_k *
          (K₁.haltEvent a k.1).indicator (fun τ_k =>
            ∫ τ₂, Ψ k τ_k τ₂ ∂canMeasure (K₂.toBM (K₁.out (K₁.sm.runState (K₁.init a) τ_k))) f) τ_k =
        canDensity ((K₁.toBM a).take k.1 hk_le) f τ_k *
          (K₁.haltEvent a k.1).indicator (fun τ_k =>
            ∫ τ₂, Ψ k τ_k τ₂ ∂canMeasure (K₂.toBM (K₁.out (K₁.sm.runState (K₁.init a) τ_k))) f) τ_k := by
      intro τ_k
      by_cases h : τ_k ∈ K₁.haltEvent a k.1
      · rw [comp_canDensity_eq_on_haltEvent K₁ K₂ a hk_le h]
      · simp [Set.indicator, h]
    simp_rw [hdens_eq]
    rw [← integral_canMeasure_eq ((K₁.toBM a).take k.1 hk_le) hf]
    -- Pull back along `takeTranscript k.1 hk_le`!
    have hR_meas : Measurable (fun τ_k : Transcript d k.1 =>
        (K₁.haltEvent a k.1).indicator (fun τ_k =>
          ∫ τ₂, Ψ k τ_k τ₂ ∂canMeasure (K₂.toBM (K₁.out (K₁.sm.runState (K₁.init a) τ_k))) f) τ_k) := by
      have hjoint : Measurable (fun p : Transcript d k.1 × Transcript d N₂ =>
          canDensity (K₂.toBM (K₁.out (K₁.sm.runState (K₁.init a) p.1))) f p.2 * Ψ k p.1 p.2) := by
        have hdens2 : Measurable (fun p : Transcript d k.1 × Transcript d N₂ =>
            canDensity (K₂.toBM (K₁.out (K₁.sm.runState (K₁.init a) p.1))) f p.2) := by
          refine Finset.measurable_prod Finset.univ fun j _ => ?_
          have hinit2 : Measurable (fun τ_k : Transcript d k.1 =>
              K₂.init (K₁.out (K₁.sm.runState (K₁.init a) τ_k))) :=
            K₂.init_meas.comp (K₁.out_meas.comp ((K₁.sm.measurable_runState k.1).comp
              (measurable_const.prodMk measurable_id)))
          have hact2 : Measurable (fun p : Transcript d k.1 × Transcript d N₂ =>
              machineAction (K₂.toBM (K₁.out (K₁.sm.runState (K₁.init a) p.1))) p.2 j) :=
            K₂.sm.act_meas.comp (((K₂.sm.measurable_runState j.1).comp
              ((hinit2.comp measurable_fst).prodMk ((measurable_takeTranscript j.1 j.2.le).comp measurable_snd))).prodMk
              (measurable_fst.comp ((measurable_pi_apply j).comp measurable_snd)))
          have hfy := hf.1.comp hact2
          have hb : Measurable (fun p : Transcript d k.1 × Transcript d N₂ => (p.2 j).2) :=
            measurable_snd.comp ((measurable_pi_apply j).comp measurable_snd)
          have hbf : (fun p : Transcript d k.1 × Transcript d N₂ =>
              bernFactor f (machineAction (K₂.toBM (K₁.out (K₁.sm.runState (K₁.init a) p.1))) p.2 j) (p.2 j).2) =
              fun p => if (p.2 j).2 = true then
                f (machineAction (K₂.toBM (K₁.out (K₁.sm.runState (K₁.init a) p.1))) p.2 j)
              else 1 - f (machineAction (K₂.toBM (K₁.out (K₁.sm.runState (K₁.init a) p.1))) p.2 j) := by
            funext p; cases (p.2 j).2 <;> simp [bernFactor]
          rw [hbf]
          exact Measurable.ite (hb (measurableSet_singleton true)) hfy (measurable_const.sub hfy)
        exact hdens2.mul (hΨ_meas k)
      have hint_m : Measurable (fun τ_k : Transcript d k.1 =>
          ∫ τ₂, Ψ k τ_k τ₂ ∂canMeasure (K₂.toBM (K₁.out (K₁.sm.runState (K₁.init a) τ_k))) f) := by
        have hrew : (fun τ_k : Transcript d k.1 =>
            ∫ τ₂, Ψ k τ_k τ₂ ∂canMeasure (K₂.toBM (K₁.out (K₁.sm.runState (K₁.init a) τ_k))) f) =
            fun τ_k => ∫ τ₂, canDensity (K₂.toBM (K₁.out (K₁.sm.runState (K₁.init a) τ_k))) f τ₂ *
              Ψ k τ_k τ₂ ∂baseMeasure d N₂ :=
          funext fun τ_k => integral_canMeasure_eq _ hf _
        rw [hrew]
        exact ((show Measurable (Function.uncurry fun τ_k τ₂ =>
            canDensity (K₂.toBM (K₁.out (K₁.sm.runState (K₁.init a) τ_k))) f τ₂ * Ψ k τ_k τ₂) from hjoint).stronglyMeasurable.integral_prod_right
          (ν := baseMeasure d N₂)).measurable
      exact hint_m.indicator (K₁.measurableSet_haltEvent a k.1)
    have hmap1 := canMeasure_map_take hk_le (K₁.toBM a) hf
    have hR_map := MeasureTheory.integral_map (μ := canMeasure (K₁.toBM a) f)
      (measurable_takeTranscript k.1 hk_le).aemeasurable hR_meas.aestronglyMeasurable
    rw [hmap1] at hR_map
    exact hR_map
  have hR_int : ∀ k : Fin (N₁ + 1), Integrable (fun τ₁ : Transcript d N₁ =>
      (K₁.haltEvent a k.1).indicator (fun τ_k =>
        ∫ τ₂, Ψ k τ_k τ₂ ∂canMeasure (K₂.toBM (K₁.out (K₁.sm.runState (K₁.init a) τ_k))) f)
        (takeTranscript k.1 (Nat.le_of_lt_succ k.2) τ₁))
      (canMeasure (K₁.toBM a) f) := fun k => by
    -- Measurability already shown inside `hstep` via `hR_meas`? Let's prove cleanly!
    have hjoint : Measurable (fun p : Transcript d k.1 × Transcript d N₂ =>
        canDensity (K₂.toBM (K₁.out (K₁.sm.runState (K₁.init a) p.1))) f p.2 * Ψ k p.1 p.2) := by
      have hdens2 : Measurable (fun p : Transcript d k.1 × Transcript d N₂ =>
          canDensity (K₂.toBM (K₁.out (K₁.sm.runState (K₁.init a) p.1))) f p.2) := by
        refine Finset.measurable_prod Finset.univ fun j _ => ?_
        have hinit2 : Measurable (fun τ_k : Transcript d k.1 =>
            K₂.init (K₁.out (K₁.sm.runState (K₁.init a) τ_k))) :=
          K₂.init_meas.comp (K₁.out_meas.comp ((K₁.sm.measurable_runState k.1).comp
            (measurable_const.prodMk measurable_id)))
        have hact2 : Measurable (fun p : Transcript d k.1 × Transcript d N₂ =>
            machineAction (K₂.toBM (K₁.out (K₁.sm.runState (K₁.init a) p.1))) p.2 j) :=
          K₂.sm.act_meas.comp (((K₂.sm.measurable_runState j.1).comp
            ((hinit2.comp measurable_fst).prodMk ((measurable_takeTranscript j.1 j.2.le).comp measurable_snd))).prodMk
            (measurable_fst.comp ((measurable_pi_apply j).comp measurable_snd)))
        have hfy := hf.1.comp hact2
        have hb : Measurable (fun p : Transcript d k.1 × Transcript d N₂ => (p.2 j).2) :=
          measurable_snd.comp ((measurable_pi_apply j).comp measurable_snd)
        have hbf : (fun p : Transcript d k.1 × Transcript d N₂ =>
            bernFactor f (machineAction (K₂.toBM (K₁.out (K₁.sm.runState (K₁.init a) p.1))) p.2 j) (p.2 j).2) =
            fun p => if (p.2 j).2 = true then
              f (machineAction (K₂.toBM (K₁.out (K₁.sm.runState (K₁.init a) p.1))) p.2 j)
            else 1 - f (machineAction (K₂.toBM (K₁.out (K₁.sm.runState (K₁.init a) p.1))) p.2 j) := by
          funext p; cases (p.2 j).2 <;> simp [bernFactor]
        rw [hbf]
        exact Measurable.ite (hb (measurableSet_singleton true)) hfy (measurable_const.sub hfy)
      exact hdens2.mul (hΨ_meas k)
    have hint_m : Measurable (fun τ_k : Transcript d k.1 =>
        ∫ τ₂, Ψ k τ_k τ₂ ∂canMeasure (K₂.toBM (K₁.out (K₁.sm.runState (K₁.init a) τ_k))) f) := by
      have hrew : (fun τ_k : Transcript d k.1 =>
          ∫ τ₂, Ψ k τ_k τ₂ ∂canMeasure (K₂.toBM (K₁.out (K₁.sm.runState (K₁.init a) τ_k))) f) =
          fun τ_k => ∫ τ₂, canDensity (K₂.toBM (K₁.out (K₁.sm.runState (K₁.init a) τ_k))) f τ₂ *
            Ψ k τ_k τ₂ ∂baseMeasure d N₂ :=
        funext fun τ_k => integral_canMeasure_eq _ hf _
      rw [hrew]
      exact ((show Measurable (Function.uncurry fun τ_k τ₂ =>
          canDensity (K₂.toBM (K₁.out (K₁.sm.runState (K₁.init a) τ_k))) f τ₂ * Ψ k τ_k τ₂) from hjoint).stronglyMeasurable.integral_prod_right
        (ν := baseMeasure d N₂)).measurable
    refine Integrable.of_bound ((hint_m.indicator (K₁.measurableSet_haltEvent a k.1)).comp
      (measurable_takeTranscript k.1 (Nat.le_of_lt_succ k.2))).aestronglyMeasurable (max C 0)
      (Filter.Eventually.of_forall fun τ₁ => ?_)
    by_cases h : takeTranscript k.1 (Nat.le_of_lt_succ k.2) τ₁ ∈ K₁.haltEvent a k.1
    · simp only [Set.indicator, h, ↓reduceIte, Real.norm_eq_abs]
      have : IsProbabilityMeasure (canMeasure (K₂.toBM (K₁.out (K₁.sm.runState (K₁.init a)
          (takeTranscript k.1 (Nat.le_of_lt_succ k.2) τ₁)))) f) := isProbabilityMeasure_canMeasure _ hf
      calc |∫ τ₂, Ψ k (takeTranscript k.1 (Nat.le_of_lt_succ k.2) τ₁) τ₂
              ∂canMeasure (K₂.toBM (K₁.out (K₁.sm.runState (K₁.init a)
                (takeTranscript k.1 (Nat.le_of_lt_succ k.2) τ₁)))) f|
          ≤ ∫ τ₂, |Ψ k (takeTranscript k.1 (Nat.le_of_lt_succ k.2) τ₁) τ₂|
              ∂canMeasure (K₂.toBM (K₁.out (K₁.sm.runState (K₁.init a)
                (takeTranscript k.1 (Nat.le_of_lt_succ k.2) τ₁)))) f := abs_integral_le_integral_abs
        _ ≤ ∫ _τ₂, (max C 0)
              ∂canMeasure (K₂.toBM (K₁.out (K₁.sm.runState (K₁.init a)
                (takeTranscript k.1 (Nat.le_of_lt_succ k.2) τ₁)))) f := integral_mono_of_nonneg
            (Filter.Eventually.of_forall fun _ => abs_nonneg _) (integrable_const _)
            (Filter.Eventually.of_forall fun τ₂ => le_trans (hΨ_bd k _ _) (le_max_left _ _))
        _ = max C 0 := by rw [integral_const, probReal_univ, one_smul]
    · simp [Set.indicator, h]
  rw [integral_finsetSum Finset.univ fun k _ => hR_int k]
  exact Finset.sum_congr rfl fun k _ => hstep k

/-- Exact Markov output law for sequential composition `K₁.comp K₂`! -/
theorem integral_comp_out {N₁ N₂ : ℕ} {γ : Type} [MeasurableSpace γ]
    (K₁ : HaltingKernel d N₁ α β) (K₂ : HaltingKernel d N₂ β γ) (a : α)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    {Φ : γ → ℝ} (hΦ_meas : Measurable Φ) {C : ℝ} (hΦ_bd : ∀ y, |Φ y| ≤ C) :
    ∫ τ, Φ ((K₁.comp K₂).output a τ) ∂canMeasure ((K₁.comp K₂).toBM a) f =
      ∫ τ₁, (∫ τ₂, Φ (K₂.output (K₁.output a τ₁) τ₂) ∂canMeasure (K₂.toBM (K₁.output a τ₁)) f)
        ∂canMeasure (K₁.toBM a) f := by
  let Ψ : ∀ k : Fin (N₁ + 1), Transcript d k.1 → Transcript d N₂ → ℝ :=
    fun k τ_k τ₂ => Φ (K₂.output (K₁.out (K₁.sm.runState (K₁.init a) τ_k)) τ₂)
  have hΨ_meas : ∀ k : Fin (N₁ + 1), Measurable (Function.uncurry (Ψ k)) := fun k =>
    hΦ_meas.comp (K₂.measurable_output.comp
      ((K₁.out_meas.comp ((K₁.sm.measurable_runState k.1).comp
        (measurable_const.prodMk measurable_fst))).prodMk measurable_snd))
  have hsplit := integral_comp_split K₁ K₂ a hf Ψ hΨ_meas (C := C) (fun k τ_k τ₂ => hΦ_bd _)
  have hL_eq : ∀ τ : Transcript d (N₁ + N₂),
      Φ ((K₁.comp K₂).output a τ) =
        ∑ k : Fin (N₁ + 1), (K₁.haltEvent a k.1).indicator (fun τ_k =>
          Ψ k τ_k (sliceTranscript k.1 N₂ (by have := k.2; omega) τ))
          (takeTranscript k.1 (by have := k.2; omega) τ) := by
    intro τ
    obtain ⟨k0, hk0_mem, hk0_uniq⟩ := K₁.existsUnique_haltEvent a (takeTranscript N₁ (Nat.le_add_right N₁ N₂) τ)
    rw [Finset.sum_eq_single k0]
    · have hmem : takeTranscript k0.1 (by have := k0.2; omega) τ ∈ K₁.haltEvent a k0.1 := hk0_mem
      simp only [Set.indicator, hmem, ↓reduceIte, Ψ]
      congr 1
      -- Show `(K₁.comp K₂).output a τ = K₂.output b (slice k0.1 N₂ τ)`!
      let rem : ℕ := N₁ - k0.1
      have hsum_len : k0.1 + (N₂ + rem) = N₁ + N₂ := by have := k0.2; dsimp [rem]; omega
      have hsplit1 : τ = fun i =>
          appendTranscript (takeTranscript k0.1 (by have := k0.2; omega) τ)
            (appendTranscript (sliceTranscript k0.1 N₂ (by have := k0.2; omega) τ)
              (sliceTranscript (k0.1 + N₂) rem (by dsimp [rem]; have := k0.2; omega) τ))
            ⟨i.1, by omega⟩ := by
        funext i; dsimp [appendTranscript, takeTranscript, sliceTranscript]
        split_ifs with h1 h2
        · rfl
        · congr 1; ext; dsimp only; omega
        · congr 1; ext; dsimp only; omega
      have hrun_eq : ∀ (n m : ℕ) (hnm : n = m) (s0 : (K₁.comp K₂).State)
          (t1 : Transcript d n) (t2 : Transcript d m),
          (∀ i : Fin n, t1 i = t2 ⟨i.1, hnm ▸ i.2⟩) →
          (K₁.comp K₂).sm.runState s0 t1 = (K₁.comp K₂).sm.runState s0 t2 := by
        intro n m hnm s0 t1 t2 ht; subst hnm; congr 1; exact funext ht
      have htot := hrun_eq (N₁ + N₂) (k0.1 + (N₂ + rem)) hsum_len.symm ((K₁.comp K₂).init a) τ
        (appendTranscript (takeTranscript k0.1 (by have := k0.2; omega) τ)
          (appendTranscript (sliceTranscript k0.1 N₂ (by have := k0.2; omega) τ)
            (sliceTranscript (k0.1 + N₂) rem (by dsimp [rem]; have := k0.2; omega) τ)))
        (fun i => congrFun hsplit1 i)
      have hat_k0 := comp_runState_before_halt K₁ K₂ a (takeTranscript k0.1 (by have := k0.2; omega) τ) hmem.1
      rw [hmem.2] at hat_k0
      simp only [↓reduceIte] at hat_k0
      unfold output
      rw [htot, (K₁.comp K₂).sm.runState_append, hat_k0, comp_runState_inr K₁ K₂, K₂.sm.runState_append]
      have hdone2 := K₂.done_at_N (K₁.out (K₁.sm.runState (K₁.init a) (takeTranscript k0.1 (by have := k0.2; omega) τ)))
        (sliceTranscript k0.1 N₂ (by have := k0.2; omega) τ)
      rw [K₂.runState_eq_of_isDone hdone2]
      rfl
    · intro k _ hk_ne
      have hnot : takeTranscript k.1 (by have := k.2; omega) τ ∉ K₁.haltEvent a k.1 := fun hmem =>
        hk_ne (hk0_uniq k hmem)
      simp [Set.indicator, hnot]
    · intro h; exact absurd (Finset.mem_univ k0) h
  have hR_eq : ∀ τ₁ : Transcript d N₁,
      (∫ τ₂, Φ (K₂.output (K₁.output a τ₁) τ₂) ∂canMeasure (K₂.toBM (K₁.output a τ₁)) f) =
        ∑ k : Fin (N₁ + 1), (K₁.haltEvent a k.1).indicator (fun τ_k =>
          ∫ τ₂, Ψ k τ_k τ₂ ∂canMeasure (K₂.toBM (K₁.out (K₁.sm.runState (K₁.init a) τ_k))) f)
          (takeTranscript k.1 (Nat.le_of_lt_succ k.2) τ₁) := by
    intro τ₁
    obtain ⟨k0, hk0_mem, hk0_uniq⟩ := K₁.existsUnique_haltEvent a τ₁
    rw [Finset.sum_eq_single k0]
    · simp only [Set.indicator, hk0_mem, ↓reduceIte, Ψ]
      have hst_eq : K₁.sm.runState (K₁.init a) τ₁ =
          K₁.sm.runState (K₁.init a) (takeTranscript k0.1 (Nat.le_of_lt_succ k0.2) τ₁) := by
        exact K₁.stateAt_eq_of_isDone a τ₁ (Nat.le_of_lt_succ k0.2) le_rfl hk0_mem.2
      unfold output
      rw [hst_eq]
    · intro k _ hk_ne
      have hnot : takeTranscript k.1 (Nat.le_of_lt_succ k.2) τ₁ ∉ K₁.haltEvent a k.1 := fun hmem =>
        hk_ne (hk0_uniq k hmem)
      simp [Set.indicator, hnot]
    · intro h; exact absurd (Finset.mem_univ k0) h
  simp_rw [hL_eq, hR_eq]
  exact hsplit

/-- Exact additive expected active cost for sequential composition `K₁.comp K₂`! -/
theorem expected_activeCost_comp {N₁ N₂ : ℕ} {γ : Type} [MeasurableSpace γ]
    (K₁ : HaltingKernel d N₁ α β) (K₂ : HaltingKernel d N₂ β γ) (a : α)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f) :
    ∫ τ, (K₁.comp K₂).activeCost a f τ ∂canMeasure ((K₁.comp K₂).toBM a) f =
      (∫ τ₁, K₁.activeCost a f τ₁ ∂canMeasure (K₁.toBM a) f) +
        ∫ τ₁, (∫ τ₂, K₂.activeCost (K₁.output a τ₁) f τ₂ ∂canMeasure (K₂.toBM (K₁.output a τ₁)) f)
          ∂canMeasure (K₁.toBM a) f := by
  let cost1 : ∀ k : Fin (N₁ + 1), Transcript d k.1 → ℝ := fun k τ_k =>
    ∑ t : Fin k.1, (f (machineAction ((K₁.toBM a).take k.1 (Nat.le_of_lt_succ k.2)) τ_k t) -
      ⨅ x : UnitBall d, f x.1)
  let Ψ : ∀ k : Fin (N₁ + 1), Transcript d k.1 → Transcript d N₂ → ℝ :=
    fun k τ_k τ₂ => cost1 k τ_k + K₂.activeCost (K₁.out (K₁.sm.runState (K₁.init a) τ_k)) f τ₂
  have hΨ_meas : ∀ k : Fin (N₁ + 1), Measurable (Function.uncurry (Ψ k)) := fun k => by
    have hm1 : Measurable (fun τ_k : Transcript d k.1 => cost1 k τ_k) :=
      Finset.measurable_sum Finset.univ fun t _ =>
        (hf.1.comp (machineAction_measurable _ t)).sub measurable_const
    have hm2 : Measurable (fun p : Transcript d k.1 × Transcript d N₂ =>
        K₂.activeCost (K₁.out (K₁.sm.runState (K₁.init a) p.1)) f p.2) := by
      refine Finset.measurable_sum Finset.univ fun t _ => ?_
      have hout1 : Measurable (fun p : Transcript d k.1 × Transcript d N₂ =>
          K₁.out (K₁.sm.runState (K₁.init a) p.1)) :=
        K₁.out_meas.comp ((K₁.sm.measurable_runState k.1).comp (measurable_const.prodMk measurable_fst))
      have hst2 : Measurable (fun p : Transcript d k.1 × Transcript d N₂ =>
          K₂.isDone (K₂.stateAt (K₁.out (K₁.sm.runState (K₁.init a) p.1)) t.1 t.2.le p.2)) :=
        K₂.isDone_meas.comp ((K₂.measurable_stateAt t.1 t.2.le).comp (hout1.prodMk measurable_snd))
      have hact2 : Measurable (fun p : Transcript d k.1 × Transcript d N₂ =>
          machineAction (K₂.toBM (K₁.out (K₁.sm.runState (K₁.init a) p.1))) p.2 t) :=
        K₂.sm.act_meas.comp (((K₂.sm.measurable_runState t.1).comp
          ((K₂.init_meas.comp hout1).prodMk ((measurable_takeTranscript t.1 t.2.le).comp measurable_snd))).prodMk
          (measurable_fst.comp ((measurable_pi_apply t).comp measurable_snd)))
      exact Measurable.ite (hst2 (measurableSet_singleton true)) measurable_const
        ((hf.1.comp hact2).sub measurable_const)
    exact (hm1.comp measurable_fst).add hm2
  have hΨ_bd : ∀ k τ_k τ₂, |Ψ k τ_k τ₂| ≤ (N₁ : ℝ) + (N₂ : ℝ) := fun k τ_k τ₂ => by
    have hbdd : BddBelow (Set.range fun x : UnitBall d => f x.1) :=
      ⟨0, by rintro _ ⟨x, rfl⟩; exact (hf.2.2 x.1 x.2).1⟩
    have hinf_nn : 0 ≤ ⨅ x : UnitBall d, f x.1 := by
      have : Nonempty (UnitBall d) := ⟨⟨0, zero_mem_unitBall⟩⟩
      exact le_ciInf fun x => (hf.2.2 x.1 x.2).1
    have hc1_nn : 0 ≤ cost1 k τ_k := Finset.sum_nonneg fun t _ =>
      sub_nonneg.mpr (ciInf_le hbdd ⟨machineAction ((K₁.toBM a).take k.1 (Nat.le_of_lt_succ k.2)) τ_k t,
        machineAction_mem _ _ _⟩)
    have hc1_le : cost1 k τ_k ≤ (N₁ : ℝ) := by
      calc cost1 k τ_k ≤ ∑ _t : Fin k.1, (1 : ℝ) := Finset.sum_le_sum fun t _ => by
            have hbd := hf.2.2 _ (machineAction_mem ((K₁.toBM a).take k.1 (Nat.le_of_lt_succ k.2)) τ_k t); linarith
        _ = (k.1 : ℝ) := by simp
        _ ≤ (N₁ : ℝ) := Nat.cast_le.mpr (Nat.le_of_lt_succ k.2)
    have hc2_nn := K₂.activeCost_nonneg (K₁.out (K₁.sm.runState (K₁.init a) τ_k)) hf τ₂
    have hc2_le := K₂.activeCost_le_budget (K₁.out (K₁.sm.runState (K₁.init a) τ_k)) hf τ₂
    dsimp [Ψ]
    rw [abs_of_nonneg (by linarith)]
    linarith
  have hsplit := integral_comp_split K₁ K₂ a hf Ψ hΨ_meas (C := (N₁ : ℝ) + (N₂ : ℝ)) hΨ_bd
  -- Pathwise identity on LHS: `(K₁.comp K₂).activeCost a f τ = ∑ k, indicator (haltEvent k) (Ψ k ...)`.
  have hL_eq : ∀ τ : Transcript d (N₁ + N₂),
      (K₁.comp K₂).activeCost a f τ =
        ∑ k : Fin (N₁ + 1), (K₁.haltEvent a k.1).indicator (fun τ_k =>
          Ψ k τ_k (sliceTranscript k.1 N₂ (by have := k.2; omega) τ))
          (takeTranscript k.1 (by have := k.2; omega) τ) := by
    intro τ
    obtain ⟨k0, hk0_mem, hk0_uniq⟩ := K₁.existsUnique_haltEvent a (takeTranscript N₁ (Nat.le_add_right N₁ N₂) τ)
    rw [Finset.sum_eq_single k0]
    · have hmem : takeTranscript k0.1 (by have := k0.2; omega) τ ∈ K₁.haltEvent a k0.1 := hk0_mem
      simp only [Set.indicator, hmem, ↓reduceIte, Ψ]
      -- Partition `Fin (N₁ + N₂)` into `t < k0`, `k0 ≤ t < k0 + N₂`, `t ≥ k0 + N₂`!
      let b0 := K₁.out (K₁.sm.runState (K₁.init a) (takeTranscript k0.1 (by have := k0.2; omega) τ))
      have hat_k0 := comp_runState_before_halt K₁ K₂ a (takeTranscript k0.1 (by have := k0.2; omega) τ) hmem.1
      rw [hmem.2] at hat_k0
      simp only [↓reduceIte] at hat_k0
      have hterm_lt : ∀ t : Fin (N₁ + N₂), (ht : t.1 < k0.1) →
          (if (K₁.comp K₂).isDone ((K₁.comp K₂).stateAt a t.1 t.2.le τ) then 0 else
            (f (machineAction ((K₁.comp K₂).toBM a) τ t) - ⨅ x : UnitBall d, f x.1)) =
          f (machineAction ((K₁.toBM a).take k0.1 (Nat.le_of_lt_succ k0.2))
              (takeTranscript k0.1 (by have := k0.2; omega) τ) ⟨t.1, ht⟩) - ⨅ x : UnitBall d, f x.1 := by
        intro t ht
        have hst := comp_runState_before_halt K₁ K₂ a (takeTranscript t.1 t.2.le τ) (fun i => by
          have h := hmem.1 ⟨i.1, Nat.lt_trans i.2 ht⟩
          exact h)
        have hnot : K₁.isDone (K₁.sm.runState (K₁.init a) (takeTranscript t.1 t.2.le τ)) = false :=
          hmem.1 ⟨t.1, ht⟩
        rw [hnot] at hst
        simp only [Bool.false_eq_true, ↓reduceIte] at hst
        change (if (K₁.comp K₂).isDone ((K₁.comp K₂).sm.runState ((K₁.comp K₂).init a) (takeTranscript t.1 t.2.le τ))
            then 0 else _) = _
        rw [hst]
        change (if false = true then 0 else _) = _
        simp only [Bool.false_eq_true, ↓reduceIte]
        congr 1; congr 1
        dsimp [machineAction, BinarizedMachine.take, toBM, StateMachine.toBinarizedMachine]
        rw [hst]; rfl
      have hterm_mid : ∀ j : Fin N₂,
          let t : Fin (N₁ + N₂) := ⟨k0.1 + j.1, by have := k0.2; have := j.2; omega⟩
          (if (K₁.comp K₂).isDone ((K₁.comp K₂).stateAt a t.1 t.2.le τ) then 0 else
            (f (machineAction ((K₁.comp K₂).toBM a) τ t) - ⨅ x : UnitBall d, f x.1)) =
          (if K₂.isDone (K₂.stateAt b0 j.1 j.2.le (sliceTranscript k0.1 N₂ (by have := k0.2; omega) τ)) then 0 else
            (f (machineAction (K₂.toBM b0) (sliceTranscript k0.1 N₂ (by have := k0.2; omega) τ) j) -
              ⨅ x : UnitBall d, f x.1)) := by
        intro j
        let t : Fin (N₁ + N₂) := ⟨k0.1 + j.1, by have := k0.2; have := j.2; omega⟩
        have htk : takeTranscript (k0.1 + j.1) t.2.le τ =
            appendTranscript (takeTranscript k0.1 (by have := k0.2; omega) τ)
              (takeTranscript j.1 j.2.le (sliceTranscript k0.1 N₂ (by have := k0.2; omega) τ)) := by
          funext i; dsimp [takeTranscript, appendTranscript, sliceTranscript]
          split_ifs with h1
          · rfl
          · congr 1; ext; dsimp only; omega
        have hst : (K₁.comp K₂).stateAt a t.1 t.2.le τ =
            .inr (K₂.stateAt b0 j.1 j.2.le (sliceTranscript k0.1 N₂ (by have := k0.2; omega) τ)) := by
          dsimp [stateAt, t]
          rw [htk, (K₁.comp K₂).sm.runState_append, hat_k0, comp_runState_inr K₁ K₂]
        change (if (K₁.comp K₂).isDone ((K₁.comp K₂).stateAt a t.1 t.2.le τ) then 0 else _) = _
        rw [hst]
        have hact : machineAction ((K₁.comp K₂).toBM a) τ t =
            machineAction (K₂.toBM b0) (sliceTranscript k0.1 N₂ (by have := k0.2; omega) τ) j := by
          dsimp [machineAction, toBM, StateMachine.toBinarizedMachine]
          change (K₁.comp K₂).sm.act ((K₁.comp K₂).stateAt a t.1 t.2.le τ) (τ t).1 = _
          rw [hst]; rfl
        rw [hact]; rfl
      have hterm_hi : ∀ t : Fin (N₁ + N₂), k0.1 + N₂ ≤ t.1 →
          (if (K₁.comp K₂).isDone ((K₁.comp K₂).stateAt a t.1 t.2.le τ) then 0 else
            (f (machineAction ((K₁.comp K₂).toBM a) τ t) - ⨅ x : UnitBall d, f x.1)) = 0 := by
        intro t ht
        have hdone_at : (K₁.comp K₂).isDone ((K₁.comp K₂).stateAt a (k0.1 + N₂) (by have := k0.2; omega) τ) = true := by
          have htk : takeTranscript (k0.1 + N₂) (by have := k0.2; omega) τ =
              appendTranscript (takeTranscript k0.1 (by have := k0.2; omega) τ)
                (sliceTranscript k0.1 N₂ (by have := k0.2; omega) τ) := by
            funext i; dsimp [takeTranscript, appendTranscript, sliceTranscript]
            split_ifs with h1
            · rfl
            · congr 1; ext; dsimp only; omega
          dsimp [stateAt]
          rw [htk, (K₁.comp K₂).sm.runState_append, hat_k0, comp_runState_inr K₁ K₂]
          exact K₂.done_at_N b0 _
        have hst_t := (K₁.comp K₂).stateAt_eq_of_isDone a τ ht t.2.le hdone_at
        rw [hst_t, hdone_at]; simp
      -- Sum over `Fin (N₁ + N₂)` by splitting at `k0.1` and `k0.1 + N₂`!
      unfold activeCost
      let g : Fin (N₁ + N₂) → ℝ := fun t =>
        if (K₁.comp K₂).isDone ((K₁.comp K₂).stateAt a t.1 t.2.le τ) then 0 else
          (f (machineAction ((K₁.comp K₂).toBM a) τ t) - ⨅ x : UnitBall d, f x.1)
      change ∑ t : Fin (N₁ + N₂), g t = cost1 k0 (takeTranscript k0.1 _ τ) + _
      let S1 : Finset (Fin (N₁ + N₂)) := Finset.univ.filter fun t => t.1 < k0.1
      let S2 : Finset (Fin (N₁ + N₂)) := Finset.univ.filter fun t => k0.1 ≤ t.1 ∧ t.1 < k0.1 + N₂
      let S3 : Finset (Fin (N₁ + N₂)) := Finset.univ.filter fun t => k0.1 + N₂ ≤ t.1
      have huniv : (Finset.univ : Finset (Fin (N₁ + N₂))) = (S1 ∪ S2) ∪ S3 := by
        ext t; simp only [Finset.mem_univ, Finset.mem_union, Finset.mem_filter, true_and, true_iff, S1, S2, S3]
        omega
      have hd12 : Disjoint S1 S2 := Finset.disjoint_filter.mpr fun _ _ h1 h2 => by omega
      have hd123 : Disjoint (S1 ∪ S2) S3 := by
        rw [Finset.disjoint_union_left]
        exact ⟨Finset.disjoint_filter.mpr fun _ _ h1 h3 => by omega,
          Finset.disjoint_filter.mpr fun _ _ h2 h3 => by omega⟩
      rw [huniv, Finset.sum_union hd123, Finset.sum_union hd12]
      have hsum3 : ∑ t ∈ S3, g t = 0 := Finset.sum_eq_zero fun t ht =>
        hterm_hi t (Finset.mem_filter.mp ht).2
      have hsum1 : ∑ t ∈ S1, g t = cost1 k0 (takeTranscript k0.1 (by have := k0.2; omega) τ) := by
        refine Finset.sum_bij (fun t ht => (⟨t.1, (Finset.mem_filter.mp ht).2⟩ : Fin k0.1))
          (fun _ _ => Finset.mem_univ _)
          (fun a _ b _ h => Fin.ext (by simpa using congrArg Fin.val h))
          (fun j _ => ⟨⟨j.1, by have := j.2; have := k0.2; omega⟩,
            Finset.mem_filter.mpr ⟨Finset.mem_univ _, j.2⟩, rfl⟩)
          (fun t ht => hterm_lt t (Finset.mem_filter.mp ht).2)
      have hsum2 : ∑ t ∈ S2, g t =
          K₂.activeCost b0 f (sliceTranscript k0.1 N₂ (by have := k0.2; omega) τ) := by
        unfold activeCost
        refine Finset.sum_bij
          (fun t ht => (⟨t.1 - k0.1, by have h := (Finset.mem_filter.mp ht).2; omega⟩ : Fin N₂))
          (fun _ _ => Finset.mem_univ _)
          (fun a ha b hb h => by
            have ha' := (Finset.mem_filter.mp ha).2
            have hb' := (Finset.mem_filter.mp hb).2
            have hv := congrArg Fin.val h
            dsimp only at hv
            exact Fin.ext (by omega))
          (fun j _ => ⟨⟨k0.1 + j.1, by have := j.2; have := k0.2; omega⟩,
            Finset.mem_filter.mpr ⟨Finset.mem_univ _, ⟨Nat.le_add_right _ _, Nat.add_lt_add_left j.2 k0.1⟩⟩,
            Fin.ext (Nat.add_sub_cancel_left k0.1 j.1)⟩)
          (fun t ht => by
            have ht' := (Finset.mem_filter.mp ht).2
            have heq : t = ⟨k0.1 + (t.1 - k0.1), by omega⟩ := Fin.ext (by dsimp only; omega)
            have hm := hterm_mid ⟨t.1 - k0.1, by omega⟩
            dsimp only [g]
            conv_lhs => rw [heq]
            exact hm)
      rw [hsum1, hsum2, hsum3, add_zero]
      rfl
    · intro k _ hk_ne
      have hnot : takeTranscript k.1 (by have := k.2; omega) τ ∉ K₁.haltEvent a k.1 := fun hmem =>
        hk_ne (hk0_uniq k hmem)
      simp [Set.indicator, hnot]
    · intro h; exact absurd (Finset.mem_univ k0) h
  -- Pathwise identity on RHS: `K₁.activeCost a f τ₁ + ∫ K₂.activeCost ... = ∑ k, indicator (haltEvent k) (∫ Ψ k)`.
  have hR_eq : ∀ τ₁ : Transcript d N₁,
      K₁.activeCost a f τ₁ +
        (∫ τ₂, K₂.activeCost (K₁.output a τ₁) f τ₂ ∂canMeasure (K₂.toBM (K₁.output a τ₁)) f) =
      ∑ k : Fin (N₁ + 1), (K₁.haltEvent a k.1).indicator (fun τ_k =>
        ∫ τ₂, Ψ k τ_k τ₂ ∂canMeasure (K₂.toBM (K₁.out (K₁.sm.runState (K₁.init a) τ_k))) f)
        (takeTranscript k.1 (Nat.le_of_lt_succ k.2) τ₁) := by
    intro τ₁
    obtain ⟨k0, hk0_mem, hk0_uniq⟩ := K₁.existsUnique_haltEvent a τ₁
    rw [Finset.sum_eq_single k0]
    · simp only [Set.indicator, hk0_mem, ↓reduceIte, Ψ]
      have hst_eq : K₁.sm.runState (K₁.init a) τ₁ =
          K₁.sm.runState (K₁.init a) (takeTranscript k0.1 (Nat.le_of_lt_succ k0.2) τ₁) :=
        K₁.stateAt_eq_of_isDone a τ₁ (Nat.le_of_lt_succ k0.2) le_rfl hk0_mem.2
      have hout_eq : K₁.output a τ₁ =
          K₁.out (K₁.sm.runState (K₁.init a) (takeTranscript k0.1 (Nat.le_of_lt_succ k0.2) τ₁)) := by
        unfold output; rw [hst_eq]
      rw [hout_eq]
      have : IsProbabilityMeasure (canMeasure (K₂.toBM (K₁.out (K₁.sm.runState (K₁.init a)
          (takeTranscript k0.1 (Nat.le_of_lt_succ k0.2) τ₁)))) f) := isProbabilityMeasure_canMeasure _ hf
      have hint2 : Integrable (K₂.activeCost (K₁.out (K₁.sm.runState (K₁.init a)
          (takeTranscript k0.1 (Nat.le_of_lt_succ k0.2) τ₁))) f)
          (canMeasure (K₂.toBM (K₁.out (K₁.sm.runState (K₁.init a)
            (takeTranscript k0.1 (Nat.le_of_lt_succ k0.2) τ₁)))) f) :=
        Integrable.of_bound (K₂.measurable_activeCost _ hf).aestronglyMeasurable (N₂ : ℝ)
          (Filter.Eventually.of_forall fun τ₂ => by
            rw [Real.norm_eq_abs, abs_of_nonneg (K₂.activeCost_nonneg _ hf τ₂)]
            exact K₂.activeCost_le_budget _ hf τ₂)
      rw [integral_add (integrable_const _) hint2, integral_const, probReal_univ, one_smul]
      congr 1
      -- Show `K₁.activeCost a f τ₁ = cost1 k0 (takeTranscript k0.1 _ τ₁)`!
      unfold activeCost
      let S1 : Finset (Fin N₁) := Finset.univ.filter fun t => t.1 < k0.1
      let S2 : Finset (Fin N₁) := Finset.univ.filter fun t => k0.1 ≤ t.1
      have huniv : (Finset.univ : Finset (Fin N₁)) = S1 ∪ S2 := by
        ext t; simp only [Finset.mem_univ, Finset.mem_union, Finset.mem_filter, true_and, true_iff, S1, S2]; omega
      have hdisj : Disjoint S1 S2 := Finset.disjoint_filter.mpr fun _ _ h1 h2 => by omega
      rw [huniv, Finset.sum_union hdisj]
      have hsum2 : ∑ t ∈ S2, (if K₁.isDone (K₁.stateAt a t.1 t.2.le τ₁) then 0 else
          (f (machineAction (K₁.toBM a) τ₁ t) - ⨅ x : UnitBall d, f x.1)) = 0 := by
        refine Finset.sum_eq_zero fun t ht => ?_
        have ht_ge : k0.1 ≤ t.1 := (Finset.mem_filter.mp ht).2
        have hst := K₁.stateAt_eq_of_isDone a τ₁ ht_ge t.2.le hk0_mem.2
        rw [hst]; simp [stateAt, hk0_mem.2]
      rw [hsum2, add_zero]
      refine Finset.sum_bij (fun t ht => (⟨t.1, (Finset.mem_filter.mp ht).2⟩ : Fin k0.1))
        (fun _ _ => Finset.mem_univ _)
        (fun x _ y _ h => Fin.ext (by simpa using congrArg Fin.val h))
        (fun j _ => ⟨⟨j.1, Nat.lt_of_lt_of_le j.2 (Nat.le_of_lt_succ k0.2)⟩,
          Finset.mem_filter.mpr ⟨Finset.mem_univ _, j.2⟩, rfl⟩)
        (fun t ht => by
          have hnot : K₁.isDone (K₁.stateAt a t.1 t.2.le τ₁) = false :=
            hk0_mem.1 ⟨t.1, (Finset.mem_filter.mp ht).2⟩
          rw [hnot]; simp only [Bool.false_eq_true, ↓reduceIte]
          rfl)
    · intro k _ hk_ne
      have hnot : takeTranscript k.1 (Nat.le_of_lt_succ k.2) τ₁ ∉ K₁.haltEvent a k.1 := fun hmem =>
        hk_ne (hk0_uniq k hmem)
      simp [Set.indicator, hnot]
    · intro h; exact absurd (Finset.mem_univ k0) h
  have : IsProbabilityMeasure (canMeasure (K₁.toBM a) f) := isProbabilityMeasure_canMeasure _ hf
  have hint_c1 : Integrable (K₁.activeCost a f) (canMeasure (K₁.toBM a) f) :=
    Integrable.of_bound (K₁.measurable_activeCost a hf).aestronglyMeasurable (N₁ : ℝ)
      (Filter.Eventually.of_forall fun τ₁ => by
        rw [Real.norm_eq_abs, abs_of_nonneg (K₁.activeCost_nonneg a hf τ₁)]
        exact K₁.activeCost_le_budget a hf τ₁)
  have hint_c2 : Integrable (fun τ₁ : Transcript d N₁ =>
      ∫ τ₂, K₂.activeCost (K₁.output a τ₁) f τ₂ ∂canMeasure (K₂.toBM (K₁.output a τ₁)) f)
      (canMeasure (K₁.toBM a) f) := by
    have hsum_meas : Measurable (fun τ₁ : Transcript d N₁ =>
        K₁.activeCost a f τ₁ +
          ∫ τ₂, K₂.activeCost (K₁.output a τ₁) f τ₂ ∂canMeasure (K₂.toBM (K₁.output a τ₁)) f) := by
      simp_rw [hR_eq]
      refine Finset.measurable_sum Finset.univ fun k _ => ?_
      have hjoint : Measurable (fun p : Transcript d k.1 × Transcript d N₂ =>
          canDensity (K₂.toBM (K₁.out (K₁.sm.runState (K₁.init a) p.1))) f p.2 * Ψ k p.1 p.2) := by
        have hdens2 : Measurable (fun p : Transcript d k.1 × Transcript d N₂ =>
            canDensity (K₂.toBM (K₁.out (K₁.sm.runState (K₁.init a) p.1))) f p.2) := by
          refine Finset.measurable_prod Finset.univ fun j _ => ?_
          have hinit2 : Measurable (fun τ_k : Transcript d k.1 =>
              K₂.init (K₁.out (K₁.sm.runState (K₁.init a) τ_k))) :=
            K₂.init_meas.comp (K₁.out_meas.comp ((K₁.sm.measurable_runState k.1).comp
              (measurable_const.prodMk measurable_id)))
          have hact2 : Measurable (fun p : Transcript d k.1 × Transcript d N₂ =>
              machineAction (K₂.toBM (K₁.out (K₁.sm.runState (K₁.init a) p.1))) p.2 j) :=
            K₂.sm.act_meas.comp (((K₂.sm.measurable_runState j.1).comp
              ((hinit2.comp measurable_fst).prodMk ((measurable_takeTranscript j.1 j.2.le).comp measurable_snd))).prodMk
              (measurable_fst.comp ((measurable_pi_apply j).comp measurable_snd)))
          have hfy := hf.1.comp hact2
          have hb : Measurable (fun p : Transcript d k.1 × Transcript d N₂ => (p.2 j).2) :=
            measurable_snd.comp ((measurable_pi_apply j).comp measurable_snd)
          have hbf : (fun p : Transcript d k.1 × Transcript d N₂ =>
              bernFactor f (machineAction (K₂.toBM (K₁.out (K₁.sm.runState (K₁.init a) p.1))) p.2 j) (p.2 j).2) =
              fun p => if (p.2 j).2 = true then
                f (machineAction (K₂.toBM (K₁.out (K₁.sm.runState (K₁.init a) p.1))) p.2 j)
              else 1 - f (machineAction (K₂.toBM (K₁.out (K₁.sm.runState (K₁.init a) p.1))) p.2 j) := by
            funext p; cases (p.2 j).2 <;> simp [bernFactor]
          rw [hbf]
          exact Measurable.ite (hb (measurableSet_singleton true)) hfy (measurable_const.sub hfy)
        exact hdens2.mul (hΨ_meas k)
      have hint_m : Measurable (fun τ_k : Transcript d k.1 =>
          ∫ τ₂, Ψ k τ_k τ₂ ∂canMeasure (K₂.toBM (K₁.out (K₁.sm.runState (K₁.init a) τ_k))) f) := by
        have hrew : (fun τ_k : Transcript d k.1 =>
            ∫ τ₂, Ψ k τ_k τ₂ ∂canMeasure (K₂.toBM (K₁.out (K₁.sm.runState (K₁.init a) τ_k))) f) =
            fun τ_k => ∫ τ₂, canDensity (K₂.toBM (K₁.out (K₁.sm.runState (K₁.init a) τ_k))) f τ₂ *
              Ψ k τ_k τ₂ ∂baseMeasure d N₂ :=
          funext fun τ_k => integral_canMeasure_eq _ hf _
        rw [hrew]
        exact ((show Measurable (Function.uncurry fun τ_k τ₂ =>
            canDensity (K₂.toBM (K₁.out (K₁.sm.runState (K₁.init a) τ_k))) f τ₂ * Ψ k τ_k τ₂) from hjoint).stronglyMeasurable.integral_prod_right
          (ν := baseMeasure d N₂)).measurable
      exact (hint_m.indicator (K₁.measurableSet_haltEvent a k.1)).comp
        (measurable_takeTranscript k.1 (Nat.le_of_lt_succ k.2))
    have hm2 : Measurable (fun τ₁ : Transcript d N₁ =>
        ∫ τ₂, K₂.activeCost (K₁.output a τ₁) f τ₂ ∂canMeasure (K₂.toBM (K₁.output a τ₁)) f) := by
      have hsub : (fun τ₁ : Transcript d N₁ =>
          ∫ τ₂, K₂.activeCost (K₁.output a τ₁) f τ₂ ∂canMeasure (K₂.toBM (K₁.output a τ₁)) f) =
          fun τ₁ => (K₁.activeCost a f τ₁ +
            ∫ τ₂, K₂.activeCost (K₁.output a τ₁) f τ₂ ∂canMeasure (K₂.toBM (K₁.output a τ₁)) f) -
            K₁.activeCost a f τ₁ := by funext _; ring
      rw [hsub]
      exact hsum_meas.sub (K₁.measurable_activeCost a hf)
    refine Integrable.of_bound hm2.aestronglyMeasurable (N₂ : ℝ) (Filter.Eventually.of_forall fun τ₁ => ?_)
    have : IsProbabilityMeasure (canMeasure (K₂.toBM (K₁.output a τ₁)) f) := isProbabilityMeasure_canMeasure _ hf
    have hnn : 0 ≤ ∫ τ₂, K₂.activeCost (K₁.output a τ₁) f τ₂ ∂canMeasure (K₂.toBM (K₁.output a τ₁)) f :=
      integral_nonneg_of_ae (Filter.Eventually.of_forall fun τ₂ => by
        dsimp only [Pi.zero_apply]; exact K₂.activeCost_nonneg _ hf τ₂)
    rw [Real.norm_eq_abs, abs_of_nonneg hnn]
    calc ∫ τ₂, K₂.activeCost (K₁.output a τ₁) f τ₂ ∂canMeasure (K₂.toBM (K₁.output a τ₁)) f
        ≤ ∫ _τ₂, (N₂ : ℝ) ∂canMeasure (K₂.toBM (K₁.output a τ₁)) f := integral_mono_of_nonneg
            (Filter.Eventually.of_forall fun τ₂ => K₂.activeCost_nonneg _ hf τ₂) (integrable_const _)
            (Filter.Eventually.of_forall fun τ₂ => K₂.activeCost_le_budget _ hf τ₂)
      _ = (N₂ : ℝ) := by rw [integral_const, probReal_univ, one_smul]
  rw [← integral_add hint_c1 hint_c2]
  simp_rw [hL_eq, hR_eq]
  exact hsplit

def exploitSM (K : HaltingKernel d N α (EuclideanSpace ℝ (Fin d)))
    (hout_mem : ∀ s, K.out s ∈ UnitBall d) : StateMachine d K.State where
  act s c := if K.isDone s then K.out s else K.sm.act s c
  act_mem s c := by split_ifs; exact hout_mem s; exact K.sm.act_mem s c
  act_meas := Measurable.ite ((K.isDone_meas.comp measurable_fst) (measurableSet_singleton true))
    (K.out_meas.comp measurable_fst) K.sm.act_meas
  next := K.sm.next
  next_meas := K.sm.next_meas

private lemma exploitSM_runState (K : HaltingKernel d N α (EuclideanSpace ℝ (Fin d)))
    (hout_mem : ∀ s, K.out s ∈ UnitBall d) (s₀ : K.State) :
    ∀ {m : ℕ} (τ : Transcript d m), (K.exploitSM hout_mem).runState s₀ τ = K.sm.runState s₀ τ
  | 0, _ => rfl
  | m + 1, τ => by
      dsimp only [StateMachine.runState]
      rw [K.exploitSM_runState hout_mem s₀ (takeTranscript m (Nat.le_succ m) τ)]
      rfl

/-- Convert a `HaltingKernel` outputting points in `UnitBall d` into a `BinarizedMachine d T`
for ANY horizon `T`: run `K` while `¬ K.isDone`, then exploit `K.out` forever. -/
def toExploitMachine (K : HaltingKernel d N α (EuclideanSpace ℝ (Fin d)))
    (hout_mem : ∀ s, K.out s ∈ UnitBall d) (a : α) (T : ℕ) : BinarizedMachine d T :=
  (K.exploitSM hout_mem).toBinarizedMachine (K.init a) T

private lemma machineAction_toExploitMachine (K : HaltingKernel d N α (EuclideanSpace ℝ (Fin d)))
    (hout_mem : ∀ s, K.out s ∈ UnitBall d) (a : α) (T : ℕ) (τ : Transcript d T) (t : Fin T) :
    machineAction (K.toExploitMachine hout_mem a T) τ t =
      if K.isDone (K.sm.runState (K.init a) (takeTranscript t.1 t.2.le τ)) then
        K.out (K.sm.runState (K.init a) (takeTranscript t.1 t.2.le τ))
      else K.sm.act (K.sm.runState (K.init a) (takeTranscript t.1 t.2.le τ)) (τ t).1 := by
  dsimp only [machineAction, toExploitMachine, StateMachine.toBinarizedMachine]
  rw [K.exploitSM_runState hout_mem (K.init a) (takeTranscript t.1 t.2.le τ)]
  rfl

/-- Top-level pseudo-regret bound for `toExploitMachine`:
`expectedPseudoRegret ≤ E[K.activeCost] + T * E[f(K.output) - f_*]`! -/
theorem expectedPseudoRegret_toExploitMachine_le
    (K : HaltingKernel d N α (EuclideanSpace ℝ (Fin d)))
    (hout_mem : ∀ s, K.out s ∈ UnitBall d) (a : α) (T : ℕ)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    (run : ScalarOracleRun (K.toExploitMachine hout_mem a T).toStepPolicy f) :
    expectedPseudoRegret run ≤
      (∫ τ, K.activeCost a f τ ∂canMeasure (K.toBM a) f) +
        (T : ℝ) * (∫ τ, (f (K.output a τ) - ⨅ x : UnitBall d, f x.1) ∂canMeasure (K.toBM a) f) := by
  let M_ext := K.toExploitMachine hout_mem a (max N T)
  have hT_le : T ≤ max N T := le_max_right N T
  have hN_le : N ≤ max N T := le_max_left N T
  have htake_eq : M_ext.take T hT_le = K.toExploitMachine hout_mem a T := rfl
  -- Use `expectedPseudoRegret_eq_canMeasure` directly and extend via `takeTranscript T hT_le`!
  rw [expectedPseudoRegret_eq_canMeasure _ hf run]
  have hmap_T := canMeasure_map_take hT_le M_ext hf
  have hmeas_T : Measurable (fun τ : Transcript d T =>
      ∑ t : Fin T, (f (machineAction (K.toExploitMachine hout_mem a T) τ t) - ⨅ x : UnitBall d, f x.1)) :=
    Finset.measurable_sum Finset.univ fun t _ =>
      (hf.1.comp (machineAction_measurable _ t)).sub measurable_const
  have hpull := MeasureTheory.integral_map (μ := canMeasure M_ext f)
    (measurable_takeTranscript T hT_le).aemeasurable hmeas_T.aestronglyMeasurable
  rw [hmap_T, htake_eq] at hpull
  rw [hpull]
  -- Pointwise split each step `t : Fin T` of `M_ext` into pre-halt (covered by `K.activeCost`) vs post-halt (equals `K.output`)!
  have hbdd : BddBelow (Set.range fun x : UnitBall d => f x.1) :=
    ⟨0, by rintro _ ⟨x, rfl⟩; exact (hf.2.2 x.1 x.2).1⟩
  have hinf_nn : 0 ≤ ⨅ x : UnitBall d, f x.1 := by
    have : Nonempty (UnitBall d) := ⟨⟨0, zero_mem_unitBall⟩⟩
    exact le_ciInf fun x => (hf.2.2 x.1 x.2).1
  have hpt : ∀ τ : Transcript d (max N T),
      (∑ t : Fin T, (f (machineAction (K.toExploitMachine hout_mem a T) (takeTranscript T hT_le τ) t) -
        ⨅ x : UnitBall d, f x.1)) ≤
      K.activeCost a f (takeTranscript N hN_le τ) +
        (T : ℝ) * (f (K.output a (takeTranscript N hN_le τ)) - ⨅ x : UnitBall d, f x.1) := by
    intro τ
    let τN := takeTranscript N hN_le τ
    have hdoneN : K.isDone (K.sm.runState (K.init a) τN) = true := K.done_at_N a τN
    have hstate_after : ∀ (m : ℕ) (hm : m ≤ max N T), N ≤ m →
        K.sm.runState (K.init a) (takeTranscript m hm τ) = K.sm.runState (K.init a) τN := by
      intro m hm hNm
      obtain ⟨r, rfl⟩ := Nat.exists_eq_add_of_le hNm
      have hsp : takeTranscript (N + r) hm τ = appendTranscript τN (sliceTranscript N r hm τ) := by
        funext i; dsimp [takeTranscript, appendTranscript, sliceTranscript, τN]
        split_ifs with h1
        · rfl
        · congr 1; ext; dsimp only; omega
      rw [hsp, K.sm.runState_append, K.runState_eq_of_isDone hdoneN]
    let preSum : ℝ := ∑ t : Fin T,
      if K.isDone (K.sm.runState (K.init a) (takeTranscript t.1 (le_trans t.2.le hT_le) τ)) then 0
      else (f (machineAction (K.toExploitMachine hout_mem a T) (takeTranscript T hT_le τ) t) - ⨅ x : UnitBall d, f x.1)
    let postSum : ℝ := ∑ t : Fin T,
      if K.isDone (K.sm.runState (K.init a) (takeTranscript t.1 (le_trans t.2.le hT_le) τ)) then
        (f (machineAction (K.toExploitMachine hout_mem a T) (takeTranscript T hT_le τ) t) - ⨅ x : UnitBall d, f x.1)
      else 0
    have hdecomp : (∑ t : Fin T, (f (machineAction (K.toExploitMachine hout_mem a T) (takeTranscript T hT_le τ) t) -
        ⨅ x : UnitBall d, f x.1)) = preSum + postSum := by
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun t _ => ?_
      split_ifs <;> ring
    have hpre_le : preSum ≤ K.activeCost a f τN := by
      -- Every `t : Fin T` with `¬ isDone` MUST satisfy `t.1 < N`, because for `t.1 ≥ N`, `isDone = true`!
      let S_lt : Finset (Fin T) := Finset.univ.filter fun t => t.1 < N
      let S_ge : Finset (Fin T) := Finset.univ.filter fun t => N ≤ t.1
      have huniv : (Finset.univ : Finset (Fin T)) = S_lt ∪ S_ge := by
        ext t; simp only [Finset.mem_univ, Finset.mem_union, Finset.mem_filter, true_and, true_iff, S_lt, S_ge]; omega
      have hdisj : Disjoint S_lt S_ge := Finset.disjoint_filter.mpr fun _ _ h1 h2 => by omega
      dsimp [preSum]
      rw [huniv, Finset.sum_union hdisj]
      have hge0 : ∑ t ∈ S_ge, (if K.isDone (K.sm.runState (K.init a) (takeTranscript t.1 (le_trans t.2.le hT_le) τ))
          then 0 else (f (machineAction (K.toExploitMachine hout_mem a T) (takeTranscript T hT_le τ) t) -
            ⨅ x : UnitBall d, f x.1)) = 0 := Finset.sum_eq_zero fun t ht => by
        rw [hstate_after t.1 _ (Finset.mem_filter.mp ht).2, hdoneN]; simp
      rw [hge0, add_zero]
      let U_lt : Finset (Fin N) := Finset.univ.filter fun s => s.1 < T
      have hbij : ∑ t ∈ S_lt,
          (if K.isDone (K.sm.runState (K.init a) (takeTranscript t.1 (le_trans t.2.le hT_le) τ)) then 0
            else (f (machineAction (K.toExploitMachine hout_mem a T) (takeTranscript T hT_le τ) t) - ⨅ x : UnitBall d, f x.1)) =
          ∑ s ∈ U_lt, (if K.isDone (K.stateAt a s.1 s.2.le τN) then 0 else
            (f (machineAction (K.toBM a) τN s) - ⨅ x : UnitBall d, f x.1)) := by
        refine Finset.sum_bij (fun t ht => (⟨t.1, (Finset.mem_filter.mp ht).2⟩ : Fin N))
          (fun t _ => Finset.mem_filter.mpr ⟨Finset.mem_univ _, t.2⟩)
          (fun x _ y _ h => Fin.ext (by simpa using congrArg Fin.val h))
          (fun s hs => ⟨⟨s.1, (Finset.mem_filter.mp hs).2⟩, Finset.mem_filter.mpr ⟨Finset.mem_univ _, s.2⟩, rfl⟩)
          (fun t ht => by
            have hst_eq : K.sm.runState (K.init a) (takeTranscript t.1 (le_trans t.2.le hT_le) τ) =
                K.stateAt a t.1 (Finset.mem_filter.mp ht).2.le τN := rfl
            rw [hst_eq]
            by_cases hd : K.isDone (K.stateAt a t.1 (Finset.mem_filter.mp ht).2.le τN) = true
            · simp [hd]
            · simp only [hd]
              congr 1; congr 1
              rw [machineAction_toExploitMachine]
              have hd' : K.isDone (K.sm.runState (K.init a) (takeTranscript t.1 t.2.le (takeTranscript T hT_le τ))) ≠ true := hd
              simp only [hd']; rfl)
      rw [hbij]
      unfold activeCost
      refine Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) fun s _ _ => ?_
      split_ifs
      · exact le_rfl
      · exact sub_nonneg.mpr (ciInf_le hbdd ⟨machineAction (K.toBM a) τN s, machineAction_mem _ _ _⟩)
    have hpost_le : postSum ≤ (T : ℝ) * (f (K.output a τN) - ⨅ x : UnitBall d, f x.1) := by
      have hout_nn : 0 ≤ f (K.output a τN) - ⨅ x : UnitBall d, f x.1 :=
        sub_nonneg.mpr (ciInf_le hbdd ⟨K.output a τN, hout_mem _⟩)
      calc postSum
          ≤ ∑ _t : Fin T, (f (K.output a τN) - ⨅ x : UnitBall d, f x.1) := Finset.sum_le_sum fun t _ => by
            split_ifs with hd
            · have hact : machineAction (K.toExploitMachine hout_mem a T) (takeTranscript T hT_le τ) t =
                  K.output a τN := by
                rw [machineAction_toExploitMachine]
                have hd' : K.isDone (K.sm.runState (K.init a) (takeTranscript t.1 t.2.le (takeTranscript T hT_le τ))) = true := hd
                simp only [hd', ↓reduceIte]
                have hst_eq : K.sm.runState (K.init a) (takeTranscript t.1 t.2.le (takeTranscript T hT_le τ)) =
                    K.sm.runState (K.init a) τN := by
                  by_cases htN : t.1 ≤ N
                  · exact (K.stateAt_eq_of_isDone a τN htN le_rfl hd).symm
                  · exact hstate_after t.1 (le_trans t.2.le hT_le) (by omega)
                unfold output; rw [hst_eq]
              rw [hact]
            · exact hout_nn
        _ = (T : ℝ) * (f (K.output a τN) - ⨅ x : UnitBall d, f x.1) := by simp; ring
    linarith
  have : IsProbabilityMeasure (canMeasure M_ext f) := isProbabilityMeasure_canMeasure M_ext hf
  have : IsProbabilityMeasure (canMeasure (K.toBM a) f) := isProbabilityMeasure_canMeasure (K.toBM a) hf
  -- Crucially: `M_ext.take N hN_le` and `K.toBM a` have IDENTICAL `K.activeCost` and `K.output` laws
  -- because on EVERY halt event `K.haltEvent a k` (`k ≤ N`), their actions agree on all `j < k`,
  -- so their densities agree on `take k`, and after `k`, `K.activeCost` and `K.output` are ALREADY determined!
  have hlaw_eq : ∀ (G : Transcript d N → ℝ), Measurable G → (∃ C, ∀ τ, |G τ| ≤ C) →
      (∀ (k : Fin (N + 1)) (τ₁ τ₂ : Transcript d N),
        takeTranscript k.1 (Nat.le_of_lt_succ k.2) τ₁ ∈ K.haltEvent a k.1 →
        takeTranscript k.1 (Nat.le_of_lt_succ k.2) τ₁ = takeTranscript k.1 (Nat.le_of_lt_succ k.2) τ₂ →
        G τ₁ = G τ₂) →
      ∫ τ, G (takeTranscript N hN_le τ) ∂canMeasure M_ext f =
        ∫ τ, G τ ∂canMeasure (K.toBM a) f := by
    intro G hG_meas ⟨CG, hG_bd⟩ hG_det
    have hmapN := canMeasure_map_take hN_le M_ext hf
    have hpullN := MeasureTheory.integral_map (μ := canMeasure M_ext f)
      (measurable_takeTranscript N hN_le).aemeasurable hG_meas.aestronglyMeasurable
    rw [hmapN] at hpullN
    rw [← hpullN]
    -- Decompose `G τ` over `k : Fin (N + 1)` on `K.haltEvent a k.1`!
    let Gk : ∀ k : Fin (N + 1), Transcript d k.1 → ℝ := fun k τ_k =>
      G (fun i : Fin N => if h : i.1 < k.1 then τ_k ⟨i.1, h⟩ else (((fun _ => 0), (fun _ => 0), 0), false))
    have hGk_meas : ∀ k, Measurable (Gk k) := fun k => by
      refine hG_meas.comp (measurable_pi_iff.mpr fun i => ?_)
      by_cases h : i.1 < k.1
      · simp only [h, ↓reduceDIte]; exact measurable_pi_apply (⟨i.1, h⟩ : Fin k.1)
      · simp only [h, ↓reduceDIte]; exact measurable_const
    have hG_sum : ∀ τ : Transcript d N,
        G τ = ∑ k : Fin (N + 1), (K.haltEvent a k.1).indicator (Gk k)
          (takeTranscript k.1 (Nat.le_of_lt_succ k.2) τ) := by
      intro τ
      obtain ⟨k0, hk0_mem, hk0_uniq⟩ := K.existsUnique_haltEvent a τ
      rw [Finset.sum_eq_single k0]
      · simp only [Set.indicator, hk0_mem, ↓reduceIte, Gk]
        refine hG_det k0 τ _ hk0_mem ?_
        funext j; dsimp [takeTranscript]; simp [j.2]
      · intro k _ hk_ne
        have hnot : takeTranscript k.1 (Nat.le_of_lt_succ k.2) τ ∉ K.haltEvent a k.1 := fun hm =>
          hk_ne (hk0_uniq k hm)
        simp [Set.indicator, hnot]
      · intro h; exact absurd (Finset.mem_univ k0) h
    have : IsProbabilityMeasure (canMeasure (M_ext.take N hN_le) f) := isProbabilityMeasure_canMeasure _ hf
    simp_rw [hG_sum]
    have hint_k : ∀ (M : BinarizedMachine d N) (k : Fin (N + 1)),
        Integrable (fun τ => (K.haltEvent a k.1).indicator (Gk k)
          (takeTranscript k.1 (Nat.le_of_lt_succ k.2) τ)) (canMeasure M f) := fun M k => by
      have : IsProbabilityMeasure (canMeasure M f) := isProbabilityMeasure_canMeasure M hf
      refine Integrable.of_bound (((hGk_meas k).indicator (K.measurableSet_haltEvent a k.1)).comp
        (measurable_takeTranscript k.1 (Nat.le_of_lt_succ k.2))).aestronglyMeasurable (max CG 0)
        (Filter.Eventually.of_forall fun τ => ?_)
      by_cases h : takeTranscript k.1 (Nat.le_of_lt_succ k.2) τ ∈ K.haltEvent a k.1
      · simp only [Set.indicator, h, ↓reduceIte, Real.norm_eq_abs]; exact le_trans (hG_bd _) (le_max_left _ _)
      · simp [Set.indicator, h]
    rw [integral_finsetSum Finset.univ fun k _ => hint_k _ k,
        integral_finsetSum Finset.univ fun k _ => hint_k _ k]
    refine Finset.sum_congr rfl fun k _ => ?_
    have hm1 := canMeasure_map_take (Nat.le_of_lt_succ k.2) (M_ext.take N hN_le) hf
    have hm2 := canMeasure_map_take (Nat.le_of_lt_succ k.2) (K.toBM a) hf
    have hp1 := MeasureTheory.integral_map (μ := canMeasure (M_ext.take N hN_le) f)
      (measurable_takeTranscript k.1 (Nat.le_of_lt_succ k.2)).aemeasurable
      ((hGk_meas k).indicator (K.measurableSet_haltEvent a k.1)).aestronglyMeasurable
    have hp2 := MeasureTheory.integral_map (μ := canMeasure (K.toBM a) f)
      (measurable_takeTranscript k.1 (Nat.le_of_lt_succ k.2)).aemeasurable
      ((hGk_meas k).indicator (K.measurableSet_haltEvent a k.1)).aestronglyMeasurable
    rw [hm1] at hp1; rw [hm2] at hp2
    rw [← hp1, ← hp2, integral_canMeasure_eq _ hf, integral_canMeasure_eq _ hf]
    refine integral_congr_ae (Filter.Eventually.of_forall fun τ_k => ?_)
    by_cases h : τ_k ∈ K.haltEvent a k.1
    · dsimp only
      congr 1
      unfold canDensity
      refine Finset.prod_congr rfl fun j _ => ?_
      have hj_not : K.isDone (K.sm.runState (K.init a) (takeTranscript j.1 j.2.le τ_k)) = false := h.1 j
      have hact : machineAction ((M_ext.take N hN_le).take k.1 (Nat.le_of_lt_succ k.2)) τ_k j =
          machineAction ((K.toBM a).take k.1 (Nat.le_of_lt_succ k.2)) τ_k j := by
        have h1 : machineAction ((M_ext.take N hN_le).take k.1 (Nat.le_of_lt_succ k.2)) τ_k j =
            if K.isDone (K.sm.runState (K.init a) (takeTranscript j.1 j.2.le τ_k)) then
              K.out (K.sm.runState (K.init a) (takeTranscript j.1 j.2.le τ_k))
            else K.sm.act (K.sm.runState (K.init a) (takeTranscript j.1 j.2.le τ_k)) (τ_k j).1 := by
          dsimp only [machineAction, BinarizedMachine.take, M_ext, toExploitMachine,
            StateMachine.toBinarizedMachine]
          rw [K.exploitSM_runState hout_mem (K.init a) (takeTranscript j.1 j.2.le τ_k)]
          rfl
        rw [h1, hj_not]; rfl
      rw [hact]
    · simp [Set.indicator, h]
  have hint_L : Integrable (fun τ : Transcript d (max N T) =>
      ∑ t : Fin T, (f (machineAction (K.toExploitMachine hout_mem a T) (takeTranscript T hT_le τ) t) -
        ⨅ x : UnitBall d, f x.1)) (canMeasure M_ext f) :=
    Integrable.of_bound (hmeas_T.comp (measurable_takeTranscript T hT_le)).aestronglyMeasurable (T : ℝ)
      (Filter.Eventually.of_forall fun τ => by
        rw [Real.norm_eq_abs, abs_of_nonneg (Finset.sum_nonneg fun t _ =>
          sub_nonneg.mpr (ciInf_le hbdd ⟨machineAction (K.toExploitMachine hout_mem a T) (takeTranscript T hT_le τ) t,
            machineAction_mem _ _ _⟩))]
        calc ∑ t : Fin T, (f (machineAction (K.toExploitMachine hout_mem a T) (takeTranscript T hT_le τ) t) -
                ⨅ x : UnitBall d, f x.1)
            ≤ ∑ _t : Fin T, (1 : ℝ) := Finset.sum_le_sum fun t _ => by
              have hbd := hf.2.2 _ (machineAction_mem (K.toExploitMachine hout_mem a T)
                (takeTranscript T hT_le τ) t); linarith
          _ = (T : ℝ) := by simp)
  have hint_R1 : Integrable (fun τ : Transcript d (max N T) =>
      K.activeCost a f (takeTranscript N hN_le τ)) (canMeasure M_ext f) :=
    Integrable.of_bound ((K.measurable_activeCost a hf).comp (measurable_takeTranscript N hN_le)).aestronglyMeasurable
      (N : ℝ) (Filter.Eventually.of_forall fun τ => by
        rw [Real.norm_eq_abs, abs_of_nonneg (K.activeCost_nonneg a hf _)]
        exact K.activeCost_le_budget a hf _)
  have hint_R2 : Integrable (fun τ : Transcript d (max N T) =>
      f (K.output a (takeTranscript N hN_le τ)) - ⨅ x : UnitBall d, f x.1) (canMeasure M_ext f) :=
    Integrable.of_bound (((hf.1.comp (K.measurable_output_at a)).sub measurable_const).comp
      (measurable_takeTranscript N hN_le)).aestronglyMeasurable 1
      (Filter.Eventually.of_forall fun τ => by
        have hbd := hf.2.2 (K.output a (takeTranscript N hN_le τ)) (hout_mem _)
        have hnn : 0 ≤ f (K.output a (takeTranscript N hN_le τ)) - ⨅ x : UnitBall d, f x.1 :=
          sub_nonneg.mpr (ciInf_le hbdd ⟨K.output a (takeTranscript N hN_le τ), hout_mem _⟩)
        rw [Real.norm_eq_abs, abs_of_nonneg hnn]; linarith)
  calc ∫ τ, (∑ t : Fin T, (f (machineAction (K.toExploitMachine hout_mem a T) (takeTranscript T hT_le τ) t) -
          ⨅ x : UnitBall d, f x.1)) ∂canMeasure M_ext f
      ≤ ∫ τ, (K.activeCost a f (takeTranscript N hN_le τ) +
          (T : ℝ) * (f (K.output a (takeTranscript N hN_le τ)) - ⨅ x : UnitBall d, f x.1)) ∂canMeasure M_ext f :=
        integral_mono hint_L (hint_R1.add (hint_R2.const_mul (T : ℝ))) hpt
    _ = (∫ τ, K.activeCost a f (takeTranscript N hN_le τ) ∂canMeasure M_ext f) +
          (T : ℝ) * (∫ τ, (f (K.output a (takeTranscript N hN_le τ)) - ⨅ x : UnitBall d, f x.1) ∂canMeasure M_ext f) := by
        rw [integral_add hint_R1 (hint_R2.const_mul (T : ℝ)), integral_const_mul]
    _ = (∫ τ, K.activeCost a f τ ∂canMeasure (K.toBM a) f) +
          (T : ℝ) * (∫ τ, (f (K.output a τ) - ⨅ x : UnitBall d, f x.1) ∂canMeasure (K.toBM a) f) := by
        congr 1
        · exact hlaw_eq (K.activeCost a f) (K.measurable_activeCost a hf)
            ⟨(N : ℝ), fun τ => by rw [abs_of_nonneg (K.activeCost_nonneg a hf τ)]; exact K.activeCost_le_budget a hf τ⟩
            (fun k τ₁ τ₂ hk1 heq => by
              unfold activeCost
              refine Finset.sum_congr rfl fun t _ => ?_
              by_cases htk : t.1 < k.1
              · have htake : takeTranscript t.1 t.2.le τ₁ = takeTranscript t.1 t.2.le τ₂ := by
                  funext j
                  have := congrFun heq ⟨j.1, Nat.lt_trans j.2 htk⟩
                  simpa [takeTranscript] using this
                have ht_eq : τ₁ t = τ₂ t := by
                  have := congrFun heq ⟨t.1, htk⟩
                  simpa [takeTranscript] using this
                have hst_eq : K.stateAt a t.1 t.2.le τ₁ = K.stateAt a t.1 t.2.le τ₂ := by
                  dsimp [stateAt]; rw [htake]
                have hact_eq : machineAction (K.toBM a) τ₁ t = machineAction (K.toBM a) τ₂ t := by
                  dsimp [machineAction, toBM, StateMachine.toBinarizedMachine]
                  rw [htake, ht_eq]
                rw [hst_eq, hact_eq]
              · have hge : k.1 ≤ t.1 := by omega
                have hst1 := K.stateAt_eq_of_isDone a τ₁ hge t.2.le hk1.2
                have hk2 : K.isDone (K.stateAt a k.1 (Nat.le_of_lt_succ k.2) τ₂) = true := by
                  dsimp [stateAt]; rw [← heq]; exact hk1.2
                have hst2 := K.stateAt_eq_of_isDone a τ₂ hge t.2.le hk2
                rw [hst1, hst2, hk2]; simp [stateAt, hk1.2])
        · congr 1
          exact hlaw_eq (fun τ => f (K.output a τ) - ⨅ x : UnitBall d, f x.1)
            ((hf.1.comp (K.measurable_output_at a)).sub measurable_const)
            ⟨1, fun τ => by
              have hbd := hf.2.2 (K.output a τ) (hout_mem _)
              have hnn : 0 ≤ f (K.output a τ) - ⨅ x : UnitBall d, f x.1 :=
                sub_nonneg.mpr (ciInf_le hbdd ⟨K.output a τ, hout_mem _⟩)
              rw [abs_of_nonneg hnn]; linarith⟩
            (fun k τ₁ τ₂ hk1 heq => by
              have hst1 := K.stateAt_eq_of_isDone a τ₁ (Nat.le_of_lt_succ k.2) le_rfl hk1.2
              have hk2 : K.isDone (K.stateAt a k.1 (Nat.le_of_lt_succ k.2) τ₂) = true := by
                dsimp [stateAt]; rw [← heq]; exact hk1.2
              have hst2 := K.stateAt_eq_of_isDone a τ₂ (Nat.le_of_lt_succ k.2) le_rfl hk2
              have hfull1 : K.sm.runState (K.init a) τ₁ = K.sm.runState (K.init a) τ₂ := by
                change K.stateAt a N le_rfl τ₁ = K.stateAt a N le_rfl τ₂
                rw [hst1, hst2]; dsimp [stateAt]; rw [heq]
              unfold output; rw [hfull1])

/-- Constant-point evaluation kernel: plays `x a ∈ UnitBall d` for `m` rounds and returns `(a, empirical mean)`. -/
noncomputable def constEvalKernel (m : ℕ) (x : α → EuclideanSpace ℝ (Fin d))
    (hx_mem : ∀ a, x a ∈ UnitBall d) (hx_meas : Measurable x) :
    HaltingKernel d m α (α × ℝ) where
  State := α × ℕ × ℝ
  measState := inferInstance
  sm :=
    { act := fun s _ => x s.1
      act_mem := fun s _ => hx_mem s.1
      act_meas := hx_meas.comp (measurable_fst.comp measurable_fst)
      next := fun s _ b =>
        if m ≤ s.2.1 then s else (s.1, s.2.1 + 1, s.2.2 + (if b then (1 : ℝ) else 0))
      next_meas := by
        have hle : MeasurableSet {p : (α × ℕ × ℝ) × StepCoin d × Bool | m ≤ p.1.2.1} :=
          (measurable_fst.comp (measurable_snd.comp measurable_fst)) (MeasurableSet.of_discrete)
        refine Measurable.ite hle measurable_fst ?_
        have ha : Measurable (fun p : (α × ℕ × ℝ) × StepCoin d × Bool => p.1.1) :=
          measurable_fst.comp measurable_fst
        have hc : Measurable (fun p : (α × ℕ × ℝ) × StepCoin d × Bool => p.1.2.1 + 1) :=
          (Measurable.of_discrete (f := fun n : ℕ => n + 1)).comp
            (measurable_fst.comp (measurable_snd.comp measurable_fst))
        have hb : Measurable (fun p : (α × ℕ × ℝ) × StepCoin d × Bool => if p.2.2 then (1 : ℝ) else 0) :=
          Measurable.ite ((measurable_snd.comp measurable_snd) (measurableSet_singleton true))
            measurable_const measurable_const
        have hs : Measurable (fun p : (α × ℕ × ℝ) × StepCoin d × Bool =>
            p.1.2.2 + (if p.2.2 then (1 : ℝ) else 0)) :=
          (measurable_snd.comp (measurable_snd.comp measurable_fst)).add hb
        exact ha.prodMk (hc.prodMk hs) }
  init a := (a, 0, 0)
  init_meas := measurable_id.prodMk (measurable_const.prodMk measurable_const)
  isDone s := decide (m ≤ s.2.1)
  isDone_meas := (measurable_fst.comp measurable_snd).comp measurable_id |> fun hm =>
    (Measurable.of_discrete (f := fun n : ℕ => decide (m ≤ n))).comp hm
  isDone_absorbing s c b hs := by
    have hle : m ≤ s.2.1 := of_decide_eq_true hs
    simp [hle]
  done_at_N a τ := by
    let sm0 : StateMachine d (α × ℕ × ℝ) :=
      { act := fun s _ => x s.1
        act_mem := fun s _ => hx_mem s.1
        act_meas := hx_meas.comp (measurable_fst.comp measurable_fst)
        next := fun s _ b =>
          if m ≤ s.2.1 then s else (s.1, s.2.1 + 1, s.2.2 + (if b then (1 : ℝ) else 0))
        next_meas := by
          have hle : MeasurableSet {p : (α × ℕ × ℝ) × StepCoin d × Bool | m ≤ p.1.2.1} :=
            (measurable_fst.comp (measurable_snd.comp measurable_fst)) (MeasurableSet.of_discrete)
          refine Measurable.ite hle measurable_fst ?_
          have ha : Measurable (fun p : (α × ℕ × ℝ) × StepCoin d × Bool => p.1.1) :=
            measurable_fst.comp measurable_fst
          have hc : Measurable (fun p : (α × ℕ × ℝ) × StepCoin d × Bool => p.1.2.1 + 1) :=
            (Measurable.of_discrete (f := fun n : ℕ => n + 1)).comp
              (measurable_fst.comp (measurable_snd.comp measurable_fst))
          have hb : Measurable (fun p : (α × ℕ × ℝ) × StepCoin d × Bool => if p.2.2 then (1 : ℝ) else 0) :=
            Measurable.ite ((measurable_snd.comp measurable_snd) (measurableSet_singleton true))
              measurable_const measurable_const
          have hs : Measurable (fun p : (α × ℕ × ℝ) × StepCoin d × Bool =>
              p.1.2.2 + (if p.2.2 then (1 : ℝ) else 0)) :=
            (measurable_snd.comp (measurable_snd.comp measurable_fst)).add hb
          exact ha.prodMk (hc.prodMk hs) }
    have hstep : ∀ (k : ℕ) (hk : k ≤ m) (τ' : Transcript d k),
        (sm0.runState (a, 0, 0) τ').2.1 = k := by
      intro k
      induction k with
      | zero => intro _ _; rfl
      | succ k ih =>
          intro hk τ'
          dsimp [StateMachine.runState]
          have hprev := ih (Nat.le_of_succ_le hk) (takeTranscript k (Nat.le_succ k) τ')
          have hlt : ¬(m ≤ (sm0.runState (a, 0, 0) (takeTranscript k (Nat.le_succ k) τ')).2.1) := by omega
          change (if m ≤ (sm0.runState (a, 0, 0) (takeTranscript k (Nat.le_succ k) τ')).2.1 then _ else (_, _ + 1, _)).2.1 = k + 1
          simp only [hlt, ↓reduceIte]
          omega
    have hfin := hstep m le_rfl τ
    change decide (m ≤ (sm0.runState (a, 0, 0) τ).2.1) = true
    rw [hfin]
    exact decide_eq_true le_rfl
  out s := (s.1, if m = 0 then 0 else s.2.2 / (m : ℝ))
  out_meas := measurable_fst.prodMk (by
    by_cases hm : m = 0
    · simp only [hm, ↓reduceIte]; exact measurable_const
    · simp only [hm, ↓reduceIte]; exact (measurable_snd.comp measurable_snd).div_const _)

end HaltingKernel

end HaltingKernels

/-! ### Part 2: Canonical Martingale Concentration on `canMeasure M f` -/
section CanonicalMartingales

/-- Canonical filtration `ℱ_k` generated by `takeTranscript (min k N)` on `Transcript d N`. -/
@[reducible] def canFilt (d N k : ℕ) : MeasurableSpace (Transcript d N) :=
  MeasurableSpace.comap (takeTranscript (min k N) (Nat.min_le_right k N)) inferInstance

lemma canFilt_mono (d N k : ℕ) : canFilt d N k ≤ canFilt d N (k + 1) := by
  unfold canFilt
  have hle : min k N ≤ min (k + 1) N := min_le_min_right N (Nat.le_succ k)
  have hcomp : takeTranscript (d := d) (min k N) (Nat.min_le_right k N) =
      takeTranscript (d := d) (min k N) hle ∘ takeTranscript (d := d) (min (k + 1) N) (Nat.min_le_right (k + 1) N) := rfl
  rw [hcomp, ← MeasurableSpace.comap_comp]
  exact MeasurableSpace.comap_mono (measurable_takeTranscript (d := d) (min k N) hle).comap_le

lemma canFilt_le (d N k : ℕ) : canFilt d N k ≤ (inferInstance : MeasurableSpace (Transcript d N)) :=
  (measurable_takeTranscript (d := d) (min k N) (Nat.min_le_right k N)).comap_le

/-- Exact conditional expectation on `canMeasure M f` for any step-`k` function
`X(τ) = g (takeTranscript k _ τ) (τ k)`. -/
theorem condExp_canMeasure_step {d N : ℕ} (M : BinarizedMachine d N)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    (k : ℕ) (hk : k < N)
    (g : Transcript d k → StepCoin d → Bool → ℝ)
    (hg_meas : Measurable (fun p : Transcript d k × StepCoin d × Bool => g p.1 p.2.1 p.2.2))
    (hg_int : Integrable (fun τ : Transcript d N =>
      g (takeTranscript k hk.le τ) (τ ⟨k, hk⟩).1 (τ ⟨k, hk⟩).2) (canMeasure M f))
    (μ_cond : Transcript d k → ℝ)
    (hμ_meas : Measurable μ_cond)
    (hμ_int : Integrable (fun τ : Transcript d N => μ_cond (takeTranscript k hk.le τ)) (canMeasure M f))
    (hμ_eq : ∀ τ₁ : Transcript d k,
      μ_cond τ₁ = ∫ c, (f (M.choose ⟨k, hk⟩ τ₁ c) * g τ₁ c true +
        (1 - f (M.choose ⟨k, hk⟩ τ₁ c)) * g τ₁ c false) ∂stepCoinLaw d)
    (hg_step_int : ∀ τ₁ : Transcript d k,
      Integrable (fun τ₂ : Transcript d 1 =>
        canDensity ((M.take (k + 1) hk).suffix τ₁) f τ₂ * g τ₁ (τ₂ 0).1 (τ₂ 0).2) (baseMeasure d 1)) :
    (canMeasure M f)[fun τ => g (takeTranscript k hk.le τ) (τ ⟨k, hk⟩).1 (τ ⟨k, hk⟩).2 | canFilt d N k] =ᵐ[canMeasure M f]
      fun τ => μ_cond (takeTranscript k hk.le τ) := by
  have : IsProbabilityMeasure (canMeasure M f) := isProbabilityMeasure_canMeasure M hf
  have hmin : min k N = k := Nat.min_eq_left hk.le
  have hμ_Fmeas : StronglyMeasurable[canFilt d N k] (fun τ : Transcript d N => μ_cond (takeTranscript k hk.le τ)) := by
    have hmeas : @Measurable (Transcript d N) ℝ (canFilt d N k) _
        (fun τ => μ_cond (takeTranscript k hk.le τ)) := by
      have hcomp : (fun τ : Transcript d N => μ_cond (takeTranscript k hk.le τ)) =
          (fun τ₁ : Transcript d (min k N) => μ_cond (fun i : Fin k => τ₁ ⟨i.1, by have := i.2; omega⟩)) ∘
            takeTranscript (min k N) (Nat.min_le_right k N) := by
        funext τ; dsimp [takeTranscript]; congr 1
      rw [hcomp]
      exact (hμ_meas.comp (measurable_pi_iff.mpr fun i =>
        measurable_pi_apply (⟨i.1, by have := i.2; omega⟩ : Fin (min k N)))).comp
        (comap_measurable _)
    exact hmeas.stronglyMeasurable
  refine (ae_eq_condExp_of_forall_setIntegral_eq (canFilt_le d N k) hg_int
    (fun s _ _ => hμ_int.integrableOn) (fun s hs _ => ?_) hμ_Fmeas.aestronglyMeasurable).symm
  rcases hs with ⟨A, hA_meas, rfl⟩
  let A' : Set (Transcript d k) := {τ₁ | (fun i : Fin (min k N) => τ₁ ⟨i.1, by have := i.2; omega⟩) ∈ A}
  have hA'_meas : MeasurableSet A' :=
    (measurable_pi_iff.mpr fun i => measurable_pi_apply (⟨i.1, by have := i.2; omega⟩ : Fin k)) hA_meas
  have hpre_eq : takeTranscript (min k N) (Nat.min_le_right k N) ⁻¹' A =
      takeTranscript k hk.le ⁻¹' A' := by ext τ; rfl
  rw [hpre_eq]
  rw [← integral_indicator ((measurable_takeTranscript k hk.le) hA'_meas),
      ← integral_indicator ((measurable_takeTranscript k hk.le) hA'_meas)]
  let M_k1 := M.take (k + 1) hk
  have hmap_k1 := canMeasure_map_take hk M hf
  have hmap_k := canMeasure_map_take hk.le M hf
  have hm_k1 : Measurable (fun τ' : Transcript d (k + 1) =>
      (prefixTranscript k 1 ⁻¹' A').indicator
        (fun τ' => g (prefixTranscript k 1 τ') (suffixTranscript k 1 τ' 0).1 (suffixTranscript k 1 τ' 0).2) τ') :=
    (hg_meas.comp ((measurable_prefixTranscript k 1).prodMk
      ((measurable_pi_apply 0).comp (measurable_suffixTranscript k 1)))).indicator
      ((measurable_prefixTranscript k 1) hA'_meas)
  have hLHS_eq : ∫ τ, (takeTranscript k hk.le ⁻¹' A').indicator
        (fun τ => g (takeTranscript k hk.le τ) (τ ⟨k, hk⟩).1 (τ ⟨k, hk⟩).2) τ ∂canMeasure M f =
      ∫ τ', (prefixTranscript k 1 ⁻¹' A').indicator
        (fun τ' => g (prefixTranscript k 1 τ') (suffixTranscript k 1 τ' 0).1 (suffixTranscript k 1 τ' 0).2) τ'
        ∂canMeasure M_k1 f := by
    have hp := MeasureTheory.integral_map (μ := canMeasure M f)
      (measurable_takeTranscript (k + 1) hk).aemeasurable hm_k1.aestronglyMeasurable
    rw [hmap_k1] at hp
    rw [hp]
    refine integral_congr_ae (Filter.Eventually.of_forall fun τ => ?_)
    have hpref : prefixTranscript k 1 (takeTranscript (k + 1) hk τ) = takeTranscript k hk.le τ := rfl
    have hsuf : suffixTranscript k 1 (takeTranscript (k + 1) hk τ) 0 = τ ⟨k, hk⟩ := rfl
    by_cases h : takeTranscript k hk.le τ ∈ A' <;> simp [Set.indicator, hpref, hsuf, h]
  have hRHS_eq : ∫ τ, (takeTranscript k hk.le ⁻¹' A').indicator
        (fun τ => μ_cond (takeTranscript k hk.le τ)) τ ∂canMeasure M f =
      ∫ τ₁, A'.indicator μ_cond τ₁ ∂canMeasure (M.take k hk.le) f := by
    have hp := MeasureTheory.integral_map (μ := canMeasure M f)
      (measurable_takeTranscript k hk.le).aemeasurable
      (hμ_meas.indicator hA'_meas).aestronglyMeasurable
    rw [hmap_k] at hp
    rw [hp]
    refine integral_congr_ae (Filter.Eventually.of_forall fun τ => ?_)
    by_cases h : takeTranscript k hk.le τ ∈ A' <;> simp [Set.indicator, h]
  rw [hLHS_eq, hRHS_eq, integral_canMeasure_eq M_k1 hf, integral_canMeasure_eq (M.take k hk.le) hf]
  have hF_int_base : Integrable (fun τ' : Transcript d (k + 1) =>
      canDensity M_k1 f τ' * (prefixTranscript k 1 ⁻¹' A').indicator
        (fun τ' => g (prefixTranscript k 1 τ') (suffixTranscript k 1 τ' 0).1 (suffixTranscript k 1 τ' 0).2) τ')
      (baseMeasure d (k + 1)) := by
    have hg_ind_int : Integrable (fun τ : Transcript d N =>
        (takeTranscript k hk.le ⁻¹' A').indicator
          (fun τ => g (takeTranscript k hk.le τ) (τ ⟨k, hk⟩).1 (τ ⟨k, hk⟩).2) τ) (canMeasure M f) :=
      hg_int.indicator ((measurable_takeTranscript k hk.le) hA'_meas)
    have hcan_int : Integrable (fun τ' : Transcript d (k + 1) =>
        (prefixTranscript k 1 ⁻¹' A').indicator
          (fun τ' => g (prefixTranscript k 1 τ') (suffixTranscript k 1 τ' 0).1 (suffixTranscript k 1 τ' 0).2) τ')
        (canMeasure M_k1 f) := by
      rw [← hmap_k1]
      exact (MeasureTheory.integrable_map_measure hm_k1.aestronglyMeasurable
        (measurable_takeTranscript (k + 1) hk).aemeasurable).mpr (by
          refine hg_ind_int.congr (Filter.Eventually.of_forall fun τ => ?_)
          have hpref : prefixTranscript k 1 (takeTranscript (k + 1) hk τ) = takeTranscript k hk.le τ := rfl
          have hsuf : suffixTranscript k 1 (takeTranscript (k + 1) hk τ) 0 = τ ⟨k, hk⟩ := rfl
          by_cases h : takeTranscript k hk.le τ ∈ A' <;> simp [Set.indicator, hpref, hsuf, h])
    have hwd := (integrable_withDensity_iff (canDensity_measurable M_k1 hf).ennreal_ofReal
      (Filter.Eventually.of_forall fun τ' => ENNReal.ofReal_lt_top)).mp hcan_int
    refine hwd.congr (Filter.Eventually.of_forall fun τ' => ?_)
    dsimp only
    rw [ENNReal.toReal_ofReal (canDensity_nonneg M_k1 hf τ'), mul_comm]
  have hmp := measurePreserving_splitTranscript (d := d) k 1
  have hsymm := hmp.symm (splitTranscript (d := d) k 1)
  have hF_int_prod : Integrable (fun p : Transcript d k × Transcript d 1 =>
      canDensity M_k1 f ((splitTranscript k 1).symm p) *
        (prefixTranscript k 1 ⁻¹' A').indicator
          (fun τ' => g (prefixTranscript k 1 τ') (suffixTranscript k 1 τ' 0).1 (suffixTranscript k 1 τ' 0).2)
          ((splitTranscript k 1).symm p))
      ((baseMeasure d k).prod (baseMeasure d 1)) :=
    (hsymm.integrable_comp_emb (splitTranscript k 1).symm.measurableEmbedding).mpr hF_int_base
  rw [← hsymm.integral_comp (splitTranscript k 1).symm.measurableEmbedding,
    MeasureTheory.integral_prod _ hF_int_prod]
  refine integral_congr_ae (Filter.Eventually.of_forall fun τ₁ => ?_)
  have hpref_symm : ∀ τ₂ : Transcript d 1, prefixTranscript k 1 ((splitTranscript k 1).symm (τ₁, τ₂)) = τ₁ :=
    fun τ₂ => congrArg Prod.fst ((splitTranscript k 1).apply_symm_apply (τ₁, τ₂))
  have hsuf_symm : ∀ τ₂ : Transcript d 1, suffixTranscript k 1 ((splitTranscript k 1).symm (τ₁, τ₂)) = τ₂ :=
    fun τ₂ => congrArg Prod.snd ((splitTranscript k 1).apply_symm_apply (τ₁, τ₂))
  by_cases hτ₁ : τ₁ ∈ A'
  · simp only [Set.indicator, Set.mem_preimage, hpref_symm, hsuf_symm, hτ₁, ↓reduceIte]
    have hfact : ∀ τ₂ : Transcript d 1,
        canDensity M_k1 f ((splitTranscript k 1).symm (τ₁, τ₂)) =
          canDensity (M.take k hk.le) f τ₁ * canDensity (M_k1.suffix τ₁) f τ₂ := fun τ₂ => by
      have h := canDensity_split M_k1 f ((splitTranscript k 1).symm (τ₁, τ₂))
      rw [hpref_symm τ₂, hsuf_symm τ₂] at h
      exact h
    simp_rw [hfact, mul_assoc, integral_const_mul]
    congr 1
    rw [hμ_eq τ₁, integral_baseMeasure_one _ (hg_step_int τ₁)]
    refine integral_congr_ae (Filter.Eventually.of_forall fun c => ?_)
    have hch : ∀ b : Bool,
        canDensity (M_k1.suffix τ₁) f (fun _ => (c, b)) =
          bernFactor f (M.choose ⟨k, hk⟩ τ₁ c) b := fun b => by
      unfold canDensity machineAction
      simp only [Fin.prod_univ_one]
      have heq : (M_k1.suffix τ₁).choose 0 (takeTranscript 0 (Nat.zero_le 1) (fun _ => (c, b))) c =
          M.choose ⟨k, hk⟩ τ₁ c := by
        dsimp [M_k1, BinarizedMachine.suffix, BinarizedMachine.take]
        congr 1; funext i; dsimp [appendTranscript]; simp
      exact congrArg (fun x => bernFactor f x b) heq
    dsimp only
    rw [hch true, hch false]
    simp [bernFactor]
  · simp [Set.indicator, hpref_symm, hτ₁]

/-- Turnkey Azuma–Hoeffding tail inequality directly on `canMeasure M f`! -/
theorem canMeasure_azuma_hoeffding {d N : ℕ} (M : BinarizedMachine d N)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    (n : ℕ) (hn : n ≤ N)
    (g : ∀ k : ℕ, k < n → Transcript d k → StepCoin d → Bool → ℝ)
    (hg_meas : ∀ k (hk : k < n), Measurable (fun p : Transcript d k × StepCoin d × Bool => g k hk p.1 p.2.1 p.2.2))
    (b : ℕ → ℝ) (hb : ∀ k, 0 ≤ b k)
    (hbd : ∀ k (hk : k < n) τ₁ c bit, |g k hk τ₁ c bit| ≤ b k)
    (hzero : ∀ k (hk : k < n) (τ₁ : Transcript d k),
      ∫ c, (f (M.choose ⟨k, lt_of_lt_of_le hk hn⟩ τ₁ c) * g k hk τ₁ c true +
        (1 - f (M.choose ⟨k, lt_of_lt_of_le hk hn⟩ τ₁ c)) * g k hk τ₁ c false) ∂stepCoinLaw d = 0)
    {t : ℝ} (ht : 0 ≤ t) (hV : 0 < ∑ k ∈ Finset.range n, (b k) ^ 2) :
    ((canMeasure M f) {τ | t ≤ |∑ k : Fin n,
        g k.1 k.2 (takeTranscript k.1 (le_trans k.2.le hn) τ)
          (τ ⟨k.1, lt_of_lt_of_le k.2 hn⟩).1 (τ ⟨k.1, lt_of_lt_of_le k.2 hn⟩).2|}).toReal ≤
      2 * Real.exp (-t ^ 2 / (2 * ∑ k ∈ Finset.range n, (b k) ^ 2)) := by
  have : IsProbabilityMeasure (canMeasure M f) := isProbabilityMeasure_canMeasure M hf
  let X : ℕ → Transcript d N → ℝ := fun k τ =>
    if hk : k < n then
      g k hk (takeTranscript k (le_trans hk.le hn) τ)
        (τ ⟨k, lt_of_lt_of_le hk hn⟩).1 (τ ⟨k, lt_of_lt_of_le hk hn⟩).2
    else 0
  have hX_meas : ∀ k, @Measurable (Transcript d N) ℝ (canFilt d N (k + 1)) _ (X k) := fun k => by
    by_cases hk : k < n
    · have hkN : k + 1 ≤ N := lt_of_lt_of_le hk hn
      have hmin : min (k + 1) N = k + 1 := Nat.min_eq_left hkN
      have hrew : X k = (fun τ₁ : Transcript d (min (k + 1) N) =>
          g k hk (fun i : Fin k => τ₁ ⟨i.1, by have := i.2; omega⟩)
            (τ₁ ⟨k, by omega⟩).1 (τ₁ ⟨k, by omega⟩).2) ∘
          takeTranscript (min (k + 1) N) (Nat.min_le_right (k + 1) N) := by
        funext τ; dsimp [X, takeTranscript]; simp only [hk, ↓reduceDIte]; rfl
      rw [hrew]
      refine ((hg_meas k hk).comp ((measurable_pi_iff.mpr fun i =>
        measurable_pi_apply (⟨i.1, by have := i.2; omega⟩ : Fin (min (k + 1) N))).prodMk
        (measurable_pi_apply (⟨k, by omega⟩ : Fin (min (k + 1) N))))).comp (comap_measurable _)
    · have hrew : X k = fun _ => 0 := by funext τ; dsimp [X]; simp [hk]
      rw [hrew]; exact measurable_const
  have hX_bd : ∀ k τ, |X k τ| ≤ b k := fun k τ => by
    dsimp [X]; split_ifs with hk
    · exact hbd k hk _ _ _
    · simp [hb k]
  have hX_zero : ∀ k, (canMeasure M f)[X k | canFilt d N k] =ᵐ[canMeasure M f] 0 := fun k => by
    by_cases hk : k < n
    · have hkN : k < N := lt_of_lt_of_le hk hn
      have hrew : X k = fun τ => g k hk (takeTranscript k hkN.le τ) (τ ⟨k, hkN⟩).1 (τ ⟨k, hkN⟩).2 := by
        funext τ; dsimp [X]; simp [hk]
      rw [hrew]
      refine condExp_canMeasure_step M hf k hkN (g k hk) (hg_meas k hk) ?_ (fun _ => 0)
        measurable_const (integrable_const _) (fun τ₁ => (hzero k hk τ₁).symm) (fun τ₁ => ?_)
      · exact Integrable.of_bound ((hrew ▸ (hX_meas k).mono (canFilt_le d N (k + 1)) le_rfl)).aestronglyMeasurable
          (b k) (Filter.Eventually.of_forall fun τ => by
            rw [Real.norm_eq_abs]; exact hbd k hk _ _ _)
      · exact Integrable.of_bound ((canDensity_measurable _ hf).mul
          ((hg_meas k hk).comp (measurable_const.prodMk (measurable_pi_apply 0)))).aestronglyMeasurable (b k)
          (Filter.Eventually.of_forall fun τ₂ => by
            rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (canDensity_nonneg _ hf τ₂)]
            calc canDensity _ f τ₂ * |g k hk τ₁ (τ₂ 0).1 (τ₂ 0).2|
                ≤ 1 * b k := mul_le_mul (canDensity_le_one _ hf τ₂) (hbd k hk _ _ _) (abs_nonneg _) zero_le_one
              _ = b k := one_mul _)
    · have hrew : X k = 0 := by funext τ; dsimp [X]; simp [hk]
      rw [hrew, condExp_zero]
  have hsum_eq : ∀ τ : Transcript d N,
      (∑ k : Fin n, g k.1 k.2 (takeTranscript k.1 (le_trans k.2.le hn) τ)
          (τ ⟨k.1, lt_of_lt_of_le k.2 hn⟩).1 (τ ⟨k.1, lt_of_lt_of_le k.2 hn⟩).2) =
        ∑ k ∈ Finset.range n, X k τ := fun τ => by
    rw [← Fin.sum_univ_eq_sum_range (fun k => X k τ)]
    refine Finset.sum_congr rfl fun k _ => ?_
    dsimp [X]; simp [k.2]
  have hset_eq : {τ : Transcript d N | t ≤ |∑ k : Fin n,
        g k.1 k.2 (takeTranscript k.1 (le_trans k.2.le hn) τ)
          (τ ⟨k.1, lt_of_lt_of_le k.2 hn⟩).1 (τ ⟨k.1, lt_of_lt_of_le k.2 hn⟩).2|} =
      {τ : Transcript d N | t ≤ |∑ k ∈ Finset.range n, X k τ|} := by
    ext τ; simp [hsum_eq τ]
  rw [hset_eq]
  exact azuma_hoeffding (canFilt d N) (canFilt_mono d N) (canFilt_le d N) X hX_meas b hb hX_bd hX_zero n ht hV

/-- Turnkey sub-exponential Bernstein martingale tail inequality directly on `canMeasure M f`! -/
theorem canMeasure_bernstein_subexp {d N : ℕ} (M : BinarizedMachine d N)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    (n : ℕ) (hn : n ≤ N)
    (g : ∀ k : ℕ, k < n → Transcript d k → StepCoin d → Bool → ℝ)
    (hg_meas : ∀ k (hk : k < n), Measurable (fun p : Transcript d k × StepCoin d × Bool => g k hk p.1 p.2.1 p.2.2))
    {b : ℝ} (hb : 0 < b)
    (hg_bd_poly : ∀ k (hk : k < n), ∃ C_k : ℝ, ∀ τ₁ c bit, |g k hk τ₁ c bit| ≤ C_k)
    (hzero : ∀ k (hk : k < n) (τ₁ : Transcript d k),
      ∫ c, (f (M.choose ⟨k, lt_of_lt_of_le hk hn⟩ τ₁ c) * g k hk τ₁ c true +
        (1 - f (M.choose ⟨k, lt_of_lt_of_le hk hn⟩ τ₁ c)) * g k hk τ₁ c false) ∂stepCoinLaw d = 0)
    (hmom : ∀ k (hk : k < n) (m : ℕ), 2 ≤ m → ∀ τ₁ : Transcript d k,
      ∫ c, (f (M.choose ⟨k, lt_of_lt_of_le hk hn⟩ τ₁ c) * |g k hk τ₁ c true| ^ m +
        (1 - f (M.choose ⟨k, lt_of_lt_of_le hk hn⟩ τ₁ c)) * |g k hk τ₁ c false| ^ m) ∂stepCoinLaw d ≤
        (Nat.factorial m : ℝ) * b ^ m)
    {u : ℝ} (hu : 0 ≤ u) :
    ((canMeasure M f) {τ | 4 * b * (Real.sqrt ((n : ℝ) * u) + u) ≤ |∑ k : Fin n,
        g k.1 k.2 (takeTranscript k.1 (le_trans k.2.le hn) τ)
          (τ ⟨k.1, lt_of_lt_of_le k.2 hn⟩).1 (τ ⟨k.1, lt_of_lt_of_le k.2 hn⟩).2|}).toReal ≤
      2 * Real.exp (-u) := by
  have : IsProbabilityMeasure (canMeasure M f) := isProbabilityMeasure_canMeasure M hf
  let X : ℕ → Transcript d N → ℝ := fun k τ =>
    if hk : k < n then
      g k hk (takeTranscript k (le_trans hk.le hn) τ)
        (τ ⟨k, lt_of_lt_of_le hk hn⟩).1 (τ ⟨k, lt_of_lt_of_le hk hn⟩).2
    else 0
  have hX_meas : ∀ k, @Measurable (Transcript d N) ℝ (canFilt d N (k + 1)) _ (X k) := fun k => by
    by_cases hk : k < n
    · have hkN : k + 1 ≤ N := lt_of_lt_of_le hk hn
      have hmin : min (k + 1) N = k + 1 := Nat.min_eq_left hkN
      have hrew : X k = (fun τ₁ : Transcript d (min (k + 1) N) =>
          g k hk (fun i : Fin k => τ₁ ⟨i.1, by have := i.2; omega⟩)
            (τ₁ ⟨k, by omega⟩).1 (τ₁ ⟨k, by omega⟩).2) ∘
          takeTranscript (min (k + 1) N) (Nat.min_le_right (k + 1) N) := by
        funext τ; dsimp [X, takeTranscript]; simp only [hk, ↓reduceDIte]; rfl
      rw [hrew]
      refine ((hg_meas k hk).comp ((measurable_pi_iff.mpr fun i =>
        measurable_pi_apply (⟨i.1, by have := i.2; omega⟩ : Fin (min (k + 1) N))).prodMk
        (measurable_pi_apply (⟨k, by omega⟩ : Fin (min (k + 1) N))))).comp (comap_measurable _)
    · have hrew : X k = fun _ => 0 := by funext τ; dsimp [X]; simp [hk]
      rw [hrew]; exact measurable_const
  have hX_int : ∀ k, Integrable (X k) (canMeasure M f) := fun k => by
    by_cases hk : k < n
    · obtain ⟨Ck, hCk⟩ := hg_bd_poly k hk
      refine Integrable.of_bound ((hX_meas k).mono (canFilt_le d N (k + 1)) le_rfl).aestronglyMeasurable
        (max Ck 0) (Filter.Eventually.of_forall fun τ => ?_)
      dsimp [X]; simp only [hk, ↓reduceDIte]; exact le_trans (hCk _ _ _) (le_max_left _ _)
    · have hrew : X k = fun _ => 0 := by funext τ; dsimp [X]; simp [hk]
      rw [hrew]; exact integrable_const 0
  have hX_zero : ∀ k, (canMeasure M f)[X k | canFilt d N k] =ᵐ[canMeasure M f] 0 := fun k => by
    by_cases hk : k < n
    · have hkN : k < N := lt_of_lt_of_le hk hn
      obtain ⟨Ck, hCk⟩ := hg_bd_poly k hk
      have hrew : X k = fun τ => g k hk (takeTranscript k hkN.le τ) (τ ⟨k, hkN⟩).1 (τ ⟨k, hkN⟩).2 := by
        funext τ; dsimp [X]; simp [hk]
      rw [hrew]
      refine condExp_canMeasure_step M hf k hkN (g k hk) (hg_meas k hk) (hrew ▸ hX_int k)
        (fun _ => 0) measurable_const (integrable_const _) (fun τ₁ => (hzero k hk τ₁).symm) (fun τ₁ => ?_)
      exact Integrable.of_bound ((canDensity_measurable _ hf).mul
        ((hg_meas k hk).comp (measurable_const.prodMk (measurable_pi_apply 0)))).aestronglyMeasurable (max Ck 0)
        (Filter.Eventually.of_forall fun τ₂ => by
          rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (canDensity_nonneg _ hf τ₂)]
          calc canDensity _ f τ₂ * |g k hk τ₁ (τ₂ 0).1 (τ₂ 0).2|
              ≤ 1 * max Ck 0 := mul_le_mul (canDensity_le_one _ hf τ₂)
                (le_trans (hCk _ _ _) (le_max_left _ _)) (abs_nonneg _) zero_le_one
            _ = max Ck 0 := one_mul _)
    · have hrew : X k = 0 := by funext τ; dsimp [X]; simp [hk]
      rw [hrew, condExp_zero]
  have hX_mom : ∀ k (m : ℕ), 2 ≤ m →
      Integrable (fun τ => |X k τ| ^ m) (canMeasure M f) ∧
      (canMeasure M f)[fun τ => |X k τ| ^ m | canFilt d N k] ≤ᵐ[canMeasure M f]
        fun _ => (Nat.factorial m : ℝ) * b ^ m := fun k m hm => by
    by_cases hk : k < n
    · have hkN : k < N := lt_of_lt_of_le hk hn
      obtain ⟨Ck, hCk⟩ := hg_bd_poly k hk
      let g_pow : Transcript d k → StepCoin d → Bool → ℝ := fun τ₁ c bit => |g k hk τ₁ c bit| ^ m
      have hgp_meas : Measurable (fun p : Transcript d k × StepCoin d × Bool => g_pow p.1 p.2.1 p.2.2) :=
        (continuous_abs.measurable.comp (hg_meas k hk)).pow_const m
      have hrew : (fun τ => |X k τ| ^ m) =
          fun τ => g_pow (takeTranscript k hkN.le τ) (τ ⟨k, hkN⟩).1 (τ ⟨k, hkN⟩).2 := by
        funext τ; dsimp [X, g_pow]; simp [hk]
      have hint_m : Integrable (fun τ => |X k τ| ^ m) (canMeasure M f) :=
        Integrable.of_bound ((continuous_abs.measurable.comp ((hX_meas k).mono (canFilt_le d N (k + 1)) le_rfl)).pow_const m).aestronglyMeasurable
          ((max Ck 0) ^ m) (Filter.Eventually.of_forall fun τ => by
            rw [Real.norm_eq_abs, abs_of_nonneg (pow_nonneg (abs_nonneg _) m)]
            dsimp [X]; simp only [hk, ↓reduceDIte]
            exact pow_le_pow_left₀ (abs_nonneg _) (le_trans (hCk _ _ _) (le_max_left _ _)) m)
      refine ⟨hint_m, ?_⟩
      let μ_m : Transcript d k → ℝ := fun τ₁ =>
        ∫ c, (f (M.choose ⟨k, hkN⟩ τ₁ c) * g_pow τ₁ c true +
          (1 - f (M.choose ⟨k, hkN⟩ τ₁ c)) * g_pow τ₁ c false) ∂stepCoinLaw d
      have hμ_meas : Measurable μ_m := by
        have hjoint : Measurable (fun p : Transcript d k × StepCoin d =>
            f (M.choose ⟨k, hkN⟩ p.1 p.2) * g_pow p.1 p.2 true +
              (1 - f (M.choose ⟨k, hkN⟩ p.1 p.2)) * g_pow p.1 p.2 false) :=
          ((hf.1.comp (M.choose_measurable ⟨k, hkN⟩)).mul
            (hgp_meas.comp (measurable_fst.prodMk (measurable_snd.prodMk measurable_const)))).add
            ((measurable_const.sub (hf.1.comp (M.choose_measurable ⟨k, hkN⟩))).mul
              (hgp_meas.comp (measurable_fst.prodMk (measurable_snd.prodMk measurable_const))))
        exact ((show Measurable (Function.uncurry fun τ₁ c =>
            f (M.choose ⟨k, hkN⟩ τ₁ c) * g_pow τ₁ c true +
              (1 - f (M.choose ⟨k, hkN⟩ τ₁ c)) * g_pow τ₁ c false) from hjoint).stronglyMeasurable.integral_prod_right
          (ν := stepCoinLaw d)).measurable
      have hμ_int : Integrable (fun τ : Transcript d N => μ_m (takeTranscript k hkN.le τ)) (canMeasure M f) :=
        Integrable.of_bound (hμ_meas.comp (measurable_takeTranscript k hkN.le)).aestronglyMeasurable
          ((Nat.factorial m : ℝ) * b ^ m) (Filter.Eventually.of_forall fun τ => by
            rw [Real.norm_eq_abs, abs_of_nonneg (by
              dsimp only [μ_m]
              refine integral_nonneg_of_ae (Filter.Eventually.of_forall fun c => ?_)
              dsimp only [Pi.zero_apply, g_pow]
              have hfb := hf.2.2 _ (M.choose_mem ⟨k, hkN⟩ (takeTranscript k hkN.le τ) c)
              exact add_nonneg (mul_nonneg hfb.1 (pow_nonneg (abs_nonneg _) m))
                (mul_nonneg (by linarith) (pow_nonneg (abs_nonneg _) m)))]
            exact hmom k hk m hm _)
      have hce := condExp_canMeasure_step M hf k hkN g_pow hgp_meas (hrew ▸ hint_m) μ_m hμ_meas hμ_int
        (fun _ => rfl) (fun τ₁ =>
          Integrable.of_bound ((canDensity_measurable _ hf).mul
            (hgp_meas.comp (measurable_const.prodMk (measurable_pi_apply 0)))).aestronglyMeasurable
            ((max Ck 0) ^ m) (Filter.Eventually.of_forall fun τ₂ => by
              rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (canDensity_nonneg _ hf τ₂),
                abs_of_nonneg (pow_nonneg (abs_nonneg _) m)]
              calc canDensity _ f τ₂ * |g k hk τ₁ (τ₂ 0).1 (τ₂ 0).2| ^ m
                  ≤ 1 * (max Ck 0) ^ m := mul_le_mul (canDensity_le_one _ hf τ₂)
                    (pow_le_pow_left₀ (abs_nonneg _) (le_trans (hCk _ _ _) (le_max_left _ _)) m)
                    (pow_nonneg (abs_nonneg _) m) zero_le_one
                _ = (max Ck 0) ^ m := one_mul _))
      rw [hrew]
      filter_upwards [hce] with τ hτ
      rw [hτ]
      exact hmom k hk m hm _
    · have hrew : (fun τ => |X k τ| ^ m) = 0 := by
        funext τ; dsimp [X]; simp [hk, zero_pow (by omega : m ≠ 0)]
      rw [hrew]
      refine ⟨integrable_const 0, ?_⟩
      rw [condExp_zero]
      exact Filter.Eventually.of_forall fun _ => by simp only [Pi.zero_apply]; positivity
  have hsum_eq : ∀ τ : Transcript d N,
      (∑ k : Fin n, g k.1 k.2 (takeTranscript k.1 (le_trans k.2.le hn) τ)
          (τ ⟨k.1, lt_of_lt_of_le k.2 hn⟩).1 (τ ⟨k.1, lt_of_lt_of_le k.2 hn⟩).2) =
        ∑ k ∈ Finset.range n, X k τ := fun τ => by
    rw [← Fin.sum_univ_eq_sum_range (fun k => X k τ)]
    refine Finset.sum_congr rfl fun k _ => ?_
    dsimp [X]; simp [k.2]
  have hset_eq : {τ : Transcript d N | 4 * b * (Real.sqrt ((n : ℝ) * u) + u) ≤ |∑ k : Fin n,
        g k.1 k.2 (takeTranscript k.1 (le_trans k.2.le hn) τ)
          (τ ⟨k.1, lt_of_lt_of_le k.2 hn⟩).1 (τ ⟨k.1, lt_of_lt_of_le k.2 hn⟩).2|} =
      {τ : Transcript d N | 4 * b * (Real.sqrt ((n : ℝ) * u) + u) ≤ |∑ k ∈ Finset.range n, X k τ|} := by
    ext τ; simp [hsum_eq τ]
  rw [hset_eq]
  exact bernstein_subexp_martingale (canFilt d N) (canFilt_mono d N) (canFilt_le d N)
    X hX_meas hb hX_int hX_zero hX_mom n hu

end CanonicalMartingales

/-! ### Part 3: Section 5 Stage Scales and Exponential Absorption Lemmas -/
section StageScales

/-- Logarithmic scale `L = C₀ log(e d / G)` from `eq:scales`. -/
noncomputable def stageL (d : ℕ) (G C₀ : ℝ) : ℝ :=
  C₀ * Real.log (Real.exp 1 * (d : ℝ) / G)

lemma stageL_ge_C0 {d : ℕ} (hd : 1 ≤ d) {G C₀ : ℝ} (hG0 : 0 < G) (hG1 : G ≤ 1) (hC0 : 0 ≤ C₀) :
    C₀ ≤ stageL d G C₀ := by
  unfold stageL
  have h1 : Real.exp 1 ≤ Real.exp 1 * (d : ℝ) / G := by
    have hd1 : (1 : ℝ) ≤ (d : ℝ) := Nat.one_le_cast.mpr hd
    rw [le_div_iff₀ hG0]
    nlinarith [Real.exp_pos 1]
  have hlog : 1 ≤ Real.log (Real.exp 1 * (d : ℝ) / G) := by
    calc (1 : ℝ) = Real.log (Real.exp 1) := (Real.log_exp 1).symm
      _ ≤ Real.log (Real.exp 1 * (d : ℝ) / G) := Real.log_le_log (Real.exp_pos 1) h1
  nlinarith

lemma log_ed_div_G_ge_one {d : ℕ} (hd : 1 ≤ d) {G : ℝ} (hG0 : 0 < G) (hG1 : G ≤ 1) :
    1 ≤ Real.log (Real.exp 1 * (d : ℝ) / G) := by
  have hd1 : (1 : ℝ) ≤ (d : ℝ) := Nat.one_le_cast.mpr hd
  have h1 : Real.exp 1 ≤ Real.exp 1 * (d : ℝ) / G := by
    rw [le_div_iff₀ hG0]; nlinarith [Real.exp_pos 1]
  calc (1 : ℝ) = Real.log (Real.exp 1) := (Real.log_exp 1).symm
    _ ≤ Real.log (Real.exp 1 * (d : ℝ) / G) := Real.log_le_log (Real.exp_pos 1) h1

/-- Elementary inequality `x ^ a ≤ (a / c) ^ a * exp (c * x)` for `x ≥ 0, c > 0`. -/
lemma pow_le_mul_exp {x c : ℝ} (hx : 0 ≤ x) (hc : 0 < c) (a : ℕ) :
    x ^ a ≤ ((a : ℝ) / c) ^ a * Real.exp (c * x) := by
  by_cases ha : a = 0
  · subst ha; simp [Real.one_le_exp (mul_nonneg hc.le hx)]
  · have ha_pos : (0 : ℝ) < a := Nat.cast_pos.mpr (Nat.pos_of_ne_zero ha)
    have h1 : c * x / (a : ℝ) ≤ Real.exp (c * x / (a : ℝ)) := by
      linarith [Real.add_one_le_exp (c * x / (a : ℝ))]
    have hpow := pow_le_pow_left₀ (by positivity) h1 a
    rw [← Real.exp_nat_mul] at hpow
    have hmul : (a : ℝ) * (c * x / (a : ℝ)) = c * x := mul_div_cancel₀ _ ha_pos.ne'
    rw [hmul, div_pow, mul_pow] at hpow
    have hmul2 := mul_le_mul_of_nonneg_left hpow (pow_nonneg (div_nonneg ha_pos.le hc.le) a)
    have hcancel : ((a : ℝ) / c) ^ a * (c ^ a * x ^ a / (a : ℝ) ^ a) = x ^ a := by
      rw [div_pow]; field_simp [hc.ne', ha_pos.ne']
    linarith

/-- Reusable large-`C₀` asymptotic absorption lemma (Section 5 convention):
for ANY `c > 0`, exponents `a b : ℕ`, and target `ε > 0`, there exists `C₀_min ≥ 1` such that
for all `C₀ ≥ C₀_min`, `d ≥ 1`, `G ∈ (0, 1]`,
`L^a * (d / G)^b * exp(-c * L) ≤ ε`. -/
theorem poly_mul_exp_neg_L_le {c ε : ℝ} (hc : 0 < c) (hε : 0 < ε) (a b : ℕ) :
    ∃ C₀_min : ℝ, 1 ≤ C₀_min ∧
      ∀ C₀ : ℝ, C₀_min ≤ C₀ → ∀ d : ℕ, 1 ≤ d → ∀ G : ℝ, 0 < G → G ≤ 1 →
        stageL d G C₀ ^ a * ((d : ℝ) / G) ^ b * Real.exp (-c * stageL d G C₀) ≤ ε := by
  -- Split `exp(-c L) = exp(-(c/3) L) * exp(-(c/3) L) * exp(-(c/3) L)`:
  -- 1st factor kills `L^a` via `pow_le_mul_exp`,
  -- 2nd factor kills `(d/G)^b` once `(c/3) C₀ ≥ b`,
  -- 3rd factor is `≤ exp(-(c/3) C₀) ≤ ε / K_a` once `C₀` is large!
  let Ka : ℝ := ((a : ℝ) / (c / 3)) ^ a
  have hKa_nn : 0 ≤ Ka := pow_nonneg (div_nonneg (Nat.cast_nonneg a) (by positivity)) a
  let C₀_min : ℝ := max 1 (max (3 * (b : ℝ) / c) ((3 / c) * (Real.log ((Ka + 1) / ε) + 1)))
  refine ⟨C₀_min, le_max_left _ _, fun C₀ hC₀ d hd G hG0 hG1 => ?_⟩
  have hC₀_ge1 : 1 ≤ C₀ := le_trans (le_max_left _ _) hC₀
  have hC₀_b : 3 * (b : ℝ) / c ≤ C₀ := le_trans (le_trans (le_max_left _ _) (le_max_right _ _)) hC₀
  have hC₀_eps : (3 / c) * (Real.log ((Ka + 1) / ε) + 1) ≤ C₀ :=
    le_trans (le_trans (le_max_right _ _) (le_max_right _ _)) hC₀
  let L := stageL d G C₀
  have hlog1 : 1 ≤ Real.log (Real.exp 1 * (d : ℝ) / G) := log_ed_div_G_ge_one hd hG0 hG1
  have hL_ge : C₀ ≤ L := stageL_ge_C0 hd hG0 hG1 (by linarith)
  have hL_nn : 0 ≤ L := by linarith
  -- Factor 1: `L^a * exp(-(c/3) L) ≤ Ka`
  have hf1 : L ^ a * Real.exp (-(c / 3) * L) ≤ Ka := by
    have hp := pow_le_mul_exp hL_nn (by positivity : 0 < c / 3) a
    have hmul := mul_le_mul_of_nonneg_right hp (Real.exp_pos (-(c / 3) * L)).le
    have hcancel : ((a : ℝ) / (c / 3)) ^ a * Real.exp (c / 3 * L) * Real.exp (-(c / 3) * L) = Ka := by
      rw [mul_assoc, ← Real.exp_add]; simp [Ka]
    linarith
  -- Factor 2: `(d/G)^b * exp(-(c/3) L) ≤ 1`
  have hf2 : ((d : ℝ) / G) ^ b * Real.exp (-(c / 3) * L) ≤ 1 := by
    have hdG_pos : 0 < (d : ℝ) / G := div_pos (Nat.cast_pos.mpr (by omega)) hG0
    have hle_edG : (d : ℝ) / G ≤ Real.exp 1 * (d : ℝ) / G := by
      have he : (1 : ℝ) ≤ Real.exp 1 := Real.one_le_exp zero_le_one
      rw [div_le_div_iff_of_pos_right hG0]
      nlinarith [Nat.cast_nonneg (α := ℝ) d]
    have hlog_dG : Real.log ((d : ℝ) / G) ≤ Real.log (Real.exp 1 * (d : ℝ) / G) :=
      Real.log_le_log hdG_pos hle_edG
    have hpow_eq : ((d : ℝ) / G) ^ b = Real.exp ((b : ℝ) * Real.log ((d : ℝ) / G)) := by
      rw [Real.exp_nat_mul, Real.exp_log hdG_pos]
    rw [hpow_eq, ← Real.exp_add]
    refine Real.exp_le_one_iff.mpr ?_
    have hcb : (b : ℝ) ≤ (c / 3) * C₀ := by
      have h1 := (div_le_iff₀ hc).mp hC₀_b; linarith
    have h1 : (b : ℝ) * Real.log ((d : ℝ) / G) ≤ (b : ℝ) * Real.log (Real.exp 1 * (d : ℝ) / G) :=
      mul_le_mul_of_nonneg_left hlog_dG (Nat.cast_nonneg b)
    have h2 : (b : ℝ) * Real.log (Real.exp 1 * (d : ℝ) / G) ≤ (c / 3) * L := by
      dsimp [L, stageL]
      have := mul_le_mul_of_nonneg_right hcb (by linarith : 0 ≤ Real.log (Real.exp 1 * (d : ℝ) / G))
      linarith
    linarith
  -- Factor 3: `exp(-(c/3) L) ≤ ε / (Ka + 1)`
  have hf3 : Real.exp (-(c / 3) * L) ≤ ε / (Ka + 1) := by
    have h1 : Real.log ((Ka + 1) / ε) ≤ (c / 3) * C₀ := by
      have h2 : (3 / c) * Real.log ((Ka + 1) / ε) ≤ C₀ := by
        have : 0 < 3 / c := by positivity
        linarith [mul_le_mul_of_nonneg_left (show Real.log ((Ka + 1) / ε) ≤ Real.log ((Ka + 1) / ε) + 1 by linarith) this.le]
      have h3 := mul_le_mul_of_nonneg_left h2 (by positivity : 0 ≤ c / 3)
      have hcancel : c / 3 * (3 / c * Real.log ((Ka + 1) / ε)) = Real.log ((Ka + 1) / ε) := by
        field_simp [hc.ne']
      linarith
    have h2 : -(c / 3) * L ≤ Real.log (ε / (Ka + 1)) := by
      rw [Real.log_div hε.ne' (by positivity), ← neg_sub, ← Real.log_div (by positivity) hε.ne']
      have h3 : (c / 3) * C₀ ≤ (c / 3) * L := mul_le_mul_of_nonneg_left hL_ge (by positivity)
      linarith
    calc Real.exp (-(c / 3) * L) ≤ Real.exp (Real.log (ε / (Ka + 1))) := Real.exp_le_exp.mpr h2
      _ = ε / (Ka + 1) := Real.exp_log (by positivity)
  have hexp_split : Real.exp (-c * L) =
      Real.exp (-(c / 3) * L) * Real.exp (-(c / 3) * L) * Real.exp (-(c / 3) * L) := by
    rw [← Real.exp_add, ← Real.exp_add]; congr 1; ring
  have hprod : L ^ a * ((d : ℝ) / G) ^ b * Real.exp (-c * L) =
      (L ^ a * Real.exp (-(c / 3) * L)) * (((d : ℝ) / G) ^ b * Real.exp (-(c / 3) * L)) *
        Real.exp (-(c / 3) * L) := by
    rw [hexp_split]; ring
  rw [hprod]
  have hnn1 : 0 ≤ L ^ a * Real.exp (-(c / 3) * L) := by positivity
  have hnn2 : 0 ≤ ((d : ℝ) / G) ^ b * Real.exp (-(c / 3) * L) := by positivity
  have h12 : (L ^ a * Real.exp (-(c / 3) * L)) * (((d : ℝ) / G) ^ b * Real.exp (-(c / 3) * L)) ≤ Ka * 1 :=
    mul_le_mul hf1 hf2 hnn2 hKa_nn
  calc (L ^ a * Real.exp (-(c / 3) * L)) * (((d : ℝ) / G) ^ b * Real.exp (-(c / 3) * L)) *
        Real.exp (-(c / 3) * L)
      ≤ Ka * (ε / (Ka + 1)) := by
        rw [mul_one] at h12
        exact mul_le_mul h12 hf3 (Real.exp_pos _).le hKa_nn
    _ ≤ (Ka + 1) * (ε / (Ka + 1)) := by
        exact mul_le_mul_of_nonneg_right (by linarith) (by positivity)
    _ = ε := mul_div_cancel₀ ε (by positivity)

/-- Corollary for "tiny" errors `exp(-c * L²)`: since `L ≥ 1` implies `L² ≥ L`,
`L^a * (d/G)^b * exp(-c * L²) ≤ ε` for all sufficiently large `C₀`. -/
theorem poly_mul_exp_neg_L_sq_le {c ε : ℝ} (hc : 0 < c) (hε : 0 < ε) (a b : ℕ) :
    ∃ C₀_min : ℝ, 1 ≤ C₀_min ∧
      ∀ C₀ : ℝ, C₀_min ≤ C₀ → ∀ d : ℕ, 1 ≤ d → ∀ G : ℝ, 0 < G → G ≤ 1 →
        stageL d G C₀ ^ a * ((d : ℝ) / G) ^ b * Real.exp (-c * stageL d G C₀ ^ 2) ≤ ε := by
  obtain ⟨C₀_min, h1, hbd⟩ := poly_mul_exp_neg_L_le hc hε a b
  refine ⟨C₀_min, h1, fun C₀ hC₀ d hd G hG0 hG1 => ?_⟩
  have hL_ge1 : 1 ≤ stageL d G C₀ := le_trans (le_trans h1 hC₀) (stageL_ge_C0 hd hG0 hG1 (by linarith))
  have hsq : stageL d G C₀ ≤ stageL d G C₀ ^ 2 := by nlinarith
  have hexp : Real.exp (-c * stageL d G C₀ ^ 2) ≤ Real.exp (-c * stageL d G C₀) :=
    Real.exp_le_exp.mpr (by nlinarith)
  have hnn : 0 ≤ stageL d G C₀ ^ a * ((d : ℝ) / G) ^ b := by
    have : 0 ≤ (d : ℝ) / G := div_nonneg (Nat.cast_nonneg d) hG0.le
    positivity
  exact le_trans (mul_le_mul_of_nonneg_left hexp hnn) (hbd C₀ hC₀ d hd G hG0 hG1)

/-- Section 5 & Section 6.1 stage parameter bundle (`eq:scales`, `sec:updates`). -/
structure StageParams (d : ℕ) where
  G : ℝ
  C₀ : ℝ
  hd : 1 ≤ d
  hG0 : 0 < G
  hG_small : G ≤ ((d : ℝ) ^ (-(1 / 6 : ℝ)))
  hC0 : 1 ≤ C₀

namespace StageParams

variable {d : ℕ}

lemma hG1 (P : StageParams d) : P.G ≤ 1 := by
  have hd1 : (1 : ℝ) ≤ (d : ℝ) := Nat.one_le_cast.mpr P.hd
  have hpow : (d : ℝ) ^ (-(1 / 6 : ℝ)) ≤ 1 :=
    Real.rpow_le_one_of_one_le_of_nonpos hd1 (by norm_num)
  exact le_trans P.hG_small hpow

noncomputable def L (P : StageParams d) : ℝ := stageL d P.G P.C₀
noncomputable def h (P : StageParams d) : ℝ := (d : ℝ) ^ ((1 / 6 : ℝ)) * P.G / 100
noncomputable def κ (_ : StageParams d) : ℝ := 1000 * (d : ℝ) ^ ((1 / 6 : ℝ))
noncomputable def R (_ : StageParams d) : ℝ := Real.sqrt (d : ℝ)
noncomputable def D (P : StageParams d) : ℝ := (d : ℝ) * P.L ^ 6
noncomputable def K (P : StageParams d) : ℕ := Nat.ceil (P.D / P.R)
noncomputable def nFrame (P : StageParams d) : ℕ := Nat.ceil ((d : ℝ) ^ 3 * P.L ^ 34 / P.h ^ 2)
noncomputable def α (P : StageParams d) : ℝ := Real.sqrt ((d : ℝ) / (P.nFrame : ℝ)) * P.L ^ (-6 : ℤ)
noncomputable def lam (P : StageParams d) : ℝ := 1 / ((d : ℝ) * P.L ^ 8)
noncomputable def β (P : StageParams d) : ℝ := P.α * P.lam / 8
noncomputable def H0 (P : StageParams d) : ℝ := P.L ^ 100 * ((d : ℝ) / P.G) ^ 10

lemma L_ge_C0 (P : StageParams d) : P.C₀ ≤ P.L := stageL_ge_C0 P.hd P.hG0 P.hG1 (by linarith [P.hC0])
lemma L_ge_one (P : StageParams d) : 1 ≤ P.L := le_trans P.hC0 P.L_ge_C0
lemma L_pos (P : StageParams d) : 0 < P.L := lt_of_lt_of_le zero_lt_one P.L_ge_one

lemma h_pos (P : StageParams d) : 0 < P.h := by
  unfold h
  have hd_pos : (0 : ℝ) < d := Nat.cast_pos.mpr (by have := P.hd; omega)
  exact div_pos (mul_pos (Real.rpow_pos_of_pos hd_pos _) P.hG0) (by norm_num)

lemma h_le_cent (P : StageParams d) : P.h ≤ 1 / 100 := by
  unfold h
  have hd_pos : (0 : ℝ) < d := Nat.cast_pos.mpr (by have := P.hd; omega)
  have h1 : (d : ℝ) ^ ((1 / 6 : ℝ)) * P.G ≤ 1 := by
    calc (d : ℝ) ^ ((1 / 6 : ℝ)) * P.G
        ≤ (d : ℝ) ^ ((1 / 6 : ℝ)) * (d : ℝ) ^ (-(1 / 6 : ℝ)) :=
          mul_le_mul_of_nonneg_left P.hG_small (Real.rpow_pos_of_pos hd_pos _).le
      _ = (d : ℝ) ^ ((1 / 6 : ℝ) + -(1 / 6 : ℝ)) := (Real.rpow_add hd_pos _ _).symm
      _ = 1 := by norm_num
  linarith

lemma κ_ge_1000 (P : StageParams d) : 1000 ≤ P.κ := by
  unfold κ
  have hd1 : (1 : ℝ) ≤ (d : ℝ) := Nat.one_le_cast.mpr P.hd
  have h1 : 1 ≤ (d : ℝ) ^ ((1 / 6 : ℝ)) := Real.one_le_rpow hd1 (by norm_num)
  linarith

lemma R_pos (P : StageParams d) : 0 < P.R := Real.sqrt_pos.mpr (Nat.cast_pos.mpr (by have := P.hd; omega))
lemma D_pos (P : StageParams d) : 0 < P.D := mul_pos (Nat.cast_pos.mpr (by have := P.hd; omega)) (pow_pos P.L_pos 6)

lemma K_pos (P : StageParams d) : 0 < P.K := Nat.ceil_pos.mpr (div_pos P.D_pos P.R_pos)
lemma nFrame_pos (P : StageParams d) : 0 < P.nFrame := by
  unfold nFrame
  have hd_pos : (0 : ℝ) < d := Nat.cast_pos.mpr (by have := P.hd; omega)
  exact Nat.ceil_pos.mpr (div_pos (mul_pos (pow_pos hd_pos 3) (pow_pos P.L_pos 34)) (sq_pos_of_pos P.h_pos))

lemma α_pos (P : StageParams d) : 0 < P.α := by
  unfold α
  have hd_pos : (0 : ℝ) < d := Nat.cast_pos.mpr (by have := P.hd; omega)
  have hn_pos : (0 : ℝ) < P.nFrame := Nat.cast_pos.mpr P.nFrame_pos
  exact mul_pos (Real.sqrt_pos.mpr (div_pos hd_pos hn_pos)) (zpow_pos P.L_pos _)

lemma lam_pos (P : StageParams d) : 0 < P.lam := by
  unfold lam
  exact div_pos zero_lt_one (mul_pos (Nat.cast_pos.mpr (by have := P.hd; omega)) (pow_pos P.L_pos 8))

lemma β_pos (P : StageParams d) : 0 < P.β := div_pos (mul_pos P.α_pos P.lam_pos) (by norm_num)

lemma H0_pos (P : StageParams d) : 0 < P.H0 := by
  unfold H0
  exact mul_pos (pow_pos P.L_pos 100) (pow_pos (div_pos (Nat.cast_pos.mpr (by have := P.hd; omega)) P.hG0) 10)

end StageParams

end StageScales

end ML2BCO
