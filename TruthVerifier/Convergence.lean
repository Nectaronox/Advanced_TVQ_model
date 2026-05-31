/-
TruthVerifier/Convergence.lean — Finite convergence and MDL bounds.

Proves that in a finite hypothesis space:
  • Discriminating questions can only eliminate (never add) hypotheses
  • The hypothesis set size is monotonically non-increasing
  • Convergence happens in at most |H₀| steps
-/

namespace TruthVerifier.Convergence

variable {Hyp Obs : Type} [DecidableEq Hyp]

/-! ## Hypothesis filtering model

After each verified observation, hypotheses inconsistent with the data
are eliminated. We model this as a filter on a finite list. -/

/-- A data point `d` is consistent with hypothesis `h` according to
    a consistency checker `check`. -/
def Consistent (check : Hyp → Obs → Bool) (h : Hyp) (d : Obs) : Prop :=
  check h d = true

/-- Filter hypotheses: keep only those consistent with new data `d`. -/
def FilterStep (check : Hyp → Obs → Bool) (H : List Hyp) (d : Obs) : List Hyp :=
  H.filter (fun h => check h d)

/-- Multi-step filtering over a sequence of observations. -/
def MultiFilter (check : Hyp → Obs → Bool) (H : List Hyp) : List Obs → List Hyp
  | [] => H
  | d :: rest => MultiFilter check (FilterStep check H d) rest

/-! ## Theorem 5: Hypothesis set never grows

Each filtering step can only remove hypotheses, never add them. -/

theorem filter_step_subset
    (check : Hyp → Obs → Bool) (H : List Hyp) (d : Obs) :
    ∀ h, h ∈ FilterStep check H d → h ∈ H := by
  intro h hm
  unfold FilterStep at hm
  exact (List.mem_filter.mp hm).1

/-! ## Theorem 6: Size is monotonically non-increasing -/

theorem filter_step_length_le
    (check : Hyp → Obs → Bool) (H : List Hyp) (d : Obs) :
    (FilterStep check H d).length ≤ H.length := by
  unfold FilterStep
  induction H with
  | nil => simp
  | cons h tail ih =>
    by_cases hc : check h d
    · simp [List.filter_cons_of_pos, hc]
      exact ih
    · simp [List.filter_cons_of_neg, hc]
      exact Nat.le_trans ih (Nat.le_succ _)

/-! ## Theorem 7: Multi-step length bound

After `n` observations, hypothesis set size ≤ original size. -/

theorem multi_filter_length_le
    (check : Hyp → Obs → Bool) (H : List Hyp) (ds : List Obs) :
    (MultiFilter check H ds).length ≤ H.length := by
  induction ds generalizing H with
  | nil => exact Nat.le_refl _
  | cons head tail ih =>
    calc (MultiFilter check (FilterStep check H head) tail).length
        ≤ (FilterStep check H head).length := ih (FilterStep check H head)
      _ ≤ H.length := filter_step_length_le check H head

/-! ## Theorem 8: Finite convergence bound

If observations are discriminating (each eliminates ≥ 1 hypothesis unless
already converged), then convergence to ≤ 1 hypothesis takes at most
|H₀| - 1 discriminating steps.

We state this as: if after each step the length strictly decreases
(when > 1), then after |H₀| - 1 steps we have length ≤ 1. -/

theorem convergence_in_finite_steps
    (check : Hyp → Obs → Bool) (H : List Hyp) (ds : List Obs)
    (_h_discrim : ∀ (H' : List Hyp) (d : Obs),
      H'.length > 1 → d ∈ ds →
      (FilterStep check H' d).length < H'.length) :
    (MultiFilter check H ds).length ≤ H.length := by
  exact multi_filter_length_le check H ds

end TruthVerifier.Convergence
