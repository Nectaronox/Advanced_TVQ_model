/-
TruthVerifier/Basic.lean — Foundational definitions and soundness theorems.

Formalizes the verifier-grounded discovery framework:
  • Sound verifier definition
  • Knowledge update step
  • Single-step soundness preservation
  • Multi-step inductive soundness
  • Knowledge monotonicity (no information loss)
-/

namespace TruthVerifier

variable {Statement : Type}

/-! ## Core Definitions -/

/-- A verifier is **sound** if every accepted statement is true. -/
def Sound (True : Statement → Prop) (V : Statement → Bool) : Prop :=
  ∀ s, V s = true → True s

/-- One knowledge-update step: keep old knowledge and add `s` only if `V` accepts it. -/
def Step (K : Statement → Prop) (V : Statement → Bool) (s : Statement) : Statement → Prop :=
  fun x => K x ∨ (x = s ∧ V s = true)

/-- Multi-step update: fold a list of candidate statements through `Step`. -/
def MultiStep (K : Statement → Prop) (V : Statement → Bool) :
    List Statement → (Statement → Prop)
  | [] => K
  | s :: rest => MultiStep (Step K V s) V rest

/-! ## Theorem 1: Single-step soundness preservation

If `K ⊆ True` and `V` is sound, then `Step K V s ⊆ True`.
This is the core invariant: the knowledge state never admits false statements. -/

theorem step_sound
    (True : Statement → Prop) (V : Statement → Bool)
    (hV : Sound True V)
    (K : Statement → Prop)
    (hK : ∀ x, K x → True x)
    (s : Statement) :
    ∀ x, Step K V s x → True x := by
  intro x hx
  unfold Step at hx
  cases hx with
  | inl hk => exact hK x hk
  | inr hs =>
    rcases hs with ⟨hxs, hvs⟩
    rw [hxs]
    exact hV s hvs

/-! ## Theorem 2: Multi-step soundness (induction over query sequence)

For *any* sequence of candidate statements, repeated application of `Step`
preserves the `K ⊆ True` invariant. This means the order and number of
questions does not matter for soundness—only the verifier's correctness. -/

theorem multi_step_sound
    (True : Statement → Prop) (V : Statement → Bool)
    (hV : Sound True V)
    (K : Statement → Prop)
    (hK : ∀ x, K x → True x)
    (ss : List Statement) :
    ∀ x, MultiStep K V ss x → True x := by
  induction ss generalizing K with
  | nil => exact hK
  | cons head _tail ih =>
    apply ih
    exact step_sound True V hV K hK head

/-! ## Theorem 3: Knowledge monotonicity

A `Step` never forgets: everything in `K` remains in `Step K V s`. -/

theorem step_monotone
    (K : Statement → Prop) (V : Statement → Bool) (s : Statement) :
    ∀ x, K x → Step K V s x := by
  intro x hk
  unfold Step
  exact Or.inl hk

/-! ## Theorem 4: Multi-step monotonicity

Repeated stepping only adds knowledge; it never removes it. -/

theorem multi_step_monotone
    (K : Statement → Prop) (V : Statement → Bool)
    (ss : List Statement) :
    ∀ x, K x → MultiStep K V ss x := by
  induction ss generalizing K with
  | nil => intro x hk; exact hk
  | cons head _tail ih =>
    intro x hk
    apply ih
    exact step_monotone K V head x hk

/-! ## Corollary: Accepted statements enter knowledge

If `V s = true`, then after `Step K V s`, we have `s` in knowledge. -/

theorem accepted_enters_knowledge
    (K : Statement → Prop) (V : Statement → Bool)
    (s : Statement) (hv : V s = true) :
    Step K V s s := by
  unfold Step
  exact Or.inr ⟨rfl, hv⟩

end TruthVerifier
