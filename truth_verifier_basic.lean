/-
A minimal Lean 4 skeleton for the verifier-grounded part of the paper.
It formalizes the idea:
if the verifier is sound, then adding only verifier-accepted statements
keeps the knowledge state inside the true statements.
-/

namespace TruthQuestions

variable {Statement : Type}

/-- A verifier is sound if every accepted statement is true. -/
def Sound (True : Statement -> Prop) (V : Statement -> Bool) : Prop :=
  ∀ s, V s = true → True s

/-- One knowledge-update step: keep old knowledge and add s only if V accepts it. -/
def Step (K : Statement -> Prop) (V : Statement -> Bool) (s : Statement) : Statement -> Prop :=
  fun x => K x ∨ (x = s ∧ V s = true)

/-- If K is sound and V is sound, then the updated knowledge state is sound. -/
theorem step_sound
    (True : Statement -> Prop) (V : Statement -> Bool)
    (hV : Sound True V)
    (K : Statement -> Prop)
    (hK : ∀ x, K x → True x)
    (s : Statement) :
    ∀ x, Step K V s x → True x := by
  intro x hx
  unfold Step at hx
  cases hx with
  | inl hk =>
      exact hK x hk
  | inr hs =>
      rcases hs with ⟨hxs, hvs⟩
      rw [hxs]
      exact hV s hvs

end TruthQuestions
