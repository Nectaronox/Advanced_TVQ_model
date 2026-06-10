/-
TruthVerifier/Experiment.lean — A small executable Lean experiment.

This module turns the verifier skeleton into a concrete toy experiment:
candidate dynamics laws are filtered by verified observations, and the
TVQ-scored query is checked to identify the hidden cubic law in one step.
-/

import TruthVerifier.Basic
import TruthVerifier.Convergence

namespace TruthVerifier.Experiment

inductive Law where
  | linear
  | cubic
  | drag
  deriving DecidableEq, Repr

inductive Observation where
  | lowAmplitude
  | highAmplitude
  | quadraticDecay
  deriving DecidableEq, Repr

inductive Query where
  | lowAmplitude
  | highAmplitude
  | decayProbe
  deriving DecidableEq, Repr

def allLaws : List Law := [Law.linear, Law.cubic, Law.drag]

def allQueries : List Query := [Query.lowAmplitude, Query.highAmplitude, Query.decayProbe]

/-- Toy TVQ score: high-amplitude probing is most discriminating for the cubic term. -/
def score : Query → Int
  | Query.lowAmplitude => 0
  | Query.highAmplitude => 3
  | Query.decayProbe => 2

def selectedQuery : Query := Query.highAmplitude

/-- The external verifier returns an observation for the chosen query. -/
def verify : Query → Observation
  | Query.lowAmplitude => Observation.lowAmplitude
  | Query.highAmplitude => Observation.highAmplitude
  | Query.decayProbe => Observation.quadraticDecay

/-- A tiny consistency table standing in for an oracle trajectory check. -/
def consistent : Law → Observation → Bool
  | Law.linear, Observation.lowAmplitude => true
  | Law.cubic, Observation.lowAmplitude => true
  | Law.drag, Observation.lowAmplitude => true
  | Law.linear, Observation.highAmplitude => false
  | Law.cubic, Observation.highAmplitude => true
  | Law.drag, Observation.highAmplitude => false
  | Law.linear, Observation.quadraticDecay => false
  | Law.cubic, Observation.quadraticDecay => false
  | Law.drag, Observation.quadraticDecay => true

def lowAmplitudeCandidates : List Law :=
  TruthVerifier.Convergence.FilterStep consistent allLaws (verify Query.lowAmplitude)

def selectedCandidates : List Law :=
  TruthVerifier.Convergence.FilterStep consistent allLaws (verify selectedQuery)

def decayProbeCandidates : List Law :=
  TruthVerifier.Convergence.FilterStep consistent allLaws (verify Query.decayProbe)

theorem low_amplitude_is_nondiscriminating :
    lowAmplitudeCandidates = allLaws := by
  rfl

theorem selected_query_identifies_cubic :
    selectedCandidates = [Law.cubic] := by
  rfl

theorem decay_probe_identifies_drag :
    decayProbeCandidates = [Law.drag] := by
  rfl

theorem selected_score_dominates_all :
    ∀ q, q ∈ allQueries → score q ≤ score selectedQuery := by
  intro q hq
  simp [allQueries] at hq
  rcases hq with rfl | rfl | rfl
  · decide
  · decide
  · decide

theorem selected_filter_not_larger :
    selectedCandidates.length ≤ allLaws.length := by
  exact TruthVerifier.Convergence.filter_step_length_le consistent allLaws (verify selectedQuery)

def trueLaw (l : Law) : Prop := l = Law.cubic

def acceptsCubicOnly : Law → Bool
  | Law.linear => false
  | Law.cubic => true
  | Law.drag => false

theorem accepts_cubic_only_sound :
    TruthVerifier.Sound trueLaw acceptsCubicOnly := by
  intro s hs
  cases s <;> simp [trueLaw, acceptsCubicOnly] at hs ⊢

theorem selected_admission_sound :
    ∀ x,
      TruthVerifier.Step (fun _ => False) acceptsCubicOnly Law.cubic x →
      trueLaw x := by
  exact TruthVerifier.step_sound
    trueLaw
    acceptsCubicOnly
    accepts_cubic_only_sound
    (fun _ => False)
    (by intro x hx; cases hx)
    Law.cubic

def Law.label : Law → String
  | Law.linear => "linear"
  | Law.cubic => "cubic"
  | Law.drag => "drag"

def Query.label : Query → String
  | Query.lowAmplitude => "low_amplitude"
  | Query.highAmplitude => "high_amplitude"
  | Query.decayProbe => "decay_probe"

def joinPipe : List String → String
  | [] => ""
  | [x] => x
  | x :: xs => x ++ "|" ++ joinPipe xs

def lawsLabel (xs : List Law) : String :=
  joinPipe (xs.map Law.label)

end TruthVerifier.Experiment
