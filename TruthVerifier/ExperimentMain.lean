import TruthVerifier.Experiment

open TruthVerifier.Experiment

def main : IO Unit := do
  IO.println "Lean TVQ toy experiment"
  IO.println s!"selected_query={Query.label selectedQuery}"
  IO.println s!"selected_score={score selectedQuery}"
  IO.println s!"initial_candidates={lawsLabel allLaws}"
  IO.println s!"after_low_amplitude={lawsLabel lowAmplitudeCandidates}"
  IO.println s!"after_selected_query={lawsLabel selectedCandidates}"
  IO.println s!"after_decay_probe={lawsLabel decayProbeCandidates}"
  IO.println "checked_theorems=low_amplitude_is_nondiscriminating|selected_query_identifies_cubic|decay_probe_identifies_drag|selected_score_dominates_all|selected_filter_not_larger|selected_admission_sound"
