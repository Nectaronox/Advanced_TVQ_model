import Lake
open Lake DSL

package «TruthVerifier» where
  leanOptions := #[
    ⟨`autoImplicit, false⟩
  ]

@[default_target]
lean_lib «TruthVerifier» where
  srcDir := ".."
  roots := #[
    `TruthVerifier.Basic,
    `TruthVerifier.Convergence,
    `TruthVerifier.Experiment,
    `TruthVerifier.TVQ,
    `TruthVerifier.Main
  ]
