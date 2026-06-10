# Appendix: Truth-Discriminating Questions and Active-SINDy-TVQ

This appendix supports `papers/tvq_sindy_top_tier_main.md`. It records the evidence map, reproduction commands, theorem inventory, detailed interpretation of auxiliary experiments, and recommended submission positioning.

## A. Artifact Map

### Drafts Used

| Source file | Role |
|---|---|
| `C:\adp_lab\최종논문_Truth_Discriminating_Questions.md` | Core draft, final verified pilot narrative |
| `C:\adp_lab\논문개선_수식수정_SINDy통합_v2.md` | Expanded TVQ, EPIG, MDL, SINDy formulation |
| `C:\adp_lab\paper_improvement_patch.md` | Fisher-form EPIG and TVQ+ derivation notes |
| `C:\adp_lab\논문_NASA_TVQ_SINDy_RUL.md` | C-MAPSS RUL companion draft |
| `C:\adp_lab\README.md` | Project-level implementation map |
| `C:\adp_lab\result.md` | Earlier verification and bug-fix record |

### Main Code

| Component | Files |
|---|---|
| Dynamical systems | `systems.py` |
| Oracle integration | `integrator.py` |
| SINDy and ensemble SINDy | `sindy_engine.py` |
| TVQ+ acquisition | `acquisition.py` |
| Experiment runner | `experiment_runner.py`, `run_all_experiments.py` |
| Visualization | `visualization.py` |
| Lean verifier | `TruthVerifier/Basic.lean`, `TruthVerifier/Convergence.lean`, `TruthVerifier/TVQ.lean` |
| NASA C-MAPSS | `nasa_tvq_sindy.py`, `train_nasa_tvq_sindy.py`, `compare_nasa_tvq_sindy.py` |
| Minor AI active labeling | `minor_ai/tvq_active_learning.py`, `train_minor_ai_tvq.py`, `compare_minor_ai_models.py` |

### Main Result Files

| Result | File |
|---|---|
| Final policy table | `final_result/system_comparison_summary/final_policy_table.csv` |
| TVQ+ vs random | `final_result/system_comparison_summary/tvq_vs_random_final.csv` |
| Curve summaries | `final_result/system_comparison_summary/combined_curve_summary.csv` |
| Duffing demo summary | `paper_results_demo/active_sindy_tvq_summary.csv` |
| Duffing recovered equations | `paper_results_demo/active_sindy_tvq_equations.txt` |
| Lean verification | `final_result/lean_verification.csv` |
| Verification summary | `final_result/verification_summary.csv` |
| NASA comparison | `nasa_compare_fd001/comparison_summary.csv` |
| MNIST comparison | `minor_ai_compare_mnist/comparison_summary.csv` |

## B. Reproduction Commands

The following commands reflect the workspace conventions.

### Duffing Demo

```powershell
cd C:\adp_lab
.\.venv\Scripts\python.exe active_sindy_tvq_demo.py --output paper_results_demo
```

Key outputs:

```text
paper_results_demo\active_sindy_tvq_summary.csv
paper_results_demo\active_sindy_tvq_results.csv
paper_results_demo\active_sindy_tvq_plot.png
paper_results_demo\active_sindy_tvq_equations.txt
```

### Main Dynamics Benchmark

The earlier three-system run is:

```powershell
.\.venv\Scripts\python.exe run_all_experiments.py --systems duffing lotka lorenz --policies random fisher tvq_plus --seeds 12 --budget 4 --output paper_results_core
```

The final top-tier paper uses the stronger re-aggregated benchmark from `final_result/csv`, covering:

```text
duffing
forcedduffing
coupledduffing
dragprojectile
```

Representative raw files:

```text
final_result\csv\core_raw_results.csv
final_result\csv\forced_duffing_budget8_raw_results.csv
final_result\csv\coupled_duffing_budget6_raw_results.csv
final_result\csv\drag_projectile_noise005_budget2_raw_results.csv
```

The summary report is:

```text
final_result\system_comparison_summary\summary_report.md
```

### Lean Build

```powershell
cd C:\adp_lab\TruthVerifier
lake build
```

Expected recorded status:

```csv
item,value
command,lake build
workdir,C:\adp_lab\TruthVerifier
status,success
message,Build completed successfully.
```

### NASA C-MAPSS

```powershell
cd C:\adp_lab
.\.venv\Scripts\python.exe compare_nasa_tvq_sindy.py --seeds 5 --rounds 6 --output nasa_compare_fd001
```

Settings:

```text
subset: FD001
seeds: 0..4
initial windows: 32
rounds: 6
query size per round: 32
final verified windows: 224
window size: 30
stride: 5
latent dim: 3
candidate cap: 5000
score pool size: 1500
```

### MNIST Minor AI

```powershell
cd C:\adp_lab
.\.venv\Scripts\python.exe compare_minor_ai_models.py --dataset mnist --download --rounds 6 --initial-per-class 10 --query-size 128 --epochs-per-round 10 --cnn-epochs 5 --cnn-same-label-budget --batch-size 256 --output minor_ai_compare_mnist --device auto --amp
```

## C. Main Claims and Evidence Status

| Claim | Evidence status |
|---|---|
| Verifier-only knowledge admission preserves soundness under a sound verifier | Formally checked in Lean 4 |
| TVQ+ can be implemented as an executable closed-loop active SINDy system | Supported by Python pipeline and generated artifacts |
| TVQ+ improves median NRMSE over random in the final four-system benchmark | Supported in all four final systems |
| TVQ+ improves exact support recovery over random on harder systems | Supported for forced Duffing, coupled forced Duffing, and noisy drag projectile |
| TVQ+ strictly dominates Fisher | Not supported; Fisher is competitive and sometimes better on one metric |
| RUL-aware TVQ beats random on C-MAPSS FD001 | Not supported |
| TVQ active labeling beats random on MNIST at equal active label budget | Supported in one comparison, but not central to scientific law discovery |

Recommended wording:

```text
TVQ+ improves random querying in the implemented sparse-dynamics benchmarks and
provides a verifier-grounded architecture for AI-assisted scientific discovery.
It does not yet establish universal dominance over all active-learning baselines
or over random coverage in downstream prognostics tasks.
```

## D. Detailed Dynamics Results

### D.1 TVQ+ Final Performance

| System | Noise | Budget | Seeds | Median NRMSE | Support | F1 | Coeff Err | Terms | True Terms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Duffing oscillator | 0.0100 | 4 | 12 | 0.00283 | 1.0000 | 1.0000 | 0.00413 | 4.0000 | 4 |
| Forced Duffing | 0.0100 | 8 | 12 | 0.00101 | 0.7500 | 0.9559 | 0.0505 | 7.7500 | 7 |
| Coupled Forced Duffing | 0.0100 | 6 | 12 | 0.00136 | 1.0000 | 1.0000 | 0.00194 | 14.0000 | 14 |
| Quadratic Drag Projectile | 0.0500 | 2 | 12 | 0.000806 | 1.0000 | 1.0000 | 0.000431 | 5.0000 | 5 |

### D.2 Final Performance by Policy

| System | Policy | Noise | Budget | Seeds | Median NRMSE | Support | F1 | Coeff Err | Terms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Duffing oscillator | Random | 0.01 | 4 | 12 | 0.00965 | 1.0000 | 1.0000 | 0.0222 | 4.0000 |
| Duffing oscillator | Fisher | 0.01 | 4 | 12 | 0.00308 | 1.0000 | 1.0000 | 0.00534 | 4.0000 |
| Duffing oscillator | TVQ+ | 0.01 | 4 | 12 | 0.00283 | 1.0000 | 1.0000 | 0.00413 | 4.0000 |
| Forced Duffing | Random | 0.01 | 8 | 12 | 0.00223 | 0.2500 | 0.8471 | 0.0979 | 9.7500 |
| Forced Duffing | Fisher | 0.01 | 8 | 12 | 0.00109 | 0.6667 | 0.9455 | 0.0558 | 7.9167 |
| Forced Duffing | TVQ+ | 0.01 | 8 | 12 | 0.00101 | 0.7500 | 0.9559 | 0.0505 | 7.7500 |
| Coupled Forced Duffing | Random | 0.01 | 6 | 12 | 0.00287 | 0.7500 | 0.9674 | 0.1284 | 14.6667 |
| Coupled Forced Duffing | Fisher | 0.01 | 6 | 12 | 0.00157 | 1.0000 | 1.0000 | 0.00201 | 14.0000 |
| Coupled Forced Duffing | TVQ+ | 0.01 | 6 | 12 | 0.00136 | 1.0000 | 1.0000 | 0.00194 | 14.0000 |
| Quadratic Drag Projectile | Random | 0.05 | 2 | 12 | 1.0976 | 0.3333 | 0.7605 | 0.0530 | 6.5000 |
| Quadratic Drag Projectile | Fisher | 0.05 | 2 | 12 | 0.000664 | 0.8333 | 0.9322 | 0.3248 | 5.5833 |
| Quadratic Drag Projectile | TVQ+ | 0.05 | 2 | 12 | 0.000806 | 1.0000 | 1.0000 | 0.000431 | 5.0000 |

### D.3 Interpretation by System

Duffing oscillator:

```text
The primary mechanism test. TVQ+ and Fisher quickly select high-amplitude
queries that expose the cubic term. Random catches up by final budget, but is
less label-efficient in early rounds.
```

Forced Duffing:

```text
The strongest support-recovery comparison against random. TVQ+ reaches 75.0%
exact support, Fisher 66.7%, and random 25.0%.
```

Coupled forced Duffing:

```text
A higher-dimensional sparse-law recovery test. TVQ+ and Fisher both recover
exact support in all seeds by final budget. TVQ+ has slightly lower median
NRMSE and coefficient error.
```

Quadratic drag projectile:

```text
The clearest symbolic recovery result. Fisher has slightly lower median NRMSE,
but TVQ+ recovers exact support in every seed and has much lower coefficient
error.
```

## E. Lean Theorem Inventory

### E.1 `TruthVerifier/Basic.lean`

Core definitions:

```lean
def Sound (True : Statement -> Prop) (V : Statement -> Bool) : Prop
def Step (K : Statement -> Prop) (V : Statement -> Bool) (s : Statement) : Statement -> Prop
def MultiStep (K : Statement -> Prop) (V : Statement -> Bool) : List Statement -> Statement -> Prop
```

Main theorems:

```lean
theorem step_sound
theorem multi_step_sound
theorem step_monotone
theorem multi_step_monotone
theorem accepted_enters_knowledge
```

Interpretation:

```text
If the initial knowledge state is true and the verifier only accepts true
statements, then one or many verifier-gated updates preserve truth.
```

### E.2 `TruthVerifier/Convergence.lean`

Core definitions:

```lean
def Consistent
def FilterStep
def MultiFilter
```

Main theorems:

```lean
theorem filter_step_subset
theorem filter_step_length_le
theorem multi_filter_length_le
theorem convergence_in_finite_steps
```

Interpretation:

```text
Filtering a finite hypothesis list by verified observations can remove
hypotheses but cannot create new ones.
```

### E.3 `TruthVerifier/TVQ.lean`

Main theorems:

```lean
theorem epig_nonneg
theorem tvq_preserves_soundness
theorem any_strategy_preserves_soundness
```

Interpretation:

```text
Soundness is orthogonal to the query policy. TVQ can choose the next query,
but only verifier-gated update determines whether a statement enters knowledge.
```

## F. C-MAPSS Companion Details

The NASA experiment should not be framed as a main positive result. It is best framed as a diagnostic stress test.

### F.1 Model

The offline verifier receives a query:

```text
q = (unit id, cycle window)
```

and returns:

```text
accepted/rejected status
latent health-state trajectory z(t)
numerical derivative dz/dt
capped RUL target at the window endpoint
unit and cycle metadata
```

The learner:

```text
1. normalizes sensors using training-set statistics,
2. maps them to a 3-dimensional PCA latent health state,
3. fits sparse latent SINDy dynamics,
4. builds RUL features from the latent state, SINDy derivative, residual, and MDL,
5. trains a ridge RUL regressor.
```

### F.2 Result

| Policy | Mean RMSE | Std RMSE | Mean MAE | Std MAE | Mean NASA score | Seeds |
|---|---:|---:|---:|---:|---:|---:|
| Random | 17.017 | 0.205 | 13.855 | 0.108 | 490.870 | 5 |
| TVQ-SINDy-RUL | 17.943 | 0.645 | 14.804 | 0.613 | 524.410 | 5 |
| Disagreement | 19.347 | 0.622 | 16.051 | 0.799 | 722.266 | 5 |
| TVQ-SINDy | 19.626 | 0.808 | 16.485 | 0.801 | 637.569 | 5 |
| Fisher | 20.872 | 0.411 | 17.754 | 0.275 | 651.666 | 5 |

### F.3 Correct Interpretation

Good:

```text
RUL-aware TVQ improves over the earlier SINDy-centric acquisition.
```

Good:

```text
The result shows that sparse-dynamics information gain and downstream
prognostic utility can diverge.
```

Do not claim:

```text
TVQ beats random on C-MAPSS FD001.
```

## G. MNIST Active Labeling Details

The minor AI experiment maps the TVQ architecture to active label acquisition:

```text
question q: unlabeled image
verifier V(q): dataset label
knowledge state D_t: verified labeled subset
model: small CNN/MLP classifier
TVQ score: entropy + BALD + class balance + diversity - cost
```

Result:

| Model | Best test acc | Final test acc | Labels |
|---|---:|---:|---:|
| TVQ active | 0.8900 | 0.8900 | 868 |
| Random active | 0.8689 | 0.8689 | 868 |
| CNN full | 0.9793 | 0.9793 | 60000 |
| CNN same label budget | 0.9361 | 0.9274 | 868 |

Correct interpretation:

```text
This is an auxiliary active-learning sanity check, not evidence for sparse
scientific equation discovery.
```

## H. Submission Positioning

### H.1 Best Venue Framing

For a top-tier ML submission, position the work as:

```text
Verifier-grounded active scientific discovery with sparse-law recovery.
```

The strongest venues would expect:

```text
1. clearer benchmark scale,
2. stronger ablations,
3. comparison against modern active learning and active experimental-design baselines,
4. uncertainty intervals and paired tests,
5. public artifact packaging.
```

### H.2 What to Emphasize

Emphasize:

```text
1. AI as question selector, not truth oracle.
2. External verifier as the grounding mechanism.
3. TVQ+ as target-predictive active experimental design for sparse law discovery.
4. Lean-checked soundness invariant.
5. Honest boundary tests.
```

### H.3 What to Avoid

Avoid:

```text
1. Claiming TVQ is universally optimal.
2. Claiming Lean proves empirical equation discovery.
3. Claiming NASA RUL success over random.
4. Treating MNIST as core scientific discovery evidence.
5. Overstating statistical significance beyond the available seeds.
```

## I. Next Experiments Most Likely to Improve Acceptance Odds

1. Increase seeds from 12 to at least 30 for the four-system benchmark.

2. Add ablations:

```text
TVQ+ without EPIG
TVQ+ without support gain
TVQ+ without MDL
TVQ+ without verifier risk
Fisher + support only
EPIG only
```

3. Add harder systems:

```text
Van der Pol with hidden nonlinear damping
Lorenz with deliberately low-excitation initial data
Noisy control-affine systems
Partially observed dynamics
```

4. Add derivative-noise stress tests:

```text
sigma in {0.00, 0.01, 0.03, 0.05, 0.10}
finite-difference vs oracle derivative
smoothed derivative estimation
```

5. For C-MAPSS, replace PCA plus ridge with:

```text
sequence autoencoder latent state
calibrated probabilistic RUL head
batch diversity through distribution matching
FD001, FD002, FD003, FD004 separate reporting
```

## J. Paper Figure Plan

Use the already generated plots:

| Figure | File | Main message |
|---|---|---|
| Fig. 1 | `final_result/system_comparison_summary/median_nrmse_curves.png` | TVQ+ and Fisher reduce rollout error faster than random on key systems |
| Fig. 2 | `final_result/system_comparison_summary/support_recovery_curves.png` | TVQ+ improves exact support recovery on harder systems |
| Fig. 3 | `final_result/system_comparison_summary/tvq_final_bars.png` | Compact final TVQ+ performance across systems |
| Fig. 4 | `paper_results_demo/active_sindy_tvq_plot.png` | Duffing mechanism demo |
| Fig. 5 | `nasa_compare_fd001/comparison_final_rmse.png` | Boundary result: random remains strongest on C-MAPSS |
| Fig. 6 | `minor_ai_compare_mnist/comparison_summary.png` | Auxiliary active-labeling sanity check |

## K. Final One-Paragraph Pitch

This work proposes a verifier-grounded architecture for AI-assisted scientific discovery: the model does not assert truth, but selects experiments whose verified answers discriminate candidate laws. The concrete instantiation, Active-SINDy-TVQ, uses target-predictive Fisher EPIG, support discrimination, MDL compression, and verifier-risk penalties to choose sparse-dynamics experiments. A Lean 4 formalization checks the soundness invariant of verifier-only knowledge admission. Across four nonlinear dynamics benchmarks, TVQ+ improves median rollout error over random querying and substantially improves support recovery on harder systems, while boundary results on C-MAPSS show that target alignment remains essential. The resulting story is both ambitious and sober: reliable AI science should be built around verified questions, not unverified answers.
