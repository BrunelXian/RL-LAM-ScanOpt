# RL-LAM-ScanOpt

**Scan planning in laser additive manufacturing, from learning the next track to explaining the cooled shape**

[English](README.md) · [简体中文](README.zh-CN.md) · [Research index](docs/RESEARCH_INDEX.md) · [Methods and source register](docs/METHOD_LINEAGE.md)

<a name="findings"></a>

## Key Research Findings

### Part I · Engineering Intelligence

#### 1. A two-level search connects reinforcement learning to an FEA teacher

Policies and engineering rules can propose many complete scan orders cheaply. Abaqus runs finite element analysis (FEA) on a selected batch through final cooling. Its displacement, plastic strain and tensile metrics supply labels for the next round of screening. In the variable-N study, ranks within each track count also supplied targets for a surrogate that scored completed PPO episodes. This division of work took the search from fixed N32 to native 12-, 16-, 24- and 40-track models. [Teacher-derived reward targets](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/stage3_ppo_rl_lam_fea_addendum_v01/src/surrogate_reward_targets.py) · [How the two levels interact](#bilevel)

#### 2. Learning-assisted search found an N32 order with less than half the odd–even displacement range

The search progressed from imitating engineering choices to generating and screening new combinations against teacher labels. The best N32 candidate, RLU2M_A28_V01, grouped odd and even tracks but doubled back within a group (23 → 29 → 27 → 25 → 31). Its final vertical displacement range in the reference region was **47.09 µm**. Odd–even interlacing, the strongest measured engineering rule, reached **99.72 µm**. These were the best FEA results among 234 GNN/RL-family candidates and nine labelled engineering baselines, respectively. [Fixed-N teacher comparison](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/426d75547c6cd3e5550e2d9d7511c6e9f7bd8854/docs/stage2/STAGE2_KEY_RESULTS_TABLE.csv) · [Archived N32 orders](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_run_78_final_evidence_freeze_package/FROZEN_stage3_combined552_plus_N32_teacher_dataset.csv)

#### 3. An agent team used counterexamples to choose the next FEA experiment

In AgentHub, Mechanism framed hypotheses, CAE prepared controlled scan changes and ODB independently examined the fields. Human researchers set the budget and authorised solves. In three local swaps the first changed event shifted the strain projection in the expected negative direction, yet the final bow grew in magnitude. The team changed the question: how well could the *final* plastic field explain bow across four different starting patterns? [Observations that changed the investigation](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/agentic-research/HYPOTHESIS_REVISION.md)

### Part II · LAM Scientific Findings

#### 4. Changing scan order can reduce both distortion and residual tension

Reordering the tracks changes when each region is reheated. In the N40 raster case, swapping two pairs of tracks (G2_B0 → G2_C12) reduced the full vertical displacement range from **1,446.41 to 1,283.15 µm** and the bottom-edge peak tensile axial stress (S11) from **6.23 to 2.93 MPa** after cooling. Across four backgrounds, 10 of 28 variants lowered both quantities and the bottom-edge tensile-stress integral relative to their own baseline. [Matched engineering results](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run010/all32_engineering_tradeoffs.csv)

#### 5. Designing at two scales by spreading heat globally and tuning local continuity

Raster fixes the order of neighbouring passes, random ordering leaves their timing to chance, and a longest-jump rule favours separation. Method C combined spatial dispersion with a score for recently heated neighbours. It beat raster on five of six matched masks. A later study tested a two-scale design idea intended to limit heat build-up across the plate while keeping some neighbouring passes grouped in time. Across 1,228 archived cases the two scales interacted at some track counts. Longer jumps alone gave no consistent route to low distortion. [Two-scale hypothesis tests](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/mechanism_phenomenology_autonomous_v01/hypothesis_decision_table.csv) · [Method C comparisons](#search)

#### 6. The signed plastic-strain field tracks how scan history changes the cooled shape

In the N40 reference case, reversing time order changed signed bow from +147.81 to +12.04 µm. Mirroring the tracks preserved each value to the reported precision. Weighting final axial plastic strain (PE11) by its position and through-thickness lever arm gives C11. With one known FEA baseline per background, the change in C11 matched the direction of bow change in **28 of 28 perturbations**, with a **3.36 µm mean absolute residual**. Paired swaps revealed non-additive responses, with substantial cancellation across regions and over time. [Case-by-case field-to-bow residuals](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run009/s5_relation_residuals.csv) · [Double-swap interactions](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run010/all8_interaction_summary.csv)

[![Four N40 backgrounds, 28 variants. Changes in bow versus changes in C11 lie close to the unit-slope reference. Either sign of change counts for direction agreement.](assets/research-portal/light/delta-scatter.svg#gh-light-mode-only)](assets/research-portal/light/delta-scatter.svg#gh-light-mode-only)
[![Four N40 backgrounds, 28 variants. Changes in bow versus changes in C11 lie close to the unit-slope reference. Either sign of change counts for direction agreement.](assets/research-portal/dark/delta-scatter.svg#gh-dark-mode-only)](assets/research-portal/dark/delta-scatter.svg#gh-dark-mode-only)

<a name="evolution"></a>

## Research evolution across five stages

The first study changed the policy while keeping its environment cheap. The next changed the evaluator while keeping track geometry fixed. Variable-N tests then changed the geometry too. Each transition changed what counted as evidence. An episode, a teacher job, a comparison at matched N and a controlled field perturbation are four different units in this history.

[![Two parallel histories, from a thermal proxy to a field-based mechanism study, and from conventional search to hypothesis review with human-authorised solves.](assets/research-portal/light/research-evolution.svg#gh-light-mode-only)](assets/research-portal/light/research-evolution.svg#gh-light-mode-only)
[![Two parallel histories, from a thermal proxy to a field-based mechanism study, and from conventional search to hypothesis review with human-authorised solves.](assets/research-portal/dark/research-evolution.svg#gh-dark-mode-only)](assets/research-portal/dark/research-evolution.svg#gh-dark-mode-only)

| Stage and entry point | Scientific question and turning point | How the work was conducted |
|---|---|---|
| [1 · Early exploration](docs/history/LEGACY_MAIN_README.md) | A decaying thermal-memory proxy made a track-order search affordable. Coverage and completion dominated early reward audits. This motivated a two-level proxy–FEA design. | Stripe environment, rules and early PPO prototypes. Stage 1 provides historical context. |
| [2 · Fixed N](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/stage2/fixed-n-optimisation) | Which 32-track orders survive an independent displacement and plastic-strain check? Strong odd–even baselines and failed mask transfers changed the acceptance criteria. | Engineering rules, Method C, surrogate screening, GNN/RL proposals and ODB extraction. |
| [3 · Variable N](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/stage3/variable-n-optimisation-and-rl) | Would search and policy generation still work when the teacher geometry and track count changed? N-specific calibration guided search; PPO added evaluated permutations. | Active learning, graph representations, next-track imitation, masked actions and teacher-guided refinement. |
| [4 · Physical modelling](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/stage4/physical-modelling-and-diagnostics) | Can deposition and activation replace prescribed heating in existing material? The full activation sequence failed. Support and numerical controls became questions in their own right. | Single-drop trials, four controlled solver interventions and an independent paired boundary-condition study. |
| [5 · Scientific discovery](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/stage5/agentic-scientific-discovery) | Reversal, reflection and local perturbations linked signed plastic fields to shape. In G3_C34 the bow interaction was much larger during scanning than after cooling. | Historical evidence, frozen hypotheses, staged release of outcomes and independent CAE/ODB review; physical experiments remain ahead. |

[Key findings](#findings) · [Question](#question) · [History](#evolution) · [RL environment](#environment) · [Reward diagnostics](#reward) · [Two-level search](#bilevel) · [Building teacher labels](#teacher) · [Fixed N](#search) · [Variable N and PPO](#learning) · [Model reliability](#fea) · [Mechanisms](#discoveries) · [Equations and residuals](#model) · [History dependence](#history) · [Engineering metrics](#trade) · [AgentHub](#agents) · [Contributions and reproduction](#contributions) · [Data](#evidence) · [Citation](#navigation) · [Experiments](#experiments)

<a name="question"></a>

## Research overview and scientific questions

A laser visits the same set of tracks once each. A controller can learn to cover them all. Can it also choose a sequence that leaves the cooled workpiece flat? This project began with that engineering question. At first the controller saw a small thermal-memory map and received a reward after every action. When legal, high-scoring paths still concentrated heat, the team had to investigate the evaluator as carefully as the policy.

The work therefore has two connected questions. **Which permutations merit an expensive solve?** Engineering rules, learned scorers and policies proposed answers, first at fixed N and then across four native track counts. **What remains of a permutation in the material after cooling?** Failed material-activation runs and sensitivity to time increments narrowed the models in which that question could be examined. Controlled reversals, reflections and local swaps finally connected the computed axial plastic-strain field to signed bow. Physical validation is still open.

Hold the track locations, material, geometry, supports and heating schedule fixed. Choose the order in which heat visits the tracks. An order is a permutation, with each track visited once. The number of candidates grows factorially.

$$
\pi=(a_1,\ldots,a_N),\qquad \lbrace a_1,\ldots,a_N\rbrace=\lbrace 0,\ldots,N-1\rbrace,\qquad |\Omega_N|=N!,\qquad 32!\simeq2.63\times10^{35}.
$$

1. Which engineering rules or learned generators yield low distortion when a thermo-mechanical finite-element (FE) solver evaluates the candidate? A cheap evaluator can screen a shortlist. Only the teacher calculation supplies that candidate’s numerical label.
2. Can an order descriptor retain enough information about which regions are hot, restrained or already plastically deformed when the next track is heated? Reversal and mirror tests separate features that lose the arrow of time from those that retain it.
3. Can a signed, spatially weighted field explain the direction and magnitude of a shape change within the same numerical background? How does a second local change depend on the first, and which of these effects could a specimen test resolve?

[![Schematic of the same tracks visited in different orders and the feedback from FEA teacher labels to surrogate selection.](assets/research-portal/light/order-and-teacher.svg#gh-light-mode-only)](assets/research-portal/light/order-and-teacher.svg#gh-light-mode-only)
[![Schematic of the same tracks visited in different orders and the feedback from FEA teacher labels to surrogate selection.](assets/research-portal/dark/order-and-teacher.svg#gh-dark-mode-only)](assets/research-portal/dark/order-and-teacher.svg#gh-dark-mode-only)

*Schematic. Changing order can change local preheat, subsequent plastic flow and stress redistribution. The resulting temperature, stress and strain histories vary together.* [FE assumptions](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/FEA_METHODS.md)

<a name="environment"></a>

## The first RL problem: choosing a useful unit of action

The original plan proposed a constrained deposition domain, a cheap stress-risk proxy and comparisons with raster, random and greedy policies. Reinforcement learning was attractive because choosing one location changes the state in which the next decision is made. The implementation made that idea observable. A TWI-shaped target was downsampled to a 64 × 64 grid. The policy received three image channels: target, visited material and clipped, normalised heat. Two identical sets of visited cells can carry different heat maps. [Original project plan](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/PROJECT_PLAN.md) · [Prototype work log](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/WORK_SUMMARY.md) · [Stripe environment](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/rl/env_scan.py)

The earliest cell-by-cell formulation gave the agent control at a finer scale than the intended scan operation. The stripe environment grouped contiguous target cells along a vertical line. One discrete action chose an unvisited stripe. Its cells were processed in deterministic order, depositing a Gaussian heat footprint at each cell, mixing with a zero-padded 3 × 3 neighbourhood and retaining a fraction of the heat. One scalar reward followed the whole stripe. The thermal update used a mixing coefficient of 0.08 and retention of 0.96. Its values describe computational memory in grid units. They carry no calibration to degrees, strain or stress. [Stripe environment](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/rl/env_scan.py) · [Thermal update](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/core/thermal.py)

The action mask exposes only admissible, unvisited stripes. Completing coverage or exhausting valid stripes ends the episode. Five invalid choices also end it, and the default step limit is twice the stripe count. The training entry uses MaskablePPO with a convolutional image policy. The training report records 1,792 episodes and full coverage in the reported evaluation. Proxy peak was 0.555 for raster, 0.292 for random, 0.326 for cool-first greedy and 0.512 for PPO. This made full coverage an inadequate test of a thermal planning policy. [Training entry](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/rl/train_maskable_ppo.py) · [Comparison and training snapshot](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/training_results_stripe.md)

[![Illustrated target, visited and thermal channels beside the stripe legality rule. The grid is schematic.](assets/research-methods/light/environment.svg#gh-light-mode-only)](assets/research-methods/light/environment.svg#gh-light-mode-only)
[![Illustrated target, visited and thermal channels beside the stripe legality rule. The grid is schematic.](assets/research-methods/dark/environment.svg#gh-dark-mode-only)](assets/research-methods/dark/environment.svg#gh-dark-mode-only)

<a name="reward"></a>

## What the reward actually taught the early policy

The stripe evaluation snapshot belongs to an earlier revision of the reward. At that commit the environment rewarded cumulative coverage ratio (coefficient 1.0), subtracted whole-map heat variance (0.5) and maximum heat (0.1), and added reciprocal bonuses for small local temperature differences (0.25) and limited hotspot clustering (0.2). An invalid choice had a default penalty of 100. The later reward ledger below paid once for newly covered material in a legal action and exposed separate reheat and travel terms. Reading the two revisions in order explains why the training snapshot and the diagnostic breakdown cannot be assigned the same reward equation. [Stripe snapshot reward](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/79a2dc270d9b7339ece29355239d89b350959b81/rl/env_scan.py) · [First itemised reward implementation](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/080550238dee388647cc734369ad087e085cf309/core/reward.py)

The Stage A reward implementation separates progress from thermal and travel costs. The default terms below apply to the stripe environment. An invalid action takes the invalid branch with a penalty of 5. The support-risk slot contributes zero in this implementation. The reward log retains the terms so the objective can be audited independently of the total return. [Reward implementation](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/core/reward.py) · [Per-term observations](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/assets/models/diagnostics_reward_terms_contribution_summary.csv)

| Term | Default contribution | Quantity sampled on a legal action |
|---|---:|---|
| Coverage / completion | +1 / +8 | Newly covered cells exist in this action / full cover at the end |
| Peak / variance | −0.8 / −1.0 | Post-action maximum and variance over the target heat map |
| Local reheat | −1.2 | Mean pre-action heat in a masked local window at the representative cell |
| Travel | −0.3 | Distance between successive action centres divided by grid diagonal |

Over 20 masked-random rollouts (seeds 100–119), coverage and completion accounted for 68.7% of absolute reward, thermal penalties 25.1% and travel 6.2%. A stripe averaged 15.89 cells (range 4–24). Adding an isolated stripe raised the peak by about 0.4803 with a standard deviation of only 0.0001 across the tested choices. Early-window adjacency was 0.944 for PPO, 0.059 for random and 0.000 for the distance-aware rule. The policy had learned a repeatable local ordering while the peak term provided little discrimination between isolated actions. [Reward audit](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/assets/models/diagnostics_reward_signal_summary.txt) · [Single-stripe test](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/assets/models/diagnostics_stripe_action_impact_summary.txt) · [Clustering test](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/assets/models/diagnostics_policy_clustering_summary.txt)

Reweighting local reheat to 1.44 and travel to 0.45 enlarged the distance-aware versus random return gap from 75.743 to 102.647 in calibration. An action experiment split stripes into six parts or exposed a stripe, start and length choice. In the six-part PPO smoke run full coverage and zero invalid moves coexisted with a reported +0.6% total-reward improvement over random, below the recorded target. A better separation of rules under the revised score had yet to establish a better workpiece. [Weight calibration](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/assets/models/reward_calibration_interpretation.txt) · [Segment test](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/assets/models/variable_segment_diagnostics_summary.txt) · [Six-part policy evaluation](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/assets/models/ppo_smoke_segment6_verdict.txt)

In the directional-primitive test, the mean number of affected cells fell from 2.67 to 1.91, but the thermal share was 0.227 versus 0.261 for fixed-six segments. Localising the action had made the geometric move smaller without recovering the intended reward signal. [Directional-action comparison](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/assets/models/directional_primitive_action_verdict.txt)

The next diagnostic asked whether a selector could distinguish candidate next moves before more training. The April 22 record describes three state planes, four candidate previews and four score planes (11 channels). The preview score minimum agreed with the globally coolest selector in 0.525 of comparisons and the mean score margin 0.0292, with the tenth percentile at zero. Completing each candidate prefix by rollout gave a median best–second gap of 0.214 and cross-restart pairwise consistency of 0.556. Median gaps shrank from 0.751 early to 0.215 in the middle and 0.036 late. The team paused selector training. These statistics survive in the contemporary report. The per-candidate ranking exports and full preview implementation could not be independently recovered in this review. [April 22 diagnostic record](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/TODAY_SUMMARY_2026-04-22.md)

[![20 random masked rollouts: 68.7% progress, 25.1% thermal and 6.2% travel in absolute reward. The later terminal reward is identified separately.](assets/research-methods/light/reward.svg#gh-light-mode-only)](assets/research-methods/light/reward.svg#gh-light-mode-only)
[![20 random masked rollouts: 68.7% progress, 25.1% thermal and 6.2% travel in absolute reward. The later terminal reward is identified separately.](assets/research-methods/dark/reward.svg#gh-dark-mode-only)](assets/research-methods/dark/reward.svg#gh-dark-mode-only)

<a name="bilevel"></a>

## A two-level search budget and a proposed teacher reward

The proxy could afford thousands of transitions, while a thermo-mechanical solve had to follow heating and cooling through an entire sequence. The LDED adapter made their interface a complete permutation plus geometry and process metadata. Its N32 export described a 100 × 40 mm working plane, a 96 × 36 mm footprint, 3 mm track pitch and 36 mm tracks. At nominal 10 mm/s a traversal takes 3.6 s. These exchange-file settings belong to this adapter. The N40 teacher below has a different geometry and schedule. [Adapter specification](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/docs/lded_fea_teacher_pipeline.md)

The first 46-entry export reserved budget for 7 engineering anchors, 10 proxy-best, 5 proxy-worst, 8 ambiguous, 8 diverse-random and 8 locally perturbed orders. Peak proxy heat was 1.0 and final variance about 0.054540 across this export. Anchors and ambiguous pairs made it possible to discover where the cheap ranking failed. Exporting an order reserved a comparison; solver completion and extraction later determined whether it had a label. The outer loop returned physical measurements to calibrate a screening model for the next batch. [Export composition](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/assets/fea_teacher_pool_lded_32track/fea_teacher_pool_summary.txt) · [Adapter specification](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/docs/lded_fea_teacher_pipeline.md)

A subsequent masked-teacher **design document** proposed dense travel and recent-track thermal penalties during an episode, followed by a terminal score relative to a baseline evaluated on the same mask. It proposed normalized U3, plastic area above PEEQ 0.002, residual Mises and preheat variance. Reusing a baseline requires matching the active domain and solver configuration. U3 is the component named in that proposal. The later two-dimensional production labels use U2, and the implemented Stage 3 PPO environment has zero reward on legal intermediate steps. [Masked reward proposal](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/docs/stage2_reward_design_masked_teacher.md)

[![Inner permutation screening and sparse teacher evaluation, with the six strata in the first 46-entry export.](assets/research-methods/light/bilevel.svg#gh-light-mode-only)](assets/research-methods/light/bilevel.svg#gh-light-mode-only)
[![Inner permutation screening and sparse teacher evaluation, with the six strata in the first 46-entry export.](assets/research-methods/dark/bilevel.svg#gh-dark-mode-only)](assets/research-methods/dark/bilevel.svg#gh-dark-mode-only)

<a name="teacher"></a>

## How a permutation became an Abaqus teacher label

Four pieces had to agree: case identity, model, load history and metric definition. In the native variable-N series each track count started from its own sanity CAE and journal. The generator validated the order against the available regions and assigned the physical track named by the permutation to the heating event at that time. The geometry changed with N. The 12-, 16-, 24- and 40-track strips measured 28, 36, 52 and 84 mm along their length, all 3 mm deep. They had respectively 336, 432, 624 and 1,008 CPE4T elements. An order transferred to a different N therefore faces a different teacher. [Native case generator](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/scripts/stage3/generate_probe60_from_sanity_base_nogui.py) · [Model and supports](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/FEA_METHODS.md)

For the documented N40 pilot/RES0 case, a pre-partitioned SS316L plane-strain strip carried temperature-dependent material properties. The input prescribed heat in the selected volume for 0.2 s, cooled between tracks for 3.4 s and ended with 1,200 s cooling. The supports and thermal boundary act during the full schedule. Keep the emitted input, support sets and job identity with the order. Check the completion record and expected final cooling output before reading the ODB. Extract nodal U2 and stress/plasticity outputs at the specified locations and frame, retain their field units and save the raw metrics separately from any ranking score. The detailed model section gives the actual supports, mesh, fields and reliability checks for this configuration. [ODB validation record](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/docs/stage3/runs/run_08_variable_n_probe60_odb_teacher_validation/RUN_08_VARIABLE_N_PROBE60_ODB_TEACHER_VALIDATION_REPORT.md) · [Model and supports](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/FEA_METHODS.md) · [Model and reliability](#fea)

A production N32 multilag job shows the acceptance rule in practice. It finished all 32 scan steps and failed at the start of final cooling. Restart output had been disabled, so the run could supply neither a restart from the last scan nor the requested cooled displacement label. A revised deck introduced a 10 s cooling transition. Its production note records a passed data check and a formal start. A completed final frame would still be required to rank that revision. [Original job and restart notes](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/eca63f11c88a533d61e50b40e8da400d90fe5e40/docs/abaqus_teacher_production_run_notes.md)

[![Schematic track-to-event map for permutation (2,0,1), followed by solver completion, final-frame identity and field extraction.](assets/research-methods/light/teacher.svg#gh-light-mode-only)](assets/research-methods/light/teacher.svg#gh-light-mode-only)
[![Schematic track-to-event map for permutation (2,0,1), followed by solver completion, final-frame identity and field extraction.](assets/research-methods/dark/teacher.svg#gh-dark-mode-only)](assets/research-methods/dark/teacher.svg#gh-dark-mode-only)

<a name="search"></a>

## Fixed N: learning which physical outcome to rank

### How engineering rules became training and validation controls

At fixed N32 a generator's output could always be compared with the same physical tracks in another order. Raster visits neighbours, odd–even interlaces two passes, center-out and edge-in exchange the order of central and boundary heating, and maximin picks a distant track. Method C scored the remaining legal moves by separation, recent hot neighbours and spatial dispersion. The team sent comparisons against these rules to the teacher, including cases where a candidate and its control shared exactly the same active mask. The order obtained by filtering an existing permutation can differ from rerunning a rule on the remaining tracks. [Stage 2 freeze](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/426d75547c6cd3e5550e2d9d7511c6e9f7bd8854/docs/stage2/STAGE2_FINAL_SUMMARY.md) · [Frozen results](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/426d75547c6cd3e5550e2d9d7511c6e9f7bd8854/docs/stage2/STAGE2_KEY_RESULTS_TABLE.csv)

Changing the evaluator changed the apparent winner. Adding a preheat checkpoint to the final-field objective changed the best of the same 48 orders from mc_extra_001 to mc_extra_016. Method C supplied 10 of the first top ten and 9 of the revised top ten. In a learned search, a pairwise ranker compared completed orders, while step imitation learned a next move from an expert prefix. Once the policy supplied its own prefix, an early wrong move also changed its subsequent inputs. Run32's shortlist of 20 produced a surrogate-to-teacher score Spearman of only 0.0301. The team returned to the field definition before trusting another ranking. [Archived implementation and case provenance](docs/METHOD_LINEAGE.md) · [Stage 2 freeze](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/426d75547c6cd3e5550e2d9d7511c6e9f7bd8854/docs/stage2/STAGE2_FINAL_SUMMARY.md)

In the archived Stage 2 Run44 implementation, mean-pooled GCN and GraphSAGE variants regressed teacher components using mean squared error. The pairwise GraphSAGE variant learned logits for the preferred member of a pair. This supplies a way to screen completed proposals. Next-move imitation and later PPO have different inputs and training targets. [Run21 and Run44 source identities](docs/METHOD_LINEAGE.md)

Run59a identified a mixed displacement label. The old predicted-U score had Spearman −0.4121 against pure U2; retraining on corrected U2 gave 0.9286 in the historical validation. Those correlations describe two specific label audits. After further proposal and teacher evaluation, Run63's RLU2M_A28_V01 reached 47.092337 µm. The displacement, plasticity and tensile criteria used to interpret that result are given below. [Frozen results](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/426d75547c6cd3e5550e2d9d7511c6e9f7bd8854/docs/stage2/STAGE2_KEY_RESULTS_TABLE.csv) · [Case and label lineage](docs/METHOD_LINEAGE.md)

### What the Stage 2 teacher actually ranked

For a complete N32 order the teacher applied the prescribed heat sequence, checked solver completion and read the final cooling frame. Early mixed-displacement scores included displacement magnitude. A label audit identified the in-plane vertical component U2. The corrected **pure U2** is max minus min of nodal U2 in the reference region $x\geq 0.004$ m. PEEQ P99 served as a plasticity guard. SurfaceT was a secondary, dimensionless top-band tensile metric built from a normalized tensile principal-stress percentile and an exceedance fraction. Changing the metric can change the winning order. [Stage 2 freeze](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/426d75547c6cd3e5550e2d9d7511c6e9f7bd8854/docs/stage2/STAGE2_FINAL_SUMMARY.md)

| N32 order or family | Observed pure U2 (µm) |
|---|---:|
| Raster, left → right | 985.8571 |
| Odd–even interlaced | 99.7175 |
| Center-out | 1135.5641 |
| Edge-in | 1011.5247 |
| Greedy maximin | 148.75257 |
| RLU2M_A28_V01 | 47.092337 |

Method C proposed legal next tracks using spatial separation and recent-neighbour information. A surrogate screened larger pools; graph and policy methods supplied additional permutations. On six matched masks Method C beat raster five times and beat the strongest deterministic comparison zero times. In the full-32 comparison **9 engineering baselines and 234 GNN/RL-family candidates** carried comparable labels. Their observed minima differ by 52.8% relative to odd–even. Unequal pool sizes preclude an equal-budget algorithm comparison. On 40 masked cases the full-32 displacement guard (78.362 µm) admitted 0/40; the PEEQ guard admitted 28/40, leaving 0/40 jointly feasible. [Frozen quantitative record](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/426d75547c6cd3e5550e2d9d7511c6e9f7bd8854/docs/stage2/STAGE2_KEY_RESULTS_TABLE.csv) · [Per-order N32 legacy rows](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_run_78_final_evidence_freeze_package/FROZEN_stage3_combined552_plus_N32_teacher_dataset.csv)

[![Stage 2 observed final displacement ranges under the corrected N32 metric; odd–even is a strong engineering control and the compared families have unequal budgets.](assets/research-portal/light/fixed-n-comparison.svg#gh-light-mode-only)](assets/research-portal/light/fixed-n-comparison.svg#gh-light-mode-only)
[![Stage 2 observed final displacement ranges under the corrected N32 metric; odd–even is a strong engineering control and the compared families have unequal budgets.](assets/research-portal/dark/fixed-n-comparison.svg#gh-dark-mode-only)](assets/research-portal/dark/fixed-n-comparison.svg#gh-dark-mode-only)

<a name="learning"></a>

## Variable N: learning a score, imitating a choice and training a policy

Moving beyond N32 changed both the input size and the physical labels. Probe60 allocated 15 teacher orders to each of four native N values. A supervised surrogate consumed a complete order, N and sequence descriptors such as jump distances. Its target was derived from measured labels. Leave-one-N-out fits tested ranking on a track count omitted from fitting; top-k overlap tested whether the shortlist recovered the head of that finite evaluation pool. These measure different things. The active-learning loop then split each teacher budget across high predicted quality, disagreement, novel structures and calibration controls. New labels changed the next model and the searchable pool. [Probe60 validation](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/docs/stage3/runs/run_11_variable_n_surrogate_reward_model_validation/RUN_11_VARIABLE_N_SURROGATE_REWARD_MODEL_VALIDATION_REPORT.md) · [Teacher-budget design](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/docs/stage3/runs/run_23_combined108_active_learning_coverage_calibration_design/RUN_23_COMBINED108_ACTIVE_LEARNING_COVERAGE_CALIBRATION_DESIGN_REPORT.md)

The Run06b “graph pointer” probe used heuristic selection and recorded training_performed=false. Run26 actually trained two different models on combined108. Its GNN encoded each track with nine node features including position and visit time, passed messages along the spatial line for three layers, mean-pooled the nodes and appended ten global order features to regress a scalar reward with Adam and smooth L1 loss. Its leave-one-N-out macro Spearman was 0.8165, with mean top-five overlap 2.0. On combined172, Run29 reported 0.8451 for ExtraTrees and 0.7445 for the GNN under that comparison. Graph structure helped represent the order but did not guarantee better screening. [Heuristic probe](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/src/experiments/run_06b_variable_n_graph_pointer_policy_probe_training.py) · [Run26 training code](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/scripts/stage3/run_26_gnn_graph_pointer_policy_candidate_generation.py) · [Run29 comparison](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/docs/stage3/runs/run_29_combined172_surrogate_gnn_hybrid_policy_update_and_candidate_generation/RUN_29_COMBINED172_SURROGATE_GNN_HYBRID_POLICY_UPDATE_AND_CANDIDATE_GENERATION_REPORT.md)

“Graph Pointer” is the archive name for the Run26 candidate-generation prototype. Its trained PointerPolicy was a masked imitation baseline. One shared MLP (10 → 64 → 64 → 1, with ReLU after each hidden layer) scored each track using ten features describing its location and the scan so far, including visited status, the previous track and the step index. It had no graph attention or encoder for the full ordered prefix. The separate GNN above scored completed orders. During 30 epochs of behavioural cloning, the observed prefix was supplied by the recorded order, and cross-entropy for the next recorded choice was weighted by 0.25 + 1.75 × the order reward. At generation time the model consumed its own choices. The 64 teacher cases in Run27 came from the earlier Run23/24 shortlist. A legal Run26 sample alone did not receive one of those labels. [Run26 training code](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/scripts/stage3/run_26_gnn_graph_pointer_policy_candidate_generation.py) · [Run27 teacher cohort](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/docs/stage3/runs/run_27_shortlist64_odb_teacher_validation/RUN_27_SHORTLIST64_ODB_TEACHER_VALIDATION_REPORT.md)

[![Comparison of rule-based next-track choice, whole-order regression, prefix-conditioned imitation and terminal-reward policy training.](assets/research-methods/light/algorithms.svg#gh-light-mode-only)](assets/research-methods/light/algorithms.svg#gh-light-mode-only)
[![Comparison of rule-based next-track choice, whole-order regression, prefix-conditioned imitation and terminal-reward policy training.](assets/research-methods/dark/algorithms.svg#gh-dark-mode-only)](assets/research-methods/dark/algorithms.svg#gh-dark-mode-only)

### What MaskablePPO received during training

The v01 environment used a padded observation of 483 scalars: N, step and previous action (normalised), 40 visited flags, 40 legal flags and ten features per track for 40 slots. An action names the next track. The mask prevents repeats and padding choices. An explicitly illegal action terminates with −100. A legal incomplete permutation returns **zero**. At completion a supervised regressor scores the whole sequence and the wrapper applies its configured clipping. Training therefore used many cheap episodes between expensive batches of independently evaluated permutations. At the same N, legal prefixes (0, 1, 2) and (1, 0, 2) give identical policy observations. The terminal scorer still receives the whole order. A policy may lose useful timing information here. The frozen comparison did not isolate that effect as a cause of its performance. [Permutation environment](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/stage3_ppo_rl_lam_fea_addendum_v01/src/ppo_scan_order_env.py) · [Terminal reward wrapper](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/stage3_ppo_rl_lam_fea_addendum_v01/src/ppo_surrogate_env_wrapper.py)

For v01, each teacher metric was mapped to a within-N score, larger for better ranks. The target called reward_lex_u2_peeq_surfacet was the sum of the U2 score plus 0.1 times the PEEQ score and 0.01 times the tensile score. Smaller secondary terms can still change that scalar ordering. Validation by rank correlation selected a HistGradientBoostingRegressor. The training summary records 200,352 cumulative steps and 4,394 logged episodes. Their returns measure the fitted evaluator. A measured U2 requires a separate solver result. [v01 rank targets](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/stage3_ppo_rl_lam_fea_addendum_v01/src/surrogate_reward_targets.py) · [Regressor selection](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_ppo_rl_lam_fea_addendum_v01/surrogate_reward_model/reports/surrogate_reward_model_selection_audit.json) · [Training receipt](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_ppo_rl_lam_fea_addendum_v01/ppo_training/reports/ppo_training_summary.json)

v02 trained targeted fixed-N policies for N24 and N40. v03 separately constructed a lex-rank target with top-k bonuses and a gated reward from within-N percentiles. Its “guard” uses historical percentiles and penalties. A high score does not certify physical admissibility. The three 32-case batches were followed by 224 selected orders from existing policy rollouts; this final expansion reused checkpoints. Stage W ranked the measured cases by the actual ascending tuple (U2, PEEQ, SurfaceT). Thus an action mask, a training preference, an engineering threshold and a final sort each intervene at a different decision. [Fixed-N training](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_ppo_rl_lam_fea_addendum_v02_targeted_N24_N40/ppo_training_v02/v02_ppo_training_summary.json) · [v03 targets and gates](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/stage3_ppo_rl_lam_fea_addendum_v03_lex_primary_N24_N40/scripts/stageP_v03_prepare_teacher_dataset.py) · [Expansion selection](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/stage3_ppo_final_expansion_224_to_320/scripts/stageT_select_final_expansion_224_candidates.py) · [Stage W ranking](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/stage3_ppo_final_pool_320_analysis/scripts/stageW_final_ppo_pool_320_analysis.py)

### What the frozen comparison establishes

Stage 3 rebuilt geometry, regions and heat steps separately for N12, N16, N24 and N40. The native teacher measured final full-model nodal U2 range and maximum PEEQ. Its SurfaceT is a stress proxy from available principal/component stresses over the field, reported after unit conversion; it has no explicit surface filter. Compare ranks within N and metric definition. The **332 legacy N32** records retain Stage 2 provenance and are separate from both pools below.

| N | Native teacher rows | PPO teacher rows | Native minimum U2 (µm) | PPO minimum U2 (µm) |
|---:|---:|---:|---:|---:|
| 12 | 78 | 40 | 22.0100 | 25.1481 |
| 16 | 78 | 40 | 29.2608 | 29.5212 |
| 24 | 190 | 120 | 29.5231 | 94.5350 |
| 40 | 206 | 120 | 45.7793 | 341.3935 |
| **Total** | **552** | **320** | — | — |

Run78 froze the native **combined552**. The later teacher-evaluated PPO addendum supplied 320 rows. Their 872 evaluations represent **862 distinct (N, order) pairs**. Active learning alternated N-specific surrogate ranking, candidate diversification, small teacher batches and retraining. In an early 60-case probe, ExtraTrees with family and handcrafted features for the composite target_reward_mean_all gave a leave-one-N-out macro Spearman of 0.76786 and mean top-five overlap of 3.75. Later calibration on these N values changed what could legitimately be called held out. [Probe60 validation](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_run_11_variable_n_surrogate_reward_model_validation/best_surrogate_configurations.csv) · [Native freeze](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_run_78_final_evidence_freeze_package/FROZEN_stage3_native_combined552_teacher_dataset.csv) · [Joined table with pool identity](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_ppo_final_pool_320_evidence_freeze/frozen_tables/FROZEN_combined552_plus_PPO_final_pool_320_analysis_dataset.csv)

PPO completed the policy-to-teacher chain and set **zero new per-N U2 records** against mature surrogate-assisted search. Of the 320 PPO cases, 106 reached the within-N top quartile on at least one of U2, PEEQ, SurfaceT or the final tuple ranking (each case counted once). Across 10,000 matched-budget draws without replacement within N from the 552 native teacher records, the mean was 163.106. This reference measures standing within the existing library. Uniform sampling of the full permutation space would answer a different question. N32 inference and N64 policy lift remain exploratory outside the native freeze. [Addendum and ranking protocol](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/docs/stage3_ppo_final_pool_320_evidence_freeze/PPO_FINAL_POOL_320_EVIDENCE_FREEZE_REPORT.md) · [Frozen reference counts](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_ppo_final_pool_320_analysis/tables/ppo_final_pool_320_vs_bootstrap_random_reference_global.csv)

[![Evaluated native and PPO pool sizes by track count, paired with their smallest observed U2. The strong native search record survives at each N.](assets/research-portal/light/variable-n-pools.svg#gh-light-mode-only)](assets/research-portal/light/variable-n-pools.svg#gh-light-mode-only)
[![Evaluated native and PPO pool sizes by track count, paired with their smallest observed U2. The strong native search record survives at each N.](assets/research-portal/dark/variable-n-pools.svg#gh-dark-mode-only)](assets/research-portal/dark/variable-n-pools.svg#gh-dark-mode-only)

<a name="fea"></a>

## Could the teacher represent deposition itself?

An optimiser can search only the physics encoded in its teacher. The successful search models heated pre-existing partitions. Building a deposit changes which elements exist, which surfaces exchange heat and how new material is restrained. This raised a separate verification question before any additional candidate ranking could be interpreted.

Stage 4 attempted to add material through ModelChange: preheat the substrate, reactivate drop elements, coheat and cool. A single-drop calculation completed. Scaling to 32 drops introduced evolving free surfaces, constraints and distortion. Four controlled interventions show where each full-sequence attempt stopped.

| Arm | Intervention | Failure step |
|---|---|---:|
| A | Original model | 40 |
| B | ALE | 42 |
| C | Automatic stabilisation | 6 |
| D | ALE + stabilisation | 6 |

ALE postponed the stop by two steps. Stabilisation in these settings brought it forward. The single-drop result establishes a working local calculation; the full 32-drop route still lacked a completed reference solution. This made the earlier pre-partitioned teacher a practical source of comparable fields for the mechanism study. [Four-arm solver record](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/91ef518086cdbea3864b6653285f52b98dcd2d25/Stage-4/CAE/Reports/N32/numerical_stability/run_005/comparison_table.md)

A separate N24 study paired ten identical orders across supports BC-A and BC-C. Full U2 ranges changed by factors of 2.430–5.525 (BC-C/BC-A; rank correlation 0.96364). Bottom-edge ranks correlated at 0.95152 using the raw range and 1.00000 after endpoint-chord alignment. For A10, a raw bottom ratio of 8.42880 became 0.97285 after alignment. A stable shape ranking under this transformation coexists with strong sensitivity of absolute displacements. [Paired N24 responses · S4-006/007](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/N24-BC/s4_n24_boundary_recomputation.csv)

[![Ten N24 bottom-edge displacement-range ratios before and after chord alignment. The ten chord-normal ratios lie close to one; this comparison is specific to the paired supports.](assets/research-portal/light/boundary-alignment.svg#gh-light-mode-only)](assets/research-portal/light/boundary-alignment.svg#gh-light-mode-only)
[![Ten N24 bottom-edge displacement-range ratios before and after chord alignment. The ten chord-normal ratios lie close to one; this comparison is specific to the paired supports.](assets/research-portal/dark/boundary-alignment.svg#gh-dark-mode-only)](assets/research-portal/dark/boundary-alignment.svg#gh-dark-mode-only)

[![Schematic of the supported 84 by 3 mm pre-partitioned N40 section; heat visits one region at a time while the left and right endpoints carry different restraints.](assets/research-portal/light/teacher-section.svg#gh-light-mode-only)](assets/research-portal/light/teacher-section.svg#gh-light-mode-only)
[![Schematic of the supported 84 by 3 mm pre-partitioned N40 section; heat visits one region at a time while the left and right endpoints carry different restraints.](assets/research-portal/dark/teacher-section.svg#gh-dark-mode-only)](assets/research-portal/dark/teacher-section.svg#gh-dark-mode-only)

**The N40 pilot/RES0 model used for Run009.** Abaqus 2024; 2D plane strain; SS316L; 1,183 nodes and 1,008 coupled CPE4T elements. Four native integration points per element give 4,032 field samples. The 169 bottom nodes define the shape measurement. In G1_B0, left node 127 fixes U1 and U2; right node 3 fixes U2 and permits axial motion. The meshed plate exists before heating. The deck prescribes volumetric BF $8\times10^{10}$ in input units for 0.2 s per track, then 3.4 s cooling; after 40 pairs comes a 1,200 s final cooling step. Total elapsed model time is 1,344 s. BF alone does not specify laser power. [FE methods and exact decks’ identities](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/FEA_METHODS.md)

Temperature-dependent conductivity, density, elastic modulus, expansion, yield and heat capacity enter the computation. Poisson’s ratio is 0.3; the elastic input falls from $2.08\times10^{11}$ Pa at 20 °C to $10^6$ Pa at 3000 °C. Initial and film sink temperatures are 20, film coefficient 46.5 and emissivity 0.285. Nodal U/temperature, native IP PE/PEEQ/S and bottom element-nodal S11 are distinct outputs. [Parameter register](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/models/model_parameter_register.csv) · [Boundary register](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/models/model_boundary_condition_register.csv)

**A consequential input error in the N40 teacher.** All 32 Run009 decks used external radiation with absolute zero set to **−173.15 °C**. The material tables use the project’s Celsius convention, which requires −273.15 °C. At the recorded ambient 20 °C the radiation calculation therefore uses 193.15 K in place of 293.15 K. For a given surface hotter than ambient this understates radiative heat loss. The effects on temperature history, PE11, bow and agreement across perturbations remain unmeasured. The published residuals describe the original decks. [Input cards, scope and paired check](docs/MODEL_INPUT_REVIEW.md)

**How stable are the amplitudes?** One v03 permutation changed signed bow from +42.5866 to −50.0843 µm when the suggested first cooling increment changed. At fixed mesh, RES1 → RES2 raised U2 range by 26.38% for A and 23.11% for B; B’s signed bow rose 125.20%. Run004 independently halved the maximum increment (M) or multiplied the initial increment by four (I) at fixed durations and DELTMX. Selected A−B signs persisted while magnitudes shifted. The Run009 A20 and B12 job batches logged 33,034/19,188 warning headers, including extreme strain increments, skipped plasticity calculations and distortion. Completion of a job establishes a terminal field; absolute amplitudes still need convergence checks. [Warning counts, sign reversal and resolution checks · S5-C04–06](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/NUMERICAL_RELIABILITY.md)

[![FEA data for two orders across RES0, RES1 and RES2 on the same mesh. Differences across time resolutions qualify the shape amplitudes.](assets/research-portal/light/time-resolution.svg#gh-light-mode-only)](assets/research-portal/light/time-resolution.svg#gh-light-mode-only)
[![FEA data for two orders across RES0, RES1 and RES2 on the same mesh. Differences across time resolutions qualify the shape amplitudes.](assets/research-portal/dark/time-resolution.svg#gh-dark-mode-only)](assets/research-portal/dark/time-resolution.svg#gh-dark-mode-only)


<a name="discoveries"></a>

## Scientific discoveries: what survives a change of scan history?

A favourable displacement rank reported how far the part moved, but carried no sign of curvature and identified no strain component. The earlier search had also shown that revising a scalar label could reverse a ranking. The mechanism study returned to saved nodal and integration-point fields. Its controls asked which features survived reversing time, reflecting space or changing just one local pair.

### From historical shapes to controlled permutations

The N32 results above demonstrate a shape response to order within one teacher. Raster visits consecutive neighbours, odd–even separates successive passes, center-out and edge-in reverse the timing of central and edge tracks, and maximin repeatedly selects a distant track. An optimised order can mix these motifs. Counting jumps describes the geometry of a route; the already heated and yielded material encountered at each visit depends on its preceding visits. The paired studies below ask which differences remain visible at final cooling.

[![Stage 5 mechanism study, from the historical bottom-boundary database and failed descriptors to controlled field and double-swap comparisons.](assets/research-portal/light/timeline.svg#gh-light-mode-only)](assets/research-portal/light/timeline.svg#gh-light-mode-only)
[![Stage 5 mechanism study, from the historical bottom-boundary database and failed descriptors to controlled field and double-swap comparisons.](assets/research-portal/dark/timeline.svg#gh-dark-mode-only)](assets/research-portal/dark/timeline.svg#gh-dark-mode-only)

Five pre-Hub studies narrowed the question. The bottom-boundary database inventoried **1,368 ODB entries** and 165,450 node observations. Spatial eligibility left 1,311 profiles; complete-order admission left **1,228 cases** (872 native, 351 auxiliary N32 and 5 contextual N64). v01 examined macro-dispersion with local grouping. v02 screened seven candidate laws; mean jump, neighbourhood revisit intervals, rank oscillation and prescribed thermal-memory descriptors had limited domains. Removing five N64 contexts gave the 1,223-case v02 scope. v03 compared design rules against simple controls: on a retrospective N40 holdout, LAW-04 achieved $R^2=0.81794$ and mean jump 0.82110. An identical order then reversed bow sign under a different increment. v04 sought directional PE at native integration points and varied time resolution. Earlier native pilot outputs lacked the components required for that test. [Five study dossiers](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/pre-hub) · [Seven laws and failure domains · S5-C01–05](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/mechanism_discovery_v02/candidate_law_registry.csv)

In Run005 a separate N40 comparison for bottom-edge max |U2| gave held-out $R^2=0.671$ for mean jump and 0.455 for a five-variable representation. Adding a nearest-neighbour thermal-memory term improved preheat MAE in N24 (115.94 → 37.49) and N40 (76.24 → 55.39, model temperature units). Better prediction of preheat alone leaves the signed deformation pathway unresolved. An absolute-neighbour interval is identical under reversal, so two reversed orders with different terminal profiles are constructive counterexamples to a single-valued mapping from that descriptor alone. [Held-out study · S5-C07–08](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/runs/Run005/RESULTS.md)

### Time reversal and spatial reflection separate two symmetries

$$
A=(a_1,\ldots,a_N),\quad R=(a_N,\ldots,a_1),\quad
M=(N-1-a_1,\ldots,N-1-a_N),\quad MR=(N-1-a_N,\ldots,N-1-a_1).
$$

[![Schematic of A, time-reversed R, spatially reflected M and their composition MR. Reversal changes event order; reflection changes track labels.](assets/research-portal/light/reversal-mirror.svg#gh-light-mode-only)](assets/research-portal/light/reversal-mirror.svg#gh-light-mode-only)
[![Schematic of A, time-reversed R, spatially reflected M and their composition MR. Reversal changes event order; reflection changes track labels.](assets/research-portal/dark/reversal-mirror.svg#gh-dark-mode-only)](assets/research-portal/dark/reversal-mirror.svg#gh-dark-mode-only)

| Run006, N40 pilot/RES0 | Full U2 range (µm) | Signed bow (µm) |
|---|---:|---:|
| A | 175.360 | +147.810 |
| R | 99.068 | +12.039 |
| M | 175.361 | +147.810 |
| MR | 99.068 | +12.039 |

Reflection preserved the paired terminal bow at this precision under this model. Time reversal changed which tracks had already received heat at each event. Its large bow change coexisted with residual stress and other displacement modes. The paired observations constrain an explanation; they do not isolate temperature, stress and plasticity as independent causal terms. [FEA terminal responses · S5-C09](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run006/independent_final_engineering_metrics.csv)

[![FEA results for the four actual Run006 permutations. A and M share one bow, R and MR share another. The U2 range is a different observable.](assets/research-portal/light/reversal-results.svg#gh-light-mode-only)](assets/research-portal/light/reversal-results.svg#gh-light-mode-only)
[![FEA results for the four actual Run006 permutations. A and M share one bow, R and MR share another. The U2 range is a different observable.](assets/research-portal/dark/reversal-results.svg#gh-dark-mode-only)](assets/research-portal/dark/reversal-results.svg#gh-dark-mode-only)

### Directional plastic strain: where the sign enters

PEEQ accumulates equivalent plastic deformation and carries no axial sign. PE11 retains extension or contraction along specimen axis 1; transverse PE22 and shear PE12 describe other components. Residual S11 measures stress. Through-thickness location matters: the same signed PE11 near opposite faces has opposite lever arms. Similar equivalent strains can therefore accompany distinct signed fields and bows. Run007 found that tracks 20/21 accounted for 98.24% of the **net** A/R C11 contrast but only 28.38% of its weighted absolute contrast. Cancellation elsewhere makes the denominator decisive. On track 20 its own heat-plus-cool update was +37.93/−55.18 µm for A/R. [Trackwise decomposition and counterexamples · S5-C10](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/runs/Run007/RESULTS.md)

[![Actual G1_B0 final signed axial plastic strain at 4,032 native integration points on the supported N40 section.](assets/research-portal/light/native-pe11-sign.svg#gh-light-mode-only)](assets/research-portal/light/native-pe11-sign.svg#gh-light-mode-only)
[![Actual G1_B0 final signed axial plastic strain at 4,032 native integration points on the supported N40 section.](assets/research-portal/dark/native-pe11-sign.svg#gh-dark-mode-only)](assets/research-portal/dark/native-pe11-sign.svg#gh-dark-mode-only)

[![Schematic of signed axial plastic strain, reference through-thickness arms and their weighted contributions to bow. No measured strain contours are implied.](assets/research-portal/light/pe11-integral.svg#gh-light-mode-only)](assets/research-portal/light/pe11-integral.svg#gh-light-mode-only)
[![Schematic of signed axial plastic strain, reference through-thickness arms and their weighted contributions to bow. No measured strain contours are implied.](assets/research-portal/dark/pe11-integral.svg#gh-dark-mode-only)](assets/research-portal/dark/pe11-integral.svg#gh-dark-mode-only)

Run008 altered one event pair at a time after a common prefix. Its three first-changed heat-plus-cooling updates in C11 were −45.901, −51.074 and −61.245 µm. All matched the frozen negative marker even though all three final |bow| and U2 ranges grew. One first-changed heating contribution of +24.946 µm was followed by −70.847 µm in cooling. The choice of observation window changes the interpretation of an event. [First-event observations · S5-C11](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run008/FIRST_EVENT_INDEPENDENT_OBSERVATIONS.csv)

[![Local swaps share a prefix with a known reference; the first changed event provides a matched prehistory for the comparison.](assets/research-portal/light/shared-prefix.svg#gh-light-mode-only)](assets/research-portal/light/shared-prefix.svg#gh-light-mode-only)
[![Local swaps share a prefix with a known reference; the first changed event provides a matched prehistory for the comparison.](assets/research-portal/dark/shared-prefix.svg#gh-dark-mode-only)](assets/research-portal/dark/shared-prefix.svg#gh-dark-mode-only)

<a name="model"></a>

## From PE11 to signed bow: definition, derivation and test

### Measure a shape, with its sign and residual

At final cooling select the 169 nodes at minimum reference $y$, order them by the stored ODB reference $x$, and let $u_a=U2_a$. Axis 1 runs along the plate and axis 2 through its thickness. The undeformed coordinates define the span $L_b$. The two computed endpoint displacements set the chord $c_a$; the basis $\phi_a$ vanishes at both ends and equals one at midspan.

$$
L_b=x_R-x_L,\qquad \xi_a=\frac{x_a-x_L}{L_b},\qquad
c_a=(1-\xi_a)u_L+\xi_a u_R,\qquad \phi_a=4\xi_a(1-\xi_a).
$$

$$
b=\frac{\sum_a w_a(u_a-c_a)\phi_a}{\sum_a w_a\phi_a^2},\qquad
R_{\mathrm{shape}}=\sqrt{\sum_a w_a(u_a-c_a-b\phi_a)^2}.
$$

The trapezoidal weights sum to one: each endpoint gets half its adjacent interval divided by span, and each interior node half the sum of its two adjacent intervals divided by span. The chord removes endpoint translation and linear tilt from the vertical displacement signal. Positive $b$ means a projected deflection above the chord in positive U2; negative means below. A small coefficient can coexist with a large non-bending RMS. Full U2 range uses extrema over all 1,183 nodes and loses the sign. [Exact measurement protocol](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/evidence/frozen-protocols/EXACT_BOW_C11_METHOD_ADDENDUM.md)

[![FEA G1_B0 bottom-edge displacement and its parabolic bow component, obtained from the published final-field cache; the remaining shape contributes to non-bow RMS.](assets/research-portal/light/signed-bow.svg#gh-light-mode-only)](assets/research-portal/light/signed-bow.svg#gh-light-mode-only)
[![FEA G1_B0 bottom-edge displacement and its parabolic bow component, obtained from the published final-field cache; the remaining shape contributes to non-bow RMS.](assets/research-portal/dark/signed-bow.svg#gh-dark-mode-only)](assets/research-portal/dark/signed-bow.svg#gh-dark-mode-only)

[![G1_B0 computed bottom edge, reference, endpoint chord, fitted shape and a pointwise residual. The midspan modal amplitude is +12.039 µm while the non-bow RMS is 26.781 µm.](assets/research-portal/light/bow-definition.svg#gh-light-mode-only)](assets/research-portal/light/bow-definition.svg#gh-light-mode-only)
[![G1_B0 computed bottom edge, reference, endpoint chord, fitted shape and a pointwise residual. The midspan modal amplitude is +12.039 µm while the non-bow RMS is 26.781 µm.](assets/research-portal/dark/bow-definition.svg#gh-dark-mode-only)](assets/research-portal/dark/bow-definition.svg#gh-dark-mode-only)

### Integrate native plastic strain on the reference section

Use the actual PE11 field from the target FEA, preserving element and integration-point identity. Reference mesh quadrature supplies $w_{0,i}$ from the Jacobian at each of 4,032 points. The reference thickness arm is measured from the area-weighted centroid. For a rectangular section of depth $h$ use the section moment per unit out-of-plane width. The ODB nodal coordinates used for bow and the input mesh coordinates used for this integral retain their original precision.

$$
z_i=y_i-\frac{\sum_j y_j w_{0,j}}{\sum_j w_{0,j}},\qquad I=\frac{h^3}{12},\qquad \xi_i=\frac{x_i-x_{\min}}{L}.
$$

Small-slope beam kinematics relate axial displacement $u$, transverse displacement $v$, section rotation $\theta$ and deflection $w$. The signed axial strain moment of total strain is $m_\epsilon=-d\theta/dx$; engineering shear is $\gamma_{12}=dw/dx-\theta$. Eliminating the rotation yields a curvature equation. Impose zero chord-corrected displacement at the ends and project its Green solution onto $\phi$. The resulting longitudinal kernel is largest near the centre and vanishes at both ends.

$$
u=-z\theta(x),\qquad v=w(x),\qquad -w''(x)=m_\epsilon(x)-\gamma_{12}'(x).
$$

$$
K(\xi)=\frac{5L}{8}(\xi-2\xi^3+\xi^4),\qquad
\frac{dK}{dx}=\frac{5}{8}(1-6\xi^2+4\xi^3),\qquad
\frac{dK}{d\xi}=L\frac{dK}{dx}.
$$

[![Analytical K/L and the physical-coordinate derivative dK/dx versus normalised length. K vanishes at the ends; its derivative changes sign at midspan.](assets/research-portal/light/kernel-and-derivative.svg#gh-light-mode-only)](assets/research-portal/light/kernel-and-derivative.svg#gh-light-mode-only)
[![Analytical K/L and the physical-coordinate derivative dK/dx versus normalised length. K vanishes at the ends; its derivative changes sign at midspan.](assets/research-portal/dark/kernel-and-derivative.svg#gh-dark-mode-only)](assets/research-portal/dark/kernel-and-derivative.svg#gh-dark-mode-only)

Use the plastic part of the strain moment as an empirical approximation. $PE_{11,i}$ is dimensionless; $K,z$ have units of length, $w_0$ area, and $I$ length cubed. Thus $C_{11}$ is a signed length. Summing all signed point contributions includes cancellation through thickness and along the plate. For localisation, partition the same sum into 40 track columns plus the two outer margins. Substituting element-average plastic strain would discard the quadrature-level variation. Elastic and thermal strains, constraint, shear, finite rotations and non-beam modes can contribute to the residual.

$$
C_{11}=\sum_i\frac{K(\xi_i)z_i w_{0,i}PE_{11,i}}{I}
=\sum_{j=1}^{42}c_j .
$$

[Mechanics and assumptions](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/PHENOMENOLOGICAL_MODEL.md) · [Frozen relation and units](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/evidence/frozen-protocols/FROZEN_STATE_RELATION_AND_EVALUATION.md) · [32 native reductions](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run009/s5_native_reduction.csv)

### Calibrate once per background; evaluate all 28 changes

$$
\widehat b_s=b_0+(C_s-C_0),\qquad \Delta\widehat b=\Delta C_{11}=C_s-C_0,\qquad \Delta b=b_s-b_0,\qquad e_s=\widehat b_s-b_s .
$$

G1 is the time-reversed reference, G2 raster, G3 maximin and G4 quarter-interleaved. Each has one known baseline B0, four single swaps, two doubles and one block perturbation: **32 related configurations, four baselines and 28 variants**. Each background supplies its FEA $b_0,C_0$; actual final FEA PE11 supplies the variant’s $C_s$. The local offset accounts for a baseline discrepancy between the reduced projection and the computed shape. The main relation fixes the slope at one. To predict from a new sequence before a solve one would additionally need its plastic field or an independently validated predictor for that field. [Orders, model and file identities](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/evidence/external-assets/run009-identity.csv)

| Run009 measure (variants only) | Result |
|---|---:|
| Sign agreement of ΔC11 and Δbow | 28/28 |
| Mean signed error | −0.4980 µm |
| MAE | 3.3598 µm |
| RMSE | 4.2767 µm |
| Maximum absolute error | 9.2474 µm |

A correct sign need not give a small relative error. **G3_S1** had Δbow −8.932 µm and ΔC11 −2.296 µm (error +6.637 µm). **G3_C12**, the largest absolute error, had −60.916 and −51.669 µm respectively (error +9.247 µm). Errors quoted here were calculated before rounding each component. 28/28 counts directions of signed change, including changes that increase deformation. These counts apply to the archived radiation setting. [Radiation input review](docs/MODEL_INPUT_REVIEW.md) · [All residuals · S5-C12](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run009/s5_relation_residuals.csv)

[![Signed case residuals in four backgrounds; G3_C12 is the maximum absolute error and G3_S1 illustrates a weak bow change.](assets/research-portal/light/residuals.svg#gh-light-mode-only)](assets/research-portal/light/residuals.svg#gh-light-mode-only)
[![Signed case residuals in four backgrounds; G3_C12 is the maximum absolute error and G3_S1 illustrates a weak bow change.](assets/research-portal/dark/residuals.svg#gh-dark-mode-only)](assets/research-portal/dark/residuals.svg#gh-dark-mode-only)

| State-to-shape comparison | MAE over the 28 variants (µm) |
|---|---:|
| Use baseline bow only | 113.158 |
| Direct C11 | 17.889 |
| Shared reference offset | 12.643 |
| Background offset, unit slope | 3.360 |
| Auxiliary fitted common slope | 3.003 |

For the auxiliary model, a zero-intercept fit of Δbow on ΔC11 used **eight G1/G2 single swaps** and gave $\gamma=1.0088903943$. The all-variant 3.003 µm includes those training cases. The MAEs on the fit eight, held-out G3/G4 singles eight, and the twelve doubles/block variants were 3.294, 3.244 and 2.647 µm respectively. In the staged reveal after the 20 baselines/singles, numerical superposition forecasts were frozen for eight double swaps before the twelve withheld outcomes were revealed. The remaining four block perturbations had no such sequence-based forecast. The forecast from single-swap responses and the retrospective state-to-shape check have different inputs. [Fit and holdout ledger · S5-C13–14](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run009/M3_declared_fit_and_evaluation.csv) · [Model comparisons](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run009/s5_model_comparison.csv)

[![Five calibration choices evaluated with the published fields; the fitted-slope all-case MAE includes eight training variants.](assets/research-portal/light/calibration-errors.svg#gh-light-mode-only)](assets/research-portal/light/calibration-errors.svg#gh-light-mode-only)
[![Five calibration choices evaluated with the published fields; the fitted-slope all-case MAE includes eight training variants.](assets/research-portal/dark/calibration-errors.svg#gh-dark-mode-only)](assets/research-portal/dark/calibration-errors.svg#gh-dark-mode-only)


<a name="history"></a>

## Local perturbations, non-additivity and history dependence

Would two disjoint local swaps have the sum of their individual effects? Run010 revisited the Run009 histories. Within each background compare B0, single swaps 1 and 2, and the corresponding double swap 12 (likewise for 3 and 4). Define an interaction in signed bow and independently in its PE11 projection. A single quartet uses four related cases. The same B0 is shared by both quartets in its background.

The swap labels refer to **spatial track IDs**. S1 exchanges 4 ↔ 8 and S2 exchanges 31 ↔ 35, so C12 acts in two separated outer regions. S3 exchanges 19 ↔ 20 and S4 exchanges 18 ↔ 22, so C34 acts near the centre. The event numbers of these tracks vary with the background order. In each of the four tested backgrounds the absolute final bow interaction was larger for C34 than for C12. Its sign varied across backgrounds. [32 actual orders](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run009/s5_case_identity.csv) · [Frozen combination rule](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/evidence/frozen-protocols/FROZEN_COMBINATION_RULE.md)

$$
J_b=b_{12}-b_1-b_2+b_0,\qquad J_C=C_{12}-C_1-C_2+C_0 .
$$

| Quartet | Final $J_b$ (µm) | Final $J_C$ (µm) | Final $A_C$ (µm) |
|---|---:|---:|---:|
| G1_C12 | −0.078 | −0.098 | 0.603 |
| G1_C34 | +43.670 | +41.228 | 164.537 |
| G2_C12 | +0.428 | +0.604 | 1.485 |
| G2_C34 | −69.582 | −68.967 | 121.767 |
| G3_C12 | −1.774 | −2.112 | 9.555 |
| G3_C34 | −5.591 | −5.540 | 161.233 |
| G4_C12 | +4.321 | +4.576 | 17.329 |
| G4_C34 | −55.449 | −54.562 | 103.903 |

[![Eight signed double-swap bow interactions computed from matching baselines and singles. G1_C34 and G2_C34 have substantial interactions of opposite signs.](assets/research-portal/light/non-additivity.svg#gh-light-mode-only)](assets/research-portal/light/non-additivity.svg#gh-light-mode-only)
[![Eight signed double-swap bow interactions computed from matching baselines and singles. G1_C34 and G2_C34 have substantial interactions of opposite signs.](assets/research-portal/dark/non-additivity.svg#gh-dark-mode-only)](assets/research-portal/dark/non-additivity.svg#gh-dark-mode-only)

Resolve $J_C$ by region $j$ at each common heat/cool endpoint. The sum of absolute terminal contributions $A_C$ gives their magnitude before cancellation. Compare that with net interaction for the spatial index. The temporal index compares the signed change across observed endpoints with the accumulated absolute changes between neighbours.

$$
A_C=\sum_{j=1}^{42}|J_{C,j}(t_f)|,\qquad \eta_x=1-\frac{|J_C(t_f)|}{A_C}.
$$

$$
V_C=\sum_{k=2}^{81}|J_C(t_k)-J_C(t_{k-1})|,\qquad
\eta_t=1-\frac{|J_C(t_{81})-J_C(t_1)|}{V_C}.
$$

Each ratio requires a resolved positive denominator; near-zero denominators receive the protocol’s numerical guard and an undefined ratio. The first **saved** endpoint follows the first heating event. Endpoint 0 is an algebraic common-initial difference, with no absolute initial field sample. The temporal formula above uses only endpoints 1–81. Eight quartets × 81 observed endpoints × 42 regions yield **27,216 endpoint–region records**. These share loading histories and cases. [Run010 definitions and all quartets · S5-C15–16](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/HISTORY_DEPENDENCE_AND_NON_ADDITIVITY.md)

[![G3_C34 common-endpoint trajectory. Absolute bow interaction reached 73.241 µm at a sampled endpoint and finished at 5.591 µm in magnitude.](assets/research-portal/light/g3-c34-cancellation.svg#gh-light-mode-only)](assets/research-portal/light/g3-c34-cancellation.svg#gh-light-mode-only)
[![G3_C34 common-endpoint trajectory. Absolute bow interaction reached 73.241 µm at a sampled endpoint and finished at 5.591 µm in magnitude.](assets/research-portal/dark/g3-c34-cancellation.svg#gh-dark-mode-only)](assets/research-portal/dark/g3-c34-cancellation.svg#gh-dark-mode-only)

[![Signed contributions of all 42 regions in G3_C34 at final cooling; their absolute sum is 161.233 µm while their signed sum is −5.540 µm in C11.](assets/research-portal/light/regional-interaction.svg#gh-light-mode-only)](assets/research-portal/light/regional-interaction.svg#gh-light-mode-only)
[![Signed contributions of all 42 regions in G3_C34 at final cooling; their absolute sum is 161.233 µm while their signed sum is −5.540 µm in C11.](assets/research-portal/dark/regional-interaction.svg#gh-dark-mode-only)](assets/research-portal/dark/regional-interaction.svg#gh-dark-mode-only)

**In G3_C34 the magnitude of the final bow interaction was 4.28% of the sum of the two absolute single-swap bow changes.** The singles changed bow by −66.519 and +64.128 µm. Adding the unrounded values predicts a net change of −2.392 µm. The double swap produced −7.983 µm, so the interaction exceeds the magnitude of the additive net change. Final $J_b=-5.591$ µm, yet the largest sampled $|J_b|$ was 73.241 µm. Final $A_C=161.233$ µm, $\eta_x=0.96564$ and $\eta_t=0.97406$. No continuous-time peak is resolved between stored endpoints. In G1_C12, final $J_b$ was even smaller but $A_C$ was only 0.603 µm: a high cancellation fraction needs an absolute scale. In G2_C34, at event 20 on the same current track 19, regional heating updates were −60.109 and +24.436 µm under different preceding histories. Layer temperature, stress and existing plastic strain covaried. The contrast supports history dependence while leaving their separate causal shares unresolved. [Endpoint series](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run010/all8_endpoint_trajectories.csv) · [Regional series](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run010/all8_all42_region_trajectories.csv) · [Same-track contrasts](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run010/same_current_heating_comparisons.csv) · [Quartet normalisation](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run010/all8_interaction_summary.csv)

<a name="trade"></a>

## Engineering trade-offs at final cooling

| Metric in the G1 background | G1_B0 | G1_P1 | G1_S3 |
|---|---:|---:|---:|
| Global U2 range (µm) | 99.068 | 88.125 | 101.636 |
| Signed bow (µm) | +12.039 | −18.107 | −2.773 |
| Non-bow RMS (µm) | 26.781 | 18.209 | 25.709 |
| Bottom S11 positive peak (MPa) | 2.464 | 2.100 | 1.600 |
| Bottom tensile integral (Pa·m) | 5195.510 | 4894.653 | 5909.107 |
| Maximum PEEQ (dimensionless) | 0.15409 | 0.15837 | 0.15426 |
| Global IP Mises max (MPa) | 579.928 | 579.928 | 579.928 |

P1 reduced U2 range and the bottom tensile integral, flipped bow sign, increased absolute bow and raised peak PEEQ. S3 brought absolute bow close to zero while increasing U2 range and the bottom tensile integral. A lower peak at the boundary can coincide with a larger integral along that boundary; the global IP Mises maxima agree to the displayed precision across these cases. A decision about distortion, bottom-edge tensile stress or bulk residual stress therefore needs its own observable and sampling location. [All 32 engineering comparisons · S5-C17](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run010/all32_engineering_tradeoffs.csv)

<a name="agents"></a>

## Agentic scientific research and the ten-run record

The historical AgentHub maintained a SQLite ledger, parent/child tasks, files, frozen evaluation criteria and handoffs. **Mechanism** coordinated the scientific question and interpretation. **CAE** prepared or audited models and execution; **ODB** independently extracted and checked evidence. AbqJobPilot supported execution and Abaqus supplied the actual numerical solver. Humans set scope, budgets, authorisation and stopping conditions and manually started some solves, including Run008. The production ledger records 66 tasks, 65 completed and one pending. A completed task records delivered work; support for a hypothesis is judged from the controlled comparison and its counterexamples. [Architecture](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/agentic-research/ARCHITECTURE.md) · [Public ledger · S5-C18](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/agentic-research/task-ledger.csv)

[![Historical AgentHub roles and execution handoffs: Mechanism coordinates with CAE and ODB; humans authorise the numerical work.](assets/research-portal/light/agenthub.svg#gh-light-mode-only)](assets/research-portal/light/agenthub.svg#gh-light-mode-only)
[![Historical AgentHub roles and execution handoffs: Mechanism coordinates with CAE and ODB; humans authorise the numerical work.](assets/research-portal/dark/agenthub.svg#gh-dark-mode-only)](assets/research-portal/dark/agenthub.svg#gh-dark-mode-only)

A question became a hypothesis, a matched comparison and a frozen scoring protocol. CAE prepared the case, ODB checked the extraction, and independent review compared the observation with the prediction. An adverse result could revise the interpretation or end that route. Run007’s central-track net share, Run008’s unfavourable final deformation and Run009’s weak-change residual illustrate why the protocol preserved both signs and amplitudes. [Hypothesis revisions](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/agentic-research/HYPOTHESIS_REVISION.md) · [Human decisions](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/agentic-research/HUMAN_INVOLVEMENT.md)

[![Schematic of a frozen hypothesis, controlled numerical comparison, independent field extraction and revision after a counterexample.](assets/research-portal/light/hypothesis-revision.svg#gh-light-mode-only)](assets/research-portal/light/hypothesis-revision.svg#gh-light-mode-only)
[![Schematic of a frozen hypothesis, controlled numerical comparison, independent field extraction and revision after a counterexample.](assets/research-portal/dark/hypothesis-revision.svg#gh-dark-mode-only)](assets/research-portal/dark/hypothesis-revision.svg#gh-dark-mode-only)

| Run dossier | Activity and evidential boundary |
|---|---|
| [Run001](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/runs/Run001/README.md) | AgentHub infrastructure and mock validation; software evidence only. |
| [Run002](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/runs/Run002/README.md) | Cross-role document review using existing evidence. |
| [Run003](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/runs/Run003/README.md) | Teacher/input and numerical-evidence audit, including accepted increments. |
| [Run004](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/runs/Run004/README.md) | Controlled maximum/initial increment interventions; magnitude remained sensitive. |
| [Run005](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/runs/Run005/README.md) | Mechanism screening, held-out strata and simple competing baselines. |
| [Run006](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/runs/Run006/README.md) | Time reversal and spatial reflection under the N40 pilot configuration. |
| [Run007](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/runs/Run007/README.md) | Reanalysis of local directional plastic-state updates and spatial cancellation. |
| [Run008](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/runs/Run008/README.md) | Matched-prefix local swaps, frozen sign marker and adverse terminal outcomes. |
| [Run009](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/runs/Run009/README.md) | Background calibration, restricted reveal and casewise field-to-shape comparison. |
| [Run010](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/runs/Run010/README.md) | Reused the histories for four-case interactions; examined 42 regions and 81 saved simulation endpoints. |

The 1 November workflow retrospective and the 11 November scientific handoff are subsequent documentation. The released scientific run series ends at Run010. [Research history](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/docs/RESEARCH_HISTORY.md)

<a name="contributions"></a>

## What the five stages contributed, and how to retrace them

| Research decision | What a reader can inspect |
|---|---|
| Give the policy a meaningful unit of action. | The cell, stripe and segmented-stripe trials show how actions, legal choices and thermal memory shaped what the policy could learn. The reward ledger explains how coverage could dominate the return while local reheating persisted. [Environment](#environment) · [Reward revisions](#reward) |
| Spend solver time on comparisons that can change a decision. | The two-level design screened cheap rollouts and attached an Abaqus result to a selected, complete order. At N32 the label audit changed the displacement ranking to pure U2, with PEEQ and SurfaceT retained for engineering interpretation. [Search budget](#bilevel) · [Building a label](#teacher) · [N32 ranking](#search) |
| Test whether a search method earns its budget at another N. | Engineering rules supplied repeatable controls. Surrogates shortlisted orders, the GNN regressed reward, imitation selected a next track and PPO generated candidates for teacher evaluation. The four native track counts and the PPO addendum show where the surrogate-assisted records stood. [Variable-N comparisons](#learning) |
| Let failures determine the next model question. | The single-drop solve and four failed multi-drop arms documented the limits of material activation. Paired supports and time-increment changes exposed sensitivity in the working teacher models. [Solver diagnostics and input review](#fea) |
| Turn path differences into testable field contrasts. | Reversals, mirrors and swaps led from terminal PE11 to a background-calibrated bow relation and then to tests of non-additivity. AgentHub records who proposed, executed and reviewed these comparisons and where people authorised solves. [Field relation](#model) · [Double swaps](#history) · [Research roles](#agents) |

To revisit the original learning problem, start with the stripe environment, run history and the per-term reward ledger. Compare two policies on the same mask and proxy settings. For a fixed-N engineering claim, follow the case ID into the corrected displacement table and retain the ROI, units and competing baseline. For a variable-N policy claim, join the order and N to its native or PPO pool, use the final teacher metrics and count repeated permutations explicitly. This sequence of checks separates a legal path, a high predicted return and a measured low-distortion case. [Comparison and training snapshot](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/training_results_stripe.md) · [Per-term observations](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/assets/models/diagnostics_reward_terms_contribution_summary.csv) · [Frozen results](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/426d75547c6cd3e5550e2d9d7511c6e9f7bd8854/docs/stage2/STAGE2_KEY_RESULTS_TABLE.csv) · [Stage W ranking](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/stage3_ppo_final_pool_320_analysis/scripts/stageW_final_ppo_pool_320_analysis.py)

For the mechanism study, start with one baseline and one perturbed order in the same N40 background. Follow their frozen protocol, final fields, integration weights and bottom-edge observations into the case residual. Run010 then reuses four related paths per quartet to ask how two local changes interact over common saved endpoints. For a paper, these yield distinct materials: a methods account of how candidate orders acquired physical labels, a results account of measured optimisation and its failures, and a field-based explanation whose external validity still requires specimens and different process conditions. [Stage 5 reproduction](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/docs/REPRODUCIBILITY.md) · [Methods and evidence boundaries](docs/METHOD_LINEAGE.md)

<a name="evidence"></a>

## Research evidence, access and reproducibility

The Stage 5 release maps **395 evidence records**, including **193 public projections referencing 178 distinct files**. It indexes **24 claims**, **94 distinct numerical CSV files**, 165,450 historical bottom-node observations, 32 terminal-field datasets and 14 original Light/Dark figure pairs. Counts refer to different units: two themes depict one figure; many node or endpoint rows come from the same calculation. The eight quartet comparisons and 27,216 endpoint–region records reuse the cases already described above. Raw ODB/CAE files and the complete private Stage 2–4 holdings are outside ordinary Git. Some identities and hashes are public; access conditions and availability are recorded separately. [Public manifest](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/PUBLIC_EVIDENCE_MANIFEST.csv) · [Access conditions](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/docs/DATA_AVAILABILITY.md)

[![Scientific claim to run, case and model identity, extracted field, derived data and checkable interpretation. An external digest identifies a file without distributing it.](assets/research-portal/light/evidence-chain.svg#gh-light-mode-only)](assets/research-portal/light/evidence-chain.svg#gh-light-mode-only)
[![Scientific claim to run, case and model identity, extracted field, derived data and checkable interpretation. An external digest identifies a file without distributing it.](assets/research-portal/dark/evidence-chain.svg#gh-dark-mode-only)](assets/research-portal/dark/evidence-chain.svg#gh-dark-mode-only)

**Reproduce from the frozen Stage 5 checkout.** Use Python 3.11 and NumPy 2.x for field reduction; Matplotlib 3.10 is used for its figures. The following reads the published caches and tables. It recomputes the 32 projections, the 28 residuals and the eight quartets without a solver or training job. The repository guide also explains figure regeneration and validation. [Reproduction guide](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/docs/REPRODUCIBILITY.md) · [Scripts](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/dd891702fc17ad15ac5579857797bfaa71bb4fc5/scripts/reproduce)

~~~sh
git clone --single-branch --branch stage5/agentic-scientific-discovery https://github.com/BrunelXian/RL-LAM-ScanOpt.git stage5-evidence
cd stage5-evidence
git checkout --detach dd891702fc17ad15ac5579857797bfaa71bb4fc5
python scripts/reproduce/recompute.py
~~~

For review, start with a claim, follow its case/model identifiers to the extraction and only then interpret the figure. The stable links below preserve the exact publication snapshot.

[Research dossiers](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/README.md) · [Claim matrix](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/evidence/claim-evidence-matrix.csv) · [Claim trace](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/evidence/claim-trace.csv) · [Full evidence registry](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/evidence/evidence-manifest.csv) · [Data and field dictionary](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/README.md) · [Frozen protocols](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/dd891702fc17ad15ac5579857797bfaa71bb4fc5/evidence/frozen-protocols) · [Portal figure sources](docs/RESEARCH_INDEX.md#figures)

<a name="navigation"></a>

## Repository navigation, publications and citation

| Current branch | Scope | Frozen citation or history |
|---|---|---|
| [main](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/main) | Bilingual portal, historical code and early prototypes | [Original main README](docs/history/LEGACY_MAIN_README.md) |
| [stage2/fixed-n-optimisation](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/stage2/fixed-n-optimisation) | Fixed-N (N32) scan-order optimisation | [426d755](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/426d75547c6cd3e5550e2d9d7511c6e9f7bd8854) |
| [stage3/variable-n-optimisation-and-rl](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/stage3/variable-n-optimisation-and-rl) | Native teachers, surrogate assistance and RL | [be3476d](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a) |
| [stage4/physical-modelling-and-diagnostics](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/stage4/physical-modelling-and-diagnostics) | Material activation and failure diagnostics | [91ef518](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/91ef518086cdbea3864b6653285f52b98dcd2d25) |
| [stage5/agentic-scientific-discovery](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/stage5/agentic-scientific-discovery) | Mechanisms, state relation and history dependence | [dd89170](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/dd891702fc17ad15ac5579857797bfaa71bb4fc5) |

Manuscript preparation is in progress. Cite the repository, stage commit, run/case and data file used for a result. The scientific contribution concerns the conditional state-to-shape relation and process interaction; the methodological contribution concerns how protocols, independent roles and negative results made that reasoning auditable. A paper title, author list, journal and DOI will follow a confirmed publication record. [Publication status](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/docs/PUBLICATION_STATUS.md)

<a name="experiments"></a>

## Experimental validation and future work

Physical measurements have yet to validate these results. The next questions are whether baseline/optimised and time-reversed paths reproduce the observed differences, and whether matched local and double swaps retain their signs under measured conditions. Register the realised heat history, fixture state and timing of release; measure the cooled edge profile and compute the same endpoint-chord projection and shape residual. Pair directional residual-stress measurements with their locations and depth. A measured profile alone cannot recover 4,032 native plastic strains. Testing the field relation requires an independent bridge between measurable quantities and the strain field, with material and support uncertainty. Changes of power, cooling, thickness and support test a wider domain. Experimental design and sample counts remain to be determined. [Experimental record and status](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/experiments/README.md)
