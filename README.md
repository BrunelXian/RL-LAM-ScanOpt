<div align="center">

# RL-LAM-ScanOpt

**Reinforcement Learning, Two-Level FEA Optimisation & Agent-Led Scientific Discovery for Laser Additive Manufacturing**

*From reinforcement learning and a two-level FEA teacher architecture to agent-led discovery of the quantitative link between directional plastic strain and cooled bow.*

[![Stages — 1 to 5](https://img.shields.io/badge/Stages-1%20to%205-237468)](#evolution)
[![Architecture — Two-Level FEA Teacher](https://img.shields.io/badge/Architecture-Two--Level%20FEA%20Teacher-386597)](#bilevel)
[![Methods — RL · Surrogate · GNN](https://img.shields.io/badge/Methods-RL%20%C2%B7%20Surrogate%20%C2%B7%20GNN-70599C)](#learning)
[![Discovery — Agent-Led · AgentHub](https://img.shields.io/badge/Discovery-Agent--Led%20%C2%B7%20AgentHub-286E86)](#agents)
<br>
[![Execution — AbqJobPilot](https://img.shields.io/badge/Execution-AbqJobPilot-97562F)](https://github.com/BrunelXian/AbqJobPilot)
[![Evolved Framework — VeriCAE](https://img.shields.io/badge/Evolved%20Framework-VeriCAE-365E94)](https://github.com/BrunelXian/VeriCAE)
[![Solver — Abaqus 2024](https://img.shields.io/badge/Solver-Abaqus%202024-75612A)](#fea)
[![Evidence — 24 Claims · 94 CSVs](https://img.shields.io/badge/Evidence-24%20Claims%20%C2%B7%2094%20CSVs-96536E)](#evidence)

**English** · [简体中文](README.zh-CN.md)

[Research Index](docs/RESEARCH_INDEX.md) · [Methods & Source Register](docs/METHOD_LINEAGE.md) · [AbqJobPilot](https://github.com/BrunelXian/AbqJobPilot) · [VeriCAE](https://github.com/BrunelXian/VeriCAE)

</div>

<br>

In laser additive manufacturing (LAM), holding geometry, material, and total energy input constant still leaves a powerful degree of freedom: the order in which the laser visits each track. Changing that order alone can reshape both residual stress and cooled distortion. **RL-LAM-ScanOpt** documents a five-stage research programme that starts with an RL scan-planning environment, introduces a two-level Abaqus FEA teacher architecture, scales across variable track counts and learned generators, probes the numerical limits of physical modelling, and—through multi-agent collaboration—links scan history quantitatively to cooled bow via the directional plastic-strain field.

**Contents**

[01 Key Findings](#findings) · [02 Research Timeline](#timeline) · [03 Technical Evolution](#evolution) · [04 Methodology](#methodology)<br>
[05 Scientific Analysis](#analysis) · [06 Evidence & Reproducibility](#evidence) · [07 Experimental Validation](#experiments)

<details>
<summary>Detailed technical navigation</summary>

- **04 · Research Methodology:** [Motivation & Core Questions](#question) · [RL Environment](#environment) · [Reward Diagnostics](#reward) · [Two-Level Architecture](#bilevel) · [Abaqus Teacher Labels](#teacher) · [Fixed-N Optimisation (N32)](#search) · [Variable-N, Surrogates, GNN & PPO](#learning) · [Physical Modelling & Numerical Reliability](#fea)
- **05 · Scientific Analysis & Discovery:** [Scanning History & Physical Mechanisms](#discoveries) · [PE11, C11 Derivation & Residuals](#model) · [Non-Additivity & Spatio-Temporal Cancellation](#history) · [Engineering Trade-Offs](#trade) · [Multi-Agent Research & AgentHub Runs](#agents)
- **06 · Evidence & Reproducibility:** [Project Contributions](#contributions) · [Open Data, Index & Reproduction](#open-data) · [Repository Navigation, Ecosystem & Citation](#navigation)

</details>

<a name="findings"></a><a name="key-research-findings"></a>

## 01 · Key Research Findings

### Part I · Engineering Intelligence

#### F01 · Let reinforcement learning explore; let finite elements decide

<p align="center">
  <a href="assets/research-contributions/final/en/figure-01-fea-teacher/figure.svg"><img src="assets/research-contributions/final/en/figure-01-fea-teacher/figure.svg" width="840" alt="Two-level FEA teacher architecture: reinforcement learning policies and heuristics propose scan orders, a surrogate teacher ranks candidates cheaply, and Abaqus evaluates selected batches through final cooling to feed displacement, plastic-strain, and residual tensile-stress labels back into the next round."></a>
</p>

A thermo-mechanical finite element analysis (FEA) must integrate every heating pass through final cooling, making it far too costly to run inside each step of an RL training loop. The project resolves this tension with a two-level FEA teacher architecture: an inner loop of policies, engineering heuristics, and surrogates screens candidates rapidly across the factorial search space, while an outer loop sends only high-value batches to Abaqus for full cooled displacement, plastic-strain, and tensile-stress labels. In the variable-N phase, within-N teacher rankings also trained a surrogate reward model so PPO received physics-grounded terminal feedback on complete sequences. This division of labour carried the workflow from fixed 32-track plates to native 12-, 16-, 24-, and 40-track models. [Teacher-derived reward targets](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/stage3_ppo_rl_lam_fea_addendum_v01/src/surrogate_reward_targets.py) · [How the two levels interact](#bilevel)

#### F02 · High-performing process strategies do not always match engineers’ first intuition

<p align="center">
  <a href="assets/research-contributions/final/en/figure-02-process-strategy/figure.svg"><img src="assets/research-contributions/final/en/figure-02-process-strategy/figure.svg" width="840" alt="N32 process strategy comparison: the best learning-assisted candidate keeps odd–even grouping while doubling back within odd tracks, achieving a 47.09 µm cooled reference-region vertical displacement range compared with 99.72 µm for odd–even interlacing."></a>
</p>

Hand-designed scan patterns tend to favour clean symmetry, yet learning-assisted search guided by FEA feedback uncovered effective sequences that are far less obvious. On the fixed N32 model, the best evaluated candidate, `RLU2M_A28_V01`, kept odd–even grouping globally but doubled back locally within a group (23 → 29 → 27 → 25 → 31). Solved to final cooling in Abaqus, it brought the vertical displacement range in the reference region down to **47.09 µm**—less than half the **99.72 µm** achieved by odd–even interlacing, the strongest measured engineering rule. As the best FEA results from 234 GNN/RL-family proposals and nine labelled engineering baselines respectively, these runs illustrate what data-driven candidate generation can uncover when paired with selective physical evaluation. [Fixed-N teacher comparison](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/426d75547c6cd3e5550e2d9d7511c6e9f7bd8854/docs/stage2/STAGE2_KEY_RESULTS_TABLE.csv) · [Archived N32 orders](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_run_78_final_evidence_freeze_package/FROZEN_stage3_combined552_plus_N32_teacher_dataset.csv)

#### F03 · Agent-led scientific discovery

<p align="center">
  <a href="assets/research-contributions/final/en/figure-03-agentic-discovery/figure.svg"><img src="assets/research-contributions/final/en/figure-03-agentic-discovery/figure.svg" width="840" alt="Agent-led scientific discovery workflow: the human researcher sets objectives, budgets, and solve authorisation while AgentHub roles propose hypotheses, run controlled comparisons, and independently check fields, turning the Run008 counterexample into Run009's test of terminal plastic-strain fields across four backgrounds."></a>
</p>

In Run008, three local track swaps each shifted the first altered scan event's strain projection negatively just as predicted—yet cooled bow magnitude grew in all three cases. That surprise showed AgentHub's real value as a research framework. With Mechanism framing hypotheses, CAE preparing controlled perturbations, ODB independently inspecting fields, and human researchers controlling scope, budgets, and solver authorisation, the team refused to patch the old explanation. Instead, they pivoted to a cleaner question: across four contrasting starting patterns, how accurately does the *final* plastic-strain field explain cooled bow? That pivot led directly to the core field-to-shape relation of Stage 5. [Observations that changed the investigation](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/agentic-research/HYPOTHESIS_REVISION.md)

### Part II · LAM Scientific Findings

#### F04 · A scan order can reduce both distortion and residual tensile stress

<p align="center">
  <a href="assets/research-contributions/final/en/figure-04-distortion-stress/figure.svg"><img src="assets/research-contributions/final/en/figure-04-distortion-stress/figure.svg" width="840" alt="Joint reduction of distortion and residual tensile stress on the N40 raster baseline: swapping two track pairs yields G2_C12, lowering global U2 range from 1,446.41 to 1,283.15 µm and bottom-edge peak tensile S11 from 6.23 to 2.93 MPa."></a>
</p>

Because scan order sets the thermal and mechanical state each region carries when nearby heat arrives, reordering tracks can improve distortion and residual stress together. Starting from the N40 raster baseline, swapping just two track pairs (`G2_B0 → G2_C12`) cut the cooled global vertical displacement range from **1,446.41 to 1,283.15 µm** while lowering the bottom-edge peak axial tensile stress (S11) from **6.23 to 2.93 MPa**. Across 28 controlled variants spanning four starting patterns, 10 improved all three metrics simultaneously relative to their own baseline—global U2 range, bottom-edge peak tension, and bottom-edge tensile-stress integral—highlighting real multi-objective headroom in scan planning. [Matched engineering results](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run010/all32_engineering_tradeoffs.csv)

#### F05 · Disperse heat input globally; tune scan continuity locally

<p align="center">
  <a href="assets/research-contributions/final/en/figure-05-two-scale-principle/figure.svg"><img src="assets/research-contributions/final/en/figure-05-two-scale-principle/figure.svg" width="840" alt="Two-scale scan design schematic: rotating visits across regions at the whole-plate scale limits global heat build-up while tuning continuity among neighbouring tracks at the local scale; Method C beat raster on five of six matched masks."></a>
</p>

Conventional strategies pull toward simple extremes: raster builds heat along consecutive neighbours, random ordering leaves timing to chance, and pure longest-jump rules maximise separation alone. Across algorithm development and large-scale analysis, a two-scale design hypothesis took shape: **spread heat across the part at the macro scale to limit bulk thermal build-up, while tuning local continuity and grouping among neighbouring passes**. Method C, which balances spatial dispersion against recently heated neighbours, beat raster on five of six matched masks. Analysis of 1,228 archived simulations further partially supported an interaction between dispersion and grouping at some track counts. The same data also showed why larger jumps alone do not consistently yield lower distortion. [Two-scale hypothesis tests](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/mechanism_phenomenology_autonomous_v01/hypothesis_decision_table.csv) · [Method C comparisons](#search)

#### F06 · Quantitatively reconstruct the final bow from plastic memory

<p align="center">
  <a href="assets/research-contributions/final/en/figure-06-plastic-memory-bow/figure.svg"><img src="assets/research-contributions/final/en/figure-06-plastic-memory-bow/figure.svg" width="840" alt="Quantitative reconstruction of cooled signed bow from terminal axial plastic strain PE11 via spatial weighting C11: reversing N40 scan order cuts bow from +147.81 to +12.04 µm, ΔC11 matches ΔBow sign in 28/28 perturbations with 3.36 µm MAE, and double swaps reveal spatio-temporal cancellation."></a>
</p>

In the N40 reference case, running the exact same scan sequence backwards in time drops cooled signed bow from **+147.81 µm to +12.04 µm**, whereas spatially mirroring the tracks preserves both values at the precision shown. The reversal comparison motivated a closer look at directional plastic strain. Weighting the final axial plastic-strain field (`PE11`) by its through-thickness lever arm and a beam-kinematics longitudinal kernel yields a signed length projection, `C11`. Anchored by one known FEA baseline per background pattern, the change in `C11` matched the direction of bow change in **28 of 28 perturbations** with a mean absolute error of **3.36 µm**. Paired local swaps then uncovered strong non-additivity and extensive spatio-temporal cancellation, showing how large mid-process interactions can cancel out across regions and over time by final cooling. [Case-by-case field-to-bow residuals](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run009/s5_relation_residuals.csv) · [Double-swap interactions](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run010/all8_interaction_summary.csv)

[![Four N40 backgrounds, 28 variants. Changes in bow versus changes in C11 lie close to the unit-slope reference. Either sign of change counts for direction agreement.](assets/research-portal/light/delta-scatter.svg#gh-light-mode-only)](assets/research-portal/light/delta-scatter.svg#gh-light-mode-only)
[![Four N40 backgrounds, 28 variants. Changes in bow versus changes in C11 lie close to the unit-slope reference. Either sign of change counts for direction agreement.](assets/research-portal/dark/delta-scatter.svg#gh-dark-mode-only)](assets/research-portal/dark/delta-scatter.svg#gh-dark-mode-only)

<a name="timeline"></a>

## 02 · Research Timeline

<p align="center">
  <a href="assets/research-timeline/research_timeline_en.svg"><img src="assets/research-timeline/research_timeline_en.svg" width="840" alt="RL-LAM-ScanOpt Research Evolution and International Collaboration timeline: April–June 2026 (Completed) Two-Level FEA Teacher Architecture and Reinforcement Learning Exploration with Brunel University of London and Institute of Automation, Chinese Academy of Sciences; September 2026 (Research Milestone) Agent-Assisted Scientific Discovery at Brunel University of London; June 2026 – Present (In Progress) laser additive manufacturing experimental validation with Tsinghua University; Future Work (Planned) proposed neutron diffraction residual stress measurements with ISIS Neutron and Muon Source, UK, and CEAM, Dongguan."></a>
</p>
<!-- AGENT-READABLE DIAGRAM SUMMARY: RL-LAM-ScanOpt Research Evolution & International Collaboration Timeline (V2.5)
- April–June 2026 | Completed | Two-Level FEA Teacher Architecture: Developed a two-level FEA teacher architecture combining surrogate-based screening with high-fidelity thermo-mechanical simulations for physics-based evaluation and learning feedback. Institutions: Brunel University of London; Institute of Automation, Chinese Academy of Sciences.
- April–June 2026 | Completed | Reinforcement Learning Exploration: Explored laser scanning strategies through reinforcement learning and compared their performance against conventional engineering strategies across different track counts. Institutions: Brunel University of London; Institute of Automation, Chinese Academy of Sciences.
- September 2026 | Research Milestone | Agent-Assisted Scientific Discovery: Investigated how directional plastic strain quantitatively connects laser scanning history to residual distortion through agent-assisted scientific reasoning. Primary institution: Brunel University of London.
- June 2026 – Present | In Progress | Experimental Validation: Laser additive manufacturing experiments are currently under way to test numerical predictions and the physical mechanisms identified through agent-assisted scientific discovery (ongoing; validation is not yet completed and no experimental measurements are reported here). Institution: Tsinghua University.
- Future Work | Planned | Residual Stress Measurement: Planned neutron diffraction measurements to investigate internal residual stress distributions and further assess numerical predictions (proposed collaboration; no formal beamtime or experimental approval is implied). Proposed collaboration: ISIS Neutron and Muon Source, UK; CEAM, Dongguan.
-->

<a name="evolution"></a><a name="how-the-research-evolved-across-five-stages"></a>

## 03 · Technical Evolution

This repository traces an evolving scientific investigation rather than a single static benchmark. We started in a fast thermal-memory grid to prototype sequential reinforcement learning for scan planning. Reward decomposition clarified that an uncalibrated thermal proxy cannot substitute for thermo-mechanical evaluation, motivating a two-level Abaqus FEA teacher architecture first at fixed N32 and then across four native track counts—where both active-learning surrogates and terminal-reward MaskablePPO achieved substantial distortion reductions relative to conventional raster scanning. Stage 4 examined the numerical boundaries of material activation, fixtures, and time-step sensitivity before Stage 5 shifted from *finding* low-distortion paths to *explaining* them—combining controlled perturbations with agentic collaboration to link directional plastic strain quantitatively to cooled shape.

[![Two parallel histories, from a thermal proxy to a field-based mechanism study, and from conventional search to hypothesis review with human-authorised solves.](assets/research-portal/light/research-evolution.svg#gh-light-mode-only)](assets/research-portal/light/research-evolution.svg#gh-light-mode-only)
[![Two parallel histories, from a thermal proxy to a field-based mechanism study, and from conventional search to hypothesis review with human-authorised solves.](assets/research-portal/dark/research-evolution.svg#gh-dark-mode-only)](assets/research-portal/dark/research-evolution.svg#gh-dark-mode-only)

| Stage and entry point | Scientific question and turning point | Core methodology |
|---|---|---|
| [Stage 1 · Early exploration](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/README.md) | A fast thermal-memory grid enabled sequential RL prototyping; reward decomposition clarified the limits of uncalibrated proxy scores and motivated a two-level proxy–FEA teacher architecture. | Stripe environment, heuristic controls, and early MaskablePPO prototypes. |
| [Stage 2 · Fixed N](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/stage2/fixed-n-optimisation) | Which 32-track permutations genuinely reduce cooled distortion in thermo-mechanical FEA? Strong odd–even baselines, a decisive label fix, and masked-domain tests refined the objective. | Engineering rules, Method C, surrogate screening, GNN/RL proposals, and automated ODB extraction. |
| [Stage 3 · Variable N](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/stage3/variable-n-optimisation-and-rl) | How do surrogates, graph models, and RL perform when track count and specimen geometry vary together? All 320 FEA-evaluated PPO sequences improved on conventional raster baselines (77.6%–87.9% best-case U2 reduction), while active-learning surrogate search achieved the lowest observed U2 at every track count. | Active learning, line-graph GNNs, next-track imitation, masked actions, and terminal-reward PPO. |
| [Stage 4 · Physical modelling](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/stage4/physical-modelling-and-diagnostics) | Can element activation replace prescribed heating of pre-existing partitions? Full 32-drop activation stalled numerically, turning supports and time resolution into focused diagnostic studies. | Single-drop deposition, four-arm solver interventions, and paired N24 support analysis. |
| [Stage 5 · Scientific discovery](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/stage5/agentic-scientific-discovery) | How does scan history govern cooled bow? Time reversal, reflection, and double swaps uncovered the quantitative `PE11`–`C11`–bow relation and large spatio-temporal cancellation. | Historical database mining, controlled field contrasts, and AgentHub multi-role collaboration. |

<a name="methodology"></a>

## 04 · Research Methodology

<a name="question"></a>

### Research Motivation and Core Questions

A laser visits a fixed set of tracks once each. Teaching a controller to cover every track is easy; teaching it to leave the cooled metal flat and low in residual tension is a much harder problem.

That engineering challenge launched the project. Early prototypes fed a compact thermal-memory map to an RL agent with per-step feedback, demonstrating reliable end-to-end path coverage while establishing that physics-grounded mechanical evaluation was essential to guide low-distortion scan orders.

Over five stages, the work converged on two connected questions:

- **Optimisation:** *Across a factorial search space, which permutations justify an expensive thermo-mechanical FEA solve?* We tested engineering heuristics, supervised surrogates, graph neural networks, behavioural cloning, and MaskablePPO first at fixed N32 and then across four native track counts.
- **Physics:** *Once the part cools completely, what imprint of scan history remains inside the material?* After mapping the numerical behaviour of deposition, clamping, and time increments, controlled reversals, reflections, and local swaps established a quantitative link from the final axial plastic-strain field to signed bow. The quantitative findings currently published in this repository come from thermo-mechanical FEA; laser additive manufacturing experimental validation is in progress with Tsinghua University (June 2026 – Present), alongside planned neutron diffraction measurements of internal residual stress.

With track positions, material properties, geometry, fixtures, and heating schedule fixed, the sole decision variable is the visiting order $\pi$ —a permutation whose search space grows factorially with track count $N$:

$$
\pi=(a_1,\ldots,a_N),\qquad \lbrace a_1,\ldots,a_N\rbrace=\lbrace 0,\ldots,N-1\rbrace,\qquad |\Omega_N|=N!,\qquad 32!\simeq2.63\times10^{35}.
$$

Three focused questions hold the five stages together:

1. Which engineering rules or learned generators yield low-distortion scan orders under thermo-mechanical FEA?
2. Can sequence descriptors preserve enough of the local preheat, restraint, and prior plasticity encountered by the next pass—and how cleanly do time reversal and spatial reflection separate directional physics from undirected path statistics?
3. Within a fixed numerical background, can a signed spatial projection of the plastic-strain field explain both the direction and magnitude of bow changes, and how do paired local edits interact across space and time?

[![Schematic of the same tracks visited in different orders and the feedback from FEA teacher labels to surrogate selection.](assets/research-portal/light/order-and-teacher.svg#gh-light-mode-only)](assets/research-portal/light/order-and-teacher.svg#gh-light-mode-only)
[![Schematic of the same tracks visited in different orders and the feedback from FEA teacher labels to surrogate selection.](assets/research-portal/dark/order-and-teacher.svg#gh-dark-mode-only)](assets/research-portal/dark/order-and-teacher.svg#gh-dark-mode-only)

*Schematic: reordering track visits alters local preheat, subsequent yielding, and stress redistribution; temperature, stress, and plastic-strain histories co-evolve throughout the build.* [FE assumptions](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/FEA_METHODS.md)

<a name="environment"></a>

### The First RL Problem: Choosing the Right Unit of Action

Reinforcement learning fits scan planning naturally because each deposited pass changes the thermal state faced by the next decision. Our earliest prototype placed a TWI-shaped target on a 64 × 64 grid and fed three channels to the policy: the target mask, already-visited cells, and a clipped, normalised thermal-memory map. Even when two trajectories visit the exact same set of cells, visiting them in different orders produces distinct thermal maps. [Original project plan](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/PROJECT_PLAN.md) · [Prototype work log](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/WORK_SUMMARY.md) · [Stripe environment](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/rl/env_scan.py)

Stepping cell by cell operated at a finer scale than a real laser pass. Moving to a **stripe environment** grouped contiguous target cells along each vertical column into a single discrete action. Selecting an unvisited stripe swept deterministically through its cells, depositing a Gaussian heat footprint, diffusing across a zero-padded 3 × 3 neighbourhood (mixing coefficient 0.08), and decaying heat with retention factor 0.96 before returning one scalar reward. These grid values acted as a fast computational thermal-memory proxy for prototyping rather than calibrated temperature or stress. [Stripe environment](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/rl/env_scan.py) · [Thermal update](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/core/thermal.py)

An action mask restricted moves to valid, unvisited stripes; episodes ended on full coverage, exhaustion of valid moves, five invalid choices, or twice the stripe count in steps. Trained with a convolutional MaskablePPO policy over 1,792 episodes, the agent achieved 100% coverage—matching all baselines—and reduced the thermal-proxy peak relative to raster (0.512 versus 0.555), while remaining above random (0.292) and cool-first greedy (0.326) baselines. This initial benchmark motivated a systematic reward-signal analysis to align policy incentives with physical distortion metrics. [Training entry](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/rl/train_maskable_ppo.py) · [Comparison and training snapshot](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/training_results_stripe.md) · [Stripe prototype summary (100,000 steps)](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/WORK_SUMMARY.md)

In the earlier 64 × 64 grid prototype, each action selected one cell. The [training script](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/0f9b1caeaa76dd9cdfd74fa9b9d560ed328ebdaa/rl/train_maskable_ppo.py) used seed 42. Its [cell-level checkpoint](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/0f9b1caeaa76dd9cdfd74fa9b9d560ed328ebdaa/assets/models/maskable_ppo_twi.zip) records **50,176 steps** and the training snapshot lists [59 episodes](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/0f9b1caeaa76dd9cdfd74fa9b9d560ed328ebdaa/training_results.md). We report this run separately from the 100,000-step stripe run in the work summary. Both precede Stage 3.

[![Illustrated target, visited and thermal channels beside the stripe legality rule. The grid is schematic.](assets/research-methods/light/environment.svg#gh-light-mode-only)](assets/research-methods/light/environment.svg#gh-light-mode-only)
[![Illustrated target, visited and thermal channels beside the stripe legality rule. The grid is schematic.](assets/research-methods/dark/environment.svg#gh-dark-mode-only)](assets/research-methods/dark/environment.svg#gh-dark-mode-only)

<a name="reward"></a>

### Reward Diagnostics and Transition to Physics-Grounded Feedback

To understand how each reward component shaped early stripe-level policies, Stage A refactored the initial composite reward (used in the 1,792-episode snapshot: cumulative coverage weighted 1.0, whole-map variance 0.5, peak heat 0.1, reciprocal bonuses for small local temperature differences 0.25 and low hotspot clustering 0.2, and −100 for invalid moves) into an itemised breakdown separating coverage and completion from peak heat, variance, local reheat, and travel distance (with −5 for invalid moves and a zero-weight placeholder for support risk). [Stripe snapshot reward](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/79a2dc270d9b7339ece29355239d89b350959b81/rl/env_scan.py) · [First itemised reward implementation](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/080550238dee388647cc734369ad087e085cf309/core/reward.py) · [Reward implementation](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/core/reward.py) · [Per-term observations](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/assets/models/diagnostics_reward_terms_contribution_summary.csv)

| Reward term | Default weight | Quantity evaluated on a legal move |
|---|---:|---|
| Coverage / completion | +1 / +8 | New cells covered by this action / full pattern completion |
| Peak / variance | −0.8 / −1.0 | Post-action maximum and variance of target-domain heat |
| Local reheat | −1.2 | Mean pre-action heat inside a local window around the representative cell |
| Travel | −0.3 | Distance between consecutive action centres divided by grid diagonal |

Across 20 masked-random rollouts (seeds 100–119), **coverage and completion accounted for 68.7% of total absolute reward**, thermal terms for 25.1%, and travel for 6.2%. In addition, isolated stripe actions (averaging 15.89 cells, range 4–24) raised the peak proxy heat by about 0.4803 with a standard deviation of only **0.0001** across candidates, providing limited per-step thermal discrimination and favouring locally adjacent sweeps (early-window adjacency **0.944**, versus 0.059 for random and 0.000 for a distance-aware heuristic). [Reward breakdown](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/assets/models/diagnostics_reward_signal_summary.txt) · [Single-stripe test](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/assets/models/diagnostics_stripe_action_impact_summary.txt) · [Clustering test](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/assets/models/diagnostics_policy_clustering_summary.txt)

<details>
<summary>Intermediate proxy-environment iterations (reweighting, action granularity, and look-ahead diagnostics)</summary>

- **Reweighting terms:** Raising local reheat to 1.44 and travel to 0.45 widened the return separation between the distance-aware rule and random from 75.743 to 102.647. [Weight calibration](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/assets/models/reward_calibration_interpretation.txt)
- **Refining action granularity:** Splitting stripes into six segments—or exposing stripe, start, and length choices, or directional primitives—maintained full coverage with zero invalid moves; the six-segment PPO smoke run improved over random by +0.6% in total return, while directional primitives reduced mean affected cells from 2.67 to 1.91 with a thermal reward share of 0.227 (versus 0.261). [Segment test](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/assets/models/variable_segment_diagnostics_summary.txt) · [Six-part policy evaluation](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/assets/models/ppo_smoke_segment6_verdict.txt) · [Directional-action comparison](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/assets/models/directional_primitive_action_verdict.txt)
- **Look-ahead selector check (April 22 record):** Testing an 11-channel preview design (three state planes, four candidate previews, four score planes) showed 0.525 agreement between the lowest preview score and the globally coolest choice, with a mean score margin of 0.0292 (tenth percentile: zero). Rollout prefix completion yielded a median best-to-second margin of 0.214 and cross-restart pairwise consistency of 0.556, with margins narrowing from 0.751 early to 0.215 mid-episode and 0.036 late (values preserved in that contemporary report). Proxy-only selector training was paused at this point in favour of FEA-grounded evaluation. [April 22 diagnostic record](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/TODAY_SUMMARY_2026-04-22.md)

</details>

These diagnostics established a clear engineering conclusion: **controlling cooled part distortion requires thermo-mechanical physical feedback rather than further tuning of an uncalibrated thermal proxy.** That finding motivated the transition to the two-level FEA teacher architecture.

[![20 random masked rollouts: 68.7% progress, 25.1% thermal and 6.2% travel in absolute reward. The later terminal reward is identified separately.](assets/research-methods/light/reward.svg#gh-light-mode-only)](assets/research-methods/light/reward.svg#gh-light-mode-only)
[![20 random masked rollouts: 68.7% progress, 25.1% thermal and 6.2% travel in absolute reward. The later terminal reward is identified separately.](assets/research-methods/dark/reward.svg#gh-dark-mode-only)](assets/research-methods/dark/reward.svg#gh-dark-mode-only)

<a name="bilevel"></a>

### Two-Level Architecture: Spending FEA Budget Where It Counts

A fast proxy can step through many low-cost transitions, whereas a thermo-mechanical solver must integrate an entire heating-and-cooling schedule. The two-level architecture joins them at the level of a **complete scan permutation**. The LDED adapter exchanges full orders alongside geometry and process metadata—in the initial N32 export, a 100 × 40 mm working plane, 96 × 36 mm footprint, 3 mm pitch, and 36 mm track length (3.6 s per track at nominal 10 mm/s; the later N40 teacher uses its own 2D strip geometry and timing). [Adapter specification](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/docs/lded_fea_teacher_pipeline.md)

To probe where cheap thermal rankings held up or broke down, the first **46-order N32 export** was deliberately stratified: 7 engineering anchors, 10 proxy-best, 5 proxy-worst, 8 ambiguous, 8 diverse-random, and 8 locally perturbed orders. Across all 46 entries, the old thermal proxy saturated at peak heat 1.0 with nearly identical final variance (~0.054540)—confirming why anchors and ambiguous pairs were vital to expose blind spots. Once Abaqus solved a batch and returned physical metrics, the outer loop calibrated the inner screening model to guide the next budget allocation. [Export composition](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/assets/fea_teacher_pool_lded_32track/fea_teacher_pool_summary.txt) · [Adapter specification](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/docs/lded_fea_teacher_pipeline.md)

An early masked-teacher **design proposal** sketched dense travel and recent-neighbour penalties during an episode, followed by a terminal score relative to a matched-mask baseline combining normalised U3, plastic area above `PEEQ > 0.002`, residual Mises stress, and preheat variance. As production moved onto 2D plane-strain teachers, labels standardised on in-plane vertical displacement `U2`, and the Stage 3 `MaskablePPO` environment simplified intermediate legal rewards to zero so policy updates tracked terminal physics-grounded surrogate ranks cleanly. [Masked reward proposal](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/docs/stage2_reward_design_masked_teacher.md)

[![Inner permutation screening and sparse teacher evaluation, with the six strata in the first 46-entry export.](assets/research-methods/light/bilevel.svg#gh-light-mode-only)](assets/research-methods/light/bilevel.svg#gh-light-mode-only)
[![Inner permutation screening and sparse teacher evaluation, with the six strata in the first 46-entry export.](assets/research-methods/dark/bilevel.svg#gh-dark-mode-only)](assets/research-methods/dark/bilevel.svg#gh-dark-mode-only)

<a name="teacher"></a>

### Turning a Permutation into a Reliable Abaqus Label

Using FEA outputs as machine-learning labels requires strict alignment across four elements: case identity, physical model, thermal load schedule, and metric definition. In the native variable-N series, each track count starts from its own baseline CAE model and journal, mapping the permutation onto physical track partitions step by step. For $N=12, 16, 24, 40$, the 2D strips measure 28, 36, 52, and 84 mm in length (all 3 mm deep), meshed with 336, 432, 624, and 1,008 coupled CPE4T elements respectively. Changing $N$ therefore alters the underlying specimen geometry alongside sequence length. [Native case generator](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/scripts/stage3/generate_probe60_from_sanity_base_nogui.py) · [Model and supports](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/FEA_METHODS.md)

In the documented N40 `pilot/RES0` setup, a pre-partitioned SS316L plane-strain strip with temperature-dependent properties receives volumetric heating for 0.2 s per track, cools for 3.4 s between tracks, and finishes with 1,200 s of final cooling under continuous mechanical supports and thermal boundaries. Every solve archives the permutation together with its input deck, support sets, and job metadata. Only after confirming completion through the final cooling frame do extraction scripts read nodal `U2`, plasticity, and stress fields from the ODB, storing raw physical quantities separately from downstream ranking scores. [ODB validation record](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/docs/stage3/runs/run_08_variable_n_probe60_odb_teacher_validation/RUN_08_VARIABLE_N_PROBE60_ODB_TEACHER_VALIDATION_REPORT.md) · [Model and supports](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/FEA_METHODS.md) · [Model and reliability](#fea)

An early N32 `multilag` production run underscored why end-frame checks matter: all 32 scan steps finished cleanly, only for the job to abort at the start of final cooling. With restart output disabled, neither continuation nor cooled displacement extraction was possible. A revised deck added a 10 s cooling transition and passed datacheck into execution—reinforcing the simple rule that only a completed final cooling frame enters the ranking table. With reliable physical labels in hand, the next question was straightforward: on a fixed geometry, could learned search actually outperform strong engineering rules? [Original job and restart notes](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/eca63f11c88a533d61e50b40e8da400d90fe5e40/docs/abaqus_teacher_production_run_notes.md)

[![Schematic track-to-event map for permutation (2,0,1), followed by solver completion, final-frame identity and field extraction.](assets/research-methods/light/teacher.svg#gh-light-mode-only)](assets/research-methods/light/teacher.svg#gh-light-mode-only)
[![Schematic track-to-event map for permutation (2,0,1), followed by solver completion, final-frame identity and field extraction.](assets/research-methods/dark/teacher.svg#gh-dark-mode-only)](assets/research-methods/dark/teacher.svg#gh-dark-mode-only)

<a name="search"></a>

### Fixed N (N32): Getting the Physical Target Right and Beating Strong Baselines

#### Engineering controls, graph models, and a decisive label fix

Holding geometry fixed at N32 put every generator on a level playing field. Classical benchmarks—raster, odd–even interlacing, center-out, edge-in, and greedy maximin—were evaluated alongside Method C, a heuristic scoring remaining legal moves by spatial separation, recently heated neighbours, and dispersion. Comparisons spanned both full 32-track builds and matched active masks (where rerunning a rule on remaining tracks behaves differently from filtering an existing permutation). [Stage 2 summary](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/426d75547c6cd3e5550e2d9d7511c6e9f7bd8854/docs/stage2/STAGE2_FINAL_SUMMARY.md) · [Key results](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/426d75547c6cd3e5550e2d9d7511c6e9f7bd8854/docs/stage2/STAGE2_KEY_RESULTS_TABLE.csv)

Three locally archived Stage 2 pools show how much screening preceded FEA. Method C recorded 241 proxy scores for 163 distinct orders. The RL component v2 overnight shortlist contained 1,530 scored rows for 1,500 orders, and conservative RLU2 screening covered 1,578 rows for 1,578 orders. Each count is deduplicated within its own pool and kept separate from the FEA evaluations below.

One principle stood out throughout Stage 2: **the exact definition of the physical label steers the entire optimisation.**

- Adding a preheat checkpoint to the final-field objective over the same 48 permutations shifted the top rank from `mc_extra_001` to `mc_extra_016`, and moved Method C's top-ten presence from 10 to 9.
- On the modelling side, we explored two distinct formulations: whole-order screening via graph regression and pairwise ranking (in Run44, mean-pooled GCN and GraphSAGE regressing teacher metrics via MSE, plus pairwise GraphSAGE predicting preference logits) versus step-by-step imitation from expert prefixes (where autoregressive errors compound once a policy supplies its own prefix).
- When Run32's shortlist of 20 candidates showed a Spearman correlation of only **0.0301** between surrogate and teacher scores, we inspected the extraction pipeline before scaling up training. A later label audit in Run59a found that early displacement scores included displacement magnitude. In that audit, the old `predicted-U` had a Spearman correlation of **−0.4121** against pure vertical displacement (`pure U2`). Retraining on the corrected `pure U2` label lifted historical validation correlation to **0.9286**—paving the way for Run63's `RLU2M_A28_V01` to reach **47.092337 µm**. [Archived implementation and case provenance](docs/METHOD_LINEAGE.md) · [Stage 2 summary](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/426d75547c6cd3e5550e2d9d7511c6e9f7bd8854/docs/stage2/STAGE2_FINAL_SUMMARY.md) · [Key results](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/426d75547c6cd3e5550e2d9d7511c6e9f7bd8854/docs/stage2/STAGE2_KEY_RESULTS_TABLE.csv)

#### What the corrected N32 teacher ranked

After the label fix, Stage 2 ranked complete N32 runs by **pure U2** (max minus min of cooled nodal vertical displacement U2 inside the reference region $x\geq 0.004$ m), guarded plasticity with `PEEQ` P99, and tracked a secondary dimensionless top-band tensile metric, `SurfaceT` (combining a normalised tensile principal-stress percentile with an exceedance fraction).

| N32 scan strategy or candidate | Observed FEA pure U2 (µm) |
|---|---:|
| Raster (left → right) | 985.8571 |
| Odd–even interlaced | 99.7175 |
| Center-out | 1135.5641 |
| Edge-in | 1011.5247 |
| Greedy maximin | 148.75257 |
| **RLU2M_A28_V01** | **47.092337** |

Three engineering takeaways stand out from the N32 dataset. First, **odd–even interlacing is already a strong baseline** (99.72 µm—an 89.9% reduction relative to raster); across six matched masks, Method C outperformed raster on five masks while remaining above the strongest deterministic control. Second, across **9 engineering baselines and 234 GNN/RL-family candidates** with comparable full-32 labels, the learning-assisted search candidate `RLU2M_A28_V01` reduced cooled vertical displacement range by **95.2%** relative to raster and by **52.8%** below odd–even—reflecting the lower-distortion region reachable through surrogate- and graph-assisted search under a broader evaluation budget. Third, directly transferring the full-32 displacement threshold (78.362 µm) to 40 masked sub-domains yielded 0/40 jointly feasible cases (28/40 satisfied the PEEQ threshold), showing that engineering acceptance bounds should be calibrated to the active domain.

Seeing that gain at N32 raised the next practical question: would these surrogates, graph models, and RL policies hold up when track count and specimen size changed together? [Key quantitative record](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/426d75547c6cd3e5550e2d9d7511c6e9f7bd8854/docs/stage2/STAGE2_KEY_RESULTS_TABLE.csv) · [Per-order N32 legacy rows](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_run_78_final_evidence_freeze_package/FROZEN_stage3_combined552_plus_N32_teacher_dataset.csv)

[![Stage 2 observed final displacement ranges under the corrected N32 metric; odd–even is a strong engineering control and the compared families have unequal budgets.](assets/research-portal/light/fixed-n-comparison.svg#gh-light-mode-only)](assets/research-portal/light/fixed-n-comparison.svg#gh-light-mode-only)
[![Stage 2 observed final displacement ranges under the corrected N32 metric; odd–even is a strong engineering control and the compared families have unequal budgets.](assets/research-portal/dark/fixed-n-comparison.svg#gh-dark-mode-only)](assets/research-portal/dark/fixed-n-comparison.svg#gh-dark-mode-only)

<a name="learning"></a>

### Variable N: Surrogates, Graph Models, Imitation, and MaskablePPO

Stepping beyond fixed N32 meant handling varying sequence lengths and shifting specimen geometries at once. Stage 3 seeded four native track counts (N12, N16, N24, N40) with 15 teacher evaluations each in Probe60, then compared several approaches. For whole-order regressors, leave-one-N-out rank correlation tested transfer across track counts, and top-k overlap measured recovery of the best designs in an evaluated pool:

- **Active-learning tree surrogates:** Supervised regressors took complete orders, track count $N$, and path descriptors such as jump statistics to predict teacher-derived targets, while active learning split each Abaqus batch across high predicted performance, model disagreement, structural novelty, and calibration controls. On the initial 60-case probe, ExtraTrees with family and handcrafted features achieved a leave-one-N-out macro Spearman of **0.76786** and a mean top-five overlap of **3.75** on `target_reward_mean_all` (with later rounds shifting toward targeted within-N calibration). [Probe60 validation](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/docs/stage3/runs/run_11_variable_n_surrogate_reward_model_validation/RUN_11_VARIABLE_N_SURROGATE_REWARD_MODEL_VALIDATION_REPORT.md) · [Teacher-budget design](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/docs/stage3/runs/run_23_combined108_active_learning_coverage_calibration_design/RUN_23_COMBINED108_ACTIVE_LEARNING_COVERAGE_CALIBRATION_DESIGN_REPORT.md)
- **Line-graph GNN regression:** While the early Run06b "graph pointer" probe was a non-trained heuristic (`training_performed=false`), Run26 trained a three-layer message-passing GNN on `combined108`—encoding nine node features per track (including position and visit time), mean-pooling across the spatial line graph, concatenating ten global order features, and regressing scalar reward with Adam and smooth L1 loss. It reached 0.8165 leave-one-N-out macro Spearman (mean top-five overlap 2.0) on `combined108`; on the larger `combined172` cohort in Run29, ExtraTrees led at **0.8451** versus **0.7445** for the GNN. On that cohort, the tree ensemble ranked candidates more accurately. [Heuristic probe](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/src/experiments/run_06b_variable_n_graph_pointer_policy_probe_training.py) · [Run26 training code](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/scripts/stage3/run_26_gnn_graph_pointer_policy_candidate_generation.py) · [Run29 comparison](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/docs/stage3/runs/run_29_combined172_surrogate_gnn_hybrid_policy_update_and_candidate_generation/RUN_29_COMBINED172_SURROGATE_GNN_HYBRID_POLICY_UPDATE_AND_CANDIDATE_GENERATION_REPORT.md)
- **Masked next-track imitation (`PointerPolicy`):** Under the archive name "Graph Pointer", Run26 also trained a compact masked behavioural-cloning baseline—a shared MLP (10 → 64 → 64 → 1 with ReLU) scoring each track from ten state features (position, visited status, previous track, step index), without graph attention or full ordered-prefix encoding. Trained for 30 epochs on recorded prefixes with cross-entropy weighted by `0.25 + 1.75 × order reward`, it rolled out autoregressively at generation time. (The subsequent 64 teacher evaluations in Run27 drew from the earlier Run23/24 shortlist rather than Run26 rollouts.) [Run26 training code](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/scripts/stage3/run_26_gnn_graph_pointer_policy_candidate_generation.py) · [Run27 teacher cohort](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/docs/stage3/runs/run_27_shortlist64_odb_teacher_validation/RUN_27_SHORTLIST64_ODB_TEACHER_VALIDATION_REPORT.md)

[![Comparison of rule-based next-track choice, whole-order regression, prefix-conditioned imitation and terminal-reward policy training.](assets/research-methods/light/algorithms.svg#gh-light-mode-only)](assets/research-methods/light/algorithms.svg#gh-light-mode-only)
[![Comparison of rule-based next-track choice, whole-order regression, prefix-conditioned imitation and terminal-reward policy training.](assets/research-methods/dark/algorithms.svg#gh-dark-mode-only)](assets/research-methods/dark/algorithms.svg#gh-dark-mode-only)

<details>
<summary>Candidate search across 14 rounds before PPO</summary>

Across 14 scored candidate tables from Run12 to Run73, surrogate regression, GNN and hybrid screening produced **127,111 scored rows** covering **108,891 distinct (track count, scan order) pairs**. An updated model could score an order again. The linked counts are rows per round, including auxiliary N32 candidates. We keep these separate from the PPO pools and FEA evaluations.

- [Run12 (5,055)](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_run_12_offline_surrogate_screened_candidate_generation/run12_candidate_pool_scored.csv) · [Run18 (7,303)](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_run_18_combined80_surrogate_screened_candidate_generation/run18_candidate_pool_scored.csv) · [Run23 (7,651)](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_run_23_combined108_active_learning_coverage_calibration_design/run23_candidate_pool_scored.csv) · [Run26 (6,277)](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_run_26_combined108_gnn_graph_pointer_policy_candidate_generation/run26_gnn_candidate_pool_scored.csv)
- [Run29 (7,273)](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_run_29_combined172_surrogate_gnn_hybrid_policy_update_and_candidate_generation/run29_hybrid_candidate_pool_scored.csv) · [Run33 (9,600)](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_run_33_combined172_plus_N32_balanced_surrogate_gnn_candidate_generation/run33_candidate_pool_scored.csv) · [Run38 (8,952)](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_run_38_combined204_and_combined204_plus_N32_model_update_candidate_generation/run38_candidate_pool_scored.csv) · [Run43 (9,000)](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_run_43_combined264_constrained_N24_N40_reward_balanced_candidate_generation/run43_candidate_pool_scored.csv)
- [Run48 (11,000)](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_run_48_combined296_stricter_constrained_N24_N40_candidate_generation/run48_candidate_pool_scored.csv) · [Run53 (13,000)](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_run_53_combined328_calibrated_N24_N40_batch64_candidate_generation/run53_candidate_pool_scored.csv) · [Run58 (11,000)](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_run_58_combined392_model_update_N24_N40_evidence_freeze_and_N40_focused_candidate_generation/run58_candidate_pool_scored.csv) · [Run63 (10,000)](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_run_63_combined432_model_update_N24_N40_evidence_freeze_and_N12_N16_recovery_candidate_generation/run63_candidate_pool_scored.csv)
- [Run68 (12,000)](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_run_68_combined480_model_update_smallN_recovery_candidate_generation/run68_candidate_pool_scored.csv) · [Run73 (9,000)](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_run_73_combined520_model_update_final_smallN_diagnostic_candidate_generation/run73_candidate_pool_scored.csv)

</details>

<a name="ppo-training"></a>

#### MaskablePPO with sparse terminal surrogate rewards

Taking the last retained checkpoint of each of five Stage 3 MaskablePPO runs gives **1,162,208 environment steps during training**. The policy selects one track per step. A surrogate scores the completed scan order. We selected **320 PPO candidates** for Abaqus simulations through final cooling.

<details>
<summary>Training steps, candidate scores and FEA selection</summary>

| Training record | Tracks | Steps recorded |
| --- | --- | ---: |
| [v01 mixed](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_ppo_rl_lam_fea_addendum_v01/ppo_training/reports/ppo_training_summary.json) | 12 / 16 / 24 / 40 | 200,352 |
| [v02 targeted](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_ppo_rl_lam_fea_addendum_v02_targeted_N24_N40/ppo_training_v02/v02_ppo_training_summary.json) | 24 | 300,032 |
| [v02 K2 after resuming](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_ppo_rl_lam_fea_addendum_v02_targeted_N24_N40/stageK2_n40_completion/tables/stageK2_n40_training_summary.json) | 40 | 500,384 |
| [v03 interrupted checkpoint](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_ppo_rl_lam_fea_addendum_v03_lex_primary_N24_N40/ppo_training_v03/v03_ppo_training_summary.json) | 24 | 100,000 |
| [v03 short run](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_ppo_rl_lam_fea_addendum_v03_lex_primary_N24_N40/ppo_training_v03/v03_ppo_training_summary.json) | 40 | 61,440 |

Training used seed 20260623 for v01, 20260624 for v02 and K2, and 20260627 for v03. The 500,384 N40 steps include 100,000 initial steps and 400,384 resumed steps ([continuation report](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/docs/stage3_ppo_rl_lam_fea_addendum_v02_targeted_N24_N40/PPO_V02K2_N40_COMPLETION_AND_BATCH32_REPORT.md)). The interrupted v03 N24 run contributes its saved 100,000 steps. Deferred seeds and the earlier stripe prototype are excluded.

**From episodes to candidates.** Each internal evaluation episode completes a scan order. Candidate generation records a surrogate score for screening. The columns link to the separate records.

| Run | Episodes | Scores | Unique orders |
| --- | ---: | ---: | ---: |
| v01 | [160](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_ppo_rl_lam_fea_addendum_v01/ppo_training/tables/ppo_internal_eval_orders.csv) | [2,112](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_ppo_rl_lam_fea_addendum_v01/ppo_candidate_generation/rollout_pool/ppo_generated_rollout_pool.csv) | 1,094 |
| v02 | [402](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_ppo_rl_lam_fea_addendum_v02_targeted_N24_N40/ppo_training_v02/tables/v02_internal_eval_by_N_seed.csv) | [1,026](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_ppo_rl_lam_fea_addendum_v02_targeted_N24_N40/candidate_generation_v02/rollout_pool/v02_ppo_rollout_pool.csv) | 943 |
| K2 | [501](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_ppo_rl_lam_fea_addendum_v02_targeted_N24_N40/stageK2_n40_completion/tables/stageK2_n40_internal_eval_by_seed.csv) | [3,001](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_ppo_rl_lam_fea_addendum_v02_targeted_N24_N40/stageK2_n40_completion/rollout_pool/stageK2_n40_ppo_rollout_pool.csv) | 2,998 |
| v03 | [2,002](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_ppo_rl_lam_fea_addendum_v03_lex_primary_N24_N40/ppo_training_v03/tables/v03_internal_eval_by_N_seed.csv) | [282](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_ppo_rl_lam_fea_addendum_v03_lex_primary_N24_N40/candidate_generation_v03/rollout_pool/v03_ppo_rollout_pool.csv) | 282 |

The four batches contain **3,065 complete internal evaluation episodes**. Their candidate pools contain **6,421 scored rows** for **5,317 distinct (track count, scan order) pairs**. The two sets overlap. For example, all 501 K2 evaluation orders appear in the N40 candidate pool, from which 16 went to FEA in that batch.

**From candidates to FEA.** The final expansion reused those 5,317 pairs and sampled another 118 records for N12 and N16 with the v01 checkpoint. Only 65 pairs were new. The resulting [expansion pool](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_ppo_final_expansion_224_to_320/rollout_pools/ppo_final_expansion_rollout_pool.csv) contained **5,435 records with surrogate scores**. Grouping by track count and the actual scan order (`n`, `order_json`) gives **5,382 distinct combinations**. The [224 candidates selected from this pool](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/docs/stage3_ppo_final_expansion_224_to_320/PPO_FINAL_EXPANSION_STAGEV_ODB_TEACHER_METRIC_EXTRACTION_REPORT.md) joined three earlier batches of 32 to form the 320 PPO cases evaluated by FEA.

**Beyond the training sizes.** In Stage Y, masking the unused actions of the 40-action policy yielded [2,048 distinct N32 orders with surrogate scores](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_policy_extrapolation_N32_N64_predicted_optima/rollouts/N32_policy_inference_rollout_pool.csv). Stage Y2 mapped [173 of those seed orders](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_policy_lift_N64_from_N32_PPO_motifs/tables/N32_seed_orders_for_N64_lift.csv) to [1,905 distinct N64 candidates](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_policy_lift_N64_from_N32_PPO_motifs/tables/N64_policy_lift_generated_pool.csv) by lifting N32 patterns. This mapping did not run a 64-action policy. Both explorations reused existing models without adding training steps or Abaqus evaluations.

</details>

- **Observation design and terminal feedback (v01):** A padded 483-scalar vector encodes normalised $N$, step index, previous track, 40 visited flags, 40 legality flags, and ten features per track slot. Action masks prevent repeats and padding choices (explicitly illegal moves terminate with −100). Every valid intermediate move returns **zero** reward; only upon completion does a clipped supervised regressor score the full permutation, with 200,352 cumulative training steps and 4,394 episodes logged in the resumed portion of v01. Because visited flags are unordered, prefixes `(0, 1, 2)` and `(1, 0, 2)` look identical to the policy even though the terminal scorer sees the full order—an instructive structural clue for future sequence-aware RL architectures. [Permutation environment](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/stage3_ppo_rl_lam_fea_addendum_v01/src/ppo_scan_order_env.py) · [Terminal reward wrapper](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/stage3_ppo_rl_lam_fea_addendum_v01/src/ppo_surrogate_env_wrapper.py)
- **Within-N targets and targeted refinement (v01 → v03):** v01 converted each teacher metric into a higher-is-better within-N rank score, forming `reward_lex_u2_peeq_surfacet` (`U2 + 0.1 × PEEQ + 0.01 × SurfaceT`, where secondary terms can still nudge scalar rank) fitted with a rank-selected `HistGradientBoostingRegressor`. v02 trained targeted fixed-N policies for N24 and N40, while v03 introduced top-k lexicographic bonuses and historical-percentile soft gates (acting as training penalties rather than hard physical feasibility guarantees). Stage W ranked the 320 PPO cases by the simulated `(U2, PEEQ, SurfaceT)` tuple in lexicographic order. [v01 rank targets](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/stage3_ppo_rl_lam_fea_addendum_v01/src/surrogate_reward_targets.py) · [Regressor selection](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_ppo_rl_lam_fea_addendum_v01/surrogate_reward_model/reports/surrogate_reward_model_selection_audit.json) · [Training receipt](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_ppo_rl_lam_fea_addendum_v01/ppo_training/reports/ppo_training_summary.json) · [Fixed-N training](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_ppo_rl_lam_fea_addendum_v02_targeted_N24_N40/ppo_training_v02/v02_ppo_training_summary.json) · [v03 targets and gates](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/stage3_ppo_rl_lam_fea_addendum_v03_lex_primary_N24_N40/scripts/stageP_v03_prepare_teacher_dataset.py) · [Expansion selection](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/stage3_ppo_final_expansion_224_to_320/scripts/stageT_select_final_expansion_224_candidates.py) · [Stage W ranking](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/stage3_ppo_final_pool_320_analysis/scripts/stageW_final_ppo_pool_320_analysis.py)

#### Hierarchical reward design and PPO gating

Does a low tensile stress proxy identify a scan order with little distortion? Comparing 552 native FEA cases within each track count, we found **15 orders with low SurfaceT but a large post-cooling U2 range**. Six showed the reverse pattern. [Grouping criteria and results](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/paper_figures/section_3_3_reward_hierarchy/section_3_3_reward_hierarchy_summary.md?plain=1#L28-L76)

The reward design therefore prioritises distortion after cooling. When the U2 range exceeds its threshold, the candidate earns less credit for low equivalent plastic strain (PEEQ). A low SurfaceT earns credit only when both distortion and plastic strain meet their screening criteria. Penalties grow with the amount by which each threshold is exceeded.

The action mask determines which track can come next. Reward gates determine how to score the completed order. Solver completion and ODB extraction checks determine which FEA results enter the comparison. These checks do not establish physical safety.

<details>
<summary>Reward formulation and implementation in v03</summary>

For a scan order $\pi$ at a fixed track count $N$, let $c_U,c_P,c_T$ denote the within-group normalised costs of the post-cooling U2 range, maximum PEEQ and field-wide tensile stress proxy SurfaceT. Lower costs are better. Omitting $N$ and $\pi$ for clarity, the design takes the form

$`\begin{aligned}
R_{\mathrm{design}} &= 1-c_U\\
&\quad +\lambda_P G_U(1-c_P)\\
&\quad +\lambda_T G_U G_P(1-c_T)\\
&\quad -\Phi_U-\Phi_P
\end{aligned}`$

$`\Phi_j=\eta_j\max(0,c_j-\tau_j),\quad j\in\{U,P\}.`$

The gates $G_U$ and $G_P$ track whether distortion and plastic strain meet their respective criteria. The weights $\lambda_P,\lambda_T$ scale the two bonuses. Once a cost exceeds its group threshold $\tau_j$, the penalty $\Phi_j$ grows linearly with the excess at a rate $\eta_j$.

**Supervised target in v03.** The implementation uses rank scores and soft gates. Within the separate N24 and N40 training groups, `reward_u2_guarded_v03` weights the U2, PEEQ and SurfaceT rank scores by 0.72, 0.20 and 0.08. Outside the best 55% for maximum PEEQ, the U2 term is multiplied by 0.55. In the bottom half for U2 range, the PEEQ term is multiplied by 0.45. SurfaceT contributes only in the best 50% for U2 and the best 60% for PEEQ. An order in the best 25% for SurfaceT but the bottom half for U2 loses another 0.35 points. The target is then clipped to $[0,1]$.

**Terminal PPO score in v03.** The surrogate combines conservative predictions for lexicographic rank, the gated target and proximity to the previous best with weights of 0.6, 0.3 and 0.1. It subtracts 0.20 if the rank prediction exceeds 0.70 while the gated prediction falls below 0.45. When a classifier is available, the terminal score combines 70% of this adjusted score with 30% of the estimated probability of placing in the top quartile by U2 or lexicographic rank. These training thresholds differ from the descriptive criteria for the 552 cases above.

[Training targets](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/stage3_ppo_rl_lam_fea_addendum_v03_lex_primary_N24_N40/scripts/stageP_v03_prepare_teacher_dataset.py#L202-L256) · [Terminal scoring](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/stage3_ppo_rl_lam_fea_addendum_v03_lex_primary_N24_N40/src/v03_lex_primary_reward_interface.py#L61-L85)

</details>

<a name="ppo-benchmark"></a>

#### Engineering benchmark and cross-method evaluation across 872 FEA solves

Across N12, N16, N24, and N40, the native teacher reports cooled full-model nodal `U2` range, maximum `PEEQ`, and a field-wide tensile stress proxy `SurfaceT` in stress units (without a geometric surface filter; comparisons stay strictly within N, while **332 legacy N32** runs are tracked separately under Stage 2 definitions). Combining Run78's **combined552** native archive with the 320 PPO candidates evaluated by FEA yields 872 teacher solves covering **862 distinct `(N, order)` pairs**. Benchmarking both families against the matched conventional raster baseline (`A01_raster_left_to_right`) under identical geometry, physical models, and metric definitions gives the following results:

| Track count $N$ | Raster baseline (`A01`) U2 (µm) | PPO runs | Best PPO U2 (µm) | PPO reduction vs raster | PPO runs below raster | Active-learning native runs | Best active-learning U2 (µm) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 12 | 131.4299 | 40 | 25.1481 | 80.9% | 40/40 | 78 | 22.0100 |
| 16 | 243.4928 | 40 | 29.5212 | 87.9% | 40/40 | 78 | 29.2608 |
| 24 | 552.3722 | 120 | 94.5350 | 82.9% | 120/120 | 190 | 29.5231 |
| 40 | 1527.0577 | 120 | 341.3935 | 77.6% | 120/120 | 206 | 45.7793 |
| **Total** | — | **320** | — | **77.6%–87.9%** | **320/320** | **552** | — |

Across four track configurations, **all 320 PPO-generated scanning sequences evaluated through finite element analysis achieved lower cooled vertical displacement ranges than their corresponding conventional raster baselines.** The best PPO-generated strategies reduced the displacement range by **77.6%–87.9%**, while active-learning-assisted surrogate search achieved the lowest observed displacement values across all four configurations (22.0100–45.7793 µm).

Comparing the two learning paradigms clarifies how they scale under a limited FEA budget. At N12 and N16, the best PPO policies approached the active-learning optima closely (25.1481 versus 22.0100 µm at N12; 29.5212 versus 29.2608 µm at N16). At N24 and N40, mature active-learning surrogate search maintained a clear performance advantage over the terminal-reward PPO pool (106 of 320 PPO cases reached the within-N top quartile of the 552-case native library on at least one of `U2`, `PEEQ`, `SurfaceT`, or tuple rank, versus a matched-budget reference of 163.106 under 10,000 draws without replacement from the native library). These results quantify performance within the evaluated candidate pools relative to the conventional raster baseline and the active-learning archive; they do not imply that PPO outperformed all conventional engineering heuristics or surpassed active-learning surrogate search, nor do they isolate the separate contributions of surrogate reward approximation and the unordered visited-set observation in v01–v03. Exploratory N32 inference and N64 policy lift sit outside this native benchmark.

Having mapped how these learning families performed across 872 solves, we turned the lens back onto the teacher model itself: how much real deposition physics could it represent, and where did its numerical sensitivities lie? [Probe60 validation](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_run_11_variable_n_surrogate_reward_model_validation/best_surrogate_configurations.csv) · [Native archive](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_run_78_final_evidence_freeze_package/FROZEN_stage3_native_combined552_teacher_dataset.csv) · [Joined table with pool identity](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_ppo_final_pool_320_evidence_freeze/frozen_tables/FROZEN_combined552_plus_PPO_final_pool_320_analysis_dataset.csv) · [Addendum and ranking protocol](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/docs/stage3_ppo_final_pool_320_evidence_freeze/PPO_FINAL_POOL_320_EVIDENCE_FREEZE_REPORT.md) · [Reference counts](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_ppo_final_pool_320_analysis/tables/ppo_final_pool_320_vs_bootstrap_random_reference_global.csv)

[![Evaluated active-learning native (552) and PPO (320) pool sizes by track count, paired with their smallest observed cooled U2 range across N12, N16, N24, and N40.](assets/research-portal/light/variable-n-pools.svg#gh-light-mode-only)](assets/research-portal/light/variable-n-pools.svg#gh-light-mode-only)
[![Evaluated active-learning native (552) and PPO (320) pool sizes by track count, paired with their smallest observed cooled U2 range across N12, N16, N24, and N40.](assets/research-portal/dark/variable-n-pools.svg#gh-dark-mode-only)](assets/research-portal/dark/variable-n-pools.svg#gh-dark-mode-only)

<a name="fea"></a>

### Physical Modelling and Numerical Reliability: How Far Can the Teacher Go?

An optimiser can only explore the physics encoded in its teacher. Before extracting physical mechanisms from FEA rankings, Stage 4 addressed two modelling questions: **can we upgrade the teacher from heating pre-existing partitions to genuine material addition, and how sensitive are our working teachers to fixtures, thermal boundaries, and time stepping?**

To model deposition directly, Stage 4 implemented Abaqus `ModelChange`—preheating the substrate, reactivating drop elements, coheating, and cooling. The single-drop calculation reached completion. All four 32-drop configurations stopped early. The diagnostics examined evolving surfaces, stiffness changes and element distortion as possible contributors.

| Arm | Solver intervention | Failure step |
|---|---|---:|
| A | Original model | 40 |
| B | ALE adaptive meshing | 42 |
| C | Automatic stabilisation | 6 |
| D | ALE + stabilisation | 6 |

ALE extended convergence by two steps, while the tested stabilisation settings stopped at step 6. With a completed 32-drop activation baseline remaining an open numerical problem, the mechanism study returned to the pre-partitioned teacher that reliably delivers full, comparable fields. [Four-arm solver record](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/91ef518086cdbea3864b6653285f52b98dcd2d25/Stage-4/CAE/Reports/N32/numerical_stability/run_005/comparison_table.md)

In parallel, a paired N24 support study (10 identical scan orders run under BC-A and BC-C) revealed reassuring structural stability. Switching supports amplified raw full-model `U2` ranges by **2.430–5.525×**, yet rank correlation held at **0.96364**. On the bottom edge, rank correlation rose from **0.95152** on raw ranges to **1.00000** once endpoint-chord alignment stripped rigid-body translation and tilt—and case A10's bottom-edge ratio dropped from 8.42880 to **0.97285**. Absolute displacements depend strongly on clamping, while intrinsic bending order stays stable across paired fixtures. [Paired N24 responses · S4-006/007](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/N24-BC/s4_n24_boundary_recomputation.csv)

[![Ten N24 bottom-edge displacement-range ratios before and after chord alignment. The ten chord-normal ratios lie close to one; this comparison is specific to the paired supports.](assets/research-portal/light/boundary-alignment.svg#gh-light-mode-only)](assets/research-portal/light/boundary-alignment.svg#gh-light-mode-only)
[![Ten N24 bottom-edge displacement-range ratios before and after chord alignment. The ten chord-normal ratios lie close to one; this comparison is specific to the paired supports.](assets/research-portal/dark/boundary-alignment.svg#gh-dark-mode-only)](assets/research-portal/dark/boundary-alignment.svg#gh-dark-mode-only)

[![Schematic of the supported 84 by 3 mm pre-partitioned N40 section; heat visits one region at a time while the left and right endpoints carry different restraints.](assets/research-portal/light/teacher-section.svg#gh-light-mode-only)](assets/research-portal/light/teacher-section.svg#gh-light-mode-only)
[![Schematic of the supported 84 by 3 mm pre-partitioned N40 section; heat visits one region at a time while the left and right endpoints carry different restraints.](assets/research-portal/dark/teacher-section.svg#gh-dark-mode-only)](assets/research-portal/dark/teacher-section.svg#gh-dark-mode-only)

**The N40 `pilot/RES0` teacher used in Run009.** Built in Abaqus 2024 as a 2D plane-strain SS316L plate (84 × 3 mm, 1,183 nodes, 1,008 coupled CPE4T elements, 4,032 native integration points, and 169 bottom-edge nodes for shape extraction). In `G1_B0`, left node 127 fixes U1 and U2 while right node 3 fixes U2 and permits axial motion. Prescribed volumetric heat flux `BF` is $8\times10^{10}$ in input units (an effective thermal load rather than a direct machine laser wattage) applied for 0.2 s per track with 3.4 s inter-track cooling, followed by 1,200 s final cooling (1,344 s total). Temperature-dependent conductivity, density, elastic modulus ($2.08\times10^{11}$ Pa at 20 °C down to $10^6$ Pa at 3000 °C), thermal expansion, yield stress, and heat capacity enter the solve alongside Poisson's ratio 0.3, initial/sink temperature 20 °C, film coefficient 46.5, and emissivity 0.285. Nodal U/temperature, native integration-point `PE`/`PEEQ`/`S`, and bottom element-nodal `S11` are extracted at their native sampling locations. [FE methods and exact decks' identities](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/FEA_METHODS.md) · [Parameter register](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/models/model_parameter_register.csv) · [Boundary register](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/models/model_boundary_condition_register.csv)

**Modelling transparency (radiation datum and time-step sensitivity).** Input inspection surfaced two numerical details worth stating upfront. First, all 32 Run009 N40 decks set absolute zero for surface radiation to **−173.15 °C** rather than −273.15 °C under the Celsius convention, placing the 20 °C ambient sink at 193.15 K instead of 293.15 K and understating radiative cooling at elevated temperatures; all published residuals reflect these archived decks, with corrected paired reruns planned for follow-up. [Input cards, scope and paired check](docs/MODEL_INPUT_REVIEW.md) Second, absolute bow amplitudes respond noticeably to time stepping: altering the suggested first cooling increment in v03 flipped one sequence's bow from +42.5866 to −50.0843 µm; refining time resolution from RES1 to RES2 on the same mesh raised U2 range by 26.38% (A) and 23.11% (B) and B's signed bow by 125.20%; and Run004's increment interventions (halving max increment `M` or quadrupling initial increment `I` at fixed durations and `DELTMX`) preserved A−B sign while shifting amplitudes. Run009's A20 and B12 batches also logged 33,034 and 19,188 solver warning headers (strain increment, skipped plasticity, distortion). Precisely because absolute magnitudes depend on discretisation, Stage 5 relies on **controlled, matched-discretisation contrasts** to compare responses under the same numerical controls.

With those numerical boundaries mapped, the research made its central shift—from ranking scan orders to explaining the mechanics behind them. [Warning counts, sign reversal and resolution checks · S5-C04–06](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/NUMERICAL_RELIABILITY.md)

[![FEA data for two orders across RES0, RES1 and RES2 on the same mesh. Differences across time resolutions qualify the shape amplitudes.](assets/research-portal/light/time-resolution.svg#gh-light-mode-only)](assets/research-portal/light/time-resolution.svg#gh-light-mode-only)
[![FEA data for two orders across RES0, RES1 and RES2 on the same mesh. Differences across time resolutions qualify the shape amplitudes.](assets/research-portal/dark/time-resolution.svg#gh-dark-mode-only)](assets/research-portal/dark/time-resolution.svg#gh-dark-mode-only)

<a name="analysis"></a>

## 05 · Scientific Analysis & Discovery

<a name="discoveries"></a>

### Scientific Discoveries: What Survives a Change in Scan History?

A scalar displacement ranking tells us which plate moved less, but erases curvature sign and hides which strain component drove it. Stage 5 stepped inside the saved nodal and integration-point fields—using **time reversal, spatial reflection, and surgical single-pair swaps** to trace how scan history writes itself into cooled geometry.

We separated two questions. How does scan order shape the final directional plastic strain field `PE11`? Given this field and a baseline for the same scan background, how closely does the `C11` projection reproduce the change in signed bow?

<a name="historical-fea"></a>

#### From 1,228 historical cases to controlled symmetry tests

The first of five pre-Hub studies built a database of bottom-edge profiles. Of [1,368 archived ODB entries](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/bottom_boundary_full_database/bottom_boundary_extraction_audit.csv), 1,322 yielded results, including 42 with warnings. These extractions produced **165,450 bottom-boundary nodal observations** and 328,256 element-nodal S11 stress contributions. Of the extracted profiles, [1,311](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/mechanism_phenomenology_autonomous_v01/case_inventory.csv) reached the end of the 1,200 s cooling step and passed spatial quality checks.

Of these, **1,228 cases** qualified for complete scan-order analysis, covering 1,209 distinct `(N, order)` pairs. These include the 872 Stage 3 benchmark cases (552 native and 320 PPO), 351 auxiliary N32 cases and 5 N64 reference cases. [Case inventory and eligibility](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/mechanism_phenomenology_autonomous_v01/case_inventory.csv) · [Scan orders](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/mechanism_phenomenology_autonomous_v01/case_metadata_master.csv)

- `v01` formulated and tested the two-scale macro-dispersion + local-grouping hypothesis;
- `v02` screened seven candidate phenomenological laws (mean jump, neighbour revisit intervals, rank oscillation, and thermal-memory descriptors) over 1,223 cases (excluding the 5 N64 contexts) and mapped where each simple descriptor broke down;
- `v03` pitted candidate design laws against minimal baselines—on a retrospective N40 holdout, `LAW-04` scored $R^2=0.81794$, slightly edged out by simple mean jump at **0.82110**—before increment-induced bow sign reversal pointed deeper into field mechanics;
- `v04` recovered native integration-point directional `PE` components and varied time resolution, supplying field quantities absent from earlier pilot extracts. [Five study dossiers](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/pre-hub) · [Seven laws and failure domains · S5-C01–05](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/mechanism_discovery_v02/candidate_law_registry.csv)

Run005 reinforced the ceiling of purely geometric path descriptors: predicting N40 bottom-edge max $|U2|$, simple mean jump reached held-out $R^2=0.671$ versus 0.455 for a five-variable model. Adding a nearest-neighbour thermal-memory term reduced preheat MAE sharply in both N24 (115.94 → **37.49**) and N40 (76.24 → **55.39**, model temperature units), yet preheat alone still could not specify bending direction. A clean symmetry test cut straight to the point: **undirected jump distances are strictly invariant under time reversal**, so any reversed pair that produces a different cooled bow immediately shows that path geometry alone cannot determine the final shape. [Held-out study · S5-C07–08](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/runs/Run005/RESULTS.md)

[![Stage 5 mechanism study, from the historical bottom-boundary database and path-descriptor screening to controlled field and double-swap comparisons.](assets/research-portal/light/timeline.svg#gh-light-mode-only)](assets/research-portal/light/timeline.svg#gh-light-mode-only)
[![Stage 5 mechanism study, from the historical bottom-boundary database and path-descriptor screening to controlled field and double-swap comparisons.](assets/research-portal/dark/timeline.svg#gh-dark-mode-only)](assets/research-portal/dark/timeline.svg#gh-dark-mode-only)

#### Time reversal versus spatial reflection: isolating the arrow of time

Run006 applied two pure symmetries to the N40 `pilot/RES0` reference sequence $A$: time reversal $R$, spatial mirror reflection $M$, and their composition $MR$:

$$
A=(a_1,\ldots,a_N),\quad R=(a_N,\ldots,a_1),\quad
M=(N-1-a_1,\ldots,N-1-a_N),\quad MR=(N-1-a_N,\ldots,N-1-a_1).
$$

[![Schematic of A, time-reversed R, spatially reflected M and their composition MR. Reversal changes event order; reflection changes track labels.](assets/research-portal/light/reversal-mirror.svg#gh-light-mode-only)](assets/research-portal/light/reversal-mirror.svg#gh-light-mode-only)
[![Schematic of A, time-reversed R, spatially reflected M and their composition MR. Reversal changes event order; reflection changes track labels.](assets/research-portal/dark/reversal-mirror.svg#gh-dark-mode-only)](assets/research-portal/dark/reversal-mirror.svg#gh-dark-mode-only)

The cooled shapes split cleanly into two pairs:

| Run006 (N40 pilot/RES0) | Full U2 range (µm) | Signed bow (µm) |
|---|---:|---:|
| $A$ (reference) | 175.360 | +147.810 |
| $R$ (time-reversed) | 99.068 | +12.039 |
| $M$ (spatially reflected) | 175.361 | +147.810 |
| $MR$ (reflected + reversed) | 99.068 | +12.039 |

Mirroring the tracks preserved both bow amplitudes to the precision shown (+147.810 µm and +12.039 µm), whereas reversing time order cut signed bow by more than an order of magnitude. Reversing time alters which regions are already hot, constrained, or plastically yielded when each new track fires—placing the coupled thermo-mechanical arrow of time at the centre of the mechanism (residual stress and non-bow modes persist even at low bow, with temperature, stress, and plasticity co-evolving together). [FEA terminal responses · S5-C09](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run006/independent_final_engineering_metrics.csv)

[![FEA results for the four actual Run006 permutations. A and M share one bow, R and MR share another. The U2 range is a different observable.](assets/research-portal/light/reversal-results.svg#gh-light-mode-only)](assets/research-portal/light/reversal-results.svg#gh-light-mode-only)
[![FEA results for the four actual Run006 permutations. A and M share one bow, R and MR share another. The U2 range is a different observable.](assets/research-portal/dark/reversal-results.svg#gh-dark-mode-only)](assets/research-portal/dark/reversal-results.svg#gh-dark-mode-only)

#### Directional plastic strain (`PE11`): where the sign of curvature originates

Equivalent plastic strain (`PEEQ`) accumulates magnitude without sign, erasing whether material stretched or contracted along the plate. Axial plastic strain (`PE11`) preserves tension versus compression along axis 1 (alongside transverse `PE22`, shear `PE12`, and residual stress `S11`). Because the same signed `PE11` near opposite faces of the plate acts with opposite through-thickness lever arms, two parts with similar `PEEQ` can bow in completely different directions.

Two targeted investigations—Run007 and Run008—sharpened this picture:

- **Spatial cancellation hides beneath net differences (Run007):** Decomposing the A/R contrast in `C11` by track showed that central tracks 20/21 accounted for **98.24%** of the *net* difference, yet only **28.38%** of the weighted absolute difference—large positive and negative contributions across the rest of the plate cancelled one another out. Meanwhile, track 20's own heat-plus-cool update flipped sign completely between $A$ (**+37.93 µm**) and $R$ (**−55.18 µm**), illustrating how prior history reverses local plastic evolution. [Trackwise decomposition and counterexamples · S5-C10](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/runs/Run007/RESULTS.md)
- **A favourable local step can still worsen final distortion (Run008):** Swapping a single event pair after an identical prefix gave first-changed heat-plus-cool `C11` increments of **−45.901, −51.074, and −61.245 µm** across three cases—every one matching the pre-registered negative expectation (for example, +24.946 µm during heating followed by −70.847 µm during cooling). Yet after full cooling, both $|bow|$ and full `U2` range **increased in all three cases**. That counterexample showed that a single-event window cannot be extrapolated directly to final cooling, motivating Run009's test of the *complete terminal* `PE11` field. [First-event observations · S5-C11](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run008/FIRST_EVENT_INDEPENDENT_OBSERVATIONS.csv)

[![Actual G1_B0 final signed axial plastic strain at 4,032 native integration points on the supported N40 section.](assets/research-portal/light/native-pe11-sign.svg#gh-light-mode-only)](assets/research-portal/light/native-pe11-sign.svg#gh-light-mode-only)
[![Actual G1_B0 final signed axial plastic strain at 4,032 native integration points on the supported N40 section.](assets/research-portal/dark/native-pe11-sign.svg#gh-dark-mode-only)](assets/research-portal/dark/native-pe11-sign.svg#gh-dark-mode-only)

[![Schematic of signed axial plastic strain, reference through-thickness arms and their weighted contributions to bow. No measured strain contours are implied.](assets/research-portal/light/pe11-integral.svg#gh-light-mode-only)](assets/research-portal/light/pe11-integral.svg#gh-light-mode-only)
[![Schematic of signed axial plastic strain, reference through-thickness arms and their weighted contributions to bow. No measured strain contours are implied.](assets/research-portal/dark/pe11-integral.svg#gh-dark-mode-only)](assets/research-portal/dark/pe11-integral.svg#gh-dark-mode-only)

[![Local swaps share a prefix with a known reference; the first changed event provides a matched prehistory for the comparison.](assets/research-portal/light/shared-prefix.svg#gh-light-mode-only)](assets/research-portal/light/shared-prefix.svg#gh-light-mode-only)
[![Local swaps share a prefix with a known reference; the first changed event provides a matched prehistory for the comparison.](assets/research-portal/dark/shared-prefix.svg#gh-dark-mode-only)](assets/research-portal/dark/shared-prefix.svg#gh-dark-mode-only)

<a name="model"></a>

### From PE11 to Signed Bow: Mechanics, Derivation, and Full-Set Validation

#### Measuring shape with both sign and residual

At final cooling, we select the 169 bottom-edge nodes (minimum reference $y$, ordered along plate axis 1 by stored ODB reference $x$, with through-thickness axis 2 and $u_a=U2_a$). Subtracting the endpoint chord $c_a$ strips rigid translation and tilt; projecting onto the parabolic basis $\phi_a$ (zero at the ends, unity at midspan) extracts signed bow $b$ alongside the non-bending shape residual $R_{\mathrm{shape}}$:

$$
L_b=x_R-x_L,\qquad \xi_a=\frac{x_a-x_L}{L_b},\qquad
c_a=(1-\xi_a)u_L+\xi_a u_R,\qquad \phi_a=4\xi_a(1-\xi_a).
$$

$$
b=\frac{\sum_a w_a(u_a-c_a)\phi_a}{\sum_a w_a\phi_a^2},\qquad
R_{\mathrm{shape}}=\sqrt{\sum_a w_a(u_a-c_a-b\phi_a)^2}.
$$

Trapezoidal weights $w_a$ sum to one (half the adjacent interval divided by $L_b$ at endpoints, half the sum of neighbouring intervals divided by $L_b$ inside). Positive $b$ indicates upward deflection above the chord along positive U2; negative $b$ indicates downward bow, while $R_{\mathrm{shape}}$ retains higher-order waviness that scalar full-model U2 range (over all 1,183 nodes) conflates without sign. [Exact measurement protocol](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/evidence/frozen-protocols/EXACT_BOW_C11_METHOD_ADDENDUM.md)

[![FEA G1_B0 bottom-edge displacement and its parabolic bow component, obtained from the published final-field cache; the remaining shape contributes to non-bow RMS.](assets/research-portal/light/signed-bow.svg#gh-light-mode-only)](assets/research-portal/light/signed-bow.svg#gh-light-mode-only)
[![FEA G1_B0 bottom-edge displacement and its parabolic bow component, obtained from the published final-field cache; the remaining shape contributes to non-bow RMS.](assets/research-portal/dark/signed-bow.svg#gh-dark-mode-only)](assets/research-portal/dark/signed-bow.svg#gh-dark-mode-only)

[![G1_B0 computed bottom edge, reference, endpoint chord, fitted shape and a pointwise residual. The midspan modal amplitude is +12.039 µm while the non-bow RMS is 26.781 µm.](assets/research-portal/light/bow-definition.svg#gh-light-mode-only)](assets/research-portal/light/bow-definition.svg#gh-light-mode-only)
[![G1_B0 computed bottom edge, reference, endpoint chord, fitted shape and a pointwise residual. The midspan modal amplitude is +12.039 µm while the non-bow RMS is 26.781 µm.](assets/research-portal/dark/bow-definition.svg#gh-dark-mode-only)](assets/research-portal/dark/bow-definition.svg#gh-dark-mode-only)

#### Integrating native plastic strain on the reference section

Using the raw `PE11` field across all 4,032 native integration points preserves quadrature-level through-thickness gradients that element averaging would erase. Reference Jacobian quadrature supplies area weights $w_{0,i}$. The through-thickness lever arm $z_i$ is measured from the area-weighted centroid, with rectangular section moment $I$ per unit out-of-plane width (retaining original ODB precision for bow and input-mesh precision for the integral):

$$
z_i=y_i-\frac{\sum_j y_j w_{0,j}}{\sum_j w_{0,j}},\qquad I=\frac{h^3}{12},\qquad \xi_i=\frac{x_i-x_{\min}}{L}.
$$

Small-slope beam kinematics link axial displacement $u$, deflection $w$, section rotation $\theta$, total axial strain moment $m_\epsilon=-d\theta/dx$, and engineering shear $\gamma_{12}=dw/dx-\theta$. Eliminating $\theta$, enforcing zero chord-corrected end deflection, and projecting the resulting Green's function onto $\phi$ produces the analytical longitudinal kernel $K(\xi)$—zero at both ends, peaking at midspan:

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

Approximating the total strain moment by its plastic component defines the signed length projection $C_{11}$. Summing signed point values naturally incorporates cancellation through the thickness and along the span, and partitions cleanly into 42 regions (40 track columns plus two outer margins) for spatial attribution—with elastic, thermal, constraint, shear, and higher-order effects entering the residual:

$$
C_{11}=\sum_i\frac{K(\xi_i)z_i w_{0,i}PE_{11,i}}{I}
=\sum_{j=1}^{42}c_j .
$$

[Mechanics and assumptions](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/PHENOMENOLOGICAL_MODEL.md) · [Frozen relation and units](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/evidence/frozen-protocols/FROZEN_STATE_RELATION_AND_EVALUATION.md) · [32 native reductions](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run009/s5_native_reduction.csv)

#### One baseline per background, tested across all 28 perturbations

With the slope fixed at one and a known FEA baseline $(b_0, C_0)$ per starting pattern to absorb background offset, the projection from the variant’s actual final FEA plastic-strain field estimates its cooled bow:

$$
\widehat b_s=b_0+(C_s-C_0),\qquad \Delta\widehat b=\Delta C_{11}=C_s-C_0,\qquad \Delta b=b_s-b_0,\qquad e_s=\widehat b_s-b_s .
$$

Run009 spanned four contrasting backgrounds—`G1` (time-reversed reference), `G2` (raster), `G3` (maximin), and `G4` (quarter-interleaved)—each with one baseline `B0`, four single swaps, two double swaps, and one block perturbation (**32 related configurations: 4 baselines and 28 variants**). [Orders, model and file identities](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/evidence/external-assets/run009-identity.csv)

| Run009 evaluation (all 28 variants) | Result |
|---|---:|
| Directional agreement ($\Delta C_{11}$ vs $\Delta\text{bow}$) | **28/28** |
| Mean signed error | −0.4980 µm |
| Mean absolute error (MAE) | **3.3598 µm** |
| Root-mean-square error (RMSE) | 4.2767 µm |
| Maximum absolute error | 9.2474 µm |

Across both favourable and unfavourable perturbations, $\Delta C_{11}$ tracked the sign of bow change in every variant within a few-micron error envelope. Two cases illustrate the residuals. The weak-response case `G3_S1` had $\Delta\text{bow}=-8.932\ \mu\text{m}$ versus $\Delta C_{11}=-2.296\ \mu\text{m}$ (unrounded error +6.637 µm), and the largest absolute error occurred at `G3_C12` (−60.916 versus −51.669 µm, error +9.247 µm). [Radiation input review](docs/MODEL_INPUT_REVIEW.md) · [All residuals · S5-C12](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run009/s5_relation_residuals.csv)

[![Signed case residuals in four backgrounds; G3_C12 is the maximum absolute error and G3_S1 illustrates a weak bow change.](assets/research-portal/light/residuals.svg#gh-light-mode-only)](assets/research-portal/light/residuals.svg#gh-light-mode-only)
[![Signed case residuals in four backgrounds; G3_C12 is the maximum absolute error and G3_S1 illustrates a weak bow change.](assets/research-portal/dark/residuals.svg#gh-dark-mode-only)](assets/research-portal/dark/residuals.svg#gh-dark-mode-only)

Comparing calibration alternatives highlights how accurately the background-calibrated, fixed-slope relation performs:

| State-to-shape model | MAE across 28 variants (µm) |
|---|---:|
| Baseline bow only (zero-response control) | 113.158 |
| Direct $C_{11}$ | 17.889 |
| Single shared reference offset | 12.643 |
| **Background offset, unit slope (primary relation)** | **3.360** |
| Auxiliary fitted common slope ($\gamma=1.0089$) | 3.003 |

Fitting a zero-intercept common slope on just the **eight `G1/G2` single swaps** gives $\gamma=1.0088903943$—close to the slope fixed at 1 in the primary relation. Its MAE sits at 3.294 µm on the eight fit cases, 3.244 µm on the eight held-out `G3/G4` single swaps, and 2.647 µm on the twelve held-out double-swap and block variants (3.003 µm overall). During staged evaluation, superposition forecasts for the eight double swaps were logged once the 20 baselines and single swaps finished, before revealing the twelve withheld runs (the four block edits had no sequence-based superposition forecast). Pre-solve use on unseen sequences would require a validated predictor of the terminal `PE11` field and a known baseline for the background. [Fit and holdout ledger · S5-C13–14](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run009/M3_declared_fit_and_evaluation.csv) · [Model comparisons](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run009/s5_model_comparison.csv)

[![Five calibration choices evaluated with the published fields; the fitted-slope all-case MAE includes eight training variants.](assets/research-portal/light/calibration-errors.svg#gh-light-mode-only)](assets/research-portal/light/calibration-errors.svg#gh-light-mode-only)
[![Five calibration choices evaluated with the published fields; the fitted-slope all-case MAE includes eight training variants.](assets/research-portal/dark/calibration-errors.svg#gh-dark-mode-only)](assets/research-portal/dark/calibration-errors.svg#gh-dark-mode-only)

<a name="history"></a>

### Non-Additivity and Spatio-Temporal Cancellation: Why Local Edits Interact

When two disjoint local track swaps enter the same scan order, do their effects simply add? Run010 revisited the full Run009 histories across eight matched quartets (`B0`, two single swaps, and their double swap: `S1/S2 → C12`, `S3/S4 → C34`, sharing `B0` within each background) to measure interaction in both bow and `C11`:

$$
J_b=b_{12}-b_1-b_2+b_0,\qquad J_C=C_{12}-C_1-C_2+C_0 .
$$

Swap IDs refer to **spatial track numbers**: `S1` (4 ↔ 8) and `S2` (31 ↔ 35) sit near opposite outer ends (`C12`), whereas `S3` (19 ↔ 20) and `S4` (18 ↔ 22) cluster near midspan (`C34`), with their exact event timing set by each background order. A consistent spatial pattern emerged across all four tested backgrounds: **central `C34` interactions were much larger than outer `C12` interactions, while their sign flipped with the underlying scan pattern.** [32 actual orders](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run009/s5_case_identity.csv) · [Frozen combination rule](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/evidence/frozen-protocols/FROZEN_COMBINATION_RULE.md)

| Quartet | Final $J_b$ (µm) | Final $J_C$ (µm) | Final absolute sum $A_C$ (µm) |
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

Resolving $J_C$ across all 42 regions and 81 saved heat/cool endpoints (endpoints 1–81 starting after the first heating pass; endpoint 0 is the algebraic common-initial zero) produces **27,216 endpoint–region records** and defines spatial ($\eta_x$) and temporal ($\eta_t$) cancellation indices (guarded as undefined when denominators approach zero):

$$
A_C=\sum_{j=1}^{42}|J_{C,j}(t_f)|,\qquad \eta_x=1-\frac{|J_C(t_f)|}{A_C}.
$$

$$
V_C=\sum_{k=2}^{81}|J_C(t_k)-J_C(t_{k-1})|,\qquad
\eta_t=1-\frac{|J_C(t_{81})-J_C(t_1)|}{V_C}.
$$

[![G3_C34 common-endpoint trajectory. Absolute bow interaction reached 73.241 µm at a sampled endpoint and finished at 5.591 µm in magnitude.](assets/research-portal/light/g3-c34-cancellation.svg#gh-light-mode-only)](assets/research-portal/light/g3-c34-cancellation.svg#gh-light-mode-only)
[![G3_C34 common-endpoint trajectory. Absolute bow interaction reached 73.241 µm at a sampled endpoint and finished at 5.591 µm in magnitude.](assets/research-portal/dark/g3-c34-cancellation.svg#gh-dark-mode-only)](assets/research-portal/dark/g3-c34-cancellation.svg#gh-dark-mode-only)

[![Signed contributions of all 42 regions in G3_C34 at final cooling; their absolute sum is 161.233 µm while their signed sum is −5.540 µm in C11.](assets/research-portal/light/regional-interaction.svg#gh-light-mode-only)](assets/research-portal/light/regional-interaction.svg#gh-light-mode-only)
[![Signed contributions of all 42 regions in G3_C34 at final cooling; their absolute sum is 161.233 µm while their signed sum is −5.540 µm in C11.](assets/research-portal/dark/regional-interaction.svg#gh-dark-mode-only)](assets/research-portal/dark/regional-interaction.svg#gh-dark-mode-only)

`G3_C34` illustrates how misleading a small cooled net interaction can be. At final cooling, its $|J_b|=5.591\ \mu\text{m}$ equals just **4.28%** of the summed absolute single-swap bow shifts (the two singles shifted bow by −66.519 and +64.128 µm, predicting an additive net change of −2.392 µm against the actual −7.983 µm—so the interaction exceeds the additive net shift). Inside the process and across the plate, however, $|J_b|$ reached **73.241 µm** at a saved mid-process endpoint (continuous-time peaks between stored endpoints are not sampled).

In the same case, the interaction in the plastic strain projection, $J_C$, reached +72.36 µm at the end of the 29th heating event. It fell to +47.36 µm after 3.4 s of cooling and reversed to −9.33 µm by the end of the 30th heating event. It changed sign twice more before reaching −5.54 µm at final cooling. The final value alone hides these reversals.

At final cooling the 42-region absolute sum was $A_C=161.233\ \mu\text{m}$, giving **$\eta_x=0.96564$** and **$\eta_t=0.97406$**. By contrast, `G1_C12` had an even smaller final $J_b$ alongside a tiny $A_C=0.603\ \mu\text{m}$, showing why cancellation ratios must always be read alongside absolute scale $A_C$.

In `G2_C34`, heating the exact same track 19 at event 20 drove regional updates of **−60.109 µm** versus **+24.436 µm** under different preceding histories, reflecting coupled thermal, stress, and plastic history dependence. [Run010 definitions and all quartets · S5-C15–16](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/HISTORY_DEPENDENCE_AND_NON_ADDITIVITY.md) · [Endpoint series](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run010/all8_endpoint_trajectories.csv) · [Regional series](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run010/all8_all42_region_trajectories.csv) · [Same-track contrasts](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run010/same_current_heating_comparisons.csv) · [Quartet normalisation](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run010/all8_interaction_summary.csv)

<a name="trade"></a>

### Engineering Trade-Offs at Final Cooling

No single scalar captures every engineering objective after cooling. Three variants in the `G1` background lay out the practical trade-offs clearly:

| Metric in the G1 background | G1_B0 | G1_P1 | G1_S3 |
|---|---:|---:|---:|
| Global U2 range (µm) | 99.068 | 88.125 | 101.636 |
| Signed bow (µm) | +12.039 | −18.107 | −2.773 |
| Non-bow RMS (µm) | 26.781 | 18.209 | 25.709 |
| Bottom S11 positive peak (MPa) | 2.464 | 2.100 | 1.600 |
| Bottom tensile integral (Pa·m) | 5195.510 | 4894.653 | 5909.107 |
| Maximum PEEQ (dimensionless) | 0.15409 | 0.15837 | 0.15426 |
| Global IP Mises max (MPa) | 579.928 | 579.928 | 579.928 |

`G1_P1` lowered global U2 range, non-bow RMS, and the bottom tensile integral together, yet flipped bow sign and raised both absolute bow and peak `PEEQ`. `G1_S3` drove bow close to zero (−2.773 µm) and cut bottom peak tension to 1.600 MPa, while pushing up global U2 range and the integrated boundary tension. Meanwhile, peak global integration-point Mises stress stayed identical to reported precision across all three. Effective scan optimisation therefore requires specifying the exact target observable and sampling region—whether global flatness, interface cracking resistance, or bulk residual stress. [All 32 engineering comparisons · S5-C17](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run010/all32_engineering_tradeoffs.csv)

<a name="agents"></a>

### Agentic Scientific Research and the Ten-Run Arc

Alongside its mechanics findings, Stage 5 piloted a structured workflow for **multi-agent scientific collaboration**. Built around a SQLite task ledger, **AgentHub** tracked parent–child tasks, file handoffs, and pre-registered evaluation protocols across distinct roles:

- **Mechanism** formulated physical questions, hypotheses, and syntheses;
- **CAE** prepared and verified finite-element decks and execution setups;
- **ODB** independently extracted fields and verified numerical evidence;
- **[AbqJobPilot](https://github.com/BrunelXian/AbqJobPilot)** and **Abaqus** executed the underlying thermo-mechanical solves;
- **Human researchers** remained firmly in the loop—setting research scope, compute budgets, solver authorisation, and stopping rules (including manually launching solves such as Run008).

Across the ten-run production ledger, 66 tasks were logged (65 completed, 1 pending). The strength of this setup lay in **role separation and counterexample-driven iteration**: separating hypothesis formulation from field extraction ensured that surprising outcomes—Run007's spatial cancellation, Run008's adverse terminal bow, and Run009's weak-response outlier—prompted genuine scientific revision rather than confirmation bias. The collaboration architecture and execution tooling piloted here subsequently grew into standalone open-source projects (see [Derived open-source architecture and tools](#navigation) below). [Architecture](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/agentic-research/ARCHITECTURE.md) · [Public ledger · S5-C18](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/agentic-research/task-ledger.csv) · [Hypothesis revisions](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/agentic-research/HYPOTHESIS_REVISION.md) · [Human decisions](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/agentic-research/HUMAN_INVOLVEMENT.md)

[![Historical AgentHub roles and execution handoffs: Mechanism coordinates with CAE and ODB; humans authorise the numerical work.](assets/research-portal/light/agenthub.svg#gh-light-mode-only)](assets/research-portal/light/agenthub.svg#gh-light-mode-only)
[![Historical AgentHub roles and execution handoffs: Mechanism coordinates with CAE and ODB; humans authorise the numerical work.](assets/research-portal/dark/agenthub.svg#gh-dark-mode-only)](assets/research-portal/dark/agenthub.svg#gh-dark-mode-only)

[![Schematic of a pre-registered hypothesis, controlled numerical comparison, independent field extraction and revision after a counterexample.](assets/research-portal/light/hypothesis-revision.svg#gh-light-mode-only)](assets/research-portal/light/hypothesis-revision.svg#gh-light-mode-only)
[![Schematic of a pre-registered hypothesis, controlled numerical comparison, independent field extraction and revision after a counterexample.](assets/research-portal/dark/hypothesis-revision.svg#gh-dark-mode-only)](assets/research-portal/dark/hypothesis-revision.svg#gh-dark-mode-only)

| Run dossier | Scientific activity and progression |
|---|---|
| [Run001](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/runs/Run001/README.md) | AgentHub infrastructure and mock-pipeline software validation. |
| [Run002](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/runs/Run002/README.md) | Cross-role review of existing documentation and evidence. |
| [Run003](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/runs/Run003/README.md) | Inspection of teacher decks, inputs, and accepted solver increments. |
| [Run004](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/runs/Run004/README.md) | Controlled maximum/initial increment interventions quantifying amplitude sensitivity. |
| [Run005](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/runs/Run005/README.md) | Mechanism screening, held-out strata, and simple competing baselines. |
| [Run006](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/runs/Run006/README.md) | Time reversal and spatial reflection symmetry experiments on the N40 pilot model. |
| [Run007](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/runs/Run007/README.md) | Track-by-track directional plasticity reanalysis exposing spatial cancellation. |
| [Run008](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/runs/Run008/README.md) | Matched-prefix local swaps: first-event sign matched while final bow grew, prompting the pivot to terminal fields. |
| [Run009](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/runs/Run009/README.md) | Four-background 32-case validation establishing the `C11`–bow relation (28/28 directional match, 3.36 µm MAE). |
| [Run010](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/runs/Run010/README.md) | Eight quartet histories across 42 regions and 81 endpoints revealing non-additivity and spatio-temporal cancellation. |

The released scientific run series concludes at Run010; the subsequent 1 November workflow retrospective and 11 November scientific handoff are archived alongside the research history. [Research history](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/docs/RESEARCH_HISTORY.md)

<a name="evidence"></a>

## 06 · Evidence & Reproducibility

### Computational Research at a Glance

<div align="center">
<table>
  <tr>
    <td width="264" align="center" valign="top"><strong>1,311</strong><br>FEA Results Analysed</td>
    <td width="264" align="center" valign="top"><strong>1,228</strong><br>Complete Scan-Order Cases</td>
    <td width="264" align="center" valign="top"><strong>165,450</strong><br>Nodal Observations</td>
  </tr>
  <tr>
    <td width="264" align="center" valign="top"><strong>1,162,208</strong><br>Stage 3 PPO Training Steps</td>
    <td width="264" align="center" valign="top"><strong>127,111</strong><br>Pre-PPO Search Evaluations</td>
    <td width="264" align="center" valign="top"><strong>320</strong><br>FEA-Evaluated PPO Candidates</td>
  </tr>
</table>
</div>

Before PPO training, [14 Stage 3 search rounds](#learning) produced **127,111** candidate scores using surrogates, GNNs and hybrid methods.

<details>
<summary>How the counts fit together, with links to the evidence</summary>

- **[Historical FEA database](#historical-fea)** — Of 1,368 archived ODB entries, 1,322 yielded results, including 42 with warnings. They supplied 165,450 bottom-boundary nodal observations. Excluding 11 results with incomplete cooling left 1,311 profiles that met the final-cooling and spatial quality criteria.
- **Complete scan orders** — The 1,228 cases cover 1,209 distinct pairs of track count and scan order. They include 872 Stage 3 comparisons, 351 auxiliary N32 cases and 5 N64 reference cases.
- **[Candidate search and training](#ppo-training)** — The 127,111 scores across 14 rounds cover 108,891 distinct pairs. The last retained checkpoints of five PPO runs account for 1,162,208 training steps. The resumed N40 run's 500,384 steps include its first 100,000.
- **[FEA evaluation](#ppo-benchmark)** — The final expansion pool contained 5,435 scored records for 5,382 distinct pairs. The 224 selected candidates joined three earlier batches of 32, bringing the PPO total to 320. These and the 552 native evaluations make up the 872 Stage 3 comparisons above.

</details>

<a name="contributions"></a>

### Project Contributions and How to Retrace Each Thread

Taken together, the five stages deliver an end-to-end engineering, computational mechanics, and agentic research stack:

| Key research decision | Resulting methods and inspectable outcomes |
|---|---|
| Give the policy an engineering-relevant unit of action | Moving from cell-level to stripe and segment actions—paired with itemised reward diagnostics—established end-to-end RL path generation and quantified why physics-grounded FEA feedback is essential for distortion control. [Environment](#environment) · [Reward revisions](#reward) |
| Invest FEA budget where it changes decisions | The two-level proxy–Abaqus architecture and N32 `pure U2` label fix enabled learning-assisted search to discover `RLU2M_A28_V01` (47.09 µm: 95.2% below raster and 52.8% below odd–even). [Search budget](#bilevel) · [Building a label](#teacher) · [N32 ranking](#search) |
| Benchmark learning families rigorously across track counts | Evaluated engineering rules, active-learning surrogates, line-graph GNNs, imitation, and terminal-reward PPO across 872 native and PPO FEA solves: all 320 PPO candidates improved on conventional raster baselines (77.6%–87.9% best-case U2 reduction), while active-learning surrogate search achieved the lowest observed U2 across all four track counts. [Variable-N comparisons](#learning) |
| Let numerical diagnostics define physical scope | Single-drop and 32-drop trials mapped material-activation limits, while paired N24 supports and time-step studies separated rigid-body motion from intrinsic bending order. [Solver diagnostics and input review](#fea) |
| Turn path changes into testable field-level physics | Reversals, reflections, and local swaps established the `PE11` → `C11` → signed-bow relation and spatio-temporal cancellation, with AgentHub preserving every hypothesis pivot. [Field relation](#model) · [Double swaps](#history) · [Research roles](#agents) |

Readers from different backgrounds can enter the repository along three direct paths. For **RL and reward design**, begin with the stripe environment, training snapshot, and per-term reward breakdown under matched masks. For **scan-order optimisation**, inspect the corrected N32 displacement table and Stage 3's joined native/PPO teacher pool to trace every sequence's measured `U2`, `PEEQ`, and `SurfaceT`. For **thermo-mechanical mechanisms**, start from any N40 baseline–perturbation pair in Stage 5 and follow the 4,032-point integral, 28 residuals, and eight double-swap trajectories directly. [Comparison and training snapshot](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/training_results_stripe.md) · [Per-term observations](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/assets/models/diagnostics_reward_terms_contribution_summary.csv) · [Key results](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/426d75547c6cd3e5550e2d9d7511c6e9f7bd8854/docs/stage2/STAGE2_KEY_RESULTS_TABLE.csv) · [Stage W ranking](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/stage3_ppo_final_pool_320_analysis/scripts/stageW_final_ppo_pool_320_analysis.py) · [Stage 5 reproduction](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/docs/REPRODUCIBILITY.md) · [Methods and source register](docs/METHOD_LINEAGE.md)

<a name="open-data"></a>

### Open Data, Research Index, and Reproducible Recomputation

The Stage 5 release catalogues **395 evidence records** (**193 public projections referencing 178 distinct files**), indexing **24 scientific claims**, **94 distinct numerical CSV files**, 165,450 historical bottom-node observations, 32 terminal-field datasets, and 14 original Light/Dark figure pairs (30 themed figure pairs across this portal; node, endpoint, and quartet tables share underlying core solves). Heavy raw Abaqus ODB/CAE files and private Stage 2–4 archives sit outside Git, with their identities, hashes, and access conditions documented in the public manifest. [Public manifest](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/PUBLIC_EVIDENCE_MANIFEST.csv) · [Access conditions](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/docs/DATA_AVAILABILITY.md)

[![Scientific claim to run, case and model identity, extracted field, derived data and checkable interpretation. An external digest identifies a file without distributing it.](assets/research-portal/light/evidence-chain.svg#gh-light-mode-only)](assets/research-portal/light/evidence-chain.svg#gh-light-mode-only)
[![Scientific claim to run, case and model identity, extracted field, derived data and checkable interpretation. An external digest identifies a file without distributing it.](assets/research-portal/dark/evidence-chain.svg#gh-dark-mode-only)](assets/research-portal/dark/evidence-chain.svg#gh-dark-mode-only)

**Recompute Stage 5 results locally without an FEA solver or training run.** Using Python 3.11 and NumPy 2.x (Matplotlib 3.10 for figure regeneration), the commands below read the published field caches and tables to reproduce all 32 `C11` projections, 28 bow residuals, and 8 double-swap quartets directly: [Reproduction guide](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/docs/REPRODUCIBILITY.md) · [Scripts](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/dd891702fc17ad15ac5579857797bfaa71bb4fc5/scripts/reproduce)

~~~sh
git clone --single-branch --branch stage5/agentic-scientific-discovery https://github.com/BrunelXian/RL-LAM-ScanOpt.git stage5-evidence
cd stage5-evidence
git checkout --detach dd891702fc17ad15ac5579857797bfaa71bb4fc5
python scripts/reproduce/recompute.py
~~~

The pinned links below open the core Stage 5 indices directly:

[Research dossiers](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/README.md) · [Claim matrix](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/evidence/claim-evidence-matrix.csv) · [Claim trace](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/evidence/claim-trace.csv) · [Full evidence registry](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/evidence/evidence-manifest.csv) · [Data and field dictionary](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/README.md) · [Frozen protocols](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/dd891702fc17ad15ac5579857797bfaa71bb4fc5/evidence/frozen-protocols) · [Portal figure sources](docs/RESEARCH_INDEX.md#figures)

<a name="navigation"></a>

### Repository Navigation, Publications, and Citation

| Branch | Research scope | Pinned reference or archive |
|---|---|---|
| [main](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/main) | Bilingual research portal, early code, and prototypes | [Original main README](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/README.md) |
| [stage2/fixed-n-optimisation](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/stage2/fixed-n-optimisation) | Fixed-N (N32) scan-order optimisation | [426d755](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/426d75547c6cd3e5550e2d9d7511c6e9f7bd8854) |
| [stage3/variable-n-optimisation-and-rl](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/stage3/variable-n-optimisation-and-rl) | Variable-N native teachers, active surrogates, and RL | [be3476d](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a) |
| [stage4/physical-modelling-and-diagnostics](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/stage4/physical-modelling-and-diagnostics) | Material activation and numerical stability diagnostics | [91ef518](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/91ef518086cdbea3864b6653285f52b98dcd2d25) |
| [stage5/agentic-scientific-discovery](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/stage5/agentic-scientific-discovery) | Mechanisms, field-to-bow relation, and agentic research | [dd89170](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/dd891702fc17ad15ac5579857797bfaa71bb4fc5) |

#### Derived open-source architecture and tools

Two standalone open-source projects grew directly out of the engineering infrastructure and multi-agent workflow built during this study:

| Project | Lineage and role |
|---|---|
| [AbqJobPilot](https://github.com/BrunelXian/AbqJobPilot) | Originally created as the underlying Abaqus job executor for this project; now a lightweight execution platform with GUI, CLI, and MCP interfaces, integrated as VeriCAE's execution layer. |
| [VeriCAE](https://github.com/BrunelXian/VeriCAE) | General-purpose agentic CAE research framework evolved from the Stage 5 multi-role collaboration and independent-verification architecture (AgentHub), extending goal-driven discovery beyond scan-order problems. |

#### Publications and citation

Manuscripts are currently in preparation. When citing specific figures or numbers from this repository, please record the repository URL, stage commit hash, run/case ID, and data file. The work contributes both a quantitative mechanics bridge linking scan history, directional plastic strain, cooled bow, and non-additive process interaction, and a transparent multi-role workflow built on pre-registered protocols and counterexample-driven revision. Formal titles, authors, venues, and DOIs will be added upon publication. [Publication status](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/docs/PUBLICATION_STATUS.md)

<a name="experiments"></a><a name="experimental-validation-and-future-directions"></a>

## 07 · Experimental Validation & Future Directions

The initial experimental design posed two questions. At N32, can changing scan order reduce both cooled distortion and residual tensile stress? At N16 and N40, can physical tests reproduce the reduction in distortion that FEA predicts for PPO-generated orders relative to raster scanning?

The programme has progressed from completed thermo-mechanical computational studies into ongoing experimental validation, alongside planned internal residual-stress measurements:

- **April–June 2026 — Completed:** Two-Level FEA Teacher Architecture and Reinforcement Learning Exploration (Brunel University of London; Institute of Automation, Chinese Academy of Sciences).
- **September 2026 — Research Milestone:** Agent-Assisted Scientific Discovery quantitatively linking terminal directional plastic strain to cooled bow (Brunel University of London).
- **June 2026 – Present — In Progress (Experimental Validation):** In collaboration with **Tsinghua University**, laser additive manufacturing experiments are currently under way to test the numerical predictions and physical mechanisms proposed by the computational and agent-assisted studies. Ongoing work focuses on comparing engineering baselines, learning-assisted scan orders, time-reversed pairs, and matched local swaps under physical deposition—recording realised heat histories, clamping states, and release timing, and measuring cooled edge profiles with the same endpoint-chord bow and non-bow RMS decomposition. Validation is currently in progress; no completed experimental results, specimen counts, or physical measurements are reported here.
- **Future Work — Planned (Residual Stress Measurement):** Under a proposed collaboration with **ISIS Neutron and Muon Source, UK** and **CEAM, Dongguan (东莞材料基因高等理工研究院)**, neutron diffraction measurements are planned to characterise internal residual stress distributions and further assess numerical predictions. Because an exterior profile alone cannot uniquely invert 4,032 interior plastic strains, future work aims to couple measurable surface and internal fields with calibrated models while extending power, cooling dwell, thickness, and fixture regimes to test the wider domain of the two-scale design hypothesis and `C11` relation. This work remains at the planning and proposed-collaboration stage; no formal beamtime or experimental approval is implied. [Experimental record and status](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/experiments/README.md)
