# RL-LAM-ScanOpt Research

**How can two orders of depositing the same tracks leave a different permanent shape?** This repository follows that question from historical bottom-edge measurements to controlled changes in scan order. It publishes the numerical evidence for Stage 5, including the comparisons that weakened early hypotheses.

[简体中文](README.zh-CN.md) · [Stage 5 research record](research/stage-05/README.md) · [Downloadable evidence](PUBLIC_EVIDENCE_MANIFEST.csv) · [Reproduce the results](docs/REPRODUCIBILITY.md)

<picture><source media="(prefers-color-scheme: dark)" srcset="figures/dark/delta-scatter.svg"><img src="figures/light/delta-scatter.svg" alt="For 28 variants in four N40 backgrounds, change in the PE11 projection and in measured signed bow follow the same direction. Both axes are in micrometres."></picture>

## Scientific questions and findings

- **Can scan descriptors generalize?** The archive starts with 1,368 ODB inventory entries and narrows to 1,228 eligible complete permutations. Seven candidate laws had specific failure domains. Mean jump competed with a richer model on the N40 holdout. A repeated order changed bow sign under a different time increment. [Pre-Hub studies](research/stage-05/README.md) · [Candidate-law registry](data/mechanism_discovery_v02/candidate_law_registry.csv) · [Held-out comparisons](research/stage-05/runs/Run005/RESULTS.md)
- **What changes under reversal, reflection or a local swap?** For one paired comparison, time reversal changed bow from +147.810 to +12.039 µm, while spatial reflection preserved the paired values to the reported precision. Local changes later supported a pre-state sign marker even when the final full-model U2 range grew. [Reversal and mirror data](data/Run006/independent_final_engineering_metrics.csv) · [First changed events](data/Run008/FIRST_EVENT_INDEPENDENT_OBSERVATIONS.csv)
- **How closely does signed axial plastic strain track shape?** In the N40 pilot/RES0 configuration, a Green-kernel projection of actual final PE11, calibrated to a known FEA baseline for each background, tracked the direction of signed bow in 28/28 variants. MAE was 3.3598 µm, RMSE 4.2767 µm and maximum absolute error 9.2474 µm (G3_C12). Predicting an unseen shape from scan order alone would also require predicting its plastic field. [Methods and counterexamples](research/stage-05/PHENOMENOLOGICAL_MODEL.md) · [Case errors](data/Run009/s5_relation_residuals.csv)
- **When do two local changes interact?** Eight double-swap quartets showed different magnitudes and signs. G3_C34 ended at −5.591 µm in the bow interaction despite reaching 73.241 µm in absolute value at a saved endpoint. [History dependence](research/stage-05/HISTORY_DEPENDENCE_AND_NON_ADDITIVITY.md) · [Regional trajectories](data/Run010/all8_all42_region_trajectories.csv)

## Project evolution and scientific workflow

Stage 2 compared fixed-N scan orders; Stage 3 extended Abaqus teacher evaluation to variable N; Stage 4 investigated activation and numerical failures. Stage 5 then tested directional plastic strain, controlled permutations and history dependence. In parallel, the research workflow moved from historical analysis to frozen hypotheses, role-specific reviews, staged result release and revisions driven by counterexamples. [Research history](docs/RESEARCH_HISTORY.md)

Mechanism coordinated interpretation; CAE inspected or prepared the numerical cases; ODB checked extraction and reductions. The ledger contains 66 tasks, 65 completed and one pending. Humans set scope and authorized or started solves. [Agentic research](agentic-research/README.md) · [Public task ledger](agentic-research/task-ledger.csv)

## Evidence, availability and limitations

| For readers who want to… | Start here |
|---|---|
| Review the five earlier studies and Run001–Run010 | [Research dossiers](research/stage-05/README.md) |
| Inspect actual FE versions, materials, constraints and warning evidence | [FEA methods](research/stage-05/FEA_METHODS.md) · [Numerical reliability](research/stage-05/NUMERICAL_RELIABILITY.md) |
| Trace a claim to case, mesh, ODB digest, derived field and script | [Claim matrix](evidence/claim-evidence-matrix.csv) · [Case crosswalk](evidence/external-assets/run009-identity.csv) · [Evidence manifest](evidence/evidence-manifest.csv) |
| Read or recompute published data | [Data dictionary](data/README.md) · [Reproduction](docs/REPRODUCIBILITY.md) · [Figures](figures/README.md) |
| Locate raw-output access conditions and private assets | [Data and code availability](docs/DATA_AVAILABILITY.md) |
| Cite this numerical record or integrate future measurements | [Publication status](docs/PUBLICATION_STATUS.md) · [Experimental validation](experiments/README.md) |

The release covers related simulations on a supported 2D section. Time-step sensitivity, solver warnings and the inherited radiation temperature reference limit physical interpretation. Physical-specimen validation remains open. Original ODBs have identity records; the public final-field subsets enable numerical reproduction today.

**Official project repository:** [RL-LAM-ScanOpt](https://github.com/BrunelXian/RL-LAM-ScanOpt) · [Stage 5 research branch](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/stage5/agentic-scientific-discovery)

**Stage 4 history** · [Public Stage 4 repository](https://github.com/BrunelXian/BrunelXian-RL-LAM-ScanOpt-Stage4). The historical repository `BrunelXian/RL-LAM-ScanOpt-Stage4` requires collaborator access.

