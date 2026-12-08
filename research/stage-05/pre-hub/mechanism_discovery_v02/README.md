# mechanism_discovery_v02

## Which sequence representations retain information lost by a scalar descriptor?

After excluding five N64 context cases, 1,223 cases with scan-order and spatial-response profiles remained. Curves used a 129-point representation. Rank fields, phase, rank history, pair timing and thermal-exposure descriptors were compared with lower-dimensional controls under within-N and source-holdout tests. All seven LAW candidates have recorded failure domains. LAW-04 retained a scoped N40 signal; LAW-02 did not reliably beat the simpler reference. A reversed order preserves absolute pair intervals while reversing orientation, exposing the limit of LAW-07.

The registry supplies each candidate’s formula, domain, cross-validation performance, bootstrap stability, counterexamples and competing explanation. Matched structural contrasts motivated process-resolved pilot data.

## Archived scientific account

# mechanism_discovery_v02

**原始身份**　`mechanism_discovery_v02`，属于 Stage 4–5 机制研究过渡期。没有据此补造 AgentHub Run 编号。

从已审底边曲线构成129点空间表征；排除5个 N64 背景后为1223例。用同N、来源及留出拆分评估 rank、phase、历史秩、邻轨时间和暴露等低维表征。7个候选都有失效域。LAW-04 对 N40 特定指标有信号；LAW-02 未稳定优于对照；LAW-07 用反序构造说明绝对时间间隔丢失方向信息。

既有数据内部开发与检验；不改变 Stage 3 native 冻结或认定唯一因果。

| law_id | name | mathematical_form | N_domain | evidence_grade | classification |
| --- | --- | --- | --- | --- | --- |
| LAW-01 | rank_placement | U2_PC1 = a_N + b_N * rank_oscillation_fraction | [12,16,24]; N40 mixed-protocol association fails dominant-protocol sensitivity | B | SOURCE_FAMILY_DEPENDENT |
| LAW-02 | neighbor_timing | S11_tensile_integral_per_length = a_N + b_N * T_k2_mean | [] | D | UNSTABLE |
| LAW-03 | phase_placement | S11_signed_asymmetry = a_N + b_N * p3_1_lr | [24]; N40 weak/provisional after numerical-protocol restriction | B | SOURCE_FAMILY_DEPENDENT |
| LAW-04 | history_structure | S11_tensile_fraction = a_N + b_N * hist_recent_spread_mean | [40] | B | N_SPECIFIC |
| LAW-05 | exposure_proxy | U2_PC1 = a_N + b_N * exposure_l1_k4_std | [24] | C | N_SPECIFIC |
| LAW-06 | geometry_scaled_rank_oscillation | 4*h*a_bow/L^2 = -0.00283442949 + 0.00244987786*O_r | [12,16,24,40] exploratory transport domain | C | UNSTABLE |
| LAW-07 | time_orientation_not_recoverable_from_absolute_timing | T_abs(pi)=T_abs(reverse(pi)), but Y(pi) != Y(reverse(pi)) for audited pairs; Y cannot be a single-valued function of T_abs alone on this domain | [16, 24] | B | SOURCE_FAMILY_DEPENDENT |

## 同期出处

- `S5E-f7aa1a284279`　`archive asset FINAL_AUTONOMOUS_MECHANISM_DISCOVERY_REPORT.md`
- `S5E-abc7667210a2`　`archive asset candidate_law_registry.csv`

## Data, definitions and diagnostics

- [candidate_law_registry.csv](../../../../data/mechanism_discovery_v02/candidate_law_registry.csv) · S5E-abc7667210a2
- [candidate_law_coefficients.csv](../../../../data/mechanism_discovery_v02/candidate_law_coefficients.csv) · F-a64dc3037665b6c8d09c
- [candidate_law_domain_examples.csv](../../../../data/mechanism_discovery_v02/candidate_law_domain_examples.csv) · F-c465c52344be6a28bd6e
- [failed_hypotheses.csv](../../../../data/mechanism_discovery_v02/failed_hypotheses.csv) · F-1009d6a8460793918ae2
- [model_comparison_summary.csv](../../../../data/mechanism_discovery_v02/model_comparison_summary.csv) · F-f99dd197e678c2c45989
- [existing_symmetry_control_summary.csv](../../../../data/mechanism_discovery_v02/existing_symmetry_control_summary.csv) · F-bb5d63e900b19351a8ad
- [identical_order_solver_protocol_audit.csv](../../../../data/mechanism_discovery_v02/identical_order_solver_protocol_audit.csv) · F-2aa6560ff9fc95417e74
- [HISTORICAL_RESULTS.md](HISTORICAL_RESULTS.md) · S5E-f7aa1a284279
