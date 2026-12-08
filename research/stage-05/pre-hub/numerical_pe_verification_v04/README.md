# numerical_pe_verification_v04

## How sensitive are an A/B ordering and its plastic-field explanation to time resolution?

Six completed cases crossed two orders with RES0/1/2. Two datacheck slots were registered; one command was rejected and one completed. RES0 had already been examined when competing signed PE diagnostics were declared for RES1/2. The spatially weighted axial diagnostic was compared with an unweighted moment and a shear contribution. U2, S11 and moment amplitudes changed appreciably while the selected engineering ordering persisted.

Run002 reviewed the documents; Run003 returned to inputs and outputs, and Run004 isolated initial versus maximum increment changes.

## Archived scientific account

# numerical_pe_verification_v04

**原始身份**　`numerical_pe_verification_v04`，属于 Stage 4–5 机制研究过渡期。没有据此补造 AgentHub Run 编号。

6个完整求解为 A/B×RES0/1/2，两个预登记 datacheck 槽位中一次命令拒绝、一次成功。三组控制排序保留，U2/应力的幅值仍明显敏感。空间加权 PE11 核在审过 RES0 后、读取 RES1/2 前声明，另保留统一矩及 PE12 比较。

v04 指这一数值验证轮次；Stage 4 material activation 路线另有独立模型和失败史。

| job | bow_actual | uniform_PE11_proxy | spatial_PE11_proxy | spatial_PE11_plus_PE12_proxy |
| --- | --- | --- | --- | --- |
| v04_a_res0 | 0.0001478097 | 4.396392e-06 | 0.0001614546 | 0.0001496584 |
| v04_a_res1 | 0.0001566299 | 9.43136e-06 | 0.0001656713 | 0.0001548632 |
| v04_a_res2 | 0.0002044399 | 4.690887e-05 | 0.0002073215 | 0.0001975139 |
| v04_b_res0 | 2.54126e-05 | -5.137547e-06 | 3.197025e-05 | 2.931024e-05 |
| v04_b_res1 | 3.094839e-05 | -3.22948e-06 | 3.434459e-05 | 3.092907e-05 |
| v04_b_res2 | 6.969561e-05 | 2.931204e-05 | 6.788049e-05 | 6.470726e-05 |

## 同期出处

- `S5E-947c16c08bf6`　`archive asset FINAL_NUMERICAL_PE_VERIFICATION_REPORT.md`
- `S5E-59db767f61b2`　`archive asset response_by_resolution.csv`
- `S5E-cc449c6e7268`　`archive asset POSTHOC_STATE_PROXY_PROTOCOL.md`
- `S5E-690718cc4210`　`archive asset no_fit_state_bow_proxies.csv`

## Data, definitions and diagnostics

- [response_by_resolution.csv](../../../../data/numerical_pe_verification_v04/response_by_resolution.csv) · S5E-59db767f61b2
- [AB_contrast_by_resolution.csv](../../../../data/numerical_pe_verification_v04/AB_contrast_by_resolution.csv) · F-92fb004f26d7ed0e1cc0
- [terminal_scalar_decision_table.csv](../../../../data/numerical_pe_verification_v04/terminal_scalar_decision_table.csv) · F-074e3ec4037891eaf0dc
- [material_activity_summary.csv](../../../../data/numerical_pe_verification_v04/material_activity_summary.csv) · F-2ed7503876550ec0ab78
- [s4_to_s5_time_resolution_check.csv](../../../../data/numerical_pe_verification_v04/s4_to_s5_time_resolution_check.csv) · PUB-bb61d34d7eb804
- [HISTORICAL_RESULTS.md](HISTORICAL_RESULTS.md) · S5E-947c16c08bf6
