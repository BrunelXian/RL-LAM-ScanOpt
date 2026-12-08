# mechanism_phenomenology_autonomous_v01

## Can macroscopic dispersion and short-range grouping explain warpage and stress?

Of 1,322 PASS/WARNING entries, 11 missed the final-cooling criterion. Of 1,311 spatially eligible cases, 1,228 complete permutations satisfied the formal mechanism filters. Local jump fractions, sliding-window dispersion, early coverage, revisit times and length-normalized spatial curves were compared within N and source families. Model coefficients and held-out groups depend on support. H1/H2/H3/H6/H7 failed, H4 was partial and H5/H8 had conditional support.

The held-out errors and discordant matched pairs motivated explicit spatial rank and timing representations. Use the hypothesis ledger and per-case descriptor definitions alongside coefficients.

## Archived scientific account

# mechanism_phenomenology_autonomous_v01

**原始身份**　`mechanism_phenomenology_autonomous_v01`，属于 Stage 4–5 机制研究过渡期。没有据此补造 AgentHub Run 编号。

2026-10-07 的正式问题是宏观分散与局部成组能否对应稳定的应力/变形模式。1322 个 PASS/WARNING 中，11个针对非终冷状态被排除。1311个符合空间准入，再排除 masked 或边界/序列缺项得到 1228 个完整排列正式探索案例。按来源/协议和空间尺度比较后，H1/H2/H3/H6/H7 均未支持、H4只部分支持，H5/H8得到有限条件支持。保留失败判断。

原 H1–H8 表逐项列出；早期 Stage 5 设想产生于9月18日备忘录。

| hypothesis | statement | decision | evidence_and_boundary |
| --- | --- | --- | --- |
| H1 | G_m主要关联global U2 mode | NOT_SUPPORTED | U2确实低维，但G-U2低频rho在N12/16/24/40为约0.467/0.416/-0.127/0.488；G也关联S11高频，不能确认尺度专属性。 |
| H2 | R_local主要关联local S11 organisation | NOT_SUPPORTED | R-S11高频rho约0.071/0.052/0.310/-0.186；方向随N变，并不比其与U2关联更稳定。 |
| H3 | tau_neighbor比简单jump更解释residual stress | NOT_SUPPORTED | tau与局部应力指标负相关较一致，但tau-only留来源/批次不稳定胜过mean-jump；固定3.6秒时序不能识别独立时间机制。 |
| H4 | G_m × R_local有可复用interaction | PARTIALLY_SUPPORTED | 部分N的系数和R²项可见结构；交互模型未在各分组验证稳定胜过线性项，不能提炼普适协同设计原则。 |
| H5 | “跳得越远越好”被数据否定 | SUPPORTED | mean jump与低频U2在各native N均正相关，与低变形目标相反；pooling可反转。不是所有远跳都差，而是单调万能规则被反例否定。 |
| H6 | 低U2必然伴随低residual stress | NOT_SUPPORTED | 每个native N均出现低U2四分位与高\|S11\|四分位重合，数量5/5/12/2；N32辅助还有45例。 |
| H7 | global input→global response且local input→local response的多尺度对应 | NOT_SUPPORTED | 输出频谱尺度差别存在；输入尺度的对应专属性、跨N方向和留源稳健性未同时成立。 |
| H8 | 同一descriptor在不同N作用改变 | SUPPORTED | G、R的关联方向/幅度变化，tau斜率量级也随N变；这是条件化统计关系，不是N本身的因果，因为宽度、相对频率和对流设置共变。 |

## 同期出处

- `S5E-c0107b7820d3`　`archive asset FINAL_MECHANISM_PHENOMENOLOGY_REPORT.md`
- `S5E-64a6c99a1cc8`　`archive asset case_inventory.csv`
- `S5E-ea3bad33a5c8`　`archive asset hypothesis_decision_table.csv`
- `S5E-4ecf5b3223e7`　`archive asset 11. RL-LAM-ScanOpt\05. Stage 4-5 - Mechanism Discovery & Phenomenological Model\RL-LAM多尺度扫描组织规律的描述符与工况依赖型唯象建模 Stage 5.md`

## Data, definitions and diagnostics

- [case_inventory.csv](../../../../data/mechanism_phenomenology_autonomous_v01/case_inventory.csv) · S5E-64a6c99a1cc8
- [case_metadata_master.csv](../../../../data/mechanism_phenomenology_autonomous_v01/case_metadata_master.csv) · F-8f801877ea36102269ee
- [scan_order_descriptors.csv](../../../../data/mechanism_phenomenology_autonomous_v01/scan_order_descriptors.csv) · F-645d2706ee6016af8f6c
- [spatial_response_descriptors.csv](../../../../data/mechanism_phenomenology_autonomous_v01/spatial_response_descriptors.csv) · F-d2d08a2a1265f7996b1d
- [hypothesis_decision_table.csv](../../../../data/mechanism_phenomenology_autonomous_v01/hypothesis_decision_table.csv) · S5E-ea3bad33a5c8
- [counterexample_cases.csv](../../../../data/mechanism_phenomenology_autonomous_v01/counterexample_cases.csv) · F-deffae04c427db42e831
- [phenomenological_model_comparison.csv](../../../../data/mechanism_phenomenology_autonomous_v01/phenomenological_model_comparison.csv) · F-786aa07ac393301065c7
- [formal_exclusion_ledger.csv](../../../../data/mechanism_phenomenology_autonomous_v01/formal_exclusion_ledger.csv) · F-36005dfcdc6101686c6c
- [HISTORICAL_RESULTS.md](HISTORICAL_RESULTS.md) · S5E-c0107b7820d3
