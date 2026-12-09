# Reading the N40 teacher inputs · N40 教师模型输入复核

This retrospective covers the 32 Abaqus/Standard Run009 decks used again in Run010. Each original INP matched the SHA-256 for its case in the public register. The checks below refer to this family of pre-partitioned N40 pilot/RES0 models. The single-drop and 32-drop activation work used another model family. [Case and input identities](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/evidence/external-assets/run009-identity.csv) · [Model families](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/FEA_METHODS.md)

本次复核逐一比对了 Run009 的 32 份原始 INP 与公开的案例哈希。Run010 复用这批计算。下面的核查限定于这一组预分区热源 N40 pilot/RES0 模型。材料激活的单滴及多滴试验另属其他模型系列。

## Active radiation boundary · 已确认的辐射边界输入偏差

All 32 decks set `ABSOLUTE ZERO=-173.15` and a Stefan–Boltzmann constant of 5.67 × 10⁻⁸. Each applied `*Sradiate` to the external surface with ambient 20 and emissivity 0.285. The archived material table uses °C (20 °C room temperature, latent-heat interval 1375–1400 °C). Abaqus requires −273.15 for absolute zero on this scale. At fixed surface and sink temperatures above absolute zero, with the surface hotter, using the archived origin decreases the difference of their fourth powers and underestimates outward radiation. The input discrepancy is established. Its effect on transient temperatures, plastic strain, case rankings and the calibrated bow residuals has yet to be measured. A shared setting across cases offers no guarantee of cancellation. [Parameter cards by model ID](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/models/model_parameter_register.csv) · [Abaqus physical constants](https://docs.software.vt.edu/abaqusv2026/English/SIMACAEKEYRefMap/simakey-r-physicalconstants.htm) · [Surface radiation law](https://docs.software.vt.edu/abaqusv2026/English/SIMACAEPRCRefMap/simaprc-c-thermal.htm)

32 份输入均在外表面施加辐射，环境温度 20，发射率 0.285，斯特藩–玻尔兹曼常数 5.67 × 10⁻⁸。项目归档的材料表采用摄氏温标，室温 20 °C，潜热区间 1375–1400 °C。输入原点 −173.15 °C 与应取的 −273.15 °C 相差 100 K。在同一组给定的表面和环境温度下，若表面较热，错误原点减小两者绝对温度四次方之差，低估向外辐射散热。温度历程、塑性应变、案例排名与弯曲残差受影响的程度，仍需配对计算。共用错误设置的不同排列也可能受到不同程度的影响。以 G1_B0 为例，已登记输入的第 2503 行为热辐射常数，第 2540–2541 行为辐射载荷。

**Smallest informative follow-up.** Retain G3_B0 and G3_S1 as a matched baseline and weak perturbation. Change only the radiation origin in copies of their decks. Compare their temperature histories at common endpoints, final IP PE11, C11 and signed bow, then recompute the within-background change and residual. G3_C12 gives a further test at the largest published absolute residual. Agreement in this subset would qualify only these cases. A corrected 28/28 or revised error summary requires re-evaluating the four baselines and 28 perturbations. [Original residuals](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run009/s5_relation_residuals.csv)

**最小配对复核。** G3_B0 与弱扰动 G3_S1 提供同背景对照。后续若获准求解，可在输入副本中只改辐射原点，按共同端点比较温度历程，再比较终态积分点 PE11、C11、signed bow、背景差值与残差。G3_C12 可进一步检验原最大绝对残差处的响应。这个子集只能回答对应案例的问题。要给出修正后的 28/28 或总体误差，需要四个基线和 28 个扰动的修正工况结果。

## Material and discretisation · 材料输入与离散尺度

| Record in the 32 decks | What can be inferred |
|---|---|
| The `*Plastic` card contains 12 temperatures with one yield stress at zero plastic strain per temperature. | The tabulation defines temperature-dependent yielding with perfect plasticity at fixed temperature. It supplies no measured stress–plastic-strain hardening curve. |
| From 1375 to 1400 °C, Young’s modulus falls from 15 to 0.1 GPa and yield stress from 2 MPa to 0.01 MPa. `*Latent Heat` specifies 256,000 J/kg over this interval. | The model represents thermal latent heat and steep mechanical softening. The decks contain no annealing or explicit plastic-memory reset and no melt-flow solution. The high-temperature response is a modelling assumption. |
| The plate uses 1,008 four-node coupled plane-strain CPE4T elements. All 81 coupled steps use `DELTMX=400`. | This is a limit of 400 degrees on the nodal temperature change per time increment. Actual increments can be smaller. RES0/1/2 varied time resolution on the same mesh. Those runs establish neither spatial mesh convergence nor convergence of absolute bow. |
| A20 and B12 accumulated 33,034 and 19,188 warning headers across the two batches. Warnings included large strain increments, increments where plasticity was not attempted and element distortion. | Job completion made the saved fields available. The warning counts alone do not locate the source of a case residual or certify the high-strain material path. |

| 32 份输入中可核查的记录 | 解释边界 |
|---|---|
| `*Plastic` 在 12 个温度点各给出一个零塑性应变屈服值。 | 给定温度下为理想塑性，屈服随温度变化。该表没有实测的应力–塑性应变硬化曲线。 |
| 1375 至 1400 °C 之间，弹性模量从 15 降至 0.1 GPa，屈服应力从 2 降至 0.01 MPa。区间潜热为 256,000 J/kg。 | 原模型包含潜热和陡峭的力学软化，没有退火卡、显式塑性记忆清零或熔池流动求解。高温响应取决于这些建模选择。 |
| 板截面采用 1,008 个四节点平面应变热力耦合 CPE4T 单元。81 个耦合步均用 `DELTMX=400`。 | 400 度是每个时间增量允许的节点温度变化上限。实际增量可更小。RES0/1/2 在同一网格上改变时间分辨率，尚不能据此确认空间网格收敛或弯曲幅值收敛。 |
| A20、B12 两批作业分别累计 33,034、19,188 个警告标题，含应变增量过大、该增量未尝试塑性计算及单元畸变。 | 作业完成可取得终态场。仅凭警告出现次数，无法确定某例残差的来源或高应变材料路径的精度。 |

Model ID `INP-955d8845f9644e6d` locates the representative G1_B0 material entries at lines 2446–2458 (elastic), 2472–2473 (latent heat) and 2474–2486 (plastic). `DELTMX` first appears at line 2525. [Material and step cards · 材料与分析步](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/models/model_parameter_register.csv) · [Warning and resolution records · 警告与增量核查](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/NUMERICAL_RELIABILITY.md) · [Abaqus coupled time stepping](https://docs.software.vt.edu/abaqusv2026/English/SIMACAEKEYRefMap/simakey-r-coupledtemperature-displacement.htm)

## Open mechanics questions · 待检验的力学解释

Does out-of-plane PE33 explain part of the remaining shape error? Do the high-temperature material assumptions contribute to particular warning events? Both are testable questions. A matched analysis would need component fields and residuals for the first, and warning locations, material states and controlled material-card variations for the second. The published PE11 projection and original residuals do not isolate either effect. [Field definition and evidence](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/PHENOMENOLOGICAL_MODEL.md)

面外 PE33 是否能解释部分形貌残差，高温本构假设是否增加特定警告，仍是开放问题。前者需要同例的分量场与形貌残差，后者需要警告位置、材料状态和受控的材料卡变更。原有 PE11 投影和残差不能独立判定这些因果关系。
