# A/B 受控数值精化与方向性塑性过程验证

2026-10-13T00:17:32.252476+08:00

## 1. 本轮能回答的问题

在固定 N40 网格、加载、材料、边界和同一当前执行环境下，检验 A/B 差异相对于时间离散变化是否可分辨，并补齐方向性 PE。A/B是为反例审查目的选取的两条不同序列，并非总体的随机独立抽样；frozen manifest中的independent仅按distinct理解。原始大库仅作为来源与历史基准；本轮没有拟合新 law，没有将增量或六次运行当作独立样本。

执行：**COMPLETED_AUTHORIZED_MATRIX**；科学：**NUMERICAL_SENSITIVITY_PERSISTS**。

## 本矩阵的具体发现

**原始全模型 U2 range**（原生长度）：A：0.00017536049 → 0.0001842425 → 0.00023284834（粗→细 +32.783%；中→细 +26.381%）；B：7.6118409e-05 → 8.4119984e-05 → 0.00010355621（粗→细 +36.046%；中→细 +23.105%）。细档 A−B=0.00012929213；最新观测漂移和 E12=6.8042062e-05，占 |D2| 的 52.627%。三档排序保持=True；终态分类=SENSITIVE_OR_NONMONOTONIC，包含过程核查后的分类=SENSITIVE_OR_NONMONOTONIC。

**signed bow**（原生长度）：A：0.00014780971 → 0.00015662994 → 0.00020443989（粗→细 +38.313%；中→细 +30.524%）；B：2.5412598e-05 → 3.0948391e-05 → 6.9695609e-05（粗→细 +174.256%；中→细 +125.199%）。细档 A−B=0.00013474428；最新观测漂移和 E12=8.6557162e-05，占 |D2| 的 64.238%。三档排序保持=True；终态分类=SENSITIVE_OR_NONMONOTONIC，包含过程核查后的分类=SENSITIVE_OR_NONMONOTONIC。

**底边 S11 峰值**（原生应力）：A：8849858.5 → 7937136.5 → 7063906.2（粗→细 -20.181%；中→细 -11.002%）；B：1178925.1 → 901369.91 → 628149.75（粗→细 -46.718%；中→细 -30.312%）。细档 A−B=6435756.5；最新观测漂移和 E12=1146450.4，占 |D2| 的 17.814%。三档排序保持=True；终态分类=FIXED_MESH_TEMPORAL_STABILITY_SUPPORTED，包含过程核查后的分类=SAMPLED_ORDERING_STABLE。

**底边拉伸线积分**（应力×长度）：A：27041.908 → 23534.728 → 20283.484（粗→细 -24.992%；中→细 -13.815%）；B：2991.0051 → 1959.8846 → 1083.697（粗→细 -63.768%；中→细 -44.706%）。细档 A−B=19199.787；最新观测漂移和 E12=4127.4313，占 |D2| 的 21.497%。三档排序保持=True；终态分类=FIXED_MESH_TEMPORAL_STABILITY_SUPPORTED，包含过程核查后的分类=SAMPLED_ORDERING_STABLE。

细档非弓形残差RMS/|bow系数|：A=0.09823，B=0.2876。这不是方差解释率；它提醒bow是一个固定形状投影，不能替代原始全模型U2范围或完整多峰/非对称曲线。PE状态近似只针对bow，未声称重建全部U2形状。

最终保守分类中得到幅值稳定性支持的量：无。仍敏感/非单调的量：teacher_u2_range, teacher_u2_absmax, bottom_U2_absmax, bottom_U2_range, bow, q_b, residual_rms, S11_bottom_min, tensile_fraction, compressive_integral, S11_bottom_IP_q95, PEEQ_mean, PEEQ_max, PE11_moment, PE11_mean, T_mean。不能将量的总数或排序保持当成全模型通过率。

PE 全场：A 中→细 RMS=0.0006523793，B=0.0006920297，细档 A−B RMS=0.009067251；两条同序列漂移 RMS 之和/序列差 RMS=0.1483；S 全场：A 中→细 RMS=190692.3，B=84952.07，细档 A−B RMS=1702392；两条同序列漂移 RMS 之和/序列差 RMS=0.1619。这里是分量向量的描述性距离；PE工程剪切没有转成张量不变量，不能称其为应变能或误差上界。

终态S11峰值、底排IP最大值和拉伸积分虽通过衰减及差值分离的算术筛查，但B在中→细仍有约30%峰值和45%拉伸积分变化。最终仅保留SAMPLED_ORDERING_STABLE，原筛查标签另列；没有把缓慢衰减当成幅值已收敛。见FINAL_INTERPRETATION_QUALIFICATION.md。

完整底边曲线的固定x权重比较：U2：细档A−B曲线RMS=0.0001010767、Linf=0.000171422；A/B各自中→细RMS之和=6.323812e-05（占序列差RMS 62.564%）；S11_mean：细档A−B曲线RMS=1225017、Linf=7157384；A/B各自中→细RMS之和=221036.3（占序列差RMS 18.044%）。曲线距离的最新漂移和同样不是严格误差界。

六配置最大保存节点温度在 2290.857–2316.970（原温标）之间，进入原本构的高温弱化区。PEEQ 积累中，加热占 34.91–35.07%，轨间冷却占 48.04–48.64%，末冷却占 16.45–16.89%。所以只解释热源开启时的状态会漏掉多数累计塑性演化；这项分解描述已有数值模型，不是温度实测。

末态 AC YIELD=1 的参考面积比例为 1–1；完整张量计算的域均 Mises 应力为 579.923–579.980×10⁶ 原生应力，域均 S33 为 579.920–579.980×10⁶。它们接近原室温屈服表 580×10⁶，并与非零 PE33 共同突出平面应变约束。底边 S11 较低不能改写成所有残余应力都较低。

面内边界只有节点127的U1/U2及节点3的U2，没有外加机械力或分布夹持。根据静力合力与力矩平衡，这种消除刚体运动的支承在自由热变形平衡中并不要求非零合反力；求解残差和离散路径会出现在原始RF中。因此不把微小RF曲线或其相对漂移解释为夹持强弱。真正需继续辨别的是空间非均匀热塑性自约束、平面应变约束和数值路径。

细档最早可分辨的共同端点：温度在step 9（event 5），完整PE在step 9。A/B前四条轨道均为0,2,4,6，第五次才分为A=8、B=7；因此应解释为扫描位置历史从这里分开后的耦合响应，而不是未核实的轨内移动方向。精细时间内更早何时出现差异不由端点数据断言。细档温度场A/B差的最大端点RMS=311.6806，末态降至7.859298e-05；PE全场末态差RMS=0.009067251仍保留。单一末态温度或域均温度不足以替代完整历史，但这一时序关联本身不构成独立因果验证。

无拟合空间 PE11+PE12 状态近似的末态绝对 bow 误差范围为 1.931886e-08–6.925992e-06 原生长度；最差为 v04_a_res2，实际 0.00020443989、近似 0.00019751389。域平均 PE11 矩近似误差最大 0.000157531。空间放置与剪切信息在这些状态诊断中有用，但它使用已经求解的PE，且LE同核对照仍不闭合；不能据此宣称机制唯一或已得到扫描序列预测器。

剪切项不是通用改进：2/6配置加入PE12后末态绝对误差反而增大（v04_a_res2：仅PE11误差2.881641e-06，加PE12后-6.925992e-06；v04_b_res2：仅PE11误差-1.815116e-06，加PE12后-4.988354e-06）。因此保留原PE11近似、剪切扩展和LE对照全部结果，不能在每例中选择误差最小的表达式后宣称统一规律。

把全部81端点保留后，该状态近似最强过程反例是 v04_b_res2 的 step 21（heat_end，t=36.2s）：actual bow=0.00087116277，PE近似=0.00028091256，误差=-0.00059025022。热过程中的弹性/热应变贡献、非梁厚向变形和应变测度使末态近似不能直接搬到全过程。

21组冻结位置×条宽中的 PE11 矩 A/B 排序保持 19/21；最新观测漂移小于细档序列差 14/21；两例漂移均衰减 4/21。不能只选中截面或最好的一种条宽称局部塑性全域稳定。

同序列过程定位：A在完成event 17时（t=61.2s）冷却端点bow漂移的单事件变化最大，为3.378064e-06；当时累计bow漂移2.727453e-05，空间PE11+PE12近似的变化2.354562e-05；B在完成event 18时（t=64.8s）冷却端点bow漂移的单事件变化最大，为2.956892e-06；当时累计bow漂移2.494593e-05，空间PE11+PE12近似的变化2.134801e-05。全部40个事件与末冷却保留于resolution_drift_timeline.csv及图09。末态大漂移不等于已证明发生一次离散分支跳跃；这些共同端点只能显示漂移的积累与塑性状态的伴随变化。

过程核查未衰减的具体指标/案例/阶段保留于 process_stability_checks.csv（59项），不以终态曲线重叠代替全过程证据。

## 2. 来源、真实过程和被冻结的对照

A 为 N40S3R44CNS_N40_B16_uncertainty_53b82d0a5dba；B 为 N40S3R39N2440B60_N40_B01_n40_u2_near_604454e7b391。完整排列及原文件字节 hash 在 source_and_runtime_manifest.json。逐 BF 加载行恢复排列并匹配原 metadata。A/B 非顺序语义块一致；比较保留全部 step、set、DFLUX OP、散热、边界和物理时长。C/D 是另一对同排列历史病例，只复核未新增求解。

所有 A/B/C/D 81 step 的 ODB diagnostic procedureCode 均为73（瞬态全耦合）；INP 未设 STEADY STATE，诊断自动增量及日志控制一致。通用 OdbStep.procedure 的 STEADY STATE 字符串是与这些区分性信息不符的标签，不能据其判定稳态。已核实实际过程身份；没有声称知道厂商未公开的内部字符串实现原因。[官方过程代码说明](https://docs.software.vt.edu/abaqusv2025/English/SIMACAESUBRefMap/simasub-c-uel.htm)支持71与72/73的区分。

每轨0.2秒热源、3.4秒轨间冷却、末冷却1200秒保持，总物理时长1344秒；BF=8e10同时作用于对应0.002宽、上部0.001厚的八单元加热区，无轨内移动源、无 user DFLUX调用。CPE4T平面应变、NLGEOM、温变材料表、六排厚向元素及原热边界保持。温变密度的旧警告、高温理想化和 absolute-zero 设置未修复；本轮不能认证它们的物理正确性。源文件实际启用了对流（46.5、环境20）和辐射（发射率0.285、环境20），absolute zero=-173.15影响辐射温标；若温标意图是摄氏度，该值需另行审计，不能视为不参与计算的装饰参数。六配置完全保留原值。密度是求解器警告，absolute-zero是分析者审计疑点；详见 THERMAL_IMPLEMENTATION_CLARIFICATION.md。

RES0 原始 initial/max/DELTMX 完整复现；RES1/2 分别缩半/四分之一；显式 min 不变（热步2e-30、冷步3.4e-30）；INC999999不变。DELTMX是温度增量控制，初始增量是自动控制建议，不是 dwell。没有改变容差、稳定化或塑性算法。这条复合精化不能隔离其中单个控制的因果贡献。

当前 Abaqus2024 RELr426，4CPU、THREADS、memory1024MB、gpus0、standard_parallelALL、direct_solverDMP。历史 A 为14CPU/MPI；历史可执行文件 hash 不能事后恢复，当前环境 hash已保存。六次新运行保持同一环境。新旧结果差异不会被自动归因于 PE 输出。

未发现适用 AGENTS.md 或 Agent文件通信协议。按实际 Run index / teacher notes 的独立 run、记录授权和边界方式登记在新 manifest；没有改动 frozen Stage3索引。直接 Abaqus runner是唯一提交通道；不调用GUI队列。

## 3. 实际执行与成本

| job        | solver_status   |   wall_minutes |   accepted_increments |   frames |   ODB_GiB |   observed_peak_owned_RSS_GiB | monitor_coverage                                                                                     |
|:-----------|:----------------|---------------:|----------------------:|---------:|----------:|------------------------------:|:-----------------------------------------------------------------------------------------------------|
| v04_a_res0 | SUCCESS         |       11.04276 |                  3031 |     3112 |  1.389097 |                     0.5080223 | complete periodic sampling                                                                           |
| v04_b_res0 | SUCCESS         |       11.71605 |                  3011 |     3092 |  1.380281 |                     0.5052605 | complete periodic sampling                                                                           |
| v04_a_res1 | SUCCESS         |       15.10739 |                  4198 |     4279 |  1.902292 |                     0.4730568 | 2026-10-12T22:23:15+08:00 until completed; peak_owned_rss is observed lower bound, not full-run peak |
| v04_b_res1 | SUCCESS         |       16.39988 |                  4215 |     4296 |  1.909911 |                     0.5179176 | complete periodic sampling                                                                           |
| v04_a_res2 | SUCCESS         |       25.62645 |                  7151 |     7232 |  3.203888 |                     0.5502892 | complete periodic sampling                                                                           |
| v04_b_res2 | SUCCESS         |       27.14874 |                  7144 |     7225 |  3.200947 |                     0.5498924 | complete periodic sampling                                                                           |

6/6完整启动，2/2datacheck登记。第1次datacheck被本机命令行拒绝gpus参数，未进输入处理；仍保守占一个检查槽位。第2次通过，仅有原密度警告。核心和可选输出统一冻结后才启动production。A_RES1的本地监测曾因瞬时.lsm目录消失退出，原solver继续并正常完成；依据原PID创建时间、输入hash、STA/launcher成功记录及writer退出恢复，不重跑。该次exit code不可追溯，记null；峰内存仅是有记录区间的下界。故不能声称全部作业连续无间断监测。其余运行资源与scratch均统计在v04目录，当前估算见latest_budget.json。后台监督程序每次只提交一个，任何分析/数据/预算关卡失败都停止后续提交。

## 4. RES0与历史基准

原 teacher **u2_range** 是最终冷却末帧、全模型节点U2的max−min；它不同于底边max|U2|。源定义来自 run_41_native_N24_N40_focused_batch60_odb_teacher_extraction.py。

| label   | metric           |         historical |               RES0 |   difference |   relative_to_history |
|:--------|:-----------------|-------------------:|-------------------:|-------------:|----------------------:|
| A       | teacher_u2_range |       0.0001753605 |       0.0001753605 |            0 |                     0 |
| A       | bottom_U2_absmax |       0.0001696281 |       0.0001696281 |            0 |                     0 |
| A       | bow              |       0.0001478097 |       0.0001478097 |            0 |                     0 |
| A       | S11_bottom_max   | 8849858            | 8849858            |            0 |                     0 |
| A       | tensile_integral |   27041.91         |   27041.91         |            0 |                     0 |
| B       | teacher_u2_range |       7.611841e-05 |       7.611841e-05 |            0 |                     0 |
| B       | bottom_U2_absmax |       5.196608e-05 |       5.196608e-05 |            0 |                     0 |
| B       | bow              |       2.54126e-05  |       2.54126e-05  |            0 |                     0 |
| B       | S11_bottom_max   | 1178925            | 1178925            |            0 |                     0 |
| B       | tensile_integral |    2991.005        |    2991.005        |            0 |                     0 |

完整底边曲线复现差异：

| label   | comparison         | variable   |   weighted_RMS |         Linf |
|:--------|:-------------------|:-----------|---------------:|-------------:|
| A       | historical_to_RES0 | U2         |   4.44864e-17  | 9.901476e-17 |
| A       | historical_to_RES0 | S11_mean   |   0            | 0            |
| B       | historical_to_RES0 | U2         |   1.542928e-21 | 6.776264e-21 |
| B       | historical_to_RES0 | S11_mean   |   0            | 0            |

历史与RES0接受路径（仅STA打印精度）：

| label   |   historical_accepted |   RES0_accepted | accepted_keys_identical   |   historical_failed_attempts |   RES0_failed_attempts | precision                                                                          |   dt_max_abs_difference |   step_time_max_abs_difference |   total_time_max_abs_difference |   equilibrium_iterations_max_abs_difference |
|:--------|----------------------:|----------------:|:--------------------------|-----------------------------:|-----------------------:|:-----------------------------------------------------------------------------------|------------------------:|-------------------------------:|--------------------------------:|--------------------------------------------:|
| A       |                  3031 |            3031 | True                      |                          224 |                    224 | original printed STA fields; equality does not imply bitwise solver-state identity |                       0 |                              0 |                               0 |                                           0 |
| B       |                  3011 |            3011 | True                      |                          232 |                    232 | original printed STA fields; equality does not imply bitwise solver-state identity |                       0 |                              0 |                               0 |                                           0 |

新输出增加PE，故不要求整个ODB字节相同。PEEQ加权均值与历史简单IP均值有细小定义差异，不能把这种差异解释为求解漂移；逐IP复核见基准场对照。重现历史不等于历史协议已经时间收敛。

## 5. 实际接受时间离散

| job        | label   |   resolution | stage   |   accepted |   duration |   time_weighted_median |       dt_max |    dt_median |
|:-----------|:--------|-------------:|:--------|-----------:|-----------:|-----------------------:|-------------:|-------------:|
| v04_a_res0 | A       |            0 | heat    |       1448 |          8 |            0.009504125 |  0.01000001  |  0.004746094 |
| v04_a_res0 | A       |            0 | cool    |       1545 |        136 |            0.2         |  0.2000002   |  0.03649117  |
| v04_a_res0 | A       |            0 | final   |         38 |       1200 |           60           | 60.00001     | 34.59902     |
| v04_b_res0 | B       |            0 | heat    |       1446 |          8 |            0.00999999  |  0.01000001  |  0.004746094 |
| v04_b_res0 | B       |            0 | cool    |       1527 |        136 |            0.2         |  0.2         |  0.03463809  |
| v04_b_res0 | B       |            0 | final   |         38 |       1200 |           60           | 60           | 30.75469     |
| v04_a_res1 | A       |            1 | heat    |       1931 |          8 |            0.004999999 |  0.00500001  |  0.004999995 |
| v04_a_res1 | A       |            1 | cool    |       2209 |        136 |            0.09999996  |  0.1000001   |  0.0999999   |
| v04_a_res1 | A       |            1 | final   |         58 |       1200 |           30           | 30           | 30           |
| v04_b_res1 | B       |            1 | heat    |       1933 |          8 |            0.004999999 |  0.00500001  |  0.004999995 |
| v04_b_res1 | B       |            1 | cool    |       2224 |        136 |            0.09999996  |  0.1000001   |  0.0999999   |
| v04_b_res1 | B       |            1 | final   |         58 |       1200 |           30           | 30           | 30           |
| v04_a_res2 | A       |            2 | heat    |       3407 |          8 |            0.002499998 |  0.002500013 |  0.002499998 |
| v04_a_res2 | A       |            2 | cool    |       3646 |        136 |            0.04999995  |  0.05000019  |  0.04999995  |
| v04_a_res2 | A       |            2 | final   |         98 |       1200 |           15           | 15           | 15           |
| v04_b_res2 | B       |            2 | heat    |       3408 |          8 |            0.002499998 |  0.002500013 |  0.002499998 |
| v04_b_res2 | B       |            2 | cool    |       3637 |        136 |            0.04999995  |  0.05000019  |  0.04999995  |
| v04_b_res2 | B       |            2 | final   |         99 |       1200 |           15           | 15.00002     | 15           |

表中time_weighted_median以每个接受dt作为时间权重；failed attempt不计入实际时间覆盖。逐step dt分位、接受/失败尝试、迭代及最大保存节点温度变化在accepted_increment_summary.csv。ODB单精度timePeriod产生的微秒级累计偏差已独立保留为raw时间；主轴用源INP声明的物理时长，逐step端点对齐。插值只在一个step内，固定21点共同后处理轴，夹逼宽度保留，未强迫solver命中输出时刻。

三档是自动增量的复合路径，不能以名义2倍关系作Richardson/GCI或拟合收敛阶。Gate C依据实际时间覆盖；科学符号变化本身没有中止已授权RES2。

## 6. 幅值、方向和A−B差值

| job        |   teacher_u2_range |   bottom_U2_absmax |          bow |   residual_rms |   S11_bottom_max |   tensile_integral |   compressive_integral |   PE11_moment |   PEEQ_mean |
|:-----------|-------------------:|-------------------:|-------------:|---------------:|-----------------:|-------------------:|-----------------------:|--------------:|------------:|
| v04_a_res0 |       0.0001753605 |       0.0001696281 | 0.0001478097 |   1.862705e-05 |        8849858   |          27041.91  |               68893.49 |   0.004984571 |  0.071635   |
| v04_b_res0 |       7.611841e-05 |       5.196608e-05 | 2.54126e-05  |   1.763065e-05 |        1178925   |           2991.005 |               69784.47 |  -0.005824883 |  0.07119882 |
| v04_a_res1 |       0.0001842425 |       0.0001794856 | 0.0001566299 |   1.975174e-05 |        7937136   |          23534.73  |               70562.63 |   0.01069315  |  0.07225491 |
| v04_b_res1 |       8.411998e-05 |       6.023677e-05 | 3.094839e-05 |   2.005231e-05 |         901369.9 |           1959.885 |               71172.62 |  -0.003661543 |  0.07179607 |
| v04_a_res2 |       0.0002328483 |       0.0002281619 | 0.0002044399 |   2.008279e-05 |        7063906   |          20283.48  |               71968.88 |   0.05318466  |  0.07290328 |
| v04_b_res2 |       0.0001035562 |       9.472752e-05 | 6.969561e-05 |   2.00428e-05  |         628149.8 |           1083.697 |               72566.16 |   0.0332336   |  0.07239925 |

| metric               |                 D0 |                 D1 |                 D2 |          deltaA01 |          deltaA12 |          deltaB01 |          deltaB12 |                E12 |   E12_over_absD2 | sampled_ordering_stable   | classification            |
|:---------------------|-------------------:|-------------------:|-------------------:|------------------:|------------------:|------------------:|------------------:|-------------------:|-----------------:|:--------------------------|:--------------------------|
| teacher_u2_range     |       9.924208e-05 |       0.0001001225 |       0.0001292921 |      8.882016e-06 |      4.860584e-05 |      8.001574e-06 |      1.943623e-05 |       6.804206e-05 |        0.5262661 | True                      | SENSITIVE_OR_NONMONOTONIC |
| teacher_u2_absmax    |       0.000118233  |       0.0001194671 |       0.0001344976 |      9.635565e-06 |      4.99342e-05  |      8.401443e-06 |      3.490379e-05 |       8.483799e-05 |        0.6307772 | True                      | SENSITIVE_OR_NONMONOTONIC |
| bottom_U2_absmax     |       0.000117662  |       0.0001192488 |       0.0001334343 |      9.857467e-06 |      4.867627e-05 |      8.270687e-06 |      3.449075e-05 |       8.316702e-05 |        0.6232805 | True                      | SENSITIVE_OR_NONMONOTONIC |
| bottom_U2_range      |       0.0001120151 |       0.0001132189 |       0.0001334343 |      8.957884e-06 |      4.85249e-05  |      7.754115e-06 |      2.830948e-05 |       7.683438e-05 |        0.5758217 | True                      | SENSITIVE_OR_NONMONOTONIC |
| bow                  |       0.0001223971 |       0.0001256816 |       0.0001347443 |      8.820229e-06 |      4.780994e-05 |      5.535793e-06 |      3.874722e-05 |       8.655716e-05 |        0.642381  | True                      | SENSITIVE_OR_NONMONOTONIC |
| q_b                  |       0.0002081584 |       0.0002137441 |       0.0002291569 |      1.500039e-05 |      8.130943e-05 |      9.414614e-06 |      6.589663e-05 |       0.0001472061 |        0.642381  | True                      | SENSITIVE_OR_NONMONOTONIC |
| residual_rms         |       9.964049e-07 |      -3.005731e-07 |       3.998973e-08 |      1.124689e-06 |      3.310457e-07 |      2.421667e-06 |      9.517153e-09 |       3.405629e-07 |        8.516258  | False                     | SENSITIVE_OR_NONMONOTONIC |
| S11_bottom_max       | 7670933            | 7035767            | 6435756            | 912722            | 873230.2          | 277555.2          | 273220.2          | 1146450            |        0.1781376 | True                      | SAMPLED_ORDERING_STABLE   |
| S11_bottom_min       |  -58315.12         | -252944.6          | -520990.4          | 138500.7          | 215779.8          |  56128.75         |  52266.12         |  268045.9          |        0.5144929 | True                      | SENSITIVE_OR_NONMONOTONIC |
| tensile_fraction     |       0.01716858   |       0.0206352    |       0.02766279   |      0.005148482  |      0.006131946  |      0.008615102  |      0.01315954   |       0.01929148   |        0.6973804 | True                      | SENSITIVE_OR_NONMONOTONIC |
| tensile_integral     |   24050.9          |   21574.84         |   19199.79         |   3507.18         |   3251.244        |   1031.121        |    876.1876       |    4127.431        |        0.2149728 | True                      | SAMPLED_ORDERING_STABLE   |
| compressive_integral |    -890.9833       |    -609.9929       |    -597.2854       |   1669.142        |   1406.248        |   1388.152        |   1393.54         |    2799.788        |        4.687522  | True                      | SENSITIVE_OR_NONMONOTONIC |
| S11_bottom_IP_max    | 7901826            | 7298147            | 6714854            | 894006            | 872526            | 290327.2          | 289233.5          | 1161760            |        0.1730134 | True                      | SAMPLED_ORDERING_STABLE   |
| S11_bottom_IP_q95    | 1452421            | 1314758            | 1129585            | 270606.4          | 287995.3          | 132943.9          | 102821.8          |  390817.1          |        0.345983  | True                      | SENSITIVE_OR_NONMONOTONIC |
| PEEQ_mean            |       0.0004361831 |       0.0004588415 |       0.0005040246 |      0.0006199067 |      0.000648371  |      0.0005972483 |      0.0006031879 |       0.001251559  |        2.483131  | True                      | SENSITIVE_OR_NONMONOTONIC |
| PEEQ_max             |       0.001677886  |       0.002340719  |       0.003410712  |      0.002701312  |      0.001624972  |      0.002038479  |      0.0005549788 |       0.00217995   |        0.6391482 | True                      | SENSITIVE_OR_NONMONOTONIC |
| PE11_moment          |       0.01080945   |       0.01435469   |       0.01995106   |      0.00570858   |      0.04249151   |      0.00216334   |      0.03689514   |       0.07938665   |        3.97907   | True                      | SENSITIVE_OR_NONMONOTONIC |
| PE11_mean            |       1.881157e-05 |       2.132847e-05 |       2.514821e-05 |      2.424759e-05 |      5.520401e-05 |      2.173069e-05 |      5.138427e-05 |       0.0001065883 |        4.238404  | True                      | SENSITIVE_OR_NONMONOTONIC |
| T_mean               |       0.001443331  |      -0.0001313497 |      -7.841086e-05 |      0.0694618    |      0.02232118   |      0.06788712   |      0.02237412   |       0.0446953    |      570.0141    | False                     | SENSITIVE_OR_NONMONOTONIC |
| T_moment             |      -6.811956e-05 |      -2.102451e-05 |      -1.724021e-05 |      7.674084e-05 |      2.522623e-06 |      2.964579e-05 |      6.306926e-06 |       8.829549e-06 |        0.5121486 | True                      | UNRESOLVED_NEAR_ZERO      |
| RF_abs_sum           |      -2.355269e-05 |       1.640998e-11 |       2.03165e-07  |      4.321521e-11 |      2.146122e-07 |      2.355266e-05 |      1.146369e-08 |       2.260759e-07 |        1.11277   | False                     | UNRESOLVED_NEAR_ZERO      |

D是同水平A−B；E12是两条序列从RES1到RES2各自绝对漂移之和，**不是真解误差上界**。稳定排序与稳定幅值分别判断；非单调、反转和漂移大于差值都保留。近零温度矩/反力不能靠相对比值强行解释。完整曲线RMS/Linf另表，不混合U/S/PE量纲。

## 7. PE新证据：方向、位置和数值路径

实际 PE componentLabels为PE11、PE22、PE33、PE12，全81 step、每个接受增量保存。LE/EE/THE、IP COORD/IVOL、HFL、AC YIELD及原能量也保存。本机FieldOutput不暴露isEngineeringTensor属性，记录API_MEMBER_UNAVAILABLE；无局部material orientation，测得localCoordSystem=None，组件按实际标签读取。应变剪切分量遵循Abaqus应变输出约定，不与应力剪切直接相加。

参考积分点坐标与权重由输入节点、四点形函数和Jacobian计算，初始COORD/IVOL交叉校验。原始ODB和输入参考坐标分别保存。以当前Cauchy应力配参考窄条计算的力/矩只是参考构形代理，不冒充精确当前截面力矩。

七位置xi=.025,.1,.25,.5,.75,.9,.975，沿用v03半宽.25/.5/1pitch（全宽.5/1/2pitch），全部宽度结果都在表内。m_p0=Σz0 PE11 w0/Σz0²w0；先乘IP高度再积分，未先合并四IP。旧元素均值近似只做方法对照。

| job        |   PE11_mean |    PE22_mean |    PE33_mean |   PE11_moment |   PE22_moment |   PE33_moment |   PE12_moment |   LE11_moment |   PE_trace_absmax |   LE_vs_nodal_Hencky_rms_kinematic_only |
|:-----------|------------:|-------------:|-------------:|--------------:|--------------:|--------------:|--------------:|--------------:|------------------:|----------------------------------------:|
| v04_a_res0 | 0.002614958 | 0.0001751067 | -0.002790064 |   0.004984571 |  -0.004971556 | -1.301531e-05 |   -0.03103579 |  -0.01253113  |      1.164153e-09 |                             0.002319473 |
| v04_b_res0 | 0.002596146 | 0.0001939109 | -0.002790057 |  -0.005824883 |   0.005827145 | -2.264518e-06 |   -0.01024386 |  -0.02281905  |      1.396984e-09 |                             0.002147365 |
| v04_a_res1 | 0.002639205 | 0.0001499511 | -0.002789156 |   0.01069315  |  -0.01068252  | -1.062462e-05 |   -0.04203084 |  -0.003447112 |      1.164153e-09 |                             0.002432099 |
| v04_b_res1 | 0.002617877 | 0.000171291  | -0.002789168 |  -0.003661543 |   0.003663193 | -1.655758e-06 |   -0.02528608 |  -0.01734542  |      1.164153e-09 |                             0.00226581  |
| v04_a_res2 | 0.002694409 | 9.445666e-05 | -0.002788866 |   0.05318466  |  -0.0531761   | -8.559305e-06 |   -0.03724161 |   0.04347942  |      1.164153e-09 |                             0.002585514 |
| v04_b_res2 | 0.002669261 | 0.0001196138 | -0.002788875 |   0.0332336   |  -0.0332325   | -1.102896e-06 |   -0.06019811 |   0.02377335  |      1.164153e-09 |                             0.002421539 |

PE33实际不为零；域均PEEQ近似不代表方向塑性分布相同。全局PE11一阶矩也不预设等于bow或曲率，因为弯曲是空间几何响应，局部剪切、非弓形残差、有限变形及完整厚向张量都可能参与。空间完整矩、七截面厚向曲线与过程表用于检验这个不足。后验tensor_diagnostics明确不作为冻结的预测律。

LE−EE−PE−THE仅作为有限应变测度的非闭合诊断；没有将差值命名为未观测塑性。由U重建的Hencky应变只核查运动学/张量方向，属于同源运动学信息，不能当独立机制证据。

| comparison   | variable   |       weighted_RMS |               Linf | note                                                                                                                |
|:-------------|:-----------|-------------------:|-------------------:|:--------------------------------------------------------------------------------------------------------------------|
| A_RES0_RES1  | PE         |       0.0006605177 |       0.006329704  | IP reference area weighting for tensors; nodal equal weighting NT/U; component norm is a descriptive field distance |
| A_RES0_RES1  | S          |  202352.7          | 1375556            | IP reference area weighting for tensors; nodal equal weighting NT/U; component norm is a descriptive field distance |
| A_RES0_RES1  | NT11       |       0.06944227   |       0.07112312   | IP reference area weighting for tensors; nodal equal weighting NT/U; component norm is a descriptive field distance |
| A_RES0_RES1  | U          |       7.00117e-06  |       1.23529e-05  | IP reference area weighting for tensors; nodal equal weighting NT/U; component norm is a descriptive field distance |
| A_RES1_RES2  | PE         |       0.0006523793 |       0.007202351  | IP reference area weighting for tensors; nodal equal weighting NT/U; component norm is a descriptive field distance |
| A_RES1_RES2  | S          |  190692.3          | 1352325            | IP reference area weighting for tensors; nodal equal weighting NT/U; component norm is a descriptive field distance |
| A_RES1_RES2  | NT11       |       0.02231476   |       0.02285004   | IP reference area weighting for tensors; nodal equal weighting NT/U; component norm is a descriptive field distance |
| A_RES1_RES2  | U          |       3.48342e-05  |       4.99342e-05  | IP reference area weighting for tensors; nodal equal weighting NT/U; component norm is a descriptive field distance |
| B_RES0_RES1  | PE         |       0.000783197  |       0.01009906   | IP reference area weighting for tensors; nodal equal weighting NT/U; component norm is a descriptive field distance |
| B_RES0_RES1  | S          |   93084.19         |  354742            | IP reference area weighting for tensors; nodal equal weighting NT/U; component norm is a descriptive field distance |
| B_RES0_RES1  | NT11       |       0.06786795   |       0.06951523   | IP reference area weighting for tensors; nodal equal weighting NT/U; component norm is a descriptive field distance |
| B_RES0_RES1  | U          |       4.795836e-06 |       1.121089e-05 | IP reference area weighting for tensors; nodal equal weighting NT/U; component norm is a descriptive field distance |
| B_RES1_RES2  | PE         |       0.0006920297 |       0.007484296  | IP reference area weighting for tensors; nodal equal weighting NT/U; component norm is a descriptive field distance |
| B_RES1_RES2  | S          |   84952.07         |  345837.2          | IP reference area weighting for tensors; nodal equal weighting NT/U; component norm is a descriptive field distance |
| B_RES1_RES2  | NT11       |       0.0223677    |       0.02290726   | IP reference area weighting for tensors; nodal equal weighting NT/U; component norm is a descriptive field distance |
| B_RES1_RES2  | U          |       2.821781e-05 |       3.94225e-05  | IP reference area weighting for tensors; nodal equal weighting NT/U; component norm is a descriptive field distance |
| A_B_RES0     | PE         |       0.008085626  |       0.05540376   | IP reference area weighted component norm; separate dimensions, not an objective                                    |
| A_B_RES0     | S          | 2054089            |       1.473079e+07 | IP reference area weighted component norm; separate dimensions, not an objective                                    |
| A_B_RES1     | PE         |       0.008572695  |       0.06026363   | IP reference area weighted component norm; separate dimensions, not an objective                                    |
| A_B_RES1     | S          | 1875710            |       1.355703e+07 | IP reference area weighted component norm; separate dimensions, not an objective                                    |
| A_B_RES2     | PE         |       0.009067251  |       0.06287159   | IP reference area weighted component norm; separate dimensions, not an objective                                    |
| A_B_RES2     | S          | 1702392            |       1.22709e+07  | IP reference area weighted component norm; separate dimensions, not an objective                                    |

RF按实际原始值保留，末态接近零可来自自由度/平衡条件，不能说明缺反力，也不能由微小比值认定约束机制。内部热自约束与外部支承反力不是同一个量。能量0、未保存、未请求分别识别；小人工能或单条负特征值不提供精度/失稳证书。

应变运动学复核发现差异主要在面内体积部分，偏量和剪切差约单精度输出分辨率。厂商说明一阶全积分四边形使用选择性降阶/修正形变梯度，见[IP输出说明](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEOUTRefMap/simaout-c-std-elementintegrationpointvariables.htm)。当前结果与该公式特性相符，未证明所有误差都由该特性造成；没有将未修正节点梯度直接等同于求解器材料点应变。

### 无拟合的空间塑性状态诊断

以下三个近似在查看RES0后、提取RES1/2前声明：域平均PE11矩；沿长度按梁Green函数加权的PE11矩；再加入PE12剪切贡献。K(x)=L(5/8)(xi−2xi³+xi⁴)，a_PE11=Σ K z0 PE11 w0/I，a_PE12=Σ K-prime PE12 w0/h。来自小斜率梁运动学，未拟合系数。常量梯度/剪切极限通过patch测试。它忽略有限应变路径、非梁厚向变形及多轴弹性约束，是可失败的过程代理。

| job        |   bow_actual |   uniform_PE11_proxy |   spatial_PE11_proxy |   PE12_shear_proxy |   spatial_PE11_plus_PE12_proxy |   uniform_error |   spatial_PE11_error |   PE11_plus_PE12_error | status                                              |   LE_kernel_kinematic_only |
|:-----------|-------------:|---------------------:|---------------------:|-------------------:|-------------------------------:|----------------:|---------------------:|-----------------------:|:----------------------------------------------------|---------------------------:|
| v04_a_res0 | 0.0001478097 |         4.396392e-06 |         0.0001614546 |      -1.179616e-05 |                   0.0001496584 |   -0.0001434133 |         1.364485e-05 |           1.84869e-06  | FEA_STATE_DIAGNOSTIC_NOT_EXECUTABLE_SCAN_PREDICTION |               0.0001330807 |
| v04_a_res1 | 0.0001566299 |         9.43136e-06  |         0.0001656713 |      -1.080802e-05 |                   0.0001548632 |   -0.0001471986 |         9.041324e-06 |          -1.766693e-06 | FEA_STATE_DIAGNOSTIC_NOT_EXECUTABLE_SCAN_PREDICTION |               0.000141404  |
| v04_a_res2 | 0.0002044399 |         4.690887e-05 |         0.0002073215 |      -9.807633e-06 |                   0.0001975139 |   -0.000157531  |         2.881641e-06 |          -6.925992e-06 | FEA_STATE_DIAGNOSTIC_NOT_EXECUTABLE_SCAN_PREDICTION |               0.0001883271 |
| v04_b_res0 | 2.54126e-05  |        -5.137547e-06 |         3.197025e-05 |      -2.660003e-06 |                   2.931024e-05 |   -3.055015e-05 |         6.557647e-06 |           3.897644e-06 | FEA_STATE_DIAGNOSTIC_NOT_EXECUTABLE_SCAN_PREDICTION |               1.329595e-05 |
| v04_b_res1 | 3.094839e-05 |        -3.22948e-06  |         3.434459e-05 |      -3.415513e-06 |                   3.092907e-05 |   -3.417787e-05 |         3.396194e-06 |          -1.931886e-08 | FEA_STATE_DIAGNOSTIC_NOT_EXECUTABLE_SCAN_PREDICTION |               1.816402e-05 |
| v04_b_res2 | 6.969561e-05 |         2.931204e-05 |         6.788049e-05 |      -3.173237e-06 |                   6.470726e-05 |   -4.038357e-05 |        -1.815116e-06 |          -4.988354e-06 | FEA_STATE_DIAGNOSTIC_NOT_EXECUTABLE_SCAN_PREDICTION |               5.589048e-05 |

粗档的改进不能直接称为机制确认：它用真实FEA状态，且在看过RES0后提出；LE同核的运动学对照也未严格闭合。须在全部三档保留其误差与反例，检查状态近似是否仅靠误差抵消接近底边bow。热阶段的温度/弹性贡献可能使PE单独更不充分，所有热/冷/终点结果见no_fit_state_proxy_endpoints.csv。此结果不提供新序列的事前可执行预测。

## 8. 竞争解释与仍未解决的问题

M0（数值敏感性）、M1（真实热状态）、M2（方向性非弹性组织）可以同时存在。M0由同序列精化漂移判断；M1由热场/温度矩共同物理时刻比较；M2要求PE空间组织在中→细时保留且能对应差异，不能只展示最终PE解释图。准静态平衡中PE和位移可同步变化，因此没有人为要求PE提前一个frame。

本轮只涉及两个排列。即使PE与bow同向或漂移同步，也只是内部FEA状态过程关联；未得到新序列无需求解的事前预测器。未做网格对照，未单独隔离initial/max/DELTMX，未隔离历史MPI14与当前THREADS4对其他病例的影响，未验证高温本构或实验物理真实性。C/D异常仍需专门的单控制对照，不能用本轮A/B复合精化直接解释其成因。

## 9. 最值得保留的结论与下一批工作

以metric_decision_table逐指标限定支持范围。A在同一个排列下，精化同时带来U2/bow增大与底边拉应力峰值降低；这说明数值协议本身会移动工程指标，不能把这种变化误写成扫描策略造成的trade-off。若漂移仍持续，应优先保持同序列并隔离数值控制，避免立刻跑更多新排列或训练规律。若关键U2、应力与方向PE都稳定，才值得提出一对能区分过程解释的新序列前瞻对照。此次没有执行任何超出六配置的工作。

最小后续请求见NEXT_APPROVAL_REQUEST.md（仅在六配置结果确有需要时生成）；不会自动启动第七次或新datacheck。

## 10. 图件及其问题

- 01_final_curves_and_scalars.png：原始底边U2/S11形状与bow/拉伸积分是否稳定。
- 02_coupled_process_endpoints.png：扫描阶段端点与末冷却逐接受增量分别展示热矩、PE矩、bow、RF。
- 03_actual_accepted_time_refinement.png：实际接受时间覆盖是否细化。
- 04_PE11_thickness_all_widths.png：相同中截面的塑性厚向结构是否依赖分辨率/条宽。
- 05_contrast_vs_observed_drift.png：A−B相对于最新观测漂移是否可辨别，红色不是误差界。
- 06_PE11_field_drift_vs_sequence_difference.png：同序列数值漂移与同精度序列差异是否出现在同一位置。

- 07_no_fit_state_diagnostics_and_countercontrol.png：空间PE状态近似、域均矩与LE对照的误差，是否跨三档保留。
- 08_temperature_and_yield_activity_history.png：温度与上下半厚度的屈服活动是否共同演化。

- 09_resolution_drift_and_plastic_state_history.png：同序列中→细漂移如何随扫描事件积累，PE状态近似能跟随多少变化。

### 主要图件

完整底边曲线与标量 (archived illustration)

差值与最新观测漂移 (archived illustration)

方向塑性全场漂移 (archived illustration)

状态诊断及其反例 (archived illustration)

## 11. 复现与审计

run_all.py仅重建已有提取结果的分析/图/报告；Abaqus Python只读提取是独立白名单脚本。run_authorized_jobs.py默认dry-run，必须显式execute和批准manifest hash，额度和已有槽位不能绕过。continue_authorized_matrix.py用于本次授权范围内逐个关卡恢复，不重新初始化台账。所有来源终检/方法测试/输出清单见00_manifest。断线恢复先检查PID创建时间、ledger与job_status，不能直接重启作业。

本地单位保持原生一致单位；图中1e6缩放明确标注。若按模型材料与几何的SI解释，长度对应米、应力对应Pa；本报告不改变单位设置。固定随机性：没有随机拟合或重采样。

## 完成后关机的追加授权

用户于2026-10-13明确追加授权：当前工作完成后5分钟关机。该授权只覆盖本轮完成后的操作，未改变求解预算或冻结物理/数值协议。最终复核签署、完整性通过且本任务无写盘进程后，独立程序等待300秒再请求正常关机，不强制关闭其他程序。run_all.py不调用关机程序。实际安排和结果以00_manifest/shutdown_state.json为准；若应用阻止正常退出，不强杀。
