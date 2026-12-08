# RL-LAM 自主机制发现 v02

**最终 verdict：WARNING_CONDITIONAL_LAWS_ONLY**

本轮得到三条值得继续验证的条件回归关系，以及一条“绝对时间间隔丢失历史方向”的构造性反证；另保留两个探索候选和一个被否定候选。七条均进入registry。后续几何归一化候选LAW06有跨N信号，但不满足来源/批次稳健性；LAW07利用已有精确时间反转对照说明为何需要保留时间方向信息。没有找到能稳定解释整个 residual-stress spatial field、跨 N/来源迁移、并同时解决指定 N40 反例的低维表征。新结果不能升级为实验物理定律，也不能改写 Stage3 frozen claim。

## 1. 数据与证据边界

完整复核 v01 的审计、定义、2798条模型比较、假说判决、反例、19张图及十个设计。复核清单、哈希与图表联系表在00_manifest。复用 verified metadata，直接从原 bottom-boundary CSV 重建129点空间曲线；不导入可能写回v01的旧脚本。原数据库1368 discovered/1280 PASS/42 WARNING/46 FAIL；空间终态与元数据的排除沿用显式清单。正式1228完整排列中，N64五例仅作背景；其余1223用于本轮空间表征。

Native N12/16/24/40 共872（Stage3 frozen552加PPO320），N32辅助351。N32绝不计为Stage3 native验证。所有响应来自FEA numerical teacher，不使用surrogate预测作为真值。底边受约束U2与ELEMENT_NODAL平均S11不是卸夹后自由翘曲或全结构峰值。N、宽度、相对空间尺度、film条件共变，不能把N效应直接解释成纯轨道数因果。

|   N | split                 |   cases |
|----:|:----------------------|--------:|
|  12 | discovery             |     106 |
|  12 | retrospective_holdout |      12 |
|  16 | discovery             |      27 |
|  16 | retrospective_holdout |      91 |
|  24 | discovery             |     182 |
|  24 | retrospective_holdout |     128 |
|  32 | discovery             |     153 |
|  32 | retrospective_holdout |     198 |
|  40 | discovery             |     134 |
|  40 | forensic_excluded     |      85 |
|  40 | retrospective_holdout |     107 |
|  64 | context               |       5 |

65%是**sequence components的比例**，并非case数量比例：N12留出只有12例，N16 discovery只有27例，必须限制稳定性解释。为审查关键反例，两个相似序列连通分量合计85个N40案例全部排除出发现和验证训练，保留forensic分析；不是因响应不好而删除。原始全872仍用于明确标注的描述性PCA。分组是相似度代理而不是完整母序列谱系。

## 2. A/B：旧表征丢失了什么，N40根本序列区别是什么？

A=`N40S3R44CNS_N40_B16_uncertainty_53b82d0a5dba`；B=`N40S3R39N2440B60_N40_B01_n40_u2_near_604454e7b391`。第5个event开始轨道不同；第12步右侧扫描转向不同，后续左侧第二遍的时间位置显著不同。32/40个event位置不同。只有终态数据，不能声称机械响应在第5步开始分叉。事件表保存物理/归一化位置、已扫邻轨、邻轨等待rank、近期质心/离散、左右平衡和局部连续段。

G/R/tau中位数及mean jump几乎相同，但邻轨四分位间隔66.6–72.0 vs50.4–86.4秒。归一化IQR为0.0375 vs0.25。这个差异已经存在v01 quartile数据中：保留分布信息比重新命名更重要。时间是INP规定的3.6秒节拍，不是独立实测timing。

U2绝对峰相差3.264倍，S11正峰相差7.507倍。应力差异主要是左边缘局部峰；压缩积分几乎相同，而拉伸积分差别很大。因此不是整个热机械场统一放大。旧窗口平均、短跳计数和中位数抹掉了**何时、何处以及分布形状**。

| representation   |   dimensions |   pair_distance |   percentile_of_all_N40_pairs |
|:-----------------|-------------:|----------------:|------------------------------:|
| R0_old           |            3 |       2.493e-09 |                      0.003322 |
| R0_jump          |            1 |       0         |                      0.04721  |
| R0_extended      |            8 |       0.6847    |                      0.193    |
| R1_rank          |           12 |       0.2782    |                      0.07268  |
| R2_phase         |           12 |       0.9658    |                      0.2216   |
| R3_timing        |           11 |       0.5574    |                      0.1452   |
| R4_history       |           12 |       0.3598    |                      0.08821  |
| R6_motifs        |           14 |       0         |                      0.003662 |
| R7_exposure      |           12 |       0.6199    |                      0.1746   |
| R5_minimal       |            8 |       0.4215    |                      0.1392   |

N40扫描rank场、频谱与真实响应 (archived illustration)

R2 phase在本次标准化距离下区分最明显，但距离大小不能证明解释能力。粗motifs仍完全相同。R1的最强总体候选rank振荡比例也相同：O_r=0.947368。因此“发现稳定总体关系”与“解决重要碰撞”必须分别评价。

## 3. C–F：新表征的有效性与限制

构建rank field、phase、pair timing、history、exposure、motif六类；R5为discovery选择的八变量组合。R0_extended保留旧G/R/tau、mean jump、tau IQR、半程G、早期edge/LR，作为公平对照。定义和所有窗口在config与SEQUENCE_REPRESENTATION_LIBRARY。Rank field完整版本可逆；邻轨TV等于mean near timing，不能重复记为两个独立机制。全pair时差分布及rank总方差对排列是不变量，排除建模。

以下为native grouped内部验证的平均fold profile R²。PCA/scaler/最小特征选择在训练fold内重算；固定retrospective测试使用冻结discovery选择。PC坐标不跨fold直接拼接，profile指标包含未保留模态误差。

| representation   | response    |   leave_N_out |   leave_source_family_out |   retrospective_holdout |   run_GroupKFold |   sequence_GroupKFold |
|:-----------------|:------------|--------------:|--------------------------:|------------------------:|-----------------:|----------------------:|
| R0_extended      | S11_profile |       -0.1117 |                   -0.1587 |                0.05266  |         -0.07071 |              0.07985  |
| R0_extended      | U2_profile  |       -3.515  |                    0.8314 |                0.8854   |          0.8245  |              0.9083   |
| R0_jump          | S11_profile |       -0.5261 |                   -0.1119 |                0.02278  |         -0.06652 |              0.01932  |
| R0_jump          | U2_profile  |       -2.626  |                    0.6546 |                0.6218   |          0.4537  |              0.6643   |
| R0_old           | S11_profile |       -0.4961 |                   -0.2224 |               -0.0857   |         -0.1645  |             -0.007617 |
| R0_old           | U2_profile  |       -3.398  |                    0.7947 |                0.7352   |          0.6085  |              0.8378   |
| R1_rank          | S11_profile |       -0.1408 |                   -0.1487 |                0.09662  |          0.01567 |              0.1702   |
| R1_rank          | U2_profile  |       -3.103  |                    0.5031 |                0.3915   |          0.1215  |              0.6065   |
| R2_phase         | S11_profile |       -0.2373 |                   -0.3234 |                0.009982 |         -0.09352 |              0.07613  |
| R2_phase         | U2_profile  |       -4.867  |                    0.215  |                0.5029   |         -0.02784 |              0.6021   |
| R3_timing        | S11_profile |       -0.4524 |                   -0.1481 |                0.05363  |         -0.109   |              0.04092  |
| R3_timing        | U2_profile  |       -4.181  |                    0.7001 |                0.6747   |          0.508   |              0.7793   |
| R4_history       | S11_profile |       -0.3637 |                   -0.1782 |                0.07044  |         -0.08757 |              0.07648  |
| R4_history       | U2_profile  |       -3.491  |                    0.8804 |                0.8939   |          0.8396  |              0.915    |
| R5_minimal       | S11_profile |       -0.3709 |                   -0.2573 |                0.07933  |         -0.03881 |              0.01385  |
| R5_minimal       | U2_profile  |       -5.784  |                    0.7373 |                0.8781   |          0.6366  |              0.8409   |
| R6_motifs        | S11_profile |       -0.5828 |                   -0.3363 |               -0.2187   |         -0.2792  |             -0.07926  |
| R6_motifs        | U2_profile  |       -9.981  |                    0.494  |                0.7214   |          0.4755  |              0.688    |
| R7_exposure      | S11_profile |       -0.4813 |                   -0.1612 |                0.01686  |         -0.08711 |              0.0241   |
| R7_exposure      | U2_profile  |       -1.687  |                    0.5541 |                0.7048   |          0.2346  |              0.6209   |

U2的history family具有较好的内部预测，但加强旧基线已很强，R5没有普遍优势。S11场的提升小、来源/批次转移常负R²；所有低阶leave-N外推失败。树、PLS、spline只作为遗漏非线性诊断，其完整得分和不物理预测保留，未因最高R²替代简单规律。不同样本/分组/目标方式下的本轮分数不能直接与v01当作同一benchmark比较。

近邻不一致度使用within-N、discovery标准化、holdout到discovery的k=5邻居，响应坐标U2-PC1加S11-PC1–6等权。表值为近邻响应MSE/所有可选邻居平均MSE，低更好，1为随机参考；不是物理可辨识性证明。

| representation   |     12 |     16 |     24 |     32 |     40 |
|:-----------------|-------:|-------:|-------:|-------:|-------:|
| R0_extended      | 0.805  | 0.5586 | 0.8585 | 0.542  | 0.4066 |
| R0_jump          | 1.03   | 0.5915 | 0.911  | 0.6657 | 0.5741 |
| R0_old           | 0.9161 | 0.7652 | 0.8702 | 0.5496 | 0.4756 |
| R1_rank          | 0.6557 | 0.421  | 0.7478 | 0.4299 | 0.5783 |
| R2_phase         | 1.023  | 0.6602 | 0.9012 | 0.6202 | 0.4284 |
| R3_timing        | 0.8465 | 0.5229 | 1.023  | 0.4554 | 0.5209 |
| R4_history       | 0.6997 | 0.7104 | 0.8563 | 0.4878 | 0.4239 |
| R5_minimal       | 0.617  | 0.5959 | 0.8045 | 0.4727 | 0.6537 |
| R6_motifs        | 0.968  | 0.8219 | 0.8985 | 0.5336 | 0.6337 |
| R7_exposure      | 0.7126 | 0.8602 | 0.9486 | 0.616  | 0.5782 |

近邻响应不一致度：数值越低越好 (archived illustration)

R1在N12/16/24/32点估计改善，而N40变差；相对加强基线、bootstrap区间不跨零的改善主要在N16与N32辅助。R5在N40更差。这否定“信息更多就普遍更充分”。原始65点rank场、8特征旧基线、加4噪声特征的等条件Ridge诊断也已完成：高维rank没有稳定解决预测。不能据此否定lossless rank场的理论信息量。

## 4. G/H：响应场应如何理解？

全native描述性U2-PC1解释99.3038%，复现v01约99.3%。Discovery子集为99.7493%，说明比例受抽样影响。第一模式是近对称弓形，第二为反对称修正。99.3%是跨case幅值方差，不是每条低幅曲线都能用单弓形准确重建。N40 B的低幅、非对称及局部转折就是反例。

全native S11-PC1约27.8069%，discovery约30.9238%；达到90%需16个discovery模态。首模态有明显对称边缘集中，后续包括左右/内部再分配及局部结构；discovery PC2/PC3因相近特征值发生混合，不能机械沿用v01固定名字。保存loading、basis、scores及能量表，图03展示mean±SD。应力场复杂性与节点贡献的平均/外推尺度限制共同存在。

扫描与响应分别独立聚类，k=4预定、k3/5敏感性。聚类不能被强行命名为物理相；heldout silhouette、N/source依赖与scan-response ARI见UNSUPERVISED_RESPONSE_REGIMES。反向查询stress regime对应的sequence signatures已输出。所有聚类是探索性分区，不构成一对一组织规律。

S11 discovery空间模态及混合结构 (archived illustration)

## 5. I–K：七条登记候选与四条优先研究方向

| law_id   | feature                   | response                                                  | N_domain                                                                       | classification          | evidence_grade   |   counterexample_count |
|:---------|:--------------------------|:----------------------------------------------------------|:-------------------------------------------------------------------------------|:------------------------|:-----------------|-----------------------:|
| LAW-01   | rank_oscillation_fraction | U2_PC1                                                    | [12,16,24]; N40 mixed-protocol association fails dominant-protocol sensitivity | SOURCE_FAMILY_DEPENDENT | B                |                     59 |
| LAW-02   | T_k2_mean                 | S11_tensile_integral_per_length                           | []                                                                             | UNSTABLE                | D                |                     12 |
| LAW-03   | p3_1_lr                   | S11_signed_asymmetry                                      | [24]; N40 weak/provisional after numerical-protocol restriction                | SOURCE_FAMILY_DEPENDENT | B                |                     23 |
| LAW-04   | hist_recent_spread_mean   | S11_tensile_fraction                                      | [40]                                                                           | N_SPECIFIC              | B                |                     24 |
| LAW-05   | exposure_l1_k4_std        | U2_PC1                                                    | [24]                                                                           | N_SPECIFIC              | C                |                     35 |
| LAW-06   | rank_oscillation_fraction | bow_bending_strain_proxy                                  | [12,16,24,40] exploratory transport domain                                     | UNSTABLE                | C                |                      4 |
| LAW-07   | oriented_rank_field       | U2(x) and S11(x), response-dependent reversal sensitivity | [16, 24]                                                                       | SOURCE_FAMILY_DEPENDENT | B                |                      1 |

**LAW01，优先保留。** 空间rank梯度符号交替比例O_r对应U2-PC1：Y=a_N+b_N O_r。四个native N的斜率均正，bootstrap方向稳定；固定holdout R²约0.257/0.796/0.644/0.312。但N24/N40留PPO来源预测失败；相同O_r的关键pair不能解释。它是总体弯曲组织的条件代理，不是“越高越好”的普适优化规则。相对加强基线的增量在N16/N24最清楚，其他N区间允许无改善。

**LAW03，优先保留但新颖性有限。** Early-third LR=(1/n_early) sum(position-.5)，A_S=右半均S11−左半均S11，A_S=a_N+b_N LR_early。N24/N40条件校准可重复；N12仅12例holdout且discovery grouped失败，N16高rho但负R²。与v01早期quarter LR高度相关；不能宣称新独立状态变量。来源转移也有限。

**LAW04，N40特定关系。** RecentSpread=mean_t SD(position of preceding ≤4 scans)，tensile_fraction=a_40+b_40 RecentSpread。N40 holdout R²≈0.791；grouped≈0.677；留PPO/留surrogate≈0.798/0.694。N32辅助有相似信号；N12/16失败、N24方向/校准不稳定。N40与加强旧特征最高相关约0.984，独立增量仍弱；它的价值是简单、可解释的条件压缩。

**LAW02不保留为规律。** Two-track平均时间距离到拉伸积分在所有native holdout R²为负，虽然discovery相关显著。**LAW05仅探索。** Exposure波动到U2主要N24有弱信号，缺少增量和来源稳健性；不解释为thermal memory被识别。

**数值协议复查后的适用域收缩：** 上述R²先列出完整历史混合数据结果。N40有0.001/0.01/0.1秒三种初始冷却求解增量，共273/5/48例。只在主要0.001协议内、保留原划分重算时，LAW01 holdout R²降为−0.019，LAW03降为0.025，LAW04仍为0.818。因此LAW01不再把N40写作稳健域；LAW03主要保留N24，N40仅弱候选。所有原始案例仍在主表，敏感性排除单独记录，没有为了提升结果删案例。

**LAW07，优先保留为表征充分性的反证。** 已有N16/N24精确时间反转对照，在去除comments/heading、step名称及仅DFLUX轨道加载编号后，其余INP逐行完全一致，却有明显不同的终态U2/S11。共有四个不同排列对（去除重复序列配对），U2归一化L2差约0.023–1.308，S11约0.707–1.637。对照N40的非顺序INP内容并不完全相同，因此不计入此推论。数学上T_abs(π)=T_abs(reverseπ)，但所审查对照Y不同，故本域内Y不能只是T_abs的单值函数。rank谱能量和整段mean exposure也具有相同反转不变性。需要保留历史方向信息；这不是“反转总会增大变形”或“已经识别真实温度机制”。最弱翘曲反例的U2峰几乎相同但S11明显重分布，说明响应类型也关键。没有为代数反证捏造回归系数或CV分数。

所有公式、原始系数、400 component-bootstrap区间、支持/反例案例、x范围如下；PC公式必须连同已保存的discovery basis使用。

| law_id   |   N |   intercept |       beta |   beta_low |   beta_high |        R2 |   n_train |   n_holdout |
|:---------|----:|------------:|-----------:|-----------:|------------:|----------:|----------:|------------:|
| LAW-01   |  12 |   0.0007758 |  0.00104   |  0.0008153 |   0.001251  |  0.2572   |       106 |          12 |
| LAW-01   |  16 |  -0.0003041 |  0.001988  |  0.001471  |   0.002442  |  0.7961   |        27 |          91 |
| LAW-01   |  24 |  -0.002913  |  0.004007  |  0.003423  |   0.005068  |  0.6442   |       182 |         128 |
| LAW-01   |  32 |  -0.008305  |  0.008666  |  0.007643  |   0.009635  |  0.7223   |       153 |         198 |
| LAW-01   |  40 |  -0.01393   |  0.01353   |  0.01145   |   0.01579   |  0.3121   |       134 |         107 |
| LAW-02   |  12 |   3.86e+04  |  2.572e+05 | -1.004e+06 |   6.084e+05 | -0.4577   |       106 |          12 |
| LAW-02   |  16 |   1.396e+05 |  2.375e+05 | -6.477e+05 |   7.695e+05 | -0.1502   |        27 |          91 |
| LAW-02   |  24 |   5.468e+04 |  8.673e+05 |  3.239e+05 |   1.604e+06 | -0.004375 |       182 |         128 |
| LAW-02   |  32 |   1.994e+05 |  9.537e+05 | -4.795e+05 |   1.534e+06 |  0.111    |       153 |         198 |
| LAW-02   |  40 |   2.196e+05 |  2.127e+06 |  6.589e+05 |   3.051e+06 | -0.4814   |       134 |         107 |
| LAW-03   |  12 |  -5.248e+05 |  2.59e+06  |  1.161e+06 |   6.913e+06 |  0.3971   |       106 |          12 |
| LAW-03   |  16 |  -9.84e+04  |  3.909e+06 |  1.006e+06 |   6.651e+06 | -0.7762   |        27 |          91 |
| LAW-03   |  24 |  -1.494e+05 |  2.841e+06 |  2.497e+06 |   3.383e+06 |  0.346    |       182 |         128 |
| LAW-03   |  32 |   1.096e+05 |  3.415e+06 |  2.636e+06 |   5.483e+06 |  0.3727   |       153 |         198 |
| LAW-03   |  40 |  -1.368e+05 |  2.415e+06 |  1.513e+06 |   3.679e+06 |  0.2651   |       134 |         107 |
| LAW-04   |  12 |  -0.04105   |  0.6349    | -1.794     |   1.506     | -1.957    |       106 |          12 |
| LAW-04   |  16 |  -0.08218   |  1.328     |  0.4655    |   2.52      | -1.425    |        27 |          91 |
| LAW-04   |  24 |   0.09283   |  0.4961    |  0.1615    |   0.9749    |  0.09005  |       182 |         128 |
| LAW-04   |  32 |  -0.05921   |  1.741     |  1.454     |   2.07      |  0.5679   |       153 |         198 |
| LAW-04   |  40 |  -0.06263   |  2.211     |  1.824     |   2.552     |  0.7906   |       134 |         107 |
| LAW-05   |  12 |   0.001755  | -0.0001545 | -0.007125  |   0.006172  | -0.1099   |       106 |          12 |
| LAW-05   |  16 |   0.002124  | -0.008781  | -0.01694   |   0.001402  | -3.524    |        27 |          91 |
| LAW-05   |  24 |   0.001761  | -0.01062   | -0.0144    |  -0.00531   |  0.1059   |       182 |         128 |
| LAW-05   |  32 |   0.0008626 | -0.03739   | -0.04869   |  -0.02585   |  0.07205  |       153 |         198 |
| LAW-05   |  40 |   7.651e-05 | -0.04086   | -0.07331   |   0.01185   | -0.5892   |       134 |         107 |

LAW01条件关系的within-N留出检验 (archived illustration)

来源效应和校准失败均见law_source_effects/law_transfer_validation；最强反例登记在counterexample_registry。Grade B仅指明确domain内内部条件规律，Grade C是探索，D是不支持。没有A、没有experimental law。报告正文和最终registry优先于初筛候选文件中的临时grade。

## 6. N40是否被新表征真正解决？

以下对比完全排除了关键pair所属85-case分量的训练。检查预测A−B而不仅看输入距离，且区分正峰、积分、翘曲。相对差值误差0表示精确恢复，1表示把差值预测为0，>1可以是方向错误或大幅超估。

| representation   | response                        |   true_A_minus_B |   predicted_A_minus_B |   relative_contrast_error | correct_direction   |
|:-----------------|:--------------------------------|-----------------:|----------------------:|--------------------------:|:--------------------|
| R0_extended      | S11_max                         |        7.671e+06 |             2.389e+06 |                    0.6886 | True                |
| R0_extended      | S11_tensile_integral_per_length |        2.863e+05 |             3.426e+05 |                    0.1965 | True                |
| R0_extended      | U2_abs_max                      |        0.0001177 |             2.183e-05 |                    0.8145 | True                |
| R0_old           | S11_max                         |        7.671e+06 |            -0.002994  |                    1      | False               |
| R0_old           | S11_tensile_integral_per_length |        2.863e+05 |            -0.0006124 |                    1      | False               |
| R0_old           | U2_abs_max                      |        0.0001177 |            -7.055e-13 |                    1      | False               |
| R1_rank          | S11_max                         |        7.671e+06 |             1.221e+06 |                    0.8409 | True                |
| R1_rank          | S11_tensile_integral_per_length |        2.863e+05 |             1.656e+05 |                    0.4218 | True                |
| R1_rank          | U2_abs_max                      |        0.0001177 |             2.386e-05 |                    0.7972 | True                |
| R2_phase         | S11_max                         |        7.671e+06 |             7.188e+05 |                    0.9063 | True                |
| R2_phase         | S11_tensile_integral_per_length |        2.863e+05 |             9.131e+04 |                    0.6811 | True                |
| R2_phase         | U2_abs_max                      |        0.0001177 |            -0.0001475 |                    2.253  | False               |
| R3_timing        | S11_max                         |        7.671e+06 |             1.226e+06 |                    0.8402 | True                |
| R3_timing        | S11_tensile_integral_per_length |        2.863e+05 |             2.14e+05  |                    0.2526 | True                |
| R3_timing        | U2_abs_max                      |        0.0001177 |             4.858e-05 |                    0.5871 | True                |
| R4_history       | S11_max                         |        7.671e+06 |             2.281e+05 |                    0.9703 | True                |
| R4_history       | S11_tensile_integral_per_length |        2.863e+05 |             1.328e+05 |                    0.5361 | True                |
| R4_history       | U2_abs_max                      |        0.0001177 |             8.027e-06 |                    0.9318 | True                |
| R5_minimal       | S11_max                         |        7.671e+06 |             2.825e+05 |                    0.9632 | True                |
| R5_minimal       | S11_tensile_integral_per_length |        2.863e+05 |             9.519e+04 |                    0.6675 | True                |
| R5_minimal       | U2_abs_max                      |        0.0001177 |            -1.882e-05 |                    1.16   | False               |

结论是**部分恢复，未解决**。时间分布R3能够恢复部分拉伸积分差，旧加强基线本身也能看见较大差异，但有负拉伸积分预测等物理违例。Phase在特征距离上最能区分，并不保证U2差值方向正确；R5可能给错U2方向。没有一个新低维表征同时可靠恢复两响应场。因此不能把这对反例改写成“机制发现成功案例”。

## 7. L/M：失败路线与多尺度解释

| hypothesis_id   | hypothesis                                                       | decision          | reason                                                                                                        |
|:----------------|:-----------------------------------------------------------------|:------------------|:--------------------------------------------------------------------------------------------------------------|
| F01             | Old aggregate sufficiency                                        | CONTRADICTED      | Same G/R/tau and mean jump, large N40 profile difference.                                                     |
| F02             | Universal low/high scan-to-response frequency correspondence     | NOT_SUPPORTED     | Within-N signs and source/leave-N predictions fail; all fixed bands retained.                                 |
| F03             | Two-track mean timing → tensile integral universal law           | REJECTED          | LAW02 all native fixed holdout R2<0; N40 sign reversal.                                                       |
| F04             | Coarse S/M/L motifs resolve the key pair                         | CONTRADICTED      | Selected motif features and direction/side switch fractions identical for the N40 pair.                       |
| F05             | New minimal representation uniformly dominates extended baseline | NOT_SUPPORTED     | R5 N40 neighbor inconsistency0.654 vs extended0.407; stress source transfer negative.                         |
| F06             | Exposure proxy identifies thermal memory                         | INSUFFICIENT_DATA | Uncalibrated pitch/event scales; no temperature observation; no stable incremental improvement.               |
| F07             | Strong U2 amplitude PC1 means every profile is a single bow      | CONTRADICTED      | Low amplitude asymmetric counterexample; profile-relative residuals remain.                                   |
| F08             | Positive within-N rank correlation ensures calibrated regression | CONTRADICTED      | LAW03 N16 rho≈0.658 but R2≈-0.776.                                                                            |
| F09             | Rank oscillation alone resolves N40                              | CONTRADICTED      | Both O_r=0.947368; simple law predicts identical scores.                                                      |
| F10             | More coordinates necessarily recover a law                       | NOT_SUPPORTED     | 65 rank-field coordinates have poor grouped U2 prediction; noise controls also retained.                      |
| F11             | Sequence-only intrinsically impossible                           | NOT_ESTABLISHED   | Lossless inverse permutation exists; failed summaries/models do not prove missing process input is necessary. |
| F12             | Universal source-independent coefficient transport               | CONTRADICTED      | LAW01 N24/N40 PPO-excluded transfer negative; LAW03 several calibration failures.                             |

主动发现的固定sensitivity sign-reversal组合数量：186（探索筛选，不是独立显著规律数量）。完整BH/效应/失败记录在DISCOVERY_LEDGER。可保留“扫描组织含多种空间/时间尺度”这个描述事实，但放弃“低频输入专门决定低频U2、高频输入专门决定局部应力”的普适对应。尺度必须和位置、阶段、N、来源及具体响应一起限定。

## 8. 更强总体解释及尚未识别的状态

目前证据支持的表达是：**排列信息的压缩方式会决定哪些碰撞被隐藏；位置与时间间隔分布对某些响应有用，而最强平均关系仍不是充分表征。** 不能概括成“temporal placement普遍比dispersion更重要”，也不能宣布neighborhood timing governs stress。

在发现LAW01系数随宽度增大后，另做了明确标为post-screen的几何归一化，登记为**LAW06（C级）**：从u=a_bow*4z(1−z)得到4h a_bow/L²这一小斜率弯曲应变代理。具体公式为 `4h a_bow/L² = -0.0028344295 + 0.0024498779 O_r`，斜率区间[0.0021287137, 0.0027433523]。只比较raw、除L、4h/L²三个有解释形式，不拟合最优指数。leave-N平均R²=0.6109，最低=0.4813，明显优于未做几何归一化；但来源/批次及N12 posthoc holdout仍失败。结果与反例完整记录在GEOMETRY_CONDITIONED_FOLLOWUP；没有把重用数据的验证称为新的独立确认。尺度归一化仍无法区分同N同O_r的关键pair。

几何归一化：探索性跨N组织关系 (archived illustration)

**sequence-only是否足够？尚不能证明或否定其一般充分性。** 完整rank场等价于完整排列；当前实验只证明有限低维summary和有限模型不足。不存在固定所有真实工况后“相同完整序列却不同响应”的可靠因果证据，不能因此宣称必须有一个未观测输入。更有价值的下一步是测量/提取动态temperature history、冷却状态、塑性/约束演化，以及边界局部历史，检验它们是否解释剩余差异。这些目前是待检验缺失变量，不是已经发现的热机制。

更直接的已观测遗漏变量是**numerical teacher的求解时间增量协议**：同排列N40的两个INP只在40个冷却步初始增量0.001 vs0.1秒处不同，U2峰值仍相差约1.41倍。它不是物理冷却时间差，不能包装成热记忆发现。所有可访问INP已补充只读numerical protocol元数据并做条件敏感性。当前整轨热加载模型没有编码轨内扫描方向，后者不能用来解释现有FEA差异；它属于未来物理保真度问题。需要先冻结并做收敛检查的teacher协议，再检验动态温度/塑性状态是否增加解释力。

因此必须区分两个命题：**本次混合数值协议的pooled数据库中，scan order alone已经不能给出唯一响应映射；需要至少条件化数值协议。** 但在全部物理/数值条件固定以后，完整序列是否还需要额外独立输入，本任务不能证明。动态state可以是由完整历史生成的中间变量，而不一定是数学上独立的输入。不可把summary的失败、numerical protocol混合和真正物理状态缺失混为一谈。

## 9. 下一轮最高信息量设计

十个设计只输出排列及预测，绝不创建FEA模型或启动作业。以实际观测序列为锚，包含时间反转、空间镜像、旧G/R/tau近匹配但rank/phase改变的有限变异。时间反转严格保留完整absolute T和rank谱能量，直接竞争“静态时差足够”与“历史方向重要”两解释。每个design有LAW01/03/05等冻结预测差值、匹配误差、适用域和是否已有序列；全部试验候选记录。

其中一个N24反转序列已存在，已标注为已有响应/重复性控制，不能计作新独立验证。其余九个是未匹配到现有全排列的设计。这个核对触发了LAW07的post-screen既有反转/镜像审查，所有配对与非顺序INP差异均单独保存。关键N40 3.26×/7.51× pair的非顺序INP也核实一致；未把它与有solver-step差异的另一N40对照混淆。

数值协议审查后增补D11/D12，最终共**12个设计**：同一关键N40 A排列、物理加载不变，仅对照初始冷却求解增量0.001与0.1秒。两者是数值重复性/收敛控制，不是假装新排列。建议优先执行这两个控制，再进行时间反转检验；本任务只设计，未运行。

只允许一个实验协议时，优先相同工况下的成对时间反转，结合IR温度历史与冷却后的空间位移/应力。先建立重复性/提取误差阈值，再判断等效或差异；不能在本数据上任意发明实验通过阈值。详见TARGETED_FALSIFICATION_CASES。

## 10. 图与研究问题

- 01/02：N40何时、何处的扫描历史不同；绝对pair timing隐藏什么。
- 03/04：U2低维与S11高维、模态解释及采样敏感性。
- 05：新表征是否减少近邻输入/响应冲突，而非只提高拟合。
- 06/07：独立scan/response regimes与反向特征查询。
- 08：真实留出预测误差，含负值/失配。
- 09/10：每个候选within-N关系、系数区间及方向。
- 11：固定尺度关系的反转，检验multiscale假说。
- 12：几何归一化能否解释N-conditioned斜率（post-screen）。
- 13：关键pair rank/spectrum与真实曲线并排，防止只看descriptor。
- 14：保留规律的支持与最强反例实际空间响应。
- 15：已有精确时间反转的终态响应差异，审查absolute timing的充分性。

每图PNG/PDF同名保存，坐标显示倍率不擅自转换材料单位。

## 11. 复现与完成边界

入口run_all.py重建derived outputs，固定seed=20261012，Python/library版本、输入哈希、配置、全尝试ledger和输出清单均保存。每阶段独立日志；所有新增文件只在本目录。代码不含Abaqus求解、RL/PPO训练或对源/frozen证据的写操作。TASK_COMPLETE仅由最终完整性验证通过后生成；科学warning不等于执行失败。关机是用户另行授权的完成后操作，不放进可复现分析入口，以免将来重跑意外关机。
