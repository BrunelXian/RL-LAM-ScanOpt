# FINAL MECHANISM PHENOMENOLOGY REPORT

分析日期：2026-10-07（Asia/Shanghai）。项目：RL-LAM-ScanOpt。独立输出v01。

**最终 verdict：WARNING_SCAN_DESCRIPTOR_MODEL_INSUFFICIENT**

辅助判断：**WARNING_MULTISCALE_HYPOTHESIS_NOT_SUPPORTED**。不是数据不可用，而是“宏观分散＋局部成组”尚未形成来源稳健、跨N可用的机械响应解释。识别出可检验的条件化候选及明确反例，不给万能公式。没有运行Abaqus、改动ODB/CAE、重训RL/PPO或修改冻结结果。

## 1. 数据质量与正式样本

审计1368个ODB条目，PASS1280/WARNING42/FAIL46；165450节点记录、328256 element-nodal应力贡献。1311个profile满足最终1200秒冷却与空间质量要求；11个提取成功但未完成最终冷却的状态被显式排除。42 WARNING中31个达到终态：28个method-C序列和2个历史档案从INP恢复完整顺序；后2个边界版本档案只用于审计；剩下1个归档N12无可核实序列。FAIL与所有排除逐case记录。

80个有效N32 profile属于masked子集（N字段是轨道布局数量，而非实际扫描数量），保持空间响应记录、N_active与原序列，但不混入完整排列模型。完整可核实1230，另排除2个Archieved边界版本后，正式探索池1228：原生872、N32辅助351、N64辅助5。原生872恰为native552+PPO320。N32的351不是Stage3原生验证，也不等于历史332池。

|   N |   cases |   independent_sequence_components |   U2_shape_asymmetry_median |   U2_high_frequency_fraction_median |   S11_high_frequency_fraction_median |   median_U2_S11_r |   median_curvature_S11_r |
|----:|--------:|----------------------------------:|----------------------------:|------------------------------------:|-------------------------------------:|------------------:|-------------------------:|
|  12 |     118 |                                31 |                     0.2048  |                             0.03334 |                               0.3207 |           0.2705  |                   0.2198 |
|  16 |     118 |                                30 |                     0.1375  |                             0.02858 |                               0.4004 |           0.3795  |                   0.2612 |
|  24 |     310 |                               138 |                     0.08344 |                             0.02005 |                               0.5578 |           0.314   |                   0.4537 |
|  32 |     351 |                               203 |                     0.04119 |                             0.01965 |                               0.7518 |           0.0734  |                   0.5381 |
|  40 |     326 |                               159 |                     0.1087  |                             0.01981 |                               0.7989 |          -0.02296 |                   0.3947 |
|  64 |       5 |                                 4 |                     0.0151  |                             0.01717 |                               0.7291 |          -0.1174  |                   0.2493 |

样本不是均匀随机抽样，来自优化后的策略选择；近序列组件远少于case数。压力数据存在同节点element-nodal贡献差异，S11_mean是平均后的近似。完整审计见DATA_AUDIT。源数据SHA256复核保存在source_integrity_verification.csv。

几何：板宽随N从0.028至0.084 native L（辅助N32为0.068，N64为0.132），厚度0.003，轨道间距约0.002，整轨体积热加载8e10，scan/cool=0.2/3.4 s。N12/16对流系数46.3，N24/40为46.5。改变N同时改变几何与少量工况，所以不能把跨N差异全部归因于N。单位继续保持ODB native units；图中的倍率不额外证明SI制。

## 2. 与既有研究设计的关系

R_local、G_m、tau_neighbor严格承接用户指定Obsidian基线§4。R主阈值为邻轨，G主窗口ceil(N/4)，Ls为扫描轨道中心跨度；只有有限敏感性窗口。原定义与本轮参数、冗余、物理含义见SCAN_DESCRIPTOR_DEFINITIONS。没有覆盖原研究文档。

最可靠的可计算输入是G、R及邻轨事件/规定时间间隔：它们来自序列与INP几何/时序，独立于响应。可靠计算不等于充分解释。R和run均值存在代数冗余；时间间隔在本数据中等于事件序号间隔×3.6秒。不能把tau关联当作独立的冷却时间干预证据。真实重定位、移动热源到达时间和可变功率无可识别变化，未拟合Pe/Fo/P-v系数。

证据归属按A人工/heuristic、B代理辅助、C PPO以及graph-pointer proxy区分。PPO不是最强优化器；FEA只是当前数值参考，尚无实验物理真值。Stage4材料激活/新热源不在本分析适用域。详见已有研究与边界。

## 3. Q1：U2(x)主要组织

原生幅值PCA第一模态解释约99.304%，第二模态约0.579%。第一loading与4z(1−z)相关约0.9998，支持全局弯曲幅值；第二模态约99.28%的能量为反对称成分，支持左右不对称弯曲。PC3有对称形状修正，PC4/5解释很小，不能强行称为独立制造机制。

分别在N12/16/24/40内做PCA，U2第一模态仍解释约97.61%/99.00%/99.06%/99.17%，所以低维结构不是单由pooled几何差异制造。这是当前最明确的跨N稳定结果：**响应表征形式稳定，但scan→mode系数未跨N稳定迁移**。

按每条曲线RMS归一化后，第一shape-PC只有约71.9%，说明“幅值主导”不等于所有形状完全相同。低幅值case中局部转折、偏斜和多叶残差更重要。模态没有被强行离散成五种策略类。原始极值、turning points、边缘能量、曲率保留在响应表。

## 4. Q2：S11(x)主要组织

S11比U2复杂。PC1约27.807%、PC2约17.177%、PC3约12.386%、前5合计约67.17%；低维五模态本身就丢失约三分之一中心化应力变异。PC1对称、约76.45% loading能量在外侧20%空间；可解释为边缘主导的应力重分配。PC2较偏内区重分配。PC3约97.57%反对称且边缘loading约88%，支持左右边缘应力差异。高阶细节不能未经网格/提取验证解释为真实局部机制。

| field   |   mode |   explained_variance |
|:--------|-------:|---------------------:|
| U2      |      1 |            0.993     |
| U2      |      2 |            0.005793  |
| U2      |      3 |            0.000844  |
| U2      |      4 |            0.0001797 |
| U2      |      5 |            8.594e-05 |
| S11     |      1 |            0.2781    |
| S11     |      2 |            0.1718    |
| S11     |      3 |            0.1239    |
| S11     |      4 |            0.05975   |
| S11     |      5 |            0.03825   |

不同N的高频占比强烈变化，但固定归一化频率cutoff不等于固定物理波长。补充DCT按4个轨距定义物理截止、另做固定B-spline函数基分解：12-knots三次基保留约99.999%的U2中心化变异，但S11只有约76.1%，其信息损失记录在functional_PCA_spline_check.csv。不能为了平滑图形抹去应力局部峰。

## 5. Q3：U2–S11空间耦合

不存在单一稳定的全曲线相关系数。native各N的median Pearson(U2,S11)从约0.27/0.38/0.31到−0.02；curvature–S11中位数约0.22/0.26/0.45/0.39。它表示局部形状有联系，不是梁理论已被验证，也不证明变形导致应力。导数窗改变会实质影响相关量级：N12/16从9到13点窗的中位绝对变化约0.106/0.145。

|   N |   window |   rank_agreement |   median_abs_change |
|----:|---------:|-----------------:|--------------------:|
|  12 |        0 |           0.9944 |             0.0183  |
|  12 |        5 |           0.9949 |             0.01782 |
|  12 |       13 |           0.9598 |             0.1056  |
|  16 |        0 |           0.993  |             0.03719 |
|  16 |        5 |           0.9894 |             0.0592  |
|  16 |       13 |           0.947  |             0.1452  |
|  24 |        0 |           0.9411 |             0.1187  |
|  24 |        5 |           0.9406 |             0.1276  |
|  24 |       13 |           0.9602 |             0.08023 |
|  40 |        0 |           0.9695 |             0.04666 |
|  40 |        5 |           0.9682 |             0.04499 |
|  40 |       13 |           0.968  |             0.04107 |

stress位置、lag、inflection alignment、high-region overlap均已计算；lag只在±0.2L搜索，命中边界有flag，不作传播机制解释。Coupling回归在留来源与跨N时通常弱或负R²，因此**不保留可转移的scan→coupling定律**。相关描述量缺少变化的中间热历史来解释。

## 6. Q4–Q5：多尺度与N/来源依赖

G与U2低频有统计关联，但N24方向不同；G同样关联S11高频。R与S11局部组织的方向也随N变化。没有证据支持“global输入专属global输出，local输入专属local输出”。输出确有尺度差异，输入—输出专属性不成立，是两件不同结论。

pooled与within-N关系存在反转，其中mean jump–U2低频和mean jump–应力拉伸积分在每个native N的方向都与pooled方向相反，是本数据的Simpson型现象。

| descriptor        | response             |   pooled_rho |   within_rank_rho | all_within_opposite   |
|:------------------|:---------------------|-------------:|------------------:|:----------------------|
| G_m               | U2_abs_max           |     -0.02108 |            0.2846 | False                 |
| G_m               | S11_tensile_integral |     -0.01665 |            0.328  | False                 |
| G_m               | U2_low_frequency_RMS |     -0.05614 |            0.2567 | False                 |
| jump_mean         | U2_abs_max           |      0.02894 |            0.5528 | False                 |
| jump_mean         | S11_tensile_integral |     -0.06988 |            0.4101 | True                  |
| jump_mean         | U2_low_frequency_RMS |     -0.01098 |            0.5136 | True                  |
| early_centre_edge | U2_abs_max           |     -0.1361  |            0.2112 | True                  |
| early_centre_edge | S11_tensile_integral |     -0.09166 |            0.2478 | True                  |
| early_centre_edge | U2_low_frequency_RMS |     -0.1672  |            0.1712 | False                 |

## 7. 五条路线与模型层级比较

A标量、B训练折内PCA得分/重建、C耦合、D频率、E N系数/交互均执行。每条响应路线比较N/几何/jump零级、低阶OLS、Ridge/Lasso/ElasticNet、固定加性spline和ExtraTrees。模型参数不做大规模搜索。所有负R²保留，失败不删除。N categorical只有已见N时适用，留N时没有可识别的该类别截距，明确记NOT_APPLICABLE。

主要OOF R²如下；完整表还有MAE、RMSE、Spearman、各折以及mode-score结果。R²不用于单独裁决机制。留策略族结果只覆盖可核实且至少3例的family，不能代表未知family和所有PPO候选。

| target             | model              |   leave_one_N_out |   leave_source_out |   run_GroupKFold |   sequence_GroupKFold |
|:-------------------|:-------------------|------------------:|-------------------:|-----------------:|----------------------:|
| S11_localisation   | ExtraTrees         |           0.1559  |            0.07355 |        0.005498  |              0.2598   |
| S11_localisation   | N_GR_R2            |           0.1687  |            0.1282  |        0.1377    |              0.2178   |
| S11_localisation   | N_GR_tau           |           0.2246  |           -0.1162  |        0.129     |              0.279    |
| S11_localisation   | N_mean_jump        |           0.09018 |            0.2219  |        0.1823    |              0.2093   |
| S11_localisation   | N_only             |           0.02421 |            0.0212  |        0.04898   |              0.0583   |
| S11_localisation   | N_tau              |           0.2024  |           -0.01045 |        0.02209   |              0.1734   |
| S11_localisation   | Spline_additive_GR |          -0.3439  |            0.1474  |        0.1573    |              0.4692   |
| S11_profile        | ExtraTrees         |           0.06299 |           -0.08395 |        0.009059  |              0.1377   |
| S11_profile        | N_GR_R2            |          -0.5799  |           -0.1439  |       -0.01212   |              0.03248  |
| S11_profile        | N_GR_tau           |          -0.5483  |           -0.306   |       -0.0319    |              0.0538   |
| S11_profile        | N_mean_jump        |          -0.5864  |           -0.01963 |       -0.0008803 |              0.05379  |
| S11_profile        | N_only             |          -0.6086  |           -0.06296 |       -0.03869   |             -0.001412 |
| S11_profile        | N_tau              |          -0.5364  |           -0.1388  |       -0.0708    |              0.02509  |
| S11_profile        | Spline_additive_GR |          -0.09358 |           -0.7175  |       -0.05235   |              0.1769   |
| U2_abs_max         | ExtraTrees         |          -0.1245  |            0.321   |        0.6719    |              0.8269   |
| U2_abs_max         | N_GR_R2            |           0.1762  |            0.2056  |        0.3615    |              0.4022   |
| U2_abs_max         | N_GR_tau           |           0.1784  |            0.3778  |        0.4638    |              0.5592   |
| U2_abs_max         | N_mean_jump        |           0.2422  |            0.3679  |        0.4443    |              0.4638   |
| U2_abs_max         | N_only             |           0.2618  |            0.0549  |        0.1617    |              0.1509   |
| U2_abs_max         | N_tau              |           0.2683  |            0.1763  |        0.2492    |              0.415    |
| U2_abs_max         | Spline_additive_GR |          -0.8618  |            0.7687  |        0.81      |              0.8818   |
| curvature_S11_corr | ExtraTrees         |           0.07605 |            0.03329 |        0.06921   |              0.2154   |
| curvature_S11_corr | N_GR_R2            |          -2.114   |           -0.1789  |       -0.1091    |              0.06334  |
| curvature_S11_corr | N_GR_tau           |          -2.15    |           -0.1706  |       -0.1345    |              0.05216  |
| curvature_S11_corr | N_mean_jump        |          -1.822   |            0.02389 |       -0.01426   |              0.09479  |
| curvature_S11_corr | N_only             |          -1.707   |            0.01679 |        0.02424   |              0.05965  |
| curvature_S11_corr | N_tau              |          -1.805   |           -0.01345 |        0.02184   |              0.07656  |
| curvature_S11_corr | Spline_additive_GR |          -0.2424  |           -0.2628  |       -0.05574   |              0.06339  |

加性spline在原生U2_abs_max的序列组/批次/来源留出R²约0.882/0.810/0.769，但leave-N约−0.862，说明已有域内存在额外结构，**并非跨工况普适规律**。其S11_profile的来源留出约−0.718，不能拿U2预测成功替代应力空间组织解释。ExtraTrees并不自动作为最终唯象模型。

另一个实质失败：无约束OLS/spline会预测负的|U2|max、低于1的应力localisation，或范围外的相关系数。没有截断这些预测来美化分数；逐模型违规率在model_physical_admissibility.csv。G/R图中即使落在二维convex hull内，其余描述符取中位数组合也未必真实可达，部分区域给出不物理预测，图中红叉标明。不能把这些“低谷”当制造最优区。

## 8. 同形式在各N重新标定

| cohort           | model              |   S11_localisation |   U2_abs_max |
|:-----------------|:-------------------|-------------------:|-------------:|
| N12_recalibrated | ExtraTrees         |            0.0714  |      0.4546  |
| N12_recalibrated | N_GR_R2            |           -1.479   |      0.2582  |
| N12_recalibrated | N_tau              |            0.2771  |      0.5568  |
| N12_recalibrated | Spline_additive_GR |           -1.002   |      0.6529  |
| N16_recalibrated | ExtraTrees         |           -0.1071  |      0.408   |
| N16_recalibrated | N_GR_R2            |            0.3232  |     -1.499   |
| N16_recalibrated | N_tau              |            0.228   |      0.706   |
| N16_recalibrated | Spline_additive_GR |          -10.53    |    -11.2     |
| N24_recalibrated | ExtraTrees         |            0.1542  |      0.6407  |
| N24_recalibrated | N_GR_R2            |            0.1425  |      0.2565  |
| N24_recalibrated | N_tau              |            0.1044  |      0.3928  |
| N24_recalibrated | Spline_additive_GR |            0.3969  |      0.5875  |
| N40_recalibrated | ExtraTrees         |            0.03194 |      0.7739  |
| N40_recalibrated | N_GR_R2            |            0.1207  |      0.3892  |
| N40_recalibrated | N_tau              |           -0.1791  |      0.09892 |
| N40_recalibrated | Spline_additive_GR |            0.2951  |      0.8949  |

部分N重新标定后仍出现很差的外部组件预测（例如N16小样本/策略支撑不均衡的高阶OLS），是真实模型失效。反例聚类后N12/16仅31/30个近序列组件。不能把事后再标定与固定参数迁移混称泛化。

## 9. 保留的3–5个候选：包括明确失败参照

| model                | formula                                                                | status                                    | domain                                                |
|:---------------------|:-----------------------------------------------------------------------|:------------------------------------------|:------------------------------------------------------|
| M1_shape             | U2(z)=endpoint_line+a*4z(1-z)+b*phi_asym(z)+e(z)                       | 保留空间表征；a/b不是已成功预测的scan函数 | 当前完整轨道2D底边；近零/多叶case保留残差             |
| M2_tau_warpage       | |U2|max=a_N+b_N*tau_norm+e                                             | 保留待前瞻检验的关联子模型                | 固定0.2/3.4 s、同N、当前热源/夹具；不优于所有jump基线 |
| M3_tau_localisation  | I_S=a_N+b_N*tau_norm+e                                                 | N12/16/24方向稳定但预测弱；N40区间跨0     | 仅统计筛查，不用于应力安全判断                        |
| M4_GR_surface        | Y=b0_N+bG_N*G+bR_N*R+bGR_N*G*R+bRR_N*R^2+e                             | 保留作为原假说可失败参照；不推荐万能公式  | 已观测G/R可达域；敏感性/反例限制明显                  |
| M5_spline_diagnostic | Y=b0+sum_j f_j(x_j), x=(logN,logN^2,G,R,tau_norm,E,LR,D_recent,GR,R^2) | 低变形预测有额外结构；应力/跨N迁移不足    | 历史来源/条件域内探索，禁止解释成已证实机制           |

M1的a为每case bow投影，b可取反对称PCA分数；空间形状函数保存在mode_shapes.csv，比例不是材料常数。它是响应结构模型，尚不是完整scan预测规律。各N单bow近似的相对误差与应力节点贡献spread如下，不能只引用99.3%的PCA结果忽视低幅值反例。

|   N |   bow_relative_RMSE |   stress_spread_to_rms |
|----:|--------------------:|-----------------------:|
|  12 |             0.2351  |                 0.3482 |
|  16 |             0.176   |                 0.3467 |
|  24 |             0.1043  |                 0.4378 |
|  32 |             0.05341 |                 0.3882 |
|  40 |             0.186   |                 0.4973 |
|  64 |             0.01631 |                 0.4771 |

M2/M3中tau_norm=tau/[3.6(N−1)]。可复查的原单位系数与300次序列组件bootstrap稳定性区间：

|   N | target           | term              |   coefficient |   lower_95 |   upper_95 |   same_sign_fraction |
|----:|:-----------------|:------------------|--------------:|-----------:|-----------:|---------------------:|
|  12 | U2_abs_max       | intercept         |     0.000128  |  9.019e-05 |  0.0001566 |               1      |
|  12 | U2_abs_max       | tau_neighbor_norm |    -0.0001922 | -0.000244  | -0.0001253 |               1      |
|  12 | S11_localisation | intercept         |     1.648     |  1.389     |  1.887     |               1      |
|  12 | S11_localisation | tau_neighbor_norm |    -0.8135    | -1.266     | -0.3433    |               1      |
|  16 | U2_abs_max       | intercept         |     0.0002577 |  0.0002062 |  0.0003033 |               1      |
|  16 | U2_abs_max       | tau_neighbor_norm |    -0.0004209 | -0.000506  | -0.0003274 |               1      |
|  16 | S11_localisation | intercept         |     1.703     |  1.383     |  2.085     |               1      |
|  16 | S11_localisation | tau_neighbor_norm |    -1.01      | -1.737     | -0.2436    |               1      |
|  24 | U2_abs_max       | intercept         |     0.0003756 |  0.0003275 |  0.000431  |               1      |
|  24 | U2_abs_max       | tau_neighbor_norm |    -0.0005376 | -0.0006944 | -0.0004239 |               1      |
|  24 | S11_localisation | intercept         |     1.588     |  1.445     |  1.752     |               1      |
|  24 | S11_localisation | tau_neighbor_norm |    -0.6673    | -0.9761    | -0.3249    |               1      |
|  40 | U2_abs_max       | intercept         |     0.001204  |  0.0008681 |  0.001788  |               1      |
|  40 | U2_abs_max       | tau_neighbor_norm |    -0.001907  | -0.003134  | -0.0009205 |               1      |
|  40 | S11_localisation | intercept         |     1.831     |  1.451     |  2.522     |               1      |
|  40 | S11_localisation | tau_neighbor_norm |    -0.8588    | -2.367     |  0.2374    |               0.9033 |

这些区间是当前选样条件下的稳定性，而非真实实验总体的95%覆盖保证。M4全部5项、M2/M3截距、位置扩展项等系数见phenomenological_model_coefficients.csv；原单位参数JSON可直接重算。run-bootstrap另检验来源批次不确定性。

tau相比jump的配对OOF MSE增益（正值才有利）及组件bootstrap区间：

| scheme              | target           |   delta_MSE |   lower_95 |   upper_95 |   positive_fraction |
|:--------------------|:-----------------|------------:|-----------:|-----------:|--------------------:|
| sequence_GroupKFold | U2_abs_max       |  -5.031e-09 | -1.436e-08 |  5.814e-09 |             0.1633  |
| sequence_GroupKFold | S11_localisation |  -0.003946  | -0.02747   |  0.01318   |             0.34    |
| run_GroupKFold      | U2_abs_max       |  -2.009e-08 | -3.416e-08 | -7.886e-09 |             0       |
| run_GroupKFold      | S11_localisation |  -0.01759   | -0.04477   |  0.001379  |             0.05333 |
| leave_source_out    | U2_abs_max       |  -1.974e-08 | -3.007e-08 | -8.027e-09 |             0       |
| leave_source_out    | S11_localisation |  -0.02551   | -0.05352   | -0.003735  |             0       |

所以M2/M3保留为可证伪的条件关联，不能称为优于jump的最终工程模型。M4交互在部分N有迹象，但无稳定普适协同。M5平滑函数/固定域响应面可见spline_response_surfaces.csv，完整knots/标准化/系数在spline_fitted_parameters.json；各输入的固定基函数条件bootstrap区间在spline_smooth_effect_uncertainty.csv，不是新case预测区间。mask外不外推。没有发布最优R*，因为可达域、稳定性和来源外误差不满足设计依据。

## 10. H1–H8正式判断

| hypothesis   | statement                                                            | decision            | evidence_and_boundary                                                                                                  |
|:-------------|:---------------------------------------------------------------------|:--------------------|:-----------------------------------------------------------------------------------------------------------------------|
| H1           | G_m主要关联global U2 mode                                            | NOT_SUPPORTED       | U2确实低维，但G-U2低频rho在N12/16/24/40为约0.467/0.416/-0.127/0.488；G也关联S11高频，不能确认尺度专属性。              |
| H2           | R_local主要关联local S11 organisation                                | NOT_SUPPORTED       | R-S11高频rho约0.071/0.052/0.310/-0.186；方向随N变，并不比其与U2关联更稳定。                                            |
| H3           | tau_neighbor比简单jump更解释residual stress                          | NOT_SUPPORTED       | tau与局部应力指标负相关较一致，但tau-only留来源/批次不稳定胜过mean-jump；固定3.6秒时序不能识别独立时间机制。           |
| H4           | G_m × R_local有可复用interaction                                     | PARTIALLY_SUPPORTED | 部分N的系数和R²项可见结构；交互模型未在各分组验证稳定胜过线性项，不能提炼普适协同设计原则。                            |
| H5           | “跳得越远越好”被数据否定                                             | SUPPORTED           | mean jump与低频U2在各native N均正相关，与低变形目标相反；pooling可反转。不是所有远跳都差，而是单调万能规则被反例否定。 |
| H6           | 低U2必然伴随低residual stress                                        | NOT_SUPPORTED       | 每个native N均出现低U2四分位与高|S11|四分位重合，数量5/5/12/2；N32辅助还有45例。                                       |
| H7           | global input→global response且local input→local response的多尺度对应 | NOT_SUPPORTED       | 输出频谱尺度差别存在；输入尺度的对应专属性、跨N方向和留源稳健性未同时成立。                                            |
| H8           | 同一descriptor在不同N作用改变                                        | SUPPORTED           | G、R的关联方向/幅度变化，tau斜率量级也随N变；这是条件化统计关系，不是N本身的因果，因为宽度、相对频率和对流设置共变。   |

H5的SUPPORTED是支持“单调远跳规则被否定”，不是支持宏观分散必然有利。H8支持条件效应改变的观测，不是纯N因果效应。原假说没有通过普适多尺度设计原则的检验。

## 11. 危险反例与缺失变量

所有反例按预设分位规则或G/R/tau最近邻寻找，不删除bad cases；共96条优先案例/配对记录。各N保留最多5条每类代表，完整数据仍在analysis_master_grouped.csv。nearest distance是同N标准化G/R/tau的欧氏距离，并非序列距离；应力max可为负，负值不构造虚假的巨大正比率。

|   N | case_id                                            | paired_case_id                                          |   descriptor_distance |   response_ratio |   stress_ratio |
|----:|:---------------------------------------------------|:--------------------------------------------------------|----------------------:|-----------------:|---------------:|
|  12 | N12_A04_method_c_u2_first_engineering_42c757a70c03 | N12S3B20_N12_B05_surrogate_top_cfa4140464ad             |             0         |            1.79  |          4.709 |
|  24 | N24_A04_method_c_u2_first_engineering_6f07e7729733 | N24S3R24L64_N24_B23_exploitation_reference_eee07cf2d12b |             0         |            1.452 |          6.456 |
|  16 | N16S3R19B28_N16_B04_method_c_inspired_34fb0a9c10b1 | N16S3R19B28_N16_B01_surrogate_top_3eedda99ad11          |             0         |            1.021 |         12.54  |
|  16 | N16_A02_odd_even_interlaced_3e3040528ff8           | N16S3B20_N16_B01_surrogate_top_c8e6f40ce957             |             9.992e-16 |            1.132 |          6.58  |
|  40 | N40_A06_edge_in_alternating_ef6617a9d682           | N40_A05_center_out_6843027ae2bc                         |             3.077e-09 |            1.127 |          1.329 |
|  40 | N40S3R44CNS_N40_B16_uncertainty_53b82d0a5dba       | N40S3R39N2440B60_N40_B01_n40_u2_near_604454e7b391       |             3.994e-09 |            3.264 |          7.507 |
|  12 | N12S3R74FSD_N12_B05_n12_final_top_b2e57f1b9132     | N12S3B20_N12_B04_surrogate_top_a42c1e3524d1             |             1.222e-08 |            1.473 |        nan     |
|  12 | N12_A06_edge_in_alternating_d9328d72cb18           | N12_A05_center_out_89fe5d6f5840                         |             1.955e-08 |            1.667 |          5.203 |

重点：N40 S3R44CNS_B16_uncertainty与S3R39_B01_n40_u2_near的G/R/tau几乎相同（G≈0.245345、R=1/39、tau=68.4 s），|U2|max比约3.26、S11max比约7.51。INP边界fingerprint、对流参数、几何与事件节拍一致，但80%的执行位置不同，既不是简单时间反转也不是空间镜像。它们不能由三个聚合描述符唯一确定。case_pair_mechanism_diagnostics.csv记录两完整序列、变更事件和位置-时间场差异；case-level报告追踪early centre-edge、左右位置、recent-history差异及来源。这些差异提出候选遗漏变量，不等于已证明因果解释。

最明显缺少的是**保留空间位置的扫描时间场和先后历史**（例如track位置→扫描事件时间、早/晚边缘暴露、顺序反转后的非交换热塑性历史）。global聚合矩会丢失这些信息。单加early位置模型并未稳定修复预测，因此目前应提出精确干预，不无限堆特征。整轨热源没有解析沿轨移动方向，不可从当前响应反推真实scan direction作用。

低warpage不必然低绝对应力：

|   N |   rho_U2_abs_S11_abs |   n_low_U_high_abs_stress |   n |
|----:|---------------------:|--------------------------:|----:|
|  12 |             0.1365   |                         5 | 118 |
|  16 |             0.3637   |                         5 | 118 |
|  24 |             0.3765   |                        12 | 310 |
|  32 |            -0.007118 |                        45 | 351 |
|  40 |             0.6368   |                         2 | 326 |

## 12. 只允许10个新增Abaqus案例时

**只设计，不运行。** 已生成10条合法、当前全序列库未出现的具体排列。N24和N40各5条：k2 clustered-maximin、完整时间反转、空间镜像、组间交织破坏local runs、k4分组。固定初始中部组、最近2组maximin历史、平局较低编号、组内升序；镜像/反转保留G/R/tau到舍入精度。分别控制几何、热源、0.2/3.4时序和最终冷却，不能把N之间差异当纯N效应。

| proposed_case_id   | rule                 |    G_m |   R_local |   tau_neighbor | already_in_source   | within_observed_GR_hull   |   GR_R2_prediction_U2_abs_max |   tau_prediction_U2_abs_max |
|:-------------------|:---------------------|-------:|----------:|---------------:|:--------------------|:--------------------------|------------------------------:|----------------------------:|
| DESIGN_N24_01      | clustered_maximin_k2 | 0.3919 |    0.5217 |            3.6 | False               | False                     |                     0.0005034 |                   0.0003523 |
| DESIGN_N24_02      | time_reversal_k2     | 0.3919 |    0.5217 |            3.6 | False               | False                     |                     0.0005034 |                   0.0003523 |
| DESIGN_N24_03      | space_mirror_k2      | 0.3919 |    0.5217 |            3.6 | False               | False                     |                     0.0005034 |                   0.0003523 |
| DESIGN_N24_04      | interleaved_k2       | 0.3953 |    0      |           43.2 | False               | True                      |                     0.0001799 |                   9.513e-05 |
| DESIGN_N24_05      | clustered_maximin_k4 | 0.3272 |    0.7826 |            3.6 | False               | False                     |                     0.0005106 |                   0.0003523 |
| DESIGN_N40_01      | clustered_maximin_k2 | 0.3547 |    0.5128 |            3.6 | False               | False                     |                     0.001693  |                   0.001155  |
| DESIGN_N40_02      | time_reversal_k2     | 0.3547 |    0.5128 |            3.6 | False               | False                     |                     0.001693  |                   0.001155  |
| DESIGN_N40_03      | space_mirror_k2      | 0.3547 |    0.5128 |            3.6 | False               | False                     |                     0.001693  |                   0.001155  |
| DESIGN_N40_04      | interleaved_k2       | 0.3667 |    0      |           72   | False               | True                      |                     0.0008569 |                   0.0002264 |
| DESIGN_N40_05      | clustered_maximin_k4 | 0.3537 |    0.7692 |            3.6 | False               | False                     |                     0.0009726 |                   0.001155  |

预测值来自本轮探索性模型，不宣称精确；未来运行前冻结输入与预测。镜像/反转检验“相同聚合描述符应给相同响应”的充分性；interleaved与k4是有意的不完美匹配，delta_G/R/tau全部已保存。差异需超过独立网格/时间步/测量不确定性后才作物理判别，本次没有假造数值误差阈值。保存不利/无利案例，禁止再看结果后挑最好的一对。

## 13. 如果只能做一个实验验证

优先做**同一N、同一试样/夹具/能量/事件节拍的k2 clustered-maximin与其时间反转配对**，建议N40以对应现有最强同描述符反例。它们G/R/tau相同，但早晚空间热历史不同。零假设是三个聚合描述符足以解释，预测对应空间形状/应力在测量不确定性内一致；竞争假设是路径依赖带来系统差异。

同一“实验验证方案”应有随机执行顺序与真实试样重复，而非把单个试样视为重复。对齐最终冷却和夹持/卸夹状态，测全场形状；IR/DIC用于中间热历史/位移，残余应力需要独立测量方法，不能用DIC位移替代。对两策略共用独立标定参数，不逐策略调整热源以追拟合。如果反转无可重复差别，同样保留为削弱缺失历史假说的证据。

## 14. 图表索引：每张图回答的问题

见下列图；PNG用于报告，PDF用于科研导出。未对图形平滑去除反例。

### representative_good_bad_profiles

Q1/Q2：同N好、中、坏warpage案例的完整U2与S11是否同向变化？

representative_good_bad_profiles (archived illustration)

### G_R_response_maps

原假说：G/R二维组织与within-N响应分位如何分布？

G_R_response_maps (archived illustration)

### within_N_multiscale_maps

Q4/Q5：global/local关联是否依N改变？

within_N_multiscale_maps (archived illustration)

### pooled_vs_within_N

Q5：pooling是否掩盖或反转关系？

pooled_vs_within_N (archived illustration)

### native_U2_modes

Q1：主要U2变化是弓形、反对称还是高阶修正？

native_U2_modes (archived illustration)

### native_S11_modes

Q2：应力重分配与边缘非对称如何贡献方差？

native_S11_modes (archived illustration)

### N32_auxiliary_U2_modes

N32辅助U2形状是否与native一致？不作为native验证。

N32_auxiliary_U2_modes (archived illustration)

### N32_auxiliary_S11_modes

N32辅助应力结构的适用边界。

N32_auxiliary_S11_modes (archived illustration)

### N64_auxiliary_U2_modes

N64五例探索背景；不能做统计外推声明。

N64_auxiliary_U2_modes (archived illustration)

### N64_auxiliary_S11_modes

N64少样本应力背景。

N64_auxiliary_S11_modes (archived illustration)

### frequency_and_stress_warpage_tradeoff

Q4/H6：输出尺度差别是否伴随stress-warpage权衡？

frequency_and_stress_warpage_tradeoff (archived illustration)

### coupling_examples

Q3：强、弱/不同曲率耦合的case实际是什么形状？

coupling_examples (archived illustration)

### descriptor_redundancy

描述符是否重复编码相同顺序信息？

descriptor_redundancy (archived illustration)

### counterexample_profile_pairs

最危险的同描述符/不同响应反例。

counterexample_profile_pairs (archived illustration)

### prediction_vs_truth_run_holdout

留批次后模型究竟遗漏多少响应？

prediction_vs_truth_run_holdout (archived illustration)

### spline_response_surfaces

低阶关系之外是否有非线性结构；不是最优参数证明。

spline_response_surfaces (archived illustration)

### coefficient_stability_tau

时间/事件间隔效应符号与不确定性是否随N变化？

coefficient_stability_tau (archived illustration)

### validation_robustness

最高R²能否经受更难的来源和跨N检验？

validation_robustness (archived illustration)

### counterexample_scan_time_maps

同G/R/tau的N40反例，位置—扫描时间场究竟差在哪里？

counterexample_scan_time_maps (archived illustration)

## 15. 可重复运行与限制

在本目录运行 `python run_all.py`。该程序依次审计、重构、提取、比较模型、敏感性/反例与报告，并写日志。随机种子、所有预设窗口与主要阈值在config.json，环境在00_audit/environment.json，源与参考文档哈希可查。代码没有调用Abaqus或训练任何RL策略。CSV为脚本派生，不手工修表。

所有目标响应来自本次底边FEA数据库；未用surrogate prediction补标签。提取器没有返回integration-point原场/温度过程，因此无法独立验证热记忆中介、网格收敛或真实残余应力。当前最有用的成果是空间响应基线、条件化候选、泄漏受控的失败记录和10个可区分竞争解释的前瞻设计。
