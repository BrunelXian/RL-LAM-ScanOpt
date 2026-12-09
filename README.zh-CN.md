# RL-LAM-ScanOpt

**激光增材制造的扫描顺序研究：从学习选择下一轨，到解释终冷形貌**

[English](README.md) · [简体中文](README.zh-CN.md) · [科研索引](docs/RESEARCH_INDEX.md) · [方法与来源登记](docs/METHOD_LINEAGE.md)

<a name="findings"></a>

## 六项核心研究发现

### 第一部分 · 工程智能

#### 1. 双层 FEA 教师架构让强化学习与工程搜索共享物理反馈

策略与工程规则可以低成本提出大量完整排列，Abaqus 只对选定的一批做有限元分析（FEA），求解到终冷。得到的位移、塑性应变和拉应力指标成为下一轮筛选的训练标签。在可变轨数研究中，同一轨道数内的教师排名还用来训练代理模型，为 PPO 生成的完整排列提供终端奖励。这样的分工支持了从固定 N32 到 12、16、24、40 轨原生模型的研究。 [由教师指标构造奖励](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/stage3_ppo_rl_lam_fea_addendum_v01/src/surrogate_reward_targets.py) · [双层搜索如何工作](#bilevel)

#### 2. 学习辅助搜索找到的 N32 排列，使位移极差降至奇偶交错的一半以下

研究从模仿工程规则的下一步选择，发展到依据教师标签生成、筛选新的扫描组合。已评价的 N32 候选中，RLU2M_A28_V01 也将奇偶轨道分组，却在组内折返（23 → 29 → 27 → 25 → 31）。其终冷后参考区域的竖向位移极差为 **47.09 µm**。已评价工程规则中表现最好的奇偶交错（odd–even）为 **99.72 µm**。两者分别是 234 条 GNN/RL 家族候选和 9 条有教师标签的工程对照中的 FEA 最小值。 [固定 N 的教师对照](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/426d75547c6cd3e5550e2d9d7511c6e9f7bd8854/docs/stage2/STAGE2_KEY_RESULTS_TABLE.csv) · [归档的 N32 排列](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_run_78_final_evidence_freeze_package/FROZEN_stage3_combined552_plus_N32_teacher_dataset.csv)

#### 3. 智能体根据反例决定下一轮有限元实验该问什么

在 AgentHub 中，Mechanism 提出假说，CAE 准备受控的扫描改动，ODB 独立检查场数据，人类研究者设定预算并授权求解。三次局部交换中，首次改变的扫描事件均使应变投影按预期向负方向变化，但终态弯曲的绝对值都增大了。团队据此改变了问题：在四种不同的背景排列下，能否用*终态*塑性场解释最终弯曲？ [改变研究方向的观察与反例](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/agentic-research/HYPOTHESIS_REVISION.md)

### 第二部分 · 激光增材制造科学发现

#### 4. 改变扫描顺序，可以同时降低变形和残余拉应力

轨道的访问次序决定了各区域何时再次受热。在 N40 栅格基线上交换两对轨道（G2_B0 → G2_C12），终冷后全域竖向位移极差从 **1,446.41 降至 1,283.15 µm**，底边轴向残余拉应力（S11）正峰值从 **6.23 降至 2.93 MPa**。四种背景的 28 条变体中，有 10 条相对各自基线同时降低了这两个指标和底边拉应力积分。 [同背景工程指标逐例对照](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run010/all32_engineering_tradeoffs.csv)

#### 5. 双尺度扫描设计：全局分散热输入，局部调节扫描连续性

逐行扫描固定了邻轨的访问顺序，随机排列把时机交给偶然，单纯拉大跳距则偏重空间分散。Method C 同时考察空间分散度与近期受热邻轨，在六个相同掩码对照中五次优于逐行扫描。后续研究检验了一个双尺度思路：将热输入分散到整个工件以控制整体热积累，同时让部分邻轨在时间上成组。1,228 个归档案例显示，两种尺度在部分轨道数下存在交互。单纯增大跳距无法稳定获得低变形。 [双尺度假说检验](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/mechanism_phenomenology_autonomous_v01/hypothesis_decision_table.csv) · [Method C 对照](#search)

#### 6. 方向塑性应变场定量联系了扫描历史与终冷形貌

在 N40 参考案例中，仅将访问次序反转，有符号弯曲就从 +147.81 变为 +12.04 µm。空间镜像在报告精度内分别保留了这两个值。将终态轴向塑性应变 PE11 按空间位置与厚度方向力臂加权，得到 C11。每种背景使用一个已知 FEA 基线，C11 改变量在 **28/28 个扰动**中与弯曲变化同向，场量归算弯曲的**平均绝对残差为 3.36 µm**。双交换还揭示了非加和性，交互贡献既可在不同区域间抵消，也可在扫描历程中抵消。 [逐例场量与弯曲残差](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run009/s5_relation_residuals.csv) · [双交换交互对照](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run010/all8_interaction_summary.csv)

[![四个 N40 背景的 28 个变体；弯曲变化量与 C11 变化量接近单位斜率参照线。正负变化均计入方向一致性。](assets/research-portal/light/delta-scatter.svg#gh-light-mode-only)](assets/research-portal/light/delta-scatter.svg#gh-light-mode-only)
[![四个 N40 背景的 28 个变体；弯曲变化量与 C11 变化量接近单位斜率参照线。正负变化均计入方向一致性。](assets/research-portal/dark/delta-scatter.svg#gh-dark-mode-only)](assets/research-portal/dark/delta-scatter.svg#gh-dark-mode-only)

<a name="evolution"></a>

## Stage 1–5 的研究演变

最初试验固定一个廉价环境，改变策略；随后固定轨道几何，改用物理教师评价；可变 N 研究又改变了几何。每次转向都改变了证据的单位：一个训练回合、一次教师作业、同 N 内的一次对照、一个受控场量扰动，各自能回答不同的问题。

[![两条研究线：从热代理到基于场的机制研究，从常规搜索到人类授权求解与多角色假说审查。](assets/research-portal/light/research-evolution.svg#gh-light-mode-only)](assets/research-portal/light/research-evolution.svg#gh-light-mode-only)
[![两条研究线：从热代理到基于场的机制研究，从常规搜索到人类授权求解与多角色假说审查。](assets/research-portal/dark/research-evolution.svg#gh-dark-mode-only)](assets/research-portal/dark/research-evolution.svg#gh-dark-mode-only)

| 阶段与入口 | 科学问题与转折 | 研究实施方法 |
|---|---|---|
| [1 · 早期探索](docs/history/LEGACY_MAIN_README.md) | 衰减热记忆使轨道搜索的成本可控；早期奖励审计中覆盖率和完成度占主导，促使研究转向 cheap evaluator 与 FEA teacher 分工。 | 条带环境、工程规则与早期 PPO 原型；Stage 1 属于研究背景。 |
| [2 · Fixed N](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/stage2/fixed-n-optimisation) | 哪些 32 轨排列能通过位移和塑性指标复核？强 odd–even 对照和跨 mask 失败推动了验收指标的修订。 | 工程规则、Method C、代理筛选、GNN/RL 提案与 ODB 提取。 |
| [3 · Variable N](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/stage3/variable-n-optimisation-and-rl) | 轨数和教师几何改变后，搜索与策略生成能否继续工作？分 N 校准支持搜索，PPO 增加了实际评价的排列。 | 主动学习、图表示、下一轨模仿、动作掩码与教师反馈修正。 |
| [4 · 物理建模](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/stage4/physical-modelling-and-diagnostics) | 实际新增材料能否替代对既有分区的热载？完整激活序列失败，支承条件和数值控制因而成为独立研究问题。 | 单滴算例、四臂求解器干预与独立的成对边界条件研究。 |
| [5 · 科学发现](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/stage5/agentic-scientific-discovery) | 反序、镜像及局部扰动将方向塑性场与形貌联系起来；G3_C34 双交换在扫描过程中的弯曲交互远大于终冷时的净交互。 | 历史证据、冻结假说、分阶段揭示结果和 CAE/ODB 独立复核；实物实验仍待开展。 |

[核心发现](#findings) · [研究问题](#question) · [研究演变](#evolution) · [RL 环境](#environment) · [奖励诊断](#reward) · [双层架构](#bilevel) · [教师标签生产](#teacher) · [固定 N](#search) · [可变 N 与 PPO](#learning) · [模型可靠性](#fea) · [机制研究](#discoveries) · [公式与残差](#model) · [历史依赖](#history) · [工程指标](#trade) · [科研协作](#agents) · [贡献与复现](#contributions) · [数据](#evidence) · [引用](#navigation) · [实验方向](#experiments)

<a name="question"></a>

## 研究背景与科学问题

激光依次访问一组轨道，每条只扫一次。控制器可以学会把轨道全部扫完，它还能学会让冷却后的工件更平吗？项目由这个工程问题出发。最早的控制器读取一张热记忆图，每走一步都得到奖励。后来发现，有些合法且高分的路径仍把热量集中在局部，评价器本身也成了研究对象。

研究逐步形成两个相连的问题。**哪些排列值得花费一次有限元求解？** 工程规则、监督评分器与策略先在固定 N、后在四种原生轨道数上接受检验。**冷却之后，材料里还能读出多少扫描顺序的影响？** 材料激活失败、变形对时间增量敏感，限定了能研究这个问题的模型。随后通过反序、镜像和局部交换，研究才把计算得到的轴向塑性应变场与有符号弯曲联系起来。实物验证仍待完成。

给定轨道位置、材料、几何、支承和热载时序，研究变量是各轨道接受热输入的先后顺序。每条轨道恰好被访问一次，可行排列数随轨道数呈阶乘增长。

$$
\pi=(a_1,\ldots,a_N),\qquad \lbrace a_1,\ldots,a_N\rbrace=\lbrace 0,\ldots,N-1\rbrace,\qquad |\Omega_N|=N!,\qquad 32!\simeq2.63\times10^{35}.
$$

1. 哪些工程规则或学习得到的生成器，能够在热机械有限元教师模型（FEA teacher）评价时给出较小变形？低成本评价器可以筛选候选，送算并提取结果之后才获得相应数值标签。
2. 路径描述符能否保留下一条轨道被加热前的局部温度、约束和既有塑性状态？时间反序和空间镜像提供了区分有向历史与无向统计量的对照。
3. 在同一数值背景内，有符号场的空间加权能否解释形状变化的方向和幅值？第二次局部交换的作用如何依赖第一次交换留下的状态？哪些效应可以在实物上测量？

[![示意图：同一组轨道以不同顺序受热，FEA 教师标签反馈到代理筛选过程。](assets/research-portal/light/order-and-teacher.svg#gh-light-mode-only)](assets/research-portal/light/order-and-teacher.svg#gh-light-mode-only)
[![示意图：同一组轨道以不同顺序受热，FEA 教师标签反馈到代理筛选过程。](assets/research-portal/dark/order-and-teacher.svg#gh-dark-mode-only)](assets/research-portal/dark/order-and-teacher.svg#gh-dark-mode-only)

*示意图。改变访问顺序会改变局部预热、后续塑性流动条件和应力重分布；温度、应力和应变的历史共同演化。* [有限元假设](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/FEA_METHODS.md)

<a name="environment"></a>

## 最初的 RL 问题：一步该让策略决定什么

最初的计划是在一个受限沉积区域内，用廉价代理量表示应力风险，并以逐行、随机和贪心策略作对照。选择 RL 的理由是，当前一笔会改变下一笔面对的状态。实现中把 TWI 字形目标降采样到 64 × 64 网格，策略读入目标掩码、已扫描掩码和截断归一化的热图三个通道。即使已访问的单元集合相同，访问先后不同也可能留下不同热图。 [最初研究计划](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/PROJECT_PLAN.md) · [早期实现记录](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/WORK_SUMMARY.md) · [条带环境](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/rl/env_scan.py)

最早的逐格动作比实际希望控制的一笔更细。条带环境把同一竖线上连续的目标格合成一条带，一次离散动作选一条未访问的条带。环境按确定顺序走完其中各格，每格沉积高斯热斑，与零填充的 3 × 3 邻域混合并衰减，整条完成后才返回一个标量奖励。混合系数为 0.08，保留系数为 0.96。这些网格值描述计算中的热记忆，未标定为温度、应变或应力。 [条带环境](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/rl/env_scan.py) · [热代理更新](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/core/thermal.py)

动作掩码只开放合法且尚未访问的条带。完成覆盖或用尽合法条带即结束，累计五次非法选择也结束；默认步数上限是条带数的两倍。训练入口采用卷积图像策略的 MaskablePPO。历史报告记录了 1,792 个训练回合，评估策略均能完成覆盖；热代理峰值在逐行、随机、冷区优先贪心和 PPO 下分别为 0.555、0.292、0.326、0.512。仅凭覆盖率已经无法判断策略是否学到了热规划。 [训练入口](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/rl/train_maskable_ppo.py) · [策略对照与训练快照](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/training_results_stripe.md)

[![示意目标、已访问和热记忆三个通道，旁列条带合法性条件。](assets/research-methods/light/environment.svg#gh-light-mode-only)](assets/research-methods/light/environment.svg#gh-light-mode-only)
[![示意目标、已访问和热记忆三个通道，旁列条带合法性条件。](assets/research-methods/dark/environment.svg#gh-dark-mode-only)](assets/research-methods/dark/environment.svg#gh-dark-mode-only)

<a name="reward"></a>

## 早期奖励实际教会了策略什么

条带策略评估快照属于更早的一版奖励。在该提交中，环境按累计覆盖率计分（系数 1.0），扣除整图热场方差（0.5）与峰值（0.1），再用倒数形式奖励较小的局部温差（0.25）与较弱的热点聚集（0.2），非法选择默认扣 100 分。下表属于后来拆分奖励项的版本，对一次合法动作中的新增覆盖付一次奖励，另列再热与移动。这样才能判断训练快照和奖励诊断各自使用了哪一版目标。 [条带快照的奖励代码](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/79a2dc270d9b7339ece29355239d89b350959b81/rl/env_scan.py) · [分项奖励首次实现](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/080550238dee388647cc734369ad087e085cf309/core/reward.py)

Stage A 的实现把覆盖进度、热代价和移动代价分别记录。下表为条带环境默认值。非法动作走独立分支，扣 5 分；预留的支撑风险项在这一版贡献为零。日志保留分项值，研究者可以拆开累计回报检查。 [奖励实现](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/core/reward.py) · [奖励分项表](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/assets/models/diagnostics_reward_terms_contribution_summary.csv)

| 分项 | 默认贡献 | 合法动作时实际读取的量 |
|---|---:|---|
| 覆盖／完成 | +1 / +8 | 本动作覆盖了新格／最终全覆盖 |
| 峰值／方差 | −0.8 / −1.0 | 动作后目标域热图的最大值与方差，各乘对应权重 |
| 局部再热 | −1.2 | 代表格周围有效窗口中，动作前的平均热量 |
| 移动 | −0.3 | 相邻动作中心距离除以网格对角线 |

20 条掩码随机轨迹（种子 100–119）中，覆盖与完成占各项绝对奖励总量的 68.7%，热惩罚占 25.1%，移动占 6.2%。每条带平均包含 15.89 格（4–24 格）；单独加入一条带时，峰值增量约 0.4803，各选项间标准差仅 0.0001。早期窗口相邻率在 PPO、随机和距离感知规则下分别为 0.944、0.059、0.000。策略学到了可重复的局部访问次序，而孤立条带间的峰值差异很难为决策提供区分度。 [奖励诊断](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/assets/models/diagnostics_reward_signal_summary.txt) · [孤立条带试验](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/assets/models/diagnostics_stripe_action_impact_summary.txt) · [局部聚集诊断](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/assets/models/diagnostics_policy_clustering_summary.txt)

一次标定把再热权重调至 1.44、移动权重调至 0.45，距离感知规则与随机策略的回报差由 75.743 扩至 102.647。另一组试验把条带切成六段，或让动作同时选择条带、起点和长度。固定六段的 PPO 冒烟试验完整覆盖且无非法动作，但相对随机的总奖励改善仅 +0.6%，未达到当时预设目标。调整评分能拉开规则之间的距离，工件质量是否改善仍需独立度量。 [权重标定](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/assets/models/reward_calibration_interpretation.txt) · [分段动作对照](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/assets/models/variable_segment_diagnostics_summary.txt) · [六段动作策略评价](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/assets/models/ppo_smoke_segment6_verdict.txt)

方向 primitive 试验把平均影响格数从 2.67 降至 1.91，但热项占比为 0.227，固定六段则为 0.261。缩小动作几何影响范围后，希望增强的热信号仍未恢复。 [方向动作对照](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/assets/models/directional_primitive_action_verdict.txt)

继续训练前，研究者先问 selector 能否区分各个下一步。4 月 22 日记录描述三张状态图、四张候选预览和四张评分图，共 11 个通道。预览评分最低的选择与全局最冷选择的一致率为 0.525，评分间距均值 0.0292，第十百分位为零。对候选前缀续推至终点，第一、第二名的间距中位数为 0.214，跨重启成对排序一致率为 0.556。前、中、后段的间距中位数从 0.751 降至 0.215、0.036，研究者暂停了 selector 训练。本次能核对到这些数值的同期报告，逐候选排名导出和完整预览实现仍缺独立复核。 [4 月 22 日诊断记录](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/TODAY_SUMMARY_2026-04-22.md)

[![20 条掩码随机轨迹中绝对奖励的覆盖与完成、热、移动占比分别为 68.7%、25.1%、6.2%，下栏标明后期终端奖励。](assets/research-methods/light/reward.svg#gh-light-mode-only)](assets/research-methods/light/reward.svg#gh-light-mode-only)
[![20 条掩码随机轨迹中绝对奖励的覆盖与完成、热、移动占比分别为 68.7%、25.1%、6.2%，下栏标明后期终端奖励。](assets/research-methods/dark/reward.svg#gh-dark-mode-only)](assets/research-methods/dark/reward.svg#gh-dark-mode-only)

<a name="bilevel"></a>

## 双层搜索预算与教师奖励设计

代理可以承担大量状态转移，而一次热机械求解必须跟踪完整序列直至冷却。LDED 适配器用完整排列及几何、工艺元数据连接两层。它的 N32 导出定义 100 × 40 mm 工作面、96 × 36 mm 覆盖区、3 mm 轨距与 36 mm 轨长，按名义 10 mm/s 换算每轨 3.6 s。这些是适配器交换文件的设置；后文 N40 教师另有几何与时序。 [适配器协议](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/docs/lded_fea_teacher_pipeline.md)

首批导出 46 条，包括 7 条工程锚点、10 条代理高分、5 条低分、8 条难区分、8 条多样随机与 8 条局部扰动排列。该批热代理峰值均为 1.0，终态方差约为 0.054540。锚点和模糊样本让廉价排序的失效域有机会暴露。导出仅为一次对照留位，取得标签还需完成求解与提取；外层再将物理量反馈给筛选模型，决定下一批预算。 [导出样本组成](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/assets/fea_teacher_pool_lded_32track/fea_teacher_pool_summary.txt) · [适配器协议](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/docs/lded_fea_teacher_pipeline.md)

随后的 masked teacher **设计稿**提出回合中按移动和最近访问产生的热代价扣分，结束时与同掩码 baseline 的分数相减。草案列出归一化 U3、PEEQ 超过 0.002 的区域、残余 Mises 和预热方差。复用 baseline 必须对齐活动域与求解配置。U3 是这份设计稿里的分量；后期二维标签采用 U2，Stage 3 真正训练的 PPO 对合法中间步给零奖励。 [掩码奖励设计稿](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/docs/stage2_reward_design_masked_teacher.md)

[![双层架构中内层筛选排列，外层稀疏调用教师，并列出 46 条首批导出的六类抽样。](assets/research-methods/light/bilevel.svg#gh-light-mode-only)](assets/research-methods/light/bilevel.svg#gh-light-mode-only)
[![双层架构中内层筛选排列，外层稀疏调用教师，并列出 46 条首批导出的六类抽样。](assets/research-methods/dark/bilevel.svg#gh-dark-mode-only)](assets/research-methods/dark/bilevel.svg#gh-dark-mode-only)

<a name="teacher"></a>

## 一个排列怎样成为 Abaqus 教师标签

一条标签要对齐四件事：案例身份、模型、载荷历史、指标定义。可变 N 原生系列为每个轨道数准备独立的 sanity CAE 与 journal。生成器按可用分区检查排列，将排列指向的物理轨道映射到该时刻的加热事件。N 为 12、16、24、40 时，试条长度依次为 28、36、52、84 mm，厚度都是 3 mm，对应 336、432、624、1,008 个 CPE4T 单元。因此换 N 也换了产生标签的物理模型。 [原生案例生成器](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/scripts/stage3/generate_probe60_from_sanity_base_nogui.py) · [模型及支承](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/FEA_METHODS.md)

以有完整记录的 N40 pilot/RES0 为例，预分区 SS316L 平面应变条带采用温度相关材料参数；选中体区加热 0.2 s，轨间冷却 3.4 s，末端冷却 1,200 s。力学支承与热边界贯穿整个时序。排列需与生成的输入文件、支承集合和作业身份一并保存。核查完成记录和预期的最终冷却输出，再打开 ODB，在定义的位置与帧中提取节点 U2、应力和塑性量，记录字段单位，并将原始物理指标与后续排名分开保存。下文模型章节给出该工况的实际支承、网格、输出和可靠性检查。 [ODB 评价记录](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/docs/stage3/runs/run_08_variable_n_probe60_odb_teacher_validation/RUN_08_VARIABLE_N_PROBE60_ODB_TEACHER_VALIDATION_REPORT.md) · [模型及支承](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/FEA_METHODS.md) · [模型与可靠性](#fea)

N32 的 multilag 作业说明了为何要逐项验收：32 个扫描步全部完成，却在最终冷却开始时失败。原输入关闭了 restart 写出，既无法从最后扫描步重启，也取不到所需的冷却位移标签。修订输入引入 10 s 冷却过渡，生产记录确认通过 datacheck 并正式启动；要给该修订版本排序，仍需完成的末帧。 [原作业与重启记录](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/eca63f11c88a533d61e50b40e8da400d90fe5e40/docs/abaqus_teacher_production_run_notes.md)

[![以示意排列 (2,0,1) 展示轨道到加热事件的映射，以及求解完成、终态帧身份和字段提取的核查顺序。](assets/research-methods/light/teacher.svg#gh-light-mode-only)](assets/research-methods/light/teacher.svg#gh-light-mode-only)
[![以示意排列 (2,0,1) 展示轨道到加热事件的映射，以及求解完成、终态帧身份和字段提取的核查顺序。](assets/research-methods/dark/teacher.svg#gh-dark-mode-only)](assets/research-methods/dark/teacher.svg#gh-dark-mode-only)

<a name="search"></a>

## 固定 N：学习该对哪个物理量排序

### 工程规则怎样进入训练与验证

固定 N32 时，各生成器可以在同一组物理轨道上对比。逐行访问相邻轨道，奇偶交错分两遍访问，中心向外与边缘向内交换中心和边缘的受热先后，maximin 优先选择远轨。Method C 按空间间隔、近期热邻居和分散程度给剩余合法动作打分。研究者把候选和这些规则一起送给教师，也在完全相同的活动掩码上配对比较。直接过滤已有排列与在剩余轨道上重新执行规则，可能得到不同的对照。 [Stage 2 冻结总结](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/426d75547c6cd3e5550e2d9d7511c6e9f7bd8854/docs/stage2/STAGE2_FINAL_SUMMARY.md) · [冻结结果表](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/426d75547c6cd3e5550e2d9d7511c6e9f7bd8854/docs/stage2/STAGE2_KEY_RESULTS_TABLE.csv)

更换评价器会更换胜者。在同样的 48 个排列中，向终态目标加入预热 checkpoint，第一名由 mc_extra_001 变成 mc_extra_016，Method C 在前十中由 10 条变为 9 条。学习路线也分两种任务：成对排序比较两条完整路径，逐步模仿则从专家前缀学下一步。一旦策略自由生成前缀，早期错误也会改变后续输入。Run32 的 20 条入选序列中，surrogate 分与 teacher 内部分的 Spearman 仅 0.0301。研究者于是回到字段定义，检查排序所学的目标。 [归档实现与案例来源](docs/METHOD_LINEAGE.md) · [Stage 2 冻结总结](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/426d75547c6cd3e5550e2d9d7511c6e9f7bd8854/docs/stage2/STAGE2_FINAL_SUMMARY.md)

Stage 2 Run44 的归档实现用均值池化的 GCN、GraphSAGE 以均方误差回归教师分量，成对 GraphSAGE 则学习一对候选中谁更优的 logits。这条路线可用来筛选已生成的排列；逐步模仿与后期 PPO 的输入和训练目标各有不同。 [Run21 与 Run44 源文件身份](docs/METHOD_LINEAGE.md)

Run59a 发现旧位移标签混入了不同量。旧 predicted-U 对 pure U2 的 Spearman 为 −0.4121；用修订标签重训后，历史验证为 0.9286。两个相关系数各自对应特定的标签审计。经过后续候选生成和教师评价，Run63 的 RLU2M_A28_V01 达到 47.092337 µm。理解这个记录，还需知道下面的位移、塑性与拉伸评价口径。 [冻结结果表](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/426d75547c6cd3e5550e2d9d7511c6e9f7bd8854/docs/stage2/STAGE2_KEY_RESULTS_TABLE.csv) · [案例与标签沿革](docs/METHOD_LINEAGE.md)

### Stage 2 教师模型实际排序的量

完整 N32 排列经过既定热载、求解状态检查和终冷末帧提取。早期混合位移分数含位移模；标签审计确定面内竖向分量 U2。修正后的 **pure U2** 为参考域 $x\geq 0.004$ m 内节点 U2 极差；PEEQ 的 P99 作为塑性护栏，次级 SurfaceT 是顶带拉伸主应力分位数归一项与超限占比构成的无量纲指标。更换指标会改变候选排序。 [Stage 2 冻结总结](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/426d75547c6cd3e5550e2d9d7511c6e9f7bd8854/docs/stage2/STAGE2_FINAL_SUMMARY.md)

| N32 排列或家族 | FEA 终态 pure U2（µm） |
|---|---:|
| Raster, left → right | 985.8571 |
| Odd–even interlaced | 99.7175 |
| Center-out | 1135.5641 |
| Edge-in | 1011.5247 |
| Greedy maximin | 148.75257 |
| RLU2M_A28_V01 | 47.092337 |

Method C 用空间间隔和近期邻轨信息选择合法的下一轨，代理筛选较大的候选池，图模型与策略生成更多排列。在六组匹配 mask 中，Method C 五次胜过 raster，超过最强确定性对照的次数为零。完整 32 轨比较中，**9 个工程 baseline 与 234 个 GNN/RL 家族候选**具备可比标签。以 odd–even 为参照，两池观测最小值相差 52.8%；候选数量不等，无法推出等预算算法优势。在 40 个 masked 案例中，沿用完整 32 轨的位移护栏（78.362 µm）通过 0/40；PEEQ 护栏通过 28/40，两个条件联合通过 0/40。 [冻结定量记录](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/426d75547c6cd3e5550e2d9d7511c6e9f7bd8854/docs/stage2/STAGE2_KEY_RESULTS_TABLE.csv) · [逐排列 N32 历史行](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_run_78_final_evidence_freeze_package/FROZEN_stage3_combined552_plus_N32_teacher_dataset.csv)

[![N32 修正指标下各策略终态位移极差；odd–even 是强工程对照，各家族评价预算不同。](assets/research-portal/light/fixed-n-comparison.svg#gh-light-mode-only)](assets/research-portal/light/fixed-n-comparison.svg#gh-light-mode-only)
[![N32 修正指标下各策略终态位移极差；odd–even 是强工程对照，各家族评价预算不同。](assets/research-portal/dark/fixed-n-comparison.svg#gh-dark-mode-only)](assets/research-portal/dark/fixed-n-comparison.svg#gh-dark-mode-only)

<a name="learning"></a>

## 可变 N：学习评分、模仿动作与训练策略

离开 N32 后，输入规模和物理标签同时变化。Probe60 给四个原生 N 各分配 15 条教师排列。监督 surrogate 读取完整顺序、N 和跳距等路径特征，目标从实测教师标签构造。留一 N 拟合检查模型能否在拟合时未见的轨道数上排好序；top-k 重合数检查是否找回有限评价池的头部。两者回答不同问题。主动学习再把教师预算分给预测高分、模型分歧、结构新颖和标定对照，新标签会改变下一轮评分器与候选池。 [Probe60 验证](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/docs/stage3/runs/run_11_variable_n_surrogate_reward_model_validation/RUN_11_VARIABLE_N_SURROGATE_REWARD_MODEL_VALIDATION_REPORT.md) · [教师预算分配](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/docs/stage3/runs/run_23_combined108_active_learning_coverage_calibration_design/RUN_23_COMBINED108_ACTIVE_LEARNING_COVERAGE_CALIBRATION_DESIGN_REPORT.md)

Run06b 名为“graph pointer”的探针用启发式选择，记录为 training_performed=false。Run26 才在 combined108 上训练了两个不同的模型。GNN 用包括位置与访问时刻在内的九个节点特征编码各轨道，沿空间相邻线图传递三层消息，均值池化后拼接十个全局排列特征，以 Adam 和 smooth L1 损失回归标量奖励。留一 N 的宏平均 Spearman 为 0.8165，前五重合数均值为 2.0。到 combined172，Run29 在该次比较中得到 ExtraTrees 为 0.8451、GNN 为 0.7445。图结构能表达排列，却未稳定带来更好的筛选效果。 [启发式探针](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/src/experiments/run_06b_variable_n_graph_pointer_policy_probe_training.py) · [Run26 训练代码](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/scripts/stage3/run_26_gnn_graph_pointer_policy_candidate_generation.py) · [Run29 比较](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/docs/stage3/runs/run_29_combined172_surrogate_gnn_hybrid_policy_update_and_candidate_generation/RUN_29_COMBINED172_SURROGATE_GNN_HYBRID_POLICY_UPDATE_AND_CANDIDATE_GENERATION_REPORT.md)

“Graph Pointer” 是 Run26 候选生成原型的历史名称。实际训练的 PointerPolicy 是带掩码的模仿基线。共享 MLP（10 → 64 → 64 → 1，两个隐层后均用 ReLU）根据十个特征逐轨评分，包括候选位置、已访问状态、上一步轨道和步数。它没有图注意力，也没有编码完整的有序前缀。上段独立训练的 GNN 则为完整排列评分。行为克隆共 30 个 epoch，由真实排列给出前缀，下一真实动作的交叉熵按 0.25 + 1.75 × 整条排列奖励加权。生成阶段则读取自己的历史选择。Run27 的 64 条教师评价来自更早的 Run23/24 shortlist，单凭一条合法 Run26 采样无法取得这批标签。 [Run26 训练代码](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/scripts/stage3/run_26_gnn_graph_pointer_policy_candidate_generation.py) · [Run27 教师评价批次](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/docs/stage3/runs/run_27_shortlist64_odb_teacher_validation/RUN_27_SHORTLIST64_ODB_TEACHER_VALIDATION_REPORT.md)

[![对比基于规则的选轨、整条排列回归、条件前缀模仿和终端奖励策略训练。](assets/research-methods/light/algorithms.svg#gh-light-mode-only)](assets/research-methods/light/algorithms.svg#gh-light-mode-only)
[![对比基于规则的选轨、整条排列回归、条件前缀模仿和终端奖励策略训练。](assets/research-methods/dark/algorithms.svg#gh-dark-mode-only)](assets/research-methods/dark/algorithms.svg#gh-dark-mode-only)

### MaskablePPO 训练时实际获得的信号

v01 环境把状态填充到 483 维：归一化的 N、步数、上一步轨道，40 个已访问标志、40 个合法标志，以及 40 个轨道槽各十个特征。动作指定下一轨，掩码排除重复与填充位置；显式传入非法动作会以 −100 结束。合法但尚未完成的排列奖励为 **零**。到终点才由监督回归器对整条序列评分，并按 wrapper 配置截断。因此两批独立求解的排列之间，可以进行大量廉价策略训练。 在相同 N 下，合法前缀 (0, 1, 2) 与 (1, 0, 2) 给策略的观测完全相同，终端评分器仍能读取完整排列。策略在这里可能丢失有用的时序信息。冻结对照没有单独检验这是否导致了 PPO 的表现。 [排列环境](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/stage3_ppo_rl_lam_fea_addendum_v01/src/ppo_scan_order_env.py) · [终端奖励实现](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/stage3_ppo_rl_lam_fea_addendum_v01/src/ppo_surrogate_env_wrapper.py)

v01 先把各教师量按 N 内名次变成越大越好的分数。名为 reward_lex_u2_peeq_surfacet 的目标，是 U2 分加 0.1 倍 PEEQ 分和 0.01 倍拉伸分，次项仍可能改变标量次序。按验证排名相关性选出的模型是 HistGradientBoostingRegressor。训练汇总记录累计 200,352 步、4,394 个已记录回合。回报衡量的是拟合评价器；得到实际 U2 仍需单独求解。 [v01 排名目标](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/stage3_ppo_rl_lam_fea_addendum_v01/src/surrogate_reward_targets.py) · [回归器选择](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_ppo_rl_lam_fea_addendum_v01/surrogate_reward_model/reports/surrogate_reward_model_selection_audit.json) · [训练回执](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_ppo_rl_lam_fea_addendum_v01/ppo_training/reports/ppo_training_summary.json)

v02 针对 N24、N40 分别训练固定 N 策略。v03 又构造带 top-k 奖励的词典序名次目标，以及由 N 内百分位门控的目标；这里的 guard 使用历史百分位与惩罚，高分不能证明工程可行。三个 32 例批次之后，从已有策略 rollouts 选出 224 条扩展求解，这一批复用了 checkpoint。Stage W 对实测案例按 (U2, PEEQ, SurfaceT) 升序元组排序。因此动作合法性、训练偏好、工程阈值与最终排序分别在不同环节起作用。 [固定 N 训练](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_ppo_rl_lam_fea_addendum_v02_targeted_N24_N40/ppo_training_v02/v02_ppo_training_summary.json) · [v03 目标与门控](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/stage3_ppo_rl_lam_fea_addendum_v03_lex_primary_N24_N40/scripts/stageP_v03_prepare_teacher_dataset.py) · [扩展批次筛选](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/stage3_ppo_final_expansion_224_to_320/scripts/stageT_select_final_expansion_224_candidates.py) · [Stage W 排名](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/stage3_ppo_final_pool_320_analysis/scripts/stageW_final_ppo_pool_320_analysis.py)

### 冻结对照说明了什么

Stage 3 分别构建 N12、N16、N24、N40 的几何、区域和热载步。原生教师测量终帧全域节点 U2 极差和最大 PEEQ；SurfaceT 从可用主应力或应力分量取全场拉伸代理量，换算后以应力单位报告，没有几何表面筛选。排名比较限定于相同 N 和指标。**332 条历史 N32** 保留 Stage 2 来源，单独计数。

| N | Native 教师行数 | PPO 教师行数 | Native 最小 U2（µm） | PPO 最小 U2（µm） |
|---:|---:|---:|---:|---:|
| 12 | 78 | 40 | 22.0100 | 25.1481 |
| 16 | 78 | 40 | 29.2608 | 29.5212 |
| 24 | 190 | 120 | 29.5231 | 94.5350 |
| 40 | 206 | 120 | 45.7793 | 341.3935 |
| **合计** | **552** | **320** | — | — |

Run78 冻结原生 **combined552**；后续 PPO 附录增加 320 条经 teacher 评价的记录。合计 872 条评价对应 **862 种不同的 (N, order)**。主动学习交替进行分 N 排序、候选多样化抽取、小批 teacher 评价和重训。早期 60 例探针中，ExtraTrees 使用家族与手工特征预测复合目标 target_reward_mean_all，留一 N 的宏平均 Spearman 为 0.76786，top-five 平均重合 3.75 个。后续针对这些 N 的反复校准改变了留出的含义。 [Probe60 验证](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_run_11_variable_n_surrogate_reward_model_validation/best_surrogate_configurations.csv) · [原生冻结表](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_run_78_final_evidence_freeze_package/FROZEN_stage3_native_combined552_teacher_dataset.csv) · [带池标识的合表](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_ppo_final_pool_320_evidence_freeze/frozen_tables/FROZEN_combined552_plus_PPO_final_pool_320_analysis_dataset.csv)

PPO 完成了策略生成至教师评价的证据链，在四个 N 上超过成熟代理辅助搜索 U2 已有纪录的次数均为 **0**。320 条 PPO 案例中，106 条在 U2、PEEQ、SurfaceT 或最终元组排名中至少有一项进入同 N 参考库前 25%（每例只计一次）。从原生 552 条教师记录按 N 分层、按相同预算无放回抽样 10,000 次，平均为 163.106 条。这个对照衡量在既有教师库中的相对位置，不能代表从全部排列均匀采样的结果。N32 推断和 N64 policy lift 属于原生冻结边界之外的探索。 [PPO 附录与排名协议](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/docs/stage3_ppo_final_pool_320_evidence_freeze/PPO_FINAL_POOL_320_EVIDENCE_FREEZE_REPORT.md) · [冻结抽样统计](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_ppo_final_pool_320_analysis/tables/ppo_final_pool_320_vs_bootstrap_random_reference_global.csv)

[![按轨数显示两类已评价样本量与各自观测的最小 U2；各 N 的原生搜索纪录均得到保留。](assets/research-portal/light/variable-n-pools.svg#gh-light-mode-only)](assets/research-portal/light/variable-n-pools.svg#gh-light-mode-only)
[![按轨数显示两类已评价样本量与各自观测的最小 U2；各 N 的原生搜索纪录均得到保留。](assets/research-portal/dark/variable-n-pools.svg#gh-dark-mode-only)](assets/research-portal/dark/variable-n-pools.svg#gh-dark-mode-only)

<a name="fea"></a>

## 教师能否进一步表示材料沉积？

优化器只能搜索其教师已经表达的物理过程。取得优化结果的模型向已有分区输入热量；模拟沉积则要改变单元存在状态、换热表面以及新增材料所受的约束。在继续解释候选名次之前，这些变化本身需要数值核验。

Stage 4 用 ModelChange 尝试引入新增材料：先预热基体，重激活单滴单元，共同加热并冷却。单滴算例完成；扩展到 32 滴则涉及变化的自由表面、约束和畸变。四臂受控试验给出了完整序列分别停在哪一步。

| 试验臂 | 干预 | 失败步 |
|---|---|---:|
| A | 原模型 | 40 |
| B | ALE | 42 |
| C | 自动稳定化 | 6 |
| D | ALE 与稳定化 | 6 |

ALE 将中止推迟两步，所试稳定化设置反而使失败提前。单滴结果支持局部模型可以求解，完整 32 滴仍缺少完成的参考解。因此机制研究回到可提供可比场量的预分区教师模型。 [四臂求解记录](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/91ef518086cdbea3864b6653285f52b98dcd2d25/Stage-4/CAE/Reports/N32/numerical_stability/run_005/comparison_table.md)

另一项 N24 研究在 BC-A 与 BC-C 之间配对十条相同排列。全域 U2 极差之比 BC-C/BC-A 为 2.430–5.525，排名相关系数 0.96364。底边 U2 的原始极差排名相关为 0.95152，端点弦线对齐后为 1.00000。A10 的底边比值从原始 8.42880 变为对齐后 0.97285。这十对算例在该变换下的形状排序稳定，绝对位移仍明显依赖支承。 [N24 成对数据 · S4-006/007](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/N24-BC/s4_n24_boundary_recomputation.csv)

[![十对 N24 底边位移极差在端点弦对齐前后的比值；十个弦法向比值都接近一，适用范围限于该组配对支承。](assets/research-portal/light/boundary-alignment.svg#gh-light-mode-only)](assets/research-portal/light/boundary-alignment.svg#gh-light-mode-only)
[![十对 N24 底边位移极差在端点弦对齐前后的比值；十个弦法向比值都接近一，适用范围限于该组配对支承。](assets/research-portal/dark/boundary-alignment.svg#gh-dark-mode-only)](assets/research-portal/dark/boundary-alignment.svg#gh-dark-mode-only)

[![N40 预分区截面示意：84 × 3 mm，体热载逐区访问，两端支承自由度不同。](assets/research-portal/light/teacher-section.svg#gh-light-mode-only)](assets/research-portal/light/teacher-section.svg#gh-light-mode-only)
[![N40 预分区截面示意：84 × 3 mm，体热载逐区访问，两端支承自由度不同。](assets/research-portal/dark/teacher-section.svg#gh-dark-mode-only)](assets/research-portal/dark/teacher-section.svg#gh-dark-mode-only)

**Run009 使用的 N40 pilot/RES0 模型。** Abaqus 2024，二维平面应变，SS316L，1,183 个节点，1,008 个耦合温度–位移 CPE4T 单元；每单元四个原生积分点，共 4,032 个场采样点。169 个底边节点定义形状读数。G1_B0 左端节点 127 固定 U1、U2，右端节点 3 固定 U2 并允许纵向移动。热载施加前材料已存在。输入卡的体热载 BF 为 $8\times10^{10}$ （输入单位），每轨加热 0.2 s、冷却 3.4 s；40 对热冷步结束后再终冷 1,200 s，总时长 1,344 s。仅凭 BF 无法还原机器激光功率。 [有限元方法与输入身份](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/FEA_METHODS.md)

计算使用随温度变化的热导率、密度、弹性模量、膨胀、屈服与比热。泊松比为 0.3；弹性模量从 20 °C 时的 $2.08\times10^{11}$ Pa 降至 3000 °C 时的 $10^6$ Pa。初温和对流环境温度均为 20，对流系数 46.5，发射率 0.285。节点 U/温度、原生积分点 PE/PEEQ/S 和底边单元节点 S11 采用不同的采样位置。 [参数表](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/models/model_parameter_register.csv) · [边界条件表](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/models/model_boundary_condition_register.csv)

**N40 教师模型有一项影响热边界的输入错误。** Run009 的 32 份输入均启用外表面辐射，绝对零度写为 **−173.15 °C**。材料表按项目约定使用摄氏温标，正确原点为 −273.15 °C。环境温度 20 °C 在辐射计算中因此取成 193.15 K，正确值为 293.15 K。在给定的表面温度高于环境时，这会低估向外辐射散热。温度历程、PE11、弯曲以及各扰动间的一致性会改变多少，尚无修正输入后的配对结果。已公布的残差对应原始输入。 [输入卡、适用范围与配对核查](docs/MODEL_INPUT_REVIEW.md)

**幅值有多稳定？** v03 中同一排列仅改变建议的首个冷却增量，signed bow 从 +42.5866 变为 −50.0843 µm。同一网格上由 RES1 加密至 RES2，A、B 的 U2 极差分别增加 26.38% 和 23.11%，B 的 signed bow 增加 125.20%。Run004 在相同步时长和 DELTMX 下分别将最大增量减半（M）或初始增量乘四（I），所选 A−B 符号保留，幅值仍有变化。Run009 的 A20、B12 两批作业分别累计 33,034/19,188 次警告标题，含应变增量过大、跳过塑性计算和单元畸变。求解完成使终态可供检查，绝对幅值仍需收敛验证。 [警告、符号反转及分辨率核查 · S5-C04–06](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/NUMERICAL_RELIABILITY.md)

[![同网格两种排列在 RES0、RES1、RES2 下的 FEA 数据；时间分辨率影响形貌幅值。](assets/research-portal/light/time-resolution.svg#gh-light-mode-only)](assets/research-portal/light/time-resolution.svg#gh-light-mode-only)
[![同网格两种排列在 RES0、RES1、RES2 下的 FEA 数据；时间分辨率影响形貌幅值。](assets/research-portal/dark/time-resolution.svg#gh-dark-mode-only)](assets/research-portal/dark/time-resolution.svg#gh-dark-mode-only)


<a name="discoveries"></a>

## 科学发现：改变扫描历史，哪些状态会保留下来？

较优的位移名次说明工件移动幅度较小，却没有保留曲率的符号，也没有指明哪个应变分量与形貌有关。早期搜索还显示，修订标量标签就可能改变排序。机制研究于是回到保存的节点与积分点场，以反转时间、镜像空间或仅改一个局部轨道对作为控制。

### 从历史形貌到受控排列

上面的 N32 数据给出同一教师模型中排列与变形响应的对照。Raster 依次访问邻轨，odd–even 将接续热载隔开，center-out 与 edge-in 改变中心和边缘的访问时机，maximin 反复选取远轨；优化序列可以混用这些模式。跳距刻画路径几何，而每次到达时的受热、屈服状态还取决于此前访问。后续成对研究检验这些差异中哪些保留到终冷。

[![Stage 5 机制演变：历史底边库、描述符失效、受控场对照与双交换研究。](assets/research-portal/light/timeline.svg#gh-light-mode-only)](assets/research-portal/light/timeline.svg#gh-light-mode-only)
[![Stage 5 机制演变：历史底边库、描述符失效、受控场对照与双交换研究。](assets/research-portal/dark/timeline.svg#gh-dark-mode-only)](assets/research-portal/dark/timeline.svg#gh-dark-mode-only)

五个 Pre-Hub 单元逐步收窄了问题。底边库登记 **1,368 条 ODB 库存**、165,450 条节点观测；空间准入后有 1,311 条轮廓，完整排列准入后为 **1,228 例**（872 条 native，351 条辅助 N32，5 条背景 N64）。v01 研究宏观离散与局部成组；v02 筛查七类候选规律，考察平均跳距、邻轨重访间隔、排名振荡和规定的热记忆描述符，各有失效域。去除五个 N64 背景得到 v02 的 1,223 例。v03 将设计规则与简单对照竞争：N40 回顾留出中 LAW-04 的 $R^2=0.81794$ ，平均跳距为 0.82110。随后同一排列在不同时间增量下出现弯曲符号反转。v04 转而补查原生积分点方向 PE 和时间分辨率；早期 native pilot 输出缺少这项检验所需的分量。 [五个具名研究单元](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/pre-hub) · [七类候选规律与失效域 · S5-C01–05](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/mechanism_discovery_v02/candidate_law_registry.csv)

Run005 的另一项 N40 比较以底边最大 |U2| 为目标，平均跳距的留出 $R^2=0.671$ ，五变量表示为 0.455。加入最近邻热记忆项后，N24 和 N40 的预热 MAE 分别由 115.94 降至 37.49、由 76.24 降至 55.39（模型温度单位）。预热更易预测，弯曲方向的传递机制仍需检验。时间反序会严格保留绝对邻轨间隔；因此一对反序排列只要产生不同终态轮廓，就构成该描述符无法唯一决定响应的反例。 [留出分析 · S5-C07–08](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/runs/Run005/RESULTS.md)

### 时间反序与空间镜像区分两种对称性

$$
A=(a_1,\ldots,a_N),\quad R=(a_N,\ldots,a_1),\quad
M=(N-1-a_1,\ldots,N-1-a_N),\quad MR=(N-1-a_N,\ldots,N-1-a_1).
$$

[![A、时间反序 R、空间镜像 M 及组合 MR 示意。反序改变事件先后，镜像改变轨道编号。](assets/research-portal/light/reversal-mirror.svg#gh-light-mode-only)](assets/research-portal/light/reversal-mirror.svg#gh-light-mode-only)
[![A、时间反序 R、空间镜像 M 及组合 MR 示意。反序改变事件先后，镜像改变轨道编号。](assets/research-portal/dark/reversal-mirror.svg#gh-dark-mode-only)](assets/research-portal/dark/reversal-mirror.svg#gh-dark-mode-only)

| Run006，N40 pilot/RES0 | 全域 U2 极差（µm） | 有符号弯曲振幅（µm） |
|---|---:|---:|
| A | 175.360 | +147.810 |
| R | 99.068 | +12.039 |
| M | 175.361 | +147.810 |
| MR | 99.068 | +12.039 |

在指定模型和报告精度内，空间镜像保留了对应的终态弯曲。时间反序改变每个事件之前哪些轨道已经受热。即使弯曲大幅下降，模型仍有残余应力和其他位移模式。这些对照约束了物理解释，温度、应力和塑性的独立因果贡献仍未分离。 [FEA 终态响应 · S5-C09](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run006/independent_final_engineering_metrics.csv)

[![Run006 四种实际排列的 FEA 对照；A/M 和 R/MR 分别有相同弯曲振幅，U2 极差度量另一项响应。](assets/research-portal/light/reversal-results.svg#gh-light-mode-only)](assets/research-portal/light/reversal-results.svg#gh-light-mode-only)
[![Run006 四种实际排列的 FEA 对照；A/M 和 R/MR 分别有相同弯曲振幅，U2 极差度量另一项响应。](assets/research-portal/dark/reversal-results.svg#gh-dark-mode-only)](assets/research-portal/dark/reversal-results.svg#gh-dark-mode-only)

### 方向塑性应变：弯曲符号从何而来

PEEQ 累积等效塑性变形，无法保留轴向拉压符号；PE11 保留试件 1 轴的伸长或收缩，横向 PE22 和剪切 PE12 描述其他分量。残余 S11 测量的是应力。同样的有符号 PE11 出现在截面两侧时力臂相反，因此相近的等效应变仍可能伴随不同的方向场和弯曲。Run007 中轨道 20/21 解释了 A/R 的 C11 **净差**的 98.24%，但只占加权绝对差的 28.38%；其他位置的抵消使分母选择成为关键。轨道 20 自身热加冷的更新在 A/R 中分别为 +37.93/−55.18 µm。 [分轨积分与反例 · S5-C10](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/runs/Run007/RESULTS.md)

[![G1_B0 的实际终态方向场：N40 支承截面全部 4,032 个原生积分点的有符号轴向塑性应变。](assets/research-portal/light/native-pe11-sign.svg#gh-light-mode-only)](assets/research-portal/light/native-pe11-sign.svg#gh-light-mode-only)
[![G1_B0 的实际终态方向场：N40 支承截面全部 4,032 个原生积分点的有符号轴向塑性应变。](assets/research-portal/dark/native-pe11-sign.svg#gh-dark-mode-only)](assets/research-portal/dark/native-pe11-sign.svg#gh-dark-mode-only)

[![有符号轴向塑性应变、参考厚度力臂及其对弯曲加权贡献的示意；色块表示符号，并非应变云图。](assets/research-portal/light/pe11-integral.svg#gh-light-mode-only)](assets/research-portal/light/pe11-integral.svg#gh-light-mode-only)
[![有符号轴向塑性应变、参考厚度力臂及其对弯曲加权贡献的示意；色块表示符号，并非应变云图。](assets/research-portal/dark/pe11-integral.svg#gh-dark-mode-only)](assets/research-portal/dark/pe11-integral.svg#gh-dark-mode-only)

Run008 在共同前缀之后每次只交换一对事件。三组首个改变事件的热加冷 C11 增量分别为 −45.901、−51.074、−61.245 µm，均符合冻结的负号标记；三例最终 |bow| 与 U2 极差却都增大。其中一个首变事件加热贡献 +24.946 µm，随后冷却贡献 −70.847 µm。事件解释取决于选取的观测窗口。 [首变事件观测 · S5-C11](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run008/FIRST_EVENT_INDEPENDENT_OBSERVATIONS.csv)

[![局部交换与参照共享前缀，从首个改变的事件起比较，保证此前的加载历史相同。](assets/research-portal/light/shared-prefix.svg#gh-light-mode-only)](assets/research-portal/light/shared-prefix.svg#gh-light-mode-only)
[![局部交换与参照共享前缀，从首个改变的事件起比较，保证此前的加载历史相同。](assets/research-portal/dark/shared-prefix.svg#gh-dark-mode-only)](assets/research-portal/dark/shared-prefix.svg#gh-dark-mode-only)

<a name="model"></a>

## 从 PE11 到 Signed Bow：定义、推导与检验

### 同时度量形状的符号与残差

在终冷末帧选取参考 $y$ 最小的 169 个节点，按 ODB 存储的参考 $x$ 排序，令 $u_a=U2_a$ 。1 轴沿板长，2 轴沿厚度。未变形坐标定义跨度 $L_b$ ，两端的计算位移确定弦线 $c_a$ ，基函数 $\phi_a$ 在两端为零、跨中为一。

$$
L_b=x_R-x_L,\qquad \xi_a=\frac{x_a-x_L}{L_b},\qquad
c_a=(1-\xi_a)u_L+\xi_a u_R,\qquad \phi_a=4\xi_a(1-\xi_a).
$$

$$
b=\frac{\sum_a w_a(u_a-c_a)\phi_a}{\sum_a w_a\phi_a^2},\qquad
R_{\mathrm{shape}}=\sqrt{\sum_a w_a(u_a-c_a-b\phi_a)^2}.
$$

梯形权重之和为一：端点取相邻间距的一半除以跨度，内部节点取左右间距和的一半除以跨度。减去弦线可从竖向位移中去除端点平移及线性倾斜。 $b$ 为正表示沿正 U2 向弦线上方投影，为负表示向下。系数接近零时，非弯曲 RMS 仍可能较大。全域 U2 极差取 1,183 个节点的极值之差，丢失了符号。 [测量协议原文](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/evidence/frozen-protocols/EXACT_BOW_C11_METHOD_ADDENDUM.md)

[![取自公开 G1_B0 终态场的底边位移与抛物线弯曲分量；余下形状进入非弯曲 RMS。](assets/research-portal/light/signed-bow.svg#gh-light-mode-only)](assets/research-portal/light/signed-bow.svg#gh-light-mode-only)
[![取自公开 G1_B0 终态场的底边位移与抛物线弯曲分量；余下形状进入非弯曲 RMS。](assets/research-portal/dark/signed-bow.svg#gh-dark-mode-only)](assets/research-portal/dark/signed-bow.svg#gh-dark-mode-only)

[![G1_B0 计算底边、参考线、端点弦、拟合形状及单点残差。跨中模态振幅为 +12.039 µm，非弯曲 RMS 为 26.781 µm。](assets/research-portal/light/bow-definition.svg#gh-light-mode-only)](assets/research-portal/light/bow-definition.svg#gh-light-mode-only)
[![G1_B0 计算底边、参考线、端点弦、拟合形状及单点残差。跨中模态振幅为 +12.039 µm，非弯曲 RMS 为 26.781 µm。](assets/research-portal/dark/bow-definition.svg#gh-dark-mode-only)](assets/research-portal/dark/bow-definition.svg#gh-dark-mode-only)

### 在参考截面积分原生塑性应变

读取目标 FEA 的实际 PE11 场，保留单元与原生积分点编号。4,032 个点各自的面积权 $w_{0,i}$ 取自参考网格 Jacobian。厚度力臂以参考面积加权质心为零点；厚度 $h$ 的矩形截面按单位面外宽度计算惯性矩。底边弯曲沿用 ODB 节点坐标精度，场积分沿用输入网格精度。

$$
z_i=y_i-\frac{\sum_j y_j w_{0,j}}{\sum_j w_{0,j}},\qquad I=\frac{h^3}{12},\qquad \xi_i=\frac{x_i-x_{\min}}{L}.
$$

小斜率梁运动学将轴向位移 $u$ 、横向位移 $v$ 、截面转角 $\theta$ 和挠度 $w$ 联系起来。总轴向应变矩为 $m_\epsilon=-d\theta/dx$ ，工程剪应变为 $\gamma_{12}=dw/dx-\theta$ 。消去转角得到曲率方程；端点弦线校正后的位移为零，将该边界问题的 Green 解投影到 $\phi$ ，得到两端为零、跨中最大的纵向核。

$$
u=-z\theta(x),\qquad v=w(x),\qquad -w''(x)=m_\epsilon(x)-\gamma_{12}'(x).
$$

$$
K(\xi)=\frac{5L}{8}(\xi-2\xi^3+\xi^4),\qquad
\frac{dK}{dx}=\frac{5}{8}(1-6\xi^2+4\xi^3),\qquad
\frac{dK}{d\xi}=L\frac{dK}{dx}.
$$

[![解析曲线 K/L 与对物理坐标的导数 dK/dx 随归一化板长变化；核在端点为零，导数在跨中换号。](assets/research-portal/light/kernel-and-derivative.svg#gh-light-mode-only)](assets/research-portal/light/kernel-and-derivative.svg#gh-light-mode-only)
[![解析曲线 K/L 与对物理坐标的导数 dK/dx 随归一化板长变化；核在端点为零，导数在跨中换号。](assets/research-portal/dark/kernel-and-derivative.svg#gh-dark-mode-only)](assets/research-portal/dark/kernel-and-derivative.svg#gh-dark-mode-only)

用塑性应变矩近似总应变矩是经验降阶步骤。 $PE_{11,i}$ 无量纲， $K,z$ 为长度， $w_0$ 为面积， $I$ 为长度三次方，因此 $C_{11}$ 为有符号长度。逐点带符号求和保留了厚度内和板长方向的抵消。空间定位时，将同一个和分为 40 个轨列和两侧未加热边缘。改用单元平均塑性应变会丢失积分点差异。弹性和热应变、约束、剪切、大转动及非梁模式都可能进入剩余误差。

$$
C_{11}=\sum_i\frac{K(\xi_i)z_i w_{0,i}PE_{11,i}}{I}
=\sum_{j=1}^{42}c_j .
$$

[力学解释及假设](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/PHENOMENOLOGICAL_MODEL.md) · [冻结关系及单位](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/evidence/frozen-protocols/FROZEN_STATE_RELATION_AND_EVALUATION.md) · [32 例原生积分结果](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run009/s5_native_reduction.csv)

### 按背景校准一次，检验全部 28 个变化量

$$
\widehat b_s=b_0+(C_s-C_0),\qquad \Delta\widehat b=\Delta C_{11}=C_s-C_0,\qquad \Delta b=b_s-b_0,\qquad e_s=\widehat b_s-b_s .
$$

G1 是时间反序参照，G2 为 raster，G3 为 maximin，G4 为四分区交错。每组含一条已知 B0 基线、四个单交换、两个双交换及一个块扰动：共 **32 个相关配置，包括四个基线、28 个变体**。各背景提供 FEA 的 $b_0,C_0$ ；变体实际终态 FEA 的 PE11 给出 $C_s$ 。局部偏置吸收了基线投影与计算形状之差，主式斜率固定为一。要在求解前仅凭新序列作预测，还需其塑性场或经独立验证的场预测器。 [排列、模型与文件身份](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/evidence/external-assets/run009-identity.csv)

| Run009 指标（仅变体） | 结果 |
|---|---:|
| ΔC11 与 Δbow 变化方向一致 | 28/28 |
| 平均有符号误差 | −0.4980 µm |
| MAE | 3.3598 µm |
| RMSE | 4.2767 µm |
| 最大绝对误差 | 9.2474 µm |

方向正确仍可能有较大相对误差。**G3_S1** 的 Δbow 为 −8.932 µm、ΔC11 为 −2.296 µm，误差 +6.637 µm。最大绝对误差 **G3_C12** 对应 −60.916 和 −51.669 µm，误差 +9.247 µm；误差由未舍入值计算。28/28 统计有符号变化的方向，其中也包括变形增大的情形。这些计数对应归档的辐射设置。 [辐射输入复核](docs/MODEL_INPUT_REVIEW.md) · [全部残差 · S5-C12](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run009/s5_relation_residuals.csv)

[![四个背景的逐例有符号残差；G3_C12 绝对误差最大，G3_S1 为弯曲变化较弱的案例。](assets/research-portal/light/residuals.svg#gh-light-mode-only)](assets/research-portal/light/residuals.svg#gh-light-mode-only)
[![四个背景的逐例有符号残差；G3_C12 绝对误差最大，G3_S1 为弯曲变化较弱的案例。](assets/research-portal/dark/residuals.svg#gh-dark-mode-only)](assets/research-portal/dark/residuals.svg#gh-dark-mode-only)

| 状态到形貌模型比较 | 28 个变体上的 MAE（µm） |
|---|---:|
| 仅用基线弯曲 | 113.158 |
| 直接用 C11 | 17.889 |
| 共享参考偏置 | 12.643 |
| 背景偏置，斜率为一 | 3.360 |
| 辅助拟合公共斜率 | 3.003 |

辅助模型以 **G1/G2 的八个单交换**拟合过原点的 Δbow–ΔC11 公共斜率，得到 $\gamma=1.0088903943$ 。全部变体的 3.003 µm 包含这八个拟合样本；拟合八例、留出的 G3/G4 单交换八例、留出的双交换及块扰动十二例的 MAE 分别为 3.294、3.244、2.647 µm。分阶段揭示中，在 20 个基线及单交换的结果出现后，先冻结八个双交换的数值叠加预报，再揭示十二个留出结果；其余四个块扰动没有这项基于序列的预报。由单交换响应形成的预报与求解后状态到形貌的检验采用不同输入。 [拟合与留出表 · S5-C13–14](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run009/M3_declared_fit_and_evaluation.csv) · [模型比较](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run009/s5_model_comparison.csv)

[![在公开场上评价五种校准方式；公共斜率的全例 MAE 包括八个拟合变体。](assets/research-portal/light/calibration-errors.svg#gh-light-mode-only)](assets/research-portal/light/calibration-errors.svg#gh-light-mode-only)
[![在公开场上评价五种校准方式；公共斜率的全例 MAE 包括八个拟合变体。](assets/research-portal/dark/calibration-errors.svg#gh-dark-mode-only)](assets/research-portal/dark/calibration-errors.svg#gh-dark-mode-only)


<a name="history"></a>

## 局部扰动、非加和性与历史依赖

两个互不重叠的局部交换共同实施时，效应是否等于两次单独实施之和？Run010 回读 Run009 的历史。在同背景内，比较 B0、两条单交换及对应双交换（S1/S2 对应 C12，S3/S4 对应 C34）。分别对 signed bow 和 PE11 投影计算交互。每个四元对照使用四个相关案例，同一背景的两组对照共享 B0。

交换标签对应**空间轨道编号**。S1 交换 4 ↔ 8，S2 交换 31 ↔ 35，故 C12 涉及两个相距较远的外侧区域。S3 交换 19 ↔ 20，S4 交换 18 ↔ 22，故 C34 的两项操作集中在中央。它们是第几次扫描事件，取决于背景排列。在所测四个背景中，C34 终态弯曲交互的绝对值均大于同背景的 C12，其符号则随背景而变。 [32 条实际排列](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run009/s5_case_identity.csv) · [冻结组合规则](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/evidence/frozen-protocols/FROZEN_COMBINATION_RULE.md)

$$
J_b=b_{12}-b_1-b_2+b_0,\qquad J_C=C_{12}-C_1-C_2+C_0 .
$$

| 四元对照 | 终态 $J_b$ （µm） | 终态 $J_C$ （µm） | 终态 $A_C$ （µm） |
|---|---:|---:|---:|
| G1_C12 | −0.078 | −0.098 | 0.603 |
| G1_C34 | +43.670 | +41.228 | 164.537 |
| G2_C12 | +0.428 | +0.604 | 1.485 |
| G2_C34 | −69.582 | −68.967 | 121.767 |
| G3_C12 | −1.774 | −2.112 | 9.555 |
| G3_C34 | −5.591 | −5.540 | 161.233 |
| G4_C12 | +4.321 | +4.576 | 17.329 |
| G4_C34 | −55.449 | −54.562 | 103.903 |

[![由匹配的基线和单交换得到八个有符号双交换弯曲交互；G1_C34 与 G2_C34 的较大交互方向相反。](assets/research-portal/light/non-additivity.svg#gh-light-mode-only)](assets/research-portal/light/non-additivity.svg#gh-light-mode-only)
[![由匹配的基线和单交换得到八个有符号双交换弯曲交互；G1_C34 与 G2_C34 的较大交互方向相反。](assets/research-portal/dark/non-additivity.svg#gh-dark-mode-only)](assets/research-portal/dark/non-additivity.svg#gh-dark-mode-only)

在每个共同热/冷端点，将 $J_C$ 分解到区域 $j$ 。终态各区绝对贡献之和 $A_C$ 度量抵消之前的幅度，与净交互比较得到空间抵消指标。时间指标则比较观测窗口起止的净变化与逐相邻端点累积的绝对变化。

$$
A_C=\sum_{j=1}^{42}|J_{C,j}(t_f)|,\qquad \eta_x=1-\frac{|J_C(t_f)|}{A_C}.
$$

$$
V_C=\sum_{k=2}^{81}|J_C(t_k)-J_C(t_{k-1})|,\qquad
\eta_t=1-\frac{|J_C(t_{81})-J_C(t_1)|}{V_C}.
$$

两个比值都需要可分辨的正分母；接近零时按协议的数值护栏记为未定义。第一个**实际保存**的端点在第一次加热后；编号 0 是共同初态的代数差，缺少绝对初态场采样。上式只用端点 1–81。八组对照 × 81 个观测端点 × 42 个区域给出 **27,216 条端点–区域记录**，多行共享同一批案例和加载历史。 [Run010 定义及全部对照 · S5-C15–16](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/HISTORY_DEPENDENCE_AND_NON_ADDITIVITY.md)

[![G3_C34 共同端点时序：弯曲交互绝对值在某个采样端点达到 73.241 µm，终态绝对值为 5.591 µm。](assets/research-portal/light/g3-c34-cancellation.svg#gh-light-mode-only)](assets/research-portal/light/g3-c34-cancellation.svg#gh-light-mode-only)
[![G3_C34 共同端点时序：弯曲交互绝对值在某个采样端点达到 73.241 µm，终态绝对值为 5.591 µm。](assets/research-portal/dark/g3-c34-cancellation.svg#gh-dark-mode-only)](assets/research-portal/dark/g3-c34-cancellation.svg#gh-dark-mode-only)

[![G3_C34 终冷时 42 区带符号贡献；绝对和为 161.233 µm，C11 净和为 −5.540 µm。](assets/research-portal/light/regional-interaction.svg#gh-light-mode-only)](assets/research-portal/light/regional-interaction.svg#gh-light-mode-only)
[![G3_C34 终冷时 42 区带符号贡献；绝对和为 161.233 µm，C11 净和为 −5.540 µm。](assets/research-portal/dark/regional-interaction.svg#gh-dark-mode-only)](assets/research-portal/dark/regional-interaction.svg#gh-dark-mode-only)

**G3_C34 终态弯曲交互的绝对值相当于两个单交换弯曲改变量绝对值之和的 4.28%。** 两项单交换分别改变 −66.519 和 +64.128 µm。两者按未舍入值相加，预期净变化为 −2.392 µm；实际双交换改变了 −7.983 µm。以这个净变化作尺度，交互的绝对值甚至大于加和预期。终态 $J_b=-5.591$ µm，观测端点上的最大 $|J_b|$ 为 73.241 µm；终态 $A_C=161.233$ µm， $\eta_x=0.96564$ 、 $\eta_t=0.97406$ 。端点之间的连续时间峰值未知。G1_C12 的终态 $J_b$ 更小，但 $A_C$ 仅 0.603 µm，解释抵消率时必须同时看绝对量级。G2_C34 在事件 20 加热同一条轨道 19 时，不同前史下该区域的更新分别为 −60.109、+24.436 µm。层温度、应力与已有塑性共同变化，对照支持历史依赖，各因素的独立因果份额尚未分离。 [端点时序](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run010/all8_endpoint_trajectories.csv) · [区域时序](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run010/all8_all42_region_trajectories.csv) · [同轨加热对照](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run010/same_current_heating_comparisons.csv) · [四元对照归一化](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run010/all8_interaction_summary.csv)

<a name="trade"></a>

## 终冷状态的工程权衡

| G1 背景下的指标 | G1_B0 | G1_P1 | G1_S3 |
|---|---:|---:|---:|
| 全域 U2 极差（µm） | 99.068 | 88.125 | 101.636 |
| 有符号弯曲（µm） | +12.039 | −18.107 | −2.773 |
| 非弯曲 RMS（µm） | 26.781 | 18.209 | 25.709 |
| 底边 S11 正峰值（MPa） | 2.464 | 2.100 | 1.600 |
| 底边拉伸积分（Pa·m） | 5195.510 | 4894.653 | 5909.107 |
| 最大 PEEQ（无量纲） | 0.15409 | 0.15837 | 0.15426 |
| 全域积分点 Mises 最大值（MPa） | 579.928 | 579.928 | 579.928 |

P1 降低了 U2 极差和底边拉伸积分，却翻转弯曲符号，使弯曲绝对值和最大 PEEQ 增大。S3 的弯曲接近零，U2 极差和底边拉伸积分却上升。边界峰值降低时，该边界沿线的积分仍可增加。三例全域积分点 Mises 最大值在表中精度内相同。评估整体变形、底边拉应力或内部残余应力时，需要分别指定可观测量及采样位置。 [全部 32 例工程权衡 · S5-C17](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run010/all32_engineering_tradeoffs.csv)

<a name="agents"></a>

## 多智能体科研方法与十个 Run 的记录

历史 AgentHub 用 SQLite 保存父子任务、文件交接与冻结评价约定。**Mechanism** 兼任科学分析和协调；**CAE** 准备或审查模型及执行过程；**ODB** 独立提取和复核证据。AbqJobPilot 支持作业执行，Abaqus 承担数值求解。人类设定研究范围、预算、求解授权和停止条件，部分算例由人手动启动，包括 Run008。正式台账记录 66 项任务，65 项完成、1 项待办。任务完成说明工作已经交付；假说是否得到支持要看受控比较及反例。 [架构](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/agentic-research/ARCHITECTURE.md) · [公开台账 · S5-C18](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/agentic-research/task-ledger.csv)

[![历史 AgentHub 的角色与执行交接：Mechanism 与 CAE、ODB 协作，人类决定数值工作授权。](assets/research-portal/light/agenthub.svg#gh-light-mode-only)](assets/research-portal/light/agenthub.svg#gh-light-mode-only)
[![历史 AgentHub 的角色与执行交接：Mechanism 与 CAE、ODB 协作，人类决定数值工作授权。](assets/research-portal/dark/agenthub.svg#gh-dark-mode-only)](assets/research-portal/dark/agenthub.svg#gh-dark-mode-only)

研究问题转化为假说、匹配对照及冻结评分协议；CAE 准备算例，ODB 核查提取，独立复核比较预测与观测。反例可以推动修订解释或终止路线。Run007 的中央轨净占比、Run008 不利的终态变形以及 Run009 弱变化例的残差，共同说明为何协议要同时保存符号和幅值。 [假说修订](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/agentic-research/HYPOTHESIS_REVISION.md) · [人类决策](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/agentic-research/HUMAN_INVOLVEMENT.md)

[![冻结假说、受控数值对照、独立场提取和反例驱动解释修订的示意图。](assets/research-portal/light/hypothesis-revision.svg#gh-light-mode-only)](assets/research-portal/light/hypothesis-revision.svg#gh-light-mode-only)
[![冻结假说、受控数值对照、独立场提取和反例驱动解释修订的示意图。](assets/research-portal/dark/hypothesis-revision.svg#gh-dark-mode-only)](assets/research-portal/dark/hypothesis-revision.svg#gh-dark-mode-only)

| Run 档案 | 活动及证据边界 |
|---|---|
| [Run001](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/runs/Run001/README.md) | AgentHub 基础设施与 mock 测试，证据限定为软件验证。 |
| [Run002](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/runs/Run002/README.md) | 角色间复核既有文档，未新增求解。 |
| [Run003](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/runs/Run003/README.md) | 核查教师模型、输入及数值证据，包括实际接受的增量。 |
| [Run004](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/runs/Run004/README.md) | 分别干预最大与初始增量，幅值仍敏感。 |
| [Run005](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/runs/Run005/README.md) | 机制筛选、分层留出与简单竞争基线。 |
| [Run006](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/runs/Run006/README.md) | N40 pilot 工况下的时间反序与空间镜像。 |
| [Run007](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/runs/Run007/README.md) | 回读局部方向塑性状态更新及空间抵消。 |
| [Run008](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/runs/Run008/README.md) | 共同前缀局部交换、冻结符号标记与不利终态。 |
| [Run009](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/runs/Run009/README.md) | 背景校准、受限揭示与逐例状态到形貌比较。 |
| [Run010](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/runs/Run010/README.md) | 复用既有历史核查四元差分，分解 42 区域及 81 个已保存的模拟端点。 |

11 月 1 日的工作流复盘和 11 月 11 日的科研交接属于后续文档记录，已发布的正式科研 Run 截至 Run010。 [研究历史](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/docs/RESEARCH_HISTORY.md)

<a name="contributions"></a>

## 五个阶段留下了什么，又怎样复查

| 研究中作出的决定 | 可以复查的工作 |
|---|---|
| 先让策略的一步动作具有明确的工程含义。 | 从单元格、整条带到分段条带，动作、合法选择和热记忆共同决定策略能够学到什么。奖励分项说明了为什么覆盖可以主导回报，而高分回合仍会局部重热。 [环境](#environment) · [奖励修订](#reward) |
| 将求解预算用在会影响下一步判断的对照上。 | 双层架构先廉价筛选，再把选中的完整排列绑定到一次 Abaqus 结果。N32 标签核查将位移排名修订为 pure U2，同时保留 PEEQ 与 SurfaceT 的工程含义。 [搜索预算](#bilevel) · [标签生产](#teacher) · [N32 排名](#search) |
| 换一个 N，重新检验算法是否值得消耗教师预算。 | 工程规则提供可重复对照，surrogate 筛选完整排列，GNN 回归奖励，模仿模型选择下一轨，PPO 生成候选并送教师求值。四种原生 N 的数据和 PPO 附录保留了代理辅助搜索的最佳纪录与未被刷新的结果。 [Variable-N 对照](#learning) |
| 用失败决定下一步该检验哪个模型问题。 | 单滴完成和多滴四臂失败明确了材料激活路线的边界。对仍能求解的教师模型，成对支承对照和时间增量干预暴露了响应的敏感性。 [求解诊断与输入复核](#fea) |
| 把排列间的差异变成可检验的场量对照。 | 从反序、镜像与局部交换，逐步得到使用终态 PE11 的分背景弯曲关系，继而检验非加和性。AgentHub 保留了谁提出问题、谁执行和复核，以及哪些求解由人授权。 [场量关系](#model) · [双交换](#history) · [科研分工](#agents) |

重访最初的学习问题，可从条带环境、训练快照和奖励分项表入手，在相同掩码和热代理设置下比较策略。检查固定 N 的工程结论，要按案例编号回到修正的位移表，保留 ROI、单位和工程对照。检查可变 N 的策略结论，则用排列与 N 对应原生池或 PPO 池，以最终教师量为准并识别重复排列。沿这条路径，可以分别回答路径是否合法、预测回报是否高、实际位移是否低。 [策略对照与训练快照](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/training_results_stripe.md) · [奖励分项表](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/assets/models/diagnostics_reward_terms_contribution_summary.csv) · [冻结结果表](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/426d75547c6cd3e5550e2d9d7511c6e9f7bd8854/docs/stage2/STAGE2_KEY_RESULTS_TABLE.csv) · [Stage W 排名](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/stage3_ppo_final_pool_320_analysis/scripts/stageW_final_ppo_pool_320_analysis.py)

机制研究可从同一 N40 背景的一条基线与一条扰动排列出发，经冻结协议、终态场、积分权和底边观测追到该例残差。Run010 进一步在每个四元组内复用四条相关路径，沿共同保存端点研究两次局部改动的交互。由此可分别准备论文的方法、结果和讨论：候选如何取得物理标签，优化在哪些工况有效或失败，以及场量解释还需哪些实物与跨工况检验。 [Stage 5 复算](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/docs/REPRODUCIBILITY.md) · [方法与证据边界](docs/METHOD_LINEAGE.md)

<a name="evidence"></a>

## 科研证据、访问与复算

Stage 5 发布索引含 **395 条证据记录**，其中 **193 条公开投影指向 178 个不同文件**。发布内容索引 **24 项声明**、**94 份不同数值 CSV**、165,450 条历史底边节点观测、32 份终态场数据及原有的 14 组明暗主题图。各数值分母不同：同图两种主题只算一组，许多节点行与端点行复用同一算例。八组四元对照和 27,216 条端点–区域记录也复用前述案例。原始 ODB/CAE 和 Stage 2–4 完整私有资产未收进普通 Git；部分文件具有公开身份与哈希，访问条件另有登记。 [公开清单](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/PUBLIC_EVIDENCE_MANIFEST.csv) · [获取条件](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/docs/DATA_AVAILABILITY.md)

[![科研声明沿 Run、案例及模型身份追溯至场提取、派生数据和解释；外部哈希标识文件身份，实际获取另查清单。](assets/research-portal/light/evidence-chain.svg#gh-light-mode-only)](assets/research-portal/light/evidence-chain.svg#gh-light-mode-only)
[![科研声明沿 Run、案例及模型身份追溯至场提取、派生数据和解释；外部哈希标识文件身份，实际获取另查清单。](assets/research-portal/dark/evidence-chain.svg#gh-dark-mode-only)](assets/research-portal/dark/evidence-chain.svg#gh-dark-mode-only)

**从 Stage 5 冻结版本复算。** 用 Python 3.11 与 NumPy 2.x 读取场；该版本的图使用 Matplotlib 3.10。以下命令读取公开缓存及表格，重算 32 个投影、28 个残差和八组交互，无需求解器或训练作业。分支指南另列图形再生成及验证步骤。 [复算指南](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/docs/REPRODUCIBILITY.md) · [脚本](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/dd891702fc17ad15ac5579857797bfaa71bb4fc5/scripts/reproduce)

~~~sh
git clone --single-branch --branch stage5/agentic-scientific-discovery https://github.com/BrunelXian/RL-LAM-ScanOpt.git stage5-evidence
cd stage5-evidence
git checkout --detach dd891702fc17ad15ac5579857797bfaa71bb4fc5
python scripts/reproduce/recompute.py
~~~

审阅时可由声明进入，沿案例和模型身份追到提取方法，再解读图表。下列链接固定到实际发布版本。

[研究档案](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/README.md) · [声明矩阵](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/evidence/claim-evidence-matrix.csv) · [声明溯源](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/evidence/claim-trace.csv) · [完整证据索引](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/evidence/evidence-manifest.csv) · [数据及字段字典](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/README.md) · [冻结协议](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/dd891702fc17ad15ac5579857797bfaa71bb4fc5/evidence/frozen-protocols) · [门户图源](docs/RESEARCH_INDEX.md#figures)

<a name="navigation"></a>

## 仓库导航、论文与引用

| 正式分支 | 研究范围 | 固定引用或历史入口 |
|---|---|---|
| [main](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/main) | 双语门户、历史代码与早期原型 | [原 main 首页](docs/history/LEGACY_MAIN_README.md) |
| [stage2/fixed-n-optimisation](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/stage2/fixed-n-optimisation) | 固定 N32 排列优化 | [426d755](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/426d75547c6cd3e5550e2d9d7511c6e9f7bd8854) |
| [stage3/variable-n-optimisation-and-rl](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/stage3/variable-n-optimisation-and-rl) | 原生教师、代理辅助与强化学习 | [be3476d](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a) |
| [stage4/physical-modelling-and-diagnostics](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/stage4/physical-modelling-and-diagnostics) | 材料激活及失败诊断 | [91ef518](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/91ef518086cdbea3864b6653285f52b98dcd2d25) |
| [stage5/agentic-scientific-discovery](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/stage5/agentic-scientific-discovery) | 机制、状态关系与历史依赖 | [dd89170](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/dd891702fc17ad15ac5579857797bfaa71bb4fc5) |

论文正在准备中。引用具体结果时请记录仓库、阶段提交、Run/案例与数据文件。科学贡献是特定工况下的状态–形貌关系及过程交互；方法论贡献是以冻结协议、独立角色和负面结果使推理过程可审查。论文题名、作者、期刊及 DOI 以未来确认的发表记录为准。 [论文状态](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/docs/PUBLICATION_STATUS.md)

<a name="experiments"></a>

## 实物验证与后续研究

当前尚无实物测量验证这些数值结果。下一步的问题是工程基线、优化路径与时间反序能否复现所见差异，以及在实测工况下，匹配的局部交换和双交换能否保留变化方向。需记录实际热历史、夹持状态和释放时刻；测量冷却后边缘全轮廓，并以同一端点弦线计算投影及形状残差。方向残余应力测量应同时记录位置与深度。单靠形貌无法反演 4,032 个原生积分点的塑性应变；检验场关系需要在可测量量与应变场之间建立独立联系，并量化材料与支承不确定性。改变功率、冷却、厚度及支承可检验更广的适用域。正式实验设计和样本数仍待确定。 [实验记录及状态](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/experiments/README.md)
