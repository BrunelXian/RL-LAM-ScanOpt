# RL-LAM-ScanOpt

**激光增材制造的扫描顺序研究：从强化学习路径规划，到终冷变形机制的定量解释**

[English](README.md) · [简体中文](README.zh-CN.md) · [科研索引](docs/RESEARCH_INDEX.md) · [方法与来源登记](docs/METHOD_LINEAGE.md)

激光增材制造中，即便几何形状、工艺参数与能量输入完全不变，仅仅调整激光访问各条轨道的先后次序，工件冷却后的翘曲和残余应力也会发生显著变化。**RL-LAM-ScanOpt** 记录了一项跨越五个阶段的系统研究：从最初的强化学习扫描环境出发，建立有限元教师驱动的双层优化架构，逐步拓展到可变轨道数学习与物理建模诊断，最终借助多智能体协作，定量揭示了扫描历史如何通过方向塑性应变场决定终冷形貌。

<a name="findings"></a>

## 六项核心研究发现

### 第一部分 · 工程智能

#### 1. 让强化学习负责探索，让有限元决定哪些策略真正有效

在激光增材制造中，单次热机械有限元分析（FEA）必须完整模拟每一条轨道的加热与冷却直至终冷，计算成本极高，根本无法直接放进强化学习的每一步交互中。为此，项目设计了双层 FEA 教师架构：内层由策略网络、工程规则与代理模型以极低成本探索庞大的排列空间，提出有潜力的完整扫描序列；外层仅对精选批次调用 Abaqus 求解到终冷，把真实的位移、塑性应变和残余拉应力反馈给下一轮筛选与训练。在可变轨道数阶段，同一轨道数内的有限元排名进一步转化为代理奖励，使 PPO 能够在完整序列结束后获得贴近物理目标的终端反馈。这套分工打通了从固定 N32 到 12、16、24、40 轨原生模型的跨规模研究。 [由教师指标构造奖励](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/stage3_ppo_rl_lam_fea_addendum_v01/src/surrogate_reward_targets.py) · [双层搜索如何工作](#bilevel)

#### 2. 好的扫描顺序，不一定符合工程师的第一直觉

从模仿既有工程规则，到结合有限元教师反馈开展学习辅助搜索，算法逐渐找到了传统经验难以直接写出的扫描组合。在固定 32 轨（N32）研究中，表现最好的候选序列 `RLU2M_A28_V01` 延续了奇偶分组的分散思路，却在组内走出了非直观的局部折返（23 → 29 → 27 → 25 → 31）。经 Abaqus 终冷求解，它在参考区域内的竖向位移极差降至 **47.09 µm**，不到最强工程基线——奇偶交错（**99.72 µm**）的一半。这两个结果分别来自 234 条 GNN/RL 家族候选序列与 9 条工程规则对照的实测有限元最优值，展示了数据与物理耦合搜索在组合优化空间中的发掘潜力。 [固定 N 的教师对照](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/426d75547c6cd3e5550e2d9d7511c6e9f7bd8854/docs/stage2/STAGE2_KEY_RESULTS_TABLE.csv) · [归档的 N32 排列](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_run_78_final_evidence_freeze_package/FROZEN_stage3_combined552_plus_N32_teacher_dataset.csv)

#### 3. 当一次假说被数值结果推翻，智能体开始寻找更好的解释

在多智能体科研框架 AgentHub 中，不同角色承担了清晰的科学分工：Mechanism 负责提出假说与分析机制，CAE 负责构建受控的扫描改动算例，ODB 独立提取并检验场数据，人类研究者则掌控研究方向、计算预算与求解授权。这种协作在 Run008 到 Run009 的转折中展现了真正的科研价值：当三次局部轨道交换的首个变化事件都按预期推动应变投影向负方向移动，但最终弯曲幅度反而全部增大时，智能体没有停留在原假说上，而是据此调整了核心问题——在四种截然不同的背景扫描模式下，能否直接通过*终态*塑性应变场来定量解释最终弯曲？由此直接引出了 Stage 5 最核心的场–形貌关系。 [改变研究方向的观察与反例](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/agentic-research/HYPOTHESIS_REVISION.md)

### 第二部分 · 激光增材制造科学发现

#### 4. 优化扫描顺序，可以同时抑制变形与残余拉应力

扫描次序决定了工件上每个区域在什么热状态与约束条件下再次受热，从而同时牵动终冷翘曲和残余应力分布。在 N40 逐行扫描基线上，仅仅交换两对轨道（`G2_B0 → G2_C12`），终冷后的全域竖向位移极差就从 **1,446.41 µm 降至 1,283.15 µm**，底边轴向残余拉应力（S11）正峰值同步从 **6.23 MPa 降至 2.93 MPa**。在覆盖四种典型背景的 28 条受控变体中，有 10 条相对各自基线实现了“三降”——全域位移极差、底边拉应力正峰值与底边拉应力积分同时下降，说明扫描规划具备多目标协同改善的物理空间。 [同背景工程指标逐例对照](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run010/all32_engineering_tradeoffs.csv)

#### 5. 宏观上分散热输入，局部保持扫描连续性

面对变形控制，传统做法往往走向两个极端：逐行扫描让热量持续沿邻轨堆积，随机扫描把热时机交给运气，而一味拉大跳距又只顾及空间分离。研究从算法设计与大样本统计中逐步凝练出一种双尺度扫描思路——**宏观上将热输入分散到整个工件以抑制整体热积累，局部上则有意识地调控邻轨的连续性与成组时机**。兼顾空间分散度与近期受热邻轨的 Method C，在六组相同掩码对照中五次优于逐行扫描；对 1,228 个历史算例的系统分析也揭示，宏观分散与局部成组在部分轨道数下存在明显交互，单纯拉大跳距并不能稳定带来低变形。这一思想为更通用的工艺规划提供了值得深挖的物理切入点。 [双尺度假说检验](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/mechanism_phenomenology_autonomous_v01/hypothesis_decision_table.csv) · [Method C 对照](#search)

#### 6. 为什么仅仅改变扫描顺序，就能改写最终弯曲的方向和幅值？

在 N40 参考算例中，将同一条扫描序列严格按时间反序执行，终冷后的有符号弯曲就从 **+147.81 µm 骤降至 +12.04 µm**，而左右空间镜像在报告精度内完全保留了这两个数值。这说明决定形貌的关键藏在有向的热–力演化历史中。项目从终态轴向塑性应变场 `PE11` 出发，按纵向梁核与厚度方向力臂进行空间加权，构建了力学投影量 `C11`。在四种背景各锚定一条已知有限元基线后，`C11` 的变化在全部 **28/28 个扰动案例**中准确命中弯曲变化的方向，由场量推算弯曲的平均绝对误差仅为 **3.36 µm**。进一步的双交换对照还揭示了显著的非加和性与时空抵消：局部改动的效应不仅依赖此前留下的热–塑状态，还会在不同区域和扫描历程中发生大幅度相互抵消。 [逐例场量与弯曲残差](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run009/s5_relation_residuals.csv) · [双交换交互对照](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run010/all8_interaction_summary.csv)

[![四个 N40 背景的 28 个变体；弯曲变化量与 C11 变化量接近单位斜率参照线。正负变化均计入方向一致性。](assets/research-portal/light/delta-scatter.svg#gh-light-mode-only)](assets/research-portal/light/delta-scatter.svg#gh-light-mode-only)
[![四个 N40 背景的 28 个变体；弯曲变化量与 C11 变化量接近单位斜率参照线。正负变化均计入方向一致性。](assets/research-portal/dark/delta-scatter.svg#gh-dark-mode-only)](assets/research-portal/dark/delta-scatter.svg#gh-dark-mode-only)

<a name="evolution"></a>

## 五个阶段的研究演进

这项研究沿着一条清晰的提问主线逐步推进：最初我们在轻量级热代理环境中探索强化学习能否学会避热扫描；当诊断发现代理高分并不代表真实低变形时，研究转向以 Abaqus 有限元为物理教师的固定 N 优化；随后我们将模型推广到多组原生轨道数，系统检验代理搜索、图模型与 PPO 的边界；为了弄清教师模型本身的物理极限，Stage 4 深入排查了材料激活与数值稳定性；最终在 Stage 5，研究从“寻找好序列”进一步走向“解释为什么好”，借助受控扰动与多智能体协作建立了从塑性应变场到终冷弯曲的定量联系。

[![两条研究线：从热代理到基于场的机制研究，从常规搜索到人类授权求解与多角色假说审查。](assets/research-portal/light/research-evolution.svg#gh-light-mode-only)](assets/research-portal/light/research-evolution.svg#gh-light-mode-only)
[![两条研究线：从热代理到基于场的机制研究，从常规搜索到人类授权求解与多角色假说审查。](assets/research-portal/dark/research-evolution.svg#gh-dark-mode-only)](assets/research-portal/dark/research-evolution.svg#gh-dark-mode-only)

| 阶段与入口 | 核心科学问题与关键转折 | 主要研究方法 |
|---|---|---|
| [Stage 1 · 早期探索](docs/history/LEGACY_MAIN_README.md) | 轻量热记忆环境让强化学习快速跑通路径搜索；奖励拆解揭示覆盖奖励占绝对主导，推动研究转向廉价搜索与 FEA 教师分工。 | 条带环境、工程规则对照与早期 MaskablePPO 原型。 |
| [Stage 2 · 固定 N 优化](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/stage2/fixed-n-optimisation) | 哪些 32 轨序列能在真实热机械有限元下显著降低变形？强基线奇偶交错、标签修订与跨掩码测试重塑了评价标准。 | 工程规则、Method C、代理筛选、GNN/RL 提案与 ODB 自动提取。 |
| [Stage 3 · 可变 N 与强化学习](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/stage3/variable-n-optimisation-and-rl) | 当轨道数与试件尺寸一起变化，搜索与策略生成如何跨规模工作？分 N 主动学习确立了强纪录，PPO 完成了从策略生成到有限元评估的端到端验证。 | 主动学习、线图 GNN、下一轨模仿、动作掩码与终端代理奖励 PPO。 |
| [Stage 4 · 物理建模与诊断](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/stage4/physical-modelling-and-diagnostics) | 能否将预分区加热升级为真实材料沉积激活？完整 32 滴激活在求解器中受阻，支承边界与时间分辨率随之成为独立课题。 | 单滴算例、四臂求解器干预与 N24 成对支承对照。 |
| [Stage 5 · 机制发现与智能体科研](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/stage5/agentic-scientific-discovery) | 扫描历史如何通过方向塑性应变场决定终冷弯曲？反序、镜像与双交换揭示了 C11–弯曲定量关系及显著的时空抵消。 | 历史数据库分析、受控场量对照与 AgentHub 多角色协同研究。 |

[核心发现](#findings) · [研究问题](#question) · [研究演变](#evolution) · [RL 环境](#environment) · [奖励诊断](#reward) · [双层架构](#bilevel) · [教师标签生产](#teacher) · [固定 N](#search) · [可变 N 与 PPO](#learning) · [模型可靠性](#fea) · [机制研究](#discoveries) · [公式与残差](#model) · [历史依赖](#history) · [工程指标](#trade) · [科研协作](#agents) · [贡献与复现](#contributions) · [数据](#evidence) · [引用](#navigation) · [实验方向](#experiments)

<a name="question"></a>

## 研究背景与科学问题

激光按某种次序依次扫过一组既定轨道，每条轨道只扫一次。让控制器学会“把所有轨道完整扫完”并不困难，真正棘手的是：**能否让它选出一条冷却后变形更小、残余拉应力更低的顺序？**

项目正是从这一工程问题起步的。早期我们为策略网络设计了一张轻量级热记忆图，每执行一步就给出即时奖励。然而实验很快暴露出一个反常现象：不少合法且拿到高分的策略，依然会把热量聚集在局部区域。这促使我们跳出“只调算法”的思路，开始重新审视评价器本身的物理意义。

随着研究深入，整个项目凝聚为两个紧密相连的科学问题：

- **优化层面：在阶乘级的排列空间里，哪些扫描顺序值得消耗一次昂贵的有限元求解？** 我们先后在固定 32 轨以及 12、16、24、40 轨原生模型上，系统评估了工程规则、监督代理评分器、图网络、模仿学习与强化学习策略。
- **机制层面：当工件彻底冷却下来，扫描历史究竟在材料内部留下了什么？** 在厘清材料激活与数值步长对模型的影响后，我们借助时间反序、空间镜像与局部交换等受控数值实验，把终态轴向塑性应变场 `PE11` 与有符号弯曲定量联系了起来。目前全套结论均建立在热机械有限元模拟之上，实物加工与测试已规划为下一阶段工作。

固定轨道位置、材料属性、几何尺寸、力学支承与热载时序后，唯一的设计变量就是各条轨道受热的排列顺序 $\pi$ 。可行解的规模随轨道数 $N$ 呈阶乘爆炸：

$$
\pi=(a_1,\ldots,a_N),\qquad \lbrace a_1,\ldots,a_N\rbrace=\lbrace 0,\ldots,N-1\rbrace,\qquad |\Omega_N|=N!,\qquad 32!\simeq2.63\times10^{35}.
$$

围绕这一组合优化与物理机制交织的问题，全项目重点回答三个层次的追问：

1. 哪些工程规则或学习方法，能够在热机械有限元教师模型下稳定产出低变形扫描序列？
2. 路径特征能否保留下一条轨道受热前工件的局部预热、约束与塑性状态？时间反序与空间镜像恰好把“感知时间箭头”的物理量与无向几何统计区分开来。
3. 在同一数值背景下，有符号塑性应变场的空间加权能否定量解释弯曲变化的方向与幅值？两次局部改动叠加时又会产生怎样的非加和交互？

[![示意图：同一组轨道以不同顺序受热，FEA 教师标签反馈到代理筛选过程。](assets/research-portal/light/order-and-teacher.svg#gh-light-mode-only)](assets/research-portal/light/order-and-teacher.svg#gh-light-mode-only)
[![示意图：同一组轨道以不同顺序受热，FEA 教师标签反馈到代理筛选过程。](assets/research-portal/dark/order-and-teacher.svg#gh-dark-mode-only)](assets/research-portal/dark/order-and-teacher.svg#gh-dark-mode-only)

*示意图：改变访问次序会改变各区域的局部预热状态、后续屈服条件与应力重分布，温度、应力和塑性应变的历史彼此耦合演化。* [有限元假设](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/FEA_METHODS.md)

<a name="environment"></a>

## 最初的 RL 问题：一步该让策略决定什么？

将扫描规划建模为强化学习问题，核心动机很直接：激光每扫完一笔，都会改变工件此后的热状态，从而影响下一笔的决策环境。最初的原型构建在一个受限沉积区域内，把 TWI 字形目标降采样到 64 × 64 网格上，向策略输入目标掩码、已扫描掩码和归一化热记忆图三个通道。即便已扫描的单元集合完全相同，访问顺序的差异也会在第三通道中留下截然不同的热分布。 [最初研究计划](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/PROJECT_PLAN.md) · [早期实现记录](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/WORK_SUMMARY.md) · [条带环境](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/rl/env_scan.py)

在动作空间设计上，最开始按单个网格点决策的粒度过细，与激光实际“一笔扫过一条轨道”的工艺形态脱节。于是我们将同一竖线上连续的目标网格合并为“条带”（stripe）：策略每一步只需选择一条尚未访问的条带，环境随即沿该条带按固定顺序逐格注入高斯热斑，与 3 × 3 邻域做混合（混合系数 0.08）并按 0.96 的保留系数衰减，整条完成后再返回一次标量奖励。这里的网格数值刻画的是计算层面的热记忆衰减过程，用于低成本原型探索。 [条带环境](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/rl/env_scan.py) · [热代理更新](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/core/thermal.py)

配合动作掩码（仅开放合法且未访问的条带；完成全覆盖、用尽合法条带、累计 5 次非法选择或达到 2 倍条带数的步数上限时结束回合），我们用卷积策略的 MaskablePPO 完成了 1,792 个回合的训练。评估中所有对照策略都能顺利完成 100% 覆盖，但热代理峰值却露出了端倪：逐行扫描为 0.555，随机策略为 0.292，冷区优先贪心为 0.326，而训练后的 PPO 反而高达 0.512。**能把图扫完，远远不等于学会了避热规划。** [训练入口](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/rl/train_maskable_ppo.py) · [策略对照与训练快照](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/training_results_stripe.md)

[![示意目标、已访问和热记忆三个通道，旁列条带合法性条件。](assets/research-methods/light/environment.svg#gh-light-mode-only)](assets/research-methods/light/environment.svg#gh-light-mode-only)
[![示意目标、已访问和热记忆三个通道，旁列条带合法性条件。](assets/research-methods/dark/environment.svg#gh-dark-mode-only)](assets/research-methods/dark/environment.svg#gh-dark-mode-only)

<a name="reward"></a>

## 拆解奖励函数：早期策略究竟学到了什么？

为什么 PPO 在热峰值上反而输给了随机和贪心？为了找出症结，我们回溯并拆解了奖励函数。上述 1,792 回合的条带快照使用的是初版综合奖励（按累计覆盖率加 1.0，扣除整图热方差 0.5 与峰值 0.1，并以倒数项奖励较小的局部温差 0.25 与较弱的热点聚集 0.2，非法动作扣 100 分）。随后我们将奖励改造为可逐项审计的分项结构（Stage A）：合法动作的新增覆盖与最终完成单独计分，热峰值、热方差、局部再热与空移代价各自独立记录；非法动作走独立分支扣 5 分（预留的支撑风险槽位在该版中权重为零）。 [条带快照的奖励代码](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/79a2dc270d9b7339ece29355239d89b350959b81/rl/env_scan.py) · [分项奖励首次实现](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/080550238dee388647cc734369ad087e085cf309/core/reward.py) · [奖励实现](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/core/reward.py) · [奖励分项表](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/assets/models/diagnostics_reward_terms_contribution_summary.csv)

| 奖励分项 | 默认权重 | 合法动作下读取的物理/代理量 |
|---|---:|---|
| 覆盖 / 完成 | +1 / +8 | 本步覆盖了新网格 / 最终实现全覆盖 |
| 热峰值 / 方差 | −0.8 / −1.0 | 动作后目标区域热图的最大值与方差 |
| 局部再热 | −1.2 | 代表格周围有效窗口中动作前的平均热量 |
| 移动代价 | −0.3 | 相邻两次动作中心距离除以网格对角线长度 |

分项统计一针见血地解释了问题所在：在 20 条掩码随机轨迹（种子 100–119）中，**覆盖与完成奖励占到了绝对回报总量的 68.7%**，热惩罚仅占 25.1%，移动占 6.2%。更关键的是，平均包含 15.89 个网格（范围 4–24 格）的单条带动作，在单独执行时都会把热峰值推高约 0.4803，而不同候选条带之间的标准差仅有 **0.0001**——峰值项几乎没有提供选轨区分度。结果，PPO 在早期窗口里的相邻扫描率高达 0.944（随机为 0.059，距离感知规则为 0.000）：它学会了一种稳定、省移动的局部顺扫习惯，却错过了真正的热分散。 [奖励诊断](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/assets/models/diagnostics_reward_signal_summary.txt) · [孤立条带试验](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/assets/models/diagnostics_stripe_action_impact_summary.txt) · [局部聚集诊断](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/assets/models/diagnostics_policy_clustering_summary.txt)

我们随即尝试了三条修复路径，并诚实地记录了它们的边界：

- **重标定权重**：将局部再热权重提高到 1.44、移动权重调至 0.45 后，距离感知规则相对随机策略的回报优势从 75.743 拉大到 102.647。 [权重标定](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/assets/models/reward_calibration_interpretation.txt)
- **切细动作粒度**：尝试把条带切成六段，或让动作同时决定条带、起点与长度，甚至引入方向原语（directional primitive）。结果固定六段 PPO 虽然完整覆盖且零非法动作，但总回报相对随机仅提升 +0.6%；方向原语把平均受影响格数从 2.67 降到 1.91，热惩罚占比却从 0.261 进一步滑落到 0.227。缩小动作尺寸并没有挽回微弱的热区分信号。 [分段动作对照](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/assets/models/variable_segment_diagnostics_summary.txt) · [六段动作策略评价](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/assets/models/ppo_smoke_segment6_verdict.txt) · [方向动作对照](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/assets/models/directional_primitive_action_verdict.txt)
- **前瞻选择器诊断（4 月 22 日记录）**：在继续投入训练前，我们检验了一个 11 通道结构（3 张状态图、4 张候选预览图、4 张评分图）是否真的能分出“下一步谁更好”。同期记录显示，预览最低分与全局最冷选择的一致率仅为 0.525，平均分差 0.0292（第十百分位为 0）；即便将候选前缀完整推演至终局，第一、二名的中位分差也从前段的 0.751 迅速萎缩到中段 0.215、后段 0.036（全程中位 0.214，跨重启成对排序一致率 0.556）。基于这组清晰的诊断，团队果断暂停了纯热代理下的选择器训练。 [4 月 22 日诊断记录](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/TODAY_SUMMARY_2026-04-22.md)

这一系列实验带来了一个决定性的认知转折：**在无物理标定的热代理上反复微调权重，充其量是在拉大启发式规则之间的分数差，却回答不了真正重要的工程问题——冷却之后的金属工件到底平不平？**

[![20 条掩码随机轨迹中绝对奖励的覆盖与完成、热、移动占比分别为 68.7%、25.1%、6.2%，下栏标明后期终端奖励。](assets/research-methods/light/reward.svg#gh-light-mode-only)](assets/research-methods/light/reward.svg#gh-light-mode-only)
[![20 条掩码随机轨迹中绝对奖励的覆盖与完成、热、移动占比分别为 68.7%、25.1%、6.2%，下栏标明后期终端奖励。](assets/research-methods/dark/reward.svg#gh-dark-mode-only)](assets/research-methods/dark/reward.svg#gh-dark-mode-only)

<a name="bilevel"></a>

## 双层架构：把有限元预算花在刀刃上

热代理每秒可以运行成千上万步状态转移，而一次 Abaqus 热机械耦合分析必须从头算完整个加热与冷却周期。双层架构的核心思想，就是让二者各司其职：我们通过 LDED 适配器以“完整排列 + 几何与工艺元数据”作为两层接口。在首个 N32 适配器协议中，工作面为 100 × 40 mm，扫描覆盖区为 96 × 36 mm，轨距 3 mm、单轨长 36 mm，按 10 mm/s 名义扫速换算每轨耗时 3.6 s（后文 N40 教师模型则对应独立的二维试条几何与热载时序）。 [适配器协议](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/docs/lded_fea_teacher_pipeline.md)

为了用最少的有限元预算看清热代理在哪些地方靠得住、在哪些地方会失效，首批导出的 **46 条 N32 序列**采用分层抽样设计：7 条工程锚点、10 条代理高分、5 条代理低分、8 条代理难分高下的模糊样本、8 条多样随机排列与 8 条局部扰动排列。值得注意的是，这 46 条序列在旧热代理上的峰值全都饱和在 1.0，终态方差也几乎相同（约 0.054540）——恰恰是这些锚点与模糊样本，为物理教师揭露廉价排序的盲区提供了精准的探针。外层 Abaqus 算完并提取出真实的位移、塑性与应力后，再反向校准内层的筛选模型，决定下一批算力该投向何处。 [导出样本组成](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/assets/fea_teacher_pool_lded_32track/fea_teacher_pool_summary.txt) · [适配器协议](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/docs/lded_fea_teacher_pipeline.md)

在此基础上，早期的掩码教师奖励设计稿（masked teacher design）勾勒了一种理想形式：回合中扣除移动与近期邻轨的热代价，终局再相对同掩码基线计算归一化位移（该三维构想中记为 U3）、`PEEQ > 0.002` 塑性区域、残余 Mises 应力与预热方差的综合得分。到了实际落地阶段，二维平面应变生产标签明确采用竖向分量 `U2`，而 Stage 3 真正训练的 `MaskablePPO` 更是把合法中间步奖励设为零，让策略纯粹围绕整条序列的终端物理代理排名展开学习。 [掩码奖励设计稿](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/docs/stage2_reward_design_masked_teacher.md)

[![双层架构中内层筛选排列，外层稀疏调用教师，并列出 46 条首批导出的六类抽样。](assets/research-methods/light/bilevel.svg#gh-light-mode-only)](assets/research-methods/light/bilevel.svg#gh-light-mode-only)
[![双层架构中内层筛选排列，外层稀疏调用教师，并列出 46 条首批导出的六类抽样。](assets/research-methods/dark/bilevel.svg#gh-dark-mode-only)](assets/research-methods/dark/bilevel.svg#gh-dark-mode-only)

<a name="teacher"></a>

## 一条扫描序列如何转化为可靠的 Abaqus 物理标签

要把有限元输出当作机器学习的训练标签，四个环节必须严丝合缝：案例身份、几何模型、载荷时序与指标定义。在可变轨道数（Variable-N）原生系列中，每种轨道数都从独立的基准 CAE 模型与脚本出发，按排列次序将对应的物理分区映射到各个加热分析步。当 $N$ 取 12、16、24、40 时，二维试条长度依次为 28、36、52、84 mm（厚度统一为 3 mm），网格规模相应为 336、432、624、1,008 个 CPE4T 耦合单元——因此跨 $N$ 迁移不仅改变了输入维度，也改变了底层物理对象的几何尺度。 [原生案例生成器](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/scripts/stage3/generate_probe60_from_sanity_base_nogui.py) · [模型及支承](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/FEA_METHODS.md)

以记录最完整的 N40 `pilot/RES0` 为例：预分区的 SS316L 平面应变条带采用随温度变化的材料参数；每条选中轨道体加热 0.2 s、轨间冷却 3.4 s，全部扫描结束后再进行 1,200 s 终冷，力学支承与热边界贯穿全程。每次求解都会将排列编号、输入卡、支承集合与作业身份绑定存档；确认完整跑至终冷末帧后，再从 ODB 中按统一定义提取节点 `U2`、塑性应变与残余应力，同时将原始物理量与后续用于排序的派生分数分开保存。 [ODB 评价记录](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/docs/stage3/runs/run_08_variable_n_probe60_odb_teacher_validation/RUN_08_VARIABLE_N_PROBE60_ODB_TEACHER_VALIDATION_REPORT.md) · [模型及支承](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/FEA_METHODS.md) · [模型与可靠性](#fea)

早期的 N32 `multilag` 作业提供了一个很好的工程教训：该作业顺利跑完了全部 32 个扫描步，却在最终冷却刚开始时中止；由于原输入关闭了 restart 写出，既无法从最后一步续算，也拿不到所需的终冷位移标签。随后修订的输入卡加入了 10 s 的冷却过渡步并通过了 datacheck 启动运行，而只有真正拿到完整的终冷末帧，一条序列才能进入物理排名。 [原作业与重启记录](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/eca63f11c88a533d61e50b40e8da400d90fe5e40/docs/abaqus_teacher_production_run_notes.md)

[![以示意排列 (2,0,1) 展示轨道到加热事件的映射，以及求解完成、终态帧身份和字段提取的检查流程。](assets/research-methods/light/teacher.svg#gh-light-mode-only)](assets/research-methods/light/teacher.svg#gh-light-mode-only)
[![以示意排列 (2,0,1) 展示轨道到加热事件的映射，以及求解完成、终态帧身份和字段提取的检查流程。](assets/research-methods/dark/teacher.svg#gh-dark-mode-only)](assets/research-methods/dark/teacher.svg#gh-dark-mode-only)

<a name="search"></a>

## 固定 N（N32）：找准物理排序目标，发现非直观低变形序列

### 工程规则、图模型与关键的标签修正

在固定 32 轨的同一物理模型上，不同算法与经典工程策略得以展开正面交锋。经典基线涵盖了逐行扫描（raster）、奇偶交错（odd–even）、中心向外（center-out）、边缘向内（edge-in）以及贪心最大最小间距（greedy maximin）；我们同时构造了启发式策略 Method C，在每一步综合空间间隔、近期受热邻轨与全局分散度为剩余合法轨道打分。对比不仅在完整 32 轨上进行，也在完全一致的活动掩码下配对展开（直接裁切既有排列与在剩余轨道上重新运行规则会给出不同结果）。 [Stage 2 归档总结](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/426d75547c6cd3e5550e2d9d7511c6e9f7bd8854/docs/stage2/STAGE2_FINAL_SUMMARY.md) · [关键结果表](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/426d75547c6cd3e5550e2d9d7511c6e9f7bd8854/docs/stage2/STAGE2_KEY_RESULTS_TABLE.csv)

这一阶段最深刻的体会，是**评价目标的定义直接决定优化器会把算力带向哪里**：

- 仅仅在终态目标中加入预热检查点，同一批 48 条序列的榜首就会从 `mc_extra_001` 换成 `mc_extra_016`，Method C 在前十中的席位也从 10 条变为 9 条。
- 在学习方法上，我们分别探索了面向完整序列筛选的成对排序 / 图回归（如 Run44 中以均方误差回归教师指标的均值池化 GCN、GraphSAGE，以及学习候选优劣 logits 的成对 GraphSAGE）和面向逐步决策的模仿学习（由专家前缀预测下一轨，但策略自主生成时早期偏差会级联放大）。
- 当 Run32 的 20 条入选序列在代理分与教师内部分之间的 Spearman 相关骤降至 **0.0301** 时，我们没有盲目加大数据量，而是回头检查了标签提取代码。Run59a 揪出了真正的原因：早期位移分数混入了位移模量，导致旧 `predicted-U` 与纯净竖向位移 `pure U2` 的 Spearman 相关竟然是 **−0.4121**！修正标签并重训后，历史验证相关性立刻跃升至 **0.9286**。正是在这次关键修正之后的候选生成与教师评价中，Run63 的 `RLU2M_A28_V01` 跑出了 **47.092337 µm** 的突破性纪录。 [归档实现与案例来源](docs/METHOD_LINEAGE.md) · [Stage 2 归档总结](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/426d75547c6cd3e5550e2d9d7511c6e9f7bd8854/docs/stage2/STAGE2_FINAL_SUMMARY.md) · [关键结果表](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/426d75547c6cd3e5550e2d9d7511c6e9f7bd8854/docs/stage2/STAGE2_KEY_RESULTS_TABLE.csv)

### N32 教师评价标准与核心结果

修正后的 Stage 2 评价体系以 **pure U2**（参考区域 $x\geq 0.004$ m 内终冷节点竖向位移 U2 的极差）为核心目标，以 `PEEQ` 的 P99 分位作为塑性护栏，并辅以无量纲的顶带拉伸主应力指标 `SurfaceT`（由归一化分位数与超限占比构成）。

| N32 扫描策略 / 候选 | FEA 终态 pure U2（µm） |
|---|---:|
| 逐行扫描（Raster, left → right） | 985.8571 |
| 奇偶交错（Odd–even interlaced） | 99.7175 |
| 中心向外（Center-out） | 1135.5641 |
| 边缘向内（Edge-in） | 1011.5247 |
| 贪心最大最小间距（Greedy maximin） | 148.75257 |
| **RLU2M_A28_V01** | **47.092337** |

几个清晰的工程结论由此浮现：首先，**奇偶交错本身就是极强的工程基线**（99.72 µm，比逐行扫描降低近一个数量级）；在六组相同掩码对照中，Method C 五次击败逐行扫描，但尚未超越最强确定性基线。其次，在完整 32 轨的实测数据中，**234 条 GNN/RL 家族候选与 9 条工程基线**均拥有可比标签，`RLU2M_A28_V01` 的 47.09 µm 相对奇偶交错进一步降低了 **52.8%**（两者评价池规模不同，展示的是更广搜索预算下可触及的物理低谷）。最后，将完整 32 轨的位移护栏（78.362 µm）直接照搬到 40 个掩码裁剪工况时，尽管 PEEQ 护栏通过了 28/40，位移护栏却通过 0/40（联合通过 0/40）——这清楚地说明，工程阈值必须与活动几何域同步标定。 [关键定量记录](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/426d75547c6cd3e5550e2d9d7511c6e9f7bd8854/docs/stage2/STAGE2_KEY_RESULTS_TABLE.csv) · [逐排列 N32 历史数据](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_run_78_final_evidence_freeze_package/FROZEN_stage3_combined552_plus_N32_teacher_dataset.csv)

[![N32 修正指标下各策略终态位移极差；odd–even 是强工程对照，各家族评价预算不同。](assets/research-portal/light/fixed-n-comparison.svg#gh-light-mode-only)](assets/research-portal/light/fixed-n-comparison.svg#gh-light-mode-only)
[![N32 修正指标下各策略终态位移极差；odd–even 是强工程对照，各家族评价预算不同。](assets/research-portal/dark/fixed-n-comparison.svg#gh-dark-mode-only)](assets/research-portal/dark/fixed-n-comparison.svg#gh-dark-mode-only)

<a name="learning"></a>

## 可变 N：从主动学习代理、图模型、模仿学习到 PPO

走出固定 N32 后，问题难度骤增：轨道数 $N$ 和底层物理试件尺寸同时改变。Stage 3 为 N12、N16、N24、N40 分别建立了原生有限元教师，并在 Probe60 中给每种轨道数各分配 15 条初始排列。

我们围绕“如何把有限的 Abaqus 算力用出最高效率”系统比较了四类方法，并用留一 N 交叉验证（检验跨规模排序能力）和 top-k 重合数（检验找回池中头部解的能力）双重视角做评估：

- **主动学习与树模型代理**：监督代理读取完整排列、轨道数 $N$ 及跳距等路径特征，主动学习则将每轮有限元预算平衡分配给高预测分、模型分歧大、结构新颖和标定对照样本。在早期 60 例探针中，基于家族与手工特征的 ExtraTrees 预测复合目标 `target_reward_mean_all`，取得了 **0.76786** 的留一 N 宏平均 Spearman 相关与 **3.75** 的前五平均重合数（随着后续针对这四个 $N$ 的反复迭代校准，该指标逐步转向域内筛选）。 [Probe60 验证](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/docs/stage3/runs/run_11_variable_n_surrogate_reward_model_validation/RUN_11_VARIABLE_N_SURROGATE_REWARD_MODEL_VALIDATION_REPORT.md) · [教师预算分配](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/docs/stage3/runs/run_23_combined108_active_learning_coverage_calibration_design/RUN_23_COMBINED108_ACTIVE_LEARNING_COVERAGE_CALIBRATION_DESIGN_REPORT.md)
- **线图 GNN 完整序列回归**：早期名为“graph pointer”的 Run06b 实为未训练的启发式探针（`training_performed=false`）；真正的模型训练始于 Run26（`combined108` 数据集）。这里的 GNN 用含位置与访问时刻在内的 9 个节点特征编码每条轨道，沿空间相邻线图传递 3 层消息，均值池化后拼接 10 个全局排列特征，以 Adam 与 smooth L1 损失回归标量奖励。它在 `combined108` 上取得 0.8165 的留一 N 宏平均 Spearman（前五重合均值 2.0）；但当数据扩充到 `combined172`（Run29）时，ExtraTrees 达到 **0.8451**，而 GNN 为 **0.7445**。可见在数百条样本的稀缺物理数据下，图结构虽能自然表达拓扑，却未必胜过精心设计的表格式树模型。 [启发式探针](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/src/experiments/run_06b_variable_n_graph_pointer_policy_probe_training.py) · [Run26 训练代码](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/scripts/stage3/run_26_gnn_graph_pointer_policy_candidate_generation.py) · [Run29 比较](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/docs/stage3/runs/run_29_combined172_surrogate_gnn_hybrid_policy_update_and_candidate_generation/RUN_29_COMBINED172_SURROGATE_GNN_HYBRID_POLICY_UPDATE_AND_CANDIDATE_GENERATION_REPORT.md)
- **带掩码的下一轨模仿（PointerPolicy）**：Run26 中沿用“Graph Pointer”归档名的候选生成原型，其实际训练的 `PointerPolicy` 是一个简洁的掩码行为克隆模型——用共享 MLP（10 → 64 → 64 → 1，ReLU 激活）读取各轨道的位置、已访问状态、上一步轨道和步数等 10 维特征逐轨打分（不含图注意力，也不编码完整前缀顺序）。训练共 30 个 epoch，以真实前缀监督下一步交叉熵，并按 `0.25 + 1.75 × 整条排列奖励` 加权；生成时则由模型自主滚动推进。（注：紧随其后的 Run27 64 条教师评价来自先前的 Run23/24 候选清单，而非 Run26 的单步采样。） [Run26 训练代码](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/scripts/stage3/run_26_gnn_graph_pointer_policy_candidate_generation.py) · [Run27 教师评价批次](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/docs/stage3/runs/run_27_shortlist64_odb_teacher_validation/RUN_27_SHORTLIST64_ODB_TEACHER_VALIDATION_REPORT.md)

[![对比基于规则的选轨、整条排列回归、条件前缀模仿和终端奖励策略训练。](assets/research-methods/light/algorithms.svg#gh-light-mode-only)](assets/research-methods/light/algorithms.svg#gh-light-mode-only)
[![对比基于规则的选轨、整条排列回归、条件前缀模仿和终端奖励策略训练。](assets/research-methods/dark/algorithms.svg#gh-dark-mode-only)](assets/research-methods/dark/algorithms.svg#gh-dark-mode-only)

### MaskablePPO 的环境设计与终端代理奖励

为了让强化学习真正跨 $N$ 生成完整扫描序列并接受有限元检验，Stage 3 附录构建了面向排列决策的 `MaskablePPO` 流水线：

- **状态与稀疏终端奖励（v01）**：环境将观测统一填充至 483 维（归一化的 $N$、步数、上一步轨道，40 个已访问标志、40 个合法标志以及 40 个轨道槽各 10 维特征）。动作掩码屏蔽重复与填充槽位，显式非法动作以 −100 终止。所有合法但未完成的中间步奖励均为 **0**；唯有整条序列走完时，才调用监督回归器给出截断后的终端奖励。这就允许在两批 Abaqus 求解之间开展 200,352 步、4,394 个回合的高通量策略训练。一个值得注意的结构细节是：在相同 $N$ 下，合法前缀 `(0, 1, 2)` 与 `(1, 0, 2)` 给策略呈现的观测向量完全相同，而终端评分器仍能看到完整先后顺序——这为未来引入真正编码历史时序的策略网络指明了改进方向。 [排列环境](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/stage3_ppo_rl_lam_fea_addendum_v01/src/ppo_scan_order_env.py) · [终端奖励实现](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/stage3_ppo_rl_lam_fea_addendum_v01/src/ppo_surrogate_env_wrapper.py)
- **多目标排名奖励与版本演进（v01 → v03）**：v01 先将各项教师物理量按同 $N$ 排名转化为越大越好的分数，构造复合目标 `reward_lex_u2_peeq_surfacet`（U2 分 + 0.1 × PEEQ 分 + 0.01 × 拉伸分），并按验证排序相关性选定 `HistGradientBoostingRegressor` 作为代理评价器。随后 v02 针对 N24 和 N40 开展固定 $N$ 专项训练；v03 进一步引入带 top-k 奖励的词典序目标与基于历史百分位的门控惩罚。在完成三批各 32 例有限元求解后，团队从已有策略检查点的 rollouts 中再精选 224 条送算，凑齐 320 例实测 PPO 评估池，最终在 Stage W 中统一按实测 `(U2, PEEQ, SurfaceT)` 升序元组排名。 [v01 排名目标](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/stage3_ppo_rl_lam_fea_addendum_v01/src/surrogate_reward_targets.py) · [回归器选择](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_ppo_rl_lam_fea_addendum_v01/surrogate_reward_model/reports/surrogate_reward_model_selection_audit.json) · [训练记录](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_ppo_rl_lam_fea_addendum_v01/ppo_training/reports/ppo_training_summary.json) · [固定 N 训练](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_ppo_rl_lam_fea_addendum_v02_targeted_N24_N40/ppo_training_v02/v02_ppo_training_summary.json) · [v03 目标与门控](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/stage3_ppo_rl_lam_fea_addendum_v03_lex_primary_N24_N40/scripts/stageP_v03_prepare_teacher_dataset.py) · [扩展批次筛选](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/stage3_ppo_final_expansion_224_to_320/scripts/stageT_select_final_expansion_224_candidates.py) · [Stage W 排名](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/stage3_ppo_final_pool_320_analysis/scripts/stageW_final_ppo_pool_320_analysis.py)

### 872 例原生教师与 PPO 实测对照

在四个原生轨道数上，原生教师统一测量终冷全域节点 `U2` 极差、最大 `PEEQ` 以及全场主应力/分量换算得到的拉伸代理量 `SurfaceT`（以应力单位报告，不设几何表面截断；所有比较严格限定在同一 $N$ 与同一指标定义下，另有 **332 条历史 N32** 沿用 Stage 2 标准单独计数）。Run78 归档了原生 **combined552** 数据集，叠加 PPO 附录的 320 条教师实测后，共计 872 条有限元评价，覆盖 **862 种不同的 `(N, order)` 组合**。

| 轨道数 $N$ | 原生搜索教师样本数 | PPO 教师样本数 | 原生搜索最小 U2（µm） | PPO 最小 U2（µm） |
|---:|---:|---:|---:|---:|
| 12 | 78 | 40 | 22.0100 | 25.1481 |
| 16 | 78 | 40 | 29.2608 | 29.5212 |
| 24 | 190 | 120 | 29.5231 | 94.5350 |
| 40 | 206 | 120 | 45.7793 | 341.3935 |
| **合计** | **552** | **320** | — | — |

实测结果给出了一个坦诚且极具启发性的对比：**在四个轨道数上，成熟的主动学习代理搜索守住了每一项最小 U2 纪录，PPO 刷新 U2 纪录的次数为 0。** 在 320 条 PPO 实测序列中，有 106 条在 `U2`、`PEEQ`、`SurfaceT` 或最终元组排名中至少有一项跻身同 $N$ 原生参考库前 25%（每例仅计一次）；作为参照，按相同预算从 552 条原生库中分层无放回抽样 10,000 次，平均命中的前 25% 条数为 163.106。尤其是在 $N=24$ 和 $N=40$ 上，PPO 生成策略与主动学习代理筛选之间存在显著差距。这一真实结果告诉我们：当物理标签昂贵且序列维度升高时，将强化学习直接架设在静态代理奖励与无序前缀观测之上，效率仍不及聚焦高信息量样本的主动学习搜索；跨边界的 N32 推断与 N64 策略外推则保留为探索性记录。 [Probe60 验证](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_run_11_variable_n_surrogate_reward_model_validation/best_surrogate_configurations.csv) · [原生数据集](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_run_78_final_evidence_freeze_package/FROZEN_stage3_native_combined552_teacher_dataset.csv) · [带池标识的合表](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_ppo_final_pool_320_evidence_freeze/frozen_tables/FROZEN_combined552_plus_PPO_final_pool_320_analysis_dataset.csv) · [PPO 附录与排名协议](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/docs/stage3_ppo_final_pool_320_evidence_freeze/PPO_FINAL_POOL_320_EVIDENCE_FREEZE_REPORT.md) · [抽样统计](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_ppo_final_pool_320_analysis/tables/ppo_final_pool_320_vs_bootstrap_random_reference_global.csv)

[![按轨数显示两类已评价样本量与各自观测的最小 U2；各 N 的原生搜索纪录均得到保留。](assets/research-portal/light/variable-n-pools.svg#gh-light-mode-only)](assets/research-portal/light/variable-n-pools.svg#gh-light-mode-only)
[![按轨数显示两类已评价样本量与各自观测的最小 U2；各 N 的原生搜索纪录均得到保留。](assets/research-portal/dark/variable-n-pools.svg#gh-dark-mode-only)](assets/research-portal/dark/variable-n-pools.svg#gh-dark-mode-only)

<a name="fea"></a>

## 物理建模与数值可靠性：教师模型能走多远？

优化器永远只能发掘其物理教师所表达的力学世界。Stage 2–3 的教师模型通过向预分区基体施加时序体热载来模拟扫描，在走向物理机制解释之前，我们必须直面两个更深层的建模问题：**能否把真实的新增材料沉积（单元激活）引入教师模型？以及当前教师模型的支承条件、热边界与时间步长究竟有多可靠？**

Stage 4 用 Abaqus `ModelChange` 探索了真实材料激活路线：先预热基体，再重激活液滴单元并共同加热冷却。单滴算例顺利跑通，证明局部沉积建模可行；但拓展至完整的 32 滴序列时，不断演化的自由表面、刚度突变与网格畸变触发了严重的收敛难题。四臂受控干预清晰地刻画了这一数值壁垒：

| 试验臂 | 数值干预方案 | 求解中止步 |
|---|---|---:|
| A | 原始模型 | 40 |
| B | 引入 ALE 自适应网格 | 42 |
| C | 启用自动稳定化 | 6 |
| D | ALE + 自动稳定化 | 6 |

ALE 仅把中止点推迟了 2 步，而所试自动稳定化设置反而让求解提前在第 6 步失效。由于完整 32 滴激活路线尚缺稳定的全流程参考解，后续的机制研究务实地回到稳定产出可比场量的预分区教师模型。 [四臂求解记录](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/91ef518086cdbea3864b6653285f52b98dcd2d25/Stage-4/CAE/Reports/N32/numerical_stability/run_005/comparison_table.md)

与此同时，一项针对 N24 的成对支承对照（BC-A 与 BC-C，覆盖 10 条完全相同的排列）带来了令人振奋的力学发现：尽管更换支承使全域 U2 极差放大了 **2.430–5.525 倍**，两者的排序相关性依然高达 **0.96364**；更引人注目的是，底边原始位移极差的排序相关性为 **0.95152**，执行端点弦线对齐、剥离刚体平移与倾斜后，10 条序列的形状排序相关性达到完美的 **1.00000**，代表案例 A10 的底边位移比值也从原始的 8.42880 收敛到 **0.97285**。这说明绝对位移虽然强烈依赖装夹，但扣除刚体运动后的内禀弯曲排序在成对支承下具有高度稳健性。 [N24 成对数据 · S4-006/007](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/N24-BC/s4_n24_boundary_recomputation.csv)

[![十对 N24 底边位移极差在端点弦对齐前后的比值；十个弦法向比值都接近一，适用范围限于该组配对支承。](assets/research-portal/light/boundary-alignment.svg#gh-light-mode-only)](assets/research-portal/light/boundary-alignment.svg#gh-light-mode-only)
[![十对 N24 底边位移极差在端点弦对齐前后的比值；十个弦法向比值都接近一，适用范围限于该组配对支承。](assets/research-portal/dark/boundary-alignment.svg#gh-dark-mode-only)](assets/research-portal/dark/boundary-alignment.svg#gh-dark-mode-only)

[![N40 预分区截面示意：84 × 3 mm，体热载逐区访问，两端支承自由度不同。](assets/research-portal/light/teacher-section.svg#gh-light-mode-only)](assets/research-portal/light/teacher-section.svg#gh-light-mode-only)
[![N40 预分区截面示意：84 × 3 mm，体热载逐区访问，两端支承自由度不同。](assets/research-portal/dark/teacher-section.svg#gh-dark-mode-only)](assets/research-portal/dark/teacher-section.svg#gh-dark-mode-only)

**Run009 所用 N40 `pilot/RES0` 模型配置。** 计算基于 Abaqus 2024 二维平面应变 SS316L 模型（84 × 3 mm，1,183 节点，1,008 个温度–位移耦合 CPE4T 单元，每单元 4 个原生积分点，共 4,032 个场采样点；底边 169 个节点用于定义形貌）。在 `G1_B0` 中，左端节点 127 约束 U1/U2，右端节点 3 约束 U2 并释放纵向自由度。体热载 `BF` 为 $8\times10^{10}$（输入单位，代表等效热输入而非直接激光机台功率），每轨加热 0.2 s、冷却 3.4 s，40 对扫描步后终冷 1,200 s，总时长 1,344 s。材料参数涵盖随温度变化的热导率、密度、弹性模量（20 °C 时 $2.08\times10^{11}$ Pa 降至 3000 °C 时 $10^6$ Pa）、热膨胀、屈服强度与比热，泊松比 0.3；初温与环境温度 20 °C，对流系数 46.5，发射率 0.285。节点位移/温度、原生积分点塑性应变/应力与底边单元节点 `S11` 按各自原生采样位置分别提取。 [有限元方法与输入身份](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/FEA_METHODS.md) · [参数表](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/models/model_parameter_register.csv) · [边界条件表](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/models/model_boundary_condition_register.csv)

**建模透明度说明（热辐射原点与时间步长敏感性）。** 系统检查同时定位了两项重要的数值细节：其一，Run009 的 32 份 N40 输入卡在摄氏温标下将辐射绝对零度误写为 **−173.15 °C**（正确值应为 −273.15 °C），使 20 °C 环境在辐射项中按 193.15 K 而非 293.15 K 参与计算，从而低估了高温表面向外的辐射散热；下文公布的所有 Run009 残差与交互数据均忠实对应这套归档输入，修正后的重新配对求解已列入后续计划。 [输入卡、适用范围与配对核查](docs/MODEL_INPUT_REVIEW.md) 其二，时间步长对绝对形貌幅值存在明显影响：在 v03 中仅调整首个冷却建议增量，同一排列的有符号弯曲便从 +42.5866 翻转为 −50.0843 µm；同网格由 RES1 加密至 RES2，A、B 两序列的 U2 极差分别增大 26.38% 与 23.11%，B 的弯曲幅值增大 125.20%；Run004 保持步长与 DELTMX 不变、分别将最大增量减半（M）或初始增量乘四（I）时，A−B 的相对符号保持稳定而幅值仍有波动。此外，Run009 的 A20 与 B12 作业批次分别记录了 33,034 与 19,188 条求解警告（含应变增量过大、跳过塑性与局部畸变）。正是认识到绝对幅值对离散设置的敏感性，Stage 5 刻意采用**同一离散配置下的受控配对扰动**来提取稳健的相对规律。 [警告、符号反转及分辨率核查 · S5-C04–06](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/NUMERICAL_RELIABILITY.md)

[![同网格两种排列在 RES0、RES1、RES2 下的 FEA 数据；时间分辨率影响形貌幅值。](assets/research-portal/light/time-resolution.svg#gh-light-mode-only)](assets/research-portal/light/time-resolution.svg#gh-light-mode-only)
[![同网格两种排列在 RES0、RES1、RES2 下的 FEA 数据；时间分辨率影响形貌幅值。](assets/research-portal/dark/time-resolution.svg#gh-dark-mode-only)](assets/research-portal/dark/time-resolution.svg#gh-dark-mode-only)

<a name="discoveries"></a>

## 科学发现：扫描历史究竟在材料里留下了什么？

位移极差排名可以告诉我们哪条路径“更平”，却抹去了翘曲的方向，也说不清背后是哪种应变分量在起主导作用。Stage 5 决定回到有限元输出的节点位移与积分点应变场，以**时间反序、空间镜像和单对局部交换**作为手术刀，逐层剥开扫描历史影响终冷形貌的力学链条。

### 从 1,228 条历史算例到受控对比实验

早在进入多智能体协作前，五个 Pre-Hub 探索单元就已经帮我们把问题聚焦到了本质。我们首先汇总了历史底边数据库：共收录 **1,368 条 ODB** 与 165,450 条节点观测，经空间筛选保留 1,311 条轮廓，完整排列筛选后形成 **1,228 例**核心数据集（872 例原生可变 N、351 例辅助 N32、5 例背景 N64）。沿着这条线索：

- `v01` 探索了“宏观分散 + 局部成组”的双尺度扫描设计假说；
- `v02` 在剔除 5 条 N64 后的 1,223 例上系统检验了七类候选规律（涵盖平均跳距、邻轨重访间隔、排名振荡与热记忆描述符），发现每种纯路径统计量都存在清晰边界；
- `v03` 将候选设计规则与极简基线同台竞技——在 N40 回顾留出集上，复合规律 `LAW-04` 达到 $R^2=0.81794$ ，而简单的平均跳距也高达 **0.82110**；紧接着，同一排列在不同冷却步长下出现的弯曲变号把问题推向了更深处；
- `v04` 随即转向原生积分点的方向塑性应变与时间分辨率检验，补齐了早期 pilot 输出中缺失的关键分量。 [五个具名研究单元](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/pre-hub) · [七类候选规律与失效域 · S5-C01–05](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/mechanism_discovery_v02/candidate_law_registry.csv)

随后 Run005 在 N40 上以底边最大 $|U2|$ 为目标的对照进一步印证了这一点：平均跳距的留出 $R^2=0.671$ ，反而胜过五变量表示的 0.455；引入最近邻热记忆项虽把预热温度预测的 MAE 大幅压低（N24 由 115.94 降至 **37.49**，N40 由 76.24 降至 **55.39**，模型温度单位），但单靠预热仍无法决定最终弯曲的方向。这里藏着一个极其干净的逻辑判据：**绝对邻轨跳距在时间反序下严格不变**——只要一条序列反序后给出截然不同的终冷弯曲，就足以证明无向路径统计丢失了最核心的物理信息。 [留出分析 · S5-C07–08](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/runs/Run005/RESULTS.md)

[![Stage 5 机制演变：历史底边库、描述符失效、受控场对照与双交换研究。](assets/research-portal/light/timeline.svg#gh-light-mode-only)](assets/research-portal/light/timeline.svg#gh-light-mode-only)
[![Stage 5 机制演变：历史底边库、描述符失效、受控场对照与双交换研究。](assets/research-portal/dark/timeline.svg#gh-dark-mode-only)](assets/research-portal/dark/timeline.svg#gh-dark-mode-only)

### 时间反序 vs 空间镜像：直击“时间箭头”的决定作用

在 Run006 中，我们对 N40 `pilot/RES0` 的基准序列 $A$ 施加了两种纯粹的对称变换——时间反序 $R$、左右空间镜像 $M$ 以及二者复合 $MR$：

$$
A=(a_1,\ldots,a_N),\quad R=(a_N,\ldots,a_1),\quad
M=(N-1-a_1,\ldots,N-1-a_N),\quad MR=(N-1-a_N,\ldots,N-1-a_1).
$$

[![A、时间反序 R、空间镜像 M 及组合 MR 示意。反序改变事件先后，镜像改变轨道编号。](assets/research-portal/light/reversal-mirror.svg#gh-light-mode-only)](assets/research-portal/light/reversal-mirror.svg#gh-light-mode-only)
[![A、时间反序 R、空间镜像 M 及组合 MR 示意。反序改变事件先后，镜像改变轨道编号。](assets/research-portal/dark/reversal-mirror.svg#gh-dark-mode-only)](assets/research-portal/dark/reversal-mirror.svg#gh-dark-mode-only)

有限元结果呈现出教科书般的鲜明对照：

| Run006（N40 pilot/RES0） | 全域 U2 极差（µm） | 有符号弯曲振幅（µm） |
|---|---:|---:|
| $A$（原序） | 175.360 | +147.810 |
| $R$（时间反序） | 99.068 | +12.039 |
| $M$（空间镜像） | 175.361 | +147.810 |
| $MR$（镜像 + 反序） | 99.068 | +12.039 |

左右镜像几乎逐位复现了原始弯曲（+147.810 µm 与 +12.039 µm 各自重合），说明几何编号本身并不打破对称；而仅仅把访问顺序倒过来，有符号弯曲就骤降了超过一个数量级（从 +147.810 降至 +12.039 µm）。时间反序改变了每一笔加热时周围已经存在的温度、应力与屈服历史，它以无可辩驳的方式把“时间箭头”推到了机制研究的聚光灯下。 [FEA 终态响应 · S5-C09](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run006/independent_final_engineering_metrics.csv)

[![Run006 四种实际排列的 FEA 对照；A/M 和 R/MR 分别有相同弯曲振幅，U2 极差度量另一项响应。](assets/research-portal/light/reversal-results.svg#gh-light-mode-only)](assets/research-portal/light/reversal-results.svg#gh-light-mode-only)
[![Run006 四种实际排列的 FEA 对照；A/M 和 R/MR 分别有相同弯曲振幅，U2 极差度量另一项响应。](assets/research-portal/dark/reversal-results.svg#gh-dark-mode-only)](assets/research-portal/dark/reversal-results.svg#gh-dark-mode-only)

### 方向塑性应变 PE11：弯曲的符号从何而来？

想要解释弯曲的方向，必须走出标量等效应变 `PEEQ` 的局限。`PEEQ` 只累加塑性变形的大小，抹去了轴向拉与压的区别；而轴向塑性应变 `PE11` 完整保留了沿试件长轴（1 轴）的伸长与收缩（横向 `PE22`、剪切 `PE12` 与残余应力 `S11` 刻画其他维度）。更关键的是，同样的轴向塑性收缩出现在截面上侧还是下侧，对弯曲贡献的力臂符号截然相反——因此两个 `PEEQ` 接近的算例，完全可能呈现相反或悬殊的弯曲形态。

沿着这一思路，Run007 和 Run008 相继带来了两个深刻洞察：

- **警惕空间抵消造成的归因假象（Run007）**：对比 $A$ 与 $R$ 的 `C11` 差异时，中央轨道 20/21 似乎解释了 **98.24%** 的*净差*，但若以各区域绝对贡献之和为分母，它们实际只占 **28.38%**——其余轨道之间发生了剧烈的正负抵消。同时，单看轨道 20 自身一次“加热 + 冷却”的更新，在 $A$ 中为 **+37.93 µm**，在 $R$ 中则翻转为 **−55.18 µm**，直观体现了前序历史对局部塑性演化的逆转作用。 [分轨积分与反例 · S5-C10](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/runs/Run007/RESULTS.md)
- **局部事件变好，终局为何反而变差？（Run008）**：我们在完全共享的前缀之后每次只交换一对相邻事件。三次实验里，首个改变事件带来的“加热 + 冷却” `C11` 增量分别为 **−45.901、−51.074、−61.245 µm**，全部命中事前设定的负向预期（例如其中一次加热贡献 +24.946 µm、紧随其后的冷却贡献 −70.847 µm）；然而算到终冷，三例的最终 $|bow|$ 与全域 U2 极差却**全部增大**。这一反例打破了“单凭首个事件窗口就能推演终局”的直觉，直接推动团队在 Run009 中转向检验**终态完整塑性场**与终冷弯曲的定量关系。 [首变事件观测 · S5-C11](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run008/FIRST_EVENT_INDEPENDENT_OBSERVATIONS.csv)

[![G1_B0 的实际终态方向场：N40 支承截面全部 4,032 个原生积分点的有符号轴向塑性应变。](assets/research-portal/light/native-pe11-sign.svg#gh-light-mode-only)](assets/research-portal/light/native-pe11-sign.svg#gh-light-mode-only)
[![G1_B0 的实际终态方向场：N40 支承截面全部 4,032 个原生积分点的有符号轴向塑性应变。](assets/research-portal/dark/native-pe11-sign.svg#gh-dark-mode-only)](assets/research-portal/dark/native-pe11-sign.svg#gh-dark-mode-only)

[![有符号轴向塑性应变、参考厚度力臂及其对弯曲加权贡献的示意；色块示意拉压符号，不代表具体应变云图。](assets/research-portal/light/pe11-integral.svg#gh-light-mode-only)](assets/research-portal/light/pe11-integral.svg#gh-light-mode-only)
[![有符号轴向塑性应变、参考厚度力臂及其对弯曲加权贡献的示意；色块示意拉压符号，不代表具体应变云图。](assets/research-portal/dark/pe11-integral.svg#gh-dark-mode-only)](assets/research-portal/dark/pe11-integral.svg#gh-dark-mode-only)

[![局部交换与参照共享前缀，从首个改变的事件起比较，保证此前的加载历史相同。](assets/research-portal/light/shared-prefix.svg#gh-light-mode-only)](assets/research-portal/light/shared-prefix.svg#gh-light-mode-only)
[![局部交换与参照共享前缀，从首个改变的事件起比较，保证此前的加载历史相同。](assets/research-portal/dark/shared-prefix.svg#gh-dark-mode-only)](assets/research-portal/dark/shared-prefix.svg#gh-dark-mode-only)

<a name="model"></a>

## 从 PE11 到有符号弯曲：力学推导与全集检验

### 定义有符号弯曲与非弯曲残差

为了同时捕捉翘曲的方向与高阶局部波纹，我们从终冷末帧读取参考 $y$ 最小的 169 个底边节点（沿板长 1 轴按参考 $x$ 排序，2 轴沿厚度方向，记 $u_a=U2_a$ ）。由未变形跨度 $L_b$ 与两端位移构造弦线 $c_a$ 扣除刚体平移与倾斜，再将剩余挠度投影到两端为零、跨中为一的抛物线模态 $\phi_a$ 上：

$$
L_b=x_R-x_L,\qquad \xi_a=\frac{x_a-x_L}{L_b},\qquad
c_a=(1-\xi_a)u_L+\xi_a u_R,\qquad \phi_a=4\xi_a(1-\xi_a).
$$

$$
b=\frac{\sum_a w_a(u_a-c_a)\phi_a}{\sum_a w_a\phi_a^2},\qquad
R_{\mathrm{shape}}=\sqrt{\sum_a w_a(u_a-c_a-b\phi_a)^2}.
$$

其中梯形积分权重 $w_a$ 归一化为 1（端点取相邻间距之半除以跨度，内部节点取左右间距之和的一半除以跨度）。$b>0$ 表示沿正 U2 方向向上凸起，$b<0$ 表示向下凹陷；余下的非抛物线形态则由 $R_{\mathrm{shape}}$ 完整保留。相比之下，全域 1,183 个节点的 U2 极差虽然直观，却会丢失方向信息。 [测量协议原文](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/evidence/frozen-protocols/EXACT_BOW_C11_METHOD_ADDENDUM.md)

[![取自公开 G1_B0 终态场的底边位移与抛物线弯曲分量；余下形状进入非弯曲 RMS。](assets/research-portal/light/signed-bow.svg#gh-light-mode-only)](assets/research-portal/light/signed-bow.svg#gh-light-mode-only)
[![取自公开 G1_B0 终态场的底边位移与抛物线弯曲分量；余下形状进入非弯曲 RMS。](assets/research-portal/dark/signed-bow.svg#gh-dark-mode-only)](assets/research-portal/dark/signed-bow.svg#gh-dark-mode-only)

[![G1_B0 计算底边、参考线、端点弦、拟合形状及单点残差。跨中模态振幅为 +12.039 µm，非弯曲 RMS 为 26.781 µm。](assets/research-portal/light/bow-definition.svg#gh-light-mode-only)](assets/research-portal/light/bow-definition.svg#gh-light-mode-only)
[![G1_B0 计算底边、参考线、端点弦、拟合形状及单点残差。跨中模态振幅为 +12.039 µm，非弯曲 RMS 为 26.781 µm。](assets/research-portal/dark/bow-definition.svg#gh-dark-mode-only)](assets/research-portal/dark/bow-definition.svg#gh-dark-mode-only)

### 在参考截面上积分原生塑性应变

我们直接从有限元输出读取全部 4,032 个原生积分点的 `PE11`（避免单元平均抹平厚度方向梯度），以参考网格 Jacobian 给出各点面积权 $w_{0,i}$，以面积加权质心定义厚度力臂 $z_i$，按单位面外宽度计算矩形截面惯性矩 $I$（底边弯曲保留 ODB 节点坐标精度，场积分保留输入网格精度）：

$$
z_i=y_i-\frac{\sum_j y_j w_{0,j}}{\sum_j w_{0,j}},\qquad I=\frac{h^3}{12},\qquad \xi_i=\frac{x_i-x_{\min}}{L}.
$$

由小斜率梁运动学（轴向位移 $u$ 、挠度 $w$ 、截面转角 $\theta$ 、总轴向应变矩 $m_\epsilon=-d\theta/dx$ 及工程剪应变 $\gamma_{12}=dw/dx-\theta$ ）消去转角得到曲率控制方程，在两端弦线归零边界下将其 Green 函数投影到抛物线模态 $\phi$ ，便导出两端为零、跨中最大的纵向权重核 $K(\xi)$：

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

以塑性应变矩近似总应变矩，便得到具有**长度量纲**的有符号场投影 $C_{11}$。逐点带符号求和自然保留了沿厚度和板长方向的正负抵消；为便于空间归因，还可将同一个积分精确拆分为 40 条轨道列与两侧未加热边缘共 42 个区域的贡献 $c_j$（弹性应变、残余热应变、端部约束、剪切与高阶模式则自然落入残差中）：

$$
C_{11}=\sum_i\frac{K(\xi_i)z_i w_{0,i}PE_{11,i}}{I}
=\sum_{j=1}^{42}c_j .
$$

[力学解释及假设](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/PHENOMENOLOGICAL_MODEL.md) · [关系定义及单位](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/evidence/frozen-protocols/FROZEN_STATE_RELATION_AND_EVALUATION.md) · [32 例原生积分结果](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run009/s5_native_reduction.csv)

### 跨四种扫描背景的 28 例受控检验

在固定斜率为 1 的零参数映射下，只需为每种扫描背景锚定一条已知有限元基线 $(b_0, C_0)$ 以吸收基线固有偏置，就能直接由变体终态的 $C_s$ 推算其弯曲变化：

$$
\widehat b_s=b_0+(C_s-C_0),\qquad \Delta\widehat b=\Delta C_{11}=C_s-C_0,\qquad \Delta b=b_s-b_0,\qquad e_s=\widehat b_s-b_s .
$$

Run009 系统覆盖了四种风格迥异的扫描背景——`G1`（时间反序参照）、`G2`（逐行 raster）、`G3`（maximin）和 `G4`（四分区交错）。每组包含 1 条基线 `B0`、4 个单交换、2 个双交换与 1 个块扰动，共计 **32 个算例（4 条基线、28 个受控变体）**。 [排列、模型与文件身份](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/evidence/external-assets/run009-identity.csv)

| Run009 检验指标（全部 28 个变体） | 实测结果 |
|---|---:|
| $\Delta C_{11}$ 与 $\Delta\text{bow}$ 变化方向一致 | **28/28** |
| 平均有符号误差 | −0.4980 µm |
| 平均绝对误差（MAE） | **3.3598 µm** |
| 均方根误差（RMSE） | 4.2767 µm |
| 最大绝对误差 | 9.2474 µm |

无论弯曲因扰动而减小还是增大，$\Delta C_{11}$ 在全部 28 例中无一例外地指对了方向，且整体误差控制在数微米量级。同时我们也如实呈现误差最大的边界案例：在弱变化案例 `G3_S1` 中，$\Delta\text{bow}=-8.932\ \mu\text{m}$、$\Delta C_{11}=-2.296\ \mu\text{m}$（未舍入计算误差 +6.637 µm）；全集最大绝对误差出现在 `G3_C12`，对应 −60.916 与 −51.669 µm（误差 +9.247 µm）。 [辐射输入复核](docs/MODEL_INPUT_REVIEW.md) · [全部残差 · S5-C12](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run009/s5_relation_residuals.csv)

[![四个背景的逐例有符号残差；G3_C12 绝对误差最大，G3_S1 为弯曲变化较弱的案例。](assets/research-portal/light/residuals.svg#gh-light-mode-only)](assets/research-portal/light/residuals.svg#gh-light-mode-only)
[![四个背景的逐例有符号残差；G3_C12 绝对误差最大，G3_S1 为弯曲变化较弱的案例。](assets/research-portal/dark/residuals.svg#gh-dark-mode-only)](assets/research-portal/dark/residuals.svg#gh-dark-mode-only)

与多种简化校准方式的横向对比，进一步凸显了“背景锚定 + 单位物理斜率”的简洁与准确：

| 状态到形貌映射模型 | 28 个变体上的 MAE（µm） |
|---|---:|
| 仅用基线弯曲（零响应对照） | 113.158 |
| 直接使用 $C_{11}$ | 17.889 |
| 共享单一参考偏置 | 12.643 |
| **按背景锚定偏置，单位斜率（主关系）** | **3.360** |
| 辅助拟合公共斜率（ $\gamma=1.0089$ ） | 3.003 |

用 `G1/G2` 的 8 个单交换拟合过原点的公共斜率，得到 $\gamma=1.0088903943$ ——几乎精确等于理论单位斜率 1！该辅助模型在拟合的 8 例、留出的 `G3/G4` 单交换 8 例以及留出的 12 例双交换/块扰动上的 MAE 分别为 3.294、3.244 和 2.647 µm（全集 3.003 µm）。此外，在分阶段检验流程中，团队在获得 20 条基线与单交换结果后，先对 8 个双交换做了基于单交换叠加的数值预报，再揭晓 12 个留出算例结果（其余 4 个块扰动未作此类叠加预报）。这项工作建立了从终态塑性场到弯曲形貌的可靠力学桥梁；若要在求解前仅凭新序列直接预测弯曲，下一步只需配齐能预测 `PE11` 场的快速模型即可。 [拟合与留出表 · S5-C13–14](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run009/M3_declared_fit_and_evaluation.csv) · [模型比较](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run009/s5_model_comparison.csv)

[![在公开场上评价五种校准方式；公共斜率的全例 MAE 包括八个拟合变体。](assets/research-portal/light/calibration-errors.svg#gh-light-mode-only)](assets/research-portal/light/calibration-errors.svg#gh-light-mode-only)
[![在公开场上评价五种校准方式；公共斜率的全例 MAE 包括八个拟合变体。](assets/research-portal/dark/calibration-errors.svg#gh-dark-mode-only)](assets/research-portal/dark/calibration-errors.svg#gh-dark-mode-only)

<a name="history"></a>

## 非加和性与时空抵消：两次局部改动为何不能简单相加？

如果两项局部扫描交换在空间上互不重叠，把它们同时放进一条扫描序列，产生的弯曲变化是不是等于两次单独改动的简单相加？Run010 回溯了 Run009 的完整模拟历程，在每种背景内将基线 `B0`、两次单交换与对应双交换组成四元对照（`S1/S2 → C12`，`S3/S4 → C34`；同背景两组共享 `B0`），并定量计算弯曲与 `C11` 的二阶交互项：

$$
J_b=b_{12}-b_1-b_2+b_0,\qquad J_C=C_{12}-C_1-C_2+C_0 .
$$

这里的交换编号对应**空间轨道位置**：`S1`（4 ↔ 8）与 `S2`（31 ↔ 35）分别位于试件相距较远的两端，组成远场双交换 `C12`；`S3`（19 ↔ 20）与 `S4`（18 ↔ 22）则紧邻板件中央，组成近场双交换 `C34`（它们具体在第几步受热随背景序列而变）。结果展现出极具规律性的空间耦合特征：**在全部四种背景中，中央双交换 `C34` 的终态弯曲交互幅度都远大于远场 `C12`，而交互的符号则随扫描背景反转。** [32 条实际排列](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run009/s5_case_identity.csv) · [组合规则](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/evidence/frozen-protocols/FROZEN_COMBINATION_RULE.md)

| 四元对照 | 终态 $J_b$ （µm） | 终态 $J_C$ （µm） | 终态空间绝对和 $A_C$ （µm） |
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

更耐人寻味的发现藏在**过程与空间分解**里。我们将 $J_C$ 在全部 81 个共同保存的热/冷端点（端点 1 对应首次加热后；编号 0 为共同初态的代数差，公式仅统计端点 1–81）和 42 个空间区域上展开，形成 **27,216 条端点–区域记录**，并定义了空间抵消率 $\eta_x$ 与时间抵消率 $\eta_t$（分母接近零时按数值保护记为未定义）：

$$
A_C=\sum_{j=1}^{42}|J_{C,j}(t_f)|,\qquad \eta_x=1-\frac{|J_C(t_f)|}{A_C}.
$$

$$
V_C=\sum_{k=2}^{81}|J_C(t_k)-J_C(t_{k-1})|,\qquad
\eta_t=1-\frac{|J_C(t_{81})-J_C(t_1)|}{V_C}.
$$

[![G3_C34 共同端点时序：弯曲交互绝对值在某个采样端点达到 73.241 µm，终态绝对值为 5.591 µm。](assets/research-portal/light/g3-c34-cancellation.svg#gh-light-mode-only)](assets/research-portal/light/g3-c34-cancellation.svg#gh-light-mode-only)
[![G3_C34 共同端点时序：弯曲交互绝对值在某个采样端点达到 73.241 µm，终态绝对值为 5.591 µm。](assets/research-portal/dark/g3-c34-cancellation.svg#gh-dark-mode-only)](assets/research-portal/dark/g3-c34-cancellation.svg#gh-dark-mode-only)

[![G3_C34 终冷时 42 区带符号贡献；绝对和为 161.233 µm，C11 净和为 −5.540 µm。](assets/research-portal/light/regional-interaction.svg#gh-light-mode-only)](assets/research-portal/light/regional-interaction.svg#gh-light-mode-only)
[![G3_C34 终冷时 42 区带符号贡献；绝对和为 161.233 µm，C11 净和为 −5.540 µm。](assets/research-portal/dark/regional-interaction.svg#gh-dark-mode-only)](assets/research-portal/dark/regional-interaction.svg#gh-dark-mode-only)

`G3_C34` 完美诠释了什么叫“看似微弱的净交互，背后藏着剧烈的时空抵消”：表面上看，它的终态弯曲交互 $J_b=-5.591\ \mu\text{m}$ 仅相当于两次单交换绝对变化之和的 **4.28%**（两次单交换分别改变 −66.519 和 +64.128 µm，线性相加预期 −2.392 µm，实际双交换为 −7.983 µm，相对净预期而言交互反而占主导）。然而打开过程与空间黑箱后，我们看到扫描过程中采样端点上的 $|J_b|$ 一度飙升至 **73.241 µm**，终冷时 42 个区域的绝对贡献之和 $A_C$ 高达 **161.233 µm**，空间与时间抵消率分别达到 **$\eta_x=0.96564$** 和 **$\eta_t=0.97406$**！相比之下，`G1_C12` 终态交互虽小，但 $A_C$ 也只有 0.603 µm，是真正的弱耦合——因此解读抵消率必须结合绝对量级 $A_C$。此外，在 `G2_C34` 的第 20 个扫描事件中，同样是在加热第 19 号轨道，不同的前序历史直接让该区域的塑性更新从 **−60.109 µm 翻转为 +24.436 µm**，把热、应力与既有塑性耦合主导的历史依赖展露无遗。 [Run010 定义及全部对照 · S5-C15–16](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/HISTORY_DEPENDENCE_AND_NON_ADDITIVITY.md) · [端点时序](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run010/all8_endpoint_trajectories.csv) · [区域时序](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run010/all8_all42_region_trajectories.csv) · [同轨加热对照](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run010/same_current_heating_comparisons.csv) · [四元对照归一化](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run010/all8_interaction_summary.csv)

<a name="trade"></a>

## 终冷状态的工程权衡

在实际工程决策中，单一的变形指标往往无法代表全局。`G1` 背景下的三条代表序列清楚展示了多指标之间的权衡关系：

| G1 背景下的工程指标 | G1_B0 | G1_P1 | G1_S3 |
|---|---:|---:|---:|
| 全域 U2 极差（µm） | 99.068 | 88.125 | 101.636 |
| 有符号弯曲（µm） | +12.039 | −18.107 | −2.773 |
| 非弯曲 RMS（µm） | 26.781 | 18.209 | 25.709 |
| 底边 S11 正峰值（MPa） | 2.464 | 2.100 | 1.600 |
| 底边拉伸积分（Pa·m） | 5195.510 | 4894.653 | 5909.107 |
| 最大 PEEQ（无量纲） | 0.15409 | 0.15837 | 0.15426 |
| 全域积分点 Mises 最大值（MPa） | 579.928 | 579.928 | 579.928 |

`G1_P1` 同时压低了全域 U2 极差、非弯曲 RMS 与底边拉伸积分，却翻转了弯曲方向、抬高了弯曲幅值与最大 `PEEQ`；`G1_S3` 把弯曲幅值压到接近零（−2.773 µm）并降低了底边拉应力峰值，代价却是底边拉伸积分与 U2 极差回升；而三者的全域积分点 Mises 最大值在报告精度内完全一致。这说明扫描优化面向整体平整度、界面抗开裂还是内部残余应力时，必须明确指定对应的物理可观测量与采样位置。 [全部 32 例工程权衡 · S5-C17](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run010/all32_engineering_tradeoffs.csv)

<a name="agents"></a>

## 多智能体科研协作与十个 Run 的探索轨迹

Stage 5 的科学发现，同时是一次**多智能体参与科研全流程**的方法论实践。团队构建了基于 SQLite 任务账本的协作系统 **AgentHub**，用来管理父子任务、文件交接与事前约定的评分规则：

- **Mechanism** 负责提炼科学问题、构建假说与综合力学解释；
- **CAE** 负责准备或审查有限元输入与求解配置；
- **ODB** 独立执行场数据提取与定量核验；
- **AbqJobPilot** 与 **Abaqus** 支撑计算作业的调度与求解；
- **人类研究者**始终处于决策环路的核心，把控研究边界、算力预算、求解授权与停止条件（包括手动启动 Run008 等关键算例）。

整个生产周期共记录 66 项结构化任务（65 项完成、1 项待办）。这套机制最大的价值不在于“自动化跑算例”，而在于**角色解耦与反例驱动**：提出假说的角色不直接经手场数据提取，反例（如 Run007 的抵消警示、Run008 的不利终局与 Run009 的弱变化残差）会第一时间倒逼团队修正理论或切换路线。 [架构](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/agentic-research/ARCHITECTURE.md) · [任务记录 · S5-C18](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/agentic-research/task-ledger.csv) · [假说修订](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/agentic-research/HYPOTHESIS_REVISION.md) · [人类决策](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/agentic-research/HUMAN_INVOLVEMENT.md)

[![历史 AgentHub 的角色与执行交接：Mechanism 与 CAE、ODB 协作，人类决定数值工作授权。](assets/research-portal/light/agenthub.svg#gh-light-mode-only)](assets/research-portal/light/agenthub.svg#gh-light-mode-only)
[![历史 AgentHub 的角色与执行交接：Mechanism 与 CAE、ODB 协作，人类决定数值工作授权。](assets/research-portal/dark/agenthub.svg#gh-dark-mode-only)](assets/research-portal/dark/agenthub.svg#gh-dark-mode-only)

[![事前约定假说、受控数值对照、独立场提取和反例驱动解释修订的示意图。](assets/research-portal/light/hypothesis-revision.svg#gh-light-mode-only)](assets/research-portal/light/hypothesis-revision.svg#gh-light-mode-only)
[![事前约定假说、受控数值对照、独立场提取和反例驱动解释修订的示意图。](assets/research-portal/dark/hypothesis-revision.svg#gh-dark-mode-only)](assets/research-portal/dark/hypothesis-revision.svg#gh-dark-mode-only)

| Run 档案 | 研究内容与阶段推进 |
|---|---|
| [Run001](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/runs/Run001/README.md) | AgentHub 基础设施与模拟流水线软件验证。 |
| [Run002](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/runs/Run002/README.md) | 基于既有资料开展跨角色文档复查。 |
| [Run003](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/runs/Run003/README.md) | 全面检查教师模型输入与数值增量记录。 |
| [Run004](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/runs/Run004/README.md) | 分别干预最大与初始时间增量，量化幅值敏感性。 |
| [Run005](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/runs/Run005/README.md) | 机制候选筛查、分层留出测试与极简基线竞争。 |
| [Run006](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/runs/Run006/README.md) | N40 pilot 工况下的时间反序与空间镜像对称实验。 |
| [Run007](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/runs/Run007/README.md) | 回读逐轨方向塑性更新，揭示空间抵消现象。 |
| [Run008](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/runs/Run008/README.md) | 共享前缀局部交换实验：首变事件命中预期而终局反增，触发核心转向。 |
| [Run009](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/runs/Run009/README.md) | 四种背景 32 例受控检验，确立 `C11`–弯曲定量关系（28/28 同向，MAE 3.36 µm）。 |
| [Run010](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/runs/Run010/README.md) | 复用完整历史开展八组四元差分，沿 42 区域与 81 个端点揭示非加和性与时空抵消。 |

已发布的正式科研 Run 截至 Run010；随后的 11 月 1 日工作流复盘与 11 月 11 日科研交接记录归档在研究历史文档中。 [研究历史](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/docs/RESEARCH_HISTORY.md)

<a name="contributions"></a>

## 全项目贡献总结与研究路径回溯

回顾五个阶段，这项工作在工程优化、计算力学与智能体科研三个维度形成了连贯的成果沉淀：

| 核心研究决策 | 沉淀的方法与可复查成果 |
|---|---|
| 让策略的一步动作具备清晰工艺含义 | 从单元格到整条带与分段条带的演化，加上分项奖励拆解，揭示了为何廉价代理高分仍会导致局部重热。 [环境](#environment) · [奖励修订](#reward) |
| 把昂贵的有限元算力集中在高信息量对照上 | 建立了“内层筛选 + 外层 Abaqus 教师”双层架构；通过 N32 标签审计确立 `pure U2` 主指标，发现低于奇偶交错一半变形的 `RLU2M_A28_V01`。 [搜索预算](#bilevel) · [标签生产](#teacher) · [N32 排名](#search) |
| 跨轨道数检验各类学习算法的真实价值 | 系统评测了工程规则、主动学习代理、线图 GNN、模仿策略与终端奖励 PPO；872 条原生与 PPO 教师实测数据清晰标定了各方法的能力边界。 [Variable-N 对照](#learning) |
| 用数值诊断界定物理模型的可靠边界 | 单滴与 32 滴四臂对照摸清了材料激活的求解极限；N24 成对支承与时间分辨率检验分离了刚体位移与内禀弯曲排序。 [求解诊断与输入检查](#fea) |
| 把路径差异转化为可检验的力学场量关系 | 借助反序、镜像与局部交换，确立了终态 `PE11` → `C11` → 有符号弯曲的定量联系与双交换时空抵消，并以 AgentHub 完整记录了假说演进。 [场量关系](#model) · [双交换](#history) · [科研分工](#agents) |

对不同领域的读者，可以按三条清晰线索深入项目源码与数据：关注强化学习与奖励设计，可从条带环境、训练快照和奖励分项表切入，在统一掩码下复现策略行为；关注工程扫描优化，可按 N32 修正位移表与 Stage 3 原生/PPO 合并池追溯每一条序列的实测 `U2`、`PEEQ` 与 `SurfaceT`；关注力学机制，则可直接从 Stage 5 的同一 N40 背景基线与扰动场出发，重现 4,032 点积分、28 例残差与 8 组双交换时空分解。 [策略对照与训练快照](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/training_results_stripe.md) · [奖励分项表](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/assets/models/diagnostics_reward_terms_contribution_summary.csv) · [关键结果表](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/426d75547c6cd3e5550e2d9d7511c6e9f7bd8854/docs/stage2/STAGE2_KEY_RESULTS_TABLE.csv) · [Stage W 排名](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/stage3_ppo_final_pool_320_analysis/scripts/stageW_final_ppo_pool_320_analysis.py) · [Stage 5 复算](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/docs/REPRODUCIBILITY.md) · [方法与来源登记](docs/METHOD_LINEAGE.md)

<a name="evidence"></a>

## 开放数据、研究索引与一键复算

Stage 5 发布包系统整理了 **395 条科研证据记录**（其中 **193 条公开条目指向 178 个不同文件**），完整索引了 **24 项科研声明**、**94 份数值 CSV**、165,450 条历史底边节点观测、32 份终态场数据以及 14 组原生明暗主题科研图（连同本门户图表共计 30 组明暗主题图；各统计数对应不同实体单位，如端点与区域表复用同一批核心算例）。体积庞大的原始 Abaqus ODB/CAE 文件及 Stage 2–4 私有资产未直接存放在 Git 中，公开清单保留了它们的身份与校验哈希及获取说明。 [公开清单](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/PUBLIC_EVIDENCE_MANIFEST.csv) · [获取条件](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/docs/DATA_AVAILABILITY.md)

[![科研声明沿 Run、案例及模型身份追溯至场提取、派生数据和解释；外部哈希标识文件身份，实际获取另查清单。](assets/research-portal/light/evidence-chain.svg#gh-light-mode-only)](assets/research-portal/light/evidence-chain.svg#gh-light-mode-only)
[![科研声明沿 Run、案例及模型身份追溯至场提取、派生数据和解释；外部哈希标识文件身份，实际获取另查清单。](assets/research-portal/dark/evidence-chain.svg#gh-dark-mode-only)](assets/research-portal/dark/evidence-chain.svg#gh-dark-mode-only)

**无需有限元求解器或重新训练，即可本地复算 Stage 5 核心结果。** 在 Python 3.11 + NumPy 2.x 环境下（出图使用 Matplotlib 3.10），运行以下命令即可从公开场缓存直接重算全部 32 个 `C11` 投影、28 个弯曲残差与 8 组双交换交互： [复算指南](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/docs/REPRODUCIBILITY.md) · [复算脚本](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/dd891702fc17ad15ac5579857797bfaa71bb4fc5/scripts/reproduce)

~~~sh
git clone --single-branch --branch stage5/agentic-scientific-discovery https://github.com/BrunelXian/RL-LAM-ScanOpt.git stage5-evidence
cd stage5-evidence
git checkout --detach dd891702fc17ad15ac5579857797bfaa71bb4fc5
python scripts/reproduce/recompute.py
~~~

下列固定链接指向 Stage 5 归档版本的全部核心索引：

[研究档案](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/README.md) · [声明矩阵](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/evidence/claim-evidence-matrix.csv) · [声明溯源](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/evidence/claim-trace.csv) · [完整证据索引](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/evidence/evidence-manifest.csv) · [数据及字段字典](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/README.md) · [技术协议](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/dd891702fc17ad15ac5579857797bfaa71bb4fc5/evidence/frozen-protocols) · [门户图源](docs/RESEARCH_INDEX.md#figures)

<a name="navigation"></a>

## 仓库导航、论文与引用

| 正式分支 | 研究范围 | 固定提交或历史入口 |
|---|---|---|
| [main](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/main) | 双语科研门户、早期代码与原型 | [原 main 首页](docs/history/LEGACY_MAIN_README.md) |
| [stage2/fixed-n-optimisation](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/stage2/fixed-n-optimisation) | 固定 N32 扫描顺序优化 | [426d755](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/426d75547c6cd3e5550e2d9d7511c6e9f7bd8854) |
| [stage3/variable-n-optimisation-and-rl](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/stage3/variable-n-optimisation-and-rl) | 可变 N 原生教师、主动学习与强化学习 | [be3476d](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a) |
| [stage4/physical-modelling-and-diagnostics](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/stage4/physical-modelling-and-diagnostics) | 材料沉积激活与数值稳定性诊断 | [91ef518](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/91ef518086cdbea3864b6653285f52b98dcd2d25) |
| [stage5/agentic-scientific-discovery](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/stage5/agentic-scientific-discovery) | 力学机制、状态–形貌关系与多智能体科研 | [dd89170](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/dd891702fc17ad15ac5579857797bfaa71bb4fc5) |

相关学术论文正在撰写中。若需引用本仓库的具体数值或方法，请注明仓库地址、对应阶段提交哈希、Run/案例编号及数据文件。本项目的核心学术贡献包含两方面：在激光增材制造力学上，揭示了扫描顺序、方向塑性应变场、终冷弯曲与非加和过程交互之间的定量联系；在科研方法论上，实践了结合事前约定、独立角色检验与反例驱动迭代的透明研究范式。正式论文题名、作者、期刊及 DOI 将在发表后同步更新。 [论文状态](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/docs/PUBLICATION_STATUS.md)

<a name="experiments"></a>

## 实物验证与后续研究方向

上述所有结论均来自系统的热机械有限元研究，下一步的核心工作是将这些清晰的数值预测推向实物加工与实验检验：

- **对照实验设计**：在真实激光增材制造工艺中对比工程基线、学习优化路径与时间反序路径的终冷翘曲差异，并检验匹配的局部单交换与双交换在实测条件下是否保持一致的弯曲变化方向。
- **全流程测量同步**：精确记录实际热输入历史、装夹状态与卸载释放时刻；采用与模拟完全一致的端点弦线定义测量冷却后试件全轮廓，同时获取有符号弯曲与非弯曲残差，并结合带空间与深度定位的方向残余应力测试。
- **跨工况拓展与场预测**：单靠表面轮廓难以反演内部 4,032 个积分点的塑性应变，后续计划将可测表面量与高保真标定模型结合以量化材料和支承不确定性，并逐步拓展激光功率、冷却间隔、试件厚度与装夹形式，测试双尺度扫描思想与 `C11` 关系的更广适用域。具体实验方案与样本量正在规划中。 [实验记录及状态](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/experiments/README.md)
