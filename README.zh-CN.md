<div align="center">

# RL-LAM-ScanOpt

**面向激光增材制造的强化学习、双层有限元优化与智能体主导科学发现**

*从强化学习与有限元教师双层架构出发，经由智能体主导的科学发现，建立方向塑性应变场与终冷弯曲的定量关系。*

[![阶段 — Stage 1–5](https://img.shields.io/badge/Stages-1%20to%205-237468)](#evolution)
[![架构 — 双层 FEA 教师](https://img.shields.io/badge/Architecture-Two--Level%20FEA%20Teacher-386597)](#bilevel)
[![方法 — RL · 代理 · GNN](https://img.shields.io/badge/Methods-RL%20%C2%B7%20Surrogate%20%C2%B7%20GNN-70599C)](#learning)
[![科学发现 — 智能体主导](https://img.shields.io/badge/Discovery-Agent--Led%20%C2%B7%20AgentHub-286E86)](#agents)
<br>
[![执行器 — AbqJobPilot](https://img.shields.io/badge/Execution-AbqJobPilot-97562F)](https://github.com/BrunelXian/AbqJobPilot)
[![演化框架 — VeriCAE](https://img.shields.io/badge/Evolved%20Framework-VeriCAE-365E94)](https://github.com/BrunelXian/VeriCAE)
[![求解器 — Abaqus 2024](https://img.shields.io/badge/Solver-Abaqus%202024-75612A)](#fea)
[![数据 — 24 声明 · 94 CSV](https://img.shields.io/badge/Evidence-24%20Claims%20%C2%B7%2094%20CSVs-96536E)](#evidence)

[English](README.md) · **简体中文**

[科研索引](docs/RESEARCH_INDEX.md) · [方法与来源登记](docs/METHOD_LINEAGE.md) · [AbqJobPilot](https://github.com/BrunelXian/AbqJobPilot) · [VeriCAE](https://github.com/BrunelXian/VeriCAE)

</div>

<br>

在激光增材制造中，即便工件几何、材料属性和总能量输入完全不变，仅仅调整激光扫过各条轨道的先后次序，冷却后的翘曲和残余应力也会出现显著差异。**RL-LAM-ScanOpt** 记录了围绕这一问题展开的五阶段研究：从最初的强化学习扫描环境起步，建立有限元教师驱动的双层优化架构，拓展至可变轨道数学习与物理建模诊断，最终通过多智能体协作，用终态方向塑性应变场定量联系了扫描历史与终冷弯曲。

**目录**

[01 核心研究发现](#findings) · [02 研究历程](#timeline) · [03 技术演进](#evolution) · [04 研究方法](#methodology)<br>
[05 科学分析](#analysis) · [06 证据与复现](#evidence) · [07 实验验证](#experiments)

<details>
<summary>详细技术导航</summary>

- **04 · 研究方法与计算架构**：[研究背景与科学问题](#question) · [RL 环境](#environment) · [奖励诊断](#reward) · [双层架构](#bilevel) · [Abaqus 教师标签](#teacher) · [固定 N（N32）优化](#search) · [可变 N、代理、GNN 与 PPO](#learning) · [物理建模与数值可靠性](#fea)
- **05 · 科学分析与机制发现**：[扫描历史与物理机制](#discoveries) · [PE11–C11 推导与残差分析](#model) · [非加和性与时空抵消](#history) · [终冷工程权衡](#trade) · [多智能体科研与 AgentHub 轨迹](#agents)
- **06 · 科研证据与可复现性**：[全项目贡献总结](#contributions) · [开放数据、研究索引与复算](#open-data) · [仓库导航、衍生工具与引用](#navigation)

</details>

<a name="findings"></a><a name="六项核心研究发现"></a>

## 01 · 六项核心研究发现

### 第一部分 · 工程智能

#### F01 · 让强化学习探索，让有限元判断

<p align="center">
  <a href="assets/research-contributions/final/zh-CN/figure-01-fea-teacher/figure.svg"><img src="assets/research-contributions/final/zh-CN/figure-01-fea-teacher/figure.svg" width="840" alt="双层 FEA 教师架构示意图：强化学习策略与工程启发式生成候选扫描顺序，代理教师低成本排序筛选，Abaqus 求解精选批次至终冷并将位移、塑性应变和残余拉应力反馈给下一轮探索。"></a>
</p>

一次热机械有限元分析（FEA）必须算完每条轨道的加热与冷却直至终冷，计算开销决定了它无法直接放进强化学习的每一步交互。项目为此建立了双层 FEA 教师架构：内层由策略网络、工程规则与代理模型在阶乘级的排列空间里低成本筛选候选；外层只对精选批次调用 Abaqus 求解到终冷，把真实的位移、塑性应变和残余拉应力反馈给下一轮建模。在可变轨道数阶段，同一轨道数内的有限元排名进一步转化为代理奖励，使 PPO 在整条序列完成后获得贴近物理目标的终端反馈。这套分工支撑了从固定 N32 到 12、16、24、40 轨原生模型的跨规模研究。 [由教师指标构造奖励](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/stage3_ppo_rl_lam_fea_addendum_v01/src/surrogate_reward_targets.py) · [双层搜索如何工作](#bilevel)

#### F02 · 优秀的工艺策略，不一定符合工程师的第一直觉

<p align="center">
  <a href="assets/research-contributions/final/zh-CN/figure-02-process-strategy/figure.svg"><img src="assets/research-contributions/final/zh-CN/figure-02-process-strategy/figure.svg" width="840" alt="N32 工艺策略对照示意图：学习辅助搜索找到的候选序列保留奇偶分组并在奇数组内局部折返，终冷参考区竖向位移极差为 47.09 µm，优于最佳工程规则奇偶交错的 99.72 µm。"></a>
</p>

工程师设计扫描路径时，通常偏爱规则、对称的排布；学习辅助搜索结合有限元反馈后，却找到了经验很难直接写出的组合。在固定 32 轨（N32）模型上，最优候选 `RLU2M_A28_V01` 沿用了奇偶分组的整体思路，却在组内走出了一段局部折返（23 → 29 → 27 → 25 → 31）。终冷后，它在参考区域内的竖向位移极差为 **47.09 µm**，不到最强工程基线——奇偶交错（**99.72 µm**）的一半。这两个结果分别是 234 条 GNN/RL 家族候选与 9 条工程规则对照在 Abaqus 中的最优实测值，体现了在更广候选空间内结合数据与物理评价的搜索价值。 [固定 N 的教师对照](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/426d75547c6cd3e5550e2d9d7511c6e9f7bd8854/docs/stage2/STAGE2_KEY_RESULTS_TABLE.csv) · [归档的 N32 排列](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_run_78_final_evidence_freeze_package/FROZEN_stage3_combined552_plus_N32_teacher_dataset.csv)

#### F03 · 智能体主导的科学发现

<p align="center">
  <a href="assets/research-contributions/final/zh-CN/figure-03-agentic-discovery/figure.svg"><img src="assets/research-contributions/final/zh-CN/figure-03-agentic-discovery/figure.svg" width="840" alt="智能体主导的科学发现示意图：人类研究者设定目标、预算与求解权限，AgentHub 团队协作提出假说、执行受控对照并独立核查场数据，借助 Run008 反例推动 Run009 转向检验终态塑性场与终冷弯曲的定量关系。"></a>
</p>

在 Run008 的三次局部轨道交换中，首个改变的扫描事件都按预期把应变投影推向负方向，可算到终冷，三例的弯曲幅值反而全部增大。多智能体科研框架 AgentHub 在这个节点上发挥了核心作用：Mechanism 负责提出假说，CAE 准备受控的扫描改动，ODB 独立提取并检验场数据，人类研究者决定方向、预算与求解授权。面对反例，团队没有修补旧解释，而是把问题转向了更本质的方向——在四种不同的背景扫描模式下，能否直接用*终态*塑性应变场定量解释最终弯曲？这次转向直接催生了 Stage 5 的核心场–形貌关系。 [改变研究方向的观察与反例](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/agentic-research/HYPOTHESIS_REVISION.md)

### 第二部分 · 激光增材制造科学发现

#### F04 · 存在一种扫描顺序，可同时降低变形与残余拉应力

<p align="center">
  <a href="assets/research-contributions/final/zh-CN/figure-04-distortion-stress/figure.svg"><img src="assets/research-contributions/final/zh-CN/figure-04-distortion-stress/figure.svg" width="840" alt="N40 逐行扫描基线变体的变形与残余拉应力协同下降对照图：交换两对轨道得到 G2_C12，全域 U2 极差从 1446.41 降至 1283.15 µm，底边轴向残余拉应力 S11 正峰值从 6.23 降至 2.93 MPa。"></a>
</p>

扫描次序决定了每个区域在何种热状态与约束下再次受热，同时影响终冷翘曲和残余应力。在 N40 逐行扫描基线上，只交换两对轨道（`G2_B0 → G2_C12`），终冷后的全域竖向位移极差就从 **1,446.41 µm 降至 1,283.15 µm**，底边轴向残余拉应力（S11）正峰值同步从 **6.23 MPa 降至 2.93 MPa**。在涵盖四种背景的 28 条受控变体中，有 10 条相对各自基线同时降低了全域位移极差、底边拉应力正峰值和底边拉应力积分，表明扫描顺序优化存在多目标协同改善的物理空间。 [同背景工程指标逐例对照](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run010/all32_engineering_tradeoffs.csv)

#### F05 · 宏观分散热输入，局部调控扫描连续性

<p align="center">
  <a href="assets/research-contributions/final/zh-CN/figure-05-two-scale-principle/figure.svg"><img src="assets/research-contributions/final/zh-CN/figure-05-two-scale-principle/figure.svg" width="840" alt="双尺度扫描设计示意图：在全板尺度上跨区轮换分散热输入以抑制整体热积累，在邻轨尺度上调控扫描连续性与成组时机；Method C 在六组匹配掩码中五次优于逐行扫描。"></a>
</p>

面对变形控制，传统策略容易走向两极：逐行扫描让热量沿邻轨连续叠加，随机排列把热时机交给偶然，一味拉大跳距则只盯着空间距离。从算法探索到大样本统计，研究逐步提炼出一种双尺度扫描思路——**宏观上把热输入分散到整个工件以抑制整体热积累，局部上则有意识地调控邻轨的连续性与成组时机**。兼顾空间分散度与近期受热邻轨的 Method C，在六组相同掩码对照中五次胜过逐行扫描；对 1,228 个历史算例的分析也显示，宏观分散与局部成组在部分轨道数下存在交互，单纯增大跳距无法稳定换来低变形。 [双尺度假说检验](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/mechanism_phenomenology_autonomous_v01/hypothesis_decision_table.csv) · [Method C 对照](#search)

#### F06 · 从塑性记忆中定量重建最终弯曲

<p align="center">
  <a href="assets/research-contributions/final/zh-CN/figure-06-plastic-memory-bow/figure.svg"><img src="assets/research-contributions/final/zh-CN/figure-06-plastic-memory-bow/figure.svg" width="840" alt="由终态方向塑性应变 PE11 空间加权积分 C11 定量重建最终有符号弯曲的机制图：时间反序将 N40 弯曲从 +147.81 降至 +12.04 µm，四种背景下 28 个扰动方向全部一致且平均绝对误差为 3.36 µm，底部展示双交换的时空抵消。"></a>
</p>

在 N40 参考算例中，把同一条扫描序列严格按时间反序执行，终冷后的有符号弯曲就从 **+147.81 µm 降到 +12.04 µm**；而左右空间镜像在报告精度内原样保留了这两个数值。这一反序对照促使团队进一步检查方向塑性应变。从终态轴向塑性应变场 `PE11` 出发，按纵向梁核与厚度方向力臂进行空间加权，可得到力学投影量 `C11`。在四种背景各锚定一条已知有限元基线后，`C11` 的变化在全部 **28/28 个扰动案例**中准确对应弯曲变化的方向，由场量推算弯曲的平均绝对误差为 **3.36 µm**。随后的双交换研究进一步揭示了显著的非加和性与时空抵消：局部改动的效应既依赖前序留下的热–塑状态，也会在不同区域和扫描历程中大幅相互抵消。 [逐例场量与弯曲残差](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run009/s5_relation_residuals.csv) · [双交换交互对照](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run010/all8_interaction_summary.csv)

[![四个 N40 背景的 28 个变体；弯曲变化量与 C11 变化量接近单位斜率参照线。正负变化均计入方向一致性。](assets/research-portal/light/delta-scatter.svg#gh-light-mode-only)](assets/research-portal/light/delta-scatter.svg#gh-light-mode-only)
[![四个 N40 背景的 28 个变体；弯曲变化量与 C11 变化量接近单位斜率参照线。正负变化均计入方向一致性。](assets/research-portal/dark/delta-scatter.svg#gh-dark-mode-only)](assets/research-portal/dark/delta-scatter.svg#gh-dark-mode-only)

<a name="timeline"></a>

## 02 · 研究历程与国际科研合作

<p align="center">
  <a href="assets/research-timeline/research_timeline_zh.svg"><img src="assets/research-timeline/research_timeline_zh.svg" width="840" alt="RL-LAM-ScanOpt 研究历程与国际科研合作时间线：2026年4–6月（已完成）布鲁内尔大学与中国科学院自动化研究所合作开展双层 FEA 教师架构与强化学习探索；2026年9月（研究里程碑）布鲁内尔大学开展智能体辅助科学发现；2026年6月至今（进行中）清华大学开展激光增材制造实验验证；未来计划（计划中）拟与英国 ISIS 中子与缪子源及东莞材料基因高等理工研究院合作开展中子衍射残余应力测量。"></a>
</p>
<!-- AGENT-READABLE DIAGRAM SUMMARY: RL-LAM-ScanOpt 研究历程与国际科研合作时间线（V2.5）
- 2026年4–6月｜已完成｜双层 FEA 教师架构：构建双层有限元教师架构，通过代理模型快速筛选候选策略，并利用高保真热力耦合有限元分析提供物理评价与学习反馈。参与机构：布鲁内尔大学（Brunel University of London）、中国科学院自动化研究所（Institute of Automation, Chinese Academy of Sciences）。
- 2026年4–6月｜已完成｜强化学习探索：利用强化学习探索激光扫描策略，在不同扫描轨道数量下比较算法生成策略与传统工程策略的性能差异。参与机构：布鲁内尔大学、中国科学院自动化研究所。
- 2026年9月｜研究里程碑｜智能体辅助科学发现：借助智能体开展科学推理，探究方向性塑性应变如何定量联系激光扫描历程与残余变形。主要研究机构：布鲁内尔大学。
- 2026年6月至今｜进行中｜实验验证：正在开展激光增材制造实验，用于检验数值预测结果及智能体辅助研究提出的物理机制（实验正在推进，尚未完成最终验证，本仓库暂未公布实测数据）。参与机构：清华大学（Tsinghua University）。
- 未来计划｜计划中｜残余应力测量：计划采用中子衍射测量材料内部的残余应力分布，进一步评估数值预测结果（属拟开展的计划合作，不代表已获正式机时或实验审批）。拟合作机构：英国 ISIS 中子与缪子源（ISIS Neutron and Muon Source, UK）、东莞材料基因高等理工研究院（CEAM, Dongguan）。
-->

<a name="evolution"></a><a name="五个阶段的研究演进"></a>

## 03 · 技术演进与版本历史

这项研究沿着一条清晰的问题主线逐步推进。最初我们在轻量级热代理网格中搭建了序列强化学习原型；通过奖励拆解明晰无标定热代理的物理局限后，研究构建了面向固定 N32 的 Abaqus 双层有限元教师架构，并进一步扩展至四种原生轨道数，使主动学习代理与终端奖励 MaskablePPO 均在真实热机械求解下大幅降低了相对传统逐行扫描的终冷变形；进入 Stage 4 后，我们转而排查材料沉积激活与数值离散对教师模型的影响；最终在 Stage 5，研究从“寻找低变形序列”走向“解释变形从何而来”，借助受控扰动与多智能体协作建立了塑性应变场与终冷弯曲的定量联系。

[![两条研究线：从热代理到基于场的机制研究，从常规搜索到人类授权求解与多角色假说审查。](assets/research-portal/light/research-evolution.svg#gh-light-mode-only)](assets/research-portal/light/research-evolution.svg#gh-light-mode-only)
[![两条研究线：从热代理到基于场的机制研究，从常规搜索到人类授权求解与多角色假说审查。](assets/research-portal/dark/research-evolution.svg#gh-dark-mode-only)](assets/research-portal/dark/research-evolution.svg#gh-dark-mode-only)

| 阶段与入口 | 核心科学问题与关键转折 | 主要研究方法 |
|---|---|---|
| [Stage 1 · 早期探索](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/README.md) | 轻量热记忆网格支撑了早期序列 RL 原型探索；奖励拆解厘清了纯热代理的物理局限，推动研究建立“低成本筛选 + FEA 教师”的双层架构。 | 条带环境、工程规则对照与早期 MaskablePPO 原型。 |
| [Stage 2 · 固定 N 优化](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/stage2/fixed-n-optimisation) | 哪些 32 轨序列能在热机械有限元下显著降低变形？强基线奇偶交错、标签修正与跨掩码测试重塑了评价标准。 | 工程规则、Method C、代理筛选、GNN/RL 提案与 ODB 自动提取。 |
| [Stage 3 · 可变 N 与强化学习](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/stage3/variable-n-optimisation-and-rl) | 当轨道数与试件尺寸一起变化，搜索与策略生成如何跨规模工作？经有限元评价的 320 条 PPO 候选序列全部优于对应传统逐行扫描基准（最优降幅 77.6%–87.9%），主动学习代理搜索在四种轨道数下取得当前最低观测位移。 | 主动学习、线图 GNN、下一轨模仿、动作掩码与终端代理奖励 PPO。 |
| [Stage 4 · 物理建模与诊断](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/stage4/physical-modelling-and-diagnostics) | 能否把预分区加热升级为真实材料沉积激活？完整 32 滴激活在求解器中受阻，支承边界与时间分辨率随之成为独立课题。 | 单滴算例、四臂求解器干预与 N24 成对支承对照。 |
| [Stage 5 · 机制发现与智能体科研](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/stage5/agentic-scientific-discovery) | 扫描历史如何经由方向塑性应变场决定终冷弯曲？反序、镜像与双交换揭示了 `C11`–弯曲定量关系及显著的时空抵消。 | 历史数据库分析、受控场量对照与 AgentHub 多角色协同研究。 |

<a name="methodology"></a>

## 04 · 研究方法与计算架构

<a name="question"></a>

### 研究背景与科学问题

激光依次扫过一组既定轨道，每条轨道只扫一次。让控制器学会把所有轨道完整扫完并不困难，真正棘手的是：**能否让它选出一条冷却后变形更小、残余拉应力更低的顺序？**

项目正是从这一工程问题起步的。早期原型向强化学习策略提供轻量级热记忆图与即时步进反馈，快速跑通了完整路径生成，也明确指出了构建高保真热机械物理评价器对于低变形扫描规划的关键作用。

随着推进，全项目凝聚为两个紧密相连的问题：

- **优化问题：在阶乘级的排列空间里，哪些扫描顺序值得消耗一次昂贵的有限元求解？** 我们先后在固定 32 轨以及 12、16、24、40 轨原生模型上，系统检验了工程规则、监督代理、图网络、模仿学习与强化学习策略。
- **物理问题：工件彻底冷却之后，扫描历史究竟在材料内部留下了什么？** 在厘清材料激活与数值步长对模型的影响后，研究通过时间反序、空间镜像与局部交换等受控数值实验，把终态轴向塑性应变场 `PE11` 与有符号弯曲定量联系了起来。本仓库目前已公布的定量结果来自热机械有限元模拟；激光增材制造实验验证（清华大学，2026年6月至今）正在进行中，面向内部残余应力分布的中子衍射测量处于计划合作阶段。

固定轨道位置、材料属性、几何尺寸、力学支承与热载时序后，唯一的设计变量是各条轨道受热的排列顺序 $\pi$ 。可行解数量随轨道数 $N$ 呈阶乘增长：

$$
\pi=(a_1,\ldots,a_N),\qquad \lbrace a_1,\ldots,a_N\rbrace=\lbrace 0,\ldots,N-1\rbrace,\qquad |\Omega_N|=N!,\qquad 32!\simeq2.63\times10^{35}.
$$

围绕这一组合优化与力学机制交织的课题，全项目聚焦三个层次的追问：

1. 哪些工程规则或学习方法，能够在热机械有限元教师模型下给出低变形扫描序列？
2. 路径特征能否保留下一条轨道受热前的局部预热、约束与既有塑性状态？时间反序与空间镜像正好把“感知时间箭头”的物理量与无向几何统计区分开来。
3. 在同一数值背景下，有符号塑性应变场的空间加权能否解释弯曲变化的方向与幅值？两次局部改动叠加时又会产生怎样的非加和交互？

[![示意图：同一组轨道以不同顺序受热，FEA 教师标签反馈到代理筛选过程。](assets/research-portal/light/order-and-teacher.svg#gh-light-mode-only)](assets/research-portal/light/order-and-teacher.svg#gh-light-mode-only)
[![示意图：同一组轨道以不同顺序受热，FEA 教师标签反馈到代理筛选过程。](assets/research-portal/dark/order-and-teacher.svg#gh-dark-mode-only)](assets/research-portal/dark/order-and-teacher.svg#gh-dark-mode-only)

*示意图：改变访问次序会改变各区域的局部预热状态、后续屈服条件与应力重分布，温度、应力和塑性应变的历史彼此耦合演化。* [有限元假设](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/FEA_METHODS.md)

<a name="environment"></a>

### 最初的 RL 问题：一步该让策略决定什么？

将扫描规划建模为强化学习问题，动机很直接：激光每扫完一笔，都会改变工件随后的热状态，进而影响下一笔的决策环境。最初的原型构建在一个受限沉积区域内，把 TWI 字形目标降采样到 64 × 64 网格，向策略输入目标掩码、已扫描掩码和归一化热记忆图三个通道。即便已访问的单元集合相同，访问次序不同也会在第三通道中留下不同的热分布。 [最初研究计划](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/PROJECT_PLAN.md) · [早期实现记录](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/WORK_SUMMARY.md) · [条带环境](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/rl/env_scan.py)

按单个网格点决策的粒度过细，与激光“一笔扫过一条轨道”的实际工艺形态脱节。于是我们将同一竖线上连续的目标网格合并为“条带”（stripe）：策略每步选择一条未访问的条带，环境按固定顺序逐格注入高斯热斑，与零填充的 3 × 3 邻域混合（混合系数 0.08）并按 0.96 的保留系数衰减，整条完成后再返回一次标量奖励。这里的网格值表征计算中的热记忆衰减，用于低成本原型探索，未标定为物理温度或应力。 [条带环境](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/rl/env_scan.py) · [热代理更新](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/core/thermal.py)

借助动作掩码（仅开放合法且未访问的条带；完成全覆盖、用尽合法条带、累计 5 次非法选择或达到 2 倍条带数的步数上限即结束回合），我们用卷积策略的 MaskablePPO 完成了 1,792 个回合训练。评估时，该策略稳定实现了 100% 目标覆盖，并将热代理峰值相对逐行扫描从 0.555 降至 0.512（同期随机策略为 0.292，冷区优先贪心为 0.326）。这一初期基准促使团队对奖励信号结构展开系统诊断，以使策略激励更贴近真实物理变形目标。 [训练入口](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/rl/train_maskable_ppo.py) · [策略对照与训练快照](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/training_results_stripe.md) · [条带原型训练记录（100,000 步）](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/WORK_SUMMARY.md)

更早的 64 × 64 网格原型每步选择一个单元。其[训练脚本](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/0f9b1caeaa76dd9cdfd74fa9b9d560ed328ebdaa/rl/train_maskable_ppo.py)使用种子 42，[逐单元检查点](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/0f9b1caeaa76dd9cdfd74fa9b9d560ed328ebdaa/assets/models/maskable_ppo_twi.zip)记录了 **50,176 步**，训练快照记录了[59 个回合](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/0f9b1caeaa76dd9cdfd74fa9b9d560ed328ebdaa/training_results.md)。这次运行与工作总结所记的 100,000 步条带训练分开统计，二者都不计入 Stage 3。

[![示意目标、已访问和热记忆三个通道，旁列条带合法性条件。](assets/research-methods/light/environment.svg#gh-light-mode-only)](assets/research-methods/light/environment.svg#gh-light-mode-only)
[![示意目标、已访问和热记忆三个通道，旁列条带合法性条件。](assets/research-methods/dark/environment.svg#gh-dark-mode-only)](assets/research-methods/dark/environment.svg#gh-dark-mode-only)

<a name="reward"></a>

### 奖励信号诊断与向物理评价的演进

为了定量分析各激励项对早期条带策略的影响，Stage A 将 1,792 回合快照中使用的初版综合奖励（按累计覆盖率加 1.0，扣除整图热方差 0.5 与峰值 0.1，以倒数形式奖励较小的局部温差 0.25 与较弱的热点聚集 0.2，非法选择扣 100 分）重构为独立记录的分项结构：合法动作的新增覆盖与最终完成单独计分，热峰值、热方差、局部再热与移动代价各自记录；非法动作走独立分支扣 5 分（预留的支撑风险项在该版中权重为零）。 [条带快照的奖励代码](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/79a2dc270d9b7339ece29355239d89b350959b81/rl/env_scan.py) · [分项奖励首次实现](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/080550238dee388647cc734369ad087e085cf309/core/reward.py) · [奖励实现](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/core/reward.py) · [奖励分项表](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/assets/models/diagnostics_reward_terms_contribution_summary.csv)

| 奖励分项 | 默认权重 | 合法动作下读取的代理量 |
|---|---:|---|
| 覆盖 / 完成 | +1 / +8 | 本步覆盖了新网格 / 最终实现全覆盖 |
| 热峰值 / 方差 | −0.8 / −1.0 | 动作后目标区域热图的最大值与方差 |
| 局部再热 | −1.2 | 代表格周围有效窗口中动作前的平均热量 |
| 移动代价 | −0.3 | 相邻两次动作中心距离除以网格对角线长度 |

在 20 条掩码随机轨迹（种子 100–119）上的分项拆解表明，**覆盖与完成占据了绝对回报总量的 68.7%**，热惩罚占 25.1%，移动代价占 6.2%。同时，平均包含 15.89 格（范围 4–24 格）的单条带动作单独执行时都会把热峰值推高约 0.4803，不同候选之间的标准差仅为 **0.0001**，因此单步热峰值提供的选轨区分度有限，策略更倾向于低移动代价的局部邻近扫描（早期窗口相邻率为 **0.944**，随机策略为 0.059，距离感知规则为 0.000）。 [奖励诊断](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/assets/models/diagnostics_reward_signal_summary.txt) · [孤立条带试验](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/assets/models/diagnostics_stripe_action_impact_summary.txt) · [局部聚集诊断](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/assets/models/diagnostics_policy_clustering_summary.txt)

<details>
<summary>早期热代理环境迭代记录（权重标定、动作粒度与前瞻选择器诊断）</summary>

- **重标定权重**：将局部再热权重提高至 1.44、移动权重调至 0.45 后，距离感知规则相对随机策略的回报差从 75.743 扩大到 102.647。 [权重标定](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/assets/models/reward_calibration_interpretation.txt)
- **细化动作粒度**：将条带切分为六段，或让动作同时决定条带、起点与长度并测试方向原语（directional primitive），均实现了全覆盖且零非法动作；固定六段 PPO 冒烟测试的总回报相对随机提升 +0.6%，方向原语将平均受影响格数从 2.67 降至 1.91，热项回报占比为 0.227（对比 0.261）。 [分段动作对照](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/assets/models/variable_segment_diagnostics_summary.txt) · [六段动作策略评价](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/assets/models/ppo_smoke_segment6_verdict.txt) · [方向动作对照](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/assets/models/directional_primitive_action_verdict.txt)
- **前瞻选择器诊断（4 月 22 日记录）**：对 11 通道预览结构（3 张状态图、4 张候选预览图、4 张评分图）的辨别力检验显示，预览最低分与全局最冷选择的一致率为 0.525，平均分差 0.0292（第十百分位为 0）；将候选前缀续推至终局后，第一、二名中位分差由前段 0.751 收敛至中段 0.215、后段 0.036（全程中位 0.214，跨重启成对排序一致率 0.556；数值保存于同期诊断报告中）。基于该诊断，团队停止纯热代理下的选择器训练，转入基于有限元反馈的建模阶段。 [4 月 22 日诊断记录](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/TODAY_SUMMARY_2026-04-22.md)

</details>

上述诊断形成了清晰的工程判断：**要稳定降低冷却后的工件变形，必须引入热机械物理反馈，而非在无标定热代理上继续调参。** 研究由此转向双层 FEA 教师架构。

[![20 条掩码随机轨迹中绝对奖励的覆盖与完成、热、移动占比分别为 68.7%、25.1%、6.2%，下栏标明后期终端奖励。](assets/research-methods/light/reward.svg#gh-light-mode-only)](assets/research-methods/light/reward.svg#gh-light-mode-only)
[![20 条掩码随机轨迹中绝对奖励的覆盖与完成、热、移动占比分别为 68.7%、25.1%、6.2%，下栏标明后期终端奖励。](assets/research-methods/dark/reward.svg#gh-dark-mode-only)](assets/research-methods/dark/reward.svg#gh-dark-mode-only)

<a name="bilevel"></a>

### 双层架构：把有限元预算花在刀刃上

热代理可以低成本评估大量状态转移，而一次 Abaqus 热机械耦合分析必须从头积分完整加热与冷却周期。双层架构让二者各司其职，通过 LDED 适配器以“完整排列 + 几何与工艺元数据”作为接口。在首个 N32 适配器协议中，工作面为 100 × 40 mm，扫描覆盖区为 96 × 36 mm，轨距 3 mm、单轨长 36 mm，按 10 mm/s 名义扫速换算每轨 3.6 s（后文 N40 教师对应独立的二维试条几何与时序）。 [适配器协议](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/docs/lded_fea_teacher_pipeline.md)

为了让有限的求解算力尽快暴露热代理的可靠域与盲区，首批导出的 **46 条 N32 序列**采用分层抽样：7 条工程锚点、10 条代理高分、5 条代理低分、8 条代理难分高下的模糊样本、8 条多样随机排列与 8 条局部扰动排列。在这 46 条序列上，旧热代理峰值全都饱和在 1.0，终态方差也几乎一致（约 0.054540）——锚点与模糊样本恰好成了揭露廉价排序盲区的探针。外层 Abaqus 完成求解并提取真实位移、塑性与应力后，再反向校准内层筛选模型，指导下一批算力分配。 [导出样本组成](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/assets/fea_teacher_pool_lded_32track/fea_teacher_pool_summary.txt) · [适配器协议](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/docs/lded_fea_teacher_pipeline.md)

早期的掩码教师**设计稿**曾构想一种密集 + 终端混合奖励：回合中扣除移动与近期邻轨热代价，终局相对同掩码基线评估归一化位移（该三维构想中记为 U3）、`PEEQ > 0.002` 塑性区、残余 Mises 应力与预热方差。实际落地到二维平面应变生产模型后，标签统一采用竖向分量 `U2`；Stage 3 真正训练的 `MaskablePPO` 更是把合法中间步奖励置零，让策略纯粹围绕整条序列的终端物理代理排名展开学习。 [掩码奖励设计稿](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/docs/stage2_reward_design_masked_teacher.md)

[![双层架构中内层筛选排列，外层稀疏调用教师，并列出 46 条首批导出的六类抽样。](assets/research-methods/light/bilevel.svg#gh-light-mode-only)](assets/research-methods/light/bilevel.svg#gh-light-mode-only)
[![双层架构中内层筛选排列，外层稀疏调用教师，并列出 46 条首批导出的六类抽样。](assets/research-methods/dark/bilevel.svg#gh-dark-mode-only)](assets/research-methods/dark/bilevel.svg#gh-dark-mode-only)

<a name="teacher"></a>

### 一条扫描序列如何转化为可靠的 Abaqus 物理标签

要把有限元结果当作机器学习的训练标签，四个环节必须严格对齐：案例身份、几何模型、载荷时序与指标定义。在可变轨道数原生系列中，每种轨道数都从独立的基准 CAE 与脚本出发，按排列次序将对应的物理分区映射到各个加热步。当 $N$ 取 12、16、24、40 时，二维试条长度依次为 28、36、52、84 mm（厚度均为 3 mm），网格规模相应为 336、432、624、1,008 个 CPE4T 耦合单元——换一个 $N$，不仅输入长度变了，底层物理试件的几何尺度也随之改变。 [原生案例生成器](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/scripts/stage3/generate_probe60_from_sanity_base_nogui.py) · [模型及支承](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/FEA_METHODS.md)

以记录最完整的 N40 `pilot/RES0` 为例：预分区 SS316L 平面应变条带采用随温度变化的材料参数，每条选中轨道体加热 0.2 s、轨间冷却 3.4 s，全部扫描结束后终冷 1,200 s，力学支承与热边界贯穿全程。每次作业都将排列编号、输入卡、支承集合与作业身份绑定保存；确认跑完终冷末帧后，再从 ODB 提取节点 `U2`、塑性应变与残余应力，并将原始物理量与后续排序分数分开存储。 [ODB 评价记录](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/docs/stage3/runs/run_08_variable_n_probe60_odb_teacher_validation/RUN_08_VARIABLE_N_PROBE60_ODB_TEACHER_VALIDATION_REPORT.md) · [模型及支承](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/FEA_METHODS.md) · [模型与可靠性](#fea)

早期 N32 `multilag` 作业给出了一个切身的工程教训：全部 32 个扫描步顺利完成，作业却在最终冷却刚开始时中止；由于原输入关闭了 restart 写出，既无法从末扫描步续算，也拿不到终冷位移标签。修订输入加入 10 s 冷却过渡并通过 datacheck 启动运行，而只有真正拿到完整终冷末帧，一条序列才能进入物理排名。打通物理标签的稳定生产后，第一个真正的问题摆在了面前：在固定几何上，学习方法到底能不能跑赢经典工程规则？ [原作业与重启记录](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/eca63f11c88a533d61e50b40e8da400d90fe5e40/docs/abaqus_teacher_production_run_notes.md)

[![以示意排列 (2,0,1) 展示轨道到加热事件的映射，以及求解完成、终态帧身份和字段提取的检查流程。](assets/research-methods/light/teacher.svg#gh-light-mode-only)](assets/research-methods/light/teacher.svg#gh-light-mode-only)
[![以示意排列 (2,0,1) 展示轨道到加热事件的映射，以及求解完成、终态帧身份和字段提取的检查流程。](assets/research-methods/dark/teacher.svg#gh-dark-mode-only)](assets/research-methods/dark/teacher.svg#gh-dark-mode-only)

<a name="search"></a>

### 固定 N（N32）：找准物理排序目标，发现非直观低变形序列

#### 工程规则、图模型与关键的标签修正

在固定 32 轨的同一物理模型上，不同算法与经典工程规则得以正面较量。经典基线包括逐行扫描（raster）、奇偶交错（odd–even）、中心向外（center-out）、边缘向内（edge-in）与贪心最大最小间距（greedy maximin）；我们同时设计了启发式策略 Method C，按空间间隔、近期受热邻轨与全局分散度为剩余合法轨道打分。对比既覆盖完整 32 轨，也延伸到完全一致的活动掩码（直接裁切既有排列与在剩余轨道上重跑规则会得到不同结果）。 [Stage 2 归档总结](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/426d75547c6cd3e5550e2d9d7511c6e9f7bd8854/docs/stage2/STAGE2_FINAL_SUMMARY.md) · [关键结果表](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/426d75547c6cd3e5550e2d9d7511c6e9f7bd8854/docs/stage2/STAGE2_KEY_RESULTS_TABLE.csv)

Stage 2 本地归档还保留了三组筛选记录。Method C 的 241 条代理评分对应 163 种排列，RL 组件 v2 隔夜筛选的 1,530 条记录对应 1,500 种，RLU2 保守筛选的 1,578 条记录对应 1,578 种。各池按实际排列分别去重，筛选规模与下文的有限元评价规模分开统计。

这一阶段最深刻的体会是：**评价目标如何定义，直接决定优化器把算力带向何处。**

- 仅在终态目标中加入预热检查点，同一批 48 条序列的榜首就从 `mc_extra_001` 换成了 `mc_extra_016`，Method C 在前十中的席位也从 10 条降为 9 条。
- 在学习路线上，我们并行探索了两类建模方式：面向完整序列筛选的图回归与成对排序（如 Run44 中以均方误差回归教师指标的均值池化 GCN、GraphSAGE，以及学习候选优劣 logits 的成对 GraphSAGE），以及面向逐步决策的前缀模仿（由专家前缀预测下一轨，但自主生成时早期偏差会逐级放大）。
- 当 Run32 的 20 条入选序列在代理分与教师内部分之间的 Spearman 相关仅为 **0.0301** 时，团队没有盲目加大数据，而是回查了标签提取脚本。后续 Run59a 的标签核查发现早期位移分数含有位移模量。在该次核查中，旧 `predicted-U` 与纯净竖向分量 `pure U2` 的 Spearman 相关竟然低至 **−0.4121**。改用修正标签重训后，历史验证相关性跃升至 **0.9286**。正是在这次关键修正后的候选生成与教师评价中，Run63 的 `RLU2M_A28_V01` 达到了 **47.092337 µm**。 [归档实现与案例来源](docs/METHOD_LINEAGE.md) · [Stage 2 归档总结](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/426d75547c6cd3e5550e2d9d7511c6e9f7bd8854/docs/stage2/STAGE2_FINAL_SUMMARY.md) · [关键结果表](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/426d75547c6cd3e5550e2d9d7511c6e9f7bd8854/docs/stage2/STAGE2_KEY_RESULTS_TABLE.csv)

#### N32 教师评价标准与核心结果

修正后的 Stage 2 评价体系以 **pure U2**（参考区域 $x\geq 0.004$ m 内终冷节点竖向位移 U2 的极差）为核心目标，以 `PEEQ` 的 P99 分位作为塑性护栏，并跟踪无量纲顶带拉伸主应力指标 `SurfaceT`（由归一化分位数与超限占比构成）。

| N32 扫描策略 / 候选 | FEA 终态 pure U2（µm） |
|---|---:|
| 逐行扫描（Raster, left → right） | 985.8571 |
| 奇偶交错（Odd–even interlaced） | 99.7175 |
| 中心向外（Center-out） | 1135.5641 |
| 边缘向内（Edge-in） | 1011.5247 |
| 贪心最大最小间距（Greedy maximin） | 148.75257 |
| **RLU2M_A28_V01** | **47.092337** |

这组结果给出三个清晰结论：首先，**奇偶交错本身就是极强的工程基线**（99.72 µm，较逐行扫描降低 89.9%）；在六组相同掩码对照中，Method C 五次优于逐行扫描，同时高于最强确定性基线。其次，在完整 32 轨可比数据中，来自学习辅助 GNN/RL 联合搜索家族的候选 `RLU2M_A28_V01` 将终冷竖向位移极差相对逐行扫描降低 **95.2%**、相对奇偶交错进一步降低 **52.8%**（47.09 对 99.72 µm，对应 234 条 GNN/RL 家族候选与 9 条工程基线的不同评价池规模，体现了扩大候选搜索预算后可触及的更低变形区间）。最后，将完整 32 轨的位移阈值（78.362 µm）直接迁移到 40 个掩码裁剪工况时，PEEQ 阈值满足率为 28/40、联合满足率为 0/40，表明工程阈值需随活动几何域同步标定。

在 N32 上看到显著降变形潜力后，更现实的问题随之而来：换一个试件尺寸和轨道数，这套学习与搜索框架还能奏效吗？ [关键定量记录](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/426d75547c6cd3e5550e2d9d7511c6e9f7bd8854/docs/stage2/STAGE2_KEY_RESULTS_TABLE.csv) · [逐排列 N32 历史数据](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_run_78_final_evidence_freeze_package/FROZEN_stage3_combined552_plus_N32_teacher_dataset.csv)

[![N32 修正指标下各策略终态位移极差；odd–even 是强工程对照，各家族评价预算不同。](assets/research-portal/light/fixed-n-comparison.svg#gh-light-mode-only)](assets/research-portal/light/fixed-n-comparison.svg#gh-light-mode-only)
[![N32 修正指标下各策略终态位移极差；odd–even 是强工程对照，各家族评价预算不同。](assets/research-portal/dark/fixed-n-comparison.svg#gh-dark-mode-only)](assets/research-portal/dark/fixed-n-comparison.svg#gh-dark-mode-only)

<a name="learning"></a>

### 可变 N：从主动学习代理、图模型、模仿学习到 PPO

走出固定 N32 后，轨道数 $N$ 与试件物理长度同步变化。Stage 3 为 N12、N16、N24、N40 分别建立了原生有限元教师，并在 Probe60 中为每种轨道数分配 15 条初始排列。我们围绕“有限 Abaqus 预算下的搜索效率”比较了几类方法。对于完整排列回归器，用留一 N 排序相关性检验跨规模迁移，用 top-k 重合数检验池内头部找回能力：

- **主动学习与树模型代理**：监督代理读取完整排列、轨道数 $N$ 及跳距等特征预测教师目标，主动学习再把每轮算力均衡分配给高预测分、模型分歧大、结构新颖和标定对照样本。在早期 60 例探针中，基于家族与手工特征的 ExtraTrees 预测复合目标 `target_reward_mean_all`，取得 **0.76786** 的留一 N 宏平均 Spearman 相关与 **3.75** 的前五平均重合数（后续围绕这四个 $N$ 的多轮迭代使重心逐步转向域内精细筛选）。 [Probe60 验证](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/docs/stage3/runs/run_11_variable_n_surrogate_reward_model_validation/RUN_11_VARIABLE_N_SURROGATE_REWARD_MODEL_VALIDATION_REPORT.md) · [教师预算分配](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/docs/stage3/runs/run_23_combined108_active_learning_coverage_calibration_design/RUN_23_COMBINED108_ACTIVE_LEARNING_COVERAGE_CALIBRATION_DESIGN_REPORT.md)
- **线图 GNN 完整序列回归**：早期名为“graph pointer”的 Run06b 实为未训练的启发式探针（`training_performed=false`）；Run26 单独训练了图奖励回归器（`combined108`）。这里的 GNN 用含位置与访问时刻在内的 9 个节点特征编码每条轨道，沿空间相邻线图传递 3 层消息，均值池化后拼接 10 个全局特征，以 Adam 和 smooth L1 损失回归标量奖励。它在 `combined108` 上拿到 0.8165 的留一 N 宏平均 Spearman（前五重合均值 2.0）；扩充到 `combined172`（Run29）时，ExtraTrees 达到 **0.8451**，GNN 为 **0.7445**。在数百条样本的稀缺物理数据下，图结构能自然表达拓扑，却未必胜过精心构造的表格式树集成。 [启发式探针](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/src/experiments/run_06b_variable_n_graph_pointer_policy_probe_training.py) · [Run26 训练代码](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/scripts/stage3/run_26_gnn_graph_pointer_policy_candidate_generation.py) · [Run29 比较](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/docs/stage3/runs/run_29_combined172_surrogate_gnn_hybrid_policy_update_and_candidate_generation/RUN_29_COMBINED172_SURROGATE_GNN_HYBRID_POLICY_UPDATE_AND_CANDIDATE_GENERATION_REPORT.md)
- **带掩码的下一轨模仿（PointerPolicy）**：Run26 沿用“Graph Pointer”归档名的原型中，实际训练的 `PointerPolicy` 是一个简洁的掩码行为克隆基线——由共享 MLP（10 → 64 → 64 → 1，ReLU 激活）读取位置、已访问状态、上一步轨道和步数等 10 维特征逐轨评分（无图注意力，也不编码完整前缀顺序）。训练 30 个 epoch，以真实前缀监督下一步交叉熵，按 `0.25 + 1.75 × 整条排列奖励` 加权，生成时再自主滚动推进。（紧随其后的 Run27 64 条教师评价来自此前的 Run23/24 候选清单，而非 Run26 的单步采样。） [Run26 训练代码](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/scripts/stage3/run_26_gnn_graph_pointer_policy_candidate_generation.py) · [Run27 教师评价批次](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/docs/stage3/runs/run_27_shortlist64_odb_teacher_validation/RUN_27_SHORTLIST64_ODB_TEACHER_VALIDATION_REPORT.md)

[![对比基于规则的选轨、整条排列回归、条件前缀模仿和终端奖励策略训练。](assets/research-methods/light/algorithms.svg#gh-light-mode-only)](assets/research-methods/light/algorithms.svg#gh-light-mode-only)
[![对比基于规则的选轨、整条排列回归、条件前缀模仿和终端奖励策略训练。](assets/research-methods/dark/algorithms.svg#gh-dark-mode-only)](assets/research-methods/dark/algorithms.svg#gh-dark-mode-only)

<details>
<summary>查看 PPO 之前的 14 轮候选搜索</summary>

在 Run12–Run73 的 14 份候选评分表中，代理回归、GNN 与混合筛选共留下 **127,111 条评分记录**。按轨道数和完整排列跨轮去重后，共有 **108,891 种组合**。同一序列可以在模型更新后重新评分。下列数字统计每轮表中的行数，包含 N32 辅助候选，与 PPO 候选池及有限元评价分开统计。

- [Run12 (5,055)](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_run_12_offline_surrogate_screened_candidate_generation/run12_candidate_pool_scored.csv) · [Run18 (7,303)](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_run_18_combined80_surrogate_screened_candidate_generation/run18_candidate_pool_scored.csv) · [Run23 (7,651)](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_run_23_combined108_active_learning_coverage_calibration_design/run23_candidate_pool_scored.csv) · [Run26 (6,277)](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_run_26_combined108_gnn_graph_pointer_policy_candidate_generation/run26_gnn_candidate_pool_scored.csv)
- [Run29 (7,273)](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_run_29_combined172_surrogate_gnn_hybrid_policy_update_and_candidate_generation/run29_hybrid_candidate_pool_scored.csv) · [Run33 (9,600)](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_run_33_combined172_plus_N32_balanced_surrogate_gnn_candidate_generation/run33_candidate_pool_scored.csv) · [Run38 (8,952)](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_run_38_combined204_and_combined204_plus_N32_model_update_candidate_generation/run38_candidate_pool_scored.csv) · [Run43 (9,000)](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_run_43_combined264_constrained_N24_N40_reward_balanced_candidate_generation/run43_candidate_pool_scored.csv)
- [Run48 (11,000)](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_run_48_combined296_stricter_constrained_N24_N40_candidate_generation/run48_candidate_pool_scored.csv) · [Run53 (13,000)](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_run_53_combined328_calibrated_N24_N40_batch64_candidate_generation/run53_candidate_pool_scored.csv) · [Run58 (11,000)](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_run_58_combined392_model_update_N24_N40_evidence_freeze_and_N40_focused_candidate_generation/run58_candidate_pool_scored.csv) · [Run63 (10,000)](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_run_63_combined432_model_update_N24_N40_evidence_freeze_and_N12_N16_recovery_candidate_generation/run63_candidate_pool_scored.csv)
- [Run68 (12,000)](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_run_68_combined480_model_update_smallN_recovery_candidate_generation/run68_candidate_pool_scored.csv) · [Run73 (9,000)](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_run_73_combined520_model_update_final_smallN_diagnostic_candidate_generation/run73_candidate_pool_scored.csv)

</details>

<a name="ppo-training"></a>

#### MaskablePPO 的环境设计与终端代理奖励

按五次训练各自最后保留的检查点统计，Stage 3 的 MaskablePPO 共记录 **1,162,208 个环境交互步**。策略每步选择一条扫描轨道，完成整个扫描顺序后才获得代理评分。我们从生成的候选序列中选出 **320 条**，用 Abaqus 计算终冷响应。

<details>
<summary>查看训练步数、候选评分和有限元评价的统计依据</summary>

| 训练记录 | 轨道数 | 步数 |
| --- | --- | ---: |
| [v01 混合训练](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_ppo_rl_lam_fea_addendum_v01/ppo_training/reports/ppo_training_summary.json) | 12 / 16 / 24 / 40 | 200,352 |
| [v02 定向训练](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_ppo_rl_lam_fea_addendum_v02_targeted_N24_N40/ppo_training_v02/v02_ppo_training_summary.json) | 24 | 300,032 |
| [v02 K2 续训后](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_ppo_rl_lam_fea_addendum_v02_targeted_N24_N40/stageK2_n40_completion/tables/stageK2_n40_training_summary.json) | 40 | 500,384 |
| [v03 中断时的检查点](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_ppo_rl_lam_fea_addendum_v03_lex_primary_N24_N40/ppo_training_v03/v03_ppo_training_summary.json) | 24 | 100,000 |
| [v03 短程训练](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_ppo_rl_lam_fea_addendum_v03_lex_primary_N24_N40/ppo_training_v03/v03_ppo_training_summary.json) | 40 | 61,440 |

v01 的训练种子为 20260623，v02 和 K2 为 20260624，v03 为 20260627。N40 的 500,384 步已包含原检查点的 100,000 步和[续训的 400,384 步](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/docs/stage3_ppo_rl_lam_fea_addendum_v02_targeted_N24_N40/PPO_V02K2_N40_COMPLETION_AND_BATCH32_REPORT.md)。v03 的 N24 训练中断，按保存的 100,000 步计。未运行的种子和早期条带原型均不计入总数。

**从回合到候选。** 内部评估让策略完整走完一次排列，候选生成则为筛选保存代理评分。下表将两类记录分列，点击数字可查看原表。

| 批次 | 评估回合 | 评分记录 | 池内不同排列 |
| --- | ---: | ---: | ---: |
| v01 | [160](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_ppo_rl_lam_fea_addendum_v01/ppo_training/tables/ppo_internal_eval_orders.csv) | [2,112](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_ppo_rl_lam_fea_addendum_v01/ppo_candidate_generation/rollout_pool/ppo_generated_rollout_pool.csv) | 1,094 |
| v02 | [402](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_ppo_rl_lam_fea_addendum_v02_targeted_N24_N40/ppo_training_v02/tables/v02_internal_eval_by_N_seed.csv) | [1,026](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_ppo_rl_lam_fea_addendum_v02_targeted_N24_N40/candidate_generation_v02/rollout_pool/v02_ppo_rollout_pool.csv) | 943 |
| K2 | [501](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_ppo_rl_lam_fea_addendum_v02_targeted_N24_N40/stageK2_n40_completion/tables/stageK2_n40_internal_eval_by_seed.csv) | [3,001](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_ppo_rl_lam_fea_addendum_v02_targeted_N24_N40/stageK2_n40_completion/rollout_pool/stageK2_n40_ppo_rollout_pool.csv) | 2,998 |
| v03 | [2,002](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_ppo_rl_lam_fea_addendum_v03_lex_primary_N24_N40/ppo_training_v03/tables/v03_internal_eval_by_N_seed.csv) | [282](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_ppo_rl_lam_fea_addendum_v03_lex_primary_N24_N40/candidate_generation_v03/rollout_pool/v03_ppo_rollout_pool.csv) | 282 |

四批共记录 **3,065 个完整内部评估回合**。候选池的 **6,421 条评分记录**对应 **5,317 种不同的轨道数与顺序组合**。两类记录有重叠。例如，K2 的 501 种内部评估排列全部出现在 N40 候选池里，该池有 16 条入选该批有限元评价。

**从候选到有限元评价。** 扩充时复用上述 5,317 种组合，再用 v01 检查点为 N12 和 N16 补采 118 条，其中 65 种组合是新增的。最终的[扩充候选池](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_ppo_final_expansion_224_to_320/rollout_pools/ppo_final_expansion_rollout_pool.csv)有 **5,435 条带代理评分的记录**。按轨道数和实际扫描顺序（`n`、`order_json`）去重，得到 **5,382 种组合**。从中选出的 [224 条序列](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/docs/stage3_ppo_final_expansion_224_to_320/PPO_FINAL_EXPANSION_STAGEV_ODB_TEACHER_METRIC_EXTRACTION_REPORT.md)与前三批各 32 条序列合计构成 320 条 PPO 有限元评价记录。

**跨轨道数探索。** Stage Y 在原策略的 40 个动作中屏蔽多余动作，得到 [2,048 条不同的 N32 代理评分序列](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_policy_extrapolation_N32_N64_predicted_optima/rollouts/N32_policy_inference_rollout_pool.csv)。Stage Y2 从其中的 [173 条种子序列](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_policy_lift_N64_from_N32_PPO_motifs/tables/N32_seed_orders_for_N64_lift.csv)映射出 [1,905 条不同的 N64 候选](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_policy_lift_N64_from_N32_PPO_motifs/tables/N64_policy_lift_generated_pool.csv)。N64 沿用 N32 的扫描组织方式，没有直接运行 64 动作策略。这两项探索均未增加训练步数或 Abaqus 评价。

</details>

- **状态表示与稀疏终端奖励（v01）**：观测统一填充到 483 维（归一化的 $N$、步数、上一步轨道，40 个已访问标志、40 个合法标志以及 40 个轨道槽各 10 维特征）。动作掩码屏蔽重复与填充槽位，显式非法动作以 −100 终止。所有合法但未完成的中间步奖励为 **0**；序列完成后由监督回归器给出截断后的终端奖励，v01 训练累计 200,352 步，续训日志记录了 4,394 个完整回合。一个有意思的结构线索在于：同一 $N$ 下，合法前缀 `(0, 1, 2)` 与 `(1, 0, 2)` 向策略呈现的观测向量完全相同，而终端评分器仍能读到完整先后顺序——这为后续引入真正编码时序历史的策略网络提供了明确切入点。 [排列环境](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/stage3_ppo_rl_lam_fea_addendum_v01/src/ppo_scan_order_env.py) · [终端奖励实现](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/stage3_ppo_rl_lam_fea_addendum_v01/src/ppo_surrogate_env_wrapper.py)
- **多目标排名奖励与迭代（v01 → v03）**：v01 先将各教师物理量按同 $N$ 名次转化为越大越好的分数，构造 `reward_lex_u2_peeq_surfacet`（U2 分 + 0.1 × PEEQ 分 + 0.01 × 拉伸分，次项仍可能微调标量次序），按验证排序相关性选定 `HistGradientBoostingRegressor` 作为代理评价器。随后 v02 针对 N24 和 N40 开展固定 $N$ 训练；v03 构造带 top-k 奖励的词典序目标与基于历史百分位的软惩罚门控（作为训练偏好而非硬性工程准入）。Stage W 依据有限元计算得到的 `(U2, PEEQ, SurfaceT)`，按字典序对 320 条 PPO 候选序列升序排名。 [v01 排名目标](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/stage3_ppo_rl_lam_fea_addendum_v01/src/surrogate_reward_targets.py) · [回归器选择](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_ppo_rl_lam_fea_addendum_v01/surrogate_reward_model/reports/surrogate_reward_model_selection_audit.json) · [训练记录](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_ppo_rl_lam_fea_addendum_v01/ppo_training/reports/ppo_training_summary.json) · [固定 N 训练](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_ppo_rl_lam_fea_addendum_v02_targeted_N24_N40/ppo_training_v02/v02_ppo_training_summary.json) · [v03 目标与门控](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/stage3_ppo_rl_lam_fea_addendum_v03_lex_primary_N24_N40/scripts/stageP_v03_prepare_teacher_dataset.py) · [扩展批次筛选](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/stage3_ppo_final_expansion_224_to_320/scripts/stageT_select_final_expansion_224_candidates.py) · [Stage W 排名](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/stage3_ppo_final_pool_320_analysis/scripts/stageW_final_ppo_pool_320_analysis.py)

#### 分层奖励设计与 PPO 门控

仅凭较低的拉应力代理值，能选出变形较小的扫描顺序吗？在 552 条原生有限元记录中，按轨道数分组比较，**15 条序列的 SurfaceT 较低，终冷 U2 极差却较大**，另有 6 条恰好相反。 [分组规则与分析结果](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/paper_figures/section_3_3_reward_hierarchy/section_3_3_reward_hierarchy_summary.md?plain=1#L28-L76)

因此，分层奖励先看终冷变形。U2 极差越过筛选阈值时，低等效塑性应变（PEEQ）带来的奖励随之减少。只有变形和塑性两项都满足筛选条件，较低的 SurfaceT 才能加分。两项分别计罚，超出阈值越多，扣分越多。

动作掩码决定下一步可以选哪条轨道，奖励门控决定如何给完整序列评分。对入选序列，还要检查求解是否完成、ODB 数据能否正确提取，才能把有限元结果纳入对照。这些检查不用于判定实物安全。

<details>
<summary>查看分层奖励公式及 v03 的实现方式</summary>

在同一轨道数 $N$ 下，对扫描顺序 $\pi$，用 $c_U,c_P,c_T$ 分别表示终冷 U2 极差、最大 PEEQ 和全场拉应力代理量 SurfaceT 的组内归一化代价，越小越好。省略 $N$ 和 $\pi$ 后，分层设计可写为

$`\begin{aligned}
R_{\mathrm{design}} &= 1-c_U\\
&\quad +\lambda_P G_U(1-c_P)\\
&\quad +\lambda_T G_U G_P(1-c_T)\\
&\quad -\Phi_U-\Phi_P
\end{aligned}`$

$`\Phi_j=\eta_j\max(0,c_j-\tau_j),\quad j\in\{U,P\}.`$

门控因子 $G_U$ 和 $G_P$ 分别反映变形与塑性是否满足筛选条件。 $\lambda_P,\lambda_T$ 分别调节塑性项和拉应力项的奖励。每项代价超过同组阈值 $\tau_j$ 后，惩罚 $\Phi_j$ 按超出量以斜率 $\eta_j$ 线性增加。

**v03 的监督目标。** 实际实现采用排名分和软门控。在 N24 和 N40 各自的训练组内，`reward_u2_guarded_v03` 按 0.72、0.20、0.08 加权 U2、PEEQ 和 SurfaceT 的排名分。最大 PEEQ 排在前 55% 之外时，U2 项乘以 0.55。U2 极差排在后半区时，PEEQ 项乘以 0.45。只有 U2 进入前 50% 且 PEEQ 进入前 60%，才计入 SurfaceT 分。若 SurfaceT 进入前 25% 而 U2 落在后半区，额外扣 0.35 分。最后将目标值截断到 $[0,1]$。

**v03 的 PPO 终端评分。** 代理模型分别对词典序排名、上述门控目标和追赶历史最优值给出保守预测，按 0.6、0.3、0.1 加权。若词典序预测高于 0.70 而门控预测低于 0.45，再扣 0.20 分。有分类器时，它会估计候选在 U2 或词典序排名中进入前 25% 的概率。终端评分中，修正得分占 70%，该概率占 30%。这些训练阈值与前述 552 例的描述性分组标准不同。

[门控目标](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/stage3_ppo_rl_lam_fea_addendum_v03_lex_primary_N24_N40/scripts/stageP_v03_prepare_teacher_dataset.py#L202-L256) · [终端评分](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/stage3_ppo_rl_lam_fea_addendum_v03_lex_primary_N24_N40/src/v03_lex_primary_reward_interface.py#L61-L85)

</details>

<a name="ppo-benchmark"></a>

#### 872 例有限元评价：工程基准与跨方法对照

在四个原生轨道数上，原生有限元教师统一提取终冷全域节点 `U2` 极差、最大 `PEEQ` 以及全场应力换算得到的拉伸代理量 `SurfaceT`（以应力单位报告，不设几何表面筛选；比较严格限定在同一 $N$ 与同一指标下，另有 **332 条历史 N32** 按 Stage 2 标准单列）。Run78 归档了原生 **combined552**，加上 PPO 附录的 320 例有限元计算结果，共计 872 条有限元评价，对应 **862 种不同的 `(N, order)` 组合**。在相同轨道数量、物理模型与指标定义下，将两类学习方法与对应的传统逐行扫描基准（`A01_raster_left_to_right`）并列对照如下：

| 轨道数 $N$ | 传统逐行基准（`A01`）U2（µm） | PPO 样本数 | PPO 最优 U2（µm） | PPO 较逐行降幅 | 低于逐行基准占比 | 主动学习原生样本数 | 主动学习最优 U2（µm） |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 12 | 131.4299 | 40 | 25.1481 | 80.9% | 40/40 | 78 | 22.0100 |
| 16 | 243.4928 | 40 | 29.5212 | 87.9% | 40/40 | 78 | 29.2608 |
| 24 | 552.3722 | 120 | 94.5350 | 82.9% | 120/120 | 190 | 29.5231 |
| 40 | 1527.0577 | 120 | 341.3935 | 77.6% | 120/120 | 206 | 45.7793 |
| **合计** | — | **320** | — | **77.6%–87.9%** | **320/320** | **552** | — |

在四种扫描轨道数量下，**经过有限元评价的 320 条强化学习候选扫描序列均取得了低于对应传统逐行扫描基准的终冷竖向位移极差。** 各组最优强化学习策略将位移极差降低了 **77.6%–87.9%**，主动学习辅助的代理优化方法则在四种轨道配置下均取得了当前最低观测值（22.0100–45.7793 µm）。

跨方法对比清晰呈现了两类范式在有限元计算预算受限时的尺度特性。在较小轨道数（N12 与 N16）上，最优 PPO 策略已接近主动学习最优解（N12：25.1481 对 22.0100 µm；N16：29.5212 对 29.2608 µm）；在较大轨道数（N24 与 N40）上，成熟的主动学习代理优化保持明显领先（320 条 PPO 序列中有 106 条在 `U2`、`PEEQ`、`SurfaceT` 或元组排名中至少一项进入 552 例原生参考库同 $N$ 前 25%，按相同预算从原生库无放回抽样 10,000 次的参照均值为 163.106 条）。上述结果刻画了经有限元评价的 PPO 候选集相对传统逐行扫描基准与主动学习参考库的表现，并不代表 PPO 超过所有传统工程启发式策略或优于主动学习代理模型，也未单独剥离代理奖励近似与 v01–v03 无序已访问状态编码对 PPO 性能的各自影响。跨边界的 N32 推断与 N64 策略外推保留为探索性记录。

看清了各类学习算法在 872 次求解上的表现后，我们决定把镜头转回教师模型本身：它究竟表达了多少真实物理，又在哪些地方存在数值边界？ [Probe60 验证](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_run_11_variable_n_surrogate_reward_model_validation/best_surrogate_configurations.csv) · [原生数据集](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_run_78_final_evidence_freeze_package/FROZEN_stage3_native_combined552_teacher_dataset.csv) · [带池标识的合表](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_ppo_final_pool_320_evidence_freeze/frozen_tables/FROZEN_combined552_plus_PPO_final_pool_320_analysis_dataset.csv) · [PPO 附录与排名协议](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/docs/stage3_ppo_final_pool_320_evidence_freeze/PPO_FINAL_POOL_320_EVIDENCE_FREEZE_REPORT.md) · [抽样统计](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_ppo_final_pool_320_analysis/tables/ppo_final_pool_320_vs_bootstrap_random_reference_global.csv)

[![按轨道数展示主动学习原生库（552 例）与 PPO 评估池（320 例）的样本规模及各自在 N12、N16、N24、N40 下的最小终冷 U2 极差。](assets/research-portal/light/variable-n-pools.svg#gh-light-mode-only)](assets/research-portal/light/variable-n-pools.svg#gh-light-mode-only)
[![按轨道数展示主动学习原生库（552 例）与 PPO 评估池（320 例）的样本规模及各自在 N12、N16、N24、N40 下的最小终冷 U2 极差。](assets/research-portal/dark/variable-n-pools.svg#gh-dark-mode-only)](assets/research-portal/dark/variable-n-pools.svg#gh-dark-mode-only)

<a name="fea"></a>

### 物理建模与数值可靠性：教师模型能走多远？

优化器只能发掘物理教师所编码的力学世界。Stage 2–3 的教师模型通过向预分区基体施加时序体热载来模拟扫描；在进一步解释物理机制之前，Stage 4 正面回答了两个建模问题：**能否把真实的新增材料沉积（单元激活）引入教师模型？当前预分区教师对支承条件、热边界和时间步长有多敏感？**

Stage 4 用 Abaqus `ModelChange` 测试了真实材料激活路线：先预热基体，再重激活液滴单元并共同加热冷却。单滴算例完成了求解。扩展到 32 滴后，四种配置均提前中止；诊断将演化的自由表面、刚度变化与单元畸变列为可能因素。四臂受控干预清楚记录了中止位置：

| 试验臂 | 数值干预方案 | 求解中止步 |
|---|---|---:|
| A | 原始模型 | 40 |
| B | 引入 ALE 自适应网格 | 42 |
| C | 启用自动稳定化 | 6 |
| D | ALE + 自动稳定化 | 6 |

ALE 将收敛推进了两步，所试自动稳定化设置在第 6 步中止。由于完整 32 滴激活路线尚缺完成的参考解，后续机制研究回到了能够稳定产出可比场量的预分区教师模型。 [四臂求解记录](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/91ef518086cdbea3864b6653285f52b98dcd2d25/Stage-4/CAE/Reports/N32/numerical_stability/run_005/comparison_table.md)

与此同时，一项针对 N24 的成对支承对照（BC-A 与 BC-C，覆盖 10 条完全相同的排列）揭示了可贵的结构稳定性：更换支承后，全域 U2 极差放大了 **2.430–5.525 倍**，两者的排序相关性仍保持在 **0.96364**；看底边位移，原始极差的排序相关为 **0.95152**，经过端点弦线对齐、剥离刚体平移与倾斜后，排序相关性达到 **1.00000**，代表案例 A10 的底边比值也从原始的 8.42880 收敛到 **0.97285**。绝对位移明显依赖装夹，扣除刚体运动后的内禀弯曲排序在成对支承下则高度稳健。 [N24 成对数据 · S4-006/007](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/N24-BC/s4_n24_boundary_recomputation.csv)

[![十对 N24 底边位移极差在端点弦对齐前后的比值；十个弦法向比值都接近一，适用范围限于该组配对支承。](assets/research-portal/light/boundary-alignment.svg#gh-light-mode-only)](assets/research-portal/light/boundary-alignment.svg#gh-light-mode-only)
[![十对 N24 底边位移极差在端点弦对齐前后的比值；十个弦法向比值都接近一，适用范围限于该组配对支承。](assets/research-portal/dark/boundary-alignment.svg#gh-dark-mode-only)](assets/research-portal/dark/boundary-alignment.svg#gh-dark-mode-only)

[![N40 预分区截面示意：84 × 3 mm，体热载逐区访问，两端支承自由度不同。](assets/research-portal/light/teacher-section.svg#gh-light-mode-only)](assets/research-portal/light/teacher-section.svg#gh-light-mode-only)
[![N40 预分区截面示意：84 × 3 mm，体热载逐区访问，两端支承自由度不同。](assets/research-portal/dark/teacher-section.svg#gh-dark-mode-only)](assets/research-portal/dark/teacher-section.svg#gh-dark-mode-only)

**Run009 所用 N40 `pilot/RES0` 模型配置。** 计算采用 Abaqus 2024 二维平面应变 SS316L 模型（84 × 3 mm，1,183 节点，1,008 个温度–位移耦合 CPE4T 单元，每单元 4 个原生积分点，共 4,032 个场采样点；底边 169 个节点定义形貌）。在 `G1_B0` 中，左端节点 127 约束 U1/U2，右端节点 3 约束 U2 并允许纵向移动。体热载 `BF` 为 $8\times10^{10}$（输入单位，表征等效热输入而非直接机台激光功率），每轨加热 0.2 s、冷却 3.4 s，40 对扫描步后终冷 1,200 s，总时长 1,344 s。材料参数包含随温度变化的热导率、密度、弹性模量（20 °C 时 $2.08\times10^{11}$ Pa 降至 3000 °C 时 $10^6$ Pa）、热膨胀、屈服强度与比热，泊松比 0.3；初温与环境温度 20 °C，对流系数 46.5，发射率 0.285。节点位移/温度、原生积分点 `PE`/`PEEQ`/`S` 与底边单元节点 `S11` 按各自原生位置提取。 [有限元方法与输入身份](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/FEA_METHODS.md) · [参数表](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/models/model_parameter_register.csv) · [边界条件表](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/models/model_boundary_condition_register.csv)

**建模透明度说明（热辐射原点与时间步长敏感性）。** 输入排查同时定位了两项关键数值细节：其一，Run009 的 32 份 N40 输入卡在摄氏温标下将辐射绝对零度设为 **−173.15 °C**（正确值应为 −273.15 °C），使 20 °C 环境在辐射项中按 193.15 K 而非 293.15 K 参与计算，从而低估高温表面向外的辐射散热；下文公布的全部残差与交互均对应这套归档输入，修正输入后的配对重算已列入后续计划。 [输入卡、适用范围与配对核查](docs/MODEL_INPUT_REVIEW.md) 其二，时间步长会明显改变绝对形貌幅值：v03 中仅修改建议的首个冷却增量，同一排列的有符号弯曲便由 +42.5866 翻转为 −50.0843 µm；同网格由 RES1 加密至 RES2，A、B 两序列的 U2 极差分别增大 26.38% 与 23.11%，B 的弯曲幅值增大 125.20%；Run004 固定分析步时长与 DELTMX、分别将最大增量减半（M）或初始增量乘四（I）时，A−B 符号保持稳定而幅值仍有波动。此外，Run009 的 A20 与 B12 作业批次分别记录了 33,034 与 19,188 条警告（含应变增量过大、跳过塑性与局部畸变）。正因绝对幅值对离散控制敏感，Stage 5 统一采用**同一离散设置下的受控配对扰动**来比较相同数值控制下的响应。

摸清模型的边界与敏感性后，研究迎来最核心的跃迁——不再止步于给扫描序列排高低，而是直接追问背后的力学机制。 [警告、符号反转及分辨率核查 · S5-C04–06](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/NUMERICAL_RELIABILITY.md)

[![同网格两种排列在 RES0、RES1、RES2 下的 FEA 数据；时间分辨率影响形貌幅值。](assets/research-portal/light/time-resolution.svg#gh-light-mode-only)](assets/research-portal/light/time-resolution.svg#gh-light-mode-only)
[![同网格两种排列在 RES0、RES1、RES2 下的 FEA 数据；时间分辨率影响形貌幅值。](assets/research-portal/dark/time-resolution.svg#gh-dark-mode-only)](assets/research-portal/dark/time-resolution.svg#gh-dark-mode-only)

<a name="analysis"></a>

## 05 · 科学分析与机制发现

<a name="discoveries"></a>

### 科学发现：扫描历史究竟在材料里留下了什么？

位移极差排名能指出哪条路径“更平”，却抹去了翘曲的方向，也说不清背后是哪一分量在起主导作用。Stage 5 回到保存的节点位移与积分点应变场，以**时间反序、空间镜像和单对局部交换**作为受控探针，逐步拆解扫描历史决定终冷形貌的物理链条。

我们把问题分成两步。扫描顺序如何改变终冷时的方向塑性应变场 `PE11`？给定这个场和同一扫描背景的基线，投影量 `C11` 能在多大程度上重构有符号弯曲的变化？

<a name="historical-fea"></a>

#### 从 1,228 条历史算例到受控对称测试

建立 AgentHub 之前，我们先构建了历史底边轮廓数据库。从 [1,368 条 ODB 归档记录](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/bottom_boundary_full_database/bottom_boundary_extraction_audit.csv)中成功提取了 1,322 份结果（含 42 份带警告的结果），共得到 **165,450 条底边节点观测记录**和 328,256 条单元节点 S11 应力贡献。其中，[1,311 份结果](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/mechanism_phenomenology_autonomous_v01/case_inventory.csv)完成了 1,200 秒终冷，且底边轮廓通过了空间质量检查。

进一步筛选后，**1,228 个算例**具备完整扫描顺序并纳入正式分析，按 `(N, order)` 去重得到 1,209 种组合。用于 Stage 3 方法对照的 872 例（552 例原生库、320 例 PPO）包含在内，其余为 351 例 N32 辅助算例和 5 例 N64 参考算例。[纳入标准与算例清单](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/mechanism_phenomenology_autonomous_v01/case_inventory.csv) · [扫描顺序记录](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/mechanism_phenomenology_autonomous_v01/case_metadata_master.csv)

- `v01` 检验了“宏观分散 + 局部成组”的双尺度扫描设计假说；
- `v02` 在剔除 5 条 N64 后的 1,223 例上筛查了七类候选规律（涵盖平均跳距、邻轨重访间隔、排名振荡与热记忆描述符），标定了每种纯路径统计量的失效边界；
- `v03` 让候选规则与极简基线正面竞争——在 N40 回顾留出集上，`LAW-04` 达到 $R^2=0.81794$ ，简单的平均跳距却有 **0.82110**；紧接着同一排列在不同时间增量下出现弯曲变号，促使研究深入场量本身；
- `v04` 补查原生积分点的方向塑性应变与时间分辨率，填补了早期 pilot 输出中缺失的关键分量。 [五个具名研究单元](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/pre-hub) · [七类候选规律与失效域 · S5-C01–05](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/mechanism_discovery_v02/candidate_law_registry.csv)

Run005 在 N40 上以底边最大 $|U2|$ 为目标的测试再次印证了纯几何路径统计的上限：平均跳距留出 $R^2=0.671$ ，高过五变量表示的 0.455；加入最近邻热记忆项虽显著降低了预热预测 MAE（N24 由 115.94 降至 **37.49**，N40 由 76.24 降至 **55.39**，模型温度单位），但预热仍无法给出弯曲方向。一个简洁的判据切中了核心：**绝对邻轨跳距在时间反序下严格不变**——只要一对反序排列产出不同的终冷弯曲，就足以说明无向路径统计无法唯一决定终冷形貌。 [留出分析 · S5-C07–08](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/runs/Run005/RESULTS.md)

[![Stage 5 机制演变：历史底边库、路径描述符筛查、受控场对照与双交换研究。](assets/research-portal/light/timeline.svg#gh-light-mode-only)](assets/research-portal/light/timeline.svg#gh-light-mode-only)
[![Stage 5 机制演变：历史底边库、路径描述符筛查、受控场对照与双交换研究。](assets/research-portal/dark/timeline.svg#gh-dark-mode-only)](assets/research-portal/dark/timeline.svg#gh-dark-mode-only)

#### 时间反序 vs 空间镜像：把“时间箭头”分离出来

在 Run006 中，我们对 N40 `pilot/RES0` 的基准序列 $A$ 施加两种纯粹的对称操作——时间反序 $R$、左右空间镜像 $M$ 以及二者复合 $MR$：

$$
A=(a_1,\ldots,a_N),\quad R=(a_N,\ldots,a_1),\quad
M=(N-1-a_1,\ldots,N-1-a_N),\quad MR=(N-1-a_N,\ldots,N-1-a_1).
$$

[![A、时间反序 R、空间镜像 M 及组合 MR 示意。反序改变事件先后，镜像改变轨道编号。](assets/research-portal/light/reversal-mirror.svg#gh-light-mode-only)](assets/research-portal/light/reversal-mirror.svg#gh-light-mode-only)
[![A、时间反序 R、空间镜像 M 及组合 MR 示意。反序改变事件先后，镜像改变轨道编号。](assets/research-portal/dark/reversal-mirror.svg#gh-dark-mode-only)](assets/research-portal/dark/reversal-mirror.svg#gh-dark-mode-only)

终冷后的有限元结果形成了极为干净的对照：

| Run006（N40 pilot/RES0） | 全域 U2 极差（µm） | 有符号弯曲振幅（µm） |
|---|---:|---:|
| $A$（原序） | 175.360 | +147.810 |
| $R$（时间反序） | 99.068 | +12.039 |
| $M$（空间镜像） | 175.361 | +147.810 |
| $MR$（镜像 + 反序） | 99.068 | +12.039 |

左右镜像在报告精度内原样保留了弯曲幅值（+147.810 µm 与 +12.039 µm 各自重合），说明轨道的左右编号并不打破对称；而仅仅把访问顺序倒过来，有符号弯曲就下降了超过一个数量级。时间反序改变了每条轨道受热前周围已经形成的温度、应力与屈服历史，直接说明了时间次序在热–力耦合演化中的决定性作用（即使弯曲大幅减小，残余应力与其他位移模态依然存在，温度、应力与塑性共同演化，各自的独立贡献仍待分离）。 [FEA 终态响应 · S5-C09](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run006/independent_final_engineering_metrics.csv)

[![Run006 四种实际排列的 FEA 对照；A/M 和 R/MR 分别有相同弯曲振幅，U2 极差度量另一项响应。](assets/research-portal/light/reversal-results.svg#gh-light-mode-only)](assets/research-portal/light/reversal-results.svg#gh-light-mode-only)
[![Run006 四种实际排列的 FEA 对照；A/M 和 R/MR 分别有相同弯曲振幅，U2 极差度量另一项响应。](assets/research-portal/dark/reversal-results.svg#gh-dark-mode-only)](assets/research-portal/dark/reversal-results.svg#gh-dark-mode-only)

#### 方向塑性应变 PE11：弯曲的符号从何而来？

要解释弯曲方向，必须跳出标量等效应变 `PEEQ`。`PEEQ` 只累加塑性变形的大小，抹去了轴向拉压符号；轴向塑性应变 `PE11` 则完整保留了沿试件长轴（1 轴）的伸长与收缩（横向 `PE22`、剪切 `PE12` 与残余应力 `S11` 刻画其余维度）。更重要的是，相同的轴向塑性收缩落在截面上侧还是下侧，对应的厚度力臂符号截然相反——因此两个 `PEEQ` 相近的算例，完全可能呈现方向相反或幅值悬殊的弯曲。

顺着这条线索，Run007 和 Run008 带来了两个关键认识：

- **警惕空间抵消制造的归因假象（Run007）**：拆解 $A$ 与 $R$ 的 `C11` 差异时，中央轨道 20/21 占到了*净差*的 **98.24%**，但若按各区域绝对贡献之和归一化，它们实际只占 **28.38%**——其余轨道之间发生了大范围正负抵消。同时，单看轨道 20 自身一次“加热 + 冷却”的更新，在 $A$ 中为 **+37.93 µm**，在 $R$ 中翻转为 **−55.18 µm**，直观展现了前序历史如何扭转局部塑性演化。 [分轨积分与反例 · S5-C10](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/runs/Run007/RESULTS.md)
- **局部事件向好，终局为何反而变差？（Run008）**：在完全共享的前缀之后每次只交换一对扫描事件。三次实验里，首个改变事件带来的“加热 + 冷却” `C11` 增量分别为 **−45.901、−51.074、−61.245 µm**，全部命中事前设定的负向预期（例如其中一次加热贡献 +24.946 µm、随后的冷却贡献 −70.847 µm）；可算到终冷，三例的最终 $|bow|$ 与全域 U2 极差却**全部增大**。这一反例说明单个局部事件窗口无法直接外推终局，直接促成团队在 Run009 中转向检验**终态完整塑性场**与终冷弯曲的定量关系。 [首变事件观测 · S5-C11](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run008/FIRST_EVENT_INDEPENDENT_OBSERVATIONS.csv)

[![G1_B0 的实际终态方向场：N40 支承截面全部 4,032 个原生积分点的有符号轴向塑性应变。](assets/research-portal/light/native-pe11-sign.svg#gh-light-mode-only)](assets/research-portal/light/native-pe11-sign.svg#gh-light-mode-only)
[![G1_B0 的实际终态方向场：N40 支承截面全部 4,032 个原生积分点的有符号轴向塑性应变。](assets/research-portal/dark/native-pe11-sign.svg#gh-dark-mode-only)](assets/research-portal/dark/native-pe11-sign.svg#gh-dark-mode-only)

[![有符号轴向塑性应变、参考厚度力臂及其对弯曲加权贡献的示意；色块示意拉压符号，不代表具体应变云图。](assets/research-portal/light/pe11-integral.svg#gh-light-mode-only)](assets/research-portal/light/pe11-integral.svg#gh-light-mode-only)
[![有符号轴向塑性应变、参考厚度力臂及其对弯曲加权贡献的示意；色块示意拉压符号，不代表具体应变云图。](assets/research-portal/dark/pe11-integral.svg#gh-dark-mode-only)](assets/research-portal/dark/pe11-integral.svg#gh-dark-mode-only)

[![局部交换与参照共享前缀，从首个改变的事件起比较，保证此前的加载历史相同。](assets/research-portal/light/shared-prefix.svg#gh-light-mode-only)](assets/research-portal/light/shared-prefix.svg#gh-light-mode-only)
[![局部交换与参照共享前缀，从首个改变的事件起比较，保证此前的加载历史相同。](assets/research-portal/dark/shared-prefix.svg#gh-dark-mode-only)](assets/research-portal/dark/shared-prefix.svg#gh-dark-mode-only)

<a name="model"></a>

### 从 PE11 到有符号弯曲：力学推导与全集检验

#### 同时度量弯曲的方向与非弯曲残差

为了同时捕捉翘曲方向与高阶局部波纹，我们从终冷末帧读取参考 $y$ 最小的 169 个底边节点（沿板长 1 轴按参考 $x$ 排序，2 轴沿厚度方向，记 $u_a=U2_a$ ）。由未变形跨度 $L_b$ 与两端位移构造弦线 $c_a$ 扣除刚体平移与倾斜，再将剩余挠度投影到两端为零、跨中为一的抛物线模态 $\phi_a$ 上：

$$
L_b=x_R-x_L,\qquad \xi_a=\frac{x_a-x_L}{L_b},\qquad
c_a=(1-\xi_a)u_L+\xi_a u_R,\qquad \phi_a=4\xi_a(1-\xi_a).
$$

$$
b=\frac{\sum_a w_a(u_a-c_a)\phi_a}{\sum_a w_a\phi_a^2},\qquad
R_{\mathrm{shape}}=\sqrt{\sum_a w_a(u_a-c_a-b\phi_a)^2}.
$$

梯形积分权重 $w_a$ 之和为 1（端点取相邻间距之半除以跨度，内部节点取左右间距之和的一半除以跨度）。$b>0$ 表示沿正 U2 向弦线上方凸起，$b<0$ 表示向下凹陷；其余非抛物线形态由 $R_{\mathrm{shape}}$ 保留。相比之下，全域 1,183 个节点的 U2 极差虽然直观，却会丢失方向信息。 [测量协议原文](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/evidence/frozen-protocols/EXACT_BOW_C11_METHOD_ADDENDUM.md)

[![取自公开 G1_B0 终态场的底边位移与抛物线弯曲分量；余下形状进入非弯曲 RMS。](assets/research-portal/light/signed-bow.svg#gh-light-mode-only)](assets/research-portal/light/signed-bow.svg#gh-light-mode-only)
[![取自公开 G1_B0 终态场的底边位移与抛物线弯曲分量；余下形状进入非弯曲 RMS。](assets/research-portal/dark/signed-bow.svg#gh-dark-mode-only)](assets/research-portal/dark/signed-bow.svg#gh-dark-mode-only)

[![G1_B0 计算底边、参考线、端点弦、拟合形状及单点残差。跨中模态振幅为 +12.039 µm，非弯曲 RMS 为 26.781 µm。](assets/research-portal/light/bow-definition.svg#gh-light-mode-only)](assets/research-portal/light/bow-definition.svg#gh-light-mode-only)
[![G1_B0 计算底边、参考线、端点弦、拟合形状及单点残差。跨中模态振幅为 +12.039 µm，非弯曲 RMS 为 26.781 µm。](assets/research-portal/dark/bow-definition.svg#gh-dark-mode-only)](assets/research-portal/dark/bow-definition.svg#gh-dark-mode-only)

#### 在参考截面上积分原生塑性应变

我们直接读取全部 4,032 个原生积分点的 `PE11`（避免单元平均抹平厚度方向梯度），由参考网格 Jacobian 给出各点面积权 $w_{0,i}$，以面积加权质心定义厚度力臂 $z_i$，按单位面外宽度计算矩形截面惯性矩 $I$（底边弯曲保留 ODB 节点坐标精度，场积分保留输入网格精度）：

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

以塑性应变矩近似总应变矩，即得到具有**长度量纲**的有符号场投影 $C_{11}$。逐点带符号求和自然保留了沿厚度和板长方向的正负抵消；为便于空间归因，还可将同一个积分精确拆分为 40 条轨道列与两侧未加热边缘共 42 个区域的贡献 $c_j$（弹性与热应变、端部约束、剪切及高阶模式自然进入残差）：

$$
C_{11}=\sum_i\frac{K(\xi_i)z_i w_{0,i}PE_{11,i}}{I}
=\sum_{j=1}^{42}c_j .
$$

[力学解释及假设](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/PHENOMENOLOGICAL_MODEL.md) · [关系定义及单位](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/evidence/frozen-protocols/FROZEN_STATE_RELATION_AND_EVALUATION.md) · [32 例原生积分结果](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run009/s5_native_reduction.csv)

#### 跨四种扫描背景的 28 例受控检验

在主关系中将斜率固定为 1，为每种扫描背景锚定一条已知有限元基线 $(b_0, C_0)$ 以吸收基线偏置，便可直接由变体实际终态 FEA 塑性场的投影 $C_s$ 估计其弯曲变化：

$$
\widehat b_s=b_0+(C_s-C_0),\qquad \Delta\widehat b=\Delta C_{11}=C_s-C_0,\qquad \Delta b=b_s-b_0,\qquad e_s=\widehat b_s-b_s .
$$

Run009 覆盖四种典型背景——`G1`（时间反序参照）、`G2`（逐行 raster）、`G3`（maximin）和 `G4`（四分区交错）。每组含 1 条基线 `B0`、4 个单交换、2 个双交换与 1 个块扰动，共计 **32 个相关配置（4 条基线、28 个受控变体）**。 [排列、模型与文件身份](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/evidence/external-assets/run009-identity.csv)

| Run009 检验指标（全部 28 个变体） | 实测结果 |
|---|---:|
| $\Delta C_{11}$ 与 $\Delta\text{bow}$ 变化方向一致 | **28/28** |
| 平均有符号误差 | −0.4980 µm |
| 平均绝对误差（MAE） | **3.3598 µm** |
| 均方根误差（RMSE） | 4.2767 µm |
| 最大绝对误差 | 9.2474 µm |

无论扰动使弯曲减小还是增大，$\Delta C_{11}$ 在全部 28 例中都准确命中了变化方向，误差落在数微米量级。两个例子有助于解读残差。弱变化案例 `G3_S1` 的 $\Delta\text{bow}=-8.932\ \mu\text{m}$、$\Delta C_{11}=-2.296\ \mu\text{m}$（未舍入计算误差 +6.637 µm）；全集最大绝对误差出现在 `G3_C12`，对应 −60.916 与 −51.669 µm（误差 +9.247 µm）。 [辐射输入复核](docs/MODEL_INPUT_REVIEW.md) · [全部残差 · S5-C12](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run009/s5_relation_residuals.csv)

[![四个背景的逐例有符号残差；G3_C12 绝对误差最大，G3_S1 为弯曲变化较弱的案例。](assets/research-portal/light/residuals.svg#gh-light-mode-only)](assets/research-portal/light/residuals.svg#gh-light-mode-only)
[![四个背景的逐例有符号残差；G3_C12 绝对误差最大，G3_S1 为弯曲变化较弱的案例。](assets/research-portal/dark/residuals.svg#gh-dark-mode-only)](assets/research-portal/dark/residuals.svg#gh-dark-mode-only)

与多种校准方式的横向对比，进一步体现了“背景锚定 + 固定单位斜率”的简洁性：

| 状态到形貌映射模型 | 28 个变体上的 MAE（µm） |
|---|---:|
| 仅用基线弯曲（零响应对照） | 113.158 |
| 直接使用 $C_{11}$ | 17.889 |
| 共享单一参考偏置 | 12.643 |
| **按背景锚定偏置，单位斜率（主关系）** | **3.360** |
| 辅助拟合公共斜率（ $\gamma=1.0089$ ） | 3.003 |

仅用 `G1/G2` 的 8 个单交换拟合过原点的公共斜率，得到 $\gamma=1.0088903943$ ——接近主关系预先固定的斜率 1。该辅助模型在拟合的 8 例、留出的 `G3/G4` 单交换 8 例以及留出的 12 例双交换/块扰动上的 MAE 分别为 3.294、3.244 和 2.647 µm（全集 3.003 µm）。在分阶段揭示流程中，团队在取得 20 条基线与单交换结果后，先对 8 个双交换做了基于单交换叠加的数值预报，再揭晓 12 个留出结果（其余 4 个块扰动未作此类基于序列的叠加预报）。这项工作建立了从终态塑性场到弯曲形貌的定量力学桥梁；要在求解前仅凭新序列直接预测弯曲，还需验证终态 `PE11` 场的预测模型，并具备该背景的已知基线。 [拟合与留出表 · S5-C13–14](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run009/M3_declared_fit_and_evaluation.csv) · [模型比较](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run009/s5_model_comparison.csv)

[![在公开场上评价五种校准方式；公共斜率的全例 MAE 包括八个拟合变体。](assets/research-portal/light/calibration-errors.svg#gh-light-mode-only)](assets/research-portal/light/calibration-errors.svg#gh-light-mode-only)
[![在公开场上评价五种校准方式；公共斜率的全例 MAE 包括八个拟合变体。](assets/research-portal/dark/calibration-errors.svg#gh-dark-mode-only)](assets/research-portal/dark/calibration-errors.svg#gh-dark-mode-only)

<a name="history"></a>

### 非加和性与时空抵消：两次局部改动为何不能简单相加？

如果两项局部扫描交换在空间上互不重叠，把它们同时放进同一条序列，产生的弯曲变化是不是等于两次单独改动的简单相加？Run010 回读了 Run009 的完整历程，在每种背景内将基线 `B0`、两次单交换与对应双交换组成四元对照（`S1/S2 → C12`，`S3/S4 → C34`；同背景两组共享 `B0`），定量计算弯曲与 `C11` 的二阶交互项：

$$
J_b=b_{12}-b_1-b_2+b_0,\qquad J_C=C_{12}-C_1-C_2+C_0 .
$$

交换编号对应**空间轨道位置**：`S1`（4 ↔ 8）与 `S2`（31 ↔ 35）位于试件相距较远的两端，组成远场双交换 `C12`；`S3`（19 ↔ 20）与 `S4`（18 ↔ 22）集中在跨中区域，组成近场双交换 `C34`（各自在第几步受热随背景序列而变）。**在所测四种背景中呈现出一致的空间规律：中央双交换 `C34` 的终态弯曲交互幅度始终明显大于远场 `C12`，而交互符号则随背景排列反转。** [32 条实际排列](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run009/s5_case_identity.csv) · [组合规则](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/evidence/frozen-protocols/FROZEN_COMBINATION_RULE.md)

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

更深的物理图像藏在**过程与空间分解**中。将 $J_C$ 沿 81 个共同保存的热/冷端点（端点 1 位于首次加热后；编号 0 为共同初态的代数差，公式统计端点 1–81）和 42 个空间区域展开，得到 **27,216 条端点–区域记录**，并由此定义空间抵消率 $\eta_x$ 与时间抵消率 $\eta_t$（分母接近零时按数值保护记为未定义）：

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

`G3_C34` 清楚展示了“微弱终态净交互背后的剧烈时空抵消”。终冷时它的弯曲交互 $J_b=-5.591\ \mu\text{m}$，只占两次单交换绝对变化之和的 **4.28%**（两次单交换分别改变 −66.519 和 +64.128 µm，线性叠加预期 −2.392 µm，实际双交换为 −7.983 µm，相对净预期而言交互反而占主导）。但展开扫描历程与空间分区后，采样端点上的 $|J_b|$ 一度达到 **73.241 µm**（端点之间的连续时间峰值未另行采样）。

同一算例中，塑性投影交互量 $J_C$ 在第 29 次加热结束时为 +72.36 µm，经 3.4 s 冷却降至 +47.36 µm，到第 30 次加热结束时已反号至 −9.33 µm。此后它又两次变号，终冷时为 −5.54 µm。仅看终值会漏掉这些过程变化。

终冷时 42 个区域的绝对贡献之和 $A_C$ 达到 **161.233 µm**，空间与时间抵消率分别高达 **$\eta_x=0.96564$** 和 **$\eta_t=0.97406$**。相比之下，`G1_C12` 的终态交互虽更小，但 $A_C$ 仅为 0.603 µm，表明终态区域交互的绝对量也较小——因此解读抵消率时必须结合绝对量级 $A_C$。

在 `G2_C34` 的第 20 个扫描事件中，同样是在加热第 19 号轨道，不同前序历史直接使该区域的塑性更新从 **−60.109 µm 翻转为 +24.436 µm**，直观呈现了温度、应力与既有塑性共同演化下的历史依赖。 [Run010 定义及全部对照 · S5-C15–16](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/HISTORY_DEPENDENCE_AND_NON_ADDITIVITY.md) · [端点时序](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run010/all8_endpoint_trajectories.csv) · [区域时序](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run010/all8_all42_region_trajectories.csv) · [同轨加热对照](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run010/same_current_heating_comparisons.csv) · [四元对照归一化](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run010/all8_interaction_summary.csv)

<a name="trade"></a>

### 终冷状态的工程权衡

在实际工艺决策中，单一的变形指标无法覆盖所有工程关注点。`G1` 背景下的三条代表序列直观呈现了不同指标之间的权衡：

| G1 背景下的工程指标 | G1_B0 | G1_P1 | G1_S3 |
|---|---:|---:|---:|
| 全域 U2 极差（µm） | 99.068 | 88.125 | 101.636 |
| 有符号弯曲（µm） | +12.039 | −18.107 | −2.773 |
| 非弯曲 RMS（µm） | 26.781 | 18.209 | 25.709 |
| 底边 S11 正峰值（MPa） | 2.464 | 2.100 | 1.600 |
| 底边拉伸积分（Pa·m） | 5195.510 | 4894.653 | 5909.107 |
| 最大 PEEQ（无量纲） | 0.15409 | 0.15837 | 0.15426 |
| 全域积分点 Mises 最大值（MPa） | 579.928 | 579.928 | 579.928 |

`G1_P1` 同时压低了全域 U2 极差、非弯曲 RMS 与底边拉伸积分，却翻转了弯曲符号并抬高弯曲幅值与最大 `PEEQ`；`G1_S3` 把弯曲幅值压近零（−2.773 µm）并降低了底边拉应力峰值，代价却是底边拉伸积分与 U2 极差回升；而三者的全域积分点 Mises 最大值在报告精度内保持一致。扫描优化面向整体平整度、界面抗开裂还是内部残余应力时，需要分别指定对应的可观测量与采样位置。 [全部 32 例工程权衡 · S5-C17](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run010/all32_engineering_tradeoffs.csv)

<a name="agents"></a>

### 多智能体科研协作与十个 Run 的探索轨迹

Stage 5 在推进力学发现的同时，也实践了一套**多智能体参与科研全流程**的工作方式。团队搭建了基于 SQLite 任务记录的协作系统 **AgentHub**，用来管理父子任务、文件交接与事前约定的评分规则：

- **Mechanism** 负责提炼科学问题、构建假说与综合力学解释；
- **CAE** 负责准备或检查有限元输入与求解配置；
- **ODB** 独立执行场数据提取与定量检验；
- **[AbqJobPilot](https://github.com/BrunelXian/AbqJobPilot)** 与 **Abaqus** 承担计算作业调度与数值求解；
- **人类研究者**始终把控研究范围、算力预算、求解授权与停止条件（包括手动启动 Run008 等关键算例）。

整个生产周期共记录 66 项结构化任务（65 项完成、1 项待办）。这套架构的核心价值在于**角色解耦与反例驱动**：提出假说的角色不经手场数据提取，反例（Run007 的抵消警示、Run008 的不利终局与 Run009 的弱变化残差）会第一时间推动理论修正或路线切换。这套协作与执行体系后续也进一步沉淀为独立开源项目（见文末[衍生开源架构与工具](#navigation)）。 [架构](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/agentic-research/ARCHITECTURE.md) · [任务记录 · S5-C18](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/agentic-research/task-ledger.csv) · [假说修订](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/agentic-research/HYPOTHESIS_REVISION.md) · [人类决策](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/agentic-research/HUMAN_INVOLVEMENT.md)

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

<a name="evidence"></a>

## 06 · 科研证据与可复现性

### 计算研究规模概览

<div align="center">
<table>
  <tr>
    <td width="264" align="center" valign="top"><strong>1,311</strong><br>纳入分析的有限元结果</td>
    <td width="264" align="center" valign="top"><strong>1,228</strong><br>完整扫描顺序算例</td>
    <td width="264" align="center" valign="top"><strong>165,450</strong><br>底边节点观测记录</td>
  </tr>
  <tr>
    <td width="264" align="center" valign="top"><strong>1,162,208</strong><br>Stage 3 PPO 训练步数</td>
    <td width="264" align="center" valign="top"><strong>127,111</strong><br>PPO 训练前的候选评分记录</td>
    <td width="264" align="center" valign="top"><strong>320</strong><br>经有限元评价的 PPO 候选</td>
  </tr>
</table>
</div>

在 Stage 3 的 PPO 训练开始前，研究团队通过代理模型、GNN 和混合方法开展了 [14 轮候选搜索](#learning)，共记录 **127,111** 次扫描顺序评分。

<details>
<summary>查看统计口径、去重方法与证据来源</summary>

- **[历史有限元数据库](#historical-fea)**　1,368 条 ODB 归档记录中，1,322 份成功提取（含 42 份带警告的结果），共得到 165,450 条底边节点观测。排除 11 份未完成终冷的结果后，1,311 份轮廓满足终冷和空间质量要求。
- **完整扫描顺序**　1,228 个算例按轨道数和实际扫描顺序去重后得到 1,209 种组合。其中包括 872 个 Stage 3 对照算例、351 个 N32 辅助算例和 5 个 N64 参考算例。
- **[候选搜索与训练](#ppo-training)**　14 轮搜索的 127,111 条评分对应 108,891 种不同组合。PPO 训练按五次训练各自最后保留的检查点累计，共 1,162,208 步。N40 续训后的 500,384 步已包含最初的 100,000 步。
- **[有限元评价](#ppo-benchmark)**　最终扩充池的 5,435 条代理评分对应 5,382 种组合。入选的 224 条与此前三批各 32 条合计为 320 条 PPO 候选。它们与 552 条原生评价共同组成上述 872 条 Stage 3 对照记录。

</details>

<a name="contributions"></a>

### 全项目贡献总结与研究路径回溯

回顾五个阶段，这项工作在工程优化、计算力学与智能体科研三个维度形成了连贯沉淀：

| 核心研究决策 | 沉淀的方法与可复查成果 |
|---|---|
| 让策略的一步动作具备清晰工艺含义 | 从单元格演化至整条带与分段动作，并借助分项奖励诊断，跑通了端到端强化学习路径生成，明确了引入热机械有限元反馈以控制残余变形的必要性。 [环境](#environment) · [奖励修订](#reward) |
| 把昂贵的有限元算力集中在高信息量对照上 | 建立了“内层筛选 + 外层 Abaqus 教师”双层架构；通过 N32 标签修正确立 `pure U2` 主指标，经学习辅助搜索发现 `RLU2M_A28_V01`（47.09 µm，较逐行扫描降低 95.2%、较奇偶交错降低 52.8%）。 [搜索预算](#bilevel) · [标签生产](#teacher) · [N32 排名](#search) |
| 跨轨道数系统评测各类学习算法 | 在 872 条原生与 PPO 有限元求解中系统评测了工程规则、主动学习代理、线图 GNN、模仿策略与终端奖励 PPO：全部 320 条 PPO 候选序列均优于传统逐行扫描基准（最优降幅 77.6%–87.9%），主动学习代理搜索在四种轨道数下取得当前最低观测位移。 [Variable-N 对照](#learning) |
| 用数值诊断界定物理模型的可靠边界 | 单滴与 32 滴四臂对照摸清了材料激活的求解极限；N24 成对支承与时间分辨率检验分离了刚体位移与内禀弯曲排序。 [求解诊断与输入检查](#fea) |
| 把路径差异转化为可检验的力学场量关系 | 借助反序、镜像与局部交换，确立了终态 `PE11` → `C11` → 有符号弯曲的定量联系与双交换时空抵消，并以 AgentHub 完整记录了假说演进。 [场量关系](#model) · [双交换](#history) · [科研分工](#agents) |

不同背景的读者可以沿三条线索快速进入项目源码与数据：关注强化学习与奖励设计，可从条带环境、训练快照和奖励分项表切入，在统一掩码下复现策略行为；关注工程扫描优化，可按 N32 修正位移表与 Stage 3 原生/PPO 合并池查验每一条序列的实测 `U2`、`PEEQ` 与 `SurfaceT`；关注力学机制，则可直接从 Stage 5 的同一 N40 背景基线与扰动场出发，重现 4,032 点积分、28 例残差与 8 组双交换时空分解。 [策略对照与训练快照](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/training_results_stripe.md) · [奖励分项表](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/assets/models/diagnostics_reward_terms_contribution_summary.csv) · [关键结果表](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/426d75547c6cd3e5550e2d9d7511c6e9f7bd8854/docs/stage2/STAGE2_KEY_RESULTS_TABLE.csv) · [Stage W 排名](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/stage3_ppo_final_pool_320_analysis/scripts/stageW_final_ppo_pool_320_analysis.py) · [Stage 5 复算](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/docs/REPRODUCIBILITY.md) · [方法与来源登记](docs/METHOD_LINEAGE.md)

<a name="open-data"></a>

### 开放数据、研究索引与一键复算

Stage 5 发布包系统整理了 **395 条科研证据记录**（其中 **193 条公开条目指向 178 个不同文件**），索引了 **24 项科研声明**、**94 份数值 CSV**、165,450 条历史底边节点观测、32 份终态场数据以及 14 组原生明暗主题科研图（连同本门户图表共计 30 组明暗主题图；各统计数对应不同实体单位，如端点与区域表复用同一批核心算例）。体积庞大的原始 Abaqus ODB/CAE 文件及 Stage 2–4 私有资产未直接存放在 Git 中，公开清单保留了它们的身份、校验哈希及获取说明。 [公开清单](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/PUBLIC_EVIDENCE_MANIFEST.csv) · [获取条件](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/docs/DATA_AVAILABILITY.md)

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

### 仓库导航、论文与引用

| 正式分支 | 研究范围 | 固定提交或历史入口 |
|---|---|---|
| [main](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/main) | 双语科研门户、早期代码与原型 | [原 main 首页](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/a0eccdd6d7e307cb5dfd93708e61649464175550/README.md) |
| [stage2/fixed-n-optimisation](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/stage2/fixed-n-optimisation) | 固定 N32 扫描顺序优化 | [426d755](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/426d75547c6cd3e5550e2d9d7511c6e9f7bd8854) |
| [stage3/variable-n-optimisation-and-rl](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/stage3/variable-n-optimisation-and-rl) | 可变 N 原生教师、主动学习与强化学习 | [be3476d](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a) |
| [stage4/physical-modelling-and-diagnostics](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/stage4/physical-modelling-and-diagnostics) | 材料沉积激活与数值稳定性诊断 | [91ef518](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/91ef518086cdbea3864b6653285f52b98dcd2d25) |
| [stage5/agentic-scientific-discovery](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/stage5/agentic-scientific-discovery) | 力学机制、状态–形貌关系与多智能体科研 | [dd89170](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/dd891702fc17ad15ac5579857797bfaa71bb4fc5) |

#### 衍生开源架构与工具

本项目在推进过程中孵化出两套独立开源的工程与科研基础设施：

| 开源项目 | 与本项目的渊源与定位 |
|---|---|
| [AbqJobPilot](https://github.com/BrunelXian/AbqJobPilot) | 最初为本项目编写的底层 Abaqus 作业执行器，现已发展为支持 GUI、CLI 与 MCP 接口的轻量级 Abaqus 执行平台，并作为执行层并入 VeriCAE。 |
| [VeriCAE](https://github.com/BrunelXian/VeriCAE) | 从本项目 Stage 5 的多智能体协作与独立验证架构（AgentHub）演化而来的通用 CAE 智能体科研框架，将目标驱动的科学探索推广至更广泛的数值仿真任务。 |

#### 论文与引用

相关学术论文正在撰写中。若需引用本仓库的具体数值或方法，请注明仓库地址、对应阶段提交哈希、Run/案例编号及数据文件。本项目的核心学术贡献包含两方面：在激光增材制造力学上，揭示了扫描顺序、方向塑性应变场、终冷弯曲与非加和过程交互之间的定量联系；在科研方法论上，实践了结合事前约定、独立角色检验与反例驱动迭代的透明研究范式。正式论文题名、作者、期刊及 DOI 将在发表后同步更新。 [论文状态](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/docs/PUBLICATION_STATUS.md)

<a name="experiments"></a><a name="实物验证与后续研究方向"></a>

## 07 · 实验验证与未来研究

早期实验设计围绕两个问题展开。对 N32，调整扫描顺序能否同时降低终冷变形和残余拉应力？对 N16 和 N40，有限元计算中 PPO 生成的扫描顺序相对逐行扫描带来的变形改善，能否在实物试验中重现？

本项目已由前期的热机械有限元计算推进至实验验证阶段，各阶段进展与后续测量计划如下：

- **2026年4–6月 — 已完成（Completed）**：双层 FEA 教师架构与强化学习探索（布鲁内尔大学、中国科学院自动化研究所）。
- **2026年9月 — 研究里程碑（Research Milestone）**：智能体辅助科学发现，建立终态方向塑性应变场与终冷弯曲的定量联系（布鲁内尔大学）。
- **2026年6月至今 — 进行中（In Progress｜实验验证）**：与**清华大学**合作，激光增材制造实验目前正在进行中，用于检验数值预测结果以及智能体辅助研究提出的物理机制。实验重点围绕工程基线、学习优化路径、时间反序路径与匹配局部交换的终冷翘曲对照展开，同步记录实际热输入历史、装夹与释放状态，并采用与模拟一致的端点弦线方法测量冷却后试件轮廓的有符号弯曲与非弯曲残差。当前实验仍在进行中，尚未完成最终验证，本仓库暂不公布实验结果、样本数量或实测数据。
- **未来工作 — 计划中（Planned｜残余应力测量）**：拟与**英国 ISIS 中子与缪子源（ISIS Neutron and Muon Source, UK）**及**东莞材料基因高等理工研究院（CEAM, Dongguan）**开展合作，计划利用中子衍射测量材料内部的残余应力分布，以进一步评估数值预测结果，并将可测表面/内部物理量与标定模型结合，逐步拓展功率、冷却间隔、试件厚度与装夹形式以检验双尺度扫描思路与 `C11` 关系的更广适用域。该测量及合作目前处于计划阶段，不暗示已获得正式机时、完成测量或获得实验审批。 [实验记录及状态](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/experiments/README.md)
