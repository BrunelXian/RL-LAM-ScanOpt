# RL-LAM-ScanOpt 科研档案

**在相同轨道集合上，仅改变沉积次序，为什么会留下不同的永久变形？** 本仓库从历史底边曲线出发，公开 Stage 5 的数值研究、实际场数据、反例和复算方法。

[English](README.md) · [Stage 5 全过程](research/stage-05/README.md) · [可下载证据](PUBLIC_EVIDENCE_MANIFEST.csv) · [复算指南](docs/REPRODUCIBILITY.md)

<picture><source media="(prefers-color-scheme: dark)" srcset="figures/dark/delta-scatter.svg"><img src="figures/light/delta-scatter.svg" alt="四个 N40 背景下 28 个扰动的 ΔC11 与 Δbow 散点图，坐标单位均为微米。"></picture>

## 科学问题与研究发现

- **扫描描述符能解释哪些差异？** 从 1,368 个历史 ODB 库存条目筛出 1,228 个符合机制研究条件的完整排列。七类候选规律各有失效域。平均跳距在一组 N40 留出比较中优于更复杂的模型。相同排列在改变时间增量后甚至出现弯曲反号。[前置研究与各 Run](research/stage-05/README.md) · [七类候选规律](data/mechanism_discovery_v02/candidate_law_registry.csv) · [留出结果](research/stage-05/runs/Run005/RESULTS.md)
- **反序、镜像和局部交换分别改变什么？** 在一组对照中，时间反序使 signed bow 从 +147.810 降至 +12.039 µm，空间镜像则保留配对量值至报告精度。局部扰动支持了首次改变事件的方向标记，同时三例最终全域 U2 range 都变大。[反序与镜像工程指标](data/Run006/independent_final_engineering_metrics.csv) · [首个改变事件](data/Run008/FIRST_EVENT_INDEPENDENT_OBSERVATIONS.csv)
- **方向塑性场能否定量追踪形变？** 在 N40 pilot/RES0 下，以每例实际 FEA 终态 PE11 和各背景已知基线为输入，28/28 例 ΔC11 与 Δbow 同号。MAE 为 3.3598 µm，RMSE 为 4.2767 µm，最差例 G3_C12 的绝对误差为 9.2474 µm。仅凭轨序作事前预测仍需独立的塑性场预测环节。[中文专论](research/stage-05/PHENOMENOLOGICAL_MODEL.zh-CN.md) · [逐例残差](data/Run009/s5_relation_residuals.csv)
- **两个局部交换能否相加？** 八个四元组的交互量随背景和交换位置改变。G3_C34 的终态弯曲交互仅 −5.591 µm，过程端点的绝对峰值却达 73.241 µm。[历史依赖与抵消](research/stage-05/HISTORY_DEPENDENCE_AND_NON_ADDITIVITY.zh-CN.md) · [全部区域轨迹](data/Run010/all8_all42_region_trajectories.csv)

## 项目演变与 Agent 科研过程

Stage 2 研究固定轨数的顺序优化，Stage 3 发展可变轨数 teacher 评价，Stage 4 检查材料激活与数值失败，Stage 5 转向方向塑性、受控轨序扰动与历史依赖。另一条主线从历史数据分析发展到冻结假说、分阶段揭示和反例驱动的解释修订。[科研历史](docs/RESEARCH_HISTORY.md)

Mechanism 协调科学判断，CAE 核查模型与执行，ODB 独立核对原场及归算。正式台账包含 66 个任务，65 个完成、1 个待定。真实求解的授权、手动启动及科学取舍保留人类参与记录。[科研架构](agentic-research/README.md) · [任务台账](agentic-research/task-ledger.csv)

## 同行复核与后续实验

| 要核查的内容 | 入口 |
|---|---|
| 五个具名前置研究、Run001–Run010、冻结和修订记录 | [科研目录](research/stage-05/README.md) · [冻结规则](evidence/frozen-protocols/FROZEN_STATE_RELATION_AND_EVALUATION.md) |
| 模型参数、支承、时间步及辐射温标 | [有限元模型](research/stage-05/FEA_METHODS.md) · [数值可靠性](research/stage-05/NUMERICAL_RELIABILITY.md) |
| Claim、Evidence、Case、INP/ODB 与派生数据 | [声明矩阵](evidence/claim-evidence-matrix.csv) · [32 例身份映射](evidence/external-assets/run009-identity.csv) · [证据登记](evidence/evidence-manifest.csv) |
| 下载数据、看图或复算 | [数据字典](data/README.md) · [配图](figures/README.md) · [复现方法](docs/REPRODUCIBILITY.md) · [原始资产获取条件](docs/DATA_AVAILABILITY.md) |
| 论文引用与实物测量接入 | [发表状态](docs/PUBLICATION_STATUS.md) · [实验验证状态](experiments/README.md) |

本批结果来自二维受约束模型。时间增量、塑性警告和历史辐射温标限制幅值解释，实物实验尚无验证结果。公开的终态场子集可用于复算；完整 ODB 另行登记保管。

**全项目权威仓库** · [RL-LAM-ScanOpt](https://github.com/BrunelXian/RL-LAM-ScanOpt) · [Stage 5 科研分支](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/stage5/agentic-scientific-discovery)

**Stage 4 历史仓库** · [Stage 4](https://github.com/BrunelXian/RL-LAM-ScanOpt-Stage4) · [另一个 Stage 4 历史仓库](https://github.com/BrunelXian/BrunelXian-RL-LAM-ScanOpt-Stage4)

