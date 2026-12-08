# RL-LAM-ScanOpt

**从扫描顺序优化到智能体主导的增材制造科学发现**

[English](README.md) · [简体中文](README.zh-CN.md) · [研究与证据索引](docs/RESEARCH_INDEX.md) · [复算数值结果](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/docs/REPRODUCIBILITY.md)

两次扫描可以经过完全相同的轨道，却在冷却后留下不同的形状。在一组 40 轨模型中，将访问顺序倒放，有符号弯曲振幅从 +147.810 µm 降至 +12.039 µm；沿板长镜像轨道，两组振幅在报告精度内分别保持。材料经历的哪一部分历史会留在终态形貌里？ [成对 FEA 观测](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run006/independent_final_engineering_metrics.csv)

项目最初寻找残余位移较小的排列。后来，模型保存了原生积分点的有符号塑性应变，研究者每次只交换一对或两对扫描事件，才得以检验局部变化怎样传到整体形貌。在 28 个相关扰动中，以各背景已知基线校准后，**变体实际 FEA 终态轴向塑性应变**的空间投影在 28/28 例中给出了相同的弯曲变化方向，平均绝对误差为 3.3598 µm。实物验证仍待完成。 [逐例证据](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run009/s5_relation_residuals.csv)

[科学问题](#question) · [五个阶段](#evolution) · [优化与 RL](#search) · [有限元与可靠性](#fea) · [机制发现](#discoveries) · [公式与误差](#model) · [历史依赖](#history) · [工程权衡](#trade) · [AgentHub 与 Run](#agents) · [数据与复算](#evidence) · [分支与引用](#navigation) · [实物验证](#experiments)

<a name="question"></a>

## 研究背景与科学问题

给定轨道位置、材料、几何、支承和热载时序，研究变量是各轨道接受热输入的先后顺序。每条轨道恰好被访问一次，可行排列数随轨道数呈阶乘增长。

$$
\pi=(a_1,\ldots,a_N),\qquad \lbrace a_1,\ldots,a_N\rbrace=\lbrace 0,\ldots,N-1\rbrace,\qquad |\Omega_N|=N!,\qquad 32!\simeq2.63\times10^{35}.
$$

1. 哪些工程规则或学习得到的生成器，能够在热机械有限元教师模型（FEA teacher）评价时给出较小变形？低成本评价器可以筛选候选，送算并提取结果之后才获得相应数值标签。
2. 路径描述符能否保留下一条轨道被加热前的局部温度、约束和既有塑性状态？时间反序和空间镜像提供了区分有向历史与无向统计量的对照。
3. 在同一数值背景内，有符号场的空间加权能否解释形状变化的方向和幅值？第二次局部交换的作用如何依赖第一次交换留下的状态？哪些效应可以在实物上测量？

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/research-portal/dark/order-and-teacher.svg">
  <img src="assets/research-portal/light/order-and-teacher.svg" alt="示意图：同一组轨道以不同顺序受热，FEA 教师标签反馈到代理筛选过程。">
</picture>

*示意图。改变访问顺序会改变局部预热、后续塑性流动条件和应力重分布；温度、应力和应变的历史共同演化。* [有限元假设](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/FEA_METHODS.md)

<a name="evolution"></a>

## Stage 1–5 的研究演变

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/research-portal/dark/research-evolution.svg">
  <img src="assets/research-portal/light/research-evolution.svg" alt="两条研究线：从热代理到基于场的机制研究，从常规搜索到人类授权求解与多角色假说审查。">
</picture>

| 阶段与入口 | 科学问题与转折 | 研究实施方法 |
|---|---|---|
| [1 · 早期探索](docs/history/LEGACY_MAIN_README.md) | 衰减热记忆使轨道搜索的成本可控；早期奖励审计中覆盖率和完成度占主导，促使研究转向 cheap evaluator 与 FEA teacher 分工。 | 条带环境、工程规则与早期 PPO 原型；Stage 1 属于研究背景。 |
| [2 · Fixed N](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/stage2/fixed-n-optimisation) | 哪些 32 轨排列能通过位移和塑性指标复核？强 odd–even 对照和跨 mask 失败推动了验收指标的修订。 | 工程规则、Method C、代理筛选、GNN/RL 提案与 ODB 提取。 |
| [3 · Variable N](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/stage3/variable-n-optimisation-and-rl) | 轨数和教师几何改变后，搜索与策略生成能否继续工作？分 N 校准支持搜索，PPO 增加了实际评价的排列。 | 主动学习、图表示、指针策略、动作掩码与教师反馈修正。 |
| [4 · 物理建模](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/stage4/physical-modelling-and-diagnostics) | 实际新增材料能否替代对既有分区的热载？完整激活序列失败，支承条件和数值控制因而成为独立研究问题。 | 单滴算例、四臂求解器干预与独立的成对边界条件研究。 |
| [5 · 科学发现](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/stage5/agentic-scientific-discovery) | 反序、镜像及局部扰动将方向塑性场与形貌联系起来；双交换揭示了近似可加终态所掩盖的历史交互。 | 历史证据、冻结假说、分阶段揭示结果和 CAE/ODB 独立复核；实物实验仍待开展。 |

<a name="search"></a>

## Fixed-N 搜索、Variable-N 优化与强化学习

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

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/research-portal/dark/fixed-n-comparison.svg">
  <img src="assets/research-portal/light/fixed-n-comparison.svg" alt="N32 修正指标下各策略终态位移极差；odd–even 是强工程对照，各家族评价预算不同。">
</picture>

### 原生教师、历史池与 PPO 附录

Stage 3 分别构建 N12、N16、N24、N40 的几何、区域和热载步。原生教师测量终帧全域节点 U2 极差和最大 PEEQ；SurfaceT 从可用主应力或应力分量取全场拉伸代理量，换算后以应力单位报告，没有几何表面筛选。排名比较限定于相同 N 和指标。**332 条历史 N32** 保留 Stage 2 来源，单独计数。

| N | Native 教师行数 | PPO 教师行数 | Native 最小 U2（µm） | PPO 最小 U2（µm） |
|---:|---:|---:|---:|---:|
| 12 | 78 | 40 | 22.0100 | 25.1481 |
| 16 | 78 | 40 | 29.2608 | 29.5212 |
| 24 | 190 | 120 | 29.5231 | 94.5350 |
| 40 | 206 | 120 | 45.7793 | 341.3935 |
| **合计** | **552** | **320** | — | — |

Run78 冻结原生 **combined552**；后续 PPO 附录增加 320 条经 teacher 评价的记录。合计 872 条评价对应 **862 种不同的 (N, order)**。主动学习交替进行分 N 排序、候选多样化抽取、小批 teacher 评价和重训。早期 60 例探针中，ExtraTrees 使用家族与手工特征预测复合目标 target_reward_mean_all，留一 N 的宏平均 Spearman 为 0.76786，top-five 平均重合 3.75 个。后续针对这些 N 的反复校准改变了留出的含义。 [Probe60 验证](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_run_11_variable_n_surrogate_reward_model_validation/best_surrogate_configurations.csv) · [原生冻结表](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_run_78_final_evidence_freeze_package/FROZEN_stage3_native_combined552_teacher_dataset.csv) · [带池标识的合表](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_ppo_final_pool_320_evidence_freeze/frozen_tables/FROZEN_combined552_plus_PPO_final_pool_320_analysis_dataset.csv)

轨道图编码空间邻接，graph pointer 选择未访问节点，动作掩码保证排列合法。早期带 pointer 名称的探针含启发式策略；后续 MaskablePPO 才以加权 U2、PEEQ 与拉伸项的代理奖励训练。终局使用真实 teacher 标签，并按词典序等口径排名。PPO 完成了策略生成至教师评价的证据链，在四个 N 上超过成熟代理辅助搜索 U2 已有纪录的次数均为 **0**。bootstrap 在既有教师库内按 N 分层、等预算抽样，参考分布只刻画该库。N32 推断和 N64 policy lift 属于原生冻结边界之外的探索。 [PPO 附录与排名协议](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/docs/stage3_ppo_final_pool_320_evidence_freeze/PPO_FINAL_POOL_320_EVIDENCE_FREEZE_REPORT.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/research-portal/dark/variable-n-pools.svg">
  <img src="assets/research-portal/light/variable-n-pools.svg" alt="按轨数显示两类已评价样本量与各自观测的最小 U2；各 N 的原生搜索纪录均得到保留。">
</picture>

<a name="fea"></a>

## 有限元模型与数值可靠性

Stage 4 用 ModelChange 尝试引入新增材料：先预热基体，重激活单滴单元，共同加热并冷却。单滴算例完成；扩展到 32 滴则涉及变化的自由表面、约束和畸变。四臂受控试验给出了完整序列分别停在哪一步。

| 试验臂 | 干预 | 失败步 |
|---|---|---:|
| A | 原模型 | 40 |
| B | ALE | 42 |
| C | 自动稳定化 | 6 |
| D | ALE 与稳定化 | 6 |

ALE 将中止推迟两步，所试稳定化设置反而使失败提前。单滴结果支持局部模型可以求解，完整 32 滴仍缺少完成的参考解。因此机制研究回到可提供可比场量的预分区教师模型。 [四臂求解记录](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/91ef518086cdbea3864b6653285f52b98dcd2d25/Stage-4/CAE/Reports/N32/numerical_stability/run_005/comparison_table.md)

另一项 N24 研究在 BC-A 与 BC-C 之间配对十条相同排列。全域 U2 极差之比 BC-C/BC-A 为 2.430–5.525，排名相关系数 0.96364。底边 U2 的原始极差排名相关为 0.95152，端点弦线对齐后为 1.00000。A10 的底边比值从原始 8.42880 变为对齐后 0.97285。这十对算例在该变换下的形状排序稳定，绝对位移仍明显依赖支承。 [N24 成对数据 · S4-006/007](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/N24-BC/s4_n24_boundary_recomputation.csv)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/research-portal/dark/boundary-alignment.svg">
  <img src="assets/research-portal/light/boundary-alignment.svg" alt="十对 N24 底边位移极差在端点弦对齐前后的比值；十个弦法向比值都接近一，适用范围限于该组配对支承。">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/research-portal/dark/teacher-section.svg">
  <img src="assets/research-portal/light/teacher-section.svg" alt="N40 预分区截面示意：84 × 3 mm，体热载逐区访问，两端支承自由度不同。">
</picture>

**Run009 使用的 N40 pilot/RES0 模型。** Abaqus 2024，二维平面应变，SS316L，1,183 个节点，1,008 个耦合温度–位移 CPE4T 单元；每单元四个原生积分点，共 4,032 个场采样点。169 个底边节点定义形状读数。G1_B0 左端节点 127 固定 U1、U2，右端节点 3 固定 U2 并允许纵向移动。热载施加前材料已存在。输入卡的体热载 BF 为 $8\times10^{10}$ （输入单位），每轨加热 0.2 s、冷却 3.4 s；40 对热冷步结束后再终冷 1,200 s，总时长 1,344 s。仅凭 BF 无法还原机器激光功率。 [有限元方法与输入身份](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/FEA_METHODS.md)

计算使用随温度变化的热导率、密度、弹性模量、膨胀、屈服与比热。泊松比为 0.3；按输入卡温标，弹性模量从 20 时的 $2.08\times10^{11}$ 降至 3000 时的 $10^6$ 。初温和对流环境温度均为 20，对流系数 46.5，发射率 0.285。原输入的辐射绝对零度为 **−173.15**，其温标意图仍未解决。节点 U/温度、原生积分点 PE/PEEQ/S 和底边单元节点 S11 采用不同的采样位置。 [参数表](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/models/model_parameter_register.csv) · [边界条件表](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/models/model_boundary_condition_register.csv)

**幅值有多稳定？** v03 中同一排列仅改变建议的首个冷却增量，signed bow 从 +42.5866 变为 −50.0843 µm。同一网格上由 RES1 加密至 RES2，A、B 的 U2 极差分别增加 26.38% 和 23.11%，B 的 signed bow 增加 125.20%。Run004 在相同步时长和 DELTMX 下分别将最大增量减半（M）或初始增量乘四（I），所选 A−B 符号保留，幅值仍有变化。Run009 的 A20/B12 分别记录 33,034/19,188 次警告标题，含应变增量过大、跳过塑性计算和单元畸变。求解完成使终态可供检查，绝对幅值仍需收敛验证。 [警告、符号反转及分辨率核查 · S5-C04–06](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/NUMERICAL_RELIABILITY.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/research-portal/dark/time-resolution.svg">
  <img src="assets/research-portal/light/time-resolution.svg" alt="同网格两种排列在 RES0、RES1、RES2 下的 FEA 数据；时间分辨率影响形貌幅值。">
</picture>


<a name="discoveries"></a>

## 科学发现：改变扫描历史，哪些状态会保留下来？

### 从历史形貌到受控排列

上面的 N32 数据给出同一教师模型中排列与变形响应的对照。Raster 依次访问邻轨，odd–even 将接续热载隔开，center-out 与 edge-in 改变中心和边缘的访问时机，maximin 反复选取远轨；优化序列可以混用这些模式。跳距刻画路径几何，而每次到达时的受热、屈服状态还取决于此前访问。后续成对研究检验这些差异中哪些保留到终冷。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/research-portal/dark/timeline.svg">
  <img src="assets/research-portal/light/timeline.svg" alt="Stage 5 机制演变：历史底边库、描述符失效、受控场对照与双交换研究。">
</picture>

五个 Pre-Hub 单元逐步收窄了问题。底边库登记 **1,368 条 ODB 库存**、165,450 条节点观测；空间准入后有 1,311 条轮廓，完整排列准入后为 **1,228 例**（872 条 native，351 条辅助 N32，5 条背景 N64）。v01 研究宏观离散与局部成组；v02 筛查七类候选规律，考察平均跳距、邻轨重访间隔、排名振荡和规定的热记忆描述符，各有失效域。去除五个 N64 背景得到 v02 的 1,223 例。v03 将设计规则与简单对照竞争：N40 回顾留出中 LAW-04 的 $R^2=0.81794$ ，平均跳距为 0.82110。随后同一排列在不同时间增量下出现弯曲符号反转。v04 转而补查原生积分点方向 PE 和时间分辨率；早期 native pilot 输出缺少这项检验所需的分量。 [五个具名研究单元](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/pre-hub) · [七类候选规律与失效域 · S5-C01–05](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/mechanism_discovery_v02/candidate_law_registry.csv)

Run005 的另一项 N40 比较以底边最大 |U2| 为目标，平均跳距的留出 $R^2=0.671$ ，五变量表示为 0.455。加入最近邻热记忆项后，N24 和 N40 的预热 MAE 分别由 115.94 降至 37.49、由 76.24 降至 55.39（模型温度单位）。预热更易预测，弯曲方向的传递机制仍需检验。时间反序会严格保留绝对邻轨间隔；因此一对反序排列只要产生不同终态轮廓，就构成该描述符无法唯一决定响应的反例。 [留出分析 · S5-C07–08](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/runs/Run005/RESULTS.md)

### 时间反序与空间镜像区分两种对称性

$$
A=(a_1,\ldots,a_N),\quad R=(a_N,\ldots,a_1),\quad
M=(N-1-a_1,\ldots,N-1-a_N),\quad MR=(N-1-a_N,\ldots,N-1-a_1).
$$

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/research-portal/dark/reversal-mirror.svg">
  <img src="assets/research-portal/light/reversal-mirror.svg" alt="A、时间反序 R、空间镜像 M 及组合 MR 示意。反序改变事件先后，镜像改变轨道编号。">
</picture>

| Run006，N40 pilot/RES0 | 全域 U2 极差（µm） | 有符号弯曲振幅（µm） |
|---|---:|---:|
| A | 175.360 | +147.810 |
| R | 99.068 | +12.039 |
| M | 175.361 | +147.810 |
| MR | 99.068 | +12.039 |

在指定模型和报告精度内，空间镜像保留了对应的终态弯曲。时间反序改变每个事件之前哪些轨道已经受热。即使弯曲大幅下降，模型仍有残余应力和其他位移模式。这些对照约束了物理解释，温度、应力和塑性的独立因果贡献仍未分离。 [FEA 终态响应 · S5-C09](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run006/independent_final_engineering_metrics.csv)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/research-portal/dark/reversal-results.svg">
  <img src="assets/research-portal/light/reversal-results.svg" alt="Run006 四种实际排列的 FEA 对照；A/M 和 R/MR 分别有相同弯曲振幅，U2 极差度量另一项响应。">
</picture>

### 方向塑性应变：弯曲符号从何而来

PEEQ 累积等效塑性变形，无法保留轴向拉压符号；PE11 保留试件 1 轴的伸长或收缩，横向 PE22 和剪切 PE12 描述其他分量。残余 S11 测量的是应力。同样的有符号 PE11 出现在截面两侧时力臂相反，因此相近的等效应变仍可能伴随不同的方向场和弯曲。Run007 中轨道 20/21 解释了 A/R 的 C11 **净差**的 98.24%，但只占加权绝对差的 28.38%；其他位置的抵消使分母选择成为关键。轨道 20 自身热加冷的更新在 A/R 中分别为 +37.93/−55.18 µm。 [分轨积分与反例 · S5-C10](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/runs/Run007/RESULTS.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/research-portal/dark/native-pe11-sign.svg">
  <img src="assets/research-portal/light/native-pe11-sign.svg" alt="G1_B0 的实际终态方向场：N40 支承截面全部 4,032 个原生积分点的有符号轴向塑性应变。">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/research-portal/dark/pe11-integral.svg">
  <img src="assets/research-portal/light/pe11-integral.svg" alt="有符号轴向塑性应变、参考厚度力臂及其对弯曲加权贡献的示意；色块表示符号，并非应变云图。">
</picture>

Run008 在共同前缀之后每次只交换一对事件。三组首个改变事件的热加冷 C11 增量分别为 −45.901、−51.074、−61.245 µm，均符合冻结的负号标记；三例最终 |bow| 与 U2 极差却都增大。其中一个首变事件加热贡献 +24.946 µm，随后冷却贡献 −70.847 µm。事件解释取决于选取的观测窗口。 [首变事件观测 · S5-C11](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run008/FIRST_EVENT_INDEPENDENT_OBSERVATIONS.csv)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/research-portal/dark/shared-prefix.svg">
  <img src="assets/research-portal/light/shared-prefix.svg" alt="局部交换与参照共享前缀，从首个改变的事件起比较，保证此前的加载历史相同。">
</picture>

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

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/research-portal/dark/signed-bow.svg">
  <img src="assets/research-portal/light/signed-bow.svg" alt="取自公开 G1_B0 终态场的底边位移与抛物线弯曲分量；余下形状进入非弯曲 RMS。">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/research-portal/dark/bow-definition.svg">
  <img src="assets/research-portal/light/bow-definition.svg" alt="G1_B0 计算底边、参考线、端点弦、拟合形状及单点残差。跨中模态振幅为 +12.039 µm，非弯曲 RMS 为 26.781 µm。">
</picture>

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

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/research-portal/dark/kernel-and-derivative.svg">
  <img src="assets/research-portal/light/kernel-and-derivative.svg" alt="解析曲线 K/L 与对物理坐标的导数 dK/dx 随归一化板长变化；核在端点为零，导数在跨中换号。">
</picture>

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

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/research-portal/dark/delta-scatter.svg">
  <img src="assets/research-portal/light/delta-scatter.svg" alt="四个 N40 背景的 28 个变体；弯曲变化量与 C11 变化量接近单位斜率参照线。正负变化均计入方向一致性。">
</picture>

方向正确仍可能有较大相对误差。**G3_S1** 的 Δbow 为 −8.932 µm、ΔC11 为 −2.296 µm，误差 +6.637 µm。最大绝对误差 **G3_C12** 对应 −60.916 和 −51.669 µm，误差 +9.247 µm；误差由未舍入值计算。28/28 统计有符号变化的方向，其中也包括变形增大的情形。 [全部残差 · S5-C12](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run009/s5_relation_residuals.csv)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/research-portal/dark/residuals.svg">
  <img src="assets/research-portal/light/residuals.svg" alt="四个背景的逐例有符号残差；G3_C12 绝对误差最大，G3_S1 为弯曲变化较弱的案例。">
</picture>

| 状态到形貌模型比较 | 28 个变体上的 MAE（µm） |
|---|---:|
| 仅用基线弯曲 | 113.158 |
| 直接用 C11 | 17.889 |
| 共享参考偏置 | 12.643 |
| 背景偏置，斜率为一 | 3.360 |
| 辅助拟合公共斜率 | 3.003 |

辅助模型以 **G1/G2 的八个单交换**拟合过原点的 Δbow–ΔC11 公共斜率，得到 $\gamma=1.0088903943$ 。全部变体的 3.003 µm 包含这八个拟合样本；拟合八例、留出的 G3/G4 单交换八例、留出的双交换及块扰动十二例的 MAE 分别为 3.294、3.244、2.647 µm。分阶段揭示中，在 20 个基线及单交换的结果出现后，先冻结八个双交换的数值叠加预报，再揭示十二个留出结果；其余四个块扰动没有这项基于序列的预报。由单交换响应形成的预报与求解后状态到形貌的检验采用不同输入。 [拟合与留出表 · S5-C13–14](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run009/M3_declared_fit_and_evaluation.csv) · [模型比较](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run009/s5_model_comparison.csv)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/research-portal/dark/calibration-errors.svg">
  <img src="assets/research-portal/light/calibration-errors.svg" alt="在公开场上评价五种校准方式；公共斜率的全例 MAE 包括八个拟合变体。">
</picture>


<a name="history"></a>

## 局部扰动、非加和性与历史依赖

两个互不重叠的局部交换共同实施时，效应是否等于两次单独实施之和？Run010 回读 Run009 的历史。在同背景内，比较 B0、两条单交换及对应双交换（S1/S2 对应 C12，S3/S4 对应 C34）。分别对 signed bow 和 PE11 投影计算交互。每个四元对照使用四个相关案例，同一背景的两组对照共享 B0。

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

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/research-portal/dark/non-additivity.svg">
  <img src="assets/research-portal/light/non-additivity.svg" alt="由匹配的基线和单交换得到八个有符号双交换弯曲交互；G1_C34 与 G2_C34 的较大交互方向相反。">
</picture>

在每个共同热/冷端点，将 $J_C$ 分解到区域 $j$ 。终态各区绝对贡献之和 $A_C$ 度量抵消之前的幅度，与净交互比较得到空间抵消指标。时间指标则比较观测窗口起止的净变化与逐相邻端点累积的绝对变化。

$$
A_C=\sum_{j=1}^{42}|J_{C,j}(t_f)|,\qquad \eta_x=1-\frac{|J_C(t_f)|}{A_C}.
$$

$$
V_C=\sum_{k=2}^{81}|J_C(t_k)-J_C(t_{k-1})|,\qquad
\eta_t=1-\frac{|J_C(t_{81})-J_C(t_1)|}{V_C}.
$$

两个比值都需要可分辨的正分母；接近零时按协议的数值护栏记为未定义。第一个**实际保存**的端点在第一次加热后；编号 0 是共同初态的代数差，缺少绝对初态场采样。上式只用端点 1–81。八组对照 × 81 个观测端点 × 42 个区域给出 **27,216 条端点–区域记录**，多行共享同一批案例和加载历史。 [Run010 定义及全部对照 · S5-C15–16](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/HISTORY_DEPENDENCE_AND_NON_ADDITIVITY.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/research-portal/dark/g3-c34-cancellation.svg">
  <img src="assets/research-portal/light/g3-c34-cancellation.svg" alt="G3_C34 共同端点时序：弯曲交互绝对值在某个采样端点达到 73.241 µm，终态绝对值为 5.591 µm。">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/research-portal/dark/regional-interaction.svg">
  <img src="assets/research-portal/light/regional-interaction.svg" alt="G3_C34 终冷时 42 区带符号贡献；绝对和为 161.233 µm，C11 净和为 −5.540 µm。">
</picture>

**G3_C34 终态弯曲近似可加，过程中却有显著交互。** 终态 $J_b=-5.591$ µm，观测端点上的最大 $|J_b|$ 为 73.241 µm；终态 $A_C=161.233$ µm， $\eta_x=0.96564$ 、 $\eta_t=0.97406$ 。端点之间的连续时间峰值未知。G1_C12 的终态 $J_b$ 更小，但 $A_C$ 仅 0.603 µm，解释抵消率时必须同时看绝对量级。G2_C34 在事件 20 加热同一条轨道 19 时，不同前史下该区域的更新分别为 −60.109、+24.436 µm。层温度、应力与已有塑性共同变化，对照支持历史依赖，各因素的独立因果份额尚未分离。 [端点时序](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run010/all8_endpoint_trajectories.csv) · [区域时序](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run010/all8_all42_region_trajectories.csv) · [同轨加热对照](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run010/same_current_heating_comparisons.csv)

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

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/research-portal/dark/agenthub.svg">
  <img src="assets/research-portal/light/agenthub.svg" alt="历史 AgentHub 的角色与执行交接：Mechanism 与 CAE、ODB 协作，人类决定数值工作授权。">
</picture>

研究问题转化为假说、匹配对照及冻结评分协议；CAE 准备算例，ODB 核查提取，独立复核比较预测与观测。反例可以推动修订解释或终止路线。Run007 的中央轨净占比、Run008 不利的终态变形以及 Run009 弱变化例的残差，共同说明为何协议要同时保存符号和幅值。 [假说修订](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/agentic-research/HYPOTHESIS_REVISION.md) · [人类决策](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/agentic-research/HUMAN_INVOLVEMENT.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/research-portal/dark/hypothesis-revision.svg">
  <img src="assets/research-portal/light/hypothesis-revision.svg" alt="冻结假说、受控数值对照、独立场提取和反例驱动解释修订的示意图。">
</picture>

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

<a name="evidence"></a>

## 科研证据、访问与复算

Stage 5 发布索引含 **395 条证据记录**，其中 **193 条公开投影指向 178 个不同文件**。发布内容索引 **24 项声明**、**94 份不同数值 CSV**、165,450 条历史底边节点观测、32 份终态场数据及原有的 14 组明暗主题图。各数值分母不同：同图两种主题只算一组，许多节点行与端点行复用同一算例。八组四元对照和 27,216 条端点–区域记录也复用前述案例。原始 ODB/CAE 和 Stage 2–4 完整私有资产未收进普通 Git；部分文件具有公开身份与哈希，访问条件另有登记。 [公开清单](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/PUBLIC_EVIDENCE_MANIFEST.csv) · [获取条件](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/docs/DATA_AVAILABILITY.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/research-portal/dark/evidence-chain.svg">
  <img src="assets/research-portal/light/evidence-chain.svg" alt="科研声明沿 Run、案例及模型身份追溯至场提取、派生数据和解释；外部哈希标识文件身份，实际获取另查清单。">
</picture>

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
