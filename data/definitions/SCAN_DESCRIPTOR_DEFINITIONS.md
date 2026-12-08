# Scan descriptor definitions — design baseline v0

主定义保持 Obsidian §4，不建立同名新公式。完整轨道编号0…N−1；轨道中心从INP节点/单元连通性及 set_body_heat_i 的几何包围盒中心恢复。核查单调、等距；距离取中心间欧氏距离，本数据等高平行轨道化为x距离。Ls取最外侧轨道中心间距，不是板宽。所有主样本有INP几何证据。

- R_local = mean[ d(i_t,i_(t+1)) ≤ r_s ]，主 r_s=一个轨道间距（邻轨），固定相对容差1e−5只处理INP坐标舍入；敏感性r_s=2、3个间距。short_jump_fraction是别名，不重复建模。
- G_m = mean_t {2/[m(m−1)] sum_(a<b in window) d(i_a,i_b)/Ls}，m=ceil(N/4)。只检查ceil(N/8)、ceil(N/2)两个敏感性窗口，不择优替换主m。
- local runs按不满足短跳处分段，包含长度1；均值N/B与R代数相关，仅作描述。保留q90/max供缺失变量诊断。
- tau_neighbor = 空间邻轨 start-time gap的中位数。另存q25/q75。tau_gap_median按“较晚开始−较早结束”计算，绝不混称。
- timing来自INP规定scan/cool步骤，不是真实NC或测量日志。完整样本为0.2加热+3.4冷却，每次开始相隔3.6。因此tau_norm = tau_neighbor/[3.6(N−1)] 等于邻轨执行序号间隔的归一化中位数；不能据此识别独立的等待时间物理效应。
- jump mean/median/q10/q90均除Ls。long-jump fraction阈值0.5 Ls。
- early coverage = 首ceil(N/4)事件的位置跨度/Ls。early_centre_edge = mean(2|p−0.5|)，越大越靠边。early_left_right=mean(p)−0.5。它们是已有计划允许的辅助位置特征，不冒称热场。
- recent_dispersion = 当前轨道距最近4个已扫描轨道的平均归一化距离，再对事件平均；h=2/8仅敏感性。
- 第二轮可选timeweighted recent：相同几何量，用exp[−(t_start−past_end)/tau_c]权重；tau_c=3.6/14.4/57.6秒，能量相同故相对能量权重抵消。没有校准热记忆，不进入核心模型。

N、r_s、m、history、阈值全部保存在config.json。仅INP核实完整排列进入主模型；masked子集并非坏数据，另存有效空间响应但不能混进固定全轨道集合模型。

可靠性首先指可重算和不依赖FEA结果，而不是预测能力。R与runs均值、G与recent、tau与事件序号存在冗余。descriptor_redundancy.csv给出秩相关；没有把所有量一起堆入高阶多项式。
