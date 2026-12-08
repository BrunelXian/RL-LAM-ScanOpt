# Spatial response and coupling protocol

ROI：初始坐标最小Y底边；当前数据提取最终step、最后frame。正式残余态要求final cooling 1200 s。原始U2为节点值，S11(x)为各节点ELEMENT_NODAL算术均值；S11_min/max为同节点贡献的包络，不是不同物理样本。native units保持：位移L、应力S、应力积分S·L；图中×1000与÷10^6仅显示倍率，不未经单位证据改称mm/MPa。

## 幅值、位置和空间积分

U2_min/max/range/abs_max来自原始节点，不使用平滑极值。mean、std、RMS为按实际x梯形积分的长度平均/加权总体标准差/均方根。integral(abs(U2))保留量纲。所有极值保留物理x及x_norm。S11同理，S11_abs_max=max(|min|,|max|)另在robustness表。

S11分段线性插值，在每个过零位置精确切段，积分positive及negative部分；tensile/compressive fraction按长度，不按节点数。最大连续正/负区间给zone width，单位L。zero crossings为分段线性过零，端点精确零亦记录；没有任意阈值隐藏小振荡。

localisation = L∫S²dx/(∫|S|dx)²；越大越集中，无量纲，均匀绝对应力为1。concentration=max|S| / mean_x|S|。它们不是全结构应力集中系数。

## 形状与导数

固定129点[0,1]线性插值，不外推，也不增加原网格实际分辨率。去端点连线后的U2投影至b(z)=4z(1−z)，a=<u−line,b>/<b,b>即有符号bending amplitude。mean slope、max|slope|、curvature RMS及max|curvature|采用Savitzky–Golay三次多项式9点窗，delta=L/128，边界interp。曲率指小斜率线性化u''，不是完整几何曲率；原始位移保留。sensitivity比较5/9/13点、未平滑二阶梯度、65/129/257点固定近似归一化窗和原节点9点窗。

turning points：SG曲线极大/极小，prominence=原曲线range的1%，防止浮点噪声计数。不能据此宣称独立形态聚类。asymmetry=RMS[(f(z)−f(1−z))/2]/RMS(f)。signed asymmetry=右半区均值−左半区均值。

DCT-II谱用于诊断，端点连线从U2移除，S11减均值，k=1…4定义相对低频；k≥5为相对高频。它不是纯机械mode分离，平滑弓形也有高阶DCT成分。补充检查波长<4个轨道间距的物理高频，kcut=floor[2L/(4pitch)]。相对频率与实际物理长度不能混用。

## U2–S11 coupling

Pearson/Spearman在相同129点计算，是单case曲线描述量，不把129点当独立样本作显著性检验。slope/curvature相关使用上述导数。cross-correlation每个lag重新中心化/标准化，只比较重叠区，搜索±0.2L，最大绝对相关的有符号值及lag并存；正lag表示S相对U向右移，命中搜索边界有flag，不能视为传播速度。

peak offset=x_S11_max−x_U2_abs_max（有符号、物理和归一化坐标）。top-quartile |curvature|与正且top-quartile S11区的Jaccard按均匀格点计算。inflection/stress transition alignment是每个u''过零点到最近S过零点的归一化距离均值；无过零点则缺失而非零。coupled asymmetry为两有符号半区差之积除各自RMS乘积。

stress localisation、concentration、相关及曲率均受采样/外推误差影响。S11_min/max包络和导数敏感性另存，不称统计置信区间。二维受约束底边终态不等同卸夹后的自由翘曲；没有从相关性推导弹性梁因果关系。
