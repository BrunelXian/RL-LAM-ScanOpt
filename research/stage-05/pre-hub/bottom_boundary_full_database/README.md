# bottom_boundary_full_database

## Which archived bottom-edge measurements can be compared?

Inventory contained 1,368 entries. The extraction audit separated 1,280 PASS, 42 WARNING and 46 FAIL. At the last readable step and frame, the extractor selected the reference minimum-y boundary and retained nodal U2 and the arithmetic mean of incident ELEMENT_NODAL S11 contributions, with extrema and contribution counts. The collection contains 165,450 nodal observations. A saved frame may precede final cooling. Duplicates, interrupted jobs and missing metadata therefore matter before testing rank-order mechanisms.

Scan order and source identity accompany each row. The question at this stage was measurement eligibility; feature regressions came in v01.

## Archived scientific account

# bottom_boundary_full_database

**原始身份**　`bottom_boundary_full_database`，属于 Stage 4–5 机制研究过渡期。没有据此补造 AgentHub Run 编号。

底边数据库首先固定测量口径：最后非空分析步末帧、参考最小 y 底边、nodal U2、ELEMENT_NODAL S11 在各节点按所有邻单元贡献算术均值。每节点同时保留 min/max/计数。库存1368项含无法打开或元数据缺失条目；可读末帧不自动满足最终冷却条件。

底边场数据产品；跨阶段旧 ODB，未新增 FEA。

| 核查 | 数量 |
| --- | --- |
| 原始审计条目 | 1368 |
| PASS | 1280 |
| WARNING | 42 |
| FAIL | 46 |
| 节点行 | 165450 |
| ELEMENT_NODAL 应力贡献 | 328256 |

## 同期出处

- `S5E-ba4f6a53995d`　`archive asset BOTTOM_BOUNDARY_FULL_DATABASE_REPORT.md`
- `S5E-ff440e4a06af`　`archive asset bottom_boundary_extraction_audit.csv`
- `S5E-8f5f1fc6ec2d`　`archive asset bottom_boundary_U2_S11_master.csv`

## Data, definitions and diagnostics

- [bottom_boundary_extraction_audit.csv](../../../../data/bottom_boundary_full_database/bottom_boundary_extraction_audit.csv) · S5E-ff440e4a06af
- [bottom_boundary_case_summary.csv](../../../../data/bottom_boundary_full_database/bottom_boundary_case_summary.csv) · F-eff77647e73cbff622bc
- [HISTORICAL_RESULTS.md](HISTORICAL_RESULTS.md) · S5E-ba4f6a53995d
