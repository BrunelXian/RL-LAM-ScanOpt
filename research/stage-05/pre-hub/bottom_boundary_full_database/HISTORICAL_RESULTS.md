# Bottom boundary full ODB database report

- Verdict: `PASS_BOTTOM_BOUNDARY_U2_S11_FULL_DATABASE_READY`
- ODBs discovered: 1368
- ODBs processed/audited: 1368
- PASS: 1280
- WARNING: 42
- FAIL: 46
- Total bottom nodes in master: 165450
- Total S11 element-nodal values: 328256
- Metadata matched (N and scan order): 1280
- Metadata missing (N or scan order): 88
- Probable duplicate file count: 0
- Duplicate method: same job basename and size plus matching first/last 64 KiB; no files omitted.
- Scan roots: `archive asset RL-LAM-ScanOpt`; `archive asset RL-LAM-ScanOpt`
- Master CSV: `archive asset bottom_boundary_U2_S11_master.csv`
- Case summary CSV: `archive asset bottom_boundary_case_summary.csv`
- Audit CSV: `archive asset bottom_boundary_extraction_audit.csv`
- Inventory CSV: `archive asset bottom_boundary_odb_inventory.csv`
- Extraction method: initial-coordinate minimum Y, last nonempty analysis step/final frame, nodal U2, ELEMENT_NODAL S11, arithmetic mean of all S11 values per node.
- U2/S11 are in the ODB's native unit system; no conversion was applied.

## Per-N ODB counts

| N | ODBs |
| --- | ---: |
| 12 | 119 |
| 16 | 163 |
| 24 | 311 |
| 32 | 439 |
| 40 | 330 |
| 64 | 6 |

## Audited failures

- `archive asset J2D_N24_N24_A07_regular_jump_coprime.odb`: FAIL_ODB_OPEN — Cannot open file archive asset J2D_N24_N24_A07_regular_jump_coprime.odb. ***ERROR: Unable to procede.  Abaqus database file is corrupt:
  archive asset J2D_N24_N24_A07_regular_jump_coprime.odb
- `archive asset J2D_N16_N16_A01_raster_left_to_right.odb`: FAIL_STEP_FRAME — No analysis step with a frame
- `archive asset J2D_N16_N16_A02_odd_even_interlaced.odb`: FAIL_STEP_FRAME — No analysis step with a frame
- `archive asset J2D_N16_N16_A03_greedy_maximin_distance.odb`: FAIL_STEP_FRAME — No analysis step with a frame
- `archive asset J2D_N16_N16_A04_method_c_u2_first_engineering.odb`: FAIL_STEP_FRAME — No analysis step with a frame
- `archive asset J2D_N16_N16_A05_center_out.odb`: FAIL_STEP_FRAME — No analysis step with a frame
- `archive asset J2D_N16_N16_A06_edge_in_alternating.odb`: FAIL_STEP_FRAME — No analysis step with a frame
- `archive asset J2D_N16_N16_A07_regular_jump_coprime.odb`: FAIL_STEP_FRAME — No analysis step with a frame
- `archive asset J2D_N16_N16_A08_block_interleaved_quarters.odb`: FAIL_STEP_FRAME — No analysis step with a frame
- `archive asset J2D_N16_N16_A09_center_edge_alternating.odb`: FAIL_STEP_FRAME — No analysis step with a frame
- `archive asset J2D_N16_N16_A10_graph_pointer_policy_zero_shot_or_proxy_best.odb`: FAIL_ODB_OPEN — Cannot open file archive asset J2D_N16_N16_A10_graph_pointer_policy_zero_shot_or_proxy_best.odb. *** ERROR: No such file: archive asset J2D_N16_N16_A10_graph_pointer_policy_zero_shot_or_proxy_best.odb.
- `archive asset J2D_N16_N16_A11_graph_pointer_policy_diverse_01.odb`: FAIL_STEP_FRAME — No analysis step with a frame
- `archive asset J2D_N16_N16_A12_graph_pointer_policy_diverse_02.odb`: FAIL_STEP_FRAME — No analysis step with a frame
- `archive asset J2D_N16_N16_A13_graph_pointer_policy_anti_odd_even_novelty.odb`: FAIL_STEP_FRAME — No analysis step with a frame
- `archive asset J2D_N16_N16_A14_graph_pointer_policy_u2first_proxy.odb`: FAIL_STEP_FRAME — No analysis step with a frame
- `archive asset J2D_N16_N16_A15_graph_pointer_policy_balanced_dispersion_proxy.odb`: FAIL_ODB_OPEN — Cannot open file archive asset J2D_N16_N16_A15_graph_pointer_policy_balanced_dispersion_proxy.odb. *** ERROR: No such file: archive asset J2D_N16_N16_A15_graph_pointer_policy_balanced_dispersion_proxy.odb.
- `archive asset J2D_N24_N24_A01_raster_left_to_right.odb`: FAIL_STEP_FRAME — No analysis step with a frame
- `archive asset J2D_N24_N24_A02_odd_even_interlaced.odb`: FAIL_STEP_FRAME — No analysis step with a frame
- `archive asset J2D_N24_N24_A03_greedy_maximin_distance.odb`: FAIL_STEP_FRAME — No analysis step with a frame
- `archive asset J2D_N24_N24_A04_method_c_u2_first_engineering.odb`: FAIL_STEP_FRAME — No analysis step with a frame
- `archive asset J2D_N24_N24_A05_center_out.odb`: FAIL_STEP_FRAME — No analysis step with a frame
- `archive asset J2D_N24_N24_A06_edge_in_alternating.odb`: FAIL_STEP_FRAME — No analysis step with a frame
- `archive asset J2D_N24_N24_A07_regular_jump_coprime.odb`: FAIL_STEP_FRAME — No analysis step with a frame
- `archive asset J2D_N24_N24_A08_block_interleaved_quarters.odb`: FAIL_STEP_FRAME — No analysis step with a frame
- `archive asset J2D_N24_N24_A09_center_edge_alternating.odb`: FAIL_STEP_FRAME — No analysis step with a frame
- `archive asset J2D_N24_N24_A10_graph_pointer_policy_zero_shot_or_proxy_best.odb`: FAIL_ODB_OPEN — Cannot open file archive asset J2D_N24_N24_A10_graph_pointer_policy_zero_shot_or_proxy_best.odb. *** ERROR: No such file: archive asset J2D_N24_N24_A10_graph_pointer_policy_zero_shot_or_proxy_best.odb.
- `archive asset J2D_N24_N24_A11_graph_pointer_policy_diverse_01.odb`: FAIL_STEP_FRAME — No analysis step with a frame
- `archive asset J2D_N24_N24_A12_graph_pointer_policy_diverse_02.odb`: FAIL_STEP_FRAME — No analysis step with a frame
- `archive asset J2D_N24_N24_A13_graph_pointer_policy_anti_odd_even_novelty.odb`: FAIL_STEP_FRAME — No analysis step with a frame
- `archive asset J2D_N24_N24_A14_graph_pointer_policy_u2first_proxy.odb`: FAIL_STEP_FRAME — No analysis step with a frame
- `archive asset J2D_N24_N24_A15_graph_pointer_policy_balanced_dispersion_proxy.odb`: FAIL_ODB_OPEN — Cannot open file archive asset J2D_N24_N24_A15_graph_pointer_policy_balanced_dispersion_proxy.odb. *** ERROR: No such file: archive asset J2D_N24_N24_A15_graph_pointer_policy_balanced_dispersion_proxy.odb.
- `archive asset J2D_N40_N40_A01_raster_left_to_right.odb`: FAIL_STEP_FRAME — No analysis step with a frame
- `archive asset J2D_N40_N40_A02_odd_even_interlaced.odb`: FAIL_STEP_FRAME — No analysis step with a frame
- `archive asset J2D_N40_N40_A03_greedy_maximin_distance.odb`: FAIL_STEP_FRAME — No analysis step with a frame
- `archive asset J2D_N40_N40_A04_method_c_u2_first_engineering.odb`: FAIL_STEP_FRAME — No analysis step with a frame
- `archive asset J2D_N40_N40_A05_center_out.odb`: FAIL_STEP_FRAME — No analysis step with a frame
- `archive asset J2D_N40_N40_A06_edge_in_alternating.odb`: FAIL_STEP_FRAME — No analysis step with a frame
- `archive asset J2D_N40_N40_A07_regular_jump_coprime.odb`: FAIL_STEP_FRAME — No analysis step with a frame
- `archive asset J2D_N40_N40_A08_block_interleaved_quarters.odb`: FAIL_STEP_FRAME — No analysis step with a frame
- `archive asset J2D_N40_N40_A09_center_edge_alternating.odb`: FAIL_STEP_FRAME — No analysis step with a frame
- `archive asset J2D_N40_N40_A10_graph_pointer_policy_zero_shot_or_proxy_best.odb`: FAIL_ODB_OPEN — Cannot open file archive asset J2D_N40_N40_A10_graph_pointer_policy_zero_shot_or_proxy_best.odb. *** ERROR: No such file: archive asset J2D_N40_N40_A10_graph_pointer_policy_zero_shot_or_proxy_best.odb.
- `archive asset J2D_N40_N40_A11_graph_pointer_policy_diverse_01.odb`: FAIL_STEP_FRAME — No analysis step with a frame
- `archive asset J2D_N40_N40_A12_graph_pointer_policy_diverse_02.odb`: FAIL_STEP_FRAME — No analysis step with a frame
- `archive asset J2D_N40_N40_A13_graph_pointer_policy_anti_odd_even_novelty.odb`: FAIL_STEP_FRAME — No analysis step with a frame
- `archive asset J2D_N40_N40_A14_graph_pointer_policy_u2first_proxy.odb`: FAIL_STEP_FRAME — No analysis step with a frame
- `archive asset J2D_N40_N40_A15_graph_pointer_policy_balanced_dispersion_proxy.odb`: FAIL_ODB_OPEN — Cannot open file archive asset J2D_N40_N40_A15_graph_pointer_policy_balanced_dispersion_proxy.odb. *** ERROR: No such file: archive asset J2D_N40_N40_A15_graph_pointer_policy_balanced_dispersion_proxy.odb.

## Validation

Inventory/audit/summary path coverage, successful-case master coverage, CSV reread, U2 completeness, stress completeness, and x_norm bounds passed.
All ODB handles were closed in per-case finally blocks before this report was written.
