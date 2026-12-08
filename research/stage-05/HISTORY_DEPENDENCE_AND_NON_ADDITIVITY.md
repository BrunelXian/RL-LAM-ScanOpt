# History dependence and the non-additivity of local swaps

[中文原研究报告](HISTORY_DEPENDENCE_AND_NON_ADDITIVITY.zh-CN.md) · [Frozen combination rule](../../evidence/frozen-protocols/FROZEN_COMBINATION_RULE.md) · [Run010](runs/Run010/README.md)

For each background B0 compare two single swaps Sa and Sb with their disjoint double C. C12 combines S1 and S2, C34 combines S3 and S4. For Y equal to signed bow or C11, define $J_Y=Y(C)-Y(S_a)-Y(S_b)+Y(B0)$. The prospective combination forecast uses the measured single-swap responses. The subsequent regional and temporal explanation uses the already computed histories. All four backgrounds and both quartets per background are retained; the cases chosen for detailed interpretation were selected after their outcomes were known.

At matched endpoint t, sum the signed interaction of the 42 regions to recover $J_C(t)$. The absolute regional sum $A_C(t)=\sum_r |J_{C,r}(t)|$ measures magnitudes before cancellation. The spatial cancellation fraction is $1-|J_C|/A_C$. The observed-endpoint temporal variation is $V_C=\sum_{k=2}^{81}|J_C(t_k)-J_C(t_{k-1})|$ and its cancellation fraction is $1-|J_C(t_{81})-J_C(t_1)|/V_C$. Near-zero denominators use the recorded guards. A separately labelled historical convention includes the algebraic common initial difference. The 81 measured endpoints follow 40 heating/cooling pairs and final cooling. Endpoint 0 represents the common initial difference; absolute initial field samples were unavailable.

## Eight terminal comparisons

Jb, JC and AC in µm. Temporal cancellation below starts at the first observed endpoint.

| case_id | J_b_final_um | J_C_final_um | A_C_final_um | eta_x | eta_t_first_endpoint_to_final |
|---|---|---|---|---|---|
| G1_C12 | -0.07844004513000374 | -0.09761880965276644 | 0.6031598721281595 | 0.8381543365802286 | 0.9374789583453536 |
| G1_C34 | 43.66989173670246 | 41.2282597291147 | 164.5373664071252 | 0.7494291987930509 | 0.8603435120858184 |
| G2_C12 | 0.42821896586043434 | 0.6041087859704354 | 1.484708342986965 | 0.5931128232531666 | 0.7204049977652979 |
| G2_C34 | -69.58241061573597 | -68.9667254837943 | 121.76678730336283 | 0.43361628395455215 | 0.6596834105515583 |
| G3_C12 | -1.773596134811001 | -2.1121013760608895 | 9.555241409345458 | 0.7789588681668306 | 0.8381130562587692 |
| G3_C34 | -5.591382165845514 | -5.540389949199942 | 161.23288613453812 | 0.9656373455687145 | 0.9740635861553779 |
| G4_C12 | 4.3206147873156056 | 4.576429988157769 | 17.328757295358464 | 0.735905471456769 | 0.7708787725859829 |
| G4_C34 | -55.44935114172589 | -54.56190445169004 | 103.9031268845353 | 0.47487716599402063 | 0.6433014454901298 |

G1_C12 ended close to additivity, yet its absolute regional interaction was only 0.603 µm. A high cancellation ratio alone gives little evidence of a substantial process effect. G1_C34 and G2_C34 departed in opposite directions (+43.670 and −69.582 µm in Jb). For G2_C34 the corresponding load at event 20 on track 19 produced regional ΔC11 updates of −60.109 and +24.436 µm in two histories. G3_C34 ended at −5.591 µm while its common-endpoint |Jb| reached 73.241 µm and final AC reached 161.233 µm. G4_C34 retained −55.449 µm in Jb. Spatial cancellation at one endpoint and temporal cancellation across endpoints answer different questions.

Differences in layer temperature, S11, S33 and directional plastic state are jointly observed. Comparing equal current tracks or similar layer temperatures constrains explanations but does not isolate the independent causal contributions of temperature, residual stress and prior plastic strain. No new solver job or fitted coefficient was needed for Run010. Claims S5-C15–S5-C17.

[All 27,216 regional observations](../../data/Run010/all8_all42_region_trajectories.csv) · [Endpoint trajectories](../../data/Run010/all8_endpoint_trajectories.csv) · [Same-load contrasts](../../data/Run010/same_current_heating_comparisons.csv) · [Quartet arithmetic](../../scripts/reproduce/recompute.py)
