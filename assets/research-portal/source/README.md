# Figure sources

The twelve portal figures in this directory use two editable colour palettes. Run the following with Python 3.11 or later from the repository root. Rendering uses the standard library and the bundled chart slice.

```sh
python -B assets/research-portal/source/render.py
```

SVGs retain text and use Lato with Segoe UI and Arial fallbacks. Source geometry, units and colours are shared between light and dark editions. Titles and descriptions are in [figure.json](figure.json). The original Stage 5 figures and their extraction code are available at the [frozen figure directory](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/dd891702fc17ad15ac5579857797bfaa71bb4fc5/figures).

| Portal figure | Kind | Input or construction |
|---|---|---|
| research-evolution | Research history schematic | [Early RL prototype](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/a0eccdd6d7e307cb5dfd93708e61649464175550), [Stage 2](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/426d75547c6cd3e5550e2d9d7511c6e9f7bd8854), [Stage 3](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a), [Stage 4](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/91ef518086cdbea3864b6653285f52b98dcd2d25), [Stage 5](https://github.com/BrunelXian/RL-LAM-ScanOpt/tree/dd891702fc17ad15ac5579857797bfaa71bb4fc5) |
| order-and-teacher | Research design schematic | Illustrative six-track permutations. Numbered tracks convey visit order only. |
| fixed-n-comparison | Derived numerical result | Five selected strategies from nine labelled engineering controls plus the minimum among 234 labelled GNN/RL-family candidates. Run84 uses the ROI pure U2 range. All six plotted values are also public in the N32 subset of the [Run78 legacy crosswalk](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a/outputs/stage3_run_78_final_evidence_freeze_package/FROZEN_stage3_combined552_plus_N32_teacher_dataset.csv). |
| variable-n-pools | Derived numerical result | Run78 combined552 and the PPO final 320 teacher rows, grouped by N; metre-to-micrometre conversion. |
| teacher-section | Model schematic | N40 dimensions, BF heating and the two actual endpoint restraints from [FEA methods](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/research/stage-05/FEA_METHODS.md). The width-to-thickness ratio is enlarged vertically. |
| reversal-results | Derived numerical result | Run006 full-domain U2 range and bottom-node signed bow; metres converted to micrometres. |
| kernel-and-derivative | Analytical figure | $K/L=(5/8)(\xi-2\xi^3+\xi^4)$ and $dK/dx=d(K/L)/d\xi=(5/8)(1-6\xi^2+4\xi^3)$. [Frozen formulation](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/evidence/frozen-protocols/FROZEN_STATE_RELATION_AND_EVALUATION.md) |
| calibration-errors | Derived numerical result | Five aggregate MAEs recomputed from the 28 residuals, plus the G3_S1 weak response and G3_C12 maximum absolute error. The fitted-slope aggregate includes G1/G2 single swaps used in fitting. |
| regional-interaction | Derived numerical result | G3_C34 endpoint 81; signed regional quartet differences ordered by physical position. Original region IDs 40 and 41 mark unheated left and right edges. |
| native-pe11-sign | Derived numerical field | [G1_B0 native integration-point cache](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/Run009/fields/G1_B0.npz). Sign at each point, and signed contributions grouped by reference depth after applying the full spatial quadrature. The right panel is a depth grouping distinct from the 42 longitudinal regions. |
| bow-definition | Annotated numerical field | Same G1_B0 cache. Projection of 169 final nodal U2 values onto the chord-corrected parabola, with the actual largest absolute local residual and the amplitude at midspan marked. |
| boundary-alignment | Derived numerical result | [2,100 original N24 bottom-node observations](https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/dd891702fc17ad15ac5579857797bfaa71bb4fc5/data/N24-BC/bottom_edge_raw_nodes.csv). Recompute raw U2 ranges and normal-distance ranges using each deformed endpoint chord; divide BC-C by its matched BC-A value. Both axes refer to the bottom edge. |

[chart-data.json](chart-data.json) stores the chart values, units, source identifiers and SHA-256 checksums. [extract.py](extract.py) reconstructs every plotted numerical value from the frozen Git commits. The Run84 denominator counts (9 and 234) are transcribed from its two separately held audit tables. Supplying those tables additionally checks their hashes, row counts, six plotted labels and GNN/RL-family minimum.

Re-extraction also requires NumPy to read the native NPZ. The SVG renderer itself runs without NumPy.

```sh
python -B assets/research-portal/source/extract.py --repo /path/to/repository
```
