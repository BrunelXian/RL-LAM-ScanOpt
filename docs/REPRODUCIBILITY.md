# Reproducing the publication

From a checkout with Python 3.11, NumPy 2.x and Matplotlib 3.10, run the commands below. All data reads are local. No solver, model training or AgentHub service is needed for these checks.

```sh
python scripts/reproduce/recompute.py
python figures/source/render.py
python scripts/reproduce/validate.py
```

The first command reconstructs C11 and bow from native numeric arrays independently of the archived scalar table. It compares all 32 configurations, 28 case residuals, all eight end-state four-case differences, the 81 × 42 regional partitions and both cancellation measures. It prints group errors and case identities. The second command renders each theme from scientific tables, the analytical kernel or explicitly labelled schematics. [Frozen evaluation](../evidence/frozen-protocols/FROZEN_STATE_RELATION_AND_EVALUATION.md) · [Independent checks](../evidence/independent-verification/README.md)

The public reproduction starts from exported fields and verifies a reduction. Independent solver convergence, toolchain recreation from Abaqus or a physical specimen require additional inputs. Public case projections retain original floating-point values; arithmetic uses float64 and the numerical check uses a 2×10⁻⁶ µm absolute tolerance for the cross-implementation comparisons.
