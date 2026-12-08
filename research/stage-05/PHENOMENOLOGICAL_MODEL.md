# From an axial plastic strain field to one signed shape coefficient

[中文专论](PHENOMENOLOGICAL_MODEL.zh-CN.md) · [Frozen evaluation](../../evidence/frozen-protocols/FROZEN_STATE_RELATION_AND_EVALUATION.md) · [Exact historical method](../../evidence/frozen-protocols/EXACT_BOW_C11_METHOD_ADDENDUM.md) · [Executable check](../../scripts/reproduce/recompute.py)

The outcome is the fitted amplitude of the cooled specimen's bottom curve. The input includes the *computed final directional plastic strain field of the target*. Four N40 backgrounds each supply a known FEA baseline. This distinction determines which error the 28 comparisons measure. Claim IDs S5-C12–S5-C14.

## Measuring signed bow from U2

Select the 169 minimum-reference-y bottom nodes, sort them by reference x and retain the original nodal U2 sign. In specimen coordinates 1 is longitudinal, 2 points through the thickness and 3 is the constrained out-of-plane direction. Use the undeformed bottom-node coordinates as stored by the ODB for the chord, and the input mesh reference coordinates for plastic integration. Their rounding histories differ.

For $\xi_a=(x_a-x_L)/(x_R-x_L)$, fix the chord $c_a=(1-\xi_a)u_L+\xi_a u_R$ and $\phi_a=4\xi_a(1-\xi_a)$. The trapezoidal weights $w_a$ sum to one after division by the bottom span. An endpoint has half its neighbouring interval. Then

$$
b=\frac{\sum_a w_a (u_a-c_a)\phi_a}{\sum_a w_a\phi_a^2},\qquad
R_{\rm shape}=\sqrt{\sum_a w_a(u_a-c_a-b\phi_a)^2}.
$$

Positive $b$ denotes a positive-U2 projection above the chord. The non-bow RMS records shape omitted by this one coefficient. Full-domain U2 range takes the nodal maximum minus minimum over all 1,183 nodes. G1_B0, G1_P1 and G1_S3 have bows of +12.039, −18.107 and −2.773 µm while their full U2 ranges are 99.068, 88.125 and 101.636 µm. Residual stress and equivalent plastic strain have separate spatial statistics. [Engineering comparisons](../../data/Run010/all32_engineering_tradeoffs.csv)

## The plastic projection

Read the PE11 component of PE at its native integration points in the plate instance, retaining element and integration-point identities. PE11 is a dimensionless signed axial strain. PEEQ is an accumulated equivalent scalar and discards the axial sign. There are four points in each of 1,008 CPE4T elements. For a unit out-of-plane width, retain the reference quadrature area $w_{0,i}$, longitudinal position $\xi_i=(x_i-x_{\min})/L$ and arm $z_i=y_i-\sum_jw_{0,j}y_j/\sum_jw_{0,j}$. Use the reference section depth $h$ and $I=h^3/12$.

$$
K(\xi)=\frac{5L}{8}(\xi-2\xi^3+\xi^4),\qquad
C_{11}=\sum_i\frac{K(\xi_i)z_iw_{0,i}PE_{11,i}}{I}.
$$

In the small-slope beam construction $u=-z\theta$, $v=w$, the longitudinal strain moment is $-\theta'$ and engineering shear is $w'-\theta$. The chord-corrected displacement has zero values at both ends. Projecting the Green solution of $-w''=m_\epsilon-\gamma_{12}'$ onto $\phi$ gives the kernel above. For constant moment the projection tends to $mL^2/8$. Using plastic strain in place of total strain is an empirical step. Elastic constraint, thermal strain, finite rotations, shear and non-beam deformation can change the residual.

The kernel and arm carry metres, the reference area m² and the section moment per unit width m³. Both $C_{11}$ and $b$ have units of length, reported in µm. Each of 40 through-thickness track regions and two outer unheated edges contributes a signed subtotal. Summing all 42 reproduces the whole integral. Opposing regions cancel. Replacing the signed point values by PEEQ, deformed volume, or a selected central pair changes the tested quantity. [A20 regions](../../data/Run009/final42_contributions_all_A20.csv) · [B12 regions](../../data/Run009/final42_contributions_all_B12.csv)

## Calibration, reveal and errors

$$
\hat b_s=b_0+(C_s-C_0),\qquad e_s=\hat b_s-b_s .
$$

Each baseline fixes its own offset $b_0-C_0$. Groups are reversed reference R (G1), left-to-right raster (G2), maximin (G3) and quarter-interleaved (G4). Each has one B0, four single swaps, two double swaps and one block perturbation. Run008 was discovery evidence. In Run009 the 20 baseline/single outcomes preceded the frozen numeric combination forecasts and the restricted 12-case reveal. The target PE11 field is still required for this state-to-shape comparison. The separate double-swap forecast used observed single-swap outcomes. Frozen access order, retrospective field diagnosis and a future experiment have different evidential meanings. [Reveal protocol](../../evidence/frozen-protocols/RESULT_REVEAL_PROTOCOL.md) · [32 case identities](../../evidence/external-assets/run009-identity.csv)

All 28 variants have the same sign of $\Delta C_{11}$ and $\Delta b$. The fixed-slope relation gives mean signed error −0.4980 µm, MAE 3.3598 µm, RMSE 4.2767 µm and maximum absolute error 9.2474 µm (G3_C12). In that case $\Delta b=-60.916$ µm and $\Delta C=-51.669$ µm. In G3_S1 a correct direction accompanies a roughly 6.637 µm discrepancy on an 8.932 µm bow change. Four related groups of seven yield the same equally weighted MAE whether averaged by case or by group. Observed extrema are sample extrema.

The comparison includes a constant baseline, zero offset, one common R offset, the local fixed-slope model and a secondary calibrated slope ($\gamma=1.0088903943471832$). The secondary fit gives MAE 3.0028 µm on this comparison. The scope for the additional calibration is the staged protocol. A preserved sign can coexist with substantial errors in amplitude, large non-bow deformation or a worse engineering outcome. [All models and groups](../../data/Run009/s5_model_comparison.csv) · [28 case residuals](../../data/Run009/s5_relation_residuals.csv) · [Native projections](../../data/Run009/s5_native_reduction.csv)

## What remains to validate

These are 32 related simulations of one supported, two-dimensional, N40 pilot/RES0 model. Field-cache recomputation checks the numerical projection and units. It does not establish amplitude convergence of the FEA, supply a prospective map from an unseen permutation to its PE field, or validate a physical specimen. Independent changes of mesh, time history, material, support and specimen measurements require separate tests. [Numerical reliability](NUMERICAL_RELIABILITY.md) · [Physical validation status](../../experiments/README.md)

