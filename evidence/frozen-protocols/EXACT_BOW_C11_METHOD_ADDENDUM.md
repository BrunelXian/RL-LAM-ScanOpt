# Run009 Exact Inherited Bow / C11 Method Addendum

Status: PREPARATION METHOD CLARIFICATION ONLY. No new Run009 results.

This append-only addendum resolves incomplete prose in the frozen proposal; it does not change the original formula, inputs, geometry, coefficient, output protocol, source code or frozen files. The authoritative implementation is mechanically copied by AST from the actual Run006 functions, not reconstructed from an informal description.

## Exact Implementations

Root: `archive asset stage5_run009_plastic_bow_validation_v01`.

- `scripts\odb_run009_inherited_math.py`: SHA256 `7a8dedaa8b1e2de91d325aca8f14112a1fd252b5f3a0ff2acfaad0d711ac2af1`.
- Source `archive asset odb_exec_frozen.py`: SHA256 `f9f2024287b7f760f7616ecc3e9491153cf03cca60c0c9b330c1c70f58676a10`. Functions weights, bow and gauss.
- Source `archive asset odb_exec_math.py`: SHA256 `37812f16e50560abbf8bb8bfd94bc8c150c6ea742e82579df509b242f200b4f9`. Function geometry.
- Reference `archive asset reference_geometry.npz`: SHA256 `86672cbb340fb665d20a8fa923839982915cb8f31e2ee681aedc0ddd7089c9c5`.
- Exact AST and source identities: `03_odb\EXACT_INHERITED_METHOD_BINDING.json`, SHA256 `01a01787d5464a71dd8e01e7797f8530cc3335eafc1406739b4d6f9e9ed7f5ce`.

These references are rechecked on recovery. Original files are not overwritten. Per-file size, mtime and full hashes appear in the output hash index and recovery revalidation.

## Signed Bow

Use all 169 reference bottom nodes sorted by original physical x, with U2 in original specimen axes. Define:

```text
xi = (x - x_left) / L
phi = 4*xi*(1-xi)
w = trapezoidal physical-x weights / L
chord = U2_left*(1-xi) + U2_right*xi
b = sum(w*(U2-chord)*phi) / sum(w*phi**2)
residual_RMS = sqrt(sum(w*(U2-chord-b*phi)**2))
```

Positive b is positive U2 above the endpoint chord. This is a single-coefficient weighted least-squares projection AFTER subtracting the endpoint-defined chord. It is NOT a simultaneous free-affine-plus-bow fit, a sine basis, a centre-node displacement, curvature or whole-model U2 range. The chord separates an endpoint translation/tilt component, not a best-fit affine component. Keep the full curve, endpoint values and non-bow residual alongside b.

Bow x uses `g.node_xy[bottom_indices,0]`, initial ODB reference coordinates retained in the inherited cache. It does not use deformed COORD. Whole-model U2 range uses all 1183 nodes; bottom U2 range uses 169 nodes and is reported separately. Neither range is interchangeable with signed bow or |bow|.

## C11

Reference geometry has 1008 CPE4T elements and 4032 native integration points. All 40 full-thickness track columns plus both unheated edges partition the full domain exactly once. The heating set covers only the top layer; it must not be used to truncate the full-thickness C11 columns.

```text
L, h = specimen dimensions from node_xy_input_reference
xi = (ip_x-x_min)/L
z = ip_y - sum(ip_y*w0)/sum(w0)
I = h**3/12
K = L*(5/8)*(xi - 2*xi**3 + xi**4)
k11 = K*z*w0/I
C11 = dot(native_IP_PE11, k11)
```

w0 is the inherited reference Gauss/Jacobian area weight per unit out-of-plane thickness, not current/deformed IVOL. Native element label, IP number, section point and instance identities must align before summation. Do not average PE over an element before multiplying by z. Units are metres for b and C11; report micrometres by multiplying by 1e6.

C11 contains no U data or displacement fit. No PEEQ, PE12, centre-only selection, current volume or new fitted coefficient substitutes for signed PE11. Bow and C11 reference arrays have intentionally different inherited coordinate precision: initial ODB x for bow versus input-reference geometry for dimensions/quadrature. Preserve and hash both; do not silently round or unify them.

## Floating-Point Clarification

The first independent preparation implementation used algebraically equivalent `L*5/8`; the actual frozen source uses `L*(5/8)`. An exact-bit assertion stopped before numerical table publication. Maximum covector difference was `7.589415207398531e-19`, up to 113 local float64 ULPs. The initial script is preserved as `03_odb\preparation_v1_before_f64_operation_order_clarification.py`.

The audit then used the mechanically preserved original operation order and verified its AST identity. This is neither a fitted change nor a newly accepted scientific tolerance. Source/helper/frozen proposal bytes were unchanged. The successful old-data reductions and all source hashes are retained; no failed attempt was erased.

## Interpretation

M2 uses new-case true FEA PE11 to predict a displacement projection after one measured baseline offset per group. It is a candidate state-response transfer relation, not a raw-sequence predictor, causal proof, amplitude-convergence certificate or experimental validation. Old Run008 observations remain discovery only.


## Recovery Verification

Actual task: `[internal record]`. New attempt: `[internal record]`; prior attempt preserved: `[internal record]`.
14/14 saved artifacts and 71/71 prior source references reverified; 17/17 registered inputs unchanged. 32/32 current INP hashes agree with both the independent ODB review and CAE manifest.
Recovery check at 2026-10-18T16:26:32.724390+00:00; formal completion time and result ID are recorded by Hub, not inferred from this report.
