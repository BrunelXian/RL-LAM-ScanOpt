# Frozen state–response relation, v1

Primary M2: b_hat(g,i)=b(g,0)+C11(g,i)-C11(g,0). Slope=1, no fitting. Secondary M0=b(g,0); M1=C11(g,i). Also report common-R offset M2R=C11(g,i)+b(G1,0)-C11(G1,0), including all four baselines. Per-group offset success must not hide common-offset failure.

C11=sum over ALL 42 regions and ALL integration points K(x)*z*PE11*w0/I; K=L*(5/8)*(xi-2*xi^3+xi^4), xi=(x-xmin)/L, I=h^3/12. Reference geometry, reference quadrature weights, signed PE11, original specimen axes. Units m internally, micrometres in reports. Preserve both unheated edges, fixed bounds and IP identities. Never substitute centre20/21 or PEEQ or deformed volume. Reuse verified Run006 geometry/bow definitions; real ODB review will hash-bind exact implementation before queue.

Signed bow is the inherited least-squares bottom-U2 global bow coefficient with rigid translation/tilt separated. U2 range is full-model signed max-minus-min. Bow and C11 are different quantities. New-case PE11 is FEA information, hence M2 is state–response mapping, NOT sequence-only prediction.

M3 secondary only: common gamma=sum(deltaC*deltaB)/sum(deltaC^2), zero-intercept, exactly the eight G1/G2 single swaps with each group's baseline subtracted. No tuning or group coefficients. Freeze gamma after Stage A, report training fit separately. Held evaluation: G3/G4 singles and ALL eight combinations and four pressure tests. Denominator zero => not estimable. M3 never replaces primary fixed-one M2.

Primary evaluation set: all28 variations; baselines are calibration references, not extra successes. Report per-group and equal-group pooled signed error, MAE, RMSE, max absolute error; same for common-R model, with baseline diagnostics separate. Report absolute MAE/RMSE improvement over M0. Ratios shown only when denominator exceeds 10 times float32-scaled arithmetic guard; otherwise NA. Guard is computational ambiguity, not engineering tolerance or convergence evidence. Preserve absolute values so a small denominator cannot manufacture improvement.

Delta-sign agreement uses a priori arithmetic guard epsilon=64*float32eps*max(abs(b),abs(b0),abs(C),abs(C0),1 micrometre), evaluated in consistent units; within guard labelled unresolved and retained, never silently counted correct. This guard does NOT cover time discretization. No new scientific PASS threshold based on old ~1.5um residuals. Report continuous errors, M0 improvement, offset stability and every counterexample; claims restricted to observed accuracy/domain.

Report e=b-C11 by background, per-group mean/range/std; rank strongest errors from all cases and display all pressure tests regardless of result. Auxiliary terms EE/THE, shear, higher modes and constraints may diagnose residuals after primary evaluation, but not retrofit M2. Engineering response checks: full U2range, signed/absolute bow, full169 bottom U2 and S11 curves, nonbow residual, bottom/IP S11positive peak and tensile integral/fraction, IP q95/peak location, S33/Mises, PEEQ. No desirability claim from bow alone.

Old Run008 three related points are discovery only. New MPI/THREADS-consistent baseline addresses execution mismatch; it does not establish amplitude convergence, thermal-scale correctness or experimental validation. Four backgrounds and related permutations are not32 independent random samples; event/IP counts are not sample counts.
