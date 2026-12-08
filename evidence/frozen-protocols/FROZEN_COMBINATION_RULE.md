# Frozen combination rule, v1

For C12: b_hat=b(S1)+b(S2)-b(B0); for C34 replace singles with S3,S4. Same signed arithmetic for C11. No fitting. Prediction uses the two measured single-swap responses and their background baseline; it is prospective combination prediction after component calibration, NOT raw-sequence-only prediction.

J_b=b(C)-b(Sa)-b(Sb)+b(B0); J_C=C(C)-C(Sa)-C(Sb)+C(B0). Report signed J, absolute error, sign of delta, and normalization by |deltaSa|+|deltaSb| only if safely nonzero using frozen arithmetic guard. Report cancellation explicitly; never normalize by a nearly cancelling predicted net delta. No empirical threshold selected after seeing combinations.

S1/S2 act on distant outer regions; S3/S4 on adjacent central neighbourhoods. Both pairs are disjoint permutations but may interact through global state/history. The contrast tests whether interaction is weaker in C12; no guaranteed sign/direction is asserted. All eight combinations remain in report. Additivity of spatial integration within one solution does not imply additivity between nonlinear solutions.

After Stage A extraction, save exact numeric predictions for all8 combos with component-source/cache hashes, coefficients (M3 separately), timestamp and file SHA256 before any Stage B target revelation. Pressure tests have primary M2 formula but no frozen sequence-only directional outcome. No result-dependent case deletion.
