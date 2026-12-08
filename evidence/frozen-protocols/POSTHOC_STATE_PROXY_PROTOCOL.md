# Post-hoc state diagnostic: spatial placement versus global PE moment

Declared after RES0 A/B review and before RES1 or RES2 state extraction. Not part of original primary stability metrics; cannot establish prospective sequence prediction. No coefficients fitted. Three competing approximations are retained on all six configurations.

Under small-slope beam kinematics u(x,z)=-z theta(x), v(x,z)=w(x): m_epsilon=-theta-prime, gamma12=w-prime-theta, hence -w-second=m_epsilon-gamma12-prime. Project the zero-endpoint solution onto b=4xi(1-xi) with the frozen bow weights. Its Green functional is K(x)=L(5/8)(xi-2xi^3+xi^4), K-prime=(5/8)(1-6xi^2+4xi^3).

Diagnostic1: L²/8 * domain mean PE11 moment. Diagnostic2: integral K(x)*m_PE11(x) dx, using IP reference quadrature. Diagnostic3: diagnostic2 + integral K-prime(x)*mean_PE12(x) dx. All three assume plastic strain components can act as a small-strain eigenstrain proxy and neglect stress, finite-strain path dependence, non-beam thickness displacement, and plane-strain multiaxial elastic constraints. Failure is allowed and informative. The LE analogue is only a kinematic control, not independent evidence. PE12 convention is engineering shear, consistent with gamma12 in this derivation.

Synthetic limits: constant m gives bow=mL²/8; constant gamma gives zero chord-removed bow. No parameter tuning, fitting, sequence generation or extra solver. Any good result remains a FEA-state diagnostic restricted to this pair, to be tested under RES1/2 drift; it is not an actionable scan-order law.
