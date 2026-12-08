# Finite-element methods and model identity

The mechanism experiments used the Stage 3/5 pre-partitioned volumetric-heat teacher. The N40 plate is 84 × 3 mm in two-dimensional plane strain; 1,183 nodes and 1,008 coupled CPE4T quadrilaterals supply 4,032 native integration points. Each order permutes heat application across a mesh already present. Stage 4's attempted multi-event material activation and drop deposition belongs to a different model family. Its successful single-drop calculation and failed multi-event diagnostics cannot validate this teacher.

## Geometry, heat and restraint

The release binds each of the 32 Run009 jobs to its exact input SHA-256 and model ID. In G1_B0 node 127 at (0, 0) fixes U1/U2, and node 3 at the other bottom endpoint fixes U2. One end can move longitudinally. The per-model register gives original set names, degree of freedom, node labels and coordinates. The initial temperature is 20 in the deck scale. A volumetric BF of 8×10¹⁰ in input units heats the selected track region. This is a body input; converting to machine power would require the deposited volume and efficiency. The external film coefficient is 46.5 with sink temperature 20; emissivity is 0.285. The deck explicitly sets radiation absolute zero to −173.15 and Stefan–Boltzmann constant to 5.67×10⁻⁸. The intended temperature reference is unresolved.

Each of 40 heating steps lasts 0.2 s, each inter-track cooling step 3.4 s, then final cooling lasts 1,200 s (1,344 s total). Nonlinear geometry is enabled. The Run009 RES0 first heating card specifies initial 0.001, time period 0.2, minimum 2×10⁻³⁰ and maximum 0.01 s, DELTMX 400. Accepted solver increments can depart from the initial suggestion. The actual controls of another resolution or run must be read with its model ID. [Parameters](../../models/model_parameter_register.csv) · [Boundary conditions](../../models/model_boundary_condition_register.csv)

## Material and outputs

The historical SS316L For AM material has temperature-dependent conductivity, density, elastic modulus, expansion, plastic yield stress and specific heat, with a latent-heat interval. For orientation, the elastic input changes from 2.08×10¹¹ at 20 to 1×10⁶ at 3000, with ν=0.3. Yield entries specify zero plastic strain at each temperature. The parameter table preserves the full ordinates, original precision, units as documented, input-card locators and model identifiers. High-temperature tables and the radiation origin carry directly into any interpretation.

Historical Abaqus/CAE 2024 export and Abaqus 2024 job records are distinct provenance. Requested nodal U/temperature and IP S, PE, PEEQ, with LE, EE, THE, COORD and IVOL where available, support different diagnostics. PE11 is the signed axial component. Nodal U2, bottom element-nodal averaged S11, IP S11 and full-domain Mises have different sampling positions. Use final cooling for the residual measures and the recorded event clock for trajectory comparisons. Three-dimensional bead geometry, melt flow, metallurgical transformation and measured release from fixtures are outside the verified configuration.

## Model families in comparisons

| Family | Intervention or contrast | Evidence |
|---|---|---|
| N24 BC-A/BC-C | Independent support comparison across ten strategies | [Paired metrics](../../data/N24-BC/s4_n24_boundary_recomputation.csv) |
| N40 pilot / RES0 | Within-background orders; four Run009 baselines | [32 identities and orders](../../evidence/external-assets/run009-identity.csv) |
| v04 RES0/1/2 | Two orders, three time resolutions, same mesh | [Resolution response](../../data/numerical_pe_verification_v04/response_by_resolution.csv) |
| Run004 M/I | Maximum versus initial increment changed separately from RES2 | [Intervention results](../../data/Run004/scalar_interventions.csv) |

[Warnings and numerical reliability](NUMERICAL_RELIABILITY.md) · [Field extraction and projection](PHENOMENOLOGICAL_MODEL.md)

