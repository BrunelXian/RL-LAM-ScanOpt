# Six research contributions · English captions

### 01 Let reinforcement learning explore; let finite elements decide

Reinforcement learning policies and engineering heuristics propose scan orders. A surrogate teacher ranks the candidates, and Abaqus evaluates a selected batch through final cooling. The resulting displacement, plastic strain and residual tensile stress train the surrogate, whose updated reward guides the next round of exploration.

### 02 High-performing process strategies do not always match engineers’ first intuition

On the 32-track model, the best learning-assisted candidate kept the odd–even grouping but doubled back within the odd tracks. Abaqus gave a final-cooled vertical displacement range of 47.09 µm in the reference region, compared with 99.72 µm for odd–even interlacing, the best engineering rule tested.

### 03 Agent-led scientific discovery

The human researcher sets the objective and budget and authorises solves. The AgentHub team proposes mechanisms, designs controlled comparisons and independently checks the fields. In all three Run008 swaps, the strain projection fell as expected at the first changed event, yet the final bow magnitude increased. This counterexample led the team to test whether the terminal plastic-strain field could quantitatively explain the final bow across four scan backgrounds in Run009.

### 04 A scan order can reduce both distortion and residual tensile stress

Swapping two pairs of tracks in the N40 raster baseline produced G2_C12, reducing the global U2 range from 1446.41 to 1283.15 µm and the bottom-edge peak tensile S11 from 6.23 to 2.93 MPa. Three of the seven variants tested against this baseline reduced both metrics.

### 05 Disperse heat input globally; tune scan continuity locally

The same illustrative sequence is shown at the scale of the whole plate and of neighbouring tracks. Moving between regions is intended to limit overall heat build-up, while neighbouring tracks can be scanned consecutively or with a distant visit in between. Method C outperformed raster scanning on five of six matched masks. Across 1,228 archived simulations, an interaction between global dispersion and local grouping was supported only at some track counts.

### 06 Quantitatively reconstruct the final bow from plastic memory

Reversing the N40 scan order reduced the final signed bow from +147.81 to +12.04 µm. Spatially weighting the actual terminal PE11 fields of the target and its baseline gives two C11 projections, whose difference is added to the known finite element baseline bow for that background. Across 28 perturbations in four backgrounds, ΔC11 and ΔBow had the same sign in every case, with a mean absolute reconstruction error of 3.36 µm. Double swaps also showed how interactions between local changes can cancel across regions and scan stages.
