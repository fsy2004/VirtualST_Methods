# Small projective learning discriminator after the user's minimal-first steering

2026-10-16. Design support for the owner-maintained prospective protocol.
No new scientific fit, array intake, download or architecture search by this
delegate. The public CRC acquisition proposal is deferred without authorization.
Root owns the actual freeze, execution and result interpretation.

## One question and the information budget

Does resolution-specific parameter ownership make additional coarse supervision
useful for the native image-only mean, compared with the same amount of further
fine training and with a conventional shared image path?

Use existing cached HER2ST A1/B1 native fine labels; C1/D1 supply only exact sums
at the deterministic graph-tree depth2 frontier; evaluate E1/F1/G2/H1. These
eight sources are repeatedly adaptive. The trees divide existing native supports
computationally; neither their depth nor their output establishes8um or any
improved physical resolution. Pooling existing data does not demonstrate wetlab
or acquisition-cost savings.

Root supplies native support counts A348/B295/C177/D309/E587/F691/G467/H613.
The frozen computational architecture uses10depth bands. A/B fine training reaches
internal bands0-8; band9 occurs in E/F/H but has no fine fitting evidence. Its
zero projection therefore supplies the neutral support-size allocation. Record
that unsupported band explicitly; it is not learned fine structure or a physical
scale-transfer result. These are root-reported geometry facts, not new outcome
array inspection by this delegate.

All arms use the same fitted H-only dictionary/RFF/scaler from A-D images. Gene
offsets and the first fit use only A/B RNA. Keep image-fitting ancestry separate
from RNA-fitting ancestry. The fine-only path does not receive C/D observations;
their counts can be read by the registered aggregate producer for coarse arms.
No C/D fine allocation labels are passed to learners. Held E-H RNA remains closed
until the planned prediction fields are persisted.

The depth2 frontier includes earlier terminal leaves when needed. A node/gene
sum is observed only if every declared descendant native cell is observed for
that gene. Otherwise mask it; do not invent zeros or change the support secretly.
All cases share explicit computational band definitions; they are not physical
scale labels. Use the same geometry denominator D=sum_observed n_v and the exact
fine-only constant initializer already defined in the projective construction.

## Common function checkpoint and four branches

1. Fit one isolated projective model to A/B fine observations for20updates.
2. Preserve this checkpoint and create isolated and exactly embedded shared
   clones. Before further updates they represent the same function for every
   legal image/tree, subject only to ordinary numerical roundoff.
3. Start a **fresh AdamW** in each of four branches, for20updates each:

| Branch | Architecture | Second-stage RNA |
|---|---|---|
| I-F | Isolated bands | A/B fine again |
| I-C | Isolated bands | C/D coarse frontier |
| S-F | Shared image path | A/B fine again |
| S-C | Shared image path | C/D coarse frontier |

This is100 new updates over one common fit plus four branches. Every final model
has40updates in its ancestry. Keep weight decay0 prospectively throughout this
new test; it is not a rescue of an observed projective outcome. Other dimensions,
seed, learning rate and step counts are fixed by the root's new configuration.
Report actual parameter counts, walltime and memory: matching update counts does
not make the shared and isolated FLOPs equal.

The old frozen best allocation field is a fifth reference, not a matched training
control: it used fine labels from all four fitting groups and its earlier schedule.
It can indicate the performance obtainable with more fine supervision. It does
not replace either within-architecture coarse-versus-fine contrast.

## Exact embedding into the implemented shared control

The isolated band b has first-layer weights W_b,bias a_b, then SiLU, output
projection U_b of width H to K, and gene contrasts V_b. The shared model has
a BH-wide first layer and one BH-to-K output projection per band. Set

```
W_shared = vertical_concat_b W_b
a_shared = vertical_concat_b a_b
U_shared,b[:, b*H:(b+1)*H] = U_b; all other blocks = 0
V_shared,b = V_b.
```

Copy the complete root head, offsets, dictionary/scaler/RFF and conventions.
The shared hidden vector concatenates the old band hidden vectors; each initial
head selects exactly its own block. Thus all split logits, node means and ordered
queries agree algebraically. Check log means/log split probabilities on a small
constructed input within a declared tolerance such as1e-12; do not promise
bit-identical floating-point GEMM results.

Fresh optimizers avoid translating Adam moments across these parameterizations.
At the first coarse update, a hidden block used only by an inactive fine head has
zero gradient because all active heads' off-block weights start at zero. With
fresh moments and weight decay0 it stays fixed. Active coarse heads can learn
off-block weights at that update, then send genuine coarse gradients into fine
hidden blocks from the second update onward. This is the representation-sharing
mechanism; immediate drift from decay would be an artifact. Inactive per-band
parameters still need grad=None under the existing optimizer contract.

In I-C, inactive fine conditional functions remain unchanged globally, including
on E-H images. Absolute native means can change through ancestor masses. In S-C,
active shared parameters can change those conditional functions. Neither property
proves which prediction is more accurate.

## Read the result without adding a tuner

For native deviance risk R (lower is better), report within each source

```
Delta_I = R(I-C)-R(I-F)
Delta_S = R(S-C)-R(S-F)
Interaction = Delta_I-Delta_S.
```

Negative Delta_I indicates useful coarse information for the isolated learner
relative to equal additional fine updates. A negative interaction favors the
isolation mechanism relative to the shared-path comparison, but is not a causal
or population significance result on these four adaptive evaluation groups.
Inspect complete native error and the existing observed-mass/allocation
decomposition; altered totals alone must not be described as better fine patterns.
Sourcewise signs and magnitudes matter more than a tiny aggregate ordering.

Root's prospective continuation proposal is at least5% lower aggregate native
deviance for I-C than both I-F and S-C, with favorable direction in at least3/4
sources for each comparison. The actual frozen owner protocol controls this
criterion; this appendix does not declare it met. Retain the full-fine historical
tree reference0.650151349536 beside it. Clearing a development continuation
criterion while remaining materially worse than that richer-label reference is
not yet established practical fine-label efficiency.

If both architectures benefit similarly, credit extra coarse information without
claiming an isolation increment. If fine-only training is better, preserve that
negative and reconsider the use of coarse labels. If only the frozen all-fine
reference is strong, this limited-label construction has not earned a useful
efficiency claim. One finite result does not authorize another K/epoch/blend
search or the previously proposed large download. Root/user decide the next
substantive step from the actual result.
