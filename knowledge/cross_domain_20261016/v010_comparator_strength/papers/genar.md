# GenAR: comparator tiers change the apparent increment

2026-10-17; D217; source audit only; **COMPLETE_STOPPED**. One lineage; v009 is
immutable. All numerical results below belong to arXiv v1, not an independently
verified final2026 experiment.

**Identity/access.** Ouyang et al., *GenAR: Next-Scale Autoregressive Generation
for Spatial Gene Expression Prediction*, [arXiv:2510.04315v1](https://arxiv.org/html/2510.04315v1),
2025-10-05. Live abstract still lists only v1. The journal lineage is Medical
Image Analysis114,104232, [DOI10.1016/j.media.2026.104232](https://doi.org/10.1016/j.media.2026.104232);
Crossref live on2026-10-17 records November2026 issue dating, with no online date.
The formal publisher body remains HTTP403. Do not transfer v1 tables into a
final2026-results claim. Official main is still
`15ed137010f97dcfc3a203ea924562125a52629d` (2026-09-02), verified live. Original
v1 HTML/Methods/experiments/Tables1-6 and AppendixD were read; cached primary
tables were parsed as text. Gene-list memberships and biological figure pixels
were not audited. No additional paper/model/data payload was required.

**Task/deployment.** v1 predicts200 selected spot counts from224x224 H&E patches
and2D positions, using frozen UNI features and learned multiscale gene decoding.
Training uses paired counts and RNA-derived gene clusters/coarse targets;
deployment generates its own previous-scale context. There is no target RNA
input to the prediction graph. Selection of highly expressed/variable genes and
same-patient aliases are incompletely documented. Current loader caps counts
at2000; vocabulary has2001 tokens. Current code uses Gaussian-smoothed categorical
KL (entry alpha=.01) and greedy tokens, whereas v1 Algorithm1/Eq4-5 describes a
final Gaussian NLL/CountHead. Code/source equivalence with final experiments is
not established.

**Comparator set and metric units.** Tables1-2 compare BLEEP, M2OST, TRIPLEX and
STEM. These are field methods, not only scalar heads. v1 says common preprocessing
and tuning, but supplies no auditable complete baseline opportunity ledger or
end-to-end compute matching. Its prose repeatedly compares against STEM even
when another listed method is stronger. PCC-10/50 select the genes with highest
test PCC; PCC-200 includes all200 selected genes. Standard MSE/MAE average over
spots and genes after log2 transformation; current metric code makes this
`log2(count+1)`. These are not raw-count MSE, nor interchangeable with normalized
HESpotEx MSE. Table4's count-predicting-task label does not establish raw-MSE units.

Each row below uses the strongest **listed** external baseline for that metric;
it does not identify the strongest method in the entire2026 field. A=GenAR,
B=comparator. PCC gain=`100*(A-B)/B`; MSE reduction=`100*(B-A)/B`. The JSON retains
all five metrics and every comparator operand. [v1 Tables1-2,5.](https://arxiv.org/html/2510.04315v1)

| Dataset/test slide | PCC-200 A vs B; absolute / relative gain | log-space MSE A vs B; reduction |
|---|---|---|
| HER2ST/SPA148 | .663 vs M2OST .660;+.003 / .45% |1.082 vs M2OST1.151;5.99% |
| PRAD/MEND145 | .512 vs M2OST .442;+.070 /15.84% |1.191 vs M2OST1.290;7.67% |
| Kidney/NCBI697 | .354 vs TRIPLEX .336;+.018 /5.36% |1.636 vs TRIPLEX1.732;5.54% |
| Mouse brain/NCBI667 | .367 vs STEM .331;+.036 /10.88% |1.138 vs M2OST1.148;.87% |
| ccRCC/INT2, appendix | .276 vs STEM .256;+.020 /7.81% |1.465 vs STEM1.422;**-3.02%** |

For example, the headline PRAD PCC200 gain over STEM is27.05% (.512 vs .403),
whereas best-listed M2OST gives15.84%; HER2ST gives6.08% against STEM but .45%
against M2OST. MSE absolute changes A-B on the five rows are
-.069,-.099,-.096,-.010,+.043. No metric conversion is made.

**Internal/control tiers.** On PRAD, Table4's UNI plus simple discrete decoder
has PCC200 .383 and standard-evaluation MSE1.741 versus GenAR .512/1.191:
+33.68% PCC and31.59% lower log-space MSE. The three backbone baselines share an
input projection, two GELU residual blocks and discrete heads; they are not
GenAR's identical-forward architecture. This is a useful same-representation
engineering comparator, weaker than M2OST in this table setting. Table3's
no-multiscale control gives .493/1.406: GenAR adds3.85% PCC200 and reduces MSE15.29%.
No-gene-identity .481/1.281 gives6.44% and7.03%; cross-entropy .482/1.325 gives6.22%
and10.11%. These isolate components more closely, though full compute matching
remains unknown. None proves a31.59% solver-specific gain. Table6's three-scale
PCC200 .534 exceeds six-scale .512, and four-scale MAE .763 is better than .771;
more hierarchy is not uniformly better. Table3 prose uses1.171 and .532 where
the table gives1.191 and .512; calculations here use table operands.

**Aggregation/patients.** Each dataset uses one test slide, the rest for fitting:
HER2ST reports13594 spots; PRAD23 total slides; Kidney23; Mouse14; appendix
ccRCC24. HER2ST paper diameter100um; Visium datasets55um; ccRCC describes112x112um
areas. These counts are not patient replication. Patient alias exclusion and
independent held-patient counts are unestablished; no patient-level uncertainty
or paper-wide source-equal aggregate is supplied. Results use fixed seeds;
selected PCC10/50 and qualitative best-gene images do not give population-wide
effects. Keep the appendix MSE loss and reported weakness in extremely sparse
regions.

**Implementation/compute fairness.** Main v1 reports Adam1e-4/batch64/H10080GB;
AppendixD instead reports training batch256, evaluation64,50epochs, early stopping,
width768. Current code defaults200epochs/global batch64/width512, no validation
slide and training-loss checkpointing; the paper shell requests4H100. These are
reported/default budgets, not measured original runtime. Charge UNI extraction,
panel/clustering, repeated six-scale passes, vocabulary logits and all tuning.
The profiling script excludes the image encoder; no measured full-system cost
advantage follows. Current continuous controls use panel-depth-normalized targets
and their optional raw diagnostic inversion uses target depth; that diagnostic
is not an H&E-only raw-count comparator. This static code observation does not
establish publication-wide leakage or negate the discrete predictor.

**Numerical success criterion.** No prespecified minimum percentage improvement
was found in accessible v1 Methods, results, appendices or official reproduction
documentation. Achieved33.7% over the simple UNI head,27% over STEM and smaller
strongest-listed gains are results, not a universal methods-paper acceptance bar.
Formal-paper inaccessibility remains explicit. D217 permits a credible primary
comparator other than the strongest matched internal control, fixed before
outcomes, with mean near30% and strictly>20% minimum; same-forward BP/strongMIL
still answer attribution questions. This paper does not authorize retrospective
comparator selection or a new3-of4 gate.

The paired JSON contains original URLs, SHA256 pins, all table operands and exact
arithmetic. No scientific data, biological pixels/features/weights, author-code
import/execution, fitting, tests, config, server, canonical/index/Git writes or
contact occurred. All owned writes and processes STOPPED; no child agents.
