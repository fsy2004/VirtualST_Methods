# Recalibrate the contribution around off-panel prediction with fewer paired genes

2026-10-16. Critical design synthesis after the user's instruction to learn from
the actual increments of methodological papers. This is a complete proposed
estimator, not a selected final mainline, implementation instruction, frozen test
or efficacy result. The compiled-cost experiment remains stopped and unfit.
Owned source record: `literature/method_increment_20261016/design_sources.jsonl`.
Requested reasoning route gpt-6-astra/ultra; independent runtime unattested.

## What the papers actually change

The useful template is a consequential operation or information-budget change,
supported by an appropriate comparison. It is not a universal percentage cutoff.
Different PCC definitions, count deviance, AUROC, assay budgets and biological
effects cannot be put on one improvement scale.

**totalVI, Nature Methods2021.** Original Results/Methods give a concrete decision
improvement. In a curated ICOS-high-Treg versus conventional-CD4 comparison,
there were four expected-positive and five expected-negative proteins. The paper
reports all nine classified correctly by totalVI; Welch/Wilcoxon also called
all five expected negatives positive. This is9/9 versus4/9 correctness on that
selected marker set, not a whole-transcriptome or independent-patient accuracy.
Total DE calls were28 versus78/110:50 fewer calls, or64.1% fewer, not64.1% lower
error. The changed assumption was cell/protein-specific background instead of
one global protein threshold. Missing-protein prediction was another operation:
among80 proteins with significant method differences, about68% favored totalVI
over Seurat, while a PBMC comparison was more similar. The murine study comprised
32648cells from two mice/four datasets;30 resampled fits were not30 donors.
[Original article](https://pmc.ncbi.nlm.nih.gov/articles/PMC7954949/).

**DestVI, Nature Biotechnology2022.** Its new object was continuous within-cell-
type expression in each spot, beyond a mixture of fixed cell-type profiles.
The official reproduction notebook's stored main comparison gives expression
Spearman0.763376 versus the best listed Seurat(8)0.707358: +0.056018,+7.92%.
Cell-proportion Spearman is0.937455 versus RCTD(8)0.942100, a slight loss. Its
separate inference ablation gives0.727077 for latent-state amortization versus
0.548017 without amortization (+0.179060,+32.67%); amortizing proportions also
hurt performance. These stored tables have different DestVI values and must
remain separate snapshots, not one fit. They were read, not executed, and their
exact equality to final publication figures was not established. The simulation
uses1600spots/32000cells/five types and high-abundance cell-type expression tests;
these are not independent patients. Real sci-Space checks also included
coarsening, thinning and synthetic enrichment. [Article](https://pmc.ncbi.nlm.nih.gov/articles/PMC9756396/),
[pinned author notebook](https://github.com/romain-lopez/DestVI-reproducibility/blob/74c198ac78075a62380b6311a50da33b7e2506f4/simulations/Read%20results%20main.ipynb).

DestVI transferred an RNA-trained decoder but retained target spatial RNA at
inference, plus cell-type labels and a same-tissue reference. Its continuous
state assumption and empirical prior were central; an ordinary image model
cannot inherit its information. totalVI likewise uses observed RNA to infer
missing proteins. The transferable lesson is to change the supported molecular
query and available information, while specifying what makes that query learnable.

The parallel readers add broader templates: Geneformer used large RNA
pretraining and a distinct prediction task; CellOracle and scTenifoldKnk added
specific perturbation operations with appropriate biological checks. The root's
iSTAR reading reports an approximately219-fold task-runtime difference under
its stated timing boundary; Tangram maps1237 measured genes to29816 withheld
genes using a full reference, while retaining target spatial RNA. These are
owner/agent readings, not independent rereads here. Their original evidence is
preserved in this directory's foundation/VirtualST/root records.

## Why our previous loop has not met that template

The project has accumulated six real invocations,28 fitted objects and1540
updates on the same eight adaptive HER2ST cases. Changes to nonlinear response,
soft labels, covariance weighting, total/allocation coordinates and parameter
sharing have been measured, including substantial adverse results. The final
coarse-supervision screen failed; cost compilation was not run. A favorable
few-percent count-risk ordering on these sources has not established a new
biological operation, independent generalization or material label efficiency.
Higher-capacity improvements and changes dominated by section mass must remain
identified as such. Historical endpoints and failed thresholds stay unchanged;
they are not retrospectively replaced with a metric on which an old model wins.

The next target should therefore be a different information contract:
**predict spatial means for genes that have no H&E-paired training labels, using
a small paired anchor panel plus public, unpaired RNA measurements.** A concrete
ambition is32paired genes supporting128reference-covered gene queries, with
substantial useful retention of spatial prediction on the unpaired targets.
That is a fourfold difference in paired-gene supervision, not a promised fourfold
laboratory saving or a promised accuracy number. The gain must exceed strong
same-reference completion baselines, not merely a no-reference network unable
to output untrained genes.

## Closest existing treatments constrain the construction

Morpho-FM already transfers a transcriptomic foundation-model decoder to
histology. Its cached original ablation gives0.299 to0.360 in a multi-slide
comparison (+0.061,+20.4%) and0.265 to0.346 in a single-slide comparison
(+0.081,+30.6%), with weaker improvement for low-expression genes. Its inspected
target is a relative rate trained with a library-scaled count likelihood.
Decoder transfer alone is therefore not the present distinction.
[Primary preprint](https://www.biorxiv.org/content/10.64898/2026.06.15.732498v1).

PERSIST already selects small panels from scRNA-seq for genome-wide reconstruction,
permits task-specific prediction targets and uses binarization for transfer to
FISH. Its supervised version reports81%/82% cell-type accuracy using64genes on
two datasets; the peak with128genes is85%, not perfect recovery. The project's
earlier scGPD reading also covers task-aware panels. A new top-32-gene selector
or reference decoder alone would repeat existing operations. The proposed
change below selects anchors for **image-conditional query means**, rather than
individual RNA reconstruction, and fits those means without latent pseudo-labels.
[PERSIST](https://www.nature.com/articles/s41467-023-37392-1).

GeneQuery, iSCALE, RedeHist and modern transcriptomic-decoder methods remain
strong contract-specific comparisons. Their exact gene-held-out/inference
information must be reconciled in the integrated reading; no claim that this
is the first H&E off-panel predictor is made. A better existing route is eligible
if it produces a material, matched information-budget improvement.

## One proposed estimator: image-conditional anchor design and mean decoding

### 1. Fix the estimand and the unavailable labels

Let G be a reference-measured gene catalogue; H is the legal native-support image
input. Use a single compatible assay initially. The primary mathematical output
is the conditional captured-count mean m_g(H) in that assay, not absolute RNA.
Spatial profiles and program sums can be derived on fixed supports, but are not
substituted retrospectively for the old count-risk endpoint.

Unpaired reference R contains counts for G but no paired image is used. Paired
training P provides images and only selected anchor labels A. Target genes Q
must have zero paired-label exposure in dictionary learning, selection, fitting
and checkpoint choice. At deployment, all queried genes use H alone. A gene is
"unpaired" here, not absent from every RNA dataset or outside the gene catalogue.

For a fair128-gene thought experiment, predeclare64fixed targets Q and64candidate
anchors Gamma, disjoint by a fixed gene-ID rule. Select32genes from Gamma. Output
all128 genes, but score the same fixed Q across every panel method. This avoids
comparing methods on different target genes because each selected a different
anchor set. The32unselected candidates are secondary off-panel queries.

### 2. Learn one positive molecular mean map from unpaired RNA

Learn B in R_+^(G x K) and reference coefficients Z_j>=0 by a fixed masked count
factorization, with columns of B normalized to sum to one:

```
min_{B,Z>=0} sum_reference_sources w_s sum_observed_jg
                 [(B Z_j)_g-Y_jg log(B Z_j)_g] + declared regularization.
```

K, fitting opportunity and any reference-model selection use only unpaired
training/reference validation data. They do not use paired Q labels or final
evaluation outcomes. Freeze B before image learning. This is an established
nonnegative count dictionary, not an identified cell-type system or a new NMF
claim. Native zeros and panel masks retain their actual meanings.

The model assumption is a shared first-moment cone:

```
E[Y_G | Z,H] = B Z,       beta(H)=E[Z|H]>=0,
m_G(H)=B beta(H).
```

Linearity gives E[BZ|H]=B E[Z|H] exactly, even when RNA-private Z is variable.
Consequently the mean task needs beta(H), not an unidentifiable full conditional
latent distribution. We do not apply a nonlinear RNA decoder to a predicted
latent mean and pretend it equals a gene mean. Model error outside this cone,
reference-specific biology and gene-dependent assay bias remain material limits.

### 3. A supported query, not a guessed latent state

Train a positive image predictor beta_theta(H), for example a modest shared
network followed by softplus, using only native anchor counts:

```
L_A(theta)=sum_p 1/P sum_sections 1/C_p
              mean_observed_anchor_cells[(B_A beta_theta(H))_g
                                  -Y_g log(B_A beta_theta(H))_g].
m_Q(H)=B_Q beta_theta(H).
```

Its unrestricted anchor optimum is the anchor conditional mean without requiring
independent Poisson truth. Identifiability of the requested mean needs

```
ker(B_A) subset ker(B_Q).
```

Equivalently B_Q=L B_A for some L, which may be represented by B_Q B_A^+ when
the row-space condition holds. Then every beta giving the same anchor means
gives the same query means. If B_A has full column rank, all reference genes are
supported in this ideal finite model. If not, an arbitrary prior/neural solution
can choose beta while query components remain unidentified. Positivity can help
at a boundary but does not remove this general interior ambiguity. Small
singular values also make a supported query unstable; rank alone is insufficient.

This requirement serves a practical purpose: the panel is selected to constrain
the actual requested genes, and the method should decline an unsupported query
or state its reference dependence. It is not an extra benchmark score. The
positive image coefficient model additionally enforces coherence/positivity
that an unconstrained anchor-prediction-plus-linear-map pipeline may violate.

### 4. Select additional paired anchors for image-predictable means

Begin with a small full-rank seed A0 selected from Gamma using B only, for example
row-pivoted QR/maximum-volume initialization. If Gamma cannot support Q, the
specified capability is unsupported and a larger network is not a repair.
Reveal only A0 labels on the paired fitting cases and fit a provisional beta(H).

For fixed provisional means beta_i on fitting images, define the count-mean
curvature and query curvature

```
I_A,i = sum_{g in A} b_g b_g^T / (b_g^T beta_i)
Q_i   = sum_{q in Q} w_q b_q b_q^T / (b_q^T beta_i)
F(A)  = sum_i w_i trace(Q_i I_A,i^(-1)).
```

Here b_g is the K-vector row of B, w_i uses the declared source/section weights,
and w_q is fixed before target outcomes. With a full-rank seed and positive means,
I is invertible; numerical failure is reported rather than hidden by a ridge
that invents observability. Expected native-score Hessians have this form under
the mean model; interpreting them as true Fisher information additionally needs
a suitable sampling law. F is a local query-design proxy, not a proved neural
generalization bound or a calibrated variance under count dependence.

For an unselected gene g and u_i=b_g/sqrt(b_g^T beta_i), the exact fixed-iterate
decrease follows from the rank-one inverse identity:

```
Delta_g = sum_i w_i * [u_i^T I_A,i^(-1) Q_i I_A,i^(-1) u_i]
                         / [1+u_i^T I_A,i^(-1)u_i].
```

Add the highest-scoring candidate (or one predeclared small batch), reveal only
its paired labels and refit the provisional model. Repeat to the fixed32-gene
budget. Acquisition is monotone: no previously read gene is discarded from the
budget. The source comparison is PERSIST/static reference reconstruction design,
which selects information about individual RNA profiles. Here image-conditioned
mean states determine where query recovery is poorly constrained. The formula
does not prove that it beats PERSIST; that is the substantive empirical question.

After selection, discard provisional image fits and refit an identically
initialized final beta predictor on the final anchor panel. Apply the same final
model/opportunity to baseline panels. This separates panel utility from a longer
warm-start curriculum. Charge all selection/reference compute. No Q paired label
is needed anywhere in this procedure. On existing full-count caches, label reveal
is an explicit masked experiment, not a claim of physical acquisition savings.

### 5. Fit, query, computational scope and failure conditions

The fitted state is B, its reference ancestry, the final anchor IDs/acquisition
log, the image predictor, image preprocessing and the assay/gene/support contract.
Inference costs one image forward and a positive linear gene readout; arbitrary
gene order slices B. Native-support unions sum beta_i before multiplying by B,
so program/region means are coherent. No target RNA total, NNLS solve or latent
sampling is required at deployment. There is no claim of finer physical support.

Anchor design involves K-by-K matrices; with M bounded representative fitting
images and J remaining candidates, one greedy step costs roughly O(M J K^2)
after the query matrices/inverses are prepared. Source-stratified image selection
uses H only and is frozen. A reference and image fit are ordinary bounded
computations; no encoder pretraining or large new download is needed for a
first masked-cache feasibility test. A future broad reference should be charged
as extra information, as Geneformer's pretraining is charged in its comparison.

Failure modes are explicit: shared B does not span the target conditional means;
anchors fail the query row-space/conditioning requirement; source-specific gene
efficiencies break reference transport; references miss relevant states; or the
image cannot predict the supported coefficient means. Unknown capture cannot
be solved by renaming the output biological abundance. Individual latent
programs need not be unique. A good reference-reconstruction fit alone does not
establish H&E query accuracy. Adaptive anchor selection may also overfit very
few paired donors; acquisition must stay inside the fitting boundary.

## Decisive next check after the paper synthesis is accepted

No experiment is currently authorized by this note. The smallest informative
proposal uses the existing cache without widening its data: C/D RNA alone fit
the reference; A/B images plus selected anchors fit the predictor; E-H provide
the unchanged adaptive evaluation cases. Those references are spot-level RNA,
not scRNA-seq or new independent patients. All128 reference genes are available,
but the64fixed Q genes remain absent from paired candidate training.

The indispensable comparisons are the same32-gene budget selected by a strong
reference-only panel method (PERSIST or its fully specified direct statistical
counterpart), anchor-image prediction followed by reference NNLS/regression with
the same extra RNA, and the same model with all128 paired labels as a richer-
information reference. A reference-only constant makes image contribution
visible. Every baseline gets the same B/reference and legal image features.
Pure unpaired-reference access is not credited as an algorithmic improvement.

Judge the new operation on fixed Q: useful held-source gene/spatial prediction,
its retained gain over a reference-only constant relative to the full-paired
reference, and the paired-gene/reference/compute budget. A4x smaller paired panel
with useful retained prediction would be a qualitatively different contribution
from another few-percent full-panel refinement. It remains an ambition, not a
performance promise or journal grade. If NNLS/reference-only panel design gives
the same result, adopt or improve that known route with accurate attribution;
do not count the wrapper as a new method. If Q cannot be predicted usefully,
preserve the failure rather than changing Q after seeing outcomes.

The immediate next step is integrate the independent primary-paper findings,
reconcile the closest off-panel H&E contracts, and discuss this one proposed
capability with the user. Do not implement, freeze, run or download the deferred
CRC package before that synthesis. The old5% continuation gate remains historical
and is not the contribution standard for the project.
