# Spatial-transcriptomics source transfer: change the molecular question and the image support

2026-10-16. Selected original-source rereading by the literature worker. No fit,
scientific efficacy result or final direction selection. Source/asset ledgers:
`literature/cross_domain_20261016/st/`. Paper originals and complete extraction:
ignored `work/cross_domain_literature_20261016/st/` (UTOPIA original reused in place).

## 1. Program-space diffusion: useful known route, with a timing contradiction

**Source:** Ruyter, Dorent and Racoceanu, arXiv:2608.14330v1, 14 August2026,
https://arxiv.org/abs/2608.14330v1. Current abstract-page history exposes only v1.
No final-publication/correction match was established by the recorded search.
Private local reading is not permission to redistribute the arXiv-licensed paper.

**Read:** main Methods/results/conclusion pp3-9, original equations1-9 and Table1;
visually checked PDF pp5,7,8. References used as leads, not individually read.
Complete10-page PDF text extracted with layout; native math symbols also checked
against original PDF and arXiv HTML/MathML. No supplement/code reproduction.

**WHY/HOW:** The authors reduce a conditional generative target from G genes to
K=20 reference programs. Shifted/clipped Pearson residuals (fixed NB dispersion100)
are factorized using20 cNMF starts, consensus clustering and NNLS. A DDPM predicts
program activations conditioned on a spot image; the frozen training-fold basis
maps generated activations back to the residual-space expression vector. This is
already a program-space histology generator, so a similar architectural description
would not distinguish our method. It is not a raw captured-count generative law.
Residuals depend on panel library totals; predicting them is not directly predicting
absolute RNA or raw counts. A nonlinear normalization cannot be undone by labeling
its output a count mean. Their held-slide NNLS is explicitly an oracle diagnostic.

**WHAT:** Original Table1 (PDFp7): under matched Pearson normalization, Top50 PCC
is34.8% for STEM and37.1% for program diffusion; cNMF NNLS oracle62.2%. Under log
normalization STEM46.2% is a different target comparison. Top-M genes are ranked by
achieved PCC, so this is not a prespecified all-gene endpoint. Evaluation is one
HER2+ lineage,36sections/eight patients (35 retained), patient-held-out folds;
per-slide paired Wilcoxon values are not eight-independent-patient inference.
Train-only factorization is explicit; gene-panel selection is described globally
over concatenated slides, and its exact fold containment remains unaudited.

**Timing issue retained:** PDFp8/Fig2 and prose are inconsistent. Prose reports
1.7iterations/s and about36min/1000steps for G=2000. Arithmetic gives1000/1.7=588s,
while the plotted point is near1000s;36min=2160s. These three cannot all describe
the same timing boundary. Do not derive a verified speedup from them. Program
sampling213-227it/s is compatible with about4.4s/1000steps, but that is a source
claim rather than local timing. Charge cNMF2/6/22min and H10080GB training; the
G=2000 gene-space batch96 differs from256. No numerical new-method advantage is
inferred from the speed prose.

**Transfer:** Learn which expression directions matter and evaluate the gap
between a representation oracle and H-only prediction; this localizes whether
reference approximation or missing image information dominates. Use a native-count
or fixed linear-program target if the intended scientific query is additive.
Program diffusion needs a same-basis direct conditional-mean regression baseline,
and a shared-spatial generator if its proposed use requires a joint tissue law.
Independent per-spot draws conditional on H specify marginals, not arbitrary
cross-location molecular dependence.

## 2. CELLO: the important representation change precedes the head

**Source:** Gao et al., arXiv:2609.36429v1, 29 September2026,
https://arxiv.org/abs/2609.36429v1; abstract says accepted NeurIPS2026. Only v1
appeared in the current source history; no independent proceedings check here.
License shown by original arXiv HTML: CC BY4.0.

**Read:** main Sections3-4, Table1/Fig3 and AppendicesB,C,H-K; original PDFpp5,7,8,22
visually checked. Other appendix tables not a complete deep read. Complete23-page
PDF and HTML extracted. Poppler font-type warning occurred; original equation4,
Table1 and Table11 were checked visually, with no observed mismatch there.

**WHY/HOW:** Patch-level CLS features discard the cell location. CELLO uses one
PFM token map per224x224 image, bilinear grid-sampling at cell centroids and
distance-decay cross-attention. Its bias is minus squared pixel distance divided
by twice token stride squared (Eq4); all cells share one expensive image pass.
It trains normalized expression with cell/patch Huber losses, where the patch
target sums normalized cell vectors. This is a known economical image-support
interface, not proof of count additivity. Deployment still needs H-derived cell
centroids; RNA-derived centroids would change the H-only contract.

**WHAT:** Table1 HVG50 ID: Grid.3700, CELLO.4390; OOD: Grid.2413, CELLO.2801.
Kidney and Heart HVG50 favor Grid (.3147/.1868 vs.2743/.1469), so average context
benefit is heterogeneous. AppendixB gives36train/4validation/12test samples,
9.53M cells,52same-section H&E-Xenium pairs. These are not52verified donors.
OOD unseen organs each have one slide; kidney/liver organs occur in training in
other conditions. Donor/serial-section independence and PFM pretraining overlap
are not established by this read. Its4H100 training/200epochs is not a cheap-head
budget comparable to our eight adaptive cases.

AppendixJ: 67.5+/-48.8s mean WSI inference vs947.2+/-1068.3s DeepSpot2Cell,
excluding upstream segmentation/model loading; segmentation382.5+/-334.1s per
slide is reported separately. Their stated14x becomes about2.5x including their
segmentation boundary (median1.02x). Do not inherit14x as end-to-end gain.
AppendixI/Table11: 10px centroid jitter changes.1348 to.1336;80px to.1114.
The magnitude is source-specific, not a guarantee for our registration noise.

**Transfer:** A serious accuracy/resolution route must change image information,
e.g. preserve dense spatial tokens and matched physical context, rather than keep
fixed CLS features and repeatedly alter only count heads. Direct-transfer control
is Grid versus the same tokenizer plus local attention, with matched encoder
adaptation and labels. Full encoder adaptation, registration and feature cost must
be measured separately. The present cache cannot establish this route without
auditing whether spatial tokens/raw images are available; no weights acquired.

## 3. UTOPIA: scale/granularity and confidence already exist

**Source:** Jin et al., bioRxiv10.64898/2026.03.01.708850v1, posted3March2026;
PMC12991153 original cached JATS reused. Live bioRxiv API returns v1/published=NA;
the latter alone does not prove no journal version. CC BY-NC-ND4.0 is explicit
in JATS. Current PMC web request returned a recaptcha page; API metadata worked.

**Read:** Results on gastric TLS/CAF subtypes/cross-subject errors and Methods
on calibration, null tests, scale aggregation and metagenes. Exact MathML inspected
for displayed formulasFD1-FD3. No fresh original PDF/figure-layout check, no full
supplement or claim of independent FDR verification. Old official conformal code
is cached, but not rerun or repinned in this packet.

**WHY/HOW:** Cross-fold ROI predictions supply calibration errors. Histology
clusters restrict conformal comparisons; a user-defined threshold gives a null
molecular-presence test. Sum counts before metagene scaling; aggregate supports
to8/16/32um. This already treats target granularity and spatial scale as scientific
choices. It is a calibration operation on predictions; not a new mean-learning
algorithm or automatic transport guarantee across patients.

**Boundary that changes our construction:** exchangeability within a histology
cluster is assumed; a shared morphologic cluster does not prove it across donors
or disease states. The source itself identifies representativeness limitations.
JATSFD1 has an apparent inconsistent indicator (within-calibration predicted versus
observed), whereas the cluster expressionFD3 compares test and calibration
predictions. Do not silently turn the flattened text into a new tested formula.
Joint-dependence/BH conditions require the cited theorem/code if making a formal
guarantee. Conformal confidence cannot recover a missing molecular dimension.

**Clinical reading implication:** a TLS metagene is a measurement proxy for an
organized immune structure, not equivalent to histologically confirmed mature TLS,
cell contacts or treatment response. A nonlinear spatial query needs its own
measurement law and validation, beyond calibrating individual means.

## 4. A changed object suggested by the combined reading (own derivation)

The useful research output can be **expected neighborhood program coactivity at
fixed measured supports**, distinct from a smooth map of marginal means. Let
Y_a denote captured counts indexed by support and gene, and assume conditional
independent Poisson measurement given a nonnegative latent captured-intensity
field Lambda. Then (standard factorial-moment identity, not a new theorem):

    E[Y_a Y_b - 1(a=b)Y_a | H] = E[Lambda_a Lambda_b | H].

For fixed nonnegative program weights W, Z_ip=sum_g W_pg Y_ig. Its unbiased
pair target is

    T_ip,jq = Z_ip Z_jq - 1(i=j) sum_g W_pg W_qg Y_ig.

Therefore fixed spatial query Q_K=sum_ijpq K_ip,jq Gamma_ip Gamma_jq can be
learned from noisy T with proper squared risk; the irreducible target-noise term
does not change the unrestricted conditional-mean optimum. This statement needs
finite moments, H-measurable fixed weights and the measurement law. Conditional
sampling dependence/ambient signal/gene-specific capture can invalidate the
biological-intensity interpretation; a captured-count pair estimand remains a
different legitimate output and must be named explicitly.

**Why means are insufficient (exact counterexample):** given identical H and
two binary molecular intensities, one law puts probability1/2 on(0,0),(2,2),
another on(0,2),(2,0). Both have means(1,1), but E[Lambda1 Lambda2] is2 versus0.
An accurate marginal-mean predictor cannot distinguish coactivation. Conversely,
the second moment does not identify a full joint distribution or threshold event.

One positive construction is a conditional lognormal program field with known
mean mu_a(H)>0 and covariance kernel V_ab(H)=k(d_ab) u_a(H)^T u_b(H), k PSD:

    Gamma_a = mu_a exp(F_a - V_aa/2), F|H ~ N(0,V)
    M_ab(H) = mu_a mu_b exp(V_ab).

This ties query predictions to valid positive second moments, rather than fitting
unrelated query heads. Fit mu with its own proper mean loss, then freeze/cross-fit
it before fitting u to a predeclared bounded set of spatial-pair T targets; also
compare joint fitting without claiming mean consistency under misspecification.
Local-edge fitting costs O(E P^2 r) for P small programs and rank r, plus the image
encoder; no dense (NG)^2 array is necessary. Shared-field conditional variation
is an assumption; it is not established from unpaired scRNA or a single slide.

**Integration correction:** the generic unbiased identity allows overlapping W,
but the proposed structural lognormal fit will initially use fixed **disjoint**
nonnegative gene programs. An arbitrary multivariate lognormal program law need
not be realizable as W times one nonnegative gene field when W has overlaps.
No such gene-level lift is claimed. Likewise supports are disjoint native capture
units; for overlapping regions use the general correction
`(a^T Y)(b^T Y) - a^T diag(Y)b`, with a,b over the underlying native units. Do
not treat two overlapping support sums as independent Poisson observations.
Model finite-rank/lognormal correctness and frozen-mean estimation are separate
assumptions; the proper risk identifies the unrestricted query, not every chosen
finite model's true moment. No target-library normalization or target clipping
may silently change this estimand.

**Strongest cheap controls:** product of same-model conditional means; constant
and composition-only pair fields; capacity/compute-matched direct image-to-query
regression; reference-only program covariance; same-space per-spot generator;
and a spatially coupled generator if feasible. Give all the same genes/images,
patient folds and physical support. Direct query regression is indispensable:
the structured moment model must earn its extra assumptions.

**Smallest discriminator proposed (not executed):** use cached native HER2ST
supports only after metadata confirms physical distances, fixed source-held-out
groups and raw counts. Predeclare two measured nonoverlapping gene programs and
one neighbor-distance band using fitting data/independent literature. Evaluate
held-source squared pair-query loss and spatial arrangement permutation at fixed
composition; retain native mean performance separately. The eight adaptive cases
give only feasibility, not clinical validation. Do not call this single-cell or TLS
recovery. If no conditional covariance signal survives composition matching and
direct query regression, stop this operator route. Clinical-target selection and
nearest prior-art search remain open; no claim of unprecedented innovation.

## 5. Immediate effect on method choice

Keep three objects distinct: a supported linear gene/program mean, a nonlinear
spatial query/second moment, and an H-only cell-resolution predictor with a dense
image interface. Their inputs/identification and useful tests differ. Program
diffusion, confidence calibration and frozen-reference off-panel decoding are
already established components. A combined method needs to improve the chosen
operation under matched information; combining the three names is not a result.

## 6. Essential closest-prior-art follow-up: spatial joint laws already exist

**STFlow:** Huang et al., arXiv2506.05361v1, author acceptedICML2025;
formal primary proceedings https://proceedings.mlr.press/v267/huang25t.html
verified. Final metadata lists Zhitao Ying; arXiv uses Rex Ying. One lineage,
not two studies. Reused cached HTML/text; acquired original16-page PDF, selected
Methods3.1-3.3/Algorithms1-2/Eqs2,7-9 and AppendixA read; PDFpp3-4 visual. Final
PDF versus arXiv byte/content comparison not done. Official code pointer checked
as a lead, not executed or fully read. CC BY4.0 shown by arXiv HTML.

The flow model explicitly targets the joint whole-slide conditional distribution.
The denoiser's attention depends on current noisy gene differences between nearby
spots; iterative updates propagate a shared molecular realization through the
graph. This is stronger prior art than independent per-spot program diffusion.
Five inference steps, frozen pathology weights and train-region sampling are in
AppendixA. Performance uses Top50HVG PCC after log1p; HEST folds are reported
patient-stratified but STImage split8:1:1 is random, so its unit mapping remains
to audit. MainTable1 contains adverse cohorts (e.g. HEST IDC.587 vsTRIPLEX.606;
STImage Breast.404 vsTRIPLEX.418). The advertised18% average over pathology
foundation models is not18% over every strongest same-context baseline.

**Effect on our candidate:** no claim that predicting a spatial joint law, using
graph context or asking coexpression is novel. The proposed distinction is a
fixed measurable query functional learned with a measurement-corrected moment
score and coherent restricted operator, avoiding full distribution sampling. Its
utility could be cheaper or more accurate expected coactivity under a small
paired-data budget. STFlow-derived joint-sample query estimates and a direct
image-to-query model are required controls where resources permit. This is a
potential substantial improvement to an existing joint-inference route, not a
new-paradigm claim from the output's name.

## 7. Current AI theory follow-up: LLP moment matching (15October2026)

Ma et al., *Rethinking Learning from Label Proportions via Moment Matching*,
https://arxiv.org/abs/2610.21262v1. Latest discovered primary dated15October;
author metadata says acceptedNeurIPS2026, formal proceedings not verified.
CC BY4.0 displayed in arXiv. Acquired complete PDF/HTML and extracted text;
selected Sections2.2-3.4, Eqs3-15, Proposition3.1/Theorem3.2 read. PDFpp4,6
visually checked; complete empirical tables/appendix proofs not read.

The observation is a vector of **class label counts**, not UMI counts. For m
categorical labels, bag proportions alpha give the ordered distinct-pair target
`m*alpha_c*(m*alpha_d-1(c=d))/(m*(m-1))`. The predictor uses distinct-instance
probability products. Its validity requires conditional label independence given
the instances and bag; observed image-feature dependence is allowed, but residual
shared molecular variation after H violates this factorization. The conditional
independence assumption is precisely inappropriate as a default assumption for
the residual-coactivity object above. Poisson-multinomial and conditionally Poisson
capture are different measurement models and must not be conflated.

Proposition3.1 gives nested moment-matching minimizer sets under a realizable
Bayes classifier/proper-moment-loss condition; it does not identify a location
assignment or prove full classifier consistency. Theorem3.2 additionally assumes
exchangeable bag coordinates and bounded Lipschitz losses. The paper explicitly
leaves donor-specific residual dependence and full classifier consistency open.
Its factorial moment training is further prior art against claiming a new general
moment-learning principle. Transfer needs a spatial query target and a changed
dependence model, with direct LLP-MM/count-likelihood controls only when true
class-count labels exist. Do not feed normalized expression proportions as if
they were counted cell classes.

## Final packet integration (supersedes the provisional family in Section4)

Independent critical mathematics identifies a limitation of the provisional
lognormal family: for Gamma=(B,1-B), B Bernoulli(1/2), matching means1/2 and
variances1/4 gives C11=C22=log2. PSD forces C12>=-log2, hence predicted cross
moment>=1/8 although truth is0. This family remains a valid restricted comparator,
but cannot represent that mutual-exclusion boundary while preserving the marginals.
The final proposal instead gives a nonnegative finite atom law, with the SAME
weights/atoms producing both mu=sum p_r v_r and M=sum p_r v_r v_r^T. An unrelated
frozen mean plus an arbitrary positive moment matrix is insufficient. Exact
construction/limitations are in `critical_math.md` and `method_proposals.json`.
Changing this known family is not itself a useful-method contribution.

The concrete clinical query in the integrated packet uses disjoint measured
chemokine and T-lineage programs at different native supports; its diagonal
factorial correction is zero. The proposed operative change is fixed query risk,
coherent sharing and analytic readout, compared with direct residual ridge/MLP,
the same mean product, composition and a same-information joint generator.
A single scalar query supplies no universal representational advantage.

The hub's actual header-only audit finds all six proposed clinical genes absent
from the old128panel and CD3E absent from A1's full raw header. A new prospective
observed-panel/mask/role contract is required; do not delete that gene/case or
substitute zero. All nonzero-weight genes/supports must be observed. Existing
scanner pixel size/capture footprint are unconfirmed, so the cached first
discriminator uses declared native lattice adjacency, not a calibrated micrometer
band. These are current readiness limits, not a failure observed from a new fit.
