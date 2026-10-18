# Spatial-method innovation reconstructed into task computations

2026-10-18 / D253 / root helper `spatial_innovation`. Status: source learning and
developmental transfer proposals; no chosen mainline, implementation or scientific
invocation. English record; Chinese report to hub. Sources and exact read depth are
in `spatial_sources.json`. Copyrighted full text and official source caches stay
under ignored `work/`. No downloaded model code was imported or executed.

## 1. The change this reading should cause

The useful lesson is to change **what is learned, from which observation, through
which computation**, then mature that computation. A large improvement does not
require an unprecedented component. Conversely, naming a new positive head,
covariance, hierarchy or meta-objective does not establish a useful contribution.

Three contrasting original Methods were reconstructed here: iSTAR changes the
supervision map from spots to a dense morphology-conditioned field; TRIPLEX changes
the retained image context and where supervised image adaptation occurs; GenAR
changes the gene-output computation and its multiscale training targets. These
are different innovation moves. Their source results do not establish our effects.
HESpotEx supplies a fourth, bounded code-level example of RNA-to-image supervision;
its inaccessible main Methods are explicitly excluded from the full-Methods set.

The current native captured-count target remains

\[
 \mu_{sg}(H,\Gamma)=\mathbb E_*[Y_{sg}\mid H,\Gamma],
\]

where `Gamma` is declared H-only geometry/context, `Y` is an observed native assay
count, and `*` specifies the intended patient/source weighting. H&E-only deployment
does not receive target depth, teacher state inferred from target RNA, or a target
gene-expression reference. Predicting this conditional mean does not identify
absolute molecules, cell states or fine-scale ground truth.

### Why the recent frozen-H loop is scientifically narrow

The actual recent paths are specific: `fusion_native_io_v001.py:315-328` rejects a
training/requires-grad backbone; `run_native_psd_v001.py:31-50` reloads cached final
tokens; `run_native_transfer_v001.py:134-145,245` reuses that cache and records
`backbone_adapted=False`. NativeTransfer preprocessing is detached H-only spans
and its final predictor is a rectified affine native design
(`native_transfer_v001/model.py:112-121`; `preprocessing.py:124-142,307-320`).
Thus these studies changed estimation on a fixed information path. They did not
test whether paired RNA can teach a different local/context image representation.
The cache retains local tokens, so calling these recent studies all pooled-CLS
experiments would also be wrong. The older pitch-crop pooled768 cache and the
newer retained-token cache are distinct. Earlier D230 late-image adaptation also
exists; do not erase it or claim adaptation is an entirely untried idea.

D252's closed result is primary **-2.6673857767%**, meta-over-ERM **+0.556353%**,
meta-over-ridge **-3.645469%**, on the same eight adaptive HER2ST cases. The saved
diagnosis separates gene-mean residual and centered residual error; this does not
identify its cause as source depth or prove absent morphology signal. The source
receipts and saved diagnosis remain unchanged. A principled response is to change
a responsible representation/supervision computation and iterate it internally,
not to rename the same H-to-head projection or immediately launch another run.
GenAR itself uses frozen UNI: frozen features are compatible with substantive
method construction, but cannot add missing image information.

## 2. iSTAR: make the measurement operator supervise a dense field

**Original source.** [Zhang et al., Nature Biotechnology](https://doi.org/10.1038/s41587-023-02019-9),
lawful accepted manuscript Methods pp6-11 and selected Results; p8 equation image
rechecked in this slice. Official [code at 3cb0e535](https://github.com/daviddaiweizhang/istar/tree/3cb0e5352a86df337f41c5841d0808da0003457b)
is later than publication. It is not authenticated as the exact paper experiment.

**Old computation -> changed object.** A spot embedding followed by a spot gene
regressor has no explicit internal output on the smaller units inside a spot.
iSTAR retains local 16-pixel tokens and larger-context features at their positions,
then predicts an expression field before matching spot observations. This gives
the network a reusable local morphology-to-expression rule while the available
RNA supervises its aggregate. The resolution capability follows from this changed
forward/observation structure, not from an MLP's name or an auxiliary classifier.

In compact notation, rescale H to the stated physical grid, retain local `l_p`,
context `c_p` and RGB `r_p`, align them, and use

\[
 h_p=[l_p,c_p,r_p],\qquad v_{pg}=f_{\theta,g}(h_p)\geq0,\qquad
 \widehat Y_{sg}=\sum_{p\in M_s}v_{pg},\qquad
 L=\sum_{s,g}(Y_{sg}-\widehat Y_{sg})^2.
\]

The dense rule shares parameters across morphologically similar superpixels.
Spatial context is in the feature extractor, so its final gene predictor can be
pointwise. Weak supervision is an inductive bias, not identification of every
within-spot allocation: different fields can have the same spot sums.

**What actually implements it.** `hipt_4k.py:68-124` returns the 16x16 local token
grid plus global-transformer sub-tokens; `extract_features.py:106-190` reconstructs
aligned spatial channels, rather than retaining only CLS. Its global transformer
is applied after reassembling the intermediate grid; the use of 4096 tiles for
local extraction should not be misreported as independently local-only global
attention. `impute_by_basic.py:176-184` concatenates context/local/RGB.
`impute.py:61-95,100-119` fits the four-layer pointwise network through each
disk-masked bag; pretrained ViTs are frozen, while this predictor learns from RNA.

Current code fits a normalized bag **mean**, then exports per-superpixel values
with a support-size division (`impute.py:225-241,251-259,329-364`). For common mask
size `m`, gene minimum `a` and range `b`, it fits `(Y-a)/b` to `mean_p f(h_p)`
and exports `(b*f(h_p)+a)/m`; summing gives `a+b*mean_p f`. This reconciles the
paper's sum with current code under that common-support convention. It is not
evidence of a sum/mean bug and does not validate varying capture supports. The
per-gene normalization changes finite-family error weighting. The public default
also includes 16 shifted encodings and five predictor states with median export;
their cost belongs to the algorithm (`extract_features.py:193-242`,
`impute.py:288-326,377-405`).

**Useful author result and its boundary.** The paper reports finer gene images and
tissue annotation, with approximately 9 versus 1,969 minutes for its illustrated
iSTAR/XFuse analysis. Its key paired breast evaluation constructs pseudo-Visium
from Xenium and tests two adjacent sections of one patient. Gene-image metrics
standardize each true and predicted image separately into [0,1]. These establish
reported pattern/architecture and task-specific cost advantages; they do not
establish cross-patient calibrated raw-count superiority or identify our legacy
ST capture kernel. The resolution test has fine measured Xenium truth, which our
eight-case native-count development setting does not have.

**Transfer we can actually use.** Retain local/context features until after the
native count computation. Define a sparse `A` only where its support and units
are declared, then fit `mu=A v_theta(H)` on native Y. In a fixed pitch-square bag
convention this is a computational aggregate predictor, with no physical
super-resolution claim. Crucially, allow native supervision to update the local
representation when that is the hypothesized improvement:

\[
 \nabla_\phi L
 =\sum_{s,g,p}2(\mu_{sg}-Y_{sg})A_{sp}
   \frac{\partial v_{pg}}{\partial h_p}
   \frac{\partial h_p}{\partial\phi}.
\]

Replacing the final positive head while setting the last derivative to zero
does not implement this transfer. A fair direct count MIL with the same image
tokens/adaptation is the comparator. A losing regime is strong unobserved
within-spot variability or task-inappropriate A: sum supervision alone cannot
recover it. Repair by keeping the native-support target, using boundary/context
information rather than asserting an identified cell field, and retaining a
direct native predictor as a complete alternative.

## 3. TRIPLEX: spend supervised adaptation where detail is lost

**Original source.** [Chung et al., CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/html/Chung_Accurate_Spatial_Gene_Expression_Prediction_by_Integrating_Multi-Resolution_Features_CVPR_2024_paper.html),
full algorithmic Methods 3.1-3.5 reread from cached accepted arXiv v2. In addition
to previously read current code, this slice retrieved official paper-era
[revision 58d4c863, 2024-06-24](https://github.com/NEXGEM/TRIPLEX/tree/58d4c863c5fe045ea0d07dd3ee50b2cd7584f7cb).
That timestamp is a better version match, still not proof of Table1 provenance.
The current 2025 head changes paths/APEG/clamping; the two revisions stay distinct.

**Old computation -> changed learning allocation.** Jointly processing every
WSI patch through a trainable image encoder is costly; pooling each target patch
too early discards fine detail. TRIPLEX separates the expensive trainable target
image branch from cached neighbor/global image features, then trains context
encoders and their fusion jointly. It changes the budget allocation and the
available contextual predictor, not merely feature concatenation after freezing
everything. A neighbor view includes the contiguous image between ST spots.

Let `T_s` be the 49 target-image tokens from a trainable ResNet18, `N_s` the
trainable neighbor-transformer output on 25 cached patch features over a larger
1120x1120 view, and `C_s` the target's contextual token from a WSI transformer.
The source fusion is

\[
 u_s=\operatorname{LN}\{\operatorname{CA}(C_s,T_s)
                       +\operatorname{CA}(C_s,N_s)\},\quad
 \hat y_s^F=W_Fu_s.
\]

Each branch also predicts the same expression label. With `j` indexing target,
neighbor and global branches, the source objective is

\[
 L=\|\hat y^F-y\|^2+
   \sum_j\{(1-\alpha)\|\hat y^j-y\|^2
                   +\alpha\|\hat y^j-\hat y^F\|^2\}.
\]

**Implementation and a consequential distinction.** Paper-era
`models/TRIPLEX.py:113-134,161-202` constructs and retains the target spatial
tokens; `:209-230` has all four direct/consistency losses; `:359-364` places
`self.parameters()` in Adam. Neighbor/global pixel features are supplied from
the cache, while their transformers learn. `models/module.py:228-274` injects
spatial position through sparse-grid convolution; `:298-323` uses the global
query for two cross-attention branches then adds them. Source consistency has
**no detach** on the fused output. Its gradient is bidirectional: the fusion
branch is also pulled toward individual branches. Calling it a frozen teacher
would prescribe a different algorithm. The target encoder is trainable, although
no claim is made that static reading proves it receives useful real gradients.

**Useful result and limits.** Source Table1 PCC(M) is .314 versus .197 for the best
named BC1 baseline, .206 versus .116 in BC2 and .374 versus .281 in SCC. Against
its own strongest individual branch these gaps are smaller: BC1 .314 versus
GEM .295, BC2 .206 versus GEM .193. In BC2, its MSE .202 is worse than Hist2ST
.181. These are normalized/log/neighbor-smoothed expression metrics, not raw
captured-count error reductions. The paper uses patient-grouped evaluation, a
meaningful design choice; source identities were not independently re-audited
here. Earlier source reading reports substantial tuning and extra training cost,
so its larger correlation gain is not a free compute gain.

**Task transfer.** Keep a frozen image-context memory if needed for cost, but
train a retained local-token branch and a native expression decoder jointly.
Use a native raw-mean anchor on fusion and on the local branch. This ensures
the local representation must learn expression even when global/source context
offers an easier shortcut. If applying consensus, make its direction explicit:
joint consensus, stop-gradient full-to-local teaching, and no-consensus are
different mechanisms. A credible own contribution must specify why a given
coupling helps sparse molecular supervision or deployment context, rather than
crediting known multiscale fusion as new.

Expected losing regimes are a context branch memorizing study identity, scarce
patients making end-to-end adaptation unstable, or consensus erasing an informative
local disagreement at a boundary. A concrete repair is source-balanced training,
an explicit local native loss and an image-derived bounded gate on context; it
still needs an equally adapted no-gate/native control. Do not use target RNA to
choose that gate. This is an alternative to imposing a global positive profile
cone; neither source requires every gene output to lie in a small fixed cone.

## 4. GenAR: turn gene-output structure into a training computation

**Original source.** [Ouyang et al., arXiv:2510.04315v1](https://arxiv.org/html/2510.04315v1),
all Methodology section3/Eq1-5/Algorithm1, AppendixB/Algorithm2 and AppendixD
rechecked, selected Tables1-6. The current arXiv page still lists v1. The 2026
Medical Image Analysis body remains inaccessible in this slice; v1 is not
silently upgraded to that version. Official
[15ed1370 code](https://github.com/oyjr/genar/tree/15ed137010f97dcfc3a203ea924562125a52629d)
was rechecked on its target/loss/train/inference paths. The live default heads
of iSTAR/GenAR/TRIPLEX/HESpotEx matched the earlier pinned versions on 2026-10-18.

**Old computation -> changed factorization.** Ordinary multioutput regression
shares parameters but often offers no explicit training computation over gene
relationships. GenAR orders genes using fitting-expression similarity, predicts
grouped expression at successive scales, and conditions finer computations on
coarse count-token histories plus gene identity. It transfers visual next-scale
generation to the **gene axis**, not the physical spatial axis. A frozen UNI
feature is still a substantive image condition, but no new pixels are learned.

For fitted gene permutation `pi`, clipped count `c=min(Y,C)`, and dimensions
`d=(1,4,8,40,100,200)`, the source constructs

\[
 a^{(k)}=\operatorname{AdaptiveAvgPool}(c_\pi,d_k),\qquad
 p_\theta(a^{(k)}\mid H,S,a^{(<k)}).
\]

A Transformer receives count embeddings, scale/position embeddings, image/spatial
AdaLN conditioning and pooled gene-identity FiLM. Predictions at a scale are
parallel output positions in one causal pass; it does not make 200 successive
per-gene model calls. Identity and cross-gene computation are the important bias.

**Exact code path.** `multiscale_genar.py:27-123,376-431,453-487` defines learned
upsampling, identities and coarse targets. Current groups are equal-width bins
of a fitted ordering, not the actual variable-size k-means clusters. Each `d_k`
divides 200, yet adjacent 40-to-100 is not a nested refinement; proportional
upsampling is used. `gene_clustering.py:43-114,128-269` uses configured training
slides, not patient grouping, to construct ordering. Upstream selected-panel
ancestry remains unverified. `extract_embeddings.py:179-250` uses frozen UNI;
`gene_genar_transformer.py:296-408` learns image/coordinate fusion. Coordinates
are normalized across all supplied slide locations (`hest_dataset.py:239-281`),
which is lawful geometry but depends on crop coverage and is not a physical MPP.

`hest_dataset.py:380-424` preserves observed zero tokens and clips integer targets
at default C=2000. Current final target/loss is

\[
 q_y(v)\propto\exp\{-\tfrac{(v-c(y))^2}{2(\alpha c(y)+\beta)^2}\},\quad
 v\in\{0,\ldots,C\},\qquad L_K=\mathrm{KL}(q_y\|p_\theta).
\]

`multiscale_genar.py:580-657` implements that **categorical soft-token KL**;
entrypoint alpha=.01/beta=1, not the class alpha=.1. v1 prose/Algorithm1 instead
describes CountHead Gaussian NLL with a prediction-dependent variance. This
paper/code difference is substantive and unresolved for the journal version.
Intermediate labels interpolate floor/ceil of a fractional group average.
`batchmean` sums across token positions before dividing by batch: equal scale
weights do not equalize token counts.

`multiscale_genar.py:782-905` teacher-forces rounded true previous groups into
cumulative training history, while predicted argmax embeddings initialize the
next positions. `:1026-1160` uses generated history at inference, with entrypoint
top_k=1. `model_interface.py:83-129` removes target genes from the prediction
pass and computes teacher-forced diagnostic loss separately. Fine predictions
are not constrained to average back to the predicted coarse values.

**Useful result and limits.** v1 Table1 HER2ST PCC200 .663 versus M2OST .660 is
a small strongest-comparator gap; PRAD .512 versus .442 is larger. Log-space
MSE is 1.191 versus best listed1.290 on PRAD. Its own multiscale ablation gives
1.191 versus1.406 without multiscale; AppendixA's three-scale PCC200 .534 exceeds
the six-scale .512. Appendix ccRCC MSE1.465 is worse than STEM1.422. Preserve the
table/prose discrepancy (1.191 versus1.171 in the ablation discussion). These
are selected single held slides, not an independent patient-mean gain or a
matched total-cost result. Selected top10/50 PCC uses the best test-correlation
genes; full-panel metrics deserve priority for its broader claim.

**What transfers and what must change.** Gene identities, grouped supervision
and coarse-to-fine learned computation can be useful even with familiar blocks.
Their contribution is not “counts must have integer point predictions.” A
conditional count **mean is generally fractional**. Under this KL the optimal
distribution is `p*(v|H,history)=E[q_Y(v)|H,history]`; even its probability mean
estimates `E[b(c(Y))|H,history]`, `b(c)=sum_v v q_c(v)`. Truncation makes b(0)>0
and pulls high-tail means inward; argmax adds a mode/mean difference. This is
an analytic target mismatch for our estimand, not an observed GenAR failure.

A second distinction concerns the factorization. Coarse averages are deterministic
summaries of final Y. A normalized joint generator for `(Z,Y)` induces
`p(Y|H)=sum_Z p(Z|H)p(Y|Z,H)`. Evaluating a product only along observed
`Z=B(Y)` equals that marginal only with an appropriate consistency/support
restriction. The inspected decoder does not impose such consistency. Its
multiscale objective remains a legitimate multi-task training construction;
the product notation alone does not prove an exact likelihood for the final Y.
This does not rule out practical gains or invalidate the code's predictive path.

For our mean task, keep the structured computation but anchor its final output
with proper native-mean loss, train on H-only self-generated continuous history,
or explicitly marginalize a small latent coarse state. Those are distinct complete
algorithms; do not assume greedy coarse tokens estimate a raw conditional mean.
The previous allocation tree's negligible increment is negative evidence against
assuming that hierarchy itself will help. A new candidate needs a changed role
for gene structure in representation learning, not another renamed allocation
tree or a deeper hierarchy by default.

## 5. HESpotEx: distinguish privileged training from extra deployment input

This is a **code-level supplement**, not a fourth full-original-Methods read.
The [publisher main Methods](https://doi.org/10.1038/s43588-026-00992-0) remain an
access gap; official [c3964aac code](https://github.com/wwYinYin/HESpotEx/tree/c3964aac60de9332c5cb2c7582829f2ba983fae5)
and previously read accessible supplement locate the mechanism.

`expression_embedding.py:135-159` fits a graph RNA autoencoder and saves an RNA
latent. `models.py:16-45,83-134` projects frozen image features to an aligned
latent, predicts expression directly and through parallel graph branches, and
combines them. Training uses direct expression MSE plus `1-PCC(latentRNA,latentH)`
(`train.py:35-46`). This is extra **fitting supervision**, not a need for target
RNA at inference. Correlation alignment is invariant to offset/positive scale;
it is not a count-amplitude calibration objective.

The supplied tutorial fits RNA/HVG preprocessing across all supplied sections
before section LOO, and `train.py:159-169` selects on test PCC. These are specific
public execution paths, not proof every publication experiment followed them.
The sequential RNA teacher also saves section latents under changing teacher
states. A transfer must fit only on fitting patients, freeze one final teacher,
and recompute every fitting latent with that same state. Its large gene-width
LSTM requires a capacity-matched no-alignment control.

Possible task transfer: RNA supplies paired program supervision to a trainable
H representation while direct native mean prediction remains the objective.
Do not claim that matching `E[t(Y)|H]` and applying a nonlinear RNA decoder
recovers `E[Y|H]`; Jensen's distinction remains. Either supervise a separate
image representation as a regularizer with a direct count anchor, or define and
marginalize a generative latent whose observation mean is explicit. No choice or
effect is established by this note.

## 6. Two complete transfer templates to mature internally

These are alternatives for the hub to reconstruct and repair, not a requirement
to stack every source component. No implementation or validation is released.

### A. Native-supervised local adaptation with gene-query readout

**Defect addressed.** A fixed final-token span can learn only count mappings of
that retained representation; a small positive profile cone further restricts
gene vectors. Neither is forced by the assay. **Changed computation:** train local
tokens on the native task, retain cheaper image-only context, and let gene queries
extract different local evidence instead of assigning all genes one pooled vector.

At native support s, form retained local tokens `t_sp=E_phi(H_s)_p` and image-only
context `c_s=C_psi(cache(H),Gamma)_s`. For learned gene identity e_g, define

\[
 q_{sg}=e_g+U c_s,\quad
 r_{sg}=q_{sg}+\operatorname{CA}(q_{sg},\{t_{sp}\}),\quad
 \mu_{sg}=\operatorname{softplus}(b_g+w^Tr_{sg}).
\]

Use the same count scale and native mask for fusion and a local-only head:

\[
 L_A=\sum_u w_u\operatorname{mean}_{(s,g)\in O_u}
       \{(\mu_{sg}-Y_{sg})^2+\eta(\mu^L_{sg}-Y_{sg})^2\}
       +\lambda R(\phi,\psi,\theta).
\]

Weights/denominators are prespecified and fit-only. Only declared atom partitions
with valid A should use a summed positive field instead of this direct native
readout. The direct readout does not imply arbitrary-support additivity. Gene
queries do not impose a fixed low-rank positive output cone, although finite
architecture and regularization remain restrictions.

Training steps: fit panel/order and input scaling on fitting patients; build
image-only context cache; initialize shared native gene means; jointly update
the local late encoder, context adapter and gene decoder on native labels;
choose stopping/control inside fitting-patient boundaries; persist base-weight
identity plus adapted local weights, context rule, panel/scale and decoder.
Deployment requires H and the same declared context geometry only. Full local
adaptation is the intended path, so a fully frozen cache cannot implement A.

Strong comparators are the same adapted direct MIL/native mean model, the same
queries with frozen local representation, and TRIPLEX-style multiscale direct
regression under the same captured-count score and image budget. The proposed
effect is gene-specific localization and better paired-data use, not a new
cell-resolution claim. It can lose when local labels are too sparse, features
already suffice, fine morphology is irrelevant, or context/source shortcuts
dominate. The next implementation seam would be a task-gradient-bearing local
token encoder plus gene-query/native readout; do not prepare a real card yet.

### B. H-only self-conditioned gene refinement with consistent supervision

**Defect addressed.** A one-pass multioutput head has limited structured gene
computation, while a teacher-forced greedy token hierarchy changes its inference
information and readout. **Changed computation:** use a finite, differentiable
image-conditioned refinement process, with the same H-only state construction
in training and deployment. This borrows GenAR's structured learning principle
without inheriting its categorical mean mismatch.

Let a fitted nonnegative gene grouping matrix B_r define group **sums**; retain
all membership/units explicitly. Initialize gene states from image/gene identities
and compute positive native means. For r=0,...,R-1,

\[
 z_s^{(r)}=B_r\mu_s^{(r)},\quad
 h_{sg}^{(r+1)}=h_{sg}^{(r)}+
   F_r(h_{sg}^{(r)},e_g,H_s,\operatorname{embed}(z_s^{(r)})),\quad
 \mu_{sg}^{(r+1)}=\operatorname{softplus}(b_g+w_r^Th_{sg}^{(r+1)}).
\]

Every z is computed from predicted means, never true group RNA. Unlike a claimed
joint generator this defines a deterministic H-to-mean function; no marginal-
likelihood interpretation is needed. Train with

\[
 L_B=\sum_r\alpha_r\|M\odot(\mu^{(r)}-Y)\|^2_w
       +\sum_r\gamma_r\|B_r\mu^{(r)}-B_rY\|^2_{v_r}+\lambda R.
\]

Group losses use only complete observed member sets (or an explicitly matched
masked aggregation); missing entries never become zeros. B and scale weights
are fitted/prespecified within the fitting boundary. Because group sums are
linear, `E[B Y|H]=B E[Y|H]`; under unrestricted outcomes with finite second moments these
squared scores have compatible targets. In a restricted family their weighted
projection and gradients still change, so scale choices and capacity matching
matter. A Poisson **mean score** can replace squared terms if the intended
optimization target is declared; it is not automatically the same finite-family
raw-MSE optimum. The final output need not be integer.

Fit preprocessing/grouping once within each fitting boundary; use the deployment
unroll during every training forward; backpropagate native/group supervision
through its predicted state; store R, group operators, parameters, panel and
input recipe; deploy that finite unroll on H alone. Gene-streamed readout is
possible only if its shared-state computation preserves the defined forward;
count all repeated attention/decoding, not just the final matrix product.

Strong comparators are equal-depth/equal-cost flat gene-query refinement, the
same auxiliary group labels without recurrent conditioning, and the same mean
decoder without group losses. These distinguish added depth, extra supervision
and structured computation. An internally coherent losing regime is wrong
grouping or already solved genes: feedback can amplify systematic error and
oversmooth rare gene patterns. Repairs include residual access to original H at
every stage, a bounded group contribution, and retaining final direct native
supervision; a deeper hierarchy alone is not a repair. The next seam is a pure
H-only unrolled mean decoder. No actual fit follows from writing that seam.

## 7. Maturation questions before grouped validation

For each viable construction, settle the output units, support map, H-only
context, gene masks, target of every auxiliary score, gradient-bearing modules,
fit-only preprocessing, persisted state and cost. Then iterate its failure
repairs in equations and executable design. A constructed check is warranted only
for a concrete issue such as a broken native aggregation derivative, exposure to
true coarse RNA, or an inconsistent group/mask operator. It is not a reason to
fit a real dataset after each source version.

The immediate synthesis is to learn **where native molecular supervision enters
the image and gene computation**, not to assume a count distribution, hierarchy,
teacher or multiscale encoder wins by itself. The three full-Methods examples
and supplemental alignment example produce implementable changes and serious
direct controls. No efficacy, novelty, source completeness or publication grade
is inferred. Existing adaptive negatives and access/version gaps remain intact.

STOP: this helper's two final owned outputs are `spatial_templates.md` and
`spatial_sources.json`. Scratch acquisition/receipts are confined to
`work/research_hub_20261016/innovation_rebuild_20261018/spatial_innovation/`.
