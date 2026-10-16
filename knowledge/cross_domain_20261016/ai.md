# AI/information transfer: weak observations, shared information and spatial queries

2026-10-16. Finite source-reading packet; proposed mathematics only. No fitting,
scientific experiment, data/weight acquisition, installation or server computation.
Primary ledgers: `literature/cross_domain_20261016/ai/`. Full originals, complete
extractions and visual QA are confined to ignored `work/cross_domain_literature_20261016/ai/`.

## Decision-relevant result

Change the **observation and query operators**, before changing another RNA
decoder. Weak group labels, unpaired molecular marginal distributions, exact
aggregate-label likelihoods and pointwise gene means carry different information.
None alone identifies a spatial molecular joint law. A useful next construction
could learn a native-support molecular-event field from aggregate event counts
plus a small, explicitly charged set of local joint anchors, then answer fixed
spatial events by exact dynamic programming. This is an established count/Markov
foundation adapted into a testable capability candidate, not a novelty or efficacy
claim. The current repository already has an exact image-conditioned molecular
tree; it is an indispensable direct comparator, not an absent capability.

The strongest new lesson is constructive: **select the smallest training
measurement that separates the requested event**, and fit its likelihood directly.
For a spatial contact question, buying more isolated labels can leave the relevant
dependence unidentified. The required anchor is a local joint observation.

## Original sources and actual depth

Four original PDFs were acquired lawfully, totaling 21,533,626 bytes and 106 PDF
pages; every page has a complete layout-text extraction. Main bodies were read,
with selected pivotal appendices. This is not a complete proof/code audit or a
systematic literature review. No independent reproduction was performed.

| Source | Original mechanism and pivotal locator | Transfer and limit |
|---|---|---|
| [GROOVE, arXiv2602.04021v1](https://arxiv.org/abs/2602.04021v1), 2026 | Section3, PDFp4 Eqs3–4: the positive numerator sums opposite-modality samples with the same known group label. Two-step reconstruction/backtranslation is specified in Eqs5–6 and AppendixA.6, PDFp15. | A lawful sample/region/perturbation label can connect unpaired modalities. It does not label individual spot counterparts. The source trains/evaluates across representation × OT combinations; matching and imputation are distinct objectives. |
| [IDMVAE, ICLR2026 final](https://proceedings.iclr.cc/paper_files/paper/2026/hash/581e1a06fa20f2c079dc5fb2db236335-Abstract-Conference.html) | Sections2.1–2.4, PDFpp2–4: independent shared/private priors, factorized variational encoders, cross-view MI, latent-swapping cycle regularization and optional jointly fitted diffusion priors. | Paired RNA may teach H&E representations to retain shared signal. RNA-private realizations remain unavailable at H-only inference. This source's Section5 lists missing-modality extension as future work; it is not a ready theorem for our deployment contract. |
| [Sturma et al., NeurIPS2023 final](https://proceedings.neurips.cc/paper_files/paper/2023/file/6c8985579293e0209bdaa4f21bb1d237-Paper-Conference.pdf) | Theorem3.1, PDFp6; Algorithm1 p7; proof pp15–16: linear ICA in each domain, followed by matching distinct asymmetric error distributions. Theorem4.4 additionally needs partial-pure children and rank faithfulness. | Unpaired alignment can be identified under strong structure; it is not universally impossible. H&E/scRNA does not automatically meet linear mixing, common latent-error laws or full-column-rank conditions. AppendixC, pp20–21 gives explicit failures when error distributions coincide or are Gaussian. |
| [LLP-PVC, ICLR2026 final](https://proceedings.iclr.cc/paper_files/paper/2026/hash/6fc46679a7ba2ec82183cf01b80e5133-Abstract-Conference.html) | Eqs11–16, PDFpp5–6; Theorems1–2 p6 and proofs pp15–17: a full count-probability vector is an aggregation of instance probabilities. | Full count likelihood distinguishes configurations that mean matching merges, but identifies an unordered set of probabilities. Spatial assignment and residual dependence require additional information. Official [README clarification](https://github.com/TianhaoMa5/ICLR2026_LLP-PVC) states conditional independence of labels given instances; correlated features alone are allowed. |

Version checks are dated today. GROOVE has only arXivv1 and no venue field on its
primary record. A search-result mashup suggesting a May revision/ICML publication
was rejected. IDMVAE arXiv2509.23548v1 is a 2025 preprint lineage with a verified
2026 formal publication; its 30-page formal PDF was read, rather than treating it
as a second study. Sturma arXiv2302.00993 has v1 and v2, with the final conference
PDF used here. Consequential preprint-to-final textual differences were not
exhaustively compared. LLP-PVC formal paper and current official README were
checked; earlier anonymous review PDFs are not independent studies.

A current frontier was found and passed to the root worker: [LLP-MM,
arXiv2610.21262v1](https://arxiv.org/abs/2610.21262v1), submitted 2026-10-15.
Only primary metadata/abstract was read here. Its author comment says accepted at
NeurIPS2026; formal proceedings were not verified here. Its multi-order factorial
moment objective is especially relevant, and is not silently credited to our
construction. Root owns that original-body follow-up.

Selected numerical checks retain adverse results. GROOVE Table3 (Perturb-CITE,
cell five-fold) prints MSE 0.261 for both its leading combination and DAVAE with
the same LabeledEGWOT aligner; KNN-ROC is approximately 0.503. Table4
(Perturb-Multiome, leave-one-perturbation-out) prints MSE 0.306+/-0.003 for
GROOVE(tdist)+LabeledEOT versus 0.310+/-0.002 for PS+LabeledEOT. Rankings do not
imply strong biological imputation. IDMVAE Table5 reports TCGA combined-latent
accuracy 0.731+/-0.019 with diffusion versus the strongest printed non-IDMVAE
combined baseline, DMVAE 0.697+/-0.016. Removing generative augmentation improves
the nondiffusion combined result, 0.718 to 0.723; components are not universally
beneficial. These are molecular-view random-split results, not H&E evidence.
LLP-PVC Table1 gives K-MNIST bag128 accuracy 96.36+/-0.16 versus its strongest
printed baseline EasyLLP-flood 63.87+/-1.26, while CIFAR10 bag4 is
84.34+/-0.26 versus ROT 83.76+/-0.25. A useful increment depends strongly on the
observation regime. Sturma's supporting experiments are simulations, with
sample sizes 1,000--25,000; no real-tissue accuracy is established.

## Source question -> H&E/scRNA counterpart -> failed assumption

**GROOVE.** Its group label is an observed common intervention/state/environment;
cells need not be paired. For our task, a shared donor or sampled tissue-region
label is usable only when both modalities demonstrably describe that source.
An unrelated public scRNA atlas has no matching image group label. Assigning
the same disease label to every sample supplies group-level disease information,
not local correspondence. Treating every same-disease RNA cell as an image spot's
positive encourages the disease-average solution. Backtranslation can preserve
that solution and does not prove that it is the biological coupling.

**IDMVAE.** Write H=f(S,U_H) and RNA=g(S,U_R), where S is shared signal and U_H,
U_R are modality-specific. This is an interpretive correspondence, not an
established tissue generative model. The source's MI inequality is a
data-processing argument under the encoder's conditional structure; it is not
an identifiability theorem for S in histology. A simple counterexample is
H=S and Y=(S,U), with U independent Bernoulli(1/2). The H-only Bayes estimate of
U is 1/2, and any H-only draw of U is unrelated to the patient's realized U.
Randomly swapping RNA-private codes can generate plausible samples while
changing a clinically relevant private state. A downstream task can depend on
U_R even after a useful shared representation has been learned.

**Sturma.** A nonnegative transcriptomic dictionary is not the paper's linear ICA
model: cell mixtures, capture noise, nonlinear H&E encoders and correlated source
programs matter. Distinct non-Gaussian component laws are the matching signal in
Theorem3.1; equal latent distributions create a permutation ambiguity even with
infinite data. Applying ICA separately and matching components is a legitimate
direct-transfer control under the stated assumptions, not an automatically
identified H&E/RNA bridge. The paper's causal-graph result requires further
sparsity and rank conditions; no regulatory/causal interpretation is transferred.

**LLP-PVC.** Its instances are x_j, labels are binary class indicators and bag
observations are exact label counts C. H&E native supports can be x_j, and an
assay-defined program event Z_j can be the label. The required factorization is
P(Z_1:m|H_1:m)=product_j P(Z_j|H_j), not merely independent sampling of images.
Spatial residual biology can violate that factorization even when the features
are allowed to be dependent. Dissociated scRNA cells are also different units
from ST spots. A sampled scRNA fraction is not the exact number of active image
supports; its sampling/selection and aggregation operator must be modeled before
it can replace an ST-derived bag count.

## Two explicit information counterexamples

The following are our elementary derivations, not source theorems or measured
biological findings.

1. For independent Bernoulli labels with probabilities (0.1,0.9), the generating
   polynomial is 0.09+0.82t+0.09t^2. For (0.5,0.5), it is
   0.25+0.50t+0.25t^2. Both have expected total 1, so matching the mean total
   cannot distinguish them. A full total-count likelihood can. Swapping
   (0.1,0.9) to (0.9,0.1) leaves the polynomial unchanged, so named-location
   probabilities remain ambiguous. This is consistent with the source's
   unordered-set theorem, not a contradiction of it.
2. On four ordered adjacent supports, law A gives probability 1/2 each to
   1100 and 0011; law B gives probability 1/2 each to 1010 and 0101. Every
   support has probability 1/2, and the total count is exactly 2 under both
   laws. Yet the probability of any adjacent active-active pair is 1 under A
   and 0 under B. Both laws admit first-order chain constructions in the
   deterministic boundary. Therefore even all unary probabilities plus the
   entire total-count distribution do not identify the requested contact event.

This specifies what additional data must do: local *joint* labels must distinguish
the arrangements, or the algorithm must explicitly retain sensitivity to the
unidentified dependence. A narrower prediction set is not a confidence interval.

## One complete changed construction for consideration

### Target and training/deployment contract

Fix a molecular program psi, a native-assay normalization and a threshold tau
inside training-only material. Define Z_i=1{psi(Y_i)>tau} on the actual measured
support. This is an operational captured-RNA event; it is not an absolute molecule
level, cell state, treatment response or causal pathway activation. An external
scRNA reference may nominate psi, but does not supply the spatial field or the
native-spot event labels without a validated observation model.

Fix an ordered path P=(s_1,...,s_m) on actual native-support adjacency, using H&E
and coordinates only. An H&E-defined border ribbon is a possible research query
region. The initial target is

    q_k(H_P)=P(at least k consecutive Z=1 along P | H_P).

The order/path is part of the estimand. This is not arbitrary two-dimensional
connectivity and does not increase physical resolution.

Each training record provides H_P; one exact aggregate C=sum_j Z_j; and a small
declared set L of local labels, including sampled adjacent *joint* observations
if dependence is to be learned. All event counts/anchors must arise from the
same physical support and assay. An initial masked-data test can derive C and L
from existing full ST labels, but that is an information-removal experiment,
not a demonstrated lower assay cost. Split by known patients/source before
program fitting, thresholding, anchor choice or representation learning. Keep
unknown donor aliases unknown.

At deployment the model takes H&E, fixed native coordinates/path, legal H-only
preprocessing and the frozen query definition. It receives no target RNA, C,
RNA-derived ROI, latent posterior or target-patient molecular total. It outputs
q_k and optional native marginal event probabilities. Local labels are training
supervision, not test-time sensing. All reference and annotation information is
charged to every matched comparator.

### Conditional field and exact fitting

Use a deliberately small binary conditional chain field:

    p_theta(z | H_P) = exp{sum_j u_j(H_P) z_j
                         + sum_{j=1}^{m-1} v_j(H_P) z_j z_{j+1}} / Z_theta(H_P).

Shared H-only networks produce u and v. This is a conventional conditional
Markov/Ising parameterization. It changes the estimand and observation operator;
the familiar field itself is not a new model class. Fix capacity and a small
regularization choice prospectively. Isolated anchors do not guarantee that v
is identified. Few patients or a path family that never separates alternatives
can still leave it unsupported.

For observed local labels define eta_j(b)=1 if j is unobserved or its label equals
b, and 0 otherwise. Introduce polynomial forward messages:

    F_1(b;t)=exp(u_1 b) eta_1(b) t^b
    F_j(b;t)=exp(u_j b) eta_j(b) t^b
             sum_{a in {0,1}} F_{j-1}(a;t) exp(v_{j-1} a b).

Let N_theta(C,L) be the coefficient of t^C in sum_b F_m(b;t). Compute the
unclamped partition Z_theta(H_P) by the same recursion with all eta=1 and t=1.
The exact observed-data loss is

    ell_theta(H_P,C,L) = -log N_theta(C,L) + log Z_theta(H_P).

Fit the patient/source-weighted mean of ell. This marginalizes every unobserved
binary assignment consistent with C and L and preserves the zeros. It does not
construct or regress against a pseudo spatial assignment. An incompatible
observation has zero probability and must fail explicitly. Dynamic programming
over coefficient index 0,...,C gives O(m C) arithmetic for binary states; use
scaled/log messages rather than directly multiplying small probabilities.
Differentiating the recursion or constrained forward-backward gives gradients.
Forward memory is O(C); ordinary reverse-mode storage may be O(m C).

The first discriminator uses one total count per path. Multiplying overlapping
bag likelihoods as if independent would change this exact likelihood. Multiple
overlapping count constraints require a joint count-vector message, whose size
can grow as the product of count ranges; no cheap general solution is asserted.
If only a noisy sampled count is observed, replace N(C,L) with
sum_c K(C_obs|c) N(c,L) using a *declared* sampling/measurement kernel K. Unknown
cell-selection bias is not fixed by selecting a convenient binomial kernel.

### Exact deployment event query

Use an automaton r in {0,...,k}; k is absorbing after a run has occurred.
For r<k, the next r is r+1 when z=1 and 0 when z=0; after r=k it stays k.
Augment each ordinary forward message with this automaton state:

    G_j(b,r)=exp(u_j b) sum_{a,r':delta(r',b)=r}
                       G_{j-1}(a,r') exp(v_{j-1} a b).

Initialize G_1(b,r)=exp(u_1 b) 1{r=delta(0,b)}.

The event probability is sum_b G_m(b,k)/Z_theta(H_P). This requires O(m k)
arithmetic for binary states and no generated samples. A fixed two-program
contact query can use four joint program states and an appropriate automaton;
within-support and neighboring-support events must remain distinct. Correct
event probabilities require a correct learned conditional field, not just exact
computation under its fitted parameters.

### What changed relative to the existing repository

Live `src/virtualst/molecular_circuit.py` already provides exact hidden-tree
Poisson likelihood/posteriors/marginal means with masked local gene counts.
`molecular_field.py` uses shared full-image H gates, state-dependent Poisson gene
rates, an H-only mean, and complementary-gene out-of-source teaching. The PLAN's
negative teaching/precision outcomes remain unchanged.

The proposed observation is an aggregate *nonlinear event count* plus local
joint anchors, and the principal output is a specified spatial event probability.
It is not another exact-tree label or another teacher loss. The proposed path
respects a declared physical adjacency sequence, while the existing balanced
region tree is a computational hierarchy. Exact marginalization, H conditioning,
shared hidden states and dynamic programming are already established here.
An event-emission/automaton extension of the existing molecular field can absorb
much of this proposal, and must be implemented/compared if this route is pursued.
If that extension supplies the same capability at the same information and cost,
adopt it and attribute the increment to the changed observation/query contract.
No automatic new-paradigm claim follows.

## Strongest fair comparators and smallest falsifier

The exact field construction has a narrow prospective purpose: useful spatial
event inference with substantially fewer local molecular labels. It is not a
claim that this operation is absent from existing ST generators. Root has
identified **STFlow** as an existing whole-slide spatial joint generator; its
original contracts are being audited by the root worker and are not independently
read in this packet. Program-space Diffusion, RedeHist/GenST and other relevant
image-to-expression methods retain their actual reference/training inputs.

Indispensable controls are: (i) independent Bernoulli LLP-PVC, i.e. v=0 with the
same H unary architecture and exact C likelihood; (ii) the same chain architecture
fit by mean-total matching plus the same local labels; (iii) the existing molecular
field with direct event-count/automaton extension and no teaching; (iv) a strong
spatial generator such as STFlow, given the same event/aggregate label access or
clearly marked as richer supervision; (v) the same chain with all local labels,
a richer-information ceiling. GroupCLIP plus OT is a direct weak-group alignment
baseline only when legal matching groups actually exist; it is not a substitute
for a spatial-label control. A fixed spatially constant/event-prevalence model
tests whether H contributes at all.

The smallest public-data falsifier requires **no new download in this packet**.
Use an already audited native ST/H&E cache for a first masked-information test:
one prespecified, training-supported program event; fixed H-only adjacent paths;
one total event count per path; and a fixed small number of adjacent label pairs
revealed on training patients. Evaluate on held source/patient paths using actual
native event labels to score the prespecified run/contact event, per-path Brier
or log score, marginal event score, and information/compute budgets. Treat paths
as nested observations; the outer unit remains the independently identified
patient/source. The project's existing eight adaptive cases can only provide
exploratory falsification, not new confirmation. Source-held-out aliases are not
automatically patient-held-out.

Before fitting, verify that the event has both outcomes and the same assay/support
meaning across sources. Freeze tau and paths inside training material. Do not
change the molecular event after observing its held-source error. Compare a
training-only random singleton-anchor design with adjacent joint anchors at
equal numbers of revealed local labels. This is an information-design contrast,
not a theorem that adjacency always wins.

Stop or narrow if the independent model/direct molecular-tree extension matches
the proposed field; if event prediction follows only the aggregate prevalence;
if H-only spatial-order permutation leaves event performance unchanged; if local
joint labels reveal no useful dependence; if dependence fitting worsens proper
event scores; or if reference/native-assay differences destroy the target.
Do not tune the event, path or threshold to rescue a failed source. A successful
small masked test would establish a limited learning capability under artificial
label withholding, before any assertion of physical assay savings or clinical
decision utility.

## Assumption and evidence status

| Claim/object | Status | Obligation |
|---|---|---|
| Sturma unpaired identifiability | Direct source theorem under C1–C2; graph result additionally C3–C4 | No direct transfer without checking the actual generative conditions |
| Shared/private MI separation | Source objective plus empirical results; no general causal identifiability inherited | H-only target must be a conditional expectation/law, not a private realization |
| PGF distinguishes heterogeneity, preserves permutations | Source aggregation result plus explicit own arithmetic | Does not prove spatial placement |
| Same unary + same count law, different contact | Own finite counterexample | Require local joint information or acknowledge remaining sensitivity |
| Polynomial chain likelihood and automaton recursion | Own standard sum-product derivation from specified finite model | Check enumeration/gradients only if implementation is authorized; no such implementation here |
| Better paired-label efficiency or clinical spatial utility | Conjecture / research goal | Real patient-level falsifier and matched supervision/cost controls |
| Complete 2026 coverage | Not claimed | Bounded search; root follows the fresh LLP-MM and closest ST sources |

LLP-PVC's O(m log m) claim is specifically a GPU wall-time analysis. AppendixB.6,
PDFp23 separately states O(m^2 log m) arithmetic for its fixed-length batched FFT
initialization. It is not a generic serial-time guarantee or evidence for our
CPU chain implementation. Current code availability/license and all extraction
limits are recorded in the domain JSONL rather than silently upgraded.
