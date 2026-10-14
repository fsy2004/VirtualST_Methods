# Efficiency direction: learn which spatial information is worth encoding

2026-10-12. D156 source-bound divergent candidate. Requested gpt-6.1-sol/ultra; independent runtime identity is unattested. Sole repository: `C:/Users/fsy/Desktop/VirtualST_Methods`. No mainline selection, new scientific implementation, array decoding, fit, simulation, test, server job or empirical advantage is established.

## Selection result

The most consequential cost-changing construction in this package is **budgeted prediction of an adaptive multiresolution expression field, with refinement decisions trained on expression-risk reduction rather than image attention or diagnostic confidence**. It changes both the object returned by the predictor and which image regions are decoded/encoded. It is not merely a smaller prediction head. The candidate is strongest when high-resolution image encoding and overlapping crop IO dominate the actual deployment pipeline, and image-predictable molecular detail is spatially concentrated.

This is a conditional recommendation for a computational-cost direction, not evidence that it should outrank the response/accuracy candidates. No audited VirtualST WSI-to-output profile currently establishes encoder dominance in the intended project configuration. Published one-step and sparse alternatives already make a simple sampling-step or sparse-attention pitch insufficient. Novelty of the proposed combination is unestablished; standard adaptive prediction, wavelets and tree optimization remain explicit components.

There is also a useful exact discrepancy for a mandatory **direct average-velocity transfer**: ordinary conditional flow matching followed by one Euler step can collapse a conditional latent law. This is a sharper mathematical diagnostic than an assertion that generative methods are simply slow. It does not justify choosing a generative-law endpoint when the actual goal is point prediction.

## What the primary sources actually establish

| Source | Selected original mechanism | Consequence for direction choice |
|---|---|---|
| [HiST sparse transformer](https://arxiv.org/abs/2606.14251) | Methods3.4/3.5 confine window mixing to active sites and use dyadic transitions. AppendixA7 defaults to precomputed patch embeddings. Its Table1 reports 0.07s/slide inference and Results4.3 compares downstream scaling. | Spatial mixing is already approximately linear in active sites for fixed windows. These timings do not establish the complete WSI read/encode/export cost. AppendixB3 spectral decay is a heuristic, not measured sparsity of expression detail. |
| [DeepSpot-M](https://www.medrxiv.org/content/10.64898/2026.06.19.26356060v1.full) | Methods4.4 uses per-tile Midnight patch tokens and independent gene cross-attention queries/router. Methods4.11 uses a crop centred on each nucleus for cell predictions. | Encoding many overlapping local crops and transcriptome-wide queries is a plausible scaling burden. Its magnitude was not measured here; gene queries and a small LoRA parameter fraction do not imply small forward cost. |
| [MoLF](https://raw.githubusercontent.com/mlresearch/v306/main/assets/hu26at/hu26at.pdf) | Publishedp3-4: latent VAE, conditional instantaneous velocity, sparse expert mixture, reconstruction loss, single Euler step with conditional/unconditional CFG calls. | Latent compression, MoE and one-step sampling are occupied strong controls. Sparse active experts do not eliminate encoder, decoder or training costs. One Euler integration step is not necessarily one network evaluation under CFG. |
| [HINGE](https://openaccess.thecvf.com/content/CVPR2026/html/Fang_Adapting_a_Pre-trained_Single-Cell_Foundation_Model_to_Spatial_Gene_Expression_CVPR_2026_paper.html) | Methods3.1/3.2: masked diffusion tailored to frozen CellFM; Eq2 supervises masked entries. | Parameter-efficient adaptation still runs the frozen gene backbone during reverse inference. The exact step/runtime sweep was not reread; no quantified whole-system comparison is inferred. |
| [DriftST](https://arxiv.org/abs/2607.04740) | Methods3.1/3.2: one deterministic forward inference, dual CONCH/UNI2 encoders, gene co-expression attention and soft gene residual gates. | One-step output already exists. Eq8 is attention along the gene dimension; Eq10 is a soft residual gate and is not documented hard FLOP pruning. The deterministic inference map is not itself evidence of a nondegenerate conditional sampler. |
| [MINT molecular encoder training](https://papers.miccai.org/miccai-2026/0658-Paper5167.html) | Methods2.1-2.3: ST token, DINO/student/teacher/feature anchoring, and Xenium expression regression from patch tokens within a tile. | Improving the molecular encoder and sharing one encoding over many output patches are strong controls. Adaptive routing must beat dense shared-feature prediction, not only repeated per-output crops. Training multiple views/teachers has real cost. |
| [PathCTM](https://proceedings.mlr.press/v306/ge26b.html) | Methods3.3 substitutes attention TopK for diagnostic mutual information; 3.4 stops by class entropy. Results4.1 includes tiling, feature extraction and model inference in total time. | Its author-reported large WSI savings establish an adjacent computational bottleneck and strong standard adaptive control. They are diagnostic-task results, not VirtualST savings. Classification confidence does not bound spatial expression error. |
| [Multiwavelet operator](https://proceedings.neurips.cc/paper_files/paper/2021/hash/c9e5c2b59d98488fe1070e744041ea0e-Abstract.html) | Sections2.1-2.3 give orthogonal subspaces, nonstandard telescopic operator blocks and fixed transform filters. | Orthogonality can make a distortion objective additive. PDE-kernel regularity and resolution generalization do not transfer automatically to molecular information in histology. |

All are author primary evidence. Ten papers were read in selected method/equation sections; none was reread completely in this package. Acquisition/version/hash/depth/access details are in `efficiency_sources.jsonl`; existing and published versions are not counted independently. Prior project scientific failures remain unchanged.

## Full-system cost object and unavoidable floors

Let N be requested native locations, G the output genes, P the image token count per crop, d the decoder width, M the number of selected spatial refinement blocks, and K the number of stochastic draws. All costs below are symbolic operations or wall-time components, not measured seconds or rental prices.

For a conventional deployment:

\[
C_{\rm full}=C_{\rm open/mask}+C_{\rm decode/tiles}(N)
+N C_{\rm image}(P)+C_{\rm spatial}(N)
+K C_{\rm gene}(N,G)+C_{\rm export}(N,G).
\]

Terms need not add exactly in elapsed time because GPU/CPU IO can overlap. Shared features, batched crops and caching change the actual multiplicity. If features are precomputed, their creation/storage must appear once in amortized lifecycle cost; a downstream timing can be reported separately. Training adds all image forwards/backwards, teachers/views, preprocessing, latent fitting, caches and tuning attempts. A small trainable parameter count does not remove the frozen forward pass.

DeepSpot-M-type gene cross-attention has a term proportional to `N G P d` per query layer, plus projections/FFNs. DriftST-type full gene attention has a `N G^2 d` term unless implemented with an additional documented approximation. A latent decoder can reduce the sampler dimension, but materializing arbitrary dense expression still writes N G scalars. A dense output contract therefore has an `Omega(NG)` output-size floor even if the represented field is compressed. An algorithm cannot claim sub-NG dense export. Regional or selected-gene queries may avoid materializing that matrix only if the interface actually changes.

If image IO/encoding account for fraction rho of total baseline time and are sped up by factor a, while the remaining components are unchanged, ideal total speedup is

\[
S\le [1-\rho+\rho/a]^{-1}.
\]

Adaptive decoding has full cost

\[
C_{\rm adapt}=C_{\rm thumbnail/coarse}+C_{\rm scout}
+C_{\rm budget\ solver}+\sum_{v\in S}C_{\rm decode/encode}(v)
+C_{\rm coefficients}(M,G)+C_{\rm output}.
\]

The scout may still examine every candidate coordinate at low magnification. The tree solver and fragmentation/random IO are charged. Reconstructing a compressed field can use O(MG) leaf records; dense export still costs Omega(NG). Savings refer to computation/IO/rental use, never new molecular-assay savings. No rho, a, M/N, break-even volume or bill is known for this project.

## Proposed changed mathematical object

### 1. Observable target and multiresolution field

Use a prespecified public paired assay and a native grid/support derived from H&E geometry. Deployment supplies H&E, coordinates, requested genes and stored learned parameters; it supplies no target RNA or RNA-derived nucleus labels. Let Y_{ig} be the observed native count target, or an explicitly frozen transformation if a different target is chosen. The basic raw-count estimand is

\[
m_{ig}(I)=E[Y_{ig}\mid I,\ \text{declared assay/domain contract}].
\]

This is an expected measured count, not identified noiseless biological abundance. Captured total RNA is not a free H&E-only exposure input. Count exposure, transformations and gene weights remain future target decisions.

Fix spatial weights W from the target geometry and positive gene weights A before outcomes. Construct a W-orthonormal Haar basis over the occupied tissue tree: coarse basis Phi_0 and local zero-mean detail blocks Psi_v, with `Psi_v^T W Psi_u=0` for v != u. Empty background sites are omitted and irregular child weights are respected. This is a conventional basis construction, not a molecular smoothness assumption.

Represent the returned field as

\[
\hat m_S=\Phi_0\hat c_0+\sum_{v\in S}\Psi_v b_v,
\qquad S\text{ ancestor-closed},\quad \sum_{v\in S}c_v\le B.
\tag{E1}
\]

`hat c_0` uses a low-magnification whole-tissue encoding. Each b_v is a block of gene detail coefficients predicted from a higher-resolution crop/path and the cheap global context. Its predictor is fixed independently of which other branches are selected. Ancestor closure ensures all required path features are available. Unselected detail coefficients are zero. All three 2D detail channels belong to the same spatial block, so selection is spatial rather than an independent gene-mask module.

The output is a native-support approximation with a variable-compute representation. It does not establish finer molecular resolution than the training measurement. Shared tile/patch-token encoding must be incorporated as the strongest dense comparison, since it may eliminate overlapping-crop redundancy without sacrificing locations.

### 2. Learn correctable error, not raw detail energy

Let theta_v=`Psi_v^T W m(I)` and measured coefficient D_v=`Psi_v^T W Y`. For a fixed b_v, squared field distortion is additive by orthogonality. The conditional useful gain from encoding block v is

\[
r_v(F_0)=E[\|\theta_v\|_A^2-\|\theta_v-b_v\|_A^2\mid F_0]
=E[2\langle\theta_v,b_v\rangle_A-\|b_v\|_A^2\mid F_0],
\tag{E2}
\]

where F_0 is the affordable whole-tissue context available before selection. The training signal

\[
\tilde r_v=2\langle D_v,b_v\rangle_A-\|b_v\|_A^2
\tag{E3}
\]

has expectation r_v conditional on F_0, provided b_v is produced without fitting on the current target outcome and `E[Y|I]=m(I)`. Fit b_v on different patient/source training folds and evaluate E3 on paired development examples held out from that fit; this is supervision, not target-RNA deployment. Then fit a shared scout `r_psi(F_0,v)` to this gain target. These fitting boundaries are part of the learning algorithm, not an extra validation campaign.

E3 follows simply because the Y-dependent terms cancel in the difference of squared risks. It needs finite second moments and the declared conditional mean, not independent Poisson genes or a diagonal count covariance. Raw count noise still makes the gain target variable and can make its estimation impractical with few patients. Spatial weights, gene availability and normalization require a valid complete coefficient/support contract.

This choice matters: predicting `E[||D_v||^2|F_0]` prioritizes noisy or biologically unpredictable detail as well as correctable signal. Image-gradient energy and a tissue-class attention score optimize still different objects. A high-resolution local predictor that cannot improve expression risk receives a nonpositive r_v even if the area is visually complex. Selection does not manufacture expression information absent from H&E.

### 3. Budgeted estimator and finite algorithm

Predict all r_v from cheap F_0, then solve

\[
S_B=\arg\max_{S\ \text{ancestor-closed},\ \sum c_v\le B}
\sum_{v\in S}\hat r_v.
\tag{E4}
\]

For discretized positive incremental costs, the exact tree recurrence is

\[
V_v(b)=\max\left\{0,\ \hat r_v+
\max_{\sum_u b_u\le b-c_v}\sum_{u\in child(v)}V_u(b_u)\right\},
\tag{E5}
\]

with the select term inadmissible when b<c_v. Backtrack the selected branches; decode/encode only those paths; predict their detail coefficients; synthesize the leaf field. Negative-gain ancestors may be selected to reach a sufficiently valuable descendant. Simple TopK or positive-only greedy pruning can miss this solution. No mutual-information or adaptive-submodularity claim is needed.

The exact knapsack-style recurrence is a standard algorithm and is not free: naive cost is O(|V|B^2) for binary combination and can dominate for a large budget grid. A Lagrangian tree recurrence `V_v(lambda)=max(0,r_v-lambda c_v+sum V_child)` is O(|V|) per lambda but does not attain every discrete budget exactly. A practical implementation must choose and charge one finite solver, not hide this overhead behind an O(M) headline. Registered deterministic cost bounds are required for a hard compute ceiling; a learned expected runtime surrogate supports only expected-budget language.

E4 is exact only for the fixed additive coefficient-prediction surrogate and fixed costs. Global joint attention among selected branches, outcome-adaptive fine-coefficient re-estimation, count-likelihood losses or positivity constraints can break additivity. They cannot be inserted while retaining the same claimed optimizer. Post-synthesis clipping to nonnegative leaf values cannot increase squared loss against nonnegative targets, but E4 is not then the exact optimizer among clipped estimators. Clipping and dense export must be disclosed.

The potentially consequential task-specific change is E1-E4 together: a spatial field representation whose expensive refinements are selected by an observable expression-risk difference, with a budget-constrained inference estimator. Wavelets, scout regression, dynamic programming and conditional computation are individually established. This is a proposed correction/combination to investigate, not a new theorem or demonstrated novel class.

## Analytic checks and revealing counterexamples

**Useful discrepancy from attention pruning.** Consider two equal-cost branches. A has high image/diagnostic attention but theta_A=0, and its fine predictor has mean squared magnitude q>0. Then r_A=-q. B has low class attention but a visible expression detail theta_B=h predicted exactly, giving r_B=||h||^2. Attention TopK can choose A; E4 selects B under exact gain predictions. This is a constructed possibility showing different estimators, not an observed tissue result.

**Selection error bound.** Let S* maximize the true additive gains under the same budget and let S_hat maximize estimated gains. If `|hat r_v-r_v|<=epsilon_v`, then

\[
\sum_{v\in S^*}r_v-\sum_{v\in S_{hat}}r_v
\le\sum_{v\in S^*}\epsilon_v+\sum_{v\in S_{hat}}\epsilon_v.
\tag{E6}
\]

This is the two applications of the gain-error bound plus optimality of S_hat. It is a conditional algebraic bound; no finite-patient calibration or coverage statement follows. It bounds selector error separately from coarse/fine prediction error and truncation.

**Thumbnail-invisible detail defeats selection.** Suppose one of n indistinguishable low-magnification regions contains a tiny feature which determines a gene hotspot, the location is uniform, and only high-magnification inspection reveals it. All cheap scout scores are equal. Inspecting k<n regions finds the hotspot with probability k/n. Any selector using only F_0 has the same limit. Random exploration can diagnose this failure but cannot promise savings at a near-complete hotspot-recall floor; exhaustive shared encoding may win. If the molecular distinction is also invisible at high resolution, no allocation algorithm recovers it.

**Other losing regimes.** Dense widespread gene detail makes M approach N. IO-dominated dense export removes much of the gain. High-resolution field accuracy may demand uniform encoding. Few patients may make E3 too noisy to train a portable scout. Stain/source shift may invert r_v rankings. A rare but important gene can be sacrificed by average panel loss. Dense shared feature encoders, MINT-style patch outputs or a simple coarse-plus-uniform-refinement predictor may outperform the extra adaptive machinery. A refined output lattice alone is not measured resolution.

## Direct few-step correction: a sharp alternative, with bounded claims

[MeanFlow](https://arxiv.org/html/2505.13447v1) replaces instantaneous velocity by average velocity over an interval. Its Section4.1 Eq3-12/Algorithms1-2 were read. [Improved MeanFlow](https://openaccess.thecvf.com/content/CVPR2026/html/Geng_Improved_Mean_Flows_On_the_Challenges_of_Fastforward_Generative_Models_CVPR_2026_paper.html) Section4.1 Eq12/Algorithm1 replaces the JVP's sample conditional tangent by a learned marginal tangent; the frozen-JVP compound prediction is `u_theta+(t-r)JVP_sg(u_theta;v_theta)`. This is the strongest established direct transfer, not a novel operator claimed here.

For forward conditional FM with an **independent** prior Z0 and target Z1 conditional on histology h, the population squared-FM optimum at the initial endpoint is

\[
v^*(z_0,0,h)=E[Z_1-Z_0\mid Z_0=z_0,h]=\mu_h-z_0.
\]

One Euler step therefore gives `z0+v*=mu_h`, a degenerate conditional latent distribution. The familiar one-dimensional Gaussian case `Z1|h~N(mu_h,sigma_h^2)`, sigma_h>0, makes the discrepancy explicit. The true forward map is `mu_h+sigma_h z0`; its interval-average velocity is `mu_h+(sigma_h-1)z0`, which retains dispersion in one evaluation. Independent prior pairing, endpoint/continuity assumptions and population optimum are essential. Explicit correlated OT coupling changes this derivation. The examined MoLF equation/algorithm sections do not establish a implemented sample-level OT coupling, and no code execution or pairing audit was done.

This exact statement concerns ordinary FM. MoLF's actual objective also contains a decoded-gene reconstruction term and expert load balancing; those terms can change the optimizer. For linear Gaussian decoders and unique endpoint optima, adding the paired MSE term still favours a deterministic conditional mean. General nonlinear composite losses, finite networks and near-endpoint training do not warrant declaring an observed MoLF collapse from this algebra. It remains a source-grounded hypothesis/direct-control discrepancy, not an independent empirical failure.

Latent mean is also not gene mean through a nonlinear decoder: generally `f_psi(E[Z|h]) != E[f_psi(Z)|h]`. For the static example f(z)=z^2, the decoded latent mean is mu_h^2 while the conditional gene mean is mu_h^2+sigma_h^2. Correctly transporting the latent law would permit integration, but a single generated sample is not the Bayes point prediction. Under independent sampler randomness, point squared loss decomposes into Bayes risk plus squared mean bias plus sampler variance. More realistic-looking variation does not guarantee lower paired MSE. MoLF's reconstruction loss may mitigate decoder-mean mismatch; the actual correction must be compared with direct expression-mean regression.

The average-velocity transfer should be tested only if conditional law fidelity is useful or if a precisely specified decoder-mean defect matters. It changes sampler correctness at similar inference head scale, potentially one rather than two CFG evaluations when guidance is learned into the field. It does not remove image/IO cost and adds training-time JVP and latent fitting. No borrowed ImageNet FID claim supports VirtualST accuracy or rental savings. For primary count-mean correctness, directly learning the observed conditional mean is a stronger simple control than adding a sampler by default.

## Minimum next error check and decision boundary

One finite future check suffices before expanding this direction: on a genuinely native measured public development support, compare the adaptive E1-E4 estimator with the **same molecular encoder and shared dense tile prediction**, a fixed coarse field, uniform refinement, and direct PathCTM-style attention refinement at matched full-pipeline cost. It asks whether E3-based rankings select expression error reductions better than the strongest cheap alternatives, including tiny-foci failure regions. It must record raw WSI preparation/encoding, solver, export and training amortization separately. No experiment is released by this report.

Stop the cost direction if the full-pipeline removable term is too small, refinement gains are widespread/unpredictable, adaptive overhead removes savings, or the useful spatial/gene quality floor demands nearly exhaustive encoding. A method still eligible for an accuracy contribution cannot relabel head savings as total cost. The current evidence supports retaining this option for a concrete divergence comparison; it does not support a numerical savings target, a globally strongest algorithm conclusion or a final mainline choice.

## Actual finite work and pins

- 12 actual search queries of 24; 10 selected primary-source rows: 6 cached lineages and 4 newly registered primary lineages. Remaining query/lineage allowances were deliberately unused.
- 3 new PDFs plus 1 new HTML, **15,337,068 bytes** in total; largest file10,101,402B, all below20MiB/file and60MiB/owner. No paper source full text/PDF is proposed for Git redistribution. Cached rereads add zero acquisition bytes.
- Fresh paper PDFs were extracted with `pdftotext25.02.0`; existing original PDF hashes and read-text pins were checked. New source methods are selected, not complete main/supplement reads. Complete fresh main reads0; complete supplement reads0.
- Normal access failed for the iMF landing page, APR Nature page and APR PMC page; the latter showed reCAPTCHA. No challenge bypass occurred. The iMF public PDF was retrieved normally; APR/Consistency and other search leads were not method-extracted or counted as completed reads.
- `efficiency_sources.jsonl` contains exact version/bytes/SHA256/read-text identities. `efficiency_search_log.json` records exact queries, access limits and actual counts; ignored acquisition receipts remain under `work/method_first_math_20261012/efficiency/`.

Scientific invocations/arrays/fits/simulations/server jobs/new scientific implementation0. Only owned metadata/method files and ignored paper-acquisition helpers were written. No core, data, historical result, Git or other-agent file was edited. These facts establish source/design completion only.
