# Cross-field innovation reconstruction for native captured-count prediction

2026-10-18 / D253 / intellectual construction only. Owner: root crossfield_innovation helper. No model imports, fitting, tests, scientific original-data reads, server work, new scientific card or Git writes. The companion crossfield_sources.json records exact acquisitions, code commits, reading boundaries and access failures. Lawful paper/code reading assets remain in ignored work/research_hub_20261016/innovation_rebuild_20261018/crossfield_innovation/.

## 1. The failure that should change our construction

The closed NativeTransfer candidate kept H frozen, expanded fitting-supported linear image-context spans, coupled outputs and fitting-patient offsets, and learned geometry by excluded-patient raw risk. Its fixed primary was -2.6673857767%, meta/ERM +0.5563527614%, meta/ridge -3.6454694040%. Full mathematical capacity inside this finite span did not supply substantial utility. This does not identify absent H&E information or explain every historical failure. It motivates changing upstream information selection/training or the observation-to-target bridge before another head refinement. Source: knowledge/research_hub_20261016/native_transfer_interpretation_v001.md and saved diagnosis; no reanalysis here.

Let H include image pixels and lawful image context, C declared support/geometry, Y native observed counts, M an explicit observation mask and p the patient. The deployment target remains

$$\mu_g(H,C)=E[Y_g\mid H,C],$$

in the fit-defined panel and observed captured-count units. RNA, its realized library size and RNA-derived teacher latents are fitting-only. A finer latent grid can be computational; it supplies no fine-cell truth. Fit-only preprocessing and all teacher training stay inside each outer fitting partition. Patient-equal risks use fixed within-patient/support/gene weights; Y-dependent weights can change the mean target.

## 2. I-JEPA: change what must be predicted, then change the information path

**Old object and limitation.** Pixel reconstruction spends prediction capacity on detailed appearance; augmentation-invariant joint embeddings can suppress information needed by tasks with different invariances. I-JEPA replaces pixel reconstruction with prediction of a learned, spatially indexed representation. This is a change in training targets and conditional information, not a more expressive downstream classifier.

**Original mechanism.** For image x, sample target regions B_1,...,B_m and a spatially distributed context B_c with targets removed. A target encoder first processes the FULL image; only its output tokens are masked to form t_j=f_bar(x)_j. The context encoder processes visible patches only. A narrow positional predictor produces g_phi(f_theta(x|B_c),pos(B_k))_j. Paper section 3 uses

$$L_{JEPA}=\frac1m\sum_k\sum_{j\in B_k}\|g_\phi(f_\theta(x|B_c),pos(B_k))_j-\operatorname{sg}t_j\|^2,$$

with gradient updates for theta,phi and EMA bar_theta <- tau bar_theta+(1-tau)theta. The predictor is conditional on target location: the encoder is not forced to make every region identical. Large target blocks and distributed context make semantics useful for prediction. EMA/asymmetry is an empirical anti-collapse construction, not a universal theorem.

**Exact implementation read.** Official commit 52c1ae95d05f743e000e8f10a1f3a79b10cff048: src/train.py:295-336 performs full-image target encoding under no_grad, feature layer normalization, output masking, context/predictor forward, smooth-L1 (not the paper's displayed L2) and EMA after optimization. src/masks/multiblock.py:112-175 constructs nonoverlapping visible context; src/models/vision_transformer.py:285-325 appends position-bearing mask tokens and returns only predicted target tokens. The inspected ViT-H/14 configuration uses four target blocks of area .15-.20, context area .85-1.0 before subtraction and EMA .996->1. These are ImageNet choices, not prescribed histology parameters.

**Supported gain and losing case.** CVPR main Table 1: ViT-H/14 linear ImageNet top-1 79.3 vs MAE 77.2 (+2.1 percentage points), with 300 vs 1600 pretraining epochs; compute and convergence differ. Table 6's same ViT-B/16/300-epoch/1%-label protocol gives 54.2 multi-block vs 15.5 rasterized masking; the representation task, not just network size, matters. Table 3 iNaturalist18: I-JEPA 47.6 vs iBOT 57.3, with different architectures and augmentation information. Table 7's latent-vs-pixel comparison also differs in epochs (500 vs 800). These observations establish no expected VirtualST MSE gain. [Formal paper](https://openaccess.thecvf.com/content/CVPR2023/papers/Assran_Self-Supervised_Learning_From_Images_With_a_Joint-Embedding_Predictive_Architecture_CVPR_2023_paper.pdf), [pinned training code](https://github.com/facebookresearch/ijepa/blob/52c1ae95d05f743e000e8f10a1f3a79b10cff048/src/train.py#L295).

**Task transfer.** Learn spatially retained, molecularly useful image features before fitting the count mean. Position-conditioned masked image prediction can use fitting H without RNA. It cannot by itself identify molecular relevance: stromal texture can be predictable while a gene is not. For paired molecular prediction, preserve the native support and train the count branch from full lawful H; an auxiliary masked-view prediction must not silently redefine a partially visible image's label as a complete-support count. Random crops/erasure change the observation support unless C is transformed consistently. Biological stain-intensity invariance must be justified; it is not inherited from ImageNet. Prefer native-support pooling of retained tokens over mandatory global feature agreement.

## 3. TriDeNT: preserve the primary modality while borrowing privileged supervision

**Old object and limitation.** A two-branch H/RNA shared embedding rewards features common to both modalities. A narrow, noisy or weak privileged modality can suppress useful image features. TriDeNT changes the supervision graph: two augmented primary inputs share an encoder/projector; a third encoder/projector receives privileged input. Primary-primary agreement remains an active source of learning.

**Original mechanism.** For primary views a_1(H),a_2(H) and privileged view a_R(Y), define e_1,e_2,e_R. Sum pairwise SSL objectives across branches. For VICReg, invariance is squared embedding difference; each branch separately receives a variance floor and off-diagonal covariance penalty. In schematic unordered-pair normalization,

$$L_{tri}=\lambda\sum_{a<b}\|e_a-e_b\|^2+\nu\sum_a\sum_k[\gamma-\sqrt{\mathrm{Var}(e_{ak})+\epsilon}]_++\xi\sum_a\|\operatorname{offdiag}\mathrm{Cov}(e_a)\|_F^2.$$

Paper Eq.3 uses ordered pairs of the two-branch loss; scalar multiplicities must be retained or strengths renormalized explicitly. Inference discards projectors/privileged branch and keeps the primary encoder. RNA does not become a query input. Alignment learns shared predictors; it cannot transmit information absent from H.

**Exact implementation read.** Official commit 28317e1e91368780ad219abb05f3afc1717381b6: ssl_base.py:51-78 backpropagates through listed encoders/projectors; :117-155 sums ordered invariance pairs and separate branch variance/covariance terms. run_ssl.py:94-126 explicitly makes H,H,privileged inputs with encoder_indices=[0,0,1]. This release is a template, not an established runnable reproduction: run_ssl.py imports ssl_models although the inspected root file is ssl_base.py, and proj_list uses encoder2 rather than the constructed projector2. We did not execute it. Current implementation divides covariance by batch n; paper Eq.8 displays n-1. No copying into our source is proposed; code license GPL-3.0.

**Supported gain and losing case.** Formal 2025 Table 2, BCI-pretrained VICReg: BCI accuracy .8559 vs unprivileged .6863 (+16.96 percentage points), while PanNuke .8966 vs privileged .9071 (-1.05 points). Section 3.4 reports up to 4.4% improvement in white/grey-matter classification after ST-privileged learning; this is classification, not native-count reconstruction. Table 4, blank privileged input, VICReg PanNuke: TriDeNT .8125 vs unprivileged .8682 (-5.57 points). The original broad no-harm wording therefore cannot be promoted to a universal guarantee. The headline up-to-101% is not a generic RNA prediction increment. [Formal article copy](https://eprints.gla.ac.uk/350384/2/350384.pdf), [official code](https://github.com/lucasfarndale/TriDeNT/blob/28317e1e91368780ad219abb05f3afc1717381b6/ssl_base.py#L117).

**Task transfer.** A molecular projection can guide image adaptation while the native-count decoder retains access to the complete image representation. Do not force the entire image latent into an RNA-only bottleneck. An H-H route protects image features empirically; it does not guarantee safety. In our setting, morphology-preserving views must represent the SAME native support. Patient/source shortcuts and batch-wide covariance can dominate SSL with few independent patients. RNA library size is available to the fitting teacher but never to the deployed image branch.

## 4. MultiVI: model observations and missing modalities separately

**Old object and limitation.** Requiring every cell to have every assay wastes single-modality information. Treating RNA and ATAC as interchangeable continuous vectors ignores their distinct sampling distributions. MultiVI changes the fitted object from concatenated features to modality-specific observation models plus inferable latent distributions.

**Original mechanism.** RNA is NB with mean ell_c*rho_cg and gene dispersion; ATAC uses Bernoulli accessibility with depth/region factors; protein uses a foreground/background NB mixture. Each observed modality produces Gaussian posterior parameters. Available representations are averaged (or learned-weighted); absent modalities are excluded. The objective combines observed-modality reconstruction, latent-to-prior KL, paired posterior Jeffreys divergence and a separately trained adversarial batch penalty. RNA-only/ATAC-only samples can infer the shared representation; pairing constrains correspondence.

**Exact implementation read.** scvi-tools tag 1.0.0, commit 8646fb5fe2867f26f17551df54855acb369820c5 is a contemporaneous accessible snapshot, not asserted to be the paper's exact execution. scvi/module/_multivae.py:572-675 encodes each modality, infers RNA library from its INPUT RNA and mixes parameters; :725-800 decodes rates; :803-907 computes observed-only reconstruction and KL penalties; :918-1040 handles pairing/mixing. Means are weighted by normalized observed-modality weights; variance mixing uses their square roots. Missing modality masks are inferred by sum>0, which must NOT be copied for a native support where an actually measured all-zero panel is legitimate. The Jeffreys path passes square roots into a helper that itself square-roots; record this snapshot discrepancy rather than assuming literal code equals the intended formula. model/_multivi.py:599-700 returns normalized expression px_scale, not our native captured-count prediction.

**Supported capability and limits.** Original Results: with 75% artificially unpaired PBMC cells, pooled-entry RNA Spearman .57 against library-scaled observations; .86 against separately smoothed RNA. These are different references. ATAC AUPRC .41; values are not relative MSE improvements. All methods deteriorate as unpaired fraction rises; PCA has better ARI in one tri-modal test, while MultiVI improves several integration metrics. The paper cautions about small datasets and modality-embedding learning. Latent sampling uncertainty was less informative for RNA because expression mean and estimated uncertainty correlate. This supports missing-modality inference under learned correspondence, not calibrated prediction intervals or H-only absolute depth. [Original Methods/Results](https://pmc.ncbi.nlm.nih.gov/articles/PMC10406609/), [pinned module](https://github.com/scverse/scvi-tools/blob/8646fb5fe2867f26f17551df54855acb369820c5/scvi/module/_multivae.py#L572).

**Task transfer.** Use an explicit mask and an RNA-specific observation model during fitting. At deployment infer every required variable from H or integrate it against an H-conditional law. Substituting an unavailable RNA library encoder with a constant changes the estimand. Normalized frequency times predicted scale also requires E[ell*rho|H], not E[ell|H]E[rho|H]. Batch removal is not automatically useful when source, capture and biology are confounded.

## 5. Three complete alternatives to mature internally

These are our task derivations, not claims made by the above authors. They are alternatives with distinct computational objects; stacking all three is not prescribed. All use an adaptable retained-token image encoder F_theta(H,C), lawful support pooling, and an unrestricted positive native-mean decoder rather than a mandatory finite reference-profile cone.

### A. Protected molecular representation, with an explicit mean anchor

Train a molecular encoder G_phi(Y,M,C) with a count reconstruction objective on fitting data, and shared projections P_H,P_R. Let z_H=Pool_C F_theta(H,C); the count decoder receives z_H, not only P_H z_H. Two image views preserve the declared support. Minimize

$$R_{mean}=E_p\sum_{ig}w_{pig}M_{pig}(Y_{pig}-\mu_{\theta,\eta,g}(H_{pi},C_{pi}))^2,$$

$$L_A=R_{mean}+\alpha L_{HH}(P_Hz_H^{(1)},P_Hz_H^{(2)})+\beta\sum_{a=1,2}L_{HR}(P_Hz_H^{(a)},P_RG_\phi(Y,M,C))+\delta L_{RNA}.$$

Use source-balanced batches and per-branch anti-collapse terms; their numerical weights belong to a later finite construction. Alternate molecular reconstruction updates and joint representation updates; then optimize the H-only mean decoder with the selected image state. Deployment is one full-H encoder/decoder pass. Save encoder/decoder, support operator, transform, fit-only gene panel/scales and training identity; teacher is optional audit state, never a prediction dependency.

Why this can change behavior: molecular gradients alter which image distinctions survive upstream compression, while H-H and direct native loss preserve image-specific signal and count scale. This is not a proof of nonnegative transfer. A finite shared encoder can still sacrifice the primary task. A direct fully adapted same-token mean predictor is the strongest mechanism comparator; RNA reconstruction/alignment receives extra fitting operations and must be charged. Losing regime: RNA targets are largely nonvisual or source-specific; same-support augmentation removes a molecularly relevant stain signal; few-patient covariance estimates are unstable. Repair: reduce sharing to a projection/subspace, keep count decoder access to unprojected tokens, and remove the auxiliary path if no meaningful upstream predictive change is possible.

### B. H-conditional latent law rather than per-spot latent equality

Define an H-conditional prior p_psi(z|H,C), a fitting posterior q_omega(z|H,Y,M,C) and an observation decoder p_phi(Y|z,H,C). Use NB or Poisson as a working observation model with explicit masks; do not supply held depth. Minimize

$$L_B=E[-E_q\log p_\phi(Y_{obs}|z,H,C)+KL(q_\omega\|p_\psi)]+\lambda R_{mean}(\bar\mu),$$

$$\bar\mu_g(H,C)=E_{z\sim p_\psi(\cdot|H,C)}[m_{\phi,g}(z,H,C)].$$

For fixed q and a flexible p, minimizing E_{Y|H} KL(q(z|H,Y)||p(z|H)) gives the aggregate posterior p*(z|H)=E_{Y|H}q(z|H,Y). This forward-KL projection can retain molecular ambiguity. Forcing a point image latent to equal every RNA posterior mean instead targets their average and loses distributional distinctions. Symmetric per-sample matching is a different optimization problem.

Training: alternate posterior/decoder reconstruction and H-prior updates; jointly compute the image-only integrated mean in the direct mean objective, so the branch used for evaluation is trained. Deploy solely p_psi(z|H,C) and decoder, with saved deterministic quadrature or a fixed declared sample policy. Never deploy q. Save the prior/decoder and integration rule; posterior is fitting-only. Nonlinear decoder(E[z|H]) is not E[decoder(z)|H]. For log-linear Gaussian decoder the mean includes exp(b^Tmean+.5*b^Tcov*b); omitted variance gives systematic underprediction.

Potential use: paired RNA teaches an H-conditional distribution whose mean includes uncertainty correctly; task-relevant representation can change upstream. It supplies no information about an RNA-specific state not predictable from H. Strong comparator: A/direct image adaptation with the same encoder, data and fitting budget. Losing regime: posterior collapse, few-patient latent memorization, unnecessary joint-density work for a mean-only task, or integration cost. Historical fusion already failed one joint-lognormal construction under its finite budget; that is a reason to separate this training/information mechanism from another heavy likelihood add-on, not evidence for this alternative. Prefer B only when the conditional-law object is necessary for a useful task beyond a direct mean.

### C. Observation-derived molecular teacher with a conditional-mean identity

Generic distillation of a teacher t(H,Y) targets E[t|H], which need not equal E[Y|H]. A raw-count mean anchor does not make that teacher unbiased. Construct the target bridge explicitly.

Assume measured UMI counts satisfy Y_g|Lambda,H ~ Poisson(Lambda_g), with Lambda an observed-capture intensity (not absolute molecules). On fitting supports split A_g|Y_g ~ Binomial(Y_g,r), B=Y-A. Conditional on Lambda, A and B are independent with means r*Lambda and (1-r)*Lambda. A teacher T(H,A,M,C) trained by squared loss to B/(1-r) has population optimum

$$T^*(H,A)=E[\Lambda\mid H,A],\quad E[T^*\mid H]=E[\Lambda\mid H]=E[Y\mid H].$$

The identity holds coordinatewise with multigene Lambda; it does not require gene independence marginally. Student fitting to T* therefore has the correct H-conditional mean target, while teacher input can use cross-gene signal to reduce target sampling noise. This establishes a target identity, not superiority to direct supervision: Bayes risk for the same H is unchanged, and imperfect teachers can introduce bias.

Training construction: within the outer fitting patients, fit the count-split teacher on other fitting-patient folds, form teacher targets for excluded fitting patients using only their A counts, and train the adaptable image student on those targets plus direct native counts. Repeat a fixed declared split policy rather than reuse one lucky split; charge every teacher fit. Teacher cross-fitting protects against in-sample memorization; four fitting patients may make it data-inefficient. Deploy only the image mean student. Save image state, panel/geometry/transforms and split/teacher provenance; no RNA input or teacher needed for query.

The source of molecule splitting is Molecular Cross-Validation; inspected official code accepts raw UMI counts, binomial partitions, scaling and an optional finite-population overlap correction. We read its README and selected code, not its inaccessible full paper, and claim no published gain. [Official source](https://github.com/scottgigante/molecular-cross-validation/blob/f757d491b8f1548304f3048a28bae666ea7e8b90/src/molecular_cross_validation/util.py#L108).

Losing regime/repair: non-UMI/non-Poisson capture; unknown finite-population fraction; extremely sparse A; teacher domain shift. For generic Y, Cov(A,B|H)=r(1-r){Var(Y|H)-E[Y|H]}, so unconditional independence must not be claimed. A Gamma-Poisson intensity model retains conditional independence given the sampled Lambda; overdispersion belongs to Lambda variability. A teacher can then learn unpredictable intensity, but the student still averages it conditionally on H. Finite-population overlap correction needs an acquisition fraction we do not know and must not invent. Retain direct supervision and treat C as a specific observation-law alternative, distinct from earlier generic soft teaching; do not launch it merely because the algebra is available.

## 6. Mechanism comparisons and the next intellectual slice

| Change | Actual computational object | Strong fair comparator | What would constitute a useful difference | Main losing regime |
|---|---|---|---|---|
| I-JEPA-derived image prediction | Positioned conditional image representation before molecular head | Same adaptable encoder with matched image-only SSL/direct count training | Molecularly useful retained image distinctions at lower paired-data requirement | Predictable texture unrelated to expression |
| A / privileged feature learning | Upstream image statistic under H-H, H-RNA and native mean supervision | Direct adapted token mean; two-branch H-RNA with same supervision | RNA changes image features without erasing image-only predictors | Noisy/source-confounded teacher or conflicting invariance |
| B / conditional latent law | H-conditioned distribution and integrated observation mean | Direct adapted mean and A at charged total cost | Necessary conditional ambiguity/coupling supports a useful task | Density learning/MC cost without mean benefit |
| C / count-split teacher | Conditional unbiased denoising target under explicit capture law | Direct raw counts; matched teacher with permuted/independent count pairing | Less noisy molecular supervision changes learned H representation | Wrong observation law or teacher generalization failure |

The next owned-source slice should first resolve whether an RNA-guided target changes the upstream image information retained at the native support and whether its conditional mean remains correct. Derive one small analytical counterexample for alignment suppressing image-only signal, and one nonlinear decoder integration counterexample if B remains necessary. Then root can iterate the chosen training/observation mechanism and its repairs. No scientific run, architecture freeze or final mainline is selected by this reading packet.

Read-depth boundary: complete original method derivations were read for I-JEPA section 3 and TriDeNT sections 2.1-2.6, and MultiVI's generative/inference/training Methods. Results/tables listed above and exact official code paths were read selectively. Not a complete-paper/supplement/codebase audit, benchmark reproduction, exhaustive search, novelty finding or measured VirtualST gain. Sources are original papers/author code only; existing literature indexes were queried first. All old outcomes remain unchanged.

Status: COMPLETE_STOPPED. No further writes/imports/processes are pending in this helper scope.
