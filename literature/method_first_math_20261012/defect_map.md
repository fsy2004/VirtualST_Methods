# Method-first defect reconstruction

2026-10-12, D155 / PLAN5.30. Task-defect package; source reading and symbolic reasoning only. Root owns integration/core/Git. Requested gpt-6.1-sol/ultra, no fallback, runtime unattested. The full mandate and current PLAN were separately read before operative rules/state/D155/protocol/live Git. No new algorithm is selected here.

## Recommendation

Prioritize **gene-specific spatial response that transfers to genes and patients excluded from fitting**, at a declared native measured support. The clearest author evidence distinguishes transferable gene abundance from transferable spatial variation; useful spatial effects do exist, but are selective. Construct the response of the deployed predictor itself, with a count/support observation contract, instead of treating another alignment representation or an auxiliary difference head as the final capability. The preferred question is whether a learned, context-dependent response geometry can preserve informative changes that existing static-prior, profile-bank and fixed-program treatments suppress or fail to transport. Suppression is an explanatory hypothesis; selective spatial-transfer deficit is the documented observation.

This is a constructive learning problem, not a conclusion that molecular priors or H&E are useless. DeepSpot-M already uses morphology-conditioned gene queries; COAST already benefits from differential supervision. They are foundations and stringent controls. A centered loss, tied heads, NB replacement or a renamed operator alone would leave the central method difference unresolved. A substantial improvement can use established mathematics if its task-specific response behavior differs and proves useful.

## Priority and evidence boundary

| Priority | Concrete problem | Direct documented evidence | Exact modifiable object | Strong treatment already present | Remaining causal uncertainty |
|---|---|---|---|---|---|
| 1 | Unseen-gene spatial response transfers less broadly than gene abundance | Gene-prior audit separates errors in held-out individuals/genes; GeneQuery reports weak all-gene and cross-tissue PCC | Gene-to-response mapping, spatial-response training law, and agreement of trained response with deployed predictor | DeepSpot-M cross-attention/router; COAST; query+same-feature direct regression; random/constant/mean-only controls | Static priors do not universally fail; loss/representation/noise/sample size can each explain deficits |
| 2 | Transferred whole-profile reference geometry restricts admissible responses | FOCST/HyCLoST use training-profile averages; program-space diffusion has a fixed basis and a large prediction-oracle gap; STP-Bench reports negative transfer under pooling | Context-dependent multigene response space, rather than fixed bank/cone or global coexpression geometry | Soft contrastive positives, Lorentz retrieval, mixture priors, fine-grained gene query | Range restriction is exact; its causal contribution to benchmark error is unmeasured |
| 3 | Native fine-support response is mixed with transformed/smoothed targets and quality selection | DeepSpot-M primary reference is RNA-PCA smoothed; sCellST mean-score MIL and weak Xenium agreement; Pixel2Gene filters low UMI units and trains fine MSE | One additive native count object, support integration, exposure/panel observation law and response on that same object | sCellST NB; XFuse/MorphoFM support-count models; Pixel2Gene direct fine prediction; MINT matched fine/coarse supervision | Raw-count loss may emphasize measurement noise; field integration alone cannot recover unobserved detail |

The priority is useful correctness/transfer. Cost and effective resolution can become secondary consequences only if the chosen native response remains accurate. No arbitrary percentage improvement or old contrast gate is inherited.

## 1. Spatial-response transfer is the best-supported starting defect

### Author evidence and counterevidence

The [Chen/Hicks gene-prior audit, v2](https://www.biorxiv.org/content/10.64898/2026.09.15.751768v2.full) directly separates abundance and spatial recovery in four author cohorts with individuals and genes excluded from fitting. Decima/scGPT mean errors account for over 91% of their MSE gains; spatial gains concentrate in high-training-variance subsets. Its reconstructed GeneQuery description benefit is inconsistent against random/constant controls. DeepSpot-M correct scGPT vectors improve spatial PCC, while some centered-MSE comparisons worsen. These results support selective response transfer, not a universal prior failure. Importantly, the audit decoder already trains with MSE plus 0.15 times one minus gene-wise PCC: adding correlation alone is not a sufficient answer. Current normal full-page access failed403; this package read selected indexed Results1.3/1.5/1.6, Discussion and Methods3.1/3.3, not the complete manuscript or figures. The released DeepSpot-M intervention targets were exposed upstream; it is not an unseen-gene replication of that checkpoint.

[GeneQuery v1](https://arxiv.org/abs/2411.18391) already estimates a function of image and gene query, Eq2, using image/gene encoders and Transformer fusion. Tables2-4 report all-gene PCC .054/.051 in liver, .159/.174 in HER2+, .061/.068 in HBD; cross-tissue average .038 and cross-breast-source .069. Table3 HER2 unseen-gene all-PCC .051/.057/.049 at20/40/60% seen genes is nonmonotone. Thus flexibility to query genes is not equivalent to transferable spatial pattern. Its native ResNet50, slide-based splits, globally constructed panel and transformed targets leave substantial competing explanations. Its formal BIBM2025 body was not reread, and the old implementation is not the strongest modern gene-query ceiling.

[DeepSpot-M v1](https://www.medrxiv.org/content/10.64898/2026.06.19.26356060v1.full), Methods4.4-4.6, is already substantially more than a static descriptor lookup:

\[
q_{ig,0}^{(m)}=a_m(z_g^{(m)})+e_m,\qquad
q_{ig,L}^{(m)}=\operatorname{CrossAttentionDecoder}(q_{ig,0}^{(m)},K_i),
\]
\[
\widehat y_{ig}=q_{ig,L}^{(m)\top}w_g^{(m)}+b_g^{(m)},\qquad
(w_g^{(m)},b_g^{(m)})=h_m(z_g^{(m)}).
\]

The final gene representation is morphology-conditioned. Claiming that all existing gene-query methods merely assign a fixed spatial pattern would misread this strongest treatment. Its measured-gene mask and modality missingness treatment also already exist. The unresolved question concerns what response is learned and transported, not whether cross-attention can express it in principle.

### Mathematical limitation that can actually be changed

For one gene and a finite tissue set, write the true and predicted values as their respective means plus centered components. Then, exactly,

\[
\frac1n\sum_i(\widehat y_{ig}-y_{ig})^2
=(\overline{\widehat y}_g-\bar y_g)^2
+\frac1n\sum_i[(\widehat y_{ig}-\overline{\widehat y}_g)-(y_{ig}-\bar y_g)]^2.
\]

This is an evaluation identity, not proof that MSE always fails. It shows why a better abundance map can yield a large overall gain with little changed spatial response. Complete uniform pair squared error is proportional to centered squared error; deriving that identity or adding this loss does not create a new mathematical object. Nonuniform supports/noise and gene-context response generalization are the additional problem, not merely another coefficient.

[COAST](https://papers.miccai.org/miccai-2026/0178-Paper5249.html), p5 Eq3, is a compulsory differential-learning control:

\[
\widehat y_t=W_{\rm reg}f_t+b_{\rm reg},\quad
\widehat\Delta_{tk}=W_{\rm diff}(f_t-f_k)+b_{\rm diff},\quad
L=L_{\rm reg}+w_{\rm diff}L_{\rm diff}.
\]

Its supervised differential head need not equal the deployed absolute predictor's difference, which is \(W_{\rm reg}(f_t-f_k)\), unless the heads are constrained appropriately. Its p7 Table2 reports PCC .4262 at differential weight1 versus .3785 at0; .5 and2 perform worse than1. These are positive author evidence for response supervision, not a defect experiment on head consistency. A linear feature-difference head is integrable within a fixed feature episode when its bias is zero; blanket claims of nonintegrability would be wrong. The contextual representation can change across target episodes, so cross-episode coherence must be specified explicitly. Tying heads is the simplest direct correction and must remain a control.

### Constructive room

The changed object could be a **gene-indexed response operator on a single deployed rate/field**, whose training responses and prediction responses are the same quantities. It should learn how a gene's expression changes across image-supported contexts, not merely use descriptor similarity as a proxy for similar response. Static biological descriptors remain useful input priors; their response geometry is learned from paired training observations under explicit noise/panel/support masks. Spatial response must remain gene-conditioned at deployment for unseen genes.

An analytic example clarifies the intended distinction. Let image-supported scalar context be \(x\), and two genes have rates \(\lambda_\pm(x)=\exp(b\pm ax)\). They have identical baseline at0 and may have similar mean abundance under symmetric context, while their log responses have opposite signs. A prior that groups them only by baseline/profile similarity does not supply this sign. A flexible gene-query decoder can learn it; there is no impossibility theorem for static inputs. The proposed gain must concern reliable learning/transfer of this sign and scale under limited paired supervision. If the descriptors and all legal training information provide no way to distinguish the genes' responses, the method must not invent that information.

## 2. Reference/profile geometry is a concrete restriction, but not a proven universal cause

[FOCST](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1014762), p6 Eq2-3, already softens contrastive targets using both image and RNA similarities to avoid false negatives. Its p8 Eq8-11 introduces library-scaled ZINB/RMSE auxiliaries. At deployment those decoders are unused: it interpolates training-profile neighbors. [HyCLoST](https://papers.miccai.org/miccai-2026/0480-Paper3824.html), p3-4, instead aligns whole-profile Geneformer and UNI2-h embeddings in Lorentz geometry and averages retrieved training expression profiles. The two methods show that global semantic geometry, soft alignment and probabilistic auxiliary losses are occupied treatments.

For nonnegative normalized retrieval weights,

\[
\widehat y(H)=\sum_{j\in\mathcal B}a_j(H)y_j,
\quad a_j\ge0,\quad\sum_j a_j=1,
\]

the output lies in the bank's convex hull. A linear functional \(c^\top\widehat y\) cannot exceed the minimum/maximum bank values. This exact statement applies to an actual average, including HyCLoST; FOCST's text calls its weights interpolation, but the sign/normalization requires code audit before assigning the convex-hull theorem to that implementation. Even unrestricted linear coefficients remain in the bank span. A missing response direction outside that span cannot appear by changing only retrieval distance. A finite bank may nevertheless cover all useful responses; this is a conditional flaw, not automatic evidence of harm.

[Program-space diffusion](https://arxiv.org/abs/2608.14330), p3-4 Eq3-5, predicts nonnegative activations \(h\) and reconstructs through fixed training-fold \(W_*\): \(\widehat y=hW_*\). Its attainable responses lie in a fixed cone/span. However p7 Table1 at2000 genes reports all-PCC .054 versus NNLS oracle .184 in the same Pearson-residual space. The large oracle-predictor gap warns that image-to-activation learning, not fixed-basis restriction alone, is the demonstrated dominant open issue. Log-STEM .209 versus Pearson-STEM .048 also shows that changing the target transform can dominate comparisons. The authors explicitly avoid a universally optimal-rank claim. This is an eligible cost foundation; diffusion is not mathematically required for low-rank point prediction.

[STP-Bench](https://arxiv.org/abs/2609.05956), p17-18, reports cross-tissue PCC gaps about−.20 to−.35 and predominantly negative transfer when BRCA training is pooled with LUAD/PRAD for a fixed30-gene external breast test; the pattern recurs across PFMs. This is concrete source evidence that more heterogeneous paired data can harm the existing learning contract. Organ biology, count scale, panel/preprocessing, sample balance and representation geometry are competing explanations. It does not prove that removing a fixed prior, routing by tissue or learning invariant features is the correct repair.

Constructive room is a **context-dependent response space** that preserves response directions supported by paired data while retaining descriptor-based gene sharing. A nonseparable gene-context kernel or adaptive operator is plausible. It must beat simple same-feature low-rank/direct query, same-bank retrieval, known context-gated priors and matched mixture models. Adding a residual head to a low-rank model is also a legitimate simple treatment. A kernel/operator label, a mixture module or removal of a rank restriction is not itself a major contribution.

## 3. Observation/support structure can refine the same response problem

DeepSpot-M p18-19 trains masked logCP10k MSE using raw plus self-distilled targets, and its primary gene PCC uses k5 neighbors in an RNA-PCA latent space. This is not necessarily Euclidean spatial smoothing. Raw-reference sensitivity is reported in separate Extended Data17/18, unread here. Smoothed-reference performance cannot establish native count accuracy, and raw measured counts are also noisy; the appropriate estimand must be declared rather than treating one representation as unconditional truth.

[sCellST](https://www.nature.com/articles/s41467-025-67965-1), original Methods MIL/loss, averages positive cell scores to predict library-normalized/logged, robust-scaled spot scores. Its alternative raw-count NB uses observed-library scaling; the authors found no simulated NB advantage and retained MSE. Fig6 reports median PCC .06-.15 on nine Xenium breast slides, with stain/platform/segmentation cautions. This documents modest measured cell agreement; it does not isolate the mean-MIL assumption as its cause, and the artificial simulation deliberately destroys within-type morphology-expression links.

[Pixel2Gene](https://www.biorxiv.org/content/10.64898/2026.02.21.707168v1), original Methods and Discussion, aggregates molecule coordinates to native8um bins, trains fine MSE on hierarchical features, and excludes bottom30% UMI units within morphology clusters. It acknowledges unavailable molecular truth in unprofiled regions and dependence on representative training data. Selection on counts can alter the target conditional distribution, but no unbiased missingness correction is identified by morphology alone. This is a possible low-capture/selection flaw with mathematical room, not proof that all retained zeros are uninformative or excluded bins are biological low expression.

An additive latent RNA/count-intensity measure can define all requested supports by \(M_g(A)=\int_A\lambda_g(u)\,du\). For disjoint supports, \(M_g(A\cup B)=M_g(A)+M_g(B)\). In contrast, averaging individually logged/normalized scores does not in general reproduce normalization/logging after summing counts. This is an exact noncommutation fact, not an error in a method explicitly targeting surrogate scores. Native support consistency matters only if count/support behavior is the requested capability.

D154's inspected XFuse/MorphoFM support-count controls and MINT fine/coarse supervision already occupy field integration, library scaling and NB. They were not freshly reread in this package; use their original source records for exact implementations. The next method needs a changed multigene/support stochastic response or learning law beyond those controls. A denser output, independent NB marginals or a conditional-Poisson allocation alone does not demonstrate finer molecular resolution or a substantial new method. Conversely these conventional foundations do not veto an effective task correction.

## Mathematical inspirations and constructive difference

[Gradient-based kernel dimension reduction](https://arxiv.org/abs/1109.0455), Fukumizu/Lengv1, actual Methods2.1-2.3 p3-7, learns response-relevant directions using gradients of a conditional RKHS law. Its Eq7 forms

\[
\widehat M(x)=\nabla k_X(x)^\top(G_X+n\epsilon I)^{-1}G_Y(G_X+n\epsilon I)^{-1}\nabla k_X(x),
\]

then averages these matrices. This uses gradient products rather than an average signed derivative; the latter can cancel by symmetry. Inspiration: gene similarity should reflect **local signed response behavior across image contexts**, with a gradient-Gram or analogous response-signature geometry, rather than similarity of global abundance vectors alone. Its density/differentiability/kernel-range/i.i.d. assumptions and linear effective-subspace objective do not automatically hold for dependent spots, few patients, changing assay panels or noisy count fields. A raw embedding derivative is not a biological intervention. No transferred theorem or source-invariance guarantee is claimed.

[Conditional mean embeddings as regressors](https://www.gatsby.ucl.ac.uk/~gretton/papers/GruLevBalPatetal12.pdf), Grünewälder etal2012, p2-4 Eq3/9-12, expresses the conditional distribution embedding as vector-valued regularized regression:

\[
\widehat\mu=\arg\min_{\mu\in\mathcal H_\Gamma}
\sum_i\|L(y_i,\cdot)-\mu(x_i)\|_{\mathcal H_L}^2+\lambda\|\mu\|_{\mathcal H_\Gamma}^2.
\]

This supplies a transparent direct operator baseline and an assumption vocabulary. The direct construction is known kernel regression, not a new method merely because outputs are called functions. A task-specific change would need response/noise/support/heterogeneous-gene structure that changes useful inference beyond this baseline. The borrowed i.i.d. rate cannot count spots as independent patients or certify unseen-source transfer.

For root construction, a coherent candidate should combine only parts serving the same problem: an additive nonnegative native-support predictor; separate learnable abundance and image-supported response; a gene-context response geometry tied exactly to its deployed predictions; and a proper observed-data objective whose response supervision is not an unrelated auxiliary head. These are design obligations/opportunities, not a completed algorithm or evidence that this combination wins. Root and the two mathematical owners determine the precise nontrivial construction and strongest direct control.

## Minimum error check, without opening a validation campaign

1. Symbolically verify abundance-shift cancellation, response-head/deployed-prediction agreement, support additivity, and count/panel exposure behavior for the actual proposed equations. Uniform-pair centering and standard conditional allocation remain explicit direct controls.
2. Use the opposite-response example above and a missing-bank-direction example to show what changes; include a no-image-information case where the method must fail. This is analytical reasoning, not a new simulation result.
3. When scientific execution is separately released, a small public paired source with patient and gene holdout can test whether same-encoder DeepSpot-M-style/query+COAST, tied-head/centered, count-query and mean-only/random-prior controls leave the proposed native response error. No new dataset audit, benchmark suite, calibration campaign or final-confirmation procedure is commissioned here.
4. Narrow or reconstruct if useful response gain is reproduced by the simple controls, disappears outside high-variance selected genes, depends on smoother truth or extra labels, or increases native absolute error. No source-only mathematics proves biological state recovery.

## Claims rejected at this stage

- Image/RNA embeddings are semantically mismatched is a plausible mechanism; FOCST already treats false negatives, and HyCLoST treats hierarchy. It is not a demonstrated universal defect requiring another alignment loss.
- Static gene vectors cannot represent spatial patterns is false for flexible image-conditioned decoders. The evidence concerns selective useful transfer, not representational impossibility.
- Model output resembles composition, therefore within-type cell state is wrong is unsupported. STP-Bench's cell2location comparison uses an RNA-derived proxy; composition fidelity neither proves nor refutes state accuracy.
- Representation collapse caused the performance loss is unproved without actual rank/information/response evidence. A bank/cone restriction is exact and more precise than a generic collapse label.
- Low-count marker PCC proves molecular invisibility overstates the evidence. STP-Bench p9-10 finds markers perform much better with higher-count Xenium; detection and target noise are important competing explanations.
- Incomplete spatial support makes all H&E inference impossible is wrong. It limits direct measurement and identification; public fine paired supervision can train a useful conditional predictor. Unprofiled-region correctness remains unmeasured.
- More evaluation can replace a changed method, or prior publication disqualifies improvement, are both rejected. The immediate deliverable is a concrete better mathematical object and algorithm; prospective useful advantage remains separate evidence.

## Actual scope and provenance

Six web search queries; normal full opens for gene-prior audit and HisCMCL failed403/inaccessible redirect. Nine cached original VirtualST sources were selected-reread, plus one existing gene-prior lineage in accessible indexed sections. Two new legitimate primary PDFs total693,311B, both under20MiB; gKDR352,404B and CME340,907B. Three new selected mathematical lineages include one abstract-only KDR2004 lead; no broad/full-review claim. New math Eq7/Eq9 were visually checked. Cached payload hashes match their D154 records. No new full-core read is claimed. See defect_sources.jsonl and defect_search_log.json; payloads/extracts remain ignored under work/. No scientific implementation, arrays, numerical fit/test/simulation, dataset download, server, install, public content, contact, automation or Git mutation occurred in this package.
