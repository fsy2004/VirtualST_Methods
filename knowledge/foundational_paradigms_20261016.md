# Four foundational paradigms: executable scientific operations for VirtualST

2026-10-16. Owner: foundations reading agent. Requested model: gpt-6.1-sol/ultra/no fallback; independent runtime identity is not exposed. This is primary-source mechanism reading and mathematical construction, not a reproduction, benchmark, scientific result, or final mainline selection. English retrieval record; the conversation remains Chinese.

## Scope, evidence, and acquisition truth

The live mandate, PLAN5.67, STATE/D169, research principles, project-local memory, original CellOracle record, and ignored path/title inventory were inspected first. The inventory contained three selected CellOracle Python files and its license at `work/skill_model_reset_20261014/research/`; the cached 3,038-byte `celloracle.html` is a denial shell, not full text. No corresponding original CSOmap, scTenifoldKnk, or Geneformer article was found in that inventory. Existing Geneformer mentions concern other VirtualST methods and do not establish a Geneformer primary read.

The actual source/read ledger is `literature/paradigm_learning_20261016/foundations_sources.jsonl`. Downloaded primary material and header-before-GET records are ignored under `work/paradigm_learning_20261016/foundations/`. Eight search queries were used, including a consequential CSOmap correction check; direct DOI/PMC/code metadata requests are recorded separately. Only primary papers, official author code, and their official repositories supply claims here. Failed publisher/PMC shells and unsuccessful author-PDF requests remain access failures. No weights, datasets, installs, server jobs, real expression arrays, or model execution were used.

The three successful full-text XML files are CellOracle 325,423 bytes, CSOmap 179,883 bytes, and scTenifoldKnk 256,881 bytes. Successful original supplements are CellOracle 9,248,279 bytes/52 PDF pages, scTenifoldKnk 1,682,192 bytes/18 pages, and Geneformer 490,421 bytes/12 pages. Main Geneformer Methods were read through the publicly accessible NIH author-manuscript rendering; direct local XML/PDF attempts failed and are not called acquired main text. The supplement and current official code were acquired successfully. Hashes, precise versions, and per-file reads are in the ledger. All four strict whole-paper/all-supplement/all-code complete-read flags are false. The computational main Methods have been read to the depths stated below.

The central lesson is a change of executable object: a static molecular table becomes a context-dependent perturbation operator, a molecular interaction model becomes a self-assembling spatial model, a deletion becomes a network-geometric response profile, or a transcriptome becomes transferable contextual gene representations. None of these examples proves that another attention block, graph penalty, or larger predictor is a substantial VirtualST improvement. Equally, their use of established regression, t-SNE, spectral embedding, and transformers shows that a new theorem or entirely new model family is not a prerequisite for useful methodological innovation.

## 1. CellOracle: make an inferred network executable

### Identity and actual reading

Kamimoto et al., *Dissecting cell identity via network inference and in silico gene perturbation*, **Nature 614, 742–751 (2023)**, published 8 February 2023, [DOI10.1038/s41586-022-05688-9](https://www.nature.com/articles/s41586-022-05688-9), [PMC9946838](https://pmc.ncbi.nlm.nih.gov/articles/PMC9946838/). The primary XML states CC BY4.0, with third-party exclusions. Original computational Methods sections `Sec10`–`Sec32` through the Markov-simulation section were read, including base GRN, preprocessing, regression, propagation, transition projection, pseudotime score, benchmarking design, clipping, iteration sensitivity, dimension reduction, and mismatched priors. Dataset-specific downstream analyses and wet-lab Methods were not completely read. Main method/scope and Discussion were read. Supplement PDF pages2–10 were read as extracted text/captions, covering FigsS1–S6; their plotted panels were not independently visually audited. The previously acquired official `oracle_GRN.py` was read in full; the other two cached files retain their earlier selected-read status.

The implementation pin is `morris-lab/CellOracle@7948870a3b70f7d228e54734e1fa9ed3291fc23b` (2026-04-30). This is a later source snapshot, not a claim of byte identity to the publication release. Its cached license restricts use to non-commercial academic purposes and is not ordinary unrestricted Apache2.0.

### Original operation

1. Construct a directed candidate TF-to-target support from motifs in promoters/enhancers. Accessible peaks and Cicero co-accessibility can make this tissue-specific; promoter priors provide a fallback. The prior defines possible regulatory direction and reduces the regression search space.
2. Within expression clusters fit target-wise regularized linear models

   \[
   x_j=\sum_{i\in\mathcal R_j}b_{ij}x_i+c_j+\epsilon_j,
   \qquad b_{jj}=0.
   \]

   Bayesian ridge or bagged ridge supplies coefficient variability for edge filtering. These are fitted conditional associations restricted by regulatory support; motif support does not by itself establish a true intervention graph.
3. A requested TF change sets a sparse expression shift \(\delta^{(0)}\). Propagate a row-vector shift through the cluster-specific matrix, reset the externally changed coordinates after every step, and clip reconstructed negative expression:

   \[
   \widetilde\delta^{(t+1)}=\delta^{(t)}B_c,
   \quad \widetilde\delta^{(t+1)}_{\mathcal I}=\delta^{(0)}_{\mathcal I},
   \quad \delta^{(t+1)}=[x+\widetilde\delta^{(t+1)}]_+-x.
   \]

   The default is three finite iterations. This is not an equilibrium estimator with a general convergence guarantee. The paper explicitly studies a case with growing expression-shift norm even when its projected direction stays similar. Individual small coefficients do not ensure a matrix spectral radius below one.
4. Project the shift onto observed nearby states:

   \[
   P_{ij}\propto\exp\{\operatorname{corr}(x_j-x_i,\delta_i)/T\},
   \quad v_i=\sum_{j\in N(i)}P_{ij}(z_j-z_i),
   \]

   with the article default temperature0.05 and200 neighbors. A pseudotime-gradient inner product summarizes concordance with natural differentiation. The intended final product is a cell-identity direction on the observed trajectory, not accurate absolute knockout counts.

### Training/deployment information and useful capability

Fitting uses unperturbed RNA, cluster identity, and a motif/accessibility/promoter regulatory prior. Simulation uses the observed RNA state, its context GRN, the specified perturbation, and observed neighboring expression/embedding states. Neither phase is H&E-only. KNN imputation is also part of the original transition workflow.

The useful change is an interpretable, context-dependent operation on a fitted molecular system: regulators with similar expression can have different network consequences; weakly expressed factors can influence many downstream genes. It connects a directed network to a predicted state direction without requiring a paired knockout sample for every request. The authors validated selected biological predictions experimentally. Here those are author-source findings, not independently reproduced evidence. The stated restrictions matter: absent cell states cannot be analyzed through the observed trajectory; missing motifs, sparse TF detection, wrong priors, and unmodeled proliferation can prevent or distort responses.

### Precise transfer and one bold construction

**Transferable mechanism:** learn a sparse molecular operator with an external structural support, then use it as part of the estimator's generation/inference rule. A GRN annotation appended after a generic predictor does not transfer that mechanism.

**Proposal C1 — morphology-conditioned regulatory completion.** Replace independent gene prediction by a generative molecular field whose exogenous drive is predicted from histology. For cell/spot node \(r\), let \(u_\theta(H_r,H_{N(r)})\) predict the external drive and \(B_{c(r)}\) be a learned, prior-supported gene operator. One concrete complete model uses log intensities:

\[
\eta_r=b+u_\theta(H_r,H_{N(r)})+B_{c(r)}^\top\eta_r,
\quad \mu_{rg}=e^{\eta_{rg}},\qquad \|B_c\|_2<1.
\]

This is an explicit task modification: the original linear expression-shift model becomes a generative equation in log count intensity, its intercept/exogenous drive is modeled, and contractivity is imposed rather than inferred from three-step behavior. Fit the graph/drive/count parameters jointly or through a declared RNA-only graph stage followed by paired H&E/count learning. Masked native-count likelihood is the primary fitting criterion; graph supports and preprocessing are fit-only or external frozen inputs. For mixed spots, predict node intensities and apply the measured spot-support aggregation when trustworthy segmentation/support is available; otherwise keep nodes at measured-spot scale and make no cell-resolution claim.

At deployment infer context/gates and drive from H&E, solve the molecular system, and query any gene represented by the fitted operator. Repeated gene/program queries reuse the same molecular field. Edge/drive edits are **model sensitivity operations**; they are not identified biological knockout effects. This changes the decoder's mathematical object and parameter sharing across genes; it should be contrasted with a full-image native-count direct decoder and with an identically supported static linear graph decoder. The first essential unknown is whether external gene coupling improves count prediction/data efficiency beyond a matched flexible image decoder. A graph can propagate mistakes or impose an irrelevant tissue prior.

## 2. CSOmap: molecular affinity plus competition generates spatial organization

### Identity, correction, and actual reading

Ren et al., *Reconstruction of cell spatial organization from single-cell RNA sequencing data based on ligand-receptor mediated self-assembly*, **Cell Research 30, 763–778 (2020)**, published15 June2020, [DOI10.1038/s41422-020-0353-2](https://www.nature.com/articles/s41422-020-0353-2), [PMC7608415](https://pmc.ncbi.nlm.nih.gov/articles/PMC7608415/). The acquired XML is PMC article version2, with a forward correction link; its text states CC BY4.0. All nine main Material-and-methods subsections, the method overview and Discussion were read. No original supplementary PDF was acquired/read for CSOmap. The official Matlab `preprocess.m`, `reconstruct_3d.m`, and `myoptimize.m` were read in full at `zhongguojie1998/CSOmap@a79ae5429e858187448f3f9ab4a9afe893f3f8ce`; all plotting/statistical code was not read. The official repository README identifies Matlab as the paper-used implementation. No permissive license for its scientific core was established; this is source reading, not copied implementation.

The [2021 Author Corrections](https://www.nature.com/articles/s41422-021-00550-5), DOI10.1038/s41422-021-00550-5, were read in the official publisher text. Duplicated mouse ligand–receptor pairs changed Fig2b and Supplementary FigsS1–S3, as well as reported statistics. The original organ-separation claim15/16 becomes14/16. This reading uses the mechanism, not old numerical performance claims; database pair identity must be deduplicated before interpreting weights. The correction's supplement panels were not read. Its failed Europe PMC XML request is retained as a failure, not correction full-text acquisition.

### Original operation

The assumptions are: expression approximates ligand/receptor abundance; affinity approximately sums products of ligand/receptor abundance; high-affinity cells tend to become neighbors; finite space forces competition. A chemical mass-action argument is simplified to a bilinear score:

\[
A_{ij}=\sum_{(\ell,r)\in\mathcal L}w_{\ell r}
(x_{i\ell}x_{jr}+x_{ir}x_{j\ell}),\quad i\ne j.
\]

The default weights are one because most biochemical affinities are unknown. Input is non-log TPM. Noise reduction retains top50 affinities per cell. After symmetrization/normalization, \(P_{ij}=A_{ij}/\sum_{u\ne v}A_{uv}\). Optimize pseudo-coordinates \(z_i\in\mathbb R^3\) so

\[
Q_{ij}(Z)=\frac{(1+\|z_i-z_j\|^2)^{-1}}
{\sum_{u\ne v}(1+\|z_u-z_v\|^2)^{-1}},
\quad \min_Z\operatorname{KL}(P\|Q(Z)),
\]

with minimum distance and bounded-space constraints in article Eq5–10. The global normalizer couples pairs: increasing one effective contact changes the competition for other contacts. This is more specific than generic graph smoothing or bringing all high-affinity pairs together independently.

The Matlab implementation uses the familiar t-SNE gradient \(4(\operatorname{diag}(L\mathbf1)-L)Z\), with \(L=(P-Q)\odot(1+D^2)^{-1}\). It rewrites attractive close-pair terms when squared distance is≤0.01 and rescales excessive coordinate ranges periodically. Thus its numerical handling is a gradient heuristic and periodic rescaling, not an exact solution/projection of the stated constrained program. Its1000-iteration output has random initialization and no global-optimum certificate. The source also contains different large-cell-number branches/downsampling; no scaling claims were independently measured here.

Gene edits change expression or ligand/receptor information and rerun self-assembly; cell edits add/remove cells. Since pseudo-coordinate frames are arbitrary, comparisons use resulting interaction graphs rather than literal coordinate displacements. This restriction is crucial even before transferring the method.

### Training/deployment information and useful capability

This is largely per-dataset inference rather than a pretrained supervised predictor. Required input includes observed single-cell RNA and known LR pairs; labels support downstream summaries. No original tissue template or measured coordinates are required by the core forward reconstruction. Its capability is a de novo **hypothesis-generating spatial organization model**, including nonlinear changes after gene/cell manipulations. It does not establish exact anatomical registration or prove that observed molecular affinity caused the recovered anatomy. The Discussion names missing interactions, missing affinity constants, transcript/protein mismatch, dropout, environmental/developmental history, and physical/chemical factors as limits.

### Precise transfer and one bold construction

**Transferable mechanism:** connect molecular states and tissue geometry by an explicit, competitive forward map; exploit the observed H&E geometry when solving the reverse problem. Replacing image neighbors by LR scores computed from target RNA would violate the intended deployment contract.

**Proposal C2 — inverse self-assembly molecular field.** H&E already supplies an observed spatial scene. Segment nuclei or use measured-spot positions to define a declared physical contact/proximity distribution \(C_H\), image morphology anchors \(f_\theta(H)\), and latent molecular log intensities \(\eta\). Define \(P_{ij}(\eta)\) by a nonnegative LR bilinear map from a gene-program decoder and global normalization. Infer the field using

\[
\widehat\eta(H)=\arg\min_\eta
\frac12\|\eta-f_\theta(H)\|_{M_\theta(H)}^2
 -\lambda\sum_{i\ne j}C_{H,ij}\log P_{ij}(\eta)
 +\mathcal R_\theta(\eta).
\]

Training minimizes native-count likelihood of measured support aggregates of \(e^{\widehat\eta(H)}\), and learns image anchors/compatibility parameters using fitting patients only. Deployment uses H&E and frozen priors exclusively, and solves the same inverse scene problem without any RNA likelihood term from the target. The count predictor is the solved joint tissue field, so neighboring molecular estimates are coupled through competition rather than a local averaging layer. A gene query also reports which spatial compatibility relations constrain it; edits remain model sensitivity.

This is an inverse problem with serious nonidentifiability. Globally normalized LR affinity loses global expression scale; several molecular profiles can generate identical contacts; expression and protein activity differ; secreted factors need distance-dependent kernels rather than universal membrane contact. Image anchors and count supervision must determine the remaining modes, and uncertainty should retain ambiguous modes. Native count calibration must come from fitting-only supervision/image-derived covariates, never target RNA totals. The geometry likelihood requires a learned reliability/strength with a zero-coupling escape; morphology can be shaped by many mechanisms unrelated to the chosen LR model. These are mathematical design requirements, not post hoc excuses or an evidence claim that inverse LR reconstruction works.

## 3. scTenifoldKnk: deletion creates a gene-function response geometry

### Identity and actual reading

Osorio et al., *scTenifoldKnk: An efficient virtual knockout tool for gene function predictions via single-cell gene regulatory network perturbation*, **Patterns3(3),100434 (2022)**, [DOI10.1016/j.patter.2022.100434](https://doi.org/10.1016/j.patter.2022.100434), [PMC9058914](https://pmc.ncbi.nlm.nih.gov/articles/PMC9058914/). The full Experimental-procedures section and Discussion were read in original XML; Results were selected, not completely read. The article is CC BY-NC-ND4.0. Supplement DocumentS1 PDF pages12–18 were read as extracted figure captions covering degree dependence, specificity, replicate/subsampling stability, DE comparison, and perturbation-profile geometry; their charts/tables were not visually audited and no numerical results were independently reproduced. PDF pages3–11 gene-list tables were not read in full.

Original-era official `scTenifoldKnk.R` was read in full at `cailab-tamu/scTenifoldKnk@a15ea4806b0b9bc2a250bc6364c4ff9d39417e29` (2022-08-02). Its actual manifold routine was read in full at `cailab-tamu/scTenifoldNet@de53dc2b2f35a71f19da5cc67794b47dd8fe2c1f` (2022-08-02). These are dated source snapshots, not a formally verified publication-release bundle. Current official scTenifoldKnk2.0.0 at `e003c72d3a153ec07512271c1ae0fbeeadc319ca` was inspected only in selected sections plus DESCRIPTION; its heat-kernel, sign-direction, empirical-null, and zero-edge changes are **later code**, not attributed to the2022 paper. Current DESCRIPTION declares GPL>=2; original-era license was not separately audited.

### Original operation

Given normalized wild-type cell-by-gene expression \(X\), subsample cells repeatedly, regress each gene on a few PCs of other genes, and collect directed regression matrices \(W^{(t)}\). Denoise their tensor using CP decomposition:

\[
\Xi\approx\sum_{r=1}^R\lambda_r a_r\circ b_r\circ c_r,
\]

then average reconstructed networks and scale by maximum absolute weight. Optional asymmetric-edge shrinkage interpolates between the denoised and strictly directed networks. Set the outgoing row of requested gene \(k\) to zero to form \(\widetilde W\). The2022 wrapper transposes its upstream fitted network before row deletion, so orientation must be followed through the actual pipeline.

The paper shifts both directed weight matrices by+1 to eliminate negative values, joins matched gene copies, and constructs

\[
\mathcal W=\begin{bmatrix}W+\mathbf1&\lambda I/2\\
\lambda I/2&\widetilde W+\mathbf1\end{bmatrix},
\qquad\mathcal L=D-\mathcal W,
\]

where the described degree uses column sums. It takes real parts of eigenvectors associated with the smallest nonzero eigenvalues/real parts, producing paired gene embeddings \(F_j,\widetilde F_j\). Gene displacement \(d_j=\|F_j-\widetilde F_j\|\) yields a ranked perturbation profile. A scaled squared-displacement statistic is compared with an approximate chi-square null with1 degree of freedom, then BH-corrected. This is an empirical null approximation, not a proven sampling law for a generated directed graph.

The authors explicitly call it **quasi-manifold alignment** because the graph is asymmetric. Standard symmetric-Laplacian variational theory does not directly justify its real-part spectral selection. The2022 official routine computes `eigs(...,'SR')`, converts complex eigenvalues/vectors numerically to real values, filters small eigenvalues, and selects dimensions. Its cross-copy weight is `0.9*(sum(wX)+sum(wY))/(2*n)*I`; the coefficient convention differs from the paper's written block/choice, so byte-level implementation and article parameterization should not be silently equated. Nothing here establishes spectral perturbation stability when eigenvalues cluster or the graph is nonnormal.

### Training/deployment information and useful capability

The input is a wild-type RNA matrix; no paired KO data or ATAC prior is required. Networks are nonetheless fitted from expression, so the authors' phrase that no training data are needed means no separate perturbation-training set, not no statistical estimation. Its output is gene-regulatory displacement and functional enrichment, not signed absolute post-KO expression. Degree dependence and structural-gene underrepresentation are stated limitations. The original method does not model overexpression.

The capability change is that every gene can acquire a **context-dependent functional fingerprint** by a standardized graph operation. Similar expression does not force similar response profiles. Profiles can then compare genes, pathways, or cell types even when direct molecular-function labels are scarce. These remain model-based network-function hypotheses; observational regression is insufficient to identify biological intervention responses generally.

### Precise transfer and one bold construction

**Transferable mechanism:** use an entire family of operator edits to define molecular response geometry, and predict that geometry from morphology. Predicting only a gene's scalar mean discards this relational object. A count reconstruction loss alone need not preserve it.

**Proposal C3 — histology-conditioned joint molecular distribution.** Use public molecular data to learn context-specific network-response fingerprints with source/patient boundaries intact. Train an H&E model to infer both mean \(m_\theta(H)\) and a stable molecular coupling operator \(W_\theta(H)\). One complete count model is

\[
R_\theta(H)=(I-\alpha W_\theta(H)^\top)^{-1},\quad
\eta=m_\theta(H)+R_\theta(H)\epsilon,
\quad\epsilon\sim N(0,D_\theta(H)),\quad Y_g\mid\eta\sim\operatorname{Poisson}(e^{\eta_g}).
\]

Require \(\|\alpha W\|_2<1\) and a declared count-observation model. For each node deletion define a response fingerprint from the change in the resolvent rather than inheriting the nonsymmetric eigenvector heuristic. Fit count likelihood plus a source-balanced distillation loss between the image-predicted and RNA-derived response geometry. The original quasi-manifold profiles are one teacher option, with their instability explicit; a stable resolvent teacher is a **new estimator choice**, not the scTenifoldKnk algorithm renamed.

Deployment needs only H&E, a fixed gene vocabulary and fitted parameters; it returns joint molecular samples, program-sum predictions and model sensitivity to coupling edits. This is a substantial change in the predictive object from conditional means to a structured conditional distribution. It has a credible use in preserving coherent multi-gene patterns and expressing H&E ambiguity, but no calibration or useful-gain claim is presently established. The main assumption changes are severe: pooled spot correlation mixes composition, cell state, count noise, spatial dependence and patient effects; a teacher must separate these within its fitting boundary. A response fingerprint cannot be treated as measured causal truth. Independent patients, not subsampled cells or bootstrap networks, govern transfer evidence. This route needs enough paired/public molecular evidence to identify contextual coupling rather than hallucinate covariance.

## 4. Geneformer: reusable contextual molecular representations from self-supervision

### Identity, version boundary, and actual reading

Theodoris et al., *Transfer learning enables predictions in network biology*, **Nature618,616–624 (2023)**, published31May2023, [DOI10.1038/s41586-023-06139-9](https://www.nature.com/articles/s41586-023-06139-9), [NIH author manuscript PMC10949956](https://pmc.ncbi.nlm.nih.gov/articles/PMC10949956/). Main Methods from assembly/rank encoding through architecture, pretraining, fine-tuning, embeddings/attention, and in-silico perturbation were read in the publicly accessible author-manuscript rendering. Main method overview, selected results and Discussion were read; no all-results/all-figures complete-read claim. The original publisher Supplementary-Information Methods PDF was acquired and pages3–8 read in full extracted text. Pages9–10 experimental procedures and11–12 references were not fully read; pages1–2 are front matter. The supplement explicitly qualifies first-step perturbation and batch integration, and exposes distinct fine-tuning/splitting regimes.

Current official HuggingFace code is pinned to `ctheodoris/Geneformer@1f7fbae4e469a5f4f1af8c111a529cfe1b3829f5`. Selected tokenizer normalization/ranking, deletion/activation, embedding and cosine-comparison functions were read. Three files were acquired, not all read. The official model-card metadata declares Apache2.0. Current V2/later models, vocabulary, special tokens and defaults must not be attributed to the original six-layer2048-token2023 model. The current tokenizer explicitly requires V1-specific gene medians/dictionary, input2048 and no special token for the original series. No weights/data were acquired. Public reading does not imply unrestricted redistribution of the original article or supplement; no paper payload enters Git.

### Original operation

For normalized expression \(\bar x_{cg}=x_{cg}/\sum_hx_{ch}\), calculate the nonzero median \(m_g\) once across the pretraining corpus. Encode a cell by the ordered identities of its detected genes ranked by \(\bar x_{cg}/m_g\). This favors context-distinguishing genes over uniformly abundant ones while discarding absolute count magnitude. In the original model only the leading2048 tokens are represented. A six-layer bidirectional transformer learns masked gene identity:

\[
\mathcal L_{\rm MLM}=-\mathbb E_{s,M}\sum_{j\in M}
\log p_\phi(s_j\mid s_{\setminus M}),\qquad |M|\simeq0.15|s|.
\]

A gene representation depends on the remaining transcriptome; mean pooled contextual gene representations form a cell embedding. Task heads/fine-tuning reuse the pretrained model. In-silico deletion removes token identities; activation moves/adds genes at the front. Cosine changes in matched remaining-gene or cell embeddings summarize the model response.

The supplement states that insertion/reprogramming models only the **first step**: the remaining gene context is held at its original values. Consequently a token edit is neither a full biological trajectory nor a prediction of absolute downstream counts. It also states that Geneformer was not specifically designed for batch integration. Some cell-type comparisons use random cell splits, whereas cardiomyopathy modeling uses patient-separated training/out-of-sample material; those contracts cannot be conflated. Original pretraining scope excluded high-mutational-burden malignant cells and used droplet-based platforms. Neither a broad corpus nor a distinct pretraining objective automatically removes evaluation overlap concerns for VirtualST.

### Training/deployment information and useful capability

Self-supervision uses abundant unlabelled RNA rather than new perturbational measurements. Downstream gene/cell tasks add limited labels; deployment still receives the cell transcriptome. The key capability is reusable **contextual gene-level and cell-level computation** across different task heads, including network-sensitive token edits. Attention is an internal computational weight; it is not by itself a validated GRN edge. Representation shifts need task-specific interpretation and orthogonal evidence.

### Precise transfer and one bold construction

**Transferable mechanism:** learn a reusable molecular denoising/generative state space from public RNA, then learn how H&E locates a tissue within that space. A target-RNA Geneformer embedding used at deployment would violate the current task. A single pooled teacher embedding need not retain gene-query information or count scale.

**Proposal C4 — histology-conditioned posterior over molecular programs.** Let \(Z\) be a molecular token/program state pretrained from public RNA with masked modeling and a native-count decoder \(p_\phi(Y\mid Z,a)\). Learn a distribution \(p_\theta(Z,a\mid H,\text{geometry})\), where \(a\) is an image-predicted amplitude/observation state. On paired fitting material use an RNA-informed training posterior \(q_\psi(Z,a\mid Y,H)\) and optimize

\[
\mathbb E_{q_\psi}[-\log p_\phi(Y\mid Z,a)]
+\beta\operatorname{KL}\{q_\psi(Z,a\mid Y,H)\|p_\theta(Z,a\mid H)\}
+\gamma\mathcal L_{\rm molecular\ denoising}.
\]

At deployment integrate/sample solely from \(p_\theta(Z,a\mid H)\), then issue gene/program queries through the decoder. This is a conditional latent-variable construction using established ingredients; its possible contribution must be a useful task-specific gain. The object changes from a single expression vector or nearest training profile to a distribution of molecular states supported by the image. It can separate reusable molecular coexpression knowledge from scarce paired H&E supervision and propagate ambiguity rather than force one semantic match. A structured count decoder preserves observed zeros/masks and distinguishes rank shape from count amplitude; target RNA library size cannot supply \(a\).

The hard boundary is modality sufficiency: a molecular teacher can encode variation invisible to H&E. A pointwise embedding-matching loss can punish a correct uncertainty-preserving image model for not recovering invisible details. The posterior formulation must permit multiple molecular states per histology and avoid treating teacher embeddings as unique biological truth. Mixed spots, spatial capture, platform noise, tumor domain shift, frozen corpus medians, truncation, and supported gene vocabulary require explicit treatment. Genes outside both the paired calibration panel and molecular decoder support are not automatically predictable. Data efficiency is a concrete hypothesis, not inherited from the original paper's RNA-input results.

## 5. What these examples do and do not select for this project

| Paradigm | Original new executable object | Closest transferable capability | Critical change for H&E-only count prediction |
|---|---|---|---|
| CellOracle | Context GRN with clamped multi-hop shift propagation | Molecular coupling becomes a reusable generative/query operator | Infer external drive/context from H&E; use count observation and explicit stability; retain model-sensitivity interpretation |
| CSOmap | Competitive LR-affinity self-assembly | Whole-scene molecular/geometry consistency, including interactions between dissimilar cells | Reverse the forward model using observed H&E geometry; retain ambiguous scales/states; do not use target RNA affinity |
| scTenifoldKnk | A gene-by-gene family of deletion response fingerprints | Predict relational molecular behavior and coherent multi-gene distributions | Learn/condition coupling without composition/source confounding; replace unjustified spectral guarantees with a declared stable operator |
| Geneformer | Transferable contextual gene representations and token edits | Use public molecular data to reduce paired-data needs and retain contextual gene queries | Infer a molecular posterior from H&E; count-calibrate amplitudes; allow invisible RNA variation instead of copying target RNA embeddings |

These are four alternatives, not instructions to stack four modules. C2 is the clearest inversion of a distinctive scientific forward model, but its LR-to-geometry assumptions and inverse ambiguity are especially exposed. C4 offers the clearest public-data/paired-data-efficiency path, but needs much more than semantic embedding alignment to be meaningful. C1 supplies explicit molecular propagation and query reuse; a generic implicit layer alone does not distinguish it from the earlier failed low-state residual path. C3 most clearly changes the output object to joint molecular uncertainty, while imposing the largest conditional-coupling evidence burden.

The current full-image source-regret spectral count operator remains a valid candidate for a useful known-method improvement. Its optimization gap certifies only a fixed-feature fitting problem; the four examples supply no reason to infer scientific success from an optimizer certificate. Conversely, the current historical negative/mixed results do not disprove these substantially different molecular objects. A subsequent mainline decision should specify which newly enabled operation matters for users, which assumptions H&E can support, and why the proposed complete estimator could improve accuracy, supported resolution, transfer, total cost, or paired-data efficiency. No new scientific run, final model selection, or performance promise is made by this reading package.
