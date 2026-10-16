# PSSD: original-paper and pinned-code comparator contract

2026-10-17 (Asia/Shanghai). Finite v002 source audit; v001 permanently frozen.
No author code was imported or executed. No data, weights, installation, server
computation, fit or empirical reproduction. Source/QA receipts are in
`literature/cross_domain_20261016/v002_comparators/pssd/`; original assets and
complete text remain in ignored `work/cross_domain_literature_20261016/v002_comparators/pssd/`.

## Consequence for the proposed increment

PSSD is a necessary, strong **per-spot joint-gene generator with spatial-coordinate
conditioning**. In the audited default `PSSDFMProgressive` implementation, it is
not a whole-slide generator with interacting random spot states. The batch axis
indexes individual spots; the attention token axis indexes genes. Independent
per-spot Gaussian inputs pass through a deterministic row-wise ODE at evaluation.
This permits within-spot gene dependence but gives a product conditional law
across distinct spots, conditional on the fixed fitted parameters and legal image/
coordinate inputs. That conclusion is a static tensor/algorithm deduction,
not an empirical claim that PSSD produces poor spatial maps.

For a query coupling different native supports, PSSD therefore supplies a strong
**mean-product control**. Its potentially better image-to-mean estimates can
absorb an apparent gain from a proposed moment estimator. A spatially coherent
mean map or high Moran's I does not establish conditional covariance of the
generated residuals. Whole-slide STFlow is being audited separately by the root
worker and remains the direct cross-spot generative comparator; no claim of first
spatial joint generation is warranted.

The original target is total-normalized `log1p` expression, not raw captured
counts. Its generated log moments, residual moments, averaged maps and units
cannot be substituted into a raw count-moment benchmark.

## Identity, lineage and actual reading

Original article: Chengyang Zhang, Bo Li, Bob Zhang, Yuansong Zeng, Yuhao Yi and
Jiancheng Lv, [PSSD: Progressive Spatial-Semantic Decoupling for flow-based gene
expression prediction from histology images](https://academic.oup.com/bioinformatics/article/42/8/btag598/8757724),
Bioinformatics42(8), btag598, DOI10.1093/bioinformatics/btag598,
PMID42572174/PMC13506047. Publisher history: received2026-03-26, revised07-26,
accepted08-04, published08-08, corrected/typeset08-25. The accessible current
EuropePMC XML is byte-identical to the read-only September cache. It identifies
itself as a released final article, not a preprint/manuscript, and carries CC-BY4.0.
A bounded DOI/title correction search found no separately verified correction;
the publisher's typesetting date is not counted as a new study.

The entire main XML was extracted; Methods2.1–2.5, Results3.1–3.2, all five main
tables and the relevant discussion were read. The official 11-page supplement
was acquired and completely extracted. SectionsA–C, relevant D discussion and
TableE.22 were read; this is not a full independent audit of every supplement
benchmark. Original Figure1 and supplement PDFpp1,2,11 were visually inspected.
The main PDF was not acquired: tested PMC/CDN routes returned404 or non-PDF
browser-verification content. No available browser surface existed for a rendered
main-page formula screenshot. Main Eqs1–17 were checked in source MathML/text;
the original supplement's interpolation/noise formula and tables were checked in
typeset pixels. This selected-layout limit is explicit in `qa.jsonl`.

Official code: [ChyaZhang/PSSD](https://github.com/ChyaZhang/PSSD), pinned main
commit `c25e7ce26e2904be7ffcede562f963ec4432e6ec`, commit date2026-07-02,
tree`7ca9bf80f0e69d2e4895af5c229cad6b516d2046`. The MIT license was read.
This code commit predates the formal July revision and August typesetting.
Paper/code agreement is checked below, rather than assumed from an official label.
The main model, sampler, flow matcher/solver, training/data assembly, gene graph,
helper, preprocessing and evaluation notebook source cells were inspected
statically. Source bytes/line counts are pinned; no runtime compatibility is claimed.

## Actual tensor and noise contract

All line references below refer to the pinned original source, not the numbered
audit copies. An example immutable source link is
[default model forward](https://github.com/ChyaZhang/PSSD/blob/c25e7ce26e2904be7ffcede562f963ec4432e6ec/models_fm_gene.py#L684).

| Stage | Actual tensor/computation | Source locator |
|---|---|---|
| Training record | One row per spot: expression `[G]`, patch condition `[1536]` when UNI1024+CONCH512 are concatenated, coordinate `[2]`. Original and augmented patch conditions reuse the same RNA row. | `pssd_train_flow_gene.py`318–420,443–468; preprocessing notebook source cells2,8–12 |
| Training batch | Expression becomes `[B,1,G]`; independently drawn Gaussian `x0` has that shape; one independently drawn t per row. Linear path `xt=(1-t)x0+t*x1`, target velocity `x1-x0`; MSE fits velocity. | training220–242,275–284; `flow_matching.py`16–60 |
| Gene tokens | Scalar noisy expression per gene is embedded and added to a learned/static-prior-derived gene embedding, producing `[B,G,d]`. | `models_fm_gene.py`54–127,684–697 |
| Attention | Shared, lightweight decoupled and fusion blocks preserve `[B,G,d]`. No transpose moves B into the token axis; attention is within the G genes for each row. | model194–217,486–565,609–627,699–729 |
| Spatial input | Default progressive model uses a row-wise2D coordinate MLP; its embedding is added to every gene token in that row, with coefficient0.5. | model603–607,703–706 |
| Adaptive coupling | Gene-token means from each stream and their signed difference condition a row-wise gate; a coordinate-derived scalar fuses the streams. These are not neighboring random spot states. | model553–564,718–723 |
| Sampling | Initial `z` is `[B,1,G]`; each row is one spot replicate. The ODE repeatedly applies the same row-wise velocity field. | `pssd_sample_flow_gene.py`129–151; solver118–155,271–296 |
| Repeats/readout | Conditions/coordinates are repeated in spot-major order,20 draws per spot by default. The evaluation notebook averages the20 generated gene vectors per spot before its spatial/gene metrics. | sampler208–220; eval notebook source cells2–3,5 |

For fixed legal inputs C_i=(H_i,s_i), the default algorithm has the form

    epsilon_i iid~N(0,I_G),  R_i = F_theta(epsilon_i; C_i),
    p_theta(R_1,...,R_N | C_1,...,C_N) = product_i p_theta(R_i | C_i).

This follows because no row receives another row's current random expression,
noise, latent state or image embedding. Shared fitted weights, a fixed gene graph
and spatial coordinates do not create cross-row stochastic dependence after
conditioning on them. Patch overlap or a common patient can produce correlated
unconditional observations and predictions; that is a different conditioning
statement. The non-default decoupled model contains coordinate-distance summary
code, so the claim above is scoped to the documented default progressive model,
not every future fork or architecture with a similar name.

Within a row, gene attention, Gene2Vec/GO projection and the nonlinear velocity
can produce a joint gene law. For two overlapping/related programs on the *same*
support, a joint draw is needed to estimate their product; multiplying their
separate means generally discards within-spot covariance. Distinct-support and
same-support queries must remain separate.

## Legal deployment inputs and reference information

The sampler loads the held slide's `.h5ad` at lines194–205, but only extracts
`obsm['spatial']` or fallback coordinate columns/shape. It does not read held RNA
values or a held library total into prediction. The sampler dataset contains the
same image condition twice, not RNA labels (`CustomDataset(args.cond,args.cond,...)`,
line220); the first returned field is ignored at line133. A no-target-RNA adapter
can provide a fixed coordinate array directly and remove this AnnData dependency
without changing the intended prediction inputs. Random coordinate fallback is
not acceptable for a declared native-support spatial query: fail instead.

Legal fixed inputs also include the fitted checkpoint, gene IDs/order, Gene2Vec
vectors and GO-derived gene graph. These are extra biological/pretraining
information and must be charged. Gene2Vec vectors are trainable model parameters
after initialization (model73–97), not a target-patient scRNA reference at
deployment. The GO construction uses external human GO annotations, not held ST
expression: `graph_proj.py`139–208,210–307. The source queries MyGene when its
annotation cache is absent; a reproducible baseline must freeze that annotation,
OBO and graph snapshot before fitting and use the same snapshot at deployment.
No such biological file or pretrained vector was acquired in this audit.

The official graph cache is keyed by gene list, not the ontology/annotation
version (`graph_proj.py`79–137). Its edge construction applies a row threshold
while iterating the upper triangle, then mirrors retained edges (108–121).
Preserve that exact graph for a pinned-code implementation. Changing it to a
new symmetric/top-k graph is an adaptation, not a faithful restoration.

Missing Gene2Vec genes are automatically removed by the author's train/sampler
loaders (training66–82,331–355; sampler39–55,79–104). For the fixed clinical
six-gene query, silent removal is invalid. Require every intended query gene,
preserve its name/order and observation mask, and fail or declare a separate
learned-embedding adaptation if a gene lacks the required vector. Do not replace
CD3E or zero-fill it. The project's A1/CD3E source issue remains unresolved by
this comparator; no local numeric RNA rows were read here.

## Output units and normalizing totals

Training lines365–370 apply `scanpy.pp.normalize_total(target_sum=1e3)` to the
loaded full gene matrix, then `log1p`, then select the target panel. Define

    T_i = sum over the loaded normalization catalogue Y_ig,
    R_ig = log(1 + 1000*Y_ig/T_i).

The total is over the loaded assay catalogue, not just the final six queried
genes. Dataset preprocessing itself intersects genes across slides before feature/
panel work; the exact loaded catalogue therefore belongs in the manifest. The
stale code comment “only normalized by log2(+1)” at435 does not override the
actual normalization at366–367. Evaluation uses the same normalization for held
truth (eval source cell1), after prediction. Held totals used solely to define
truth/evaluate in this declared normalized space are not deployment inputs.

ODE output is a continuous real-valued transformed-expression vector. The audited
final layer and solver do not impose positivity, integer counts, a count likelihood
or a known library total. The released eval averages generated R directly; it
does not analytically marginalize the nonlinear flow or invert to raw counts.
Neither `expm1(mean(R))` nor a normalized-space covariance is a raw-count moment.
Even if inverse-transformed draws were used, the raw mean would require

    E[Y_ig|H] = E[T_i*(exp(R_ig)-1)|H]/1000,

and cross-spot raw products additionally require the joint law of T_i,T_j and R.
Using the held total to manufacture raw output would break H-only deployment.
Using an H-only learned total model would be a new, separately charged adaptation.

## Original results, splits, information and cost

The main Table1's strongest printed comparison is usually STFlow, not only Stem.
PSSD versus STFlow PCCs are DLPFC HVG0.337 vs0.313, BC HVG0.369 vs0.361,
cSCC HVG0.416 vs0.383. Main Table3's Visium-HD PCCs are0.037/0.042 for PSSD
versus0.029/0.034 for STFlow; the absolute values remain low. These are author
results in normalized expression, not reproduced query/coactivity results.
Supplement TableD.5 includes adverse MSE comparisons, e.g. DLPFC HEG PSSD0.126
versus M2TGLGO0.101, and BC HVG PSSD0.188 versus M2TGLGO0.157. Neither a
generative label nor the PCC ranking proves a superior count/query estimator.

The code removes named held slides before training (318–325) and shuffles spot
rows, but supplies no patient-ID split map. Main3.1.1 describes12 DLPFC slides
from3 individuals; supplementary TableA.4 lists12/1. Preserve the contradiction.
That table lists BC12samples/2patients, cSCC12/4, ccRCC12/12, PAAD4/unknown,
COAD12/1, Visium-HD COAD3/3. These author declarations are not independently
resolved patient provenance. Slide leave-one-out is not automatically donor
leave-one-out or cross-cohort transfer. Per-dataset retraining on additional
tissues is not zero-shot transfer.

The preprocessing notebook pools all12 DLPFC slides, takes a union of per-slide
HVGs, then ranks pooled raw means/stds and intersects top317 to obtain a roughly
200-gene panel (source cells5,8–12; code-only lines151–257). The README similarly
says panels are selected across all slides. That panel is not fold-local in the
released workflow. The provided notebook does not expose an equally explicit
separate HEG-list construction. A fair prospective fixed-query test must freeze
the six named genes before held outcomes and move any learned nuisance/panel
selection inside training. This is an explicit evaluation adaptation.

UNI/CONCH are the default pretrained patch features (1024+512 dimensions), with
augmentation. Checkpoint versions and training-patient overlap are not resolved
by the paper/code; no clean-overlap claim is made. Supplying the project's768D
Kaiko cache changes the image representation and must be labeled a matched-feature
PSSD adaptation. It usefully isolates the prediction mechanism, but does not
reproduce the author's published numbers.

Paper3.1.2 specifies300k updates, Euler100 steps, batch128 and twelve blocks
(four shared/four decoupled/four fusion), width384/six heads. The released training
script instead stops by `total_epochs` (default40000), and the sampler defaults to
Heun100, not Euler100. Heun calls the velocity twice per step (solver278–294);
Euler once. Fix the intended solver and update budget prospectively. The learning
rate is1e-4, AdamW weight decay0; EMA decay0.9999 and EMA checkpoint sampling are
in the inspected path. The paper's20-sample average is implemented in evaluation.

Supplement TableE.22 (single RTX4090) reports default GPU-hours per fold:
PSSD26.1/25.9/19.7 for DLPFC/BC/cSCC, versus STFlow1.5/0.15/0.30.
PSSD uses100steps×20draws and reports3.98/0.34/0.77min, versus STFlow5×1 and
0.003/0.0002/0.0005min. These are different sampling protocols. The Stem comparison
uses the shared100×20 protocol; it does not establish PSSD is the fastest relevant
generator overall. Mean-estimation, joint-query estimation, all preprocessing,
GO construction, feature extraction, training and sampling must be charged for
our task. The source supplement's assertion that a one-draw STFlow protocol
“does not admit” uncertainty is an author interpretation, not adopted here.

## Minimal reusable comparator for the fixed native query

Let A={CXCL9,CXCL10}, B={CD3D,CD3E,CD8A,CD8B}; freeze program weights a,b and
an H-only native-support kernel W with W_ii=0. Do not infer microns, cell contacts,
recruitment or clinical response from a native-lattice query. Fix the unit space
before comparison. In the faithful normalized-output arm define

    Q_R(R) = sum_{i!=j} W_ij (sum_{g in A} a_g R_ig)
                              (sum_{h in B} b_h R_jh).

The fixed code's conditional expected query is

    q_R(H) = sum_{i!=j} W_ij m_A,i(H) m_B,j(H),
    m_A,i = E[sum_g a_g R_ig|H_i,s_i],
    m_B,j = E[sum_h b_h R_jh|H_j,s_j].

This product identity is our deduction from the audited row-wise generator,
not a new theorem supplied by PSSD. Estimate the per-spot means from a declared
number M of independent noise draws; the author default is20. There is no supplied
analytical expectation. Reusing the20-sample gene means to contract W gives the
minimal low-variance product control. Computing Q separately on M assembled
spatial samples is also possible, but a finite-M sample covariance between distinct
spots is Monte Carlo fluctuation, not learned spatial dependence. Keep uncertainty
from finite sampling distinct from biological conditional covariance and patient
generalization uncertainty.

A reusable wrapper's **prediction input** is only `{H_features, native_coordinates,
gene_ids, fitted_state, fixed_external_graph}`. It returns ordered draws or means
with `unit=log1p_total_1000` and the exact normalization catalogue identity.
It must not accept held RNA/count totals. The **scorer** receives held normalized
truth only after predictions are persisted. It computes the frozen Q_R and uses
patient/source aggregation appropriate to audited IDs. Any candidate compared in
this arm must predict the same Q_R with the same genes, weights, supports and W.
If the scientific target remains raw count coactivity, this arm is an additional
normalized-space comparison; it cannot replace the raw target or its success rule.

For a necessary raw-count comparator, a transparent adaptation is to refit the
same PSSD mechanism on `log1p(raw_count)` without per-spot total normalization,
then inverse-transform **each draw** before forming the raw query. If negative
transformed draws are clipped at zero before inversion, record that deterministic
projection, its frequency and effect; it changes the generated law. This is
`PSSD-count-log`, not faithful reproduction of the published target, and it does
not establish an exact integer count law. Its training-only scale, if any, must
be fixed and inverted without held totals. Retain the same model/capacity,
information, fold, feature and sampling budgets across the adapted comparator
and relevant controls. The independent cross-spot factorization remains; an
adaptation that introduces spatial random-state attention is a different model.
No adaptation was implemented or fit in this packet.

Minimum planned discriminator: fixed native clinical query against (i) the
best same-information deterministic mean product, (ii) PSSD-derived mean product,
(iii) direct image-to-query regression, and (iv) a whole-slide joint generator
such as root-audited STFlow. Use the same legal features and molecular supervision;
provide a separate richer-feature UNI+CONCH arm only if available and authorized.
A gain over a weak mean product that disappears against PSSD's means is not
evidence for a new conditional-moment mechanism. Neither a named operator nor
PSSD's lack of cross-spot interaction itself proves that our new estimator is useful.

## Faithfulness boundary and remaining gap

| Label | Permitted description |
|---|---|
| Pinned-code PSSD | Exact frozen progressive model/GO path, declared Euler or Heun setting, original normalized-log target; slide-coordinate/image-only deployment; author protocol deviations listed |
| Paper-oriented implementation | Reconciles source/formula differences explicitly; e.g. Eq15 uses an absolute stream difference while current code uses a signed difference. Requires its own source/version and computational checks |
| Matched-feature/query adaptation | New fixed six-gene mask, fold-local preprocessing, legal coordinate-array loader and shared feature cache; full attribution, no published-result reproduction claim |
| PSSD-count-log | Explicit changed raw-count transformation and inverse-draw query, with any nonnegativity projection documented; no held total and no integer-count-law guarantee |
| Completed scientific result | Not present: no runtime import, fit, weights/data acquisition, held-label evaluation or author-result reproduction occurred |

The main unresolved source gaps are patient-ID reconciliation, exact feature/GO
versions and pretraining overlap, complete published experiment configurations,
the original main-PDF formula layout, and runtime validity. These do not justify
weakening the comparator; they define a transparent adaptation rather than
claiming a faithful reproduction. All v001 artifacts and old scientific outcomes
remain unchanged.
