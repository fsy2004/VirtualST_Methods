# Native-count micro development: source mechanisms and constructive branches

2026-10-17. Bounded primary-Methods/static-code reading for LITERATUREV003 v011.
Read PLAN7.9/D223 and the frozen V010 comparator recommendation. This packet does
not choose a mainline, panel, split, threshold, resource card or run. No scientific
payload, model, feature, weight, biological image or outcome was opened; no author
code was executed. Only the two assigned v011 files were written. ALLSTOP.

The useful object remains the expected **observed captured count** on a declared
native support and fit-defined panel: `m_ig(H)=E[Y_ig|H,assay/support population]`.
Representation, finite-family restriction and fitting are changeable components.
A failed short fit cannot identify an intrinsic absence of H&E information.

## What the original mechanisms actually supply

| Primary source and actual reading | Training and deployment contract | Assumption that changes our algorithm |
|---|---|---|
| [iSTAR accepted study](https://doi.org/10.1038/s41587-023-02019-9); reuse frozen V009 Methods pp6-8 and official commit `3cb0e5352a86df337f41c5841d0808da0003457b`; reread cached `impute.py` aggregate/normalization/export paths | Frozen local/context/RGB image features feed a nonlinear positive decoder **before** support aggregation. Current code fits per-gene min-max targets with masked means; for equal mask size its export rescales to the corresponding spot sum. Deployment uses image features and saved gene transforms. | Retain positioned image tokens and compute positive instance gene rates before `A` aggregation. The direct unrestricted MIL arm is a substantive known foundation. Summation/token retention alone supplies no new contribution or physical subspot truth. Gene-range weighting is a changed objective relative to raw-count scoring. |
| [Morpho-FM v1](https://doi.org/10.64898/2026.06.15.732498); original cached Methods lines601-749; three official cached files at `9ca946b88b83d85b02e262e7d03e919cd05cf795` read completely | Offline frozen579-dimensional HIPT/local/context/RGB cache; adapter to CellFM; positive instance rates; bag mean. NB fitting uses observed location size factor `s_n=raw total_n / mean fitting library size`. Main Methods define dense inference without location-specific scaling, as a **normalized rate**. External CellFM pretraining is additional information. | A normalized-rate model is eligible as its own task, but cannot become an H-only native-count predictor by multiplying by held RNA depth. Our native learner must learn its count scale from H and fitting state. Match an unrestricted positive MIL decoder, including retained local information, rather than a pooled linear toy. |
| [HyperST formal CVPR2026](https://openaccess.thecvf.com/content/CVPR2026/html/Zhang_HyperST_Hierarchical_Hyperbolic_Learning_for_Spatial_Transcriptomics_Prediction_CVPR_2026_paper.html); cached Methods3.2-3.4, preprocessing and LoRA-ablation prose; official `model.py` and alignment branch at `93ce2379d66ebf0ce186d1ccf2fa9d570f276289` | Spot and niche pixels pass through UNI with genuine internal qkv LoRA. Paired spot/neighbor RNA shapes training alignment; prediction features are functions of images. The paper uses log-transformed selected genes and MSE. Current function defaults rank8/last3 are **not** authenticated paper hyperparameters. | Adapt selected image weights with a verified pixel-to-loss gradient, keeping support/context/input information equal across the relevant controls. A cache of final frozen embeddings cannot implement this change. Keep the native-count head/score; copying log-target MSE changes the estimand. Full-system gains do not isolate LoRA benefit. |
| [HESpotEx](https://doi.org/10.1038/s43588-026-00992-0); reuse V009 supplement/code reading; reread pinned `models.py` inference and `expression_embedding.py` normalization at `c3964aac60de9332c5cb2c7582829f2ba983fae5` | Frozen Quilt features train against RNA-program latents and log-normalized gene targets. Explicit inference branch uses image/geometry/nuclei factor, not RNA. Main article Methods remain inaccessible. Tutorial all-section RNA preprocessing/teacher and test-PCC checkpointing are specific public-code behaviors, not authenticated behavior of every formal experiment. | Molecular structure can shape an image decoder, but an auxiliary target cannot replace expression benefit. Any later transfer needs fit-only panel/teacher, one final teacher coordinate system, a matched no-alignment decoder and a proper native mean anchor. Nuclei multiplication does not invert library normalization. |
| [GenAR v1](https://arxiv.org/html/2510.04315v1); reuse frozen V009 Methods/algorithm/code reading; reread soft-token KL at official `15ed137010f97dcfc3a203ea924562125a52629d` | Frozen UNI patch features and position condition gene-scale decoding. Current code clips counts at2000, trains Gaussian soft-token KL and uses generated coarse history. Predictor has an H/location-only path. Final2026 journal body is still unread. | Gene identities/shared molecular structure are useful hypotheses; clipped smoothed-token mode/mean is not automatically the uncapped native conditional mean. Preserve a direct positive count-mean output and score if borrowing shared gene structure; do not infer physical resolution from gene-scale refinement. |

### Version/access checks that matter

Live bioRxiv API on2026-10-17 returns Morpho-FM version1, dated2026-06-19,
`published=NA`; the v1 full-text web route returns403. The inherited lawful paper
cache is reused; its original old acquisition URL remains unknown. Live official
GitHub commit pages resolve for both Morpho-FM and HyperST. A nontruncated official
Git tree at the Morpho-FM pin confirms `morpho_cellfm_mil.py` (blob
`94cfd9f4d277b0fbecd738115ff92a847515d68a`) and `predict_cli.py` (blob
`284671587b5a1d0d7e60218189343075f869e925`). It contains **no
`src/st_pipeline/data/` subtree**, although the prediction CLI imports its loader,
dataset and collate modules. This is a bounded released-code completeness gap.

The cached generic CLI calls a forward that multiplies the bag rate by
`batch[SIZE_FACTOR]`, while the [pinned README](https://github.com/StickTaTa/Morpho-FM/commit/9ca946b88b83d85b02e262e7d03e919cd05cf795)
and main Methods explicitly define inference without location-specific scaling.
Absent imported dataset code, the exact CLI size-factor origin/default is unresolved.
Do not claim that this wrapper demonstrates either complete RNA-free raw-count
deployment or leakage in the paper's specified normalized-rate workflow.

HyperST's formal landing was inaccessible through the current web tool; the existing
formal PDF/text and its pinned source were used. LoRA-ablation prose reports generally
improved performance with more adapted layers and nonmonotonic MSE/MAE from5to7;
exact plot coordinates and the complete supplement were not reread. The alignment
code computes image projection features separately from gene projection features;
its training signature's RNA arguments do not imply RNA enters prediction features.
The live `eval.ipynb` is a saved-prediction scoring notebook, not a clean inference
API. No paper or repository was independently reproduced.

## Native construction implied by these sources

For H-derived retained tokens `z_j=E_delta(H)_j` and one fixed declared support map,
use an unrestricted direct transfer `lambda_jg=softplus(d_g(z_j))` and
`mu_ig=sum_j A_ij lambda_jg`. A profile family instead uses
`lambda_jg=a_j sum_k w_jk B_kg`, with simplex `w_j` and `B_k`. The latter restricts
all local compositions to a finite shared cone. Fewer parameters can help scarce
paired data, but a strong MIL win can expose this restriction. Factor meanings and
fine rates remain nonidentifiable from native aggregates. No cell-type claim follows.
Context is feature information and cannot be added twice as molecular mass.

Learn a positive H-only amplitude, or equivalently `mu_i=t_i(H)*p_i(H)` with positive
total and simplex composition. Observed **fitting** RNA supervises both parts; no
realized held RNA total, RNA-derived calibration or target labels enter prediction.
Use the same native score, mask/zero handling and fitting-unit weights in controls.
An offset-trained normalized-rate branch remains a separately labeled alternative;
raw-count evaluation cannot borrow its missing total from the scored target.

For the current fixed-kappa shared-frailty score,

`ell=(kappa+n)log(kappa+t)-sum_g Y_g log(mu_g)`,

the unrestricted expected-risk optimum is the observable conditional mean; with
complete panel and `M=sum_g E[Y_g|H]`, the total derivative is
`kappa*(t-M)/(t*(kappa+t))`. This is a mathematical property of the score, not evidence
that capture depth is predictable, the joint count law is correct, or a finite
regularized learner reaches that optimum. Under an observation model
`E[Y_g|rho,c,K]=integral K(x)c_g(x)rho_g(x)dx`, H may explain part of the measured
total through tissue density and morphology. Residual capture/sequencing variation
remains unpredictable. Correlated source/stain and capture effects can also fail to
transport. Latent absolute molecules require information this estimand does not supply.

An observed-size-factor objective answers a different question. For example, with
Poisson working loss and RNA-dependent `s(Y)`, its optimum normalized rate is
`q_g(H)=E[Y_g|H]/E[s(Y)|H]`, rather than `E[Y_g|H]`; for NB the endogenous offset
appears inside a different score equation. Removing the offset at inference is
therefore not a proof of raw-mean calibration. This deduction explains the contract
distinction; it is not an adverse empirical finding about Morpho-FM.

## Constructive reading of a future finite result

These are conditional branches, not diagnoses of an unseen experiment or additions
to the released run. Preserve the exact old source/cards/outcomes and use a NEW
prospective slice for a concrete correction.

The current D223 three-arm micro comparison contains frozen-token MIL, adapted
profile BP and adapted profile observed fitting. It omits adapted unrestricted
MIL, so it cannot isolate adaptation from the profile-family change. The strong
adapted-MIL/profile branch below applies **only to a later diagnostic in which that
contrast exists**; it is not a current micro observation or an extra-arm requirement.

| Observation under matched data/forward information | What it localizes, and a constructive next algorithm |
|---|---|
| Training objective is flat; gradients remain material; cap/stall occurs | Optimization/runtime remains unresolved. Check the actual full objective/gradient and accepted-state path; use a tiny independent fixed-feature/oracle problem to distinguish bad derivatives/conditioning from family error. A corrected damping, preconditioner or batching scheme gets a new source/version. More steps alone is not a new scientific mechanism or an optimum certificate. |
| Same-forward BP improves; observed solver stalls or loses | Keep support, tokens, count target and profile family; use BP as the working learner. Compare finite objective reduction/stationarity and total wall time, including rejected passes/CPU-GPU transfer. Solver novelty is unsupported unless it adds measured risk/cost benefit over BP. |
| Observed solver fits training loss better; held native error is unchanged/worse | A valid optimization increment may exist without utility. Retain the solver result and examine regularization/family/source generalization prospectively; do not reinterpret train loss as scientific success or replace the endpoint. |
| In a later diagnostic with that contrast, strong adapted unrestricted MIL beats the same-image profile learner | Retain direct MIL as a useful method; inspect the finite profile cone before blaming H&E signal. A concrete enlargement is a shared-profile branch plus a positive gene-specific residual, aggregated through the same `A` and trained on the same score. Its stronger capacity/control and cost must be visible; no extra micro arm or larger K/rank search is authorized by this note. |
| Training native means improve in several arms but held means remain poor | Separate total versus allocation error, patient/source differences and available support/assay metadata. A learned H-only total with a shared fitting-only scale can distinguish count-scale learning from spatial composition. If a normalized-pattern task is scientifically useful, propose it explicitly with its own endpoint; no held-depth inversion or automatic task-impossibility conclusion. |
| Candidate beats frozen-token MIL while same-forward BP matches it | This supports whole-pipeline utility against the prospectively fixed frozen tier; adaptation/family may explain it. Report BP and strong MIL results. Do not impose a new strongest-control success gate or attribute the whole gain to the solver. |

The frozen V010 recommendation remains applicable: the primary comparison can be a
credible frozen retained-token/support-aware unrestricted count-MIL tier, with
stronger adapted and same-forward comparisons explaining mechanism. Published
normalized/log-expression/PCC improvements cannot supply raw-count MSE effect sizes.
Reasonable fitting opportunity, source/patient grouping, all preparation/adaptation/
selection/deployment costs and H-only prediction barriers matter. This literature
slice selects no final comparison, numerical criterion, panel or split.

## Traceability and stop receipt

The paired JSON contains exact read depth, source commits, cache byte/SHA256 pins,
live access checks and deductions/proposals. V009/V010 papers, caches, indexes,
canonical records and Git were not edited. New downloads/cache writes, scientific
payload access, imports, tests/fits, GPU/server work, installs and external contact:
zero. Both assigned files are complete; all v011 methods-delegate writes STOPPED.
