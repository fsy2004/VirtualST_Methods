# STFlow: original joint-law mechanism and executable-comparator contract

2026-10-17. Selected original Methods/results/appendix and complete relevant
official-source-path audit. This extends the frozen v001 reading without editing
any v001 file. No official model was imported, instantiated or fitted; no dataset,
weights, dependency installation, server or benchmark was used. Source snapshots
and full text are ignored under the v002 work subtree.

## Decision

STFlow is an essential **spatially coupled joint-generator comparator** for the
observed-gene coactivity target. Its architecture passes the current generated
molecular state across spots, so it cannot be replaced by independently sampled
per-spot flows and called the same control. There is no inspected analytic query
expectation interface; the public evaluation returns one generated slide tensor.
A same-information query readout needs repeated **joint** draws, an explicit
output-scale map and the identical fixed query/mask. Its algorithm is applicable;
its current official release is not an unchanged runnable baseline.

## Identity, original source and actual reading

* Formal source: Huang et al., ICML2025, PMLR267:25550-25565,
  https://proceedings.mlr.press/v267/huang25t.html. Formal metadata names Zhitao
  Ying; arXiv uses Rex Ying. This is one lineage. The formal16-page PDF is
  16,715,723B, SHA256a25a3ecbc281f6674d6561beb3fc5b26d45ccfa832514442ecdb658c02dd6908.
  It differs in bytes from the reused arXiv2506.05361v1 PDF. Methods3.1-3.4,
  Algorithms1-2/Eqs2-9 and AppendixA/selectedTables7-13 were checked in the formal
  original; PDFpp3/5 were visually checked. No full revision-diff or reproduction.
* Official repository: https://github.com/Graph-and-Geometric-Learning/STFlow,
  current HEAD880c2eeaa64aaf64ffcd30f3c3278bdab4ab1dbe, committer2025-08-11.
  Twenty relevant small files were acquired/read, including full sampler, trainer,
  data/normalization/prior paths, denoiser/transformer and selected encoder paths.
  The tree has no LICENSE and the repository API returns license=null. Snapshot
  reading does not establish redistribution rights. Do not vendor this snapshot
  into a redistributable implementation under an assumed license.
* The formal GitHub content-metadata endpoint returned404; the exact PDF URL
  linked by the publisher succeeded. The failed attempt and the new formal copy
  remain recorded. Existing arXiv/HTML caches were reused as lineage context.

## Original question -> mathematical algorithm

The task is a joint law over N **native measured spots** and fixed G genes given
image features and coordinates. Neither the spot index nor a generated grid is
proof of cell resolution. Let L be the training expression tensor after the
declared transform. The model interpolates L_t=t L+(1-t)L_0 and minimizes MSE
between L and f_theta(L_t,H,C,t). A ZINB prior is a source distribution; this is
not a fitted ZINB observation likelihood, calibrated count model or analytical
captured-intensity covariance estimator. Denoised-target parameterization induces
the velocity (f_theta-L_t)/(1-t); finite-step integration supplies a joint draw.

Formal Eq7 explicitly includes L_t,i-L_t,j in the neighboring attention logits.
Official `model/transformer.py:103-124` implements these differences. Within each
layer, image/time features and generated expression move across the spatial graph;
the layer outputs are averaged. With random L_0 this defines a coupled pushforward
law on a slide even though the initial prior entries are independent. Coordinates
and shared model weights alone would not establish this coupling; the generated
state exchange is the decisive mechanism. This model does not establish causal
cell--cell communication.

## Information and normalization contract

| Boundary | Actual source path | Consequence for a fair query control |
|---|---|---|
| Training expression | `data/dataset.py` loads h5ad.X for a fixed gene JSON and barcode list; `hest_utils/st_dataset.py:41-49` applies the passed normalization | Gene-list/preprocessed-X ancestry must be audited inside training; no missing-panel mask is implemented here |
| Default target | `app/flow/train.py` default normalize_method=log1p; `data/normalize_utils.py:33-36` calls scanpy.log1p only | No library-total normalization is added by this default loader; whether stored X was raw beforehand is unverified |
| Optional target | stdiff uses normalize_total(1e4), log1p and scaling; scVGAE has library-size normalization/sqrt | These are distinct estimands; arbitrary inverse count recovery can require unavailable scale information |
| Prediction inputs | `app/flow/test.py:59-81` obtains labels but uses only labels.shape to allocate prior, then values for metrics | Target RNA values do not enter the numerical forward in this path; a strict deployment wrapper should allocate (1,N,G) from legal H/config and omit labels entirely |
| Spatial inputs | Image embeddings/coords/barcode ordering; full sample at test via constant_1.0 sampler | An H-only deployment uses image-derived geometry; coordinate/support provenance and order remain explicit |
| Pretraining | Formal AppendixA freezes PFM weights; code supports UNI/Ciga/GigaPath feature dimensions | Encoder pretraining overlap and data provenance are not established by this audit. Use identical legal embeddings for a matched method comparison |

The default transform is natural log1p, not log2. For a sample L^(s), a raw-like
readout is expm1(L^(s)) only if its stored input X was genuinely on the raw count
scale. expm1(E[L]) is not E[expm1(L)]. The released GeneUpdate ends in a linear
layer without an inspected nonnegative output map. Negative generated L can yield
negative expm1 outputs. A nonnegative/overflow rule must be prespecified and named
as a readout adaptation; do not silently clip target labels or change the query.
The generated output is continuous and is not automatically an integer count draw.

## Release discrepancies relevant to reuse

These are static source findings at the pinned commit, not a reproduction failure
or evidence that the paper's reported experiments used exactly this source state.

1. **Constructor interface:** `model/transformer.py:160` passes non_negative to
   GeneUpdate, whose constructor at19-25 accepts no such parameter or **kwargs.
   Ordinary construction through TransformerBlock therefore has an unexpected
   keyword mismatch. An AST signature check records this without importing code.
2. **Fixed50-gene attention:** attention MLP input widths at63/76 add literal50,
   while forward110-111 concatenates the actual G-dimensional difference. Changing
   --n_genes alone does not give a six-gene model. Propagate G through the attention
   interface in an explicit transparent adaptation; new weights must be fitted.
3. **Steps:** formal Algorithm2 makes S model calls at s/S. Public test.py uses
   linspace(.01,1,n_sample_steps), iterates adjacent pairs and returns the last
   prediction before the last update. Default5 therefore gives4 model calls and
   3 denoise updates; last evaluated time=.7525. It is not5 calls from t=0.
   Specify paper schedule or release schedule and charge actual calls/draws.
4. **Selection boundary:** train.py154-165 loads train_i/test_i; test_sample_ids
   form val_loaders at40-58, used at111-126 to retain the best held-out PCC over
   epochs. This code's held-out labels influence epoch/result selection. They do
   not enter each forward. Future comparison must select on a separate fit-side
   validation source or a frozen training budget; do not carry over this selection
   interface as an independent test. The exact published-run correspondence is
   not established.
5. **Cost:** transformer.py187-200 materializes all valid pairwise coordinates,
   distances and batch masks, so graph construction has quadratic storage/work;
   it is repeated by each forward although coordinates are unchanged. The formal
   local-attention O(Nkd+Nkd^2) statement omits this released graph-building path.
   Cache an exact, tie-specified H-only KNN graph if adapting, and charge its cost.
6. **Prior parameters:** the paper describes a ZINB mean grid; the CLI passes a
   parameter named zinb_logits to scvi's distribution. A numeric logit value is
   not an explicitly supplied mean. Pin the distribution parameterization and
   convert declared mean/dispersion to that parameterization; do not assume the
   default .1 argument reproduces a mean. No scvi version/model was installed.

Padding is inferred from features.sum(-1)==0; this is not a molecular observation
mask. Small padded graphs can also lack enough within-slide neighbors. A new
wrapper must keep padding and missing-expression masks separate and define the
eligible query explicitly. This audit does not propose a generic bug-fixing queue.

## Query expectation readout and minimum reusable baseline

For a prespecified fixed native query T_K and independent prior draws s=1..S,

    L^(s)=Phi_theta(H,C,xi_s),
    qhat_K=(1/S) sum_s T_K(g(L^(s))).

Here g is the explicitly declared output-scale/nonnegativity map. Query each
**whole joint draw**, then average; products of separately averaged program means
discard the model's conditional covariance. Only with finite variance do ordinary
Monte Carlo standard errors scale as Var_model(T_K)/S. These measure numerical
sampling uncertainty under the fitted model, not biological/patient uncertainty.
The inspected source has no covariance propagation, analytic expectation or
query-specific stopping rule. Zero prior at eval produces a deterministic
predictor and cannot serve as a nondegenerate conditional-law control.

For the disjoint-program/different-support query the factorial correction is0.
For other queries apply the identical general overlap statistic to every arm.
A continuous transformed-output model need not inherit the latent-intensity
Poisson interpretation. Label the comparison as a learned observed-assay query
readout unless its measurement law is separately justified.

The smallest fair **transparent STFlow adaptation** would have:

* One frozen H-feature set, one observed gene panel, the original native spot
  geometry/order and the same source roles as direct query and moment learners.
  The existing Kaiko768D cache can support a changed input dimension; this is not
  a reproduction of the paper's UNI1024D scores. No new encoder weights needed.
* A parameterized-G local state-coupled denoiser with the published equations,
  constructor/padding repairs and a separate RNA-free inference interface. Keep
  these adaptation differences explicit. Match shared context/capacity/opportunity
  to the direct residual rival; use all the same legally observed training counts.
* Fit-side scaling, fixed schedule/prior and model selection inside training
  sources. Pin full field draws/seeds, total encoder+graph+training+query costs
  and Monte Carlo opportunity. Do not let an adaptive number of draws favor one
  method silently; analytic direct readouts also receive a cost budget.
* First constructed checks only: changing or removing deployment labels leaves
  predictions unchanged; G is dynamic; output/order/masks persist; whole-field
  shared-noise coupling differs from independent-spot sampling; schedules/call
  counts and query-before-averaging agree with a finite enumerated reference.
  No such model behavior test or scientific fit was executed in this packet.

This is a strong same-information comparator for **fully observed program genes**.
It does not directly predict never-trained genes from a reference, and cannot be
called an equal-label control for aggregate-event-only supervision. Those settings
need a separately disclosed reference-completion or observed-data objective;
otherwise label STFlow as a richer-supervision ceiling. Current six clinical genes
are absent from the old128panel, and A1 lacksCD3E; no previous fitted checkpoint
evaluates this new target. A new program/panel/mask contract remains necessary.

## Source results and evidence limits that matter

FormalTable7 has HEST patient counts4/2/3/2/3/2/24/2/2/4 across ten benchmarks;
slides and repeated seeds remain nested. Table8 STImage is slide-random8:1:1;
donor overlap is unverified. AppendixB additionally restricts STImage organs to
those where models reach correlation>.1, a selection boundary that must remain
visible. No split CSVs or patient mapping were downloaded/reproduced here.

FormalTable9 UNI gives average.415 versus no-FM.405, with SKCM.704 versus.705
adverse. Table10 ZINB does not win every printed cell (e.g. GigaPath IDC zero.567
vs ZINB.565; CigaHCC Gaussian.103 vs ZINB.094). Mean-gene PCC does not evaluate
conditional coactivity or distributional calibration. FormalFig5 timings are100
repeated runs excluding visual extraction; they are not complete pipeline costs.
AppendixA's8A6000/1TB server describes source hardware, not a required or acquired
resource. Neither source headline improvements nor current code issues determine
our new query result. Preserve the mathematical prior art and test an explicitly
documented strong comparator when the source contract is ready.
