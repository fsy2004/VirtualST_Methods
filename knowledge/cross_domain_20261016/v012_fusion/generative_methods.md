# Generative methods: bounded primary-source intake for D234

2026-10-17. Scope: STFlow, Stem and **Program-space Diffusion** only; no model,
author code, data, weights, biological image, fit or scientific outcome was run or
opened. This is selected Methods/code reading, not an exhaustive novelty search.
Source pins, access failures and read depths are in
`literature/cross_domain_20261016/v012_fusion/generative_sources.jsonl`.
Full text, source snapshots and equation-page renders remain in ignored work.

## Identity and current-version correction

| Deduplicated study | Live official lineage check | Code/read boundary |
|---|---|---|
| STFlow, Huang et al. | [ICML2025/PMLR267:25550–25565](https://proceedings.mlr.press/v267/huang25t.html), same study as arXiv2506.05361v1; live arXiv lists v1 only | [Official repository](https://github.com/Graph-and-Geometric-Learning/STFlow), HEAD `880c2eeaa64aaf64ffcd30f3c3278bdab4ab1dbe`, 2025-08-11, unchanged from v002; API license=null and inspected tree has no LICENSE |
| Stem, Zhu et al. | [arXiv2501.15598v1](https://arxiv.org/abs/2501.15598v1), accepted ICLR2025; served PDF itself has the ICLR2025 publication header. Only v1 in live arXiv history | [Official repository](https://github.com/SichenZhu/Stem), HEAD `cbc3c7c558cd097d93a4c37318838bb4cd780a1e`, 2025-04-15; MIT LICENSE read. OpenReview forum shell accessible, API/PDF requests403; hashed PDF route returned browser verification. No formal-PDF byte equivalence claimed |
| Program-space Diffusion, Ruyter/Dorent/Racoceanu | [arXiv2608.14330v1](https://arxiv.org/abs/2608.14330v1), now also [MICCAI2026 COMPAYL camera-ready](https://papers.miccai.org/miccai-2026-sat/COMPAYL_029.html), LNCS17251; official page still lists DOI/pages as pending and no supplement submitted | No author code linked in the inspected paper, official landing page or bounded exact-title search; no code commit/license claim. OpenReview API403. Camera-ready PDF pp2–10 extracted text exactly matches cached v1; first-page layout differs |

**Naming correction:** `v002_comparators/pssd.md`, its ledger and
`ChyaZhang/PSSD` code are **Progressive Spatial-Semantic Decoupling**, DOI
10.1093/bioinformatics/btag598. They are a different study. The requested
Program-space study is called PROGDIFF here to prevent acronym contamination.
Its actual earlier deep read is `knowledge/cross_domain_20261016/st.md`, with
`st/2608.14330v1*` caches. The former absence of a formal match in that dated note
is superseded by the official COMPAYL match above; old files are unchanged.

## What each method actually estimates

### STFlow — coupled whole-slide transformed-expression generation

**Source facts.** Formal Methods3.1–3.3, Algorithms1–2, Eqs2–9: interpolate
`X_t=(1-t)X_0+tX`, fit denoised endpoint by MSE, and integrate velocity
`(f_theta(X_t,H,C,t)-X_t)/(1-t)`. Eq7 passes neighboring current expression
differences into attention, coupling random molecular states across native spots.
The ZINB is the interpolation prior, not a fitted count observation likelihood.
The returned object is a continuous spot-by-gene draw. [Formal paper](https://raw.githubusercontent.com/mlresearch/v267/main/assets/huang25t/huang25t.pdf)

**Static code facts.** At the pinned commit, `model/transformer.py:103–124`
implements expression-state exchange; `data/normalize_utils.py:33–36` defaults
to natural `log1p`, without total normalization in that function. Stored-X ancestry
remains unresolved. `app/flow/test.py:59–90` loads held labels, uses only their
shape in generation, and returns one tensor; metrics read label values afterward.
`app/flow/train.py:111–126,154–165` uses the nominal test loaders to select epochs
by held PCC. This is a selection boundary, separate from numerical forward input.
[Pinned code](https://github.com/Graph-and-Geometric-Learning/STFlow/tree/880c2eeaa64aaf64ffcd30f3c3278bdab4ab1dbe)

**Deduction for D234.** Deployment can use H features, coordinates, fixed genes,
prior and saved weights; allocate shape from legal metadata and remove label
loading. There is no inspected analytic native-count mean interface. Even when
stored X is raw, `expm1(E[X_log|H])` differs from `E[expm1(X_log)|H]`.
No positivity/integer guarantee follows from its linear expression output.
Repeated whole-slide draws estimate transformed-space means and joint moments;
they do not identify fine-support captured intensities or calibration.

**Reusable boundary.** Reuse v002's full static audit. Constructor keyword,
literal50-gene attention and released sampling-schedule discrepancies remain;
they were not rerun or silently repaired. Same legal features and support/panel,
training-side selection, declared transform/readout and actual graph/sampling
costs define a transparent adaptation, not published-number reproduction.

### Stem — per-spot joint-gene DDPM and Monte Carlo means

**Source facts.** Sec4/PDFpp5–7 models `p(X_i|H_i)` with Gaussian DDPM noise
prediction and gene-token DiT attention; pooled pathology features condition each
block. The paper specifies fixed reverse variance. Point prediction averages
generated vectors; AppendixC says20 draws/patch and250k training iterations.
AppendixB.2 separately compares mean/median/mode of100 draws. Targets are native
spots, not measured cell or subspot truth. [Primary article](https://arxiv.org/html/2501.15598v1)

**Fresh static code facts.** `stem_train.py:122–125,147–155,226–240` forms
`[B,1,G]`, excludes named held slides, removes all-zero/all-NaN panel rows, and
trains on `log2(count+1)`. `Stem/models.py:56–83,90–114,200–215` makes
`[B,G,d]` tokens and attends among genes. `stem_sample.py:64–70,104–128`
uses only UNI+CONCH image embeddings, fixed gene order, saved state and Gaussian
noise; the dataset duplicates conditions and ignores its first field. No target
RNA, target total, coordinate or retrieval bank enters that sampler. `eval.ipynb`
cells1–2 averages20 transformed draws. Notebook cells5,8–12 pool slides for gene
selection before the held-slide exclusion in training.
[Pinned code](https://github.com/SichenZhu/Stem/tree/cbc3c7c558cd097d93a4c37318838bb4cd780a1e)

**Material paper/code distinction.** `create_diffusion` defaults `learn_sigma=True`
(`Stem/diffusion/__init__.py:10–44`); `gaussian_diffusion.py:746–781` adds the
learned-variance VB term to noise MSE. Both trainer and sampler use this default.
The paper's fixed-variance/pure-MSE description therefore does not identify the
released default exactly. No execution or published-run identity is inferred.

**Deduction for D234.** Given fixed image conditions/weights, independent sampler
noise and batch-preserving layers give a product across spots, while genes within
a spot can be dependent. This is a code deduction, not a source theorem. Sample
mean estimates the fitted model's transformed-coordinate expectation
`E_theta[X_log|H]`, not automatically the true `E[log2(1+Y)|H]`;
native-count mean requires averaging
`2^draw-1`, with any negative-output projection declared separately. No held
library total is needed for this log-only transform. Neither this inverse nor a
Gaussian DDPM supplies a Poisson count law. A fair native-MSE adaptation must
make target/readout and grouped panel selection explicit.

### PROGDIFF — frozen cNMF basis plus per-spot program DDPM

**Source facts.** Camera-ready Sec2.1–2.4/PDFpp3–5: compute panel-dependent NB
Pearson residuals with `mu_ig=n_i*p_g`, dispersion100, clip to[-10,10], then
globally shift positive. Twenty NMF runs, row-normalized consensus clustering
and NNLS produce a fixed training-fold basis `B[K,G]`; default K=20. DDPM learns
spot activations, then returns `a_i*B` (Eqs4–9);1000 reverse steps and20 draws
per condition. Sec3 explicitly uses patient-held-out basis fitting and labels
held-RNA NNLS reconstruction as an oracle diagnostic. Gene selection pools
slides globally. [Camera-ready PDF](https://papers.miccai.org/miccai-2026-sat/paper/COMPAYL_029.pdf)

**Deduction/unknowns.** The written model is a per-spot conditional law; no shared
random slide latent or random-state exchange is specified. An implementation-level
factorization cannot be independently checked without code. The frozen basis
constrains reconstruction to its span (a cone if sampled activations are kept
nonnegative); the paper does not specify a final nonnegativity projection.
It generates shifted/clipped residual coordinates, not native count draws or a
native-count mean. Inverting requires query panel total `n_i`, fixed gene
proportions/shift and unclipped residuals; clipping loses information and H-only
deployment has no query RNA total. Fit-side persistence/fold boundaries for
proportions and the global shift are insufficiently specified. Held NNLS consumes
held RNA and cannot be an H-only prediction branch.

The official camera-ready leaves the old timing inconsistency intact: p8 prose
1.7iterations/s,36min/1000steps and the plotted timing do not share a resolved
boundary. Preserve the v001 diagnosis; do not advertise a verified speedup.
No Program-space code or supplement was acquired; Stem's code is a cited
foundation, not evidence of this study's exact implementation.

## Collision with the accepted fusion and useful changed mechanism

**Known foundations:** H-conditioned gene generation and sample means (Stem),
whole-slide stochastic coupling (STFlow), and learned program-space generation
(PROGDIFF) already exist. These source facts neither veto improving them nor
make another generative/program description a sufficient method distinction.

**D234 proposal, not a claim from these papers:** learn positive atomic `m(H,R)`;
use fixed nonnegative native-support operator W and

    lambda_jg = m_jg exp(L_jg Z - ||L_jg||^2/2),   Z ~ N(0,I),
    Y_ig | Z,H,R ~ Poisson(sum_j W_ij lambda_jg),
    E_model[Y|H,R] = W*m.

The shared Z can couple supports and genes without exchanging a noisy expression
tensor through an ODE/DDPM. The Gaussian normalization preserves the designated
mean when L changes. These are model identities and ordinary foundations; true
counts need not obey this family. W denotes the declared support convention,
not identified physical capture or fine-expression truth.

| Concrete change from these sources | Why it could help; what remains unknown |
|---|---|
| Direct patient-equal raw native MSE on `W*m`; joint likelihood lower bound auxiliary | Aligns the fitted mean with the selected target without Monte Carlo inversion. Joint-law fitting may still harm point risk; its weight may select zero |
| Flexible shared mean plus shrinkable gene exceptions | Avoids forcing every output into a frozen cNMF cone; extra capacity can overfit scarce patients |
| Normalized PLN low-rank shared deviations | Offers exact model mean and count support with cheap optional samples. The finite low-rank Gaussian log-loading family is restrictive; intensity/count covariance need not have rank q after exponentiation. Distributional calibration remains unmeasured |
| Optional fit-only reference correction, with every reference route gated and a trained exact disable path | Allows useful molecular sharing while retaining deployment without a bank. Reference retrieval itself is known; gating is no established OOD certificate |
| Small strengths selected by risk on other fitting patient groups; all fold-local panel/transforms/bank rebuilt | Tests whether sharing/joint loss helps new fit-side patients. Repeated cohort reuse remains adaptive development; this is no independent confirmation |

The auxiliary Jensen/allocation bound and its assumptions are owned by the root's
independent theory check; this packet neither proves it nor upgrades it to exact
marginal likelihood. Target-RNA posterior information must remain training-only.
The intended distinction is the implemented observation/mean/training contract
and an eventual useful measured improvement. This bounded comparison provides
neither novelty proof nor experimental success. Useful attribution controls are
the same mean decoder with joint weight zero, the exact reference-disabled path,
and the same architecture under ordinary grouped regularization/selection.

## Reading and completion boundary

STFlow reused the formal Methods/code packet, reread Algorithms1–2/Eq7,
normalization, trainer, sampler and interpolant; current HEAD/license were checked
live. Stem was previously metadata/abstract only: this round extracted its entire
25-page PDF, read Sec3–4, selected5.1–5.2, B.2/C and the complete core model,
sampler, trainer, diffusion factory and selected Gaussian-loss/sampling paths;
notebooks were read as source cells, never executed. PROGDIFF reused the earlier
deep read, acquired the official10-page camera-ready and compared its extraction
to v1; current reread covers all Methods and selected evaluation/cost boundaries.
No full Stem appendix/benchmark audit or formal revision diff is claimed.

Actual pixel QA: STFlow formal pp3,5 (Algorithms1–2/Eqs4–9); Stem v1 pp5,6
(forward/reverse Gaussian law, fixed variance, noise loss); PROGDIFF camera-ready
pp3,4,5 (residuals, NNLS and DDPM/reconstruction). Equations were legible and
consistent with the extracted formulas. Only paper method-page pixels were
inspected; no dataset biological image was opened. No installs, author imports,
model/test execution, numeric fitting, server, contacts or shared-index/Git edits.
All acquisition/rendering helpers are finite and exited; worker COMPLETE_STOPPED.
