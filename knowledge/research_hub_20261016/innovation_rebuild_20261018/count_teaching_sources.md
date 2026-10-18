# Count-split teaching: source credit and mathematical limits

Date: 2026-10-18. Status: **COMPLETE_STOPPED**. This is a finite primary-source credit check for the D253 internal construction. It neither selects a scientific mainline nor releases a fit, card, or actual run.

## Credit decision

The closest directly read precedent is **Noise2Self**, not merely a generic analogy. Its single-cell section explicitly splits captured molecules into two groups and predicts each group from the other. Its optimal block predictor also gives the two conditional expectations used here. The separate identity `(P+Q-I)^2 = I-(P-Q)^2` appears exactly in an existing two-projection theorem. Credit both foundations; present the conditional covariance statement below as a task-specific corollary, without a new-theorem or priority claim.

In the sections actually read, I did not locate an explicit formula that **sums the final denoised half-count vectors** together with the full-H conditional covariance identity. This is a bounded observation about those sections, not evidence that the sum or combined result is absent elsewhere. The useful construction can still lie in its concrete RNA-to-image teaching algorithm and information flow.

## Primary sources and exact reading locations

1. **Lehtinen et al. (2018), Noise2Noise: Learning Image Restoration without Clean Data**, ICML/PMLR 80, 2965–2974. [Original paper](https://proceedings.mlr.press/v80/lehtinen18a/lehtinen18a.pdf). Read Section 2, PDF pp.1–2, Eqs.(2)–(6), especially the paragraph after Eq.(5). The source establishes that squared-loss regression retains its population optimum when the input-conditioned target mean is retained. It does not supply this bidirectional sum or a covariance contraction for estimated teachers. The web-rendered primary PDF was read; a local download was skipped at the declared 8 MB reading limit. Experimental sections and supplement were not audited.

2. **Batson and Royer (2019), Noise2Self: Blind Denoising by Self-Supervision**, ICML/PMLR 97, 524–533. [Original paper](https://proceedings.mlr.press/v97/batson19a/batson19a.pdf). Read the definition and Propositions 1–2 (printed525/PDF2), Section3.1 (printed528/PDF5), Section4 (printed529/PDF6), Section4.2 (printed530/PDF7), and partition discussion (printed531/PDF8). Section3.1 expressly uses two random molecule sets and prediction in both directions. Section4 writes `f*_J(x_Jc)=E[x_J|x_Jc]=E[y_J|x_Jc]`; the first equality is the squared-loss conditional-mean optimum, while the second uses the paper's observation assumptions. Proposition1 requires unbiased measurements and conditional independence of noise across the partition. Section4.2 studies optimal mixing with raw observations in that setting; it does not guarantee removal of a fitted teacher's conditional bias. The final half-vector SUM was not located in these read sections. Separate supplementary proofs and the codebase were not audited.

3. **Neufeld, Dharamshi, Gao and Witten (2024), Data Thinning for Convolution-Closed Distributions**, JMLR25(57), 1–35. [Original paper](https://www.jmlr.org/papers/volume25/23-0446/23-0446.pdf). Read Sections2.1–2.2, Algorithm1/Theorem5 (printed3–5), Table2 (printed6), Algorithm2/Theorem13 (printed7–8), Section5.1 (printed13), and AppendixA.1 (printed24). It splits an observation into independent summands using the conditional law appropriate to a convolution-closed family. Table2 uses binomial sampling for Poisson counts, beta-binomial sampling for negative-binomial counts with known shape, and hypergeometric sampling for binomial counts with known trials. Thus generic binomial thinning does not itself establish independent halves under arbitrary count laws. This independence requirement belongs to its validation objective; the projection corollary below does not need it. Other proofs, simulations and code were not audited.

4. **Foulis, Jenčová and Pulmannová (2015), Two projections in a synaptic algebra**, arXiv:1501.06374v1. [Original author manuscript](https://arxiv.org/html/1501.06374). Read the Introduction, the Hilbert-space operator example, Definition4.2, Theorem4.3(i),(ii),(v),(vi) and its direct-calculation proof. Theorem4.3(i) states exactly `(p+q-1)^2=1-(p-q)^2`; parts(v),(vi) give the complementary positive contractions. This is an explicit existing algebraic foundation. It does not discuss count teaching or conditional covariance. Its introduction identifies the Halmos two-subspaces lineage; no claim of first historical occurrence is made here. Remaining sections were not deeply audited.

### Molecular cross-validation and related count-splitting credit

**Batson, Royer and Webber (2019), Molecular Cross-Validation for Single-Cell RNA-seq**, bioRxiv786269, [original landing page](https://www.biorxiv.org/content/10.1101/786269v1). Full text remained inaccessible (403/internal errors); only its abstract plus author code support this entry. The paper-linked [official repository](https://github.com/czbiohub-sf/molecular-cross-validation) was read at commit `04d9df0e59a247200153b3ce38952a086169769f`: README; `util.py:204–263`; `mcv_sweep.py:94–133,138–170`. It implements raw-molecule splitting, optional finite-population overlap correction, transformation/expectation-scale conversion and held-half model selection. At zero overlap the split conserves the original count. At nonzero overlap it counts shared molecules in both halves, so `A+B=Y` fails and our identity cannot be silently reused. This official snapshot supplements, without rewriting, the earlier personal-repository snapshot in `crossfield_sources.json`. Full code and paper results were not audited.

**Neufeld, Gao, Popp, Battle and Witten, Inference after latent variable estimation for single-cell RNA sequencing data**, Biostatistics25(1), 270–287, DOI10.1093/biostatistics/kxac047; [author preprint record](https://arxiv.org/abs/2207.00554). Abstract and accessible primary-text excerpts locate Algorithm1/Proposition1 in Section4.1, which uses binomial thinning under a Poisson assumption for downstream inference. A 22 MB PDF was outside the bounded download; PMC challenged access and EuropePMC XML failed. No full-method read or equation transcription is claimed. The fully read JMLR paper above supports the detailed thinning statements used here.

**Historical pointers only:** Halmos(1969), *Two subspaces*, Trans.AMS144,381–389, [DOI](https://doi.org/10.1090/S0002-9947-1969-0251519-5), and Blackwell(1947), *Conditional Expectation and Unbiased Sequential Estimation*, Ann.Math.Stat.18(1),105–110, [DOI](https://doi.org/10.1214/aoms/1177730497). Original full texts were not successfully acquired. The Blackwell author-works bibliography reproduces its abstract, but it is not used as a substitute for reading the original proof. Do not attribute the present sum or exact identity to these papers on this evidence. The independently checked proof follows.

## Independently checked corollary and conditions

Let `H` be the complete lawful student/context information, `Y=A+B` a finite-dimensional count vector, and suppose `E[||Y||²|H]<∞` almost surely. Define componentwise conditional-expectation operators

`P=E[.|H,A]`, `Q=E[.|H,B]`, `R=P+Q-I`, `D=P-Q`.

Then `PY=A+E[B|H,A]` and `QY=B+E[A|H,B]`, so

`T*=E[B|H,A]+E[A|H,B]=RY`.

By the tower property, `E[T*|H]=m(H)=E[Y|H]`. Conditional-expectation orthogonal projections are self-adjoint and idempotent. Direct expansion yields the already credited identity

`R²+D²=I`.

For every fixed vector `v`, set `X=vᵀ(Y-m)`. Both operators fix H-measurable variables; conditional self-adjointness therefore gives

`Var(vᵀY|H)-Var(vᵀT*|H)=E[(DX)²|H]`.

Polarization gives the full matrix equality

`Cov(Y|H)-Cov(T*|H)=E[(DY)(DY)ᵀ|H] ⪰ 0`.

The proof needs the exact conditional expectations, the same conditioning H in both directions, a common vector support, finite conditional second moments, and `A+B=Y`. It does **not** need independent genes, conditional independence of halves, Poisson counts, or even binomial sampling. Binomial splitting is one implementable count-preserving coupling. With only conditional moments finite, perform the L² argument conditionally on H or localize on H-measurable sets with bounded conditional second moment; do not silently assume unconditional L² integrability. No commutation of P and Q is required. `R` is generally a self-adjoint contraction, **not** a conditional-expectation projection, so calling the whole sum a standard Rao–Blackwell estimator would be imprecise.

A conditional-Poisson latent-intensity interpretation requires an additional observation model. For example, conditional on `(H,Λ)`, independent Poisson coordinates with independent thinning imply `E[B|H,A]=(1-r)E[Λ|H,A]` and the reverse identity. Merely Poisson marginal coordinates with unspecified cross-gene dependence do not establish the vector-half independence needed for that interpretation. None of this extra modeling is needed for the observed-count conditional-mean/covariance result.

## Explicit limits and analytic counterexamples

There is no counterexample to the displayed exact corollary under its assumptions. The following refute stronger interpretations, using algebra only, with no numerical execution.

* **R is not generally a projection; contraction is not per-observation restoration.** Let H be constant, `Y~Bernoulli(1/2)`, and `r=1/2`. The three possible `(A,B)` are `(0,0),(1,0),(0,1)` with probabilities `1/2,1/4,1/4`. The exact sum is `T*=2/3-Y/3`. Its mean is `1/2` and variance `1/36`, versus `Var(Y)=1/4`; `E[(DY)²]=2/9` matches the difference. It is anticorrelated with the original realization. Its benefit here concerns predicting the H-conditioned mean, not recovering this individual observed count.

* **Compressing H can reverse the desired H-conditioned relationship.** Let `H~Bernoulli(1/2)`, `Y=H`, but give both teachers only the constant compression `Z(H)`. The preceding calculation then gives `E[T*_Z|H=0]=2/3` and `E[T*_Z|H=1]=1/3`, whereas `E[Y|H]=H`. Global mean preservation relative to Z is insufficient for an H-only student's target. Full H, or a justified conditional-mean sufficiency property of Z for each teacher, must be explicit.

* **A raw anchor does not remove teacher bias.** Write fitted sum `T_hat=T*+e`; its conditional bias is `b(H)=E[e|H]`. For fixed `α∈[0,1]`, the mixed target `αY+(1-α)T_hat` has conditional mean `m(H)+(1-α)b(H)`. A constant positive offset in either teacher is an immediate counterexample to automatic debiasing. Cross-fitting controls a route of leakage; it does not make b zero.

* **Conditional unbiasedness alone does not preserve the ideal covariance improvement.** In the same Bernoulli example, take the nonnegative directional teachers `t_hat_B(A)=2A`, `t_hat_A(B)=0`. Their sum `T_hat=2A` has mean `1/2` and variance `3/4`, exceeding `1/4`. These are poor estimated teachers, demonstrating exactly why the oracle contraction cannot be assigned to arbitrary fits.

The random split preserves the realized count `A+B=Y`; the predicted SUM preserves its H-conditioned expectation, not its realized mass. Observed-population selection and observation masks belong in the estimand/conditioning contract. An unobserved entry is not an observed zero available for thinning. H must remain lawful at image-only deployment. Cross-fit partitions must respect the intended independent patient/source units; a same-patient training fold can still carry dependence. Exact population squared-loss optima and lower oracle target covariance do not establish finite-sample fitted-student improvement, source transfer, or biological truth.

## Search boundary and frozen evidence

Recovered `knowledge/reading_index.jsonl`, `literature/paradigm_learning_20261016/astra_sources.jsonl`, and the existing `crossfield_sources.json`/`crossfield_templates.md` before new queries. Sixteen targeted web queries covered the named papers, exact two-projection expression, binomial-thinning/bidirectional denoising and conditional-expectation combinations. Only primary author papers/repos support the technical source claims; returned unrelated/secondary hits were not used as evidence. This was not a systematic review, patent search, exhaustive citation search, or universal novelty audit. Root requested closure after the decisive source matches; no further search is queued.

Scratch acquisition manifests pin the two downloaded PDFs, original projection HTML, official selected code and access failures. No raw scientific data, model import, fit, scientific computation, source/test change, server action, app chat, Git action, or canonical/index edit occurred. All writes were confined to these two records and the assigned `work/.../count_teaching_prior/` directory. **STOP: this writer has finished and will make no further edits.**
