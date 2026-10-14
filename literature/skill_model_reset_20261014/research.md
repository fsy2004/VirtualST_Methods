# Structured molecular-state inference: primary-source construction note

2026-10-14. D158; requested `gpt-6.1-sol/ultra`, runtime identity unattested. Scope is mathematical construction and selected primary reading, with no model execution, scientific arrays, tests, fit, server invocation or efficacy finding. The final mainline remains unselected. Source identities, read depth and access limitations are in `research_sources.jsonl`; actual query/acquisition counts are in `research_search.json`.

## Construction recommendation

Develop an **H&E-conditioned joint molecular-state solver with a panel-independent state and native-count gene queries**. Its useful hypothesis is that sharing one image-conditioned, structured state across spatial locations and heterogeneous observed gene panels can improve native spatial-mean prediction or data efficiency at matched resources. A state can be queried for genes without changing the mathematical state definition. This makes the proposed inference behavior concrete. Whether it beats explicit prediction is unknown.

The mechanism should reside inside the state equation: histology changes the driving term, nonlinear molecular compatibility and spatial coupling; an implicit solve jointly reconciles them. Public molecular structure constrains a small anchored state rather than serving only as another input embedding. Training handles measured genes as observations of the same state and preserves missing-panel masks. Count queries expose the requested assay/support mean and a numerical error budget. An extra GNN, a GRN penalty on an otherwise unchanged regressor, or the word equilibrium alone does not establish this contribution.

This is a task-specific transfer of established structured prediction and implicit learning. MON, DEQ, IGNN and ICNN already supply major foundations. Their existence supports construction and sets strong direct controls; it does not decide whether a carefully changed VirtualST method is useful or new. Root separately investigates newer program-space methods and monotone IGNN work; this finite package cannot establish priority against those sources.

## What CellOracle actually changes

[CellOracle, Nature 2023](https://www.nature.com/articles/s41586-022-05688-9), Methods, builds candidate TF-to-target edges from motifs and accessible regulatory regions or promoter priors. Cluster-specific regularized linear RNA models refine their weights. Perturbation propagates a change through the fitted network, clamps the perturbed coordinate, checks nonnegative expression, then compares the resulting shift with observed neighbors to project a cell-identity direction. The default is three propagation rounds; the paper warns that more rounds can diverge. Its intended output is a direction within the existing cell-state trajectory, rather than accurate absolute perturbed expression. The source also states that absent states cannot be analyzed.

Pinned [official simulation source](https://github.com/morris-lab/CellOracle/blob/7948870a3b70f7d228e54734e1fa9ed3291fc23b/celloracle/trajectory/oracle_GRN.py#L22) confirms finite multiplication, resetting intervention coordinates and clipping negative reconstructed expression. It is not an equilibrium solve with a general convergence certificate. The useful analogy is **a new computational operation on molecular structure**. In VirtualST the authorized operation is image-conditioned state inference and gene querying; observational H&E does not inherit identification of true causal knockout responses. CellOracle's software license is modified Apache for noncommercial academic purposes, not ordinary unrestricted Apache.

## Closest direct histology treatments

| Source and actual depth | Occupied mechanism | Remaining constructive distinction |
|---|---|---|
| [HistoGPA v1, 2026-07-27](https://arxiv.org/html/2607.24364v1), complete Methods and selected results | Slide context gates patch features and modulates scGPT gene embeddings before attention; an MLP predicts a fixed gene panel. | Joint solution of a structured state; panel-independent querying; proper native-mean target with heterogeneous observed panels. Context and gene priors themselves are already occupied. |
| [STAG final MedIA 2026](https://www.sciencedirect.com/science/article/pii/S1361841526002756), abstract plus pinned official model/train/docs | Query/neighbor branches, hypergraph context, cross-modal alignment and gene semantics are described. Docs specify histology deployment. | Solving an image-conditioned molecular constraint system differs from auxiliary neighbor training, but must beat its architecture with matched information. Final main mathematical text was not accessible. |
| [HESpotEx, Nature Computational Science 2026](https://www.nature.com/articles/s43588-026-00992-0), abstract, selected cached supplement and pinned model/training source | RNA graph autoencoder supplies latent supervision; image latent prediction and spatial graph decoding predict expression. The explicit inference branch uses image, adjacency and nuclei count. | A joint state defined by nonlinear molecular compatibility, heterogeneous gene observations and an implicit solve differs from latent alignment plus a fixed decoder. RNA latent supervision during training is not RNA input at deployment. |

Two source-level reproducibility issues affect control preparation. In STAG's pinned [text model](https://github.com/MCPathology/STAG/blob/7d5686cf6fbebe943757b521363ff5a2dc72bba0/2D/models/models/model_Hypergraph_Text.py#L155), text-conditioned features are immediately overwritten before decoding. In HESpotEx's pinned [training loop](https://github.com/wwYinYin/HESpotEx/blob/c3964aac60de9332c5cb2c7582829f2ba983fae5/train.py#L159), checkpoint selection uses test PCC despite an optional validation loader. These are static-source findings, not executed reproductions or proof of how every published experiment ran. A future comparator must document faithful architecture, repaired validation selection and any source discrepancy; it cannot exploit these issues to weaken the opponent.

**Target deduction:** HistoGPA Eq.6 weights positive observed expression by three. In general, minimizing `E[w(Y)(a-Y)^2|H]` gives `a=E[w(Y)Y|H]/E[w(Y)|H]`, not `E[Y|H]`. A native-mean comparison should use a proper mean objective for every method or explicitly report the target difference. This is elementary loss algebra, not an observed prediction defect.

## Mathematical form worth constructing

Let `H` include all authorized histology features, positions, declared assay and spatial support. Let `z=(z_1,...,z_n)` be a fixed `K`-coordinate molecular-program state for the image; its program universe and spatial graph do not depend on which genes the user requests. Let `L_H` be sparse program compatibility rows informed by public regulatory structure and histology, and `D_H` sparse spatial difference/transport rows built without target RNA. A concrete smooth form is

\[
\Phi_H(z)=\frac m2\|z\|^2+
 \sum_e a_e(H)\rho_e((L_Hz)_e+t_e(H))+
 \frac12\|D_Hz\|^2,
\qquad
F_H(z)=\nabla\Phi_H(z)+S_Hz-b_H=0.
\]

Require `m>0`, `a_e>=0`, convex smooth `rho_e`, and `S_H^T=-S_H` fixed with respect to `z` during a solve. Smooth softplus-type or convex robust penalties produce state-dependent curvature. Histology may nonlinearly parameterize all permitted coefficients. Context conditioning therefore changes both the forcing and the internal correction. A generic unrestricted state-dependent message function is excluded unless its symmetric Jacobian is controlled.

Gene `g` reads the canonical state through a public-prior-derived query `q_g` and a declared-assay mean decoder, for example

\[
\mu_{ig}=\operatorname{softplus}(a_g(H)+q_g^\top z_i^*).
\]

Train with the observed count mask using a proper mean loss such as `mu-y log(mu)`, patient-balanced aggregation and a training-only preprocessing/reference boundary. This quasi-likelihood mean target does not require a true Poisson law. Unassayed genes are missing observations, not zeros. An offset is allowed only if available from authorized deployment inputs; target RNA library size cannot be quietly supplied. Assay-dependent captured-count means do not identify underlying transcript abundance without an exposure model.

Public structure can define sparse compatibility directions and gene-query anchors. It should not be equated with a proven tissue GRN. Free latent rotations destroy named-program interpretation; fix meaningful anchors or limit adapters if program interpretation is claimed. A skew matrix cannot directly represent an arbitrary directed GRN: antisymmetry introduces paired opposite interactions. Start with the meaningful compatibility operator; retain `S_H` only if its distinct asymmetric response earns a task role. A nonzero skew term is not itself a novelty point.

**Panel contract:** request different gene subsets from the same state and decoder; do not rebuild the state graph from each requested panel. Training on heterogeneous assays can transfer to a gene whose outcomes were measured in other training sources. A gene never measured anywhere in training has unidentified gene-specific scale unless a stronger shared-prior model supplies it; zero-shot accuracy remains a separate hypothesis. Missingness depending on unobserved expression also needs an explicit selection model.

## Established foundations and exact absorption

[MON 2020](https://papers.nips.cc/paper/2020/file/798d1c2813cbdf8bcdb388db0e32d496-Paper.pdf), Theorem1/Proposition1/Eq.5, converts a prox fixed point into a monotone inclusion and parameterizes `W=(1-m)I-A^TA+B-B^T`. It derives forward/backward splitting, including convergent alternatives to unstable naive iteration. The pinned official code implements this decomposition and separate implicit backward solves. Existence/uniqueness and this parameterization cannot be claimed as new.

[DEQ 2019 v1](https://arxiv.org/pdf/1909.01377v1), Sections3.1-3.2, solves a fixed point by root finding and differentiates through its Jacobian using matrix-vector products. Memory is independent of unrolled depth, not independent of image size, state dimension or solver workspace. Arbitrary DEQs do not inherit unconditional existence, uniqueness or fast convergence.

[IGNN 2020](https://proceedings.neurips.cc/paper/2020/file/8b5c8441a8ff8e151b191c53c1842a38-Paper.pdf), Sections3-4, already defines graph representations by nonlinear equilibrium, handles heterogeneous relations and supplies Perron-Frobenius/contraction sufficient conditions with projected training. A graph, repeated messages and implicit gradients are established machinery.

[ICNN 2017](https://proceedings.mlr.press/v70/amos17b/amos17b.pdf), Sections3-4, already permits input-conditioned convex energy minimization for structured prediction and imputation. Convexity applies to inference inputs; parameter training remains nonconvex. With `S_H=0`, the proposed solver belongs to this broad established energy-inference family.

**Our deductions:** if `Phi_H` is quadratic, its coefficients and `S` are constant, `b_H=B x+c` is affine, and decoding is linear, then `z*=(Q+S)^{-1}(Bx+c)` folds exactly into one affine predictor. With a nonlinear output activation, it is an affine head followed by that activation. Image-dependent coefficients avoid this fixed linear absorption but may be represented by an ordinary conditional network. Nonlinear compatibility supplies adaptive state correction, yet universal feedforward approximation means no claim that explicit networks cannot represent the mapping. The case for a solver must be finite-data sharing, task behavior, numerical control or measured cost at matched quality.

The proposed task difference is the combined contract: one canonical molecular state, image-conditioned structured compatibility, proper heterogeneous native-count observations, and query-sensitive numerical work. Each component has prior art. Their useful integration and any new algorithmic correction remain to be demonstrated against direct MON/IGNN and explicit query controls.

## Correctness assumptions and elementary consequences

For fixed `H`, `Phi_H` is `m`-strongly convex and the skew term contributes zero to `(z-v)^T S_H(z-v)`. Thus `F_H` is strongly monotone. In finite dimensions, with the displayed everywhere-defined continuous coercive form, a unique root exists. Smoothness gives `sym J_F >= mI`, so `||J_F^{-1}||_2<=1/m`. This is standard monotone analysis applied to the proposed parameterization; no new theorem is claimed. A nonsmooth variant requires a monotone inclusion and different derivative treatment.

For approximate state `z_tilde` with residual `r=F_H(z_tilde)`, Cauchy-Schwarz and strong monotonicity give

\[
\|z_{\rm tilde}-z^*\|\le\|r\|/m,
\qquad
|\mu_g(z_{\rm tilde})-\mu_g(z^*)|\le L_g\|r\|/m.
\]

For the softplus linear query, `L_g<=||q_g||` over the selected spot coordinates. This is a bound on numerical approximation of the fitted model. It is not a biological accuracy bound, uncertainty interval or guarantee against distribution shift.

A cheaper query-specific diagnostic uses `J_F(z_tilde)^T lambda_g=grad_z mu_g(z_tilde)` and first-order output error `lambda_g^T r`; the sign is the approximate prediction minus the exact-solve prediction. Its rigorous remainder needs bounds on Jacobian/output curvature and the state error. It is not automatically a certificate. The root agent traces goal-oriented residual ancestry. Prefer the conservative `L_g||r||/m` check when those bounds are unavailable. Many per-gene adjoints can cost more than one tighter primal solve; reuse low-rank queries/Krylov information only when actual cost supports it.

**Counterexample to an attractive shortcut:** a skew matrix that changes with state need not preserve monotonicity. Put `S(z)=[[0,-z1],[z1,0]]`. Then `S(z)z=(-z1*z2,z1^2)`. At `z1=0`, the symmetric Jacobian of `m z+S(z)z` has diagonal `(m-z2,m)` and becomes indefinite for `z2>m`. Keep skew conditioning H-only or dominate the additional symmetric derivative explicitly.

Uniform `m`, bounded coefficients and a stable graph construction are needed for cross-image sensitivity bounds. Discontinuous k-nearest-neighbor changes and image-generated large couplings do not automatically preserve such bounds. Small `m`, stiff compatibility or large skew terms can make practical solves slow despite uniqueness. Strong convexity permits only one modeled state per fixed image; multimodal biological alternatives must be represented as uncertainty or a separately justified mixture, not mislabeled as multiple equilibria.

## Solver direction and the smallest future discriminator

```text
CONDITION(image, coordinates, assay/support, public prior):
    build canonical anchored state schema and H-only sparse coefficients
    provide F(z), Jv and J^T v without dense Jacobian construction
SOLVE:
    warm-start from image forcing; use an appropriate monotone method
    take matrix-free damped/Newton-Krylov or splitting steps with safeguards
    monitor actual F residual, iteration ceiling and conditioning diagnostics
QUERY(requested genes):
    read the same state; use conservative numerical output bounds
    optionally refine state or selected adjoints for stringent gene tolerances
TRAIN(observed patient/gene masks):
    compute proper mean loss; solve J^T lambda = grad_z loss
    gradient_theta = direct loss gradient - lambda^T partial_theta F
    record primal/adjoint residuals and derivative approximation
```

Method choice must match proven conditions: conjugate gradients cannot be applied directly to a general nonsymmetric Jacobian with skew coupling; use an appropriate nonsymmetric linear solver or a justified transformation. Global Newton convergence is not implied by strong monotonicity alone. With a known Lipschitz constant, a sufficiently small forward step is a conservative baseline; stronger splitting/preconditioning is a computational design task.

After the root freezes a concrete method and authorizes implementation, one small existing public-data discriminator should compare the same encoder/prior/information and patient partitions: explicit nonlinear gene query; direct generic monotone/implicit graph transfer; linearized structured solver; proposed nonlinear task-specific solver. Compare native mean prediction with proper losses, a predeclared heterogeneous-panel condition and real wall-time/memory. If public-prior structure is credited, add a matched permuted-prior contrast. A short fixed-depth unroll is useful when solver-specific benefit is claimed. Avoid a large validation expansion before this distinction survives. Stop or simplify if the explicit/query or direct MON control explains the benefit, the state bypass dominates, or extra solve cost removes practical value.

## Access and boundaries

This package used 12 search queries of 16, eight admitted method lineages and selected scientific-core reads only; strict complete-core reads are zero. Seven new payload files total 7,080,564 bytes: four useful mathematical PDFs, one useful HistoGPA HTML, one 3,038-byte Nature denial shell, and one 3,141,270-byte misidentified PH2ST PDF. The latter was initially named `stag_v1.pdf`; verified arXiv metadata shows different authors/title, so it supplies no STAG evidence and was not substantively read. It is retained only as acquisition provenance. A CellOracle author-lab request was stopped after exceeding the 20 MiB cap, with no saved file; the client read a 20 MiB plus one-byte prefix to enforce the cap. CellOracle Methods were read through the web source instead. HESpotEx's existing cached supplement was reused; its cached publisher HTML lacks the main Methods. Four official repositories were pinned using 12 metadata requests; 14 small source/license files total 193,121 bytes were acquired separately. These are ignored reading material, not copied implementation.

No paid access, account terms, data, weights or runtime installation was used. MON and STAG repositories expose no declared license in queried metadata; HESpotEx is MIT; HistoGPA v1 is CC BY-NC-ND 4.0. Unknown paper/repository terms are retained as unknown and must be checked before redistribution/code reuse. No completeness, reproduction, new theorem, causal biology, performance or publication-level claim is established.
