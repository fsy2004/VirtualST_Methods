# Positive quadratic native-expression head: primary-source transfer

Status: D239 bounded literature/theory support for LITV003; 2026-10-18. One focal paper; source-only symbolic construction, no implementation, import, test, fit, biomedical input, outcome, server or GPU access. The selected native PSD construction is supplied by the hub; this note supplies foundation credit and mathematical conditions, without selecting another mainline.

## Verified source and actual reading

Ulysse Marteau-Ferey, Francis Bach, Alessandro Rudi. **Non-parametric Models for Non-negative Functions.** *Advances in Neural Information Processing Systems* **33**, 12816–12826 (2020), Curran Associates. The proceedings landing page styles the second author “Francis R. Bach”; its official BibTeX uses “Francis Bach”. [Official record](https://proceedings.neurips.cc/paper/2020/hash/968b15768f3d19770471e9436d97913c-Abstract.html), [paper](https://proceedings.neurips.cc/paper/2020/file/968b15768f3d19770471e9436d97913c-Paper.pdf), [supplement](https://proceedings.neurips.cc/paper_files/paper/2020/file/968b15768f3d19770471e9436d97913c-Supplemental.pdf), [official BibTeX](https://proceedings.neurips.cc/paper_files/paper/10799-/bibtex). Same-study preprint: [arXiv:2007.03926v1](https://arxiv.org/abs/2007.03926v1), submitted 2020-07-08; only v1 appeared in live history. Its repository DOI is 10.48550/arXiv.2007.03926; the official proceedings BibTeX supplies no proceedings DOI. Version equivalence was not assumed.

The main PDF and supplement downloaded successfully and text extraction succeeded. Read: main Sections 2.1, 3, 3.1 and Proposition 4 in Section 5; supplement B.3.2–B.4, B.5 through the dual derivation, and B.10. Main printed pp. 3, 4, 5, 7 and supplement PDF pp. 7–8 (printed 18–19) were inspected as actual page pixels. Text extraction loses superscripts, signs and coefficient layout; pixels govern the equations below. This is selected-method/proof reading, not a whole-paper or experimental-results review. Author code was neither acquired nor executed.

Source-derived facts: Eq. (4) defines f_A(x)=phi(x)^T A phi(x), A PSD. Propositions 1–2 establish nonnegativity and convexity preservation. Eq. (6) combines nuclear and squared Frobenius penalties. Theorem 1/Eq. (7) gives a PSD kernel-product representer; Proposition 3 uses an empirical feature basis. B.3 proves compression onto the training-feature span without increased spectral penalty. Proposition 4/B.10 expresses linear integration as Tr(A W_p), W_p=integral phi phi^T p; B.10 Remark 9 extends to linear functionals. These are known foundations for the construction below. The source itself acknowledges earlier quadratic/SOS formulations in its pp. 3–4 footnote; this packet makes no first-in-literature claim and does not expand that bibliography.

**Printed normalization caveat:** main Eq. (6) shows lambda_2 ||A||_F^2, while supplement B.5 Lemma 5 uses (lambda_2/2)||A||_F^2, consistent with its displayed conjugate. Do not transfer numerical coefficient names between those displays. This note explicitly uses lambda_F/2 throughout; it does not claim an author-issued correction.

Raw sources/text/page renders remain only in ignored `work/cross_domain_literature_20261016/v013_native_psd/positive/`. Byte hashes, exact locators, read depth and access/rights observations are in `literature/cross_domain_20261016/v013_native_psd/positive_sources.jsonl`. Neither the inspected proceedings page nor paper supplied a redistribution license. The arXiv record links its non-exclusive distribution license to arXiv, which is not treated as a grant to redistribute the PDF. Only original paraphrase, metadata and task-specific deductions belong in the versioned packet.

## Native task construction — deductions in this packet

Let j index image atoms, i native observed supports, g a fitting-defined gene panel, and p(i) the independent fitting patient. W_ij is the declared, fixed nonnegative native observation operator. Its units and normalization must match the observed target: a sum and a mean are different measurement operators. No fine-scale expression truth is supplied by the aggregation identity. Image features and any learned preprocessing use the fitting partition only; deployment receives H&E, lawful geometry and saved fitting state.

For a fixed feature map z_jg in R^d_g, use

\[
 m_{jg}=z_{jg}^{\mathsf T}Q_gz_{jg},\quad Q_g\succeq0,
 \qquad \mu_{ig}=\sum_j W_{ij}m_{jg}
             =\langle Q_g,S_{ig}\rangle_F,
 \quad S_{ig}=\sum_jW_{ij}z_{jg}z_{jg}^{\mathsf T}.
\]

Both m and mu are nonnegative because each summand is nonnegative. Signed W destroys that implication. W or z depending on the head variables invalidates the fixed-feature affine-head argument.

For common features z_jg=phi_j in R^d, compute **one** S_i=sum_j W_ij phi_j phi_j^T and obtain mu_ig=Tr(Q_g S_i). The sum has to be formed from outer products of individual atoms. Replacing it by the outer product of the pooled feature changes the estimator:

\[
\sum_jW_{ij}\phi_j\phi_j^{\mathsf T}
\ne (\sum_jW_{ij}\phi_j)(\sum_jW_{ij}\phi_j)^{\mathsf T}
\]

in general. For normalized W, their difference is the weighted feature covariance. Thus the common second moment retains within-support variation while pooled-feature squaring introduces a different set of cross-atom products.

If z_jg=R_g phi_j with **fixed** R_g, reuse S_i via S_ig=R_g S_i R_g^T and mu_ig=Tr(R_g^T Q_g R_g S_i). A nonorthogonal or rectangular R_g changes the induced trace/Frobenius regularizer and the attainable effective matrices; absorbing it into Q must preserve those restrictions. Arbitrary learned gene-conditioned features require S_ig, or an explicitly equivalent structured computation. They do not inherit a gene-independent moment cache. Any cache must be invalidated after its features change.

For E nonzero W entries, N native supports, J atoms and G genes, dense common-moment assembly costs O(E d^2), storage O(N d^2), and evaluating every head O(N G d^2), in addition to feature extraction and the Q storage O(G d^2). Independent gene features cost O(E sum_g d_g^2) for assembly and O(N sum_g d_g^2) storage if cached, plus their feature-generation cost. Fixed transforms add their multiplication cost. Streaming and symmetry can change constants/storage, not remove an unproved gene or d factor. No runtime advantage is established here.

## Convex raw native loss, with patient weighting

Let O_p be the nonempty set of valid native (i,g) fitting labels from patient p. Set a_ig=1/(P |O_p|) for (i,g) in O_p, or use another frozen weighting whose total mass per patient is 1/P. Masks and normalization are determined before head fitting. The following is half the patient-weighted raw MSE plus explicit penalties:

\[
\min_{Q_g\succeq0}\ F(Q)=
\frac12\sum_{(i,g)\in O}a_{ig}
  (\langle Q_g,S_{ig}\rangle-y_{ig})^2
+\lambda_T\sum_g\operatorname{Tr}Q_g
+\frac{\lambda_F}{2}\sum_g\|Q_g\|_F^2,
\qquad \lambda_T,\lambda_F\ge0.
\]

The displayed patient normalization defines this symbolic objective; it must be reconciled with the final implementation's exact gene/mask reduction rather than silently substituted. Raw y and raw mu stay in the observed native assay units; logarithms, positivity floors or output clipping are different objectives/model classes.

For fixed S, each residual is affine in Q. The nonnegative weighted squared loss, linear trace penalty, quadratic Frobenius penalty and PSD feasible cone are convex. In finite dimension, lambda_T+lambda_F>0 makes this continuous objective coercive on the PSD cone, so a minimizer exists. With lambda_F>0 it is strongly convex and the Q minimizer is unique. Trace alone does not imply uniqueness; no-penalty existence/uniqueness needs a separate argument. Patient weighting changes the empirical target and prevents label-rich patients from dominating merely through label counts; it supplies no independent-patient generalization theorem.

On the PSD cone, ||Q||_*=Tr(Q). Trace penalization can shrink spectral directions to zero; it does not prescribe a particular rank. Squared Frobenius penalization is sum_k eigenvalue_k(Q)^2 and gives strong convexity when its coefficient is positive. With Q=B B^T and columns b_l,

\[
 m_{jg}=\sum_\ell(b_\ell^{\mathsf T}z_{jg})^2,
 \quad \operatorname{Tr}Q=\|B\|_F^2,
 \quad \|Q\|_F^2=\|B^{\mathsf T}B\|_F^2
                =\sum_{\ell,k}(b_\ell^{\mathsf T}b_k)^2.
\]

This is the algebraic squared-activation-network equivalence; Frobenius-on-Q is quartic in B and is not ordinary weight decay on B. A factor width at least d spans every d-by-d PSD head; smaller width restricts rank. The factorized-training comparison is owned by another helper; algebraic equivalence supplies no optimizer equivalence or global end-to-end result. Updating image features changes S and makes the joint learning problem nonconvex. This packet proves only the fixed-feature head statement.

PSD also permits signed cross terms. For z=(z_1,z_2), Q=[[1,-1],[-1,1]] is PSD and m=(z_1-z_2)^2. Its negative cross coefficient supports cancellation while preserving global nonnegativity. A diagonal PSD restriction or an entrywise nonnegative coefficient restriction removes parts of this model family. Nonnegative output therefore does not require every interaction coefficient to be nonnegative.

## Nonnegative boundary and grouped representer limits

Q PSD permits Q=0 and exact zero outputs. Q positive definite gives a strictly positive quadratic form only for nonzero z; it still gives zero at z=0. Adding epsilon I gives a floor epsilon ||z||^2, not a constant floor unless features have a declared nonzero lower norm, such as an appended constant. A mandatory strictly positive floor excludes the zero head and changes the accepted family. The source's “positivity” statements use nonnegative inequalities.

For fitting supports define V_g=span{z_jg: W_ij is nonzero for some fitting i}, with orthogonal projector P_g. Then P_g S_ig P_g=S_ig. Replacing Q_g by P_g Q_g P_g preserves every fitted mu, preserves PSD, and does not increase trace or Frobenius norm. Consequently an optimum can be chosen in V_g; with lambda_F>0 the unique optimum is supported there. This is the native finite-atom compression argument, following the source's compression principle. It does **not** identify V_g with the span of pooled support means or bound its dimension by the number of native labels.

A symbolic counterexample rules out that shortcut: one grouped observation S=I_2/2 with target y and objective (Tr(Q S)-y)^2/2 + lambda_T Tr(Q) + lambda_F ||Q||_F^2/2, lambda_F>0, has the unique solution Q=q I_2, where q=max(0,(y-2 lambda_T)/(1+2 lambda_F)). When y>2 lambda_T it has rank two despite only one native observation. This is an analytical example, not a numerical fit. The source's point-observation representer and its observation-count discussion must therefore be rederived for the grouped operator actually used.

The grounded increment is an exactly aggregatable, nonnegative native mean with a convex fixed-feature head and signed within-atom interactions. Accuracy, useful resolution, identifiability of atom expression, cross-patient transfer, faster fitting, and a global joint-training guarantee remain unestablished. The hub's separate FISTA and variable-projection notes own solver and outer-derivative details.

Completion receipt: the assigned two new files are the only versioned writes. All source-acquisition/render commands are terminal; no children were spawned. ALL writers/helpers/processes for this subtask STOPPED after final delivery. Old packets, canonical files, common indexes, source code/tests and Git state were not edited by this helper.
