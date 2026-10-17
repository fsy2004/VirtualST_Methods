# H&E to native spatial expression: observation, representation and learning

2026-10-17 / D210 / constructive proposal; no implementation, fit or mainline selection.
Owner `/root/he_st_reconstruction`; only this file and its JSON companion are owned.
Requested routing is gpt-6-astra/ultra; this records configuration, not runtime attestation.

## 1. Decision and evidence boundary

Construct a **support-integrated image molecular measure**, learned from raw paired
images and retained counts by an explicit count-allocation/generalized-EM algorithm.
Its output is native-support gene-expression means. The internal fine grid supplies
an image representation and observation operator, not an asserted single-cell map.
The hypothesis is that unpooled, trainable morphology plus correctly assigned weak
supervision can improve native prediction when frozen pooled embeddings and generic
head fitting are limiting. A same-family ordinary-backprop control can refute the
additional solver contribution while leaving useful representation learning intact.

Direct code inspection: `m1_her2st_encoder.py:88-130` extracts one 768D vector in
`torch.inference_mode`; `frozen_kaiko_encoder.py:194-219` freezes all parameters.
The molecular loader consumes that cache; `operator_features.py` builds local,
neighbor and section summaries plus fixed Fourier features; molecular/projective
prepared dictionaries are detached. Their trainable image-side MLP is downstream
of the frozen encoder. This verifies a particular untested frontier, not the cause
of every failure or a claim that all historical work had identical architecture.

The recent ledger is 11 real invocations / 56 fitting objects / 1,940 AdamW updates
on the same eight adaptive HER2ST cases, not the whole-project lifetime total.
Molecular teaching loses raw primary on all four scored source groups. Allocation
improves mean primary by 9.3725%, only two of four sources; 90.3506% is attributed to
observed mass, and tree improves flat by only 0.1642%. Relative-moment constructed
learning recovers signed association with both field and direct learners, without
a substantive field advantage. Earlier solver/cap failures remain computationally
unresolved rather than proof of scientific inefficacy. The reconciliation packet
governs the full historical inventory; these examples motivate a changed mechanism.

## 2. Observation and prediction contract

Let H_s be the complete available RGB section, X_s its pixel coordinates/scale,
and i a retained native capture-location ID. A measured count is not a pixel label.
For biological molecular intensity rho_sg(x), a useful physical starting model is
E[Y_sig | rho,c,K] = integral K_si(x) c_sig(x) rho_sg(x) dx.
K describes native capture support, registration and possible diffusion; c includes
capture/sequencing effects. Neither is automatically known from array pitch.
UMI sampling, overdispersion, selected-gene catalogues and retained-spot QC affect
the observable. A zero retained count is observed; an absent entry is not zero.

H reveals nuclear/cytoplasmic morphology, approximate tissue composition, boundaries
and tissue architecture at several scales. Some cell identities and states share
morphology; some RNA variation is image-private. Stain, scanner resolution, section
damage and registration can obscure information. Cell type, cell density and RNA
state are related but are not interchangeable labels. Learned molecular components
below receive no cell-type or causal interpretation without independent evidence.

The delivered estimand is m_ig(H)=E[Y_ig | H, declared assay/catalogue/support
population], for the fit-defined gene panel and source-retained measurement units.
It is not latent absolute RNA, all molecules before capture, or a target patient's
realized library depth. A positive total must be predicted from H; no held RNA,
observed depth, per-target RNA calibration or RNA-derived tissue label is allowed.
Mean capture differences predictable from H may be learned; residual capture and
RNA variation remain irreducible. Transport to a new source needs stability of
this conditional observable mean. A scalar capture model cannot prove that stability.

For Z=E_frozen(H), squared-error risk has the diagnostic decomposition
E||Y-f(Z)||^2 = E tr Var(Y|H) + E||m(H)-E[m(H)|Z]||^2
                 + E||E[m(H)|Z]-f(Z)||^2.
Only the first term is an intrinsic H information limit. Head approximation,
optimization and finite-data generalization additionally affect the final term.
Current negative fits cannot identify or lower-bound the first term. This identity
is explanatory squared-error algebra, not a replacement of the count endpoint.

## 3. Representation and native-support operator

Partition the image domain into disjoint atomic tiles D_j, or nonnegative basis
functions psi_j with sum_j psi_j(x)=1. Define A_ij=integral K_i(x)psi_j(x)dx/a0,
where a0 is the fixed reference area; atomic rates below are counts per a0.
Keep A sparse, nonnegative, versioned and in the same registered coordinate system.
Context crops supply features only: overlapping local/context views never add
another copy of molecular mass. Edge padding is a feature convention, not tissue.
An H/landmark-derived registration distribution may define Abar=E_delta[A_delta];
that is a declared mean operator, not an RNA-fitted alignment or uncertainty interval.

Use a fixed global tiling and retain position-indexed local ViT patch tokens,
instead of one CLS/mean vector. Merge each token with its aligned, coarser context
token using a small shared fusion layer. Use the locally available pretrained
backbone initially, with explicit low-rank updates in selected late attention
blocks. Its earlier parameters remain fixed; gradients must reach the selected
pixel-to-token parameters. No final-embedding cache can implement this update.
Backbone/token access and exact loaded weights require a source-only integration
check; no claim of actual trainable-token runtime readiness is made here.

For token representation z_j, define a_j=exp(u_theta(z_j))>0,
w_jk=softmax_k(v_theta(z_j)), and b_kg>0 with sum_g b_kg=1.
The image molecular measure and native predictions are
lambda_jg = a_j sum_k w_jk b_kg;  V_jk=a_j w_jk;
S=AV;  mu=SB;  t_i=sum_g mu_ig;  p_ig=mu_ig/t_i.
a is expected selected-panel captured intensity per reference area, not cell count;
w and B share molecular profiles across morphologically related local tissue.
Context can change state weights within similar local morphology. K controls a
finite profile cone and is a real approximation restriction, not free expressivity.
The basis/profile representation has permutation and factorization ambiguity;
only evaluated native mu is the immediate prediction target. No identifiability
of fine lambda, cell states or previously unobserved genes follows from spot data.

HER2ST's existing contract does not verify capture diameter or scanner mpp; its
original Array-production wording is ambiguous. A first existing-data comparison
may use an explicitly named fixed pitch-square image-bag A, with rows normalized
to the chosen bag convention. It then tests image representation/learning, not
physical capture integration. Actual capture-footprint claims require a resolved
radius/registration contract. Freeze this choice before new outcomes, without
radius search. Summing already measured native supports is always a distinct
operation from claiming a new physical capture assay at their union.

## 4. A proper observable-mean score with exact missing-entry handling

Use fixed kappa>0 and a working shared Gamma-Poisson frailty:
e_i~Gamma(kappa,kappa), Y_ig|e_i,H~Poisson(e_i mu_ig).
With observed mask M, n_i=sum_g M_ig Y_ig and t_i^M=sum_g M_ig mu_ig,
the parameter-dependent negative log likelihood is
ell_i=(kappa+n_i)log(kappa+t_i^M)-sum_g M_ig Y_ig log(mu_ig).
All-zero rows retain their exposure term; all-missing rows carry no score.
Source/section/spot weights omega_i depend only on declared fitting units and masks.
Fit J=sum_i omega_i ell_i - beta sum_kg log b_kg + lambda_R||Delta_theta||^2.
beta>0 is an explicit profile prior, never a change to observed RNA. Choose kappa,
regularization and the panel from training sources only; match the score across arms.

For any finite true observed conditional mean m, let M0=sum_g m_g and q=m/M0.
Ignoring constants, expected score separates into
-sum_g m_g log p_g + (kappa+M0)log(kappa+t)-M0 log t.
Its unpenalized unrestricted minimum is t=M0, p=q, even when the joint frailty
model is wrong. The total derivative is kappa(t-M0)/[t(kappa+t)]. For M0=0,
the optimum is the zero-mean boundary. This proves mean propriety, not predictive
distribution calibration. Learned finite families/regularization alter projection.
Different gene dispersions and spatial dependence can violate the working joint
law while this mean result remains; patient/source units still govern inference.
p is the normalized conditional count mean, not generally E[Y/n | H,n>0].
Masks restrict the observable population; informative QC/missingness is not cured.

## 5. Complete training algorithm: count allocation and checked block ascent

The latent allocation Z_ijkg has working mean e_i A_ij a_j w_jk b_kg and sums
to Y_ig over (j,k). At old parameters, the exact E-step is
Zhat_ijkg = M_ig Y_ig A_ij a_j w_jk b_kg / mu_ig,
ehat_i=(kappa+n_i)/(kappa+t_i^M).
It allocates observed gene evidence to image atoms/profiles; it is an optimization
auxiliary of the same score, not an RNA teacher, independent label or deployed input.

Do not materialize an N x J x K x G tensor. Set R_ig=omega_i M_ig Y_ig/mu_ig.
Accumulate C=B .* (S^T R), T=V .* [A^T(R B^T)],
and D=S^T[(omega .* ehat)[:,None] .* M]. Dot products can stream gene chunks.
C contains weighted profile-gene allocations; T contains tile-profile allocations.
The exact profile M-step solves, separately for each k,
min_{b_k>0,sum b_k=1} sum_g[D_kg b_kg-(C_kg+beta)log b_kg].
Its solution b_kg=(C_kg+beta)/(D_kg+nu_k) uses the unique scalar root
sum_g(C_kg+beta)/(D_kg+nu_k)=1, nu_k> -min_g D_kg.
Bisection/Newton with a bracket and KKT residual supplies a block certificate.
For a complete common panel D_kg is constant in g and normalized C+beta suffices.
Partial masks require the root solve; applying full-panel normalization is wrong.
This certifies the complete-data Q block, not a general observed-loss B optimum.

After this B update, form E=A^T[((omega .* ehat)[:,None] .* M) B^T].
With old T fixed, the neural M-step increases
Q_theta=sum_jk T_jk(log a_j+log w_jk)-sum_jk E_jk a_j w_jk
        -lambda_R||Delta_theta||^2.
Use full-gradient accumulation over image chunks and a positive diagonal RMS
preconditioner P: d=P grad(Q), so grad(Q)^T d>0 unless stationary. Backtrack a
bounded sequence of step sizes with an Armijo increase check. Accept only an increase of
the SAME full frozen-Q objective; otherwise retain parameters and report a stall.
Recompute observed penalized J after the complete block; it must not increase
beyond floating-point tolerance. This is generalized EM, not an unverified minibatch
EM claim. With deterministic forward passes, Q ascent gives penalized-score descent;
it does not establish global neural optimization, fast convergence or generalization.

Fisher's identity makes the first infinitesimal image gradient identical to direct
backprop at the same parameters. Any useful algorithm increment must come from
finite block updates, exact profile fitting and conditioning, not extra information
or a newly invented gradient signal. Ordinary backprop is therefore indispensable.
Initialize profiles using training-only deterministic diverse count compositions
with explicit prior filling for unobserved entries; these are initial parameters,
never substituted RNA observations. Use small seeded unequal image-logit weights.
Identical profiles and gates cause symmetry trapping. Initialize a to the training
observable panel mean in the fixed A units. Persist this initializer and all costs.
Use log-domain sums/xlogy for structural zeros; never clip positive observed counts.
Empty A rows are invalid measurement mappings. Zero-allocation profiles revert
toward their declared prior and are reported inactive, not renamed biological types.

## 6. Deployment, resources and useful mechanism

Deployment is H + geometry + stored assay/panel contract -> tokens -> V -> AVB.
Store backbone version/hash, selected trainable weights, tokenizer/tiling/fusion,
B, panel order, A construction, fit-only stain/scale transforms, kappa, ancestry,
seeds and fitting report in explicit tensor/JSON state. No target RNA or E-step is
loaded at deployment. Export native mu, optional p and sums of native means for
declared regions; clinical programme summaries are downstream functions of genes.

Beyond image encoding, forward/E-step cost is O(nnz(A)K+NKG+JK), with O(JK+KG)
state plus streamed N x gene-chunk buffers; avoid storing dense pixel x gene maps.
The neural trunk, backward activations and full-Q accept/reject passes may dominate.
Measure tile decoding, all forward/backward/rejected steps, initialization and IO;
do not claim a speedup from low rank or equal update counts alone. Small constructed
work uses CPU; a real token-adaptation card needs a measured tile batch and actual
available GPU/rental-resource authorization. No server job is requested or run here.

The proposed benefit is sharing repeated local morphology across spot mixtures,
retaining spatial image detail, and optimizing its weak native-count supervision
without averaging image features before a nonlinear gene decoder. Conservation
alone is established algebra and previously failed to add substantial utility.
The exact forward/adjoint and masked-profile solver are the concrete algorithmic
construction; materially better finite-data/compute behavior is a hypothesis.
It loses when morphology lacks relevant state, capture/source shift dominates,
registration is poor, the profile cone is too restrictive, or GEM costs more than
well-tuned direct gradients. A successful direct control is a useful starting
method, even if this particular solver or factorization has no additional benefit.

## 7. Next implementable slice and finite discriminators

Propose NEW `src/virtualst/he_st_measure_v001/` with sparse support contract,
masked score/expected-risk identity, streamed E-step, simplex profile solver,
small differentiable image encoder and explicit persistence. Preserve old sources.
First implement these together with the identical forward family using backprop;
no real adapter/config/fit is part of this packet. Then integrate actual unpooled
backbone tokens and a checked gradient path in a disjoint source slice.

Use one small known-law packet, not another audit campaign: (a) four atomic tiles,
unequal supports, two profiles, three genes, a zero count and partial masks; compare
dense enumeration to streamed score/responsibilities, analytic/autograd derivatives,
profile KKT and one full-Q ascent step; (b) a full-panel teacher with fixed oracle
image amplitudes, where an independent tiny convex observed-profile solve bounds
the decoder optimization gap; (c) one pixel teacher with equal pooled summaries
but different within-support morphology, comparing proposed GEM, identical-family
backprop and the destructively pooled control at fixed initialization/budget.
Teacher parameters/means are known; expected-law fractional targets are explicitly
distinct from integer draws. Include a rank-exceeding counterexample as an analytic
losing regime. Judge learning of native means, not recovery of ambiguous factors.
Failure with an oracle signals implementation/solver trouble; successful oracle
and failed pixel learner localizes representation/optimization; success only after
unpooling shows a constructed representation limit, not a real H&E signal theorem.

One prospective real comparison then uses five arms with identical raw pixels,
context, support convention, retained counts/masks, fit panel, split and scoring:
1. Frozen tokens pooled within each encoding window, broadcast to its atoms.
2. Frozen unpooled tokens, same profile family and ordinary backprop.
3. Adapted unpooled tokens, same profile family and ordinary backprop.
4. Identical adapted family/initialization, checked GEM.
5. Strong support-aware unrestricted per-token gene decoder, adapted backbone and
   the same count score: an iSTAR/MIL-like direct transfer with its changed objective
   explicitly declared, not a claimed reproduction of published paper performance.
Arms 1-2 isolate retained image structure, 2-3 adaptation, 3-4 solver, and 3/4-5
the useful profile restriction. Keep context equal: no isolated context-effect claim.
Match declared compute opportunity, give the strong direct control enough capacity,
and record residual stationarity/objective trajectories rather than assuming short
equal step counts are adequate. A fit-only selection rule is shared; no held-PCC
checkpoint selection. Cost-limited unresolved arms remain unresolved, without rescue
of old runs. The old cached baseline can be a historical reference, not causal proof.

The existing eight HER2ST cases permit an explicitly adaptive engineering test;
derive exact section/patient roles from the accepted current identity manifest,
not a copied old alias. Confirm availability of the fixed training-only panel,
including A1's known catalogue limitation. No new cohort/confirmation is implied.
Primary utility stays source-equal native gene count prediction, with raw MSE and
within-section spatial-difference error plus mass/allocation decomposition retained.
Report absolute/relative effects and every source against the strongest current
direct control, with computation. A large localization improvement beyond mass
calibration would matter; mathematical correctness or only a few selected percent
does not establish the intended contribution. Do not invent a numerical bar here.
Only evidence of useful gain justifies a separately frozen independent-source study;
the final scientific mainline and any material data/resource choice remain open.

## 8. Primary sources actually used and what they change

- iSTAR is already a support-aware, unpooled multiscale foundation. Original accepted
  Methods pp6-8 and official `impute.py`/`hipt_model_utils.py` at commit `3cb0e535`
  were directly reread via V009's pinned caches: frozen HViT, local/context/RGB and
  weak aggregate supervision. Code's mean predictions and per-gene scaling have
  exported pixel normalization that recovers spot sums for uniform mask areas.
  Neither token retention nor summation is claimed novel; the change here is the
  raw-count objective and learning solver. No paper reproduction is claimed.
- Morpho-FM v1 Methods cache/MIL/NB sections and official model at commit
  `9ca946b88b83d85b02e262e7d03e919cd05cf795` were reread directly. It learns positive
  instance rates from frozen features and uses observed training size factors.
  This motivates an explicit H-only count-scale contract and strong MIL comparison.
- HyperST formal CVPR2026 Methods 3.2 and `encoder_lora` at official cache commit
  `93ce2379d66ebf0ce186d1ccf2fa9d570f276289` were reread: low-rank qkv updates change
  image representation. TRIPLEX accepted arXiv2403.07592v2 Methods 3.3-3.5 retains
  local tokens with a trainable target encoder and frozen context features. These
  support implementability, not a promised isolated adaptation effect in our data.
- [Dempster, Laird & Rubin, 1977](https://doi.org/10.1111/j.2517-6161.1977.tb01600.x),
  original paper Sections 2-3, equations 2.17 and 3.5-3.10, were read through the
  [university-hosted primary PDF](https://www.maths.usyd.edu.au/u/jchan/GLM/Dempster1977EM.pdf).
  The actual Q-increase condition dictates the accepted-update rule. It supplies
  the general optimization principle; the masked formulas above are our derivation.
  Shepp-Vardi1982 was located as the Poisson imaging precedent; only its indexed
  abstract was readable here, so no detailed Methods or novelty claim relies on it.

This is one complete proposed construction with essential controls, not a selected
mainline or an efficacy result. The JSON records live source pins and read depth.
