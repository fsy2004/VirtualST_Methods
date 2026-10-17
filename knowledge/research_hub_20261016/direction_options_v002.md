# Macro-algorithm options for the user's direction choice

2026-10-17 / HUB011. Discussion only: no mainline choice, experiment, source slice,
configuration, acquisition or fitting release. The user asks whether prior validation
had useful effects and requests several large algorithm ideas with coherent modules.
This expands the two-option v001 discussion; its evidence and proposals are preserved.

## Measured starting point

Exact sources: native_micro_actual_result_v010.json and
native_micro_v002_actual_result_v010.json in this directory, sealed in ffab6268.

| Adaptive screen | Frozen MIL mean raw MSE | Profile BP | Observed solver |
|---|---:|---:|---:|
| v001 | .5812506006 | .4025114228 | .9698622042 |
| v002 | .9885020172 | .5761043133 | .5320883722 |

v002 prospectively fixed primary mean case-relative reduction45.1366%, all4wins,
TARGET_MET; planned BP40.0471%. These are means of case-relative reductions,
not percentages computed from the table's mean MSEs. Old four-step BP remains
absolutely better than new observed in each held case. New observed-over-BP
mean7.6380%/median1.7421%; effects are heterogeneous. The positive pipeline signal
does not identify a solver-only benefit. Raw fitting MSE is UNKNOWN_NOT_COMPUTED.
Overfitting, finite-family projection and source/measurement effects remain hypotheses.
Same8adaptive HER2ST cases, one cohort, sampled supports,128genes, one seed;
all arms TIME_LIMIT. No independent confirmation or fine-resolution truth.

## A. Native-mean-anchored joint molecular generation

Useful capability: generate coherent spatial/gene variation conditional on H&E,
while retaining an explicitly trained native-count conditional mean for prediction.
The target changes from a finite profile point decoder to a joint conditional count
law. A representative construction is z~p_psi(z|H), positive local intensity
lambda_jg=m_theta,jg(H)*exp(v_jg(z,H))/E[exp(v_jg(z,H))|H], followed by a declared
count observation law on A*lambda. Thus E[A*lambda|H]=A*m_theta(H) when the
normalizer exists and is evaluated correctly. A Gaussian log-intensity model admits
an analytic normalizer; richer flows require a controlled integration approximation.
This equation is a proposed construction, not an established fitted model or theorem
about real counts. Biological and technical residual variation are not identified.

Connected modules: trainable local/context image encoder; shared molecular structure
plus shrinkable gene-specific mean residual; correlated latent spatial/gene generator;
native observation/mean anchor. Fit likelihood or a justified variational objective
alongside the declared mean-risk term using fitting-patient RNA. Any RNA encoder is
training-only. Save encoder, mean decoder, generator, observation parameters, panel,
transforms and support convention. Deploy from H&E/geometry/saved state only; compute
the mean directly and draw conditional samples separately. No target-RNA conditioning.

Potential value: reuse gene/spatial dependencies without forcing all genes into a
fixed profile cone. Generative realism alone cannot improve the optimal MSE point
forecast; benefit must arise from learned structure, data efficiency or a separately
validated distributional capability. Compare matched direct mean decoder, current
adapted BP, STFlow and program-space diffusion under aligned targets/information.
If the generator adds cost without transferable predictive/distributional benefit,
retain the useful mean learner and remove that mechanism. Larger paired collections
would likely be needed; current four fitting cases cannot establish this capability.

## B. H&E-conditioned molecular function with explicit observation operators

Useful capability: one image-conditioned function serving declared capture supports,
resolutions or measurement conditions. Proposed object:
mu_pig(H)=integral K_pi(x)*c_pg(x)*lambda_theta,g(H,x) dx.
K describes observation support, c declared assay effects under an explicit scale
convention. The substantive change must be a shared H-conditioned function trained
across genuinely different observed supports/protocols, not merely rewriting A*lambda.

Modules: boundary-sensitive image field; explicit support/measurement operator;
multi-support training with a common function; constrained source/scale treatment.
Fit on paired images/counts with actual geometry/protocol metadata. Save field,
operator conventions and observation parameters. Deployment uses H&E, geometry and
any protocol input explicitly approved in the chosen task; no target RNA. Native
output is expected observed captured count under the specified protocol.

Potential value: transfer across sampling designs and consistent aggregation.
Same-protocol disjoint support sums can be made additive. That identity alone does
not establish fine-scale accuracy. High-resolution claims need independent measured
high-resolution outcomes. Arbitrary unknown platform capture scale is unrecoverable
from H&E alone. H&E-only prediction differs from ST-assisted reconstruction.
Compare iSTAR-style native MIL and a matched discrete field/operator without the
changed cross-observation training. This route has the greatest data/metadata burden;
without appropriate observations, narrow to known protocol/coarser-support prediction.

## C. Reference-grounded retrieval with learned correction and fallback

Useful capability: exploit a fitting-only molecular reference bank while protecting
new patients whose morphology is poorly represented. Proposed mean:
mu_g(H)=softplus[b_g(H)+w(H,g)*t_g(H,R)+d_g(H,R)], where R contains only permitted
training references, t is gene/context-conditioned soft retrieval, w controls reliance,
and d is a nonlinear learned discrepancy. A true no-reference branch is trained by
reference dropout. Its gate predicts expected predictive usefulness, not a calibrated
out-of-distribution certificate. Same-patient/alias references must be excluded from
the relevant held-patient training tasks.

Modules: trainable image/molecular metric; context/gene-conditioned bank access;
nonlinear correction; mismatch-aware fallback. Train with native expression risk and
fitting-patient reference exclusion. Save encoder, bank/index, decoder, gate, panel
and transforms; inference uses new H&E and the fixed permitted bank, never new RNA.
Using external scRNA/ST would be an additional information contract, not free data.

BLEEP is a substantive retrieval foundation. Previous H12 SOFT frozen-H reference+
affine residual lost (.309542 versus.230062), so a generic retrieval-plus-residual
relabel is insufficient. The proposed changed metric, correction and bank-exclusion
learning are untested here. Compare BLEEP and direct adapted prediction with matched
reference/information budgets. Novel states absent from the bank are a likely losing
regime; fallback must show benefit in such cases rather than merely report uncertainty.

## D. Patient-risk-driven structural sharing and capacity allocation

Useful capability: improve new-patient prediction with fewer paired training patients.
For shared molecular decoder B, image function u and gene residual r, use
mu=A*softplus(B*u_theta(H)+r_theta(H)); learn low-dimensional penalties for residual
and image-adapter groups by predictive risk on OTHER FITTING patients. This replaces
fixed structural freedom/training-loss-only selection with patient-level risk learning.

Modules: shared molecular representation; shrinkable gene residual; restricted image
adapters; patient-level outer learning of a small number of shrinkage/initialization
parameters. Inner fits use training patients; outer RNA is also training information.
Freeze the learned rule, refit on fitting patients and save all preprocessing/panel,
weights and shrinkage parameters. New-patient deployment has no RNA adaptation.

Compare ordinary patient-level early stopping, regularized adapted unrestricted MIL
and a matched shared+residual decoder. This route can be a main contribution if its
finite-data benefit is substantial; it can also be the training mechanism for A or C.
It is not standard new-task labeled MAML adaptation. Too few independent patients
can make outer learning unstable; keep parameter count small and seek broader lawful
paired data only after the user selects a direction. No current data acquisition.

## Source reading and bounded search

Live web queries on2026-10-17 included: 'histology spatial transcriptomics prediction
generative diffusion retrieval 2025 2026 STFlow THItoGene'; 'histology spatial gene
expression prediction retrieval generation 2025 2026'; 'spatial transcriptomics
histology neural field multi resolution 2025 2026 prediction'; 'BLEEP spatial
transcriptomics prediction histology image expression retrieval paper 2023';
'histology spatial transcriptomics neural operator implicit neural representation
continuous field resolution prediction'; 'patient histology gene expression
meta-learning'; and source-title lookups. This is a bounded option-building refresh,
not a systematic search, exhaustive competition audit or novelty certification.

- STFlow arXiv2506.05361v1, live Methods3.1-3.3/Algorithms1-2:
  https://arxiv.org/html/2506.05361v1 . Joint slide conditional generation already
  exists; no original result independently reproduced and no causal interaction claim.
- Program-space Diffusion arXiv2608.14330v1, live Methods2.1-2.4:
  https://arxiv.org/html/2608.14330v1 . Fixed training-fold cNMF/program-space DDPM
  and Pearson-residual target are prior work; native-count mean anchoring is a
  proposed distinction, not proof of novelty or advantage. Earlier project reading
  depth is recorded in the literature registry; this refresh does not replace it.
- BLEEP NeurIPS2023 official abstract read:
  https://proceedings.neurips.cc/paper_files/paper/2023/hash/df656d6ed77b565e8dcdfbf568aead0a-Abstract.html .
  Existing retrieval foundation; no fresh full-code audit.
- iSTAR original PubMed abstract read, publisher web route unavailable:
  https://pubmed.ncbi.nlm.nih.gov/38168986/ . Earlier pinned Methods/code depth in
  knowledge/cross_domain_20261016/v011_native_micro/methods_mechanisms.md is reused.
- NOIR arXiv2603.13118 original abstract read:
  https://arxiv.org/abs/2603.13118 . Continuous medical-image operators are an
  inspiration; it supplies no VirtualST efficacy proof. STINR CVPR2025 official
  search-returned abstract concerns ST analysis, a different deployment contract.
- MAML official abstract read: https://proceedings.mlr.press/v70/finn17a.html .
  Its labeled new-task adaptation differs from our H&E-only deployment.
- HESCAPE arXiv2508.01490v1, abstract and Results4.3/discussion read:
  https://arxiv.org/html/2508.01490v1 . Reported alignment/prediction tradeoffs motivate
  predictive controls; authors' causal explanations remain hypotheses.

## Discussion recommendation

For a large new framework, favor A with D as a tightly connected training mechanism;
B is a distinct choice if cross-resolution/measurement capability is the priority;
C favors an inspectable reusable reference system; D alone favors data efficiency.
These are judgment calls, not measured rankings. Choose one core hypothesis before
constructing its complete algorithm and modular improvements. No implementation or
experiment has been scheduled by this options record.

## Integration receipt

Root synthesis used read-only /root/macro_algorithm_options requested gpt-6-astra/ultra
and /root/option_history_check requested gpt-6.1-sol/ultra, both COMPLETE_STOPPED.
Neither wrote files or ran scientific computations. Requested settings do not attest
hidden runtime identity. Existing METHOD/LITERATURE chat IDs and scopes are retained.

Concrete analytic A instance: Z~N(0,I), lambda_jg=m_jg(H)*
exp(L_jg(H)*Z-.5*||L_jg(H)||^2). Its unit-mean lognormal factor preserves
E[Y|H]=A*m(H) under a conditional count law with mean A*lambda. A shared spatial
basis in L can bound cost. This is a candidate equation, with complete fitting,
regularization and inference details to be constructed after the user's choice.
