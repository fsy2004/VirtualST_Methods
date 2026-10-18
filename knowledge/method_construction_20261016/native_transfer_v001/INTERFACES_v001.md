# Native transfer v001 interfaces

2026-10-18 / METHOD V014 / D234,D245-D246. NEW four prefixes only; root V013
owns canonical/Git/real inputs/runner/checker/card/server. Root solver.py and
test_solver.py are immutable byte-pinned dependencies. All old packages/results
are frozen. D247 initialization is accepted: whole sorted gene-union hash thin
QR with positive R diagonal gives L0 spectralnorm1/Frobenius2; restrict row IDs
without re-QR. G_owned<4 or numerical rank failure is explicit; no seed search.

## Canonical H-only input and fixed context

Reuse fused_native_v001.contracts.AtomicCase/validate_cases unchanged. This
slice supports ONE case per patient; reject multiple cases for the same patient
until an explicit weighting extension is supplied. All numerical work is float64.
Fitting cases must have n_supports=context_size; query inventories can be larger.

context.py: `native_support_vectors(case)` -> (v[N,D],mass[N]), computing
e(h)=h/max(norm(h),1e-12), then exact W@e divided by original positive row mass.
Read H/geometry/basis/IDs only; no truth access. Returns detached float64 tensors.
`make_context(case,*,context_size=16,seed=20261018)` -> ContextPack.
Select exactly context_size support IDs by construction SHA256 rule; reject
fewer supports and duplicate padding. The declared context seed/protocol is
persisted, default20261018. ContextPack retains full inventory IDs/vectors/masses,
chosen IDs, common-basis and case/patient identity, fixed mean and content identity.
`metadata()` is JSON. `validate_query(case,v,mass)` checks same case/patient/basis
and the requested supports against the full declared inventory. Reordered/subset
queries must retain their original support IDs and geometry. No recomputing the
context from a prediction batch. Missing explicit context is a prediction error.
The model/context seed20261018 is distinct from root cached support-selection
seed20261017; these are separate protocols, not interchangeable defaults.

## S-only panel, spans and anchors

preprocessing.py: `select_panel(cases,all_gene_ids,*,panel_size=128)` ->
(gene_ids_tuple,panel_metadata). Inputs are aligned full permitted assay arrays;
select ONLY genes with at least one observed entry in EVERY S case, using
case-equal raw-native means and lexical gene-ID ties; require panel_size eligible
genes. Panel metadata/schema/identity EXACTLY matches root select_panel:
schema,training_case_ids,patient_ids,gene_ids,rule,size,identity (canonical compact
JSON hash before identity). Full-assay inventory identity/provenance is separate
in BoundaryData.report so it does not alter the root-compatible panel identity.

`fit_preprocessing(cases,contexts)` -> NativePreprocessor. No RNA input is read.
S-only mbar, between and within thin-SVD bases, all singular values, ranks,
threshold=max(rows,input_dim)*eps64*maxsingular, RMS scales and context identities
are retained. Signs canonicalized; borderline ranks reported. Empty branches
valid with zero unused scale; nonempty branches require positive finite scale.
Class attributes: input_dim,feature_identity,context_size,context_seed,mbar,
between_basis,within_basis,between_scale,within_scale,
between_singular_values,within_singular_values; `metadata()`/`state_dict()` and
`from_state(metadata,state)` supply strict owned detached persistence identities.
The seven float64 state tensors are mbar, between_basis, within_basis,
between_scale, within_scale, between_singular_values and within_singular_values.
Both scales are scalar tensors (shape[]), including zero for an empty branch.
`query_components(case,context)` -> (mass,between_features,within_features),
where the projected branch features ALREADY include mass and fitting RMS scaling.
`design(case,context,beta_between,beta_within)` concatenates mass intercept and
the two beta-scaled branches, preserving gradients in beta only.

`build_boundary(cases,all_gene_ids,contexts,*,panel_size=128)` -> BoundaryData.
It builds panel/preprocessor and aligned observed weights w=G*M/(P*nobs_patient),
q=sum(w*a*Y)/sum(w*a*a), residual targets Y-a*q (NaN only at missing), original
masses and fitting-only nuisance Z. Public attributes: preprocessor,gene_ids,
panel_metadata,q,targets,weights,nuisance,masses,case_ids,patient_ids,
case_row_slices,report. `design(beta_between,beta_within)` returns X[N,k].
Source preprocessing report defines every panel/SVD/aggregation counter unit.

## Differentiable fitting and complete deployment

training.py: `fit_model(cases,all_gene_ids,*,mode='meta',panel_size=128,
context_size=16,max_steps=20,seconds=60.,seed=20261018,geometry='learned',
final_reserve_seconds=2.0)` -> FitResult(model,report),
also iterable as model,report. mode is meta/erm/ridge. A final model may be None
ONLY with report status NO_COMPLETE_PREDICTOR; root must never score that state.
Full all_gene_ids are required so every S-only episode can refit its own panel.
Meta/ERM own the SAME union of episode S-panels and final T-panel for matching L
initialization/geometry. ERM may skip unused episode span fitting but records its
panel construction costs. Ridge uses T panel only, beta1/lambda1/L0zero/noD/noouter.
geometry='fixed_qr' holds the same whole-union QR loadings fixed;
geometry='identity' uses empty loadings. Both retain the applicable scalar learning
in meta/erm; ridge forces identity. These explicit constructed controls are
prospective caller choices, with no outcome-based selection inside fit_model.

Meta objective is all whole-patient held episodes, q/bases/scales/panel/head S-only;
query p H/context lawful, query RNA supervises only projected outer loss. ERM
uses all-T solved head and scores without D. Both use c_T^2 on T final panel only
as supervised OUTER normalization, never prediction/input/head scaling. Actual
root solve_hierarchical returns transferable coefficients B; do not reorder its
row-major Schur program convention. D/C/V/L/optimizer/targets are absent from the
prediction state. Rectification uses ReLU derivative0 at zero, no epsilon floor.

Train four log scalars and gene-union L with true derivatives THROUGH all solves,
fixed preprocessing, scalar boxes and global L spectral norm<=2. Outer block
normalization/eta.1/6 halvings/Armijo1e-4 follow D247: scalar direction g/||g||,
L direction max(1,||L||F)*g/||g||F, each zero below1e-12. Project scalar boxes
and L ball; Armijo uses dot(g,old-candidate)>0 on ACTUAL projected displacement.
Reserve measured time for a complete final T head. The effective reserve is
max(final_reserve_seconds,2*observed returned-core wall time*final/observed
declared algebra-work ratio), with no calibration head. The explicit reserve may
be frozen from an earlier constructed final-shape profile. Candidates/objectives
read clock before and after expensive
work and before atomic commit. Expired/rejected states never replace theta. Every
final head must correspond to the latest verified accepted theta.

Report one wrapper fit separately from every boundary/panel/SVD/context/aggregation,
core solve (gene local/shared Cholesky dimensions/counts), objective/gradient/trial,
projection SVD, accepted/rejected/expired work, final head/composition and model
constructor. Preserve full panel/ancestor/owned-union identities, raw/projected/
signed risks, rectification fraction, residual/gap and actual times. No Adam is
used by this algorithm. New actual values/caps remain root-owned prospective work.
Every report.costs key has a corresponding report.cost_units entry; counts,
wall seconds, returned calls and unknown backend/failed-partial work remain
distinct. Reports retain actual initial/final geometry, episode restrictions,
gradient/displacement/accepted movement and deadline outcomes.

## Predictor and persistence

model.py: `NativeTransferModel(preprocessor,gene_ids,q,coefficients,*,
beta_between=1.,beta_within=1.,mode='meta',training_metadata=None)`; public q and
coefficients B[k,G], gene_ids, preprocessor. `predict_mean(case,*,context)` returns
ReLU(mass*q+X*B); `predict_signed` and `predict_q_only` are H-only diagnostic
readouts with the same explicit context contract. No query nuisance argument.
`training_metadata` contains bounded status/provenance only, no learned L/C/V/D
or trainer arrays. No positive atomic/additive arbitrary-support claim.
Saving requires training_metadata.panel_metadata with the exact final fitting
panel provenance; a manually constructed model must supply it explicitly.

persistence.py: `save_h_only(model,directory,*,ancestry=None)` -> metadata;
`load_h_only(directory,*,device='cpu',dtype=None)` -> (model,metadata).
Only float64 prediction states supported (dtype=None/float64); reject implicit
float32 conversion. Exclusive metadata.json+NPZ_STORED with strict bounded
JSON/ZIP/NPY/source/config/panel/context/preprocessing/array identity validation
before predictor construction. Persist q/B/betas/mbar/bases/scales/singular values
and legal IDs only; no D/L/targets/optimizer/callback. Fixed-context packs are
H-only query INPUTS, not reconstructed from labels or prediction batch.
Fresh-process new-H reload roundtrip is required. Reuse inspected frozen safe
NPZ parser helpers unchanged and pin their source closure explicitly.
The strict deployment closure contains13 files: seven native_transfer package
sources, src/virtualst/__init__.py, and the frozen fused_native_v001 initializer,
contracts.py, model.py, persistence.py and reference.py. Pure deployment does not
import native_transfer training.py or solver.py, although their exact bytes are
included in the saved closure identity.
