# Prospective native-count engineering card

2026-10-17 / D217-D218. **DRAFT, NOT FROZEN OR RELEASED.** Source construction
and bounded paper calibration are accepted. No real numerical image/RNA intake,
fitting, actual new encoder runtime probe or server task is launched by this file.
The machine-readable proposal is in experiments/HE_ST_NATIVE_ENGINEERING_20261017/.

## Question and fixed comparison tier

Can retained/adapted local-context features and the proposed observed native-count
learner deliver a useful whole-pipeline gain against a credible frozen-token
spatial-expression predictor? The primary proposal is **frozen, unpooled local/
context tokens + unrestricted support-aware count-MIL**. It is an explicit
iSTAR-inspired direct transfer with changed encoder/target/score, not a reproduction
of published iSTAR performance. V010 original-paper reading supports a named
task-relevant comparison tier; it does not establish that published controls are
uniformly weak or a universal journal improvement cutoff.

Five same-input proposed arms:

1. Frozen CLS-broadcast unrestricted MIL.
2. Frozen retained-token unrestricted MIL — primary utility reference.
3. Adapted retained-token unrestricted MIL — adaptation/strong-family contrast.
4. Adapted retained-token profile family with ordinary BP.
5. The identical profile family with observed bias/GGN/head and checked image steps.

Arms1-2 test retention,2-3 adaptation,3-4 profile restriction,4-5 solver behavior.
Candidate arm5 versus arm2 is the proposed primary **pipeline** comparison.
Arm3/4 results remain fully reported; they are not an automatic strongest-control
primary-success veto. If BP explains the gain, a unique solver gain is unsupported.
An inferior result against adapted MIL limits any superiority claim. A primary
reference is fixed before outcomes and never replaced to recover a percentage.

## Material, roles and units

Proposed one adaptive HER2ST engineering cohort: A1/B1/C1/D1 fitting and
E1/F1/G2/H1 scoring, using existing reported-case/source-isolation keys. All eight
cases are already adaptive. E-H share known STNet image aliases; no independent
cohort or untouched confirmation is created. Clinical F-H letters are not backfilled.
No tuning on E-H. The fixed final accepted state at the prospective budget is scored;
no best-held-epoch/model selection or new seed/panel/rank rescue follows.

Propose reuse of the historical128-gene fit-header-defined panel, exact SHA256
8e714c8c6715f3559d2c46d4c16386759017a4f03dbf55b3da8b0dd3d6dfebbc.
Do not reselect using held availability. Keep released observed zeros and explicit
missing row/gene masks. The reference is retained-catalogue captured counts, with
no CP10k/log inverse, target-depth offset or held-patient calibration. Catalogue/QC,
capture/MPP, pretraining and global patient-alias limits remain.

All arms use identical raw pixels, origin-zero global windows/P14 atoms, actual
pixel centers and explicit clipped pitch-square image-bag average A; context has
features but no mass. The new bilinear/white-padding sampler and full197-token
prefix boundary are identity-bearing. No physical capture or cell-resolution
validation is claimed. Deployment uses H+geometry+saved selected state only.

Fit row weights are fixed case-equal weights1/(4*n_observed_rows_of_fit_case);
all-missing rows contribute zero score. The working kappa/prior/ridge and their
original anchors are fixed by the final card, not trial-dependent normalization.
Fitting-only case-equal gene means initialize EVERY arm to the same positive
constant gene mean using initialize_fit_means; epsilon changes initial parameters
only. Unequal profiles/gates remain. Capture original ridge anchors afterwards.

## Mean criterion requested by the user

For scoring case u, L_(arm,u) is squared-count error averaged over its observed
native-support/gene entries. Define r_u=100*(1-L_(candidate,u)/L_(reference,u))
and R=mean over the FOUR reported cases. This is the proposed primary statistic.
Report all four r_u, raw L values, spread, median/win count and spatial/mass/
allocation diagnostics. A3-of4 win count is descriptive, not a hard gate.

Target: R>=30percent. A result with20<R<30percent lies in the requested useful
interval but below the target; R<=20percent misses the requested minimum. Use
unrounded values. This is the project's chosen engineering bar. Published PCC,
SSIM, transformed-expression MSE and achieved increments do not set this raw-MSE
threshold. A zero reference MSE is not replaced with an arbitrary denominator:
both zero gives r=0; reference zero/candidate positive makes the relative primary
undefined and must be reported without dropping the case or claiming a pass.

Also report100*(1-mean L_candidate/mean L_reference), explicitly a DIFFERENT ratio
of means. Do not switch primary aggregation after outcomes. No population-wide,
independent-source or journal-level claim follows from this adaptive four-case mean.

## Finite execution proposal and remaining release boundary

Use one seed, one fixed architecture/panel/configuration, five fitting objects
plus one fitting-summary object; no search grid. Candidate initial values for
review: hidden64,K8,kappa2,beta.001, selected image/head ridge.0001,
initialization epsilon.01/private seed20261017. Ordinary BP proposes AdamW with
weight_decay0 and separate head/fusion/late rates .01/.001/.00001; all penalties
remain explicit in the score. These are engineering settings, not tuned outcomes.

Suggested finite limits:30minutes per arm, at most300 BP updates or40 observed
outer cycles,1head block/cycle,128CG iterations/solve,3damping attempts,8head and
8image backtracking trials. Record every root/CG/replay/rejection/final pass and
cache/hash/I/O/base-load cost. A cap or head tolerance is not an optimum. Preserve
all accepted checkpoints and distinguish interface, optimizer/runtime, finite
family, task/proxy and unresolved assay/source/signal explanations.

Before biological RNA intake, the first stage of the SAME prospective frozen card
checks the NEW actual-CUDA/global feature-to-CPU64-head path under a finite call budget;
the immutable old token probe is not rerun. No optimizer or biological RNA is needed
for that stage. All five fits and H-only predictions are sealed before held RNA is
opened for one scoring pass. Measured feasibility precedes any interpretation.

Current metadata-only resource query: local16GB RAM, approximately2.28GB available
at query; RTX4060 Laptop8GB, approximately7.45GB VRAM free. This is not measured
global-learner feasibility. A concrete rented-host task should provide at least
32GB RAM/8GB VRAM,12GB process and3GB allocated-CUDA limits, finite disk/I/O and
overall wall budgets. The user starts a concretely prepared rented-server task.
No server start occurs here. Existing D186 download/install authority is retained;
any private transfer follows the concrete host and existing data/weight rights.

Final executable card/configuration/source/input pins, actual host, first-CUDA
call limits and total budgets must be reconciled BEFORE release. Real learning,
final scientific mainline, independent validation and public release remain separate.
