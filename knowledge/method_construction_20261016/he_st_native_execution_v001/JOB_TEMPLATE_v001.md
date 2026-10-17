# Native execution job template v001

2026-10-17 / METHOD V013 / D219 source-only. **TEMPLATE ONLY: actual host UNKNOWN;
no actual card, release, payload intake or job has been created.** The standalone
`job_template_v001.py` uses only the standard library. Its default invocation
prints JSON command arrays, cwd and environment without project imports, file
content reads, subprocesses or writes. It never writes a release or executes
`run`, `fixture`, `_worker` or the independent verifier.

## Describe now; prepare metadata only in a future authorized scope

From the sole repository, this default command is safe description only:

```powershell
python -B knowledge/method_construction_20261016/he_st_native_execution_v001/job_template_v001.py
```

Supply the future host's actual absolute root/interpreter and repository-relative
POSIX references. The following values describe a hypothetical server, not a
selected or verified host; replace them before future use:

```powershell
python -B knowledge/method_construction_20261016/he_st_native_execution_v001/job_template_v001.py `
  --root /srv/VirtualST_Methods `
  --python-executable /srv/venvs/virtualst/bin/python `
  --proposal experiments/HE_ST_NATIVE_ENGINEERING_20261017/proposal_config_v001.json `
  --card knowledge/method_construction_20261016/he_st_native_execution_v001/future_actual_card_v001.json `
  --host knowledge/method_construction_20261016/he_st_native_execution_v001/future_host_v001.json `
  --output work/method_construction_20261016/he_st_native_execution_v001/actual/output `
  --release knowledge/method_construction_20261016/he_st_native_execution_v001/future_owner_release_v001.json `
  --stage all
```

The emitted argv arrays are shell-independent and exact for the current CLI;
execute them with the reported cwd/environment, not by pasting JSON as shell
text. In a future authorized metadata-preparation scope, adding
`--prepare-metadata` executes **only** the emitted `prepare_argv`. It requires an
existing explicit interpreter/host/proposal, matching host interpreter and absent
card/output. It reads only host JSON itself; the native preparation child reads
source/JSON metadata and stats payload sizes. This source task does not invoke it.

Native syntax is `python -B -m virtualst.he_st_native_execution_v001.cli prepare
--root ROOT --proposal PROPOSAL --output CARD --mode actual --host HOST`.
Here native `--output` means the **card file**. Execution output is currently
fixed to `work/method_construction_20261016/he_st_native_execution_v001/actual/output`;
the wrapper rejects another `--output`. Native `run` has no proposal/host/output
or limit flags. Different limits/output need a prospectively finalized entry
and source freeze before preparation; never post-edit a card or reuse output.

## Host and pre-outcome freeze

The owner supplies host JSON; no example host file is generated. Required fields:
`python_executable` (exact absolute path), `hostname` (`socket.gethostname()`),
`os` (`platform.platform()`), positive integer `RAM_nominal_bytes` and
`GPU_nominal_bytes`, and `device: "cuda:0"`. Nominal capacities are declarations,
not measurements. Runtime separately enforces minimum capacities (proposal
32,000,000,000 RAM bytes / 8,000,000,000 GPU bytes unless explicitly frozen),
and exact optional `measured_RAM_bytes`, `measured_GPU_bytes`, `GPU_name` when
provided. A marketing capacity is not an exact measured-byte identity.

Before any actual release, freeze and reconcile:

- Exact executable/host, Python `3.12.5`, Torch `2.6.0+cu124`, isolated timm
  `1.0.30` under `data/runtime/b13_pkgs`; no automatic fallback. Source admission
  does not establish installed runtime or measured CUDA feasibility.
- Complete source closure from `card.py:_actual_source_refs`, protocol/proposal,
  panel, input path/size/SHA declarations, roles, geometry/units and weight/license
  metadata pins. Metadata preparation copies payload SHA declarations; it never
  decodes/hashes actual image/RNA/features/weights. Portable references remain
  under the sole root. B1 EXIF remains unknown until admitted runtime header
  inspection requires absent/1 before raw RGB decode, with no autorotate.
- Every effective `card.limits` from `card.py:DEFAULT_LIMITS` plus proposal values:
  total14,400s, fit1,800s/arm, prediction180s, first-CUDA180s, process RSS12GiB,
  allocated CUDA3GiB, output4GiB, artifact/array512MiB and <=12 base loads.
  Retain compressed/decompressed/decoded-image/adapter/JSON/support bounds too.
  Exact first stage:2 base loads,2 prefix pairs,2 late pairs,1 backward,
  0 optimizer updates and0 biological RNA reads. These are finite source limits,
  not achieved runtime/memory results; all failed/root/CG/trial/replay/I/O work counts.

Preparation reports `PREPARED_UNRELEASED` even with nonempty `needs`. Inspect the
whole card and require empty `needs` before release; successful preparation is
not execution readiness. Stop source writers before the final source pin. Source
or metadata changes invalidate that prospective freeze; retain prior files.

## Owner release and single actual attempt

Only the owner authors the actual release. Admission requires schema
`virtualst.native_execution_release.v001`, `mode: actual`, `backend_kind: real`,
the exact `card_id`, raw card-file SHA256 as `card_file_sha256`, exact
`source_digest` and explicit `allowed_stages`. To progress automatically in one
attempt, release both `cuda_interface` and `fit_predict_score`, then use:

```text
FROZEN_PYTHON -B -m virtualst.he_st_native_execution_v001.cli run --root ROOT --card CARD --release OWNER_RELEASE --stage all
```

Set `PYTHONPATH=ROOT/src` and `PYTHONDONTWRITEBYTECODE=1`, cwd ROOT, as the wrapper
reports. The native supervisor sets deterministic cold-child environment and
owns only its launched child tree. An exclusive card-bound output lease preserves
failure/partial progress and refuses reuse. A cuda-only attempt also consumes
that output; do not launch it then retry `all` against the same output. A combined
release needs no additional approval between its internal stages. Concrete rented
server start, transfer and actual release remain owner/user-owned; this template
does none of them. The root's frozen independent scorer/verifier are read-only;
the root performs its independent constructed roundtrip after METHOD ALLSTOP.

## Fixed scientific and information contract

Ordered five arms: `frozen_pooled_mil`; `frozen_token_mil` (PRIMARY reference);
`adapted_token_mil`; `adapted_profile_bp`; `adapted_profile_observed` (CANDIDATE).
A1/B1/C1/D1 fit; E1/F1/G2/H1 score. Preserve historical fit-header128 panel
SHA256 `8e714c8c6715f3559d2c46d4c16386759017a4f03dbf55b3da8b0dd3d6dfebbc`;
no held-header reselection. Full raw RGB, exact integer selection IDs in original
order/actual pixel centers, explicit per-case L, P14/global origin0/clipped
pitch-square bags; observed zero and absent-row/gene NaN/False remain distinct.
Fit-only case-equal gene means initialize every head before original ridge anchors.

Seal ALL5 final accepted fit states, then ALL20 H-only predictions, before opening
each original held RNA once. Every arm uses the same sealed Y/M per case. No
held-depth normalization, held-checkpoint selection or partial primary score.
Primary is mean of four case-relative observed raw-count MSE reductions,
`mean_u[100*(1-MSE_candidate,u/MSE_frozen_token_mil,u)]`: target>=30%, useful>20%
using unrounded values; no3/4 hard gate or strongest-internal primary veto. Report
every arm/case, optimization limits/costs and BP/MIL attribution. Ratio of mean
MSE is descriptive only. Both-zero reference/candidate gives0; zero reference with
positive candidate makes primary undefined, with no case dropping or pass.
All eight cases are adaptive in one cohort; clinical-letter/source/alias,
capture/MPP/pretraining and independence limitations persist. No physical/cell
resolution, unique-solver gain or real efficacy follows from this source template.

Authority: `coordination/research_hub_20261016/HE_ST_NATIVE_EXECUTION_SOURCE_SLICE_v001.md`,
`protocols/HE_ST_NATIVE_ENGINEERING_20261017_v001.md`, proposal above,
`knowledge/research_hub_20261016/native_execution_metadata_map_v001.md`, and
current `src/virtualst/he_st_native_execution_v001/{cli,card,runtime}.py`.
