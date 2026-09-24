# English Rewrite Integrity Audit

Audit date: 2026-09-24. This bounded read-only audit covered `USER_RESEARCH_PROMPT.md`, current L0/L1 in `PLAN.md`, D034/D035 in `DECISIONS.md`, `archive/20260924_pre_english/manifest.json`, and `work/english_structured_integration_check.json`. No tests, network access, or Git mutations were used. This report is the only file written by this audit.

## Findings

- **Historical snapshots:** all 76 manifest entries were present at their archived paths; every byte count and SHA-256 matched. The archive checks found no mismatch.
- **Prompt provenance:** `manifests/research_prompt.json` is schema version 2. Its Chinese source record (27,936 bytes) and active English prompt (31,838 bytes) each match the declared byte count and SHA-256.
- **Mandate and plan:** the mandate defines Stages 0–8 in order. The L1 table preserves the same sequence and purpose: living plan; unified evidence search; defect-based candidate choice; theory transfer; minimal implementation; small real-data falsification; fair development comparison; frozen independent confirmation; manuscript/reproduction review. L0 keeps the N3 research objective and its evidence boundary, without presenting it as an achieved scientific result. D034 and D035 consistently preserve the English-record/Chinese-conversation convention, historical provenance, and later negative-gate status.
- **Critical quantitative meanings:** the diagonal example uses six unit weights and strict `eta = 1/3`, so an attack must include at least three rows; the three cheapest costs are `1/4 + 1 + 1 = 9/4`. This is an analytic check, not an empirical gain. The ST-Net cost scenario is the first two sections **per patient**: 46 sections across 23 labels, 510,197,714 bytes of core files plus 7,857 metadata bytes, totaling 510,205,571 bytes. The plan and resource table identify it as a cost scenario, not two files or a selected scientific cohort.
- **B11 boundary:** `PLAN.md` and `outputs/B11_RESULTS.md` retain the negative computational conclusion: neither version established net gain over the strongest comparison, and no patient-level efficacy or whole-slide performance is claimed.
- **URLs and CJK:** all 70 archived Markdown/current Markdown pairs retained their source URL sets (301 archived per-file URL entries in the scan; no missing URL). A scan of the 76 migration targets plus active Markdown deliverables outside `archive/`, `work/`, and `data/` found no CJK characters.
- **Structured records:** all six files listed in `work/english_structured_integration_check.json` had no unlisted changes and no remaining CJK. Replacing only the listed narrative paths with their archived values made each parsed file exactly equal its archived source. Thus record IDs, decisions, titles, queries, source hashes, and other structured fields were conserved.

## Limits

This is not a claim of complete semantic equivalence: hashes, CJK scans, URL-set comparisons, and a few content checks cannot establish that every English sentence preserves every source nuance. The URL check verifies retained strings, not whether links still resolve. No external sources were refreshed. The lead's final whole-corpus review remains separate from this bounded audit.

## Lead final integration, 2026-09-24

After the independent audit above, the lead integrated the unexecuted B12 entry and D037: complete mandate/plan rereading after every context compaction, segmented recovery of truncated output, and a verified file checkpoint before any authorized task transfer. The original audit describes its read-time prompt bytes; the final active prompt hash and size are in manifests/research_prompt.json. No archived source or historical run input was changed.

A second read-only Luna review found stale next-action wording that mixed the former same-geometry solver comparison with B12 geometry learning. The lead aligned AGENTS, PLAN, STATE and HANDOFF with D036: solver comparisons preserve geometry, while the proposed geometry experiment gives all arms identical metric families, information and selection budgets with independent calibration. The Stage 0-8 sequence, negative B11 gate, and unexecuted B12 status remain. Final machine checks and the per-file hashes are in manifests/english_rewrite_20260924.json; the full-read reconciliation is in manifests/context_recovery.json. These integration edits are the lead's responsibility, not a retroactive claim that the earlier independent audit covered later bytes.
