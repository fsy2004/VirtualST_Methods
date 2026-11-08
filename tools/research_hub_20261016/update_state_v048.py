"""Update sole plan/current entries after actual V048 construction; retain history."""
import json
from tools.research_hub_20261016.reconcile_v048 import ROOT,read,write,save

plan='''# VirtualST sole research plan / 21.53

## L0: Full outcome and user authority
Develop a useful H&E-only spatial-expression algorithm with a substantive mechanism AND at least20% patient-grouped native-count MSE improvement over the strongest distinct matched-information reference. Prediction and mechanism have equal priority. Independent confirmation, manuscript and reproducibility remain required. No current construction or negative result completes either goal.

Latest user requests autonomous continuous work, whole-project/requirement reconciliation, and deep reading of the entire previously requested multidisciplinary literature (original Methods, equations, results, supplements and operative code). No fixed-paper quota. All roles request gpt-6-astra/high; no fallback. Configuration is not hidden-runtime attestation. V048 owns original journal epoch9 after event483; policy event484. Parent V047 permanent ALLSTOP. D408/full mandate restored; no new compaction event inferred.

## L1: Research sequence
1. Continue original-source learning and substantial whole-operation construction, integrating useful prior methods and actual failure evidence. Complete learning, deployment, saved state, gain mechanism and strong comparators before concentrated real validation.
2. Implement finite actual-input learning and resolve consequential mathematical, inference and production seams. Use constructed checks only for named questions.
3. Freeze a concentrated real development comparison with all arms/endpoints/information/budgets before outcomes. Preserve adequate optimization and saved-only scoring; classify computational incompleteness separately from scientific loss.
4. Expand independent sources and mechanism evidence after useful development results; user selects final mainline/material scope.
5. Freeze and perform independent confirmation, then claim-linked manuscript and reproducibility. Publication needs explicit authorization.

## L2: Current whole operation
Current construction: literature/direction_discovery_20261103/morphology_count_v048.md. It replaces independent token random states by deterministic H-distribution integration and jointly learns dictionary-to-program simplex weights, positive molecular profiles and source-activity scope. H-only prediction uses E[W theta], not products of separate means. Exact two-stage molecule allocation avoids an NVRG tensor.
Implemented: morphology_count_v048.py and same-dictionary convex native-risk comparator morphology_direct_v048.py. Independent integrated posterior, tilted Beta, duplication, exposure and saved-query checks passed on invented inputs. Shared-source invented witness: joint .240694, no-activity4.024803, direct2.532396; response batch SE up to .163291. These are construction evidence, not real efficacy or maturity.
Reading coverage: literature/direction_discovery_20261103/reading_coverage_v048.json retains848 index observations and177 domain records, with unchanged inherited reading depths. Counts are not independent/full-read studies. V048 additionally read DestVI main narrative/all Online Methods and its reproducibility-pinned decoder/model code; supplement and figure audit remain open. All prior clinical, measurement, AI/statistics/math and discovery-practice routes remain in scope.

## L3: Next executable work
Complete the actual H-only dictionary seam within existing input/memory/time bounds; retain image information available to the same-dictionary controls. Resolve source-activity sampling precision and production prior/all-zero contracts. Continue full indexed primary reading and translate consequential differences into the whole learning operation. Real expression admissions remain deferred while these joints are open. Do not restart shallow head/rank/regularization sweeps.

## Data, resources and evidence
Fixed originalA1/B1/D1,36 supports each:72 fitting regions/fold,256 hash-panel genes,36 held evaluation supports, seed405, native counts/masks/observed zeros, fitting-only preprocessing. No sample-size comparison isolates72 as the cause of failure. Within-patient coverage and independent patient diversity are distinct. One adaptive HER2ST cohort and unknown pretraining/physical calibration are not independent confirmation.
Six V047 real comparisons/54 fits: candidate aggregate MSEs2.680319,3.874792,2.531489,2.419282,3.321907,3.716872 versus fixedS2.1421836851276583. Real05/06 joint optimization incomplete; all outcomes retained in manifests/molecular_state_real_v047_01..06_result.json. Prior ten adaptive negatives and constructive fragments remain in knowledge/diagnosis_route.json and indexed history.
LOCAL; serverOFFLINE. No installs, new data/weights/images/encoder extraction/patient/panel/seed expansion. Existing caps:240seconds/fit including30reserve,300worker,30jointquery,private<=3GiB,OSavailable>=2GiB; original100 accepted updates/12trials per commit applies to its finite optimizer contract, not a claim that a new sampler has equivalent work. Any real sampler budget must be prospectively specified and measured. C1/E1/F1/G2/H1 sealed; old44/S0/frozenRRR/kernel/resource runs remain frozen; parked7 unchanged/unstaged. Raw inputs/weights/private arrays/restricted papers stay outsideGit.

## Continuity and organization
Sole repository C:/Users/fsy/Desktop/VirtualST_Methods/main; no clone/worktree. Root47/app37; completed review45/35, next50/40. The current user-requested reconciliation does not increment either counter. Private owned Git sync remains authorized. Previous plan preserved at work/research_hub_20261016/v048_reconcile_before/PLAN.md; active progress in STATE/HANDOFF. Last platform goal observation was PAUSED, while user work intent is active; do not claim platform resume or scientific completion.
'''

def main():
    write('PLAN.md',plan)
    state='''# V048 current state / 2026-11-08 / PLAN21.53

V04801a1b986-1f9f-7c41-a029-55636cc19a89 owns original epoch9, transfer483 and Astra/high policy484. V047 permanent ALLSTOP. Latest runtime explicitly danger-full-access/network enabled/never; Python312 execution succeeded. Root47/app37,next50/40. Latest user intent continuous research; last platform goal snapshot PAUSED, no platform resume claim.

Scientific frontier: literature/direction_discovery_20261103/morphology_count_v048.md. Implemented duplication-invariant H-distribution integration, jointly learned W/theta/source activity, exact two-stage allocations and H-only saved response; strong same-dictionary convex native-risk control implemented. Work/checks and source_witness JSONs at work/research_hub_20261016/morphology_count_v048/. All invented inputs, zero new real fits. Exact predictive mean3.257114 versus sampled3.251729; product-of-means3.687059. Invented source-shift errors joint .240694/noactivity4.024803/direct2.532396. Finite mixing uncertainty remains. No20% real gain achieved.

Full reading coverage restored through reading_coverage_v048.json (848 index observations/177 domain records, NOT completed reads/independent studies). DestVI main narrative/all Online Methods plus pinned scvi-tools542d63e code read; supplementary PDF and figure pixels remain pending. NCEM EuropePMC500 retained as access failure. Earlier CTPF/iVAE/distribution-regression depth recorded explicitly.

Next: actual H-only dictionary production seam, source-activity precision/prior contracts, full primary-source learning integrated with substantive mechanism improvements; then concentrated prospective real comparison. Keep72 fitting/256genes/36evaluation, all old studies frozen and parked7 unchanged. Current whole-project alignment corrected old owner/model/navigation and retained history; no new cadence/compaction event.
'''
    write('STATE.md',state);write('HANDOFF_N3.md',state)
    name='PROJECT_MAP.md';text=read(name)
    marker='| Location | Purpose and boundary | Status |'
    text=text.replace(marker,marker)
    text=text.replace('|---|---|---|','|---|---|---|\n| `literature/direction_discovery_20261103/morphology_count_v048.md`, `reading_coverage_v048.json` | Current full mechanism, actual constructed evidence and entire reading-continuation index | OPEN_CONSTRUCTION, full literature/real efficacy pending |',1)
    write(name,text)
    name='knowledge/project_components.json';value=json.loads(read(name));item=value['active'][0]
    item.update(path='literature/direction_discovery_20261103/morphology_count_v048.md',source='tools/research_hub_20261016/morphology_count_v048.py',status='OPEN_CONSTRUCTION_JOINT_IMAGE_DISTRIBUTION_COUNT_INFERENCE',current_evidence='work/research_hub_20261016/morphology_count_v048/checks.json');save(name,value)
    entry=dict(id='V048_JOINT_MORPHOLOGY_AND_DESTVI_READING',date='2026-11-08',record_type='reading_observation',path='literature/direction_discovery_20261103/morphology_count_v048.md',sources=['CTPF paper and selected pinned batch/coldstart code','iVAE selected Methods/proofs/experiments','distribution regression selected estimator/bound sections','DestVI main narrative/all Online Methods; pinned mrdeconv.py and destvi.py'],limits='No full-supplement/figure coverage claim; not independent reproduction',result='Duplication-invariant morphology-distribution joint count learner; retain native query/source distinction')
    name='knowledge/reading_index.jsonl';text=read(name)
    if entry['id'] not in text:write(name,text.rstrip()+'\n'+json.dumps(entry,ensure_ascii=False)+'\n')
    print('Sole PLAN/STATE/HANDOFF and active navigation reconciled; reading observation appended.')

if __name__=='__main__':main()
