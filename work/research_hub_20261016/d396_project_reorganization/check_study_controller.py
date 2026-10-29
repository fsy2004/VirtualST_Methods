"""Authored, UNEXECUTED whole-interface invented computational check.

Caller supplies the root-frozen dependency pins and an admitted ORIGINAL14 tail
loader. No fake pretrained state or bypass of the original-tail guard is used.
This check performs 44 actual two-step fits and publishes all 68 fields. It is
expensive (real parameter/checkpoint dimensions), and is never an efficacy run.
"""
from __future__ import annotations

import gzip
import copy
import json
from pathlib import Path


def run_check(*, design, root, original_tail_loader, source_pins,
              owned_process_tree_supervisor, device='cuda:0'):
    import torch
    from virtualst.native_image_learning.study_controller import run_study, atomic_json, ActualLearners
    from virtualst.native_image_learning.saved_scoring import (digest, saved_score, read_json,
        verify_prediction_seal, FAMILIES, FIT_IDS, HELD_IDS)
    from virtualst.native_image_learning.study_inputs import (CaseInputPlan, SourcePin,
        StudyInputs, CountReadAuthorization, read_native_geometry)
    from virtualst.native_image_learning.study_identity import StudySourceIdentity
    from virtualst.native_image_learning.evidence import EvidenceIdentity, NativePrefixAux, assemble_native_prefix_evidence
    from virtualst.native_image_learning.pretrained_tail import ORIGINAL_PREFIX_IDENTITY

    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=False)
    # The original case names are fixture slots only, never real source groups.
    design = copy.deepcopy(design)
    design['cohort'] = dict(fit_ids=list(FIT_IDS), evaluation_ids=list(HELD_IDS),
        fit_supports=96, evaluation_supports=8, all_supports=104,
        per_case_supports={c: 24 if c in FIT_IDS else 2 for c in (*FIT_IDS, *HELD_IDS)},
        reported_groups={c: 'INVENTED_REPORTED_GROUP_'+c for c in (*FIT_IDS, *HELD_IDS)},
        case_alias_provenance='A1/B1/C1/D1/E1/F1/G2/H1 reused only as invented interface slots; no real specimen identity',
        source_provenance='GENERATED_INVENTED_TSV_GEOMETRY_COUNTS_AND_PREFIXES_NOT_REAL_COHORT')
    source = root/'invented_sources'
    source.mkdir()
    output = root/'study'
    genes = tuple(design['panel']['gene_ids'])
    plans = {}
    for ci, case in enumerate((*FIT_IDS, *HELD_IDS)):
        n = 24 if case in FIT_IDS else 2
        ids = tuple(f'{i}x0' for i in range(n))
        selection = source/(case+'.tsv')
        selection.write_text('x\ty\tpixel_x\tpixel_y\n'+''.join(f'{i}\t0\t{i*10}\t0\n' for i in range(n)), encoding='utf-8')
        counts = source/(case+'.tsv.gz')
        # Row/column order deliberately differs from canonical axes. One absent
        # row and one absent H gene exercise zero storage with explicit masks.
        stored_genes = genes if case != 'G2' else genes[:-1]
        rows = ['native\t'+'\t'.join(reversed(stored_genes))]
        for i in reversed(range(n)):
            if case == 'A1' and i == n-1:
                continue
            rows.append(ids[i]+'\t'+'\t'.join(str((ci+i+genes.index(g)) % 5) for g in reversed(stored_genes)))
        counts.write_bytes(gzip.compress(('\n'.join(rows)+'\n').encode('utf-8'), mtime=0))
        def pin(path):
            return SourcePin(path.relative_to(root).as_posix(), path.stat().st_size, digest(path))
        plans[case] = CaseInputPlan(str(root), case, design['cohort']['reported_groups'][case],
            'INVENTED_ONLY:'+case, pin(selection), pin(counts), ids, genes,
            observation_contract=design['observation_contract'])
    geometries = {case: read_native_geometry(plan).as_scene_geometry().to(device='cpu', dtype=torch.float32)
                  for case, plan in plans.items()}
    def evidence_loader(case):
        n = len(plans[case].native_ids)
        generator = torch.Generator().manual_seed(700+(*FIT_IDS, *HELD_IDS).index(case))
        local = torch.randn((n, 197, 768), generator=generator, dtype=torch.float32)*.01
        context = torch.randn((n, 197, 768), generator=generator, dtype=torch.float32)*.01
        weights = torch.full((n, 196), 1/196, dtype=torch.float64)
        geometry = torch.zeros((n, 2), dtype=torch.float64)
        geometry[:, 1] = 1
        rgb = torch.full((n, 6), .5, dtype=torch.float64)
        identity = EvidenceIdentity(scene_id=case, source_id='invented-prefix:'+case,
            feature_recipe_id='INVENTED_INTERFACE_EXPECTED_PREFIX='+ORIGINAL_PREFIX_IDENTITY, extractor_id='INVENTED_NOT_FOUNDATION_FORWARD',
            pretraining_id='ORIGINAL_IMAGE_ONLY_TAIL_LOADER_SEPARATELY_ADMITTED',
            normalization_recipe_id='identity', mask_recipe_id='all_tokens_present',
            coordinate_transform_id='invented_grid', provenance=('INVENTED_COMPUTATIONAL_ONLY',),
            token_layout='cls_then_row_major', supervision_ancestry='image_only')
        names = ('log_native_crop_mass','valid_fraction','local_rgb_mean_r','local_rgb_mean_g',
                 'local_rgb_mean_b','context_rgb_mean_r','context_rgb_mean_g','context_rgb_mean_b')
        return assemble_native_prefix_evidence(local_prefix=local, context_prefix=context,
            geometry=geometries[case], identity=identity, grid_shape=(14,14),
            local_patch_weights=weights.to(torch.float32),
            side_features=torch.cat((geometry,rgb),-1).to(torch.float32), side_feature_names=names,
            exact_prefix_auxiliary=NativePrefixAux(plans[case].native_ids, weights, geometry, rgb))
    auth = lambda cases, phase: CountReadAuthorization('INVENTED_ONLY:'+phase,
        tuple((c, plans[c].admission_digest) for c in cases), phase)
    inputs = StudyInputs(plans=plans, fitting_authorization=auth(FIT_IDS, 'fitting'),
        truth_authorization=auth(HELD_IDS, 'sealed_truth'), evidence_loader=evidence_loader,
        tail_loader=original_tail_loader, seal_verifier=lambda seal: verify_prediction_seal(output, seal))
    identity = StudySourceIdentity('INVENTED_COMPUTATIONAL_ONLY', 'invented-pinned-tsv-and-prefix',
        ('NOT_REAL_EFFICACY', 'ORIGINAL14_STILL_REQUIRED'), design['observation_contract'])
    # Exercise the actual H boundary before any fitting or held truth parsing.
    try:
        inputs.supervision('E1')
    except ValueError:
        pass
    else:
        raise AssertionError('ordinary supervision exposed H truth')
    q = dict(status='CONSTRUCTED_INPUTS_ADMITTED', H_truth_accesses=0,
        owned_process_tree_supervisor=owned_process_tree_supervisor, unit_batch_size=design['resources']['unit_batch_size'],
        inner_fit_seconds=21600, final_fit_seconds=21600, projected_total_seconds=259200,
        max_retained_encoder_scenes=design['resources'].get('max_retained_encoder_scenes',0),
        qualification_policy_id=design['resources'].get('qualification_policy_id'),
        family_fit_seconds={f:dict(inner=21600,final=21600) for f in FAMILIES},
        source_pins=source_pins)
    audit = run_study(design, inputs, identity, output, source_pins=source_pins,
                      qualification=q, device=device, mode='INVENTED_COMPUTATIONAL_ONLY')
    assert audit['computational_complete'] and 'metric_pass' not in audit and 'primary_improvement' not in audit
    # Two updates are required here: one-step fits never consume an accepted
    # postobjective graph and therefore cannot verify production reuse.
    for receipt_path in (output/'fits').rglob('receipt.json'):
        fit = read_json(receipt_path)
        expected = min(design['resources'].get('max_retained_encoder_scenes',0), len(fit['fit_cases']))
        key = ('accepted_encoder_roots_consumed' if fit['family'] in ('M','K7')
               else 'retained_encoder_graphs_consumed')
        assert fit['receipt']['work'][key] == expected, (fit['fit_key'], key)
    seal = verify_prediction_seal(output)
    assert len(seal['fields']) == 68 and len(seal['fits']) == 44
    assert read_json(output/'state.json')['truth_provider_calls'] == 1
    assert saved_score(output) == audit
    try:
        inputs.release_truth_once(seal)
    except RuntimeError:
        pass
    else:
        raise AssertionError('second truth attempt accepted')
    learner = ActualLearners(inputs, identity, design, q, device=device)
    for family in FAMILIES:
        p = learner.reload(family, output/f'fits/final/{family}/17/predictor.pt')
        evidence = evidence_loader('H1')  # fresh object, never fitting evidence
        whole = p.predict(evidence, requested_contract=design['observation_contract'])
        subset_ids = tuple(reversed(evidence.geometry.native_ids))
        subset = p.predict(evidence, native_ids=subset_ids, requested_contract=design['observation_contract'])
        assert subset.native_ids == subset_ids
        assert torch.allclose(subset.mean, whole.mean.flip(0), rtol=2e-5, atol=2e-6)
        wrong = dict(design['observation_contract'], count_unit_id='invented-wrong-unit')
        try:
            p.predict(evidence, requested_contract=wrong)
        except ValueError:
            pass
        else:
            raise AssertionError('wrong count unit admitted')
        del p, evidence, whole, subset
    # Narrow derivative malformed-seal byte-boundary rejection. Copy one tiny H
    # field and seal metadata only, never the44 predictor/optimizer artifacts.
    # This negative probe is not a second full saved-only positive oracle.
    probe = root/'changed_field_byte_boundary_probe'
    probe.mkdir()
    name = next(iter(seal['fields'].values()))
    changed = read_json(output/name)
    changed['mean'][0][0] += 1
    atomic_json(probe/name, changed)
    derivative = copy.deepcopy(seal)
    derivative['artifacts'] = {name: seal['artifacts'][name]}
    derivative['probe_scope'] = 'NARROW_DERIVATIVE_MALFORMED_SEAL_CHANGED_FIELD_BYTES_ONLY'
    atomic_json(probe/'prediction_seal.json', derivative)
    reason = 'saved artifact bytes changed: '+name
    try:
        verify_prediction_seal(probe)
    except ValueError as exc:
        if str(exc) != reason:
            raise AssertionError('byte-boundary probe failed for an unintended reason') from exc
        atomic_json(root/'tamper_rejection.json', dict(expected_rejection=type(exc).__name__, message=str(exc),
            probe_scope=derivative['probe_scope'], copied_prediction_fields=1,
            copied_model_or_training_artifacts=0, full_positive_audit=False))
    else:
        raise AssertionError('prediction seal accepted changed field bytes')
    result = dict(status='INVENTED_COMPUTATIONAL_INTERFACE_CHECK_COMPLETE',
        actual_fit_calls=44, steps_per_fit=2, actual_update_calls=88, sealed_prediction_fields=68,
        held_truth_attempts=1, original_tail_guard='UNCHANGED', metric_or_efficacy_claim=False,
        limitations='44 invented fitting problems; no real count/prefix/pixel or efficacy result')
    atomic_json(root/'check_receipt.json', result)
    return result
