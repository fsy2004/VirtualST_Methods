"""ONE frozen B-only original-assay resource qualification, without a learner.

ROOT must freeze a NEW plan/output and this exact script before invoking it.
The old actual v001/run01 is an immutable input ancestor, never an invocation.
This program reuses its authenticated original assay conversions and complete H
bank. It calls the real prepare_native, then qualifies selected-cache reads and
on-disk reuse. No image decode, model factory, weights, optimizer, C RNA or held
RNA is requested. Historical conversion/image-build work is explicitly excluded.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import threading
import time
import traceback

sys.dont_write_bytecode = True


R = Path('C:/Users/fsy/Desktop/VirtualST_Methods').resolve()
OLD = R/'work/research_hub_20261016/native_response_optimized_local_actual_v001/run01'
B_IDS = ('B1', 'C1', 'D1')
C_IDS = ('A1',)
HELD_IDS = ('E1', 'F1', 'G2', 'H1')
ALL_IDS = B_IDS+C_IDS+HELD_IDS
MAX_SECONDS = 300
MAX_RSS = 3758096384  # 3.5 GiB, own PID only; sampled, not a continuous peak.
SAMPLE_SECONDS = .1
PLAN_SCHEMA = 'virtualst.optimized.assay_resource_profile.v003'
GAUGES = {'assay_leaf_cache_resident_bytes', 'assay_leaf_cache_peak_bytes',
          'assay_leaf_cache_max_reader_payload_bytes'}


def main():
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    plan_path = Path(args.plan).resolve(strict=True)
    if plan_path.stat().st_size > 16*1024**2:
        raise ValueError('Bounded qualification plan required')
    plan_raw = plan_path.read_bytes()
    plan = json.loads(plan_raw)
    if plan.get('schema') != PLAN_SCHEMA:
        raise ValueError('A NEW assay-resource v002 plan is required')
    seconds = plan['total_seconds']
    rss_cap = plan['max_process_RSS_bytes']
    if (type(seconds) not in (int, float) or not math.isfinite(seconds)
            or not 0 < seconds <= MAX_SECONDS or type(rss_cap) is not int
            or not 0 < rss_cap <= MAX_RSS):
        raise ValueError('Prospective maximum 300s/3.5GiB; no extension/fallback')
    out = Path(args.output).resolve()
    allowed = R/'work/research_hub_20261016'
    if (out != (R/plan['output']).resolve() or not out.is_relative_to(allowed)
            or out == allowed or out.is_relative_to(OLD.parent)
            or any(p.is_symlink() or (hasattr(p, 'is_junction') and p.is_junction())
                   for p in (out, *out.parents))):
        raise ValueError('Exact frozen NEW plain exclusive qualification output required')
    out.mkdir(parents=True, exist_ok=False)
    deadline = started+seconds
    stop = threading.Event()
    phase = 'runtime_admission'
    ledger = None
    proc = None
    monitor = None
    phase_receipts = []
    io_lock = threading.RLock()
    io = dict(metadata_read_bytes=len(plan_raw), pin_hash_read_bytes=0,
              metadata_write_bytes=0, metadata_write_returns=0,
              return_digest_bytes=0)
    peaks = dict(own_pid=os.getpid(), sample_interval_seconds=SAMPLE_SECONDS,
                 sampled_RSS=0, samples=0, sampling_failures=0)
    report = dict(schema=PLAN_SCHEMA+'.result', complete=False,
                  plan=dict(path=str(plan_path), bytes=len(plan_raw),
                            sha256=hashlib.sha256(plan_raw).hexdigest()),
                  started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  output=str(out), resource_caps=dict(total_seconds=seconds,
                                                     max_process_RSS_bytes=rss_cap))

    def emit(name, **fields):
        payload=dict(phase=name, elapsed_seconds=time.monotonic()-started)
        payload.update(fields)
        print(json.dumps(payload, allow_nan=False), flush=True)

    def owned_path(name):
        path = out/name
        if path.resolve().parent != out or Path(name).name != name:
            raise ValueError('Flat owned receipt path required')
        return path

    def write(name, value):
        raw = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+'\n').encode()
        with owned_path(name).open('xb') as stream:
            amount = stream.write(raw)
            if amount != len(raw):
                raise OSError('Incomplete exclusive qualification receipt')
            stream.flush()
        with io_lock:
            io['metadata_write_bytes'] += amount
            io['metadata_write_returns'] += 1
        return dict(path=str(out/name), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())

    def guard():
        if time.monotonic() >= deadline:
            raise TimeoutError('Frozen qualification deadline')
        if proc is not None and proc.memory_info().rss > rss_cap:
            raise MemoryError('Frozen own-PID RSS cap')

    def counts():
        return {} if ledger is None else dict(ledger.counts)

    def io_snapshot():
        with io_lock:
            return dict(io)

    def gauge(key):
        return key in GAUGES or key.startswith('assay_max_') or key.endswith('_peak_bytes')

    @contextmanager
    def measured(name):
        nonlocal phase
        previous_phase = phase
        phase = name
        before = counts()
        before_io = io_snapshot()
        entered = time.monotonic()
        emit('PHASE_ENTRY', stage=name)
        ok = False
        try:
            guard()
            yield
            guard()
            ok = True
        finally:
            after = counts()
            after_io = io_snapshot()
            delta = {k: after.get(k, 0)-before.get(k, 0)
                     for k in sorted(set(before)|set(after)) if not gauge(k)}
            if any(value < 0 for value in delta.values()):
                raise ValueError('An additive resource counter decreased')
            receipt = dict(stage=name, returned=ok,
                           elapsed_seconds=time.monotonic()-entered,
                           cumulative_elapsed_seconds=time.monotonic()-started,
                           cumulative_counts=after, additive_delta_counts=delta,
                           gauges_before={k:v for k,v in before.items() if gauge(k)},
                           gauges_after={k:v for k,v in after.items() if gauge(k)},
                           qualifier_io_cumulative=after_io,
                           qualifier_io_delta={k:after_io[k]-before_io[k] for k in after_io},
                           peaks=dict(peaks))
            phase_receipts.append(receipt)
            write('phase_'+str(len(phase_receipts)).zfill(2)+'.json', receipt)
            emit('PHASE_RETURN' if ok else 'PHASE_FAILED', stage=name,
                 seconds=receipt['elapsed_seconds'])
            if ok:
                phase = previous_phase

    def resolve_repo(value):
        raw = Path(value)
        path = (R/raw).resolve(strict=True)
        if '..' in raw.parts or not path.is_relative_to(R):
            raise ValueError('Pinned input/source must remain within the sole repository')
        if path.is_symlink() or (hasattr(path, 'is_junction') and path.is_junction()):
            raise ValueError('Plain pinned source required')
        return path

    def pinned(pin, expected=None):
        if type(pin) is not dict or set(pin) != {'path', 'bytes', 'sha256'}:
            raise ValueError('Exact path/bytes/SHA256 pin required')
        path = resolve_repo(pin['path'])
        if expected is not None and path != Path(expected).resolve(strict=True):
            raise ValueError('Frozen input pin points at the wrong ancestor')
        digest = hashlib.sha256()
        amount = 0
        with path.open('rb') as stream:
            while True:
                guard()
                block = stream.read(1024*1024)
                if not block:
                    break
                digest.update(block)
                amount += len(block)
                with io_lock:
                    io['pin_hash_read_bytes'] += len(block)
        if amount != pin['bytes'] or digest.hexdigest() != pin['sha256']:
            raise ValueError('Qualification input/script pin changed: '+str(path))
        return path

    def metadata(path):
        guard()
        if path.stat().st_size > 16*1024**2:
            raise ValueError('Bounded input metadata required')
        raw = path.read_bytes()
        with io_lock:
            io['metadata_read_bytes'] += len(raw)
        def pairs(items):
            result = {}
            for key, value in items:
                if key in result:
                    raise ValueError('Duplicate input metadata key')
                result[key] = value
            return result
        return json.loads(raw, object_pairs_hook=pairs,
                          parse_constant=lambda value: (_ for _ in ()).throw(
                              ValueError('Nonfinite input metadata')))

    def monitor_own_pid():
        heartbeat = time.monotonic()+20
        sequence = 0
        while not stop.wait(SAMPLE_SECONDS):
            try:
                rss = proc.memory_info().rss
                peaks['samples'] += 1
                peaks['sampled_RSS'] = max(peaks['sampled_RSS'], rss)
                now = time.monotonic()
                violation = ('WALL_DEADLINE' if now >= deadline else
                             'OWN_PID_RSS' if rss > rss_cap else None)
                if violation:
                    # Only this process exits. Source leases may be in flight;
                    # this is a retained failure, never rollback/completion.
                    failure = dict(complete=False, hard_stop=violation, stage=phase,
                                   own_pid=os.getpid(), elapsed_seconds=now-started,
                                   peaks=dict(peaks), last_cumulative_counts=counts(),
                                   qualifier_io=io_snapshot(),
                                   in_flight_work='UNKNOWN_AFTER_LAST_RECORDED_COUNTER',
                                   retry='FORBIDDEN_SAME_PLAN_OUTPUT_NO_CAP_EXTENSION')
                    try:
                        write('HARD_STOP.json', failure)
                        emit('QUALIFICATION_HARD_STOP', reason=violation, stage=phase)
                    finally:
                        os._exit(124 if violation == 'WALL_DEADLINE' else 137)
                if now >= heartbeat:
                    sequence += 1
                    write('progress_'+str(sequence).zfill(3)+'.json',
                          dict(stage=phase, elapsed_seconds=now-started, peaks=dict(peaks),
                               cumulative_counts=counts(), qualifier_io=io_snapshot()))
                    emit('HEARTBEAT', stage=phase, sampled_RSS=peaks['sampled_RSS'])
                    heartbeat = now+20
            except Exception:
                peaks['sampling_failures'] += 1

    try:
        import psutil
        proc = psutil.Process(os.getpid())
        peaks['sampled_RSS'] = proc.memory_info().rss
        peaks['samples'] = 1
        monitor = threading.Thread(target=monitor_own_pid, daemon=True)
        monitor.start()
        # No factory/encoder/weight/CUDA setup is imported or called here.
        # Python package initialization imports production definitions; it does
        # not construct a predictor, backbone, optimizer or tensor state bundle.
        sys.path.insert(0, str(R/'src'))
        sys.dont_write_bytecode = True
        import torch
        from virtualst.native_response_optimized_v001.contracts import (
            FitConfig, Limits, Ledger, IMAGE_RECIPE, tensor_record)
        from virtualst.native_response_optimized_v001.adapters import hcase_her2st
        from virtualst.native_response_optimized_v001.source import DirectoryAssay, SourceSession
        from virtualst.native_response_optimized_v001.imaging import ImageBank
        from virtualst.native_response_optimized_v001.preparation import prepare_native
        from virtualst.native_response_optimized_v001.persistence import _source_snapshot

        ledger = Ledger()
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision('highest')
        with measured('frozen_source_and_metadata_admission'):
            script_pin = plan['execution_script']
            pinned(script_pin, Path(__file__))
            source_pins = _source_snapshot(plan['source_pins'], deadline=deadline, ledger=ledger)
            input_path = pinned(plan['input_manifest'],
                R/'manifests/native_response_optimized_local_20261020_inputs_v001.json')
            card_path = pinned(plan['reference_actual_card'],
                R/'protocols/NATIVE_RESPONSE_OPTIMIZED_LOCAL_ACTUAL_20261020_v001.json')
            inputs = metadata(input_path)
            card = metadata(card_path)
            if (tuple(card['B_case_ids']) != B_IDS or tuple(card['C_case_ids']) != C_IDS
                    or tuple(card['held_case_ids']) != HELD_IDS
                    or card['input_manifest'] != plan['input_manifest']
                    or sum(card['original_support_counts'].values()) != 3487):
                raise ValueError('Original frozen B/C/held inputs/complete support roster changed')
            config = FitConfig(**card['model_config'])
            limits = Limits(**card['limits'])
            if (config.panel_size != 128 or config.rank != 2 or config.seed != 41
                    or limits.row_block != 4 or limits.gene_block != 64
                    or limits.max_array_bytes != 1073741824
                    or limits.max_assay_leaf_cache_bytes != 8388608):
                raise ValueError('Original panel/math/limits or explicit8MiB leaf contract changed')
            relative = 'src/virtualst/native_response_optimized_v001/adapters.py'
            if next(x for x in source_pins if x['path']==relative) != next(x for x in card['source_pins'] if x['path']==relative):
                raise ValueError('Historical H-intake source changed')
            reference = pinned(plan['reference_imaging_source'])
            old_imaging = next(x for x in card['source_pins'] if x['path']=='src/virtualst/native_response_optimized_v001/imaging.py')
            if any(plan['reference_imaging_source'][k]!=old_imaging[k] for k in ('bytes','sha256')):
                raise ValueError('Historical real H-profile imaging source differs')
            before = reference.read_bytes()
            after = (R/'src/virtualst/native_response_optimized_v001/imaging.py').read_bytes()
            with io_lock:io['metadata_read_bytes'] += len(before)+len(after)
            if (before.split(b'class ImageBank:',1)[0]!=after.split(b'class ImageBank:',1)[0]
                    or before.split(b'class ImageEngine:',1)[1]!=after.split(b'class ImageEngine:',1)[1]):
                raise ValueError('Historical renderer/RoleTail/ImageEngine numeric recipe changed')
            report['image_recipe_reuse'] = dict(reference_source=plan['reference_imaging_source'],
                exact_sections=['entire source before ImageBank','entire ImageEngine and suffix'],
                changed_section='ImageBank integrity pass only; numeric used-shard reader preserved/reviewed')
            specs = {}
            by_id = {row['case_id']:row for row in inputs['cases']}
            if len(by_id) != len(inputs['cases']) or not set(ALL_IDS) <= set(by_id):
                raise ValueError('Original input roster is incomplete/ambiguous')
            for cid in ALL_IDS:
                row = by_id[cid]
                spec = {key:row[key] for key in ('case_id', 'patient_id',
                    'reported_patient_id', 'source_id', 'alias_ids')}
                # C and held mappings never even acquire a count-path entry.
                kinds = ('image', 'selection', 'counts') if cid in B_IDS else ('image', 'selection')
                for kind in kinds:
                    pin = row['files'][kind]
                    spec[kind] = dict(pin, path=str(resolve_repo(pin['path'])))
                specs[cid] = spec

        with measured('all_original_H_only_admission_no_pixels'):
            cases = {}
            for cid in ALL_IDS:
                guard()
                cases[cid] = hcase_her2st(specs[cid], limits=limits, ledger=ledger, deadline=deadline)
                if cases[cid].n_supports != card['original_support_counts'][cid]:
                    raise ValueError('Full original support roster changed')

        with measured('B_original_conversions_verified_read_only_reuse'):
            if set(plan['original_assays']) != set(B_IDS):
                raise ValueError('Exactly B-only original assay ancestors required')
            assays = {}
            assay_reuse = {}
            for cid in B_IDS:
                entry = plan['original_assays'][cid]
                directory = resolve_repo(entry['directory'])
                if directory != OLD/'original_assays'/cid:
                    raise ValueError('Only the frozen complete original conversion can be reused')
                pinned(entry['metadata'], directory/'assay.json')
                assay = DirectoryAssay(directory, limits=limits, ledger=ledger)
                provenance = assay.metadata['provenance']
                if (provenance.get('kind') != 'HER2ST_original_gzip_TSV_conversion'
                        or provenance.get('raw_gene_identifiers_unchanged') is not True
                        or provenance.get('selection_supports') != cases[cid].n_supports
                        or assay.support_ids != cases[cid].support_ids
                        or any(provenance.get(kind) != specs[cid][kind]
                               for kind in ('image', 'selection', 'counts'))):
                    raise ValueError('Reused original conversion ancestry/support recipe changed')
                assays[cid] = assay
                assay_reuse[cid] = dict(directory=str(directory), identity=assay.identity,
                    metadata=entry['metadata'], supports=len(assay.support_ids),
                    original_genes=len(assay.gene_ids), raw_ancestry=provenance,
                    mode='READ_ONLY_PREEXISTING_COMPLETE_ORIGINAL_CONVERSION')
            session = SourceSession(cases, assays, limits=limits, ledger=ledger)
            session.check_roles(B_IDS, C_IDS, HELD_IDS)

        with measured('saved_complete_H_bank_verified_read_only_reuse'):
            entry = plan['image_bank']
            bank_directory = resolve_repo(entry['directory'])
            if bank_directory != OLD/'study/image_bank':
                raise ValueError('Only the frozen saved complete original H bank may be reused')
            pinned(entry['metadata'], bank_directory/'bank.json')
            raw_bank = ImageBank(bank_directory, session.H_only(), limits=limits, ledger=ledger)
            if set(raw_bank.case_ids) != set(ALL_IDS) or raw_bank.image_spec['recipe'] != IMAGE_RECIPE:
                raise ValueError('Exact complete original H bank/feature contract required')

        class QualificationBank:
            """Forward genuine immutable H evidence; change cache location ONLY."""
            directory = out/'bank_location_for_cache_only'
            case_ids = raw_bank.case_ids
            embedding_dim = raw_bank.embedding_dim
            @property
            def image_spec(self):
                return raw_bank.image_spec
            @property
            def identity(self):
                return raw_bank.identity
            def validate(self):
                guard()
                raw_bank.validate()
                guard()
                return self
            def descriptor_rows(self, cid, start, stop):
                if cid not in B_IDS:
                    raise ValueError('Only B descriptors enter B preparation')
                guard()
                return raw_bank.descriptor_rows(cid, start, stop)

        bank = QualificationBank()
        # This transparent instrument preserves the real method and return value.
        # It exposes the first scan/cache boundary without copying its arithmetic.
        original_install = session.install_panel_cache
        def instrumented_install(ids, genes, directory, *, deadline=deadline):
            if tuple(ids) != B_IDS or Path(directory) != out/'assay_panel_caches':
                raise ValueError('Qualification cache must stay B-only and in NEW output')
            with measured('B_selected_panel_cache_create_inside_exact_prepare'):
                return original_install(ids, genes, directory, deadline=deadline)
        session.install_panel_cache = instrumented_install
        with measured('exact_full_B_prepare_native'), raw_bank.lease(B_IDS):
            prep = prepare_native(session, bank, B_IDS, config=config, limits=limits,
                                  ledger=ledger, deadline=deadline)
            prep.validate()
            if prep.B_case_ids != B_IDS or len(prep.gene_ids) != 128:
                raise ValueError('Exact B preparation/128gene selection failed')
            prep_meta = prep.metadata()
            prep_record = write('preparation_metadata.json', prep_meta)

        def selected_read_sweep(active_session):
            digest = hashlib.sha256()
            rows = entries = 0
            with active_session.lease(B_IDS, include_assays=True):
                for cid in B_IDS:
                    case = cases[cid]
                    for r0 in range(0, case.n_supports, limits.row_block):
                        r1 = min(case.n_supports, r0+limits.row_block)
                        rows += r1-r0
                        for g0 in range(0, len(prep.gene_ids), limits.gene_block):
                            guard()
                            genes = prep.gene_ids[g0:g0+limits.gene_block]
                            y, mask = active_session.assay_block(cid, r0, r1, genes)
                            for value in (y, mask):
                                array = value.detach().contiguous().numpy()
                                payload = memoryview(array).cast('B')
                                digest.update(payload)
                                with io_lock:
                                    io['return_digest_bytes'] += len(payload)
                            entries += y.numel()
            return dict(complete_rows=rows, native_entries=entries,
                        returned_values_mask_sha256=digest.hexdigest(),
                        recipe='case_B1_C1_D1_then_native_rows_then_selected_rank_order_blocks_Y64_Mbool')

        with measured('B_selected_panel_first_full_read'):
            first_read = selected_read_sweep(session)
            if first_read['complete_rows'] != sum(cases[c].n_supports for c in B_IDS):
                raise ValueError('Complete B support read required')

        with measured('B_selected_panel_disk_reuse_fresh_session'):
            reused = SourceSession(cases, assays, limits=limits, ledger=ledger)
            reused.check_roles(B_IDS, C_IDS, HELD_IDS)
            reuse_identities = reused.install_panel_cache(B_IDS, prep.gene_ids,
                out/'assay_panel_caches', deadline=deadline)

        with measured('B_selected_panel_reused_full_read'):
            reused_read = selected_read_sweep(reused)
            if reused_read != first_read:
                raise ValueError('On-disk selected cache reuse changed complete returned native bytes')

        with measured('full_original_ancestry_and_source_end_hashes'):
            for cid in B_IDS:
                assays[cid].validate()
                pinned(plan['original_assays'][cid]['metadata'], assays[cid].directory/'assay.json')
            raw_bank.validate()
            pinned(plan['image_bank']['metadata'], bank_directory/'bank.json')
            pinned(plan['input_manifest'], input_path)
            pinned(plan['reference_actual_card'], card_path)
            pinned(plan['execution_script'], Path(__file__))
            end_sources = _source_snapshot(source_pins, deadline=deadline, ledger=ledger)
            if end_sources != source_pins:
                raise ValueError('Source changed during qualification')
            if (ledger.counts.get('assay_leaf_cache_resident_bytes', 0) != 0
                    or ledger.counts.get('assay_leaf_cache_max_reader_payload_bytes', 0) > 8388608
                    or ledger.counts.get('assay_max_active_readers', 0) > 6):
                raise ValueError('B-only original+panel active leaf ownership bound failed')
            forbidden = ('optimizer_attempts', 'optimizer_commits', 'fit_entries',
                         'fit_predictors_returned', 'image_decodes', 'image_factory_attempts',
                         'prefix_view_forwards', 'tail_constructions', 'retained_factory_attempts')
            if any(ledger.counts.get(key, 0) for key in forbidden):
                raise ValueError('A prohibited fit/image/model phase was entered')

        guard()
        report.update(complete=True, status='RESOURCE_QUALIFIED_NO_SCIENTIFIC_RESULT',
            source_pins=source_pins, input_manifest=plan['input_manifest'],
            reference_actual_card=plan['reference_actual_card'],
            limits=limits.to_dict(), model_config=config.to_dict(), B_case_ids=list(B_IDS),
            C_target_accesses=0, held_target_accesses=0, image_pixel_decodes=0,
            model_factory_calls=0, optimizer_updates=0, scientific_fits=0,
            original_H_identities={cid:case.identity for cid,case in cases.items()},
            original_B_conversion_reuse=assay_reuse,
            H_bank=dict(directory=str(bank_directory), identity=raw_bank.identity,
                        metadata=plan['image_bank']['metadata'], image_spec=raw_bank.image_spec,
                        full_supports=sum(case.n_supports for case in cases.values()),
                        mode='IMMUTABLE_SAVED_GENUINE_PREFIX_AND_DESCRIPTOR_REUSE'),
            qualification_adapter=dict(real_bank_directory=str(bank_directory),
                virtual_directory=str(bank.directory), actual_new_cache_root=str(out/'assay_panel_caches'),
                effect='ONLY_prepare_native_cache_destination_parent_changed; all_bank_reads_validation_identity_and_descriptors_forward_to_original'),
            preparation=dict(identity=prep.identity, metadata=prep_record,
                gene_ids=list(prep.gene_ids), c_B=float(prep.c_B), patient_D=prep.patient_D,
                patient_N=prep.patient_N, second_moment=prep_meta['fit']['second_moment'],
                numeric_state_specs={k:tensor_record(v) for k,v in prep.state_dict().items()}),
            selected_first_read=first_read, selected_reused_read=reused_read,
            reused_cache_identities=reuse_identities, reader_policy=reused.assay_resource_policy,
            resources=ledger.snapshot(), phase_receipts=phase_receipts,
            qualifier_io=io_snapshot(), peaks=dict(peaks),
            elapsed_seconds=time.monotonic()-started,
            accounting=dict(counters='raw cumulative ledger plus additive phase deltas; nested phases overlap and MUST NOT be summed',
                gauges='resident/peak/max fields are gauges, NEVER cumulative work',
                physical_read='assay_physical_read_bytes is payload leaf reads ONLY; full_hash_bytes is additional complete-file read/hash work, including repeated original ancestry checks',
                other_read='leaf_hash_bytes also includes cache-sealing rereads and imagebank leaf authentication; source pin/hash reads and qualifier metadata reads are reported separately',
                copy_write='source/assay/panel/image counters retain their original meanings; no alias-summed grand total; NPY header/stat/JSON parser internal I/O and allocator copies are not completely instrumented',
                disk='bytes returned by file reads are instrumented I/O, not physical device traffic; OS page-cache/disk traffic UNKNOWN',
                report='ledger and qualifier_io sealed before terminal report serialization; terminal stdout reports the report bytes/SHA'),
            limitations=['Historical original-assay conversion and H-bank creation were reused, not timed as fresh work; this is not cold end-to-end study cost.',
                'Imageprofile03 is separate existing image/device evidence; no image inference, optimizer, C RNA or held RNA is qualified here.',
                'Complete saved bank hash validation includes all eight H cases; descriptor payload reads are B-only.',
                'Own-PID RSS is sampled at 0.1s; allocator/transient peaks between samples and page cache are UNKNOWN.',
                'A finite sampler hard stop preserves last counters and UNKNOWN in-flight work; no transactional rollback is claimed.',
                'Exact assay/preparation code is shared with production; transparent bank-location adapter redirects only new cache writes; real controlled ImageBank B pass active.',
                'No scientific metric, predictor, method efficacy, independent confirmation, or whole-study cost closure follows.'])
        receipt = write('assay_profile_report.json', report)
        guard()
        stop.set()
        if monitor is not None:
            monitor.join(timeout=1)
        emit('ASSAY_RESOURCE_QUALIFICATION_COMPLETE', report=receipt,
             elapsed_seconds=time.monotonic()-started, peaks=dict(peaks),
             qualifier_io_after_report=io_snapshot())
    except BaseException as error:
        # Keep all NEW partial files and old ancestors intact. Never retry here.
        failure = dict(report, complete=False, status='RESOURCE_QUALIFICATION_FAILED',
            stage=phase, error=dict(type=type(error).__name__, message=str(error)),
            elapsed_seconds=time.monotonic()-started, peaks=dict(peaks),
            resources=ledger.snapshot() if ledger is not None else 'NOT_INITIALIZED',
            phase_receipts=phase_receipts, qualifier_io=io_snapshot(),
            partial_work='Retained recorded work; opaque in-flight/failed operation tail UNKNOWN',
            retry='FORBIDDEN_SAME_PLAN_OUTPUT_NO_CAP_EXTENSION')
        try:
            write('FAILED.json', failure)
        finally:
            stop.set()
        emit('ASSAY_RESOURCE_QUALIFICATION_FAILED', stage=phase,
             error_type=type(error).__name__, message=str(error))
        traceback.print_exc()
        raise
    finally:
        stop.set()


if __name__ == '__main__':
    main()
