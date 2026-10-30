"""READ_ONLY F-only catalogue locate + opaque SHA/header proof, no restoration.

Only known F-owned bank members are stat/hashed. No NumPy/model import or
numeric array decode, no Bin enumeration, no copies/moves/deletion/extraction.
"""
from pathlib import Path
import ast
import gzip
import hashlib
import json
import math
import stat
import struct
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
F = ('A1', 'B1', 'C1', 'D1')
BLOCK = 1024**2
OUT = Path(__file__).with_name('d405_full_information_recovery_v039.json')
TARGETS = (
    'work/research_hub_20261016/energy_ownfit_local_qualification_v002/run01/ownfit/image_bank/bank.json',
    'work/research_hub_20261016/native_response_optimized_local_actual_v002/run01/study/image_bank/bank.json')


def digest(path):
    before = path.stat()
    if not stat.S_ISREG(before.st_mode):
        raise ValueError('known file is not regular')
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(BLOCK), b''):
            h.update(block)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns, before.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
        raise ValueError('candidate changed during read')
    return dict(bytes=before.st_size, sha256=h.hexdigest())


def metadata(path, compressed=False):
    full = ROOT/path
    result = dict(path=path, **digest(full))
    if compressed:
        h, amount, chunks = hashlib.sha256(), 0, []
        with gzip.open(full, 'rb') as handle:
            for block in iter(lambda: handle.read(BLOCK), b''):
                amount += len(block)
                if amount > 128*1024**2:
                    raise ValueError('metadata exceeds bounded128MiB')
                h.update(block)
                chunks.append(block)
        result.update(uncompressed_bytes=amount, uncompressed_sha256=h.hexdigest())
        value = json.loads(b''.join(chunks).decode('utf-8-sig'))
    else:
        value = json.loads(full.read_text(encoding='utf-8-sig'))
    return value, result


def known_owned_path(relative):
    if not isinstance(relative, str) or '\\' in relative or ':' in relative or '..' in Path(relative).parts:
        raise ValueError('noncanonical catalogue path')
    path = ROOT/relative
    if not path.resolve(strict=False).is_relative_to(ROOT):
        raise ValueError('path outside sole repo')
    for p in (path, *path.parents):
        if p == ROOT.parent:
            break
        if not p.exists():
            continue
        info = p.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
            raise ValueError('reparse/junction path refused')
    return path


def header(path):
    with path.open('rb') as handle:
        if handle.read(6) != b'\x93NUMPY':
            raise ValueError('not NPY')
        version = tuple(handle.read(2))
        width = 2 if version == (1, 0) else 4
        size = int.from_bytes(handle.read(width), 'little')
        if size > 32768:
            raise ValueError('NPY header over32KiB')
        info = ast.literal_eval(handle.read(size).decode('utf-8' if version == (3, 0) else 'latin1'))
    return dict(dtype=info['descr'], shape=list(info['shape']), fortran_order=info['fortran_order'])


def main():
    catalogue, catalogue_pin = metadata('archive/project_reset_20261024/closed_bank_payload_catalogue.json.gz', True)
    lineage, lineage_pin = metadata('archive/project_reset_20261024/inventory/bank_metadata_lineage.json.gz', True)
    if lineage_pin['uncompressed_sha256'] != '731ab0234240e0426bc5d56c601ad9b838ed3f2fa393197fcfdc9aaa40494ed2':
        raise ValueError('lineage archive does not match catalogue pin')
    rows = catalogue['records']
    index = {r['path']: r for r in rows}
    if len(index) != len(rows):
        raise ValueError('duplicate logical catalogue path')
    F_by_content = {}
    for row in rows:
        if row['case'] in F:
            F_by_content.setdefault((row['bytes'], row['declared_sha256']), []).append(row)
    bank_cache = {}
    lineage_index = {r['manifest']: r for r in lineage['banks']}
    verified, failures, bindings = {}, [], []
    result = dict(schema='d405.full_information_recovery.v039', created_utc=datetime.now(timezone.utc).isoformat(),
                  status='READ_ONLY_F_RECOVERY_LOCATE_NO_RESTORE_OR_SCIENTIFIC_RELEASE',
                  audit_source_sha256=digest(Path(__file__))['sha256'],
                  metadata_pins=[catalogue_pin, lineage_pin], bank_metadata=[], bindings=bindings,
                  physical_byte_proofs=[], unresolved=failures,
                  actions=dict(hash_read_block_bytes=BLOCK, NPY_header_cap=32768,
                    F_only=True, token_numeric_decodes=0, H_payload_reads=0, count_label_reads=0,
                    weight_reads=0, images=0, model_imports=0, fits=0, Recycle_Bin_enumerations=0,
                    restores=0, copies=0, moves=0, deletes=0, encoder_extractions=0,
                    downloads=0, installs=0, server=0, Git_mutations=0))

    def bank(path):
        if path not in bank_cache:
            value, proof = metadata(path)
            previous = lineage_index.get(path)
            proof['lineage_metadata_sha_match'] = proof['sha256'] == previous['manifest_sha256'] if previous else None
            proof['case_ids'] = value['case_ids']
            proof['identity'] = value['identity']
            proof['image_spec'] = value['image_spec']
            bank_cache[path] = value
            result['bank_metadata'].append(proof)
        return bank_cache[path]

    for target in TARGETS:
        target_bank = bank(target)
        parent = str(Path(target).parent).replace('\\', '/')
        for case in F:
            for shard in target_bank['shards'].get(case, []):
                for role, member in sorted(shard['members'].items()):
                    logical = parent+'/'+member['file']
                    desired = (member['bytes'], member['sha256'])
                    catalogue_row = index.get(logical)
                    binding = dict(logical_path=logical, target_manifest=target, case_id=case, role=role,
                                   start=shard['start'], stop=shard['stop'], bytes=desired[0], sha256=desired[1],
                                   shape=member['shape'], dtype=member['dtype'],
                                   logical_file_present_now=known_owned_path(logical).is_file(), status='UNRESOLVED')
                    candidates = []
                    if catalogue_row:
                        if (catalogue_row['case'] != case or (catalogue_row['bytes'], catalogue_row['declared_sha256']) != desired):
                            raise ValueError('target metadata/catalogue conflict')
                        canonical = index[catalogue_row['canonical_retained_physical_path']]
                        if canonical['case'] in F:
                            candidates.append(canonical)
                        if binding['logical_file_present_now']:
                            candidates.append(catalogue_row)
                    candidates.extend(F_by_content.get(desired, []))
                    tried = set()
                    for candidate in candidates:
                        physical = candidate['path']
                        if physical in tried:
                            continue
                        tried.add(physical)
                        path = known_owned_path(physical)
                        if not path.is_file():
                            continue
                        if path.stat().st_size != desired[0]:
                            continue
                        if physical not in verified:
                            proof = dict(path=physical, case_id=candidate['case'], role=candidate['role'],
                                         bank_manifest=candidate['bank_manifest'], **digest(path), header=header(path))
                            verified[physical] = proof
                            if len(verified) % 200 == 0:
                                print(json.dumps(dict(verified_files=len(verified), opaque_hashed_bytes=sum(p['bytes'] for p in verified.values()))), flush=True)
                        proof = verified[physical]
                        if (proof['bytes'], proof['sha256']) != desired:
                            continue
                        if proof['header']['shape'] != member['shape'] or proof['header']['dtype'] != member['dtype'] or proof['header']['fortran_order']:
                            continue
                        source_bank = bank(candidate['bank_manifest'])
                        target_spec, source_spec = target_bank['image_spec'], source_bank['image_spec']
                        compared = ('base_reference', 'frozen_prefix_identity', 'initial_tail_identity',
                                    'prefix_boundary', 'render_recipe', 'recipe', 'embedding_dim', 'prefix_tokens', 'spatial_tokens')
                        matches = {k: source_spec.get(k) == target_spec.get(k) for k in compared}
                        # The source mapping is content-exact even for repeated
                        # constant geometry. Token/descriptor/rgb contexts also
                        # retain role/case ancestry, checked separately below.
                        role_match = candidate['role'] == role
                        same_case = candidate['case'] == case
                        binding.update(status='VERIFIED_RETAINED_INPLACE_ALIAS', physical_path=physical,
                            physical_proof_key=physical, canonical_case=candidate['case'], canonical_role=candidate['role'],
                            role_match=role_match, same_case=same_case, recipe_matches=matches,
                            target_case_identity=target_bank['cases'].get(case),
                            source_case_identity=source_bank['cases'].get(candidate['case']),
                            exact_content_cross_case_alias=(not same_case), alias_does_not_merge_sources=True)
                        break
                    if binding['status'] == 'UNRESOLVED':
                        failures.append(dict(logical_path=logical, bytes=desired[0], sha256=desired[1],
                                             reason='no currently existing verified F-owned candidate among catalogue/lineage bound paths'))
                    bindings.append(binding)
    result['physical_byte_proofs'] = list(verified.values())
    by_case = {}
    for case in F:
        subset = [b for b in bindings if b['case_id'] == case]
        by_case[case] = dict(logical_members=len(subset), missing_logical_members=sum(not b['logical_file_present_now'] for b in subset),
                            verified_aliases=sum(b['status'] != 'UNRESOLVED' for b in subset),
                            unresolved=sum(b['status'] == 'UNRESOLVED' for b in subset),
                            local_context_resolved=sum(b['role'] in ('local','context') and b['status'] != 'UNRESOLVED' for b in subset))
    result['summary'] = dict(logical_members=len(bindings), missing_logical_members=sum(not b['logical_file_present_now'] for b in bindings),
        verified_inplace_alias_bindings=sum(b['status'] != 'UNRESOLVED' for b in bindings),
        unique_physical_files_hashed=len(verified), unique_physical_bytes_hashed=sum(x['bytes'] for x in verified.values()),
        unresolved_logical_bytes=sum(x['bytes'] for x in failures), unresolved_logical_members=len(failures), by_case=by_case,
        recipe_mismatch_bindings=sum(not all(b.get('recipe_matches', {}).values()) for b in bindings if b['status'] != 'UNRESOLVED'),
        cross_case_content_aliases=sum(b.get('exact_content_cross_case_alias', False) for b in bindings))
    result['scope_boundary'] = dict(opaque_hash_not_numeric_analysis=True, F_values_newly_decoded=False,
        full_four_sources_retained=True, no_768_substitution=True,
        legacy_loader='old DirectoryBank expects original paths; this new mapping enables a separately authorized read-only resolver, not silent cache-identity reuse',
        method_binding='current prototype HField[n,768] does NOT consume full197 local/context; adapter/model integration is still required',
        original_inputs_encoder='not opened; source/weight/tail metadata only',
        scientific_status='no scientific fit/ranking/resource release; both goals remain UNPROVEN')
    OUT.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(result['summary'], indent=2), flush=True)


if __name__ == '__main__':
    main()
