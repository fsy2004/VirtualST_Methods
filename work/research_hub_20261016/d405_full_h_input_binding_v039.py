"""Explicit F-only raw-input binding, opaque byte checks, no token decoding.

Uses actual full-H loader API and audited native IDs/positions. No model,
weights, counts, held arrays, fit, restoration or extraction is invoked.
"""
import hashlib
import json
from pathlib import Path


def run():
    from work.research_hub_20261016.d405_full_h_v039 import full_field_from_recovery
    root=Path(__file__).resolve().parents[2]
    folder=Path(__file__).resolve().parent
    def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    source=folder/'d405_full_h_v039.py';source_sha=sha(source)
    recovery=folder/'d405_full_information_recovery_v039.json'
    audit=folder/'d405_fitting_payload_v039.json'
    target='work/research_hub_20261016/energy_ownfit_local_qualification_v002/run01/ownfit/image_bank/bank.json'
    args=dict(repository_root=root,recovery_path=str(recovery.relative_to(root)),
              expected_recovery_sha256=sha(recovery),F_audit_path=str(audit.relative_to(root)),
              expected_F_audit_sha256=sha(audit),target_manifest=target)
    cases=[]
    for case in ('A1','B1','C1','D1'):
        field=full_field_from_recovery(**args,case_id=case)
        signature=field.signature()  # hashes raw role files, never np.load token values
        cases.append(dict(case_id=case,field_id=field.field_id,native_supports=len(field.support_ids),
                          actual_full_input_signature=signature,
                          roles={r:len(rows) for r,rows in field.provider.members.items()},
                          scope=field.provider.material_scope))
    rejected=False
    try:full_field_from_recovery(**args,case_id='E1')
    except ValueError:rejected=True
    if not rejected:raise RuntimeError('held filesystem scope unexpectedly admitted')
    if sha(source)!=source_sha:raise RuntimeError('full-H source changed during binding')
    receipt=dict(schema='d405.full_h_input_binding.v039',source_sha256=source_sha,
                 recovery_sha256=args['expected_recovery_sha256'],audit_sha256=args['expected_F_audit_sha256'],
                 cases=cases,total_native_supports=sum(c['native_supports'] for c in cases),
                 held_case_rejected=rejected,token_values_decoded=False,counts_loaded=False,
                 weights_or_models_loaded=False,scientific_fit=False,
                 status='ACTUAL_FULL_INPUT_API_BOUND_F_ONLY; no numeric-tail/resource/science admission')
    (folder/'d405_full_h_input_binding_v039_result.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))


if __name__=='__main__':run()
