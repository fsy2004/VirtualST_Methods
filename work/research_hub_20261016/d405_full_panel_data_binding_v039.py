"""Actual F-only complete-panel count input check; no model or score."""
import hashlib
import json
from pathlib import Path
from work.research_hub_20261016.d405_full_h_v039 import full_field_from_recovery
from work.research_hub_20261016.d405_full_panel_data_v039 import load_fitting_counts


def run():
    root=Path(__file__).resolve().parents[2];folder=Path(__file__).resolve().parent
    def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    panel=folder/'d405_common_panel_v039.json';audit=folder/'d405_fitting_payload_v039.json';recovery=folder/'d405_full_information_recovery_v039.json'
    result=dict(schema='d405.full_panel_input_binding.v039',scope='technical F-only real count input join; no model fit/prediction/ranking',
        panel_sha256=sha(panel),audit_sha256=sha(audit),cases=[],H_payloads_read=False,scientific_fit=False,
        RNA_values_read=True,historical_adaptive=True)
    for case in ('A1','B1','C1','D1'):
        h=full_field_from_recovery(repository_root=root,recovery_path=str(recovery.relative_to(root)),
            expected_recovery_sha256=sha(recovery),F_audit_path=str(audit.relative_to(root)),
            expected_F_audit_sha256=sha(audit),case_id=case,
            target_manifest='work/research_hub_20261016/energy_ownfit_local_qualification_v002/run01/ownfit/image_bank/bank.json')
        t=load_fitting_counts(h,case,allowed_training_cases=(case,),panel_path=str(panel.relative_to(root)),
            expected_panel_sha256=sha(panel),audit_path=str(audit.relative_to(root)),expected_audit_sha256=sha(audit),
            repository_root=root,authorization_id='D405_F_ONLY_FULL_COMMON_COUNT_INPUT_BINDING_NO_SCIENTIFIC_FIT')
        result['cases'].append(dict(case=case,source_id=t.source_id,shape=list(t.counts.shape),
            observed_entries=int(t.observed.sum()),missing_entries=int((~t.observed).sum()),
            allmissing_H_nodes=int((~t.observed.any(1)).sum()),
            NaN_exactly_unobserved=bool(t.counts.isnan().eq(~t.observed).all()),
            observed_zero_entries=int(((t.counts==0)&t.observed).sum())))
    result['total_H_nodes']=sum(x['shape'][0] for x in result['cases'])
    result['total_observed_entries']=sum(x['observed_entries'] for x in result['cases'])
    result['total_missing_entries']=sum(x['missing_entries'] for x in result['cases'])
    result['passed']=(result['total_H_nodes']==1129 and result['total_missing_entries']==6*13538
        and result['total_observed_entries']==1123*13538 and all(x['NaN_exactly_unobserved'] for x in result['cases']))
    (folder/'d405_full_panel_data_binding_v039_result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    if not result['passed']:raise SystemExit(1)


if __name__=='__main__':run()
