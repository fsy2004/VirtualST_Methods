"""Bounded selected-H audit. No model/Torch/image/RNA or encoder execution.
Only current A1/B1/D1 ROI36 supports may have numeric H rows decoded.
"""
import hashlib,json,math,time,zipfile
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
CASES=('A1','B1','D1')
ROLES=('local','context','weights','geometry','rgb','descriptor')
TARGET='work/research_hub_20261016/energy_ownfit_local_qualification_v002/run01/ownfit/image_bank/bank.json'
OUTPUT=HERE/'d407_existing_H_information_v044d.json'


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    return h.hexdigest()


def safe(relative):
    p=(ROOT/relative).resolve();assert p.is_relative_to(ROOT)
    return p


def read(relative):return json.loads(safe(relative).read_text(encoding='utf-8-sig'))
def pin(relative):
    p=safe(relative);return dict(path=Path(relative).as_posix(),bytes=p.stat().st_size,sha256=sha(p))


def stats(values):
    a=np.asarray(values,float)
    return dict(shape=list(a.shape),finite=bool(np.isfinite(a).all()),minimum=float(a.min()),maximum=float(a.max()))


def main():
    start=time.monotonic();assert not OUTPUT.exists(),'exclusive new audit'
    oldpath='work/research_hub_20261016/d407_H_information_audit_v043g.json'
    recoverypath='work/research_hub_20261016/d405_full_information_recovery_v039.json'
    payloadpath='work/research_hub_20261016/d405_fitting_payload_v039.json'
    currentpath='work/research_hub_20261016/d407_whole_histology_local_v043d/run01/H_bank/bank.json'
    old=read(oldpath);recovery=read(recoverypath);payload=read(payloadpath);bank=read(currentpath)
    assert sha(safe(currentpath))=='243f3a73822a1844493324069d7bcfde213f14d59d40ab8453ec995626628a22'
    assert bank['status']=='H_ONLY_BANK_SEALED' and len(bank['ids'])==108 and set(bank['cases'])==set(CASES)
    target=next(m for m in recovery['bank_metadata'] if m['path']==TARGET)
    assert sha(safe(TARGET))==target['sha256']
    current={};current_arrays={}
    for name in ('tokens','weights','positions'):
        p=safe(str(Path(currentpath).parent/bank[name]['file']));assert sha(p)==bank[name]['sha256']
        a=np.load(p,mmap_mode='r',allow_pickle=False,max_header_size=16384)
        assert len(a)==108;minimum=math.inf;maximum=-math.inf;h=hashlib.sha256();finite=True
        for row in range(108):
            x=np.asarray(a[row]);finite=finite and bool(np.isfinite(x).all());minimum=min(minimum,float(x.min()));maximum=max(maximum,float(x.max()));h.update(x.tobytes())
        assert finite
        current[name]=dict(file=str(p.relative_to(ROOT)).replace('\\','/'),sha256=bank[name]['sha256'],actual_full_file_sha256_verified=True,
            shape=list(a.shape),dtype=a.dtype.str,selected_rows_read=108,finite=finite,minimum=minimum,maximum=maximum,ordered_selected_payload_sha256=h.hexdigest())
        current_arrays[name]=a
    mappings={};members=[];availability={};image_ids=[];scalar_values={role:[] for role in ('weights','geometry','rgb')};numeric_values=0
    for case in CASES:
        current_rows=[i for i,c in enumerate(bank['cases']) if c==case];ids=[bank['ids'][i] for i in current_rows]
        prior=old['per_case'][case];assert len(ids)==36 and ids==prior['ordered_ids']
        feature=next(c for c in payload['cases'] if c['case_id']==case)['files']['features']
        # The archive is image-only, but only STRING ID metadata is decoded;
        # embeddings and all coordinate numeric members remain unopened here.
        with np.load(safe(feature['path']),allow_pickle=False) as archive:full_ids=archive['spot_ids'].tolist();archive_members=list(archive.files)
        assert len(full_ids)==len(set(full_ids));index={s:i for i,s in enumerate(full_ids)};original_rows=[index[s] for s in ids]
        assert original_rows==prior['ordered_original_rows']
        mappings[case]=dict(current_rows=current_rows,ordered_ids=ids,original_provider_rows=original_rows,
            original_complete_ID_count=len(full_ids),original_ordered_ID_sha256=hashlib.sha256(json.dumps(full_ids,ensure_ascii=False,separators=(',',':')).encode()).hexdigest(),
            feature_ID_source=dict(path=feature['path'],declared_full_archive_sha256=feature['sha256'],current_full_archive_hash_verified=False,
                read_members=['spot_ids'],unread_members=[n for n in archive_members if n!='spot_ids']))
        for role in ROLES:
            chosen={};low=math.inf;high=-math.inf;digest=hashlib.sha256();selected_members=0
            bindings=[b for b in recovery['bindings'] if b['target_manifest']==TARGET and b['case_id']==case and b['role']==role]
            for b in bindings:
                wanted=[i for i in original_rows if b['start']<=i<b['stop']]
                if not wanted:continue
                assert b['canonical_case'] in CASES and b['canonical_role']==role and b['role_match'] and all(b['recipe_matches'].values())
                p=safe(b['physical_path']);before=p.stat();assert before.st_size==b['bytes']
                a=np.load(p,mmap_mode='r',allow_pickle=False,max_header_size=16384)
                assert list(a.shape)==b['shape'] and a.dtype.str==b['dtype']
                # Decode ONLY selected support rows, including for raw prefixes.
                for row in wanted:
                    x=np.array(a[row-b['start']],copy=True);assert np.isfinite(x).all() and row not in chosen
                    numeric_values+=x.size;low=min(low,float(x.min()));high=max(high,float(x.max()));chosen[row]=x
                assert (before.st_size,before.st_mtime_ns)==(p.stat().st_size,p.stat().st_mtime_ns)
                members.append(dict(case=case,role=role,start=b['start'],stop=b['stop'],selected_original_rows=wanted,
                    logical_path=b['logical_path'],logical_file_exists=safe(b['logical_path']).is_file(),physical_path=b['physical_path'],
                    physical_holder_case=b['canonical_case'],header_shape=list(a.shape),header_dtype=a.dtype.str,bytes=before.st_size,
                    declared_full_file_sha256=b['sha256'],current_full_file_hash_verified=False,current_size_header_and_selected_finiteness_verified=True,
                    exact_content_cross_case_alias=b['exact_content_cross_case_alias'],logical_source_identity=b['target_case_identity']))
                selected_members+=1;del a
            assert len(chosen)==36
            for row in original_rows:digest.update(np.ascontiguousarray(chosen[row]).tobytes())
            availability[case+':'+role]=dict(selected_rows=36,selected_members=selected_members,selected_row_shape=list(chosen[original_rows[0]].shape),
                dtype=chosen[original_rows[0]].dtype.str,finite=True,minimum=low,maximum=high,ordered_selected_payload_sha256=digest.hexdigest(),
                selection='current108 support IDs only; no unselected/sealed numeric row reductions')
            if role in scalar_values:scalar_values[role].append(np.stack([chosen[row] for row in original_rows]))
    w=np.concatenate(scalar_values['weights']);geo=np.concatenate(scalar_values['geometry']);rgb=np.concatenate(scalar_values['rgb'])
    assert w.shape==(108,196) and geo.shape==(108,2) and rgb.shape==(108,6)
    assert np.max(abs(w/w.sum(1,keepdims=True)-current_arrays['weights']))==0
    scalar_summary=dict(normalized_weight_agreement_max_abs=0.,weight_sum=stats(w.sum(1)),geometry=[stats(geo[:,j]) for j in range(2)],
        RGB=[dict(**stats(rgb[:,j]),range=float(np.ptp(rgb[:,j])),nonconstant_above1e_minus10=bool(np.ptp(rgb[:,j])>1e-10)) for j in range(6)])
    sources=[('work/research_hub_20261016/d405_full_h_v039.py','ROLES/all5 raw contracts/AliasRoleProvider/full_field_from_recovery'),
        ('src/virtualst/native_image_learning/cache_io.py','ROLE_SHAPES/DTYPES/prefix schema/native geometry separate/selected loading needs explicit auth'),
        ('src/virtualst/native_response_optimized_v001/imaging.py','render_rows RGB6/geometry and prefix/descriptor producer'),
        ('src/virtualst/native_image_learning/pretrained_tail.py','ORIGINAL14 complete block11+norm14 parameter tensors'),
        ('work/research_hub_20261016/d407_whole_histology_runner_v043d_run01.py','current108 selected late2role producer'),
        ('work/research_hub_20261016/d405_full_h_original14_v039.py','old14 ancestralmaterial locator; not invoked')]
    result=dict(schema='d407.existing_H_information.v044d',status='READ_ONLY_SELECTED_H_AUDIT_COMPLETE',cases=list(CASES),supports=108,
        metadata_pins=[pin(p) for p in (oldpath,recoverypath,payloadpath,currentpath,TARGET)],reader=pin(str(Path(__file__).relative_to(ROOT))),
        source_pins=[dict(**pin(p),purpose=purpose) for p,purpose in sources],current_bank=current,
        source_bank_schema=dict(schema='virtualst.native_response_optimized.image_bank.v001',target_manifest=TARGET,target_identity=target['identity'],
            prefix_boundary='complete197_before_block11',prefix_identity=target['image_spec']['frozen_prefix_identity'],initial_tail_identity=target['image_spec']['initial_tail_identity'],
            render_recipe=target['image_spec']['render_recipe']),
        original14_meaning='Fourteen original image-only parameter tensors: complete ViT block11 plus final LayerNorm; NOT14 image roles or14 layers. Prefix has197states BEFOREblock11; currentlatebank applies this exact14tail independently to local/context.',
        original_five_roles=dict(local='float32 [197,768] local encoded prefix, CLS first + rowmajor14x14patches',context='float32 [197,768] twice-side context encoded prefix, full197 cached even if an old head used onlyCLS',weights='float64 [196] normalized image-bag quadrature, not capture/cell weights',geometry='float64 [2]: log sum already area-normalized weights, valid local image intersection fraction; NOTXY/exposure',rgb='float64 [6]: localRGBmeans+contextRGBmeans of rendered224views after (rgb/255-.5)/.5, whitepadding and bilinear rendering; NOTrawpixels/nuclei'),
        additional_existing_derived_descriptor='float64 [2312]=local original-reference late-patch weighted mean768 + weighted std768 + CONTEXT PREFIX CLS768 + RGB6 + geometry2. It is derivedH, not a sixth image role or new physical assay. CurrentlatecontextCLS is AFTERtail, whereas descriptor contextCLS is BEFOREtail.',
        separate_XY='float64 [108,2] currentcached native support pixelXY; separate from geometry2. No scannerMPP/capturediameter/nucleus geometry inferred.',
        per_case_mapping=mappings,selected_raw_availability=availability,selected_original_members=members,scalar_summary=scalar_summary,
        currently_cached=dict(no_new_extraction_needed=['current108 late local/context197x768 tokens,weights,XY','original108 pre-tail local/context197x768 states via exactretained aliases','original108 weights/geometry2/RGB6','derived2312 descriptors via exactretained aliases','image-only pooled768 feature archive exists percase; only IDstringmember read here, vector payload not freshly audited'],
            adapter_seam='Currentlate H.Bank exposes onlytokens/weights/positions. Originalall5 requires explicitread-only alias resolver preservingcase/ID/role/recipe; old DirectoryBank may fail missinglogicalpaths. Full-case legacyloader is broader than this108 authorization; future selectedloader/rootadmission required.',
            not_authorized_or_not_available_in_current_role_cache=['dense/raw RGB images or patchpixels: not present infivefieldcache; obtainingarrays requires separate image decode/render work, not authorized here','additional encoder layers/scales/roles: no such payload established inthisaudit; newencoderforward/extraction notauthorized','nuclei/cell/atom segmentation, physicalcapture maps: absent fromdeclaredschema; require newexplicit extraction/validation, not authorized','newpatients/expandedROIs/heldC1,E1,F1,G2,H1: notread or admitted'],
            prospective_cost='Selected existingH bytes are within already acquired originalimage information budget; model/sourceadmission stillneeded. Additionalmodelrepresentation/compute cost UNKNOWN and mustnot be inferred from cacheavailability.'),
        verification_boundary='Current108 latebank fullmemberSHA verified. Originalselected members current size/header + ONLYselectedrow finite/range/ordered selectedpayloadSHA verified; declared fullfileSHA inherited from pinned recovery, NOT freshlywholehashed (avoid unselectedpayload reads). Future actualconsumer must verifyits exactadmittedinputs.',
        interpretation=['All6RGBmeans vary across selectedsupports; their usefulness, irrecoverability fromtokens or nativecount association is NOTestablished.','Geometry columns remain approximately0 andexactly1; no exposure/cellularity informationloss is inferred from droppingthem or renormalizingalreadyunitweights.','Currentlatebank is a subsetofexplicitproviderfields, not completeall5roles. Thisdoesnotinvalidateprevioussame-inputmatchedcomparisons orrescuea scorednegative.','No rawimage/encoder equivariance/cellphysicalassay claim follows fromencodedtokens,positions,meansorweights.'],
        actions=dict(numeric_cases=list(CASES),selected_supports_per_case=36,unselected_numeric_rows=0,sealed_numeric_rows=0,RNA_count_arrays=0,source_image_decodes=0,
            encoder_model_imports=0,torch_imports=0,encoder_forwards=0,fits=0,predictions=0,score_reads=0,gene_correlations=0,restores=0,copies=0,installs=0,server=0,other_source_mutations=0,
            selected_original_numeric_values_visited=numeric_values,current_late_numeric_rows=108),scientific_evidence=False,seconds=time.monotonic()-start)
    OUTPUT.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(json.dumps(dict(output=str(OUTPUT.relative_to(ROOT)),sha256=sha(OUTPUT),seconds=result['seconds'],selected_members=len(members),raw_roles={k:v['selected_row_shape'] for k,v in availability.items()},scalar_summary=scalar_summary)))

if __name__=='__main__':main()
