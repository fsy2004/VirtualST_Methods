"""Four-arm, whole-slide metadata plans with explicit units and opportunities."""
from dataclasses import asdict
import math
import re
from virtualst.native_response_v002.contracts import (
    NativeResponseSlide,ResponseTrainingCase,ResponseConfig,ResponseFitConfig,
    canonical,identity,plain,checked_ids,deadline_check)

ARM_IDS=('response_inverse','full_F_direct','B_direct','B_eco')
MODES=dict(response_inverse='inverse',full_F_direct='direct',B_direct='direct',B_eco='eco')
SCHEMA='virtualst.native_response_study.v001'

def checked_arm(value):
    if type(value) is not str or value not in ARM_IDS:raise ValueError('Closed own-family study arm required')
    return value

def checked_sha(value):
    if type(value) is not str or re.fullmatch('[0-9a-f]{64}',value) is None:
        raise ValueError('Canonical lower-case SHA256 required')
    return value

_CASE_KEYS={'case_id','model_patient_id','reported_patient_id','source_id','role','support_ids',
    'slide_identity','input_recipe_id','coordinate_recipe','alias_ids','slide_metadata'}
_PROTOCOL_KEYS={'assessment_kind','aggregation','primary_arm','comparator_arm','primary_contrast',
    'allow_unknown_independence'}

def _protocol(value,records):
    if type(value) is not dict or set(value)!=_PROTOCOL_KEYS:raise ValueError('Explicit exact six-field protocol required')
    value=plain(value)
    if (value['assessment_kind'] not in ('CONSTRUCTED','ADAPTIVE_DEVELOPMENT')
            or value['aggregation'] not in ('CASE','PATIENT','SOURCE')
            or value['primary_arm'] not in ARM_IDS or value['comparator_arm'] not in ARM_IDS
            or value['primary_arm']==value['comparator_arm']
            or value['primary_contrast'] not in ('MEAN_CASE_RELATIVE','RELATIVE_OF_AGGREGATE')
            or type(value['allow_unknown_independence']) is not bool):
        raise ValueError('Closed declared assessment/aggregation/arm/contrast required')
    if value['primary_contrast']=='MEAN_CASE_RELATIVE' and value['aggregation']!='CASE':
        raise ValueError('MEAN_CASE_RELATIVE requires CASE aggregation')
    if not value['allow_unknown_independence'] and any(r['reported_patient_id'] is None or r['source_id'] is None for r in records):
        raise ValueError('Unknown patient/source independence excluded by explicit protocol')
    return value

def _records(records):
    if type(records) is not list or not records:raise ValueError('Original ordered case metadata required')
    result=[];owners={};groups={role:set() for role in ('B','C','HELD')}
    for value in records:
        if type(value) is not dict or set(value)!=_CASE_KEYS:raise ValueError('Exact study case metadata fields required')
        value=plain(value);meta=value['slide_metadata']
        if type(meta) is not dict or meta.get('schema')!='virtualst.native_response.v002.slide':
            raise ValueError('Actual responsev002 H-only slide metadata required')
        if value['role'] not in groups:raise ValueError('Explicit B/C/HELD role required')
        for name in ('case_id','model_patient_id','input_recipe_id','coordinate_recipe'):
            if type(value[name]) is not str or not value[name] or len(value[name])>512:raise ValueError('Bounded original case IDs required')
        for name in ('reported_patient_id','source_id'):
            if value[name] is not None and (type(value[name]) is not str or not value[name] or value[name]=='UNKNOWN'):
                raise ValueError('Unknown patient/source must stay None')
        value['support_ids']=list(checked_ids(value['support_ids'],'support'))
        value['alias_ids']=list(checked_ids(value['alias_ids'],'alias',empty=True))
        checked_sha(value['slide_identity'])
        if identity(meta)!=value['slide_identity']:raise ValueError('Original H-only metadata hash differs')
        for name in ('case_id','model_patient_id','reported_patient_id','source_id','support_ids',
                'input_recipe_id','coordinate_recipe','alias_ids'):
            if meta.get(name)!=value[name]:raise ValueError('Study/H-only slide metadata binding mismatch: '+name)
        group=value['model_patient_id'];role=value['role'];groups[role].add(group)
        keys=[('model_group',group)]
        if value['reported_patient_id'] is not None:keys.append(('reported_patient',value['reported_patient_id']))
        keys += [('alias',x) for x in value['alias_ids']]
        if type(meta.get('image')) is dict:keys.append(('image',identity(meta['image'])))
        for key in keys:
            if key in owners and owners[key]!=(role,group):raise ValueError('Known group/patient/image/alias crosses role or group')
            owners[key]=(role,group)
        result.append(value)
    checked_ids([r['case_id'] for r in result],'case')
    if len(groups['B'])<2 or not groups['C'] or not groups['HELD']:raise ValueError('B>=2,C>=1,held>=1 conservative groups required')
    if len({r['input_recipe_id'] for r in result})!=1 or len({r['coordinate_recipe'] for r in result})!=1:
        raise ValueError('Common image recipe and declared coordinate convention required')
    return result

class StudyPlan:
    def __init__(self,slides,*,roles,study_id,protocol):
        if type(slides) not in (tuple,list) or any(type(s) is not NativeResponseSlide for s in slides):
            raise TypeError('Ordered original responsev002 H-only slides required')
        if type(roles) is not dict or set(roles)!={s.case_id for s in slides}:raise ValueError('Exact original case-role roster required')
        records=[]
        for slide in slides:
            meta=slide.metadata()
            records.append(dict(case_id=slide.case_id,model_patient_id=slide.patient_id,
                reported_patient_id=slide.reported_patient_id,source_id=slide.source_id,role=roles[slide.case_id],
                support_ids=list(slide.support_ids),slide_identity=slide.identity,input_recipe_id=slide.image.input_recipe_id,
                coordinate_recipe=slide.coordinate_recipe,alias_ids=list(slide.alias_ids),slide_metadata=meta))
        self._install(records,study_id,protocol)

    def _install(self,records,study_id,protocol):
        if type(study_id) is not str or not study_id or len(study_id)>512:raise ValueError('Bounded study identity required')
        records=_records(records);protocol=_protocol(protocol,records)
        self._metadata=dict(schema=SCHEMA+'.plan',study_id=study_id,case_records=records,
            protocol=protocol,input_recipe_id=records[0]['input_recipe_id'])
        self._identity=identity(self._metadata)
    @property
    def identity(self):return self._identity
    @property
    def study_id(self):return self._metadata['study_id']
    @property
    def protocol(self):return plain(self._metadata['protocol'])
    @property
    def input_recipe_id(self):return self._metadata['input_recipe_id']
    @property
    def case_ids(self):return tuple(r['case_id'] for r in self._metadata['case_records'])
    def _ids(self,roles):return tuple(r['case_id'] for r in self._metadata['case_records'] if r['role'] in roles)
    @property
    def B_case_ids(self):return self._ids(('B',))
    @property
    def C_case_ids(self):return self._ids(('C',))
    @property
    def F_case_ids(self):return self._ids(('B','C'))
    @property
    def held_case_ids(self):return self._ids(('HELD',))
    def case(self,case_id):
        for r in self._metadata['case_records']:
            if r['case_id']==case_id:return plain(r)
        raise ValueError('Undeclared original case')
    def metadata(self):return plain(self._metadata)
    @classmethod
    def from_metadata(cls,metadata):
        if type(metadata) is not dict or set(metadata)!={'schema','study_id','case_records','protocol','input_recipe_id'}:
            raise ValueError('Exact pure study plan metadata required')
        if metadata['schema']!=SCHEMA+'.plan':raise ValueError('Study plan schema mismatch')
        result=cls.__new__(cls);result._install(metadata['case_records'],metadata['study_id'],metadata['protocol'])
        if result.metadata()!=metadata:raise ValueError('Study plan crossbinding mismatch')
        return result
    def validate_slide(self,slide):
        if type(slide) is not NativeResponseSlide:raise TypeError('Exact original H-only response slide required')
        record=self.case(slide.case_id)
        if record['slide_identity']!=slide.identity or record['slide_metadata']!=slide.metadata():
            raise ValueError('Original full H-only slide changed')
        return slide

class StudyConfig:
    def __init__(self,*,model_config,arm_fit_configs,total_seconds,export_reserve_seconds,
            prediction_reserve_seconds,panel_size):
        if type(model_config) is not ResponseConfig or model_config.mode!='inverse':raise TypeError('Own inverse base recipe required')
        if type(arm_fit_configs) is not dict or set(arm_fit_configs)!=set(ARM_IDS) or any(
                type(v) is not ResponseFitConfig for v in arm_fit_configs.values()):
            raise ValueError('Exact four arm finite fit recipes required')
        for v in (total_seconds,export_reserve_seconds,prediction_reserve_seconds):
            if type(v) not in (int,float) or not math.isfinite(v) or v<=0:raise ValueError('Positive finite study/reserve wall budgets required')
        if total_seconds<sum(v.seconds for v in arm_fit_configs.values())+export_reserve_seconds+prediction_reserve_seconds:
            raise ValueError('Study total cannot silently squeeze declared arm opportunities/reserves')
        if type(panel_size) is not int or panel_size<model_config.rank:raise ValueError('Panel size at least molecular rank required')
        self.model_config=model_config;self._arms=dict(arm_fit_configs);self.total_seconds=float(total_seconds)
        self.export_reserve_seconds=float(export_reserve_seconds);self.prediction_reserve_seconds=float(prediction_reserve_seconds)
        self.panel_size=panel_size
    @property
    def arm_fit_configs(self):return dict(self._arms)
    def metadata(self):return dict(schema=SCHEMA+'.config',model_config=asdict(self.model_config),
        arm_fit_configs={a:asdict(self._arms[a]) for a in ARM_IDS},total_seconds=self.total_seconds,
        export_reserve_seconds=self.export_reserve_seconds,prediction_reserve_seconds=self.prediction_reserve_seconds,
        panel_size=self.panel_size)
    @property
    def identity(self):return identity(self.metadata())
