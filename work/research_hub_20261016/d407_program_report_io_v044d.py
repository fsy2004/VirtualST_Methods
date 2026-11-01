"""Lossless private fit-report archives plus bounded public certificates.

IO only: no model, H/RNA, fitting, score or optimization logic. Existing2MiB
metadata writer stays unchanged. Exact report is archived BEFORE compact publish.
"""
import gzip,hashlib,json,math,os,re,subprocess
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
MAX_UNCOMPRESSED=128*1024**2
COMPACT_LIMIT=1024**2
SCHEMA='d407.program_report_io.compact.v1'
VECTOR_KEYS={'u','unit','theta','g','g_J','g_R','initial_theta','initial_unit','final_gradient_J_unit','final_gradient_R_unit',
 'active_parameters','inactive_parameters','parameter_names','parameter_lower','parameter_upper','arrays','posterior','posteriors','rates',
 'source_tokens','source_contrasts','weights','mplus','b','V','W','direction','old_u','new_u','gradient','gradient_J','gradient_R',
 'parameters','initial_parameters','terminal_parameters','coefficients','signatures','private_arrays'}
LOG_KEYS={'trajectory','step_receipts','FG_requests','callback_receipts','evaluation_receipts','gamma_root_receipts'}


def strict_json(value):
    """JSON tree only; no custom objects, pickle, NumPy or nonfinite numbers."""
    kind=type(value)
    if value is None or kind in (str,bool,int):return
    if kind is float:
        if not math.isfinite(value):raise ValueError('finite JSON numbers required')
        return
    if kind is dict:
        for key,item in value.items():
            if type(key) is not str:raise TypeError('JSON object keys must be strings')
            strict_json(item)
        return
    if kind in (list,tuple):
        for item in value:strict_json(item)
        return
    raise TypeError('only explicit JSON primitive trees are supported: '+kind.__name__)


def encode(value):
    strict_json(value)
    return json.dumps(value,ensure_ascii=True,separators=(',',':'),allow_nan=False).encode('utf8')


def _safe_path(path,private_root):
    original_parent=Path(private_root).absolute();candidate=Path(path)
    if not candidate.is_absolute():candidate=original_parent/candidate
    if '..' in candidate.parts:raise ValueError('archive parent traversal forbidden')
    for item in (candidate,*candidate.parents):
        if item==original_parent.parent:break
        if item.is_symlink() or (item.exists() and getattr(item.lstat(),'st_file_attributes',0)&0x400):
            raise ValueError('archive path reparse/symlink forbidden')
    parent=original_parent.resolve();candidate=candidate.resolve()
    if not parent.is_dir() or not candidate.is_relative_to(parent):raise ValueError('explicit existing private root and contained archive required')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*\.json\.gz',candidate.name):raise ValueError('simple safe .json.gz filename required')
    for member in (candidate.parent,*candidate.parent.parents):
        if member==parent.parent:break
        if member.is_symlink() or getattr(member.stat(),'st_file_attributes',0)&0x400:raise ValueError('archive reparse/symlink forbidden')
    if not candidate.parent.is_dir():raise ValueError('explicit archive parent must already exist')
    if candidate.is_symlink():raise ValueError('archive symlink forbidden')
    return candidate


def private_git_boundary(path):
    """Read-only Git checks: ignored, UNTRACKED runtime artifact; no Git mutation."""
    path=Path(path).resolve()
    if not path.is_relative_to(ROOT/'work'):raise ValueError('private archive must be in explicitly ignored sole-repo work runtime area')
    relative=path.relative_to(ROOT).as_posix()
    tracked=subprocess.run(['git','ls-files','--error-unmatch','--',relative],cwd=ROOT,capture_output=True,check=False)
    if tracked.returncode==0:raise ValueError('private report archive may not be Git tracked')
    if tracked.returncode!=1:raise RuntimeError('could not verify untracked private archive')
    ignored=subprocess.run(['git','check-ignore','--no-index','-q','--',relative],cwd=ROOT,capture_output=True,check=False)
    if ignored.returncode!=0:raise ValueError('private report archive must be Git ignored')
    return dict(private=True,Git_tracked=False,Git_ignored=True,repository_relative_path=relative)


def _cap(value):
    if type(value) is not int or not 0<value<=MAX_UNCOMPRESSED:raise ValueError('trusted uncompressed cap must be positive and<=128MiB')
    return value


def write_archive(report,archive_path,*,private_root,max_uncompressed_bytes=MAX_UNCOMPRESSED):
    strict_json(report);limit=_cap(max_uncompressed_bytes);path=_safe_path(archive_path,private_root)
    privacy=private_git_boundary(path)
    raw_hash=hashlib.sha256();raw_bytes=0
    # xb reserves a NEW name. Failed writes are preserved as private partial
    # evidence and never receive a successful manifest or compact publication.
    with path.open('xb') as output:
        with gzip.GzipFile(filename='',fileobj=output,mode='wb',compresslevel=6,mtime=0) as compressed:
            encoder=json.JSONEncoder(ensure_ascii=True,separators=(',',':'),allow_nan=False)
            pending=bytearray()
            for piece in encoder.iterencode(report):
                data=piece.encode('utf8');raw_bytes+=len(data)
                if raw_bytes>limit:raise ValueError('trusted report exceeds uncompressed cap')
                pending.extend(data)
                if len(pending)>=1024**2:
                    raw_hash.update(pending);compressed.write(pending);pending.clear()
            if pending:raw_hash.update(pending);compressed.write(pending)
        output.flush();os.fsync(output.fileno())
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for piece in iter(lambda:stream.read(1024**2),b''):digest.update(piece)
    return dict(schema='d407.program_report_archive.v1',file=path.name,path=privacy['repository_relative_path'],sha256=digest.hexdigest(),
        compressed_bytes=path.stat().st_size,uncompressed_bytes=raw_bytes,json_sha256=raw_hash.hexdigest(),compression='gzip',json_encoding='utf8',
        scope='EXACT_REPORT_OBJECT_SUPPLIED',original_iterative_trace_completeness='NOT_INFERRED',**{k:v for k,v in privacy.items() if k!='repository_relative_path'})


def _pairs_no_duplicates(pairs):
    result={}
    for key,value in pairs:
        if key in result:raise ValueError('duplicate JSON key')
        result[key]=value
    return result


def load_archive(archive_path,record,*,private_root,max_uncompressed_bytes=MAX_UNCOMPRESSED):
    strict_json(record);limit=_cap(max_uncompressed_bytes);path=_safe_path(archive_path,private_root)
    private_git_boundary(path)
    if record.get('schema')!='d407.program_report_archive.v1' or record.get('file')!=path.name or record.get('compression')!='gzip':raise ValueError('archive record/schema/name')
    if record.get('path')!=path.relative_to(ROOT).as_posix():raise ValueError('archive record path identity')
    expected=record.get('uncompressed_bytes')
    if type(expected) is not int or not 0<=expected<=limit:raise ValueError('archive expanded-length admission')
    if path.stat().st_size!=record['compressed_bytes']:raise ValueError('archive compressed length mismatch')
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024**2),b''):digest.update(block)
    if digest.hexdigest()!=record['sha256']:raise ValueError('archive compressed SHA mismatch')
    chunks=[];total=0;raw_hash=hashlib.sha256()
    with gzip.open(path,'rb') as stream:
        while True:
            block=stream.read(min(1024**2,limit-total+1))
            if not block:break
            total+=len(block)
            if total>limit or total>expected:raise ValueError('bounded gzip expansion rejected')
            raw_hash.update(block);chunks.append(block)
    if total!=expected or raw_hash.hexdigest()!=record['json_sha256']:raise ValueError('archive JSON length/SHA mismatch')
    def invalid_constant(value):raise ValueError('nonfinite JSON literal: '+value)
    report=json.loads(b''.join(chunks).decode('utf8'),parse_constant=invalid_constant,object_pairs_hook=_pairs_no_duplicates)
    strict_json(report)
    return report


def _get(report,path):
    value=report
    for key in path.split('.'):value=value[key]
    return value


def compact_report(report,*,required_paths=(),max_bytes=COMPACT_LIMIT):
    """Preserve scalar certificates/units/summary; vectors live ONLY in archive."""
    strict_json(report)
    if type(report) is not dict or 'report_io_schema' in report:raise ValueError('original report object required; compact is not a full trace')
    omitted=[]
    def visit(value,path=()):
        if type(value) is dict:
            result={}
            for key,item in value.items():
                where=path+(key,)
                if key in LOG_KEYS:
                    omitted.append(dict(path='.'.join(where),items=len(item) if isinstance(item,(list,dict,tuple)) else None,kind='trace_log'))
                    result[key+'_item_count']=len(item) if isinstance(item,(list,dict,tuple)) else 0
                elif key in VECTOR_KEYS and isinstance(item,(dict,list,tuple)):
                    omitted.append(dict(path='.'.join(where),items=len(item),kind='private_vector'))
                else:result[key]=visit(item,where)
            return result
        if isinstance(value,(list,tuple)):
            if len(value)>32:
                omitted.append(dict(path='.'.join(path),items=len(value),kind='long_collection'))
                return dict(private_collection_items=len(value),full_value_in_private_archive=True)
            return [visit(item,path+(str(i),)) for i,item in enumerate(value)]
        return value
    compact=visit(report)
    compact['report_io_schema']=SCHEMA
    compact['private_trace_omissions']=omitted
    compact['trace_publication']='scalar certificates + stage/library summaries + probe VALUES; optimizer/model vectors are private'
    for path in required_paths:
        original=_get(report,path);retained=_get(compact,path)
        if type(original) not in (int,float) or not math.isfinite(original) or type(original) is not type(retained) or original!=retained:
            raise ValueError('numeric certificate not preserved exactly: '+path)
    if len(json.dumps(compact,indent=2,allow_nan=False).encode('utf8'))>max_bytes:raise ValueError('compact report still exceeds reserved metadata allowance')
    return compact


def persist_report(report,archive_path,*,private_root,required_paths=(),provenance=None,max_uncompressed_bytes=MAX_UNCOMPRESSED,max_compact_bytes=COMPACT_LIMIT):
    """Return a compact report ready for UNCHANGED R.qualified/Q.atomic_json.

    Exact archive publication precedes returning metadata. Caller provenance must
    disclose missing historical traces; this helper never invents old history.
    """
    compact=compact_report(report,required_paths=required_paths,max_bytes=max_compact_bytes)
    strict_json(provenance)
    record=write_archive(report,archive_path,private_root=private_root,max_uncompressed_bytes=max_uncompressed_bytes)
    if provenance is not None:record['provenance']=provenance
    compact['full_report_archive']=record
    if len(json.dumps(compact,indent=2,allow_nan=False).encode('utf8'))>max_compact_bytes:raise ValueError('compact report+archive manifest too large')
    return compact
