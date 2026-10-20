"""Concrete offline original HER2ST TSV/JPEG and retained Kaiko adapters.

The selection/count parser ports src/m1_her2st_encoder.py:sources,
virtualst.cohort:_selection_map and virtualst.data:_native_integer semantics.
No QC, library-size correction, gene renaming or zero imputation is performed.
"""
from __future__ import annotations

import csv
from collections.abc import Mapping
from decimal import Decimal, InvalidOperation
import gzip
from pathlib import Path
import math
import re

import numpy as np
import torch

from .contracts import check_deadline, checked_ids
from .source import (HCase, _finish_assay, _new_npy, _record, _regular,
                     _validate_values)

_NUMBER=re.compile(r'[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\Z')


def _native_integer(token):
    if len(token)>128 or _NUMBER.fullmatch(token) is None:
        raise ValueError('Native count token must be finite nonnegative integer')
    try:
        value=Decimal(token)
    except InvalidOperation as exc:
        raise ValueError('Invalid native count') from exc
    if not value.is_finite() or value<0 or value>2**53 or value!=value.to_integral_value():
        raise ValueError('Exactly representable native nonnegative integer required')
    return float(int(value))


def _pinned(spec,ledger,limits):
    if type(spec) is not dict or not {'path','bytes','sha256'}<=set(spec):
        raise ValueError('Original source path/bytes/SHA256 pin required')
    if type(spec['bytes']) is not int or not 0<spec['bytes']<=limits.max_store_bytes:
        raise ValueError('Original source file byte limit')
    path=_regular(spec['path']); record=_record(path,ledger)
    if record['bytes']!=spec['bytes'] or record['sha256']!=spec['sha256']:
        raise ValueError('Original source pin mismatch')
    return path,record


def _line(stream,cap,ledger,deadline):
    check_deadline(deadline)
    raw=stream.readline(cap+1)
    ledger.add('source_decompressed_read_bytes',len(raw))
    if len(raw)>cap:raise ValueError('Source TSV physical line limit')
    return raw.decode('utf-8').rstrip('\r\n') if raw else None


def _her2st_h(files,*,limits,ledger,deadline):
    """Only image/selection access; the count key is not even looked up.

    ``files`` has explicit case_id/patient_id, pinned image/selection
    records and optional source_id/alias_ids/reported_patient_id/side_pixels.
    Selection x/y follow producer truncation toward zero; pixel_x/pixel_y are
    the actual source centers. Absent selected count rows stay NaN/False.
    Native pitch is median of existing +x/+y adjacent grid distances, rounded
    with Python's tie-to-even rule. It is a nominal image recipe, never MPP.
    """
    check_deadline(deadline)
    if not isinstance(files,Mapping):raise TypeError('Explicit original file mapping required')
    image,image_pin=_pinned(files['image'],ledger,limits)
    selection,selection_pin=_pinned(files['selection'],ledger,limits)
    # This cap applies before parsing each physical line and is independent of
    # decompressed total work, which is also bounded below.
    line_cap=min(limits.max_array_bytes,16*1024*1024)
    supports=[]; centers=[]; grid=[]; seen=set(); decompressed=0
    with selection.open('rb') as stream:
        header=_line(stream,line_cap,ledger,deadline)
        if header is None:raise ValueError('Empty selection')
        fields=next(csv.reader([header],delimiter='\t'))
        if len(set(fields))!=len(fields) or not {'x','y','pixel_x','pixel_y'}<=set(fields):
            raise ValueError('Exact HER2ST selection grid/pixel columns required')
        while True:
            line=_line(stream,line_cap,ledger,deadline)
            if line is None:break
            decompressed+=len(line.encode('utf-8'))+1
            if decompressed>limits.max_store_bytes:raise ValueError('Selection stream limit')
            values=next(csv.reader([line],delimiter='\t'))
            if len(values)!=len(fields):raise ValueError('Selection row width mismatch')
            row=dict(zip(fields,values)); x,y,px,py=(float(row[k]) for k in ('x','y','pixel_x','pixel_y'))
            if not all(math.isfinite(v) for v in (x,y,px,py)) or max(abs(x),abs(y))>1e9:
                raise ValueError('Finite bounded original selection geometry required')
            native=(int(x),int(y)); ident=f'{native[0]}x{native[1]}'
            if ident in seen:raise ValueError('Duplicate selection ID after producer truncation')
            seen.add(ident);supports.append(ident);centers.append((px,py));grid.append(native)
            if len(supports)>limits.max_supports or len(supports)*32>limits.max_array_bytes:
                raise ValueError('Original selection geometry limit')
    supports=checked_ids(supports,'original support')
    lookup={v:i for i,v in enumerate(grid)};lengths=[]
    for i,(x,y) in enumerate(grid):
        for dx,dy in ((1,0),(0,1)):
            j=lookup.get((x+dx,y+dy))
            if j is not None:lengths.append(math.hypot(centers[j][0]-centers[i][0],centers[j][1]-centers[i][1]))
    if 'side_pixels' in files:
        side=files['side_pixels']; pitch=None; pitch_rule='explicit_prespecified_nominal_image_side'
    else:
        if not lengths:raise ValueError('No original nearest lattice pairs for nominal pitch')
        pitch=float(np.median(np.asarray(lengths,dtype=np.float64)))
        side=int(round(pitch));pitch_rule='median_existing_positive_x_y_grid_neighbor_pixel_distance_round_ties_even'
    if type(side) is not int or side<1:raise ValueError('Positive nominal source side required')
    components=files.get('component_ids',[0]*len(supports))
    if type(components) not in (list,tuple) or len(components)!=len(supports) or any(type(v) is not int or v<0 for v in components):
        raise ValueError('Explicit nonnegative integer source components required')
    hcase=HCase(files['case_id'],files['patient_id'],supports,
        torch.tensor(centers,dtype=torch.float64),torch.tensor(components,dtype=torch.int64),image,side,
        source_id=files.get('source_id'),alias_ids=files.get('alias_ids',()),
        reported_patient_id=files.get('reported_patient_id'),
        coordinate_recipe='HER2ST_selection_actual_pixels__'+pitch_rule)
    if hcase.metadata['image']!=image_pin:raise ValueError('Image changed before source binding')
    hcase._bind_geometry_source(selection_pin,dict(grid='int_float_truncation_toward_zero',
        centers='exact_selection_pixel_x_pixel_y',nominal_pitch_pixels=pitch,pitch_rule=pitch_rule,
        component_rule='explicit_component_ids' if 'component_ids' in files else 'single_declared_section_component'))
    hcase._account_construction(ledger)
    for path,pin in ((image,image_pin),(selection,selection_pin)):
        check_deadline(deadline)
        if _record(path,ledger)!=pin:raise ValueError('H-only source changed during intake')
    return hcase,image_pin,selection_pin,pitch,pitch_rule


def hcase_her2st(files,*,limits,ledger,deadline):
    """Create actual H-only geometry without opening or looking up held RNA."""
    return _her2st_h(files,limits=limits,ledger=ledger,deadline=deadline)[0]


def ingest_her2st(files,output,*,limits,ledger,deadline):
    """One bounded native-count decode after explicit fitting/truth authority.

    All original selection rows and original gene IDs are retained. H-only
    callers must use hcase_her2st; it has no count-key access at all.
    """
    hcase,image_pin,selection_pin,pitch,pitch_rule=_her2st_h(files,limits=limits,ledger=ledger,deadline=deadline)
    image=hcase.image_path;selection=Path(selection_pin['path']);supports=hcase.support_ids
    counts,counts_pin=_pinned(files['counts'],ledger,limits)
    line_cap=min(limits.max_array_bytes,16*1024*1024)
    output=Path(output); output.mkdir(parents=True,exist_ok=False)
    seen_counts=set(); ignored_rows=0; consumed=0
    try:
        with gzip.open(counts,'rb') as stream:
            header=_line(stream,line_cap,ledger,deadline)
            if header is None:raise ValueError('Missing original count header')
            consumed+=len(header.encode('utf-8'))+1
            fields=header.split('\t');genes=checked_ids(fields[1:],'original gene')
            if len(genes)>limits.max_genes or 9*len(supports)*len(genes)>limits.max_store_bytes:
                raise ValueError('Original assay axes/store limit before allocation')
            yo=_new_npy(output/'counts.npy',(len(supports),len(genes)),'<f8',fill=float('nan'),limits=limits,ledger=ledger)
            mo=_new_npy(output/'observed.npy',(len(supports),len(genes)),'|b1',fill=False,limits=limits,ledger=ledger)
            rows={x:i for i,x in enumerate(supports)}
            with (output/'counts.npy').open('r+b') as ys,(output/'observed.npy').open('r+b') as ms:
                while True:
                    line=_line(stream,line_cap,ledger,deadline)
                    if line is None:break
                    consumed+=len(line.encode('utf-8'))+1
                    if consumed>limits.max_store_bytes:raise ValueError('Decompressed original assay stream limit')
                    cells=line.split('\t')
                    if len(cells)!=len(fields) or not cells[0]:raise ValueError('Original count row width/ID mismatch')
                    ident=cells[0]
                    if ident not in rows:ignored_rows+=1;continue
                    if ident in seen_counts:raise ValueError('Duplicate selected original count row')
                    seen_counts.add(ident);row=rows[ident]
                    for g0 in range(0,len(genes),limits.gene_block):
                        check_deadline(deadline);g1=min(g0+limits.gene_block,len(genes))
                        if 9*(g1-g0)>limits.max_array_bytes:raise ValueError('Native conversion numeric block limit')
                        values=np.asarray([_native_integer(x) for x in cells[g0+1:g1+1]],dtype='<f8')
                        mask=np.ones((g1-g0,),dtype=np.bool_);_validate_values(values,mask)
                        ys.seek(yo+(row*len(genes)+g0)*8);ys.write(values.tobytes())
                        ms.seek(mo+row*len(genes)+g0);ms.write(mask.tobytes())
                        ledger.add('source_write_bytes',values.nbytes+mask.nbytes)
        for path,pin in ((image,image_pin),(selection,selection_pin),(counts,counts_pin)):
            check_deadline(deadline)
            if _record(path,ledger)!=pin:raise ValueError('Original input changed during ingestion')
        provenance=dict(kind='HER2ST_original_gzip_TSV_conversion',image=image_pin,selection=selection_pin,
            counts=counts_pin,selection_supports=len(supports),retained_count_rows=len(seen_counts),
            absent_selected_rows=len(supports)-len(seen_counts),unselected_source_rows_not_interpreted=ignored_rows,
            source_version=files.get('source_version'),assay='printed_oligo_dT_1k_original_ST',
            QC_export_stage='UNKNOWN',nominal_pitch_pixels=pitch,pitch_rule=pitch_rule,
            component_rule='explicit_component_ids' if 'component_ids' in files else 'single_declared_section_component',
            raw_gene_identifiers_unchanged=True,physical_capture_claim=False)
        return hcase,_finish_assay(output,supports,genes,provenance,limits,ledger)
    except Exception as exc:
        ledger.add('original_ingestion_failures')
        ledger.unknown.append('Opaque decompressor partial work on original ingestion failure')
        # A partial directory has no assay.json and is therefore unloadable.
        # Preserve the original exception; never retry or replace the directory.
        raise


def retained_kaiko_factory(root,*,device,ledger,seed=20261017):
    """Return a concrete offline factory using the existing pinned loader.

    Constructing this closure does not import a loader, open a weight or probe a
    device. Calling it later is explicitly charged, with loader opaque stages
    preserved rather than invented as zero.
    """
    root=Path(root).resolve(); selected=str(device)
    if selected!='cpu' and not re.fullmatch(r'cuda:[0-9]+',selected):
        raise ValueError('Explicit cpu or indexed cuda device required')
    def factory():
        from ..he_st_tokens_v001.loader import load_base
        details={};ledger.add('retained_factory_attempts')
        try:
            model=load_base(root,device=selected,ledger=details,seed=seed)
        except Exception:
            ledger.unknown.append('Pinned loader partial work; see retained_factory event')
            ledger.event('retained_factory_failure',loader=details);raise
        ledger.add('retained_factory_returns')
        ledger.event('retained_factory',device=selected,loader=details)
        return model
    return factory
