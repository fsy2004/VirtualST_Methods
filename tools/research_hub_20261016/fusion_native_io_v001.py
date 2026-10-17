"""NEW narrow pinned input and frozen final-token adapter for fused native micros.

No old execution card/release grants authority to this module. A new caller must
admit its own finite card, source pins and lease before using RealInputs. Count
access is purpose-separated; original held RNA is unavailable until a new seal.
"""
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from io import BytesIO, StringIO
from pathlib import Path, PurePosixPath
import csv
import gzip
import json
import math
import re
import time

import numpy as np


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(value):
    return sha256(canonical(value)).hexdigest()


def pin_file(path, relative=None):
    path = Path(path)
    content = path.read_bytes()
    return dict(path=str(relative if relative is not None else path), bytes=len(content), sha256=sha256(content).hexdigest())


def write_json(path, value):
    with Path(path).open('xb') as stream:
        stream.write(canonical(value)+b'\n')


def scoped(root, relative):
    if not isinstance(relative, str) or '\\' in relative:
        raise ValueError('Portable relative input path required')
    parts = PurePosixPath(relative)
    if parts.is_absolute() or not parts.parts or any(p in ('.', '..') for p in parts.parts):
        raise ValueError('Input path escapes scope')
    candidate = Path(root)/relative
    if candidate.is_symlink() or not candidate.resolve().is_relative_to(Path(root).resolve()):
        raise ValueError('Input path is not a scoped regular path')
    return candidate


def _ids(values, label):
    result = tuple(values)
    if not result or len(set(result)) != len(result) or any(not isinstance(v, str) or not v or any(c in v for c in '\t\r\n') for v in result):
        raise ValueError('Invalid '+label+' identities')
    return result


def native_integer(token):
    if len(token) > 128 or re.fullmatch(r'[+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?', token) is None:
        raise ValueError('Finite nonnegative native integer required')
    try:
        number = Decimal(token)
        if not number.is_finite() or number < 0 or number > 2**53 or number != number.to_integral_value():
            raise ValueError('Native integer exceeds exact float64 domain')
        return float(int(number))
    except InvalidOperation as exc:
        raise ValueError('Invalid native count') from exc


@dataclass(frozen=True)
class RawCounts:
    case_id: str
    patient_id: str
    support_ids: tuple
    gene_ids: tuple
    counts: np.ndarray
    observed: np.ndarray
    metadata: dict

    def subset(self, genes):
        genes = _ids(genes, 'gene')
        Y = np.full((len(self.support_ids), len(genes)), np.nan, dtype=np.float64)
        M = np.zeros(Y.shape, dtype=bool)
        lookup = {gene: index for index, gene in enumerate(self.gene_ids)}
        for j, gene in enumerate(genes):
            if gene in lookup:
                Y[:, j] = self.counts[:, lookup[gene]]
                M[:, j] = self.observed[:, lookup[gene]]
        return Y, M


def parse_count_payload(payload, *, case_id, patient_id, support_ids, genes=None,
                        max_decompressed_bytes=256*1024**2):
    """Exactly one gzip traversal; FIT may discover all genes, held uses a union."""
    if type(max_decompressed_bytes) is not int or max_decompressed_bytes < 1:
        raise ValueError('Positive decompressed byte cap required')
    support_ids = _ids(support_ids, 'support')
    wanted = None if genes is None else _ids(genes, 'gene')
    positions = {v: i for i, v in enumerate(support_ids)}
    consumed = 0
    found = set()

    def line(stream):
        nonlocal consumed
        value = stream.readline(max_decompressed_bytes-consumed+1)
        consumed += len(value)
        if consumed > max_decompressed_bytes:
            raise ValueError('Count decompressed byte cap')
        return value.decode('utf-8').rstrip('\r\n') if value else None

    with gzip.GzipFile(fileobj=BytesIO(payload), mode='rb') as stream:
        header = line(stream)
        if header is None:
            raise ValueError('Missing count header')
        fields = header.split('\t')
        stored = _ids(fields[1:], 'stored gene')
        if len(stored) > 100000:
            raise ValueError('Stored gene universe cap')
        selected = stored if wanted is None else wanted
        stored_index = {v: i+1 for i, v in enumerate(stored)}
        columns = [(j, stored_index[g]) for j, g in enumerate(selected) if g in stored_index]
        Y = np.full((len(support_ids), len(selected)), np.nan, dtype=np.float64)
        M = np.zeros(Y.shape, dtype=bool)
        while True:
            value = line(stream)
            if value is None:
                break
            row = value.split('\t')
            if len(row) != len(fields) or not row[0]:
                raise ValueError('Count row width/support invalid')
            if row[0] not in positions:
                continue
            if row[0] in found:
                raise ValueError('Duplicate selected count support')
            found.add(row[0])
            i = positions[row[0]]
            for j, column in columns:
                Y[i, j] = native_integer(row[column])
                M[i, j] = True
    if not M.any():
        raise ValueError('No observed selected native counts')
    return RawCounts(case_id, patient_id, support_ids, tuple(selected), Y, M,
                     dict(decompressed_bytes=consumed, stored_gene_count=len(stored),
                          requested_gene_count=len(selected), observed_entries=int(M.sum()),
                          found_support_rows=len(found), gzip_traversals=1))


def select_panel(raw_cases, *, training_ids, size):
    """Fit-only case-equal native gene-mean rank, lexical ties; no held outcomes."""
    training_ids = _ids(training_ids, 'training case')
    cases = {case.case_id: case for case in raw_cases}
    if len(cases) != len(raw_cases) or set(training_ids)-set(cases) or type(size) is not int or size < 1:
        raise ValueError('Explicit fitting cases/panel size required')
    chosen = [cases[name] for name in training_ids]
    # Header intersection uses only the current training boundary.
    common = set(chosen[0].gene_ids)
    for case in chosen[1:]:
        common.intersection_update(case.gene_ids)
    lookup = {case.case_id: {g:j for j,g in enumerate(case.gene_ids)} for case in chosen}
    scores = {}
    for gene in common:
        means = []
        for case in chosen:
            j = lookup[case.case_id][gene]
            values = case.counts[:, j][case.observed[:, j]]
            if not len(values):
                break
            means.append(float(values.mean()))
        if len(means) == len(chosen):
            scores[gene] = sum(means)/len(means)
    genes = sorted(scores, key=lambda gene: (-scores[gene], gene))[:size]
    if len(genes) != size:
        raise ValueError('Insufficient training-only common genes')
    receipt = dict(schema='virtualst.fusion.fit_panel.v001', training_case_ids=list(training_ids),
                   patient_ids=[c.patient_id for c in chosen], gene_ids=genes,
                   rule='case_equal_observed_native_mean_descending_lexical_ties', size=size)
    receipt['identity'] = digest(receipt)
    return tuple(genes), receipt


class HeldGate:
    """NEW run-specific completed prediction seal, one original read per held case."""
    def __init__(self, *, card_id, expected_keys, predictions, output):
        if set(predictions) != set(expected_keys) or not expected_keys:
            raise ValueError('All exact model/case predictions must precede held RNA')
        self.card_id, self.output = card_id, Path(output)
        self.allowed = {key[1] for key in expected_keys}
        self.used = set()
        self.predictions = {}
        for key, path in sorted(predictions.items()):
            self.predictions['/'.join(key)] = pin_file(path)
        self.seal = dict(schema='virtualst.fusion.prediction_seal.v001', card_id=card_id,
                         predictions=self.predictions)
        self.seal['identity'] = digest(self.seal)
        write_json(self.output/'prediction_seal.json', self.seal)

    def consume(self, case_id):
        if case_id not in self.allowed or case_id in self.used:
            raise ValueError('Held RNA absent from seal/already consumed')
        for row in self.predictions.values():
            if pin_file(row['path']) != row:
                raise ValueError('Prediction changed after seal')
        # Persistent reservation before any count open; failures are not reread.
        write_json(self.output/('held_read_'+case_id+'.json'),
                   dict(card_id=self.card_id, case_id=case_id, seal_identity=self.seal['identity'],
                        state='RESERVED_ONCE_BEFORE_ORIGINAL_READ'))
        self.used.add(case_id)


class RealInputs:
    def __init__(self, root, card, *, ledger):
        self.root, self.card, self.ledger = Path(root).resolve(), json.loads(canonical(card)), ledger
        self.cases = {case['case_id']: case for case in self.card['cases']}
        if len(self.cases) != len(self.card['cases']):
            raise ValueError('Duplicate case identity')
        self.counts_read = set()

    def read(self, case_id, kind, maximum):
        case = self.cases[case_id]
        pin = case[kind]
        path = scoped(self.root, pin['path'])
        if not path.is_file() or path.stat().st_size != pin['bytes'] or pin['bytes'] > maximum:
            raise ValueError('Pinned input size/kind cap')
        content = path.read_bytes()
        if len(content) != pin['bytes'] or sha256(content).hexdigest() != pin['sha256']:
            raise ValueError('Pinned input hash differs')
        self.ledger.append(dict(event='PINNED_INPUT_READ', case_id=case_id, kind=kind,
                                bytes=len(content), sha256=pin['sha256']))
        return content

    def selection(self, case_id):
        case = self.cases[case_id]
        raw = self.read(case_id, 'selection', 2*1024**2)
        reader = csv.DictReader(StringIO(raw.decode('utf-8-sig')), delimiter='\t')
        header = reader.fieldnames
        if not header or len(set(header)) != len(header) or not {'x','y','pixel_x','pixel_y'} <= set(header):
            raise ValueError('Selection header')
        supports, centers = [], []
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError('Selection row width')
            xy = []
            for key in ('x','y'):
                value = Decimal(row[key])
                if not value.is_finite() or value != value.to_integral_value():
                    raise ValueError('Selection integer grid')
                xy.append(int(value))
            ident = f'{xy[0]}x{xy[1]}'
            center = (float(row['pixel_x']), float(row['pixel_y']))
            if not all(math.isfinite(v) for v in center) or not (0 <= center[0] < case['width'] and 0 <= center[1] < case['height']):
                raise ValueError('Selection image coordinates')
            supports.append(ident); centers.append(center)
        _ids(supports, 'original support')
        if len(supports) > 4096:
            raise ValueError('Selection support cap')
        n = self.card['support_policy']['fit'] if case['role']=='fit' else self.card['support_policy']['held']
        seed = self.card['seed']
        order = sorted(range(len(supports)), key=lambda i:(sha256(canonical([seed,case_id,i,supports[i]])).digest(),i))[:n]
        if len(order) != n:
            raise ValueError('Insufficient selection supports')
        indices = sorted(order)
        return dict(case_id=case_id, original_rows=len(supports), indices=indices,
                    support_ids=[supports[i] for i in indices], centers_xy=[list(centers[i]) for i in indices],
                    selection_pin=case['selection'])

    def image(self, case_id, plan):
        import torch
        from PIL import Image
        from virtualst.he_st_native_geometry_v001.geometry import build_geometry, GeometryLimits
        from virtualst.he_st_native_learner_v001.contracts import ImageInput
        from virtualst.he_st_native_execution_v001.adapter import _orientation_before_decode
        case = self.cases[case_id]
        if plan != self.selection(case_id):
            raise ValueError('Selection plan differs from frozen metadata-only selection')
        rgb_bytes = case['width']*case['height']*3
        if rgb_bytes > self.card['limits']['max_rgb_bytes']:
            raise ValueError('Image RGB cap')
        raw = self.read(case_id, 'image', self.card['limits']['max_image_compressed_bytes'])
        with Image.open(BytesIO(raw)) as image:
            if image.mode != 'RGB' or image.format not in ('JPEG','PNG') or image.size != (case['width'],case['height']):
                raise ValueError('Image dimensions/type differ')
            if _orientation_before_decode(raw,image,Image) != 1:
                raise ValueError('No implicit image orientation transform')
            image.load()
            rgb = np.asarray(image,dtype=np.uint8)
        geometry = build_geometry(source_id=case['source_key'],image_id=case_id,
            image_width=case['width'],image_height=case['height'],
            support_ids=tuple(plan['support_ids']),centers_xy=np.asarray(plan['centers_xy']),
            window_side=case['window_side'],tokens_per_side=14,
            limits=GeometryLimits(max_supports=64,max_atoms=50000,max_windows=512))
        value = ImageInput(rgb,geometry)
        self.ledger.append(dict(event='IMAGE_DECODE',case_id=case_id,rgb_bytes=rgb_bytes,
            geometry_identity=geometry.identity,atom_count=len(geometry.atoms),windows=len(geometry.windows)))
        return value

    def counts(self, case_id, plan, *, genes=None, gate=None):
        case = self.cases[case_id]
        if case_id in self.counts_read:
            raise ValueError('Original counts already read in this run')
        if case['role']=='held':
            if genes is None or not isinstance(gate,HeldGate) or gate.card_id != self.card['card_id']:
                raise ValueError('No held header/RNA before exact new prediction seal')
            gate.consume(case_id)
        elif case['role']!='fit' or gate is not None:
            raise ValueError('Count input role/gate mismatch')
        self.counts_read.add(case_id)
        payload = self.read(case_id,'counts',16*1024**2)
        self.ledger.append(dict(event='COUNT_GZIP_TRAVERSAL',case_id=case_id,role=case['role']))
        return parse_count_payload(payload,case_id=case_id,patient_id=case['patient_id'],
                                   support_ids=plan['support_ids'],genes=genes)


def extract_final_tokens(backbone, image, *, device, check_budget, ledger):
    """Frozen raw local/context 768+768, complete197 sequences, no random fusion."""
    import torch
    from virtualst.he_st_native_learner_v001.render import render_window
    started = time.monotonic()
    if backbone.training or any(p.requires_grad for p in backbone.parameters()):
        raise ValueError('Frozen eval backbone required for this staged micro')
    features = np.empty((len(image.geometry.atoms),1536),dtype=np.float64)
    seen = np.zeros(len(features),dtype=bool)
    for window in image.geometry.windows:
        check_budget()
        views = render_window(image,window)
        with torch.no_grad():
            tokens = backbone.forward_features(views.to(device=device,dtype=torch.float32))
            if tokens.shape != (2,197,768) or not bool(torch.isfinite(tokens).all()):
                raise ValueError('Actual complete final local/context token contract')
            local = tokens[0,torch.tensor(window.local_token_indices,device=device)+1]
            context = tokens[1,torch.tensor(window.context_token_indices,device=device)+1]
            output = torch.cat((local,context),dim=1).cpu().to(torch.float64).numpy()
        cols = np.asarray(window.global_cols,dtype=np.int64)
        if seen[cols].any():
            raise ValueError('Duplicate atom mass/feature ownership')
        features[cols] = output; seen[cols] = True
        ledger.append(dict(event='FROZEN_TOKEN_FORWARD',atoms=len(cols),full_sequences=2,
                           final_tokens=394,feature_width=1536))
        check_budget()
    if not seen.all() or not np.isfinite(features).all():
        raise ValueError('Incomplete finite atomic H-only feature cache')
    ledger.append(dict(event='FEATURE_EXTRACTION_COMPLETE',atom_count=len(features),
                       width=1536,bytes=features.nbytes,seconds=time.monotonic()-started))
    return features
