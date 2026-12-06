"""Meylan role-scoped accessors. Launch each role with matching read-only OS mounts."""
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
import numpy as np


SOURCE = {"STNet", "Xenium-breast", "Xenium-lung", "TMA-breast-lung-CRC",
          "Oliveira-P1", "native-CRC", "GSE176078", "GSE132465"}
EXPECT = frozenset({"candidate", "atlas-krr"})


@dataclass(frozen=True)
class FileRef:
    key: str
    origin: str
    kind: str
    root: Path
    relative: str
    donors: tuple = ()


class Mount:
    def __init__(self, refs, allow):
        paths = {}
        inode = set()
        for ref in refs:
            if (ref.origin, ref.kind) not in allow or ref.key in paths:
                raise PermissionError("Origin, role or duplicate key rejected")
            parent = ref.root.resolve(strict=True)
            if Path(ref.relative).is_absolute() or ".." in Path(ref.relative).parts:
                raise PermissionError("Path traversal rejected")
            path = (parent / ref.relative).resolve(strict=True)
            if not path.is_relative_to(parent) or not path.is_file():
                raise PermissionError("Outside the admitted root")
            meta = path.stat()
            identity = (meta.st_dev, meta.st_ino)
            if identity in inode:
                raise PermissionError("Physical-file alias collision")
            paths[ref.key] = path
            inode.add(identity)
        self._paths = MappingProxyType(paths)
        self.identities = frozenset(inode)

    def open(self, key):
        if key not in self._paths:
            raise PermissionError("Resource absent from this role")
        return self._paths[key].open("rb")


def source_mount(refs, *, require_three_organs=True):
    refs = tuple(refs)
    atlas = {"GSE176078", "GSE132465"}
    st_origins = {r.origin for r in refs if r.kind == "st"}
    if require_three_organs and not (
            "STNet" in st_origins and "Xenium-lung" in st_origins
            and st_origins.intersection({"native-CRC", "Oliveira-P1"})):
        raise PermissionError("Missing a required source organ in the selected ST manifest")
    allowed = {(a, k) for a in SOURCE - atlas for k in ("he", "st", "fine-label", "geometry")}
    return Mount(refs, allowed | {(a, k) for a in atlas for k in ("sc-counts","sc-annotations")})


def locked_outputs(maps, rows, genes, required=EXPECT):
    rows, genes = tuple(rows), tuple(genes)
    if not rows or not genes or len(set(rows)) != len(rows) or len(set(genes)) != len(genes):
        raise ValueError("Missing or duplicate requested rows/slots")
    if not required.issubset(maps):
        raise ValueError("Prediction missing for a required arm")
    blobs = {}
    for arm,(r,g,a) in maps.items():
        a = np.asarray(a)
        if (tuple(r) != rows or tuple(g) != genes or a.shape != (len(rows),len(genes))
                or a.dtype not in (np.float32,np.float64) or not np.isfinite(a).all()):
            raise ValueError("Predicted row, slot, dtype or finite-value mismatch")
        blobs[arm] = (a.dtype.str, a.tobytes(order="C"))
    return MappingProxyType(blobs)


class Frozen:
    def __init__(self, source_state, source, query_refs, rows, genes, required=EXPECT):
        if not isinstance(source_state, bytes) or not source_state or not EXPECT.issubset(required):
            raise ValueError("Expected serialized source predictor/contract and primary arm registry")
        self._source_state = source_state
        self.query = Mount(query_refs, {("Meylan","he"),("Meylan","geometry-image-only")})
        if self.query.identities & source.identities:
            raise PermissionError("Alias crosses source and query roles")
        self._seen = self.query.identities | source.identities
        self.rows, self.genes = tuple(rows), tuple(genes)
        self.required = frozenset(required)
        self.strict, self.guided = None, None
        self._guided_ready = False

    @property
    def source_state(self):
        return self._source_state

    def seal_strict(self, outputs):
        if self.strict is not None:
            raise RuntimeError("Strict predictions already sealed")
        self.strict = locked_outputs(outputs, self.rows, self.genes, self.required)

    def guide(self, refs, eligible, excluded):
        # Input comes from independent provenance adjudication, not from target RNA.
        if self.strict is None or self._guided_ready:
            raise RuntimeError("Seal strict predictions first; admit one guided bank")
        refs = tuple(refs)
        kinds = {"cleared-ccRCC-counts", "cleared-ccRCC-annotations"}
        if {r.kind for r in refs} != kinds or any(set(r.donors) != set(eligible) for r in refs):
            raise PermissionError("Require cleared counts and annotations bound to the donor ledger")
        if (not eligible or not excluded or set(eligible).intersection(excluded)
                or "" in eligible or None in eligible or len(set(eligible)) != len(eligible)):
            raise PermissionError("Missing or overlapping canonical specimen/donor")
        bank = Mount(refs, {("GSE159115","cleared-ccRCC-counts"),("GSE159115","cleared-ccRCC-annotations")})
        if self._seen & bank.identities:
            raise PermissionError("Alias crosses guided and prior roles")
        self._seen = self._seen | bank.identities
        self._guided_ready = True
        return bank

    def seal_guided(self, outputs):
        if not self._guided_ready or self.guided is not None:
            raise RuntimeError("Guided role unavailable")
        self.guided = locked_outputs(outputs, self.rows, self.genes, self.required)

    def scorer(self, refs):
        if self.strict is None or self.guided is None:
            raise RuntimeError("Both prediction sets must be sealed before opening target truth")
        truth = Mount(refs, {("Meylan","scorer-st")})
        if self._seen & truth.identities:
            raise PermissionError("Alias crosses training/inference and truth roles")
        return truth
