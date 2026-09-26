"""One R2 literal for the two real R0 gene-header hash domains."""

from hashlib import sha256
import json
import unittest

from src.c15_nativefield_adapter_r2 import require_count_prefit_lineage


def test_count_prefit_canonical_ids_accept_distinct_qc_file_hash_and_reject_tamper() -> None:
    genes = ("ENSG_A", "ENSG_B")
    spots = ("spot_b", "spot_a")

    def canonical(ids: tuple[str, ...]) -> str:
        return sha256(json.dumps(list(ids), separators=(",", ":"),
                                 ensure_ascii=False).encode("utf-8")).hexdigest()

    gene_hash = canonical(genes)
    spot_hash = canonical(spots)
    qc_header_file_sha = sha256(b'["ENSG_A", "ENSG_B"]\n').hexdigest()
    assert qc_header_file_sha != gene_hash  # QC hashes source JSON bytes, not compact IDs.
    count = {"schema": "virtualst.r0_count_cache.v1", "section": "S", "patient": "P",
             "catalog_manifest_sha256": "catalog", "gene_ids": list(genes),
             "gene_header_sha256": gene_hash, "retained_spot_ids": list(spots),
             "retained_spot_id_sha256": spot_hash}
    prefit = {"section": "S", "patient": "P", "gene_header_count": 2,
              "gene_header_sha256": gene_hash, "retained_spot_ids": list(spots),
              "retained_spot_id_sha256": spot_hash}
    require_count_prefit_lineage(count, prefit, section_id="S", patient_id="P",
                                 catalog_sha256="catalog")
    with unittest.TestCase().assertRaisesRegex(ValueError, "canonical ID"):
        require_count_prefit_lineage({**count, "gene_ids": list(reversed(genes))}, prefit,
                                     section_id="S", patient_id="P",
                                     catalog_sha256="catalog")
