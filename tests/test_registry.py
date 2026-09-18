"""Protect evidence identity; these are metadata checks, not scientific tests."""
import sys
from pathlib import Path
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from build_registry import groups, identifiers, validate_screen_binding


class RegistryIdentityTests(unittest.TestCase):
    def test_doi_url_case_and_pmid_bridge(self):
        rows = [{"pmid": "123"}, {"doi": "https://doi.org/10.1038/EXAMPLE", "pmid": "123"}, {"doi": "10.1038/example"}]
        self.assertEqual(len(groups(rows)), 1)

    def test_arxiv_version_not_independent_study(self):
        rows = [{"identifiers": {"arxiv": "2609.05956v1"}}, {"doi": "10.48550/arXiv.2609.05956"}]
        self.assertEqual(len(groups(rows)), 1)

    def test_same_method_name_does_not_merge(self):
        rows = [{"title": "STimage", "doi": "10.1234/one"}, {"title": "STimage", "doi": "10.1234/two"}]
        self.assertEqual(len(groups(rows)), 2)

    def test_unknown_identifiers_do_not_bridge(self):
        rows = [{"identifiers": {"doi": "not_audited"}}, {"identifiers": {"doi": "not_audited"}}]
        self.assertEqual(len(groups(rows)), 2)

    def test_manual_publication_lineage(self):
        rows = [{"identifiers": {"doi": "10.1234/journal"}, "versions": [{"id": "10.1101/2020.01.01.123456"}]}, {"doi": "10.1101/2020.01.01.123456"}]
        self.assertEqual(len(groups(rows)), 1)

    def test_unconfirmed_publication_does_not_merge(self):
        rows = [{"identifiers": {"arxiv": "2407.13027", "possible_publication_doi": "10.1016/j.media.2025.103754"}}, {"doi": "10.1016/j.media.2025.103754"}]
        self.assertEqual(len(groups(rows)), 2)

    def test_sequential_id_reuse_cannot_transfer_screening(self):
        screen = {"record_id": "META0001", "screened_identifiers": ["doi:10.1234/one"], "screened_titles": ["Same title"]}
        reordered = {"record_id": "META0001", "identifiers": ["doi:10.1234/two"], "titles": ["Same title"]}
        with self.assertRaisesRegex(ValueError, "identity changed"):
            validate_screen_binding(screen, reordered)
        enriched = dict(reordered, identifiers=["doi:10.1234/one", "pmid:123"])
        validate_screen_binding(screen, enriched)

    def test_identifier_free_screen_requires_nonempty_matching_title(self):
        queue = {"record_id": "META0001", "identifiers": [], "titles": ["H&E expression"]}
        screen = {"record_id": "META0001", "screened_titles": ["H&amp;E Expression"]}
        validate_screen_binding(screen, queue)
        with self.assertRaisesRegex(ValueError, "identity changed"):
            validate_screen_binding(dict(screen, screened_titles=[]), queue)


if __name__ == "__main__":
    unittest.main()
