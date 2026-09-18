"""Bounded public metadata harvest; retrieved != screened or full-text audited.

No API keys, installs, raw scientific data, or manuscript PDFs are used.
Raw API responses are rebuildable work/ files; tracked outputs contain metadata.
"""
import concurrent.futures
import datetime as dt
import hashlib
import json
from pathlib import Path
import time
import urllib.parse
import urllib.request
import urllib.error
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
NOW = dt.datetime.now(dt.timezone.utc).isoformat()
CUTOFF = "2026-09-18"
PUBMED = '((histology[Title/Abstract] OR histopathology[Title/Abstract] OR "H&E"[Title/Abstract] OR "tissue image"[Title/Abstract]) AND ("spatial transcriptomics"[Title/Abstract] OR "spatial gene expression"[Title/Abstract]) AND (predict*[Title/Abstract] OR infer*[Title/Abstract] OR virtual[Title/Abstract] OR reconstruct*[Title/Abstract]))'
ARXIV = '(all:"spatial transcriptomics" AND (all:histology OR all:histopathology OR all:"H&E"))'


def url(base, params):
    return base + "?" + urllib.parse.urlencode(params)


JOBS = [
    ("API-PM-ALL", "PubMed", PUBMED, url("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi", {"db": "pubmed", "term": PUBMED, "retmode": "json", "retmax": 500, "datetype": "pdat", "maxdate": CUTOFF.replace("-", "/") })),
    ("API-PM-26", "PubMed", PUBMED, url("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi", {"db": "pubmed", "term": PUBMED, "retmode": "json", "retmax": 500, "datetype": "pdat", "mindate": "2026/01/01", "maxdate": CUTOFF.replace("-", "/")})),
    ("API-CR-26", "Crossref", "histology spatial transcriptomics prediction", url("https://api.crossref.org/works", {"query": "histology spatial transcriptomics prediction", "filter": "from-pub-date:2026-01-01,until-pub-date:" + CUTOFF, "rows": 100, "select": "DOI,title,author,published,type,URL"})),
    ("API-CR-ALL", "Crossref", "virtual spatial transcriptomics", url("https://api.crossref.org/works", {"query": "virtual spatial transcriptomics", "filter": "until-pub-date:" + CUTOFF, "rows": 100, "select": "DOI,title,author,published,type,URL"})),
    ("API-OA-26", "OpenAlex", "histology spatial transcriptomics", url("https://api.openalex.org/works", {"search": "histology spatial transcriptomics", "filter": "from_publication_date:2026-01-01,to_publication_date:" + CUTOFF, "per-page": 100})),
    ("API-AX-26", "arXiv", ARXIV, url("https://export.arxiv.org/api/query", {"search_query": ARXIV + " AND submittedDate:[202601010000 TO 202609182359]", "start": 0, "max_results": 100, "sortBy": "submittedDate", "sortOrder": "descending"})),
    ("API-BR-PROBE", "bioRxiv", "date interval endpoint availability probe, not subject search", "https://api.biorxiv.org/details/biorxiv/2026-09-01/2026-09-18/0"),
    ("API-EPMC-ALL", "Europe PMC", '(TITLE_ABS:histology OR TITLE_ABS:histopathology OR TITLE_ABS:"H&E") AND (TITLE_ABS:"spatial transcriptomics" OR TITLE_ABS:"spatial gene expression") AND (TITLE_ABS:prediction OR TITLE_ABS:predict OR TITLE_ABS:virtual OR TITLE_ABS:inference) AND FIRST_PDATE:[1900-01-01 TO ' + CUTOFF + ']', ""),
]
JOBS[-1] = (*JOBS[-1][:3], url("https://www.ebi.ac.uk/europepmc/webservices/rest/search", {"query": JOBS[-1][2], "format": "json", "pageSize": 1000, "resultType": "core"}))


def harvest(job):
    qid, source, query, request_url = job
    stamp = dt.datetime.now(dt.timezone.utc).isoformat()
    record = {"query_id": qid, "date": stamp, "source": source, "query": query, "url": request_url, "status": "pending", "total_hits": "unknown", "retrieved_count": 0, "notes": "First page only unless returned count covers total. Retrieval is not eligibility screening."}
    candidates = []
    started = time.monotonic()
    try:
        req = urllib.request.Request(request_url, headers={"User-Agent": "VirtualST-Methods-literature-audit/0.1"})
        with urllib.request.urlopen(req, timeout=28) as response:
            raw = response.read(20_000_001)
            if len(raw) > 20_000_000:
                raise ValueError("response exceeded 20 MB cap")
            record["http_status"] = response.status
        suffix = ".xml" if source == "arXiv" else ".json"
        raw_path = ROOT / "work" / "metadata" / (qid + suffix)
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        raw_path.write_bytes(raw)
        record.update({"response_sha256": hashlib.sha256(raw).hexdigest(), "response_bytes": len(raw), "cache": str(raw_path.relative_to(ROOT)), "status": "ok"})
        if source == "arXiv":
            doc = ET.fromstring(raw)
            ns = {"a": "http://www.w3.org/2005/Atom", "os": "http://a9.com/-/spec/opensearch/1.1/"}
            record["total_hits"] = int(doc.findtext("os:totalResults", "0", ns))
            for item in doc.findall("a:entry", ns):
                candidates.append({"title": " ".join(item.findtext("a:title", "", ns).split()), "arxiv_url": item.findtext("a:id", "", ns), "date": item.findtext("a:published", "", ns), "authors": [x.text for x in item.findall("a:author/a:name", ns)]})
        else:
            doc = json.loads(raw)
            if source == "PubMed":
                block = doc["esearchresult"]
                record["total_hits"] = int(block["count"])
                candidates = [{"pmid": x} for x in block["idlist"]]
                record["query_translation"] = block.get("querytranslation")
            elif source == "Crossref":
                block = doc["message"]
                record["total_hits"] = block["total-results"]
                candidates = [{"title": x.get("title", [""])[0], "doi": x.get("DOI"), "authors": [" ".join([a.get("given", ""), a.get("family", "")]).strip() for a in x.get("author", [])], "date_parts": x.get("published", {}).get("date-parts"), "publication_type": x.get("type"), "url": x.get("URL")} for x in block["items"]]
            elif source == "OpenAlex":
                record["total_hits"] = doc["meta"]["count"]
                candidates = [{"title": x.get("title"), "doi": x.get("doi"), "openalex_id": x["id"], "date": x.get("publication_date"), "authors": [a["author"]["display_name"] for a in x.get("authorships", [])]} for x in doc["results"]]
            elif source == "Europe PMC":
                record["total_hits"] = doc["hitCount"]
                candidates = [{"title": x.get("title"), "doi": x.get("doi"), "pmid": x.get("pmid"), "pmcid": x.get("pmcid"), "epmc_id": x.get("id"), "source_type": x.get("source"), "date": x.get("firstPublicationDate"), "authors": [a.get("fullName", "") for a in x.get("authorList", {}).get("author", [])]} for x in doc["resultList"]["result"]]
            elif source == "bioRxiv":
                record["endpoint_messages"] = doc.get("messages", [])
                record["total_hits"] = doc.get("messages", [{}])[0].get("total", "unknown")
                candidates = [{"title": x.get("title"), "doi": x.get("doi"), "date": x.get("date"), "version": x.get("version")} for x in doc.get("collection", [])]
                record["notes"] = "Availability/date probe only; one page of all subjects. Does NOT constitute subject-complete bioRxiv retrieval."
        record["retrieved_count"] = len(candidates)
        for candidate in candidates:
            candidate.update({"query_id": qid, "source": source, "screening_status": "not_screened", "reading_depth": "metadata"})
    except Exception as exc:
        record.update({"status": "failed", "error": str(exc)[:700]})
    record["elapsed_seconds"] = round(time.monotonic() - started, 2)
    return record, candidates


def main():
    for name in ("search_api.jsonl", "metadata_candidates.jsonl"):
        if (ROOT / "literature" / name).exists():
            raise FileExistsError(f"Create a new dated search run; do not overwrite existing evidence: {name}")
    logs, candidates = [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        for record, rows in pool.map(harvest, JOBS):
            logs.append(record)
            candidates.extend(rows)
            print(json.dumps({k: record[k] for k in ("query_id", "source", "status", "total_hits", "retrieved_count")}, ensure_ascii=False), flush=True)
    for name, rows in [("search_api.jsonl", logs), ("metadata_candidates.jsonl", candidates)]:
        path = ROOT / "literature" / name
        if path.exists():
            raise FileExistsError(f"Preserve previous run before rerunning: {path}")
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


if __name__ == "__main__":
    main()
