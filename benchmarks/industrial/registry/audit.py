"""Audit the 100 candidate studies of issue #3150 before any of them is implemented.

The issue's acceptance criteria put the bibliographic audit first: metadata, full-text
access, licence and reference availability decide whether a study can be reproduced at
all, and a paper behind a paywall cannot be audited from its abstract. This script asks
the public metadata services (Crossref, OpenAlex, arXiv) about every entry in
``sources.json`` and writes what it learned to ``registry.json`` and ``REGISTRY.md``.

What it establishes, per study:

* the bibliographic record (title, authors, venue, date) from the publisher's metadata;
* whether a full text is reachable at all, and by which route (publisher open access,
  arXiv preprint, institutional repository, or nothing);
* the licence the full text carries, because a reproduction may not copy text or data
  whose terms forbid it;
* the provenance of every field, so a later reader can re-run the query.

What it deliberately does not establish: whether the paper's data and code are available,
whether its protocol is complete enough to reproduce, and whether an entry that looks
open is really the version of record. Those need the full text and stay in the manual
columns of ``sources.json`` (``data_availability``, ``code_url``, ``notes``).

Usage, from the repository root::

    python benchmarks/industrial/registry/audit.py                 # query, write both files
    python benchmarks/industrial/registry/audit.py --offline       # re-classify from cache only
    python benchmarks/industrial/registry/audit.py --only 5 --only 7

Responses are cached under ``_cache/`` (git-ignored) so a re-run does not hammer the
services. Only public metadata endpoints are queried; no publisher page is scraped and
no credential is used.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCES = HERE / "sources.json"
REGISTRY = HERE / "registry.json"
REPORT = HERE / "REGISTRY.md"
CACHE = HERE / "_cache"

USER_AGENT = "PINNeAPPle-benchmark-registry/1.0 (+https://github.com/PINNeAPPle-Labs/PINNeAPPle)"
TIMEOUT = 25
RETRIES = 2

#: OpenAlex ``oa_status`` values that mean the full text is readable without a subscription.
OPEN_OA_STATUS = {"gold", "green", "hybrid", "bronze", "diamond"}

#: arXiv serves one request every three seconds; the lock serialises this process' calls.
_ARXIV_INTERVAL = 3.1
_ARXIV_LOCK = threading.Lock()
_ARXIV_LAST = 0.0


# --------------------------------------------------------------------------- http

def _cache_path(url: str) -> Path:
    return CACHE / (hashlib.sha1(url.encode("utf-8")).hexdigest() + ".json")


def fetch(url: str, *, offline: bool = False) -> dict:
    """Return ``{"url", "status", "content_type", "text"}``, from cache when possible."""
    path = _cache_path(url)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    if offline:
        return {"url": url, "status": None, "content_type": None, "text": None,
                "error": "not cached"}
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT,
                                                   "Accept": "*/*"})
    last: dict = {"url": url, "status": None, "content_type": None, "text": None}
    for attempt in range(RETRIES + 1):
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
                body = response.read()
                last = {"url": url,
                        "status": response.status,
                        "content_type": response.headers.get("Content-Type", ""),
                        "text": body.decode("utf-8", "replace")}
        except urllib.error.HTTPError as error:                 # a status is an answer
            last = {"url": url, "status": error.code,
                    "content_type": error.headers.get("Content-Type", "") if error.headers else "",
                    "text": None}
            if error.code in (400, 401, 403, 404, 410):
                break
        except Exception as error:                              # noqa: BLE001 - recorded
            last = {"url": url, "status": None, "content_type": None, "text": None,
                    "error": f"{type(error).__name__}: {error}"}
        if last.get("status") == 200:
            break
        time.sleep(1.0 + attempt)
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(last), encoding="utf-8")
    return last


def head_ok(url: str, *, offline: bool = False) -> bool | None:
    """True when a GET with a ranged read answers 200; None when it cannot be decided."""
    response = fetch(url, offline=offline)
    status = response.get("status")
    if status is None:
        return None
    return status == 200


# ------------------------------------------------------------------ identification

ARXIV_RE = re.compile(r"arxiv\.org/(?:abs|pdf)/([0-9]{4}\.[0-9]{4,5}|[a-z\-]+/[0-9]{7})", re.I)
DOI_RE = re.compile(r"\b(10\.[0-9]{4,9}/[^\s\"<>]+)")
OPENALEX_RE = re.compile(r"openalex\.org/(W[0-9]+)")


def identify(link: str) -> dict:
    """Work out what an entry points at: a DOI, an arXiv id, an OpenAlex id or a plain URL."""
    if ARXIV_RE.search(link):
        return {"kind": "arxiv", "id": ARXIV_RE.search(link).group(1)}
    match = OPENALEX_RE.search(link)
    if match:
        return {"kind": "openalex", "id": match.group(1)}
    match = DOI_RE.search(link)
    if match:
        doi = match.group(1).rstrip(".,;)")
        return {"kind": "doi", "id": doi}
    return {"kind": "url", "id": link}


# ------------------------------------------------------------------------ services

def crossref(doi: str, *, offline: bool = False) -> dict | None:
    response = fetch("https://api.crossref.org/works/" + urllib.parse.quote(doi), offline=offline)
    if response.get("status") != 200 or not response.get("text"):
        return None
    try:
        return json.loads(response["text"])["message"]
    except (KeyError, ValueError):
        return None


def openalex(query: str, *, offline: bool = False) -> dict | None:
    response = fetch("https://api.openalex.org/works/" + urllib.parse.quote(query), offline=offline)
    if response.get("status") != 200 or not response.get("text"):
        return None
    try:
        return json.loads(response["text"])
    except ValueError:
        return None


def arxiv(arxiv_id: str, *, offline: bool = False) -> dict | None:
    # arXiv asks for one request every three seconds; a burst is answered with a refusal.
    with _ARXIV_LOCK:
        global _ARXIV_LAST
        if not offline:
            wait = _ARXIV_INTERVAL - (time.monotonic() - _ARXIV_LAST)
            if wait > 0:
                time.sleep(wait)
        _ARXIV_LAST = time.monotonic()
        response = fetch("https://export.arxiv.org/api/query?id_list="
                         + urllib.parse.quote(arxiv_id), offline=offline)
    if response.get("status") != 200 or not response.get("text"):
        return None
    text = response["text"]
    entry = re.search(r"<entry>(.*?)</entry>", text, re.S)
    if not entry:
        return None
    body = entry.group(1)

    def tag(name: str) -> str | None:
        match = re.search(rf"<{name}[^>]*>(.*?)</{name}>", body, re.S)
        return re.sub(r"\s+", " ", match.group(1)).strip() if match else None

    authors = [re.sub(r"\s+", " ", a).strip()
               for a in re.findall(r"<name>(.*?)</name>", body, re.S)][:3]
    return {"title": tag("title"),
            "published": tag("published"),
            "updated": tag("updated"),
            "authors": authors,
            "license": tag("link") if "creativecommons" in body else None,
            "comment": tag("arxiv:comment")}


# --------------------------------------------------------------------- classifying

def search_crossref(title: str, *, offline: bool = False) -> dict | None:
    """Best Crossref match for a title, for entries whose link is a session-gated page."""
    query = urllib.parse.urlencode({"query.bibliographic": title, "rows": 3})
    response = fetch("https://api.crossref.org/works?" + query, offline=offline)
    if response.get("status") != 200 or not response.get("text"):
        return None
    try:
        items = json.loads(response["text"])["message"]["items"]
    except (KeyError, ValueError):
        return None
    return items[0] if items else None


#: Hosts whose pages are a dataset or a documentation site, not a paper landing page:
#: a title search there finds some unrelated article, so it is not attempted.
DATA_HOSTS = ("zenodo.org", "huggingface.co", "dryad", "readthedocs", "dataverse",
              "figshare", "osf.io", "caemldatasets", "github.com", "kaggle.com")

STOPWORDS = {"a", "an", "and", "for", "in", "of", "on", "the", "to", "with", "using", "via",
             "study", "analysis", "model", "models", "method", "methods", "based", "from"}

#: Two words are the same word when their first characters agree: "reconstruction" and
#: "reconstructing", "pressure" and "pressures". A stemmer would do more and cost a
#: dependency; a title needs only this.
STEM_LENGTH = 5


def content_words(text: str | None) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", (text or "").lower())
            if len(w) > 2 and w not in STOPWORDS}


def _same(left: str, right: str) -> bool:
    width = min(STEM_LENGTH, len(left), len(right))
    return left[:width] == right[:width]


def _coverage(needles: set[str], haystack: set[str]) -> float:
    if not needles:
        return 0.0
    return sum(any(_same(n, h) for h in haystack) for n in needles) / len(needles)


def title_overlap(issue_title: str, candidate: str | None) -> float:
    """Agreement between two titles: the smaller of the two content-word coverages.

    Both directions matter: a candidate that carries only half of what the issue row names
    is a different paper, and so is one that is mostly words the issue row never mentions.
    """
    issue, found = content_words(issue_title), content_words(candidate)
    if not issue or not found:
        return 0.0
    return min(_coverage(issue, found), _coverage(found, issue))


def apply_openalex(record: dict, oa: dict, *, route: str = "") -> None:
    """Set the access fields of ``record`` from an OpenAlex work."""
    status = (oa.get("open_access") or {}).get("oa_status")
    best = oa.get("best_oa_location") or {}
    record["oa_status"] = status
    if oa.get("title") and not record.get("title"):
        record["title"] = oa["title"]
    if oa.get("referenced_works_count") is not None:
        record["references_count"] = oa["referenced_works_count"]
    if status in OPEN_OA_STATUS:
        record["access"] = "open"
        record["access_route"] = best.get("version") or route or status
        record["full_text_url"] = (best.get("pdf_url") or best.get("landing_page_url")
                                   or oa.get("doi"))
    elif status == "closed":
        record["access"] = "closed"
        record["access_route"] = "no open location in OpenAlex"


def fill_from_crossref(record: dict, doi: str, *, offline: bool = False) -> None:
    meta = crossref(doi, offline=offline)
    if not meta:
        record["notes"].append(f"Crossref metadata unavailable for {doi}")
        return
    record["metadata_sources"].append("crossref")
    record["title"] = record.get("title") or (meta.get("title") or [None])[0]
    if not record.get("authors"):
        record["authors"] = [" ".join(filter(None, (a.get("given"), a.get("family"))))
                             for a in (meta.get("author") or [])[:3]]
    record["venue"] = record.get("venue") or (meta.get("container-title") or [None])[0]
    if not record.get("published"):
        parts = (meta.get("published") or meta.get("issued") or {}).get("date-parts") or [[]]
        record["published"] = "-".join(str(p) for p in parts[0]) if parts and parts[0] else None
    record["licenses"] = sorted({entry["URL"] for entry in meta.get("license", [])
                                  if entry.get("URL")})
    record["type"] = meta.get("type")


def classify(study: dict, *, offline: bool = False) -> dict:
    """Resolve one entry into a registry record."""
    ident = identify(study["link"])
    record = {"index": study["index"], "round": study.get("round"),
              "slug": study["slug"], "issue_title": study["title"],
              "link": study["link"], "identifier": ident,
              "title": None, "authors": [], "venue": None, "published": None,
              "licenses": [], "access": "unknown", "access_route": None,
              "full_text_url": None, "metadata_sources": [], "notes": []}

    if ident["kind"] == "arxiv":
        record["metadata_sources"].append("arxiv")
        meta = arxiv(ident["id"], offline=offline)
        if meta:
            record["title"] = meta["title"]
            record["authors"] = meta["authors"]
            record["published"] = (meta.get("published") or "")[:10] or None
            record["access"] = "open"
            record["access_route"] = "arxiv preprint"
            record["full_text_url"] = f"https://arxiv.org/abs/{ident['id']}"
            if meta.get("license"):
                record["licenses"].append(meta["license"])
        else:
            record["notes"].append("arXiv metadata unavailable")
        # An arXiv entry can still be a published article with its own licence.
        twin = openalex("arxiv:" + ident["id"], offline=offline)
        if twin:
            record["metadata_sources"].append("openalex")
            if twin.get("doi"):
                record["doi"] = twin["doi"].replace("https://doi.org/", "")
            record["venue"] = ((twin.get("primary_location") or {}).get("source") or {}).get("display_name")
            if twin.get("publication_date"):
                record["published"] = twin["publication_date"]
            if twin.get("title"):
                record["title"] = record["title"] or twin["title"]
            if twin.get("authorships"):
                record["authors"] = [a["author"]["display_name"]
                                     for a in twin["authorships"][:3]] or record["authors"]
            if record["access"] == "unknown":
                apply_openalex(record, twin)
                if record["access"] == "open":
                    record["access_route"] = "openalex twin of the arXiv preprint"

    elif ident["kind"] == "openalex":
        record["metadata_sources"].append("openalex")
        meta = openalex(ident["id"], offline=offline)
        if meta:
            record["title"] = meta.get("title")
            record["authors"] = [a["author"]["display_name"] for a in meta.get("authorships", [])[:3]]
            record["venue"] = ((meta.get("primary_location") or {}).get("source") or {}).get("display_name")
            record["published"] = meta.get("publication_date")
            if meta.get("doi"):
                record["doi"] = meta["doi"].replace("https://doi.org/", "")
            apply_openalex(record, meta, route="openalex record")
            if record["access"] == "closed":
                record["full_text_url"] = meta.get("doi")
        else:
            record["notes"].append("OpenAlex metadata unavailable")

    elif ident["kind"] == "doi":
        record["doi"] = ident["id"]
        fill_from_crossref(record, ident["id"], offline=offline)
        oa = openalex("doi:" + ident["id"], offline=offline)
        if oa:
            record["metadata_sources"].append("openalex")
            apply_openalex(record, oa)
        else:
            record["notes"].append("OpenAlex metadata unavailable")

    else:  # a plain URL: whether it answers, and -- for a paper -- the record behind it
        reachable = head_ok(study["link"], offline=offline)
        if reachable:
            record["access"] = "open_landing"
            record["access_route"] = "URL answers 200"
            record["full_text_url"] = study["link"]
        elif reachable is None:
            record["notes"].append("URL reachability undecided")
        else:
            record["access"] = "blocked"
            record["access_route"] = "URL does not answer 200 without a session"
            record["full_text_url"] = study["link"]
        if any(host in study["link"] for host in DATA_HOSTS):
            # a dataset or documentation page: its own reachability is the answer
            record["identifier"]["kind"] = "dataset"
            return _finish(record, study)
        if reachable:
            # the landing page itself answers: no need to guess the record behind it
            return _finish(record, study)
        hit = search_crossref(study["title"], offline=offline)
        if hit and hit.get("DOI"):
            record["metadata_sources"].append("crossref title search")
            record["resolved_doi"] = hit["DOI"]
            record["resolved_title"] = (hit.get("title") or [None])[0]
            overlap = title_overlap(study["title"], record["resolved_title"])
            record["resolve_overlap"] = round(overlap, 2)
            if overlap < 0.5:
                # a vague issue title matches many papers: record the candidate, claim nothing
                record["notes"].append(
                    f"title search ambiguous ({record['resolved_title']!r}, overlap {overlap:.2f}); "
                    "resolve by hand before use")
                return _finish(record, study)
            fill_from_crossref(record, hit["DOI"], offline=offline)
            probe = openalex("doi:" + hit["DOI"], offline=offline)
            if probe:
                record["metadata_sources"].append("openalex")
                apply_openalex(record, probe)
                if record["access"] == "open":
                    record["access_route"] = "open via the DOI resolved by title search"
                else:
                    record["access_route"] = "publisher page gated and no open location"
            record["notes"].append("DOI resolved by title search from the issue's own title")

    return _finish(record, study)


def _finish(record: dict, study: dict) -> dict:
    """Carry the manual columns of ``sources.json`` over and default the status."""
    for key in ("status", "data_availability", "code_url", "note"):
        if study.get(key) is not None:
            record[key] = study[key]
    record.setdefault("status", "not_started")
    return record


# -------------------------------------------------------------------------- output

ACCESS_LABEL = {"open": "open", "open_landing": "open (landing)", "closed": "closed",
                "blocked": "blocked", "unknown": "unknown"}


def write_report(records: list[dict], generated_at: str) -> None:
    counts: dict[str, int] = {}
    for record in records:
        counts[record["access"]] = counts.get(record["access"], 0) + 1
    status_counts: dict[str, int] = {}
    for record in records:
        status_counts[record["status"]] = status_counts.get(record["status"], 0) + 1
    lines = [
        "# Study registry — issue #3150",
        "",
        "Audit of the candidate reproduction studies tracked in",
        "[issue #3150](https://github.com/PINNeAPPle-Labs/PINNeAPPle/issues/3150). Generated by",
        "[`audit.py`](audit.py) from [`sources.json`](sources.json); every field below comes from",
        "the public metadata service named in that study's `metadata_sources` in `registry.json`.",
        "",
        "**What the access column decides.** *closed* or *blocked* means there is no full text to",
        "audit, so the study cannot be reproduced yet and its row stays open with the access it",
        "needs. *open* means a full text is reachable; it is a necessary condition, never a",
        "reproduction — the data, code and protocol still have to be read out of that text.",
        "*open (landing)* is a page that answers but was not classified as a paper.",
        "",
        "**Manual columns.** `sources.json` carries what no metadata service can answer:",
        "`data_availability`, `code_url`, `status` and `note`. A study's own evidence lives in its",
        "benchmark folder and in the issue row, not here.",
        "",
        f"Audit run: **{generated_at}**. Access: "
        + ", ".join(f"{ACCESS_LABEL.get(k, k)} {v}" for k, v in sorted(counts.items()))
        + ". Status: "
        + ", ".join(f"{k} {v}" for k, v in sorted(status_counts.items()))
        + ".",
        "",
    ]
    rounds = sorted({record["round"] for record in records if record.get("round")})
    for round_number in rounds:
        rows = [record for record in records if record.get("round") == round_number]
        lines += [
            f"## Round {round_number} — {len(rows)} "
            f"{'study' if len(rows) == 1 else 'studies'}",
            "",
            "| # | study | venue / year | access | licence | full text |",
            "|---|---|---|---|---|---|",
        ]
        for record in rows:
            title = (record.get("title") or record["issue_title"]).replace("|", "/")
            venue = record.get("venue") or "—"
            year = (record.get("published") or "")[:4]
            licence = "; ".join(record.get("licenses") or []) or "—"
            if len(licence) > 60:
                licence = licence[:57] + "..."
            destination = record.get("full_text_url") or record["link"]
            flag = "" if record["status"] == "not_started" else f" ({record['status']})"
            lines.append(f"| {record['index']} | [{title}]({record['link']}){flag} | "
                         f"{venue}{' (' + year + ')' if year else ''} | "
                         f"{ACCESS_LABEL.get(record['access'], record['access'])} | {licence} | "
                         f"{destination} |")
        lines.append("")
    REPORT.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", type=int, action="append", default=None,
                        help="audit only these study numbers (repeatable)")
    parser.add_argument("--offline", action="store_true",
                        help="classify from the response cache, query nothing")
    parser.add_argument("--jobs", type=int, default=6, help="parallel requests")
    args = parser.parse_args(argv)

    sources = json.loads(SOURCES.read_text(encoding="utf-8"))["studies"]
    if args.only:
        wanted = set(args.only)
        sources = [s for s in sources if s["index"] in wanted]
    CACHE.mkdir(parents=True, exist_ok=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        records = list(pool.map(lambda s: classify(s, offline=args.offline), sources))
    records.sort(key=lambda r: r["index"])

    previous = {}
    if REGISTRY.exists():
        for record in json.loads(REGISTRY.read_text(encoding="utf-8")).get("studies", []):
            previous[record["index"]] = record
    merged = dict(previous)
    for record in records:
        old = previous.get(record["index"])
        merged[record["index"]] = {**old, **record} if old else record  # new fields win
    records = sorted(merged.values(), key=lambda record: record["index"])

    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    REGISTRY.write_text(json.dumps({"generated_at": generated_at,
                                    "sources": "sources.json",
                                    "count": len(records), "studies": records},
                                   indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    write_report(records, generated_at)

    counts: dict[str, int] = {}
    for record in records:
        counts[record["access"]] = counts.get(record["access"], 0) + 1
    print(f"{len(records)} studies -> {REGISTRY.name}, {REPORT.name}: "
          + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
