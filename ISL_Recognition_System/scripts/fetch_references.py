import csv
import json
import os
import re
import requests

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output")
os.makedirs(OUT_DIR, exist_ok=True)

HEADERS = {"User-Agent": "ISL-Research-Paper/1.0 (mailto:research@example.org)"}

QUERIES = [
    "Indian Sign Language recognition MediaPipe deep learning",
    "continuous sign language recognition CNN GRU LSTM",
    "sign language recognition transformer pose landmarks",
    "Indian sign language translation text to speech real time",
    "sign language recognition ONNX quantization edge deployment",
]

REQUIRED_TERMS = ("sign language", "hand gesture", "isl ", "cslr", "sign-language", "indian sign")
BANNED_TERMS = (
    "ophthalmology", "retina", "finance", "stock", "bank", "soil", "crop",
    "plant", "covid", "tumor", "cancer", "dental", "tooth", "fracture",
    "satellite", "seismic", "traffic", "autonomous vehicle", "turbine",
    "battery", "solar", "ecg", "eeg", "mri", "x-ray",
)


def clean_title(t):
    return re.sub(r"\s+", " ", (t or "").strip())


def format_authors(authorships):
    names = []
    for a in (authorships or [])[:6]:
        disp = (a.get("author") or {}).get("display_name", "").strip()
        if disp:
            names.append(disp)
    if not names:
        return "Anonymous"
    if len(authorships or []) > 6:
        return ", ".join(names[:5]) + ", et al."
    return ", ".join(names)


def fetch_references():
    seen_dois = set()
    seen_titles = set()
    refs = []

    for q in QUERIES:
        if len(refs) >= 20:
            break
        url = (
            "https://api.openalex.org/works?"
            f"search={requests.utils.quote(q)}"
            "&filter=publication_year:2022-2026,has_doi:true"
            "&per-page=40&sort=cited_by_count:desc"
        )
        try:
            resp = requests.get(url, headers=HEADERS, timeout=20)
            resp.raise_for_status()
            results = resp.json().get("results", [])
        except Exception as exc:
            print(f"[WARN] Query failed ({q}): {exc}")
            continue

        for w in results:
            if len(refs) >= 20:
                break
            doi = (w.get("doi") or "").strip().lower()
            if doi.startswith("https://doi.org/"):
                doi = doi[len("https://doi.org/"):]
            if not doi or doi in seen_dois:
                continue

            title = clean_title(w.get("display_name") or w.get("title") or "")
            if not title or len(title) < 20:
                continue
            t_low = title.lower()
            if t_low in seen_titles:
                continue
            if not any(term in t_low for term in REQUIRED_TERMS):
                continue
            if any(b in t_low for b in BANNED_TERMS):
                continue

            year = w.get("publication_year")
            if not year or not (2022 <= int(year) <= 2026):
                continue

            loc = w.get("primary_location") or {}
            src = loc.get("source") or {}
            venue = clean_title(src.get("display_name") or "")
            if not venue:
                continue
            # Prefer journals and major conferences over preprint stubs
            if venue.lower() in ("arxiv", "arxiv (cornell university)", "medrxiv", "biorxiv", "research square"):
                continue

            bib = w.get("biblio") or {}
            vol = bib.get("volume") or ""
            issue = bib.get("issue") or ""
            fp = bib.get("first_page") or ""
            lp = bib.get("last_page") or ""
            pages = f"{fp}-{lp}" if fp and lp else (fp or "")

            authors = format_authors(w.get("authorships"))
            seen_dois.add(doi)
            seen_titles.add(t_low)

            refs.append({
                "index": len(refs) + 1,
                "authors": authors,
                "year": int(year),
                "title": title,
                "venue": venue,
                "volume": str(vol),
                "issue": str(issue),
                "pages": str(pages),
                "doi": doi,
                "cited_by": int(w.get("cited_by_count") or 0),
                "source_api": "OpenAlex",
                "verified": "TRUE",
            })

    if len(refs) < 20:
        raise RuntimeError(f"Only collected {len(refs)} verified references; need 20.")

    json_path = os.path.join(OUT_DIR, "references_isl.json")
    csv_path = os.path.join(OUT_DIR, "reference_verification_isl.csv")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(refs, f, indent=2, ensure_ascii=False)

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["index", "authors", "year", "title", "venue", "volume", "issue", "pages", "doi", "cited_by", "source_api", "verified"],
        )
        writer.writeheader()
        writer.writerows(refs)

    print(f"[OK] Saved {len(refs)} verified 2022-2026 references to {json_path} and {csv_path}")
    for r in refs:
        print(f"  {r['index']:2d}. ({r['year']}) {r['title'][:75]} | {r['venue'][:30]} | {r['doi']}")


if __name__ == "__main__":
    fetch_references()
