"""research_db 논문 수집·변환 스크립트.

papers.csv 의 각 논문에 대해
  1. 오픈액세스 PDF 를 찾는다 (arXiv 제목 검색 → OpenAlex 의 OA 위치 순서)
  2. pdf/<key>.pdf 로 받는다
  3. Microsoft markitdown 으로 md/<key>.md 로 변환한다 (머리말에 서지정보)
  4. 결과를 status.csv 에 남긴다 (found / downloaded / converted / 실패 이유)

    pip install 'markitdown[pdf]'
    python research_db/scripts/fetch_and_convert.py               # 전체
    python research_db/scripts/fetch_and_convert.py --keys Echard2011,Moustapha2022
    python research_db/scripts/fetch_and_convert.py --local some.pdf --key MyKey   # 직접 받은 PDF 변환

필요한 호스트: export.arxiv.org, arxiv.org, api.openalex.org (+ OA 출판사 호스트).
유료 논문(Elsevier·Springer 등)은 OA 판이 없으면 건너뛴다 — 학교에서 받은 PDF 를 pdf/ 에 넣고 --local 로 변환.
"""
from __future__ import annotations

import argparse
import csv
import difflib
import json
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

DB = Path(__file__).resolve().parents[1]
PDF, MD = DB / "pdf", DB / "md"
UA = {"User-Agent": "research-db-fetcher/0.1 (academic literature review)"}
ATOM = "{http://www.w3.org/2005/Atom}"


def _get(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()


def _sim(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, _norm(a), _norm(b)).ratio()


def find_arxiv(title: str) -> str | None:
    words = [w for w in _norm(title).split() if len(w) > 3][:8]
    q = "+AND+".join(f"ti:{urllib.parse.quote(w)}" for w in words)
    xml = _get(f"https://export.arxiv.org/api/query?search_query={q}&max_results=5")
    best, best_s = None, 0.0
    for e in ET.fromstring(xml).iter(f"{ATOM}entry"):
        t = " ".join(e.findtext(f"{ATOM}title", "").split())
        s = _sim(t, title)
        if s > best_s:
            best_s, best = s, e.findtext(f"{ATOM}id", "")
    time.sleep(3)                       # arXiv API 예절: 3초 간격
    if best and best_s >= 0.85:
        return "https://arxiv.org/pdf/" + best.rsplit("/abs/", 1)[-1]
    return None


def find_openalex(title: str, doi: str) -> str | None:
    if doi:
        url = f"https://api.openalex.org/works/https://doi.org/{doi}"
        works = [json.loads(_get(url))]
    else:
        url = "https://api.openalex.org/works?per-page=5&search=" + urllib.parse.quote(title)
        works = [w for w in json.loads(_get(url)).get("results", []) if _sim(w.get("title") or "", title) >= 0.85]
    for w in works:
        locs = [w.get("best_oa_location")] + (w.get("locations") or [])
        for loc in locs:
            if loc and loc.get("is_oa") and loc.get("pdf_url"):
                return loc["pdf_url"]
    return None


def convert(pdf: Path, row: dict) -> Path:
    from markitdown import MarkItDown
    text = MarkItDown().convert(str(pdf)).text_content
    head = (f"---\nkey: {row['key']}\ntitle: \"{row['title']}\"\nauthors: \"{row['authors']}\"\n"
            f"year: {row['year']}\nvenue: \"{row['venue']}\"\ndoi: \"{row.get('doi', '')}\"\n"
            f"source_pdf: pdf/{pdf.name}\nconverted_with: markitdown\n---\n\n")
    out = MD / f"{row['key']}.md"
    out.write_text(head + text, encoding="utf-8")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keys", default="")
    ap.add_argument("--local", help="이미 받은 PDF 를 변환")
    ap.add_argument("--key", help="--local 과 함께: papers.csv 의 key")
    a = ap.parse_args()
    PDF.mkdir(exist_ok=True)
    MD.mkdir(exist_ok=True)
    rows = list(csv.DictReader(open(DB / "papers.csv", encoding="utf-8")))

    if a.local:
        row = next(r for r in rows if r["key"] == a.key)
        dst = PDF / f"{a.key}.pdf"
        if Path(a.local).resolve() != dst.resolve():
            dst.write_bytes(Path(a.local).read_bytes())
        print(convert(dst, row))
        return 0

    want = set(filter(None, a.keys.split(",")))
    status_path = DB / "status.csv"
    status = {}
    if status_path.exists():
        status = {r["key"]: r for r in csv.DictReader(open(status_path, encoding="utf-8"))}
    for row in rows:
        k = row["key"]
        if want and k not in want:
            continue
        st = {"key": k, "pdf_url": "", "state": "", "note": ""}
        pdf = PDF / f"{k}.pdf"
        try:
            if not pdf.exists():
                url = None
                for finder in (lambda: find_arxiv(row["title"]), lambda: find_openalex(row["title"], row["doi"])):
                    try:
                        url = finder()
                    except Exception as e:      # 한쪽이 막혀도 다른 쪽 시도
                        st["note"] += f"{type(e).__name__};"
                    if url:
                        break
                if not url:
                    st["state"] = "network_error" if st["note"].count(";") >= 2 else "no_oa_pdf"
                    status[k] = st
                    print(f"[skip] {k}: OA PDF 없음")
                    continue
                st["pdf_url"] = url
                data = _get(url, timeout=120)
                if not data.startswith(b"%PDF"):
                    raise ValueError("not a PDF")
                pdf.write_bytes(data)
            convert(pdf, row)
            st["state"] = "converted"
            print(f"[ok]   {k}")
        except Exception as e:
            st["state"] = "error"
            st["note"] += f"{type(e).__name__}: {e}"[:200]
            print(f"[err]  {k}: {st['note']}")
        status[k] = st
    with open(status_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["key", "pdf_url", "state", "note"])
        w.writeheader()
        w.writerows(status.values())
    return 0


if __name__ == "__main__":
    sys.exit(main())
