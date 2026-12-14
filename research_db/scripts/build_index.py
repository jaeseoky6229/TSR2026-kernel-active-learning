"""papers.csv (+ status.csv) → research_db/INDEX.md 표를 다시 만든다.

    python research_db/scripts/build_index.py
"""
import csv
from pathlib import Path

DB = Path(__file__).resolve().parents[1]
TOPICS = {
    "baseline": "기준 방법", "survey-benchmark": "서베이·벤치마크", "learning-function": "학습함수",
    "stopping": "정지 기준", "bayesian-AL": "Bayesian active learning", "calibration": "불확실성 보정",
    "model-selection": "모델 선택", "kernel": "커널 설계·합성", "hyperparameter": "하이퍼파라미터 처리",
    "doe": "실험설계", "noise": "잡음", "system": "시스템·다중 파괴영역", "theory": "이론", "background": "배경",
}


def main():
    rows = list(csv.DictReader(open(DB / "papers.csv", encoding="utf-8")))
    st = {}
    if (DB / "status.csv").exists():
        st = {r["key"]: r["state"] for r in csv.DictReader(open(DB / "status.csv", encoding="utf-8"))}
    out = ["# 문헌 인덱스 (자동 생성: scripts/build_index.py — 직접 고치지 말 것)", "",
           "등급: A = 논문에 반드시 인용·정독, B = 관련연구 절에 인용, C = 참고.",
           "MD: ✅ markitdown 변환본 있음 (`md/<key>.md`), 📝 정독 노트 있음 (`notes/<key>.md`), – 아직 없음.", ""]
    for t, name in TOPICS.items():
        rs = sorted((r for r in rows if r["topic"] == t), key=lambda r: (r["tier"], r["year"]))
        if not rs:
            continue
        out += [f"## {name}", "", "| 등급 | key | 연도 | 저자 | 제목 · 학술지 | 본 연구와의 관련 | MD |", "|---|---|---|---|---|---|---|"]
        for r in rs:
            md = ("✅" if (DB / "md" / f"{r['key']}.md").exists() or st.get(r["key"]) == "converted" else "–")
            md += " 📝" if (DB / "notes" / f"{r['key']}.md").exists() else ""
            doi = f" [doi](https://doi.org/{r['doi']})" if r["doi"] else ""
            out.append(f"| {r['tier']} | {r['key']} | {r['year']} | {r['authors']} | {r['title']} · *{r['venue']}*{doi} "
                       f"| {r['relevance']} | {md} |")
        out.append("")
    (DB / "INDEX.md").write_text("\n".join(out), encoding="utf-8")
    print(f"INDEX.md: {len(rows)} papers")


if __name__ == "__main__":
    main()
