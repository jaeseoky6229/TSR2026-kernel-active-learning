# research_db — 논문화용 연구 문헌 DB

커널 기반 GP active learning 신뢰성 해석 논문을 위한 문헌 저장소. 논문 PDF 를 Microsoft **markitdown** 으로 Markdown 변환해 검색·인용하기 쉽게 모은다.

```
research_db/
  papers.csv        논문 목록 (key, 서지, 등급 A/B/C, 주제, 본 연구와의 관련) — 원본 데이터
  INDEX.md          papers.csv 에서 자동 생성한 주제별 표
  status.csv        수집 결과 (fetch_and_convert.py 가 씀)
  pdf/<key>.pdf     원문 PDF (.gitignore — 저작권 때문에 커밋하지 않음)
  md/<key>.md       markitdown 변환본 (서지 머리말 포함)
  notes/<key>.md    정독 노트: 핵심 아이디어, 식, 실험, 본 연구와의 차이
  scripts/
    fetch_and_convert.py   OA PDF 찾기(arXiv → OpenAlex) → 받기 → markitdown 변환
    build_index.py         INDEX.md 재생성
```

## 쓰는 법

```bash
pip install 'markitdown[pdf]'
python research_db/scripts/fetch_and_convert.py            # OA 논문 일괄 수집·변환
python research_db/scripts/fetch_and_convert.py --local ~/Downloads/echard2011.pdf --key Echard2011   # 학교에서 받은 유료 논문
python research_db/scripts/build_index.py
```

새 논문은 `papers.csv` 에 한 줄 추가 → 위 두 명령.

## 현재 상태 (2026-12-14)

- 39편 등록 (A 13, B 16, C 10). 주제: 기준 방법, 학습함수, 정지 기준, Bayesian AL, 불확실성 보정, 커널 설계·합성, 하이퍼파라미터 처리, 다중 파괴영역.
- **PDF 수집은 아직**: 이 작업 환경의 네트워크가 arXiv·OpenAlex 를 막고 있다. 허용된 환경("TSR2026-kernel-active-learning (paper access)")을 만들어 두었으니, 프로젝트 설정에서 그 환경을 선택하면 다음 작업에서 바로 수집된다. 변환 파이프라인 자체는 로컬 PDF 로 동작 확인함.
- Elsevier(Structural Safety·RESS)·Springer(SMO) 논문은 OA 판이 없으면 자동으로 받을 수 없다 → 학교 도서관으로 받아 `--local` 로 넣는다. 우선순위: Echard2011, KimSong2020, WangShafieezadeh2019, Jin2020_CPK, Jin2021_CKL, Du2026_DSAK, Jaber2026_AKMCSC2.

## 핵심 문헌 지도 (요약)

- **기준**: AK-MCS (Echard 2011), PAK-Bⁿ (Kim & Song 2020), EGRA/EFF (Bichon 2008), 벤치마크 (Moustapha 2022).
- **학습함수·정지 기준 계열**: H, ESC, RLCB+오차정지, GELF, SEUR, Bayesian quadrature(WBALQ, SBALQ, PBPI). 공통 가정 = GP 사후분산이 보정돼 있음.
- **커널 계열**: CKL/합성커널 (Duvenaud 2013, Jin 2020·2021, Palar 2020, NKN 2018), Matérn 매끄러움 (Bourinet 2019), 다중 커널 RBF/RVR, deep GP (Sauer 2024).
- **과신·보정 문제**: ML-II 과신 (De Ath 2021), conformal 보정 AK-MCS-C2 (2026), 모델 동적 교체 DS-AK (2026) ← **가장 가까운 경쟁 연구**.
- 갭 분석과 논문 계획: [`../docs/paper_plan.md`](../docs/paper_plan.md)
