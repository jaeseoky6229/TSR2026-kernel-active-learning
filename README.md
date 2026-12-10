# GP 기반 Active learning 신뢰성 해석에서 커널의 영향

AK-MCS와 PAK-Bⁿ에 고정·학습·합성 커널 적용 — 세종대학교 구조신뢰성특론 (2026-2학기) 기말 텀프로젝트 · 정재석

GP 대리모델로 파괴확률을 추정하는 Active learning 방법 **AK-MCS**(Echard 등, 2011)와 **PAK-Bⁿ**(Kim & Song, 2020)에서 대리모델의 커널만 네 수준(K1 고정, K2a 등방 학습, K2b 비등방 학습, K3 합성 커널)으로 바꿔, 다섯 예제에서 정확도와 g 호출 수 N_call을 비교했다.

## 구성

```
AK_MCS_code/
  AK_MCS_main.py   AK-MCS 한 번 실행 (예제 · 커널 수준 · 시드를 골라서)
  akmcs.py         AK-MCS 알고리즘
  run_batch.py     예제 × 커널 × 시드 일괄 실행
PAK_Bn_code/
  PAK_Bn_main.py   PAK-Bⁿ 한 번 실행
  pakbn.py         PAK-Bⁿ 알고리즘 (공개 MATLAB 코드를 Python으로 옮김)
  run_batch.py     일괄 실행
  LICENSE_PAK-Bn   원 코드의 MIT 라이선스
common/            두 방법이 함께 쓰는 코드
  gp_models.py     커널 수준 K1, K2a, K2b, K3
  ckl_search.py    합성 커널 구조 탐색 (BIC)
  examples.py      예제 E1–E4 (표준정규 u 공간의 한계상태함수)
  doe.py, flow.py, io.py, metrics.py
  reference_mcs.py 참값 P_f (MCS 10⁸)
results/           실행별 요약 (akmcs_runs.csv, pakbn_runs.csv), 참값 (reference/), 결과표 스크립트
```

## 실행

```bash
pip install -r requirements.txt

# 한 번 실행 (각 폴더에서)
cd AK_MCS_code && python AK_MCS_main.py --example E1 --kernel K2b --seed 0
cd PAK_Bn_code && python PAK_Bn_main.py --example E1 --kernel K1 --seed 0

# 결과표 (results/*.csv 에서)
python results/make_tables.py

# 일괄 실행 — AK-MCS (K3 의 코드 이름은 K3s)
cd AK_MCS_code && python run_batch.py --stage akmcs_rerun --examples E1,E2a,E2b,E3,E4 --kernels K1,K2a,K2b,K3s --seeds 0-9

# 일괄 실행 — PAK-Bⁿ (커널 수준마다: k1 | k2a | k2b | k3s)
cd PAK_Bn_code && python run_batch.py --stage pakbn_rerun --surrogate k1 --examples E1,E2a,E2b,E3,E4 --seeds 0-9

# 참값 (MCS 10⁸, 오래 걸림. 저장소 루트에서)
python -m common.reference_mcs
```

## 참고문헌

- Echard, B., Gayton, N., & Lemaire, M. (2011). AK-MCS: An active learning reliability method combining Kriging and Monte Carlo Simulation. *Structural Safety*, 33(2), 145–154. https://doi.org/10.1016/j.strusafe.2010.08.007
- Kim, J., & Song, J. (2020). Probability-Adaptive Kriging in n-Ball (PAK-Bⁿ) for reliability analysis. *Structural Safety*, 85, 101924. https://doi.org/10.1016/j.strusafe.2020.101924 · 공개 코드 https://github.com/Jungh0Kim/PAK-Bn
- Moustapha, M., Marelli, S., & Sudret, B. (2022). Active learning for structural reliability: Survey, general framework and benchmark. *Structural Safety*, 96, 102174.
- Jin, S.-S. (2020). Compositional kernel learning using tree-based genetic programming for Gaussian process regression. *Structural and Multidisciplinary Optimization*, 62, 1313–1351.
