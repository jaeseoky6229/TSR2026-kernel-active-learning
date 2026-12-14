# 문헌 인덱스 (자동 생성: scripts/build_index.py — 직접 고치지 말 것)

등급: A = 논문에 반드시 인용·정독, B = 관련연구 절에 인용, C = 참고.
MD: ✅ markitdown 변환본 있음 (`md/<key>.md`), 📝 정독 노트 있음 (`notes/<key>.md`), – 아직 없음.

## 기준 방법

| 등급 | key | 연도 | 저자 | 제목 · 학술지 | 본 연구와의 관련 | MD |
|---|---|---|---|---|---|---|
| A | Echard2011 | 2011 | Echard; Gayton; Lemaire | AK-MCS: An active learning reliability method combining Kriging and Monte Carlo Simulation · *Structural Safety 33(2)* [doi](https://doi.org/10.1016/j.strusafe.2010.08.007) | 본 연구의 기준 방법 (U 학습함수·U>=2 정지) | – |
| A | KimSong2020 | 2020 | Kim; Song | Probability-Adaptive Kriging in n-Ball (PAK-Bn) for reliability analysis · *Structural Safety 85* [doi](https://doi.org/10.1016/j.strusafe.2020.101924) | 본 연구의 두번째 방법; 예제 E1·E2·E4 출처 | – |
| C | Vahedi2018 | 2018 | Vahedi; Ghasemi; Miri | Structural reliability assessment using an enhanced adaptive Kriging method · *Structural Engineering and Mechanics* | AK-MCS 개선(초기 DoE 등) | – |

## 서베이·벤치마크

| 등급 | key | 연도 | 저자 | 제목 · 학술지 | 본 연구와의 관련 | MD |
|---|---|---|---|---|---|---|
| A | Moustapha2022 | 2022 | Moustapha; Marelli; Sudret | Active learning for structural reliability: Survey; general framework and benchmark · *Structural Safety 96* [doi](https://doi.org/10.1016/j.strusafe.2021.102174) | 모듈형 프레임워크·벤치마크 (논문 실험 설계의 기준; arXiv 사전공개) | – |

## 학습함수

| 등급 | key | 연도 | 저자 | 제목 · 학술지 | 본 연구와의 관련 | MD |
|---|---|---|---|---|---|---|
| A | Bichon2008 | 2008 | Bichon; Eldred; Swiler; Mahadevan; McFarland | Efficient global reliability analysis for nonlinear implicit performance functions · *AIAA Journal 46(10)* [doi](https://doi.org/10.2514/1.34321) | EFF 학습함수 (비교 기준) | – |
| B | Lv2015 | 2015 | Lv; Lu; Wang | A new learning function for Kriging and its applications to solve reliability problems in engineering · *Computers & Mathematics with Applications* [doi](https://doi.org/10.1016/j.camwa.2015.07.004) | H (정보엔트로피) 학습함수 | – |
| B | Cole2021_entropy | 2021 | Cole; Gramacy; Warner et al. | Entropy-based adaptive design for contour finding and estimating reliability · *Journal of Quality Technology* | GP 등고선 탐색 적응설계 (arXiv) | – |
| B | ZhangSongShafieezadeh2024 | 2024 | Zhang; Song; Shafieezadeh | GELF: A global error-based learning function for globally optimal adaptive reliability analysis · *Structural Safety* | 전역 오차 기반 학습함수 | – |
| B | Peng_AKSEUR | 2024 | Peng; Chen; Guo | AK-SEUR: An adaptive Kriging-based learning function for structural reliability analysis through sample-based expected uncertainty reduction · *Structural Safety* | 기대 불확실성 감소 학습함수 | – |
| C | ZhuDu2016 | 2016 | Zhu; Du | Reliability Analysis With Monte Carlo Simulation and Dependent Kriging Predictions · *Journal of Mechanical Design* | 의존 Kriging 예측 | – |

## 정지 기준

| 등급 | key | 연도 | 저자 | 제목 · 학술지 | 본 연구와의 관련 | MD |
|---|---|---|---|---|---|---|
| A | WangShafieezadeh2019 | 2019 | Wang; Shafieezadeh | ESC: an efficient error-based stopping criterion for kriging-based reliability analysis methods · *Structural and Multidisciplinary Optimization* [doi](https://doi.org/10.1007/s00158-018-2150-9) | 오차기반 정지 — U>=2 의 대안; 단 GP 분산이 보정돼 있다고 가정 | – |
| B | Yi2020 | 2020 | Yi; Zhou; Cheng; Liu | Efficient adaptive Kriging-based reliability analysis combining new learning function and error-based stopping criterion · *Structural and Multidisciplinary Optimization* | RLCB + 오차기반 정지 | – |
| B | Menz2020_sens | 2020 | Menz; Dubreuil; Morio | Variance based sensitivity analysis for Monte Carlo and importance sampling reliability assessment with Gaussian processes · *(arXiv preprint)* | P_f 추정 분산 분해 기반 정지 (arXiv) | – |
| B | Booth2024_hybridMC | 2024 | Booth; Renganathan | Hybrid Monte Carlo for Failure Probability Estimation with Gaussian Process Surrogates · *(arXiv preprint)* | GP 불확실성으로 고위험 영역 판정 + 예산 배분 (arXiv) | – |
| C | Bae2020_EUC | 2020 | Bae; Park; Kim | Estimating Effect of Additional Sample on Uncertainty Reduction in Reliability Analysis Using Gaussian Process · *Journal of Mechanical Design* | P_f 변동계수 추정 | – |

## Bayesian active learning

| 등급 | key | 연도 | 저자 | 제목 · 학술지 | 본 연구와의 관련 | MD |
|---|---|---|---|---|---|---|
| B | Dang2024_WBALQ | 2024 | Dang; Zhou; Valdebenito; Faes | Yet another Bayesian active learning reliability analysis method · *Structural Safety* | Bayesian failure probability inference 계열 — 사후분포 기반 정지 | – |
| B | DangBeer2024_SBALQ | 2024 | Dang; Beer | Semi-Bayesian active learning quadrature for estimating extremely low failure probabilities · *Reliability Engineering & System Safety* | 동일 계열 | – |
| C | Hu2024_PBPI | 2024 | Hu; Dang; Wang; Beer | Parallel Bayesian probabilistic integration for structural reliability analysis with small failure probabilities · *Structural Safety* | 병렬 BAL | – |

## 불확실성 보정

| 등급 | key | 연도 | 저자 | 제목 · 학술지 | 본 연구와의 관련 | MD |
|---|---|---|---|---|---|---|
| A | Jaber2026_AKMCSC2 | 2026 | Jaber; Chabridon; Mougeot et al. | AK-MCS-C2: Active Kriging Monte Carlo Simulation method with conformal certification for failure probability estimation · *(preprint/journal 2026)* | GP 분산 과신 문제를 conformal 로 보정 — 가장 가까운 경쟁 연구 | – |

## 모델 선택

| 등급 | key | 연도 | 저자 | 제목 · 학술지 | 본 연구와의 관련 | MD |
|---|---|---|---|---|---|---|
| A | Du2026_DSAK | 2026 | Du; Jiang; Zhu et al. | A dynamic-switching active-learning Kriging considering epistemic uncertainty for structural reliability analysis · *Proc IMechE Part O* | Kriging 모델·학습함수를 동적으로 교체 — 커널 선택 관련 직접 경쟁 연구 | – |

## 커널 설계·합성

| 등급 | key | 연도 | 저자 | 제목 · 학술지 | 본 연구와의 관련 | MD |
|---|---|---|---|---|---|---|
| A | Duvenaud2013 | 2013 | Duvenaud; Lloyd; Grosse; Tenenbaum; Ghahramani | Structure Discovery in Nonparametric Regression through Compositional Kernel Search · *ICML 2013* | BIC 기반 합성커널 탐색 원전 (arXiv) | – |
| A | Bourinet2019 | 2019 | Bourinet | Reliability assessment by adaptive kernel-based surrogate models - Approximation of non-smooth limit-state functions · *(HAL/conference)* | Matérn 매끄러움 파라미터 조정 — 커널 매끄러움이 신뢰성 추정에 주는 영향 | – |
| A | Jin2020_CPK | 2020 | Jin | Compositional kernel learning using tree-based genetic programming for Gaussian process regression · *Structural and Multidisciplinary Optimization 62* | K3 합성커널의 근거 | – |
| A | Jin2021_CKL | 2021 | Jin | Accelerating Gaussian process surrogate modeling using compositional kernel learning and multi-stage sampling framework · *Applied Soft Computing* | K3 구현(ckl_search) 원본 | – |
| B | Palar2020_CKL | 2020 | Palar; Zuhal; Shimoyama | Gaussian Process Surrogate Model with Composite Kernel Learning for Engineering Design · *AIAA Journal* | 공학 설계용 합성커널 | – |
| B | Sauer2024_DGP | 2024 | Sauer; Gramacy; Renganathan | Actively learning deep Gaussian process models for failure contour and probability estimation · *(AIAA/preprint)* | 비정상 함수용 deep GP — 커널 표현력 확장 (arXiv) | – |
| B | Chen2025_parallelKernel | 2025 | Chen; Dong; Zhan | A Parallel Active Learning Kriging Model Incorporating Kernel Functions for Structural Reliability Analysis · *Proceedings* | 커널 함수를 포함한 병렬 AL-Kriging | – |
| C | Sun2018_NKN | 2018 | Sun; Zhang; Wang; Zeng; Li; Grosse | Differentiable Compositional Kernel Learning for Gaussian Processes · *ICML 2018* | 미분가능 합성커널 (arXiv) | – |
| C | Shi2019_RBF | 2019 | Shi; Sun; Ibrahim | An active learning reliability method with multiple kernel functions based on radial basis function · *Structural and Multidisciplinary Optimization* | 다중 커널 RBF | – |
| C | Dong2023_MKRVR | 2023 | Dong; Cheng; Wan | A new adaptive multi-kernel relevance vector regression for structural reliability analysis · *Journal article* | 단계적 커널 선택 (RVR) | – |

## 하이퍼파라미터 처리

| 등급 | key | 연도 | 저자 | 제목 · 학술지 | 본 연구와의 관련 | MD |
|---|---|---|---|---|---|---|
| A | DeAth2021_HowBayesian | 2021 | De Ath; Everson; Fieldsend | How Bayesian should Bayesian optimisation be? · *GECCO 2021* | ML-II 하이퍼파라미터 → 과신 예측; 완전 베이지안 처리 비교 (arXiv) | – |

## 실험설계

| 등급 | key | 연도 | 저자 | 제목 · 학술지 | 본 연구와의 관련 | MD |
|---|---|---|---|---|---|---|
| B | Wang2022_BED | 2022 | Wang; Lin; Li | Gaussian process surrogates for failure detection: a Bayesian experimental design approach · *J Comput Phys / arXiv* | 베이지안 실험설계 관점 (arXiv) | – |
| B | Renganathan2025_twostage | 2025 | Renganathan | Two-stage design for failure probability estimation with Gaussian process surrogates · *(journal/preprint)* | 고정 예산 2단계 설계 | – |

## 잡음

| 등급 | key | 연도 | 저자 | 제목 · 학술지 | 본 연구와의 관련 | MD |
|---|---|---|---|---|---|---|
| C | Lyu2021_noisyLSE | 2021 | Lyu; Binois; Ludkovski | Evaluating Gaussian process metamodels and sequential designs for noisy level set estimation · *Statistics and Computing* | 모델 오지정 대비 (arXiv) | – |
| C | Pires2024_noisy | 2024 | Pires; Moustapha; Marelli; Sudret | Reliability analysis for data-driven noisy models using active learning · *(arXiv preprint)* | 잡음 모델 AL — 잡음분산 학습 (arXiv) | – |

## 시스템·다중 파괴영역

| 등급 | key | 연도 | 저자 | 제목 · 학술지 | 본 연구와의 관련 | MD |
|---|---|---|---|---|---|---|
| B | Yun2019_AKSYSi | 2019 | Yun; Lu; Zhou; Jiang | AK-SYSi: an improved adaptive Kriging model for system reliability analysis with multiple failure modes by a refined U learning function · *Structural and Multidisciplinary Optimization* | 다중 파괴모드 (E1 같은 직렬시스템) | – |
| B | Xue2025_ACAKIS | 2025 | Xue; Lyu | An adaptive clustering-based active learning Kriging method combining with importance sampling for structural reliability analysis with multiple failure regions · *IEEE Access* | 다중 파괴영역 탐지 (OA) | – |

## 이론

| 등급 | key | 연도 | 저자 | 제목 · 학술지 | 본 연구와의 관련 | MD |
|---|---|---|---|---|---|---|
| C | Zhou2024_systemGPR | 2024 | Zhou; Luo; Pan | Machine learning-based system reliability analysis with Gaussian Process Regression · *(arXiv)* | U 학습함수 최적성 정리 (arXiv) | – |

## 배경

| 등급 | key | 연도 | 저자 | 제목 · 학술지 | 본 연구와의 관련 | MD |
|---|---|---|---|---|---|---|
| A | Rasmussen2006_GPML | 2006 | Rasmussen; Williams | Gaussian Processes for Machine Learning · *MIT Press (open)* | ML-II·Matérn·ARD 표준 교재 (gaussianprocess.org 무료) | – |
