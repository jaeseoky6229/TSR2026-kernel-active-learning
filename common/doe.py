"""±6 LHS 초기 설계 (Stage 6·7 공통, 요청서 v3 §2-2).

원본: PAK-Bⁿ 공개 코드 `PAK_Bn_code/DoE_byLHS.m`
      https://github.com/Jungh0Kim/PAK-Bn — Jungho Kim, Junho Song, MIT License (Copyright (c) 2025 Jungho Kim)
원본 동작: lhsdesign(N, n) 로 [0,1]^n 에 N 점 → 차원마다 그 열의 최솟값을 −bound, 최댓값을 +bound 로
           선형으로 늘린다 (interp1([zmin zmax], [-bound bound], z)). 그래서 축마다 정확히 ±bound 인 점이 하나씩 생긴다.
옮기면서 다른 점: MATLAB lhsdesign(기본 maximin 5회 최적화) 대신 scipy.stats.qmc.LatinHypercube(무작위, 최적화 없음).
                  난수는 np.random.default_rng([실험 시드, 6]) (MC 풀 난수와 겹치지 않게).
값은 u 공간(독립 표준정규) 좌표다. g 는 기존대로 Example.g_u 로 계산한다.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import qmc

LHS_BOUND = 6.0
LHS_STREAM = 6          # default_rng([seed, 6])


def lhs_pm(dim: int, n: int, seed: int, bound: float = LHS_BOUND) -> np.ndarray:
    """(n, dim) u 공간 초기점. 축마다 최솟값 → −bound, 최댓값 → +bound 로 선형 변환."""
    rng = np.random.default_rng([int(seed), LHS_STREAM])
    z = qmc.LatinHypercube(d=int(dim), seed=rng).random(int(n))
    zmin, zmax = z.min(axis=0), z.max(axis=0)
    return -bound + (z - zmin) * (2.0 * bound) / (zmax - zmin)
