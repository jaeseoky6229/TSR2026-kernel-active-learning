"""σ 와 무관한 공간 채움(space-filling) 점 고르기 — Stage 8 (U+SF 선택, 검증 정지 VS) 과 그 사전 점검이 같이 쓴다.

생각: U = |μ|/σ 는 GP 가 "확신을 갖고 틀린" 영역을 절대 고르지 않는다 (Stage 4, 실험계획_샘플링_흐름.md 1-3 II형).
그래서 σ 를 쓰지 않고, "예측상 안전(μ ≥ 0)하면서 확률적으로 의미 있는 껍질 안" 후보 중
기존 훈련점에서 가장 먼 점을 고른다 (Jin 2021 의 PLHS·검증 슬라이스 역할을 신뢰성 문제에 맞춘 것).

  껍질 반지름   R = max(β̂ + margin, r_min),  β̂ = −Φ⁻¹(P̂_f)   (P̂_f = 0 이면 R = ∞ → 풀 전체)
  대상          후보 중 μ ≥ 0 이고 ‖u‖ ≤ R
  고르는 법     greedy maximin — 훈련점(+ 이미 고른 점)과의 최소거리가 가장 큰 후보를 m 번 차례로

모든 함수는 결정적이다 (난수 없음, 동률이면 인덱스가 작은 쪽).
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch
from scipy.special import ndtri

SF_MARGIN = 1.0
SF_RMIN = 3.0


def shell_radius(pf_hat: float, margin: float = SF_MARGIN, r_min: float = SF_RMIN) -> float:
    """R = max(β̂ + margin, r_min).  P̂_f ≤ 0 → ∞,  P̂_f ≥ 1 → r_min."""
    if not (pf_hat > 0.0):
        return math.inf
    if pf_hat >= 1.0:
        return float(r_min)
    return float(max(-ndtri(pf_hat) + margin, r_min))


def sf_target_mask(norm_cand: np.ndarray, mu_cand: np.ndarray, pf_hat: float,
                   margin: float = SF_MARGIN, r_min: float = SF_RMIN) -> np.ndarray:
    """후보(길이 M) 중 공간 채움 대상: 예측상 안전(μ ≥ 0)이고 껍질 안."""
    return (mu_cand >= 0.0) & (norm_cand <= shell_radius(pf_hat, margin, r_min))


def maximin_picks(U_tgt: torch.Tensor, X_train: torch.Tensor, m: int, chunk: int = 200_000) -> np.ndarray:
    """U_tgt (M, d) 에서 greedy maximin 으로 m 개. 반환: U_tgt 안의 위치 (길이 ≤ m, 고른 순서)."""
    M = int(U_tgt.shape[0])
    if M == 0 or m <= 0:
        return np.zeros(0, dtype=np.int64)
    X = X_train.to(U_tgt.device, U_tgt.dtype)
    dmin = torch.empty(M, dtype=U_tgt.dtype, device=U_tgt.device)
    for a in range(0, M, chunk):
        dmin[a:a + chunk] = torch.cdist(U_tgt[a:a + chunk], X).min(dim=1).values
    out = []
    for _ in range(min(int(m), M)):
        j = int(torch.argmax(dmin))
        out.append(j)
        dmin = torch.minimum(dmin, torch.linalg.norm(U_tgt - U_tgt[j], dim=1))
    return np.asarray(out, dtype=np.int64)


def sf_picks(U_pool: torch.Tensor, norm_pool: np.ndarray, cand_idx: np.ndarray, mu_cand: np.ndarray,
             pf_hat: float, X_train: torch.Tensor, m: int,
             margin: float = SF_MARGIN, r_min: float = SF_RMIN) -> np.ndarray:
    """공간 채움 점 m 개의 풀 인덱스 (대상이 m 보다 적으면 있는 만큼)."""
    tgt = sf_target_mask(norm_pool[cand_idx], mu_cand, pf_hat, margin, r_min)
    tgt_idx = cand_idx[tgt]
    if tgt_idx.size == 0:
        return np.zeros(0, dtype=np.int64)
    loc = maximin_picks(U_pool[torch.as_tensor(tgt_idx, device=U_pool.device)], X_train, m)
    return tgt_idx[loc]


def default_vs_m(dim: int, m: Optional[int] = None) -> int:
    """검증 점 수 기본값 m = max(4, d)."""
    return int(m) if m else max(4, int(dim))
