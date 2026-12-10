"""E1–E4 한계상태함수, 확률변수, u→x 변환.

모든 예제는 독립 표준정규 u 공간에서 학습한다. g를 평가할 때만 x = mean + std·u 로 변환한다
(E1, E2는 x = u). 모든 확률변수가 독립 정규라서 변환은 선형이다.

출처 대조 (2026-11-30, 원문 렌더링으로 확인):
  E1  Kim & Song (2020) Eq. (21), Table 1  = CM14 G_function1
  E2  Kim & Song (2020) Eq. (22), Table 2
  E3  HW2 문제 3 ([26120511_정재석]_HW02_HLRF.m 의 g_function, L = 5 m)
  E4  Kim & Song (2020) Eq. (25), Table 5·6
Stage 12 (2026-12-07, 요청서 v6) 에서 추가 — 기존 예제의 식·값은 그대로다:
  E2c Kim & Song (2020) Eq. (22) 의 c = 5, Table 2 (P_f = 9.48e-7, MCS 4.3e8)
  P4  Kim & Song (2020) Eq. (24), Table 4 — 병렬 시스템 (G = max). reference/ 의 원문 옮김과 대조 (2026-12-07)
Stage 13 (2026-12-07, 요청서 v7 §2) 에서 추가 — 식은 요청서에 적힌 그대로 옮겼다 (기존 예제의 식·값은 그대로):
  Q4a  Qian 등 (2023) 예제 1 — 4갈래 직렬 (상수 3, 6/√2)
  Q4b  Qian 등 (2022) 예제 1 = Zhang & Song (2026) 사례 IV — 4갈래 직렬 (상수 4, 7/√2)
  Q12a Qian 등 (2023) 예제 3 — 12변수·8성분 병렬 (G = max)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import numpy as np

SQ2 = np.sqrt(2.0)


# -----------------------------------------------------------------------------
# 성분 함수 — 각 함수는 x (N, d) 를 받아 성분값 (N, m) 을 돌려준다. g = min(성분).
# 시스템이 아닌 예제(E3, E4)는 m = 1.
# -----------------------------------------------------------------------------
def _e1_components(x: np.ndarray) -> np.ndarray:
    """4-branch 직렬 시스템 (CM14 G_function1)."""
    u1, u2 = x[:, 0], x[:, 1]
    g1 = 3.0 + (u1 - u2) ** 2 / 10.0 - (u1 + u2) / SQ2
    g2 = 3.0 + (u1 - u2) ** 2 / 10.0 + (u1 + u2) / SQ2
    g3 = u1 - u2 + 7.0 / SQ2
    g4 = u2 - u1 + 7.0 / SQ2
    return np.stack([g1, g2, g3, g4], axis=1)


def _make_e2_components(c: float) -> Callable[[np.ndarray], np.ndarray]:
    """설계점 3개 직렬 시스템. G = min{c − 1 − x2 + exp(−x1²/10) + (x1/5)⁴, c²/2 − x1·x2}."""
    def comp(x: np.ndarray) -> np.ndarray:
        x1, x2 = x[:, 0], x[:, 1]
        ga = c - 1.0 - x2 + np.exp(-x1 ** 2 / 10.0) + (x1 / 5.0) ** 4
        gb = c ** 2 / 2.0 - x1 * x2
        return np.stack([ga, gb], axis=1)
    return comp


def _p4_components(x: np.ndarray) -> np.ndarray:
    """성분 2개 병렬 시스템 (Kim & Song 2020 Eq. 24): G = max[x1² − 8·x2 + 16, −16·x1 + x2² + 32]."""
    x1, x2 = x[:, 0], x[:, 1]
    g1 = x1 ** 2 - 8.0 * x2 + 16.0
    g2 = -16.0 * x1 + x2 ** 2 + 32.0
    return np.stack([g1, g2], axis=1)


def _make_q4_components(a: float, b: float) -> Callable[[np.ndarray], np.ndarray]:
    """4갈래 직렬 (Qian 등): G1,2 = a + 0.1(x1 − x2)² ∓ (x1 + x2)/√2,  G3,4 = ±(x1 − x2) + b/√2."""
    def comp(x: np.ndarray) -> np.ndarray:
        x1, x2 = x[:, 0], x[:, 1]
        g1 = a + 0.1 * (x1 - x2) ** 2 - (x1 + x2) / SQ2
        g2 = a + 0.1 * (x1 - x2) ** 2 + (x1 + x2) / SQ2
        g3 = (x1 - x2) + b / SQ2
        g4 = (x2 - x1) + b / SQ2
        return np.stack([g1, g2, g3, g4], axis=1)
    return comp


def _q12a_components(x: np.ndarray) -> np.ndarray:
    """12변수·8성분 병렬 시스템 (Qian 등 2023 예제 3). 여덟 성분이 모두 ≤ 0 이면 파괴 (G = max)."""
    x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12 = (x[:, i] for i in range(12))
    g1 = x1 * x2 + x3 + np.cos(x4) - 2.0
    g2 = x3 ** 2 * (1.0 - x5) + x6 * x7 - 3.0
    g3 = x4 * x7 * (1.0 - x8 * x9) + x6 ** 2 - 1.0
    g4 = x1 * x5 * x8 - x9 * x10 + np.sin(x7) + 1.0
    g5 = x2 * x9 * (x11 - x10 * x12) - 4.0
    g6 = x11 * (x9 + x3 * x12) + np.sin(x5) + 1.0
    g7 = x5 * x6 * (x1 + x12) - np.cos(x9 * x10) - 5.0
    g8 = x1 * x7 * x9 * x12 + 1.0
    return np.stack([g1, g2, g3, g4, g5, g6, g7, g8], axis=1)


# Q12a: 성분 k 가 실제로 의존하는 변수 (0부터 센 번호). Stage 13 길이척도 진단용
Q12A_DEPENDS = ((0, 1, 2, 3), (2, 4, 5, 6), (3, 5, 6, 7, 8), (0, 4, 6, 7, 8, 9), (1, 8, 9, 10, 11),
                (2, 4, 8, 10, 11), (0, 4, 5, 8, 9, 11), (0, 6, 8, 11))

E3_L = 5.0  # m


def _e3_components(x: np.ndarray) -> np.ndarray:
    """캔틸레버 보 (HW2 문제 3): g = fy·Z − Q·L²/2 − P·L.  x = [Q, P, fy, Z]."""
    Q, P, fy, Z = x[:, 0], x[:, 1], x[:, 2], x[:, 3]
    g = fy * Z - Q * E3_L ** 2 / 2.0 - P * E3_L
    return g[:, None]


def _e4_components(x: np.ndarray) -> np.ndarray:
    """비선형 진동자: G = 3R − |2F1/(m ω0²) · sin(ω0 t1/2)|, ω0 = √((k1+k2)/m).
    x = [m, k1, k2, R, t1, F1] (논문 Table 5 순서)."""
    m, k1, k2, R, t1, F1 = (x[:, i] for i in range(6))
    w0 = np.sqrt((k1 + k2) / m)
    zmax = np.abs(2.0 * F1 / (m * w0 ** 2) * np.sin(w0 * t1 / 2.0))
    return (3.0 * R - zmax)[:, None]


# -----------------------------------------------------------------------------
@dataclass(frozen=True)
class Example:
    code: str
    name: str
    dim: int
    components_x: Callable[[np.ndarray], np.ndarray]
    mean: Optional[np.ndarray]          # None → x = u
    std: Optional[np.ndarray]
    var_names: Tuple[str, ...]
    pf_ref_lit: float                   # 문헌 참고값 (참값은 Stage 1 MCS로 다시 계산)
    pf_ref_lit_src: str
    n_pool: int                         # AK-MCS 후보 풀 크기
    max_add: int                        # 추가 횟수 상한
    is_system: bool                     # 성분이 둘 이상 (꺾임 분석 대상)
    system: str = "series"              # "series": g = min(성분), "parallel": g = max(성분) (Stage 12 에서 추가, P4 만 parallel)
    n_init: int = 10                    # 초기 DoE 개수 (Stage 13 에서 추가. 기존 예제는 10 그대로. PAK 의 E4 는 core/pakbn.py 의 N_INI 가 20)

    # --- 변환 -----------------------------------------------------------------
    def u_to_x(self, u: np.ndarray) -> np.ndarray:
        u = np.atleast_2d(np.asarray(u, dtype=np.float64))
        if self.mean is None:
            return u
        return self.mean[None, :] + self.std[None, :] * u

    # --- 한계상태함수 ----------------------------------------------------------
    def components_u(self, u: np.ndarray) -> np.ndarray:
        return self.components_x(self.u_to_x(u))

    def g_u(self, u: np.ndarray) -> np.ndarray:
        """u (N, d) → g (N,).  이 함수 호출만이 '진짜 g 계산'이다."""
        c = self.components_u(u)
        return c.max(axis=1) if self.system == "parallel" else c.min(axis=1)


def _std_from_cov(mean, cov):
    mean = np.asarray(mean, dtype=np.float64)
    return mean, mean * np.asarray(cov, dtype=np.float64)


_E3_MEAN, _E3_STD = _std_from_cov([30.0, 50.0, 250e3, 3.1e-3], [0.08, 0.05, 0.10, 0.05])

EXAMPLES = {
    "E1": Example(
        code="E1", name="4-branch series system (CM14 G_function1)", dim=2,
        components_x=_e1_components, mean=None, std=None, var_names=("u1", "u2"),
        pf_ref_lit=2.21e-3, pf_ref_lit_src="Kim & Song (2020) Table 1, MCS 1.9e5",
        n_pool=200_000, max_add=200, is_system=True),
    "E2a": Example(
        code="E2a", name="series system with 3 design points, c = 3", dim=2,
        components_x=_make_e2_components(3.0), mean=None, std=None, var_names=("x1", "x2"),
        pf_ref_lit=3.47e-3, pf_ref_lit_src="Kim & Song (2020) Table 2, MCS 1.2e5",
        n_pool=200_000, max_add=200, is_system=True),
    "E2b": Example(
        code="E2b", name="series system with 3 design points, c = 4", dim=2,
        components_x=_make_e2_components(4.0), mean=None, std=None, var_names=("x1", "x2"),
        pf_ref_lit=8.94e-5, pf_ref_lit_src="Kim & Song (2020) Table 2, MCS 4.6e6",
        n_pool=1_000_000, max_add=200, is_system=True),
    "E3": Example(
        code="E3", name="cantilever beam (HW2 P3), L = 5 m", dim=4,
        components_x=_e3_components, mean=_E3_MEAN, std=_E3_STD,
        var_names=("Q", "P", "fy", "Z"),
        pf_ref_lit=0.048, pf_ref_lit_src="HW2 FORM (approx.)",
        n_pool=200_000, max_add=200, is_system=False),
    "E4": Example(
        code="E4", name="nonlinear oscillator", dim=6,
        components_x=_e4_components,
        mean=np.array([1.0, 1.0, 0.1, 0.5, 1.0, 0.6]),
        std=np.array([0.05, 0.1, 0.01, 0.05, 0.2, 0.2]),
        var_names=("m", "k1", "k2", "R", "t1", "F1"),
        pf_ref_lit=5.46e-4, pf_ref_lit_src="Kim & Song (2020) Table 6, MCS 1e6",
        n_pool=1_000_000, max_add=500, is_system=False),
    # --- Stage 12 에서 추가 (PAK 계열 실행용. n_pool·max_add 는 형식상 E2b 와 같은 값) ---
    "E2c": Example(
        code="E2c", name="series system with 3 design points, c = 5", dim=2,
        components_x=_make_e2_components(5.0), mean=None, std=None, var_names=("x1", "x2"),
        pf_ref_lit=9.48e-7, pf_ref_lit_src="Kim & Song (2020) Table 2, MCS 4.3e8",
        n_pool=1_000_000, max_add=200, is_system=True),
    "P4": Example(
        code="P4", name="parallel system with 2 components (Kim & Song 2020 Ex. 4)", dim=2,
        components_x=_p4_components, mean=None, std=None, var_names=("x1", "x2"),
        pf_ref_lit=6.23e-6, pf_ref_lit_src="Kim & Song (2020) Table 4, MCS 1.7e7",
        n_pool=1_000_000, max_add=200, is_system=True, system="parallel"),
    # --- Stage 13 에서 추가 (선행 연구의 예제. n_pool·n_init 는 요청서 v7 §2 의 표) ---
    "Q4a": Example(
        code="Q4a", name="4-branch series system (Qian et al. 2023, Ex. 1)", dim=2,
        components_x=_make_q4_components(3.0, 6.0), mean=None, std=None, var_names=("x1", "x2"),
        pf_ref_lit=4.448e-3, pf_ref_lit_src="Qian et al. (2023) Ex. 1, MCS 2e5",
        n_pool=200_000, max_add=200, is_system=True, n_init=12),
    "Q4b": Example(
        code="Q4b", name="4-branch series system (Qian et al. 2022, Ex. 1 = Zhang & Song 2026, Case IV)", dim=2,
        components_x=_make_q4_components(4.0, 7.0), mean=None, std=None, var_names=("x1", "x2"),
        pf_ref_lit=5.0335e-4, pf_ref_lit_src="Qian et al. (2022) Ex. 1, MCS 2e7 (Zhang & Song 2026: 4.8e-4, MCS 1e6)",
        n_pool=1_000_000, max_add=200, is_system=True, n_init=12),
    "Q12a": Example(
        code="Q12a", name="12-variable parallel system with 8 components (Qian et al. 2023, Ex. 3)", dim=12,
        components_x=_q12a_components, mean=None, std=None, var_names=tuple(f"x{i}" for i in range(1, 13)),
        pf_ref_lit=1.453e-3, pf_ref_lit_src="Qian et al. (2023) Ex. 3, MCS 5e5",
        n_pool=500_000, max_add=300, is_system=True, system="parallel", n_init=48),
}

EXAMPLE_CODES = tuple(EXAMPLES.keys())


def get_example(code: str) -> Example:
    return EXAMPLES[code]
