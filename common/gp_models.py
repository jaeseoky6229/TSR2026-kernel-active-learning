"""GP 사후분포 계산과 커널 수준(K1~K3).

예측식은 GPML(v4) gp.m / infGaussLik 와 같은 정의를 쓴다 (scripts/stage1_gpml_check.py 로 수치 대조):
    alpha = (K + sn2·I)⁻¹ y
    fmu   = Ks' alpha
    fs2   = max(kss − Ks' (K + sn2·I)⁻¹ Ks, 0)      ← 잠재함수 f 의 분산 (음수는 0으로 자름, GPML 과 동일)
    ys2   = fs2 + sn2                              ← 관측 y 의 예측분산. CM14 의 [mu, s2] = gp(...) 는 이것을 받는다
평균함수는 0 (GPML meanfunc = []).

커널 수준:
  K1   고정 Matérn 5/2 iso (CM14 설정). g 를 스케일링하지 않는다.
  K2a  Matérn 5/2 iso, 매 반복 ML-II (L-BFGS, 재시작 5회)
  K2b  Matérn 5/2 ARD, 매 반복 ML-II
  K3   CKL 합성 커널 (core/ckl_search.py). 구조는 n_added = 0, 10, 20, ... 에서 재탐색, 그 사이는 구조 고정 + warm start
  K2c  (후보) 상수 평균 추정 — OptimizedLevel 의 make_mean() 만 바꾸면 된다

최적화 수준(K2a·K2b·K3)의 규칙 (README "구현하면서 정한 것"):
  - 매 반복 훈련점 g 의 표준편차 s 로 나눈 y = g/s 에 맞춘다 (중심화 없음). 예측 후 μ·σ 에 s 를 곱한다.
  - 잡음분산 하한 1e-6 은 스케일 공간에서 (원래 단위로는 1e-6·s²).
  - 재시작 5회: 직전 반복 최적값(warm start) 1회 + 기본 초기값을 무작위로 흔든 값 4회.
    첫 반복은 기본 초기값 1회 + 무작위 4회.
"""
from __future__ import annotations

import copy
import math
import time
import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import gpytorch
import numpy as np
import torch
from gpytorch.constraints import GreaterThan
from gpytorch.kernels import MaternKernel, ScaleKernel
from linear_operator.utils.warnings import NumericalWarning

from .ckl_search import AllCandidatesFailed, KernelExpr, _compute_bic, ckl_search, make_base_kernels

DTYPE = torch.float64

# GPML 기준 설정 (CM14): hyp.cov = [1/2 1/2] → log(ell) = 1/2, log(sf) = 1/2 ; sn = 1e-3
K1_LENGTHSCALE = math.exp(0.5)       # 1.6487
K1_OUTPUTSCALE = math.exp(1.0)       # sf² = (e^0.5)² = 2.7183
K1_NOISE_VAR = (1e-3) ** 2           # sn² = 1e-6

JITTER_LADDER = (0.0, 1e-12, 1e-10, 1e-8, 1e-6)   # 상대 jitter (× mean diag). 0 이 아닌 값이 쓰이면 기록한다

# 최적화 수준(K2a·K2b·K3) 설정. 값은 스케일 공간(y = g/s) 기준
NOISE_FLOOR = 1e-6        # 잡음분산 하한 (요청서 §4, 2026-11-30 Q2: 분산)
NOISE_INIT = 1e-4         # 잡음분산 기본 초기값. 길이척도·신호분산은 GPyTorch 기본값 softplus(0) = 0.693
N_RESTARTS = 5            # 요청서 §4
PERTURB_STD = 1.0         # 무작위 재시작: 양수 하이퍼파라미터 (값 − 하한) 에 exp(N(0, 1)) 를 곱한다
LBFGS_OPTS = dict(lr=1.0, max_iter=200, history_size=20, line_search_fn="strong_wolfe",
                  tolerance_grad=1e-7, tolerance_change=1e-9)


# -----------------------------------------------------------------------------
# 사후분포
# -----------------------------------------------------------------------------
@dataclass
class GPPosterior:
    """사후분포. kernel·noise_var·y·L·alpha 는 학습 공간(y = g/y_scale) 기준이다.

    predict() 는 원래 g 단위로 돌려준다: μ = y_scale·(mean_const + Ks'α), fs2 = y_scale²·(...).
    K1 은 y_scale = 1, mean_const = 0 이라 학습 공간 = 원래 단위.
    """
    kernel: gpytorch.kernels.Kernel
    noise_var: float         # 학습 공간의 잡음분산
    X: torch.Tensor          # (n, d)
    y: torch.Tensor          # (n,)  학습 공간
    L: torch.Tensor          # (n, n) chol(K + sn2·I), lower
    alpha: torch.Tensor      # (n,)  (K + sn2·I)⁻¹ (y − mean_const)
    jitter: float = 0.0      # Cholesky 실패로 추가된 절대 jitter (0 이면 없음)
    y_scale: float = 1.0     # s: 원래 g = s·y
    mean_const: float = 0.0  # 학습 공간의 상수 평균 (평균 0 이면 0)

    @property
    def noise_var_g(self) -> float:
        """원래 g 단위의 잡음분산 (U 의 σ 에 더하는 값)."""
        return self.noise_var if self.y_scale == 1.0 else self.noise_var * self.y_scale ** 2

    def to(self, device) -> "GPPosterior":
        """예측용 장치로 옮긴 사본 (커널은 deepcopy — 원래 커널 수준의 상태는 그대로)."""
        if str(device) == str(self.X.device):
            return self
        return GPPosterior(kernel=copy.deepcopy(self.kernel).to(device), noise_var=self.noise_var,
                           X=self.X.to(device), y=self.y.to(device), L=self.L.to(device),
                           alpha=self.alpha.to(device), jitter=self.jitter,
                           y_scale=self.y_scale, mean_const=self.mean_const)


def _chol_with_jitter(A: torch.Tensor) -> Tuple[torch.Tensor, float]:
    n = A.shape[0]
    scale = float(A.diagonal().mean())
    eye = torch.eye(n, dtype=A.dtype, device=A.device)
    for rel in JITTER_LADDER:
        jit = rel * scale
        L, info = torch.linalg.cholesky_ex(A + jit * eye if jit > 0 else A)
        if int(info) == 0:
            return L, jit
    raise torch.linalg.LinAlgError(f"Cholesky failed even with jitter {JITTER_LADDER[-1]:g} x mean diag")


@torch.no_grad()
def condition(kernel: gpytorch.kernels.Kernel, noise_var: float,
              X: torch.Tensor, y: torch.Tensor, y_scale: float = 1.0, mean_const: float = 0.0
              ) -> GPPosterior:
    """훈련자료 (X, y) 에 대한 사후분포. y 는 학습 공간 값 (K1 은 g 그대로)."""
    K = kernel(X).to_dense()
    n = X.shape[0]
    A = K + noise_var * torch.eye(n, dtype=K.dtype, device=K.device)
    L, jit = _chol_with_jitter(A)
    r = y if mean_const == 0.0 else y - mean_const
    alpha = torch.cholesky_solve(r.reshape(-1, 1), L).reshape(-1)
    return GPPosterior(kernel=kernel, noise_var=float(noise_var), X=X, y=y, L=L, alpha=alpha, jitter=jit,
                       y_scale=float(y_scale), mean_const=float(mean_const))


@torch.no_grad()
def predict(post: GPPosterior, Xs: torch.Tensor, batch_size: int = 20_000
            ) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """후보점 Xs (m, d) 에서 잠재함수의 예측평균 fmu, 예측분산 fs2 (≥0 으로 자름). 원래 g 단위.

    Returns: fmu (m,), fs2 (m,), 음수라서 0 으로 자른 분산의 개수
    """
    m = Xs.shape[0]
    fmu = torch.empty(m, dtype=DTYPE, device=Xs.device)
    fs2 = torch.empty(m, dtype=DTYPE, device=Xs.device)
    n_clamped = 0
    for s in range(0, m, batch_size):
        xb = Xs[s:s + batch_size]
        Ks = post.kernel(xb, post.X).to_dense()                              # (b, n)
        fmu[s:s + batch_size] = Ks @ post.alpha
        V = torch.linalg.solve_triangular(post.L, Ks.T, upper=False)         # (n, b)
        kss = post.kernel(xb, diag=True)
        v = kss - (V * V).sum(0)
        n_clamped += int((v < 0).sum())
        fs2[s:s + batch_size] = v.clamp_min(0.0)
    # 학습 공간 → 원래 g 단위. K1 (s = 1, 평균 0) 은 아무 연산도 하지 않는다 (Stage 1 결과와 비트 단위로 같게)
    if post.mean_const != 0.0:
        fmu += post.mean_const
    if post.y_scale != 1.0:
        fmu *= post.y_scale
        fs2 *= post.y_scale ** 2
    return fmu, fs2, n_clamped


# -----------------------------------------------------------------------------
# 커널 수준
# -----------------------------------------------------------------------------
class KernelLevel:
    """커널 수준 공통 인터페이스. fit() 은 매 반복 호출된다."""
    code: str = "?"

    def __init__(self, dim: int, seed: int = 0, device: str = "cpu"):
        self.dim = int(dim)
        self.seed = int(seed)
        self.device = device

    def fit(self, X: torch.Tensor, y: torch.Tensor, iteration: int) -> Tuple[GPPosterior, Dict]:
        """Returns (사후분포, 정보 dict: 하이퍼파라미터·최적화 기록 등)."""
        raise NotImplementedError


def matern52_iso(lengthscale: float, outputscale: float) -> ScaleKernel:
    # float64 로 먼저 바꾼 뒤 값을 넣는다. float32 상태에서 넣으면 상대오차 ~1e-7 이 남는다
    # (stage1_gpml_check 에서 발견: 이 순서를 바꾸기 전 GPML 대비 μ 상대오차 1e-6).
    k = ScaleKernel(MaternKernel(nu=2.5)).to(DTYPE)
    k.base_kernel.lengthscale = torch.tensor(lengthscale, dtype=DTYPE)
    k.outputscale = torch.tensor(outputscale, dtype=DTYPE)
    return k


class K1Fixed(KernelLevel):
    """K1: Matérn 5/2 iso, 하이퍼파라미터 고정 (CM14 / GPML hyp.cov = [1/2 1/2], sn = 1e-3)."""
    code = "K1"

    def __init__(self, dim: int, seed: int = 0, device: str = "cpu",
                 lengthscale: float = K1_LENGTHSCALE, outputscale: float = K1_OUTPUTSCALE,
                 noise_var: float = K1_NOISE_VAR):
        super().__init__(dim, seed, device)
        self.kernel = matern52_iso(lengthscale, outputscale).to(device)
        for p in self.kernel.parameters():
            p.requires_grad_(False)
        self.noise_var = float(noise_var)
        self._hyp = {"lengthscale": float(lengthscale), "outputscale": float(outputscale),
                     "noise_var": float(noise_var)}

    def fit(self, X, y, iteration):
        post = condition(self.kernel, self.noise_var, X, y)
        return post, {"hyp": dict(self._hyp), "jitter": post.jitter, "fit_failed": False}


# -----------------------------------------------------------------------------
# 최적화 수준 (K2a·K2b; Stage 3 의 K3, 후보 K2c 도 이것을 상속)
# -----------------------------------------------------------------------------
def exact_nll(K: torch.Tensor, noise_var: torch.Tensor, r: torch.Tensor) -> Tuple[torch.Tensor, float]:
    """exact GP 음의 로그 주변우도 (GPML infGaussLik 와 같은 식, 합계 — n 으로 나누지 않음).

    NLL = ½ rᵀ(K + σn²I)⁻¹r + Σ log diag(L) + (n/2) log 2π,  r = y − m.
    Cholesky 가 실패하면 condition() 과 같은 jitter 사다리를 쓴다. Returns (NLL, 쓴 절대 jitter).
    """
    n = r.shape[0]
    eye = torch.eye(n, dtype=K.dtype, device=K.device)
    A = K + noise_var * eye
    L, info = torch.linalg.cholesky_ex(A)
    jit = 0.0
    if int(info) != 0:
        scale = float(A.diagonal().mean().detach())
        for rel in JITTER_LADDER[1:]:
            jit = rel * scale
            L, info = torch.linalg.cholesky_ex(A + jit * eye)
            if int(info) == 0:
                break
        else:
            raise torch.linalg.LinAlgError("Cholesky failed in NLL even with the largest jitter")
    alpha = torch.cholesky_solve(r.reshape(-1, 1), L).reshape(-1)
    nll = 0.5 * (r * alpha).sum() + torch.log(L.diagonal()).sum() + 0.5 * n * math.log(2.0 * math.pi)
    return nll, jit


class _HypModules(gpytorch.Module):
    """학습할 하이퍼파라미터 묶음: 커널 + 잡음분산 (+ 평균, 있으면)."""

    def __init__(self, kernel: gpytorch.kernels.Kernel, mean: Optional[gpytorch.means.Mean]):
        super().__init__()
        self.kernel = kernel
        self.mean = mean
        self.register_parameter("raw_noise", torch.nn.Parameter(torch.zeros(())))
        self.register_constraint("raw_noise", GreaterThan(NOISE_FLOOR))

    @property
    def noise(self) -> torch.Tensor:
        return self.raw_noise_constraint.transform(self.raw_noise)

    def mean_value(self) -> torch.Tensor:
        """학습 공간의 상수 평균 (평균 모듈이 없으면 0)."""
        if self.mean is None:
            return torch.zeros((), dtype=self.raw_noise.dtype, device=self.raw_noise.device)
        return self.mean.constant


class OptimizedLevel(KernelLevel):
    """하이퍼파라미터를 매 반복 ML-II (L-BFGS + 재시작) 로 맞추는 수준의 공통 구현.

    하위 클래스는 make_kernel() 을, 평균을 추정하는 수준(K2c 후보)은 make_mean() 도 바꾼다.
    fit() 이 받는 y 는 원래 g 이다. 안에서 s = std(g) 로 나눠 학습한다.
    """

    def __init__(self, dim: int, seed: int = 0, device: str = "cpu", n_restarts: int = N_RESTARTS,
                 perturb_std: float = PERTURB_STD, lbfgs_opts: Optional[Dict] = None):
        super().__init__(dim, seed, device)
        self.n_restarts = int(n_restarts)
        self.perturb_std = float(perturb_std)
        self.lbfgs_opts = dict(LBFGS_OPTS, **(lbfgs_opts or {}))
        # float64 로 바꾼 뒤 값을 넣는다 (matern52_iso 주석 참조)
        self.hp = _HypModules(self.make_kernel(), self.make_mean()).to(device=device, dtype=DTYPE)
        with torch.no_grad():
            self.hp.raw_noise.copy_(self.hp.raw_noise_constraint.inverse_transform(
                torch.tensor(NOISE_INIT, dtype=DTYPE, device=device)))
        self._constraints = {n: c for n, _, c in self.hp.named_parameters_and_constraints()}
        self._default = self._state()
        self._prev: Optional[Dict[str, torch.Tensor]] = None

    # --- 하위 클래스가 정하는 것 ---
    def make_kernel(self) -> gpytorch.kernels.Kernel:
        raise NotImplementedError

    def make_mean(self) -> Optional[gpytorch.means.Mean]:
        return None          # 평균 0 (CM14 와 같음). K2c 후보는 gpytorch.means.ConstantMean() 을 돌려준다

    # --- 파라미터 상태 ---
    def _state(self) -> Dict[str, torch.Tensor]:
        return {k: v.detach().clone() for k, v in self.hp.named_parameters()}

    def _load(self, st: Dict[str, torch.Tensor]) -> None:
        with torch.no_grad():
            for k, p in self.hp.named_parameters():
                p.copy_(st[k])

    def _perturbed(self, st: Dict[str, torch.Tensor], rng: np.random.Generator) -> Dict[str, torch.Tensor]:
        """양수 제약 파라미터는 (값 − 하한) 에 exp(N(0, perturb_std²)) 를 곱하고, 제약 없는 것은 N(0, ·) 을 더한다."""
        out = {}
        for k, raw in st.items():
            z = torch.as_tensor(rng.standard_normal(tuple(raw.shape)), dtype=raw.dtype,
                                device=raw.device) * self.perturb_std
            c = self._constraints.get(k)
            if c is None:
                out[k] = raw + z
                continue
            lb = c.lower_bound.to(raw)
            v = lb + (c.transform(raw) - lb) * torch.exp(z)
            ub = c.upper_bound.to(raw)
            if torch.isfinite(ub).all():          # Interval 제약 (K3 의 일부 커널) — 상한 안쪽으로
                v = torch.minimum(v, lb + (ub - lb) * (1 - 1e-6))
            out[k] = c.inverse_transform(v)
        return out

    def _nll(self, X: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, float]:
        K = self.hp.kernel(X).to_dense()
        r = y if self.hp.mean is None else y - self.hp.mean_value()
        return exact_nll(K, self.hp.noise, r)

    def _optimize(self, st0: Dict[str, torch.Tensor], X: torch.Tensor, y: torch.Tensor):
        """시작점 하나에서 L-BFGS. 실패해도 그때까지 본 가장 좋은 점을 돌려준다."""
        self._load(st0)
        params = [p for p in self.hp.parameters() if p.requires_grad]
        opt = torch.optim.LBFGS(params, **self.lbfgs_opts)
        track = {"best": math.inf, "state": None, "first": math.nan, "nfe": 0, "jit": 0.0}

        def closure():
            opt.zero_grad()
            loss, jit = self._nll(X, y)
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite NLL")
            loss.backward()
            lv = float(loss)
            if track["nfe"] == 0:
                track["first"] = lv
            track["nfe"] += 1
            track["jit"] = max(track["jit"], jit)
            if lv < track["best"]:
                track["best"] = lv
                track["state"] = self._state()
            return loss

        status = "ok"
        try:
            opt.step(closure)
            if opt.state[params[0]].get("n_iter", 0) >= self.lbfgs_opts["max_iter"]:
                status = "max_iter"
        except (RuntimeError, FloatingPointError) as e:   # LinAlgError 는 RuntimeError 의 하위 클래스
            status = f"error:{type(e).__name__}"
        st = track["state"]
        if st is not None and not all(bool(torch.isfinite(v).all()) for v in st.values()):
            st, track["best"] = None, math.inf
        rec = {"status": status, "nll_start": track["first"], "nll": track["best"],
               "n_iter": int(opt.state[params[0]].get("n_iter", 0)) if params[0] in opt.state else 0,
               "n_feval": track["nfe"], "max_jitter": track["jit"]}
        return rec, st

    def fit(self, X, y, iteration):
        g = y
        n = int(g.shape[0])
        s = float(g.std())                          # 표본 표준편차 (n − 1)
        if not (math.isfinite(s) and s > 0):
            s = 1.0
        ys = g / s

        starts: List[Tuple[str, Dict]] = [("warm", self._prev) if self._prev is not None
                                          else ("default", self._default)]
        for r in range(1, self.n_restarts):
            rng = np.random.default_rng([self.seed, int(iteration), r])
            starts.append(("random", self._perturbed(self._default, rng)))

        runs, best, best_st = [], None, None
        for r, (label, st0) in enumerate(starts):
            rec, st = self._optimize(st0, X, ys)
            rec["start"] = label
            runs.append(rec)
            if st is not None and (best is None or rec["nll"] < runs[best]["nll"]):
                best, best_st = r, st

        fit_failed = best is None
        if fit_failed:                       # 다섯 번 모두 실패: 직전 최적값(없으면 기본 초기값)을 그대로 쓴다
            best_st = self._prev if self._prev is not None else self._default
        else:
            self._prev = best_st
        self._load(best_st)

        with torch.no_grad():
            noise = float(self.hp.noise)
            mean = float(self.hp.mean_value())
            kernel = copy.deepcopy(self.hp.kernel)
        for p in kernel.parameters():
            p.requires_grad_(False)
        post = condition(kernel, noise, X, ys, y_scale=s, mean_const=mean)

        nll = runs[best]["nll"] if not fit_failed else math.nan
        hyp = self.hyp_dict()
        hyp.update({"noise_var": noise, "noise_var_g": noise * s * s, "noise_at_floor": noise < NOISE_FLOOR * 1.01,
                    "y_scale": s, "mean_const": mean, "mean_g": mean * s,
                    "nll": nll, "nll_g": nll + n * math.log(s)})   # nll_g: 원래 g 단위의 NLL
        if "outputscale" in hyp:
            hyp["outputscale_g"] = hyp["outputscale"] * s * s
        info = {"hyp": hyp, "jitter": post.jitter, "fit_failed": fit_failed, "best_restart": best,
                "restarts": runs}
        return post, info

    def hyp_dict(self) -> Dict:
        """커널 하이퍼파라미터 (학습 공간). 기본: 제약이 있는 커널 파라미터를 모두 변환한 값."""
        out = {}
        with torch.no_grad():
            for name, raw, c in self.hp.kernel.named_parameters_and_constraints():
                v = c.transform(raw) if c is not None else raw
                out[name.replace("raw_", "")] = v.detach().cpu().numpy().ravel().tolist()
        return out


class _Matern52Level(OptimizedLevel):
    ard = False

    def make_kernel(self):
        return ScaleKernel(MaternKernel(nu=2.5, ard_num_dims=self.dim if self.ard else None))

    def hyp_dict(self):
        k = self.hp.kernel
        with torch.no_grad():
            return {"lengthscale": k.base_kernel.lengthscale.detach().cpu().numpy().ravel().tolist(),
                    "outputscale": float(k.outputscale)}


class K2aIso(_Matern52Level):
    """K2a: Matérn 5/2 iso, 매 반복 ML-II. 하이퍼파라미터 3개 (길이척도, 신호분산, 잡음분산)."""
    code = "K2a"
    ard = False


class K2bARD(_Matern52Level):
    """K2b: Matérn 5/2 ARD, 매 반복 ML-II. 하이퍼파라미터 d + 2 개."""
    code = "K2b"
    ard = True


# -----------------------------------------------------------------------------
# K3: CKL 합성 커널 (Stage 3)
# -----------------------------------------------------------------------------
class K3CKL(OptimizedLevel):
    """K3: CKL 합성 커널. 탐색 규칙은 core/ckl_search.py (원본 ckl_search.py 그대로).

    - 구조 탐색: n_added = 0, 10, 20, ... (research_every) 반복에서 ckl_search 로 구조를 다시 고른다.
      · 후보마다 L-BFGS 재시작 5회: 기본 초기값 1회 + 기본 초기값을 무작위로 흔든 값 4회. 모든 후보에 같은 규칙
        (직전 구조라고 warm start 를 주지 않는다 — 후보끼리 같은 조건에서 BIC 를 비교).
      · 무작위 흔들기 시드 = [실험 시드, 반복 번호, 후보 순번, 재시작 번호].
      · NLL = exact NLL 합계 (스케일 공간 y = g/s). BIC = 2·NLL + k·ln n,
        k = 학습되는 파라미터 수 (잡음분산 포함. 원본 _count_kernel_params 와 같은 셈).
      · 고른 구조의 최적값을 그대로 이번 반복의 사후분포에 쓰고, 다음 반복의 warm start 로 넘긴다.
    - 탐색 사이 반복: 구조를 고정하고 OptimizedLevel.fit 과 똑같이 맞춘다 (warm start 1회 + 무작위 4회).
    - 탐색에서 depth 1 후보가 모두 실패하면: 직전 구조로 일반 적합 (첫 탐색이면 ME5 ARD). search_failed 로 기록.
    - 기록: info["ckl"] = 고른 구조, 깊이별 최선 (history), 후보별 NLL·k·BIC·재시작 결과, 탐색 시간.
      매 반복 info["hyp"]["structure"] 에 그때 쓴 구조 이름.
    """
    code = "K3"
    exclude_base: Tuple[str, ...] = ()      # 기본 커널에서 뺄 것 (K3a: PER)
    min_add_before_stop: int = 0            # 이만큼 추가하기 전에는 U ≥ 2 여도 멈추지 않는다 (K3b: 10). akmcs 가 읽는다
    _force_search: bool = False             # Stage 8: 검증 정지가 틀린 부호를 찾으면 akmcs 가 True 로 → 다음 적합에서 구조 재탐색

    def __init__(self, dim: int, seed: int = 0, device: str = "cpu", research_every: int = 10,
                 max_depth: int = 3, **kw):
        self.research_every = int(research_every)
        self.max_depth = int(max_depth)
        self.base_kernels = [k for k in make_base_kernels(dim) if k.name not in self.exclude_base]
        # ME5 (ARD). 첫 반복은 항상 탐색하므로 자리표시일 뿐
        self.expr: KernelExpr = next(k for k in self.base_kernels if k.name == "ME5")
        super().__init__(dim, seed, device, **kw)

    def make_kernel(self):
        return self.expr.build()

    def _set_structure(self, expr: KernelExpr) -> None:
        """구조를 바꾸고 하이퍼파라미터를 기본 초기값으로 (OptimizedLevel.__init__ 과 같은 순서)."""
        self.expr = expr
        self.hp = _HypModules(self.make_kernel(), self.make_mean()).to(device=self.device, dtype=DTYPE)
        with torch.no_grad():
            self.hp.raw_noise.copy_(self.hp.raw_noise_constraint.inverse_transform(
                torch.tensor(NOISE_INIT, dtype=DTYPE, device=self.device)))
        self._constraints = {n: c for n, _, c in self.hp.named_parameters_and_constraints()}
        self._default = self._state()
        self._prev = None

    def _n_params(self) -> int:
        return int(sum(p.numel() for p in self.hp.parameters() if p.requires_grad))

    def hyp_dict(self) -> Dict:
        """합성 커널의 하이퍼파라미터를 {"kernel_params": {이름: 값 리스트}} 로 묶는다.

        OptimizedLevel 의 기본 hyp_dict 를 그대로 쓰면 구조가 SE 처럼 ScaleKernel 하나일 때 "outputscale" 키가
        리스트로 생겨 OptimizedLevel.fit 의 outputscale_g 계산(K2 용, 스칼라 가정)과 부딪힌다.
        """
        return {"kernel_params": super().hyp_dict()}

    def fit(self, X, y, iteration):
        # 무작위 재시작이 NaN 파라미터를 만나면 linear_operator 가 NumericalWarning 을 낸다.
        # 그 재시작은 _optimize 가 error 로 기록하므로 경고는 끈다 (결과와 무관, 로그만 깨끗하게).
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", NumericalWarning)
            if iteration % self.research_every == 0 or self._force_search:
                self._force_search = False
                return self._search_and_fit(X, y, iteration)
            post, info = super().fit(X, y, iteration)
        info["hyp"]["structure"] = self.expr.name
        info.update(searched=False, search_failed=False)
        return post, info

    def _search_and_fit(self, X, y, iteration):
        g = y
        n = int(g.shape[0])
        s = float(g.std())                          # OptimizedLevel.fit 과 같은 s
        if not (math.isfinite(s) and s > 0):
            s = 1.0
        ys = g / s
        prev_expr, prev_state = self.expr, self._prev
        cands: List[Dict] = []
        states: Dict[str, Dict[str, torch.Tensor]] = {}

        def fit_eval(expr: KernelExpr):
            ci = len(cands)
            self._set_structure(expr)
            k = self._n_params()
            runs, best, best_st = [], None, None
            for r in range(self.n_restarts):
                if r == 0:
                    label, st0 = "default", self._default
                else:
                    rng = np.random.default_rng([self.seed, int(iteration), ci, r])
                    label, st0 = "random", self._perturbed(self._default, rng)
                rec, st = self._optimize(st0, X, ys)
                rec["start"] = label
                runs.append(rec)
                if st is not None and (best is None or rec["nll"] < runs[best]["nll"]):
                    best, best_st = r, st
            entry = {"idx": ci, "name": expr.name, "depth": expr.depth, "k": k, "n": n, "restarts": runs}
            cands.append(entry)
            if best is None:
                entry.update(failed=True, nll=math.nan, bic=math.nan, best_restart=None)
                raise RuntimeError(f"all {self.n_restarts} restarts failed for {expr.name}")
            nll = float(runs[best]["nll"])
            entry.update(failed=False, nll=nll, bic=_compute_bic(nll, n, k), best_restart=best)
            states[expr.name] = best_st
            return nll, n, k

        t0 = time.perf_counter()
        try:
            best_expr, hist = ckl_search(fit_eval, self.base_kernels, max_depth=self.max_depth,
                                         early_stop_no_improve=True, verbose=False)
        except AllCandidatesFailed:
            best_expr, hist = None, []
        t_search = time.perf_counter() - t0

        if best_expr is None:          # 후보 전부 실패 → 직전 구조로 일반 적합
            self._set_structure(prev_expr)
            self._prev = prev_state
            post, info = super().fit(X, y, iteration)
            info["hyp"]["structure"] = self.expr.name
            info.update(searched=True, search_failed=True,
                        ckl={"best": None, "history": hist, "candidates": cands, "t_search": t_search})
            return post, info

        self._set_structure(best_expr)
        best_st = states[best_expr.name]
        self._prev = best_st
        self._load(best_st)
        bc = next(c for c in cands if c["name"] == best_expr.name and not c["failed"])

        with torch.no_grad():
            noise = float(self.hp.noise)
            mean = float(self.hp.mean_value())
            kernel = copy.deepcopy(self.hp.kernel)
        for p in kernel.parameters():
            p.requires_grad_(False)
        post = condition(kernel, noise, X, ys, y_scale=s, mean_const=mean)

        nll = bc["nll"]
        hyp = self.hyp_dict()
        hyp.update({"noise_var": noise, "noise_var_g": noise * s * s, "noise_at_floor": noise < NOISE_FLOOR * 1.01,
                    "y_scale": s, "mean_const": mean, "mean_g": mean * s,
                    "nll": nll, "nll_g": nll + n * math.log(s), "structure": best_expr.name,
                    "k": bc["k"], "bic": bc["bic"]})
        info = {"hyp": hyp, "jitter": post.jitter, "fit_failed": False, "best_restart": bc["best_restart"],
                "restarts": bc["restarts"], "searched": True, "search_failed": False,
                "ckl": {"best": best_expr.name, "history": hist, "candidates": cands, "t_search": t_search}}
        return post, info


class K3aNoPER(K3CKL):
    """K3a (2026-12-01 요청자 결정): K3 에서 기본 커널 PER 를 뺀 것 (SE·RQ·ME3·ME5·LIN·CON 6개).

    K3 seed 0–9 에서 2D 예제가 초기 10점에 PER 가 든 구조를 골라 바로 멈춘 경우가 많아,
    주기 커널이라는 '커널 가정' 하나만 바꿔 본다. AK-MCS 정지 규칙과 나머지 탐색 규칙은 K3 그대로.
    """
    code = "K3a"
    exclude_base = ("PER",)


class K3bMinAdd(K3CKL):
    """K3b (2026-12-01 요청자 결정): K3 그대로 + 첫 재탐색 (10점 추가) 전에는 U ≥ 2 여도 멈추지 않는다.

    초기 10점에서 고른 구조만으로는 정지를 판정하지 않게 하는 것. 그동안에도 argmin U 점을 추가한다.
    커널 규칙(기본 커널 7개)은 K3 와 같다.
    """
    code = "K3b"
    min_add_before_stop = 10


class K3sStationary(K3CKL):
    """K3s (2026-12-08 요청서 v8): K3 에서 기본 커널 PER·LIN·CON 을 뺀 것 (SE·RQ·ME3·ME5 4개. 모두 거리가 멀어지면 감쇠).

    가설: 능동학습은 훈련점에서 멀어지면 μ → 0, σ → 최대여야 먼 영역을 탐색하는데 PER·LIN·CON 은 이 성질이 없다.
    합·곱, 최대 깊이 3, 탐색 간격 10, BIC, 재시작 5회, 잡음 하한, 사전 평균 0 은 K3 그대로.
    """
    code = "K3s"
    exclude_base = ("PER", "LIN", "CON")


LEVELS = {"K1": K1Fixed, "K2a": K2aIso, "K2b": K2bARD, "K3": K3CKL, "K3a": K3aNoPER, "K3b": K3bMinAdd,
          "K3s": K3sStationary}


def make_level(code: str, dim: int, seed: int = 0, device: str = "cpu", **kw) -> KernelLevel:
    if code not in LEVELS:
        raise KeyError(f"kernel level {code!r} not implemented yet (available: {list(LEVELS)})")
    return LEVELS[code](dim=dim, seed=seed, device=device, **kw)
