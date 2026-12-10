"""Stage 4 σ 보정 분석 도구 (요청서 §6 Stage 4).

rebuild_posterior(res, i, ex) : pkl 기록(훈련점 순서, 그 반복의 하이퍼파라미터)으로 반복 i 의 사후분포를 다시 만든다.
                                AK-MCS 를 다시 돌리지 않고 원하는 반복의 μ·σ 를 후보 전체에서 얻으려는 것.
                                K1·K2a·K2b·K3·K3a·K3b 모두. 정지 시점에서 저장된 final_mu·final_sigma 와 같은지
                                scripts/stage4_calibration.py --verify 로 확인한다.
calib(mu, sig, g)             : 커버리지 (g ∈ μ ± 2σ), 실제 오분류 수 sign(μ) ≠ sign(g), 기대 오분류 수 Σ Φ(−U).

σ 는 AK-MCS 의 U 에 쓴 것과 같은 정의 σ = √(fs2 + 잡음분산) (README "U 의 σ").
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
from gpytorch.kernels import MaternKernel, ScaleKernel
from scipy.special import ndtr

from .ckl_search import KernelExpr, make_base_kernels
from .gp_models import DTYPE, GPPosterior, condition, matern52_iso

_BASE_NAMES = ("ME3", "ME5", "SE", "RQ", "LIN", "CON", "PER")   # 긴 것 먼저 (접두어 겹침 방지)


def parse_structure(name: str, dim: int) -> KernelExpr:
    """'((SE+LIN)*CON)' 같은 K3 구조 이름 → KernelExpr. ckl_search 의 +, × 로 다시 조립한다 (파라미터 이름이 같게)."""
    base = {k.name: k for k in make_base_kernels(dim)}
    pos = 0

    def expr() -> KernelExpr:
        nonlocal pos
        if name[pos] == "(":
            pos += 1
            a = expr()
            op = name[pos]
            pos += 1
            b = expr()
            if name[pos] != ")":
                raise ValueError(f"bad structure {name!r} at {pos}")
            pos += 1
            return a + b if op == "+" else a * b
        for t in _BASE_NAMES:
            if name.startswith(t, pos):
                pos += len(t)
                return base[t]
        raise ValueError(f"bad structure {name!r} at {pos}")

    e = expr()
    if pos != len(name) or e.name != name:
        raise ValueError(f"structure parse mismatch: {name!r} -> {e.name!r}")
    return e


def _set_kernel_params(kernel, params: Dict) -> None:
    """hyp_dict 형식 {이름(raw_ 뺀 것): 변환된 값 리스트} 를 커널에 넣는다."""
    with torch.no_grad():
        for name, raw, c in kernel.named_parameters_and_constraints():
            v = torch.as_tensor(params[name.replace("raw_", "")], dtype=DTYPE).reshape(raw.shape)
            raw.copy_(c.inverse_transform(v) if c is not None else v)


def rebuild_posterior(res: Dict, i: int, dim: int) -> Tuple[GPPosterior, int]:
    """반복 i (history 의 i 번째 = n_added = i) 의 사후분포와 그때 훈련점 수 n."""
    h = res["history"]
    n = int(h["n_train"][i])
    X = torch.as_tensor(res["X_train_u"][:n], dtype=DTYPE)
    g = torch.as_tensor(res["G_train"][:n], dtype=DTYPE)
    hyp = h["hyp"][i]
    k = res["kernel"]
    if k == "K1":
        kern = matern52_iso(hyp["lengthscale"], hyp["outputscale"])
        return condition(kern, hyp["noise_var"], X, g), n
    if k in ("K2a", "K2b"):
        kern = ScaleKernel(MaternKernel(nu=2.5, ard_num_dims=dim if k == "K2b" else None)).to(DTYPE)
        _set_kernel_params(kern, {"base_kernel.lengthscale": hyp["lengthscale"],
                                  "outputscale": [hyp["outputscale"]]})
    elif k.startswith("K3"):
        kern = parse_structure(hyp["structure"], dim).build().to(DTYPE)
        _set_kernel_params(kern, hyp["kernel_params"])
    else:
        raise KeyError(k)
    for p in kern.parameters():
        p.requires_grad_(False)
    s = float(hyp["y_scale"])
    return condition(kern, float(hyp["noise_var"]), X, g / s, y_scale=s, mean_const=float(hyp["mean_const"])), n


def pool_train_idx(res: Dict, n: int) -> np.ndarray:
    """훈련점 앞 n 개 중 MC 풀에 속한 점들의 풀 인덱스 (반복 i 의 후보 = 풀 − 이것).

    무작위 초기점(기본): train_idx[:n].  lhs6 (Stage 6): LHS 초기점은 풀 밖이라 추가점만 → train_idx[:n − n_init].
    """
    if res.get("init", "random") == "random":
        return np.asarray(res["train_idx"][:n])
    return np.asarray(res["train_idx"][:max(n - int(res["n_init"]), 0)])


def calib(mu: np.ndarray, sig: np.ndarray, g: np.ndarray) -> Dict[str, float]:
    """후보 집합 하나의 보정 지표.

    cover2   : |g − μ| ≤ 2σ 인 비율 (잘 보정되면 약 0.95)
    mis      : sign(μ) ≠ sign(g) 인 실제 개수 (μ<0 과 g<0 이 다름)
    mis_exp  : 기대 개수 Σ Φ(−U),  U = |μ|/σ  (GP 가 스스로 믿는 오분류 수)
    mis_fs   : 그중 μ ≥ 0 인데 g < 0 (파괴를 안전으로 — P_f 과소 쪽)
    z_med    : |g − μ|/σ 의 중앙값 (잘 보정된 정규면 0.674)
    """
    n = int(mu.size)
    if n == 0:
        return dict(n=0, cover2=np.nan, mis=0, mis_exp=0.0, mis_fs=0, z_med=np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.abs(g - mu) / sig
        U = np.abs(mu) / sig
    z = np.where(np.isnan(z), np.inf, z)                 # σ = 0 이면 (오차가 0 이 아닌 한) 무한대
    U = np.where(np.isnan(U), np.inf, U)
    wrong = (mu < 0) != (g < 0)
    return dict(n=n, cover2=float(np.mean(z <= 2.0)), mis=int(wrong.sum()),
                mis_exp=float(ndtr(-U).sum()), mis_fs=int(np.sum(wrong & (g < 0))),
                z_med=float(np.median(z)))


# -----------------------------------------------------------------------------
# Stage 10·11: 성분별 모델의 사후분포 다시 만들기
# -----------------------------------------------------------------------------
def rebuild_comp_posteriors(res: Dict, i: int, dim: int):
    """model="comp" 실행의 반복 i 에서 성분별 사후분포 목록 (길이 m) 과 훈련점 수 n.

    성분 k 의 기록(H["hyp"][i]["comp"][k], G_comp_train[:, k])을 단일 출력 실행처럼 꾸며 rebuild_posterior 에 넘긴다.
    """
    if res.get("model") != "comp":
        raise ValueError("model='comp' 실행이 아니다")
    h = res["history"]
    posts, n = [], int(h["n_train"][i])
    for k in range(int(res["n_comp"])):
        fake = {"kernel": res["kernel"], "X_train_u": res["X_train_u"], "G_train": res["G_comp_train"][:, k],
                "history": {"n_train": h["n_train"], "hyp": [None] * i + [h["hyp"][i]["comp"][k]]}}
        post, _ = rebuild_posterior(fake, i, dim)
        posts.append(post)
    return posts, n


def predict_components(res: Dict, i: int, dim: int, Xs: torch.Tensor, batch_size: int = 20_000):
    """성분별 모델(comp·mogp)의 반복 i 에서 Xs 의 성분별 μ (N, m), σ (N, m) — akmcs_comp 와 같은 σ 정의 (ys2)."""
    from .gp_models import predict
    if res.get("model") == "comp":
        posts, _ = rebuild_comp_posteriors(res, i, dim)
        MU = torch.empty((Xs.shape[0], len(posts)), dtype=DTYPE, device=Xs.device)
        SIG = torch.empty_like(MU)
        for k, post in enumerate(posts):
            fmu, fs2, _ = predict(post.to(Xs.device), Xs, batch_size=batch_size)
            MU[:, k] = fmu
            SIG[:, k] = torch.sqrt(fs2 + post.noise_var_g)
        return MU, SIG
    if res.get("model") == "mogp":
        from .mogp import predict_mogp, rebuild_mogp_posterior
        post = rebuild_mogp_posterior(res, i).to(Xs.device)
        MU, FS2, _ = predict_mogp(post, Xs, batch_size=batch_size)
        FS2 = FS2 + torch.as_tensor(post.noise_var_g, dtype=DTYPE, device=Xs.device)[None, :]
        return MU, torch.sqrt(FS2)
    raise ValueError("성분별 모델 실행이 아니다")
