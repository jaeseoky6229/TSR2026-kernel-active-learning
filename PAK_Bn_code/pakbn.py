"""PAK-Bⁿ (Probability-Adaptive Kriging in n-Ball) — 공개 MATLAB 코드를 Python 으로 옮긴 것 (요청서 v3 Stage 7).

원본: https://github.com/Jungh0Kim/PAK-Bn  (PAK_Bn_code/: PAK_Bn_main.m, DoE_byLHS.m, Find_CP1.m, Find_CP2.m,
      Learning_func.m, nB_domain.m, Sqrt_ss.m)
저자: Jungho Kim, Junho Song — "Probability-Adaptive Kriging in n-Ball (PAK-Bⁿ) for reliability analysis",
      Structural Safety 85 (2020) 101924.
라이선스: MIT License, Copyright (c) 2025 Jungho Kim. (원본 LICENSE 전문은 저장소 참조)

원본과의 대응 (요청서 v3 §3-4 표 순서):
  index = cumprod(normpdf(Bn_samp,0,1),2)(:,end)   → cand_f = Π φ(u_i)
  Vol_m                                              → 현재 라운드 바깥 반지름 Ad_radi(k+1) 의 공 부피
  P_f (라운드 1)                                     → (Σ_{μ<0 미평가 후보} f + Σ_{g<0 추가점} f) · V / N_R(이번 라운드 공 안 후보 수)
  P_f (라운드 ≥ 2)                                   → 같은 식, 분모 = 누적 후보 수 N_samp_R_cell{k}
  초기 DoE                                           → LHS 점의 g 는 GP 학습에만. P_f 합·CP 에는 넣지 않음 (G_doe(N_iniDOE+1:end))
  Find_CP1 / Find_CP2                                → μ<0 미평가 후보 ∪ g<0 추가점 중 f 가 가장 큰 점
  penalty γ                                          → |‖u‖ − ‖CP‖| / Ad_radi(k+1). CP 없음 / CP 이동 < 0.01 이면 1
  Learning_func                                      → α = (|μ|/σ)·γ 최소점 추가. σ = √(GPML ys2) = √(fs2 + sn²)
  라운드 안 정지 (Beta_tol1)                         → 반복 2부터 |β_now − β_prev|/β_prev < 1e-4 또는 NaN
  반지름 확장 정지 (Beta_tol2)                       → 라운드 k ≥ 2: |β(이번 라운드 첫 P_f) − β(직전 라운드 최종)|/β(직전) < 1e-5 → 전체 종료
  라운드 종료                                        → GP 를 다시 예측해 그 라운드의 최종 P_f ("Estimate failure probability of the last model")
  N_call                                             → N_iniDOE + 모든 라운드의 추가 횟수 (iter_cell 합)

원본 동작을 그대로 옮긴 곳 (README "구현하면서 정한 것"에 기록):
  - Ad_radi = [0, R1:del_R:R_max] = [0, 5.0, 5.2, …, 7.0], 라운드 k 는 Ad_radi(k) ≤ ‖u‖ < Ad_radi(k+1) 껍질을 더한다.
    max_round = 10 이므로 실제로 닿는 최대 반지름은 6.8 이다 (R_max = 7.0 은 후보 정육면체의 반폭).
  - 직전 P_f = 0 이면 β = ∞ 라서 |β₂ − β₁|/β₁ = NaN → 라운드 종료 (원본 isnan 분기).
  - 반지름 확장 판정은 매 반복 계산되지만 이번 라운드의 첫 P_f 만 쓰므로 사실상 첫 반복에서만 결정된다.
원본과 다르게 한 곳:
  - CP 가 없을 때(μ<0 후보도 g<0 추가점도 없음) 원본은 Find_CP 출력이 할당되지 않아 MATLAB 오류로 멈춘다.
    여기서는 원본 else 분기의 의도대로 γ = 1 로 두고 진행한다. 직전 CP 가 없으면 "CP 이동" 비교를 하지 않는다.
  - 후보: 요청서 v3 §3-3 (논문 정의: 첫 공 안 N₁ = 5e4개). 정육면체 Halton 점을 M = ceil(N₁·(2R_max)^n / V_B(R₁)) 개
    뽑아 거른다. scipy Halton(scramble=True, seed = default_rng([시드, 7])), 앞 1000개 건너뜀. MATLAB 의
    scramble 'RR2'·'Leap',1e2 와 수열이 다르다 (scipy 에 leap 없음).
    cand_mode = "code" 이면 원본처럼 정육면체 5e4개를 거른다 (E1 참고용).
  - 초기 DoE: core.doe.lhs_pm (scipy LHS, default_rng([시드, 6])). MATLAB lhsdesign 은 maximin 5회 최적화를 한다.
  - GP: core.gp_models 의 K1 과 같은 고정 Matérn 5/2 (GPML hyp.cov = [1/2 1/2], sn = 1e-3, 평균 0). GPML 대조는 Stage 1.

Stage 12 (요청서 v6, 2026-12-07) — 대리모델만 바꾸는 옵션 opts["surrogate"]:
  "k1"      (기본) 위의 원형 그대로. 시스템 값 (ex.g_u: 직렬 min, 병렬 max) 하나에 고정 커널 GP 하나.
  "comp_k1" 성분마다 고정 K1 GP 하나 (점검용. 성분이 1개면 "k1" 과 같아야 한다)
  "ind"     성분별 독립 GP — Stage 11 의 IND (core/mogp.py, corr="diag", 제곱지수 ARD, 매 반복 학습)
  "mk"      성분별 + 성분 간 상관 학습 — Stage 11 의 MK (corr="full")
  성분별 대리모델에서 바뀌는 곳은 학습과 예측 두 곳뿐이다 (요청서 v6 §4):
    g 호출 때 성분값 (N, m) 을 모두 저장 → 성분별 모델을 DoE 전체로 학습 (DoE 가 바뀔 때마다 다시)
    → 후보마다 k* = argmin_k μ_k (직렬) / argmax_k μ_k (병렬), μ_sys = μ_{k*}, σ_sys = σ_{k*} (σ = √(잠재 분산 + 잡음분산))
    → μ_sys, σ_sys 를 원형의 μ, σ 자리에 넣는다. CP·γ·α·정지·추정식·N_call 은 원형 그대로.
  라운드 끝의 "마지막 모델로 다시 예측" 은 DoE 가 그대로면 모델을 다시 학습하지 않는다 (원형도 같은 모델이다).

Stage 14 (2026-12-08) — 시스템 값 하나에 학습 커널 GP 하나: opts["surrogate"] = "k2a" | "k2b" | "k3"
Stage 15 (2026-12-08, 요청서 v8) — "k3s" 추가 (K3 에서 PER·LIN·CON 을 뺀 수준). fit_history["ckl"] 에 탐색 후보 기록
Stage 16 (2026-12-08, 요청서 v9) — "k3a" 추가 (K3 에서 PER 만 뺀 수준. core.gp_models 의 K3aNoPER 그대로)
  AK-MCS 의 커널 수준 K2a (Matérn 5/2 iso), K2b (Matérn 5/2 ARD), K3 (CKL 합성 커널) 을 그대로 쓴다
  (core.gp_models.make_level — Stage 2·3 과 같은 클래스, 같은 재시작·잡음 하한·스케일 규칙).
  바뀌는 곳은 학습과 예측뿐이다: DoE 가 바뀔 때마다 level.fit(X, g, iteration = 추가점 수) 로 다시 학습하고
  (K3 는 추가점 0, 10, 20, … 에서 구조를 다시 찾는다), σ = √(fs2 + 잡음분산 (g 단위)) 를 원형의 σ 자리에 넣는다.
  후보·초기 LHS·CP·γ·α·정지·추정식·N_call 은 원형 그대로. "k1" 경로의 코드는 건드리지 않았다.
"""
from __future__ import annotations

import math
import time
from typing import Dict, List, Optional

import numpy as np
import torch
from scipy.special import gammaln, ndtri
from scipy.stats import qmc

from common.doe import lhs_pm
from common.examples import get_example
from common.gp_models import (DTYPE, K1_LENGTHSCALE, K1_NOISE_VAR, K1_OUTPUTSCALE, condition, make_level, matern52_iso,
                        predict)

DEFAULTS = dict(
    n_ini=None,          # None → 10 (E4 는 20, 논문 Table 6 "20 + 106")
    lhs_bound=6.0,
    R1=5.0, dR=0.2, max_round=10, max_iter=100,
    beta_tol1=1e-4, beta_tol2=1e-5, cp_tol=0.01,
    n1=50_000,           # 첫 공(R1) 안 후보 수 (논문 §4 N₁)
    cand_mode="paper",   # "paper" = 요청서 §3-3 (첫 공 안 약 5e4개), "code" = 원본처럼 정육면체 5e4개를 거름
    n_sample_code=50_000,
    halton_skip=1000,
    pred_device=None,    # None → cuda:0 (있으면)
    pred_batch=20_000,
    threads=None,
    verbose=False,
    surrogate="k1",      # Stage 12: "k1" (원형) | "comp_k1" | "ind" | "mk".  Stage 14: "k2a" | "k2b" | "k3"
)
LEARNED = {"k2a": "K2a", "k2b": "K2b", "k3": "K3", "k3s": "K3s", "k3a": "K3a", "k3b": "K3b"}   # Stage 14: 시스템 값 하나에 학습 커널 GP 하나 (AK-MCS 의 커널 수준)
N_INI = {"E4": 20}
HALTON_STREAM = 7


def ball_volume(R: float, n: int) -> float:
    """V_B(R) = π^(n/2) / Γ(n/2 + 1) · R^n (Eq. 13)."""
    return float(math.exp(0.5 * n * math.log(math.pi) - gammaln(0.5 * n + 1.0) + n * math.log(R)))


def radii(R1: float, dR: float, max_round: int) -> List[float]:
    """원본 Ad_radi = [0, R1:del_R:R_max]. 라운드 k(1부터)는 [Ad[k−1], Ad[k]) 껍질을 더한다."""
    return [0.0] + [round(R1 + dR * i, 10) for i in range(max_round + 1)]


def make_candidates(dim: int, seed: int, o: Dict) -> Dict:
    """정육면체 [−R_max, R_max]^n 의 scrambled Halton 점을 ‖u‖ < R_max 로 거른 후보 (원래 순서 유지)."""
    R_max = o["R1"] + o["dR"] * o["max_round"]
    if o["cand_mode"] == "paper":
        M = int(math.ceil(o["n1"] * (2.0 * R_max) ** dim / ball_volume(o["R1"], dim)))
    elif o["cand_mode"] == "code":
        M = int(o["n_sample_code"])
    else:
        raise ValueError(o["cand_mode"])
    h = qmc.Halton(d=dim, scramble=True, seed=np.random.default_rng([int(seed), HALTON_STREAM]))
    h.fast_forward(int(o["halton_skip"]))
    keep, chunk, done = [], 1_000_000, 0
    while done < M:
        m = min(chunk, M - done)
        u = -R_max + 2.0 * R_max * h.random(m)
        keep.append(u[np.einsum("ij,ij->i", u, u) < R_max ** 2])
        done += m
    U = np.concatenate(keep, axis=0)
    r = np.sqrt(np.einsum("ij,ij->i", U, U))
    logf = -0.5 * np.einsum("ij,ij->i", U, U) - 0.5 * dim * math.log(2.0 * math.pi)
    return {"U": U, "r": r, "f": np.exp(logf), "M": M, "R_max": R_max}


def _beta(pf: float) -> float:
    with np.errstate(divide="ignore"):
        return float(-ndtri(pf))                     # P_f = 0 → +∞ (MATLAB -norminv(0) 과 같음)


def _rel(b_now: float, b_prev: float) -> float:
    with np.errstate(invalid="ignore", divide="ignore"):
        return float(abs(b_now - b_prev) / b_prev)   # ∞−∞ → NaN, ∞/∞ → NaN (MATLAB 과 같음)


def run_pakbn(example: str, seed: int, opts: Optional[Dict] = None) -> Dict:
    o = dict(DEFAULTS)
    o.update(opts or {})
    ex = get_example(example)
    d = ex.dim
    n_ini = int(o["n_ini"] or N_INI.get(ex.code) or getattr(ex, "n_init", 10))   # Stage 13: 예제의 n_init (기존 예제 10, E4 는 N_INI 의 20)
    pdev = o["pred_device"] or ("cuda:0" if torch.cuda.is_available() else "cpu")
    if o["threads"]:
        torch.set_num_threads(int(o["threads"]))
    t_start = time.perf_counter()

    cand = make_candidates(d, seed, o)
    U_all = torch.as_tensor(cand["U"], dtype=DTYPE, device=pdev)
    r_all, f_all = cand["r"], cand["f"]
    Ad = radii(o["R1"], o["dR"], o["max_round"])

    surr = o["surrogate"]
    if surr not in ("k1", "comp_k1", "ind", "mk") + tuple(LEARNED):
        raise ValueError(f"unknown surrogate {surr!r}")
    learned = surr in LEARNED                         # Stage 14
    # Stage 17 (2026-12-09): K3b 만 0 이 아니다. 추가점이 이만큼 되기 전에는 β 정지 (라운드 안·반지름 확장) 를 판정하지 않는다
    min_add = 10 if surr == "k3b" else 0
    comp = surr in ("comp_k1", "ind", "mk")           # Stage 12
    parallel = getattr(ex, "system", "series") == "parallel"

    X_doe = lhs_pm(d, n_ini, seed, o["lhs_bound"])
    if not comp:
        G_doe = list(ex.g_u(X_doe))
        Gc_doe, mdl, m_comp = None, None, None
        if learned:
            mdl = make_level(LEARNED[surr], dim=d, seed=seed, device="cpu")
    else:                                             # 성분별 대리모델: 성분값을 모두 저장한다
        raise NotImplementedError("성분별 대리모델(surrogate='comp_k1'|'ind'|'mk')은 발표에서 다루지 않아 이 저장소에 넣지 않았다")
        Gc_doe = [row for row in ex.components_u(X_doe)]
        G_doe = [float(row.max() if parallel else row.min()) for row in Gc_doe]
        m_comp = int(Gc_doe[0].shape[0])
        if surr == "comp_k1":
            mdl = _CompModel("K1", m_comp, d, seed, "cpu", None)
        else:
            mdl = _MogpModel("diag" if surr == "ind" else "full", m_comp, d, seed, "cpu", None)
    aux = {"n_fit": -1, "rec": None, "kstar": None, "n_clamped_max": 0}
    FH = {k: [] for k in ("n_train", "hyp", "jitter", "fit_failed", "t_fit", "n_clamped")}   # 학습 1번 = 1행
    if learned:
        FH.update(structure=[], searched=[], search_failed=[], noise_var_g=[], y_scale=[], ckl=[])
    kern = matern52_iso(K1_LENGTHSCALE, K1_OUTPUTSCALE)
    for p in kern.parameters():
        p.requires_grad_(False)

    def gp_predict(idx_unev: np.ndarray):
        if learned:
            n = len(G_doe)
            refit = aux["n_fit"] != n
            if refit:                                 # DoE 가 바뀌었을 때만 다시 학습 (반복 번호 = 추가점 수)
                t0 = time.perf_counter()
                post_l, info = mdl.fit(torch.as_tensor(np.asarray(X_doe), dtype=DTYPE),
                                       torch.as_tensor(np.asarray(G_doe), dtype=DTYPE), n - n_ini)
                aux["post"], aux["rec"], aux["n_fit"] = post_l.to(pdev), info, n
                hyp = info.get("hyp") or {}
                FH["n_train"].append(n); FH["hyp"].append(hyp)
                FH["jitter"].append(float(post_l.jitter)); FH["fit_failed"].append(bool(info.get("fit_failed", False)))
                FH["t_fit"].append(time.perf_counter() - t0)
                FH["structure"].append(hyp.get("structure")); FH["searched"].append(bool(info.get("searched", False)))
                FH["search_failed"].append(bool(info.get("search_failed", False)))
                FH["noise_var_g"].append(float(post_l.noise_var_g)); FH["y_scale"].append(float(post_l.y_scale))
                ck = info.get("ckl")                  # Stage 15: 구조 탐색 기록 (후보 이름·BIC). 기록만, 계산과 무관
                FH["ckl"].append(None if ck is None else {
                    "best": ck.get("best"), "t_search": ck.get("t_search"),
                    "cands": [(c["name"], c.get("bic"), bool(c.get("failed"))) for c in ck.get("candidates", [])]})
            post_l = aux["post"]
            fmu, fs2, n_cl = predict(post_l, U_all[torch.as_tensor(idx_unev, device=pdev)], int(o["pred_batch"]))
            sig = torch.sqrt(fs2 + post_l.noise_var_g)   # σ = √ys2, 원래 g 단위 (AK-MCS 의 sigma_def = "ys2" 와 같다)
            aux["n_clamped_max"] = max(aux["n_clamped_max"], int(n_cl))
            if refit:
                FH["n_clamped"].append(int(n_cl))
            return fmu.cpu().numpy(), sig.cpu().numpy()
        if comp:
            n = len(G_doe)
            refit = aux["n_fit"] != n
            if refit:                                 # DoE 가 바뀌었을 때만 다시 학습 (반복 번호 = 추가점 수)
                t0 = time.perf_counter()
                aux["rec"] = mdl.fit(torch.as_tensor(np.asarray(X_doe), dtype=DTYPE),
                                     torch.as_tensor(np.asarray(Gc_doe), dtype=DTYPE), n - n_ini)
                aux["n_fit"] = n
                FH["n_train"].append(n); FH["hyp"].append(aux["rec"]["hyp"])
                FH["jitter"].append(float(aux["rec"]["jitter"])); FH["fit_failed"].append(bool(aux["rec"]["fit_failed"]))
                FH["t_fit"].append(time.perf_counter() - t0)
            MU, SIG, n_cl = mdl.predict(U_all[torch.as_tensor(idx_unev, device=pdev)], pdev, int(o["pred_batch"]),
                                        "ys2")
            ks = MU.argmax(dim=1) if parallel else MU.argmin(dim=1)
            mu_s = MU.gather(1, ks[:, None]).squeeze(1)
            sig_s = SIG.gather(1, ks[:, None]).squeeze(1)
            aux["kstar"] = ks.cpu().numpy()
            aux["n_clamped_max"] = max(aux["n_clamped_max"], int(n_cl))
            if refit:
                FH["n_clamped"].append(int(n_cl))
            return mu_s.cpu().numpy(), sig_s.cpu().numpy()
        post = condition(kern, K1_NOISE_VAR, torch.as_tensor(np.asarray(X_doe), dtype=DTYPE),
                         torch.as_tensor(np.asarray(G_doe), dtype=DTYPE))
        fmu, fs2, _ = predict(post.to(pdev), U_all[torch.as_tensor(idx_unev, device=pdev)], int(o["pred_batch"]))
        sig = torch.sqrt(fs2 + post.noise_var)       # σ = √ys2 (GPML gp() 둘째 출력)
        return fmu.cpu().numpy(), sig.cpu().numpy()

    added_idx: List[int] = []                         # 추가점의 후보 인덱스 (평가 순서)
    unev = np.zeros(len(r_all), dtype=bool)           # 현재 라운드까지 들어온 미평가 후보
    N_cum = 0
    pf_round_final: List[float] = []
    cp_last_round: Optional[np.ndarray] = None
    H = {k: [] for k in ("round", "R", "iter", "n_cand", "N_denom", "pf", "beta", "cp", "gamma_mode",
                         "add_idx", "u_add", "g_add", "mu_add", "sig_add", "U_add", "gamma_add", "alpha_add")}
    if comp:
        H["kstar_add"] = []                           # 고른 점의 k*
    rounds = []
    stop_reason, pf_final, k_final = None, math.nan, 0
    mu = sig = idx_cur = None

    def find_cp(mu_c, idx_c):
        """Find_CP2: μ<0 미평가 후보와 g<0 추가점 중 f 가 가장 큰 점. (CP 좌표, Σf 후보, Σf 추가점)"""
        m1 = mu_c < 0
        g_add = np.asarray(G_doe[n_ini:])
        m2 = g_add < 0
        s1 = float(f_all[idx_c[m1]].sum())
        s2 = float(f_all[np.asarray(added_idx, dtype=np.int64)[m2]].sum()) if added_idx else 0.0
        best, cp = -1.0, None
        if m1.any():
            j = int(np.argmax(f_all[idx_c[m1]]))
            best, cp = float(f_all[idx_c[m1]][j]), cand["U"][idx_c[m1][j]]
        if m2.any():
            ai = np.asarray(added_idx, dtype=np.int64)[m2]
            j = int(np.argmax(f_all[ai]))
            if f_all[ai][j] > best:                   # MATLAB max([CP_1 CP_2]): 같으면 앞(후보) 쪽
                cp = cand["U"][ai[j]]
        return cp, s1, s2

    for k in range(1, int(o["max_round"]) + 1):
        shell = (r_all >= Ad[k - 1]) & (r_all < Ad[k])
        unev |= shell
        N_R = int(shell.sum())
        N_cum += N_R
        N_den = N_R if k == 1 else N_cum
        Vol = ball_volume(Ad[k], d)
        PF: List[float] = []
        CP: List[Optional[np.ndarray]] = []
        it, t_j = 1, False
        while it <= int(o["max_iter"]):
            idx_cur = np.flatnonzero(unev)
            mu, sig = gp_predict(idx_cur)
            if k == 1 and it == 1:                    # Find_CP1 (추가점이 아직 없음)
                cp, s1, s2 = find_cp(mu, idx_cur)
            else:
                cp, s1, s2 = find_cp(mu, idx_cur)
            pf = (s1 + s2) * Vol / N_den
            # penalty γ
            if cp is None:
                gamma, gmode = np.ones_like(mu), "no_cp"
            else:
                gamma = np.abs(r_all[idx_cur] - float(np.linalg.norm(cp))) / Ad[k]
                gmode = "formula"
                prev = CP[-1] if it > 1 else (cp_last_round if k > 1 else None)
                if prev is not None and float(np.linalg.norm(cp - prev)) < o["cp_tol"]:
                    gamma, gmode = np.ones_like(mu), "cp_static"
            PF.append(pf)
            CP.append(cp)
            H["round"].append(k); H["R"].append(Ad[k]); H["iter"].append(it); H["n_cand"].append(len(idx_cur))
            H["N_denom"].append(N_den); H["pf"].append(pf); H["beta"].append(_beta(pf))
            H["cp"].append(None if cp is None else cp.copy()); H["gamma_mode"].append(gmode)
            # 반지름 확장 판정 (라운드 k ≥ 2)
            can_stop = len(added_idx) >= min_add      # min_add = 0 이면 항상 True (예전과 같다)
            if k > 1 and can_stop and _rel(_beta(PF[0]), _beta(pf_round_final[-1])) < o["beta_tol2"]:
                t_j = True
                break
            # 라운드 안 정지 (반복 2부터)
            if it > 1 and can_stop:
                v = _rel(_beta(PF[-1]), _beta(PF[-2]))
                if v < o["beta_tol1"] or math.isnan(v):
                    break
            # 학습함수
            with np.errstate(divide="ignore", invalid="ignore"):
                U = np.abs(mu) / sig
                alpha = U * gamma
            alpha = np.where(np.isnan(alpha), np.inf, alpha)
            i_min = int(np.argmin(alpha))
            ci = int(idx_cur[i_min])
            if not comp:
                g_new = float(ex.g_u(cand["U"][ci:ci + 1])[0])          # +1 g 호출
            else:
                c_new = ex.components_u(cand["U"][ci:ci + 1])[0]        # +1 g 호출 (성분 m 개가 한 번에 나온다)
                g_new = float(c_new.max() if parallel else c_new.min())
                Gc_doe.append(c_new)
                H["kstar_add"].append(int(aux["kstar"][i_min]))
            for key, val in (("add_idx", ci), ("u_add", cand["U"][ci].copy()), ("g_add", g_new),
                             ("mu_add", float(mu[i_min])), ("sig_add", float(sig[i_min])), ("U_add", float(U[i_min])),
                             ("gamma_add", float(gamma[i_min])), ("alpha_add", float(alpha[i_min]))):
                H[key].append(val)
            X_doe = np.vstack([X_doe, cand["U"][ci:ci + 1]])
            G_doe.append(g_new)
            added_idx.append(ci)
            unev[ci] = False
            it += 1
        n_add = it - 1
        if t_j:
            stop_reason, pf_final, k_final = "radius_converged", PF[0], k
            rounds.append(dict(round=k, R=Ad[k], n_add=n_add, N_R=N_R, N_cum=N_cum, pf_first=PF[0],
                               pf_final=None, stopped_by="beta_tol2"))
            break
        # 라운드 끝: 마지막 모델로 다시 예측해 이 라운드의 최종 P_f
        idx_cur = np.flatnonzero(unev)
        mu, sig = gp_predict(idx_cur)
        cp, s1, s2 = find_cp(mu, idx_cur)
        pf_last = (s1 + s2) * Vol / N_den
        pf_round_final.append(pf_last)
        cp_last_round = cp
        rounds.append(dict(round=k, R=Ad[k], n_add=n_add, N_R=N_R, N_cum=N_cum, pf_first=PF[0],
                           pf_final=pf_last, stopped_by="beta_tol1" if n_add < o["max_iter"] else "max_iter"))
        if comp or learned:
            rounds[-1]["hyp"] = aux["rec"]["hyp"]     # 이 라운드 마지막 모델의 하이퍼파라미터 (성분별 / 학습 커널)
        k_final = k
        if o["verbose"]:
            print(f"  [PAK {ex.code} s{seed}] round {k} R={Ad[k]:.1f} add={n_add} Pf={pf_last:.4e} "
                  f"N_call={n_ini + len(added_idx)}", flush=True)
    else:
        stop_reason, pf_final = "max_round", pf_round_final[-1]

    t_total = time.perf_counter() - t_start
    mu_full = np.full(len(r_all), np.nan, dtype=np.float32)
    sig_full = np.full(len(r_all), np.nan, dtype=np.float32)
    mu_full[idx_cur] = mu
    sig_full[idx_cur] = sig
    extra = {"surrogate": surr, "system": getattr(ex, "system", "series")}
    if learned:
        extra.update(kernel_level=LEARNED[surr], fit_history=FH, n_fit=len(FH["n_train"]),
                     n_fit_failed=int(np.sum(FH["fit_failed"])), max_jitter=float(np.max(FH["jitter"])),
                     n_clamped_max=int(aux["n_clamped_max"]), t_fit_sum=float(np.sum(FH["t_fit"])),
                     final_hyp=FH["hyp"][-1], final_noise_var_g=FH["noise_var_g"][-1])
    if comp:
        ks_full = np.full(len(r_all), 255, dtype=np.uint8)
        ks_full[idx_cur] = aux["kstar"]
        extra.update(n_comp=m_comp, G_comp_train=np.asarray(Gc_doe), final_kstar=ks_full, fit_history=FH,
                     n_fit=len(FH["n_train"]), n_fit_failed=int(np.sum(FH["fit_failed"])),
                     max_jitter=float(np.max(FH["jitter"])), n_clamped_max=int(aux["n_clamped_max"]),
                     t_fit_sum=float(np.sum(FH["t_fit"])))
        if surr in ("ind", "mk"):
            hyp = FH["hyp"][-1]
            extra["mogp_final"] = {k: np.asarray(hyp[k]) for k in ("L", "C", "R", "lengthscale", "y_scale")}
            extra["mogp_final"]["noise_var"] = float(hyp["noise_var"])
    return {
        **extra,
        "method": "PAK-Bn", "example": ex.code, "seed": int(seed), "opts": dict(o), "dim": d,
        "n_ini": n_ini, "n_call": n_ini + len(added_idx), "n_added": len(added_idx),
        "n_round": k_final, "R_final": Ad[k_final], "stop_reason": stop_reason,
        "pf_hat": float(pf_final), "beta_hat": _beta(pf_final),
        "rounds": rounds, "history": H,
        "X_train_u": np.asarray(X_doe), "G_train": np.asarray(G_doe), "X_init_u": np.asarray(X_doe[:n_ini]),
        "added_idx": np.asarray(added_idx, dtype=np.int64),
        "cand_info": {"mode": o["cand_mode"], "M": cand["M"], "R_max": cand["R_max"], "n_cand_total": len(r_all),
                      "halton_seed": [int(seed), HALTON_STREAM], "halton_skip": int(o["halton_skip"])},
        "final_mu": mu_full, "final_sigma": sig_full,        # 마지막 예측의 미평가 후보 (나머지 NaN)
        "t_total": t_total,
    }


def pf_true_g(example: str, seed: int, R_final: float, opts: Optional[Dict] = None) -> float:
    """같은 후보 (같은 시드의 Halton 수열, ‖u‖ < R_final) 에서 GP 대신 진짜 g 의 부호로 계산한 n-ball 추정값.

    "후보 대비" 오차 = P̂_f / 이 값 − 1 (GP 오분류만의 오차). scripts/stage7_analysis.py 의 계산과 같은 식이다.
    진단용이라 N_call 에 넣지 않는다.
    """
    o = dict(DEFAULTS)
    o.update(opts or {})
    ex = get_example(example)
    c = make_candidates(ex.dim, seed, o)
    m = c["r"] < R_final
    g = ex.g_u(c["U"][m])
    return float(c["f"][m][g < 0].sum()) * ball_volume(R_final, ex.dim) / int(m.sum())
