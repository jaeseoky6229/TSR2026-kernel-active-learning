"""AK-MCS (Echard et al. 2011) — CM14_Active_learning_MCS.m 을 Python 으로 옮긴 것.

알고리즘 (CM14 와 동일):
  1. u 공간 MC 풀 N_mc 개를 뽑고, 무작위 순열의 앞 n_init 개를 초기 DoE 로 쓴다 (나머지가 후보)
  2. GP 를 맞추고 후보 전체에서 μ, σ 를 예측
  3. P̂_f = (후보 중 μ<0 개수 + 훈련점 중 g<0 개수) / N_mc
  4. U = |μ|/σ. min U ≥ 2 면 정지, 아니면 argmin U 에서 진짜 g 를 계산해 DoE 에 추가하고 2 로

CM14 와 다른 점 (README 에 기록):
  - 상한(max_add)에 걸렸을 때: CM14 는 마지막 추가점을 넣은 뒤 다시 예측하지 않고 끝낸다.
    여기서는 max_add 개를 모두 넣은 모델로 한 번 더 예측해 최종 P̂_f 를 낸다 (g 호출 수는 같음).
  - 후보 집합을 행 삭제 대신 불리언 마스크로 관리한다 (결과는 같다).
"""
from __future__ import annotations

import time
from typing import Dict, Optional, Union

import numpy as np
import torch

from common.doe import lhs_pm
from common.examples import Example, get_example
from common.flow import default_vs_m, sf_picks, shell_radius
from common.gp_models import DTYPE, make_level, predict

DEFAULT_OPTS = dict(
    n_init=10,          # 초기 DoE (CM14). opts 에 n_init 를 주지 않으면 예제의 n_init (기본 10, Stage 13 의 Q4a·Q4b 12, Q12a 48)
    u_stop=2.0,         # 정지 기준 min U ≥ 2
    max_add=None,       # None → 예제 기본값 (200, E4 는 500)
    n_pool=None,        # None → 예제 기본값 (2e5, E2b·E4 는 1e6)
    pred_batch=20_000,  # 예측 배치 크기
    sigma_def="ys2",    # U 의 σ: "ys2" = sqrt(fs2 + sn2) (CM14/GPML gp() 첫 두 출력), "fs2" = sqrt(fs2)
    device="cpu",       # GP 적합(하이퍼파라미터 최적화·Cholesky) 장치
    pred_device=None,   # 후보 풀 예측 장치. None → device 와 같음. "cuda" 면 예측만 GPU 에서
    threads=None,       # torch.set_num_threads
    save_final_pred=True,
    init="random",      # 초기 DoE: "random" = 풀에서 무작위 n_init 개 (CM14, 기본). "lhs6" = ±6 LHS (요청서 v3 Stage 6)
    # --- Stage 8 (기본값이면 CM14 와 똑같이 돈다) ---
    select="U",         # "U" = argmin U (기본). "U+SF" = sf_every 번째 추가마다 argmin U 대신 공간 채움 점 (core/flow.py)
    sf_every=5,
    verify=None,        # None (기본) | "VS" = 검증 정지: U ≥ u_stop 이 되면 공간 채움 점 vs_m 개의 g 를 계산해 예측 부호를 확인.
                        #   하나라도 틀리면 그 점들을 훈련에 넣고 계속, 모두 맞으면 정지. 검증 점의 g 호출도 N_call 에 센다
    vs_m=None,          # None → max(4, d)
    verbose=False,
    print_every=20,
    level_kwargs=None,
)


def make_pool(example: Example, seed: int, n_pool: int, n_init: int):
    """MC 풀과 초기 DoE 인덱스. (example, seed) 만으로 정해지므로 커널 수준끼리 같은 풀·초기점을 쓴다."""
    rng = np.random.default_rng(seed)
    u = rng.standard_normal((n_pool, example.dim))
    perm = rng.permutation(n_pool)
    return u, perm[:n_init].copy()


def run_akmcs(example: Union[str, Example], kernel_level: str, seed: int,
              opts: Optional[Dict] = None) -> Dict:
    if (opts or {}).get("model", "min") != "min":
        # Stage 10·11: 성분별 대리모델 (core/akmcs_comp.py). 기본 "min" 이면 아래 코드가 예전과 똑같이 돈다
        raise NotImplementedError("성분별 대리모델(model='comp'|'mogp')은 발표에서 다루지 않아 이 저장소에 넣지 않았다")
    o = dict(DEFAULT_OPTS)
    o.update(opts or {})
    ex = get_example(example) if isinstance(example, str) else example
    n_pool = int(o["n_pool"] or ex.n_pool)
    max_add = int(o["max_add"] if o["max_add"] is not None else ex.max_add)
    n_init = int(opts["n_init"]) if (opts or {}).get("n_init") is not None else int(getattr(ex, "n_init", 10))
    o["n_init"] = n_init                 # Stage 13: opts 에 없으면 예제 값 (기존 예제는 10 — 예전과 같다)
    if o["threads"]:
        torch.set_num_threads(int(o["threads"]))
    dev = o["device"]
    pdev = o["pred_device"] or dev

    t_start = time.perf_counter()
    u_pool, init_idx = make_pool(ex, seed, n_pool, n_init)

    # 진단용 (알고리즘은 쓰지 않음): 이 풀 자체의 MCS 추정값. AK-MCS 가 도달할 수 있는 최선.
    g_pool_true = ex.g_u(u_pool)
    pf_pool_true = float((g_pool_true < 0).sum()) / n_pool

    level = make_level(kernel_level, dim=ex.dim, seed=seed, device=dev, **(o["level_kwargs"] or {}))
    min_add_before_stop = int(getattr(level, "min_add_before_stop", 0))

    # 초기 DoE — 진짜 g 계산
    init_mode = o.get("init", "random")
    if init_mode == "random":
        train_idx = list(int(i) for i in init_idx)
        G = list(ex.g_u(u_pool[init_idx]))
        cand_mask = np.ones(n_pool, dtype=bool)
        cand_mask[init_idx] = False
        X_init = None
    elif init_mode == "lhs6":
        # 요청서 v3 Stage 6: 초기점은 풀 밖의 ±6 LHS. 풀 N 개 전체가 후보이고, train_idx 에는 추가점(풀 인덱스)만 쌓인다.
        # P̂_f 분자에는 추가점의 g<0 만 넣는다 (LHS 점은 f_X 표본이 아니므로).
        X_init = lhs_pm(ex.dim, n_init, seed)
        train_idx = []
        G = list(ex.g_u(X_init))
        cand_mask = np.ones(n_pool, dtype=bool)
    else:
        raise ValueError(f"unknown init {init_mode!r}")
    n_call = n_init

    U_pool_t = torch.as_tensor(u_pool, dtype=DTYPE, device=dev)
    U_pool_p = U_pool_t if pdev == dev else torch.as_tensor(u_pool, dtype=DTYPE, device=pdev)
    X_init_t = None if X_init is None else torch.as_tensor(X_init, dtype=DTYPE, device=dev)

    H = {k: [] for k in ("n_train", "pf_hat", "cov_pf", "U_min", "idx_next", "u_next", "mu_next",
                         "sigma_next", "g_next", "n_mu_neg", "n_g_neg_train", "t_fit", "t_pred",
                         "n_clamped", "jitter", "noise_var", "y_scale", "fit_failed", "hyp", "fit_info")}
    sf_on = o["select"] == "U+SF"
    vs_on = o["verify"] == "VS"
    if o["select"] not in ("U", "U+SF") or o["verify"] not in (None, "VS"):
        raise ValueError(f"unknown select/verify: {o['select']!r}, {o['verify']!r}")
    flow_on = sf_on or vs_on
    if flow_on:                                      # 기본 실행에는 없는 기록
        H["pick"] = []
        norm_pool = np.linalg.norm(u_pool, axis=1)
        vs_m = default_vs_m(ex.dim, o["vs_m"])
    vs_log = []
    n_sf = 0
    stop_reason = None
    n_added = 0
    while True:
        X = U_pool_t[train_idx]
        if X_init_t is not None:                     # lhs6: LHS 초기점 + 추가점 순서
            X = torch.cat([X_init_t, X], dim=0)
        y = torch.as_tensor(np.asarray(G), dtype=DTYPE, device=dev)

        t0 = time.perf_counter()
        post, info = level.fit(X, y, iteration=n_added)
        t1 = time.perf_counter()

        cand_idx = np.flatnonzero(cand_mask)
        cand_t = torch.as_tensor(cand_idx, device=pdev)
        fmu, fs2, n_cl = predict(post.to(pdev), U_pool_p[cand_t], batch_size=int(o["pred_batch"]))
        s2 = fs2 + post.noise_var_g if o["sigma_def"] == "ys2" else fs2   # 원래 g 단위 (K1 은 noise_var 그대로)
        sig = torch.sqrt(s2)
        t2 = time.perf_counter()

        mu_np = fmu.cpu().numpy()
        sig_np = sig.cpu().numpy()
        n_mu_neg = int((mu_np < 0).sum())
        if X_init is None:
            n_g_neg = int((np.asarray(G) < 0).sum())
        else:                                        # lhs6: LHS 초기점은 P̂_f 분자에서 뺀다
            n_g_neg = int((np.asarray(G[n_init:]) < 0).sum())
        pf = (n_mu_neg + n_g_neg) / n_pool
        cov = float(np.sqrt((1 - pf) / (pf * n_pool))) if pf > 0 else float("inf")

        with np.errstate(divide="ignore", invalid="ignore"):
            U = np.abs(mu_np) / sig_np
        U = np.where(np.isnan(U), np.inf, U)
        j = int(np.argmin(U))
        U_min = float(U[j])
        pidx = int(cand_idx[j])
        u_ok = U_min >= o["u_stop"] and n_added >= min_add_before_stop
        pick = "U"
        if sf_on and not u_ok and n_added < max_add and (n_added + 1) % int(o["sf_every"]) == 0:
            # U+SF: 이번 추가는 σ 와 무관한 공간 채움 점 (대상이 없으면 argmin U 그대로)
            sidx = sf_picks(U_pool_p, norm_pool, cand_idx, mu_np, pf, X, 1)
            if sidx.size:
                pidx = int(sidx[0])
                j = int(np.searchsorted(cand_idx, pidx))
                pick = "SF"

        H["n_train"].append(len(G)); H["pf_hat"].append(pf); H["cov_pf"].append(cov)   # random 이면 len(G) == len(train_idx)
        H["U_min"].append(U_min); H["idx_next"].append(pidx); H["u_next"].append(u_pool[pidx].copy())
        H["mu_next"].append(float(mu_np[j])); H["sigma_next"].append(float(sig_np[j]))
        H["n_mu_neg"].append(n_mu_neg); H["n_g_neg_train"].append(n_g_neg)
        H["t_fit"].append(t1 - t0); H["t_pred"].append(t2 - t1)
        H["n_clamped"].append(n_cl); H["jitter"].append(float(post.jitter))
        H["noise_var"].append(post.noise_var_g); H["y_scale"].append(post.y_scale)   # 잡음분산: 원래 g 단위 (Q1)
        H["fit_failed"].append(bool(info.get("fit_failed", False)))
        H["hyp"].append(info.get("hyp")); H["fit_info"].append({k: v for k, v in info.items() if k != "hyp"})

        if o["verbose"] and (n_added % int(o["print_every"]) == 0 or info.get("searched")):
            struct = (info.get("hyp") or {}).get("structure")
            print(f"  [{ex.code}/{kernel_level}/s{seed}] add={n_added:4d} n={len(G):4d} "
                  f"Pf={pf:.4e} Umin={U_min:.3f} fit={t1 - t0:.2f}s pred={t2 - t1:.2f}s"
                  + (f"  {struct}" if struct else ""), flush=True)

        # K3b 만 0 이 아니다: 그만큼 추가하기 전에는 U ≥ 2 여도 계속 (다른 수준은 CM14 와 같은 정지 규칙)
        if u_ok and vs_on and n_added < max_add:
            # 검증 정지: 예측상 안전한 껍질 안에서 훈련점과 가장 먼 점 vs_m 개의 진짜 g 를 본다 (+vs_m g 호출)
            vidx = sf_picks(U_pool_p, norm_pool, cand_idx, mu_np, pf, X, vs_m)
            vpos = np.searchsorted(cand_idx, vidx)
            g_v = ex.g_u(u_pool[vidx]) if vidx.size else np.zeros(0)
            n_call += int(vidx.size)
            wrong = (g_v < 0) != (mu_np[vpos] < 0)
            vs_log.append(dict(iter=len(H["n_train"]) - 1, n_added=n_added, n_train=len(G), U_min=U_min, pf_hat=pf,
                               R=shell_radius(pf), idx=vidx.copy(), u=u_pool[vidx].copy(), g=np.asarray(g_v).copy(),
                               mu=mu_np[vpos].copy(), sigma=sig_np[vpos].copy(), n_wrong=int(wrong.sum())))
            if wrong.any():
                # 틀린 것이 있으면 검증 점을 모두 훈련에 넣고 학습을 계속한다. K3 는 다음 적합에서 구조를 다시 찾는다
                H["g_next"].append(np.nan)
                H["pick"].append("VS")
                train_idx.extend(int(i) for i in vidx)
                G.extend(float(v) for v in g_v)
                cand_mask[vidx] = False
                n_added += int(vidx.size)
                if hasattr(level, "_force_search"):
                    level._force_search = True
                continue
            stop_reason = "VS_pass"
            H["g_next"].append(np.nan)
            H["pick"].append("stop")
            break
        if u_ok and not vs_on:
            stop_reason = "U_min>=stop"
            H["g_next"].append(np.nan)
            if flow_on:
                H["pick"].append("stop")
            break
        if n_added >= max_add:
            stop_reason = "max_add"
            H["g_next"].append(np.nan)
            if flow_on:
                H["pick"].append("stop")
            break
        if flow_on:
            H["pick"].append(pick)
            n_sf += pick == "SF"

        g_new = float(ex.g_u(u_pool[pidx:pidx + 1])[0])          # +1 g 호출
        H["g_next"].append(g_new)
        n_call += 1
        train_idx.append(pidx)
        G.append(g_new)
        cand_mask[pidx] = False
        n_added += 1

    t_total = time.perf_counter() - t_start

    res = {
        "example": ex.code, "kernel": kernel_level, "seed": int(seed),
        "opts": {k: v for k, v in o.items()}, "n_pool": n_pool, "max_add": max_add, "n_init": n_init,
        "dim": ex.dim,
        "stop_reason": stop_reason, "hit_cap": stop_reason == "max_add",
        "min_add_before_stop": min_add_before_stop,
        "n_added": n_added, "n_call": n_call,
        "pf_hat": H["pf_hat"][-1], "cov_pf": H["cov_pf"][-1], "U_min_final": H["U_min"][-1],
        "pf_pool_true": pf_pool_true,
        "train_idx": np.asarray(train_idx, dtype=np.int64),
        "X_train_u": u_pool[train_idx].copy(), "G_train": np.asarray(G),
        "history": {k: (np.asarray(v) if k not in ("hyp", "fit_info", "u_next") else v)
                    for k, v in H.items()},
        "t_total": t_total, "t_fit_sum": float(np.sum(H["t_fit"])), "t_pred_sum": float(np.sum(H["t_pred"])),
        "torch_threads": torch.get_num_threads(), "device": dev, "pred_device": pdev,
    }
    res["history"]["u_next"] = np.asarray(H["u_next"])
    if X_init is not None:
        # lhs6: train_idx 는 추가점의 풀 인덱스만. X_train_u·G_train 은 LHS 초기점 → 추가점 순서 (사후분포 재구성용)
        res["init"] = init_mode
        res["X_init_u"] = X_init.copy()
        res["X_train_u"] = np.vstack([X_init, u_pool[train_idx]]) if train_idx else X_init.copy()
    if flow_on:
        res["select"] = o["select"]
        res["verify"] = o["verify"] or "none"
        res["n_sf"] = int(n_sf)
        res["vs_log"] = vs_log
        res["n_vs_rounds"] = len(vs_log)
        res["n_vs_fail"] = int(sum(v["n_wrong"] > 0 for v in vs_log))
        res["n_vs_calls"] = int(sum(v["idx"].size for v in vs_log))
    if o["save_final_pred"]:
        # 정지 시점 예측 (후보만; 훈련점 자리는 NaN). Stage 4 보정 분석용
        mu_full = np.full(n_pool, np.nan, dtype=np.float32)
        sig_full = np.full(n_pool, np.nan, dtype=np.float32)
        mu_full[cand_idx] = mu_np
        sig_full[cand_idx] = sig_np
        res["final_mu"] = mu_full
        res["final_sigma"] = sig_full
        res["final_noise_var"] = float(post.noise_var_g)
    return res
