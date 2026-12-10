"""결과 저장·불러오기. 반복별 상세는 .pkl, 요약은 .csv."""
from __future__ import annotations

import os
import pickle
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
REF_CSV = RESULTS / "reference" / "reference_pf.csv"


def run_path(stage: str, example: str, kernel: str, seed: int) -> Path:
    return RESULTS / stage / example / kernel / f"seed{int(seed):02d}.pkl"


def save_run(res: Dict, path: Path) -> None:
    """임시 파일에 쓴 뒤 이름을 바꾼다 — 병렬로 도는 다른 프로세스가 반쯤 쓰인 pkl 을 읽지 않게."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "wb") as f:
        pickle.dump(res, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def load_run(path: Path) -> Dict:
    with open(path, "rb") as f:
        return pickle.load(f)


def load_reference() -> Dict[str, float]:
    if not REF_CSV.exists():
        return {}
    df = pd.read_csv(REF_CSV)
    return dict(zip(df["example"], df["pf_ref"]))


def summary_row(res: Dict, pf_ref: Optional[float] = None) -> Dict:
    row = {
        "example": res["example"], "kernel": res["kernel"], "seed": res["seed"],
        "n_call": res["n_call"], "n_added": res["n_added"], "stop_reason": res["stop_reason"],
        "hit_cap": res["hit_cap"], "pf_hat": res["pf_hat"], "cov_pf": res["cov_pf"],
        "U_min_final": res["U_min_final"], "pf_pool_true": res["pf_pool_true"],
        "n_pool": res["n_pool"], "t_total_s": res["t_total"], "t_fit_s": res["t_fit_sum"],
        "t_pred_s": res["t_pred_sum"], "max_jitter": float(np.max(res["history"]["jitter"])),
        "n_clamped_max": int(np.max(res["history"]["n_clamped"])),
    }
    if "init" in res:                              # Stage 6: 초기 DoE 방식 (기본 무작위 실행에는 열이 없다)
        row["init"] = res["init"]
    if "select" in res:                            # Stage 8: 선택·정지 옵션 (기본 실행에는 열이 없다)
        row.update(select=res["select"], verify=res["verify"], n_sf=res["n_sf"], n_vs_rounds=res["n_vs_rounds"],
                   n_vs_fail=res["n_vs_fail"], n_vs_calls=res["n_vs_calls"])
    if float(res.get("opts", {}).get("u_stop", 2.0)) != 2.0:
        row["u_stop"] = float(res["opts"]["u_stop"])
    # Stage 2 부터 기록하는 열 (Stage 1 pkl 에는 없음)
    h = res["history"]
    if "fit_failed" in h:
        row["n_fit_failed"] = int(np.sum(h["fit_failed"]))
        nv, sc = np.asarray(h["noise_var"]), np.asarray(h["y_scale"])
        if nv.ndim == 2:                           # Stage 10·11 성분별 모델: (반복, 성분) → 성분 중 최댓값
            row["model"] = res.get("model")
            row["n_comp"] = res.get("n_comp")
            row["U_all_min_final"] = res.get("U_all_min_final")
            row["noise_var_final"] = float(np.max(nv[-1]))
            row["noise_rel_final"] = float(np.max(nv[-1] / sc[-1] ** 2))
        else:
            row["noise_var_final"] = float(nv[-1])
            row["noise_rel_final"] = float(nv[-1] / sc[-1] ** 2)   # 스케일 공간 잡음분산 (하한 1e-6)
        hyp = h["hyp"][-1] or {}
        if "lengthscale" in hyp:
            # K1 은 스칼라, K2a 는 길이 1 리스트, K2b 는 d 리스트
            row["lengthscale_final"] = ";".join(f"{v:.4g}" for v in np.ravel(hyp["lengthscale"]))   # mogp 는 (성분, 차원) → 성분 순서로 편다
        if "outputscale_g" in hyp:
            row["outputscale_g_final"] = hyp["outputscale_g"]
        if "structure" in hyp:                     # K3 (Stage 3)
            fi = h["fit_info"]
            seq = [f["ckl"]["best"] for f in fi if f.get("searched") and f.get("ckl", {}).get("best")]
            row["structure_final"] = hyp["structure"]
            row["n_search"] = int(sum(1 for f in fi if f.get("searched")))
            row["n_search_failed"] = int(sum(1 for f in fi if f.get("search_failed")))
            row["structure_path"] = " > ".join(x for i, x in enumerate(seq) if i == 0 or x != seq[i - 1])
            row["t_search_s"] = float(sum(f["ckl"]["t_search"] for f in fi if "ckl" in f))
    if pf_ref:
        row["pf_ref"] = pf_ref
        row["rel_err_ref"] = (res["pf_hat"] - pf_ref) / pf_ref
    # 풀 자체의 MCS 값 대비 오차 = 대리모델 오분류만의 오차 (풀 표본오차 제외)
    if res["pf_pool_true"] > 0:
        row["rel_err_pool"] = (res["pf_hat"] - res["pf_pool_true"]) / res["pf_pool_true"]
    return row
