"""PAK-Bⁿ 일괄 실행: 예제 × 시드, 커널 수준 하나씩. 이미 있는 결과는 건너뛴다 (--overwrite 로 다시).

    python run_batch.py --stage pakbn_rerun --surrogate k1  --examples E1,E2a,E2b,E3,E4 --seeds 0-9
    (커널 수준마다 --surrogate k1 | k2a | k2b | k3s. 발표의 K3 = k3s)

출력: results/<stage>/<예제>/<PAK|PAK-K2a|PAK-K2b|PAK-K3s>/seedXX.pkl, 요약 results/<stage>/<stage>_summary.csv
실행마다 같은 n-ball 후보에서 진짜 g 로 계산한 값 (pf_trueg) 과 그 대비 오차 (rel_err_cand) 를 pkl 에 넣는다.
--stage 를 주지 않으면 원형 (k1) 만 results/stage7_pakbn/ 에 저장한다.
--cand code (원 코드처럼 정육면체 5e4개를 거른 후보) 와 다른 --surrogate 값은 발표에서 쓰지 않은 선택지다.
"""
import argparse
import os
import pickle
import time

import _path  # noqa: F401  (저장소 루트를 import 경로에 넣는다)
import pandas as pd

from common.examples import get_example
from common.io import RESULTS, load_reference
from pakbn import pf_true_g, run_pakbn

OUT = RESULTS / "stage7_pakbn"
SURR_NAME = {"k1": "PAK", "ind": "PAK-IND", "mk": "PAK-MK", "comp_k1": "PAK-COMPK1",
             "k2a": "PAK-K2a", "k2b": "PAK-K2b", "k3": "PAK-K3", "k3s": "PAK-K3s", "k3a": "PAK-K3a", "k3b": "PAK-K3b"}   # Stage 14: 시스템 값 하나에 학습 커널


def summarize_stage(stage, name=None):
    """Stage 12 요약: results/<stage>/<예제>/<방법>/seedXX.pkl → <stage>_summary.csv"""
    out = RESULTS / stage
    rows = []
    for p in sorted(out.glob("*/*/seed*.pkl")):
        if p.parts[-3].startswith("_") or p.parent.name not in SURR_NAME.values():
            continue                                  # PAK 계열 실행만 (같은 폴더의 AK-IND 선택 실험은 뺀다)
        r = pickle.load(open(p, "rb"))
        rows.append(dict(example=r["example"], method=p.parent.name, surrogate=r["surrogate"], seed=r["seed"],
                         n_ini=r["n_ini"], n_call=r["n_call"], n_round=r["n_round"], R_final=r["R_final"],
                         stop_reason=r["stop_reason"], pf_hat=r["pf_hat"], pf_trueg=r.get("pf_trueg"),
                         rel_err_cand=r.get("rel_err_cand"), beta_hat=r["beta_hat"], t_total_s=r["t_total"],
                         n_fit_failed=r.get("n_fit_failed"), max_jitter=r.get("max_jitter"),
                         n_clamped_max=r.get("n_clamped_max"), n_cand_total=r["cand_info"]["n_cand_total"]))
    if not rows:
        return None
    df = pd.DataFrame(rows).sort_values(["example", "method", "seed"])
    name = name or f"{stage}_summary.csv"                # Stage 13: --summary-name (같은 폴더의 run_batch 요약과 이름이 겹치지 않게)
    tmp = out / f"{name}.tmp{os.getpid()}"
    df.to_csv(tmp, index=False)
    for _ in range(10):
        try:
            os.replace(tmp, out / name)
            break
        except PermissionError:
            time.sleep(1.0)
    return df


def parse_seeds(s):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def save(res, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "wb") as f:
        pickle.dump(res, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def summarize(cand):
    ref = load_reference()
    sub = "*" if cand == "paper" else "*_codecand"
    rows = []
    for p in sorted(OUT.glob(f"{sub}/seed*.pkl")):
        if cand == "paper" and p.parent.name.endswith("_codecand"):
            continue
        r = pickle.load(open(p, "rb"))
        pf_ref = ref.get(r["example"])
        rows.append(dict(example=r["example"], seed=r["seed"], n_ini=r["n_ini"], n_call=r["n_call"],
                         n_round=r["n_round"], R_final=r["R_final"], stop_reason=r["stop_reason"],
                         pf_hat=r["pf_hat"], pf_ref=pf_ref,
                         rel_err_ref=(r["pf_hat"] - pf_ref) / pf_ref if pf_ref else float("nan"),
                         beta_hat=r["beta_hat"], t_total_s=r["t_total"], cand_mode=r["cand_info"]["mode"],
                         n_cand_total=r["cand_info"]["n_cand_total"]))
    if not rows:
        return None
    df = pd.DataFrame(rows).sort_values(["example", "seed"])
    name = "stage7_summary.csv" if cand == "paper" else "stage7_codecand_summary.csv"
    tmp = OUT / f"{name}.tmp{os.getpid()}"
    df.to_csv(tmp, index=False)
    for _ in range(10):
        try:
            os.replace(tmp, OUT / name)
            break
        except PermissionError:
            time.sleep(1.0)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--examples", default="E1,E2a,E2b,E3,E4")
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--cand", default="paper", choices=["paper", "code"])
    ap.add_argument("--pred-device", default=None)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--surrogate", default="k1", choices=["k1", "comp_k1", "ind", "mk", "k2a", "k2b", "k3", "k3s", "k3a", "k3b"],
                    help="Stage 12: 대리모델 (기본 k1 = 원형). Stage 14: k2a | k2b | k3 = 시스템 값 하나에 학습 커널")
    ap.add_argument("--summary-name", default=None, help="요약 csv 이름 (기본 <stage>_summary.csv)")
    ap.add_argument("--stage", default="stage7_pakbn", help="출력 폴더 이름 (기본 stage7_pakbn = 예전 동작)")
    a = ap.parse_args()
    if a.stage != "stage7_pakbn" or a.surrogate != "k1":
        return main_stage(a)
    for ex in a.examples.split(","):
        for s in parse_seeds(a.seeds):
            sub = ex if a.cand == "paper" else f"{ex}_codecand"
            path = OUT / sub / f"seed{s:02d}.pkl"
            if path.exists() and not a.overwrite:
                print(f"skip {sub}/seed{s:02d} (exists)")
                continue
            r = run_pakbn(ex, s, {"cand_mode": a.cand, "pred_device": a.pred_device, "threads": a.threads,
                                  "verbose": a.verbose})
            save(r, path)
            print(f"{ex:4s} seed{s:02d} [{a.cand}] N_call={r['n_call']:4d} rounds={r['n_round']:2d} R={r['R_final']:.1f} "
                  f"stop={r['stop_reason']:16s} Pf={r['pf_hat']:.4e} cand={r['cand_info']['n_cand_total']} "
                  f"{r['t_total']:6.1f}s", flush=True)
    df = summarize(a.cand)
    if df is not None:
        print(f"summary: {len(df)} runs")


def main_stage(a):
    if a.stage == "stage7_pakbn":
        raise SystemExit("--surrogate 를 k1 이 아닌 값으로 줄 때는 --stage 도 준다 (stage7_pakbn 에는 쓰지 않는다)")
    if a.cand != "paper":
        raise SystemExit("Stage 12 는 --cand paper 만 쓴다")
    name = SURR_NAME[a.surrogate]
    for ex in a.examples.split(","):
        for s in parse_seeds(a.seeds):
            path = RESULTS / a.stage / ex / name / f"seed{s:02d}.pkl"
            if path.exists() and not a.overwrite:
                print(f"skip {ex}/{name}/seed{s:02d} (exists)")
                continue
            r = run_pakbn(ex, s, {"cand_mode": a.cand, "pred_device": a.pred_device, "threads": a.threads,
                                  "verbose": a.verbose, "surrogate": a.surrogate})
            r["pf_trueg"] = pf_true_g(ex, s, r["R_final"], r["opts"])          # 진단용 (N_call 에 넣지 않음)
            r["rel_err_cand"] = r["pf_hat"] / r["pf_trueg"] - 1 if r["pf_trueg"] > 0 else float("nan")
            if "G_comp_train" not in r:                                         # 원형: 성분값은 기록용으로만
                r["G_comp_train"] = get_example(ex).components_u(r["X_train_u"])
                r["n_comp"] = int(r["G_comp_train"].shape[1])
            save(r, path)
            print(f"{ex:4s} {name:8s} seed{s:02d} N_call={r['n_call']:4d} rounds={r['n_round']:2d} R={r['R_final']:.1f} "
                  f"stop={r['stop_reason']:16s} Pf={r['pf_hat']:.4e} cand_err={100 * r['rel_err_cand']:+.2f}% "
                  f"{r['t_total']:6.1f}s", flush=True)
    df = summarize_stage(a.stage, a.summary_name)
    if df is not None:
        print(f"summary: {len(df)} runs")


if __name__ == "__main__":
    main()
