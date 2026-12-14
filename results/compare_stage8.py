"""Stage 8 (검증 정지 VS) 결과를 기존 U≥2 결과(akmcs_runs.csv)와 비교한다.

    python results/compare_stage8.py            # results/akmcs_vs_runs.csv 사용
    (실행: cd AK_MCS_code && python run_batch.py --stage s8_vs --examples E1,E2a,E2b,E3,E4 --kernels K2a,K2b,K3s --seeds 0-9 --verify VS)

실패 = 같은 MC 풀 대비 |오차| > 5% (make_tables.py 와 같은 정의).
"""
import sys
from pathlib import Path

import pandas as pd

RES = Path(__file__).resolve().parent
stage = sys.argv[1] if len(sys.argv) > 1 else "s8_vs"   # results/<stage>/vs_*.csv 가 없으면 akmcs_vs_runs.csv

base = pd.read_csv(RES / "akmcs_runs.csv")
parts = [pd.read_csv(p) for p in sorted((RES / stage).glob("vs_*.csv"))] or [pd.read_csv(RES / "akmcs_vs_runs.csv")]
new = pd.concat(parts).drop_duplicates(subset=["example", "kernel", "seed"])
new["kernel_level"] = new["kernel"].replace({"K3s": "K3"})
err = (new["pf_hat"] - new["pf_pool_true"]) / new["pf_pool_true"]
new["rel_err_pool"] = err
new["fail"] = err.abs() > 0.05

key = ["example", "kernel_level", "seed"]
m = base[key + ["n_call", "fail", "rel_err_pool"]].merge(
    new[key + ["n_call", "fail", "rel_err_pool"]], on=key, suffixes=("_U", "_VS"))
g = m.groupby(["example", "kernel_level"]).agg(
    runs=("seed", "size"), fail_U=("fail_U", "sum"), fail_VS=("fail_VS", "sum"),
    ncall_U=("n_call_U", "mean"), ncall_VS=("n_call_VS", "mean"),
    worst_err_VS=("rel_err_pool_VS", lambda s: s.abs().max()))
g["extra_calls_%"] = 100 * (g["ncall_VS"] / g["ncall_U"] - 1)
pd.set_option("display.width", 160)
print(g.round(1).to_string())
print("\n합계: 실패 U≥2 =", int(g.fail_U.sum()), " / VS =", int(g.fail_VS.sum()), f" (비교 실행 {int(g.runs.sum())}회)")
m.to_csv(RES / "akmcs_vs_comparison.csv", index=False)
