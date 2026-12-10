"""발표자료의 결과표를 results/*.csv 에서 다시 만든다.

    python results/make_tables.py

- 실패: |오차| > 5% (AK-MCS: 같은 MC 표본의 MCS 대비, PAK-Bⁿ: 같은 n-ball 후보에서 진짜 g 로 계산한 값 대비)
- N_call: 실패한 실행을 뺀 평균 (괄호 = 평균에 쓴 실행 수)
"""
from pathlib import Path

import pandas as pd

RES = Path(__file__).resolve().parents[1] / "results"
EX = ["E1", "E2a", "E2b", "E3", "E4"]
KL = ["K1", "K2a", "K2b", "K3"]


def tables(name, err_col):
    d = pd.read_csv(RES / f"{name}_runs.csv")
    fail = d.groupby(["example", "kernel_level"])["fail"].sum().unstack()[KL].loc[EX]
    ok = d[~d["fail"]]
    ncall = ok.groupby(["example", "kernel_level"])["n_call"].agg(["mean", "count"])
    nc = pd.DataFrame({k: [f"{ncall.loc[(e, k), 'mean']:.0f} ({ncall.loc[(e, k), 'count']})"
                           if (e, k) in ncall.index else "-" for e in EX] for k in KL}, index=EX)
    err = d.groupby(["example", "kernel_level"])[err_col].agg(lambda s: f"{100*s.min():+.1f} ~ {100*s.max():+.1f}%")
    er = err.unstack()[KL].loc[EX]
    print(f"\n===== {name} =====")
    print("실패 횟수 (10번 중)\n", fail.to_string())
    print("\nN_call, 실패 제외 평균 (실행 수)\n", nc.to_string())
    print("\n오차 범위\n", er.to_string())


if __name__ == "__main__":
    tables("akmcs", "rel_err_pool")
    tables("pakbn", "err_cand")
