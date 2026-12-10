"""참값 P_f: 예제별 대규모 crude MCS (저장소 루트에서 python -m common.reference_mcs).

표본 수 N_REF = 1e8 (요청: E2b 는 δ<5%, 나머지 1e7 이상). 청크 1e7 로 나눠 계산한다.
시드: AK-MCS 시드(0–9)와 겹치지 않게 REF_SEED_BASE + 예제 순번 을 SeedSequence 로 쓴다.
출력: results/reference/reference_pf.csv
       열: example, N, n_fail, pf_ref, delta(변동계수), ci95_lo, ci95_hi, seed, time_s,
           pf_lit, rel_diff_lit, n_pool, delta_pool(풀 크기에서의 MCS 변동계수)
"""
import time

import numpy as np
import pandas as pd

from common.examples import EXAMPLES
from common.io import REF_CSV

N_REF = 100_000_000
CHUNK = 10_000_000
REF_SEED_BASE = 20261130


def ref_mcs(ex, n_total, seed):
    rng = np.random.default_rng(seed)
    n_fail = 0
    done = 0
    while done < n_total:
        n = min(CHUNK, n_total - done)
        u = rng.standard_normal((n, ex.dim))
        n_fail += int((ex.g_u(u) < 0).sum())
        done += n
    return n_fail


def main():
    rows = []
    for k, (code, ex) in enumerate(EXAMPLES.items()):
        seed = REF_SEED_BASE + k
        t0 = time.perf_counter()
        nf = ref_mcs(ex, N_REF, seed)
        dt = time.perf_counter() - t0
        p = nf / N_REF
        delta = np.sqrt((1 - p) / (p * N_REF))
        se = p * delta
        delta_pool = np.sqrt((1 - p) / (p * ex.n_pool))
        rows.append(dict(example=code, N=N_REF, n_fail=nf, pf_ref=p, delta=delta,
                         ci95_lo=p - 1.96 * se, ci95_hi=p + 1.96 * se, seed=seed, time_s=dt,
                         pf_lit=ex.pf_ref_lit, rel_diff_lit=(ex.pf_ref_lit - p) / p,
                         n_pool=ex.n_pool, delta_pool=delta_pool))
        print(f"{code:4s} N={N_REF:.0e} Pf={p:.4e} δ={delta * 100:.2f}%  "
              f"[{p - 1.96 * se:.4e}, {p + 1.96 * se:.4e}]  lit={ex.pf_ref_lit:.3e} "
              f"({(ex.pf_ref_lit - p) / p * 100:+.1f}%)  pool δ={delta_pool * 100:.1f}%  {dt:.1f}s", flush=True)
    REF_CSV.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(REF_CSV, index=False)
    print("saved", REF_CSV)


if __name__ == "__main__":
    main()
