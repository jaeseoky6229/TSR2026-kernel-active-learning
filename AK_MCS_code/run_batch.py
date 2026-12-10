"""AK-MCS 일괄 실행: 예제 × 커널 수준 × 시드. 이미 있는 결과는 건너뛴다 (--overwrite 로 다시).

    python run_batch.py --stage akmcs_rerun --examples E1,E2a,E2b,E3,E4 --kernels K1,K2a,K2b,K3s --seeds 0-9

--kernels 는 코드 이름이다 (발표의 K3 = K3s).
출력: results/<stage>/<예제>/<커널>/seedXX.pkl  (반복별 상세)
      results/<stage>/<stage>_summary.csv        (그 stage 의 모든 pkl 요약, 실행할 때마다 다시 만듦)
--init, --select, --verify, --u-stop, --model 등은 발표에서 쓰지 않은 선택지다. 기본값이 발표의 설정이다.
"""
import argparse
import os
import time

import _path  # noqa: F401  (저장소 루트를 import 경로에 넣는다)
import pandas as pd
import torch

from akmcs import run_akmcs
from common.io import RESULTS, load_reference, load_run, run_path, save_run, summary_row


def parse_seeds(s):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def rebuild_summary(stage, name=None):
    ref = load_reference()
    rows = []
    for p in sorted((RESULTS / stage).glob("*/*/seed*.pkl")):
        if p.parent.name.startswith("PAK") or p.parts[-3].startswith("_"):   # Stage 13: 같은 폴더의 PAK 계열 pkl (키가 다르다) 은 건너뛴다
            continue
        try:
            r = load_run(p)
        except Exception as e:  # noqa: BLE001 — 병렬 실행 중 다른 프로세스가 쓰는 파일 등
            print(f"  (요약에서 제외: {p.relative_to(RESULTS)} — {type(e).__name__})")
            continue
        rows.append(summary_row(r, ref.get(r["example"])))
    if rows:
        df = pd.DataFrame(rows).sort_values(["example", "kernel", "seed"])
        out = RESULTS / stage / (name or f"{stage}_summary.csv")
        tmp = out.with_name(out.name + f".tmp{os.getpid()}")
        df.to_csv(tmp, index=False)
        # Dropbox 동기화나 다른 프로세스가 잠깐 잡고 있으면 PermissionError — 몇 번 다시 시도한다
        for k in range(10):
            try:
                os.replace(tmp, out)
                break
            except PermissionError:
                time.sleep(1.0)
        else:                            # Excel 등이 계속 열고 있음 — pkl 은 이미 저장됨
            tmp.unlink(missing_ok=True)
            print(f"  요약 csv 를 쓰지 못함 (열려 있음?). 아무 명령이나 다시 실행하면 새로 만든다")
        return df
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True)
    ap.add_argument("--examples", default="E1")
    ap.add_argument("--kernels", default="K1")
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--pred-device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--init", default="random", choices=["random", "lhs6"],
                    help="초기 DoE (기본 random = 풀에서 무작위. lhs6 = ±6 LHS, 요청서 v3 Stage 6)")
    ap.add_argument("--summary-name", default=None, help="요약 csv 이름 (기본 <stage>_summary.csv)")
    ap.add_argument("--select", default="U", choices=["U", "U+SF"], help="Stage 8: U+SF = 5번째 추가마다 공간 채움 점")
    ap.add_argument("--sf-every", type=int, default=5)
    ap.add_argument("--verify", default="none", choices=["none", "VS"], help="Stage 8: VS = 검증 정지")
    ap.add_argument("--vs-m", type=int, default=None, help="검증 점 수 (기본 max(4, d))")
    ap.add_argument("--u-stop", type=float, default=2.0, help="정지 기준 min U ≥ 값 (기본 2)")
    ap.add_argument("--model", default="min", choices=["min", "comp", "mogp"],
                    help="Stage 10·11: min = g=min(성분) 에 GP 하나 (기본). comp = 성분마다 기존 커널 수준 하나씩. "
                         "mogp = 다중 출력 GP (--kernels 는 경로 이름 MK|IND)")
    ap.add_argument("--mogp-corr", default=None, choices=["full", "diag"],
                    help="mogp: full = 성분 간 상관 C 전체 학습 (MK), diag = C 대각 (IND)")
    ap.add_argument("--mogp-share-ls", action="store_true",
                    help="Stage 13: mogp diag 에서 모든 성분이 길이척도를 공유 (--kernels SHARED)")
    ap.add_argument("--mogp-block", action="store_true",
                    help="Stage 13: mogp diag 의 공분산을 성분 블록별로 계산 (같은 식. 성분·점이 많은 Q12a 용)")
    ap.add_argument("--max-add", type=int, default=None, help="추가 횟수 상한 (기본: 예제 값)")
    a = ap.parse_args()

    opts = dict(device=a.device, pred_device=a.pred_device, threads=a.threads, verbose=a.verbose)
    if a.max_add is not None:
        opts["max_add"] = a.max_add
    if a.init != "random":                 # 기본 실행의 opts 는 예전과 똑같이 둔다
        opts["init"] = a.init
    if a.select != "U":
        opts.update(select=a.select, sf_every=a.sf_every)
    if a.verify != "none":
        opts.update(verify=a.verify, vs_m=a.vs_m)
    if a.u_stop != 2.0:
        opts["u_stop"] = a.u_stop
    if a.model != "min":
        opts["model"] = a.model
        if a.model == "mogp":
            opts["mogp_corr"] = a.mogp_corr
            if a.mogp_share_ls:
                opts["mogp_share_ls"] = True
            if a.mogp_block:
                opts["mogp_block"] = True
    for ex in a.examples.split(","):
        for k in a.kernels.split(","):
            for s in parse_seeds(a.seeds):
                path = run_path(a.stage, ex, k, s)
                if path.exists() and not a.overwrite:
                    print(f"skip {ex}/{k}/seed{s:02d} (exists)")
                    continue
                t0 = time.perf_counter()
                cuda = torch.cuda.is_available() and str(a.pred_device).startswith("cuda")
                if cuda:
                    torch.cuda.init()
                    torch.cuda.reset_peak_memory_stats(a.pred_device)
                r = run_akmcs(ex, k, s, opts)
                if cuda:                                                    # Stage 13: 예측 장치의 최대 GPU 메모리 (기록용)
                    r["gpu_peak_mb"] = torch.cuda.max_memory_allocated(a.pred_device) / 2 ** 20
                save_run(r, path)
                print(f"{ex:4s} {k:3s} seed{s:02d}  N_call={r['n_call']:4d}  stop={r['stop_reason']:11s} "
                      f"Pf={r['pf_hat']:.4e} (pool {r['pf_pool_true']:.4e})  "
                      f"{time.perf_counter() - t0:6.1f}s", flush=True)
    df = rebuild_summary(a.stage, a.summary_name)
    if df is not None:
        print(f"summary: {len(df)} runs → results/{a.stage}/{a.summary_name or a.stage + '_summary.csv'}")


if __name__ == "__main__":
    main()
