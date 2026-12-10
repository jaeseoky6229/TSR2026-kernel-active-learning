"""AK-MCS (Echard 등, 2011) 한 번 실행: 예제 · 커널 수준 · 시드를 골라 돌리고 결과를 출력한다.

    python AK_MCS_main.py                         # 아래 기본값 (E1, K2b, 시드 0)
    python AK_MCS_main.py --example E2b --kernel K3 --seed 0

커널 수준 (발표자료 7장)
  K1   Matérn 5/2, 길이척도 1.65 고정 (수업 코드와 공개 PAK-Bⁿ 코드의 설정)
  K2a  Matérn 5/2, 등방 길이척도 하나를 최대우도로 학습
  K2b  Matérn 5/2, 변수마다 길이척도를 최대우도로 학습 (ARD)
  K3   합성 커널: 기본 커널 SE·RQ·ME3·ME5 의 합·곱 구조를 BIC 로 탐색 (깊이 3)

출력: N_call, P̂_f, 같은 MC 표본에서 진짜 g 로 계산한 P_f, 오차 ε_Pf (|ε| > 5% 면 실패)
"""
import argparse

import _path  # noqa: F401  (저장소 루트를 import 경로에 넣는다)
import torch

from akmcs import run_akmcs

# ---- 기본 설정 ----
EXAMPLE = "E1"      # E1, E2a, E2b, E3, E4
KERNEL = "K2b"      # K1, K2a, K2b, K3
SEED = 0            # 0–9 (같은 시드는 커널이 달라도 같은 MC 표본·초기점)

CODE_NAME = {"K1": "K1", "K2a": "K2a", "K2b": "K2b", "K3": "K3s"}   # K3 의 코드 이름은 K3s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--example", default=EXAMPLE)
    ap.add_argument("--kernel", default=KERNEL, choices=list(CODE_NAME))
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--pred-device", default="cuda" if torch.cuda.is_available() else "cpu",
                    help="후보 예측 장치 (GP 적합은 CPU)")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()

    r = run_akmcs(a.example, CODE_NAME[a.kernel], a.seed,
                  dict(device="cpu", pred_device=a.pred_device, verbose=a.verbose))
    eps = r["pf_hat"] / r["pf_pool_true"] - 1
    print(f"AK-MCS  {a.example}  {a.kernel}  seed {a.seed}")
    print(f"  N_call        = {r['n_call']}  (초기 {r['n_init']} + 추가 {r['n_added']}, 정지: {r['stop_reason']})")
    print(f"  P̂_f           = {r['pf_hat']:.4e}")
    print(f"  P_f (같은 표본) = {r['pf_pool_true']:.4e}")
    print(f"  ε_Pf          = {100 * eps:+.2f}%  → {'실패' if abs(eps) > 0.05 else '성공'}")


if __name__ == "__main__":
    main()
