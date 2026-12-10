"""PAK-Bⁿ (Kim & Song, 2020) 한 번 실행: 예제 · 커널 수준 · 시드를 골라 돌리고 결과를 출력한다.

    python PAK_Bn_main.py                         # 아래 기본값 (E1, K1, 시드 0)
    python PAK_Bn_main.py --example E4 --kernel K2b --seed 3

pakbn.py 는 공개 MATLAB 코드 (https://github.com/Jungh0Kim/PAK-Bn, MIT) 를 Python 으로 옮긴 것이다.
K1 이 원 코드의 GP 설정이고, K2a·K2b·K3 는 대리모델의 커널만 AK-MCS 와 같은 수준으로 바꾼다.
후보 (n-ball 안의 Halton 점), 초기 LHS, 학습함수 U·γ, 정지 기준 (β_g 변화), 추정식은 그대로다.

출력: N_call, P̂_f, 같은 n-ball 후보에서 진짜 g 로 계산한 P_f, 오차 ε_Pf (|ε| > 5% 면 실패)
"""
import argparse

import _path  # noqa: F401  (저장소 루트를 import 경로에 넣는다)

from pakbn import pf_true_g, run_pakbn

# ---- 기본 설정 ----
EXAMPLE = "E1"      # E1, E2a, E2b, E3, E4
KERNEL = "K1"       # K1, K2a, K2b, K3
SEED = 0            # 0–9 (같은 시드는 커널이 달라도 같은 후보·초기 LHS)

CODE_NAME = {"K1": "k1", "K2a": "k2a", "K2b": "k2b", "K3": "k3s"}   # K3 의 코드 이름은 k3s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--example", default=EXAMPLE)
    ap.add_argument("--kernel", default=KERNEL, choices=list(CODE_NAME))
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--pred-device", default=None, help="후보 예측 장치 (기본: GPU 가 있으면 GPU)")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()

    r = run_pakbn(a.example, a.seed, dict(cand_mode="paper", surrogate=CODE_NAME[a.kernel],
                                          pred_device=a.pred_device, verbose=a.verbose))
    pf_true = pf_true_g(a.example, a.seed, r["R_final"], r["opts"])
    eps = r["pf_hat"] / pf_true - 1
    print(f"PAK-Bⁿ  {a.example}  {a.kernel}  seed {a.seed}")
    print(f"  N_call        = {r['n_call']}  (초기 {r['n_ini']}, 라운드 {r['n_round']}, 최종 반지름 {r['R_final']:.1f}, 정지: {r['stop_reason']})")
    print(f"  P̂_f           = {r['pf_hat']:.4e}  (β_g = {r['beta_hat']:.3f})")
    print(f"  P_f (같은 후보) = {pf_true:.4e}")
    print(f"  ε_Pf          = {100 * eps:+.2f}%  → {'실패' if abs(eps) > 0.05 else '성공'}")


if __name__ == "__main__":
    main()
