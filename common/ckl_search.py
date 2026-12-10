"""Compositional Kernel Learning (CKL) — best-first kernel search with BIC.

원본: Dropbox/Comparison_of_imputation_methods/lkgp_ckl_github_v1/Utils/ckl_search.py (읽기 전용, 2026-11-28 판).
이 파일은 그 복사본을 단일 출력 exact GP (AK-MCS 의 K3) 용으로 고친 것이다. 탐색 규칙은 원본 그대로다.

원본과 다른 점 (탐색 규칙과 무관한 것만):
  - gp_restart_utils.raise_if_cuda_dead 를 쓰지 않는다. K3 의 적합은 CPU 에서 한다.
  - verbose 기본값 False.
  - 원본의 BASE_KERNELS (1차원) 대신 make_base_kernels(d) 를 쓴다. 원본도 다차원 입력이면 이 함수를 부른다.

Reference: S.-S. Jin (2021), "Accelerating Gaussian process surrogate modeling using compositional kernel learning
and multi-stage sampling framework", Applied Soft Computing (following Duvenaud et al., 2013).

Best-first (greedy) search:
  depth 1 : the 7 base kernels alone → the one with the smallest BIC
  depth 2 : best ⊕ base_i, ⊕ ∈ {+, ×} → 14 candidates → smallest BIC
  depth 3 : the same again
The search stops early when the best BIC of a depth does not improve on the previous depth.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import gpytorch
from gpytorch.kernels import (
    ConstantKernel,
    LinearKernel,
    MaternKernel,
    PeriodicKernel,
    ProductKernel,
    RBFKernel,
    RQKernel,
    ScaleKernel,
)
import torch
from linear_operator import to_dense


class AllCandidatesFailed(RuntimeError):
    """All depth-1 candidates failed — the kernel search failed."""


class DenseProductKernel(ProductKernel):
    """Product kernel computed as the element-wise product of the dense n × n factor matrices.

    (원본 주석 요약) GPyTorch 의 ProductKernel 은 두 인자가 모두 dense 가 아니면 (LIN 등) MulLinearOperator 를 만든다.
    여기서는 두 인자를 dense 로 만든 뒤 원소별로 곱한다. 근사 없이 같은 행렬이다.
    Diagonal requests and cross-covariances (x1 ≠ x2) use the default behaviour.
    """

    def forward(self, x1, x2, diag: bool = False, **params):
        if diag or not torch.equal(x1, x2):
            return super().forward(x1, x2, diag=diag, **params)
        res = to_dense(self.kernels[0](x1, x2, **params))
        for kern in self.kernels[1:]:
            res = res * to_dense(kern(x1, x2, **params))
        return res


# -----------------------------------------------------------------------------
# Kernel expression — name + builder closure (to track the search tree)
# -----------------------------------------------------------------------------
@dataclass
class KernelExpr:
    """Lazy kernel expression; a new kernel instance is built for every fit."""
    name: str
    builder: Callable[[], gpytorch.kernels.Kernel]
    depth: int = 1

    def __add__(self, other: "KernelExpr") -> "KernelExpr":
        return KernelExpr(
            name=f"({self.name}+{other.name})",
            builder=lambda s=self.builder, o=other.builder: s() + o(),
            depth=max(self.depth, other.depth) + 1,
        )

    def __mul__(self, other: "KernelExpr") -> "KernelExpr":
        return KernelExpr(
            name=f"({self.name}*{other.name})",
            # instead of GPyTorch's s() * o() (ProductKernel) — see DenseProductKernel
            builder=lambda s=self.builder, o=other.builder: DenseProductKernel(s(), o()),
            depth=max(self.depth, other.depth) + 1,
        )

    def build(self) -> gpytorch.kernels.Kernel:
        return self.builder()


# -----------------------------------------------------------------------------
# The 7 base kernels of Jin (2021): SE, RQ, ME3 (Matérn 3/2), ME5 (Matérn 5/2), LIN, CON, PER.
# -----------------------------------------------------------------------------
def make_base_kernels(input_dim: int = 1) -> List[KernelExpr]:
    """The 7 base kernels for an input of dimension input_dim.

    SE / RQ / Matérn / PER use ARD (one lengthscale per input dimension); LIN and CON handle several dimensions
    natively.
    """
    d = int(input_dim)
    return [
        KernelExpr("SE",  lambda d=d: ScaleKernel(RBFKernel(ard_num_dims=d))),
        KernelExpr("RQ",  lambda d=d: ScaleKernel(RQKernel(ard_num_dims=d))),
        KernelExpr("ME3", lambda d=d: ScaleKernel(MaternKernel(nu=1.5, ard_num_dims=d))),
        KernelExpr("ME5", lambda d=d: ScaleKernel(MaternKernel(nu=2.5, ard_num_dims=d))),
        KernelExpr("LIN", lambda: ScaleKernel(LinearKernel())),
        KernelExpr("CON", lambda: ConstantKernel()),
        KernelExpr("PER", lambda d=d: ScaleKernel(PeriodicKernel(ard_num_dims=d))),
    ]


# -----------------------------------------------------------------------------
# BIC
# -----------------------------------------------------------------------------
def _compute_bic(neg_log_likelihood: float, n_observed: int, n_params: int) -> float:
    """BIC = 2 * NLL + n_params * log(n_observed). NLL 은 합계 (exact)."""
    return 2.0 * neg_log_likelihood + n_params * math.log(max(n_observed, 1))


# -----------------------------------------------------------------------------
# CKL search (원본 그대로)
# -----------------------------------------------------------------------------
def ckl_search(
    fit_eval_fn: Callable[[KernelExpr], Tuple[float, int, int]],
    base_kernels: List[KernelExpr],
    max_depth: int = 3,
    early_stop_no_improve: bool = True,
    verbose: bool = False,
    on_fail: Optional[Callable[[int, str, BaseException], None]] = None,
) -> Tuple[KernelExpr, List[dict]]:
    """Best-first compositional kernel search.

    Args:
        fit_eval_fn : (kernel_expr) -> (neg_log_likelihood, n_observed, n_params)
        base_kernels: the 7 base kernels (make_base_kernels(d))
        max_depth   : maximum depth (default 3)
        early_stop_no_improve: stop when the best BIC does not improve with depth
        on_fail     : called as (depth, candidate name, exception) when a candidate fails; the failed candidate is
                      skipped, the callback records it

    Raises:
        AllCandidatesFailed : all depth-1 candidates failed

    Returns:
        best_kernel_expr : the selected kernel
        history          : best candidate and BICs of each depth (for reporting)
    """
    history: List[dict] = []
    best_global: Optional[KernelExpr] = None
    best_global_bic: float = float("inf")

    # ---- Depth 1 ----
    if verbose:
        print(f"  [CKL d=1] testing {len(base_kernels)} base kernels...")
    cand_results = []
    for cand in base_kernels:
        try:
            nll, n_obs, n_params = fit_eval_fn(cand)
            bic = _compute_bic(nll, n_obs, n_params)
            cand_results.append((cand, bic, nll, n_params))
            if verbose:
                print(f"     {cand.name:6s}  BIC={bic:>12.2f}  NLL={nll:>10.2f}  params={n_params}")
        except Exception as e:  # noqa: BLE001
            if on_fail is not None:
                on_fail(1, cand.name, e)
            if verbose:
                print(f"     {cand.name:6s}  FAILED: {type(e).__name__}: {e}")
            continue

    if not cand_results:
        raise AllCandidatesFailed(f"All {len(base_kernels)} depth-1 candidates failed.")

    cand_results.sort(key=lambda x: x[1])  # by BIC
    best_d, best_d_bic, _, _ = cand_results[0]
    best_global, best_global_bic = best_d, best_d_bic
    history.append({
        "depth": 1,
        "best_name": best_d.name,
        "best_bic": best_d_bic,
        "all_results": [(c.name, b) for c, b, _, _ in cand_results],
    })
    if verbose:
        print(f"  [CKL d=1] BEST: {best_d.name}  BIC={best_d_bic:.2f}")

    # ---- Depth 2, 3, ... ----
    current = best_d
    for depth in range(2, max_depth + 1):
        candidates = []
        for base in base_kernels:
            candidates.append(current + base)
            candidates.append(current * base)

        if verbose:
            print(f"  [CKL d={depth}] testing {len(candidates)} candidates on top of {current.name}...")

        cand_results = []
        for cand in candidates:
            try:
                nll, n_obs, n_params = fit_eval_fn(cand)
                bic = _compute_bic(nll, n_obs, n_params)
                cand_results.append((cand, bic, nll, n_params))
                if verbose:
                    print(f"     {cand.name:50s}  BIC={bic:>12.2f}")
            except Exception as e:  # noqa: BLE001
                if on_fail is not None:
                    on_fail(depth, cand.name, e)
                if verbose:
                    print(f"     {cand.name:50s}  FAILED: {type(e).__name__}")
                continue

        if not cand_results:
            if verbose:
                print(f"  [CKL d={depth}] all FAILED, stop.")
            break

        cand_results.sort(key=lambda x: x[1])
        best_d, best_d_bic, _, _ = cand_results[0]
        history.append({
            "depth": depth,
            "best_name": best_d.name,
            "best_bic": best_d_bic,
            "all_results": [(c.name, b) for c, b, _, _ in cand_results],
        })

        if best_d_bic < best_global_bic:
            best_global, best_global_bic = best_d, best_d_bic
            current = best_d
            if verbose:
                print(f"  [CKL d={depth}] BEST: {best_d.name}  BIC={best_d_bic:.2f}  (improved)")
        else:
            if verbose:
                print(f"  [CKL d={depth}] BEST: {best_d.name}  BIC={best_d_bic:.2f}  (no improve)")
            if early_stop_no_improve:
                break
            current = best_d  # continue from the best of this depth

    if verbose:
        print(f"  [CKL] FINAL BEST: {best_global.name}  BIC={best_global_bic:.2f}")

    return best_global, history
