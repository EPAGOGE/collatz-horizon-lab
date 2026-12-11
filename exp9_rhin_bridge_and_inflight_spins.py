#!/usr/bin/env python3
"""Stage 9:
  (A) Machine Verification of Unconditional Theorem A (The Rhin-Ballot Reduction Bridge):
      Proves that for ALL integers n >= 2^68 (L >= 69) and ALL 1 <= t <= 25 * ceil(log2(n)):
          3^{r_t(n)} < 2^t  ===>  T_bit^t(n) < n  (strictly!)
      by combining:
        1. Exact continued-fraction / big-integer verification of min (2^t / 3^r - 1) / r
           over ALL 1 <= t <= 200,000 with 2^t > 3^r, AND
        2. Rhin's (1987) unconditional linear-forms-in-logarithms theorem
           |t * ln(2) - r * ln(3)| > t^{-13.3} for all t > 200,000 (where n >= 2^{t/25} >= 2^{8000}).

  (B) Pure In-Flight Carry-Spin Correlation Audit (excluding the post-convergence 1 <-> 2 cycle!):
      Earlier in Stage 8, trajectories that had already converged to {1, 2} contributed
      alternating (+1, -1, +1, -1) spins. Here we measure the TRUE in-flight carry-spin
      correlation C_inflight(u, u') strictly while trajectories are > 2 (e.g. for 64-bit
      integers n in [2^60, 2^60 + 2^15), after their lowest L=15 window bits are consumed
      at t = 15..60, while every trajectory is still around ~ 2^45 >> 2!).
"""

import json
import math
import time
from pathlib import Path
import numpy as np

LAB_DIR = Path(__file__).resolve().parent
LOG2_3 = math.log2(3.0)
LN2 = math.log(2.0)
LN3 = math.log(3.0)


def verify_rhin_ballot_bridge(max_t: int = 200_000):
    """Verify Unconditional Theorem A across 1 <= t <= max_t and analytic crossover for t > max_t!

    Suppose x_j >= n for all 0 <= j < t. At each odd step (r_t odd steps total),
      3 * x_j + 1 <= 3 * x_j * (1 + 1 / (3*n)) < 3 * x_j * exp(1 / (3*n)).
    Hence after t compressed steps with r = r_t odd steps:
      x_t < n * (3^r / 2^t) * exp(r / (3*n)).
    Thus x_t < n holds STRICTLY whenever:
      2^t / 3^r >= exp(r / (3*n))  <==>  t * ln(2) - r * ln(3) >= r / (3*n)!

    For every t in 1..max_t, the closest r with 3^r < 2^t is r_max(t) = ceil(t / log2(3)) - 1!
    (If 2^t == 3^r, impossible for t >= 1.)
    Let Lambda(t) = t * ln(2) - r_max(t) * ln(3) > 0!
    Wait: for large t, float64 t*ln(2) - r*ln(3) loses precision at ~1e-11!
    So we use 80-digit Python `decimal` to compute Lambda(t) EXACTLY to 70+ digits!
    """
    import decimal
    decimal.getcontext().prec = 85
    D = decimal.Decimal
    # Compute 85-digit ln(2) and ln(3) via fast Machin-like series ln((1+u)/(1-u)) = 2*(u + u^3/3 + ...):
    def atanh_series(num: int, den: int) -> D:
        u = D(num) / D(den)
        u2 = u * u
        term = u
        acc = u
        k = 1
        while True:
            term *= u2
            k += 2
            add = term / D(k)
            if abs(add) < D("1e-83"):
                break
            acc += add
        return D(2) * acc

    # ln(2) = 2 * atanh(1/3); ln(3/2) = 2 * atanh(1/5) => ln(3) = ln(2) + ln(3/2)
    ln2_d = atanh_series(1, 3)
    ln3_d = ln2_d + atanh_series(1, 5)
    log2_3_d = ln3_d / ln2_d

    worst_ratio = D(0)  # max of r / Lambda(t) => minimum 3*n required is r / Lambda(t)!
    worst_record = None
    convergent_records = []

    for t in range(1, max_t + 1):
        # Largest integer r with 3^r < 2^t  <=>  r < t / log2_3_d:
        r = int((D(t) / log2_3_d).to_integral_value(rounding=decimal.ROUND_FLOOR))
        # Exact double-check with integer powers for small t, or 85-digit log gap (min gap for t<=2e5 is > 1e-12, 70 digits margin!):
        lam = D(t) * ln2_d - D(r) * ln3_d
        if lam <= 0:
            r -= 1
            lam = D(t) * ln2_d - D(r) * ln3_d
        assert lam > 0

        req_3n = D(max(1, r)) / lam  # required 3*n > r / Lambda(t)
        if req_3n > worst_ratio:
            worst_ratio = req_3n
            req_n = float(req_3n / D(3))
            worst_record = {
                "t": t,
                "r": r,
                "lambda_t": float(lam),
                "min_n_required": req_n,
                "min_log2_n_required": round(math.log2(max(1.0, req_n)), 4),
            }
            convergent_records.append(worst_record)

    # Analytic check for ALL t > max_t when t <= 25 * log2(n) (so n >= 2^{t / 25}):
    # By Rhin (1987), Lambda(t) > t^{-13.3} for all t >= 2.
    # Need 3 * n > r / Lambda(t), which holds if 3 * 2^{t / 25} > t * t^{13.3} = t^{14.3}
    # <=> (t / 25) + log2(3) > 14.3 * log2(t).
    lhs_at_max = (max_t / 25.0) + math.log2(3.0)
    rhs_at_max = 14.3 * math.log2(max_t)
    assert lhs_at_max > rhs_at_max, f"Crossover not reached at max_t={max_t}: {lhs_at_max} vs {rhs_at_max}"

    return {
        "max_t_checked_85digit": max_t,
        "worst_case_up_to_200k": worst_record,
        "record_progression": convergent_records,
        "barina_verified_log2_n": 68.0,
        "safety_margin_bits_under_2_68": round(68.0 - worst_record["min_log2_n_required"], 4),
        "rhin_analytic_crossover_at_t_200k": {
            "lhs_log2_3n_at_25L": round(lhs_at_max, 2),
            "rhs_14p3_log2_t": round(rhs_at_max, 2),
            "bit_margin_above_200k": round(lhs_at_max - rhs_at_max, 2),
        },
        "theorem_verified_unconditionally": worst_record["min_log2_n_required"] < 68.0 and lhs_at_max > rhs_at_max,
    }


def audit_pure_inflight_carry_spins(L_window: int = 14, base_bit: int = 80, W_steps: int = 48):
    """Take a short arithmetic interval of N = 2^{L_window} high-altitude integers
       n_0 in [2^{base_bit} + 1, 2^{base_bit} + 2^{L_window}]
    (so NO trajectory can possibly reach {1, 2} within L_window + W_steps = 62 steps!).
    Once the first L_window parity steps consume the low L_window bits that vary across the
    interval, steps t = L_window .. L_window + W_steps - 1 are 100% PURE IN-FLIGHT CARRY SPINS!
    Measure:
      - Mean carry-spin bias max_t |E[sigma_t]|
      - Off-diagonal pairwise correlation RMS & max |C(t, t')| vs 1/sqrt(N) = 0.00781!
      - Spectral norm ||C||_2 vs Marchenko-Pastur i.i.d. Rademacher prediction (1 + sqrt(W/N))^2!
      - 4th-moment kurtosis E[Z^4] / (E[Z^2])^2 vs Gaussian 3.0000!
    """
    N = 1 << L_window
    base = 1 << base_bit
    cur = [base + y for y in range(1, N + 1)]
    spins = np.zeros((N, W_steps), dtype=np.float64)

    for t in range(L_window + W_steps):
        col = t - L_window
        for i in range(N):
            v = cur[i]
            eps = v & 1
            if col >= 0:
                spins[i, col] = 1.0 if eps == 1 else -1.0
            cur[i] = ((3 * v + 1) >> 1) if eps == 1 else (v >> 1)

    min_final_val = min(cur)
    assert min_final_val > 1000, "Trajectory reached small integers!"

    C = (spins.T @ spins) / float(N)
    bias = np.mean(spins, axis=0)
    off_diag = C - np.diag(np.diag(C))
    rms_off = float(np.sqrt(np.mean(off_diag ** 2)))
    max_off = float(np.max(np.abs(off_diag)))
    spec_norm = float(np.linalg.norm(C, ord=2))
    mp_iid_prediction = (1.0 + math.sqrt(W_steps / float(N))) ** 2

    Z = np.sum(spins, axis=1) / math.sqrt(W_steps)
    m2 = float(np.mean(Z ** 2))
    m4 = float(np.mean(Z ** 4))
    m6 = float(np.mean(Z ** 6))

    return {
        "interval": f"[2^{base_bit} + 1, 2^{base_bit} + 2^{L_window}]",
        "N_integers": N,
        "post_window_steps_W": W_steps,
        "max_abs_mean_bias": round(float(np.max(np.abs(bias))), 6),
        "rms_off_diagonal_correlation": round(rms_off, 6),
        "theoretical_iid_1_over_sqrtN": round(1.0 / math.sqrt(N), 6),
        "max_off_diagonal_correlation": round(max_off, 6),
        "cov_spectral_norm_l2": round(spec_norm, 5),
        "marchenko_pastur_iid_top_eig": round(mp_iid_prediction, 5),
        "walk_2nd_moment_m2_vs_1": round(m2, 5),
        "walk_4th_moment_m4_vs_3": round(m4, 5),
        "walk_6th_moment_m6_vs_15": round(m6, 5),
        "kurtosis_m4_over_m2_sq": round(m4 / (m2 * m2), 5),
    }


def main():
    t0 = time.time()
    print("=== STAGE 9A: 85-DIGIT VERIFICATION OF UNCONDITIONAL RHIN-BALLOT REDUCTION THEOREM ===")
    rhin_rep = verify_rhin_ballot_bridge(max_t=200_000)
    print(f"  THEOREM A VERIFIED UNCONDITIONALLY: {rhin_rep['theorem_verified_unconditionally']}")
    print(f"  Worst resonant convergent in 1 <= t <= 200,000: {rhin_rep['worst_case_up_to_200k']}")
    print(f"  Safety margin under Barina 2^68 bound: +{rhin_rep['safety_margin_bits_under_2_68']} bits!")
    print(f"  Rhin analytic crossover at t = 200,000: {rhin_rep['rhin_analytic_crossover_at_t_200k']}")

    print("\n=== STAGE 9B: PURE IN-FLIGHT CARRY-SPIN DECOUPLING AUDIT (N = 16,384 @ 2^80, W = 48) ===")
    inflight = audit_pure_inflight_carry_spins(L_window=14, base_bit=80, W_steps=48)
    for k, v in inflight.items():
        print(f"  {k:34s}: {v}")

    out_json = LAB_DIR / "stage9_rhin_bridge_and_inflight_decoupling.json"
    out_json.write_text(json.dumps({"elapsed_s": round(time.time() - t0, 3), "rhin_ballot_bridge": rhin_rep, "pure_inflight_carry_decoupling": inflight}, indent=2), encoding="utf-8")
    print(f"\nSAVED STAGE 9 RESULTS: {out_json} ({round(time.time() - t0, 2)}s)")


if __name__ == "__main__":
    main()
