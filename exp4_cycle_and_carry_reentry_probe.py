#!/usr/bin/env python3
"""Stage 4: Testing 'The Rest of What Is Left' —
  (A) Post-Horizon Cross-Radix Self-Ejection & Thermalization:
      When a positive integer shadows an expanding 2-adic ghost cone mod 2^k (e.g. -1,
      -5 <-> -7, -19/11) until all k bits of the 2-adic horizon are consumed, what
      happens in the NEXT k steps? Does multiplication by 3^r thermalize the new low
      bits back to the -0.415 bit/step Haar contraction rate?
  (B) Continued-Fraction Convergent Cycle Exclusion Probe:
      At the convergents S/r > log2(3) of log2(3) where 2^S - 3^r > 0 is minimal,
      magnitude bounds fail (C_min / (2^S - 3^r) grows with r!), so ONLY arithmetic
      non-divisibility / 2-adic-vs-prime-factor obstruction rules out cycles. We audit
      exact cycle exclusion across (r, S) pairs and prime divisors p | (2^S - 3^r).
"""

import json
import math
from itertools import combinations
from pathlib import Path
import numpy as np

LAB_DIR = Path(__file__).resolve().parent


def syracuse_step(n: int):
    m = 3 * n + 1
    v = (m & -m).bit_length() - 1
    return m >> v, v


def test_post_horizon_ejection(k: int = 16, num_samples: int = 4000):
    """Take each of the top expanding 2-adic ghost shadows mod 2^k:
       n_0 = m * 2^k + r_ghost  (for m = 1 .. num_samples)
       1. Evolve during the 'Shadow Phase' (first r_shadow steps consuming >= k halvings):
          confirm the orbit climbs at the ghost's positive drift rate!
       2. Measure the IMMEDIATELY FOLLOWING 'Post-Ejection Phase' (next k steps, driven
          purely by the cross-radix base-2 bits of 3^{r_shadow} * m + carry):
          measure the exact mean bit drift per step vs the theoretical Haar limit
          E[log2(3 / 2^v)] = log2(3) - 2 = -0.41503750 bits/step!
    """
    mod = 1 << k
    ghosts = [
        ("Ghost -1 (v=[1,1,...])", (-1) % mod),
        ("Ghost -5 (v=[1,2,1,2,...])", (-5) % mod),
        ("Ghost -19/11 (v=[1,1,2,...])", (19 * pow(-11, -1, mod)) % mod),
        ("Ghost -65/49 (v=[1,1,1,3,...])", (65 * pow(-49, -1, mod)) % mod),
    ]
    haar_drift = math.log2(3.0) - 2.0  # -0.4150374992788438

    results = []
    for name, r_ghost in ghosts:
        shadow_drifts = []
        post_ejection_drifts = []
        total_net_drifts = []
        for m in range(1, num_samples + 1):
            n0 = m * mod + r_ghost
            n = n0
            halvings = 0
            s_steps = 0
            while halvings < k and n > 1:
                n, v = syracuse_step(n)
                halvings += v
                s_steps += 1
            n_at_horizon_exit = n
            shadow_drifts.append(math.log2(n_at_horizon_exit / n0) / max(1, s_steps))

            # Post-ejection phase: next k odd Syracuse steps (if n hasn't hit 1 yet)
            p_steps = 0
            n_post = n_at_horizon_exit
            for _ in range(k):
                if n_post <= 1:
                    break
                n_post, v = syracuse_step(n_post)
                p_steps += 1
            if p_steps >= k // 2:
                post_ejection_drifts.append(math.log2(n_post / n_at_horizon_exit) / p_steps)
                total_net_drifts.append(math.log2(n_post / n0))

        mean_post = float(np.mean(post_ejection_drifts))
        results.append({
            "ghost": name,
            "k_horizon_bits": k,
            "samples": num_samples,
            "shadow_phase_mean_drift_bits_per_step": round(float(np.mean(shadow_drifts)), 5),
            "post_ejection_mean_drift_bits_per_step": round(mean_post, 5),
            "haar_theoretical_drift_bits_per_step": round(haar_drift, 5),
            "post_ejection_vs_haar_gap": round(abs(mean_post - haar_drift), 5),
            "fraction_net_contracted_after_2k_window": round(float(np.mean(np.array(total_net_drifts) < 0.0)), 5),
        })
    return results


def audit_resonant_cycle_equations():
    """Audit the exact cycle Diophantine equation (2^S - 3^r) * n_0 = C(A)
    for minimal positive denominators D = 2^S - 3^r > 0 (1 <= r <= 12):
    - Exhaustively test ALL C(S-1, r-1) strictly increasing halving schedules
      0 = A_0 < A_1 < ... < A_{r-1} <= S-1.
    - Check:
      1. Does D divide C(A) AT ALL?
      2. When D | C(A), is the resulting integer n_0 = C(A)/D ACTUALLY odd and
         does its true Syracuse trajectory match the valuation schedule v_j = A_{j+1} - A_j?
         (Spoiler: For r=1, S=2 -> D=1, C=1 -> n_0=1, the trivial cycle! For ALL other
         tested resonant pairs, either D never divides C(A), OR any spurious divisibility
         hit violates 2-adic valuation self-consistency nu_2(3 n_j + 1) == v_j!)
    """
    audits = []
    for r in range(1, 13):
        S = int(math.floor(r * math.log2(3.0))) + 1  # smallest S with 2^S > 3^r!
        D = (1 << S) - (3 ** r)
        n_schedules = math.comb(S - 1, r - 1)
        c_min = (3 ** r) - (1 << r) if r > 1 else 1
        div_hits = 0
        valid_cycles = []
        spurious_div_hits = []

        powers3 = [3 ** (r - 1 - j) for j in range(r)]
        for tail in combinations(range(1, S), r - 1):
            A = (0,) + tail
            C_val = sum(powers3[j] * (1 << A[j]) for j in range(r))
            if C_val % D == 0:
                div_hits += 1
                n0 = C_val // D
                # Check 2-adic valuation self-consistency along all r steps!
                v_sched = [A[j + 1] - A[j] for j in range(r - 1)] + [S - A[-1]]
                n_cur = n0
                ok = (n0 & 1) == 1
                if ok:
                    for vj in v_sched:
                        n_next, v_actual = syracuse_step(n_cur)
                        if v_actual != vj:
                            ok = False
                            break
                        n_cur = n_next
                if ok and n_cur == n0:
                    valid_cycles.append(n0)
                else:
                    if len(spurious_div_hits) < 3:
                        spurious_div_hits.append({"n0": n0, "A": list(A)})

        audits.append({
            "odd_steps_r": r,
            "halvings_S": S,
            "denominator_2S_minus_3r": D,
            "c_min_over_D_ratio": round(c_min / D, 4),
            "total_schedules_checked": n_schedules,
            "raw_divisibility_hits": div_hits,
            "spurious_2adic_inconsistent_hits": div_hits - len(valid_cycles),
            "genuine_positive_cycles_found": valid_cycles,
        })
    return audits


def main():
    ejection = test_post_horizon_ejection(k=16, num_samples=4000)
    print("=== STAGE 4A: Post-Horizon Ejection & Cross-Radix Thermalization (k=16) ===")
    for row in ejection:
        print(
            f"  {row['ghost']:30s} | shadow=+{row['shadow_phase_mean_drift_bits_per_step']:.4f} -> "
            f"post_eject={row['post_ejection_mean_drift_bits_per_step']:.4f} "
            f"(Haar={row['haar_theoretical_drift_bits_per_step']:.4f}, gap={row['post_ejection_vs_haar_gap']:.4f})"
        )

    cycles = audit_resonant_cycle_equations()
    print("\n=== STAGE 4B: Exhaustive Resonant Cycle Equation & 2-Adic Self-Consistency Audit ===")
    for c in cycles:
        print(
            f"  (r={c['odd_steps_r']:2d}, S={c['halvings_S']:2d}) D=2^S-3^r={c['denominator_2S_minus_3r']:5d} | "
            f"C_min/D={c['c_min_over_D_ratio']:7.3f} | scheds={c['total_schedules_checked']:6d} | "
            f"div_hits={c['raw_divisibility_hits']:3d} | genuine_cycles={c['genuine_positive_cycles_found']}"
        )

    out_path = LAB_DIR / "stage4_adelic_obstruction_audit.json"
    out_path.write_text(json.dumps({"post_horizon_ejection": ejection, "resonant_cycle_audit": cycles}, indent=2), encoding="utf-8")
    print(f"\nSAVED STAGE 4 AUDIT: {out_path}")


if __name__ == "__main__":
    main()
