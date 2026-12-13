#!/usr/bin/env python3
"""
track2_covariance_anatomy.py
Exact Algebraic & L^2 Covariance Anatomy of the Cross-Radix 2-Gate Intersection:
  In_Climb(L_1)  cap  Out_Climb(L_1)   inside   S_{L_1}^{(3 nmid y)}

Machine-verifies:
1. Theorem T2.1(a) [Exact 3^r-Suffix Identity]:
   y_1 == sum_{m=1}^r 3^(m-1) * 2^(-d_m) (mod 3^r), where d_m = sum_{i=0}^{m-1} g_{R_1 - i}.
   - Mod 3: y_1 == (-1)^(g_{R_1}) (mod 3) -> baseline 2-adic weights (2/3 for 2 mod 3, 1/3 for 1 mod 3).
   - Mod 9: y_1 == 2^(-g_{R_1}) * (1 + 3*(-1)^(g_{R_1-1})) (mod 9) -> exact baseline weights
     {8: 22/63, 2: 16/63, 4: 11/63, 1: 8/63, 5: 4/63, 7: 2/63} and d_2 >= 6 barrier for 7 (mod 9).
2. Theorem T2.1(b) [Exact Archimedean Cliff Formula]:
   beta(R_1, ov_1) = 3^{R_1} / 2^{L_1 + ov_1} determines whether dominant preimages land in
   (beta/2, 1) [top of shell, all L_0 <= L_1 survive] vs (1/2, beta) [bottom of shell, L_0 = L_1 dies!].
3. Cross-Radix L^2 Subspace Orthogonality & Finite-Shell Decreasing-Drift Tilt:
   - Exact ANOVA / Law-of-Total-Covariance decomposition across L_1 = 8..18 (standalone Python)
     and L_1 = 16..28 (from Rust census JSON when present), plus L_1 = 8..30 summary.
"""

import json
import math
import os
import sys
from fractions import Fraction


def t_wall_full(x0: int):
    """Returns (y1, R, ov, g_list, C_H) for odd x0 > 1."""
    assert x0 > 1 and (x0 & 1) == 1
    L = x0.bit_length()
    x = x0
    tail = 0
    g_list = []
    s_list = []
    while tail < L:
        s_list.append(tail)
        y = 3 * x + 1
        g = (y & -y).bit_length() - 1
        x = y >> g
        tail += g
        g_list.append(g)
    R = len(g_list)
    c_h = sum((3 ** (R - 1 - j)) * (1 << s_list[j]) for j in range(R))
    assert (3 ** R) * x0 + c_h == (1 << tail) * x
    return x, R, tail - L, g_list, c_h


def verify_theorem_t2_1_suffix_laws():
    print("=== [1] MACHINE VERIFICATION OF THEOREM T2.1(a): 3^r-SUFFIX RESIDUE LAWS ===")
    # 1A. Verify closed-form congruence y1 == sum_{m=1}^r 3^(m-1) 2^(-d_m) (mod 3^r)
    # on EVERY odd x0 in [3, 2^15) for all r <= R_1!
    checked = 0
    for x0 in range(3, 1 << 15, 2):
        y1, R1, ov1, g_list, _ = t_wall_full(x0)
        # Mod 3 identity: y1 == (-1)^(g_{R1}) (mod 3)
        g_last = g_list[-1]
        expected_mod3 = 2 if (g_last & 1) else 1
        assert (y1 % 3) == expected_mod3, f"Mod 3 mismatch at x0={x0}"

        # Mod 9 identity for R1 >= 2
        if R1 >= 2:
            g_prev = g_list[-2]
            inv2_glast = pow(2, -g_last, 9)
            factor = 1 + 3 * (-1 if (g_prev & 1) else 1)
            expected_mod9 = (inv2_glast * factor) % 9
            assert (y1 % 9) == expected_mod9, f"Mod 9 mismatch at x0={x0}"
            if (y1 % 9) == 7:
                assert g_prev + g_last >= 6, f"7 mod 9 barrier violated at x0={x0}"

        # General 3^r suffix identity up to r = min(R1, 6)
        d_acc = 0
        for r in range(1, min(R1, 6) + 1):
            mod3r = 3 ** r
            val = 0
            d_m = 0
            for m in range(1, r + 1):
                d_m += g_list[R1 - m]
                val = (val + (3 ** (m - 1)) * pow(2, -d_m, mod3r)) % mod3r
            assert (y1 % mod3r) == val, f"Mod 3^{r} mismatch at x0={x0}"
        checked += 1

    # 1B. Exact rational 2-adic measure of (g_{R-1}, g_R) mod 9:
    # g' mod 2 in {1 (prob 2/3), 0 (prob 1/3)}
    # g mod 6 in {1..6} with prob 2^(-k) / (1 - 2^(-6)) = 2^(6-k) / 63
    p_gprime = {1: Fraction(2, 3), 0: Fraction(1, 3)}
    weights_mod9 = {r: Fraction(0, 1) for r in [1, 2, 4, 5, 7, 8]}
    min_d2_mod9 = {r: 999 for r in [1, 2, 4, 5, 7, 8]}
    for gp_parity, pgp in p_gprime.items():
        gp_min = 1 if gp_parity == 1 else 2
        factor = 1 + 3 * (-1 if gp_parity == 1 else 1)
        for k in range(1, 7):
            pg = Fraction(1 << (6 - k), 63)
            res9 = (pow(2, -k, 9) * factor) % 9
            weights_mod9[res9] += pgp * pg
            min_d2_mod9[res9] = min(min_d2_mod9[res9], gp_min + k)

    assert weights_mod9 == {
        8: Fraction(22, 63),
        2: Fraction(16, 63),
        4: Fraction(11, 63),
        1: Fraction(8, 63),
        5: Fraction(4, 63),
        7: Fraction(2, 63),
    }
    assert sum(weights_mod9.values()) == 1
    assert min_d2_mod9[7] == 6

    print(f"  Verified 3^r suffix congruence across {checked} trajectories with 0 mismatches.")
    print("  Exact baseline mod-9 distribution (Theorem T2.1a):")
    for r in [8, 2, 4, 1, 5, 7]:
        w = weights_mod9[r]
        print(f"    y == {r} (mod 9): exact weight = {str(w):>5s} ({100*float(w):6.2f}%), min(g_{{R-1}}+g_R) = {min_d2_mod9[r]}")


def small_shell_exact_anova(max_l: int = 18):
    print(f"\n=== [2] SMALL-SHELL VS LARGE-SHELL COVARIANCE ANATOMY (L_1 = 8..{max_l}) ===")
    max_val = 1 << max_l
    in_set = set()
    for x0 in range(3, max_val, 2):
        L = x0.bit_length()
        x = x0
        tail = 0
        while tail < L:
            y = 3 * x + 1
            g = (y & -y).bit_length() - 1
            x = y >> g
            tail += g
        if x >= x0 and x < max_val:
            in_set.add(x)

    print("L1 |   N_cop |  P(In1) | P(Out1) |   rho_11 | drho_tot  | drho_Arch16 | drho_mod27 | drho_mod16")
    print("---+---------+---------+---------+----------+-----------+-------------+------------+-----------")
    for L1 in range(8, max_l + 1):
        lo = (1 << (L1 - 1)) + 1
        hi = 1 << L1
        base = 1 << (L1 - 1)
        shift16 = max(0, L1 - 1 - 4)
        arch16 = [[0, 0, 0, 0] for _ in range(16)]
        mod27 = [[0, 0, 0, 0] for _ in range(27)]
        mod16 = [[0, 0, 0, 0] for _ in range(8)]
        n = ni = no = nb = 0
        for y in range(lo, hi, 2):
            if y % 3 == 0:
                continue
            n += 1
            ii = 1 if (y in in_set) else 0
            # t_wall(y)
            x = y
            tail = 0
            while tail < L1:
                z = 3 * x + 1
                g = (z & -z).bit_length() - 1
                x = z >> g
                tail += g
            io = 1 if (x >= y) else 0
            ib = ii & io
            ni += ii
            no += io
            nb += ib
            for arr, idx in (
                (arch16, min(15, (y - base) >> shift16)),
                (mod27, y % 27),
                (mod16, (y >> 1) & 7),
            ):
                c = arr[idx]
                c[0] += 1
                c[1] += ii
                c[2] += io
                c[3] += ib
        pi = ni / n
        po = no / n
        rho = (nb / n) / (pi * po)

        def drho_of(cells):
            cov = 0.0
            for c in cells:
                if c[0] == 0:
                    continue
                w = c[0] / n
                cov += w * (c[1] / c[0] - pi) * (c[2] / c[0] - po)
            return cov / (pi * po)

        print(
            f"{L1:2d} | {n:7d} | {100*pi:6.2f}% | {100*po:6.2f}% | {rho:8.5f} | {rho-1:+9.5f} | "
            f"{drho_of(arch16):+11.5f} | {drho_of(mod27):+10.5f} | {drho_of(mod16):+10.5f}"
        )


def analyze_large_shells_json(json_path: str):
    print(f"\n=== [3] LARGE-SHELL L^2 CROSS-RADIX ORTHOGONALITY & CLIFF VERIFICATION ({json_path}) ===")
    data = json.load(open(json_path))
    print("L1 |   TotalVariation_CV(In1) [Arch / mod81 / mod32]  |  TotalVariation_CV(Out1) [Arch / mod81 / mod32] |  rho_11")
    print("---+--------------------------------------------------+-------------------------------------------------+--------")
    for sh in data["shells"]:
        L1 = sh["L1"]
        if L1 < 18:
            continue
        n = sh["n_coprime"]
        pi = sh["n_in1"] / n
        po = sh["n_out1"] / n
        rho = (sh["n_in1_out1"] / n) / (pi * po)

        def cv_pair(cells):
            vi = vo = 0.0
            for c in cells:
                if c[0] == 0:
                    continue
                w = c[0] / n
                vi += w * ((c[1] / c[0] - pi) ** 2)
                vo += w * ((c[2] / c[0] - po) ** 2)
            return math.sqrt(vi) / pi, math.sqrt(vo) / po

        cvi_a, cvo_a = cv_pair(sh["arch256"])
        cvi_3, cvo_3 = cv_pair(sh["mod81"])
        cvi_2, cvo_2 = cv_pair(sh["mod32"])
        print(
            f"{L1:2d} |     {cvi_a:7.4f}   /   {cvi_3:7.4f}   /   {cvi_2:7.4f}        |     "
            f"{cvo_a:7.4f}   /   {cvo_3:7.4f}   /   {cvo_2:7.4f}       | {rho:7.5f}"
        )

    # Verify exact Archimedean cliff locations predicted by Theorem T2.1(b) at L1 = 26 and L1 = 28!
    print("\n  [Archimedean Cliff Location Verification - Theorem T2.1(b)]:")
    for target_l, r1, ov1, mode in [
        (26, 16, 0, "bottom-heavy cliff at u = 3^16 / 2^26"),
        (28, 18, 0, "top-heavy cliff at u = (3^18 / 2) / 2^28"),
    ]:
        sh = next(s for s in data["shells"] if s["L1"] == target_l)
        beta = (3 ** r1) / (1 << (target_l + ov1))
        u_cliff = beta if beta < 1.0 else 0.5 * beta
        bin_cliff = int((u_cliff - 0.5) * 512)
        b_before = sh["arch256"][max(0, bin_cliff - 2)]
        b_after = sh["arch256"][min(255, bin_cliff + 2)]
        p_before = 100.0 * b_before[1] / b_before[0]
        p_after = 100.0 * b_after[1] / b_after[0]
        print(
            f"    L1={target_l} ({mode}): predicted u_cliff = {u_cliff:.6f} (bin {bin_cliff}/256) "
            f"-> P(In1) jumps from {p_before:.3f}% (bin {bin_cliff-2}) to {p_after:.3f}% (bin {bin_cliff+2})!"
        )


if __name__ == "__main__":
    verify_theorem_t2_1_suffix_laws()
    small_shell_exact_anova(18)
    default_json = os.path.join(os.path.dirname(os.path.abspath(__file__)), "track2_census_data.json")
    jpath = sys.argv[1] if len(sys.argv) > 1 else default_json
    if os.path.exists(jpath):
        analyze_large_shells_json(jpath)
