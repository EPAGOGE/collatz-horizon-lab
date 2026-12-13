#!/usr/bin/env python3
"""
Track U1 — Exact Non-Tautological Cross-Radix Torus Decomposition & O(L^2) DP Verifier.

Verifies:
1. 0 mismatches between CRT Torus Slit Count N_2 and ground-truth 2-wall Collatz trajectories
   across ALL strata (L_0, R_1, ov_1) -> (L_1, R_2) for L_0 in {8, 10, 12}, plus Theorem M1
   (3^{R_1} > 2^{L_0 + ov_1} holds for 100% of Wall-1 climbers y_1 > x_0).
2. O(L^2) probability-normalized DP recurrences P(L_0-1, R_1-1) = Phi_3(u_3) and
   Q(L_1-1, R_2-1) = Phi_2(u_2) match brute-force subset enumeration to < 1e-15 (<< 1e-13).
3. Full M-mode Weyl-Fourier slit sum over Z/MZ reproduces the exact integer count N_2 to < 1e-11
   (<< 1e-9) on L_0 = L_1 = 8, 10, 12, and verifies the 4-part orthogonal Fourier decomposition:
     - Part 1: DC + Parity Main Term (u_3 = 0, u_2 in {0, 2^{L_1-1}})
     - Part 2: Pure 3-Adic Axis Modes (u_3 != 0, u_2 in {0, 2^{L_1-1}})
     - Part 3: Pure 2-Adic Axis Modes (u_3 = 0, u_2 notin {0, 2^{L_1-1}})
     - Part 4: True Mixed Cross-Radix Modes (u_3 != 0, u_2 notin {0, 2^{L_1-1}})
"""

import cmath
import math
import time
from collections import Counter
from itertools import combinations


def wall_step(x: int, L: int):
    """Execute one Collatz wall of 2-adic threshold L starting at odd x in S_L."""
    s = 0
    R = 0
    cur = x
    S_list = []
    while s < L:
        S_list.append(s)
        R += 1
        v = 3 * cur + 1
        tz = (v & -v).bit_length() - 1
        s += tz
        cur = v >> tz
    return R, s - L, cur, tuple(S_list)


def slit_bounds(R1: int, ov1: int, L1: int):
    """Exact integer bounds [lo, hi] of I_slit = [2^{L1-1}, 2^{L1}) cap (3^{R1}/2^{1+ov1}, 3^{R1}/2^{ov1})."""
    P3 = 3 ** R1
    lo = max(1 << (L1 - 1), (P3 >> (1 + ov1)) + 1)
    hi = min((1 << L1) - 1, (P3 - 1) >> ov1)
    return lo, hi


def slit_odd_ap(lo: int, hi: int):
    """Return (lo_odd, hi_odd, n_odd) for I_slit cap Odd."""
    if lo > hi:
        return 1, -1, 0
    lo_odd = lo if (lo & 1) else (lo + 1)
    hi_odd = hi if (hi & 1) else (hi - 1)
    if lo_odd > hi_odd:
        return 1, -1, 0
    return lo_odd, hi_odd, ((hi_odd - lo_odd) >> 1) + 1


def phi3_dp(L0: int, R1: int, u3: int) -> complex:
    """Exact O(L0 * R1) probability-normalized DP for Phi_3(u_3). Zero overflow at any L."""
    u3 %= 3 ** R1
    if u3 == 0:
        return 1.0 + 0.0j
    dp = [0.0j] * R1
    dp[0] = cmath.exp(2j * math.pi * (u3 % 3) / 3.0)
    pow3 = [3 ** k for k in range(R1 + 1)]
    two_pi_j = 2j * math.pi
    for m in range(1, L0):
        u3_p2 = u3 << m
        j_max = min(m, R1 - 1)
        j_min = max(1, (R1 - 1) - (L0 - 1 - m))
        inv_m = 1.0 / m
        for j in range(j_max, j_min - 1, -1):
            mod3 = pow3[j + 1]
            phase = cmath.exp(two_pi_j * (u3_p2 % mod3) / mod3)
            dp[j] = ((m - j) * inv_m) * dp[j] + (j * inv_m) * dp[j - 1] * phase
    return dp[R1 - 1]


def phi2_dp(L1: int, R2: int, u2: int) -> complex:
    """
    Exact O(L1 * R2) probability-normalized DP for Phi_2(u_2),
    where u_2 = (-k * 3^{-(R1 + R2)}) mod 2^{L1}.
    Note k * X(H_2) == u_2 * C_{H_2} / 2^{L1} (mod 1).
    """
    P2 = 1 << L1
    mask = P2 - 1
    u2 &= mask
    if u2 == 0:
        return 1.0 + 0.0j
    if u2 == (1 << (L1 - 1)):
        return -1.0 + 0.0j
    pow3 = [pow(3, R2 - 1 - j, P2) for j in range(R2)]
    two_pi_over_P2 = 2j * math.pi / P2
    dp = [0.0j] * R2
    dp[0] = cmath.exp(two_pi_over_P2 * ((u2 * pow3[0]) & mask))
    for m in range(1, L1):
        j_max = min(m, R2 - 1)
        j_min = max(1, (R2 - 1) - (L1 - 1 - m))
        inv_m = 1.0 / m
        for j in range(j_max, j_min - 1, -1):
            rem = ((u2 * pow3[j]) << m) & mask
            phase = cmath.exp(two_pi_over_P2 * rem)
            dp[j] = ((m - j) * inv_m) * dp[j] + (j * inv_m) * dp[j - 1] * phase
    return dp[R2 - 1]


def verify_bijection_all_strata(L0: int):
    """Exhaustively check EVERY odd x0 in S_{L0} across ALL target shells L1 and strata."""
    t0 = time.time()
    true_counts = Counter()
    l1_set = set()
    ov1_max = 0
    climber_m1_violations = 0
    total_trajectories = 0

    for x0 in range((1 << (L0 - 1)) + 1, 1 << L0, 2):
        total_trajectories += 1
        R1, ov1, y1, _ = wall_step(x0, L0)
        if y1 > x0 and not (3 ** R1 > (1 << (L0 + ov1))):
            climber_m1_violations += 1
        L1 = y1.bit_length()
        R2, _, _, _ = wall_step(y1, L1)
        true_counts[(L1, R1, ov1, R2)] += 1
        l1_set.add(L1)
        if ov1 > ov1_max:
            ov1_max = ov1

    c_map_by_L1 = {}
    for L1 in sorted(l1_set):
        P2 = 1 << L1
        c_to_R2 = {}
        for R2 in range(1, L1 + 1):
            inv3_w2 = pow(3, -R2, P2)
            pow3 = [3 ** (R2 - 1 - j) for j in range(R2)]
            for rest2 in combinations(range(1, L1), R2 - 1):
                CH2 = pow3[0] + sum(pow3[j + 1] * (1 << rest2[j]) for j in range(R2 - 1))
                c = (-CH2 * inv3_w2) % P2
                assert (c & 1) == 1, "c(H2) must be odd!"
                assert c not in c_to_R2, "c(H2) collision!"
                c_to_R2[c] = R2
        assert len(c_to_R2) == (1 << (L1 - 1)), f"Expected 2^(L1-1) odd residues, got {len(c_to_R2)}"
        c_map_by_L1[L1] = c_to_R2

    torus_counts = Counter()
    strata_checked = 0
    for R1 in range(1, L0 + 1):
        P3 = 3 ** R1
        pow3 = [3 ** (R1 - 1 - j) for j in range(R1)]
        CH1_list = [
            pow3[0] + sum(pow3[j + 1] * (1 << rest1[j]) for j in range(R1 - 1))
            for rest1 in combinations(range(1, L0), R1 - 1)
        ]
        for ov1 in range(0, ov1_max + 2):
            inv2_w1 = pow(2, -(L0 + ov1), P3)
            r_list = [(ch1 * inv2_w1) % P3 for ch1 in CH1_list]
            for L1 in sorted(l1_set):
                lo, hi = slit_bounds(R1, ov1, L1)
                strata_checked += L1
                if lo > hi:
                    continue
                P2 = 1 << L1
                M = P3 * P2
                alpha2 = pow(P2, -1, P3)
                alpha3 = pow(P3, -1, P2)
                c_to_R2 = c_map_by_L1[L1]
                if L0 <= 10 and L1 <= 10:
                    y_parts = [((r * alpha2) % P3) * P2 for r in r_list]
                    for c, R2 in c_to_R2.items():
                        x_part = ((c * alpha3) % P2) * P3
                        for yp in y_parts:
                            y_crt = (yp + x_part) % M
                            if lo <= y_crt <= hi:
                                torus_counts[(L1, R1, ov1, R2)] += 1
                else:
                    for r in r_list:
                        first = lo + ((r - lo) % P3)
                        for n in range(first, hi + 1, P3):
                            if (n & 1) == 1:
                                c = n % P2
                                y_crt = ((((r * alpha2) % P3) * P2) + (((c * alpha3) % P2) * P3)) % M
                                assert y_crt == n
                                R2 = c_to_R2[c]
                                torus_counts[(L1, R1, ov1, R2)] += 1

    mismatches = 0
    all_keys = set(true_counts.keys()) | set(torus_counts.keys())
    for key in all_keys:
        if true_counts[key] != torus_counts[key]:
            mismatches += 1
            print(f"  [MISMATCH] key={key}: true={true_counts[key]} vs torus={torus_counts[key]}")

    dt = time.time() - t0
    print(
        f"[Bijection L0={L0:2d}] trajectories={total_trajectories:4d}, "
        f"torus_sum={sum(torus_counts.values()):4d}, strata_checked={strata_checked:5d}, "
        f"mismatches={mismatches}, climber_M1_violations={climber_m1_violations} ({dt:.2f}s)"
    )
    assert mismatches == 0
    assert climber_m1_violations == 0
    assert sum(torus_counts.values()) == total_trajectories


def verify_dp_and_weyl_identity(L0: int, R1: int, ov1: int, L1: int, R2: int):
    """
    Verify:
      (a) O(L^2) DP vs brute-force subset enumeration (< 1e-13),
      (b) Full M-mode Weyl-Fourier sum over Z/MZ reproduces exact integer N_2 (< 1e-9),
      (c) Exact 4-part Fourier decomposition matches combinatorial 1-wall marginals.
    """
    t0 = time.time()
    P3 = 3 ** R1
    P2 = 1 << L1
    M = P3 * P2
    M_half = M >> 1
    N_H1 = math.comb(L0 - 1, R1 - 1)
    N_H2 = math.comb(L1 - 1, R2 - 1)

    inv2_u3 = pow(2, -(L0 + L1 + ov1), P3)
    inv3_u2 = pow(3, -(R1 + R2), P2)
    alpha2 = pow(P2, -1, P3)
    alpha3 = pow(P3, -1, P2)
    inv2_w1 = pow(2, -(L0 + ov1), P3)
    inv3_w2 = pow(3, -R2, P2)

    pow3_1 = [3 ** (R1 - 1 - j) for j in range(R1)]
    r_list = []
    Y_num = []
    for rest in combinations(range(1, L0), R1 - 1):
        CH1 = pow3_1[0] + sum(pow3_1[j + 1] * (1 << rest[j]) for j in range(R1 - 1))
        r = (CH1 * inv2_w1) % P3
        r_list.append(r)
        Y_num.append((r * alpha2) % P3)

    pow3_2 = [3 ** (R2 - 1 - j) for j in range(R2)]
    c_list = []
    X_num = []
    for rest in combinations(range(1, L1), R2 - 1):
        CH2 = pow3_2[0] + sum(pow3_2[j + 1] * (1 << rest[j]) for j in range(R2 - 1))
        c = (-CH2 * inv3_w2) % P2
        c_list.append(c)
        X_num.append((c * alpha3) % P2)

    test_ks = sorted({0, 1, 2, 3, 5, 11, 37, P3 - 1, P3, P3 + 1, P2 - 1, P2, P2 + 1,
                      M // 4, M_half - 1, M_half, M_half + 1, M - 7, M - 1})
    max_dp_err3 = 0.0
    max_dp_err2 = 0.0
    for k in test_ks:
        u3 = (k * inv2_u3) % P3
        u2 = (-k * inv3_u2) % P2
        bf3 = sum(cmath.exp(2j * math.pi * ((k * yn) % P3) / P3) for yn in Y_num) / N_H1
        bf2 = sum(cmath.exp(2j * math.pi * ((k * xn) % P2) / P2) for xn in X_num) / N_H2
        dp3 = phi3_dp(L0, R1, u3)
        dp2 = phi2_dp(L1, R2, u2)
        max_dp_err3 = max(max_dp_err3, abs(bf3 - dp3))
        max_dp_err2 = max(max_dp_err2, abs(bf2 - dp2))

    phi3_tab = [0.0j] * P3
    phi3_tab[0] = 1.0 + 0.0j
    for u3 in range(1, (P3 + 1) // 2):
        val = phi3_dp(L0, R1, u3)
        phi3_tab[u3] = val
        phi3_tab[P3 - u3] = val.conjugate()

    phi2_tab = [0.0j] * P2
    phi2_tab[0] = 1.0 + 0.0j
    phi2_tab[P2 >> 1] = -1.0 + 0.0j
    for u2 in range(1, P2 >> 1):
        val = phi2_dp(L1, R2, u2)
        phi2_tab[u2] = val
        phi2_tab[P2 - u2] = val.conjugate()

    lo, hi = slit_bounds(R1, ov1, L1)
    lo_odd, hi_odd, n_odd = slit_odd_ap(lo, hi)

    c_set = set(c_list)
    N1_in = 0
    N2_exact = 0
    for r in r_list:
        if lo <= hi:
            first = lo + ((r - lo) % P3)
            for n in range(first, hi + 1, P3):
                if (n & 1) == 1:
                    N1_in += 1
                    if (n % P2) in c_set:
                        N2_exact += 1
    N1_out_slit = sum(1 for c in c_list if lo <= c <= hi)

    part1 = 0.0
    part2 = 0.0
    part3 = 0.0
    part4 = 0.0

    scale = (N_H1 * N_H2) / float(M_half)
    if n_odd > 0:
        part1 = scale * n_odd
        center_num = lo_odd + n_odd - 1
        pi_over_Mhalf = math.pi / M_half
        two_pi_center_over_M = -2.0 * math.pi * center_num / M
        mask2 = P2 - 1
        half2 = P2 >> 1

        u3 = 0
        u2 = 0
        k_quarter = M >> 2
        for k in range(1, k_quarter + 1):
            u3 += inv2_u3
            if u3 >= P3:
                u3 -= P3
            u2 = (u2 - inv3_u2) & mask2

            ang = k * pi_over_Mhalf
            mag = math.sin(ang * n_odd) / math.sin(ang)
            theta = k * two_pi_center_over_M
            w_odd = complex(mag * math.cos(theta), mag * math.sin(theta))

            term = (w_odd * phi3_tab[u3] * phi2_tab[u2]).real
            mult = 1.0 if (k == k_quarter and (M_half & 1) == 0) else 2.0
            contrib = scale * mult * term

            is_u2_axis = (u2 == 0 or u2 == half2)
            if u3 == 0:
                if is_u2_axis:
                    part1 += contrib
                else:
                    part3 += contrib
            else:
                if is_u2_axis:
                    part2 += contrib
                else:
                    part4 += contrib

    total_weyl = part1 + part2 + part3 + part4
    err_N2 = abs(total_weyl - N2_exact)

    comb_part1 = (n_odd / (P3 * (1 << (L1 - 1)))) * N_H1 * N_H2
    comb_p1_p2 = N1_in * (N_H2 / float(1 << (L1 - 1)))
    comb_p1_p3 = (N_H1 / float(P3)) * N1_out_slit

    err_p1 = abs(part1 - comb_part1)
    err_p12 = abs((part1 + part2) - comb_p1_p2)
    err_p13 = abs((part1 + part3) - comb_p1_p3)

    raw_err = 0.0
    if M <= 100_000 and lo <= hi:
        n_full = hi - lo + 1
        center_full = lo + hi
        raw_sum = (N_H1 * N_H2) * (n_full / float(M))
        for k in range(1, M):
            u3 = (k * inv2_u3) % P3
            u2 = (-k * inv3_u2) & (P2 - 1)
            ang = math.pi * k / M
            mag = math.sin(ang * n_full) / math.sin(ang)
            theta = -math.pi * k * center_full / M
            w_full = complex(mag * math.cos(theta), mag * math.sin(theta))
            raw_sum += ((N_H1 * N_H2) / float(M)) * (w_full * phi3_tab[u3] * phi2_tab[u2]).real
        raw_err = abs(raw_sum - N2_exact)

    dt = time.time() - t0
    print(
        f"[Weyl ({L0},{R1},{ov1})->({L1},{R2})] M={M:,}, N2={N2_exact} | "
        f"Part1(Main)={part1:.6f}, Part2(3-adic)={part2:+.6f}, Part3(2-adic)={part3:+.6f}, Part4(Mixed)={part4:+.6f} | "
        f"sum={total_weyl:.10f} (err={err_N2:.2e}, dp_err=({max_dp_err3:.1e},{max_dp_err2:.1e}), "
        f"part_errs=({err_p1:.1e},{err_p12:.1e},{err_p13:.1e})"
        + (f", rawM_err={raw_err:.1e}" if M <= 100_000 else "")
        + f") [{dt:.2f}s]"
    )
    assert max_dp_err3 < 1e-13 and max_dp_err2 < 1e-13
    assert err_N2 < 1e-9
    assert err_p1 < 1e-11 and err_p12 < 1e-10 and err_p13 < 1e-10


if __name__ == "__main__":
    print("=== STEP 1: Exhaustive 2-Wall Trajectory vs CRT Torus Slit Bijection Verification ===")
    for L0 in (8, 10, 12):
        verify_bijection_all_strata(L0)

    print("\n=== STEP 2: O(L^2) DP vs Brute-Force & Full M-Mode 4-Part Weyl-Fourier Identity ===")
    test_strata = [
        (8, 6, 0, 8, 6),
        (8, 5, 0, 8, 5),
        (8, 6, 1, 8, 6),
        (10, 7, 1, 10, 7),
        (10, 6, 0, 10, 6),
        (12, 8, 0, 12, 8),
    ]
    for params in test_strata:
        verify_dp_and_weyl_identity(*params)
    print("\nALL TRACK U1 PYTHON VERIFICATIONS PASSED WITH ZERO MISMATCHES!")
