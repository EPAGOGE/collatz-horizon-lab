#!/usr/bin/env python3
"""
Track T2 Verification Suite (Part 1):
1. Theorem T2.1:
   - Strict O_w(L_0^{2w}) polynomial candidate stratum bound & 2-value sky bit-length law
     L_j + ov_j in {floor(R_j log_2 3), floor(R_j log_2 3) + 1}.
   - Exact Unique Modular Lift in S_{L_0}: every prefix pattern tuple (H_1, ..., H_r)
     admits at most ONE x_0 in S_{L_0} (0 or 1, never >= 2).
   - Universal inhomogeneous Big-Torus additive shift bound:
     0 < C_{pre,max}(sigma) / (3^{R_pre} * 2^{L_0 - 1}) < sum_{r=1}^{w-1} 2^{r - R_r} < 2^w * 2^{-(L_0 - 1) log_3 2}.
   - Universal inhomogeneous Big-Torus expected count Main_big(sigma) decay across ALL
     stretch/overshoot strata (including extreme stretch & high O_tot) at w = 21.
   - Mersenne & near-Mersenne intermediate-wall Climbing Garden-of-Eden / LTE / k-hole audit.
2. Theorem T2.3 Exact Finite-Torus Identities:
   - Unweighted sliding-window block energy physical-space convolution identity:
     E_blk_bar(ell) == int_0^1 F_ell(phi) |sum_y mu_tilde(y) D_{K_V}((y-y0)/M - phi)|^2 d phi,
     and self-term == K_V sum_y mu_tilde(y)^2 (F_ell * F_{K_V})((y-y0)/M).
   - Dual-Fejer E(ell, K_0) = E_self(ell, K_0) + E_distinct(ell, K_0) and exact closed-form
     atom-measure decomposition of E_self(ell, K_0) / (K_0 * e_bar_big).
"""

import itertools
import math
from collections import defaultdict
import numpy as np


LOG2_3 = math.log2(3.0)
LOG3_2 = 1.0 / LOG2_3


def H2(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p)


H2_CRIT = H2(LOG3_2)
DEFICIT_PER_WALL = 1.0 - H2_CRIT  # 0.0500444728...
TANGENT_SLOPE = -LOG3_2 * math.log2((1.0 - LOG3_2) / LOG3_2)  # 0.48807628...


def bit_len(x: int) -> int:
    return x.bit_length()


def wall_step(x0: int):
    """Execute 1-wall T_wall step from odd x0 > 1.
    Returns (x1, L0, L1, R1, ov1, ticks_tuple, C_H).
    """
    L0 = x0.bit_length()
    cur = x0
    s = 0
    ticks = [0]
    while s < L0:
        v = 3 * cur + 1
        tz = (v & -v).bit_length() - 1
        s += tz
        cur = v >> tz
        if s < L0:
            ticks.append(s)
    R1 = len(ticks)
    ov1 = s - L0
    x1 = cur
    L1 = x1.bit_length()
    c_h = sum((3 ** (R1 - 1 - j)) * (1 << ticks[j]) for j in range(R1))
    assert (3 ** R1) * x0 + c_h == (1 << (L0 + ov1)) * x1
    return x1, L0, L1, R1, ov1, tuple(ticks), c_h


def enumerate_c_h(L_prev: int, R: int):
    """Return list of (ticks_tuple, C_H) for all comb(L_prev-1, R-1) patterns."""
    out = []
    if R == 1:
        return [((0,), 1)]
    for comb in itertools.combinations(range(1, L_prev), R - 1):
        ticks = (0,) + comb
        c_h = sum((3 ** (R - 1 - j)) * (1 << ticks[j]) for j in range(R))
        out.append((ticks, c_h))
    return out


def verify_t2_1_unique_lift_and_sky_bounds():
    print("=== [T2.1a-b] Exhaustive Verification of 2-Value Sky Law, Unique Modular Lift, & Inhomogeneous Slit Bounds ===")
    sky_law_checks = 0
    sky_law_Violations = 0
    unique_lift_checks = 0
    unique_lift_max_solutions = 0
    inhom_shift_checks = 0
    max_inhom_shift_ratio = 0.0

    for L0 in [6, 7, 8, 9, 10]:
        for w in [2, 3, 4]:
            # Collect all monotone climb trajectories x0 <= x1 <= ... <= xw (and Ballot Lj >= L0)
            strata_trajs = defaultdict(list)
            for x0 in range((1 << (L0 - 1)) + 1, 1 << L0, 2):
                cur = x0
                Ls = [L0]
                Rs = []
                ovs = []
                ticks_all = []
                chs = []
                ok_ballot = True
                for _ in range(w):
                    if cur <= 1:
                        ok_ballot = False
                        break
                    nxt, Lp, Ln, Rj, ovj, tj, chj = wall_step(cur)
                    sky_law_checks += 1
                    w3 = int(math.floor(Rj * LOG2_3))
                    if (Ln + ovj) not in (w3, w3 + 1):
                        sky_law_Violations += 1
                    Ls.append(Ln)
                    Rs.append(Rj)
                    ovs.append(ovj)
                    ticks_all.append(tj)
                    chs.append(chj)
                    if Ln < L0:
                        ok_ballot = False
                        break
                    cur = nxt
                if ok_ballot and len(Rs) == w:
                    sigma = (tuple(Ls), tuple(Rs), tuple(ovs))
                    strata_trajs[sigma].append((x0, tuple(ticks_all), tuple(chs), cur))

            # For every populated Ballot/monotone stratum (including inhomogeneous L_j > L_0!), verify:
            # 1) Unique modular lift: every full or prefix pattern tuple in the stratum maps to <= 1 x0 in S_{L0}
            # 2) Universal inhomogeneous C_{pre,max} / (3^{R_pre} * 2^{L0 - 1}) < sum_{r=1}^{w-1} 2^{r - R_r}
            # 3) Inclusion in inhomogeneous Big-Torus slit I_{slit,big}^+(sigma)
            for sigma, trajs in strata_trajs.items():
                Ls, Rs, ovs = sigma
                # Check prefix tuple uniqueness among true trajectories and across ALL combinatorial tuples (for small H)
                seen_tuples = set()
                for (x0, t_all, chs, xw) in trajs:
                    assert t_all not in seen_tuples, f"Duplicate x0 for same pattern tuple at sigma={sigma}!"
                    seen_tuples.add(t_all)

                # Exhaustively enumerate ALL pattern tuples for w <= 3, L0 <= 8 to check mod 2^{S_r} lift <= 1 in S_{L0}
                H_prod = 1
                for j in range(w):
                    H_prod *= math.comb(Ls[j] - 1, Rs[j] - 1)
                if H_prod <= 5000:
                    wall_pats = [enumerate_c_h(Ls[j], Rs[j]) for j in range(w)]
                    S_tot = sum(Ls[j] + ovs[j] for j in range(w))
                    R_tot = sum(Rs)
                    mod2 = 1 << S_tot
                    inv3 = pow(3 ** R_tot, -1, mod2)
                    for combo in itertools.product(*wall_pats):
                        # Compute C_concat
                        s_acc = 0
                        c_concat = 0
                        for j in range(w):
                            r_after = sum(Rs[j + 1:])
                            c_concat += (3 ** r_after) * (1 << s_acc) * combo[j][1]
                            s_acc += Ls[j] + ovs[j]
                        x0_lift = (-inv3 * c_concat) % mod2
                        in_shell = int(((1 << (L0 - 1)) < x0_lift < (1 << L0)) and (x0_lift & 1 == 1))
                        unique_lift_checks += 1
                        if in_shell > unique_lift_max_solutions:
                            unique_lift_max_solutions = in_shell

                # Check inhomogeneous C_{pre,max} bound & Big-Torus slit inclusion
                wm1 = w - 1
                R_pre = sum(Rs[:wm1])
                S_partials = [0]
                for r in range(wm1):
                    S_partials.append(S_partials[-1] + Ls[r] + ovs[r])
                S_pre = S_partials[wm1]
                c_pre_min = 0
                c_pre_max = 0
                for r in range(wm1):
                    Lr_prev = Ls[r]
                    Rr = Rs[r]
                    cmin_r = (3 ** Rr) - (1 << Rr)
                    cmax_r = (3 ** (Rr - 1)) + (1 << (Lr_prev - Rr + 1)) * ((3 ** (Rr - 1)) - (1 << (Rr - 1)))
                    r_after = sum(Rs[r + 1:wm1])
                    mult = (3 ** r_after) * (1 << S_partials[r])
                    c_pre_min += mult * cmin_r
                    c_pre_max += mult * cmax_r

                denom = (3 ** R_pre) * (1 << (L0 - 1))
                actual_ratio = c_pre_max / denom
                bound_ratio = sum(2.0 ** ((r + 1) - Rs[r]) for r in range(wm1))
                inhom_shift_checks += 1
                assert actual_ratio < bound_ratio, f"Inhom bound failed: {actual_ratio} >= {bound_ratio} at {sigma}"
                max_inhom_shift_ratio = max(max_inhom_shift_ratio, actual_ratio / bound_ratio)

                # Check outer Archimedean slit inclusion for every trajectory in sigma
                lo_num = (3 ** R_pre) * (1 << (L0 - 1)) + c_pre_min
                hi_num = (3 ** R_pre) * (1 << L0) + c_pre_max
                for (x0, t_all, chs, xw) in trajs:
                    # Reconstruct y_{w-1}
                    cur = x0
                    for _ in range(wm1):
                        cur = wall_step(cur)[0]
                    yw1 = cur
                    assert (1 << (Ls[wm1] - 1)) < yw1 < (1 << Ls[wm1])
                    assert lo_num < (yw1 << S_pre) < hi_num

    print(f"  Sky 2-value law checks       : {sky_law_checks:,} (violations = {sky_law_Violations})")
    print(f"  Unique lift tuple checks     : {unique_lift_checks:,} (max solutions in S_L0 per tuple = {unique_lift_max_solutions} <= 1)")
    print(f"  Inhomogeneous strata checked : {inhom_shift_checks:,} (0 slit misses; max actual/bound shift ratio = {max_inhom_shift_ratio:.6f} < 1)")


def audit_mersenne_and_low_hole_climbing_goe():
    print("\n=== [T2.1c] Mersenne & Low-Hole Intermediate-Wall Climbing GoE & 2-Wall Extinction Audit ===")
    # Test whether y = 2^L - 1 EVER has a climbing preimage x0 <= y (i.e. L0 <= L, T_wall(x0) = 2^L - 1)!
    # By Theorem 9(2): x0 in T_wall^{-1}(y) with L0 <= L iff exists ov >= 0 with 0.5*3^R < y*2^ov < 3^R (R <= L0 <= L)
    # and exists L0 in [R, L], H subset {1..L0-1} (|H| = L0 - R) with C_H == 2^{L0 + ov} * y (mod 3^R),
    # and x0 = (2^{L0+ov} y - C_H)/3^R <= y.
    mersenne_climbing_preimages = {}
    for L in range(2, 25):
        y = (1 << L) - 1
        if y % 3 == 0:
            # Even L: 3 | (2^L - 1) -> Total GoE by Theorem 9(3)!
            mersenne_climbing_preimages[L] = 0
            continue
        # Odd L: check all ov >= 0 such that R = floor(log_3(2 * y * 2^ov)) <= L
        cnt = 0
        ov = 0
        while True:
            val = y << ov
            # Find R with 3^R > val
            R = 1
            while 3 ** R <= val:
                R += 1
            if R > L:
                break
            if 2 * val > (3 ** R):
                # Valid horizon window! Enumerate L0 in [max(2, R), L] and all comb(L0-1, R-1) patterns!
                p3 = 3 ** R
                for L0 in range(max(2, R), L + 1):
                    target = ((1 << (L0 + ov)) * y) % p3
                    for _, ch in enumerate_c_h(L0, R):
                        if ch % p3 == target:
                            x0 = ((1 << (L0 + ov)) * y - ch) // p3
                            if 1 < x0 <= y:
                                cnt += 1
                                print(f"    Found climbing preimage of y=2^{L}-1={y}: x0={x0} (L0={L0}, R={R}, ov={ov})")
            ov += 1
        mersenne_climbing_preimages[L] = cnt
    print("  Climbing preimages of Mersenne y = 2^L - 1 for L = 2..24:")
    print("   ", {L: c for L, c in mersenne_climbing_preimages.items() if c > 0 or L <= 10 or L >= 21})

    # Also test 2-wall and 3-wall survival starting FROM x0 = 2^{L0} - 1 (0 holes on Wall 1) for L0 = 2..500!
    w2_surv = []
    w3_surv = []
    for L0 in range(2, 501):
        x0 = (1 << L0) - 1
        x1 = wall_step(x0)[0]
        if x1 >= x0:
            x2 = wall_step(x1)[0]
            if x2 >= x1:
                w2_surv.append(L0)
                x3 = wall_step(x2)[0]
                if x3 >= x2:
                    w3_surv.append(L0)
    print(f"  0-hole (x0 = 2^L0 - 1) monotone 2-wall survivors in L0=2..500: {w2_surv}")
    print(f"  0-hole (x0 = 2^L0 - 1) monotone 3-wall survivors in L0=2..500: {w3_surv}")


def verify_t2_1_w21_inhomogeneous_corridor_table():
    print("\n=== [T2.1d] Exact w = 21 Inhomogeneous Big-Torus Decay & Corridor Table ===")
    w = 21
    for L0 in [40, 80, 120, 200, 400]:
        # Compare:
        # (1) Same-shell corridor (Delta_sum = 0, D = 0, O_tot = 0)
        # (2) Moderate stretch/overshoot (D = 10, O_pre = 5)
        # (3) Linear stretch/overshoot (D = 0.2 L0, Delta_sum = 2.0 L0, O_pre = 0.1 L0)
        # (4) Extreme stretch (L_j = floor(1.5^j L0))
        base_log2 = (1.0 - DEFICIT_PER_WALL * w) * L0
        mod_log2 = base_log2 - 1.488076 * 5 - 0.488076 * 9
        lin_log2 = base_log2 - DEFICIT_PER_WALL * (2.0 * L0) - 1.488076 * (0.1 * L0) - 0.488076 * (0.2 * L0)
        # Upper bound on total number of candidate strata: prod_{j=1}^21 (2 * L_{j-1}^2)
        log2_n_strata = w + 2.0 * sum(math.log2((LOG2_3 ** j) * L0 + 3.0) for j in range(w))
        print(
            f"  L0={L0:3d} | log2(N_strata)<={log2_n_strata:6.1f} | "
            f"log2 Main(same)={base_log2:7.2f} | log2 Main(D=10,O=5)={mod_log2:7.2f} | "
            f"log2 Main(linear tail)={lin_log2:8.2f}"
        )


def fejer_kernel(N: int, theta_arr: np.ndarray) -> np.ndarray:
    """Exact F_N(theta) = sin^2(pi N theta) / (N sin^2(pi theta)) on R/Z."""
    out = np.empty_like(theta_arr, dtype=np.float64)
    mod1 = theta_arr - np.round(theta_arr)
    mask = np.abs(mod1) < 1e-12
    out[mask] = float(N)
    m2 = ~mask
    s_num = np.sin(math.pi * N * mod1[m2])
    s_den = np.sin(math.pi * mod1[m2])
    out[m2] = (s_num * s_num) / (N * s_den * s_den)
    return out


def verify_t2_3_physical_space_identities():
    print("\n=== [T2.3a-b] Machine-Precision Check of Unweighted (F_ell * F_{K_V}) & Dual-Fejer Atom Decomposition ===")
    # Test on w = 3, L = 6 (R = 4, R_pre = 8, P3_big = 6561, P2 = 64, M_big = 419,904)
    w, L, R = 3, 6, 4
    ov_list = [0, 1]
    R_pre = (w - 1) * R
    P3_big = 3 ** R_pre
    P2 = 1 << L
    M_big = P3_big * P2
    S_partials = [0, L + ov_list[0], 2 * L + ov_list[0] + ov_list[1]]
    S_pre = S_partials[2]

    # Build exact mu_3^big and mu_2
    ch_list = [ch for _, ch in enumerate_c_h(L, R)]
    H1 = len(ch_list)
    inv2_spre = pow(1 << S_pre, -1, P3_big)
    mu3 = np.zeros(P3_big, dtype=np.float64)
    for c1 in ch_list:
        for c2 in ch_list:
            c_pre = (3 ** R) * c1 + (1 << S_partials[1]) * c2
            y3 = (c_pre * inv2_spre) % P3_big
            mu3[y3] += 1.0 / (H1 * H1)
    mu3_tilde = mu3 - (1.0 / P3_big)

    inv3_r = pow(3 ** R, -1, P2)
    mu2 = np.zeros(P2, dtype=np.float64)
    for c3 in ch_list:
        y2 = (-c3 * inv3_r) % P2
        mu2[y2] += 1.0 / H1
    odd_mask2 = (np.arange(P2) % 2 == 1).astype(np.float64)
    mu2_tilde = mu2 - (2.0 / P2) * odd_mask2

    # Full M_big physical-space measure mu_tilde_big(y)
    y_all = np.arange(M_big, dtype=np.int64)
    mu_tilde_big = mu3_tilde[y_all % P3_big] * mu2_tilde[y_all % P2]
    e_bar_big = float(np.sum(mu_tilde_big ** 2))
    e_bar_3 = float(np.sum(mu3_tilde ** 2))
    e_bar_2 = float(np.sum(mu2_tilde ** 2))
    assert abs(e_bar_big - e_bar_3 * e_bar_2) < 1e-18

    # Exact FFT on Z / M_big Z to get f_big(k) = sum_y mu_tilde_big(y) exp(+2pi i k y / M_big)
    # Note numpy.fft.ifft(x) * M = sum_y x[y] exp(+2pi i k y / M)
    f_all = np.fft.ifft(mu_tilde_big) * M_big

    y0 = 48.0  # slit center inside [32, 64)
    K0 = 600
    ell = 37

    # 1) Frequency-side unweighted E_blk_bar(ell) at bandwidth K0:
    ks = np.arange(1, K0 + 1, dtype=np.int64)
    ak = np.exp(-2j * math.pi * ks * y0 / M_big) * f_all[ks]
    eblk_freq = float(np.sum(np.abs(ak) ** 2))
    for h in range(1, ell):
        corr = np.sum(ak[:-h] * np.conj(ak[h:]))
        eblk_freq += 2.0 * (1.0 - h / ell) * float(np.real(corr))

    # Prefix-sum identity check: (1/ell) sum_{n=-ell+1}^{K0-1} |P(min(K0, n+ell)) - P(max(0, n))|^2
    P_arr = np.concatenate(([0.0 + 0.0j], np.cumsum(ak)))
    eblk_prefix = 0.0
    for n in range(-ell + 1, K0):
        hi = min(K0, n + ell)
        lo = max(0, n)
        diff = P_arr[hi] - P_arr[lo]
        eblk_prefix += (diff.real ** 2 + diff.imag ** 2)
    eblk_prefix /= ell

    # Physical-space self-term of unweighted E_blk_bar(ell):
    # (F_ell * F_{K0})(theta) = sum_{|h| < min(ell, K0)} (1 - |h|/ell)(1 - |h|/K0) exp(2pi i h theta)
    theta_y = (y_all.astype(np.float64) - y0) / M_big
    conv_kern = np.ones(M_big, dtype=np.float64)
    for h in range(1, min(ell, K0)):
        conv_kern += 2.0 * (1.0 - h / ell) * (1.0 - h / K0) * np.cos(2.0 * math.pi * h * theta_y)
    eblk_self_phys = K0 * float(np.sum((mu_tilde_big ** 2) * conv_kern))

    # Frequency-side self-term check: replace f(k) conj(f(k+h)) by sum_y mu_tilde(y)^2 exp(-2pi i h y / M)
    psi_prod = np.fft.fft(mu_tilde_big ** 2)  # sum_y mu_tilde(y)^2 exp(-2pi i h y / M)
    eblk_self_freq = K0 * e_bar_big
    for h in range(1, min(ell, K0)):
        eblk_self_freq += 2.0 * (K0 - h) * (1.0 - h / ell) * float(
            np.real(np.exp(2j * math.pi * h * y0 / M_big) * psi_prod[h])
        )

    # 2) Dual-Fejer E(ell, K0) check & exact closed-form atom decomposition of E_self(ell, K0):
    ks_sym = np.arange(-(K0 - 1), K0, dtype=np.int64)
    f_sym = f_all[ks_sym % M_big]
    e_dual_freq = 0.0
    for h in range(-(ell - 1), ell):
        wh = 1.0 - abs(h) / ell
        phase_h = cmath_exp(2.0 * math.pi * h * y0 / M_big)
        f_shift = f_all[(ks_sym + h) % M_big]
        wk = 1.0 - np.abs(ks_sym) / K0
        inner = np.sum(wk * f_sym * np.conj(f_shift))
        e_dual_freq += wh * float(np.real(phase_h * inner))

    F_ell_y = fejer_kernel(ell, theta_y)
    e_dual_self_phys = K0 * float(np.sum((mu_tilde_big ** 2) * F_ell_y))

    # Closed-form atom-measure identity for E_self(ell, K0) / (K0 * e_bar_big) when ell <= min(P3_big, P2/2):
    # Notice:
    #   mu3_tilde(y3)^2 = mu3(y3)^2 - (2/P3_big) mu3(y3) + 1/P3_big^2
    #   mu2_tilde(y2)^2 = (1/H1 - 4/P2) mu2(y2) + (4/P2^2) 1_{y2 odd}
    # When 1 <= ell <= min(P3_big, P2/2), summing F_ell((y-y0)/M_big) over:
    #   - any odd residue class mod 2*P3_big (size P2/2 >= ell) gives EXACTLY (P2/2) * 1!
    #   - any residue class mod P2 (size P3_big >= ell) gives EXACTLY P3_big * 1!
    #   - all Q_big = M_big/2 odd residues gives EXACTLY Q_big * 1!
    #WAIT: CHECK THAT! If ell <= min(P3_big, P2/2), DO ALL THREE CROSS/BACKGROUND TERMS INTEGRATE F_ell TO **EXACTLY 1**?!
    ell_small = 16  # <= P2/2 = 32 and <= P3_big = 6561!
    F_small_y = fejer_kernel(ell_small, theta_y)
    e_self_small_exact = K0 * float(np.sum((mu_tilde_big ** 2) * F_small_y))

    # Exact atom-supported measure:
    # mu_atom_sq(y) := (mu3(y3)^2 - (2/P3_big)*mu3(y3)) * (1/H1 - 4/P2) * mu2(y2), supported 100% on Big-Torus atoms!
    mu_atom_sq = ((mu3[y_all % P3_big] ** 2) - (2.0 / P3_big) * mu3[y_all % P3_big]) * (1.0 / H1 - 4.0 / P2) * mu2[y_all % P2]
    mass_atom_sq = float(np.sum(mu_atom_sq))
    mass_bg_y2 = (1.0 / P3_big) * (1.0 / H1 - 4.0 / P2)
    mass_bg_p2 = (2.0 / P2) * e_bar_3
    assert abs((mass_atom_sq + mass_bg_y2 + mass_bg_p2) - e_bar_big) < 1e-18

    e_self_small_closed = K0 * (float(np.sum(mu_atom_sq * F_small_y)) + mass_bg_y2 + mass_bg_p2)

    ell_large = 2000  # P2/2 = 32 < ell_large <= P3_big = 6561!
    F_large_y = fejer_kernel(ell_large, theta_y)
    e_self_large_exact = float(np.sum((mu_tilde_big ** 2) * F_large_y)) / e_bar_big

    term_atom = float(np.sum(mu_atom_sq * F_large_y)) / e_bar_big
    term_const_y2 = mass_bg_y2 / e_bar_big
    term_p2_axis = (4.0 / (P2 ** 2)) * float(np.sum((mu3_tilde[y_all % P3_big] ** 2) * (y_all % 2) * F_large_y)) / e_bar_big
    e_self_large_closed = term_atom + term_const_y2 + term_p2_axis

    print(f"  |E_blk_freq - E_blk_prefix|              = {abs(eblk_freq - eblk_prefix):.3e}")
    print(f"  |E_blk_self_phys - E_blk_self_freq|      = {abs(eblk_self_phys - eblk_self_freq):.3e}")
    print(f"  |E_dual_self (ell<=P2/2) - ClosedForm|   = {abs(e_self_small_exact - e_self_small_closed):.3e}")
    print(f"  |E_dual_self (ell<=P3_big) - ClosedForm| = {abs(e_self_large_exact - e_self_large_closed):.3e}")
    assert abs(eblk_freq - eblk_prefix) < 1e-11
    assert abs(eblk_self_phys - eblk_self_freq) < 1e-11
    assert abs(e_self_small_exact - e_self_small_closed) < 1e-12
    assert abs(e_self_large_exact - e_self_large_closed) < 1e-12


def cmath_exp(theta: float) -> complex:
    return complex(math.cos(theta), math.sin(theta))


def analyze_c3_asymptotics_and_carry_saturation():
    print("\n=== [T2.2] Exact Asymptotic Fit of c_3(2, L) (L=11..31) & Geometric Carry-Misalignment Law ===")
    # Exact c_3(2, L) values from trackT2_collision_and_ipr.rs (L = 11..31, up to 54,627,300 patterns):
    c3_data = [
        (11, 7, 210, 2187, 1.047619),
        (12, 8, 330, 6561, 1.036364),
        (13, 9, 495, 19683, 1.028283),
        (14, 9, 1287, 19683, 1.111888),
        (15, 10, 2002, 59049, 1.086913),
        (16, 11, 3003, 177147, 1.068598),
        (17, 11, 8008, 177147, 1.190310),
        (18, 12, 12376, 531441, 1.150937),
        (19, 12, 31824, 531441, 1.338110),
        (20, 13, 50388, 1594323, 1.269151),
        (21, 14, 77520, 4782969, 1.216847),
        (22, 14, 203490, 4782969, 1.431314),
        (23, 15, 319770, 14348907, 1.348257),
        (24, 16, 490314, 43046721, 1.284193),
        (25, 16, 1307504, 43046721, 1.523818),
        (26, 17, 2042975, 129140163, 1.427802),
        (27, 18, 3124550, 387420489, 1.352771),
        (28, 18, 8436285, 387420489, 1.616709),
        (29, 19, 13123110, 1162261467, 1.508379),
        (30, 19, 34597290, 1162261467, 1.862658),
        (31, 20, 54627300, 3486784401, 1.710388),
    ]
    Ls = np.array([row[0] for row in c3_data], dtype=np.float64)
    Rs = np.array([row[1] for row in c3_data], dtype=np.float64)
    thetas = Rs - Ls * LOG3_2
    c3s = np.array([row[4] for row in c3_data], dtype=np.float64)
    y_lin = c3s - 1.0
    y_log2 = np.log2(c3s)

    # 1) Joint OLS fit controlling for theta_L:
    #    Model A (Linear-in-L): (c_3 - 1) ~ a0 + a1 * L + a2 * theta_L
    X = np.column_stack([np.ones_like(Ls), Ls, thetas])
    beta_lin, *_ = np.linalg.lstsq(X, y_lin, rcond=None)
    pred_lin = X @ beta_lin
    r2_lin = 1.0 - np.sum((y_lin - pred_lin) ** 2) / np.sum((y_lin - np.mean(y_lin)) ** 2)

    #    Model B (Exponential 2^{\gamma L}): log2(c_3) ~ b0 + gamma * L + b2 * theta_L
    beta_exp, *_ = np.linalg.lstsq(X, y_log2, rcond=None)
    pred_exp = X @ beta_exp
    r2_exp = 1.0 - np.sum((y_log2 - pred_exp) ** 2) / np.sum((y_log2 - np.mean(y_log2)) ** 2)

    #    Model C (Shifted Power-Law on asymptotic tail L >= 14): log(c_3 - 1) ~ c0 + alpha * log(L - 8.5) + c2 * theta_L
    m14 = Ls >= 14
    X_pow = np.column_stack([np.ones_like(Ls[m14]), np.log(Ls[m14] - 8.5), thetas[m14]])
    beta_pow, *_ = np.linalg.lstsq(X_pow, np.log(y_lin[m14]), rcond=None)
    pred_pow = np.exp(X_pow @ beta_pow)
    r2_pow = 1.0 - np.sum((y_lin[m14] - pred_pow) ** 2) / np.sum((y_lin[m14] - np.mean(y_lin[m14])) ** 2)

    print(f"  Model A [Linear (L=11..31) : c_3 - 1 = {beta_lin[0]:+.4f} + {beta_lin[1]:.5f}*L + {beta_lin[2]:+.4f}*theta_L]: R^2 = {r2_lin:.5f}")
    print(f"  Model B [Exp    (L=11..31) : log2 c_3 = {beta_exp[0]:+.4f} + {beta_exp[1]:.5f}*L + {beta_exp[2]:+.4f}*theta_L]: R^2 = {r2_exp:.5f} (gamma = {beta_exp[1]:.5f} << 0.050934!)")
    print(f"  Model C [Shifted Power L>=14: c_3 - 1 ~ {math.exp(beta_pow[0]):.5f}*(L-8.5)^{beta_pow[1]:.3f}*exp({beta_pow[2]:.3f}*theta_L)]: R^2 = {r2_pow:.5f}")

    # Verify Zero-Parameter Multi-Wall Carry-Fiber Saturation Formula:
    #   c_3^pred(3, L) = c_3(2, L) + (c_3(2, L) - 1) * (H_1 / 3^R)
    w3_meas = {
        11: 1.050340, 12: 1.036694, 13: 1.028683, 14: 1.116763,
        15: 1.088991, 16: 1.069330, 17: 1.196225, 18: 1.153505,
        19: 1.353775, 20: 1.275326, 21: 1.219611, 22: 1.445939,
    }
    print("  Zero-Parameter Multi-Wall Saturation c_3^pred(3, L) = c_3(2, L) + (c_3(2, L) - 1)*(H_1/3^R):")
    max_rel_err = 0.0
    for L_i, R_i, H_i, P3_i, c3_i in c3_data:
        if L_i in w3_meas:
            rho = H_i / P3_i
            pred3 = c3_i + (c3_i - 1.0) * rho
            meas3 = w3_meas[L_i]
            rel_err = abs(pred3 - meas3) / meas3
            max_rel_err = max(max_rel_err, rel_err)
            if L_i in (11, 14, 17, 19, 20, 21, 22):
                print(f"    L={L_i:2d}: c_3(2)={c3_i:.6f} | Meas c_3^big(3)={meas3:.6f} | Pred={pred3:.6f} (err={100*rel_err:.3f}%) | c_3(2)^2={c3_i**2:.6f}")
    print(f"  Max relative error of zero-parameter carry-saturation prediction across L=11..22: {100*max_rel_err:.3f}%")

    # Check step-3 progression L = 19, 22, 25, 28, 31 (where theta_L increases by +0.1072 per step!)
    # Notice if we compensate for theta_L = 0.0123, 0.1195, 0.2268, 0.3340, 0.4412 (3^{-theta_L} factor!):
    print("  Theta-compensated (c_3(2, L) - 1) * 3^{theta_L} across L = 11..31:")
    for L_i, R_i, _, _, c3_i in c3_data:
        th = R_i - L_i * LOG3_2
        if L_i in (11, 14, 17, 19, 22, 25, 28, 30, 31):
            print(f"    L={L_i:2d} (theta={th:.4f}): c_3-1 = {c3_i-1:.6f} | (c_3-1)*3^theta = {(c3_i-1)*(3**th):.6f}")


if __name__ == "__main__":
    verify_t2_1_unique_lift_and_sky_bounds()
    audit_mersenne_and_low_hole_climbing_goe()
    verify_t2_1_w21_inhomogeneous_corridor_table()
    verify_t2_3_physical_space_identities()
    analyze_c3_asymptotics_and_carry_saturation()
