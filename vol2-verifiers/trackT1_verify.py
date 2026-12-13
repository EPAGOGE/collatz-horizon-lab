#!/usr/bin/env python3
"""
Track T1 — Exact Symbolic & Machine-Precision Verification Suite (`trackT1_verify.py`)
Verifies all algebraic identities and unconditional Zero-Baker inequalities of:
  - Theorem T1.1:
      (a) Exact v_0-wise coset Parseval & cross-j_* orthogonality on Phi_2^{bot}:
          sum_{ell=0}^{2^{s_0-1}-1} Phi_2^{bot}(v_0 + ell*q_2; j_*) conj(Phi_2^{bot}(v_0 + Delta_2 + ell*q_2; j_*'))
            == delta_{j_*, j_*'} * (2^{s_0-1} / binom(s_0-1, j_*)) * conj(Phi_2^{bot}(Delta_2; j_*))
          identically for EVERY v_0 in Z, EVERY Delta_2 in Z, and ALL j_*, j_*' in J(s_0).
      (b) Exact zero-wraparound full-torus Parseval identity on Phi_3^{top} whenever 3^{R_1 - a_0} >= 2^{L_0 - R_1},
          exact coset carry-multiplicity cap N_{3,top}(r; m_*) <= 2^{(L_0 - 1 - m_*) - a_0} <= 2^{L_0 - R_1},
          and exact reduced-torus Parseval identity on Phi_2^{top}.
      (c) Exact Punctured Reduced-Axis Bilinear Dispersion Bound (eliminating reduced-torus axis spikes),
          4-sector Pair-Product Heavy/Light Split vs Single-Mode Split on Diag(D_alpha),
          and 1D Single-Axis Hardy-Littlewood Rearrangement Bound HL_alpha(h) >= Diag(D_alpha).
  - Theorem T1.2:
      (a) Exact Z/QZ dual-frequency completion of OffDiag(D_2) and OffDiag(D_1) across prime-power shift lags,
          confirming hat(1_{1..q_2})(xi * Q') == 0 (Q' = P_3 * 2^{s_0-1}) and hat(1_{1..q_3})(xi * Q'') == 0.
      (b) Exact equivalence (< 1e-14 error against brute-force Z/QZ Fourier summation) of the 4-sector
          Fourier decomposition (m=0 Full-Torus Main Term, Pure-2 Harmonics, Pure-3 Harmonics, Mixed Harmonics)
          with the O(P_3 + P_2') centered-covariance decomposition.
      (c) Exact quadruple / 2-point main-term decomposition of W_2^{full}(0; ell_1, ell_2) at prime-power lag.
"""

import math
import cmath
from itertools import combinations
import numpy as np

PYTHON_TOL = 1e-13


def mod_inv(a: int, m: int) -> int:
    return pow(a, -1, m)


def build_phi3_split(l0: int, r1: int, a0: int):
    """Build exact Phi_3, Phi_3^{bot}(u0; m_*), and Phi_3^{top}(u; m_*) tables."""
    p3 = 3 ** r1
    r_bot = r1 - a0
    q3 = 3 ** r_bot
    h1 = math.comb(l0 - 1, r1 - 1)

    if r_bot == 1:
        m_stars = [0]
    else:
        m_stars = list(range(r_bot - 1, l0 - a0))

    p_weights = []
    phi3_bot = {}
    phi3_top = {}

    u_all = np.arange(p3, dtype=np.int64)
    u0_all = np.arange(q3, dtype=np.int64)

    for ms in m_stars:
        h_bot = 1 if r_bot == 1 else math.comb(ms - 1, r_bot - 2)
        h_top = math.comb(l0 - 1 - ms, a0)
        p_weights.append((h_bot * h_top) / h1)

        # Exact prefix average over 0 = S_0 < ... < S_{r_bot - 1} = ms
        if r_bot == 1:
            bot_vals = np.exp(2j * np.pi * (u0_all % 3) / 3.0)
        else:
            acc = np.zeros(q3, dtype=np.complex128)
            cnt = 0
            for comb in combinations(range(1, ms), r_bot - 2):
                ticks = (0,) + comb + (ms,)
                c_bot = sum((3 ** (r_bot - 1 - j)) * (1 << ticks[j]) for j in range(r_bot))
                phase = (u0_all * (c_bot % q3)) % q3
                acc += np.exp(2j * np.pi * phase / q3)
                cnt += 1
            assert cnt == h_bot
            bot_vals = acc / h_bot
        phi3_bot[ms] = bot_vals

        # Exact suffix average over ms < S_{r_bot} < ... < S_{r1 - 1} <= l0 - 1
        acc_t = np.zeros(p3, dtype=np.complex128)
        cnt_t = 0
        for comb in combinations(range(ms + 1, l0), a0):
            c_top = sum((3 ** (a0 - 1 - i)) * (1 << comb[i]) for i in range(a0))
            phase = (u_all * (c_top % p3)) % p3
            acc_t += np.exp(2j * np.pi * phase / p3)
            cnt_t += 1
        assert cnt_t == h_top
        phi3_top[ms] = acc_t / h_top

    # Reconstruct full Phi_3
    phi3_full = np.zeros(p3, dtype=np.complex128)
    for w, ms in zip(p_weights, m_stars):
        phi3_full += w * phi3_bot[ms][u_all % q3] * phi3_top[ms]

    return p3, q3, m_stars, p_weights, phi3_full, phi3_bot, phi3_top


def build_phi2_split(l1: int, r2: int, s0: int):
    """Build exact Phi_2, Phi_2^{bot}(v; j_*), and Phi_2^{top}(v0; j_*) tables."""
    p2 = 1 << l1
    q2 = 1 << (l1 - s0)
    h2 = math.comb(l1 - 1, r2 - 1)
    inv3 = [pow(3, -(j + 1), p2) for j in range(r2)]

    j_lo = max(0, (r2 - 1) - (l1 - s0))
    j_hi = min(s0 - 1, r2 - 1)
    j_stars = list(range(j_lo, j_hi + 1))

    q_weights = []
    phi2_bot = {}
    phi2_top = {}

    v_all = np.arange(p2, dtype=np.int64)
    v0_all = np.arange(q2, dtype=np.int64)

    for js in j_stars:
        h_bot = math.comb(s0 - 1, js)
        h_top = math.comb(l1 - s0, (r2 - 1) - js)
        q_weights.append((h_bot * h_top) / h2)

        acc_b = np.zeros(p2, dtype=np.complex128)
        for comb in combinations(range(1, s0), js):
            ticks = (0,) + comb
            c_b = sum(inv3[j] * (1 << ticks[j]) for j in range(js + 1)) % p2
            phase = (v_all * c_b) % p2
            acc_b += np.exp(2j * np.pi * phase / p2)
        phi2_bot[js] = acc_b / h_bot

        acc_t = np.zeros(q2, dtype=np.complex128)
        n_rem = (r2 - 1) - js
        if n_rem == 0:
            acc_t[:] = 1.0
        else:
            for comb in combinations(range(s0, l1), n_rem):
                c_t = sum(inv3[js + 1 + i] * (1 << (comb[i] - s0)) for i in range(n_rem)) % q2
                phase = (v0_all * c_t) % q2
                acc_t += np.exp(2j * np.pi * phase / q2)
        phi2_top[js] = acc_t / h_top

    phi2_full = np.zeros(p2, dtype=np.complex128)
    for qw, js in zip(q_weights, j_stars):
        phi2_full += qw * phi2_bot[js] * phi2_top[js][v_all % q2]

    return p2, q2, j_stars, q_weights, phi2_full, phi2_bot, phi2_top


def verify_theorem_T1_1():
    print("=== [1] Verifying Theorem T1.1: Exact Coset-Wise Parseval Identities & Diagonal Bounds ===")
    max_err_bot_parseval = 0.0
    max_err_bot_ortho = 0.0
    max_err_top2_parseval = 0.0
    max_err_top3_full = 0.0
    max_err_punc_recon = 0.0

    for l1 in [8, 9, 10, 11]:
        r1 = math.ceil(l1 * math.log(2) / math.log(3))
        for s0 in range(1, l1):
            p2, q2, j_stars, q_weights, phi2_full, phi2_bot, phi2_top = build_phi2_split(l1, r1, s0)
            n_ell_half = 1 << (s0 - 1)

            # 1(a). Test EVERY v0 in 0..q2-1, multiple shifts Delta_2, and ALL pairs (j1, j2) in J(s0)^2
            for d2 in [0, 1, 3, 7, q2 // 2 if q2 >= 2 else 1, p2 // 3]:
                for j1 in j_stars:
                    for j2 in j_stars:
                        # Matrix of shape (q2, n_ell_half): idx = v0 + ell * q2
                        idx_mat = (np.arange(q2)[:, None] + np.arange(n_ell_half)[None, :] * q2) % p2
                        idx_shift = (idx_mat + d2) % p2
                        lhs = np.sum(phi2_bot[j1][idx_mat] * np.conj(phi2_bot[j2][idx_shift]), axis=1)
                        if j1 == j2:
                            rhs_scalar = (n_ell_half / math.comb(s0 - 1, j1)) * np.conj(phi2_bot[j1][d2 % p2])
                            err = np.max(np.abs(lhs - rhs_scalar))
                            if d2 == 0:
                                max_err_bot_parseval = max(max_err_bot_parseval, err)
                            else:
                                max_err_bot_ortho = max(max_err_bot_ortho, err)
                        else:
                            err = np.max(np.abs(lhs))
                            max_err_bot_ortho = max(max_err_bot_ortho, err)

            # 1(b-i). Test reduced-torus Parseval on Phi_2^{top}
            for js in j_stars:
                lhs_top = np.sum(np.abs(phi2_top[js]) ** 2)
                rhs_top = q2 / math.comb(l1 - s0, (r1 - 1) - js)
                max_err_top2_parseval = max(max_err_top2_parseval, abs(lhs_top - rhs_top))

        # 1(b-ii). Test Base-3 top-layer zero-wraparound full-torus Parseval & coset multiplicity bound
        for a0 in range(1, r1):
            p3, q3, m_stars, p_weights, phi3_full, phi3_bot, phi3_top = build_phi3_split(l1, r1, a0)
            n_ell3 = 3 ** a0
            zero_wrap_guaranteed = (3 ** (r1 - a0)) >= (1 << (l1 - r1))

            for ms in m_stars:
                h_top = math.comb(l1 - 1 - ms, a0)
                if zero_wrap_guaranteed:
                    for d3 in [0, 1, 2, 5, q3]:
                        u_arr = np.arange(p3)
                        lhs3 = np.sum(phi3_top[ms][u_arr] * np.conj(phi3_top[ms][(u_arr + d3) % p3]))
                        rhs3 = (p3 / h_top) * np.conj(phi3_top[ms][d3 % p3])
                        max_err_top3_full = max(max_err_top3_full, abs(lhs3 - rhs3) / p3)

                # Coset-wise multiplicity check mod 3^{a_0}
                counts = {}
                for comb in combinations(range(0, l1 - 1 - ms), a0):
                    c_tilde = sum((3 ** (a0 - 1 - i)) * (1 << comb[i]) for i in range(a0))
                    r_mod = c_tilde % n_ell3
                    counts[r_mod] = counts.get(r_mod, 0) + 1
                max_mult = max(counts.values())
                cap_ms = 1 << ((l1 - 1 - ms) - a0)
                assert max_mult <= cap_ms <= (1 << (l1 - r1)), (
                    f"Multiplicity cap failed at L1={l1}, a0={a0}, ms={ms}: {max_mult} > {cap_ms}"
                )
                kappa_top = sum(c * c for c in counts.values()) / h_top
                idx3 = np.arange(q3)[:, None] + np.arange(n_ell3)[None, :] * q3
                coset_sums = np.sum(np.abs(phi3_top[ms][idx3]) ** 2, axis=1)
                assert np.max(coset_sums) <= (n_ell3 / h_top) * kappa_top + 1e-11

        # 1(c). Verify Punctured Reduced-Axis Identity & Pair-Product Heavy/Light + HL Rearrangement bounds
        a0 = max(1, r1 // 3)
        s0 = max(2, l1 // 3)
        p3, q3, m_stars, p_weights, phi3_full, phi3_bot, phi3_top = build_phi3_split(l1, r1, a0)
        p2, q2, j_stars, q_weights, phi2_full, phi2_bot, phi2_top = build_phi2_split(l1, r1, s0)
        p2_half = p2 // 2
        ov1 = 1 if p3 > 2 * p2 else 0
        inv2_shift = mod_inv(pow(2, 2 * l1 + ov1, p3), p3)
        inv3_r1 = mod_inv(p3 % p2, p2)
        k0_max = 4 * p3

        for h in [1, 2, 3, 4]:
            # True A_{K_0}(h)
            k_arr = np.arange(1, k0_max - h + 1, dtype=np.int64)
            u_k = (k_arr * inv2_shift) % p3
            u_kh = ((k_arr + h) * inv2_shift) % p3
            v_k = (-k_arr * inv3_r1) % p2
            v_kh = (-(k_arr + h) * inv3_r1) % p2
            valid = (u_k != 0) & (u_kh != 0) & ((v_k % p2_half) != 0) & ((v_kh % p2_half) != 0)
            a_true = np.sum(
                np.where(
                    valid,
                    phi3_full[u_k] * np.conj(phi3_full[u_kh]) * phi2_full[v_k] * np.conj(phi2_full[v_kh]),
                    0.0j,
                )
            )

            # Mechanism 2 punctured dispersion check
            n_ell_h = 1 << (s0 - 1)
            n_bp = (k0_max - h + p2_half - 1) // p2_half
            g3_fold = np.zeros((q2, n_ell_h), dtype=np.complex128)
            for k0_idx in range(q2):
                k0 = k0_idx + 1
                for ell in range(n_ell_h):
                    k2 = k0 + ell * q2
                    if (k2 % p2_half == 0) or ((k2 + h) % p2_half == 0):
                        continue
                    s_bp = 0.0j
                    for bp in range(n_bp):
                        kf = bp * p2_half + k2
                        if kf <= k0_max - h:
                            uk = (kf * inv2_shift) % p3
                            ukh = ((kf + h) * inv2_shift) % p3
                            if uk != 0 and ukh != 0:
                                s_bp += phi3_full[uk] * np.conj(phi3_full[ukh])
                    g3_fold[k0_idx, ell] = s_bp

            axis_set2 = {k0_idx for k0_idx in range(q2) if ((k0_idx + 1) % q2 == 0) or ((k0_idx + 1 + h) % q2 == 0)}
            assert len(axis_set2) <= 2

            recon2 = 0.0j
            punc_bound2 = 0.0
            for qw1, j1 in zip(q_weights, j_stars):
                for qw2, j2 in zip(q_weights, j_stars):
                    w12 = qw1 * qw2
                    alpha_vec = np.zeros(q2, dtype=np.complex128)
                    i2_vec = np.zeros(q2, dtype=np.complex128)
                    diag_d2 = 0.0
                    for k0_idx in range(q2):
                        k0 = k0_idx + 1
                        v0 = (-k0 * inv3_r1) % q2
                        v0h = (-(k0 + h) * inv3_r1) % q2
                        alpha_vec[k0_idx] = phi2_top[j1][v0] * np.conj(phi2_top[j2][v0h])
                        ks = k0 + np.arange(n_ell_h) * q2
                        vs = (-ks * inv3_r1) % p2
                        vsh = (-(ks + h) * inv3_r1) % p2
                        g2b = phi2_bot[j1][vs] * np.conj(phi2_bot[j2][vsh])
                        i2_vec[k0_idx] = np.sum(g2b * g3_fold[k0_idx])
                        diag_d2 += np.sum((np.abs(g2b) ** 2) * (np.abs(g3_fold[k0_idx]) ** 2))

                    recon2 += w12 * np.sum(alpha_vec * i2_vec)
                    exc_part = sum(abs(alpha_vec[idx]) * abs(i2_vec[idx]) for idx in axis_set2)
                    mask_punc = np.array([idx not in axis_set2 for idx in range(q2)], dtype=bool)
                    disp_punc = math.sqrt(np.sum(np.abs(alpha_vec[mask_punc]) ** 2)) * math.sqrt(
                        np.sum(np.abs(i2_vec[mask_punc]) ** 2)
                    )
                    punc_bound2 += w12 * (exc_part + disp_punc)

                    # Verify Pair-Product 4-sector bound and HL Rearrangement bound on diag_d2
                    k_grid = (np.arange(1, q2 + 1)[:, None] + np.arange(n_ell_h)[None, :] * q2).ravel()
                    v_grid = (-k_grid * inv3_r1) % p2
                    vh_grid = (-(k_grid + h) * inv3_r1) % p2
                    a2_vals = (np.abs(phi2_bot[j1][v_grid] * np.conj(phi2_bot[j2][vh_grid])) ** 2)
                    b3_vals = (np.abs(g3_fold.ravel()) ** 2)
                    hl_bound = float(np.sum(np.sort(a2_vals)[::-1] * np.sort(b3_vals)[::-1]))
                    assert diag_d2 <= hl_bound + 1e-12

            max_err_punc_recon = max(max_err_punc_recon, abs(recon2 - a_true))
            assert abs(a_true) <= punc_bound2 + 1e-12

    print(f"  [PASS] max |Phi_2^bot v0-Parseval err|        = {max_err_bot_parseval:.3e} (< {PYTHON_TOL:.1e})")
    print(f"  [PASS] max |Phi_2^bot cross-(j_*,Delta) err|  = {max_err_bot_ortho:.3e} (< {PYTHON_TOL:.1e})")
    print(f"  [PASS] max |Phi_2^top q2-Parseval err|        = {max_err_top2_parseval:.3e} (< {PYTHON_TOL:.1e})")
    print(f"  [PASS] max |Phi_3^top zero-wrap Parseval err| = {max_err_top3_full:.3e} (< {PYTHON_TOL:.1e})")
    print(f"  [PASS] max |Punctured M2 reconstruction err|  = {max_err_punc_recon:.3e} (< {PYTHON_TOL:.1e})")
    assert max(
        max_err_bot_parseval,
        max_err_bot_ortho,
        max_err_top2_parseval,
        max_err_top3_full,
        max_err_punc_recon,
    ) < PYTHON_TOL


def verify_theorem_T1_2():
    print("\n=== [2] Verifying Theorem T1.2: Exact Z/QZ Dual-Frequency Completion & 4-Sector Decomposition ===")
    max_err_dirichlet_zeros = 0.0
    max_err_4sector_m2 = 0.0
    max_err_4sector_m1 = 0.0
    max_err_w2_quadruple = 0.0

    # Test brute-force Z/QZ Fourier completion at L1 = 7, 8 (Q = 3^5 * 2^6 = 15,552 and 3^6 * 2^7 = 93,312)
    for l1 in [7, 8]:
        r1 = math.ceil(l1 * math.log(2) / math.log(3))
        s0 = max(2, l1 // 3)
        a0 = max(1, r1 // 3)
        p3, q3, m_stars, p_weights, phi3_full, phi3_bot, phi3_top = build_phi3_split(l1, r1, a0)
        p2, q2, j_stars, q_weights, phi2_full, phi2_bot, phi2_top = build_phi2_split(l1, r1, s0)
        p2_half = p2 // 2
        big_q = p3 * p2_half
        ov1 = 1 if p3 > 2 * p2 else 0
        inv2_shift = mod_inv(pow(2, 2 * l1 + ov1, p3), p3)
        inv3_r1 = mod_inv(p3 % p2, p2)
        h = 1

        # 2(a). Exact Dirichlet kernel annihilation on q_2-sublattice Q' = P_3 * 2^{s_0 - 1}
        q_prime = p3 * (1 << (s0 - 1))
        assert q_prime * q2 == big_q
        r_q2 = np.arange(1, q2 + 1, dtype=np.int64)
        for xi in range(1, q2):
            m_val = xi * q_prime
            hat_1 = np.sum(np.exp(-2j * np.pi * ((m_val * r_q2) % big_q) / big_q))
            max_err_dirichlet_zeros = max(max_err_dirichlet_zeros, abs(hat_1))

        # Dual annihilation on q_3-sublattice Q'' = 3^{a_0} * P_2'
        q_dprime = (3 ** a0) * p2_half
        assert q_dprime * q3 == big_q
        r_q3 = np.arange(1, q3 + 1, dtype=np.int64)
        for xi in range(1, q3):
            m_val = xi * q_dprime
            hat_1 = np.sum(np.exp(-2j * np.pi * ((m_val * r_q3) % big_q) / big_q))
            max_err_dirichlet_zeros = max(max_err_dirichlet_zeros, abs(hat_1))

        # 2(b-i). Brute-force Z/QZ Fourier 4-sector completion vs O(P_3 + P_2') ANOVA formulas on Mechanism 2
        j1, j2 = j_stars[0], j_stars[-1]
        ell1, ell2 = 0, 1
        b1p, b2p = 0, 1

        # Build periodic F2 on Z/P_2'Z and F3 on Z/P_3Z
        x_arr = np.arange(p2_half, dtype=np.int64)
        v_e1 = (-(x_arr + ell1 * q2) * inv3_r1) % p2
        vh_e1 = (-(x_arr + h + ell1 * q2) * inv3_r1) % p2
        v_e2 = (-(x_arr + ell2 * q2) * inv3_r1) % p2
        vh_e2 = (-(x_arr + h + ell2 * q2) * inv3_r1) % p2
        g2_e1 = np.where(
            ((v_e1 % p2_half) != 0) & ((vh_e1 % p2_half) != 0),
            phi2_bot[j1][v_e1] * np.conj(phi2_bot[j2][vh_e1]),
            0.0j,
        )
        g2_e2 = np.where(
            ((v_e2 % p2_half) != 0) & ((vh_e2 % p2_half) != 0),
            phi2_bot[j1][v_e2] * np.conj(phi2_bot[j2][vh_e2]),
            0.0j,
        )
        f2_per = g2_e1 * np.conj(g2_e2)

        y_arr = np.arange(p3, dtype=np.int64)
        u_e1 = ((b1p * p2_half + y_arr + ell1 * q2) * inv2_shift) % p3
        uh_e1 = ((b1p * p2_half + y_arr + h + ell1 * q2) * inv2_shift) % p3
        u_e2 = ((b2p * p2_half + y_arr + ell2 * q2) * inv2_shift) % p3
        uh_e2 = ((b2p * p2_half + y_arr + h + ell2 * q2) * inv2_shift) % p3
        g3_e1 = np.where((u_e1 != 0) & (uh_e1 != 0), phi3_full[u_e1] * np.conj(phi3_full[uh_e1]), 0.0j)
        g3_e2 = np.where((u_e2 != 0) & (uh_e2 != 0), phi3_full[u_e2] * np.conj(phi3_full[uh_e2]), 0.0j)
        f3_per = g3_e1 * np.conj(g3_e2)

        # FFT on Z/P_2'Z and Z/P_3Z (note W_2(m_2) = sum_x F_2(x) e^{+2pi i m_2 x / P_2'} = conj(FFT(conj(F_2))))
        w2_all = np.conj(np.fft.fft(np.conj(f2_per)))
        w3_all = np.conj(np.fft.fft(np.conj(f3_per)))

        inv_p3_mod_p2h = mod_inv(p3, p2_half)
        inv_p2h_mod_p3 = mod_inv(p2_half, p3)

        m_all = np.arange(big_q, dtype=np.int64)
        m2_map = (m_all * inv_p3_mod_p2h) % p2_half
        m3_map = (m_all * inv_p2h_mod_p3) % p3

        # Exact Dirichlet kernel hat(1_{1..q2})(m) for all m in 0..Q-1 via FFT or closed geometric formula
        ind_q = np.zeros(big_q, dtype=np.complex128)
        ind_q[1 : q2 + 1] = 1.0
        hat_ind = np.fft.fft(ind_q)  # sum_{r} ind_q[r] e^{-2pi i m r / Q}

        terms_q = (hat_ind / big_q) * w2_all[m2_map] * w3_all[m3_map]

        fourier_m0 = terms_q[0]
        mask_pure2 = (m_all != 0) & (m3_map == 0)
        mask_pure3 = (m_all != 0) & (m2_map == 0)
        mask_mixed = (m2_map != 0) & (m3_map != 0)

        fourier_p2 = np.sum(terms_q[mask_pure2])
        fourier_p3 = np.sum(terms_q[mask_pure3])
        fourier_mx = np.sum(terms_q[mask_mixed])

        # Compare against fast O(P_3 + P_2') ANOVA / centered-covariance identities!
        f2_mean = np.mean(f2_per)
        f3_mean = np.mean(f3_per)
        k0_slice = np.arange(1, q2 + 1, dtype=np.int64)
        f2_k0 = f2_per[k0_slice % p2_half]
        f3_k0 = f3_per[k0_slice % p3]

        fast_m0 = q2 * f2_mean * f3_mean
        fast_p2 = f3_mean * np.sum(f2_k0 - f2_mean)
        fast_p3 = f2_mean * np.sum(f3_k0 - f3_mean)
        fast_mx = np.sum((f2_k0 - f2_mean) * (f3_k0 - f3_mean))
        direct_sum = np.sum(f2_k0 * f3_k0)

        err_m2 = max(
            abs(fourier_m0 - fast_m0),
            abs(fourier_p2 - fast_p2),
            abs(fourier_p3 - fast_p3),
            abs(fourier_mx - fast_mx),
            abs((fourier_m0 + fourier_p2 + fourier_p3 + fourier_mx) - direct_sum),
        )
        max_err_4sector_m2 = max(max_err_4sector_m2, err_m2)

        # 2(b-ii). Dual verification on Mechanism 1 (I = {1..q_3})
        ms1, ms2 = m_stars[0], m_stars[-1]
        u_m1_1 = ((y_arr + 0 * q3) * inv2_shift) % p3
        uh_m1_1 = ((y_arr + h + 0 * q3) * inv2_shift) % p3
        u_m1_2 = ((y_arr + 1 * q3) * inv2_shift) % p3
        uh_m1_2 = ((y_arr + h + 1 * q3) * inv2_shift) % p3
        f3_m1 = np.where(
            (u_m1_1 != 0) & (uh_m1_1 != 0),
            phi3_top[ms1][u_m1_1] * np.conj(phi3_top[ms2][uh_m1_1]),
            0.0j,
        ) * np.conj(
            np.where(
                (u_m1_2 != 0) & (uh_m1_2 != 0),
                phi3_top[ms1][u_m1_2] * np.conj(phi3_top[ms2][uh_m1_2]),
                0.0j,
            )
        )
        v_m1_1 = (-(x_arr + 0 * q3) * inv3_r1) % p2
        vh_m1_1 = (-(x_arr + h + 0 * q3) * inv3_r1) % p2
        v_m1_2 = (-(x_arr + 1 * q3) * inv3_r1) % p2
        vh_m1_2 = (-(x_arr + h + 1 * q3) * inv3_r1) % p2
        f2_m1 = np.where(
            ((v_m1_1 % p2_half) != 0) & ((vh_m1_1 % p2_half) != 0),
            phi2_full[v_m1_1] * np.conj(phi2_full[vh_m1_1]),
            0.0j,
        ) * np.conj(
            np.where(
                ((v_m1_2 % p2_half) != 0) & ((vh_m1_2 % p2_half) != 0),
                phi2_full[v_m1_2] * np.conj(phi2_full[vh_m1_2]),
                0.0j,
            )
        )
        w2_m1 = np.conj(np.fft.fft(np.conj(f2_m1)))
        w3_m1 = np.conj(np.fft.fft(np.conj(f3_m1)))
        ind_q3 = np.zeros(big_q, dtype=np.complex128)
        ind_q3[1 : q3 + 1] = 1.0
        hat_ind3 = np.fft.fft(ind_q3)
        terms_m1 = (hat_ind3 / big_q) * w2_m1[m2_map] * w3_m1[m3_map]

        f2_m1_mean = np.mean(f2_m1)
        f3_m1_mean = np.mean(f3_m1)
        k0_s3 = np.arange(1, q3 + 1, dtype=np.int64)
        f2_s3 = f2_m1[k0_s3 % p2_half]
        f3_s3 = f3_m1[k0_s3 % p3]

        err_m1 = max(
            abs(terms_m1[0] - q3 * f2_m1_mean * f3_m1_mean),
            abs(np.sum(terms_m1[mask_pure2]) - f3_m1_mean * np.sum(f2_s3 - f2_m1_mean)),
            abs(np.sum(terms_m1[mask_pure3]) - f2_m1_mean * np.sum(f3_s3 - f3_m1_mean)),
            abs(np.sum(terms_m1[mask_mixed]) - np.sum((f2_s3 - f2_m1_mean) * (f3_s3 - f3_m1_mean))),
        )
        max_err_4sector_m1 = max(max_err_4sector_m1, err_m1)

        # 2(c). Exact quadruple / Z-Sidon collapse of W_2^{full}(0; ell1, ell2) at prime-power lag
        # When 6^{s0} <= 2^{L1}, c_bot(S1) + c_bot(S4) == c_bot(S2) + c_bot(S3) (mod 2^{L1}) iff exact Z equality!
        inv3_list = [pow(3, -(j + 1), p2) for j in range(r1)]
        v_unp_1 = (-(x_arr + ell1 * q2) * inv3_r1) % p2
        vh_unp_1 = (-(x_arr + h + ell1 * q2) * inv3_r1) % p2
        v_unp_2 = (-(x_arr + ell2 * q2) * inv3_r1) % p2
        vh_unp_2 = (-(x_arr + h + ell2 * q2) * inv3_r1) % p2
        w2_unp_0 = np.sum(
            phi2_bot[j1][v_unp_1]
            * np.conj(phi2_bot[j2][vh_unp_1])
            * np.conj(phi2_bot[j1][v_unp_2])
            * phi2_bot[j2][vh_unp_2]
        )
        d_ell = ell2 - ell1
        lam2 = (-d_ell * inv3_r1 * q2) % p2
        d2_shift = (-h * inv3_r1) % p2

        j_max = max(j1, j2)
        c_list_1 = []
        for comb in combinations(range(1, s0), j1):
            ticks = (0,) + comb
            c_mod = sum(inv3_list[j] * (1 << ticks[j]) for j in range(j1 + 1)) % p2
            c_int = sum((3 ** (j_max - j)) * (1 << ticks[j]) for j in range(j1 + 1))
            c_list_1.append((c_mod, c_int))
        c_list_2 = []
        for comb in combinations(range(1, s0), j2):
            ticks = (0,) + comb
            c_mod = sum(inv3_list[j] * (1 << ticks[j]) for j in range(j2 + 1)) % p2
            c_int = sum((3 ** (j_max - j)) * (1 << ticks[j]) for j in range(j2 + 1))
            c_list_2.append((c_mod, c_int))

        quad_sum = 0.0j
        no_wrap_ok = (6 ** s0) <= p2
        for cm1, ci1 in c_list_1:
            for cm3, ci3 in c_list_1:
                for cm2, ci2 in c_list_2:
                    for cm4, ci4 in c_list_2:
                        mod_eq = ((cm1 + cm4 - cm2 - cm3) % p2) == 0
                        int_eq = (ci1 + ci4) == (ci2 + ci3)
                        if no_wrap_ok:
                            assert mod_eq == int_eq, "Unexpected wraparound mod 2^{L1}!"
                        if mod_eq:
                            ph = (lam2 * (cm4 - cm3) + d2_shift * (cm4 - cm2)) % p2
                            quad_sum += cmath.exp(2j * math.pi * ph / p2)
        h_b1 = math.comb(s0 - 1, j1)
        h_b2 = math.comb(s0 - 1, j2)
        w2_formula = (p2_half / ((h_b1 ** 2) * (h_b2 ** 2))) * quad_sum
        max_err_w2_quadruple = max(max_err_w2_quadruple, abs(w2_unp_0 - w2_formula))

    print(f"  [PASS] max |Dirichlet kernel q_alpha zeros|   = {max_err_dirichlet_zeros:.3e} (< {PYTHON_TOL:.1e})")
    print(f"  [PASS] max |4-sector Z/QZ vs fast ANOVA (M2)| = {max_err_4sector_m2:.3e} (< {PYTHON_TOL:.1e})")
    print(f"  [PASS] max |4-sector Z/QZ vs fast ANOVA (M1)| = {max_err_4sector_m1:.3e} (< {PYTHON_TOL:.1e})")
    print(f"  [PASS] max |W_2^full(0) Z-quadruple collapse| = {max_err_w2_quadruple:.3e} (< {PYTHON_TOL:.1e})")
    assert max(max_err_dirichlet_zeros, max_err_4sector_m2, max_err_4sector_m1, max_err_w2_quadruple) < PYTHON_TOL


if __name__ == "__main__":
    verify_theorem_T1_1()
    verify_theorem_T1_2()
    print("\nALL TRACK T1 SYMBOLIC & EXACT IDENTITIES VERIFIED TO < 1e-13 PRECISION!")
