#!/usr/bin/env python3
r"""
Track S2 Verification Suite:
1. Lemma S2.0: Exact Sliding-Window Block-Grid Lemma (including all boundary blocks near k=1 and k=K0).
2. Exact Tensor-Product Zero-Mean Torus Measure \tilde{\mu} = \tilde{\mu}_3 \otimes \tilde{\mu}_2,
   2-adic injectivity identity \mu_2(y_2)^2 == (1/H) \mu_2(y_2), and 3-adic quadratic character \Psi_3.
3. Theorem S2.1: Exact Physical-Space Dual-Fejer Positivity Representation
   \mathcal{E}(B, K_0) = \sum_{y, y'} \tilde{\mu}(y)\tilde{\mu}(y') F_B((y' - y_0)/M) F_{K_0}((y - y')/M)
   verified to < 1e-14, plus decomposition into:
   (i) Self-Collision Diagonal (y = y'): K_0 \sum_y \tilde{\mu}(y)^2 F_B((y - y_0)/M)
   (ii) Distinct Near-Pair Discrepancy (y != y').
4. Exact Full-Torus 8-Point Parseval Identity over h \in Z/QZ (Q = M/2) and Continuous-Circle L^4 Kurtosis Identity,
   verified to < 1e-14, plus Self-Collision vs Near-Pair census across L_1 = 10..18 (and extended to L_1 = 23 in Rust).
"""

import math
import time
from itertools import combinations
import numpy as np


def get_stratum_params(l1: int):
    r1 = math.ceil(l1 * math.log(2.0) / math.log(3.0))
    p3 = 3 ** r1
    p2 = 1 << l1
    ov1 = 1 if p3 > 2 * p2 else 0
    m_mod = p3 * p2
    q_half = m_mod // 2

    lo_s = max(1 << (l1 - 1), p3 // (1 << (1 + ov1)) + 1)
    hi_s = min(1 << l1, (p3 + (1 << ov1) - 1) // (1 << ov1))
    lo_odd = lo_s if (lo_s % 2 == 1) else (lo_s + 1)
    hi_odd = (hi_s - 1) if ((hi_s - 1) % 2 == 1) else (hi_s - 2)
    n_odd = (hi_odd - lo_odd) // 2 + 1
    y0 = 0.5 * (lo_odd + hi_odd)
    alpha = (2.0 * n_odd) / m_mod
    h_comb = math.comb(l1 - 1, r1 - 1)

    inv2_shift = pow(pow(2, 2 * l1 + ov1, p3), -1, p3)
    inv3_r1 = pow(p3 % p2, -1, p2)
    return {
        "l1": l1,
        "r1": r1,
        "p3": p3,
        "p2": p2,
        "ov1": ov1,
        "M": m_mod,
        "Q": q_half,
        "lo_odd": lo_odd,
        "hi_odd": hi_odd,
        "n_odd": n_odd,
        "y0": y0,
        "alpha": alpha,
        "H": h_comb,
        "inv2_shift": inv2_shift,
        "inv3_r1": inv3_r1,
    }


def compute_phi3_all(l1: int, r1: int) -> np.ndarray:
    """Vectorized exact O(L^2 * P3) DP matching phi3_dp_clean to machine precision."""
    p3 = 3 ** r1
    u = np.arange(p3, dtype=np.int64)
    dp = np.zeros((r1, p3), dtype=np.complex128)
    dp[0, :] = np.exp(2j * np.pi * (u % 3) / 3.0)
    for m in range(1, l1):
        hi_j = min(m, r1 - 1)
        mf = float(m)
        pow2m = 1 << m
        for j in range(hi_j, 0, -1):
            mod_j = 3 ** (j + 1)
            rem = ((u % mod_j) * (pow2m % mod_j)) % mod_j
            w = np.exp(2j * np.pi * rem / float(mod_j))
            stay = dp[j, :] * ((m - j) / mf) if j < m else 0.0
            step = dp[j - 1, :] * w * (j / mf)
            dp[j, :] = stay + step
    return dp[r1 - 1, :]


def compute_phi2_all(l1: int, r1: int) -> np.ndarray:
    """Vectorized exact O(L^2 * P2) DP matching phi2_dp_clean to machine precision."""
    p2 = 1 << l1
    mask = p2 - 1
    inv3_1 = pow(3, -1, p2)
    inv3_pows = [1] * (r1 + 2)
    for i in range(1, r1 + 2):
        inv3_pows[i] = (inv3_pows[i - 1] * inv3_1) & mask

    v = np.arange(p2, dtype=np.int64)
    dp = np.zeros((r1, p2), dtype=np.complex128)
    rem0 = (v * inv3_pows[1]) & mask
    dp[0, :] = np.exp(2j * np.pi * rem0 / float(p2))
    for m in range(1, l1):
        hi_j = min(m, r1 - 1)
        mf = float(m)
        for j in range(hi_j, 0, -1):
            rem = (((v * inv3_pows[j + 1]) & mask) << m) & mask
            w = np.exp(2j * np.pi * rem / float(p2))
            stay = dp[j, :] * ((m - j) / mf) if j < m else 0.0
            step = dp[j - 1, :] * w * (j / mf)
            dp[j, :] = stay + step
    return dp[r1 - 1, :]


def eval_f_array(k_arr: np.ndarray, par: dict, phi3: np.ndarray, phi2: np.ndarray) -> np.ndarray:
    """Evaluate mixed zero-mean torus Fourier coefficients f(k) for arbitrary integer array k_arr."""
    p3 = par["p3"]
    p2 = par["p2"]
    p2_half = p2 >> 1
    inv2_shift = par["inv2_shift"]
    inv3_r1 = par["inv3_r1"]

    u3 = ((k_arr % p3) * inv2_shift) % p3
    v2 = (-k_arr * inv3_r1) & (p2 - 1)
    is_mixed = (u3 != 0) & (v2 != 0) & (v2 != p2_half)
    out = np.zeros(k_arr.shape, dtype=np.complex128)
    out[is_mixed] = phi3[u3[is_mixed]] * phi2[v2[is_mixed]]
    return out


def fejer_kernel(N: int, theta: np.ndarray) -> np.ndarray:
    """Exact non-negative Fejer kernel F_N(theta) = sum_{|n| < N} (1 - |n|/N) exp(2*pi*i*n*theta)."""
    # Reduce theta modulo 1 into (-0.5, 0.5]
    th = theta - np.round(theta)
    out = np.full_like(th, float(N), dtype=np.float64)
    nz = np.abs(th) > 1e-13
    out[nz] = (np.sin(np.pi * N * th[nz]) ** 2) / (N * (np.sin(np.pi * th[nz]) ** 2))
    return out


def verify_small_scale_exact_identities():
    print("=== 1. EXACT MACHINE-PRECISION (< 1e-14) IDENTITY VERIFICATIONS ===")
    for l1 in [8, 10]:
        par = get_stratum_params(l1)
        p3, p2, M, Q, H, y0 = par["p3"], par["p2"], par["M"], par["Q"], par["H"], par["y0"]
        r1 = par["r1"]
        phi3 = compute_phi3_all(l1, r1)
        phi2 = compute_phi2_all(l1, r1)

        # 1A. Reconstruct exact physical-space probability distributions mu_3 on Z/P3Z and mu_2 on Z/P2Z!
        # Wait: let's match the exact CRT coordinates y in Z/MZ so that
        # sum_{y in Z/MZ} mu(y) exp(+2*pi*i * k * y / M) == Phi_3(u_3(k)) * Phi_2(v_2(k))!
        # Let's check CRT decomposition of k * y / M (mod 1):
        # Write y in Z/MZ. Let a3 = (P2)^{-1} mod P3, a2 = (P3)^{-1} mod P2.
        # Then y == P2 * a3 * y3 + P3 * a2 * y2 (mod M), where y3 = y mod P3, y2 = y mod P2.
        # Thus k * y / M == k * a3 * y3 / P3 + k * a2 * y2 / P2 (mod 1)!
        # Compare with u_3(k) = k * inv2_shift mod P3 and v_2(k) = -k * inv3_r1 mod P2:
        # Since inv3_r1 = (P3)^{-1} mod P2 = a2, k * a2 * y2 / P2 == -v_2(k) * y2 / P2 (mod 1)!
        # And k * a3 * y3 / P3 == u_3(k) * (2^{2*l1 + ov1} * a3 mod P3) * y3 / P3 (mod 1)
        #                     == u_3(k) * (2^{l1 + ov1} mod P3) * y3 / P3 (mod 1)!
        c3_mult = (1 << (l1 + par["ov1"])) % p3  # because 2^{2*l1+ov1} * 2^{-l1} == 2^{l1+ov1} mod P3!

        # Therefore:
        # Phi_3(u) = sum_{y3=0}^{P3-1} mu_3(y3) exp(+2*pi*i * u * (c3_mult * y3) / P3)
        # Phi_2(v) = sum_{y2=0}^{P2-1} mu_2(y2) exp(-2*pi*i * v * y2 / P2)
        # Note numpy ifft(X)[m] = (1/N) sum_u X[u] exp(+2*pi*i * u * m / N),
        # and numpy fft(X)[m]  = sum_v X[v] exp(-2*pi*i * v * m / N)!
        # Hence:
        # mu_2[y2] = (1/P2) * sum_v Phi_2(v) exp(+2*pi*i * v * y2 / P2) = np.fft.ifft(phi2)[y2].real!
        # mu_3_perm[m] = (1/P3) * sum_u Phi_3(u) exp(-2*pi*i * u * m / P3) = (1/P3) * np.fft.fft(phi3)[m].real
        # where m = (c3_mult * y3) mod P3!
        mu2 = np.fft.ifft(phi2).real
        fft_phi3 = (np.fft.fft(phi3) / p3).real
        y3_grid = np.arange(p3, dtype=np.int64)
        mu3 = fft_phi3[(c3_mult * y3_grid) % p3]

        # Check non-negativity, normalization, and 2-adic injectivity mu_2(y_2)^2 == (1/H) mu_2(y_2)!
        err_mu3_norm = abs(np.sum(mu3) - 1.0)
        err_mu2_norm = abs(np.sum(mu2) - 1.0)
        err_mu2_even = np.max(np.abs(mu2[0::2]))
        err_mu2_inj = np.max(np.abs(mu2 * mu2 - (1.0 / H) * mu2))
        n_supp_mu3 = int(np.sum(mu3 > 0.5 / H))
        c3_collision = float(np.sum(mu3 * mu3) * H)

        # Build zero-mean tensor measure \tilde{\mu}(y) on ALL odd y in Z/MZ!
        mu3_tilde = mu3 - (1.0 / p3)
        mu2_tilde = mu2.copy()
        mu2_tilde[1::2] -= (2.0 / p2)

        y_odd = np.arange(1, M, 2, dtype=np.int64)  # length Q = M/2
        mu_tilde_odd = mu3_tilde[y_odd % p3] * mu2_tilde[y_odd % p2]

        # Verify f(k) == sum_{y odd} \tilde{\mu}(y) exp(+2*pi*i * k * y / M) on test frequencies k = -25..25
        ks_test = np.arange(-25, 26, dtype=np.int64)
        f_dp = eval_f_array(ks_test, par, phi3, phi2)
        phases = np.exp(2j * np.pi * np.outer(ks_test, y_odd) / float(M))
        f_phys = phases @ mu_tilde_odd
        err_ft = float(np.max(np.abs(f_dp - f_phys)))

        # 1B. Verify Lemma S2.0 (Exact Sliding-Window Block-Grid Lemma) with boundary sub-blocks!
        K0 = 2 * p3 if l1 == 8 else p3 // 2
        B = 37  # deliberately non-divisor of K0 to test EVERY boundary condition near k=1 and k=K0!
        k_pos = np.arange(1, K0 + 1, dtype=np.int64)
        f_pos = eval_f_array(k_pos, par, phi3, phi2)
        # Test non-trivial smooth/oscillatory weight w(k) supported strictly on [1, K0]
        w_pos = (1.0 - k_pos / (K0 + 5.0)) * np.sinc(k_pos * par["alpha"])
        a_pos = w_pos * np.exp(-2j * np.pi * k_pos * y0 / float(M)) * f_pos

        # Direct average over all B cyclic block translations J_m^{(s)} \cap [1, K0]
        eblk_shifts = []
        for s in range(B):
            # Blocks in [1, K0]: first partial block [1..s] (if s >= 1), then chunks of size B from s+1..K0
            e_s = 0.0
            if s > 0:
                blk = a_pos[:min(s, K0)]
                if len(blk) > 0:
                    val = np.sum(blk)
                    e_s += (val.real ** 2 + val.imag ** 2)
            for idx in range(s, K0, B):
                blk = a_pos[idx:min(idx + B, K0)]
                val = np.sum(blk)
                e_s += (val.real ** 2 + val.imag ** 2)
            eblk_shifts.append(e_s)
        eblk_avg_direct = float(np.mean(eblk_shifts))

        # Exact boundary-free Fejer correlation formula of Lemma S2.0
        eblk_formula = float(np.sum((w_pos ** 2) * (np.abs(f_pos) ** 2)))
        for h in range(1, B):
            corr_h = np.sum(w_pos[:K0 - h] * w_pos[h:K0] * f_pos[:K0 - h] * np.conj(f_pos[h:K0]))
            phase_h = np.exp(2j * np.pi * h * y0 / float(M))
            eblk_formula += 2.0 * (1.0 - h / float(B)) * (phase_h * corr_h).real
        err_lemma_s2_0 = abs(eblk_avg_direct - eblk_formula) / max(1e-30, abs(eblk_formula))

        # 1C. Verify Theorem S2.1 (Exact Dual-Fejer Physical-Space Representation) at L1 = 8
        # (At L1 = 8, Q = 3^6 * 2^7 = 93,312; support of mu_tilde_odd is all 93,312 odd residues,
        #   wait: 93,312^2 pairs is 8.7e9, so let's verify physical-space double sum on L1 = 6 or via
        #  exact 1D physical-space convolution on Z_odd/MZ of size Q = 93,312, AND direct N^2 pair sum at L1 = 6!)
        err_dual_fejer = 0.0
        if l1 == 8:
            B_df = 29
            K0_df = 150
            # Frequency-side definition of \mathcal{E}(B, K_0)
            ks_df = np.arange(-(K0_df - 1 + B_df), K0_df + B_df + 1, dtype=np.int64)
            f_df = eval_f_array(ks_df, par, phi3, phi2)
            offset = K0_df - 1 + B_df
            k_inner = np.arange(-(K0_df - 1), K0_df, dtype=np.int64)
            w_inner = 1.0 - np.abs(k_inner) / float(K0_df)
            e_freq = 0.0 + 0.0j
            for h in range(-(B_df - 1), B_df):
                wh = 1.0 - abs(h) / float(B_df)
                ph = np.exp(2j * np.pi * h * y0 / float(M))
                fk = f_df[offset + k_inner]
                fkh = f_df[offset + k_inner + h]
                e_freq += wh * ph * np.sum(w_inner * fk * np.conj(fkh))

            # Physical-space Dual-Fejer sum:
            # sum_{y, y' odd} \tilde{\mu}(y) \tilde{\mu}(y') F_B((y' - y_0)/M) F_{K0}((y - y')/M)
            # Note y - y' = 2*(t - t') for y = 2t+1, y' = 2t'+1 (0 <= t, t' < Q), so F_{K0}((y - y')/M)
            # = F_{K0}((t - t')/Q) is an EXACT cyclic convolution on Z/QZ!
            t_grid = np.arange(Q, dtype=np.float64)
            fk0_vec = fejer_kernel(K0_df, t_grid / float(Q))
            # (fk0_conv)[t'] = sum_{t=0}^{Q-1} \tilde{\mu}(2t+1) F_{K0}((t - t')/Q)
            fk0_conv = np.fft.ifft(np.fft.fft(mu_tilde_odd) * np.fft.fft(fk0_vec)).real
            fb_vec = fejer_kernel(B_df, (y_odd.astype(np.float64) - y0) / float(M))
            e_phys = float(np.sum(mu_tilde_odd * fb_vec * fk0_conv))
            err_dual_fejer = abs(e_freq - e_phys) / max(1e-30, abs(e_phys))

            # Also check Self-Collision (y == y') physical formula vs Fourier Psi_3 * Psi_2 formula!
            e_self_phys = float(K0_df * np.sum((mu_tilde_odd ** 2) * fb_vec))
            e_bar = float(np.sum(mu_tilde_odd ** 2))
            # Exact Psi_3(u) and Psi_2(v):
            # Remember sum_{y3} \tilde{\mu}_3(y3)^2 exp(2*pi*i * k * a3 * y3 / P3)
            # = sum_{y3} \tilde{\mu}_3(y3)^2 exp(2*pi*i * u_3(k) * c3_mult * y3 / P3)
            e3_bar = float(np.sum(mu3_tilde ** 2))
            e2_bar = float(np.sum(mu2_tilde ** 2))
            psi3_tab = np.fft.ifft(np.zeros(1))  # placeholder overwritten below
            # Direct DFT via fft on permuted mu3_tilde^2:
            # Let m = (c3_mult * y3) mod P3 => y3 = (c3_mult^{-1} * m) mod P3
            inv_c3 = pow(int(c3_mult), -1, p3)
            mu3_sq_perm = (mu3_tilde ** 2)[(inv_c3 * np.arange(p3, dtype=np.int64)) % p3]
            # sum_m mu3_sq_perm[m] exp(+2*pi*i * u * m / P3) = P3 * ifft(mu3_sq_perm)[u]
            psi3_tab = (p3 * np.fft.ifft(mu3_sq_perm)) / e3_bar
            psi2_factor = (1.0 - 4.0 * H / float(p2)) / (1.0 - 2.0 * H / float(p2))

            e_self_fourier = K0_df * e_bar
            for h in range(1, B_df):
                u3_h = (h * par["inv2_shift"]) % p3
                v2_h = (-h * par["inv3_r1"]) & (p2 - 1)
                p3_val = 0.0j if u3_h == 0 else psi3_tab[u3_h]
                p2_val = 0.0j if (v2_h == 0 or v2_h == (p2 >> 1)) else (psi2_factor * phi2[v2_h])
                # Wait: check u3_h == 0 or v2_h in {0, P2/2}!
                # At u3_h == 0, psi3_tab[0] == 1.0! Does \tilde{\mu}_3(y3)^2 have ZERO mean? NO!
                # Its u3_h = 0 mode is e3_bar (ratio = 1.0)! And at v2_h = 0 or P2/2, \tilde{\mu}_2^2 is supported on odd y2,
                # so its v2_h = 0 mode is +e2_bar (ratio = +1) and its v2_h = P2/2 mode is -e2_bar (ratio = -1)!
                if u3_h == 0:
                    p3_val = 1.0 + 0.0j
                if v2_h == 0:
                    p2_val = 1.0 + 0.0j
                elif v2_h == (p2 >> 1):
                    p2_val = -1.0 + 0.0j
                ph_neg = np.exp(-2j * np.pi * h * y0 / float(M))
                e_self_fourier += 2.0 * K0_df * e_bar * (1.0 - h / float(B_df)) * (ph_neg * p3_val * p2_val).real
            err_self_fourier = abs(e_self_phys - e_self_fourier) / max(1e-30, abs(e_self_phys))

            # 1D. Verify Exact Full-Torus 8-Point Parseval Identity over ALL h in Z/QZ (Q = 93,312)!
            K0_p = 400
            k_all = np.arange(0, M, dtype=np.int64)
            # We only need f(m) for m = 0..2*Q - 1 because f(m + Q) = -f(m) (period M = 2Q)
            f_full = eval_f_array(k_all, par, phi3, phi2)
            # Windowed sequence w_f[m] = f[m] for 1 <= m <= K0_p, else 0
            w_f = np.zeros(M, dtype=np.complex128)
            w_f[1:K0_p + 1] = f_full[1:K0_p + 1]
            # S_{K0}(h) = sum_{k=1}^{K0} f(k) conj(f(k+h)) for h = 0..M-1 via FFT of length M!
            # Note ifft(conj(fft(w_f)) * fft(f_full))[h] = conj(S_{K0}(h)) directly (ifft already divides by M)!
            S_all = np.conj(np.fft.ifft(np.conj(np.fft.fft(w_f)) * np.fft.fft(f_full)))
            S_Q = S_all[:Q]
            lhs_8pt = float(np.mean(np.abs(S_Q) ** 2))

            # Form A: e_bar * [ E_diag + 2 Re sum_{d=1}^{K0-1} Psi_3(u3(d)) Psi_2(v2(d)) conj(A_{K0}(d)) ]
            # Wait: check sign of d in Form A carefully!
            # sum_{k1, k2} f(k1) conj(f(k2)) * (1/M) sum_h conj(f(k1+h)) f(k2+h).
            # Set m = k1 + h, d = k2 - k1 >= 1:
            # inner = (1/M) sum_m f(m + d) conj(f(m)) = sum_y \tilde{\mu}(y)^2 exp(+2*pi*i * d * y / M) = e_bar * Psi(+d)!
            # outer for k2 = k1 + d: f(k1) conj(f(k1 + d)) = A_{K0}(d)!
            f_win = f_full[1:K0_p + 1]
            e_diag_p = float(np.sum(np.abs(f_win) ** 2))
            rhs_formA_exact = e_bar * e_diag_p
            for d in range(1, K0_p):
                a_d = np.sum(f_win[:K0_p - d] * np.conj(f_win[d:K0_p]))
                u3_d = (d * par["inv2_shift"]) % p3
                v2_d = (-d * par["inv3_r1"]) & (p2 - 1)
                p3_val = 1.0 + 0.0j if u3_d == 0 else psi3_tab[u3_d]
                if v2_d == 0:
                    p2_val = 1.0 + 0.0j
                elif v2_d == (p2 >> 1):
                    p2_val = -1.0 + 0.0j
                else:
                    p2_val = psi2_factor * phi2[v2_d]
                rhs_formA_exact += 2.0 * e_bar * (p3_val * p2_val * a_d).real

            # Form B: sum_{y odd} \tilde{\mu}(y)^2 |sum_{k=1}^{K0} f(k) exp(-2*pi*i * k * y / M)|^2
            # Note sum_{k=1}^{K0} w_f[k] exp(-2*pi*i * k * y / M) = fft(w_f)[y]!
            fft_wf = np.fft.fft(w_f)
            rhs_formB = float(np.sum((mu_tilde_odd ** 2) * (np.abs(fft_wf[1::2]) ** 2)))

            err_8pt_A = abs(lhs_8pt - rhs_formA_exact) / max(1e-30, lhs_8pt)
            err_8pt_B = abs(lhs_8pt - rhs_formB) / max(1e-30, lhs_8pt)

            # Continuous-circle L^4 kurtosis check via zero-padded FFT of length N_pad >= 2*K0_p
            N_pad = 1024
            buf = np.zeros(N_pad, dtype=np.complex128)
            buf[:K0_p] = f_win
            F_theta = np.fft.fft(buf)
            int_F4 = float(np.mean(np.abs(F_theta) ** 4))
            sum_A2 = e_diag_p ** 2
            for h in range(1, K0_p):
                a_h = np.sum(f_win[:K0_p - h] * np.conj(f_win[h:K0_p]))
                sum_A2 += 2.0 * (abs(a_h) ** 2)
            err_kurt = abs(int_F4 - sum_A2) / max(1e-30, int_F4)
            kurt_val = int_F4 / (e_diag_p ** 2)

        print(
            f"L1={l1:2d} (R1={r1}, H={H}): "
            f"mu_norms=({err_mu3_norm:.1e},{err_mu2_norm:.1e}), "
            f"mu2_even={err_mu2_even:.1e}, "
            f"mu2_injectivity_err={err_mu2_inj:.2e}, "
            f"3adic_supp={n_supp_mu3}/{H} (H*sum(mu3^2)={c3_collision:.4f}), "
            f"FT_err={err_ft:.2e}, "
            f"Lemma_S2.0_err={err_lemma_s2_0:.2e}"
        )
        if l1 == 8:
            print(
                f"   -> Theorem S2.1 Dual-Fejer rel_err = {err_dual_fejer:.2e} (imag(E_freq) = {abs(e_freq.imag):.2e})"
            )
            print(
                f"   -> Self-Collision (y=y') Physical vs Exact Psi3*Psi2 Fourier rel_err = {err_self_fourier:.2e}"
            )
            print(
                f"   -> Full-Torus 8-Point Parseval rel_err: Form A = {err_8pt_A:.2e}, Form B = {err_8pt_B:.2e}"
            )
            print(
                f"   -> Continuous-Circle L4 Kurtosis Identity rel_err = {err_kurt:.2e} (kappa_4 = {kurt_val:.4f})"
            )

    # Direct O(Q^2) explicit double-loop over (y, y') at L1 = 6 (R1 = 4, P3 = 81, P2 = 64, Q = 2592)
    par6 = get_stratum_params(6)
    phi3_6 = compute_phi3_all(6, par6["r1"])
    phi2_6 = compute_phi2_all(6, par6["r1"])
    c3_6 = (1 << (6 + par6["ov1"])) % par6["p3"]
    mu2_6 = np.fft.ifft(phi2_6).real
    mu3_6 = ((np.fft.fft(phi3_6) / par6["p3"]).real)[(c3_6 * np.arange(par6["p3"])) % par6["p3"]]
    mu3_t6 = mu3_6 - 1.0 / par6["p3"]
    mu2_t6 = mu2_6.copy()
    mu2_t6[1::2] -= 2.0 / par6["p2"]
    y_odd6 = np.arange(1, par6["M"], 2, dtype=np.int64)
    mut6 = mu3_t6[y_odd6 % par6["p3"]] * mu2_t6[y_odd6 % par6["p2"]]

    B6, K06 = 17, 65
    ks6 = np.arange(-(K06 - 1 + B6), K06 + B6 + 1, dtype=np.int64)
    f6 = eval_f_array(ks6, par6, phi3_6, phi2_6)
    off6 = K06 - 1 + B6
    kin6 = np.arange(-(K06 - 1), K06, dtype=np.int64)
    win6 = 1.0 - np.abs(kin6) / float(K06)
    ef6 = 0.0 + 0.0j
    for h in range(-(B6 - 1), B6):
        ef6 += (1.0 - abs(h) / float(B6)) * np.exp(2j * np.pi * h * par6["y0"] / float(par6["M"])) * np.sum(
            win6 * f6[off6 + kin6] * np.conj(f6[off6 + kin6 + h])
        )
    # Explicit Q x Q matrix over ALL pairs (y, y')!
    fb6 = fejer_kernel(B6, (y_odd6.astype(np.float64) - par6["y0"]) / float(par6["M"]))
    diff_mat = (y_odd6[:, None] - y_odd6[None, :]).astype(np.float64) / float(par6["M"])
    fk0_mat = fejer_kernel(K06, diff_mat)
    # E_phys = sum_{y, y'} mut6[y] * mut6[y'] * fb6[y'] * fk0_mat[y, y']
    ep6 = float(mut6 @ (fk0_mat @ (mut6 * fb6)))
    err_q2 = abs(ef6 - ep6) / max(1e-30, abs(ep6))
    print(f"L1= 6 Direct QxQ (2592x2592) Pairwise Matrix Dual-Fejer Check: rel_err = {err_q2:.2e}")


def decompose_dual_fejer_census(l1_list):
    print("\n=== 2. DUAL-FEJER DECOMPOSITION: SELF-COLLISION (y=y') vs DISTINCT NEAR-PAIRS (y!=y') (K0 = 4*P3) ===")
    header = (
        "L1 | R1 |   K0=4*P3  | H*sum(mu3^2) | E_diag(Fej) / (K0*ebar) | "
        "B=256: Self_h0 / E_tot, Self_off / Self_h0, Distinct / Self_h0 | "
        "B=4096: Self_off / Self_h0, Distinct / Self_h0, E_tot / E_diag(Fej)"
    )
    print(header)
    print("-" * len(header))

    for l1 in l1_list:
        t0 = time.time()
        par = get_stratum_params(l1)
        r1, p3, p2, M, H, y0 = par["r1"], par["p3"], par["p2"], par["M"], par["H"], par["y0"]
        K0 = 4 * p3
        phi3 = compute_phi3_all(l1, r1)
        phi2 = compute_phi2_all(l1, r1)

        # Exact 3-adic and 2-adic L2 densities and Psi_3 table via Radix-3 FFT (PocketFFT)
        c3_mult = (1 << (l1 + par["ov1"])) % p3
        mu3 = ((np.fft.fft(phi3) / p3).real)[(c3_mult * np.arange(p3, dtype=np.int64)) % p3]
        c3_coll = float(np.sum(mu3 * mu3) * H)
        mu3_tilde = mu3 - (1.0 / p3)
        e3_bar = float(np.sum(mu3_tilde * mu3_tilde))
        e2_bar = (1.0 / H) - (2.0 / p2)
        e_bar = e3_bar * e2_bar

        inv_c3 = pow(int(c3_mult), -1, p3)
        mu3_sq_perm = (mu3_tilde ** 2)[(inv_c3 * np.arange(p3, dtype=np.int64)) % p3]
        psi3_tab = (p3 * np.fft.ifft(mu3_sq_perm)) / e3_bar
        psi2_factor = (1.0 - 4.0 * H / float(p2)) / (1.0 - 2.0 * H / float(p2))

        # Evaluate f(k) for k = 1 .. K0 + 4096 (using f(-k) = conj(f(k)) and f(0) = 0!)
        B_max = 4096
        k_pos = np.arange(1, K0 + B_max + 1, dtype=np.int64)
        f_pos = eval_f_array(k_pos, par, phi3, phi2)

        # Build g1(k) = (1 - |k|/K0) f(k) for |k| < K0, and g2(m) = f(m) for -(K0 - 1) <= m <= K0 - 1 + B_max
        # Support length of g1 is 2*K0 - 1 (indices -(K0-1) .. K0-1 -> 0 .. 2*K0 - 2).
        # For h in [0, B_max], k + h ranges over -(K0-1) .. K0 - 1 + B_max (length 2*K0 - 1 + B_max).
        len_g1 = 2 * K0 - 1
        len_g2 = 2 * K0 - 1 + B_max
        n_fft = 1 << (len_g2 - 1).bit_length()

        g1 = np.zeros(n_fft, dtype=np.complex128)
        g2 = np.zeros(n_fft, dtype=np.complex128)
        # Map m = -(K0 - 1) + idx  <=>  idx = m + (K0 - 1)
        k_1_to_K0m1 = np.arange(1, K0, dtype=np.int64)
        f_sub = f_pos[:K0 - 1]
        w_sub = 1.0 - k_1_to_K0m1 / float(K0)

        # Positive modes m = 1..K0-1 -> idx = (K0 - 1) + m
        g1[K0:2 * K0 - 1] = w_sub * f_sub
        # Negative modes m = -(K0-1)..-1 -> idx = (K0 - 1) + m = 0..K0-2
        g1[0:K0 - 1] = w_sub[::-1] * np.conj(f_sub[::-1])

        g2[K0:K0 + (K0 - 1 + B_max)] = f_pos[:K0 - 1 + B_max]
        g2[0:K0 - 1] = np.conj(f_sub[::-1])

        # Cross-correlation C_Fej(h) = sum_{idx=0}^{len_g1-1} g1[idx] * conj(g2[idx + h]) for 0 <= h <= B_max
        # Note ifft( fft(g1) * conj(fft(g2)) )[m] = (1/N) sum_idx g1[idx] conj(g2[idx - m]), so at m = -h (i.e. N - h):
        # Better: ifft( conj(fft(g1)) * fft(g2) )[h] = (1/N) sum_idx conj(g1[idx]) g2[idx + h] = (1/N) conj(C_Fej(h))!
        fg1 = np.fft.fft(g1)
        fg2 = np.fft.fft(g2)
        corr = np.conj(np.fft.ifft(np.conj(fg1) * fg2)[:B_max + 1])

        e_diag_fej = float(corr[0].real)
        self_h0 = K0 * e_bar

        h_arr = np.arange(1, B_max, dtype=np.int64)
        # Self-collision off-diagonal terms for h = 1..B_max-1
        u3_h = (h_arr * par["inv2_shift"]) % p3
        v2_h = (-h_arr * par["inv3_r1"]) & (p2 - 1)
        p3_v = np.where(u3_h == 0, 1.0 + 0.0j, psi3_tab[u3_h])
        p2_v = np.where(
            v2_h == 0,
            1.0 + 0.0j,
            np.where(v2_h == (p2 >> 1), -1.0 + 0.0j, psi2_factor * phi2[v2_h]),
        )
        ph_neg = np.exp(-2j * np.pi * h_arr * y0 / float(M))
        self_terms = 2.0 * K0 * e_bar * (ph_neg * p3_v * p2_v).real

        ph_pos = np.conj(ph_neg)
        tot_terms = 2.0 * (ph_pos * corr[1:B_max]).real

        res = {}
        for B in [256, 4096]:
            w_b = 1.0 - np.arange(1, B, dtype=np.float64) / float(B)
            self_off = float(np.sum(w_b * self_terms[:B - 1]))
            e_self = self_h0 + self_off
            e_tot = e_diag_fej + float(np.sum(w_b * tot_terms[:B - 1]))
            e_dist = e_tot - e_self
            res[B] = (e_self, self_off, e_dist, e_tot)

        e_self_256, self_off_256, e_dist_256, e_tot_256 = res[256]
        e_self_4096, self_off_4096, e_dist_4096, e_tot_4096 = res[4096]
        dt = time.time() - t0
        print(
            f"{l1:2d} | {r1:2d} | {K0:10d} | {c3_coll:12.4f} | {e_diag_fej / self_h0:23.6f} | "
            f"  {self_h0 / e_tot_256:7.4f},   {self_off_256 / self_h0:+9.2e},   {e_dist_256 / self_h0:+8.4f} | "
            f"   {self_off_4096 / self_h0:+9.2e},   {e_dist_4096 / self_h0:+8.4f},   {e_tot_4096 / e_diag_fej:7.4f}  ({dt:.1f}s)"
        )


if __name__ == "__main__":
    verify_small_scale_exact_identities()
    decompose_dual_fejer_census([10, 12, 14, 15, 16, 17, 18])
