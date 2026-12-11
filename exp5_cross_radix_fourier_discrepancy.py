#!/usr/bin/env python3
"""Direction 2: Cross-Radix Carry-Discrepancy & Exact Fourier Spectrum of Terras Bad Cones.

Experiments:
  5A. Exact Erdős-Turán & Weyl Exponential-Sum Discrepancy of m -> (3^r m + C) mod 2^k
      across short intervals m in [1, M], showing why post-horizon drift snaps to -0.41504.
  5B. Exact 2^S-Point FFT (up to S = 20, N = 1,048,576) of the Terras Bad-Cone Indicator 1_{B_S}
      on Z / 2^S Z — measuring the exact decay of |hat{1}_{B_S}(xi)| / |B_S| on the ONLY
      frequencies not annihilated by [0, 2^L) (namely nu_2(xi) < S - L, especially small odd xi!).
  5C. Exact Short-Interval Intersection [0, 2^L) cap B_S vs Haar Expectation 2^L |B_S| / 2^S
      and Exact Fourier Discrepancy Decomposition.
  5D. Multiplicative-Orbit Fourier Mixing (xi -> 3^r xi mod 2^k): measuring Korobov / Bourgain-style
      Dirichlet-kernel suppression along orbits of <3> in (Z / 2^k Z)^x.
"""

import json
import math
import time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LAB_DIR = Path(__file__).resolve().parent
LAB_DIR.mkdir(parents=True, exist_ok=True)
ART_DIR = (Path(__file__).resolve().parent / "figures")


def v2_arr(arr: np.ndarray) -> np.ndarray:
    """Vectorized 2-adic valuation nu_2(x) for positive integer array."""
    lowbit = arr & (-arr)
    return np.round(np.log2(lowbit)).astype(np.int32)


# =============================================================================
# 5A: Short-Interval Discrepancy of Affine Cross-Radix Refresh psi(m) = 3^r m + C mod 2^k
# =============================================================================
def run_exp_5a_affine_carry_discrepancy(k: int = 16):
    """For horizon exit step counts r = 1..16 and short interval sizes M in [256, 1024, 4096, 16384],
    compute:
      1. Exact 2-adic LTE valuation nu_2(3^r - 1)
      2. Exact Kolmogorov / Star Discrepancy D_M^*( { (3^r m) / 2^k mod 1 : 1 <= m <= M } )
      3. Exact worst-case expected next-step drift discrepancy |E_{m<=M}[delta(3^r m + c)] - (-0.4150375)|
         over odd exits.
    """
    mod = 1 << k
    haar_1step = math.log2(3.0) - 2.0
    rows = []
    for r in range(1, 17):
        a = pow(3, r, mod)
        diff = abs((3 ** r) - 1)
        lte_v2 = (diff & -diff).bit_length() - 1

        # Star discrepancy for M = 1024 and M = 4096:
        disc_by_M = {}
        drift_err_by_M = {}
        for M in (256, 1024, 4096):
            ms = np.arange(1, M + 1, dtype=np.int64)
            u = ((a * ms) & (mod - 1)) / float(mod)
            u_sorted = np.sort(u)
            ecdf_hi = np.arange(1, M + 1, dtype=np.float64) / M
            ecdf_lo = np.arange(0, M, dtype=np.float64) / M
            d_star = float(max(np.max(np.abs(ecdf_hi - u_sorted)), np.max(np.abs(u_sorted - ecdf_lo))))
            disc_by_M[str(M)] = round(d_star, 6)

            # Evaluate 1-step Syracuse drift on odd projections ((3^r * m + 1) | 1) or odd m -> 3^r*(2m+1) + 2:
            # Note: for odd u = 3^r * (2*m - 1) + 2c (always odd since 3^r is odd!), every m gives an odd exit!
            odd_exits = (a * (2 * ms - 1) + 2)  # strictly odd positive integers!
            vals = 3 * odd_exits + 1
            vs = v2_arr(vals)
            mean_drift = float(np.mean(np.log2(3.0) - vs))
            drift_err_by_M[str(M)] = round(abs(mean_drift - haar_1step), 6)

        rows.append({
            "exit_steps_r": r,
            "3_pow_r_mod_2_16": int(a),
            "lte_nu2_of_3r_minus_1": lte_v2,
            "star_discrepancy_D_M": disc_by_M,
            "1step_drift_err_vs_haar": drift_err_by_M,
        })
    return rows


# =============================================================================
# 5B & 5C: Exact 2^S-Point FFT of Terras Bad-Cone Indicator 1_{B_S} on Z / 2^S Z
# =============================================================================
def build_terras_bad_set_indicator(S: int) -> np.ndarray:
    """Vectorized construction of the exact Terras non-contracting set B_S subset Z / 2^S Z.

    Under the compressed Collatz map T_bit(x) = (3x+1)/2 if x odd else x/2:
    Every residue x in {0, 1, ..., 2^S - 1} has a UNIQUE deterministic parity vector
    (eps_0, ..., eps_{S-1}) in {0, 1}^S (Terras's exact bijection!).
    At step t in 1..S, let r_t = eps_0 + ... + eps_{t-1} be the number of odd steps so far.
    The asymptotic multiplier at step t is 3^{r_t} / 2^t >= 1  <=>  r_t * log2(3) >= t.
    x belongs to the surviving glide/bad cone B_S iff for ALL t in 1..S, r_t * log2(3) >= t!
    (Note: x = 0 has eps = (0,...,0), immediately drops at t=1; x odd has eps_0 = 1, r_1*1.585 >= 1.)
    """
    N = 1 << S
    x = np.arange(N, dtype=np.int64)
    alive = np.ones(N, dtype=bool)
    r_count = np.zeros(N, dtype=np.int32)
    log2_3 = math.log2(3.0)

    cur = x.copy()
    for t in range(1, S + 1):
        eps = (cur & 1).astype(np.int32)
        r_count += eps
        # Exact integer comparison 3^{r_t} >= 2^t via threshold ceil(t / log2(3)):
        min_r = int(math.ceil(t / log2_3 - 1e-12))
        alive &= (r_count >= min_r)
        # Advance T_bit: odd -> (3*cur + 1) >> 1, even -> cur >> 1
        cur = np.where(eps == 1, (3 * cur + 1) >> 1, cur >> 1)

    return alive.astype(np.float64)


def run_exp_5b_5c_terras_fft_and_short_intervals(max_S: int = 20):
    """Run exact 2^S-point FFT on 1_{B_S} for S = 6..max_S (up to 2^20 = 1,048,576):
      1. Measure |B_S| / 2^S (density of surviving cones).
      2. Remember: for [0, 2^L), hat{1}_{[0, 2^L)}(-xi) == 0 for ALL xi with nu_2(xi) >= S - L!
         The ONLY active frequencies in |[0, 2^L) cap B_S| - 2^L |B_S|/2^S are xi with nu_2(xi) < S - L,
         dominated by small Archimedean frequencies min(xi, 2^S - xi) <= K!
      3. Track the peak normalized Fourier coefficient max |hat{1}_{B_S}(xi)| / |B_S| across:
         - Deepest cross-scale carry modes: ODD frequencies (nu_2(xi) = 0)!
         - Low-Archimedean window: 1 <= xi <= 64 (the dangerous modes for short intervals [0, 2^L))!
      4. Directly compare exact |[0, 2^L) cap B_S| against Haar prediction 2^L |B_S| / 2^S!
    """
    fft_scaling = []
    interval_audits = []

    for S in range(6, max_S + 1):
        N = 1 << S
        ind = build_terras_bad_set_indicator(S)
        b_size = int(np.sum(ind))
        density = b_size / N

        # Exact FFT on Z / 2^S Z: hat_f[xi] = sum_{x=0}^{N-1} ind[x] * exp(-2pi i xi x / N)
        hat = np.fft.fft(ind)
        mag = np.abs(hat)

        # Odd frequencies xi = 1, 3, 5, ..., N-1 (nu_2(xi) == 0: true S-bit cross-scale modes!)
        odd_mags = mag[1::2]
        max_odd_norm_over_B = float(np.max(odd_mags)) / max(1, b_size)
        max_odd_norm_over_N = float(np.max(odd_mags)) / N
        rms_odd_over_sqrtB = float(np.sqrt(np.mean(odd_mags ** 2))) / math.sqrt(max(1, b_size))

        # Dangerous low-Archimedean frequencies 1 <= xi <= min(64, N//2) (odd AND all non-zero):
        w_lim = min(64, N // 2)
        low_arch_all_over_B = float(np.max(mag[1 : w_lim + 1])) / max(1, b_size)
        low_arch_odd_over_B = float(np.max(mag[1 : w_lim + 1 : 2])) / max(1, b_size)

        # Exact L1 Dirichlet-weighted Fourier error bound for L = S // 2:
        L_half = S // 2
        N_int = 1 << L_half
        # Exact count in [0, 2^{L_half}):
        exact_hit = int(np.sum(ind[:N_int]))
        haar_exp = N_int * density

        # Compute exact active Fourier sum for [0, 2^{L_half}):
        # hat{1}_{[0, 2^L)}(-xi) = sum_{x=0}^{2^L-1} exp(2pi i xi x / 2^S)
        # Note: vanishes identically whenever 2^{S-L} | xi!
        xis = np.arange(1, N, dtype=np.float64)
        # Mask where (xi * 2^L) % 2^S != 0, i.e. xi % 2^{S-L} != 0:
        stride_zero = 1 << (S - L_half)
        active_mask = (np.arange(1, N) % stride_zero) != 0
        act_xis = xis[active_mask]
        dirichlet_mag = np.abs(np.sin(np.pi * act_xis * N_int / N) / np.sin(np.pi * act_xis / N))
        l1_fourier_upper_bound = float(np.sum(dirichlet_mag * mag[1:][active_mask]) / N)

        fft_scaling.append({
            "S": S,
            "N_mod": N,
            "B_S_count": b_size,
            "B_S_density": round(density, 7),
            "max_odd_hat_over_BS": round(max_odd_norm_over_B, 6),
            "max_odd_hat_over_N": round(max_odd_norm_over_N, 7),
            "low_arch_odd_1_to_64_over_BS": round(low_arch_odd_over_B, 6),
            "low_arch_all_1_to_64_over_BS": round(low_arch_all_over_B, 6),
            "rms_odd_over_sqrt_BS": round(rms_odd_over_sqrtB, 6),
            "L_half": L_half,
            "short_interval_exact_hits": exact_hit,
            "short_interval_haar_expected": round(haar_exp, 3),
            "short_interval_abs_discrepancy": round(abs(exact_hit - haar_exp), 3),
            "fourier_l1_triangle_bound": round(l1_fourier_upper_bound, 3),
        })

    # At S = max_S (2^20 = 1,048,576), sweep short interval bit-lengths L = 6..19!
    ind_max = build_terras_bad_set_indicator(max_S)
    N_max = 1 << max_S
    dens_max = float(np.sum(ind_max)) / N_max
    for L in range(6, max_S):
        M_L = 1 << L
        hits = int(np.sum(ind_max[:M_L]))
        exp_h = M_L * dens_max
        rel_ratio = hits / max(1e-9, exp_h)
        interval_audits.append({
            "S": max_S,
            "L_interval_bits": L,
            "interval_size_2_pow_L": M_L,
            "exact_bad_cone_hits": hits,
            "haar_expected_hits": round(exp_h, 3),
            "actual_over_haar_ratio": round(rel_ratio, 4),
        })

    return fft_scaling, interval_audits


# =============================================================================
# 5D: Multiplicative-Orbit Dirichlet Suppression Along <3> in (Z / 2^k Z)^x
# =============================================================================
def run_exp_5d_multiplicative_orbit_suppression(k_vals=(10, 12, 14, 16, 18)):
    """Why does multiplying by 3^r destroy short-interval concentration?
    In Fourier space on Z / 2^k Z, a short interval I = [0, 2^L) has Dirichlet weight
      W_I(xi) = |hat{1}_I(xi)| / |I| <= min(1, 2^k / (2 * |I| * min(xi, 2^k - xi))),
    which is LARGE (~1) ONLY on the tiny Archimedean neighborhood min(xi, 2^k - xi) <= 2^{k-L},
    and TINY (~ 2^{-(k-L)}) everywhere else!
    Under r steps of multiplication by 3, frequency xi is transported along the multiplicative
    coset xi -> 3^r * xi mod 2^k!
    We compute the exact Korobov / Bourgain orbit-averaged Dirichlet weight:
      Omega(k, L, R) = max_{xi odd}  (1/R) sum_{r=1}^{R} (|hat{1}_{[0, 2^L)}(3^r xi)| / 2^L)
    showing how rapidly the <3>-orbit escapes the dangerous low-Archimedean cone!
    """
    orbit_rows = []
    for k in k_vals:
        N = 1 << k
        L = k // 2
        M = 1 << L
        # All odd frequencies xi in 1, 3, ..., 2^k - 1:
        odd_xis = np.arange(1, N, 2, dtype=np.int64)

        def dirichlet_norm(xis_arr):
            # Exact |sin(pi * xi * M / N) / (M * sin(pi * xi / N))|
            rem = (xis_arr * M) & (N - 1)
            num = np.abs(np.sin(np.pi * rem / N))
            den = M * np.abs(np.sin(np.pi * xis_arr / N))
            return num / np.maximum(den, 1e-15)

        w_single_max = float(np.max(dirichlet_norm(odd_xis)))  # ~ 1.0 at xi = 1!
        avg_by_R = {}
        for R in (4, 8, 16, 32):
            acc = np.zeros_like(odd_xis, dtype=np.float64)
            mult = 1
            for _ in range(R):
                mult = (mult * 3) & (N - 1)
                shifted = (odd_xis * mult) & (N - 1)
                acc += dirichlet_norm(shifted)
            avg_by_R[str(R)] = round(float(np.max(acc / R)), 6)

        orbit_rows.append({
            "k_bits": k,
            "L_interval_bits": L,
            "single_step_worst_dirichlet_xi1": round(w_single_max, 5),
            "orbit_averaged_worst_dirichlet_by_R": avg_by_R,
        })
    return orbit_rows


def render_fourier_discrepancy_dashboard(exp5a, fft_scaling, interval_audits, exp5d):
    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.5), dpi=160)
    fig.patch.set_facecolor("#080f1c")
    for ax in axes.flat:
        ax.set_facecolor("#0e1a30")
        for sp in ax.spines.values():
            sp.set_color("#2a4a75")

    # Panel 1: Exact 2^S FFT Decay of |hat{1}_{B_S}(xi)| / |B_S| on Cross-Scale Carry Modes
    ax = axes[0, 0]
    S_arr = [x["S"] for x in fft_scaling]
    max_odd_B = [x["max_odd_hat_over_BS"] for x in fft_scaling]
    low_odd_B = [x["low_arch_odd_1_to_64_over_BS"] for x in fft_scaling]
    max_odd_N = [x["max_odd_hat_over_N"] for x in fft_scaling]
    ax.semilogy(S_arr, max_odd_B, "o-", color="#22d3ee", lw=2.3, label="Max Odd Carry Mode: max_{xi odd} |hat(1_{B_S})| / |B_S|")
    ax.semilogy(S_arr, low_odd_B, "s-", color="#34d399", lw=2.3, label="Low-Archimedean Odd (1<=xi<=63): |hat(1_{B_S})| / |B_S|")
    ax.semilogy(S_arr, max_odd_N, "^--", color="#fbbf24", lw=2.0, label="Global Fourier Weight: max_{xi odd} |hat(1_{B_S})| / 2^S")
    ax.set_title("1. Exact 2^S-Point FFT of Terras Bad Set B_S (Up to 2^20 = 1,048,576)", fontsize=11.5, fontweight="bold", color="#f1f5f9")
    ax.set_xlabel("Parity-Horizon Depth S (Bits)", color="#94a3b8")
    ax.set_ylabel("Normalized Fourier Amplitude (log scale)", color="#94a3b8")
    ax.grid(True, which="both", alpha=0.22)
    ax.legend(fontsize=8.2)

    # Panel 2: Exact Short-Interval Hits |[0, 2^L) cap B_{20}| vs Haar Expectation 2^L |B_{20}| / 2^{20}
    ax = axes[0, 1]
    Ls = [x["L_interval_bits"] for x in interval_audits]
    exact_h = [x["exact_bad_cone_hits"] for x in interval_audits]
    haar_h = [x["haar_expected_hits"] for x in interval_audits]
    ax.semilogy(Ls, haar_h, "o--", color="#fbbf24", lw=2.2, label="Haar Equidistributed Prediction: 2^L * |B_20| / 2^20")
    ax.semilogy(Ls, exact_h, "s-", color="#22d3ee", lw=2.4, label="Exact True Count: |[0, 2^L) cap B_20|")
    ax.set_title("2. Short-Interval Equidistribution: |[0, 2^L) cap B_20| Tracks Haar!", fontsize=11.5, fontweight="bold", color="#f1f5f9")
    ax.set_xlabel("Short-Interval Bit-Length L (Integers n < 2^L inside Z / 2^20 Z)", color="#94a3b8")
    ax.set_ylabel("Number of Surviving Bad-Cone Integers", color="#94a3b8")
    ax.grid(True, which="both", alpha=0.22)
    ax.legend(fontsize=8.5)

    # Panel 3: <3>-Orbit Dirichlet Kernel Suppression (xi -> 3^r xi mod 2^k)
    ax = axes[1, 0]
    ks = [x["k_bits"] for x in exp5d]
    r1 = [x["single_step_worst_dirichlet_xi1"] for x in exp5d]
    r4 = [x["orbit_averaged_worst_dirichlet_by_R"]["4"] for x in exp5d]
    r8 = [x["orbit_averaged_worst_dirichlet_by_R"]["8"] for x in exp5d]
    r16 = [x["orbit_averaged_worst_dirichlet_by_R"]["16"] for x in exp5d]
    r32 = [x["orbit_averaged_worst_dirichlet_by_R"]["32"] for x in exp5d]
    ax.plot(ks, r1, "o--", color="#f87171", lw=2, label="Single Frequency Worst Case (xi=1): ~ 1.0")
    ax.plot(ks, r4, "s-", color="#fbbf24", lw=2, label="<3>-Orbit Average (R = 4 refreshes)")
    ax.plot(ks, r8, "^-", color="#22d3ee", lw=2.2, label="<3>-Orbit Average (R = 8 refreshes)")
    ax.plot(ks, r16, "d-", color="#34d399", lw=2.3, label="<3>-Orbit Average (R = 16 refreshes)")
    ax.plot(ks, r32, "*-", color="#a78bfa", lw=2.3, label="<3>-Orbit Average (R = 32 refreshes)")
    ax.set_title("3. Multiplicative <3>-Orbit Scatters Low-Archimedean Frequencies", fontsize=11.5, fontweight="bold", color="#f1f5f9")
    ax.set_xlabel("Modulus Depth k (Short Interval L = k/2)", color="#94a3b8")
    ax.set_ylabel("Worst-Case Orbit-Averaged Dirichlet Weight", color="#94a3b8")
    ax.grid(True, alpha=0.22)
    ax.legend(fontsize=8.2)

    # Panel 4: Exact Triangle-Inequality Fourier L1 Barrier vs True Discrepancy (The Cancellation Lock!)
    ax = axes[1, 1]
    S_arr2 = [x["S"] for x in fft_scaling]
    true_disc = [max(0.05, x["short_interval_abs_discrepancy"]) for x in fft_scaling]
    haar_e2 = [x["short_interval_haar_expected"] for x in fft_scaling]
    l1_bnd = [x["fourier_l1_triangle_bound"] for x in fft_scaling]
    ax.semilogy(S_arr2, l1_bnd, "o--", color="#f87171", lw=2.2, label="Naive Triangle-Inequality Sum(|hat(1_I)| * |hat(1_{B_S})|) / 2^S")
    ax.semilogy(S_arr2, haar_e2, "^-", color="#fbbf24", lw=2.2, label="Haar Main Term: 2^{S/2} * |B_S| / 2^S")
    ax.semilogy(S_arr2, true_disc, "s-", color="#34d399", lw=2.4, label="Actual Signed Discrepancy: |Hits - Haar| (Massive Phase Cancel!)")
    ax.set_title("4. The Exact Analytic Gap: Triangle Inequality vs Signed Phase Cancellation", fontsize=11.5, fontweight="bold", color="#f1f5f9")
    ax.set_xlabel("Horizon Depth S (Evaluating Interval [0, 2^{S/2}))", color="#94a3b8")
    ax.set_ylabel("Count / Error Magnitude (log scale)", color="#94a3b8")
    ax.grid(True, which="both", alpha=0.22)
    ax.legend(fontsize=8.2)

    fig.suptitle("DIRECTION 2: CROSS-RADIX CARRY DISCREPANCY & 2^20 TERRAS FOURIER SPECTRUM", fontsize=15, fontweight="bold", color="#38bdf8", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_png = ART_DIR / "Collatz_Cross_Radix_Fourier_Discrepancy.png"
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_png


def main():
    t0 = time.time()
    print("=== EXP 5A: Short-Interval Discrepancy of m -> (3^r m + C) mod 2^16 ===")
    exp5a = run_exp_5a_affine_carry_discrepancy(k=16)
    for row in exp5a[:8]:
        print(
            f"  r={row['exit_steps_r']:2d} | 3^r mod 2^16 = {row['3_pow_r_mod_2_16']:5d} | "
            f"LTE nu2(3^r-1)={row['lte_nu2_of_3r_minus_1']} | D*_4096={row['star_discrepancy_D_M']['4096']:.5f} | "
            f"drift_err_4096={row['1step_drift_err_vs_haar']['4096']:.5f}"
        )

    print("\n=== EXP 5B & 5C: Exact 2^S-Point FFT of Terras Bad Set B_S (S = 6..20) ===")
    fft_scaling, interval_audits = run_exp_5b_5c_terras_fft_and_short_intervals(max_S=20)
    for row in fft_scaling[::2]:
        print(
            f"  S={row['S']:2d} (N={row['N_mod']:7d}) | |B_S|={row['B_S_count']:6d} ({100*row['B_S_density']:5.2f}%) | "
            f"max_odd/|B_S|={row['max_odd_hat_over_BS']:.5f} | low64_odd/|B_S|={row['low_arch_odd_1_to_64_over_BS']:.5f} | "
            f"[0,2^{row['L_half']}) hits={row['short_interval_exact_hits']} vs Haar={row['short_interval_haar_expected']:.1f} "
            f"(L1_bnd={row['fourier_l1_triangle_bound']:.1f})"
        )

    print("\n=== Short-Interval Audit at S=20 (N = 1,048,576) Across L = 6..19 ===")
    for row in interval_audits[::2]:
        print(
            f"  [0, 2^{row['L_interval_bits']:2d}) | true_hits={row['exact_bad_cone_hits']:6d} vs "
            f"Haar={row['haar_expected_hits']:9.2f} | ratio={row['actual_over_haar_ratio']:.4f}"
        )

    print("\n=== EXP 5D: Multiplicative <3>-Orbit Dirichlet Suppression ===")
    exp5d = run_exp_5d_multiplicative_orbit_suppression()
    for row in exp5d:
        print(
            f"  k={row['k_bits']:2d} (L={row['L_interval_bits']:2d}) | single={row['single_step_worst_dirichlet_xi1']:.4f} -> "
            f"orbit_avg R=4:{row['orbit_averaged_worst_dirichlet_by_R']['4']:.4f}, "
            f"R=8:{row['orbit_averaged_worst_dirichlet_by_R']['8']:.4f}, "
            f"R=16:{row['orbit_averaged_worst_dirichlet_by_R']['16']:.4f}, "
            f"R=32:{row['orbit_averaged_worst_dirichlet_by_R']['32']:.4f}"
        )

    out_png = render_fourier_discrepancy_dashboard(exp5a, fft_scaling, interval_audits, exp5d)
    out_json = LAB_DIR / "stage5_cross_radix_fourier_discrepancy.json"
    out_json.write_text(
        json.dumps(
            {
                "elapsed_s": round(time.time() - t0, 3),
                "exp5a_affine_carry_discrepancy": exp5a,
                "exp5b_terras_fft_scaling": fft_scaling,
                "exp5c_S20_short_interval_audit": interval_audits,
                "exp5d_multiplicative_3_orbit_suppression": exp5d,
                "dashboard_png": str(out_png),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSAVED DIRECTION 2 RESULTS: {out_json} & {out_png} ({round(time.time() - t0, 2)}s)")


if __name__ == "__main__":
    main()
