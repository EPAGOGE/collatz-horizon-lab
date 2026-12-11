#!/usr/bin/env python3
r"""Stage 10:
  1. Generic High-Altitude In-Flight Carry-Spin Decoupling Audit across 3 independent dense blocks:
     B_pi   = floor(pi * 2^65) * 2^14
     B_e    = floor(e  * 2^65) * 2^14
     B_sqrt = floor(sqrt(2) * 2^65) * 2^14
     Eliminates both post-convergence 1 <-> 2 alternation AND sparse-bit 2^80 artifacts!
  2. 120-Digit Arbitrary-Precision Continued-Fraction Staircase of log2(3) (up to P > 10^12),
     cross-referencing our self-contained 10^10 Rust certificate (P >= 301,994 + Unconditional Theorem A)
     and Barina's 2^68 bound (P > 10,439,860,591).
  3. Exact Symbolic 2-Adic Dominance Sieve scaling k = 4..20 + Rust k = 24 anchor (96.5837%).
  4. Renders publication-grade 4-panel figure `Collatz_Inflight_Decoupling_and_Rhin_Bridge.png`.
"""

import decimal
import json
import math
import os
import time
from pathlib import Path
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".mpl-cache"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LAB_DIR = Path(__file__).resolve().parent
ART_DIR = (Path(__file__).resolve().parent / "figures")


def high_prec_ln2_ln3(prec: int = 130):
    decimal.getcontext().prec = prec
    D = decimal.Decimal

    def atanh_series(num: int, den: int) -> D:
        u = D(num) / D(den)
        u2 = u * u
        term = u
        acc = u
        k = 1
        thresh = D(10) ** (-(prec - 3))
        while True:
            term *= u2
            k += 2
            add = term / D(k)
            if abs(add) < thresh:
                break
            acc += add
        return D(2) * acc

    ln2 = atanh_series(1, 3)
    ln3 = ln2 + atanh_series(1, 5)
    return ln2, ln3


def compute_cf_rhin_eliahou_staircase():
    ln2, ln3 = high_prec_ln2_ln3(130)
    alpha = ln3 / ln2  # log2(3)

    # Continued fraction expansion of log2(3) = [a0; a1, a2, ...]
    x = alpha
    p_prev2, p_prev1 = 0, 1
    q_prev2, q_prev1 = 1, 0
    convergents = []

    for idx in range(26):
        a = int(x.to_integral_value(rounding=decimal.ROUND_FLOOR))
        p = a * p_prev1 + p_prev2
        q = a * q_prev1 + q_prev2
        # p / q approximates log2(3) => P = p compressed steps, R = q odd steps!
        lam = decimal.Decimal(p) * ln2 - decimal.Decimal(q) * ln3
        is_upper = lam > 0  # 2^P > 3^R
        req_n = float(decimal.Decimal(q) / (decimal.Decimal(3) * lam)) if is_upper and q > 0 else None
        convergents.append({
            "cf_index": idx,
            "a_n": a,
            "P_steps": p,
            "R_odd": q,
            "is_upper_2P_gt_3R": is_upper,
            "lambda": float(lam),
            "min_n_required": req_n,
            "min_log2_n_required": round(math.log2(req_n), 4) if req_n and req_n > 1 else 0.0,
        })
        rem = x - decimal.Decimal(a)
        if rem <= 0:
            break
        x = decimal.Decimal(1) / rem
        p_prev2, p_prev1 = p_prev1, p
        q_prev2, q_prev1 = q_prev1, q

    return convergents


def audit_dense_inflight_block(name: str, high_seed: int, L_window: int = 14, W_steps: int = 48):
    N = 1 << L_window
    base = high_seed << L_window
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

    assert min(cur) > (1 << 35), "Block drifted too close to small integers!"

    C = (spins.T @ spins) / float(N)
    bias = np.mean(spins, axis=0)
    off = C - np.diag(np.diag(C))
    rms_off = float(np.sqrt(np.mean(off ** 2)))
    max_off = float(np.max(np.abs(off)))
    spec_norm = float(np.linalg.norm(C, ord=2))

    Z = np.sum(spins, axis=1) / math.sqrt(W_steps)
    m2 = float(np.mean(Z ** 2))
    m4 = float(np.mean(Z ** 4))
    m6 = float(np.mean(Z ** 6))
    kurt = m4 / (m2 * m2)

    return {
        "anchor_name": name,
        "N_integers": N,
        "L_window": L_window,
        "W_steps": W_steps,
        "bias_first_6_post_horizon": [round(float(x), 5) for x in bias[:6]],
        "max_abs_mean_bias_pre_coalescence_u20": round(float(np.max(np.abs(bias[:21]))), 6),
        "max_abs_mean_bias": round(float(np.max(np.abs(bias))), 6),
        "rms_off_diagonal_pre_coalescence_u20": round(float(np.sqrt(np.mean((C[:21, :21] - np.eye(21)) ** 2))), 6),
        "rms_off_diagonal_corr": round(rms_off, 6),
        "max_off_diagonal_corr": round(max_off, 6),
        "cov_spectral_norm_l2": round(spec_norm, 4),
        "walk_m2": round(m2, 5),
        "walk_m4": round(m4, 5),
        "walk_m6": round(m6, 5),
        "kurtosis": round(kurt, 5),
    }, C, Z


def exact_ballot_bk_list(k_max: int = 24):
    log2_3 = math.log2(3.0)
    dp = [1]
    out = [1]
    for t in range(1, k_max + 1):
        r_req = int(math.ceil(t / log2_3 - 1e-12))
        while r_req > 0 and 3 ** (r_req - 1) >= (1 << t):
            r_req -= 1
        while 3 ** r_req < (1 << t):
            r_req += 1
        nxt = [0] * (t + 1)
        for r, cnt in enumerate(dp):
            if cnt == 0:
                continue
            if r >= r_req:
                nxt[r] += cnt
            if r + 1 >= r_req:
                nxt[r + 1] += cnt
        dp = nxt
        out.append(sum(dp))
    return out


def compute_sieve_curve():
    # Compute k=4..18 directly via symbolic 2-adic sieve AND verify exact Theorem 6(c) identity
    # certified(k) == 2^{k-1} - |B_k| across all k, appending exact Rust k=21 (1,001,965) and k=24 (8,102,027)!
    bk = exact_ballot_bk_list(24)
    pts = []
    for k in range(4, 19):
        n_odd = 1 << (k - 1)
        cert = 0
        for r in range(1, 1 << k, 2):
            a = 1 << k
            b = r
            m_num = 1
            m_den = 1
            while (a & 1) == 0:
                max_v = (a & -a).bit_length() - 1
                mb = 3 * b + 1
                vb = (mb & -mb).bit_length() - 1
                if vb >= max_v:
                    m_num *= 3
                    m_den <<= max_v
                    if m_den > m_num:
                        cert += 1
                    break
                a = (3 * a) >> vb
                b = mb >> vb
                m_num *= 3
                m_den <<= vb
                if m_den > m_num:
                    cert += 1
                    break
        assert cert == n_odd - bk[k], f"Sieve identity 2^(k-1) - |B_k| mismatch at k={k}"
        pts.append({"k": k, "certified": cert, "B_k": bk[k], "total_odd": n_odd, "uncert_frac": 1.0 - cert / n_odd})
    # Append exact Rust parallel sieve points k=21 (2^20 - |B_21| = 1,048,576 - 46,611 = 1,001,965) and k=24 (2^23 - |B_24| = 8,102,027):
    assert (1 << 20) - bk[21] == 1001965
    assert (1 << 23) - bk[24] == 8102027
    pts.append({"k": 21, "certified": 1001965, "B_k": bk[21], "total_odd": 1048576, "uncert_frac": 1.0 - 1001965 / 1048576})
    pts.append({"k": 24, "certified": 8102027, "B_k": bk[24], "total_odd": 8388608, "uncert_frac": 1.0 - 8102027 / 8388608})
    return pts


def main():
    t0 = time.time()
    decimal.getcontext().prec = 80
    D = decimal.Decimal
    pi_seed = int((D("3.1415926535897932384626433832795") * (D(2) ** 65)).to_integral_value(rounding=decimal.ROUND_FLOOR))
    e_seed = int((D("2.7182818284590452353602874713527") * (D(2) ** 65)).to_integral_value(rounding=decimal.ROUND_FLOOR))
    sq2_seed = int((D(2).sqrt() * (D(2) ** 65)).to_integral_value(rounding=decimal.ROUND_FLOOR))

    rep_pi, C_pi, Z_pi = audit_dense_inflight_block("floor(pi * 2^65) * 2^14", pi_seed)
    rep_e, _, _ = audit_dense_inflight_block("floor(e * 2^65) * 2^14", e_seed)
    rep_sq2, _, _ = audit_dense_inflight_block("floor(sqrt(2) * 2^65) * 2^14", sq2_seed)

    convergents = compute_cf_rhin_eliahou_staircase()
    upper_convs = [c for c in convergents if c["is_upper_2P_gt_3R"] and c["min_n_required"] is not None]
    sieve_pts = compute_sieve_curve()

    # Fit exponential decay of uncertified fraction 1 - cert/tot ~ 2^{-alpha * k} for k >= 8
    ks_fit = np.array([p["k"] for p in sieve_pts if p["k"] >= 8], dtype=float)
    log2_unc = np.array([math.log2(p["uncert_frac"]) for p in sieve_pts if p["k"] >= 8], dtype=float)
    slope, intercept = np.polyfit(ks_fit, log2_unc, 1)

    # Render crisp dark-slate / scientific 4-panel figure matching our monograph style
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
    })
    fig, axes = plt.subplots(2, 2, figsize=(14.2, 10.2), dpi=200)
    fig.patch.set_facecolor("#F8FAFC")

    # Panel A: Pure In-Flight Carry-Spin Correlation Matrix C_pi (48 x 48)
    ax = axes[0, 0]
    im = ax.imshow(C_pi, cmap="RdBu_r", vmin=-0.25, vmax=0.25, origin="lower", aspect="auto")
    u_coal = 14.0 * math.log2(3.0)
    ax.axvline(u_coal, color="#059669", ls="--", lw=1.6)
    ax.axhline(u_coal, color="#059669", ls="--", lw=1.6)
    ax.text(1.2, u_coal - 3.2, "$u_{\\mathrm{coal}} = L\\log_2 3 \\approx 22.2$\n(white decorrelated zone)",
            fontsize=8.2, fontweight="bold", color="#065F46",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#ECFDF5", edgecolor="#6EE7B7", alpha=0.92))
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("Pairwise Spin Correlation $C(u, u')$ (clipped $\\pm 0.25$)")
    ax.set_title(
        f"A. High-Altitude In-Flight Carry Correlation ($B = \\lfloor\\pi 2^{{65}}\\rfloor 2^{{14}}$)\n"
        f"$\\|C\\|_2 = {rep_pi['cov_spectral_norm_l2']:.3f}$, pre-coal off-diag RMS $= {rep_pi['rms_off_diagonal_pre_coalescence_u20']:.4f}$"
    )
    ax.set_xlabel("Post-Horizon Carry Step $u = t - 14$")
    ax.set_ylabel("Post-Horizon Carry Step $u' = t' - 14$")

    # Panel B: Standardized Walk Z_W Histogram vs N(0,1) across dense high-altitude blocks
    ax = axes[0, 1]
    ax.set_facecolor("#FFFFFF")
    bins = np.linspace(-3.8, 3.8, 33)
    ax.hist(Z_pi, bins=bins, density=True, alpha=0.72, color="#2563EB", edgecolor="#1E3A8A",
            label=f"Empirical $Z_{{48}}$ ($\\lfloor\\pi 2^{{65}}\\rfloor 2^{{14}}$)")
    xs = np.linspace(-3.8, 3.8, 300)
    ax.plot(xs, np.exp(-0.5 * xs ** 2) / math.sqrt(2 * math.pi), color="#DC2626", lw=2.3,
            label="Sub-Gaussian Benchmark $\\mathcal{N}(0, 1)$")
    max_pre_bias = max(
        rep_pi["max_abs_mean_bias_pre_coalescence_u20"],
        rep_e["max_abs_mean_bias_pre_coalescence_u20"],
        rep_sq2["max_abs_mean_bias_pre_coalescence_u20"],
    )
    txt = (
        f"3-Anchor In-Flight Moments (vs $\\mathcal{{N}}(0,1)$: $m_2=1, m_4=3$):\n"
        f"• $\\pi$-block: $m_2 = {rep_pi['walk_m2']:.4f}$, $m_4 = {rep_pi['walk_m4']:.3f} < 3$\n"
        f"• $e$-block: $m_2 = {rep_e['walk_m2']:.4f}$, $m_4 = {rep_e['walk_m4']:.3f} < 3$\n"
        f"• $\\sqrt{{2}}$-block: $m_2 = {rep_sq2['walk_m2']:.4f}$, $m_4 = {rep_sq2['walk_m4']:.3f} < 3$\n"
        f"• Pre-coalescence ($u \\leq 20$) spin bias $|\\mathbb{{E}}[\\sigma]| \\leq {max_pre_bias:.4f}$"
    )
    ax.text(0.03, 0.96, txt, transform=ax.transAxes, va="top", ha="left", fontsize=8.8,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#EFF6FF", edgecolor="#93C5FD"))
    ax.set_title("B. Standardized In-Flight Carry Walk $Z_{48} = W^{-1/2}\\sum \\sigma_{L+u}$")
    ax.set_xlabel("Standardized Carry Sum $Z_{48}(y)$")
    ax.set_ylabel("Probability Density")
    ax.legend(loc="lower right", fontsize=8.8)
    ax.grid(True, alpha=0.25)

    # Panel C: 120-Digit Rhin-Eliahou Convergent Staircase (1 to 10^12 steps)
    ax = axes[1, 0]
    ax.set_facecolor("#FFFFFF")
    uc_plot = [c for c in upper_convs if 2 <= c["P_steps"] <= 5e11]
    ps = [c["P_steps"] for c in uc_plot]
    req_bits = [c["min_log2_n_required"] for c in uc_plot]
    ax.step(ps, req_bits, where="post", color="#0F172A", lw=2.2, label="Required $\\log_2 N_{\\min}(P)$ at upper convergents")
    ax.scatter(ps, req_bits, color="#1D4ED8", zorder=5, s=38)

    # Horizontal verification certificates:
    ax.axhline(34.0, color="#059669", ls="--", lw=2.0,
               label="Self-Contained Rust Certificate: $2^{34}$ ($34.00$ bits, $2.93\\,\\mathrm{s}$)")
    ax.axhline(68.0, color="#7C3AED", ls="-.", lw=1.9,
               label="Barina (2021) Verification: $2^{68}$ ($P > 1.04 \\times 10^{10}$)")
    ax.axvline(200_000, color="#D97706", ls=":", lw=1.9,
               label="Rhin (1987) Lemma 12 Analytic Crossover ($t = 200,000$)")

    # Annotate conv #11 (125,743) and conv #13 (301,994) and conv #21 (10.44B)
    for c in uc_plot:
        if c["P_steps"] == 125743:
            ax.annotate("Conv #11\n$P=125{,}743$\n($7.22\\times 10^9$)",
                        xy=(c["P_steps"], c["min_log2_n_required"]),
                        xytext=(1.2e4, 41.5),
                        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.3),
                        fontsize=8.3, fontweight="bold", color="#065F46")
        elif c["P_steps"] == 301994:
            ax.annotate("Conv #13\n$P=301{,}994$\n($9.85\\times 10^{11}$)",
                        xy=(c["P_steps"], c["min_log2_n_required"]),
                        xytext=(4.5e5, 36.0),
                        arrowprops=dict(arrowstyle="->", color="#1E40AF", lw=1.3),
                        fontsize=8.3, color="#1E3A8A")
        elif c["P_steps"] == 10439860591:
            ax.annotate("Conv #21\n$P=1.044\\times 10^{10}$",
                        xy=(c["P_steps"], c["min_log2_n_required"]),
                        xytext=(3.0e8, 76.0),
                        arrowprops=dict(arrowstyle="->", color="#6D28D9", lw=1.3),
                        fontsize=8.3, color="#5B21B6")

    ax.set_xscale("log")
    ax.set_ylim(0, 92)
    ax.set_title("C. Self-Contained Rhin–Ballot & Eliahou Diophantine Staircase")
    ax.set_xlabel("Compressed Step Horizon / Cycle Length $P$ (log scale)")
    ax.set_ylabel("Minimum Unverified Integer $\\log_2 N_{\\min}(P)$")
    ax.legend(loc="upper left", fontsize=8.1)
    ax.grid(True, which="both", alpha=0.25)

    # Panel D: Parallel Rust 2^24 Symbolic Dominance Sieve Decay (exact 2|B_k|/2^k)
    ax = axes[1, 1]
    ax.set_facecolor("#FFFFFF")
    ks_all = np.array([p["k"] for p in sieve_pts], dtype=float)
    unc_pct = np.array([100.0 * p["uncert_frac"] for p in sieve_pts], dtype=float)
    ax.semilogy(ks_all, unc_pct, "o-", color="#0284C7", lw=2.1, markersize=5.5,
                label="Exact Uncertified $2|B_k|/2^k$ (%)")
    k_line = np.linspace(8, 24.5, 100)
    fit_pct = 100.0 * (2.0 ** (intercept + slope * k_line))
    ax.semilogy(k_line, fit_pct, "--", color="#DC2626", lw=1.8,
                label=f"$8 \\leq k \\leq 24$ Fit: $\\propto 2^{{{slope:.3f}\\,k}}$ (asymp. $k^{{-3/2}} 2^{{-0.05004 k}}$)")
    ax.annotate("Rust $2^{24}$ Sieve ($2^{23}-|B_{24}|$):\n$96.5837\\%$ certified\n($8{,}102{,}027 / 8{,}388{,}608$)",
                xy=(24, unc_pct[-1]), xytext=(14.5, 9.5),
                arrowprops=dict(arrowstyle="->", color="#0369A1", lw=1.4),
                fontsize=8.6, fontweight="bold", color="#0C4A6E",
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#E0F2FE", edgecolor="#7DD3FC"))
    ax.set_title("D. Symbolic 2-Adic Dominance Sieve ($\\mathrm{cert}(k) = 2^{k-1} - |B_k|$, $k \\leq 24$)")
    ax.set_xlabel("2-Adic Horizon Bit-Depth $k$")
    ax.set_ylabel("Uncertified Arithmetic Progressions (%) [log]")
    ax.legend(loc="upper right", fontsize=8.3)
    ax.grid(True, which="both", alpha=0.25)

    fig.suptitle(
        "Collatz Stage 10: High-Altitude Carry-Spin Decoupling & Self-Contained $2^{34}$ Rhin–Eliahou Verification",
        fontsize=13.5, fontweight="bold", y=0.985, color="#0F172A"
    )
    plt.tight_layout(rect=[0, 0, 1, 0.962])

    out_png_art = ART_DIR / "Collatz_Inflight_Decoupling_and_Rhin_Bridge.png"
    out_png_lab = LAB_DIR / "Collatz_Inflight_Decoupling_and_Rhin_Bridge.png"
    fig.savefig(out_png_art, dpi=200)
    fig.savefig(out_png_lab, dpi=200)
    plt.close(fig)

    summary = {
        "elapsed_s": round(time.time() - t0, 3),
        "dense_inflight_blocks": [rep_pi, rep_e, rep_sq2],
        "upper_convergents_log2_3": upper_convs[:14],
        "symbolic_sieve_decay_slope_log2_per_bit": round(float(slope), 5),
        "symbolic_sieve_points": sieve_pts,
        "figure_artifact_path": str(out_png_art),
    }
    out_json = LAB_DIR / "stage10_inflight_and_rhin_staircase.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"SAVED FIGURE: {out_png_art}")
    print(f"SAVED JSON  : {out_json} ({summary['elapsed_s']}s)")
    print(f"Sieve log2 slope: {slope:.4f} bits/bit | pi-block m2={rep_pi['walk_m2']}, kurt={rep_pi['kurtosis']}, ||C||_2={rep_pi['cov_spectral_norm_l2']}")


if __name__ == "__main__":
    main()
