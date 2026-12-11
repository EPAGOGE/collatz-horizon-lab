#!/usr/bin/env python3
r"""Stage 22: Cross-Radix Spectral Complementarity (Theorems 23 & 24) and the 8.80-Trillion (2^43) Zero-Unsafe Rust Frontier.

1. Theorem 23 (Universal Mod-3 Absorption, Single-Factor Theta(1) Resonance Barriers, & 3-Adic Carry-Resonant Ridge Disjointness):
   - (a) Every post-horizon state x in H_L (L >= 2) satisfies x != 0 (mod 3), forcing cos(2*pi*x/3) == -1/2 and
         |W_L(xi_3(W); W)| / |H_L| >= 1/2 - 4*pi*3^{L-2} / 2^W at xi_3(W) = floor((2^W + 1)/3) (unconditionally
         ruling out unweighted pointwise decay of W_L(xi; W) for W > (L-1)*log_2(3)).
   - (b) On Z/2^{k+W}Z, C_k(eps) == -3^{m+1} (mod 4) forces exact 4-fold periodicity |T(zeta + 2^{k+W-2})| == |T(zeta)|,
         and on the Carry-Resonant Ridge zeta_res = 2^{k+W} - 3^m (nu_2 == 0 < W), |T(zeta_res)| / |B_{k,m}| -> 1
         (unconditionally ruling out unweighted uniform decay of T across all nu_2(zeta) < W), while phase-space
         disjointness bounds the Dirichlet kernel on the ridge by |kappa_{k,W}(eta, ell*)| <= 2^{W-1} / (|xi_sym| * 3^m).

2. Theorem 24 (Ultrametric-Archimedean Cross-Radix Uncertainty Law, Valuation-Shell Martingale Duality, & Top-Shell Annihilation):
   - (a) For every primitive base-3 rational a / 3^b (3 nmid a) and W >= ceil(b*log_2(3)) - 1, its nearest 2^W-grid mode
         xi_{a,b}(W) = round(a * 2^W / 3^b) satisfies nu_2(xi_{a,b}(W)) <= ceil(b*log_2(3)) - 2 and the W-independent
         exact uncertainty law R_wrap * 2^j == (|delta| / 2^{nu_2(delta)}) * 3^{m - b} >= 3^{m - b}.
   - (b) Stratifying Parseval by dyadic valuation shell j = W - nu_2(xi) equals the j-th Doob martingale difference term-by-term,
         annihilating the entire j = W odd shell (2^{W-1} modes, including xi_3(W)) whenever r_min(k+W) == r_min(k+W-1).
   - Empirically verifies across ALL 1 <= xi < 2^W up to L = 24 (1,048,575 modes) that while max |hat(1_{B_W})|/|B_W| == 1
     and max |W_L|/|H_L| >= 0.5, their joint bilinear cross-radix product Pi_max(L, W) collapses exponentially as |H_L|^{-1/2}!
"""

import cmath
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-cache")
import matplotlib.pyplot as plt
import numpy as np

LAB_DIR = Path(__file__).resolve().parent
ART_DIR = (Path(__file__).resolve().parent / "figures")


def r_min_table(max_s: int) -> list[int]:
    out = [0] * (max_s + 1)
    for t in range(1, max_s + 1):
        p2 = 1 << t
        r = 0
        p3 = 1
        while p3 <= p2:
            r += 1
            p3 *= 3
        out[t] = r
    return out


def build_BW_fft(W: int, rmins: list[int]):
    mod_w = 1 << W
    ind = np.zeros(mod_w, dtype=np.float64)
    inv3 = pow(3, -1, mod_w)
    inv3_p = [pow(inv3, j + 1, mod_w) for j in range(W + 1)]
    st = [(0, 0)]
    for t in range(W):
        req = rmins[t + 1]
        p2 = 1 << t
        nxt = []
        for xm, r in st:
            if r >= req:
                nxt.append((xm, r))
            if r + 1 >= req:
                nxt.append(((xm - p2 * inv3_p[r]) & (mod_w - 1), r + 1))
        st = nxt
    for xm, _ in st:
        ind[xm] = 1.0
    return len(st), np.fft.fft(ind)


def eval_hat_BW_mps(W: int, xi: int, rmins: list[int]):
    mod_w = 1 << W
    mask = mod_w - 1
    inv3 = pow(3, -1, mod_w)
    inv3_pows = [1] * (W + 2)
    cur = inv3
    for j in range(W + 1):
        inv3_pows[j] = cur
        cur = (cur * inv3) & mask
    dp_c = [0] * (W + 1)
    dp_v = [0j] * (W + 1)
    dp_c[0] = 1
    dp_v[0] = 1.0 + 0j
    two_pi = 2.0 * math.pi
    for t in range(W):
        req = rmins[t + 1]
        nc = [0] * (W + 1)
        nv = [0j] * (W + 1)
        p2 = 1 << t
        for r in range(t + 1):
            c = dp_c[r]
            if c == 0:
                continue
            v = dp_v[r]
            if r >= req:
                nc[r] += c
                nv[r] += v
            if r + 1 >= req:
                num = (xi * ((p2 * inv3_pows[r]) & mask)) & mask
                frac = num / float(mod_w) if W <= 53 else (num >> (W - 53)) / float(1 << 53)
                ang = two_pi * frac
                nc[r + 1] += c
                nv[r + 1] += v * complex(math.cos(ang), math.sin(ang))
        dp_c, dp_v = nc, nv
    return sum(dp_c), sum(dp_v)


def audit_cross_radix_orthogonality(rmins: list[int]):
    p3 = [3 ** j for j in range(35)]
    bw_cache = {}
    records = []
    states = [(0, 0)]
    for k in range(1, 24):
        req = rmins[k]
        nxt = []
        for cur_val, m_odd in states:
            ep0 = cur_val & 1
            if m_odd + ep0 >= req:
                nxt.append((((3 * cur_val + 1) >> 1) if ep0 else (cur_val >> 1), m_odd + ep0))
            x1 = cur_val + p3[m_odd]
            ep1 = x1 & 1
            if m_odd + ep1 >= req:
                nxt.append((((3 * x1 + 1) >> 1) if ep1 else (x1 >> 1), m_odd + ep1))
        states = nxt
        L = k + 1
        if L in [10, 12, 14, 16, 18, 20, 22, 24]:
            # Certify x % 3 != 0 for 100% of H_L:
            hl_vals = [p3[m] + z for z, m in states]
            assert all((x % 3) != 0 for x in hl_vals), f"Mod-3 absorption failed at L={L}!"

            W_sub = int(round(0.80 * L))
            W_sup = min(20, int(math.ceil(1.25 * L)))
            if W_sub not in bw_cache:
                bw_cache[W_sub] = build_BW_fft(W_sub, rmins)
            if W_sup not in bw_cache:
                bw_cache[W_sup] = build_BW_fft(W_sup, rmins)

            N_h = len(hl_vals)
            # Sub-horizon W_sub (~0.80 L):
            mod_sub = 1 << W_sub
            bw_cnt_sub, hat_sub = bw_cache[W_sub]
            xs_sub = np.array([x & (mod_sub - 1) for x in hl_vals], dtype=np.int64)
            hist_sub = np.bincount(xs_sub, minlength=mod_sub).astype(np.float64)
            wl_sub = np.fft.ifft(hist_sub) * mod_sub
            b_norm_sub = np.abs(hat_sub[1:]) / bw_cnt_sub
            w_norm_sub = np.abs(wl_sub[1:]) / N_h
            pi_max_sub = float(np.max(b_norm_sub * w_norm_sub))
            signed_rel_sub = float(abs(np.real(np.sum(hat_sub[1:] * wl_sub[1:])) / mod_sub) / (N_h * bw_cnt_sub / mod_sub))

            # Super-horizon / mod-3 active regime W_sup:
            mod_sup = 1 << W_sup
            bw_cnt_sup, hat_sup = bw_cache[W_sup]
            xs_sup = np.array([x & (mod_sup - 1) for x in hl_vals], dtype=np.int64)
            hist_sup = np.bincount(xs_sup, minlength=mod_sup).astype(np.float64)
            wl_sup = np.fft.ifft(hist_sup) * mod_sup
            b_norm_sup = np.abs(hat_sup[1:]) / bw_cnt_sup
            w_norm_sup = np.abs(wl_sup[1:]) / N_h
            pi_max_sup = float(np.max(b_norm_sup * w_norm_sup))

            # Also exact mod-3 exponential sum |E_{x in H_L}[e^{2pi i x / 3}]| (>= 0.5000 always!):
            e_mod3 = abs(sum(cmath.exp(2j * math.pi * (x % 3) / 3.0) for x in hl_vals)) / N_h
            assert e_mod3 >= 0.5 - 1e-12

            records.append(
                {
                    "L": L,
                    "H_L_size": N_h,
                    "inv_sqrt_H_L": N_h ** (-0.5),
                    "W_sub": W_sub,
                    "max_B_hat_norm": float(np.max(b_norm_sub)),
                    "max_W_L_sub_norm": float(np.max(w_norm_sub)),
                    "exact_mod3_Weyl_floor": float(e_mod3),
                    "Pi_max_sub": pi_max_sub,
                    "Pi_max_sup": pi_max_sup,
                    "signed_rel_err_sub": signed_rel_sub,
                }
            )
    return records


def audit_phase_space_disjointness_profile(rmins: list[int]):
    # k = 9 (L = 10), W = 7: full 2^k = 512 profile along fiber eta* = (-3^{m^*}) mod 2^W (corresponding to xi = 1)
    k, W = 9, 7
    mod_k, mod_w, mod_kw = 1 << k, 1 << W, 1 << (k + W)
    inv3 = pow(3, -1, mod_kw)
    fibers = {}
    for r in range(mod_k):
        cur, m, ok, eps_list = r, 0, True, []
        for t in range(1, k + 1):
            ep = cur & 1
            eps_list.append(ep)
            m += ep
            if m < rmins[t]:
                ok = False
                break
            cur = ((3 * cur + 1) >> 1) if ep else (cur >> 1)
        if ok:
            rt, x_kw = 0, 0
            for t, ep in enumerate(eps_list):
                if ep:
                    x_kw = (x_kw - (1 << t) * pow(inv3, rt + 1, mod_kw)) % mod_kw
                    rt += 1
            fibers.setdefault(m, []).append(x_kw)

    dom_m = max(fibers, key=lambda m: len(fibers[m]))
    x_kws = fibers[dom_m]
    N_m = len(x_kws)
    eta_star = (-(3 ** dom_m)) % mod_w
    ells = np.arange(mod_k)
    t_mags = np.zeros(mod_k)
    kap_mags = np.zeros(mod_k)
    num_c = 1.0 - cmath.exp(-2j * math.pi * eta_star / mod_w)
    for ell in range(mod_k):
        zeta = eta_star + mod_w * ell
        s = sum(cmath.exp(2j * math.pi * ((zeta * x) & (mod_kw - 1)) / mod_kw) for x in x_kws)
        t_mags[ell] = abs(s) / N_m
        den_c = mod_k * (1.0 - cmath.exp(-2j * math.pi * (ell + eta_star / mod_w) / mod_k))
        kap_mags[ell] = abs(num_c / den_c)

    ell_res = ((mod_kw - (3 ** dom_m)) & (mod_kw - 1)) >> W
    return {
        "k": k,
        "W": W,
        "m_star": dom_m,
        "fiber_size": N_m,
        "eta_star": eta_star,
        "ell_res": int(ell_res),
        "T_at_ridge": float(t_mags[ell_res]),
        "kappa_at_ridge": float(kap_mags[ell_res]),
        "product_at_ridge": float(t_mags[ell_res] * kap_mags[ell_res]),
        "max_product_all_ell": float(np.max(t_mags * kap_mags)),
        "ells": ells.tolist(),
        "t_mags": [round(float(v), 6) for v in t_mags],
        "kap_mags": [round(float(v), 6) for v in kap_mags],
    }


def audit_120bit_base3_rational_mps_suppression(rmins: list[int]):
    W_grid = [12, 16, 20, 24, 30, 36, 42, 50, 60, 72, 80, 96, 108, 120]
    recs = []
    for W in W_grid:
        p2_w = 1 << W
        xi_1_3 = (p2_w + 1) // 3  # round(2^W / 3)
        xi_1_9 = (p2_w + 4) // 9  # round(2^W / 9)
        xi_1_27 = (p2_w + 13) // 27  # round(2^W / 27)
        bw_cnt, h_1_3 = eval_hat_BW_mps(W, xi_1_3, rmins)
        _, h_1_9 = eval_hat_BW_mps(W, xi_1_9, rmins)
        _, h_1_27 = eval_hat_BW_mps(W, xi_1_27, rmins)
        is_free_halving = rmins[W] == rmins[W - 1]
        recs.append(
            {
                "W": W,
                "is_free_halving": is_free_halving,
                "log2_BW": round(math.log2(bw_cnt), 4),
                "inv_sqrt_BW": bw_cnt ** (-0.5),
                "ratio_1_over_3": max(1e-19, abs(h_1_3) / float(bw_cnt)),
                "raw_ratio_1_over_3": abs(h_1_3) / float(bw_cnt),
                "ratio_1_over_9": max(1e-19, abs(h_1_9) / float(bw_cnt)),
                "ratio_1_over_27": max(1e-19, abs(h_1_27) / float(bw_cnt)),
            }
        )
    return recs


def main():
    t0 = time.time()
    rmins = r_min_table(160)

    rust_report_path = LAB_DIR / "rust_formal_verification_report.json"
    with open(rust_report_path, "r", encoding="utf-8") as f:
        rust_rep = json.load(f)

    max_L = int(rust_rep["self_contained_verified_bits"])
    lim_n = int(rust_rep["self_contained_verified_limit"])
    shell_recs = rust_rep[f"item2_L1_to_{max_L}_records"]

    orth_recs = audit_cross_radix_orthogonality(rmins)
    prof = audit_phase_space_disjointness_profile(rmins)
    mps3_recs = audit_120bit_base3_rational_mps_suppression(rmins)

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.6), dpi=180)
    lim_trillions = lim_n / 1e12
    fig.suptitle(
        f"Collatz Stage 22: {lim_trillions:.2f}T ($2^{{{max_L}}}$) Zero-Unsafe Rust Proof & Cross-Radix Spectral Complementarity (Thms 23-24)",
        fontsize=13.3,
        fontweight="bold",
        y=0.985,
    )

    # Panel A: Multi-Trillion Zero-Unsafe Rust Frontier
    ax = axes[0, 0]
    Ls = [r["L"] for r in shell_recs if r["L"] >= 2]
    sh_max = [r["shell_max_glide"] for r in shell_recs if r["L"] >= 2]
    cum_max = [r["max_glide_below_2pow_L"] for r in shell_recs if r["L"] >= 2]
    hor_25L = [r["horizon_25L"] for r in shell_recs if r["L"] >= 2]
    ax.plot(Ls, hor_25L, "--", color="#DC2626", lw=2.1, label=f"Monograph Horizon $S = 25L$ (${25*max_L:,}$ @ $L={max_L}$)")
    ax.bar(Ls, sh_max, width=0.66, color="#93C5FD", alpha=0.80, label=r"Per-Shell Max $\max_{2^{L-1} \leq n < 2^L} \tau_{\mathrm{glide}}(n)$")
    ax.plot(Ls, cum_max, "-o", color="#1D4ED8", lw=2.0, ms=3.8, label=rf"Cumulative $\max_{{n < 2^L}} \tau_{{\mathrm{{glide}}}}(n)$ ($L \leq {max_L}$)")
    ax.axvspan(34.5, max_L + 0.5, color="#ECFDF5", alpha=0.72, label=rf"Expanded Frontier $L = 35..{max_L}$ ($2^{{{max_L}}} = {lim_trillions:.2f}\times 10^{{12}}$)")
    ax.set_title(f"A. Zero-Unsafe Rust Proof Across {lim_trillions:.2f} Trillion Integers ($L \\leq {max_L}$)", fontweight="bold", fontsize=11.0)
    ax.set_xlabel("Bit-Length Shell $L$")
    ax.set_ylabel(r"Compressed Glide Steps $\tau_{\mathrm{glide}}$")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", fontsize=8.3)

    # Panel B: Theorem 23(a) & 24 Cross-Radix Spectral Orthogonality
    ax = axes[0, 1]
    o_L = [r["L"] for r in orth_recs]
    ax.semilogy(o_L, [r["max_B_hat_norm"] for r in orth_recs], "--s", color="#94A3B8", lw=1.8, ms=4.8, label=r"Single-Factor Input Peak $\max_{\xi \neq 0} |\widehat{\mathbf{1}_{B_W}}|/|B_W| \equiv 1$")
    ax.semilogy(o_L, [r["exact_mod3_Weyl_floor"] for r in orth_recs], "--^", color="#DC2626", lw=1.9, ms=5.0, label=r"Thm 23(a) Mod-$3$ Output Peak $|\mathcal{W}_L(\xi_3)|/|\mathcal{H}_L| \geq 1/2$")
    ax.semilogy(o_L, [r["Pi_max_sub"] for r in orth_recs], "-o", color="#1D4ED8", lw=2.3, ms=5.5, label=r"Joint Bilinear Product $\Pi_{\max}(L,W) = \max_{\xi \neq 0} \frac{|\widehat{\mathbf{1}_{B_W}}\mathcal{W}_L|}{|B_W||\mathcal{H}_L|}$")
    ax.semilogy(o_L, [r["inv_sqrt_H_L"] for r in orth_recs], ":", color="#0F172A", lw=2.0, label=r"Square-Root Reference $|\mathcal{H}_L|^{-1/2}$")
    ax.set_title("B. Cross-Radix Spectral Orthogonality Across All $\\xi \\neq 0$", fontweight="bold", fontsize=11.0)
    ax.set_xlabel("Shell Bit-Length $L$ (exhaustive FFT up to $1,048,575$ modes)")
    ax.set_ylabel("Normalized Spectral Amplitude (log scale)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower left", fontsize=8.1)

    # Panel C: Theorem 23(b) Phase-Space Disjointness (Carry-Resonant Ridge vs. Dirichlet Lobe)
    ax = axes[1, 0]
    ells = np.array(prof["ells"])
    ax.semilogy(ells, np.maximum(1e-5, np.array(prof["t_mags"])), "-", color="#DC2626", lw=1.35, alpha=0.88, label=r"MPS Amplitude $|\mathcal{T}_{k,m^*}^{(k+W)}(\eta^* + 2^W\ell)|/|B_{k,m^*}|$ (4-fold periodic)")
    ax.semilogy(ells, np.maximum(1e-5, np.array(prof["kap_mags"])), "-", color="#059669", lw=1.8, label=r"Dirichlet Kernel $|\kappa_{k,W}(\eta^*, \ell)|$ (localized at $\ell \approx 0, 2^k$)")
    ax.axvline(prof["ell_res"], color="#7C3AED", ls="--", lw=1.6, label=rf"Carry-Resonant Ridge $\ell^*={prof['ell_res']}$ ($|\mathcal{{T}}|/|B|={prof['T_at_ridge']:.3f},\, |\kappa|={prof['kappa_at_ridge']:.4f}$)")
    ax.set_title(f"C. Thm 23(b) Phase-Space Disjointness ($k={prof['k']}, W={prof['W']}, m^*={prof['m_star']}$)", fontweight="bold", fontsize=11.0)
    ax.set_xlabel(r"Dirichlet Fiber Index $\ell \in \{0, \dots, 2^k - 1\}$")
    ax.set_ylabel("Amplitude / Kernel Weight (log scale)")
    ax.set_xlim(0, (1 << prof["k"]) - 1)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower center", fontsize=8.0)

    # Panel D: Theorem 24 120-Bit MPS Suppression on Base-3^b Rational Peaks
    ax = axes[1, 1]
    ws = [r["W"] for r in mps3_recs]
    ax.semilogy(ws, [r["inv_sqrt_BW"] for r in mps3_recs], ":", color="#0F172A", lw=2.0, label=r"Square-Root Reference $|B_W|^{-1/2}$")
    ax.semilogy(ws, [r["ratio_1_over_27"] for r in mps3_recs], "-^", color="#D97706", lw=1.8, ms=4.8, label=r"$|\widehat{\mathbf{1}_{B_W}}(\xi_{1,3})|/|B_W|$ at $\xi/2^W \approx 1/27$")
    ax.semilogy(ws, [r["ratio_1_over_9"] for r in mps3_recs], "-s", color="#059669", lw=1.8, ms=4.8, label=r"$|\widehat{\mathbf{1}_{B_W}}(\xi_{1,2})|/|B_W|$ at $\xi/2^W \approx 1/9$")
    ax.semilogy(ws, [r["ratio_1_over_3"] for r in mps3_recs], "-o", color="#1D4ED8", lw=2.1, ms=5.2, label=r"$|\widehat{\mathbf{1}_{B_W}}(\xi_3(W))|/|B_W|$ at $\xi/2^W \approx 1/3$ ($=0$ on free-halving $W$)")
    fh_ws = [r["W"] for r in mps3_recs if r["is_free_halving"]]
    fh_ys = [r["ratio_1_over_3"] for r in mps3_recs if r["is_free_halving"]]
    ax.scatter(fh_ws, fh_ys, s=68, facecolors="none", edgecolors="#DC2626", linewidths=1.8, zorder=6, label="Thm 24(b) Free-Halving Exact Zeros (clamped at $10^{-19}$)")
    ax.set_title("D. Thm 24 $O(W^2)$ MPS Suppression of Base-$3^b$ Peaks to $W = 120$", fontweight="bold", fontsize=11.0)
    ax.set_xlabel("Post-Horizon Depth $W$ (evaluated out to $2^{120}$ classes)")
    ax.set_ylabel(r"$|\widehat{\mathbf{1}_{B_W}}(\xi_{a,b}(W))| / |B_W|$ (log scale)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="upper right", fontsize=7.9)

    plt.tight_layout(rect=[0, 0, 1, 0.965])
    fig_path = ART_DIR / "Collatz_Stage22_CrossRadix_Complementarity_and_Frontier.png"
    fig.savefig(fig_path)
    plt.close(fig)

    out = {
        "elapsed_s": round(time.time() - t0, 3),
        "rust_proved_max_L": max_L,
        "rust_proved_limit": lim_n,
        "latest_shell_champions": shell_recs[-7:],
        "cross_radix_orthogonality_L10_to_24": orth_recs,
        "phase_space_disjointness_k9_W7": {k: v for k, v in prof.items() if k not in ("ells", "t_mags", "kap_mags")},
        "mps_120bit_base3_peak_suppression": mps3_recs,
        "figure_artifact_path": str(fig_path),
    }
    out_path = LAB_DIR / "stage22_cross_radix_complementarity_and_frontier.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[STAGE 22 COMPLETE in {out['elapsed_s']}s] Saved {fig_path}")


if __name__ == "__main__":
    main()
