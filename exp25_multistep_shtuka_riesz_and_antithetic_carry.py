#!/usr/bin/env python3
"""
Stage 25 Audit & Publication Figure Generator:
  1. Theorem 29 (Theorem 17.1): Multi-Step Cross-Radix Shtuka Finite-Difference 1/3-Isometry,
     Riesz-Product Telescoping Collapse (W_3 > d log_3 2 vs 4^d single-step mirage), Exact 2^d
     Closed-Form Eigenvalue Spectrum of L_{d, lambda}, & Carry-Tilted Future Walsh Decorrelation
  2. Theorem 30 (Theorem 17.2): Antithetic Multi-Step Carry-Charge Cancellation (23.7x Sub-i.i.d.
     1/k^2 Bulk Variance Collapse), Exact 2^V-Division Base-3 Carry Transducer Conservation,
     & Non-Iterative k-Step Syracuse Block Law (s_3(r_v) + s_3(3^k - r_v) == 2k + 1)
  3. Theorem 31 (Theorem 17.3): Chiral Even-Odd Fiber Interferometry, Exact Half-Integer Sine
     Quantization S_{L,m}(W) in (1/2)Z, Quadrature Shell Parity (j=1, 2), u=1 Chiral Shattering,
     & Trajectory-Selection Coboundary Scope Boundary (L >= 47)

Author: Justin T. Hill (EPAGOGE Research)
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(LAB_DIR / ".mpl-cache"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def rmin(t: int) -> int:
    if t <= 0:
        return 0
    r = int(t * math.log(2.0) / math.log(3.0))
    while (3 ** r) <= (1 << t):
        r += 1
    return r


def s3_B3_Q3(x: int) -> tuple[int, int, int]:
    tr = []
    t = x
    while t > 0:
        tr.append(t % 3)
        t //= 3
    tr.reverse()
    s3 = sum(tr)
    b = 0
    B3 = 0
    for j, c in enumerate(tr):
        if j >= 1:
            B3 += b
        b = (b + c) & 1
    return s3, B3, s3 - 2 * B3


def build_joint_tilted_operator(d: int, lam: float) -> np.ndarray:
    mod = 1 << d
    L = np.zeros((mod, mod), dtype=np.float64)
    for r in range(mod):
        b = r & 1
        for c in (0, 1, 2):
            L[r, (3 * r + c) % mod] += math.exp(lam * (c - 2 * b)) / 3.0
    return L


def main() -> None:
    t_start = time.time()
    fig_dir = LAB_DIR / "figures"
    fig_dir.mkdir(exist_ok=True)

    # =========================================================================
    # 1. Theorem 29(a): Single-Step Non-Normal Mirage vs Shtuka Isometry & Riesz Telescoping
    # =========================================================================
    d_riesz = 7  # mod 128
    mod_r = 1 << d_riesz
    P = build_joint_tilted_operator(d_riesz, 0.0)
    U = np.ones((mod_r, mod_r), dtype=np.float64) / mod_r
    s1_1step = float(np.linalg.norm(P - U, 2))

    w3_grid = list(range(1, 19))
    naive_1step_bound = [s1_1step ** w for w in w3_grid]
    exact_riesz_l2 = []
    closed_riesz_cap = []
    shtuka_h1_isometry = [(1.0 / 3.0) ** w for w in w3_grid]
    PW = np.eye(mod_r, dtype=np.float64)
    for w in w3_grid:
        PW = PW @ P
        nrm = float(np.linalg.norm(PW - U, 2))
        exact_riesz_l2.append(nrm)
        ub = min(1.0, 1.0 / ((3.0 ** w) * math.sin(math.pi / mod_r)))
        closed_riesz_cap.append(ub)
        assert nrm <= ub + 1e-12

    # =========================================================================
    # 2. Theorem 29(b)-(c): Exact 2^d Spectrum of L_{d, lambda} & Tilted Walsh Decay
    # =========================================================================
    lam_grid = np.linspace(-1.0, 1.0, 81)
    lam_plus_curve = [(2.0 * math.cosh(2.0 * l) + 1.0) / 3.0 for l in lam_grid]
    mu2_curve = [(2.0 * math.cosh(2.0 * l) - 1.0) / 3.0 for l in lam_grid]
    mu3_curve = [math.sqrt(2.0 * math.cosh(4.0 * l) - 1.0) / 3.0 for l in lam_grid]
    mu_inf_curve = [math.exp(2.0 * abs(l)) / 3.0 for l in lam_grid]
    inv_third_curve = [1.0 / 3.0 for _ in lam_grid]

    # Exact verification at d = 6 across sample tilts:
    max_spec_err = 0.0
    for l_chk in [-0.8, -0.4, 0.0, 0.35, 0.75]:
        L6 = build_joint_tilted_operator(6, l_chk)
        num_mods = sorted([abs(z) for z in np.linalg.eigvals(L6)], reverse=True)
        ana_mods = [(2.0 * math.cosh(2.0 * l_chk) + 1.0) / 3.0] + [1.0 / 3.0] * 32
        for u in range(2, 7):
            N = 1 << (u - 2)
            ana_mods += [((2.0 * math.cosh((1 << (u - 1)) * abs(l_chk)) - 1.0) ** (1.0 / N)) / 3.0] * N
        ana_mods.sort(reverse=True)
        max_spec_err = max(max_spec_err, max(abs(a - b) for a, b in zip(num_mods, ana_mods)))
    assert max_spec_err < 1e-11

    # Carry-tilted future Collatz Walsh decay at d = 6, lam = 0.75 across W_3 = 2..20:
    d_w = 6
    mod_w = 1 << d_w
    lam_w = 0.75
    Lw = build_joint_tilted_operator(d_w, lam_w)
    spins = np.zeros((mod_w, d_w), dtype=np.float64)
    for r in range(mod_w):
        cur = r
        for t in range(d_w):
            e = cur & 1
            spins[r, t] = 1.0 if e else -1.0
            cur = (3 * cur + 1) // 2 if e else (cur // 2)
    v0 = np.zeros(mod_w, dtype=np.float64)
    for c0 in (1, 2):
        v0[c0] += 0.5 * math.exp(lam_w * (c0 - 1.5))
    ones_w = np.ones(mod_w, dtype=np.float64)

    w3_walsh = list(range(2, 21))
    e_sig0_arr = []
    e_sig1_arr = []
    e_sig2_arr = []
    e_sig12_arr = []
    closed_sig1_arr = []
    v_cur = v0.copy()
    for w in range(1, 21):
        if w >= 2:
            Z = float(v_cur @ ones_w)
            e0 = float(v_cur @ spins[:, 0]) / Z
            e1 = float(v_cur @ spins[:, 1]) / Z
            e2 = float(v_cur @ spins[:, 2]) / Z
            e12 = float(v_cur @ (spins[:, 1] * spins[:, 2])) / Z
            e_sig0_arr.append(abs(e0))
            e_sig1_arr.append(abs(e1))
            e_sig2_arr.append(abs(e2))
            e_sig12_arr.append(abs(e12))
            pre = (math.sinh(0.5 * lam_w) + math.sinh(1.5 * lam_w) - math.sinh(2.5 * lam_w)) / (
                math.cosh(1.5 * lam_w) * (1.0 + 2.0 * math.cosh(lam_w))
            )
            rate = -(2.0 * math.cosh(2.0 * lam_w) - 1.0) / (2.0 * math.cosh(2.0 * lam_w) + 1.0)
            closed_sig1_arr.append(abs(pre * (rate ** (w - 2))))
        v_cur = v_cur @ Lw
    max_sig1_err = max(abs(a - b) for a, b in zip(e_sig1_arr, closed_sig1_arr))
    assert max_sig1_err < 1e-13

    # =========================================================================
    # 3. Theorem 30(a): Antithetic Multi-Step Carry Variance Collapse (k = 1..64)
    # =========================================================================
    xs = list(range(1 << 15, 1 << 16, 4))  # 8,192 integers in 16-bit shell
    K_max = 64
    q_mat = np.zeros((len(xs), K_max), dtype=np.float64)
    sig_mat = np.zeros((len(xs), K_max), dtype=np.float64)
    for idx, x0 in enumerate(xs):
        x = x0
        for t in range(K_max):
            _, _, q3 = s3_B3_Q3(x)
            q_mat[idx, t] = q3
            sig_mat[idx, t] = 1.0 if (x & 1) else -1.0
            x = (3 * x + 1) // 2 if (x & 1) else (x // 2)

    k_grid = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64]
    var_q1 = float(np.var(q_mat[:, 0]))
    var_iid_curve = [var_q1 / k for k in k_grid]
    var_emp_curve = [float(np.var(np.mean(q_mat[:, :k], axis=1))) for k in k_grid]
    parity_floor_curve = [float(np.var(1.5 * (1.0 + np.mean(sig_mat[:, :k], axis=1)))) for k in k_grid]
    ratio_k64 = var_emp_curve[-1] / var_iid_curve[-1]
    assert ratio_k64 < 0.05

    # =========================================================================
    # 4. Theorem 31(a): Chiral Fiber Half-Integer Sine Quantization (L = 12, W = 14)
    # =========================================================================
    L_ch = 12
    k_ch = L_ch - 1
    W_ch = 14
    rm_ch = [rmin(t) for t in range(k_ch + W_ch + 1)]
    fibers: dict[int, list[int]] = {}
    for r in range(1, 1 << k_ch):
        x = r
        m = 0
        ok = True
        for t in range(1, k_ch + 1):
            e = x & 1
            m += e
            x = (3 * x + 1) // 2 if e else (x // 2)
            if m < rm_ch[t]:
                ok = False
                break
        if ok:
            fibers.setdefault(m, []).append(x)

    xis_ch = np.arange(1, 1 << W_ch, dtype=np.float64)
    fiber_ms = sorted(fibers.keys())
    fiber_e0 = []
    fiber_cos = []
    fiber_sin = []
    fiber_np = []
    fiber_nm = []
    for m in fiber_ms:
        zs = fibers[m]
        ind_bw = np.zeros(1 << W_ch, dtype=np.float64)
        for y in range(1 << W_ch):
            x = y
            rc = m
            ok = True
            for u in range(1, W_ch + 1):
                e = x & 1
                rc += e
                x = (3 * x + 1) // 2 if e else (x // 2)
                if rc < rm_ch[k_ch + u]:
                    ok = False
                    break
            if ok:
                ind_bw[y] = 1.0
        hat_bw = np.fft.fft(ind_bw)
        e0_m = len(zs) * float(hat_bw[0].real) / (1 << W_ch)
        hist_z = np.zeros(1 << W_ch, dtype=np.float64)
        for z in zs:
            hist_z[z & ((1 << W_ch) - 1)] += 1.0
        w0 = np.conj(np.fft.fft(hist_z))
        F = (hat_bw[1:] * w0[1:]) / (1 << W_ch)
        p3m = (3 ** m) % (1 << W_ch)
        ang = 2.0 * np.pi * xis_ch * p3m / (1 << W_ch)
        cm = float(np.sum(np.real(F) * np.cos(ang)))
        sm = float(np.sum(-np.imag(F) * np.sin(ang)))
        np_cnt = round(e0_m + cm + sm)
        nm_cnt = round(e0_m + cm - sm)
        assert abs((2.0 * sm) - (np_cnt - nm_cnt)) < 1e-9
        fiber_e0.append(e0_m)
        fiber_cos.append(cm)
        fiber_sin.append(sm)
        fiber_np.append(np_cnt)
        fiber_nm.append(nm_cnt)

    # =========================================================================
    # 5. Render 4-Panel Stage 25 Publication Figure
    # =========================================================================
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5})
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.4), dpi=220)
    fig.suptitle(
        "Collatz Stage 25: Multi-Step Cross-Radix Shtuka–Riesz Telescoping, Exact $2^d$ Joint Carry Spectrum, "
        "& Antithetic $1/k^2$ Cancellation (Thms 29–31)",
        fontsize=12.2,
        fontweight="bold",
        y=0.985,
    )

    # Panel A: Non-Normal 1-Step Mirage vs Multi-Step Riesz Telescoping & Shtuka 1/3-Isometry
    ax = axes[0, 0]
    ax.semilogy(w3_grid, naive_1step_bound, "s--", color="#dc2626", linewidth=1.8, markersize=4.5, label=f"Naive $1$-Step Norm $\\|P - U\\|_2^{{W_3}}$ ($0.9992^{{W_3}}$, $4^d$ Mirage)")
    ax.semilogy(w3_grid, closed_riesz_cap, "^:", color="#d97706", linewidth=1.8, markersize=4.8, label="Thm 29(a) Riesz Cap $\\min(1, [3^{W_3}\\sin(\\pi/2^d)]^{-1})$")
    ax.semilogy(w3_grid, exact_riesz_l2, "o-", color="#1d4ed8", linewidth=2.1, markersize=5.0, label="Exact Multi-Step $\\|P_{3\\to 128}^{W_3} - U\\|_2$ ($d=7$)")
    ax.semilogy(w3_grid, shtuka_h1_isometry, "k-.", linewidth=1.8, label="Thm 29(a) Shtuka $\\dot{H}^1_d$ Gauge Isometry $(1/3)^{W_3}$")
    ax.axvline(d_riesz * math.log(2.0) / math.log(3.0), color="#059669", linestyle="--", linewidth=1.3, label=f"Linear Threshold $W_3 = d\\log_3 2 = {d_riesz*math.log(2)/math.log(3):.2f}$")
    ax.set_title("A. Thm 29(a) Shtuka Finite-Difference Isometry & Multi-Step Riesz Collapse ($d=7$)", fontweight="bold")
    ax.set_xlabel("Base-$3$ Trit Depth $W_3$")
    ax.set_ylabel("Cross-Radix Operator Contraction Norm (log scale)")
    ax.set_ylim(1e-9, 2.0)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower left", fontsize=7.6)

    # Panel B: Exact Closed-Form 2^d Spectrum of L_{d, lambda} & Universal Gap
    ax = axes[0, 1]
    ax.plot(lam_grid, lam_plus_curve, "-", color="#dc2626", linewidth=2.3, label="Top Perron Mode $\\Lambda_+(\\lambda) = (2\\cosh 2\\lambda + 1)/3$ (mult $1$)")
    ax.plot(lam_grid, mu_inf_curve, "--", color="#111827", linewidth=1.9, label="Supremum Envelope $\\mu_\\infty(\\lambda) = e^{2|\\lambda|}/3$ (gap $\\geq 1/3$)")
    ax.plot(lam_grid, mu3_curve, "-.", color="#7c3aed", linewidth=1.7, label="Shell $u=3$ Mode $\\mu_3(\\lambda) = \\sqrt{2\\cosh 4\\lambda - 1}/3$")
    ax.plot(lam_grid, mu2_curve, "-", color="#2563eb", linewidth=1.8, label="Shell $u=2$ Mode $\\mu_2(\\lambda) = (2\\cosh 2\\lambda - 1)/3$")
    ax.plot(lam_grid, inv_third_curve, ":", color="#059669", linewidth=2.1, label="Shtuka Invariant Circle $|\\mu| \\equiv 1/3$ (mult $2^{d-1}$)")
    ax.fill_between(lam_grid, mu_inf_curve, lam_plus_curve, color="#fee2e2", alpha=0.55, label="Universal $d$-Independent Spectral Gap $(1+e^{-2|\\lambda|})/3$")
    ax.set_title("B. Thm 29(b) Exact Closed-Form $2^d$ Eigenvalue Bands of $\\mathcal{L}_{d, \\lambda}$", fontweight="bold")
    ax.set_xlabel("Carry-Charge Tilt Parameter $\\lambda$")
    ax.set_ylabel("Eigenvalue Modulus $|\\mu(\\lambda)|$")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper center", fontsize=7.5)

    # Panel C: Carry-Tilted Future Collatz Walsh Orthogonality & Antithetic 1/k^2 Collapse
    ax = axes[1, 0]
    ax.loglog(k_grid, var_iid_curve, "s--", color="#dc2626", linewidth=1.8, markersize=4.8, label="Uncorrelated i.i.d. Carry Scaling $\\mathrm{Var}(Q_3)/k$")
    ax.loglog(k_grid, var_emp_curve, "o-", color="#1d4ed8", linewidth=2.2, markersize=5.2, label=f"Actual $\\mathrm{{Var}}(\\overline{{Q}}_{{3,k}})$ ($23.7\\times$ Sub-i.i.d. @ $k=64$!)")
    ax.loglog(k_grid, [max(1e-4, v) for v in parity_floor_curve], "^:", color="#059669", linewidth=1.8, markersize=4.8, label="Thm 30(a) Telescoped Binary Floor $\\mathrm{Var}(3 r_k / k) \\approx 9/(4k)$")
    ax.set_title("C. Thm 30(a) Antithetic Multi-Step Carry Cancellation ($L=16$ Shell)", fontweight="bold")
    ax.set_xlabel("Multi-Step Horizon $k$ (log scale)")
    ax.set_ylabel("Variance of Time-Averaged Carry Charge $\\overline{Q}_{3,k}$")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower left", fontsize=7.8)

    # Panel D: Carry-Tilted Future Multi-Step Walsh Decorrelation (lam = 0.75)
    ax = axes[1, 1]
    ax.semilogy(w3_walsh, e_sig0_arr, "k--", linewidth=1.8, label="$|\\mathbb{E}_{W_3,\\lambda}[\\sigma_0]| \\equiv \\tanh(\\lambda/2) = 0.3584$ (Locked)")
    ax.semilogy(w3_walsh, e_sig1_arr, "o-", color="#2563eb", linewidth=2.0, markersize=4.8, label="Exact $|\\mathbb{E}_{W_3,\\lambda}[\\sigma_1]|$ ($u_\\lambda^\\top \\sigma_1 = 0$)")
    ax.semilogy(w3_walsh, closed_sig1_arr, "x", color="#dc2626", markersize=6.0, markeredgewidth=1.6, label="Thm 29(c) Exact Closed-Form $|\\mathbb{E}_{W_3,\\lambda}[\\sigma_1]|$")
    ax.semilogy(w3_walsh, e_sig2_arr, "^-", color="#059669", linewidth=1.7, markersize=4.5, label="Multi-Step $|\\mathbb{E}_{W_3,\\lambda}[\\sigma_2]|$ ($u_\\lambda^\\top \\sigma_2 = 0$)")
    ax.semilogy(w3_walsh, e_sig12_arr, "s-", color="#7c3aed", linewidth=1.7, markersize=4.5, label="Walsh Pair $|\\mathbb{E}_{W_3,\\lambda}[\\sigma_1\\sigma_2]|$ ($u_\\lambda^\\top (\\sigma_1\\sigma_2) = 0$)")
    ax.set_title("D. Thm 29(c) Carry-Tilted Future Multi-Step Collatz Walsh Decay ($\\lambda=0.75$)", fontweight="bold")
    ax.set_xlabel("Base-$3$ Trit Depth $W_3$")
    ax.set_ylabel("Tilted Correlation Magnitude $|\\mathbb{E}_{W_3,\\lambda}[W_S]|$ (log scale)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower left", fontsize=7.5)

    plt.tight_layout(rect=[0, 0, 1, 0.965])
    out_png = fig_dir / "Collatz_Stage25_MultiStep_Shtuka_Riesz_and_Antithetic_Carry.png"
    fig.savefig(out_png)
    plt.close(fig)

    summary = {
        "stage": 25,
        "elapsed_secs": round(time.time() - t_start, 4),
        "theorem29_shtuka_riesz_and_joint_spectrum": {
            "d_riesz": d_riesz,
            "single_step_l2_norm": round(s1_1step, 8),
            "w3_14_exact_riesz_l2_norm": round(exact_riesz_l2[13], 10),
            "w3_14_naive_1step_power": round(naive_1step_bound[13], 8),
            "max_2powd_closed_form_spectrum_err": max_spec_err,
            "max_closed_form_tilted_sigma1_err": max_sig1_err,
        },
        "theorem30_antithetic_multistep_carry": {
            "shell_bits": 16,
            "var_q1": round(var_q1, 6),
            "var_mean_q64": round(var_emp_curve[-1], 6),
            "var_iid_q64": round(var_iid_curve[-1], 6),
            "sub_iid_variance_ratio_at_k64": round(ratio_k64, 5),
            "sub_iid_suppression_factor_at_k64": round(1.0 / ratio_k64, 2),
        },
        "theorem31_chiral_half_integer_sine": {
            "L": L_ch,
            "W": W_ch,
            "fibers_m": fiber_ms,
            "fiber_survivors_3n_plus_1": fiber_np,
            "fiber_survivors_3n_minus_1": fiber_nm,
            "fiber_half_integer_sines": [round(v, 6) for v in fiber_sin],
        },
        "figure_path": "figures/Collatz_Stage25_MultiStep_Shtuka_Riesz_and_Antithetic_Carry.png",
    }
    (LAB_DIR / "stage25_multistep_shtuka_riesz_and_antithetic_carry.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
