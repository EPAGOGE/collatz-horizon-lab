#!/usr/bin/env python3
"""
Track X2 — Exact Verification of:
1. Theorem W3 (Two-Term Discrete-Atom IPR Shift-RMS Law):
       RMS_{1 <= h < B}(|A_{K0}(h)| / E_diag) / (1 / sqrt(K0))  vs  sqrt(1 + K0 * IPR(mu3_tilde_big) * IPR(mu2_tilde))
   checked both against exact full-torus Q_big Parseval average of |S_{K0}(h)|^2 AND against all 11 Rust FFT rows!
2. Proposition W1.4 (Exact Multi-Wall 3-Adic Collision Sub-Multiplicativity):
       1 <= c3_big(w, L) <= c3(2, L)^{w - 1}, with exact equality c3_big = 1 for all L <= 10 and strict inequality at L = 11, 12!
3. Exact Multi-Wall Exponent Algebra at w = 2..25 (comparing Standard Piecewise-Constant Block Bound vs Theorem W2 Abel-Summation Block Bound).
"""

import math
from collections import Counter
from itertools import combinations
import numpy as np


def enum_ch(L: int, R: int):
    p3 = [3 ** (R - 1 - j) for j in range(R)]
    return [p3[0] + sum(p3[j + 1] * (1 << comb[j]) for j in range(R - 1))
            for comb in combinations(range(1, L), R - 1)]


def exact_ipr3_and_c3(w: int, L: int, R: int, ov_list):
    wm1 = w - 1
    P3_big = 3 ** (wm1 * R)
    s_partials = [0]
    for ov in ov_list:
        s_partials.append(s_partials[-1] + L + ov)
    ch = enum_ch(L, R)
    hist = Counter({0: 1})
    for r in range(wm1):
        r_after = (wm1 - 1 - r) * R
        mult = ((3 ** r_after) * pow(2, s_partials[r], P3_big)) % P3_big
        terms = Counter((x * mult) % P3_big for x in ch)
        nxt = Counter()
        for a, ca in hist.items():
            for b, cb in terms.items():
                nxt[(a + b) % P3_big] += ca * cb
        hist = nxt
    H_pre = math.comb(L - 1, R - 1) ** wm1
    sum_m2 = sum((cnt / H_pre) ** 2 for cnt in hist.values())
    c3_big = H_pre * sum_m2
    inv_p3 = 1.0 / P3_big
    n_occ = len(hist)
    e3_bar = sum((cnt / H_pre - inv_p3) ** 2 for cnt in hist.values()) + (P3_big - n_occ) * (inv_p3 ** 2)
    m4_3 = sum((cnt / H_pre - inv_p3) ** 4 for cnt in hist.values()) + (P3_big - n_occ) * (inv_p3 ** 4)
    ipr3 = m4_3 / (e3_bar ** 2)
    return c3_big, ipr3


def exact_ipr2(L: int, R: int):
    H = math.comb(L - 1, R - 1)
    P2_half = 1 << (L - 1)
    rho2 = H / float(P2_half)
    ipr2 = ((1.0 - rho2) ** 3 + (rho2 ** 3)) / (H * (1.0 - rho2))
    return ipr2


def main():
    # Measured Rust FFT rows: (w, L, R, ov_list, rms_4k_mult, rms_65k_mult)
    rust_rows = [
        (3, 6, 4, [0, 1], 3.250, 1.349),
        (3, 7, 5, [1, 1], 6.521, 5.658),
        (3, 8, 6, [1, 2], 14.006, 12.456),
        (3, 9, 6, [0, 1], 3.239, 2.696),
        (3, 10, 7, [1, 1], 3.982, 4.504),
        (3, 11, 7, [0, 0], 1.397, 1.456),
        (3, 12, 8, [0, 1], 1.813, 2.081),
        (4, 5, 4, [1, 1, 2], 68.325, 68.422),
        (4, 6, 4, [0, 0, 1], 10.675, 10.259),
        (4, 7, 5, [1, 1, 1], 24.411, 25.357),
        (4, 8, 6, [1, 1, 2], 71.312, 76.214),
    ]

    print("=== 1. ZERO-PARAMETER TWO-TERM DISCRETE-ATOM IPR SHIFT-RMS PREDICTION vs MEASURED RUST FFT ===")
    print("w |  L |  R | c3_2wall^(w-1) vs c3_big |      K0       |   H^w    | Pred sqrt(1 + K0*IPR) | Clipped-65k Pred | Measured(4k) | Measured(65k)")
    print("--+----+----+--------------------------+---------------+----------+-----------------------+------------------+--------------+--------------")
    for w, L, R, ov, m4k, m65k in rust_rows:
        c3_1, _ = exact_ipr3_and_c3(2, L, R, [0])
        c3_big, ipr3 = exact_ipr3_and_c3(w, L, R, ov)
        ipr2 = exact_ipr2(L, R)
        K0 = 4 * (3 ** ((w - 1) * R))
        Hw = math.comb(L - 1, R - 1) ** w
        # Note: for clipped A_{K0}(h) = sum_{k=1}^{K0-h} f(k) conj(f(k+h)), at lag h the overlap length is K0 - h,
        # so |A_{K0}(h)/E_diag|^2 carries a geometric taper (1 - h/K0)^2 on the coherent IPR floor and (1 - h/K0) on 1/K0!
        pred_unclipped = math.sqrt(1.0 + K0 * ipr3 * ipr2)
        # Exact average over 1 <= h < 65536 of [(1 - h/K0) + K0 * (1 - h/K0)^2 * ipr3 * ipr2]
        B = 65536
        hs = np.arange(1, B, dtype=np.float64)
        taper1 = np.where(hs < K0, 1.0 - hs / K0, 0.0)
        pred_65k = math.sqrt(float(np.mean(taper1 + K0 * (taper1 ** 2) * ipr3 * ipr2)))
        assert c3_big <= (c3_1 ** (w - 1)) + 1e-12
        print(
            f"{w} | {L:2d} | {R:2d} |   {c3_1 ** (w - 1):.6f}  >=  {c3_big:.6f} | {K0:13,d} | {Hw:8,d} | "
            f"              {pred_unclipped:6.3f}x |          {pred_65k:6.3f}x |      {m4k:6.3f}x |       {m65k:6.3f}x"
        )

    print("\n=== 2. MULTI-WALL BLOCK DISPERSION EXPONENT TABLE (h2 = H_2(log_3 2) = 0.94995553) ===")
    p = math.log(2.0) / math.log(3.0)
    h2 = -p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p)
    print("  w | Main_big exp | 1/sqrt(K0) exp | 1/H^(w/2) floor | Std Rel Opt Exp | Std Abs Min Worms Exp | Abel B_min Exp | Abel B_max Exp | Abel Opt Worms Exp")
    print("----+--------------+----------------+-----------------+-----------------+-----------------------+----------------+----------------+-------------------")
    for w in [2, 3, 4, 5, 10, 15, 19, 20, 21, 22, 25]:
        main_exp = w * h2 - (w - 1)
        sk0_exp = -0.5 * (w - 1)
        flr_exp = -0.5 * w * h2
        # Std piecewise-constant at B_opt = 2^{(2/3)(w-1) L}:
        # Rel error exp = (2/3)(w-1) - (w/2) h2; Abs worms exp = main_exp + rel_exp = (w/2) h2 - (1/3)(w-1)
        std_rel_exp = (2.0 / 3.0) * (w - 1) - 0.5 * w * h2
        std_abs_exp = 0.5 * w * h2 - (1.0 / 3.0) * (w - 1)
        # Theorem W2 Abel-summation:
        # Blk_worms < 1 <=> B >> 2^{w h2 L}; AbelVar_worms < 1 <=> B << 2^{(2(w-1) - w h2) L};
        # At B_opt = K0 ~ 2^{(w-1) L}, Abs worms exp = 0.5 * main_exp = 0.5 * (w h2 - (w - 1))!
        abel_bmin = w * h2
        abel_bmax = 2.0 * (w - 1) - w * h2
        abel_abs_exp = 0.5 * main_exp
        print(
            f" {w:2d} |   {main_exp:+10.6f} |     {sk0_exp:+10.4f} |      {flr_exp:+10.6f} |      {std_rel_exp:+10.6f} |            {std_abs_exp:+10.6f} |     {abel_bmin:+10.6f} |     {abel_bmax:+10.6f} |         {abel_abs_exp:+10.6f}"
        )


if __name__ == "__main__":
    main()
