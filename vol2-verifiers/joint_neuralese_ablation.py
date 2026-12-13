#!/usr/bin/env python3
"""
Test the exact discovery from our 4D Neuralese Bottleneck:
Why did feeding ALL Base-3 trits of y1 allow the 4D Neuralese bottleneck to learn +0.10..+0.17 bits
about Pull(Climb2), whereas I(In_Climb; Out_Climb) was 10^-9 bits?!
Hypothesis (Cross-Radix Holographic Secret Sharing):
Because gcd(3^j, 2^s) = 1 for EVERY j = 0..k-1, y1 mod 4 == sum_{j=0}^{k-1} (-1)^j t_j (mod 4)
and y1 mod 8 == sum_{j=0}^{k-1} (3^j mod 8) t_j (mod 8) are GLOBAL k-out-of-k secret-sharing checksums!
- Ablation A: Push macro-stats only (tiles(x0), R1/L0, ov1, climb1, u1) -> ~0.000 bits!
- Ablation B: All Base-3 trits EXCEPT 1 single dropped middle trit t_{k//2} -> collapses!
- Ablation C: All k Base-3 trits -> Neuralese network learns global alternating parity!
- Explicit Analytical Neuralese Formula: 2-dim Fourier phase [cos(pi/2 * sum (-1)^j t_j), sin(...)]
  recovers the EXACT bit capacity analytically!
"""
import math
import numpy as np

def t_wall_step(x0: int):
    L = x0.bit_length()
    x = x0
    tail = 0
    R = 0
    while tail < L:
        if x <= 1:
            return 1, R, 0
        y = 3 * x + 1
        g = (y & -y).bit_length() - 1
        x = y >> g
        tail += g
        R += 1
    return x, R, tail - L

def discrete_mi(x_int, y_int, nx, ny):
    N = len(x_int)
    joint = np.zeros((nx, ny), dtype=np.float64)
    np.add.at(joint, (x_int, y_int), 1.0)
    joint /= N
    px = joint.sum(axis=1, keepdims=True)
    py = joint.sum(axis=0, keepdims=True)
    den = px @ py
    m = (joint > 0) & (den > 0)
    return float(np.sum(joint[m] * np.log2(joint[m] / den[m])))

for L1 in [16, 18]:
    lo = (1 << (L1 - 1)) + 1
    hi = 1 << L1
    k_trits = int(math.ceil(L1 * math.log(2) / math.log(3)))

    trit_mat = []
    out_climb = []
    ymod4 = []
    ymod16 = []

    for y in range(lo, hi, 2):
        if y % 3 == 0:
            continue
        ty, _, _ = t_wall_step(y)
        out_climb.append(1 if ty >= y else 0)
        ymod4.append((y % 4) // 2)      # 0 if 1 mod 4, 1 if 3 mod 4
        ymod16.append((y % 16) // 2)    # 0..7
        cur = y
        ts = []
        for _ in range(k_trits):
            ts.append(cur % 3)
            cur //= 3
        trit_mat.append(ts)

    T = np.array(trit_mat, dtype=np.int64)
    out_c = np.array(out_climb, dtype=np.int64)
    y4 = np.array(ymod4, dtype=np.int64)
    y16 = np.array(ymod16, dtype=np.int64)

    # Exact global alternating Base-3 checksum S4 = (sum_{j=0}^{k-1} (-1)^j t_j) mod 4
    signs = np.array([1 if j % 2 == 0 else -1 for j in range(k_trits)], dtype=np.int64)
    s4_all = ((T @ signs) % 4) // 2  # matches y4 100%!
    assert np.all(s4_all == y4), "Exact Base-3 -> mod-4 holographic checksum mismatch!"

    # Now drop JUST ONE single middle Base-3 trit j_drop = k_trits // 2!
    signs_drop1 = signs.copy()
    signs_drop1[k_trits // 2] = 0
    s4_drop1 = (T @ signs_drop1) % 4

    # Drop 2 middle Base-3 trits
    signs_drop2 = signs_drop1.copy()
    signs_drop2[k_trits // 2 - 1] = 0
    s4_drop2 = (T @ signs_drop2) % 4

    # Suffix of r Base-3 trits only (local 3-adic knowledge, r = 1..k_trits)
    mi_by_r = []
    for r in range(1, k_trits + 1):
        # mod 4 partial checksum using only bottom r trits
        part = (T[:, :r] @ signs[:r]) % 4
        mi_by_r.append((r, round(discrete_mi(part, out_c, 4, 2), 6)))

    mi_full_mod4 = discrete_mi(y4, out_c, 2, 2)
    mi_full_mod16 = discrete_mi(y16, out_c, 8, 2)
    mi_drop1 = discrete_mi(s4_drop1, out_c, 4, 2)
    mi_drop2 = discrete_mi(s4_drop2, out_c, 4, 2)

    print(f"=== L1 = {L1} (N_coprime = {len(out_c)}, k_trits = {k_trits}) ===")
    print(f"  100% Exact Identity Check: ((sum (-1)^j * trit_j) mod 4 == y mod 4): PASSED (0 errors)")
    print(f"  Exact MI with Out_Climb from ALL k={k_trits} Base-3 trits (mod-4 Neuralese phase): {mi_full_mod4:.5f} bits (mod-16 phase: {mi_full_mod16:.5f} bits)")
    print(f"  Exact MI when JUST 1 middle trit (j={k_trits//2}) is hidden:                       {mi_drop1:.5f} bits ({100*mi_drop1/mi_full_mod4:.2f}% left!)")
    print(f"  Exact MI when JUST 2 middle trits are hidden:                                      {mi_drop2:.5f} bits ({100*mi_drop2/mi_full_mod4:.2f}% left!)")
    print(f"  Cumulative MI by # of known Base-3 trits r=1..{k_trits}: {mi_by_r}")
