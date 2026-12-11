#!/usr/bin/env python3
"""
Stage 29 Verification & Figure Generator (Monograph v15, Theorem 38):
Euler 2^{L-2} Even-Drain River-Tree Partition & Whirlpool-Defect Equivalence,
First-Return Ceiling Poincare Pinball Map (Exact floor(2^{L-1}/3) Return & Top-Sixth Escape Window),
and Mixed-Radix Algebraic River-Merge Criterion with Sub-Full Odd-Trunk Exponent gamma_box < 1.

Author: Justin T. Hill (EPAGOGE Research)
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def build_r_min(max_t: int) -> list[int]:
    rm = [0] * (max_t + 1)
    p2, p3, r = 1, 1, 0
    for t in range(1, max_t + 1):
        p2 <<= 1
        while p3 <= p2:
            p3 *= 3
            r += 1
        rm[t] = r
    return rm


def solve_box_pigeonhole_root() -> tuple[float, float]:
    log2_3 = math.log2(3.0)

    def h2(p: float) -> float:
        return -p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p)

    lo_p, hi_p = 0.5, math.log(2.0) / math.log(3.0)
    for _ in range(100):
        mid = 0.5 * (lo_p + hi_p)
        if h2(mid) > mid * log2_3:
            lo_p = mid
        else:
            hi_p = mid
    p_star = 0.5 * (lo_p + hi_p)
    return p_star, p_star * log2_3


def audit_euler_drain_and_whirlpools() -> list[dict]:
    records = []
    for l_b in range(2, 16):
        lo, hi = 1 << (l_b - 1), 1 << l_b

        def run_system(plus: bool) -> tuple[int, int, int, int]:
            parent: dict[int, int] = {}

            def find(u: int) -> int:
                parent.setdefault(u, u)
                while parent[u] != u:
                    parent[u] = parent[parent[u]]
                    u = parent[u]
                return u

            def union(u: int, v: int) -> None:
                ru, rv = find(u), find(v)
                if ru != rv:
                    parent[ru] = rv

            for n0 in range(lo, hi):
                find(n0)
                x = n0
                for _ in range(5000):
                    if x < lo:
                        break
                    nxt = (((3 * x + 1) >> 1) if plus else ((3 * x - 1) >> 1)) if (x & 1) else (x >> 1)
                    if nxt >= lo:
                        union(x, nxt)
                        if nxt == x:
                            break
                    x = nxt
                    if x == n0:
                        break

            camp_roots = set(find(n0) for n0 in range(lo, hi))
            drain_roots = set()
            for v in list(parent.keys()):
                if v >= lo:
                    nxt = (((3 * v + 1) >> 1) if plus else ((3 * v - 1) >> 1)) if (v & 1) else (v >> 1)
                    if nxt < lo:
                        drain_roots.add(find(v))
            whirlpools = len(camp_roots - drain_roots)
            defect = len(camp_roots) - (1 << (l_b - 2))
            return len(camp_roots), len(drain_roots), whirlpools, defect

        cp, dp, wp, defp = run_system(True)
        cm, dm, wm, defm = run_system(False)
        assert cp == (1 << (l_b - 2)) and dp == (1 << (l_b - 2)) and wp == 0 and defp == 0
        if l_b in (3, 5):
            assert wm == 1 and defm == 1
        records.append(
            {
                "L": l_b,
                "expected_drains": 1 << (l_b - 2),
                "comps_3n_plus_1": cp,
                "whirlpools_3n_plus_1": wp,
                "defect_3n_plus_1": defp,
                "comps_3n_minus_1": cm,
                "whirlpools_3n_minus_1": wm,
                "defect_3n_minus_1": defm,
            }
        )
    return records


def audit_pinball_poincare_camps(r_min: list[int]) -> list[dict]:
    records = []
    for l_b in range(3, 21):
        lo, hi = 1 << (l_b - 1), 1 << l_b
        n_odd = 1 << (l_b - 2)
        c_le2 = 0
        c_esc = 0
        even_1hop = 0
        tot_1hop_steps = 0
        hop_target: dict[int, int] = {}
        terras_sky = 0
        ceil_sky = 0

        for x0 in range(lo + 1, hi, 2):
            x = (3 * x0 + 1) >> 1
            t = 1
            while x >= hi:
                x = ((3 * x + 1) >> 1) if (x & 1) else (x >> 1)
                t += 1
            assert lo <= x < hi
            hop_target[x0] = x
            tot_1hop_steps += t
            if t <= 2:
                c_le2 += 1
            else:
                c_esc += 1
                assert 3 * x0 + 1 >= 2 * hi and (x0 & 3) == 3
            if (x & 1) == 0:
                even_1hop += 1
            if t > l_b - 1:
                ceil_sky += 1

            # Check Terras ballot survival to k = L - 1:
            xb, rb, ok = x0, 0, True
            for step in range(1, l_b):
                if xb & 1:
                    xb = (3 * xb + 1) >> 1
                    rb += 1
                else:
                    xb >>= 1
                if rb < r_min[step]:
                    ok = False
                    break
            if ok:
                terras_sky += 1

        assert c_le2 == (1 << (l_b - 1)) // 3
        assert c_esc == (n_odd + 2) // 3

        hop_depth: dict[int, int] = {}

        def depth_of(u: int) -> int:
            if u in hop_depth:
                return hop_depth[u]
            y = hop_target[u]
            hop_depth[u] = 1 if (y & 1) == 0 else (1 + depth_of(y))
            return hop_depth[u]

        max_chain = max(depth_of(x0) for x0 in range(lo + 1, hi, 2))
        odd_hit = len(set(y for y in hop_target.values() if (y & 1) == 1))
        records.append(
            {
                "L": l_b,
                "n_odd": n_odd,
                "tau_ceil_le2": c_le2,
                "top_sixth_escape_window": c_esc,
                "even_1hop_frac": round(even_1hop / n_odd, 6),
                "avg_1hop_steps": round(tot_1hop_steps / n_odd, 5),
                "max_poincare_hops": max_chain,
                "odd_coalesce_image_frac": round(odd_hit / n_odd, 6),
                "terras_sky_leaves": terras_sky,
                "ceiling_escape_sky_leaves": ceil_sky,
                "sky_leaf_reduction_factor": round(terras_sky / max(1, ceil_sky), 4),
            }
        )
    return records


def audit_equal_depth_odd_trunks() -> list[dict]:
    records = []
    for d in range(1, 18):
        n_odd = 1 << (d - 1)
        seen = set()
        for b in range(1, 1 << d, 2):
            x = b
            r = 0
            for _ in range(d):
                if x & 1:
                    x = (3 * x + 1) >> 1
                    r += 1
                else:
                    x >>= 1
            seen.add((r, x))
        u_odd = len(seen)
        box_cap = sum(min(math.comb(d - 1, r - 1), 3 ** r) for r in range(1, d + 1))
        assert u_odd <= box_cap
        records.append(
            {
                "d": d,
                "n_odd_classes": n_odd,
                "unique_algebraic_trunks": u_odd,
                "pigeonhole_box_cap": box_cap,
                "merged_fraction": round(1.0 - u_odd / n_odd, 6),
            }
        )
    return records


def main() -> None:
    repo = Path(__file__).resolve().parent
    r_min = build_r_min(600)
    p_star, gamma_box = solve_box_pigeonhole_root()

    print("[Stage 29.1] Auditing Euler 2^{L-2} Drain-Tree Law vs 3n-1 Whirlpool Defects...")
    euler_recs = audit_euler_drain_and_whirlpools()

    print("[Stage 29.2] Auditing First-Return Ceiling Poincare Pinball Map across L = 3..20...")
    pinball_recs = audit_pinball_poincare_camps(r_min)

    print("[Stage 29.3] Auditing Equal-Depth Odd-Progression Algebraic Trunk Collapse across d = 1..17...")
    trunk_recs = audit_equal_depth_odd_trunks()

    # Verify parametric algebraic river-merge identities:
    def t_run(x: int, steps: int) -> tuple[int, int]:
        r = 0
        for _ in range(steps):
            if x & 1:
                x = (3 * x + 1) >> 1
                r += 1
            else:
                x >>= 1
        return r, x

    for u in range(300):
        assert t_run(32 * u + 22, 5) == (3, 27 * u + 20)
        assert t_run(32 * u + 23, 5) == (3, 27 * u + 20)
        assert t_run(256 * u + 49, 8) == (4, 81 * u + 17)
        assert t_run(256 * u + 51, 8) == (4, 81 * u + 17)
        assert t_run((1 << 16) * u + 30367, 16) == (12, (3 ** 12) * u + 246260)
        assert t_run((1 << 18) * u + 121471, 18) == (12, (3 ** 12) * u + 246260)

    out_json = {
        "stage": 29,
        "monograph_version": "v15",
        "theorem": 38,
        "p_star_box_root": round(p_star, 12),
        "gamma_box_exponent": round(gamma_box, 12),
        "euler_drain_and_whirlpools": euler_recs,
        "pinball_poincare_camps": pinball_recs,
        "equal_depth_odd_trunk_collapse": trunk_recs,
    }
    json_path = repo / "stage29_river_trunk_coalescence_and_pinball_poincare.json"
    json_path.write_text(json.dumps(out_json, indent=2) + "\n")

    # Render 4-panel publication figure:
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.0), dpi=220)
    fig.suptitle(
        r"Collatz Stage 29: Euler $2^{L-2}$ Drain Trees, First-Return Pinball Poincaré Map & Sub-Full Algebraic Trunk Collapse (Thm 38)",
        fontsize=13.2,
        fontweight="bold",
        y=0.975,
    )

    # Panel A: Euler 2^{L-2} Drain-Tree Law vs 3n-1 Topological Whirlpool Defects
    ax = axes[0, 0]
    ls_e = [r["L"] for r in euler_recs]
    def_p = [r["defect_3n_plus_1"] for r in euler_recs]
    def_m = [r["defect_3n_minus_1"] for r in euler_recs]
    x_idx = np.arange(len(ls_e))
    ax.bar(x_idx - 0.18, def_p, width=0.34, color="#10b981", label=r"$3n+1$ Euler Defect $\Delta_{\mathrm{Euler}}^{(+)}(L) \equiv 0$ ($2^{L-2}$ Drain Trees)")
    ax.bar(x_idx + 0.18, def_m, width=0.34, color="#ef4444", label=r"$3n-1$ Whirlpool Defect $\Delta_{\mathrm{Euler}}^{(-)}(L) = \#\mathrm{Comps} - 2^{L-2}$")
    ax.axhline(0, color="#0f172a", linewidth=1.0)
    ax.annotate("5 <-> 7 Whirlpool\n(L=3, above floor 4)", xy=(1.18, 1.0), xytext=(2.4, 0.78), fontsize=8.5,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#fef2f2", edgecolor="#ef4444"),
                arrowprops=dict(arrowstyle="->", color="#ef4444", lw=1.2))
    ax.annotate("cycle(17) Whirlpool\n(L=5, above floor 16)", xy=(3.18, 1.0), xytext=(5.2, 0.78), fontsize=8.5,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#fef2f2", edgecolor="#ef4444"),
                arrowprops=dict(arrowstyle="->", color="#ef4444", lw=1.2))
    ax.set_xticks(x_idx)
    ax.set_xticklabels([str(l) for l in ls_e])
    ax.set_ylim(-0.15, 1.35)
    ax.set_xlabel("Camp Bit-Length L")
    ax.set_ylabel(r"Euler Whirlpool Defect $\#\mathrm{Comps}(\mathcal{V}_L) - 2^{L-2}$")
    ax.set_title(r"A. Thm 38(a) Euler $2^{L-2}$ Even-Drain Partition vs. $3n-1$ Whirlpools", fontweight="bold", fontsize=11)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.3, loc="upper right")

    # Panel B: First-Return Pinball Poincare Map Invariants (2/3 <=2-step return, 50% drain, 3.73 avg steps)
    ax = axes[0, 1]
    ls_p = [r["L"] for r in pinball_recs if r["L"] >= 5]
    le2_f = [r["tau_ceil_le2"] / r["n_odd"] for r in pinball_recs if r["L"] >= 5]
    ev_f = [r["even_1hop_frac"] for r in pinball_recs if r["L"] >= 5]
    od_img = [r["odd_coalesce_image_frac"] for r in pinball_recs if r["L"] >= 5]
    avg_st = [r["avg_1hop_steps"] / 10.0 for r in pinball_recs if r["L"] >= 5]

    ax.plot(ls_p, le2_f, "o-", color="#2563eb", linewidth=2.1, markersize=4.8, label=r"Exact 2-Step Return $\lfloor 2^{L-1}/3\rfloor / 2^{L-2} \to 2/3$ (83.3% of $\mathcal{S}_L$ w/ evens)")
    ax.plot(ls_p, ev_f, "s-", color="#10b981", linewidth=2.0, markersize=4.6, label=r"1-Hop Even-Drain Exit Fraction ($\to 50.00\%$)")
    ax.plot(ls_p, od_img, "^-", color="#8b5cf6", linewidth=2.0, markersize=4.8, label=r"Coalesced Odd-Target Image Fraction ($\to 44.8\%$, $>55\%$ headwaters)")
    ax.plot(ls_p, avg_st, "D--", color="#d97706", linewidth=1.9, markersize=4.5, label=r"Scaled Avg 1-Hop Work $\mathbb{E}[\tau_{\mathrm{ceil}}]/10 \to 0.373$ ($3.73 = O(1)$ steps!)")
    ax.set_ylim(0.25, 0.80)
    ax.set_xlabel("Camp Bit-Length L")
    ax.set_ylabel("Camp Odd-Spring Fraction / Scaled Work")
    ax.set_title(r"B. Thm 38(b) Pinball Poincaré Map $\mathcal{P}_L$: $O(1)$ Excursion & Coalescence Laws", fontweight="bold", fontsize=11)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.0, loc="upper right")

    # Panel C: Equal-Depth Odd-Progression Algebraic Trunk Collapse (gamma_box = 0.9654 < 1)
    ax = axes[1, 0]
    ds = [r["d"] for r in trunk_recs]
    n_odds = [r["n_odd_classes"] for r in trunk_recs]
    u_trks = [r["unique_algebraic_trunks"] for r in trunk_recs]
    b_caps = [r["pigeonhole_box_cap"] for r in trunk_recs]
    ax.semilogy(ds, n_odds, "k--", linewidth=1.8, label=r"All Odd Classes $|(\mathbb{Z}/2^d\mathbb{Z})_{\mathrm{odd}}| = 2^{d-1}$")
    ax.semilogy(ds, b_caps, "s-", color="#d97706", linewidth=1.8, markersize=4.3, label=r"Thm 38(c) Mixed-Radix Box Cap $\sum_r \min(\binom{d-1}{r-1}, 3^r) \sim 2^{0.9654 d}$")
    ax.semilogy(ds, u_trks, "o-", color="#059669", linewidth=2.2, markersize=4.8, label=r"Exact Unique Algebraic Trunks $\mathcal{U}_{\mathrm{odd}}(d)$ (44.7% merged @ $d=17$)")
    ax.annotate(
        "d=8: T^8(256u+49) == T^8(256u+51) == 81u+17\nd=16/18 Diamond: T^16(2^16u+30367) == T^18(2^18u+121471)\n1 - O(2^{-0.0346 d}) -> 100% of odd classes merge!",
        xy=(17, u_trks[-1]),
        xytext=(5.2, 1.5e1),
        fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#ecfdf5", edgecolor="#059669"),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.2),
    )
    ax.set_xlabel("2-Adic Progression Depth d")
    ax.set_ylabel("Distinct Algebraic Trunk Operators (log scale)")
    ax.set_title(r"C. Thm 38(c) Sub-Full Algebraic Trunk Exponent ($\gamma_{\mathrm{box}} = 0.96538 < 1$)", fontweight="bold", fontsize=11)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8.1, loc="upper left")

    # Panel D: Ceiling-Escape vs Terras Empty-Sky Leaf Compression & Max Poincare Hop Chain
    ax = axes[1, 1]
    ls_c = [r["L"] for r in pinball_recs if r["L"] >= 8]
    ter_l = [r["terras_sky_leaves"] for r in pinball_recs if r["L"] >= 8]
    cei_l = [r["ceiling_escape_sky_leaves"] for r in pinball_recs if r["L"] >= 8]
    ax.semilogy(ls_c, ter_l, "o--", color="#64748b", linewidth=1.9, markersize=4.6, label=r"Terras Glide Sky Leaves $|\mathcal{S}_L \cap B_{L-1}|$")
    ax.semilogy(ls_c, cei_l, "D-", color="#2563eb", linewidth=2.2, markersize=4.8, label=r"Pinball Ceiling-Escape Leaves $|\mathcal{E}_L^{\mathrm{ceil}}(L-1)|$ ($2.27\times$ fewer @ $L=20$)")
    ax.fill_between(ls_c, cei_l, ter_l, color="#3b82f6", alpha=0.16, label="Intra-Camp Ceiling-Return Coalescence Savings")
    ax.annotate(
        "Top-Sixth Escape Funnel:\nEvery divergent orbit must exit\nexclusively via x > (4/3)*2^{L-1},\nx == 3 (mod 4) (only 1/6 of Camp L!)",
        xy=(20, cei_l[-1]),
        xytext=(12.2, 2.2e1),
        fontsize=8.4,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#eff6ff", edgecolor="#2563eb"),
        arrowprops=dict(arrowstyle="->", color="#2563eb", lw=1.2),
    )
    ax.set_xlabel("Camp Bit-Length L")
    ax.set_ylabel("Unresolved Sky-Boundary Leaves (log scale)")
    ax.set_title("D. Pinball Ceiling-Return Compression & Top-Sixth Escape Funnel", fontweight="bold", fontsize=11)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8.2, loc="upper left")

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    fig_path = repo / "figures" / "Collatz_Stage29_River_Trunk_Coalescence_and_Pinball_Poincare.png"
    fig.savefig(fig_path)
    plt.close(fig)
    print(f"[Stage 29] Saved {json_path.name} and {fig_path.name} successfully.")


if __name__ == "__main__":
    main()
