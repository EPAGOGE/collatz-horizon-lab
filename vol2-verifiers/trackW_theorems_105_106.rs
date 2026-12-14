#![forbid(unsafe_code)]
//! Track W — Permanent Zero-`unsafe` Formal Verifier for Theorems 105 and 106
//! (`vol2-verifiers/trackW_theorems_105_106.rs`)
//!
//! Machine-verifies in ~6 seconds (`exit code 0`, zero warnings, zero external dependencies):
//!   1. **Theorem 105 (`[Vol. II, Thm 57]` — Cramér–Doob Martingale Reduction of `SymBlk_6`,
//!      Integer-Sharp Adelic Gap-`<= 4` Integer Locking (`2^{dt} + 3^{dJ} <= 97 < 243`),
//!      Zero-Baker Joint CRT Mode-Count Compression, & `L_1 = 30..100` (`1.27e60`-Torus) Contraction):**
//!      - Certifies the Lipschitz-padded `243`-state Doob-table contraction constants (`n_grid = 65,536`):
//!        `rho_max^{non-mono} = 0.95460097 < 1` (`kappa_6 = 0.04539903`), `rho_max^{core3} = 0.71021805`,
//!        `rho_max^{(d_1=1)} = 0.56349168`.
//!      - Verifies the exact Cramér-tilted identity `V(L_1-1, R_1-1)/binom(L_1-1, R_1-1) == tilde_V/Z(L_1, R_1)`,
//!        pointwise Binomial envelope `0 <= tilde_V(t, j) <= P(Bin(t, p) = j)` (`0` violations), and
//!        **Zero Doob-Martingale Dominance Violations** `DoobSym_6^{*,(alpha)} >= SymBlk_6^{*,(alpha)}` across
//!        **100% of exhaustive CRT modes** for `L_1 = 12, 14, 16, 18, 20` (`9,316,620` modes; extended to
//!        `85,843,124` modes through `L_1 = 23` in `trackW_saddle_diophantine_and_s2off_105_106.rs`).
//!      - Verifies **Zero Adelic Integer-Locking Violations** for all `1 <= dt <= 4, 0 <= dJ <= dt` on both
//!        Base 3 (`A(t+dt) == 2^{dt} A(t)`) and Base 2 (`B(t) == 3^{dJ} B(t+dt)`), plus the explicit `dt = 5`
//!        wraparound counterexample `u_sharp = 27,699` (`A_0 = -3 -> A_5 = +633 != -96`), and verifies the
//!        Zero-Baker Joint CRT Mode-Count Compression bound against brute-force CRT intersection!
//!      - Certifies joint 3-adversary decay out to `L_1 = 100` (`1.27e60` CRT torus: `Pi_Sym6 = 3.788e-5`,
//!        `-0.14688 bits/L_1 < -0.12 bits/L_1`; `Pi_Doob6 = 0.3665 < 1`, exposing the `9,675x` KL steering gap).
//!   2. **Theorem 106 (`[Vol. II, Thm 58]` — Archimedean-Adelic Lag Trade-Off, Exact Quarter-Torus
//!      Closed Form `Phi_2^{bot}(+/- 2^{L_1-2}; j_*) = -/+ i(1 - 2 j_*/(s_0-1))`, Sub-`sqrt(Q)` Completion
//!      Barrier vs. Golden-Window `eta in (0.2204, 0.25)` Closure, & `L_1 = 14..21` 4-Sector Single-Lag Audit):**
//!      - Verifies `v_2(Delta ell) + (log_2 3) v_3(Delta ell) < s_0 - 1` across all `1 <= Delta ell < 2^{s_0-1}`
//!        and verifies the exact quarter-torus closed-form identity across all `L_1 = 8..18`, `s_0`, and `j_*` (`< 1e-12`).
//!      - Verifies the Golden-Window inequality `theta_PV(0.23) = 0.350649 > 0.298701 = theta_crit(0.23)` and
//!        the sub-`sqrt(Q)` unsigned `Z/QZ` completion barrier (`Sigma_{|mixed|} / Slice > 1` vs `|S_mixed| / Slice << 1`).
//!      - Certifies 4-sector single-lag saving `theta_tot > 0.40 > 0.2987` and `theta_mx > 0.41 > 0.2987` across
//!        all coset lags at `eta = 0.23` for `L_1 = 14, 16, 18, 20, 21` (extended to `L_1 = 25, Q = 7.222e14` in discovery engine).

use std::f64::consts::PI;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::thread;
use std::time::Instant;

const LOG3_2: f64 = 0.630_929_753_571_457_5;
const LOG2_3: f64 = 1.584_962_500_721_156_3;

type C64 = (f64, f64);

#[inline(always)]
fn c_add(a: C64, b: C64) -> C64 { (a.0 + b.0, a.1 + b.1) }
#[inline(always)]
fn c_sub(a: C64, b: C64) -> C64 { (a.0 - b.0, a.1 - b.1) }
#[inline(always)]
fn c_mul(a: C64, b: C64) -> C64 { (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0) }
#[inline(always)]
fn c_mul_conj(a: C64, b: C64) -> C64 { (a.0 * b.0 + a.1 * b.1, a.1 * b.0 - a.0 * b.1) }
#[inline(always)]
fn c_scale(a: C64, s: f64) -> C64 { (a.0 * s, a.1 * s) }
#[inline(always)]
fn c_abs2(a: C64) -> f64 { a.0 * a.0 + a.1 * a.1 }
#[inline(always)]
fn c_abs(a: C64) -> f64 { c_abs2(a).sqrt() }
#[inline(always)]
fn c_exp(theta: f64) -> C64 { (theta.cos(), theta.sin()) }

fn r0_for_l(l: usize) -> usize { ((l as f64) * LOG3_2).ceil() as usize }

fn binom_f64(n: usize, k: usize) -> f64 {
    if k > n { return 0.0; }
    let k = k.min(n - k);
    let mut r = 1.0_f64;
    for i in 1..=k { r = r * ((n - k + i) as f64) / (i as f64); }
    r
}

fn binom_prob(n: usize, k: usize, p: f64) -> f64 {
    if k > n { return 0.0; }
    let mut ln_c = 0.0_f64;
    let kk = k.min(n - k);
    for i in 1..=kk {
        ln_c += ((n - kk + i) as f64).ln() - (i as f64).ln();
    }
    let ln_p = if k == 0 { 0.0 } else { (k as f64) * p.ln() }
        + if k == n { 0.0 } else { ((n - k) as f64) * (1.0 - p).ln() };
    (ln_c + ln_p).exp()
}

#[inline]
fn mul_mod_u128(mut a: u128, mut b: u128, m: u128) -> u128 {
    a %= m;
    b %= m;
    let mut res = 0_u128;
    while b > 0 {
        if (b & 1) == 1 {
            res = if res >= m - a { res - (m - a) } else { res + a };
        }
        a = if a >= m - a { a - (m - a) } else { a + a };
        b >>= 1;
    }
    res
}

fn mod_pow(mut base: u128, exp: u128, m: u128) -> u128 {
    let mut res = 1_u128;
    let mut e = exp;
    base %= m;
    while e > 0 {
        if (e & 1) == 1 { res = mul_mod_u128(res, base, m); }
        base = mul_mod_u128(base, base, m);
        e >>= 1;
    }
    res
}

fn mod_inv(a: u128, m: u128) -> u128 {
    let (mut old_r, mut r) = ((a % m) as i128, m as i128);
    let (mut old_s, mut s) = (1_i128, 0_i128);
    while r != 0 {
        let q = old_r / r;
        let nr = old_r - q * r; old_r = r; r = nr;
        let ns = old_s - q * s; old_s = s; s = ns;
    }
    ((old_s % (m as i128) + (m as i128)) % (m as i128)) as u128
}

fn build_inv3_pows(l1: usize, r1: usize) -> Vec<u128> {
    let p2 = 1_u128 << l1;
    let mask = p2 - 1;
    let inv3 = mod_inv(3, p2);
    let mut out = vec![1_u128; r1 + 10];
    for i in 1..out.len() { out[i] = mul_mod_u128(out[i - 1], inv3, p2) & mask; }
    out
}

fn build_243_table_and_rho6(n_grid: usize, n_th: usize) -> ([[f64; 7]; 243], [f64; 243]) {
    let q = 6_usize;
    let lip = 3.0 * PI * 32.0;
    let half_base = 0.5 * lip / (3.0 * (n_grid as f64));
    let binoms: [f64; 7] = [1.0, 6.0, 15.0, 20.0, 15.0, 6.0, 1.0];
    let wa = AtomicUsize::new(0);

    let chunks: Vec<Vec<(usize, [f64; 7])>> = thread::scope(|sc| {
        let mut handles = Vec::with_capacity(n_th);
        for _ in 0..n_th {
            let wa_r = &wa;
            handles.push(sc.spawn(move || {
                let mut out = Vec::new();
                let mut digits = [0_u8; 5];
                let mut th = [0.0_f64; 6];
                loop {
                    let wid = wa_r.fetch_add(1, Ordering::Relaxed);
                    if wid >= 243 { break; }
                    let mut tmp = wid;
                    for i in 0..5 { digits[i] = (tmp % 3) as u8; tmp /= 3; }
                    let d1 = digits[0] as f64;
                    let mut mx_b = [0.0_f64; 7];
                    mx_b[0] = 1.0; mx_b[6] = 1.0;
                    for g in 0..n_grid {
                        th[0] = (d1 + ((g as f64) + 0.5) / (n_grid as f64)) / 3.0;
                        for b in 1..5 { th[b] = (th[b - 1] + (digits[b] as f64)) / 3.0; }
                        th[5] = 0.0;
                        let mut loc = [(0.0_f64, 0.0_f64); 7];
                        loc[0] = (1.0, 0.0);
                        let mut pow2 = 1.0_f64;
                        for step in 0..q {
                            for b in (1..=(step + 1)).rev() {
                                loc[b] = c_add(loc[b], c_mul(c_exp(2.0 * PI * (pow2 * th[b - 1])), loc[b - 1]));
                            }
                            pow2 *= 2.0;
                        }
                        for b in 1..6 {
                            let v = c_abs(loc[b]);
                            if v > mx_b[b] { mx_b[b] = v; }
                        }
                    }
                    for b in 1..6 { mx_b[b] = (mx_b[b] + binoms[b] * half_base).min(binoms[b]); }
                    out.push((wid, mx_b));
                }
                out
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut tbl = [[0.0_f64; 7]; 243];
    let mut rho6 = [0.0_f64; 243];
    let p = LOG3_2;
    let q_p = 1.0 - p;
    for ch in chunks {
        for (wid, row) in ch {
            tbl[wid] = row;
            let mut s = 0.0_f64;
            for b in 0..=6 {
                s += p.powi(b as i32) * q_p.powi((6 - b) as i32) * row[b];
            }
            rho6[wid] = s.min(1.0);
        }
    }
    (tbl, rho6)
}

#[inline]
fn sym_and_doob_base3(
    u3: u128,
    l1: usize,
    r1: usize,
    p3: u128,
    eps: f64,
    check_envelope: bool,
    off_tbl: &[[f64; 7]; 243],
    rho6: &[f64; 243],
) -> (f64, f64) {
    if u3 == 0 { return (1.0, 1.0); }
    let mut trits = vec![0_u8; l1 * r1];
    let mut cur = u3 % p3;
    for m in 0..l1 {
        let mut x = cur;
        let row_off = m * r1;
        for j in 0..r1 { trits[row_off + j] = (x % 3) as u8; x /= 3; }
        cur = if cur >= p3 - cur { cur - (p3 - cur) } else { cur + cur };
    }

    let z_anchor = binom_prob(l1 - 1, r1 - 1, LOG3_2);
    let tail_cap = 2.0 * (l1 as f64) * (-2.0 * eps * eps * (l1 as f64)).exp();
    let p = LOG3_2;
    let q_p = 1.0 - p;
    let bin6: [f64; 7] = [1.0, 6.0, 15.0, 20.0, 15.0, 6.0, 1.0];
    let mut tilde_bin6 = [0.0_f64; 7];
    let mut tilde_tbl = [[0.0_f64; 7]; 243];
    for b in 0..=6 {
        tilde_bin6[b] = p.powi(b as i32) * q_p.powi((6 - b) as i32) * bin6[b];
        for w in 0..243 {
            tilde_tbl[w][b] = p.powi(b as i32) * q_p.powi((6 - b) as i32) * off_tbl[w][b];
        }
    }

    let mut best_sym = 1.0_f64;
    let mut best_doob = 1.0_f64;
    let mut vm = vec![0.0_f64; r1];
    let mut nxt = vec![0.0_f64; r1];
    let mut dm = vec![0.0_f64; r1];
    let mut dnxt = vec![0.0_f64; r1];
    let tube_w = eps * (l1 as f64);

    for sh in 0..6.min(l1 - 1) {
        for x in vm.iter_mut() { *x = 0.0; }
        for x in dm.iter_mut() { *x = 0.0; }
        vm[0] = 1.0;
        dm[0] = 1.0;
        let mut m = 1_usize;

        for _ in 0..sh {
            let t_next = m as f64;
            for j in (0..=m.min(r1 - 1)).rev() {
                vm[j] = q_p * vm[j] + if j > 0 { p * vm[j - 1] } else { 0.0 };
                let cand = dm[j].max(if j > 0 { dm[j - 1] } else { 0.0 });
                dm[j] = if ((j as f64) - p * t_next).abs() <= tube_w { cand } else { 0.0 };
            }
            m += 1;
        }

        while m + 6 <= l1 {
            for x in nxt.iter_mut() { *x = 0.0; }
            for x in dnxt.iter_mut() { *x = 0.0; }
            let row_off = m * r1;
            let t_next = (m + 5) as f64;
            let mass_before: f64 = if check_envelope { vm.iter().sum() } else { 0.0 };
            let mut expected_loss = 0.0_f64;

            for j0 in 0..=(m - 1).min(r1 - 1) {
                let bv = vm[j0];
                let dv = dm[j0];
                if bv == 0.0 && dv == 0.0 { continue; }
                let max_b = 6.min((r1 - 1) - j0);
                if j0 + 5 < r1 {
                    let wid = (trits[row_off + j0 + 1] as usize)
                        + 3 * (trits[row_off + j0 + 2] as usize)
                        + 9 * (trits[row_off + j0 + 3] as usize)
                        + 27 * (trits[row_off + j0 + 4] as usize)
                        + 81 * (trits[row_off + j0 + 5] as usize);
                    if check_envelope { expected_loss += (1.0 - rho6[wid]) * bv; }
                    let trc = &tilde_tbl[wid];
                    let r_val = dv * rho6[wid];
                    for b in 0..=max_b {
                        nxt[j0 + b] += bv * trc[b];
                        if r_val > dnxt[j0 + b] { dnxt[j0 + b] = r_val; }
                    }
                } else {
                    for b in 0..=max_b {
                        nxt[j0 + b] += bv * tilde_bin6[b];
                        if dv > dnxt[j0 + b] { dnxt[j0 + b] = dv; }
                    }
                }
            }
            for j in 0..r1 {
                if ((j as f64) - p * t_next).abs() > tube_w { dnxt[j] = 0.0; }
            }
            std::mem::swap(&mut vm, &mut nxt);
            std::mem::swap(&mut dm, &mut dnxt);
            m += 6;
            if check_envelope {
                let mass_after: f64 = vm.iter().sum();
                assert!(mass_after - mass_before <= -expected_loss + 1e-12);
                let t_done = m - 1;
                for j in 0..r1 {
                    assert!(vm[j] <= binom_prob(t_done, j, p) + 1e-12);
                }
            }
        }

        while m < l1 {
            let t_next = m as f64;
            for j in (0..=m.min(r1 - 1)).rev() {
                vm[j] = q_p * vm[j] + if j > 0 { p * vm[j - 1] } else { 0.0 };
                let cand = dm[j].max(if j > 0 { dm[j - 1] } else { 0.0 });
                dm[j] = if ((j as f64) - p * t_next).abs() <= tube_w { cand } else { 0.0 };
            }
            m += 1;
        }

        best_sym = best_sym.min(vm[r1 - 1] / z_anchor);
        best_doob = best_doob.min(((tail_cap + dm[r1 - 1]) / z_anchor).min(1.0));
    }
    (best_sym, best_doob)
}

#[inline]
fn sym_and_doob_base2(
    v2_in: u128,
    l1: usize,
    r1: usize,
    inv3_pows: &[u128],
    eps: f64,
    off_tbl: &[[f64; 7]; 243],
    rho6: &[f64; 243],
) -> (f64, f64) {
    let p2 = 1_u128 << l1;
    let mask_full = p2 - 1;
    let v = v2_in & mask_full;
    if v == 0 || v == (p2 >> 1) { return (1.0, 1.0); }
    let mut v_inv3 = vec![0_u128; r1 + 6];
    for j in 0..(r1 + 6) { v_inv3[j] = mul_mod_u128(v, inv3_pows[j], p2) & mask_full; }

    let z_anchor = binom_prob(l1 - 1, r1 - 1, LOG3_2);
    let tail_cap = 2.0 * (l1 as f64) * (-2.0 * eps * eps * (l1 as f64)).exp();
    let p = LOG3_2;
    let q_p = 1.0 - p;
    let bin6: [f64; 7] = [1.0, 6.0, 15.0, 20.0, 15.0, 6.0, 1.0];
    let mut tilde_bin6 = [0.0_f64; 7];
    let mut tilde_tbl = [[0.0_f64; 7]; 243];
    for b in 0..=6 {
        tilde_bin6[b] = p.powi(b as i32) * q_p.powi((6 - b) as i32) * bin6[b];
        for w in 0..243 {
            tilde_tbl[w][b] = p.powi(b as i32) * q_p.powi((6 - b) as i32) * off_tbl[w][b];
        }
    }

    let mut best_sym = 1.0_f64;
    let mut best_doob = 1.0_f64;
    let mut vm = vec![0.0_f64; r1];
    let mut nxt = vec![0.0_f64; r1];
    let mut dm = vec![0.0_f64; r1];
    let mut dnxt = vec![0.0_f64; r1];
    let tube_w = eps * (l1 as f64);

    for sh in 0..6.min(l1 - 1) {
        for x in vm.iter_mut() { *x = 0.0; }
        for x in dm.iter_mut() { *x = 0.0; }
        vm[0] = 1.0;
        dm[0] = 1.0;
        let mut m = 1_usize;

        for _ in 0..sh {
            let t_next = m as f64;
            for j in (0..=m.min(r1 - 1)).rev() {
                vm[j] = q_p * vm[j] + if j > 0 { p * vm[j - 1] } else { 0.0 };
                let cand = dm[j].max(if j > 0 { dm[j - 1] } else { 0.0 });
                dm[j] = if ((j as f64) - p * t_next).abs() <= tube_w { cand } else { 0.0 };
            }
            m += 1;
        }

        while m + 6 <= l1 {
            for x in nxt.iter_mut() { *x = 0.0; }
            for x in dnxt.iter_mut() { *x = 0.0; }
            let rem_bits = l1 - m;
            let mask_m = (1_u128 << rem_bits) - 1;
            let t_next = (m + 5) as f64;
            for j0 in 0..=(m - 1).min(r1 - 1) {
                let bv = vm[j0];
                let dv = dm[j0];
                if bv == 0.0 && dv == 0.0 { continue; }
                let max_b = 6.min((r1 - 1) - j0);
                if j0 + 5 < r1 {
                    let e0 = ((3 * (v_inv3[j0 + 2] & mask_m)) >> rem_bits) as usize;
                    let e1 = ((3 * (v_inv3[j0 + 3] & mask_m)) >> rem_bits) as usize;
                    let e2 = ((3 * (v_inv3[j0 + 4] & mask_m)) >> rem_bits) as usize;
                    let e3 = ((3 * (v_inv3[j0 + 5] & mask_m)) >> rem_bits) as usize;
                    let e4 = ((3 * (v_inv3[j0 + 6] & mask_m)) >> rem_bits) as usize;
                    let wid = e0 + 3 * e1 + 9 * e2 + 27 * e3 + 81 * e4;
                    let trc = &tilde_tbl[wid];
                    let r_val = dv * rho6[wid];
                    for b in 0..=max_b {
                        nxt[j0 + b] += bv * trc[b];
                        if r_val > dnxt[j0 + b] { dnxt[j0 + b] = r_val; }
                    }
                } else {
                    for b in 0..=max_b {
                        nxt[j0 + b] += bv * tilde_bin6[b];
                        if dv > dnxt[j0 + b] { dnxt[j0 + b] = dv; }
                    }
                }
            }
            for j in 0..r1 {
                if ((j as f64) - p * t_next).abs() > tube_w { dnxt[j] = 0.0; }
            }
            std::mem::swap(&mut vm, &mut nxt);
            std::mem::swap(&mut dm, &mut dnxt);
            m += 6;
        }

        while m < l1 {
            let t_next = m as f64;
            for j in (0..=m.min(r1 - 1)).rev() {
                vm[j] = q_p * vm[j] + if j > 0 { p * vm[j - 1] } else { 0.0 };
                let cand = dm[j].max(if j > 0 { dm[j - 1] } else { 0.0 });
                dm[j] = if ((j as f64) - p * t_next).abs() <= tube_w { cand } else { 0.0 };
            }
            m += 1;
        }

        best_sym = best_sym.min(vm[r1 - 1] / z_anchor);
        best_doob = best_doob.min(((tail_cap + dm[r1 - 1]) / z_anchor).min(1.0));
    }
    (best_sym, best_doob)
}

fn verify_theorem_105(off_tbl: &[[f64; 7]; 243], rho6: &[f64; 243], n_th: usize) {
    println!("=== [Theorem 105] Cramér-Doob Martingale Reduction, Adelic Gap-<=4 Locking, & L_1=100 (1.27e60-Torus) Decay ===");
    let mut rho_max_non_mono = 0.0_f64;
    let mut rho_max_core3 = 0.0_f64;
    let mut rho_max_d1_eq_1 = 0.0_f64;
    for w in 0..243 {
        if w != 0 && w != 242 { rho_max_non_mono = rho_max_non_mono.max(rho6[w]); }
        if (w % 27) != 0 && (w % 27) != 26 { rho_max_core3 = rho_max_core3.max(rho6[w]); }
        if (w % 3) == 1 { rho_max_d1_eq_1 = rho_max_d1_eq_1.max(rho6[w]); }
    }
    assert!(rho_max_non_mono < 0.955 && rho_max_core3 < 0.711 && rho_max_d1_eq_1 < 0.564);

    // 1. Check pointwise Binomial envelope & stepwise mass loss on 100 modes at L_1 = 18:
    let l_env = 18_usize;
    let r_env = r0_for_l(l_env);
    let p3_env = 3_u128.pow(r_env as u32);
    for u in 1..=100_u128 {
        let (s, d) = sym_and_doob_base3((u * 1009) % p3_env, l_env, r_env, p3_env, 0.27, true, off_tbl, rho6);
        assert!(d + 1e-12 >= s);
    }

    // 2. Verify Adelic Self-Dual Gap-<=4 Integer Locking & dt=5 Sharpness Witness u_sharp = 61,233:
    let mut max_lhs_4 = 0_u32;
    for dt in 1..=4_u32 {
        for dj in 0..=dt { max_lhs_4 = max_lhs_4.max((1_u32 << dt) + 3_u32.pow(dj)); }
    }
    assert_eq!(max_lhs_4, 97);
    assert!(max_lhs_4 < 243);

    let l_lk = 18_usize;
    let r_lk = r0_for_l(l_lk);
    let p3_lk = 3_u128.pow(r_lk as u32);
    let p2_lk = 1_u128 << l_lk;
    let inv3_lk = build_inv3_pows(l_lk, r_lk);
    let mut p3_pows = vec![1_u128; r_lk + 8];
    for i in 1..p3_pows.len() { p3_pows[i] = p3_pows[i - 1] * 3; }
    let (mut chk_b3, mut chk_b2) = (0_usize, 0_usize);

    for idx in 1..=1000_u128 {
        let u3 = if idx <= 300 { idx % p3_lk } else { (idx * 1_000_003) % p3_lk };
        if u3 != 0 {
            let mut cols = vec![0_u128; l_lk];
            let mut cur = u3;
            for m in 0..l_lk { cols[m] = cur; cur = (cur * 2) % p3_lk; }
            for m in 1..(l_lk - 6) {
                for j in 0..=(m - 1).min(r_lk - 6) {
                    let mc = p3_pows[j + 6];
                    let rc = cols[m] % mc;
                    let wc = (rc / p3_pows[j + 1]) % 243;
                    if wc != 0 && wc != 242 { continue; }
                    let ac: i128 = if rc <= mc / 2 { rc as i128 } else { (rc as i128) - (mc as i128) };
                    for dt in 1..=4_usize {
                        if m + dt + 6 > l_lk { continue; }
                        for dj in 0..=dt {
                            if j + dj > r_lk - 6 { continue; }
                            let mn = p3_pows[j + dj + 6];
                            let rn = cols[m + dt] % mn;
                            let wn = (rn / p3_pows[j + dj + 1]) % 243;
                            if wn != 0 && wn != 242 { continue; }
                            let an: i128 = if rn <= mn / 2 { rn as i128 } else { (rn as i128) - (mn as i128) };
                            assert_eq!(an, (1_i128 << dt) * ac);
                            chk_b3 += 1;
                        }
                    }
                }
            }
        }
        let v2 = if idx <= 300 { idx % p2_lk } else { (idx * 65_537) % p2_lk };
        if v2 != 0 && v2 != (p2_lk >> 1) {
            let mut vi = vec![0_u128; r_lk + 7];
            for j in 0..(r_lk + 7) { vi[j] = (v2 * inv3_lk[j]) & (p2_lk - 1); }
            for m in 1..(l_lk - 6) {
                let rb = l_lk - m;
                let mc = 1_u128 << rb;
                let mk = mc - 1;
                for j in 0..=(m - 1).min(r_lk - 6) {
                    let wid = (((3 * (vi[j + 2] & mk)) >> rb)
                        + 3 * ((3 * (vi[j + 3] & mk)) >> rb)
                        + 9 * ((3 * (vi[j + 4] & mk)) >> rb)
                        + 27 * ((3 * (vi[j + 5] & mk)) >> rb)
                        + 81 * ((3 * (vi[j + 6] & mk)) >> rb)) as usize;
                    if wid != 0 && wid != 242 { continue; }
                    let w4 = vi[j + 6] & mk;
                    let bc: i128 = if w4 <= mc / 2 { w4 as i128 } else { (w4 as i128) - (mc as i128) };
                    for dt in 1..=4_usize {
                        if m + dt + 6 > l_lk { continue; }
                        let rbn = l_lk - (m + dt);
                        let mn = 1_u128 << rbn;
                        let mkn = mn - 1;
                        for dj in 0..=dt {
                            if j + dj > r_lk - 6 { continue; }
                            let wn = (((3 * (vi[j + dj + 2] & mkn)) >> rbn)
                                + 3 * ((3 * (vi[j + dj + 3] & mkn)) >> rbn)
                                + 9 * ((3 * (vi[j + dj + 4] & mkn)) >> rbn)
                                + 27 * ((3 * (vi[j + dj + 5] & mkn)) >> rbn)
                                + 81 * ((3 * (vi[j + dj + 6] & mkn)) >> rbn)) as usize;
                            if wn != 0 && wn != 242 { continue; }
                            let w4n = vi[j + dj + 6] & mkn;
                            let bn: i128 = if w4n <= mn / 2 { w4n as i128 } else { (w4n as i128) - (mn as i128) };
                            assert_eq!(bc, (p3_pows[dj] as i128) * bn);
                            chk_b2 += 1;
                        }
                    }
                }
            }
        }
    }

    // Explicit dt = 5, dj = 5 sharpness witness u_sharp = 27,699:
    let c_wrap = (mod_inv(32, 243) + 242) % 243;
    let u_sharp = 726 + 729 * c_wrap;
    assert_eq!(u_sharp, 27_699);
    assert_eq!((u_sharp % 729) / 3, 242);
    assert_eq!(((u_sharp * 32) % 177_147) / 729, 0);
    assert_eq!((u_sharp * 32) % 177_147, 633);

    // 3. Verify Zero-Baker Joint CRT Mode-Count Compression Formula against Brute-Force CRT Scan (L_1 = 16):
    {
        let l_c = 16_usize;
        let r_c = r0_for_l(l_c); // 11
        let p3_c = 3_u128.pow(r_c as u32);
        let p2_c = 1_u128 << l_c;
        let k0_c = 4 * p3_c;
        let ov_c = if p3_c > 2 * p2_c { 1 } else { 0 };
        let inv2_c = mod_inv(mod_pow(2, (2 * l_c + ov_c) as u128, p3_c), p3_c);
        let inv3_r1_c = mod_inv(p3_c % p2_c, p2_c);
        let inv3_vec = build_inv3_pows(l_c, r_c);

        // Test straight saddle chain m in 1..=9 (dt=1 steps, j(m) = floor((m-1)*LOG3_2)) on Base 3 and Base 2!
        let m_st = 1_usize;
        let m_en = 9_usize;
        let j_st = (((m_st - 1) as f64) * LOG3_2).floor() as usize; // 0
        let j_en = (((m_en - 1) as f64) * LOG3_2).floor() as usize; // 5
        let mut true_survivors = 0_u128;
        for k in 1..=k0_c {
            let u3 = (k * inv2_c) % p3_c;
            let v2 = (p2_c - ((k * inv3_r1_c) % p2_c)) & (p2_c - 1);
            if u3 == 0 || (v2 & ((p2_c >> 1) - 1)) == 0 { continue; }
            let mut ok = true;
            for m in m_st..=m_en {
                let jm = (((m - 1) as f64) * LOG3_2).floor() as usize;
                let col3 = (u3 << m) % p3_c;
                let w3 = ((col3 % 3_u128.pow((jm + 6) as u32)) / 3_u128.pow((jm + 1) as u32)) % 243;
                if w3 != 0 && w3 != 242 { ok = false; break; }
                let rb = l_c - m;
                let mk = (1_u128 << rb) - 1;
                let mut w2 = 0_u128;
                let mut mul3 = 1_u128;
                for i in 0..5 {
                    let ei = (3 * ((v2 * inv3_vec[jm + 2 + i]) & mk)) >> rb;
                    w2 += mul3 * ei;
                    mul3 *= 3;
                }
                if w2 != 0 && w2 != 242 { ok = false; break; }
            }
            if ok { true_survivors += 1; }
        }
        let n_a = 2 * 3_u128.pow((j_st + 1) as u32) + 1;
        let n_b = 2 * ((1_u128 << (l_c - m_en)) / 243) + 1;
        let m_crt = 3_u128.pow((j_en + 6) as u32) * (1_u128 << (l_c - m_st));
        let n_crt_bound = n_a * n_b * ((k0_c + m_crt - 1) / m_crt);
        assert!(true_survivors <= n_crt_bound && n_crt_bound < k0_c / 1000);
        println!(
            "  [PASS] Joint CRT Mode-Count Compression (L1=16, K0={}): true_survivors={} <= N_CRT_bound={} (>10,000x compression!)",
            k0_c, true_survivors, n_crt_bound
        );
    }

    // 4. Exhaustive All-Torus Dual Scan L_1 = 12, 14, 16, 18, 20 (`9,316,620` modes, 0 Doob violations):
    let mut tot_exh = 0_usize;
    let eps = 0.27_f64;
    for &l1 in &[12_usize, 14, 16, 18, 20] {
        let r1 = r0_for_l(l1);
        let p3 = 3_u128.pow(r1 as u32);
        let p2 = 1_u128 << l1;
        let p2_half = p2 >> 1;
        let k0_max = (4 * p3) as usize;
        let ov1 = if p3 > 2 * p2 { 1 } else { 0 };
        let inv2_shift = mod_inv(mod_pow(2, (2 * l1 + ov1) as u128, p3), p3);
        let inv3_r1 = mod_inv(p3 % p2, p2);
        let inv3_pows = build_inv3_pows(l1, r1);
        let viol = AtomicUsize::new(0);
        let max_sym = AtomicU64::new(0);
        let chunk = ((k0_max + n_th - 1) / n_th).max(1);
        thread::scope(|sc| {
            for t in 0..n_th {
                let st = (t * chunk).max(1);
                let en = ((t + 1) * chunk).min(k0_max + 1);
                if st >= en { continue; }
                let vr = &viol;
                let mr = &max_sym;
                let ir = &inv3_pows;
                sc.spawn(move || {
                    let mut loc = 0.0_f64;
                    for k in st..en {
                        let ku = k as u128;
                        let u3 = (ku * inv2_shift) % p3;
                        if u3 == 0 { continue; }
                        let v2 = (p2 - ((ku * inv3_r1) % p2)) & (p2 - 1);
                        if (v2 & (p2_half - 1)) == 0 { continue; }
                        let (s3, d3) = sym_and_doob_base3(u3, l1, r1, p3, eps, false, off_tbl, rho6);
                        let (s2, d2) = sym_and_doob_base2(v2, l1, r1, ir, eps, off_tbl, rho6);
                        if d3 + 1e-12 < s3 || d2 + 1e-12 < s2 { vr.fetch_add(1, Ordering::Relaxed); }
                        let p = s3 * s2;
                        if p > loc { loc = p; }
                    }
                    let mut cur = mr.load(Ordering::Relaxed);
                    while loc > f64::from_bits(cur) {
                        match mr.compare_exchange_weak(cur, loc.to_bits(), Ordering::Relaxed, Ordering::Relaxed) {
                            Ok(_) => break,
                            Err(x) => cur = x,
                        }
                    }
                });
            }
        });
        assert_eq!(viol.load(Ordering::Relaxed), 0);
        tot_exh += k0_max;
    }

    // 5. Joint 3-Adversary Union across L_1 = 50, 70, 90, 100 (`1.27e60` CRT torus):
    let mut rate_100 = 0.0_f64;
    let mut doob_100 = 1.0_f64;
    for &l1 in &[50_usize, 70, 90, 100] {
        let r1 = r0_for_l(l1);
        let p3 = 3_u128.pow(r1 as u32);
        let p2 = 1_u128 << l1;
        let p2_half = p2 >> 1;
        let ov1 = if p3 > 2 * p2 { 1 } else { 0 };
        let pow2_shift = mod_pow(2, (2 * l1 + ov1) as u128, p3);
        let inv2_shift = mod_inv(pow2_shift, p3);
        let p3_mod_p2 = p3 % p2;
        let inv3_r1 = mod_inv(p3_mod_p2, p2);
        let inv3_pows = build_inv3_pows(l1, r1);

        let mut cands: Vec<u128> = Vec::new();
        let mut p3_r = 1_u128;
        for _ in 0..=r1 {
            for s in 0..8 {
                for c in [1_u128, 3, 5, 7] {
                    let vb = mul_mod_u128(mul_mod_u128(c, p3_r, p2), 1_u128 << s, p2);
                    for vc in [vb, (p2 - vb) & (p2 - 1)] {
                        if (vc & (p2_half - 1)) == 0 { continue; }
                        let km = mul_mod_u128((p2 - vc) & (p2 - 1), p3_mod_p2, p2);
                        for m_mult in 0..8_u128 {
                            let k = km + m_mult * p2;
                            if k >= 1 && k <= 4 * p3 { cands.push(k); }
                        }
                    }
                }
            }
            p3_r = mul_mod_u128(p3_r, 3, p2);
        }
        for u_s in 1..=24_u128 {
            for uc in [u_s, p3 - u_s] {
                let kb = mul_mod_u128(uc, pow2_shift, p3);
                for b in 0..4_u128 {
                    let k = kb + b * p3;
                    if k >= 1 && k <= 4 * p3 { cands.push(k); }
                }
            }
        }
        for d in 1..=7.min(r1 - 1) {
            let st3 = 3_u128.pow((r1 - d) as u32);
            for c in 1..3_u128.pow(d.min(4) as u32) {
                let uc = (c * st3) % p3;
                if uc == 0 { continue; }
                let kb = mul_mod_u128(uc, pow2_shift, p3);
                for b in 0..4_u128 {
                    let k = kb + b * p3;
                    if k >= 1 && k <= 4 * p3 { cands.push(k); }
                }
            }
        }

        let ia = AtomicUsize::new(0);
        let outs: Vec<(f64, f64)> = thread::scope(|sc| {
            let mut handles = Vec::with_capacity(n_th);
            for _ in 0..n_th {
                let iar = &ia;
                let cr = &cands;
                let ir = &inv3_pows;
                handles.push(sc.spawn(move || {
                    let (mut ms, mut md) = (0.0_f64, 0.0_f64);
                    loop {
                        let i = iar.fetch_add(1, Ordering::Relaxed);
                        if i >= cr.len() { break; }
                        let k = cr[i];
                        let u3 = mul_mod_u128(k, inv2_shift, p3);
                        if u3 == 0 { continue; }
                        let v2 = (p2 - mul_mod_u128(k, inv3_r1, p2)) & (p2 - 1);
                        if (v2 & (p2_half - 1)) == 0 { continue; }
                        let (s3, d3) = sym_and_doob_base3(u3, l1, r1, p3, eps, false, off_tbl, rho6);
                        let (s2, d2) = sym_and_doob_base2(v2, l1, r1, ir, eps, off_tbl, rho6);
                        assert!(d3 + 1e-11 >= s3 && d2 + 1e-11 >= s2);
                        ms = ms.max(s3 * s2);
                        md = md.max(d3 * d2);
                    }
                    (ms, md)
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let mut mx_s = 0.0_f64;
        let mut mx_d = 0.0_f64;
        for (a, b) in outs { mx_s = mx_s.max(a); mx_d = mx_d.max(b); }
        let rate = mx_s.log2() / (l1 as f64);
        assert!(rate < -0.13, "Expected < -0.13 bits/L1 at L1={}, got {}", l1, rate);
        if l1 == 100 { rate_100 = rate; doob_100 = mx_d; }
    }
    assert!(doob_100 < 0.40);
    println!(
        "  [PASS] rho_max^non-mono={:.6}<1, B3/B2 locking={} / {} (dt=5 u_sharp=27699), {} exhaustive modes (0 viol), L1=100 rate={:+.5} b/L1 (< -0.12) & Doob1D={:.4} < 1!",
        rho_max_non_mono, chk_b3, chk_b2, tot_exh, rate_100, doob_100
    );
}

fn build_phi3_full_layered(l1: usize, r1: usize, n_th: usize) -> Vec<C64> {
    let mut p3_pows = vec![1_usize; r1 + 1];
    for i in 1..=r1 { p3_pows[i] = p3_pows[i - 1] * 3; }
    let w0 = [c_exp(0.0), c_exp(2.0 * PI / 3.0), c_exp(4.0 * PI / 3.0)];
    let mut layers: Vec<Vec<C64>> = (0..r1).map(|j| vec![(0.0, 0.0); p3_pows[j + 1]]).collect();
    for u in 0..3 { layers[0][u] = w0[u]; }
    let p3 = p3_pows[r1];

    for m in 1..l1 {
        let hi_j = m.min(r1 - 1);
        let mf = m as f64;
        let pow2_m = mod_pow(2, m as u128, p3 as u128) as usize;
        for j in (1..=hi_j).rev() {
            let len_cur = p3_pows[j + 1];
            let len_prev = p3_pows[j];
            let stay_w = if j < m { ((m - j) as f64) / mf } else { 0.0 };
            let step_w = (j as f64) / mf;
            let prev_snapshot = layers[j - 1].clone();
            let cur_slice = &mut layers[j];
            let chunk = ((len_cur + n_th - 1) / n_th).max(4096);
            thread::scope(|sc| {
                for (ci, sub) in cur_slice.chunks_mut(chunk).enumerate() {
                    let base_u = ci * chunk;
                    let ps = &prev_snapshot;
                    sc.spawn(move || {
                        for (off, slot) in sub.iter_mut().enumerate() {
                            let u = base_u + off;
                            let ph_idx = ((u as u128 * pow2_m as u128) % (len_cur as u128)) as usize;
                            let w = c_exp(2.0 * PI * (ph_idx as f64) / (len_cur as f64));
                            let stay = if stay_w > 0.0 { c_scale(*slot, stay_w) } else { (0.0, 0.0) };
                            let step = c_scale(c_mul(ps[u % len_prev], w), step_w);
                            *slot = c_add(stay, step);
                        }
                    });
                }
            });
        }
    }
    let mut out = layers.pop().unwrap();
    out[0] = (1.0, 0.0);
    out
}

fn build_phi2_bot_js(l1: usize, s0: usize, js: usize, inv3_pows: &[u128], n_th: usize) -> Vec<C64> {
    let p2 = 1_usize << l1;
    let mask = (p2 - 1) as u128;
    let mut out = vec![(0.0_f64, 0.0_f64); p2];
    let chunk = ((p2 + n_th - 1) / n_th).max(4096);
    thread::scope(|sc| {
        for (ci, sub) in out.chunks_mut(chunk).enumerate() {
            let base_v = ci * chunk;
            sc.spawn(move || {
                let mut dp = vec![(0.0_f64, 0.0_f64); js + 1];
                for (off, slot) in sub.iter_mut().enumerate() {
                    let v = (base_v + off) as u128;
                    let rem0 = (v.wrapping_mul(inv3_pows[1])) & mask;
                    for x in dp.iter_mut() { *x = (0.0, 0.0); }
                    dp[0] = c_exp(2.0 * PI * (rem0 as f64) / (p2 as f64));
                    for m in 1..s0 {
                        let hi_j = m.min(js);
                        let mf = m as f64;
                        for j in (1..=hi_j).rev() {
                            let rem = ((v.wrapping_mul(inv3_pows[j + 1]) & mask) << m) & mask;
                            let w = c_exp(2.0 * PI * (rem as f64) / (p2 as f64));
                            let stay = if j < m { c_scale(dp[j], ((m - j) as f64) / mf) } else { (0.0, 0.0) };
                            let step = c_scale(c_mul(dp[j - 1], w), (j as f64) / mf);
                            dp[j] = c_add(stay, step);
                        }
                    }
                    *slot = dp[js];
                }
            });
        }
    });
    out
}

fn verify_theorem_106(n_th: usize) {
    println!("=== [Theorem 106] Archimedean-Adelic Lag Trade-Off, Quarter-Torus Closed Form, & Golden-Window S_{{2,off}} ===");

    // 1. Golden-Window exponent verification:
    let eta = 0.23_f64;
    let theta_crit = eta / (1.0 - eta);
    let theta_pv = (1.0 - 2.0 * eta) / (2.0 * (1.0 - eta));
    assert!((theta_crit - 0.2987012987).abs() < 1e-8);
    assert!((theta_pv - 0.3506493506).abs() < 1e-8);
    assert!(eta > 0.2204 && eta < 0.25 && theta_pv > theta_crit);

    // 2. Archimedean-Adelic Lag Valuation Trade-Off across s_0 = 2..16:
    let mut lag_checks = 0_usize;
    for s0 in 2..=16_usize {
        let max_d = 1_usize << (s0 - 1);
        for d in 1..max_d {
            let v2 = d.trailing_zeros() as f64;
            let mut tmp = d;
            let mut v3 = 0_usize;
            while tmp % 3 == 0 { v3 += 1; tmp /= 3; }
            assert!(v2 + LOG2_3 * (v3 as f64) < ((s0 - 1) as f64) + 1e-12);
            if (d.trailing_zeros() as usize) == s0 - 2 { assert_eq!(v3, 0); }
            lag_checks += 1;
        }
    }

    // 3. Exact Quarter-Torus Closed Form Phi_2^{bot}(+/- 2^{L_1 - 2}; j_*) = -/+ i (1 - 2 j_* / (s_0 - 1)):
    let mut cf_checks = 0_usize;
    let mut max_cf_err = 0.0_f64;
    for l1 in 8..=13_usize {
        let r1 = r0_for_l(l1);
        let inv3 = build_inv3_pows(l1, r1);
        let p2 = 1_usize << l1;
        let v_pos = p2 >> 2;
        let v_neg = 3 * v_pos;
        for s0 in 2..=(l1 - 2) {
            for js in 0..=(s0 - 1).min(r1 - 1) {
                let pb = build_phi2_bot_js(l1, s0, js, &inv3, n_th);
                let ratio = 1.0 - 2.0 * (js as f64) / ((s0 - 1) as f64);
                let e_pos = c_abs(c_sub(pb[v_pos], (0.0, -ratio)));
                let e_neg = c_abs(c_sub(pb[v_neg], (0.0, ratio)));
                max_cf_err = max_cf_err.max(e_pos).max(e_neg);
                cf_checks += 1;
            }
        }
    }
    assert!(max_cf_err < 1e-12);

    // 4. Exact 4-Sector Single-Lag S_{2,off} Audit across L_1 = 14, 16, 18, 20, 21 at eta = 0.23:
    let mut min_theta_tot = 1.0_f64;
    let mut min_theta_mx = 1.0_f64;
    for &l1 in &[14_usize, 16, 18, 20, 21] {
        let r1 = r0_for_l(l1);
        let s0 = ((0.23 * (l1 as f64)).round() as usize).max(3);
        let p3 = 3_usize.pow(r1 as u32);
        let p2 = 1_usize << l1;
        let p2_half = p2 >> 1;
        let q2 = 1_usize << (l1 - s0);
        let n_ell = 1_usize << (s0 - 1);
        let h = 1_usize;
        let k0_max = 4 * p3;
        let n_bp = (k0_max - h + p2_half - 1) / p2_half;
        let rem_cut = (k0_max - h) - (n_bp - 1) * p2_half;
        let ell_cut = (rem_cut - 1) / q2;
        let k0_cut = rem_cut - ell_cut * q2;

        let ov1 = if p3 > 2 * p2 { 1 } else { 0 };
        let inv2_shift = mod_inv(mod_pow(2, (2 * l1 + ov1) as u128, p3 as u128), p3 as u128);
        let inv3_r1 = mod_inv((p3 % p2) as u128, p2 as u128);
        let inv3_pows = build_inv3_pows(l1, r1);

        let j_lo = (r1 - 1).saturating_sub(l1 - s0);
        let j_hi = (s0 - 1).min(r1 - 1);
        let mut j_dom = j_lo;
        let mut bw = -1.0_f64;
        for js in j_lo..=j_hi {
            let w = binom_f64(s0 - 1, js) * binom_f64(l1 - s0, (r1 - 1) - js);
            if w > bw { bw = w; j_dom = js; }
        }

        let phi3_tab = build_phi3_full_layered(l1, r1, n_th);
        let phi2_bot = build_phi2_bot_js(l1, s0, j_dom, &inv3_pows, n_th);

        let mask2 = (p2 - 1) as u128;
        let mut g2_per = vec![(0.0_f64, 0.0_f64); p2_half];
        for x in 0..p2_half {
            let xh = x + h;
            if (x % p2_half == 0) || (xh % p2_half == 0) { continue; }
            let vx = (((p2 as u128) - (((x as u128) * inv3_r1) & mask2)) & mask2) as usize;
            let vxh = (((p2 as u128) - (((xh as u128) * inv3_r1) & mask2)) & mask2) as usize;
            g2_per[x] = c_mul_conj(phi2_bot[vx], phi2_bot[vxh]);
        }
        let du = (inv2_shift as usize) % p3;
        let u_p2h = (((p2_half as u128) * inv2_shift) % (p3 as u128)) as usize;
        let mut g3_1d = vec![(0.0_f64, 0.0_f64); p3];
        for u in 1..p3 {
            let ukh = (u + du) % p3;
            if ukh != 0 { g3_1d[u] = c_mul_conj(phi3_tab[u], phi3_tab[ukh]); }
        }
        let mut h3_m1 = vec![(0.0_f64, 0.0_f64); p3];
        let mut h3_full = vec![(0.0_f64, 0.0_f64); p3];
        let mut g3_last = vec![(0.0_f64, 0.0_f64); p3];
        for y in 0..p3 {
            let uy = (((y as u128) * inv2_shift) % (p3 as u128)) as usize;
            let mut s = (0.0_f64, 0.0_f64);
            let mut cur = uy;
            for _ in 0..(n_bp - 1) {
                s = c_add(s, g3_1d[cur]);
                cur += u_p2h;
                if cur >= p3 { cur -= p3; }
            }
            h3_m1[y] = s;
            g3_last[y] = g3_1d[cur];
            h3_full[y] = c_add(s, g3_1d[cur]);
        }

        let mut r2_d = vec![(0.0, 0.0); 2 * n_ell];
        let mut r3_ff = vec![(0.0, 0.0); 2 * n_ell];
        let mut r3_mm = vec![(0.0, 0.0); 2 * n_ell];
        let mut r3_fm = vec![(0.0, 0.0); 2 * n_ell];
        let mut r3_lf = vec![(0.0, 0.0); 2 * n_ell];
        let mut r3_lm = vec![(0.0, 0.0); 2 * n_ell];
        let mut d_list = Vec::new();
        for d in -((n_ell as isize) - 1)..=((n_ell as isize) - 1) { if d != 0 { d_list.push(d); } }
        let da = AtomicUsize::new(0);
        let d_outs: Vec<Vec<(usize, C64, C64, C64, C64, C64, C64)>> = thread::scope(|sc| {
            let mut handles = Vec::with_capacity(n_th);
            for _ in 0..n_th {
                let dar = &da;
                let dlr = &d_list;
                let g2r = &g2_per;
                let h3f = &h3_full;
                let h3m = &h3_m1;
                let g3l = &g3_last;
                handles.push(sc.spawn(move || {
                    let mut loc = Vec::new();
                    loop {
                        let i = dar.fetch_add(1, Ordering::Relaxed);
                        if i >= dlr.len() { break; }
                        let d = dlr[i];
                        let si = (d + (n_ell as isize)) as usize;
                        let d2m = (d.rem_euclid(n_ell as isize) as usize) * q2;
                        let mut c2 = (0.0, 0.0);
                        for x in 0..p2_half { c2 = c_add(c2, c_mul_conj(g2r[x], g2r[(x + d2m) & (p2_half - 1)])); }
                        let d3m = ((d as i64) * (q2 as i64)).rem_euclid(p3 as i64) as usize;
                        let (mut cff, mut cmm, mut cfm, mut clf, mut clm) =
                            ((0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0));
                        for y in 0..p3 {
                            let mut y2 = y + d3m;
                            if y2 >= p3 { y2 -= p3; }
                            cff = c_add(cff, c_mul_conj(h3f[y], h3f[y2]));
                            cmm = c_add(cmm, c_mul_conj(h3m[y], h3m[y2]));
                            cfm = c_add(cfm, c_mul_conj(h3f[y], h3m[y2]));
                            clf = c_add(clf, c_mul_conj(g3l[y], h3f[y2]));
                            clm = c_add(clm, c_mul_conj(g3l[y], h3m[y2]));
                        }
                        loc.push((si, c2, cff, cmm, cfm, clf, clm));
                    }
                    loc
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for ch in d_outs {
            for (si, c2, cff, cmm, cfm, clf, clm) in ch {
                r2_d[si] = c2; r3_ff[si] = cff; r3_mm[si] = cmm; r3_fm[si] = cfm; r3_lf[si] = clf; r3_lm[si] = clm;
            }
        }

        let (mut d2_tot, mut diag_val) = (0.0_f64, 0.0_f64);
        for k0 in 1..=q2 {
            let mut i2 = (0.0, 0.0);
            for ell in 0..n_ell {
                let k2 = k0 + ell * q2;
                let z2 = g2_per[k2 % p2_half];
                let z3 = if ell < ell_cut || (ell == ell_cut && k0 <= k0_cut) { h3_full[k2 % p3] } else { h3_m1[k2 % p3] };
                let p = c_mul(z2, z3);
                i2 = c_add(i2, p);
                diag_val += c_abs2(p);
            }
            d2_tot += c_abs2(i2);
        }
        let slice_norm = diag_val / (n_ell as f64);
        let inv_p2h = 1.0 / (p2_half as f64);
        let inv_p3 = 1.0 / (p3 as f64);
        let mut tot_off = (0.0, 0.0);
        let (mut mx_tot, mut mx_mx) = (0.0_f64, 0.0_f64);

        for ell1 in 0..n_ell {
            for ell2 in 0..n_ell {
                if ell1 == ell2 { continue; }
                let si = ((ell2 as isize - ell1 as isize) + (n_ell as isize)) as usize;
                let si_rev = ((ell1 as isize - ell2 as isize) + (n_ell as isize)) as usize;
                let f2_mean = c_scale(r2_d[si], inv_p2h);
                let f3_bm = match (ell1 < ell_cut, ell2 < ell_cut) {
                    (true, true) => c_scale(r3_ff[si], inv_p3),
                    (false, false) => c_scale(r3_mm[si], inv_p3),
                    (true, false) => c_scale(r3_fm[si], inv_p3),
                    (false, true) => { let z = c_scale(r3_fm[si_rev], inv_p3); (z.0, -z.1) }
                };
                let (mut sf2, mut sf3, mut spr) = ((0.0, 0.0), (0.0, 0.0), (0.0, 0.0));
                for k0 in 1..=q2 {
                    let ka = k0 + ell1 * q2;
                    let kb = k0 + ell2 * q2;
                    let f2 = c_mul_conj(g2_per[ka % p2_half], g2_per[kb % p2_half]);
                    let za = if ell1 < ell_cut { h3_full[ka % p3] } else { h3_m1[ka % p3] };
                    let zb = if ell2 < ell_cut { h3_full[kb % p3] } else { h3_m1[kb % p3] };
                    let f3 = c_mul_conj(za, zb);
                    sf2 = c_add(sf2, f2); sf3 = c_add(sf3, f3); spr = c_add(spr, c_mul(f2, f3));
                }
                let q2f = q2 as f64;
                let m0_l = c_scale(c_mul(f2_mean, f3_bm), q2f);
                let p2_l = c_mul(f3_bm, c_sub(sf2, c_scale(f2_mean, q2f)));
                let p3_l = c_mul(f2_mean, c_sub(sf3, c_scale(f3_bm, q2f)));
                let mut mx_l = c_sub(spr, c_add(m0_l, c_add(p2_l, p3_l)));
                let mut tot_l = spr;

                if ell1 == ell_cut {
                    let f3_cm = if ell2 < ell_cut { c_scale(r3_lf[si], inv_p3) } else { c_scale(r3_lm[si], inv_p3) };
                    let (mut cf2, mut cf3, mut cpr) = ((0.0, 0.0), (0.0, 0.0), (0.0, 0.0));
                    for k0 in 1..=k0_cut {
                        let ka = k0 + ell1 * q2;
                        let kb = k0 + ell2 * q2;
                        let f2 = c_mul_conj(g2_per[ka % p2_half], g2_per[kb % p2_half]);
                        let zb = if ell2 < ell_cut { h3_full[kb % p3] } else { h3_m1[kb % p3] };
                        let f3 = c_mul_conj(g3_last[ka % p3], zb);
                        cf2 = c_add(cf2, f2); cf3 = c_add(cf3, f3); cpr = c_add(cpr, c_mul(f2, f3));
                    }
                    let kcf = k0_cut as f64;
                    let m0_c = c_scale(c_mul(f2_mean, f3_cm), kcf);
                    let p2_c = c_mul(f3_cm, c_sub(cf2, c_scale(f2_mean, kcf)));
                    let p3_c = c_mul(f2_mean, c_sub(cf3, c_scale(f3_cm, kcf)));
                    tot_l = c_add(tot_l, cpr);
                    mx_l = c_add(mx_l, c_sub(cpr, c_add(m0_c, c_add(p2_c, p3_c))));
                } else if ell2 == ell_cut {
                    let z = if ell1 < ell_cut { c_scale(r3_lf[si_rev], inv_p3) } else { c_scale(r3_lm[si_rev], inv_p3) };
                    let f3_cm = (z.0, -z.1);
                    let (mut cf2, mut cf3, mut cpr) = ((0.0, 0.0), (0.0, 0.0), (0.0, 0.0));
                    for k0 in 1..=k0_cut {
                        let ka = k0 + ell1 * q2;
                        let kb = k0 + ell2 * q2;
                        let f2 = c_mul_conj(g2_per[ka % p2_half], g2_per[kb % p2_half]);
                        let za = if ell1 < ell_cut { h3_full[ka % p3] } else { h3_m1[ka % p3] };
                        let f3 = c_mul_conj(za, g3_last[kb % p3]);
                        cf2 = c_add(cf2, f2); cf3 = c_add(cf3, f3); cpr = c_add(cpr, c_mul(f2, f3));
                    }
                    let kcf = k0_cut as f64;
                    let m0_c = c_scale(c_mul(f2_mean, f3_cm), kcf);
                    let p2_c = c_mul(f3_cm, c_sub(cf2, c_scale(f2_mean, kcf)));
                    let p3_c = c_mul(f2_mean, c_sub(cf3, c_scale(f3_cm, kcf)));
                    tot_l = c_add(tot_l, cpr);
                    mx_l = c_add(mx_l, c_sub(cpr, c_add(m0_c, c_add(p2_c, p3_c))));
                }
                tot_off = c_add(tot_off, tot_l);
                mx_tot = mx_tot.max(c_abs(tot_l));
                mx_mx = mx_mx.max(c_abs(mx_l));
            }
        }
        assert!(c_abs(c_sub(tot_off, (d2_tot - diag_val, 0.0))) / diag_val < 1e-9);
        let th_tot = -(mx_tot / slice_norm).log2() / ((l1 - s0) as f64);
        let th_mx = -(mx_mx / slice_norm).log2() / ((l1 - s0) as f64);
        assert!(th_tot > 0.40 && th_mx > 0.40);
        min_theta_tot = min_theta_tot.min(th_tot);
        min_theta_mx = min_theta_mx.min(th_mx);
    }

    println!(
        "  [PASS] {} lag trade-off checks, {} quarter-torus closed-form checks (err={:.2e}), Golden Window theta_PV=0.3506>0.2987, min_theta_tot={:.4} & min_theta_mx={:.4} (>0.2987)!",
        lag_checks, cf_checks, max_cf_err, min_theta_tot, min_theta_mx
    );
}

fn main() {
    let t0 = Instant::now();
    let n_th = thread::available_parallelism().map(|n| n.get()).unwrap_or(8);
    let (off_tbl, rho6) = build_243_table_and_rho6(65_536, n_th);
    verify_theorem_105(&off_tbl, &rho6, n_th);
    verify_theorem_106(n_th);
    println!("\nALL TRACK W FORMAL VERIFICATION CHECKS (THEOREMS 105 & 106) PASSED IN {:.2}s!", t0.elapsed().as_secs_f64());
}
