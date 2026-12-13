// Track U1: Multi-Threaded Cross-Radix Torus O(L^2) DP Spectrum & Weyl-Slit Census (L = 8..22)
// Compile: /Users/epagogellc/.rustup/toolchains/nightly-2026-11-30-aarch64-apple-darwin/bin/rustc -O trackU1_torus_dp_spectrum.rs

#![allow(dead_code)]

use std::f64::consts::PI;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::Instant;

#[derive(Clone, Copy, Debug, Default)]
struct C64 {
    re: f64,
    im: f64,
}

impl C64 {
    #[inline(always)]
    fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }
    #[inline(always)]
    fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }
    #[inline(always)]
    fn neg(self) -> Self {
        Self {
            re: -self.re,
            im: -self.im,
        }
    }
    #[inline(always)]
    fn mul(self, o: Self) -> Self {
        Self {
            re: self.re * o.re - self.im * o.im,
            im: self.re * o.im + self.im * o.re,
        }
    }
    #[inline(always)]
    fn abs2(self) -> f64 {
        self.re * self.re + self.im * self.im
    }
    #[inline(always)]
    fn abs(self) -> f64 {
        self.abs2().sqrt()
    }
}

fn mod_pow(mut base: u128, mut exp: u128, m: u128) -> u128 {
    let mut res = 1u128 % m;
    base %= m;
    while exp > 0 {
        if (exp & 1) == 1 {
            res = (res * base) % m;
        }
        base = (base * base) % m;
        exp >>= 1;
    }
    res
}

fn mod_inv(a: u128, m: u128) -> u128 {
    let (mut t, mut new_t) = (0i128, 1i128);
    let (mut r, mut new_r) = (m as i128, (a % m) as i128);
    while new_r != 0 {
        let q = r / new_r;
        let tmp_t = t - q * new_t;
        t = new_t;
        new_t = tmp_t;
        let tmp_r = r - q * new_r;
        r = new_r;
        new_r = tmp_r;
    }
    assert_eq!(r, 1, "mod_inv: not coprime");
    if t < 0 {
        t += m as i128;
    }
    t as u128
}

fn binom_f64(n: usize, k: usize) -> f64 {
    if k > n {
        return 0.0;
    }
    let k = k.min(n - k);
    let mut res = 1.0f64;
    for i in 1..=k {
        res *= (n + 1 - i) as f64 / (i as f64);
    }
    res
}

fn v3_u64(mut x: u64) -> usize {
    if x == 0 {
        return 999;
    }
    let mut c = 0usize;
    while x % 3 == 0 {
        x /= 3;
        c += 1;
    }
    c
}

fn ceil_log3_2(l: usize) -> usize {
    let target = 1u128 << l;
    let mut r = 1usize;
    let mut p3 = 3u128;
    while p3 <= target {
        p3 *= 3;
        r += 1;
    }
    r
}

fn slit_bounds(r1: usize, ov1: usize, l1: usize) -> (u64, u64) {
    let mut p3 = 1u128;
    for _ in 0..r1 {
        p3 *= 3;
    }
    let lo1 = 1u128 << (l1 - 1);
    let lo2 = (p3 >> (1 + ov1)) + 1;
    let lo = lo1.max(lo2);

    let hi1 = (1u128 << l1) - 1;
    let hi2 = (p3 - 1) >> ov1;
    let hi = hi1.min(hi2);
    if lo > hi {
        (1, 0)
    } else {
        (lo as u64, hi as u64)
    }
}

fn slit_odd_ap(lo: u64, hi: u64) -> (u64, u64, u64) {
    if lo > hi {
        return (1, 0, 0);
    }
    let lo_odd = if (lo & 1) == 1 { lo } else { lo + 1 };
    let hi_odd = if (hi & 1) == 1 { hi } else { hi - 1 };
    if lo_odd > hi_odd {
        (1, 0, 0)
    } else {
        (lo_odd, hi_odd, ((hi_odd - lo_odd) >> 1) + 1)
    }
}

#[inline(always)]
fn eval_phi3_with_table(l0: usize, r1: usize, u3: u64, p3: u64, pow3_top: u64, coeff3: &[u64], unit3: &[C64]) -> C64 {
    if u3 == 0 {
        return C64::new(1.0, 0.0);
    }
    let mut dp = [C64::default(); 32];
    dp[0] = unit3[((u3 % 3) * pow3_top) as usize];
    for m in 1..l0 {
        let j_max = m.min(r1 - 1);
        let rem_steps = l0 - 1 - m;
        let j_min = if r1 - 1 > rem_steps {
            (r1 - 1 - rem_steps).max(1)
        } else {
            1
        };
        let inv_m = 1.0 / (m as f64);
        let row = &coeff3[m * r1..m * r1 + r1];
        for j in (j_min..=j_max).rev() {
            let idx = ((u3 * row[j]) % p3) as usize;
            let phase = unit3[idx];
            let a = ((m - j) as f64) * inv_m;
            let b = (j as f64) * inv_m;
            let prev = dp[j - 1].mul(phase);
            dp[j] = C64::new(a * dp[j].re + b * prev.re, a * dp[j].im + b * prev.im);
        }
    }
    dp[r1 - 1]
}

#[inline(always)]
fn eval_phi2_with_table(l1: usize, r2: usize, u2: u64, mask2: u64, pow3_mod2: &[u64], unit2: &[C64]) -> C64 {
    let half = (mask2 + 1) >> 1;
    if u2 == 0 {
        return C64::new(1.0, 0.0);
    }
    if u2 == half {
        return C64::new(-1.0, 0.0);
    }
    let mut dp = [C64::default(); 32];
    dp[0] = unit2[(u2.wrapping_mul(pow3_mod2[0]) & mask2) as usize];
    for m in 1..l1 {
        let j_max = m.min(r2 - 1);
        let rem_steps = l1 - 1 - m;
        let j_min = if r2 - 1 > rem_steps {
            (r2 - 1 - rem_steps).max(1)
        } else {
            1
        };
        let inv_m = 1.0 / (m as f64);
        for j in (j_min..=j_max).rev() {
            let idx = ((u2.wrapping_mul(pow3_mod2[j]) << m) & mask2) as usize;
            let phase = unit2[idx];
            let a = ((m - j) as f64) * inv_m;
            let b = (j as f64) * inv_m;
            let prev = dp[j - 1].mul(phase);
            dp[j] = C64::new(a * dp[j].re + b * prev.re, a * dp[j].im + b * prev.im);
        }
    }
    dp[r2 - 1]
}

fn enumerate_h2_bitset(
    pos: usize,
    l1: usize,
    chosen: usize,
    need: usize,
    acc_ch2: u64,
    pow3_mod2: &[u64],
    neg_inv3_w2: u64,
    mask2: u64,
    bitset: &mut [u64],
    lo: u64,
    hi: u64,
    out_slit_count: &mut u64,
) {
    if chosen == need {
        let c = acc_ch2.wrapping_mul(neg_inv3_w2) & mask2;
        let odd_idx = (c >> 1) as usize;
        bitset[odd_idx >> 6] |= 1u64 << (odd_idx & 63);
        if lo <= hi && c >= lo && c <= hi {
            *out_slit_count += 1;
        }
        return;
    }
    let max_pos = l1 - (need - chosen);
    let weight = pow3_mod2[chosen + 1];
    for s in pos..=max_pos {
        let next_acc = acc_ch2.wrapping_add(weight << s) & mask2;
        enumerate_h2_bitset(
            s + 1,
            l1,
            chosen + 1,
            need,
            next_acc,
            pow3_mod2,
            neg_inv3_w2,
            mask2,
            bitset,
            lo,
            hi,
            out_slit_count,
        );
    }
}

fn enumerate_h1_counts(
    pos: usize,
    l0: usize,
    chosen: usize,
    need: usize,
    acc_ch1_mod_p3: u64,
    pow3_1: &[u64],
    p3: u64,
    inv2_w1: u64,
    lo: u64,
    hi: u64,
    p2_mask: u64,
    h2_bitset: &[u64],
    n1_in: &mut u64,
    n2_exact: &mut u64,
) {
    if chosen == need {
        if lo <= hi {
            let r = (acc_ch1_mod_p3 * inv2_w1) % p3;
            let rem = lo % p3;
            let delta = if r >= rem { r - rem } else { p3 + r - rem };
            let mut n = lo + delta;
            while n <= hi {
                if (n & 1) == 1 {
                    *n1_in += 1;
                    let c = n & p2_mask;
                    let odd_idx = (c >> 1) as usize;
                    if ((h2_bitset[odd_idx >> 6] >> (odd_idx & 63)) & 1) == 1 {
                        *n2_exact += 1;
                    }
                }
                n += p3;
            }
        }
        return;
    }
    let max_pos = l0 - (need - chosen);
    let weight = pow3_1[chosen + 1];
    for s in pos..=max_pos {
        let term = (weight * ((1u64 << s) % p3)) % p3;
        let mut next_acc = acc_ch1_mod_p3 + term;
        if next_acc >= p3 {
            next_acc -= p3;
        }
        enumerate_h1_counts(
            s + 1,
            l0,
            chosen + 1,
            need,
            next_acc,
            pow3_1,
            p3,
            inv2_w1,
            lo,
            hi,
            p2_mask,
            h2_bitset,
            n1_in,
            n2_exact,
        );
    }
}

#[derive(Clone, Copy, Debug)]
struct WorstMode {
    prod: f64,
    k: u64,
    phi3_abs: f64,
    phi2_abs: f64,
    u3: u64,
    u2: u64,
    s_depth: usize,
    r_depth: usize,
}

impl Default for WorstMode {
    fn default() -> Self {
        Self {
            prod: -1.0,
            k: 0,
            phi3_abs: 0.0,
            phi2_abs: 0.0,
            u3: 0,
            u2: 0,
            s_depth: 0,
            r_depth: 0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct ChunkStats {
    worst_8p3: WorstMode,
    worst_16p3: WorstMode,
    worst_weighted_16p3: WorstMode,
    signed_mixed_8p3: f64,
    unsigned_mixed_8p3: f64,
    signed_mixed_16p3: f64,
    unsigned_mixed_16p3: f64,
    signed_3adic_16p3: f64,
    unsigned_3adic_16p3: f64,
    signed_2adic_16p3: f64,
    unsigned_2adic_16p3: f64,
}

impl ChunkStats {
    fn merge(&mut self, o: &Self) {
        if o.worst_8p3.prod > self.worst_8p3.prod
            || (o.worst_8p3.prod == self.worst_8p3.prod && o.worst_8p3.k < self.worst_8p3.k)
        {
            self.worst_8p3 = o.worst_8p3;
        }
        if o.worst_16p3.prod > self.worst_16p3.prod
            || (o.worst_16p3.prod == self.worst_16p3.prod && o.worst_16p3.k < self.worst_16p3.k)
        {
            self.worst_16p3 = o.worst_16p3;
        }
        if o.worst_weighted_16p3.prod > self.worst_weighted_16p3.prod {
            self.worst_weighted_16p3 = o.worst_weighted_16p3;
        }
        self.signed_mixed_8p3 += o.signed_mixed_8p3;
        self.unsigned_mixed_8p3 += o.unsigned_mixed_8p3;
        self.signed_mixed_16p3 += o.signed_mixed_16p3;
        self.unsigned_mixed_16p3 += o.unsigned_mixed_16p3;
        self.signed_3adic_16p3 += o.signed_3adic_16p3;
        self.unsigned_3adic_16p3 += o.unsigned_3adic_16p3;
        self.signed_2adic_16p3 += o.signed_2adic_16p3;
        self.unsigned_2adic_16p3 += o.unsigned_2adic_16p3;
    }
}

struct StratumResult {
    tag: String,
    l0: usize,
    r1: usize,
    ov1: usize,
    l1: usize,
    r2: usize,
    p3: u64,
    p2: u64,
    n_odd: u64,
    n2_exact: u64,
    part1_main: f64,
    part2_3adic_exact: f64,
    part3_2adic_exact: f64,
    part4_mixed_exact: f64,
    sup_phi3: f64,
    rms_phi3: f64,
    sup_phi2: f64,
    rms_phi2: f64,
    stats: ChunkStats,
    elapsed_sec: f64,
}

fn analyze_stratum(
    tag: &str,
    l0: usize,
    r1: usize,
    ov1: usize,
    l1: usize,
    r2: usize,
    n_threads: usize,
    full_m_verify: bool,
) -> StratumResult {
    let t0 = Instant::now();
    let mut p3 = 1u64;
    for _ in 0..r1 {
        p3 *= 3;
    }
    let p2 = 1u64 << l1;
    let mask2 = p2 - 1;
    let half2 = p2 >> 1;
    let m_tot = (p3 as u128) * (p2 as u128);
    let m_half = m_tot >> 1;
    let m_quarter = (m_tot >> 2) as u64;

    let inv2_u3 = mod_inv(mod_pow(2, (l0 + l1 + ov1) as u128, p3 as u128), p3 as u128) as u64;
    let inv3_u2 = mod_inv(mod_pow(3, (r1 + r2) as u128, p2 as u128), p2 as u128) as u64;
    let inv2_w1 = mod_inv(mod_pow(2, (l0 + ov1) as u128, p3 as u128), p3 as u128) as u64;
    let inv3_w2 = mod_inv(mod_pow(3, r2 as u128, p2 as u128), p2 as u128) as u64;
    let neg_inv3_w2 = (p2 - inv3_w2) & mask2;

    let (lo, hi) = slit_bounds(r1, ov1, l1);
    let (lo_odd, _hi_odd, n_odd) = slit_odd_ap(lo, hi);

    let mut pow3_1 = vec![0u64; r1];
    pow3_1[r1 - 1] = 1;
    for j in (0..r1 - 1).rev() {
        pow3_1[j] = pow3_1[j + 1] * 3;
    }
    let mut pow3_mod2 = vec![0u64; r2];
    for j in 0..r2 {
        pow3_mod2[j] = mod_pow(3, (r2 - 1 - j) as u128, p2 as u128) as u64;
    }

    let n_odd_residues = (p2 >> 1) as usize;
    let mut h2_bitset = vec![0u64; (n_odd_residues + 63) >> 6];
    let mut n1_out_slit = 0u64;
    enumerate_h2_bitset(
        1,
        l1,
        0,
        r2 - 1,
        pow3_mod2[0] & mask2,
        &pow3_mod2,
        neg_inv3_w2,
        mask2,
        &mut h2_bitset,
        lo,
        hi,
        &mut n1_out_slit,
    );

    let mut n1_in = 0u64;
    let mut n2_exact = 0u64;
    enumerate_h1_counts(
        1,
        l0,
        0,
        r1 - 1,
        pow3_1[0] % p3,
        &pow3_1,
        p3,
        inv2_w1,
        lo,
        hi,
        mask2,
        &h2_bitset,
        &mut n1_in,
        &mut n2_exact,
    );

    let n_h1 = binom_f64(l0 - 1, r1 - 1);
    let n_h2 = binom_f64(l1 - 1, r2 - 1);
    let part1_main = ((n_odd as f64) / (m_half as f64)) * n_h1 * n_h2;
    let part2_3adic_exact = (n1_in as f64) * (n_h2 / ((p2 >> 1) as f64)) - part1_main;
    let part3_2adic_exact = (n_h1 / (p3 as f64)) * (n1_out_slit as f64) - part1_main;
    let part4_mixed_exact =
        (n2_exact as f64) - (part1_main + part2_3adic_exact + part3_2adic_exact);

    let mut unit3 = vec![C64::default(); p3 as usize];
    let scale3 = 2.0 * PI / (p3 as f64);
    for i in 0..(p3 as usize) {
        let (s, c) = ((i as f64) * scale3).sin_cos();
        unit3[i] = C64::new(c, s);
    }

    let mut unit2 = vec![C64::default(); p2 as usize];
    let scale2 = 2.0 * PI / (p2 as f64);
    for i in 0..(p2 as usize) {
        let (s, c) = ((i as f64) * scale2).sin_cos();
        unit2[i] = C64::new(c, s);
    }

    let mut coeff3 = vec![0u64; l0 * r1];
    for m in 1..l0 {
        let p2m = (1u64 << m) % p3;
        for j in 1..r1 {
            coeff3[m * r1 + j] = (p2m * pow3_1[j]) % p3;
        }
    }
    let pow3_top = pow3_1[0];

    let half_p3 = ((p3 - 1) / 2) as usize;
    let mut phi3_half = vec![C64::default(); half_p3 + 1];
    phi3_half[0] = C64::new(1.0, 0.0);
    if half_p3 > 0 {
        let chunk_sz = (half_p3 + n_threads - 1) / n_threads;
        thread::scope(|s| {
            let mut start = 1usize;
            for slice in phi3_half[1..].chunks_mut(chunk_sz.max(1)) {
                let u_start = start;
                start += slice.len();
                let coeff_ref = &coeff3;
                let unit_ref = &unit3;
                s.spawn(move || {
                    for (idx, slot) in slice.iter_mut().enumerate() {
                        let u3 = (u_start + idx) as u64;
                        *slot = eval_phi3_with_table(l0, r1, u3, p3, pow3_top, coeff_ref, unit_ref);
                    }
                });
            }
        });
    }
    let mut phi3 = vec![C64::default(); p3 as usize];
    phi3[0] = C64::new(1.0, 0.0);
    let mut sup_phi3 = 0.0f64;
    let mut sum_sq_phi3 = 0.0f64;
    for u in 1..=half_p3 {
        let v = phi3_half[u];
        phi3[u] = v;
        phi3[(p3 as usize) - u] = v.conj();
        let a2 = v.abs2();
        let a = a2.sqrt();
        if a > sup_phi3 {
            sup_phi3 = a;
        }
        sum_sq_phi3 += 2.0 * a2;
    }
    let rms_phi3 = (sum_sq_phi3 / ((p3 - 1) as f64)).sqrt();
    drop(phi3_half);
    drop(unit3);

    let quarter_p2 = (p2 >> 2) as usize;
    let mut phi2_q = vec![C64::default(); quarter_p2 + 1];
    phi2_q[0] = C64::new(1.0, 0.0);
    if quarter_p2 > 0 {
        let chunk_sz = (quarter_p2 + n_threads - 1) / n_threads;
        thread::scope(|s| {
            let mut start = 1usize;
            for slice in phi2_q[1..].chunks_mut(chunk_sz.max(1)) {
                let u_start = start;
                start += slice.len();
                let pow3_ref = &pow3_mod2;
                let unit_ref = &unit2;
                s.spawn(move || {
                    for (idx, slot) in slice.iter_mut().enumerate() {
                        let u2 = (u_start + idx) as u64;
                        *slot = eval_phi2_with_table(l1, r2, u2, mask2, pow3_ref, unit_ref);
                    }
                });
            }
        });
    }
    if l1 <= 12 && quarter_p2 >= 3 {
        let test_u = 3u64;
        let d1 = eval_phi2_with_table(l1, r2, p2 - test_u, mask2, &pow3_mod2, &unit2);
        let d2 = eval_phi2_with_table(l1, r2, half2 + test_u, mask2, &pow3_mod2, &unit2);
        let d3 = eval_phi2_with_table(l1, r2, half2 - test_u, mask2, &pow3_mod2, &unit2);
        let v = phi2_q[test_u as usize];
        assert!((d1.re - v.re).abs() + (d1.im + v.im).abs() < 1e-13);
        assert!((d2.re + v.re).abs() + (d2.im + v.im).abs() < 1e-13);
        assert!((d3.re + v.re).abs() + (d3.im - v.im).abs() < 1e-13);
    }

    let mut phi2 = vec![C64::default(); p2 as usize];
    phi2[0] = C64::new(1.0, 0.0);
    phi2[half2 as usize] = C64::new(-1.0, 0.0);
    let mut sup_phi2 = 0.0f64;
    let mut sum_sq_phi2 = 0.0f64;
    for u in 1..quarter_p2 {
        let v = phi2_q[u];
        phi2[u] = v;
        phi2[(p2 as usize) - u] = v.conj();
        phi2[(half2 as usize) + u] = v.neg();
        phi2[(half2 as usize) - u] = C64::new(-v.re, v.im);
        let a2 = v.abs2();
        let a = a2.sqrt();
        if a > sup_phi2 {
            sup_phi2 = a;
        }
        sum_sq_phi2 += 4.0 * a2;
    }
    if quarter_p2 > 0 {
        let vq = phi2_q[quarter_p2];
        phi2[quarter_p2] = vq;
        phi2[(p2 as usize) - quarter_p2] = vq.conj();
        let a2 = vq.abs2();
        let a = a2.sqrt();
        if a > sup_phi2 {
            sup_phi2 = a;
        }
        sum_sq_phi2 += 2.0 * a2;
    }
    let rms_phi2 = if p2 > 2 {
        (sum_sq_phi2 / ((p2 - 2) as f64)).sqrt()
    } else {
        0.0
    };
    drop(phi2_q);
    drop(unit2);

    if full_m_verify && n_odd > 0 {
        let center_num = (lo_odd + n_odd - 1) as f64;
        let pi_over_mhalf = PI / (m_half as f64);
        let two_pi_center_over_m = -2.0 * PI * center_num / (m_tot as f64);
        let scale = (n_h1 * n_h2) / (m_half as f64);
        let mut s1 = scale * (n_odd as f64);
        let mut s2 = 0.0f64;
        let mut s3 = 0.0f64;
        let mut s4 = 0.0f64;
        let mut u3 = 0u64;
        let mut u2 = 0u64;
        for k in 1..=m_quarter {
            u3 += inv2_u3;
            if u3 >= p3 {
                u3 -= p3;
            }
            u2 = u2.wrapping_sub(inv3_u2) & mask2;
            let ang = (k as f64) * pi_over_mhalf;
            let mag = (ang * (n_odd as f64)).sin() / ang.sin();
            let (si, co) = ((k as f64) * two_pi_center_over_m).sin_cos();
            let w_odd = C64::new(mag * co, mag * si);
            let prod_c = w_odd.mul(phi3[u3 as usize]).mul(phi2[u2 as usize]);
            let mult = if k == m_quarter && (m_half & 1) == 0 {
                1.0
            } else {
                2.0
            };
            let contrib = scale * mult * prod_c.re;
            let is_u2_ax = u2 == 0 || u2 == half2;
            if u3 == 0 {
                if is_u2_ax {
                    s1 += contrib;
                } else {
                    s3 += contrib;
                }
            } else if is_u2_ax {
                s2 += contrib;
            } else {
                s4 += contrib;
            }
        }
        let err_tot = ((s1 + s2 + s3 + s4) - (n2_exact as f64)).abs();
        let err_p4 = (s4 - part4_mixed_exact).abs();
        assert!(
            err_tot < 1e-8 && err_p4 < 1e-8,
            "Full M Weyl check failed: err_tot={}, err_p4={}",
            err_tot,
            err_p4
        );
    }

    let k_cut_8 = (8 * p3).min(m_quarter);
    let k_cut_16 = (16 * p3).min(m_quarter);
    let center_num = if n_odd > 0 {
        (lo_odd + n_odd - 1) as f64
    } else {
        0.0
    };
    let pi_over_mhalf = PI / (m_half as f64);
    let two_pi_center_over_m = -2.0 * PI * center_num / (m_tot as f64);

    let block_size = 65_536u64;
    let n_blocks = ((k_cut_16 + block_size - 1) / block_size) as usize;
    let next_block = AtomicUsize::new(0);
    let mut thread_stats = vec![ChunkStats::default(); n_threads];

    thread::scope(|s| {
        for slot in thread_stats.iter_mut() {
            let phi3_ref = &phi3;
            let phi2_ref = &phi2;
            let nb_ref = &next_block;
            s.spawn(move || {
                let mut local = ChunkStats::default();
                loop {
                    let b = nb_ref.fetch_add(1, Ordering::Relaxed);
                    if b >= n_blocks {
                        break;
                    }
                    let k_start = (b as u64) * block_size + 1;
                    let k_end = ((b as u64 + 1) * block_size).min(k_cut_16);
                    let mut u3 = (((k_start - 1) as u128 * (inv2_u3 as u128)) % (p3 as u128)) as u64;
                    let mut u2 = (p2 - ((((k_start - 1) as u128 * (inv3_u2 as u128)) % (p2 as u128)) as u64)) & mask2;

                    for k in k_start..=k_end {
                        u3 += inv2_u3;
                        if u3 >= p3 {
                            u3 -= p3;
                        }
                        u2 = u2.wrapping_sub(inv3_u2) & mask2;

                        let is_u2_ax = u2 == 0 || u2 == half2;
                        let is_mixed = u3 != 0 && !is_u2_ax;

                        let p3_c = phi3_ref[u3 as usize];
                        let p2_c = phi2_ref[u2 as usize];
                        let p32_c = p3_c.mul(p2_c);
                        let p32_abs = p32_c.abs();

                        if is_mixed {
                            if p32_abs > local.worst_16p3.prod {
                                let p3a = p3_c.abs();
                                let p2a = p2_c.abs();
                                let sd = l1 - (u2.trailing_zeros() as usize);
                                let rd = r1 - v3_u64(u3);
                                local.worst_16p3 = WorstMode {
                                    prod: p32_abs,
                                    k,
                                    phi3_abs: p3a,
                                    phi2_abs: p2a,
                                    u3,
                                    u2,
                                    s_depth: sd,
                                    r_depth: rd,
                                };
                            }
                            if k <= k_cut_8 && p32_abs > local.worst_8p3.prod {
                                let p3a = p3_c.abs();
                                let p2a = p2_c.abs();
                                let sd = l1 - (u2.trailing_zeros() as usize);
                                let rd = r1 - v3_u64(u3);
                                local.worst_8p3 = WorstMode {
                                    prod: p32_abs,
                                    k,
                                    phi3_abs: p3a,
                                    phi2_abs: p2a,
                                    u3,
                                    u2,
                                    s_depth: sd,
                                    r_depth: rd,
                                };
                            }
                        }

                        if n_odd > 0 {
                            let ang = (k as f64) * pi_over_mhalf;
                            let mag_norm = (ang * (n_odd as f64)).sin() / ((n_odd as f64) * ang.sin());
                            let (si, co) = ((k as f64) * two_pi_center_over_m).sin_cos();
                            let w_norm = C64::new(mag_norm * co, mag_norm * si);

                            let mult = if k == m_quarter && (m_half & 1) == 0 {
                                1.0
                            } else {
                                2.0
                            };
                            let signed_val = mult * w_norm.mul(p32_c).re;
                            let unsigned_val = mult * mag_norm.abs() * p32_abs;

                            if is_mixed {
                                local.signed_mixed_16p3 += signed_val;
                                local.unsigned_mixed_16p3 += unsigned_val;
                                if k <= k_cut_8 {
                                    local.signed_mixed_8p3 += signed_val;
                                    local.unsigned_mixed_8p3 += unsigned_val;
                                }
                                let single_weighted = mag_norm.abs() * p32_abs;
                                if single_weighted > local.worst_weighted_16p3.prod {
                                    local.worst_weighted_16p3 = WorstMode {
                                        prod: single_weighted,
                                        k,
                                        phi3_abs: p3_c.abs(),
                                        phi2_abs: p2_c.abs(),
                                        u3,
                                        u2,
                                        s_depth: l1 - (u2.trailing_zeros() as usize),
                                        r_depth: r1 - v3_u64(u3),
                                    };
                                }
                            } else if u3 != 0 && is_u2_ax {
                                local.signed_3adic_16p3 += signed_val;
                                local.unsigned_3adic_16p3 += unsigned_val;
                            } else if u3 == 0 && !is_u2_ax {
                                local.signed_2adic_16p3 += signed_val;
                                local.unsigned_2adic_16p3 += unsigned_val;
                            }
                        }
                    }
                }
                *slot = local;
            });
        }
    });

    let mut merged = ChunkStats::default();
    for st in &thread_stats {
        merged.merge(st);
    }

    StratumResult {
        tag: tag.to_string(),
        l0,
        r1,
        ov1,
        l1,
        r2,
        p3,
        p2,
        n_odd,
        n2_exact,
        part1_main,
        part2_3adic_exact,
        part3_2adic_exact,
        part4_mixed_exact,
        sup_phi3,
        rms_phi3,
        sup_phi2,
        rms_phi2,
        stats: merged,
        elapsed_sec: t0.elapsed().as_secs_f64(),
    }
}

fn main() {
    let n_threads = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8);
    println!(
        "=== Track U1: Multi-Threaded Cross-Radix Torus Spectrum Census ({} threads) ===",
        n_threads
    );

    let mut results: Vec<StratumResult> = Vec::new();

    for l in [8usize, 10, 12, 14, 15, 16, 17, 18, 19, 20, 21, 22] {
        let r = ceil_log3_2(l);
        let full_verify = l <= 12;

        let res_a = analyze_stratum("principal_same_ov0", l, r, 0, l, r, n_threads, full_verify);
        println!(
            "[L={:2} {:18}] ({},{},{})->({},{}) | N2={:5} Main={:8.2} | SupMix(8P3)={:.6e} (k*={}, s={}, r={}, |P3|={:.4}, |P2|={:.4}) | WeylMix/Main: exact={:+.5}, sig16={:+.5}, unsig8={:.4}, unsig16={:.4} [{:.2}s]",
            l, res_a.tag, l, r, 0, l, r,
            res_a.n2_exact, res_a.part1_main,
            res_a.stats.worst_8p3.prod, res_a.stats.worst_8p3.k, res_a.stats.worst_8p3.s_depth, res_a.stats.worst_8p3.r_depth,
            res_a.stats.worst_8p3.phi3_abs, res_a.stats.worst_8p3.phi2_abs,
            if res_a.part1_main > 0.0 { res_a.part4_mixed_exact / res_a.part1_main } else { 0.0 },
            res_a.stats.signed_mixed_16p3,
            res_a.stats.unsigned_mixed_8p3,
            res_a.stats.unsigned_mixed_16p3,
            res_a.elapsed_sec
        );
        let need_ov1 = res_a.n_odd == 0;
        results.push(res_a);

        if need_ov1 {
            let res_b = analyze_stratum("active_same_ov1", l, r, 1, l, r, n_threads, full_verify);
            println!(
                "[L={:2} {:18}] ({},{},{})->({},{}) | N2={:5} Main={:8.2} | SupMix(8P3)={:.6e} (k*={}, s={}, r={}, |P3|={:.4}, |P2|={:.4}) | WeylMix/Main: exact={:+.5}, sig16={:+.5}, unsig8={:.4}, unsig16={:.4} [{:.2}s]",
                l, res_b.tag, l, r, 1, l, r,
                res_b.n2_exact, res_b.part1_main,
                res_b.stats.worst_8p3.prod, res_b.stats.worst_8p3.k, res_b.stats.worst_8p3.s_depth, res_b.stats.worst_8p3.r_depth,
                res_b.stats.worst_8p3.phi3_abs, res_b.stats.worst_8p3.phi2_abs,
                if res_b.part1_main > 0.0 { res_b.part4_mixed_exact / res_b.part1_main } else { 0.0 },
                res_b.stats.signed_mixed_16p3,
                res_b.stats.unsigned_mixed_8p3,
                res_b.stats.unsigned_mixed_16p3,
                res_b.elapsed_sec
            );
            results.push(res_b);
        }

        if l <= 20 && (l % 2 == 0) {
            let l1 = l + 1;
            let r2 = ceil_log3_2(l1);
            let res_c = analyze_stratum("principal_plus1_ov0", l, r, 0, l1, r2, n_threads, l <= 10);
            println!(
                "[L={:2} {:18}] ({},{},{})->({},{}) | N2={:5} Main={:8.2} | SupMix(8P3)={:.6e} (k*={}, s={}, r={}, |P3|={:.4}, |P2|={:.4}) | WeylMix/Main: exact={:+.5}, sig16={:+.5}, unsig8={:.4}, unsig16={:.4} [{:.2}s]",
                l, res_c.tag, l, r, 0, l1, r2,
                res_c.n2_exact, res_c.part1_main,
                res_c.stats.worst_8p3.prod, res_c.stats.worst_8p3.k, res_c.stats.worst_8p3.s_depth, res_c.stats.worst_8p3.r_depth,
                res_c.stats.worst_8p3.phi3_abs, res_c.stats.worst_8p3.phi2_abs,
                if res_c.part1_main > 0.0 { res_c.part4_mixed_exact / res_c.part1_main } else { 0.0 },
                res_c.stats.signed_mixed_16p3,
                res_c.stats.unsigned_mixed_8p3,
                res_c.stats.unsigned_mixed_16p3,
                res_c.elapsed_sec
            );
            results.push(res_c);
        }

        if l <= 18 && (l % 2 == 0) {
            let rp = r + 1;
            let mut p3p = 1u128;
            for _ in 0..rp {
                p3p *= 3;
            }
            let mut ov_near = 1usize;
            while (p3p >> (l + ov_near)) >= 2 {
                ov_near += 1;
            }
            let res_d = analyze_stratum("nearby_Rplus1_same", l, rp, ov_near, l, rp, n_threads, l <= 10);
            println!(
                "[L={:2} {:18}] ({},{},{})->({},{}) | N2={:5} Main={:8.2} | SupMix(8P3)={:.6e} (k*={}, s={}, r={}, |P3|={:.4}, |P2|={:.4}) | WeylMix/Main: exact={:+.5}, sig16={:+.5}, unsig8={:.4}, unsig16={:.4} [{:.2}s]",
                l, res_d.tag, l, rp, ov_near, l, rp,
                res_d.n2_exact, res_d.part1_main,
                res_d.stats.worst_8p3.prod, res_d.stats.worst_8p3.k, res_d.stats.worst_8p3.s_depth, res_d.stats.worst_8p3.r_depth,
                res_d.stats.worst_8p3.phi3_abs, res_d.stats.worst_8p3.phi2_abs,
                if res_d.part1_main > 0.0 { res_d.part4_mixed_exact / res_d.part1_main } else { 0.0 },
                res_d.stats.signed_mixed_16p3,
                res_d.stats.unsigned_mixed_8p3,
                res_d.stats.unsigned_mixed_16p3,
                res_d.elapsed_sec
            );
            results.push(res_d);
        }
    }

    let out_path = "trackU1_spectrum_census.csv";
    let mut f = BufWriter::new(File::create(out_path).expect("create csv"));
    writeln!(
        f,
        "tag,L0,R1,ov1,L1,R2,P3,P2,n_odd,N2_exact,Part1_Main,Part2_3adic_exact,Part3_2adic_exact,Part4_Mixed_exact,Sup_Phi3,RMS_Phi3,Sup_Phi2,RMS_Phi2,Sup_Mixed_8P3,k_star_8P3,s_star_8P3,r_star_8P3,phi3_at_kstar,phi2_at_kstar,u3_star,u2_star,Sup_Mixed_16P3,k_star_16P3,s_star_16P3,r_star_16P3,Sup_Weighted_16P3,k_wstar,Signed_Mix_8P3_over_Main,Unsigned_Mix_8P3_over_Main,Signed_Mix_16P3_over_Main,Unsigned_Mix_16P3_over_Main,Exact_Mix_over_Main,Signed_3adic_16P3_over_Main,Unsigned_3adic_16P3_over_Main,Signed_2adic_16P3_over_Main,Unsigned_2adic_16P3_over_Main,elapsed_sec"
    )
    .unwrap();
    for r in &results {
        let exact_mix_ratio = if r.part1_main > 0.0 {
            r.part4_mixed_exact / r.part1_main
        } else {
            0.0
        };
        writeln!(
            f,
            "{},{},{},{},{},{},{},{},{},{},{:.8},{:.8},{:.8},{:.8},{:.8e},{:.8e},{:.8e},{:.8e},{:.8e},{},{},{},{:.8e},{:.8e},{},{},{:.8e},{},{},{},{:.8e},{},{:.8e},{:.8e},{:.8e},{:.8e},{:.8e},{:.8e},{:.8e},{:.8e},{:.8e},{:.4}",
            r.tag,
            r.l0,
            r.r1,
            r.ov1,
            r.l1,
            r.r2,
            r.p3,
            r.p2,
            r.n_odd,
            r.n2_exact,
            r.part1_main,
            r.part2_3adic_exact,
            r.part3_2adic_exact,
            r.part4_mixed_exact,
            r.sup_phi3,
            r.rms_phi3,
            r.sup_phi2,
            r.rms_phi2,
            r.stats.worst_8p3.prod,
            r.stats.worst_8p3.k,
            r.stats.worst_8p3.s_depth,
            r.stats.worst_8p3.r_depth,
            r.stats.worst_8p3.phi3_abs,
            r.stats.worst_8p3.phi2_abs,
            r.stats.worst_8p3.u3,
            r.stats.worst_8p3.u2,
            r.stats.worst_16p3.prod,
            r.stats.worst_16p3.k,
            r.stats.worst_16p3.s_depth,
            r.stats.worst_16p3.r_depth,
            r.stats.worst_weighted_16p3.prod,
            r.stats.worst_weighted_16p3.k,
            r.stats.signed_mixed_8p3,
            r.stats.unsigned_mixed_8p3,
            r.stats.signed_mixed_16p3,
            r.stats.unsigned_mixed_16p3,
            exact_mix_ratio,
            r.stats.signed_3adic_16p3,
            r.stats.unsigned_3adic_16p3,
            r.stats.signed_2adic_16p3,
            r.stats.unsigned_2adic_16p3,
            r.elapsed_sec
        )
        .unwrap();
    }
    println!("\nSaved full census CSV to {}", out_path);
}
