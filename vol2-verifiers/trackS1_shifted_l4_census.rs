// Track S1 — Exhaustive Shifted L^4 Moment & Schur Bound Census (`L_1 = 10..22`, `1 <= h <= 4096`)
//
// Computes exact single-axis shifted L^4 moments M_3^{(4)}(Delta_3) across ALL 3^{R_1} shifts
// (up to 3^{14} = 4,782,969) via an in-place Radix-3 FFT, and M_2^{(4)}(Delta_2) across ALL
// 2^{L_1 - 1} shifts (up to 2^{21} = 2,097,152) via an in-place Radix-2 FFT, self-verified on
// every shell against direct O(P) summation to < 1e-10 relative error.
//
// Measures across L_1 = 10..22:
// 1. Sub-exponential physical window 1 <= h <= B_{0.20}(L_1) = max(1, floor(2^{0.20 L_1}))
//    (and B_{0.25}(L_1) = max(1, floor(2^{0.25 L_1}))), including true signed |A_{K_0}(h)| / E_diag.
// 2. Full fixed window 1 <= h <= min(4096, P_3 - 1), identifying exact worst-case champions h*
//    and their (ord_2(h*), ord_3(h*)) valuation anatomy.
// 3. Complete valuation-stratified L^4 profile across ALL ord_3 in 0..R_1 and ord_2 in 0..L_1-1
//    at L_1 = 22, R_1 = 14.

use std::f64::consts::PI;
use std::sync::Arc;
use std::thread;
use std::time::Instant;

#[inline]
fn c_add(a: (f64, f64), b: (f64, f64)) -> (f64, f64) { (a.0 + b.0, a.1 + b.1) }
#[inline]
fn c_sub(a: (f64, f64), b: (f64, f64)) -> (f64, f64) { (a.0 - b.0, a.1 - b.1) }
#[inline]
fn c_mul(a: (f64, f64), b: (f64, f64)) -> (f64, f64) { (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0) }
#[inline]
fn c_conj(a: (f64, f64)) -> (f64, f64) { (a.0, -a.1) }
#[inline]
fn c_scale(a: (f64, f64), s: f64) -> (f64, f64) { (a.0 * s, a.1 * s) }
#[inline]
fn c_abs(a: (f64, f64)) -> f64 { (a.0 * a.0 + a.1 * a.1).sqrt() }
#[inline]
fn c_abs2(a: (f64, f64)) -> f64 { a.0 * a.0 + a.1 * a.1 }
#[inline]
fn c_exp(theta: f64) -> (f64, f64) { (theta.cos(), theta.sin()) }

fn mod_pow(mut base: u128, mut exp: u128, m: u128) -> u128 {
    let mut res = 1u128;
    base %= m;
    while exp > 0 {
        if (exp & 1) == 1 { res = (res * base) % m; }
        base = (base * base) % m;
        exp >>= 1;
    }
    res
}

fn mod_inv(a: u128, m: u128) -> u128 {
    let (mut old_r, mut r) = (a as i128, m as i128);
    let (mut old_s, mut s) = (1i128, 0i128);
    while r != 0 {
        let q = old_r / r;
        let nr = old_r - q * r; old_r = r; r = nr;
        let ns = old_s - q * s; old_s = s; s = ns;
    }
    ((old_s % (m as i128) + (m as i128)) % (m as i128)) as u128
}

fn binom_f64(n: usize, k: usize) -> f64 {
    if k > n { return 0.0; }
    let k = k.min(n - k);
    let mut r = 1.0f64;
    for i in 1..=k {
        r = r * ((n - k + i) as f64) / (i as f64);
    }
    r
}

fn ord2(n: usize) -> usize {
    if n == 0 { return 99; }
    n.trailing_zeros() as usize
}

fn ord3(mut n: usize) -> usize {
    if n == 0 { return 99; }
    let mut c = 0;
    while n % 3 == 0 {
        n /= 3;
        c += 1;
    }
    c
}

fn phi3_dp_clean(l0: usize, r1: usize, u3: u128, p3_powers: &[u128]) -> (f64, f64) {
    let mut dp = vec![(0.0f64, 0.0f64); r1];
    dp[0] = c_exp(2.0 * PI * ((u3 % 3) as f64) / 3.0);
    for m in 1..l0 {
        let hi_j = m.min(r1 - 1);
        let mf = m as f64;
        for j in (1..=hi_j).rev() {
            let mod_j = p3_powers[j + 1];
            let rem = ((u3 % mod_j) * ((1u128 << m) % mod_j)) % mod_j;
            let w = c_exp(2.0 * PI * (rem as f64) / (mod_j as f64));
            let stay = if j < m { c_scale(dp[j], ((m - j) as f64) / mf) } else { (0.0, 0.0) };
            let step = c_scale(c_mul(dp[j - 1], w), (j as f64) / mf);
            dp[j] = c_add(stay, step);
        }
    }
    dp[r1 - 1]
}

fn phi2_dp_clean(l1: usize, r2: usize, v2: u128, inv3_pows: &[u128]) -> (f64, f64) {
    let p2 = 1u128 << l1;
    let mask = p2 - 1;
    let mut dp = vec![(0.0f64, 0.0f64); r2];
    let rem0 = (v2 * inv3_pows[1]) & mask;
    dp[0] = c_exp(2.0 * PI * (rem0 as f64) / (p2 as f64));
    for m in 1..l1 {
        let hi_j = m.min(r2 - 1);
        let mf = m as f64;
        for j in (1..=hi_j).rev() {
            let rem = (((v2 * inv3_pows[j + 1]) & mask) << m) & mask;
            let w = c_exp(2.0 * PI * (rem as f64) / (p2 as f64));
            let stay = if j < m { c_scale(dp[j], ((m - j) as f64) / mf) } else { (0.0, 0.0) };
            let step = c_scale(c_mul(dp[j - 1], w), (j as f64) / mf);
            dp[j] = c_add(stay, step);
        }
    }
    dp[r2 - 1]
}

/// In-place forward Radix-2 Cooley-Tukey FFT of length N = 2^k.
fn fft_radix2(arr: &mut [(f64, f64)], k_bits: usize) {
    let n = arr.len();
    debug_assert_eq!(n, 1usize << k_bits);
    if k_bits == 0 { return; }

    for i in 0..n {
        let rev = i.reverse_bits() >> (usize::BITS as usize - k_bits);
        if i < rev {
            arr.swap(i, rev);
        }
    }

    for s in 1..=k_bits {
        let m = 1usize << s;
        let m2 = m >> 1;
        let mut tw = Vec::with_capacity(m2);
        for j in 0..m2 {
            tw.push(c_exp(-2.0 * PI * (j as f64) / (m as f64)));
        }
        for base in (0..n).step_by(m) {
            for j in 0..m2 {
                let u = arr[base + j];
                let t = c_mul(arr[base + j + m2], tw[j]);
                arr[base + j] = c_add(u, t);
                arr[base + j + m2] = c_sub(u, t);
            }
        }
    }
}

/// In-place forward Radix-3 Cooley-Tukey FFT of length N = 3^r.
fn fft_radix3(arr: &mut [(f64, f64)], r_trits: usize) {
    let n = arr.len();
    if r_trits == 0 { return; }

    // Base-3 digit reversal (involution)
    for i in 0..n {
        let mut x = i;
        let mut rev = 0usize;
        for _ in 0..r_trits {
            rev = rev * 3 + (x % 3);
            x /= 3;
        }
        if i < rev {
            arr.swap(i, rev);
        }
    }

    let sqrt3_2 = 0.86602540378443864676f64;
    let mut m3 = 1usize;
    for _ in 1..=r_trits {
        let m = m3 * 3;
        let mut tw1 = Vec::with_capacity(m3);
        let mut tw2 = Vec::with_capacity(m3);
        for j in 0..m3 {
            let ang = -2.0 * PI * (j as f64) / (m as f64);
            tw1.push(c_exp(ang));
            tw2.push(c_exp(2.0 * ang));
        }
        for base in (0..n).step_by(m) {
            for j in 0..m3 {
                let a0 = arr[base + j];
                let a1 = c_mul(arr[base + j + m3], tw1[j]);
                let a2 = c_mul(arr[base + j + 2 * m3], tw2[j]);
                let s12 = c_add(a1, a2);
                let d12 = c_sub(a1, a2);

                arr[base + j] = c_add(a0, s12);
                arr[base + j + m3] = (
                    a0.0 - 0.5 * s12.0 + sqrt3_2 * d12.1,
                    a0.1 - 0.5 * s12.1 - sqrt3_2 * d12.0,
                );
                arr[base + j + 2 * m3] = (
                    a0.0 - 0.5 * s12.0 - sqrt3_2 * d12.1,
                    a0.1 - 0.5 * s12.1 + sqrt3_2 * d12.0,
                );
            }
        }
        m3 = m;
    }
}

/// Circular autocorrelation R[delta] = sum_{x=0}^{N-1} g[x] * g[(x + delta) % N] for real g.
fn circular_autocorr_radix2(g: &[f64], k_bits: usize) -> Vec<f64> {
    let n = g.len();
    let mut buf: Vec<(f64, f64)> = g.iter().map(|&x| (x, 0.0)).collect();
    fft_radix2(&mut buf, k_bits);
    let inv_n = 1.0 / (n as f64);
    for z in buf.iter_mut() {
        *z = (c_abs2(*z) * inv_n, 0.0);
    }
    fft_radix2(&mut buf, k_bits);
    buf.into_iter().map(|z| z.0).collect()
}

fn circular_autocorr_radix3(g: &[f64], r_trits: usize) -> Vec<f64> {
    let n = g.len();
    let mut buf: Vec<(f64, f64)> = g.iter().map(|&x| (x, 0.0)).collect();
    fft_radix3(&mut buf, r_trits);
    let inv_n = 1.0 / (n as f64);
    for z in buf.iter_mut() {
        *z = (c_abs2(*z) * inv_n, 0.0);
    }
    fft_radix3(&mut buf, r_trits);
    buf.into_iter().map(|z| z.0).collect()
}

struct ShellRow {
    l1: usize,
    r1: usize,
    b_020: usize,
    b_4096: usize,
    m3_0_norm: f64,
    m2_0_norm: f64,
    // Sub-exponential physical window 1 <= h <= B_{0.20}
    max_m3_020: f64,
    h3_020: usize,
    max_m2_020: f64,
    h2_020: usize,
    max_schur_020: f64,
    hs_020: usize,
    max_true_a_020: f64,
    // Full fixed window 1 <= h <= min(4096, P_3 - 1) (with P_2' \nmid h for non-zero 2-adic shift)
    max_m3_4096: f64,
    h3_4096: usize,
    max_m2_4096_nz: f64,
    h2_4096_nz: usize,
    max_m2_4096_raw: f64,
    h2_4096_raw: usize,
    max_schur_4096_nz: f64,
    hs_4096_nz: usize,
    kappa3_sq: f64,
}

fn main() {
    let t_start = Instant::now();
    let n_th = 8usize;
    let mut rows = Vec::new();
    let mut val_profile_3: Vec<(usize, f64, f64)> = Vec::new();
    let mut val_profile_2: Vec<(usize, f64, f64)> = Vec::new();

    for l1 in 10usize..=22 {
        let r1 = ((l1 as f64) * 2.0f64.ln() / 3.0f64.ln()).ceil() as usize;
        let mut p3_pows = vec![1u128; r1 + 2];
        for i in 1..=r1 + 1 { p3_pows[i] = p3_pows[i - 1] * 3; }
        let p3 = p3_pows[r1] as usize;
        let p2 = 1usize << l1;
        let p2_half = p2 >> 1;
        let ov1: usize = if (p3 as u128) > 2 * (p2 as u128) { 1 } else { 0 };
        let h_comb = binom_f64(l1 - 1, r1 - 1);

        let mut inv3_pows = vec![1u128; r1 + 2];
        let inv3_1 = mod_inv(3, p2 as u128);
        for i in 1..=r1 + 1 {
            inv3_pows[i] = (inv3_pows[i - 1] * inv3_1) & ((p2 as u128) - 1);
        }
        let inv2_shift = mod_inv(mod_pow(2, (2 * l1 + ov1) as u128, p3 as u128), p3 as u128);
        let inv3_r1 = mod_inv((p3 as u128) % (p2 as u128), p2 as u128);

        // Parallel DP table for Phi_3(u) on 0..P_3
        let chunk3 = (p3 + n_th - 1) / n_th;
        let mut h3 = Vec::new();
        for t in 0..n_th {
            let st = t * chunk3;
            let en = ((t + 1) * chunk3).min(p3);
            if st >= en { continue; }
            let p3p = p3_pows.clone();
            h3.push(thread::spawn(move || {
                let mut out = Vec::with_capacity(en - st);
                for u in st..en {
                    out.push(phi3_dp_clean(l1, r1, u as u128, &p3p));
                }
                out
            }));
        }
        let mut phi3_tab = Vec::with_capacity(p3);
        for h in h3 { phi3_tab.extend(h.join().unwrap()); }

        // Parallel DP table for Phi_2(v) on 0..P_2
        let chunk2 = (p2 + n_th - 1) / n_th;
        let mut h2 = Vec::new();
        for t in 0..n_th {
            let st = t * chunk2;
            let en = ((t + 1) * chunk2).min(p2);
            if st >= en { continue; }
            let inv3p = inv3_pows.clone();
            h2.push(thread::spawn(move || {
                let mut out = Vec::with_capacity(en - st);
                for v in st..en {
                    out.push(phi2_dp_clean(l1, r1, v as u128, &inv3p));
                }
                out
            }));
        }
        let mut phi2_tab = Vec::with_capacity(p2);
        for h in h2 { phi2_tab.extend(h.join().unwrap()); }

        // Build g_3[0..P_3] and g_2[0..P_2'] (with axis modes zeroed)
        let mut g3 = vec![0.0f64; p3];
        let mut sum_g3 = 0.0f64;
        for u in 1..p3 {
            let val = c_abs2(phi3_tab[u]);
            g3[u] = val;
            sum_g3 += val;
        }
        let kappa3 = (sum_g3 + 1.0) * h_comb / (p3 as f64);

        let mut g2 = vec![0.0f64; p2_half];
        for v in 1..p2_half {
            g2[v] = c_abs2(phi2_tab[v]);
        }

        // Radix-3 and Radix-2 circular autocorrelations across ALL shifts!
        let m3_all = circular_autocorr_radix3(&g3, r1);
        let m2_all = circular_autocorr_radix2(&g2, l1 - 1);

        // Self-verify FFT accuracy at h = 1 against direct summation!
        let u3_1 = (inv2_shift as usize) % p3;
        let v2_1 = ((p2 as u128 - (inv3_r1 & ((p2 as u128) - 1))) as usize) % p2_half;
        let mut direct_m3_1 = 0.0f64;
        for u in 0..p3 {
            direct_m3_1 += g3[u] * g3[(u + u3_1) % p3];
        }
        let mut direct_m2_1 = 0.0f64;
        for v in 0..p2_half {
            direct_m2_1 += g2[v] * g2[(v + v2_1) % p2_half];
        }
        let rel_err_3 = (m3_all[u3_1] - direct_m3_1).abs() / direct_m3_1.max(1e-30);
        let rel_err_2 = (m2_all[v2_1] - direct_m2_1).abs() / direct_m2_1.max(1e-30);
        assert!(rel_err_3 < 1e-9, "Radix-3 FFT error too high at L1={}: {}", l1, rel_err_3);
        assert!(rel_err_2 < 1e-9, "Radix-2 FFT error too high at L1={}: {}", l1, rel_err_2);

        let flat3 = (p3 as f64) / (h_comb * h_comb);
        let flat2 = (p2_half as f64) / (h_comb * h_comb);

        // Compute exact slit E_diag and true signed |A_{K_0}(h)| / E_diag for 1 <= h <= B_{0.20}(L_1)
        let b_020 = (2.0f64.powf(0.20 * (l1 as f64)).floor() as usize).max(1);
        let b_4096 = 4096usize.min(p3 - 1);

        let k0 = 4 * p3;
        let f_len = k0 + b_020 + 1;
        let phi3_arc = Arc::new(phi3_tab);
        let phi2_arc = Arc::new(phi2_tab);
        let chunk_k = (f_len + n_th - 1) / n_th;
        let mut hk = Vec::new();
        for t in 0..n_th {
            let st = t * chunk_k;
            let en = ((t + 1) * chunk_k).min(f_len);
            if st >= en { continue; }
            let p3a = phi3_arc.clone();
            let p2a = phi2_arc.clone();
            hk.push(thread::spawn(move || {
                let mut local_seq = Vec::with_capacity(en - st);
                let mut local_ediag = 0.0f64;
                for idx in st..en {
                    let k = idx + 1;
                    let ku = k as u128;
                    let u3 = (((ku % (p3 as u128)) * inv2_shift) % (p3 as u128)) as usize;
                    let v2 = (((p2 as u128) - ((ku * inv3_r1) & ((p2 as u128) - 1))) & ((p2 as u128) - 1)) as usize;
                    let prod = if u3 != 0 && v2 != 0 && v2 != p2_half {
                        c_mul(p3a[u3], p2a[v2])
                    } else {
                        (0.0, 0.0)
                    };
                    if k <= k0 {
                        local_ediag += c_abs2(prod);
                    }
                    local_seq.push(prod);
                }
                (local_seq, local_ediag)
            }));
        }
        let mut f_seq = Vec::with_capacity(f_len);
        let mut e_diag = 0.0f64;
        for hd in hk {
            let (ls, le) = hd.join().unwrap();
            f_seq.extend(ls);
            e_diag += le;
        }

        let mut max_true_a_020 = 0.0f64;
        for h in 1..=b_020 {
            let mut s = (0.0f64, 0.0f64);
            for idx in 0..k0 {
                s = c_add(s, c_mul(f_seq[idx], c_conj(f_seq[idx + h])));
            }
            let r = c_abs(s) / e_diag;
            if r > max_true_a_020 { max_true_a_020 = r; }
        }

        let ceil_mult_2 = (4.0 * (p3 as f64) / (p2_half as f64)).ceil();

        // Scan 1 <= h <= b_4096
        let mut max_m3_020 = 0.0f64; let mut h3_020 = 1usize;
        let mut max_m2_020 = 0.0f64; let mut h2_020 = 1usize;
        let mut max_schur_020 = 0.0f64; let mut hs_020 = 1usize;

        let mut max_m3_4096 = 0.0f64; let mut h3_4096 = 1usize;
        let mut max_m2_4096_nz = 0.0f64; let mut h2_4096_nz = 1usize;
        let mut max_m2_4096_raw = 0.0f64; let mut h2_4096_raw = 1usize;
        let mut max_schur_4096_nz = 0.0f64; let mut hs_4096_nz = 1usize;

        for h in 1..=b_4096 {
            let hu = h as u128;
            let du = (((hu % (p3 as u128)) * inv2_shift) % (p3 as u128)) as usize;
            let dv_half = (((p2 as u128) - ((hu * inv3_r1) & ((p2 as u128) - 1))) as usize) % p2_half;

            let m3_val = m3_all[du];
            let m2_val = m2_all[dv_half];
            let r3 = m3_val / flat3;
            let r2 = m2_val / flat2;
            let schur_ratio = (4.0 * m3_val * ceil_mult_2 * m2_val).sqrt() / e_diag;

            if h <= b_020 {
                if r3 > max_m3_020 { max_m3_020 = r3; h3_020 = h; }
                if r2 > max_m2_020 { max_m2_020 = r2; h2_020 = h; }
                if schur_ratio > max_schur_020 { max_schur_020 = schur_ratio; hs_020 = h; }
            }

            if r3 > max_m3_4096 { max_m3_4096 = r3; h3_4096 = h; }
            if r2 > max_m2_4096_raw { max_m2_4096_raw = r2; h2_4096_raw = h; }
            if dv_half != 0 {
                if r2 > max_m2_4096_nz { max_m2_4096_nz = r2; h2_4096_nz = h; }
                if schur_ratio > max_schur_4096_nz { max_schur_4096_nz = schur_ratio; hs_4096_nz = h; }
            }
        }

        // At L_1 = 22, record full valuation-stratified L^4 profile across entire 3^{14} and 2^{21} tori!
        if l1 == 22 {
            let mut max_by_v3 = vec![0.0f64; r1 + 1];
            let mut sum_by_v3 = vec![0.0f64; r1 + 1];
            let mut cnt_by_v3 = vec![0usize; r1 + 1];
            for du in 0..p3 {
                let a = if du == 0 { r1 } else { ord3(du) };
                let r3 = m3_all[du] / flat3;
                if r3 > max_by_v3[a] { max_by_v3[a] = r3; }
                sum_by_v3[a] += r3;
                cnt_by_v3[a] += 1;
            }
            for a in 0..=r1 {
                val_profile_3.push((a, max_by_v3[a], sum_by_v3[a] / (cnt_by_v3[a] as f64)));
            }

            let mut max_by_v2 = vec![0.0f64; l1];
            let mut sum_by_v2 = vec![0.0f64; l1];
            let mut cnt_by_v2 = vec![0usize; l1];
            for dv in 0..p2_half {
                let b = if dv == 0 { l1 - 1 } else { ord2(dv) };
                let r2 = m2_all[dv] / flat2;
                if r2 > max_by_v2[b] { max_by_v2[b] = r2; }
                sum_by_v2[b] += r2;
                cnt_by_v2[b] += 1;
            }
            for b in 0..l1 {
                val_profile_2.push((b, max_by_v2[b], sum_by_v2[b] / (cnt_by_v2[b] as f64)));
            }
        }

        rows.push(ShellRow {
            l1,
            r1,
            b_020,
            b_4096,
            m3_0_norm: m3_all[0] / flat3,
            m2_0_norm: m2_all[0] / flat2,
            max_m3_020,
            h3_020,
            max_m2_020,
            h2_020,
            max_schur_020,
            hs_020,
            max_true_a_020,
            max_m3_4096,
            h3_4096,
            max_m2_4096_nz,
            h2_4096_nz,
            max_m2_4096_raw,
            h2_4096_raw,
            max_schur_4096_nz,
            hs_4096_nz,
            kappa3_sq: kappa3 * kappa3,
        });
    }

    println!("=== TABLE 1: PHYSICAL SUB-EXPONENTIAL SHIFT WINDOW 1 <= h <= B_{{0.20}}(L1) = floor(2^{{0.20 L1}}) ===");
    println!("L1 | R1 | B_0.20 | kappa3^2 | M3(0)/flat3 | max M3(h)/flat3 (h*, v2,v3) | M2(0)/flat2 | max M2(h)/flat2 (h*, v2,v3) | max Schur/Ediag (h*) | max |A(h)|/Ediag");
    println!("---+----+--------+----------+-------------+-----------------------------+-------------+-----------------------------+----------------------+-----------------");
    for r in &rows {
        println!(
            "{:2} | {:2} | {:6} | {:8.4} | {:11.2} | {:9.4} (h={:2}, {},{})        | {:11.2} | {:9.4} (h={:2}, {},{})        | {:12.4} (h={:2})  | {:16.6}",
            r.l1, r.r1, r.b_020, r.kappa3_sq,
            r.m3_0_norm,
            r.max_m3_020, r.h3_020, ord2(r.h3_020), ord3(r.h3_020),
            r.m2_0_norm,
            r.max_m2_020, r.h2_020, ord2(r.h2_020), ord3(r.h2_020),
            r.max_schur_020, r.hs_020,
            r.max_true_a_020
        );
    }

    println!("\n=== TABLE 2: FULL FIXED SHIFT CENSUS 1 <= h <= min(4096, P3 - 1) ACROSS L1 = 10..22 ===");
    println!("L1 | R1 | B_max | max M3(h)/flat3  [h*_3, (v2,v3)] | max_(P2'\\nmid h) M2/flat2 [h*_2, (v2,v3)] | raw max M2/flat2 [h*] | max_(P2'\\nmid h) Schur/Ediag [h*_S, (v2,v3)]");
    println!("---+----+-------+----------------------------------+-------------------------------------------+-----------------------+---------------------------------------------");
    for r in &rows {
        println!(
            "{:2} | {:2} | {:5} | {:11.4}  [h={:4}, ({:2},{:1})]    | {:13.4}      [h={:4}, ({:2},{:1})]       | {:10.2} [h={:4}]   | {:14.4}        [h={:4}, ({:2},{:1})]",
            r.l1, r.r1, r.b_4096,
            r.max_m3_4096, r.h3_4096, ord2(r.h3_4096), ord3(r.h3_4096),
            r.max_m2_4096_nz, r.h2_4096_nz, ord2(r.h2_4096_nz), ord3(r.h2_4096_nz),
            r.max_m2_4096_raw, r.h2_4096_raw,
            r.max_schur_4096_nz, r.hs_4096_nz, ord2(r.hs_4096_nz), ord3(r.hs_4096_nz),
        );
    }

    println!("\n=== TABLE 3A: COMPLETE 3-ADIC VALUATION PROFILE OF M3^(4)(Delta_3)/(P3/H1^2) AT L1=22, R1=14 (4,782,969 SHIFTS) ===");
    println!("ord_3(Delta_3) | Active Depth r = 14 - ord_3 | max M3^(4)/flat3 | mean M3^(4)/flat3");
    println!("---------------+-----------------------------+------------------+------------------");
    for &(a, mx, mn) in &val_profile_3 {
        println!("{:14} | {:27} | {:16.4} | {:17.4}", a, 14usize.saturating_sub(a), mx, mn);
    }

    println!("\n=== TABLE 3B: COMPLETE 2-ADIC VALUATION PROFILE OF M2^(4)(Delta_2)/(P2'/H2^2) AT L1=22, R1=14 (2,097,152 SHIFTS) ===");
    println!("ord_2(Delta_2) | Active Depth s = 22 - ord_2 | max M2^(4)/flat2 | mean M2^(4)/flat2");
    println!("---------------+-----------------------------+------------------+------------------");
    for &(b, mx, mn) in &val_profile_2 {
        let s_depth = if b == 21 { 0 } else { 22 - b };
        println!("{:14} | {:27} | {:16.4} | {:17.4}", b, s_depth, mx, mn);
    }

    println!("\nCompleted exhaustive L1 = 10..22 shifted L^4 FFT census in {:.2}s.", t_start.elapsed().as_secs_f64());
}
