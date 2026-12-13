// Track X1 — Exhaustive Multi-Threaded Coset-Decoupling & Heavy/Light Bound Census (`L_1 = 10..22`)
//
// Evaluates and self-verifies (to < 1e-10 relative error on every shell L_1 = 10..22):
// 1. Mechanism 1: 3^{R_1 - a_0}-Coset Bidiagonal Layer-Freezing & Prefix-Suffix Conditioning
//    at eta = 0.25 (a_0 = max(1, floor(0.25 R_1))), eta = 1/3 (a_0 = max(1, R_1 / 3)),
//    and eta = 0.50 (a_0 = max(1, R_1 / 2)):
//      - M1_CS_ell / E_diag (Pointwise Cauchy-Schwarz inside each 3^{a_0} coset)
//      - M1_Tri / E_diag (Triangle over k_0, exact signed 3^{a_0} coset sum)
//      - M1_Disp / E_diag (Rigorous Bilinear Coset-Dispersion Cauchy-Schwarz across k_0)
//      - M1_DiagRatio = M1_Disp / M1_Disp_DiagModel (quantifying OffDiag(D_1) / Diag(D_1))
// 2. Mechanism 2: Dual 2^{L_1 - s_0}-Coset Suffix-Freezing with P_2'-Half-Torus Folding
//    at eta = 0.25 (s_0 = max(2, floor(0.25 L_1))), eta = 1/3 (s_0 = max(2, L_1 / 3)),
//    and eta = 0.50 (s_0 = max(2, L_1 / 2)):
//      - M2_CS_ell / E_diag, M2_Tri / E_diag, M2_Disp / E_diag, M2_DiagRatio
//      - Dual-Axis Hybrid Envelope: min(M1_Disp(h), M2_Disp(h)) / E_diag
// 3. Mechanism 3: Heavy/Light Chebyshev Decomposition (Zero Baker) via Radix-3 & Radix-2 FFTs
//    at thresholds tau = 2^{-delta L_1} (delta in {0.15, 0.20, 0.25, 0.35}):
//      - Exact Heavy cardinalities |L_3(delta)|, |L_2(delta)| vs L^2- & L^4-Chebyshev bounds
//      - 4-sector decomposition of Schur(h) / E_diag into (LL, HL, LH, HH)
//      - Light L^8 diagonal taming factor on Base 2 and Hybrid M3(Heavy Schur) + M2(Light Disp)
//
// Shift windows tested on every shell L_1 = 10..22:
//   - Primary mission window: 1 <= h <= B_{0.11}(L_1) = max(2, floor(2^{0.11 L_1}))
//     (both worst-case max_{1 <= h <= B_{0.11}} and Fejer average over 1 <= h < B_{0.11})
//   - Extended physical window: 1 <= h <= B_{0.20}(L_1) = max(2, floor(2^{0.20 L_1}))

use std::f64::consts::PI;
use std::sync::Arc;
use std::thread;
use std::time::Instant;

type C64 = (f64, f64);

#[inline]
fn c_add(a: C64, b: C64) -> C64 { (a.0 + b.0, a.1 + b.1) }
#[inline]
fn c_sub(a: C64, b: C64) -> C64 { (a.0 - b.0, a.1 - b.1) }
#[inline]
fn c_mul(a: C64, b: C64) -> C64 { (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0) }
#[inline]
fn c_mul_conj(a: C64, b: C64) -> C64 { (a.0 * b.0 + a.1 * b.1, a.1 * b.0 - a.0 * b.1) }
#[inline]
fn c_scale(a: C64, s: f64) -> C64 { (a.0 * s, a.1 * s) }
#[inline]
fn c_abs(a: C64) -> f64 { (a.0 * a.0 + a.1 * a.1).sqrt() }
#[inline]
fn c_abs2(a: C64) -> f64 { a.0 * a.0 + a.1 * a.1 }
#[inline]
fn c_exp(theta: f64) -> C64 { (theta.cos(), theta.sin()) }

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

fn phi3_dp_point(l0: usize, r1: usize, u3: u128, p3_powers: &[u128]) -> C64 {
    let mut dp = vec![(0.0f64, 0.0f64); r1];
    dp[0] = c_exp(2.0 * PI * ((u3 % 3) as f64) / 3.0);
    for m in 1..l0 {
        let hi_j = m.min(r1 - 1);
        let mf = m as f64;
        let pow2m = 1u128 << m;
        for j in (1..=hi_j).rev() {
            let mod_j = p3_powers[j + 1];
            let rem = ((u3 % mod_j) * (pow2m % mod_j)) % mod_j;
            let w = c_exp(2.0 * PI * (rem as f64) / (mod_j as f64));
            let stay = if j < m { c_scale(dp[j], ((m - j) as f64) / mf) } else { (0.0, 0.0) };
            let step = c_scale(c_mul(dp[j - 1], w), (j as f64) / mf);
            dp[j] = c_add(stay, step);
        }
    }
    dp[r1 - 1]
}

fn phi2_dp_point(l1: usize, r2: usize, v2: u128, inv3_pows: &[u128]) -> C64 {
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

fn fft_radix2(arr: &mut [C64], k_bits: usize) {
    let n = arr.len();
    if k_bits == 0 { return; }
    for i in 0..n {
        let rev = i.reverse_bits() >> (usize::BITS as usize - k_bits);
        if i < rev { arr.swap(i, rev); }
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

fn fft_radix3(arr: &mut [C64], r_trits: usize) {
    let n = arr.len();
    if r_trits == 0 { return; }
    for i in 0..n {
        let mut x = i;
        let mut rev = 0usize;
        for _ in 0..r_trits { rev = rev * 3 + (x % 3); x /= 3; }
        if i < rev { arr.swap(i, rev); }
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

fn circular_corr_radix2(g1: &[f64], g2: &[f64], k_bits: usize) -> Vec<f64> {
    // R[delta] = sum_{x=0}^{N-1} g1[x] * g2[(x + delta) % N]
    let n = g1.len();
    let mut b1: Vec<C64> = g1.iter().map(|&x| (x, 0.0)).collect();
    let mut b2: Vec<C64> = g2.iter().map(|&x| (x, 0.0)).collect();
    fft_radix2(&mut b1, k_bits);
    fft_radix2(&mut b2, k_bits);
    let inv_n = 1.0 / (n as f64);
    // sum_x g1[x] g2[x+d] = (1/N) sum_w conj(G1[w]) G2[w] exp(-2*pi*i w d / N) = FFT_forward(conj(G1)*G2 / N)[d]
    let mut prod: Vec<C64> = b1.into_iter().zip(b2.into_iter())
        .map(|(z1, z2)| c_scale(c_mul((z1.0, -z1.1), z2), inv_n))
        .collect();
    fft_radix2(&mut prod, k_bits);
    prod.into_iter().map(|z| z.0).collect()
}

fn circular_corr_radix3(g1: &[f64], g2: &[f64], r_trits: usize) -> Vec<f64> {
    let n = g1.len();
    let mut b1: Vec<C64> = g1.iter().map(|&x| (x, 0.0)).collect();
    let mut b2: Vec<C64> = g2.iter().map(|&x| (x, 0.0)).collect();
    fft_radix3(&mut b1, r_trits);
    fft_radix3(&mut b2, r_trits);
    let inv_n = 1.0 / (n as f64);
    let mut prod: Vec<C64> = b1.into_iter().zip(b2.into_iter())
        .map(|(z1, z2)| c_scale(c_mul((z1.0, -z1.1), z2), inv_n))
        .collect();
    fft_radix3(&mut prod, r_trits);
    prod.into_iter().map(|z| z.0).collect()
}

struct Mech1Tables {
    q3: usize,
    n_ell: usize,
    p_weights: Vec<f64>,
    // phi3_bot[im][u0] for u0 in 0..q3
    phi3_bot: Vec<Vec<C64>>,
    abs2_bot: Vec<Vec<f64>>,
    // Coset-major layout: top_coset[im][k0_idx * n_ell + ell] = Phi_3^{top}(u_3((k0_idx+1) + ell*q3); m_*)
    top_coset: Vec<Vec<C64>>,
    abs2_top_coset: Vec<Vec<f64>>,
}

fn build_mech1_tables(
    l0: usize,
    r1: usize,
    a0: usize,
    p3_pows: &[u128],
    inv2_shift: u128,
    n_th: usize,
) -> Mech1Tables {
    let r_bot = r1 - a0;
    let q3 = p3_pows[r_bot] as usize;
    let p3 = p3_pows[r1] as usize;
    let n_ell = p3 / q3;
    let h_total = binom_f64(l0 - 1, r1 - 1);

    let m_stars: Vec<usize> = if r_bot == 1 {
        vec![0usize]
    } else {
        ((r_bot - 1)..=(l0 - 1 - a0)).collect()
    };
    let n_m = m_stars.len();
    let mut p_weights = Vec::with_capacity(n_m);
    let mut phi3_bot = vec![vec![(0.0, 0.0); q3]; n_m];

    if r_bot == 1 {
        p_weights.push(1.0);
        for u0 in 0..q3 {
            phi3_bot[0][u0] = c_exp(2.0 * PI * ((u0 % 3) as f64) / 3.0);
        }
    } else {
        for &ms in &m_stars {
            let nb = binom_f64(ms - 1, r_bot - 2);
            let nt = binom_f64(l0 - 1 - ms, a0);
            p_weights.push((nb * nt) / h_total);
        }
        let max_m_prev = m_stars[n_m - 1] - 1;
        let chunk_b = (q3 + n_th - 1) / n_th;
        let mut hb = Vec::new();
        for t in 0..n_th {
            let st = t * chunk_b;
            let en = ((t + 1) * chunk_b).min(q3);
            if st >= en { continue; }
            let ms_vec = m_stars.clone();
            let p3p = p3_pows.to_vec();
            hb.push(thread::spawn(move || {
                let mut local = vec![vec![(0.0, 0.0); en - st]; ms_vec.len()];
                let mut dp = vec![(0.0, 0.0); r_bot - 1];
                for u0 in st..en {
                    let u0u = u0 as u128;
                    for z in dp.iter_mut() { *z = (0.0, 0.0); }
                    dp[0] = c_exp(2.0 * PI * ((u0 % 3) as f64) / 3.0);
                    if r_bot - 2 == 0 {
                        // check if ms == 1 (m_prev == 0)
                        for (im, &ms) in ms_vec.iter().enumerate() {
                            if ms == 1 {
                                let rem_ms = (u0u * (2u128 % (q3 as u128))) % (q3 as u128);
                                let w_ms = c_exp(2.0 * PI * (rem_ms as f64) / (q3 as f64));
                                local[im][u0 - st] = c_mul(dp[0], w_ms);
                            }
                        }
                    }
                    for m in 1..=max_m_prev {
                        let hi_j = m.min(r_bot - 2);
                        let mf = m as f64;
                        let pow2m = 1u128 << m;
                        for j in (1..=hi_j).rev() {
                            let mod_j = p3p[j + 1];
                            let rem = ((u0u % mod_j) * (pow2m % mod_j)) % mod_j;
                            let w = c_exp(2.0 * PI * (rem as f64) / (mod_j as f64));
                            let stay = if j < m { c_scale(dp[j], ((m - j) as f64) / mf) } else { (0.0, 0.0) };
                            let step = c_scale(c_mul(dp[j - 1], w), (j as f64) / mf);
                            dp[j] = c_add(stay, step);
                        }
                        for (im, &ms) in ms_vec.iter().enumerate() {
                            if ms - 1 == m {
                                let pow2_ms = mod_pow(2, ms as u128, q3 as u128);
                                let rem_ms = (u0u * pow2_ms) % (q3 as u128);
                                let w_ms = c_exp(2.0 * PI * (rem_ms as f64) / (q3 as f64));
                                local[im][u0 - st] = c_mul(dp[r_bot - 2], w_ms);
                            }
                        }
                    }
                }
                (st, local)
            }));
        }
        for hd in hb {
            let (st, loc) = hd.join().unwrap();
            for im in 0..n_m {
                phi3_bot[im][st..st + loc[im].len()].copy_from_slice(&loc[im]);
            }
        }
    }

    let abs2_bot: Vec<Vec<f64>> = phi3_bot.iter()
        .map(|v| v.iter().map(|&z| c_abs2(z)).collect())
        .collect();

    // Parallel backward DP directly in coset-major order (k0_idx in 0..q3, ell in 0..n_ell)!
    let min_ms = m_stars[0];
    let n_tops_norm: Vec<f64> = m_stars.iter().map(|&ms| 1.0 / binom_f64(l0 - 1 - ms, a0)).collect();
    let chunk_k0 = (q3 + n_th - 1) / n_th;
    let mut ht = Vec::new();
    for t in 0..n_th {
        let st_k0 = t * chunk_k0;
        let en_k0 = ((t + 1) * chunk_k0).min(q3);
        if st_k0 >= en_k0 { continue; }
        let ms_vec = m_stars.clone();
        let norms = n_tops_norm.clone();
        let p3p = p3_pows.to_vec();
        ht.push(thread::spawn(move || {
            let len_seg = (en_k0 - st_k0) * n_ell;
            let mut local_c = vec![vec![(0.0, 0.0); len_seg]; ms_vec.len()];
            let mut local_a2 = vec![vec![0.0f64; len_seg]; ms_vec.len()];
            let mut back = vec![(0.0, 0.0); a0 + 1];
            for k0_idx in st_k0..en_k0 {
                let k0 = k0_idx + 1;
                for ell in 0..n_ell {
                    let k1 = (k0 + ell * q3) as u128;
                    let u = ((k1 % (p3 as u128)) * inv2_shift) % (p3 as u128);
                    for i in 0..a0 { back[i] = (0.0, 0.0); }
                    back[a0] = (1.0, 0.0);
                    for m in ((min_ms + 1)..l0).rev() {
                        let pow2m = 1u128 << m;
                        for i in 0..a0 {
                            if (l0 - m) < (a0 - i) { continue; }
                            let j = r_bot + i;
                            let mod_j = p3p[j + 1];
                            let rem = ((u % mod_j) * (pow2m % mod_j)) % mod_j;
                            let w = c_exp(2.0 * PI * (rem as f64) / (mod_j as f64));
                            back[i] = c_add(back[i], c_mul(w, back[i + 1]));
                        }
                        for (im, &ms) in ms_vec.iter().enumerate() {
                            if m - 1 == ms {
                                let val = c_scale(back[0], norms[im]);
                                let pos = (k0_idx - st_k0) * n_ell + ell;
                                local_c[im][pos] = val;
                                local_a2[im][pos] = c_abs2(val);
                            }
                        }
                    }
                }
            }
            (st_k0 * n_ell, local_c, local_a2)
        }));
    }

    let mut top_coset = vec![vec![(0.0, 0.0); p3]; n_m];
    let mut abs2_top_coset = vec![vec![0.0f64; p3]; n_m];
    for hd in ht {
        let (off, lc, la) = hd.join().unwrap();
        let seg = lc[0].len();
        for im in 0..n_m {
            top_coset[im][off..off + seg].copy_from_slice(&lc[im]);
            abs2_top_coset[im][off..off + seg].copy_from_slice(&la[im]);
        }
    }

    Mech1Tables { q3, n_ell, p_weights, phi3_bot, abs2_bot, top_coset, abs2_top_coset }
}

struct Mech2Tables {
    q2: usize,
    n_ell_half: usize,
    q_weights: Vec<f64>,
    // phi2_top[ij][v0] for v0 in 0..q2 (frozen across coset!)
    phi2_top: Vec<Vec<C64>>,
    abs2_top: Vec<Vec<f64>>,
    // Coset-major on half-torus 1..P2': bot_coset[ij][k0_idx * n_ell_half + ell]
    bot_coset: Vec<Vec<C64>>,
    abs2_bot_coset: Vec<Vec<f64>>,
    // Sign when k0 + h wraps past q2 * n_ell_half = P2': since Phi_2^{bot}(v + P2') = -Phi_2^{bot}(v)!
}

fn build_mech2_tables(
    l1: usize,
    r2: usize,
    s0: usize,
    inv3_pows: &[u128],
    inv3_r1: u128,
    n_th: usize,
) -> Mech2Tables {
    let p2 = 1usize << l1;
    let p2_half = p2 >> 1;
    let mask = (p2 as u128) - 1;
    let q2 = 1usize << (l1 - s0);
    let q2_mask = (q2 as u128) - 1;
    let n_ell_half = 1usize << (s0 - 1);
    let h_total = binom_f64(l1 - 1, r2 - 1);

    let j_lo = if (r2 - 1) > (l1 - s0) { (r2 - 1) - (l1 - s0) } else { 0 };
    let j_hi = (s0 - 1).min(r2 - 1);
    let j_stars: Vec<usize> = (j_lo..=j_hi).collect();
    let n_j = j_stars.len();

    let mut q_weights = Vec::with_capacity(n_j);
    let mut top_norms = Vec::with_capacity(n_j);
    for &js in &j_stars {
        let nb = binom_f64(s0 - 1, js);
        let nt = binom_f64(l1 - s0, (r2 - 1) - js);
        q_weights.push((nb * nt) / h_total);
        top_norms.push(1.0 / nt);
    }

    // 1. Backward top DP on v0 in 0..q2
    let mut phi2_top = vec![vec![(0.0, 0.0); q2]; n_j];
    let chunk_t = (q2 + n_th - 1) / n_th;
    let mut htop = Vec::new();
    for t in 0..n_th {
        let st = t * chunk_t;
        let en = ((t + 1) * chunk_t).min(q2);
        if st >= en { continue; }
        let js_vec = j_stars.clone();
        let tnorms = top_norms.clone();
        let inv3p = inv3_pows.to_vec();
        htop.push(thread::spawn(move || {
            let mut loc = vec![vec![(0.0, 0.0); en - st]; js_vec.len()];
            let mut back = vec![(0.0, 0.0); r2];
            for v0 in st..en {
                let v0u = v0 as u128;
                for z in back.iter_mut() { *z = (0.0, 0.0); }
                back[r2 - 1] = (1.0, 0.0);
                for m in (s0..l1).rev() {
                    for j in j_lo..(r2 - 1) {
                        let rem = (((v0u * (inv3p[j + 2] & q2_mask)) & q2_mask) << m) & mask;
                        let w = c_exp(2.0 * PI * (rem as f64) / (p2 as f64));
                        back[j] = c_add(back[j], c_mul(w, back[j + 1]));
                    }
                }
                for (ij, &js) in js_vec.iter().enumerate() {
                    loc[ij][v0 - st] = c_scale(back[js], tnorms[ij]);
                }
            }
            (st, loc)
        }));
    }
    for hd in htop {
        let (st, loc) = hd.join().unwrap();
        for ij in 0..n_j {
            phi2_top[ij][st..st + loc[ij].len()].copy_from_slice(&loc[ij]);
        }
    }
    let abs2_top: Vec<Vec<f64>> = phi2_top.iter()
        .map(|v| v.iter().map(|&z| c_abs2(z)).collect())
        .collect();

    // 2. Forward bottom DP directly in coset-major layout on half-torus k2 = (k0_idx + 1) + ell * q2 (total P2' points!)
    let chunk_k0 = (q2 + n_th - 1) / n_th;
    let mut hbot = Vec::new();
    for t in 0..n_th {
        let st_k0 = t * chunk_k0;
        let en_k0 = ((t + 1) * chunk_k0).min(q2);
        if st_k0 >= en_k0 { continue; }
        let js_vec = j_stars.clone();
        let inv3p = inv3_pows.to_vec();
        hbot.push(thread::spawn(move || {
            let seg = (en_k0 - st_k0) * n_ell_half;
            let mut loc_c = vec![vec![(0.0, 0.0); seg]; js_vec.len()];
            let mut loc_a2 = vec![vec![0.0f64; seg]; js_vec.len()];
            let mut dp = vec![(0.0, 0.0); j_hi + 1];
            for k0_idx in st_k0..en_k0 {
                let k0 = k0_idx + 1;
                for ell in 0..n_ell_half {
                    let k2 = (k0 + ell * q2) as u128;
                    let v = ((p2 as u128) - ((k2 * inv3_r1) & mask)) & mask;
                    for z in dp.iter_mut() { *z = (0.0, 0.0); }
                    let rem0 = (v * inv3p[1]) & mask;
                    dp[0] = c_exp(2.0 * PI * (rem0 as f64) / (p2 as f64));
                    for m in 1..s0 {
                        let hi_j = m.min(j_hi);
                        let mf = m as f64;
                        for j in (1..=hi_j).rev() {
                            let rem = (((v * inv3p[j + 1]) & mask) << m) & mask;
                            let w = c_exp(2.0 * PI * (rem as f64) / (p2 as f64));
                            let stay = if j < m { c_scale(dp[j], ((m - j) as f64) / mf) } else { (0.0, 0.0) };
                            let step = c_scale(c_mul(dp[j - 1], w), (j as f64) / mf);
                            dp[j] = c_add(stay, step);
                        }
                    }
                    let pos = (k0_idx - st_k0) * n_ell_half + ell;
                    for (ij, &js) in js_vec.iter().enumerate() {
                        loc_c[ij][pos] = dp[js];
                        loc_a2[ij][pos] = c_abs2(dp[js]);
                    }
                }
            }
            (st_k0 * n_ell_half, loc_c, loc_a2)
        }));
    }

    let mut bot_coset = vec![vec![(0.0, 0.0); p2_half]; n_j];
    let mut abs2_bot_coset = vec![vec![0.0f64; p2_half]; n_j];
    for hd in hbot {
        let (off, lc, la) = hd.join().unwrap();
        let seg = lc[0].len();
        for ij in 0..n_j {
            bot_coset[ij][off..off + seg].copy_from_slice(&lc[ij]);
            abs2_bot_coset[ij][off..off + seg].copy_from_slice(&la[ij]);
        }
    }

    Mech2Tables { q2, n_ell_half, q_weights, phi2_top, abs2_top, bot_coset, abs2_bot_coset }
}

#[derive(Clone, Copy, Default)]
struct BoundQuad {
    cs_ell: f64,
    tri: f64,
    disp: f64,
    disp_diag: f64,
    recon_re: f64,
    recon_im: f64,
}

fn eval_mech1_shift(
    tab: &Mech1Tables,
    h: usize,
    p3: usize,
    p2: usize,
    p2_half: usize,
    k0_max: usize,
    c_mult: usize,
    inv2_shift: u128,
    inv3_r1: u128,
    phi2_tab: &[C64],
) -> BoundQuad {
    let q3 = tab.q3;
    let n_ell = tab.n_ell;
    let n_m = tab.p_weights.len();
    let mask2 = (p2 as u128) - 1;
    let dv = (((p2 as u128) - (((h as u128) * inv3_r1) & mask2)) & mask2) as usize;

    // Precompute g2_c_zeroed in coset-major layout [k0_idx * n_ell + ell] (length P_3)
    // and its l2 norm along ell for each k0_idx!
    let mut g2_c_z = vec![(0.0f64, 0.0f64); p3];
    let mut g2_a2 = vec![0.0f64; p3];
    let mut g2_l2_ell = vec![0.0f64; q3];
    let mut u0_vec = vec![0usize; q3];
    let mut u0h_vec = vec![0usize; q3];

    for k0_idx in 0..q3 {
        let k0 = k0_idx + 1;
        u0_vec[k0_idx] = ((((k0 % p3) as u128) * inv2_shift) % (p3 as u128)) as usize % q3;
        u0h_vec[k0_idx] = (((((k0 + h) % p3) as u128) * inv2_shift) % (p3 as u128)) as usize % q3;
        let base = k0_idx * n_ell;
        let mut s_l2 = 0.0f64;
        for ell in 0..n_ell {
            let k1 = k0 + ell * q3;
            // Pure-axis Base-3 zeroing: u3(k1) == 0 iff P3 | k1; u3(k1+h) == 0 iff P3 | (k1+h)
            if (k1 % p3 == 0) || ((k1 + h) % p3 == 0) {
                continue;
            }
            let mut sum_c = (0.0f64, 0.0f64);
            for c_idx in 0..c_mult {
                let kf = c_idx * p3 + k1;
                if kf <= k0_max - h {
                    let vk = (((p2 as u128) - (((kf as u128) * inv3_r1) & mask2)) & mask2) as usize;
                    if (vk % p2_half != 0) && (((vk + dv) % p2_half) != 0) {
                        let vkh = (vk + dv) & (p2 - 1);
                        sum_c = c_add(sum_c, c_mul_conj(phi2_tab[vk], phi2_tab[vkh]));
                    }
                }
            }
            g2_c_z[base + ell] = sum_c;
            let a2 = c_abs2(sum_c);
            g2_a2[base + ell] = a2;
            s_l2 += a2;
        }
        g2_l2_ell[k0_idx] = s_l2.sqrt();
    }

    // Notice how k0 + h maps in coset-major coordinates:
    // Let k0 + h - 1 = ell_shift * q3 + k0_h_idx (where k0_h_idx in 0..q3, ell_shift >= 0):
    // Then (k0 + h) + ell * q3 = (k0_h_idx + 1) + ((ell + ell_shift) % n_ell) * q3 (mod P3)!
    let mut k0_h_idx_tab = vec![0usize; q3];
    let mut ell_shift_tab = vec![0usize; q3];
    for k0_idx in 0..q3 {
        let tot = k0_idx + h;
        k0_h_idx_tab[k0_idx] = tot % q3;
        ell_shift_tab[k0_idx] = (tot / q3) % n_ell;
    }

    let mut out = BoundQuad::default();
    let mut prod1 = vec![(0.0f64, 0.0f64); p3];
    let mut prod1_a2 = vec![0.0f64; p3];

    for im1 in 0..n_m {
        let top1 = &tab.top_coset[im1];
        let top1_a2 = &tab.abs2_top_coset[im1];
        for idx in 0..p3 {
            prod1[idx] = c_mul(top1[idx], g2_c_z[idx]);
            prod1_a2[idx] = top1_a2[idx] * g2_a2[idx];
        }
        let bot1 = &tab.phi3_bot[im1];
        let bot1_a2 = &tab.abs2_bot[im1];

        for im2 in 0..n_m {
            let w12 = tab.p_weights[im1] * tab.p_weights[im2];
            let top2 = &tab.top_coset[im2];
            let top2_a2 = &tab.abs2_top_coset[im2];
            let bot2 = &tab.phi3_bot[im2];
            let bot2_a2 = &tab.abs2_bot[im2];

            let mut sum_beta_sq = 0.0f64;
            let mut sum_i1_sq = 0.0f64;
            let mut sum_diag = 0.0f64;
            let mut sum_cs = 0.0f64;
            let mut sum_tri = 0.0f64;
            let mut rec = (0.0f64, 0.0f64);

            for k0_idx in 0..q3 {
                let u0 = u0_vec[k0_idx];
                let u0h = u0h_vec[k0_idx];
                let beta = c_mul_conj(bot1[u0], bot2[u0h]);
                let beta_sq = bot1_a2[u0] * bot2_a2[u0h];
                let beta_abs = beta_sq.sqrt();
                sum_beta_sq += beta_sq;

                let b1 = k0_idx * n_ell;
                let b2 = k0_h_idx_tab[k0_idx] * n_ell;
                let es = ell_shift_tab[k0_idx];

                let mut i1 = (0.0f64, 0.0f64);
                let mut g3t_sq = 0.0f64;
                let mut d_loc = 0.0f64;

                if es == 0 {
                    for ell in 0..n_ell {
                        i1 = c_add(i1, c_mul_conj(prod1[b1 + ell], top2[b2 + ell]));
                        let t2a = top2_a2[b2 + ell];
                        g3t_sq += top1_a2[b1 + ell] * t2a;
                        d_loc += prod1_a2[b1 + ell] * t2a;
                    }
                } else {
                    let split = n_ell - es;
                    for ell in 0..split {
                        let ell2 = ell + es;
                        i1 = c_add(i1, c_mul_conj(prod1[b1 + ell], top2[b2 + ell2]));
                        let t2a = top2_a2[b2 + ell2];
                        g3t_sq += top1_a2[b1 + ell] * t2a;
                        d_loc += prod1_a2[b1 + ell] * t2a;
                    }
                    for ell in split..n_ell {
                        let ell2 = ell - split;
                        i1 = c_add(i1, c_mul_conj(prod1[b1 + ell], top2[b2 + ell2]));
                        let t2a = top2_a2[b2 + ell2];
                        g3t_sq += top1_a2[b1 + ell] * t2a;
                        d_loc += prod1_a2[b1 + ell] * t2a;
                    }
                }

                rec = c_add(rec, c_mul(beta, i1));
                let i1_sq = c_abs2(i1);
                sum_i1_sq += i1_sq;
                sum_diag += d_loc;
                sum_tri += beta_abs * i1_sq.sqrt();
                sum_cs += beta_abs * g3t_sq.sqrt() * g2_l2_ell[k0_idx];
            }

            out.recon_re += w12 * rec.0;
            out.recon_im += w12 * rec.1;
            out.cs_ell += w12 * sum_cs;
            out.tri += w12 * sum_tri;
            let b_l2 = sum_beta_sq.sqrt();
            out.disp += w12 * b_l2 * sum_i1_sq.sqrt();
            out.disp_diag += w12 * b_l2 * sum_diag.sqrt();
        }
    }
    out
}

fn eval_mech2_shift(
    tab: &Mech2Tables,
    h: usize,
    p3: usize,
    p2: usize,
    p2_half: usize,
    k0_max: usize,
    inv2_shift: u128,
    inv3_r1: u128,
    phi3_tab: &[C64],
) -> BoundQuad {
    let q2 = tab.q2;
    let n_ell_h = tab.n_ell_half;
    let n_j = tab.q_weights.len();
    let mask2 = (p2 as u128) - 1;
    let q2_mask = q2 - 1;
    let n_bp = (k0_max - h + p2_half - 1) / p2_half;
    let du = ((((h % p3) as u128) * inv2_shift) % (p3 as u128)) as usize;

    // Fold Base-3 correlation across all P2' half-periods inside [1, K0 - h]
    let mut g3_bp_z = vec![(0.0f64, 0.0f64); p2_half];
    let mut g3_a2 = vec![0.0f64; p2_half];
    let mut g3_l2_ell = vec![0.0f64; q2];
    let mut v0_vec = vec![0usize; q2];
    let mut v0h_vec = vec![0usize; q2];

    for k0_idx in 0..q2 {
        let k0 = k0_idx + 1;
        let vk0 = (((p2 as u128) - (((k0 as u128) * inv3_r1) & mask2)) & mask2) as usize;
        let vk0h = (((p2 as u128) - ((((k0 + h) as u128) * inv3_r1) & mask2)) & mask2) as usize;
        v0_vec[k0_idx] = vk0 & q2_mask;
        v0h_vec[k0_idx] = vk0h & q2_mask;

        let base = k0_idx * n_ell_h;
        let mut s_l2 = 0.0f64;
        for ell in 0..n_ell_h {
            let k2 = k0 + ell * q2;
            // Pure-axis Base-2 zeroing: v2(k2) == 0 mod P2' iff P2' | k2
            if (k2 % p2_half == 0) || ((k2 + h) % p2_half == 0) {
                continue;
            }
            let mut sum_bp = (0.0f64, 0.0f64);
            for bp in 0..n_bp {
                let kf = bp * p2_half + k2;
                if kf <= k0_max - h {
                    let uk = ((((kf % p3) as u128) * inv2_shift) % (p3 as u128)) as usize;
                    if uk != 0 {
                        let ukh = (uk + du) % p3;
                        if ukh != 0 {
                            sum_bp = c_add(sum_bp, c_mul_conj(phi3_tab[uk], phi3_tab[ukh]));
                        }
                    }
                }
            }
            g3_bp_z[base + ell] = sum_bp;
            let a2 = c_abs2(sum_bp);
            g3_a2[base + ell] = a2;
            s_l2 += a2;
        }
        g3_l2_ell[k0_idx] = s_l2.sqrt();
    }

    // Careful with half-period anti-periodicity of Phi_2^{bot}(v + P2') = -Phi_2^{bot}(v)!!
    // When k2 + h = (k0_idx + 1 + h) + ell * q2 wraps past P2' = q2 * n_ell_h:
    // Write k0_idx + h = wrap_q * q2 + k0_h_idx (k0_h_idx in 0..q2).
    // Then k2 + h = (k0_h_idx + 1) + (ell + wrap_q) * q2.
    // Whenever ((ell + wrap_q) / n_ell_h) is ODD, k2 + h shifted by an odd multiple of P2',
    // flipping the sign of Phi_2^{bot}(v_2(k2 + h); j_2) by -1!!
    let mut k0_h_idx_tab = vec![0usize; q2];
    let mut wrap_q_tab = vec![0usize; q2];
    for k0_idx in 0..q2 {
        let tot = k0_idx + h;
        k0_h_idx_tab[k0_idx] = tot % q2;
        wrap_q_tab[k0_idx] = tot / q2;
    }

    let mut out = BoundQuad::default();
    let mut prod1 = vec![(0.0f64, 0.0f64); p2_half];
    let mut prod1_a2 = vec![0.0f64; p2_half];

    for ij1 in 0..n_j {
        let bot1 = &tab.bot_coset[ij1];
        let bot1_a2 = &tab.abs2_bot_coset[ij1];
        for idx in 0..p2_half {
            prod1[idx] = c_mul(bot1[idx], g3_bp_z[idx]);
            prod1_a2[idx] = bot1_a2[idx] * g3_a2[idx];
        }
        let top1 = &tab.phi2_top[ij1];
        let top1_a2 = &tab.abs2_top[ij1];

        for ij2 in 0..n_j {
            let qw12 = tab.q_weights[ij1] * tab.q_weights[ij2];
            let bot2 = &tab.bot_coset[ij2];
            let bot2_a2 = &tab.abs2_bot_coset[ij2];
            let top2 = &tab.phi2_top[ij2];
            let top2_a2 = &tab.abs2_top[ij2];

            let mut sum_alpha_sq = 0.0f64;
            let mut sum_i2_sq = 0.0f64;
            let mut sum_diag = 0.0f64;
            let mut sum_cs = 0.0f64;
            let mut sum_tri = 0.0f64;
            let mut rec = (0.0f64, 0.0f64);

            for k0_idx in 0..q2 {
                let v0 = v0_vec[k0_idx];
                let v0h = v0h_vec[k0_idx];
                let alpha = c_mul_conj(top1[v0], top2[v0h]);
                let alpha_sq = top1_a2[v0] * top2_a2[v0h];
                let alpha_abs = alpha_sq.sqrt();
                sum_alpha_sq += alpha_sq;

                let b1 = k0_idx * n_ell_h;
                let b2 = k0_h_idx_tab[k0_idx] * n_ell_h;
                let wq = wrap_q_tab[k0_idx];

                let mut i2 = (0.0f64, 0.0f64);
                let mut g2b_sq = 0.0f64;
                let mut d_loc = 0.0f64;

                for ell in 0..n_ell_h {
                    let tot_ell = ell + wq;
                    let ell2 = tot_ell & (n_ell_h - 1);
                    let half_wraps = tot_ell / n_ell_h;
                    let mut b2_val = bot2[b2 + ell2];
                    if (half_wraps & 1) == 1 {
                        b2_val = (-b2_val.0, -b2_val.1);
                    }
                    i2 = c_add(i2, c_mul_conj(prod1[b1 + ell], b2_val));
                    let b2a = bot2_a2[b2 + ell2];
                    g2b_sq += bot1_a2[b1 + ell] * b2a;
                    d_loc += prod1_a2[b1 + ell] * b2a;
                }

                rec = c_add(rec, c_mul(alpha, i2));
                let i2_sq = c_abs2(i2);
                sum_i2_sq += i2_sq;
                sum_diag += d_loc;
                sum_tri += alpha_abs * i2_sq.sqrt();
                sum_cs += alpha_abs * g2b_sq.sqrt() * g3_l2_ell[k0_idx];
            }

            out.recon_re += qw12 * rec.0;
            out.recon_im += qw12 * rec.1;
            out.cs_ell += qw12 * sum_cs;
            out.tri += qw12 * sum_tri;
            let a_l2 = sum_alpha_sq.sqrt();
            out.disp += qw12 * a_l2 * sum_i2_sq.sqrt();
            out.disp_diag += qw12 * a_l2 * sum_diag.sqrt();
        }
    }
    out
}

struct ShellResult {
    l1: usize,
    r1: usize,
    b011: usize,
    b020: usize,
    a0_25: usize,
    a0_33: usize,
    a0_50: usize,
    s0_25: usize,
    s0_33: usize,
    s0_50: usize,
    // Window 1 <= h <= B_{0.11}
    max_true_011: f64,
    fej_true_011: f64,
    max_schur_011: f64,
    m1_cs_25: f64,
    m1_tri_25: f64,
    m1_disp_25: f64,
    m1_drat_25: f64,
    m1_disp_33: f64,
    m1_disp_50: f64,
    m2_cs_25: f64,
    m2_tri_25: f64,
    m2_disp_25: f64,
    m2_drat_25: f64,
    m2_disp_33: f64,
    m2_disp_50: f64,
    hybrid_min_25: f64,
    hybrid_min_33: f64,
    hybrid_min_50: f64,
    fej_hybrid_25: f64,
    fej_hybrid_33: f64,
    // Window 1 <= h <= B_{0.20}
    max_schur_020: f64,
    m1_disp_25_020: f64,
    m2_disp_25_020: f64,
    hybrid_33_020: f64,
    hybrid_50_020: f64,
    // Mechanism 3 (delta = 0.20 and delta = 0.25) over 1 <= h <= B_{0.11}
    nh3_d20: usize,
    nh2_d20: usize,
    cheb2_3_d20: f64,
    cheb4_3_d20: f64,
    schur_ll_d20: f64,
    schur_hl_d20: f64,
    schur_lh_d20: f64,
    schur_hh_d20: f64,
    schur_ll_d25: f64,
    schur_hl_d25: f64,
    schur_lh_d25: f64,
    schur_hh_d25: f64,
    l8_tame_d25: f64,
}

fn fit_exponent(xs: &[f64], ys: &[f64]) -> (f64, f64) {
    // Fit log2(y) = a - c * L_1 => returns (c, r_squared)
    let n = xs.len() as f64;
    let mx = xs.iter().sum::<f64>() / n;
    let logy: Vec<f64> = ys.iter().map(|&y| y.log2()).collect();
    let my = logy.iter().sum::<f64>() / n;
    let mut num = 0.0;
    let mut den = 0.0;
    let mut sst = 0.0;
    for i in 0..xs.len() {
        let dx = xs[i] - mx;
        let dy = logy[i] - my;
        num += dx * dy;
        den += dx * dx;
        sst += dy * dy;
    }
    let slope = num / den;
    let intercept = my - slope * mx;
    let mut ssr = 0.0;
    for i in 0..xs.len() {
        let pred = intercept + slope * xs[i];
        let e = logy[i] - pred;
        ssr += e * e;
    }
    let r2 = if sst > 0.0 { 1.0 - ssr / sst } else { 1.0 };
    (-slope, r2)
}

fn main() {
    let t0 = Instant::now();
    let n_th = 8usize;
    let c_mult = 4usize;
    let mut results: Vec<ShellResult> = Vec::new();

    println!("=== TRACK X1: MULTI-THREADED COSET-DECOUPLING & HEAVY/LIGHT CENSUS (L_1 = 10..22) ===");

    for l1 in 10usize..=22 {
        let ts = Instant::now();
        let r1 = ((l1 as f64) * 2.0f64.ln() / 3.0f64.ln()).ceil() as usize;
        let mut p3_pows = vec![1u128; r1 + 2];
        for i in 1..=r1 + 1 { p3_pows[i] = p3_pows[i - 1] * 3; }
        let p3 = p3_pows[r1] as usize;
        let p2 = 1usize << l1;
        let p2_half = p2 >> 1;
        let ov1: usize = if (p3 as u128) > 2 * (p2 as u128) { 1 } else { 0 };

        let mut inv3_pows = vec![1u128; r1 + 2];
        let inv3_1 = mod_inv(3, p2 as u128);
        for i in 1..=r1 + 1 {
            inv3_pows[i] = (inv3_pows[i - 1] * inv3_1) & ((p2 as u128) - 1);
        }
        let inv2_shift = mod_inv(mod_pow(2, (2 * l1 + ov1) as u128, p3 as u128), p3 as u128);
        let inv3_r1 = mod_inv((p3 as u128) % (p2 as u128), p2 as u128);

        // 1. Parallel full DP tables Phi_3[0..P_3] and Phi_2[0..P_2]
        let chunk3 = (p3 + n_th - 1) / n_th;
        let mut h3 = Vec::new();
        for t in 0..n_th {
            let st = t * chunk3;
            let en = ((t + 1) * chunk3).min(p3);
            if st >= en { continue; }
            let p3p = p3_pows.clone();
            h3.push(thread::spawn(move || {
                let mut out = Vec::with_capacity(en - st);
                for u in st..en { out.push(phi3_dp_point(l1, r1, u as u128, &p3p)); }
                out
            }));
        }
        let mut phi3_tab = Vec::with_capacity(p3);
        for h in h3 { phi3_tab.extend(h.join().unwrap()); }

        let chunk2 = (p2 + n_th - 1) / n_th;
        let mut h2 = Vec::new();
        for t in 0..n_th {
            let st = t * chunk2;
            let en = ((t + 1) * chunk2).min(p2);
            if st >= en { continue; }
            let inv3p = inv3_pows.clone();
            h2.push(thread::spawn(move || {
                let mut out = Vec::with_capacity(en - st);
                for v in st..en { out.push(phi2_dp_point(l1, r1, v as u128, &inv3p)); }
                out
            }));
        }
        let mut phi2_tab = Vec::with_capacity(p2);
        for h in h2 { phi2_tab.extend(h.join().unwrap()); }

        let b011 = (2.0f64.powf(0.11 * (l1 as f64)).floor() as usize).max(2);
        let b020 = (2.0f64.powf(0.20 * (l1 as f64)).floor() as usize).max(b011);
        let k0_max = c_mult * p3;
        let f_len = k0_max + b020 + 1;

        let phi3_arc = Arc::new(phi3_tab);
        let phi2_arc = Arc::new(phi2_tab);

        // 2. Compute exact f(k) for k = 1..K_0+B_{0.20}+1 and exact E_diag
        let chunk_k = (f_len + n_th - 1) / n_th;
        let mut hk = Vec::new();
        for t in 0..n_th {
            let st = t * chunk_k;
            let en = ((t + 1) * chunk_k).min(f_len);
            if st >= en { continue; }
            let p3a = phi3_arc.clone();
            let p2a = phi2_arc.clone();
            hk.push(thread::spawn(move || {
                let mut seq = Vec::with_capacity(en - st);
                let mut loc_e = 0.0f64;
                let mask2 = (p2 as u128) - 1;
                for idx in st..en {
                    let k = idx + 1;
                    let ku = k as u128;
                    let u3 = (((ku % (p3 as u128)) * inv2_shift) % (p3 as u128)) as usize;
                    let v2 = (((p2 as u128) - ((ku * inv3_r1) & mask2)) & mask2) as usize;
                    let prod = if u3 != 0 && (v2 % p2_half != 0) {
                        c_mul(p3a[u3], p2a[v2])
                    } else {
                        (0.0, 0.0)
                    };
                    if k <= k0_max { loc_e += c_abs2(prod); }
                    seq.push(prod);
                }
                (seq, loc_e)
            }));
        }
        let mut f_seq = Vec::with_capacity(f_len);
        let mut e_diag = 0.0f64;
        for hd in hk {
            let (s, e) = hd.join().unwrap();
            f_seq.extend(s);
            e_diag += e;
        }

        // Exact signed correlations A_{K_0}(h) for h = 1..=b020
        let mut a_true_vec = vec![(0.0, 0.0); b020 + 1];
        {
            let f_arc = Arc::new(f_seq);
            let mut ha = Vec::new();
            let hs: Vec<usize> = (1..=b020).collect();
            let ch_h = (hs.len() + n_th - 1) / n_th;
            for t in 0..n_th {
                let st = t * ch_h;
                let en = ((t + 1) * ch_h).min(hs.len());
                if st >= en { continue; }
                let fa = f_arc.clone();
                let h_sub = hs[st..en].to_vec();
                ha.push(thread::spawn(move || {
                    let mut out = Vec::with_capacity(h_sub.len());
                    for h in h_sub {
                        let mut s = (0.0, 0.0);
                        let lim = k0_max - h;
                        for idx in 0..lim {
                            s = c_add(s, c_mul_conj(fa[idx], fa[idx + h]));
                        }
                        out.push((h, s));
                    }
                    out
                }));
            }
            for hd in ha {
                for (h, val) in hd.join().unwrap() { a_true_vec[h] = val; }
            }
        }

        // 3. Radix-3 and Radix-2 FFTs for Schur(h) and Mechanism 3 Heavy/Light Decomposition
        let mut g3 = vec![0.0f64; p3];
        let mut l2_3 = 0.0f64;
        let mut l4_3 = 0.0f64;
        for u in 1..p3 {
            let v = c_abs2(phi3_arc[u]);
            g3[u] = v;
            l2_3 += v;
            l4_3 += v * v;
        }
        let mut g2 = vec![0.0f64; p2_half];
        for v in 1..p2_half {
            g2[v] = c_abs2(phi2_arc[v]);
        }
        let m3_all = circular_corr_radix3(&g3, &g3, r1);
        let m2_all = circular_corr_radix2(&g2, &g2, l1 - 1);
        let ceil_m2 = ((c_mult as f64) * (p3 as f64) / (p2_half as f64)).ceil();

        // Mechanism 3 at delta = 0.20 and delta = 0.25
        let tau20 = 2.0f64.powf(-0.20 * (l1 as f64));
        let tau20_sq = tau20 * tau20;
        let mut g3_l_20 = vec![0.0f64; p3];
        let mut g3_h_20 = vec![0.0f64; p3];
        let mut nh3_d20 = 0usize;
        for u in 1..p3 {
            if g3[u] > tau20_sq { g3_h_20[u] = g3[u]; nh3_d20 += 1; }
            else { g3_l_20[u] = g3[u]; }
        }
        let mut g2_l_20 = vec![0.0f64; p2_half];
        let mut g2_h_20 = vec![0.0f64; p2_half];
        let mut nh2_d20 = 0usize;
        for v in 1..p2_half {
            if g2[v] > tau20_sq { g2_h_20[v] = g2[v]; nh2_d20 += 1; }
            else { g2_l_20[v] = g2[v]; }
        }
        let m3_ll_20 = circular_corr_radix3(&g3_l_20, &g3_l_20, r1);
        let m3_hh_20 = circular_corr_radix3(&g3_h_20, &g3_h_20, r1);
        let m2_ll_20 = circular_corr_radix2(&g2_l_20, &g2_l_20, l1 - 1);
        let m2_hh_20 = circular_corr_radix2(&g2_h_20, &g2_h_20, l1 - 1);

        let tau25 = 2.0f64.powf(-0.25 * (l1 as f64));
        let tau25_sq = tau25 * tau25;
        let mut g3_l_25 = vec![0.0f64; p3];
        let mut g3_h_25 = vec![0.0f64; p3];
        for u in 1..p3 {
            if g3[u] > tau25_sq { g3_h_25[u] = g3[u]; } else { g3_l_25[u] = g3[u]; }
        }
        let mut g2_l_25 = vec![0.0f64; p2_half];
        let mut g2_h_25 = vec![0.0f64; p2_half];
        for v in 1..p2_half {
            if g2[v] > tau25_sq { g2_h_25[v] = g2[v]; } else { g2_l_25[v] = g2[v]; }
        }
        let m3_ll_25 = circular_corr_radix3(&g3_l_25, &g3_l_25, r1);
        let m3_hh_25 = circular_corr_radix3(&g3_h_25, &g3_h_25, r1);
        let m2_ll_25 = circular_corr_radix2(&g2_l_25, &g2_l_25, l1 - 1);
        let m2_hh_25 = circular_corr_radix2(&g2_h_25, &g2_h_25, l1 - 1);

        // Light L^8 diagonal taming factor on Base 2 at h = 1, delta = 0.25
        let dv1_half = (((p2 as u128) - (inv3_r1 & ((p2 as u128) - 1))) as usize) % p2_half;
        let mut l8_raw = 0.0f64;
        let mut l8_ll = 0.0f64;
        for v in 1..p2_half {
            let vh = (v + dv1_half) % p2_half;
            let p_raw = g2[v] * g2[vh];
            l8_raw += p_raw * p_raw;
            let p_ll = g2_l_25[v] * g2_l_25[vh];
            l8_ll += p_ll * p_ll;
        }
        let l8_tame_d25 = l8_raw / l8_ll.max(1e-35);

        // 4. Build Mechanism 1 tables for a0_25, a0_33, a0_50 (deduplicating equal a0 values)
        let a0_25 = ((0.25 * (r1 as f64)).floor() as usize).max(1).min(r1 - 1);
        let a0_33 = (r1 / 3).max(1).min(r1 - 1);
        let a0_50 = (r1 / 2).max(1).min(r1 - 1);
        let mut uniq_a0 = vec![a0_25, a0_33, a0_50];
        uniq_a0.sort();
        uniq_a0.dedup();

        let mut m1_res_map: Vec<(usize, Vec<BoundQuad>)> = Vec::new();
        for &a0 in &uniq_a0 {
            let tab1 = Arc::new(build_mech1_tables(l1, r1, a0, &p3_pows, inv2_shift, n_th));
            let hs: Vec<usize> = (1..=b020).collect();
            let ch_h = (hs.len() + n_th - 1) / n_th;
            let mut hh = Vec::new();
            for t in 0..n_th {
                let st = t * ch_h;
                let en = ((t + 1) * ch_h).min(hs.len());
                if st >= en { continue; }
                let t1 = tab1.clone();
                let p2a = phi2_arc.clone();
                let h_sub = hs[st..en].to_vec();
                hh.push(thread::spawn(move || {
                    let mut out = Vec::with_capacity(h_sub.len());
                    for h in h_sub {
                        let bq = eval_mech1_shift(&t1, h, p3, p2, p2_half, k0_max, c_mult, inv2_shift, inv3_r1, &p2a);
                        out.push((h, bq));
                    }
                    out
                }));
            }
            let mut vec_h = vec![BoundQuad::default(); b020 + 1];
            for hd in hh {
                for (h, bq) in hd.join().unwrap() { vec_h[h] = bq; }
            }
            // Self-verify exact identity on h = 1 to < 1e-10 relative to E_diag!
            let err1 = c_abs(c_sub((vec_h[1].recon_re, vec_h[1].recon_im), a_true_vec[1])) / e_diag;
            assert!(err1 < 1e-10, "M1 identity error at L1={}, a0={}: {:.3e}", l1, a0, err1);
            m1_res_map.push((a0, vec_h));
        }

        // 5. Build Mechanism 2 tables for s0_25, s0_33, s0_50 (deduplicating equal s0 values)
        let s0_25 = ((0.25 * (l1 as f64)).floor() as usize).max(2).min(l1 - 1);
        let s0_33 = (l1 / 3).max(2).min(l1 - 1);
        let s0_50 = (l1 / 2).max(2).min(l1 - 1);
        let mut uniq_s0 = vec![s0_25, s0_33, s0_50];
        uniq_s0.sort();
        uniq_s0.dedup();

        let mut m2_res_map: Vec<(usize, Vec<BoundQuad>)> = Vec::new();
        for &s0 in &uniq_s0 {
            let tab2 = Arc::new(build_mech2_tables(l1, r1, s0, &inv3_pows, inv3_r1, n_th));
            let hs: Vec<usize> = (1..=b020).collect();
            let ch_h = (hs.len() + n_th - 1) / n_th;
            let mut hh = Vec::new();
            for t in 0..n_th {
                let st = t * ch_h;
                let en = ((t + 1) * ch_h).min(hs.len());
                if st >= en { continue; }
                let t2 = tab2.clone();
                let p3a = phi3_arc.clone();
                let h_sub = hs[st..en].to_vec();
                hh.push(thread::spawn(move || {
                    let mut out = Vec::with_capacity(h_sub.len());
                    for h in h_sub {
                        let bq = eval_mech2_shift(&t2, h, p3, p2, p2_half, k0_max, inv2_shift, inv3_r1, &p3a);
                        out.push((h, bq));
                    }
                    out
                }));
            }
            let mut vec_h = vec![BoundQuad::default(); b020 + 1];
            for hd in hh {
                for (h, bq) in hd.join().unwrap() { vec_h[h] = bq; }
            }
            let err2 = c_abs(c_sub((vec_h[1].recon_re, vec_h[1].recon_im), a_true_vec[1])) / e_diag;
            assert!(err2 < 1e-10, "M2 identity error at L1={}, s0={}: {:.3e}", l1, s0, err2);
            m2_res_map.push((s0, vec_h));
        }

        let get_m1 = |a_target: usize| -> &Vec<BoundQuad> {
            &m1_res_map.iter().find(|&&(a, _)| a == a_target).unwrap().1
        };
        let get_m2 = |s_target: usize| -> &Vec<BoundQuad> {
            &m2_res_map.iter().find(|&&(s, _)| s == s_target).unwrap().1
        };

        let m1_25 = get_m1(a0_25);
        let m1_33 = get_m1(a0_33);
        let m1_50 = get_m1(a0_50);
        let m2_25 = get_m2(s0_25);
        let m2_33 = get_m2(s0_33);
        let m2_50 = get_m2(s0_50);

        let mut sr = ShellResult {
            l1, r1, b011, b020, a0_25, a0_33, a0_50, s0_25, s0_33, s0_50,
            max_true_011: 0.0, fej_true_011: 0.0, max_schur_011: 0.0,
            m1_cs_25: 0.0, m1_tri_25: 0.0, m1_disp_25: 0.0, m1_drat_25: 0.0,
            m1_disp_33: 0.0, m1_disp_50: 0.0,
            m2_cs_25: 0.0, m2_tri_25: 0.0, m2_disp_25: 0.0, m2_drat_25: 0.0,
            m2_disp_33: 0.0, m2_disp_50: 0.0,
            hybrid_min_25: 0.0, hybrid_min_33: 0.0, hybrid_min_50: 0.0,
            fej_hybrid_25: 0.0, fej_hybrid_33: 0.0,
            max_schur_020: 0.0, m1_disp_25_020: 0.0, m2_disp_25_020: 0.0,
            hybrid_33_020: 0.0, hybrid_50_020: 0.0,
            nh3_d20, nh2_d20,
            cheb2_3_d20: l2_3 / tau20_sq,
            cheb4_3_d20: l4_3 / (tau20_sq * tau20_sq),
            schur_ll_d20: 0.0, schur_hl_d20: 0.0, schur_lh_d20: 0.0, schur_hh_d20: 0.0,
            schur_ll_d25: 0.0, schur_hl_d25: 0.0, schur_lh_d25: 0.0, schur_hh_d25: 0.0,
            l8_tame_d25,
        };

        for h in 1..=b020 {
            let du = ((((h % p3) as u128) * inv2_shift) % (p3 as u128)) as usize;
            let dv_h = (((p2 as u128) - (((h as u128) * inv3_r1) & ((p2 as u128) - 1))) as usize) % p2_half;
            let schur = ((c_mult as f64) * m3_all[du] * ceil_m2 * m2_all[dv_h]).sqrt() / e_diag;

            let d1_25 = m1_25[h].disp / e_diag;
            let d1_33 = m1_33[h].disp / e_diag;
            let d1_50 = m1_50[h].disp / e_diag;
            let d2_25 = m2_25[h].disp / e_diag;
            let d2_33 = m2_33[h].disp / e_diag;
            let d2_50 = m2_50[h].disp / e_diag;

            sr.max_schur_020 = sr.max_schur_020.max(schur);
            sr.m1_disp_25_020 = sr.m1_disp_25_020.max(d1_25);
            sr.m2_disp_25_020 = sr.m2_disp_25_020.max(d2_25);
            sr.hybrid_33_020 = sr.hybrid_33_020.max(d1_33.min(d2_33));
            sr.hybrid_50_020 = sr.hybrid_50_020.max(d1_50.min(d2_50));

            if h <= b011 {
                let tr = c_abs(a_true_vec[h]) / e_diag;
                sr.max_true_011 = sr.max_true_011.max(tr);
                sr.max_schur_011 = sr.max_schur_011.max(schur);
                sr.m1_cs_25 = sr.m1_cs_25.max(m1_25[h].cs_ell / e_diag);
                sr.m1_tri_25 = sr.m1_tri_25.max(m1_25[h].tri / e_diag);
                if d1_25 >= sr.m1_disp_25 {
                    sr.m1_disp_25 = d1_25;
                    sr.m1_drat_25 = m1_25[h].disp / m1_25[h].disp_diag.max(1e-35);
                }
                sr.m1_disp_33 = sr.m1_disp_33.max(d1_33);
                sr.m1_disp_50 = sr.m1_disp_50.max(d1_50);

                sr.m2_cs_25 = sr.m2_cs_25.max(m2_25[h].cs_ell / e_diag);
                sr.m2_tri_25 = sr.m2_tri_25.max(m2_25[h].tri / e_diag);
                if d2_25 >= sr.m2_disp_25 {
                    sr.m2_disp_25 = d2_25;
                    sr.m2_drat_25 = m2_25[h].disp / m2_25[h].disp_diag.max(1e-35);
                }
                sr.m2_disp_33 = sr.m2_disp_33.max(d2_33);
                sr.m2_disp_50 = sr.m2_disp_50.max(d2_50);

                sr.hybrid_min_25 = sr.hybrid_min_25.max(d1_25.min(d2_25));
                sr.hybrid_min_33 = sr.hybrid_min_33.max(d1_33.min(d2_33));
                sr.hybrid_min_50 = sr.hybrid_min_50.max(d1_50.min(d2_50));

                // Mechanism 3 sectors
                let m3_hl_20 = (m3_all[du] - m3_ll_20[du] - m3_hh_20[du]).max(0.0);
                let m2_hl_20 = (m2_all[dv_h] - m2_ll_20[dv_h] - m2_hh_20[dv_h]).max(0.0);
                sr.schur_ll_d20 = sr.schur_ll_d20.max(((c_mult as f64) * m3_ll_20[du] * ceil_m2 * m2_ll_20[dv_h]).sqrt() / e_diag);
                sr.schur_hl_d20 = sr.schur_hl_d20.max(((c_mult as f64) * (m3_hl_20 + m3_hh_20[du]) * ceil_m2 * m2_ll_20[dv_h]).sqrt() / e_diag);
                sr.schur_lh_d20 = sr.schur_lh_d20.max(((c_mult as f64) * m3_ll_20[du] * ceil_m2 * (m2_hl_20 + m2_hh_20[dv_h])).sqrt() / e_diag);
                sr.schur_hh_d20 = sr.schur_hh_d20.max(((c_mult as f64) * (m3_hl_20 + m3_hh_20[du]) * ceil_m2 * (m2_hl_20 + m2_hh_20[dv_h])).sqrt() / e_diag);

                let m3_hl_25 = (m3_all[du] - m3_ll_25[du] - m3_hh_25[du]).max(0.0);
                let m2_hl_25 = (m2_all[dv_h] - m2_ll_25[dv_h] - m2_hh_25[dv_h]).max(0.0);
                sr.schur_ll_d25 = sr.schur_ll_d25.max(((c_mult as f64) * m3_ll_25[du] * ceil_m2 * m2_ll_25[dv_h]).sqrt() / e_diag);
                sr.schur_hl_d25 = sr.schur_hl_d25.max(((c_mult as f64) * (m3_hl_25 + m3_hh_25[du]) * ceil_m2 * m2_ll_25[dv_h]).sqrt() / e_diag);
                sr.schur_lh_d25 = sr.schur_lh_d25.max(((c_mult as f64) * m3_ll_25[du] * ceil_m2 * (m2_hl_25 + m2_hh_25[dv_h])).sqrt() / e_diag);
                sr.schur_hh_d25 = sr.schur_hh_d25.max(((c_mult as f64) * (m3_hl_25 + m3_hh_25[du]) * ceil_m2 * (m2_hl_25 + m2_hh_25[dv_h])).sqrt() / e_diag);
            }
            if h < b011 {
                let fw = (1.0 - (h as f64) / (b011 as f64)) / (b011 as f64);
                sr.fej_true_011 += fw * (c_abs(a_true_vec[h]) / e_diag);
                sr.fej_hybrid_25 += fw * d1_25.min(d2_25);
                sr.fej_hybrid_33 += fw * d1_33.min(d2_33);
            }
        }

        println!(
            "  [Shell L1={:2}, R1={:2}, B011={:2}, B020={:2}, {:.2}s] True={:.5} | Schur={:.3} | M1_Disp(.25/.33/.50)={:.4}/{:.4}/{:.4} | M2_Disp(.25/.33/.50)={:.4}/{:.4}/{:.4} | Hyb33={:.4}",
            l1, r1, b011, b020, ts.elapsed().as_secs_f64(),
            sr.max_true_011, sr.max_schur_011,
            sr.m1_disp_25, sr.m1_disp_33, sr.m1_disp_50,
            sr.m2_disp_25, sr.m2_disp_33, sr.m2_disp_50,
            sr.hybrid_min_33
        );
        results.push(sr);
    }

    println!("\n=== TABLE 1: PRIMARY MISSION WINDOW 1 <= h <= B_{{0.11}}(L_1) (MECHANISM 1 vs MECHANISM 2 vs HYBRID) ===");
    println!("L1 | R1 | B11 | a0(.25/.33/.50) | s0(.25/.33/.50) | TrueMax | Schur | M1_CS(.25) | M1_Tri(.25) | M1_Disp(.25)[DRat] | M1_Disp(.33/.50) | M2_CS(.25) | M2_Tri(.25) | M2_Disp(.25)[DRat] | M2_Disp(.33/.50) | HybMin(.25/.33/.50)");
    for r in &results {
        println!(
            "{:2} | {:2} | {:3} | {:2}/{:2}/{:2}        | {:2}/{:2}/{:2}        | {:7.5} | {:5.3} | {:10.4} | {:11.4} | {:10.4} [{:5.3}] | {:7.4} / {:6.4} | {:10.4} | {:11.4} | {:10.4} [{:5.3}] | {:7.4} / {:6.4} | {:6.4} / {:6.4} / {:6.4}",
            r.l1, r.r1, r.b011, r.a0_25, r.a0_33, r.a0_50, r.s0_25, r.s0_33, r.s0_50,
            r.max_true_011, r.max_schur_011,
            r.m1_cs_25, r.m1_tri_25, r.m1_disp_25, r.m1_drat_25, r.m1_disp_33, r.m1_disp_50,
            r.m2_cs_25, r.m2_tri_25, r.m2_disp_25, r.m2_drat_25, r.m2_disp_33, r.m2_disp_50,
            r.hybrid_min_25, r.hybrid_min_33, r.hybrid_min_50
        );
    }

    println!("\n=== TABLE 2: EXTENDED WINDOW 1 <= h <= B_{{0.20}}(L_1) & FEJER AVERAGES ON B_{{0.11}} ===");
    println!("L1 | B20 | Schur(B20) | M1_Disp25(B20) | M2_Disp25(B20) | Hyb33(B20) | Hyb50(B20) | FejTrue(B11) | FejHyb25(B11) | FejHyb33(B11)");
    for r in &results {
        println!(
            "{:2} | {:3} | {:10.4} | {:14.4} | {:14.4} | {:10.4} | {:10.4} | {:12.6} | {:13.5} | {:13.5}",
            r.l1, r.b020, r.max_schur_020, r.m1_disp_25_020, r.m2_disp_25_020,
            r.hybrid_33_020, r.hybrid_50_020, r.fej_true_011, r.fej_hybrid_25, r.fej_hybrid_33
        );
    }

    println!("\n=== TABLE 3: MECHANISM 3 HEAVY/LIGHT DECOMPOSITION OF SCHUR(h) & L^8 TAMING (1 <= h <= B_{{0.11}}) ===");
    println!("L1 | |H3(.20)| <= L2Cheb / L4Cheb | |H2(.20)| | Schur(.20)[LL / HL / LH / HH] | Schur(.25)[LL / HL / LH / HH] | L8_Tame(.25)");
    for r in &results {
        println!(
            "{:2} | {:8} <= {:8.1} / {:8.1} | {:8} | {:6.4} / {:6.4} / {:6.4} / {:6.4} | {:6.4} / {:6.4} / {:6.4} / {:6.4} | {:10.1}x",
            r.l1, r.nh3_d20, r.cheb2_3_d20, r.cheb4_3_d20, r.nh2_d20,
            r.schur_ll_d20, r.schur_hl_d20, r.schur_lh_d20, r.schur_hh_d20,
            r.schur_ll_d25, r.schur_hl_d25, r.schur_lh_d25, r.schur_hh_d25,
            r.l8_tame_d25
        );
    }

    // Fit empirical exponents Bound / E_diag ~ A * 2^{-c * L_1} over L_1 = 10..22 and L_1 = 14..22!
    let xs_all: Vec<f64> = results.iter().map(|r| r.l1 as f64).collect();
    let xs_hi: Vec<f64> = results.iter().filter(|r| r.l1 >= 14).map(|r| r.l1 as f64).collect();

    let metrics: Vec<(&str, Vec<f64>)> = vec![
        ("True |A_{K0}(h)| / E_diag", results.iter().map(|r| r.max_true_011).collect()),
        ("Schur(h) / E_diag", results.iter().map(|r| r.max_schur_011).collect()),
        ("M1_CS_ell(eta=0.25) / E_diag", results.iter().map(|r| r.m1_cs_25).collect()),
        ("M1_Tri(eta=0.25) / E_diag", results.iter().map(|r| r.m1_tri_25).collect()),
        ("M1_Disp(eta=0.25) / E_diag", results.iter().map(|r| r.m1_disp_25).collect()),
        ("M1_Disp(eta=1/3) / E_diag", results.iter().map(|r| r.m1_disp_33).collect()),
        ("M1_Disp(eta=0.50) / E_diag", results.iter().map(|r| r.m1_disp_50).collect()),
        ("M2_CS_ell(eta=0.25) / E_diag", results.iter().map(|r| r.m2_cs_25).collect()),
        ("M2_Tri(eta=0.25) / E_diag", results.iter().map(|r| r.m2_tri_25).collect()),
        ("M2_Disp(eta=0.25) / E_diag", results.iter().map(|r| r.m2_disp_25).collect()),
        ("M2_Disp(eta=1/3) / E_diag", results.iter().map(|r| r.m2_disp_33).collect()),
        ("M2_Disp(eta=0.50) / E_diag", results.iter().map(|r| r.m2_disp_50).collect()),
        ("Hybrid min(M1,M2)(eta=0.25)", results.iter().map(|r| r.hybrid_min_25).collect()),
        ("Hybrid min(M1,M2)(eta=1/3)", results.iter().map(|r| r.hybrid_min_33).collect()),
        ("Hybrid min(M1,M2)(eta=0.50)", results.iter().map(|r| r.hybrid_min_50).collect()),
        ("Fejer Avg Hybrid(eta=0.25)", results.iter().map(|r| r.fej_hybrid_25).collect()),
        ("Fejer Avg Hybrid(eta=1/3)", results.iter().map(|r| r.fej_hybrid_33).collect()),
    ];

    println!("\n=== MEASURED EXPONENTIAL DECAY FITS: Bound / E_diag ~ A * 2^{{-c * L_1}} ===");
    println!("{:<32} | c (L1=10..22) [R^2]   | c (L1=14..22) [R^2]", "Bound / Quantity");
    for (name, vals) in &metrics {
        let (c_all, r2_all) = fit_exponent(&xs_all, vals);
        let vals_hi: Vec<f64> = results.iter().zip(vals.iter()).filter(|(r, _)| r.l1 >= 14).map(|(_, &v)| v).collect();
        let (c_hi, r2_hi) = fit_exponent(&xs_hi, &vals_hi);
        println!("{:<32} | {:+8.4} [{:5.3}]     | {:+8.4} [{:5.3}]", name, c_all, r2_all, c_hi, r2_hi);
    }

    println!("\nTotal elapsed time: {:.2}s", t0.elapsed().as_secs_f64());
}
