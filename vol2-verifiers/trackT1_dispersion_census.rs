// Track T1 — Multi-Threaded Prime-Power-Lag Coset Dispersion & Shifted-L8 Census (`L_1 = 10..23`)
//
// Machine-verifies and measures across all 14 shells L_1 = 10..23 (up to P_3 = 3^15 = 14,348,907,
// P_2 = 2^23 = 8,388,608, K_0 = 57,395,628, 10 threads, zero unsafe):
//
// 1. Theorem T1.1(a)-(b) Exact Coset-Wise & Zero-Wraparound Parseval Audits:
//    - Exact v_0-wise coset Parseval identity on Phi_2^{bot}:
//      max_{v_0, j_*} |sum_{ell=0}^{2^{s_0-1}-1} |Phi_2^{bot}(v_0 + ell*q_2; j_*)|^2 - 2^{s_0-1}/binom(s_0-1, j_*)|
//    - Exact Base-3 top-layer zero-wraparound full-torus Parseval error and coset collision factor kappa_{3,top}^{max}.
//
// 2. Theorem T1.1(c)-(d) Unconditional Zero-Baker Analytical Upper Bounds on Diag(D_1) & Diag(D_2)
//    over 1 <= h <= B_{0.11}(L_1) = max(2, floor(2^{0.1102 L_1})):
//    - True Bilinear Dispersion Disp_1, Disp_2 and Punctured Reduced-Axis Dispersion PuncDisp_1, PuncDisp_2
//      (isolating the <= 2 reduced-torus axis leaders u_0 in {0, -Delta_3} / v_0 in {0, -Delta_2}).
//    - Pure 1D Single-Axis Zero-Baker Diagonal Bounds (with ZERO cross-axis pairing):
//      (i)  PairSplit_Opt: Optimized 2-threshold Pair-Product Heavy/Light Split (LL + LH + HL + single-axis HH),
//      (ii) HL_1D: Rigorous 512-bin Monotone-Envelope Hardy-Littlewood 1D Single-Axis Rearrangement Bound.
//      Tests directly whether the pure single-axis Zero-Baker diagonal bound itself beats 2^{-0.1102 L_1}!
//
// 3. Theorem T1.2 Exact 4-Sector Z/QZ Dual-Frequency Completion & Prime-Power-Lag OffDiag Scaling:
//    - Exact decomposition OffDiag(D_alpha) = OffDiag^{(m=0)} + OffDiag^{(pure-2)} + OffDiag^{(pure-3)} + OffDiag^{(mixed)},
//      self-verified against D_alpha - Diag(D_alpha) to < 1e-9 relative error on every shell.
//    - Exact signed ratio |OffDiag(D_alpha)| / Diag(D_alpha) (testing O(1 / sqrt(q_alpha))) AND
//      unsigned prime-power-lag ratio sum_{ell_1 != ell_2} |S_{off}(ell_1, ell_2)| / Diag(D_alpha)
//      (testing O(N_ell / sqrt(q_alpha)) decay in the strict Linnik regime eta < 1/3).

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

fn circular_corr_complex_radix2(g1: &[C64], g2: &[C64], k_bits: usize) -> Vec<C64> {
    // Out[delta] = sum_{x=0}^{N-1} g1[x] * conj(g2[(x + delta) % N])
    // Note: let h1 = g1, h2 = conj(g2). sum_x h1[x] h2[x+d] = FFT_forward(conj(H1) * H2 / N)[d]
    let n = g1.len();
    let mut b1 = g1.to_vec();
    let mut b2: Vec<C64> = g2.iter().map(|&(r, im)| (r, -im)).collect();
    fft_radix2(&mut b1, k_bits);
    fft_radix2(&mut b2, k_bits);
    let inv_n = 1.0 / (n as f64);
    let mut prod: Vec<C64> = b1.into_iter().zip(b2.into_iter())
        .map(|(z1, z2)| c_scale(c_mul((z1.0, -z1.1), z2), inv_n))
        .collect();
    fft_radix2(&mut prod, k_bits);
    prod
}

fn circular_corr_complex_radix3(g1: &[C64], g2: &[C64], r_trits: usize) -> Vec<C64> {
    let n = g1.len();
    let mut b1 = g1.to_vec();
    let mut b2: Vec<C64> = g2.iter().map(|&(r, im)| (r, -im)).collect();
    fft_radix3(&mut b1, r_trits);
    fft_radix3(&mut b2, r_trits);
    let inv_n = 1.0 / (n as f64);
    let mut prod: Vec<C64> = b1.into_iter().zip(b2.into_iter())
        .map(|(z1, z2)| c_scale(c_mul((z1.0, -z1.1), z2), inv_n))
        .collect();
    fft_radix3(&mut prod, r_trits);
    prod
}

// 512-bin logarithmic 1D marginal histogram for fast, 100% rigorous Zero-Baker single-axis bounds!
// Bin b in 0..N_BINS covers u = |G|^2 in (2^{-(b+1)*STEP}, 2^{-b*STEP}] (with bin 0 covering > 2^{-STEP},
// capped by exact observed max_val in bin 0; bin N_BINS-1 covering <= 2^{-(N_BINS-1)*STEP}).
const N_BINS: usize = 512;
const BIN_STEP: f64 = 0.25; // 0.25 bits in |G|^2 => covers down to 2^{-128}

#[derive(Clone)]
struct MarginalHist1D {
    counts: Vec<usize>,
    sum_u: Vec<f64>,   // sum of u = |G|^2 in bin
    sum_u2: Vec<f64>,  // sum of u^2 = |G|^4 in bin
    bin_cap: Vec<f64>, // rigorous upper cap on u in bin (exact max observed in that bin!)
    total_u: f64,
    max_u: f64,
}

impl MarginalHist1D {
    fn from_sq_array(vals_sq: &[f64], mult: usize) -> Self {
        let mut counts = vec![0usize; N_BINS];
        let mut sum_u = vec![0.0f64; N_BINS];
        let mut sum_u2 = vec![0.0f64; N_BINS];
        let mut bin_cap = vec![0.0f64; N_BINS];
        let mut total_u = 0.0f64;
        let mut max_u = 0.0f64;
        let inv_step = 1.0 / BIN_STEP;

        for &u in vals_sq {
            if u <= 0.0 { continue; }
            let b = if u >= 1.0 {
                0usize
            } else {
                let lg = -u.log2();
                if lg <= 0.0 { 0 } else { ((lg * inv_step).floor() as usize).min(N_BINS - 1) }
            };
            let um = (mult as f64) * u;
            counts[b] += mult;
            sum_u[b] += um;
            sum_u2[b] += um * u;
            if u > bin_cap[b] { bin_cap[b] = u; }
            if u > max_u { max_u = u; }
            total_u += um;
        }
        MarginalHist1D { counts, sum_u, sum_u2, bin_cap, total_u, max_u }
    }

    // 1. Rigorous 1D Hardy-Littlewood Rearrangement Upper Bound on sum_{k=1}^{N} A(u_k)^2 B(v_k)^2:
    //    Match top elements of A and B bin-by-bin in decreasing order; inside an overlap of size dm
    //    between bin i of A (all entries <= bin_cap_A[i]) and bin j of B (all entries <= bin_cap_B[j]),
    //    each paired product is <= bin_cap_A[i] * bin_cap_B[j]!
    //    Even tighter: on the full bin consumption, sum_{r in slice} a_r b_r <= bin_cap_B[j] * (remaining mass_A)
    //    and <= bin_cap_A[i] * (remaining mass_B); tracking exact cap*dm is already within < 2^(0.25/2) = 1.09x of exact sort!
    fn rigorous_hl_bound(&self, other: &MarginalHist1D, max_pairs: usize) -> f64 {
        let mut ia = 0usize;
        let mut ib = 0usize;
        let mut rem_a = self.counts[0];
        let mut rem_b = other.counts[0];
        let mut left = max_pairs;
        let mut acc = 0.0f64;

        while left > 0 && ia < N_BINS && ib < N_BINS {
            if rem_a == 0 {
                ia += 1;
                if ia < N_BINS { rem_a = self.counts[ia]; }
                continue;
            }
            if rem_b == 0 {
                ib += 1;
                if ib < N_BINS { rem_b = other.counts[ib]; }
                continue;
            }
            let take = rem_a.min(rem_b).min(left);
            acc += (take as f64) * self.bin_cap[ia] * other.bin_cap[ib];
            rem_a -= take;
            rem_b -= take;
            left -= take;
        }
        acc
    }

    // 2. Optimized 2-Threshold Pair-Product Heavy/Light Split Bound (Zero Baker, pure single-axis moments):
    //    Splits A = |G_A| at Theta_A (so u_A = A^2 at T_A = Theta_A^2) and B = |G_B| at Theta_B (u_B = B^2 at T_B = Theta_B^2).
    //    For split indices sa, sb in 0..=N_BINS (where bins < s are Heavy, bins >= s are Light):
    //      - LL: sqrt(sum_{b >= sa} sum_u2_A[b]) * sqrt(sum_{b >= sb} sum_u2_B[b])
    //      - LH: T_A_cap * (sum_{b < sb} sum_u_B[b])
    //      - HL: T_B_cap * (sum_{b < sa} sum_u_A[b])
    //      - HH: min(max_u_A * H_mass_B, max_u_B * H_mass_A, crt_factor * H_mass_A * H_mass_B)
    //    Note: crt_factor = 1.0 when domain length <= Q = P_3 * P_2' and 1D histograms have mult_A * mult_B accounted!
    //    Specifically, if mult_A = 1 and mult_B = 1 (as on M2 where P_2' < P_3!), each pair (u, v) occurs <= 1 time in {1..P_2'},
    //    so sum_{k in HH} A_k^2 B_k^2 <= (sum_{u in H_A} A(u)^2) * (sum_{v in H_B} B(v)^2) with crt_factor = 1.0!
    //    On M1 where k_1 in {1..P_3} <= Q, each pair (u, v) ALSO occurs <= 1 time in {1..P_3}, so dividing out mult_B:
    //    sum_{v in H_B, mult=1} B(v)^2 = H_mass_B / (mult_B as f64), hence crt_factor = 1.0 / (mult_B as f64)!
    fn optimal_pairsplit_bound(&self, other: &MarginalHist1D, crt_factor: f64) -> f64 {
        // Precompute heavy prefix sums of sum_u and light suffix sums of sum_u2 (sampled every 4 bins = 1 bit step)
        let mut h_mass_a = vec![0.0f64; N_BINS + 1];
        for i in 0..N_BINS { h_mass_a[i + 1] = h_mass_a[i] + self.sum_u[i]; }
        let mut l_u2_a = vec![0.0f64; N_BINS + 1];
        for i in (0..N_BINS).rev() { l_u2_a[i] = l_u2_a[i + 1] + self.sum_u2[i]; }
        let mut l_cap_a = vec![0.0f64; N_BINS + 1];
        for i in (0..N_BINS).rev() { l_cap_a[i] = l_cap_a[i + 1].max(self.bin_cap[i]); }

        let mut h_mass_b = vec![0.0f64; N_BINS + 1];
        for i in 0..N_BINS { h_mass_b[i + 1] = h_mass_b[i] + other.sum_u[i]; }
        let mut l_u2_b = vec![0.0f64; N_BINS + 1];
        for i in (0..N_BINS).rev() { l_u2_b[i] = l_u2_b[i + 1] + other.sum_u2[i]; }
        let mut l_cap_b = vec![0.0f64; N_BINS + 1];
        for i in (0..N_BINS).rev() { l_cap_b[i] = l_cap_b[i + 1].max(other.bin_cap[i]); }

        let mut best = self.total_u * other.max_u;
        for sa in (0..=N_BINS).step_by(4) {
            let ha = h_mass_a[sa];
            let la_l4 = l_u2_a[sa].sqrt();
            let ta = l_cap_a[sa];
            for sb in (0..=N_BINS).step_by(4) {
                let hb = h_mass_b[sb];
                let lb_l4 = l_u2_b[sb].sqrt();
                let tb = l_cap_b[sb];

                let term_ll = la_l4 * lb_l4;
                let term_lh = ta * hb;
                let term_hl = tb * ha;
                let hh1 = self.max_u * hb;
                let hh2 = other.max_u * ha;
                let hh3 = crt_factor * ha * hb;
                let term_hh = hh1.min(hh2).min(hh3);
                let tot = term_ll + term_lh + term_hl + term_hh;
                if tot < best { best = tot; }
            }
        }
        best
    }
}

struct Mech1Tables {
    q3: usize,
    n_ell: usize,
    m_stars: Vec<usize>,
    p_weights: Vec<f64>,
    phi3_bot: Vec<Vec<C64>>,
    top_coset: Vec<Vec<C64>>,
    max_full_parseval_rel_err: f64,
    max_coset_kappa: f64,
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

    let min_ms = m_stars[0];
    let h_tops: Vec<f64> = m_stars.iter().map(|&ms| binom_f64(l0 - 1 - ms, a0)).collect();
    let n_tops_norm: Vec<f64> = h_tops.iter().map(|&ht| 1.0 / ht).collect();
    let chunk_k0 = (q3 + n_th - 1) / n_th;
    let mut ht = Vec::new();
    for t in 0..n_th {
        let st_k0 = t * chunk_k0;
        let en_k0 = ((t + 1) * chunk_k0).min(q3);
        if st_k0 >= en_k0 { continue; }
        let ms_vec = m_stars.clone();
        let norms = n_tops_norm.clone();
        let h_top_vec = h_tops.clone();
        let p3p = p3_pows.to_vec();
        ht.push(thread::spawn(move || {
            let len_seg = (en_k0 - st_k0) * n_ell;
            let mut local_c = vec![vec![(0.0, 0.0); len_seg]; ms_vec.len()];
            let mut sum_full = vec![0.0f64; ms_vec.len()];
            let mut max_kap = 0.0f64;
            let mut back = vec![(0.0, 0.0); a0 + 1];
            let mut coset_acc = vec![0.0f64; ms_vec.len()];

            for k0_idx in st_k0..en_k0 {
                let k0 = k0_idx + 1;
                for x in coset_acc.iter_mut() { *x = 0.0; }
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
                                let a2 = c_abs2(val);
                                sum_full[im] += a2;
                                coset_acc[im] += a2;
                            }
                        }
                    }
                }
                for im in 0..ms_vec.len() {
                    let kap = coset_acc[im] * h_top_vec[im] / (n_ell as f64);
                    if kap > max_kap { max_kap = kap; }
                }
            }
            (st_k0 * n_ell, local_c, sum_full, max_kap)
        }));
    }

    let mut top_coset = vec![vec![(0.0, 0.0); p3]; n_m];
    let mut total_full = vec![0.0f64; n_m];
    let mut max_coset_kappa = 0.0f64;
    for hd in ht {
        let (off, lc, sf, mk) = hd.join().unwrap();
        let seg = lc[0].len();
        for im in 0..n_m {
            top_coset[im][off..off + seg].copy_from_slice(&lc[im]);
            total_full[im] += sf[im];
        }
        if mk > max_coset_kappa { max_coset_kappa = mk; }
    }

    let zero_wrap = (q3 as u128) >= (1u128 << (l0 - r1));
    let mut max_full_parseval_rel_err = 0.0f64;
    if zero_wrap {
        for im in 0..n_m {
            let exact_l2 = (p3 as f64) / h_tops[im];
            let rel = (total_full[im] - exact_l2).abs() / exact_l2;
            if rel > max_full_parseval_rel_err { max_full_parseval_rel_err = rel; }
        }
    }

    Mech1Tables {
        q3, n_ell, m_stars, p_weights, phi3_bot, top_coset,
        max_full_parseval_rel_err, max_coset_kappa,
    }
}

struct Mech2Tables {
    q2: usize,
    n_ell_half: usize,
    q_weights: Vec<f64>,
    phi2_top: Vec<Vec<C64>>,
    bot_coset: Vec<Vec<C64>>,
    max_v0_parseval_err: f64,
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
    let mut bot_targets = Vec::with_capacity(n_j);
    for &js in &j_stars {
        let nb = binom_f64(s0 - 1, js);
        let nt = binom_f64(l1 - s0, (r2 - 1) - js);
        q_weights.push((nb * nt) / h_total);
        top_norms.push(1.0 / nt);
        bot_targets.push((n_ell_half as f64) / nb);
    }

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

    let chunk_k0 = (q2 + n_th - 1) / n_th;
    let mut hbot = Vec::new();
    for t in 0..n_th {
        let st_k0 = t * chunk_k0;
        let en_k0 = ((t + 1) * chunk_k0).min(q2);
        if st_k0 >= en_k0 { continue; }
        let js_vec = j_stars.clone();
        let b_targ = bot_targets.clone();
        let inv3p = inv3_pows.to_vec();
        hbot.push(thread::spawn(move || {
            let seg = (en_k0 - st_k0) * n_ell_half;
            let mut loc_c = vec![vec![(0.0, 0.0); seg]; js_vec.len()];
            let mut dp = vec![(0.0, 0.0); j_hi + 1];
            let mut coset_sum = vec![0.0f64; js_vec.len()];
            let mut max_err = 0.0f64;

            for k0_idx in st_k0..en_k0 {
                let k0 = k0_idx + 1;
                for x in coset_sum.iter_mut() { *x = 0.0; }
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
                        coset_sum[ij] += c_abs2(dp[js]);
                    }
                }
                for ij in 0..js_vec.len() {
                    let err = (coset_sum[ij] - b_targ[ij]).abs();
                    if err > max_err { max_err = err; }
                }
            }
            (st_k0 * n_ell_half, loc_c, max_err)
        }));
    }

    let mut bot_coset = vec![vec![(0.0, 0.0); p2_half]; n_j];
    let mut max_v0_parseval_err = 0.0f64;
    for hd in hbot {
        let (off, lc, me) = hd.join().unwrap();
        let seg = lc[0].len();
        for ij in 0..n_j {
            bot_coset[ij][off..off + seg].copy_from_slice(&lc[ij]);
        }
        if me > max_v0_parseval_err { max_v0_parseval_err = me; }
    }

    Mech2Tables { q2, n_ell_half, q_weights, phi2_top, bot_coset, max_v0_parseval_err }
}

#[derive(Clone, Copy, Default)]
struct ShiftMetrics {
    disp: f64,
    disp_diag: f64,
    punc_disp: f64,
    punc_disp_diag: f64,
    // Pure single-axis Zero-Baker diagonal bounds (substituted into PuncDisp_Diag):
    punc_diag_pairsplit: f64,
    punc_diag_hl1d: f64,
    // Weighted OffDiag / Diag ratios across (m1,m2) or (j1,j2)
    off_signed_over_diag: f64,
    recon_re: f64,
    recon_im: f64,
}

#[derive(Clone, Copy, Default)]
struct FourSectorOffDiag {
    diag_val: f64,
    off_true: C64,
    off_m0: C64,
    off_pure2: C64,
    off_pure3: C64,
    off_mixed: C64,
    unsigned_lag_sum: f64,
    max_single_lag: f64,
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
) -> ShiftMetrics {
    let q3 = tab.q3;
    let n_ell = tab.n_ell;
    let n_m = tab.p_weights.len();
    let mask2 = (p2 as u128) - 1;
    let dv = (((p2 as u128) - (((h as u128) * inv3_r1) & mask2)) & mask2) as usize;

    // 1. Build pure 1D Base-2 folded envelope M_{2,h}(v) on v in 0..p2_half:
    //    For any k_1 in 1..=P_3, G_2^{(C)}(k_1) equals sum_{c=0}^{C-1} G_{2,h}(v_2(k_1) - c) (if k_1 <= P_3 - h)
    //    or sum_{c=0}^{C-2} G_{2,h}(v_2(k_1) - c) (if k_1 > P_3 - h). Both are 100% pure 1D functions on Z/P_2'Z!
    let mut g2_1d = vec![(0.0f64, 0.0f64); p2_half];
    for v in 1..p2_half {
        let vkh = (v + dv) & (p2 - 1);
        if (vkh % p2_half) != 0 {
            g2_1d[v] = c_mul_conj(phi2_tab[v], phi2_tab[vkh]);
        }
    }
    let mut env2_sq = vec![0.0f64; p2_half];
    for v in 0..p2_half {
        let mut s_cm1 = (0.0f64, 0.0f64);
        for c_idx in 0..(c_mult - 1) {
            let vc = (v + p2_half - (c_idx % p2_half)) % p2_half;
            s_cm1 = c_add(s_cm1, g2_1d[vc]);
        }
        let vc_last = (v + p2_half - ((c_mult - 1) % p2_half)) % p2_half;
        let s_c = c_add(s_cm1, g2_1d[vc_last]);
        env2_sq[v] = c_abs2(s_c).max(c_abs2(s_cm1));
    }
    let mult_2_on_p3 = (p3 + p2_half - 1) / p2_half;
    let hist_b2 = MarginalHist1D::from_sq_array(&env2_sq, mult_2_on_p3);
    let crt_fac_m1 = 1.0 / (mult_2_on_p3 as f64);

    let mut g2_c_z = vec![(0.0f64, 0.0f64); p3];
    let mut g2_a2 = vec![0.0f64; p3];
    let mut u0_vec = vec![0usize; q3];
    let mut u0h_vec = vec![0usize; q3];

    for k0_idx in 0..q3 {
        let k0 = k0_idx + 1;
        u0_vec[k0_idx] = ((((k0 % p3) as u128) * inv2_shift) % (p3 as u128)) as usize % q3;
        u0h_vec[k0_idx] = (((((k0 + h) % p3) as u128) * inv2_shift) % (p3 as u128)) as usize % q3;
        let base = k0_idx * n_ell;
        for ell in 0..n_ell {
            let k1 = k0 + ell * q3;
            if (k1 % p3 == 0) || ((k1 + h) % p3 == 0) { continue; }
            let vk1 = (((p2 as u128) - (((k1 as u128) * inv3_r1) & mask2)) & mask2) as usize % p2_half;
            let lim_c = if k1 <= p3 - h { c_mult } else { c_mult - 1 };
            let mut sum_c = (0.0f64, 0.0f64);
            for c_idx in 0..lim_c {
                let vc = (vk1 + p2_half - (c_idx % p2_half)) % p2_half;
                sum_c = c_add(sum_c, g2_1d[vc]);
            }
            let _ = k0_max;
            g2_c_z[base + ell] = sum_c;
            g2_a2[base + ell] = c_abs2(sum_c);
        }
    }

    let mut k0_h_idx_tab = vec![0usize; q3];
    let mut ell_shift_tab = vec![0usize; q3];
    let mut is_axis_k0 = vec![false; q3];
    for k0_idx in 0..q3 {
        let k0 = k0_idx + 1;
        let tot = k0_idx + h;
        k0_h_idx_tab[k0_idx] = tot % q3;
        ell_shift_tab[k0_idx] = (tot / q3) % n_ell;
        if (k0 % q3 == 0) || ((k0 + h) % q3 == 0) {
            is_axis_k0[k0_idx] = true;
        }
    }

    let mut out = ShiftMetrics::default();
    let mut prod1 = vec![(0.0f64, 0.0f64); p3];
    let mut g3t_sq_1d = vec![0.0f64; p3];
    let mut w_off_num = 0.0f64;
    let mut w_off_den = 0.0f64;

    for im1 in 0..n_m {
        let top1 = &tab.top_coset[im1];
        for idx in 0..p3 {
            prod1[idx] = c_mul(top1[idx], g2_c_z[idx]);
        }
        let bot1 = &tab.phi3_bot[im1];

        for im2 in 0..n_m {
            let w12 = tab.p_weights[im1] * tab.p_weights[im2];
            let top2 = &tab.top_coset[im2];
            let bot2 = &tab.phi3_bot[im2];

            let mut sum_beta_sq = 0.0f64;
            let mut sum_beta_punc_sq = 0.0f64;
            let mut sum_i1_sq = 0.0f64;
            let mut sum_i1_punc_sq = 0.0f64;
            let mut sum_diag = 0.0f64;
            let mut sum_diag_punc = 0.0f64;
            let mut exc_axis = 0.0f64;
            let mut rec = (0.0f64, 0.0f64);

            for k0_idx in 0..q3 {
                let u0 = u0_vec[k0_idx];
                let u0h = u0h_vec[k0_idx];
                let beta = c_mul_conj(bot1[u0], bot2[u0h]);
                let beta_sq = c_abs2(beta);
                sum_beta_sq += beta_sq;

                let b1 = k0_idx * n_ell;
                let b2 = k0_h_idx_tab[k0_idx] * n_ell;
                let es = ell_shift_tab[k0_idx];

                let mut i1 = (0.0f64, 0.0f64);
                let mut d_loc = 0.0f64;

                for ell in 0..n_ell {
                    let ell2 = if ell + es < n_ell { ell + es } else { ell + es - n_ell };
                    i1 = c_add(i1, c_mul_conj(prod1[b1 + ell], top2[b2 + ell2]));
                    let g3_sq = c_abs2(top1[b1 + ell]) * c_abs2(top2[b2 + ell2]);
                    g3t_sq_1d[b1 + ell] = g3_sq;
                    d_loc += g3_sq * g2_a2[b1 + ell];
                }

                rec = c_add(rec, c_mul(beta, i1));
                let i1_sq = c_abs2(i1);
                sum_i1_sq += i1_sq;
                sum_diag += d_loc;

                if is_axis_k0[k0_idx] {
                    exc_axis += beta_sq.sqrt() * i1_sq.sqrt();
                } else {
                    sum_beta_punc_sq += beta_sq;
                    sum_i1_punc_sq += i1_sq;
                    sum_diag_punc += d_loc;
                }
            }

            // Pure 1D Single-Axis Zero-Baker bounds on Diag(D_1)!
            let hist_a3 = MarginalHist1D::from_sq_array(&g3t_sq_1d, 1);
            let diag_hl = hist_a3.rigorous_hl_bound(&hist_b2, p3);
            let diag_ps = hist_a3.optimal_pairsplit_bound(&hist_b2, crt_fac_m1);
            assert!(
                sum_diag_punc <= sum_diag && sum_diag <= diag_hl * (1.0 + 1e-9),
                "M1 HL bound violated: diag={:.6e} > hl={:.6e}", sum_diag, diag_hl
            );

            out.recon_re += w12 * rec.0;
            out.recon_im += w12 * rec.1;
            let b_l2 = sum_beta_sq.sqrt();
            let bp_l2 = sum_beta_punc_sq.sqrt();
            out.disp += w12 * b_l2 * sum_i1_sq.sqrt();
            out.disp_diag += w12 * b_l2 * sum_diag.sqrt();
            out.punc_disp += w12 * (exc_axis + bp_l2 * sum_i1_punc_sq.sqrt());
            out.punc_disp_diag += w12 * (exc_axis + bp_l2 * sum_diag_punc.sqrt());
            out.punc_diag_pairsplit += w12 * (exc_axis + bp_l2 * diag_ps.sqrt());
            out.punc_diag_hl1d += w12 * (exc_axis + bp_l2 * diag_hl.sqrt());

            w_off_num += w12 * (sum_i1_sq - sum_diag).abs();
            w_off_den += w12 * sum_diag;
        }
    }
    out.off_signed_over_diag = w_off_num / w_off_den.max(1e-35);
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
) -> ShiftMetrics {
    let q2 = tab.q2;
    let n_ell_h = tab.n_ell_half;
    let n_j = tab.q_weights.len();
    let mask2 = (p2 as u128) - 1;
    let q2_mask = q2 - 1;
    let n_bp = (k0_max - h + p2_half - 1) / p2_half;
    let r_rem = (k0_max - h) - (n_bp - 1) * p2_half;
    let du = ((((h % p3) as u128) * inv2_shift) % (p3 as u128)) as usize;
    let u_p2h = ((((p2_half % p3) as u128) * inv2_shift) % (p3 as u128)) as usize;

    // 1. Build pure 1D Base-3 folded envelope M_{3,h}(u) on u in 0..P_3 (exact multiplicity 1 since P_2' < P_3!):
    let mut g3_1d = vec![(0.0f64, 0.0f64); p3];
    for u in 1..p3 {
        let ukh = (u + du) % p3;
        if ukh != 0 {
            g3_1d[u] = c_mul_conj(phi3_tab[u], phi3_tab[ukh]);
        }
    }
    let mut h3_nbm1 = vec![(0.0f64, 0.0f64); p3];
    let mut h3_nb = vec![(0.0f64, 0.0f64); p3];
    let mut env3_sq = vec![0.0f64; p3];
    for u in 0..p3 {
        let mut s_m1 = (0.0f64, 0.0f64);
        let mut cur = u;
        for _ in 0..(n_bp - 1) {
            s_m1 = c_add(s_m1, g3_1d[cur]);
            cur += u_p2h;
            if cur >= p3 { cur -= p3; }
        }
        let s_m = c_add(s_m1, g3_1d[cur]);
        h3_nbm1[u] = s_m1;
        h3_nb[u] = s_m;
        env3_sq[u] = c_abs2(s_m).max(c_abs2(s_m1));
    }
    let hist_b3 = MarginalHist1D::from_sq_array(&env3_sq, 1);

    let mut g3_bp_z = vec![(0.0f64, 0.0f64); p2_half];
    let mut g3_a2 = vec![0.0f64; p2_half];
    let mut v0_vec = vec![0usize; q2];
    let mut v0h_vec = vec![0usize; q2];

    for k0_idx in 0..q2 {
        let k0 = k0_idx + 1;
        let vk0 = (((p2 as u128) - (((k0 as u128) * inv3_r1) & mask2)) & mask2) as usize;
        let vk0h = (((p2 as u128) - ((((k0 + h) as u128) * inv3_r1) & mask2)) & mask2) as usize;
        v0_vec[k0_idx] = vk0 & q2_mask;
        v0h_vec[k0_idx] = vk0h & q2_mask;

        let base = k0_idx * n_ell_h;
        for ell in 0..n_ell_h {
            let k2 = k0 + ell * q2;
            if (k2 % p2_half == 0) || ((k2 + h) % p2_half == 0) { continue; }
            let uk2 = ((((k2 % p3) as u128) * inv2_shift) % (p3 as u128)) as usize;
            let sum_bp = if k2 <= r_rem { h3_nb[uk2] } else { h3_nbm1[uk2] };
            g3_bp_z[base + ell] = sum_bp;
            g3_a2[base + ell] = c_abs2(sum_bp);
        }
    }

    let mut k0_h_idx_tab = vec![0usize; q2];
    let mut wrap_q_tab = vec![0usize; q2];
    let mut is_axis_k0 = vec![false; q2];
    for k0_idx in 0..q2 {
        let k0 = k0_idx + 1;
        let tot = k0_idx + h;
        k0_h_idx_tab[k0_idx] = tot % q2;
        wrap_q_tab[k0_idx] = tot / q2;
        if (k0 % q2 == 0) || ((k0 + h) % q2 == 0) {
            is_axis_k0[k0_idx] = true;
        }
    }

    let mut out = ShiftMetrics::default();
    let mut prod1 = vec![(0.0f64, 0.0f64); p2_half];
    let mut g2b_sq_1d = vec![0.0f64; p2_half];
    let mut w_off_num = 0.0f64;
    let mut w_off_den = 0.0f64;

    for ij1 in 0..n_j {
        let bot1 = &tab.bot_coset[ij1];
        for idx in 0..p2_half {
            prod1[idx] = c_mul(bot1[idx], g3_bp_z[idx]);
        }
        let top1 = &tab.phi2_top[ij1];

        for ij2 in 0..n_j {
            let qw12 = tab.q_weights[ij1] * tab.q_weights[ij2];
            let bot2 = &tab.bot_coset[ij2];
            let top2 = &tab.phi2_top[ij2];

            let mut sum_alpha_sq = 0.0f64;
            let mut sum_alpha_punc_sq = 0.0f64;
            let mut sum_i2_sq = 0.0f64;
            let mut sum_i2_punc_sq = 0.0f64;
            let mut sum_diag = 0.0f64;
            let mut sum_diag_punc = 0.0f64;
            let mut exc_axis = 0.0f64;
            let mut rec = (0.0f64, 0.0f64);

            for k0_idx in 0..q2 {
                let v0 = v0_vec[k0_idx];
                let v0h = v0h_vec[k0_idx];
                let alpha = c_mul_conj(top1[v0], top2[v0h]);
                let alpha_sq = c_abs2(alpha);
                sum_alpha_sq += alpha_sq;

                let b1 = k0_idx * n_ell_h;
                let b2 = k0_h_idx_tab[k0_idx] * n_ell_h;
                let wq = wrap_q_tab[k0_idx];

                let mut i2 = (0.0f64, 0.0f64);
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
                    let g2_sq = c_abs2(bot1[b1 + ell]) * c_abs2(b2_val);
                    g2b_sq_1d[b1 + ell] = g2_sq;
                    d_loc += g2_sq * g3_a2[b1 + ell];
                }

                rec = c_add(rec, c_mul(alpha, i2));
                let i2_sq = c_abs2(i2);
                sum_i2_sq += i2_sq;
                sum_diag += d_loc;

                if is_axis_k0[k0_idx] {
                    exc_axis += alpha_sq.sqrt() * i2_sq.sqrt();
                } else {
                    sum_alpha_punc_sq += alpha_sq;
                    sum_i2_punc_sq += i2_sq;
                    sum_diag_punc += d_loc;
                }
            }

            // Pure 1D Single-Axis Zero-Baker bounds on Diag(D_2) (both arrays have exact mult = 1 since P_2' < P_3!)
            let hist_a2 = MarginalHist1D::from_sq_array(&g2b_sq_1d, 1);
            let diag_hl = hist_a2.rigorous_hl_bound(&hist_b3, p2_half);
            let diag_ps = hist_a2.optimal_pairsplit_bound(&hist_b3, 1.0);
            assert!(
                sum_diag_punc <= sum_diag && sum_diag <= diag_hl * (1.0 + 1e-9),
                "M2 HL bound violated: diag={:.6e} > hl={:.6e}", sum_diag, diag_hl
            );

            out.recon_re += qw12 * rec.0;
            out.recon_im += qw12 * rec.1;
            let a_l2 = sum_alpha_sq.sqrt();
            let ap_l2 = sum_alpha_punc_sq.sqrt();
            out.disp += qw12 * a_l2 * sum_i2_sq.sqrt();
            out.disp_diag += qw12 * a_l2 * sum_diag.sqrt();
            out.punc_disp += qw12 * (exc_axis + ap_l2 * sum_i2_punc_sq.sqrt());
            out.punc_disp_diag += qw12 * (exc_axis + ap_l2 * sum_diag_punc.sqrt());
            out.punc_diag_pairsplit += qw12 * (exc_axis + ap_l2 * diag_ps.sqrt());
            out.punc_diag_hl1d += qw12 * (exc_axis + ap_l2 * diag_hl.sqrt());

            w_off_num += qw12 * (sum_i2_sq - sum_diag).abs();
            w_off_den += qw12 * sum_diag;
        }
    }
    out.off_signed_over_diag = w_off_num / w_off_den.max(1e-35);
    out
}

// Theorem T1.2 Exact 4-Sector Z/QZ Dual-Frequency Completion & Unsigned Lag-Sum Audit on Mechanism 2
// (at the dominant saddle-point index j_*^dom = argmax q(j_*), h = 1):
fn audit_four_sector_m2(
    tab: &Mech2Tables,
    l1: usize,
    r1: usize,
    h: usize,
    p3: usize,
    p2: usize,
    p2_half: usize,
    k0_max: usize,
    inv2_shift: u128,
    _inv3_r1: u128,
    phi3_tab: &[C64],
) -> FourSectorOffDiag {
    let q2 = tab.q2;
    let n_ell = tab.n_ell_half;
    let ij_dom = tab.q_weights
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .unwrap()
        .0;

    let n_bp = (k0_max - h + p2_half - 1) / p2_half;
    let r_rem = (k0_max - h) - (n_bp - 1) * p2_half;
    let ell_cut = (r_rem - 1) / q2;
    let k0_cut = r_rem - ell_cut * q2; // in 1..=q2

    let du = ((((h % p3) as u128) * inv2_shift) % (p3 as u128)) as usize;
    let u_p2h = ((((p2_half % p3) as u128) * inv2_shift) % (p3 as u128)) as usize;

    // 1. Build P_2'-periodic Base-2 array g2_per[x] = tilde_G_{2,h}^{bot}(v_2(x); j_dom, j_dom) on x in 0..p2_half
    //    Recall bot_coset[ij_dom][k0_idx * n_ell + ell] stores Phi_2^{bot}(v_2((k0_idx+1) + ell*q2)) for k2 in 1..=p2_half!
    let bot = &tab.bot_coset[ij_dom];
    let mut phi2_by_x = vec![(0.0f64, 0.0f64); p2_half];
    for k0_idx in 0..q2 {
        let k0 = k0_idx + 1;
        for ell in 0..n_ell {
            let k2 = k0 + ell * q2;
            phi2_by_x[k2 % p2_half] = bot[k0_idx * n_ell + ell];
        }
    }
    let mut g2_per = vec![(0.0f64, 0.0f64); p2_half];
    for x in 0..p2_half {
        let xh = x + h;
        if (x % p2_half == 0) || (xh % p2_half == 0) { continue; }
        let wraps = xh / p2_half;
        let mut b2 = phi2_by_x[xh % p2_half];
        if (wraps & 1) == 1 { b2 = (-b2.0, -b2.1); }
        g2_per[x] = c_mul_conj(phi2_by_x[x], b2);
    }
    // Exact full-torus circular correlation R2[delta] = sum_{x=0}^{P_2'-1} g2_per[x] conj(g2_per[(x + delta) % P_2'])
    let r2_corr = circular_corr_complex_radix2(&g2_per, &g2_per, l1 - 1);

    // 2. Build P_3-periodic Base-3 arrays on y in 0..p3:
    //    H_3^{(nb-1)}[y], H_3^{(nb)}[y], and single slice G_3^{(last)}[y] = G_{3,h}(u_3((nb-1)*P_2' + y))
    let mut g3_1d = vec![(0.0f64, 0.0f64); p3];
    for u in 1..p3 {
        let ukh = (u + du) % p3;
        if ukh != 0 { g3_1d[u] = c_mul_conj(phi3_tab[u], phi3_tab[ukh]); }
    }
    let mut h3_m1 = vec![(0.0f64, 0.0f64); p3];
    let mut h3_full = vec![(0.0f64, 0.0f64); p3];
    let mut g3_last = vec![(0.0f64, 0.0f64); p3];
    for y in 0..p3 {
        let uy = ((((y as u128) * inv2_shift)) % (p3 as u128)) as usize;
        let mut s = (0.0f64, 0.0f64);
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

    // Exact full-torus Radix-3 circular correlations for all needed pairs:
    let r3_ff = circular_corr_complex_radix3(&h3_full, &h3_full, r1);
    let r3_mm = circular_corr_complex_radix3(&h3_m1, &h3_m1, r1);
    let r3_fm = circular_corr_complex_radix3(&h3_full, &h3_m1, r1);
    let r3_lf = circular_corr_complex_radix3(&g3_last, &h3_full, r1);
    let r3_lm = circular_corr_complex_radix3(&g3_last, &h3_m1, r1);

    // 3. Direct D_2 and Diag(D_2) at (ij_dom, ij_dom)
    let mut d2_tot = 0.0f64;
    let mut diag_val = 0.0f64;
    for k0_idx in 0..q2 {
        let k0 = k0_idx + 1;
        let mut i2 = (0.0f64, 0.0f64);
        for ell in 0..n_ell {
            let k2 = k0 + ell * q2;
            let z2 = g2_per[k2 % p2_half];
            let z3 = if ell < ell_cut || (ell == ell_cut && k0 <= k0_cut) {
                h3_full[k2 % p3]
            } else {
                h3_m1[k2 % p3]
            };
            let p = c_mul(z2, z3);
            i2 = c_add(i2, p);
            diag_val += c_abs2(p);
        }
        d2_tot += c_abs2(i2);
    }
    let off_true = (d2_tot - diag_val, 0.0);

    // 4. Exact 4-Sector Z/QZ Dual-Frequency Completion & Unsigned Lag-Sum over all ell_1 != ell_2!
    let inv_p2h = 1.0 / (p2_half as f64);
    let inv_p3 = 1.0 / (p3 as f64);

    let mut off_m0 = (0.0f64, 0.0f64);
    let mut off_pure2 = (0.0f64, 0.0f64);
    let mut off_pure3 = (0.0f64, 0.0f64);
    let mut off_mixed = (0.0f64, 0.0f64);
    let mut unsigned_lag_sum = 0.0f64;
    let mut max_single_lag = 0.0f64;

    // Precompute prefix/full sums over k0 in 1..=q2 and 1..=k0_cut of F_2(k0; ell1, ell2) and F_3(k0; ell1, ell2)
    for ell1 in 0..n_ell {
        for ell2 in 0..n_ell {
            if ell1 == ell2 { continue; }
            let d2_mod = ((ell2 + n_ell - ell1) % n_ell) * q2;
            let f2_mean = c_scale(r2_corr[d2_mod], inv_p2h);

            // Base-3 base slice uses h3_full if ell < ell_cut, and h3_m1 if ell >= ell_cut!
            let d3_mod = ((ell2 as i64 - ell1 as i64) * (q2 as i64)).rem_euclid(p3 as i64) as usize;
            let f3_base_mean = match (ell1 < ell_cut, ell2 < ell_cut) {
                (true, true) => c_scale(r3_ff[d3_mod], inv_p3),
                (false, false) => c_scale(r3_mm[d3_mod], inv_p3),
                (true, false) => c_scale(r3_fm[d3_mod], inv_p3),
                (false, true) => {
                    let rev = (p3 - d3_mod) % p3;
                    let z = c_scale(r3_fm[rev], inv_p3);
                    (z.0, -z.1)
                }
            };

            let mut sum_f2_full = (0.0f64, 0.0f64);
            let mut sum_f3_base_full = (0.0f64, 0.0f64);
            let mut sum_prod_base_full = (0.0f64, 0.0f64);

            for k0 in 1..=q2 {
                let k_a = k0 + ell1 * q2;
                let k_b = k0 + ell2 * q2;
                let f2 = c_mul_conj(g2_per[k_a % p2_half], g2_per[k_b % p2_half]);
                let z3_a = if ell1 < ell_cut { h3_full[k_a % p3] } else { h3_m1[k_a % p3] };
                let z3_b = if ell2 < ell_cut { h3_full[k_b % p3] } else { h3_m1[k_b % p3] };
                let f3 = c_mul_conj(z3_a, z3_b);
                sum_f2_full = c_add(sum_f2_full, f2);
                sum_f3_base_full = c_add(sum_f3_base_full, f3);
                sum_prod_base_full = c_add(sum_prod_base_full, c_mul(f2, f3));
            }

            let q2f = q2 as f64;
            let m0_b = c_scale(c_mul(f2_mean, f3_base_mean), q2f);
            let p2_b = c_mul(f3_base_mean, c_sub(sum_f2_full, c_scale(f2_mean, q2f)));
            let p3_b = c_mul(f2_mean, c_sub(sum_f3_base_full, c_scale(f3_base_mean, q2f)));
            let mx_b = c_sub(sum_prod_base_full, c_add(m0_b, c_add(p2_b, p3_b)));

            let mut s_lag = sum_prod_base_full;
            off_m0 = c_add(off_m0, m0_b);
            off_pure2 = c_add(off_pure2, p2_b);
            off_pure3 = c_add(off_pure3, p3_b);
            off_mixed = c_add(off_mixed, mx_b);

            // Boundary sub-interval I_cut = 1..=k0_cut when ell1 == ell_cut or ell2 == ell_cut!
            if ell1 == ell_cut {
                let f3_cut_mean = if ell2 < ell_cut {
                    c_scale(r3_lf[d3_mod], inv_p3)
                } else {
                    c_scale(r3_lm[d3_mod], inv_p3)
                };
                let mut sf2 = (0.0f64, 0.0f64);
                let mut sf3 = (0.0f64, 0.0f64);
                let mut sprod = (0.0f64, 0.0f64);
                for k0 in 1..=k0_cut {
                    let k_a = k0 + ell1 * q2;
                    let k_b = k0 + ell2 * q2;
                    let f2 = c_mul_conj(g2_per[k_a % p2_half], g2_per[k_b % p2_half]);
                    let z3_a = g3_last[k_a % p3];
                    let z3_b = if ell2 < ell_cut { h3_full[k_b % p3] } else { h3_m1[k_b % p3] };
                    let f3 = c_mul_conj(z3_a, z3_b);
                    sf2 = c_add(sf2, f2);
                    sf3 = c_add(sf3, f3);
                    sprod = c_add(sprod, c_mul(f2, f3));
                }
                let kcf = k0_cut as f64;
                let m0_c = c_scale(c_mul(f2_mean, f3_cut_mean), kcf);
                let p2_c = c_mul(f3_cut_mean, c_sub(sf2, c_scale(f2_mean, kcf)));
                let p3_c = c_mul(f2_mean, c_sub(sf3, c_scale(f3_cut_mean, kcf)));
                let mx_c = c_sub(sprod, c_add(m0_c, c_add(p2_c, p3_c)));
                s_lag = c_add(s_lag, sprod);
                off_m0 = c_add(off_m0, m0_c);
                off_pure2 = c_add(off_pure2, p2_c);
                off_pure3 = c_add(off_pure3, p3_c);
                off_mixed = c_add(off_mixed, mx_c);
            } else if ell2 == ell_cut {
                let rev = (p3 - d3_mod) % p3;
                let z = if ell1 < ell_cut {
                    c_scale(r3_lf[rev], inv_p3)
                } else {
                    c_scale(r3_lm[rev], inv_p3)
                };
                let f3_cut_mean = (z.0, -z.1);
                let mut sf2 = (0.0f64, 0.0f64);
                let mut sf3 = (0.0f64, 0.0f64);
                let mut sprod = (0.0f64, 0.0f64);
                for k0 in 1..=k0_cut {
                    let k_a = k0 + ell1 * q2;
                    let k_b = k0 + ell2 * q2;
                    let f2 = c_mul_conj(g2_per[k_a % p2_half], g2_per[k_b % p2_half]);
                    let z3_a = if ell1 < ell_cut { h3_full[k_a % p3] } else { h3_m1[k_a % p3] };
                    let z3_b = g3_last[k_b % p3];
                    let f3 = c_mul_conj(z3_a, z3_b);
                    sf2 = c_add(sf2, f2);
                    sf3 = c_add(sf3, f3);
                    sprod = c_add(sprod, c_mul(f2, f3));
                }
                let kcf = k0_cut as f64;
                let m0_c = c_scale(c_mul(f2_mean, f3_cut_mean), kcf);
                let p2_c = c_mul(f3_cut_mean, c_sub(sf2, c_scale(f2_mean, kcf)));
                let p3_c = c_mul(f2_mean, c_sub(sf3, c_scale(f3_cut_mean, kcf)));
                let mx_c = c_sub(sprod, c_add(m0_c, c_add(p2_c, p3_c)));
                s_lag = c_add(s_lag, sprod);
                off_m0 = c_add(off_m0, m0_c);
                off_pure2 = c_add(off_pure2, p2_c);
                off_pure3 = c_add(off_pure3, p3_c);
                off_mixed = c_add(off_mixed, mx_c);
            }

            let lag_abs = c_abs(s_lag);
            unsigned_lag_sum += lag_abs;
            if lag_abs > max_single_lag { max_single_lag = lag_abs; }
        }
    }

    let sum_4 = c_add(c_add(off_m0, off_pure2), c_add(off_pure3, off_mixed));
    let rel_err = c_abs(c_sub(sum_4, off_true)) / diag_val.max(1e-35);
    assert!(
        rel_err < 1e-9,
        "M2 4-sector Z/QZ sum mismatch at L1={}: rel_err={:.3e}", l1, rel_err
    );
    let _ = p2;

    FourSectorOffDiag {
        diag_val, off_true, off_m0, off_pure2, off_pure3, off_mixed, unsigned_lag_sum, max_single_lag,
    }
}

// Dual 4-Sector Z/QZ Completion & Unsigned Lag-Sum Audit on Mechanism 1
// (at dominant saddle-point index m_*^dom = argmax p(m_*), h = 1):
fn audit_four_sector_m1(
    tab: &Mech1Tables,
    l1: usize,
    r1: usize,
    h: usize,
    p3: usize,
    p2: usize,
    p2_half: usize,
    c_mult: usize,
    inv3_r1: u128,
    phi2_tab: &[C64],
) -> FourSectorOffDiag {
    let q3 = tab.q3;
    let n_ell = tab.n_ell;
    let im_dom = tab.p_weights
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .unwrap()
        .0;
    let _ = tab.m_stars.len();

    let mask2 = (p2 as u128) - 1;
    let dv = (((p2 as u128) - (((h as u128) * inv3_r1) & mask2)) & mask2) as usize;

    // 1. Build P_3-periodic Base-3 array g3_per[y] on y in 0..p3
    let top = &tab.top_coset[im_dom];
    let mut phi3_by_y = vec![(0.0f64, 0.0f64); p3];
    for k0_idx in 0..q3 {
        let k0 = k0_idx + 1;
        for ell in 0..n_ell {
            let k1 = k0 + ell * q3;
            phi3_by_y[k1 % p3] = top[k0_idx * n_ell + ell];
        }
    }
    let mut g3_per = vec![(0.0f64, 0.0f64); p3];
    for y in 0..p3 {
        let yh = (y + h) % p3;
        if y == 0 || yh == 0 { continue; }
        g3_per[y] = c_mul_conj(phi3_by_y[y], phi3_by_y[yh]);
    }
    let r3_corr = circular_corr_complex_radix3(&g3_per, &g3_per, r1);

    // 2. Build P_2'-periodic Base-2 arrays on x in 0..p2_half:
    //    For ell < n_ell - 1, all k0 in 1..=q3 have k1 <= P_3 - q3 < P_3 - h => full C slices.
    //    For ell == n_ell - 1, k0 in 1..=(q3 - h) has C slices, while k0 in (q3 - h + 1)..=q3 has C - 1 slices!
    let mut g2_1d = vec![(0.0f64, 0.0f64); p2_half];
    for v in 1..p2_half {
        let vkh = (v + dv) & (p2 - 1);
        if (vkh % p2_half) != 0 { g2_1d[v] = c_mul_conj(phi2_tab[v], phi2_tab[vkh]); }
    }
    let mut h2_cm1 = vec![(0.0f64, 0.0f64); p2_half];
    let mut h2_full = vec![(0.0f64, 0.0f64); p2_half];
    let mut g2_last = vec![(0.0f64, 0.0f64); p2_half];
    for x in 0..p2_half {
        let vx = (((p2 as u128) - (((x as u128) * inv3_r1) & mask2)) & mask2) as usize % p2_half;
        let mut s = (0.0f64, 0.0f64);
        for c_idx in 0..(c_mult - 1) {
            let vc = (vx + p2_half - (c_idx % p2_half)) % p2_half;
            s = c_add(s, g2_1d[vc]);
        }
        let vc_last = (vx + p2_half - ((c_mult - 1) % p2_half)) % p2_half;
        h2_cm1[x] = s;
        g2_last[x] = g2_1d[vc_last];
        h2_full[x] = c_add(s, g2_1d[vc_last]);
    }

    let r2_ff = circular_corr_complex_radix2(&h2_full, &h2_full, l1 - 1);
    let r2_fm = circular_corr_complex_radix2(&h2_full, &h2_cm1, l1 - 1);
    let r2_lf = circular_corr_complex_radix2(&g2_last, &h2_full, l1 - 1);

    let ell_cut = n_ell - 1;
    let k0_cut = q3 - h;

    let mut d1_tot = 0.0f64;
    let mut diag_val = 0.0f64;
    for k0_idx in 0..q3 {
        let k0 = k0_idx + 1;
        let mut i1 = (0.0f64, 0.0f64);
        for ell in 0..n_ell {
            let k1 = k0 + ell * q3;
            let z3 = g3_per[k1 % p3];
            let z2 = if ell < ell_cut || k0 <= k0_cut {
                h2_full[k1 % p2_half]
            } else {
                h2_cm1[k1 % p2_half]
            };
            let p = c_mul(z3, z2);
            i1 = c_add(i1, p);
            diag_val += c_abs2(p);
        }
        d1_tot += c_abs2(i1);
    }
    let off_true = (d1_tot - diag_val, 0.0);

    let inv_p3 = 1.0 / (p3 as f64);
    let inv_p2h = 1.0 / (p2_half as f64);
    let mut off_m0 = (0.0f64, 0.0f64);
    let mut off_pure2 = (0.0f64, 0.0f64);
    let mut off_pure3 = (0.0f64, 0.0f64);
    let mut off_mixed = (0.0f64, 0.0f64);
    let mut unsigned_lag_sum = 0.0f64;
    let mut max_single_lag = 0.0f64;

    for ell1 in 0..n_ell {
        for ell2 in 0..n_ell {
            if ell1 == ell2 { continue; }
            let d3_mod = ((ell2 + n_ell - ell1) % n_ell) * q3;
            let f3_mean = c_scale(r3_corr[d3_mod], inv_p3);

            let d2_mod = ((ell2 as i64 - ell1 as i64) * (q3 as i64)).rem_euclid(p2_half as i64) as usize;
            let f2_base_mean = match (ell1 < ell_cut, ell2 < ell_cut) {
                (true, true) => c_scale(r2_ff[d2_mod], inv_p2h),
                (true, false) => c_scale(r2_fm[d2_mod], inv_p2h),
                (false, true) => {
                    let rev = (p2_half - d2_mod) % p2_half;
                    let z = c_scale(r2_fm[rev], inv_p2h);
                    (z.0, -z.1)
                }
                (false, false) => unreachable!(),
            };

            let mut sum_f3_full = (0.0f64, 0.0f64);
            let mut sum_f2_base_full = (0.0f64, 0.0f64);
            let mut sum_prod_base_full = (0.0f64, 0.0f64);
            for k0 in 1..=q3 {
                let k_a = k0 + ell1 * q3;
                let k_b = k0 + ell2 * q3;
                let f3 = c_mul_conj(g3_per[k_a % p3], g3_per[k_b % p3]);
                let z2_a = if ell1 < ell_cut { h2_full[k_a % p2_half] } else { h2_cm1[k_a % p2_half] };
                let z2_b = if ell2 < ell_cut { h2_full[k_b % p2_half] } else { h2_cm1[k_b % p2_half] };
                let f2 = c_mul_conj(z2_a, z2_b);
                sum_f3_full = c_add(sum_f3_full, f3);
                sum_f2_base_full = c_add(sum_f2_base_full, f2);
                sum_prod_base_full = c_add(sum_prod_base_full, c_mul(f3, f2));
            }

            let q3f = q3 as f64;
            let m0_b = c_scale(c_mul(f3_mean, f2_base_mean), q3f);
            let p3_b = c_mul(f2_base_mean, c_sub(sum_f3_full, c_scale(f3_mean, q3f)));
            let p2_b = c_mul(f3_mean, c_sub(sum_f2_base_full, c_scale(f2_base_mean, q3f)));
            let mx_b = c_sub(sum_prod_base_full, c_add(m0_b, c_add(p2_b, p3_b)));

            let mut s_lag = sum_prod_base_full;
            off_m0 = c_add(off_m0, m0_b);
            off_pure2 = c_add(off_pure2, p2_b);
            off_pure3 = c_add(off_pure3, p3_b);
            off_mixed = c_add(off_mixed, mx_b);

            if ell1 == ell_cut {
                // ell2 < ell_cut necessarily since ell1 != ell2 and ell_cut == n_ell - 1
                let f2_cut_mean = c_scale(r2_lf[d2_mod], inv_p2h);
                let mut sf3 = (0.0f64, 0.0f64);
                let mut sf2 = (0.0f64, 0.0f64);
                let mut sprod = (0.0f64, 0.0f64);
                for k0 in 1..=k0_cut {
                    let k_a = k0 + ell1 * q3;
                    let k_b = k0 + ell2 * q3;
                    let f3 = c_mul_conj(g3_per[k_a % p3], g3_per[k_b % p3]);
                    let f2 = c_mul_conj(g2_last[k_a % p2_half], h2_full[k_b % p2_half]);
                    sf3 = c_add(sf3, f3);
                    sf2 = c_add(sf2, f2);
                    sprod = c_add(sprod, c_mul(f3, f2));
                }
                let kcf = k0_cut as f64;
                let m0_c = c_scale(c_mul(f3_mean, f2_cut_mean), kcf);
                let p3_c = c_mul(f2_cut_mean, c_sub(sf3, c_scale(f3_mean, kcf)));
                let p2_c = c_mul(f3_mean, c_sub(sf2, c_scale(f2_cut_mean, kcf)));
                let mx_c = c_sub(sprod, c_add(m0_c, c_add(p2_c, p3_c)));
                s_lag = c_add(s_lag, sprod);
                off_m0 = c_add(off_m0, m0_c);
                off_pure2 = c_add(off_pure2, p2_c);
                off_pure3 = c_add(off_pure3, p3_c);
                off_mixed = c_add(off_mixed, mx_c);
            } else if ell2 == ell_cut {
                let rev = (p2_half - d2_mod) % p2_half;
                let z = c_scale(r2_lf[rev], inv_p2h);
                let f2_cut_mean = (z.0, -z.1);
                let mut sf3 = (0.0f64, 0.0f64);
                let mut sf2 = (0.0f64, 0.0f64);
                let mut sprod = (0.0f64, 0.0f64);
                for k0 in 1..=k0_cut {
                    let k_a = k0 + ell1 * q3;
                    let k_b = k0 + ell2 * q3;
                    let f3 = c_mul_conj(g3_per[k_a % p3], g3_per[k_b % p3]);
                    let f2 = c_mul_conj(h2_full[k_a % p2_half], g2_last[k_b % p2_half]);
                    sf3 = c_add(sf3, f3);
                    sf2 = c_add(sf2, f2);
                    sprod = c_add(sprod, c_mul(f3, f2));
                }
                let kcf = k0_cut as f64;
                let m0_c = c_scale(c_mul(f3_mean, f2_cut_mean), kcf);
                let p3_c = c_mul(f2_cut_mean, c_sub(sf3, c_scale(f3_mean, kcf)));
                let p2_c = c_mul(f3_mean, c_sub(sf2, c_scale(f2_cut_mean, kcf)));
                let mx_c = c_sub(sprod, c_add(m0_c, c_add(p2_c, p3_c)));
                s_lag = c_add(s_lag, sprod);
                off_m0 = c_add(off_m0, m0_c);
                off_pure2 = c_add(off_pure2, p2_c);
                off_pure3 = c_add(off_pure3, p3_c);
                off_mixed = c_add(off_mixed, mx_c);
            }

            let lag_abs = c_abs(s_lag);
            unsigned_lag_sum += lag_abs;
            if lag_abs > max_single_lag { max_single_lag = lag_abs; }
        }
    }

    let sum_4 = c_add(c_add(off_m0, off_pure2), c_add(off_pure3, off_mixed));
    let rel_err = c_abs(c_sub(sum_4, off_true)) / diag_val.max(1e-35);
    assert!(
        rel_err < 1e-9,
        "M1 4-sector Z/QZ sum mismatch at L1={}: rel_err={:.3e}", l1, rel_err
    );

    FourSectorOffDiag {
        diag_val, off_true, off_m0, off_pure2, off_pure3, off_mixed, unsigned_lag_sum, max_single_lag,
    }
}

struct ShellRow {
    l1: usize,
    r1: usize,
    b011: usize,
    a0_25: usize,
    a0_33: usize,
    s0_25: usize,
    s0_33: usize,
    max_v0_parseval_err: f64,
    max_phi3_top_parseval_err: f64,
    max_kappa3_top: f64,
    // Primary window 1 <= h <= B_{0.1102}(L_1)
    true_max: f64,
    // Mechanism 1 (eta = 0.25 and eta = 1/3)
    m1_disp_25: f64,
    m1_punc_25: f64,
    m1_ps_25: f64,
    m1_hl_25: f64,
    m1_disp_33: f64,
    m1_punc_33: f64,
    m1_ps_33: f64,
    m1_hl_33: f64,
    // Mechanism 2 (eta = 0.25 and eta = 1/3)
    m2_disp_25: f64,
    m2_punc_25: f64,
    m2_ps_25: f64,
    m2_hl_25: f64,
    m2_disp_33: f64,
    m2_punc_33: f64,
    m2_ps_33: f64,
    m2_hl_33: f64,
    // Hybrid envelopes min(M1, M2)
    hyb_punc_25: f64,
    hyb_punc_33: f64,
    hyb_ps_33: f64,
    hyb_hl_33: f64,
    // Weighted OffDiag / Diag across all (m1,m2)/(j1,j2) and shifts 1..=B_{0.11}
    m1_woff_25: f64,
    m1_woff_33: f64,
    m2_woff_25: f64,
    m2_woff_33: f64,
    // 4-Sector Z/QZ Audit at h = 1 (eta = 0.25 & eta = 1/3 on M2; eta = 0.25 on M1)
    f4_m2_25: FourSectorOffDiag,
    f4_m2_33: FourSectorOffDiag,
    f4_m1_25: FourSectorOffDiag,
}

fn fit_exponent(xs: &[f64], ys: &[f64]) -> (f64, f64) {
    let n = xs.len() as f64;
    let mx = xs.iter().sum::<f64>() / n;
    let logy: Vec<f64> = ys.iter().map(|&y| y.max(1e-30).log2()).collect();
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
        let e = logy[i] - (intercept + slope * xs[i]);
        ssr += e * e;
    }
    let r2 = if sst > 0.0 { 1.0 - ssr / sst } else { 1.0 };
    (-slope, r2)
}

fn main() {
    let t0 = Instant::now();
    let n_th = 10usize;
    let c_mult = 4usize;
    let mut rows: Vec<ShellRow> = Vec::new();

    println!("=== TRACK T1: PRIME-POWER-LAG COSET DISPERSION & SHIFTED-L8 CENSUS (L_1 = 10..23) ===");

    for l1 in 10usize..=23 {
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

        // Parallel full DP tables Phi_3[0..P_3] and Phi_2[0..P_2]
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
        for hd in h3 { phi3_tab.extend(hd.join().unwrap()); }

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
        for hd in h2 { phi2_tab.extend(hd.join().unwrap()); }

        let b011 = (2.0f64.powf(0.1102 * (l1 as f64)).floor() as usize).max(2);
        let k0_max = c_mult * p3;
        let f_len = k0_max + b011 + 1;

        let phi3_arc = Arc::new(phi3_tab);
        let phi2_arc = Arc::new(phi2_tab);

        // Exact f(k), E_diag, and A_{K_0}(h) for h = 1..=B_{0.1102}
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

        let mut a_true_vec = vec![(0.0, 0.0); b011 + 1];
        for h in 1..=b011 {
            let mut s = (0.0, 0.0);
            let lim = k0_max - h;
            for idx in 0..lim {
                s = c_add(s, c_mul_conj(f_seq[idx], f_seq[idx + h]));
            }
            a_true_vec[h] = s;
        }
        drop(f_seq);

        // Mechanism 1 at eta = 0.25 and eta = 1/3
        let a0_25 = ((0.25 * (r1 as f64)).floor() as usize).max(1).min(r1 - 1);
        let a0_33 = (r1 / 3).max(1).min(r1 - 1);
        let mut uniq_a0 = vec![a0_25, a0_33];
        uniq_a0.sort();
        uniq_a0.dedup();

        let mut max_phi3_top_parseval_err = 0.0f64;
        let mut max_kappa3_top = 0.0f64;
        let mut f4_m1_25 = FourSectorOffDiag::default();
        let mut m1_map: Vec<(usize, Vec<ShiftMetrics>)> = Vec::new();

        for &a0 in &uniq_a0 {
            let tab1 = Arc::new(build_mech1_tables(l1, r1, a0, &p3_pows, inv2_shift, n_th));
            max_phi3_top_parseval_err = max_phi3_top_parseval_err.max(tab1.max_full_parseval_rel_err);
            max_kappa3_top = max_kappa3_top.max(tab1.max_coset_kappa);

            if a0 == a0_25 {
                f4_m1_25 = audit_four_sector_m1(&tab1, l1, r1, 1, p3, p2, p2_half, c_mult, inv3_r1, &phi2_arc);
            }

            let mut hh = Vec::new();
            for h in 1..=b011 {
                let t1 = tab1.clone();
                let p2a = phi2_arc.clone();
                hh.push(thread::spawn(move || {
                    let sm = eval_mech1_shift(&t1, h, p3, p2, p2_half, k0_max, c_mult, inv2_shift, inv3_r1, &p2a);
                    (h, sm)
                }));
            }
            let mut vec_h = vec![ShiftMetrics::default(); b011 + 1];
            for hd in hh {
                let (h, sm) = hd.join().unwrap();
                let err = c_abs(c_sub((sm.recon_re, sm.recon_im), a_true_vec[h])) / e_diag;
                assert!(err < 1e-10, "M1 recon err at L1={}, a0={}, h={}: {:.3e}", l1, a0, h, err);
                vec_h[h] = sm;
            }
            m1_map.push((a0, vec_h));
        }

        // Mechanism 2 at eta = 0.25 and eta = 1/3
        let s0_25 = ((0.25 * (l1 as f64)).floor() as usize).max(2).min(l1 - 1);
        let s0_33 = (l1 / 3).max(2).min(l1 - 1);
        let mut uniq_s0 = vec![s0_25, s0_33];
        uniq_s0.sort();
        uniq_s0.dedup();

        let mut max_v0_parseval_err = 0.0f64;
        let mut f4_m2_25 = FourSectorOffDiag::default();
        let mut f4_m2_33 = FourSectorOffDiag::default();
        let mut m2_map: Vec<(usize, Vec<ShiftMetrics>)> = Vec::new();

        for &s0 in &uniq_s0 {
            let tab2 = Arc::new(build_mech2_tables(l1, r1, s0, &inv3_pows, inv3_r1, n_th));
            max_v0_parseval_err = max_v0_parseval_err.max(tab2.max_v0_parseval_err);
            assert!(
                tab2.max_v0_parseval_err < 1e-10,
                "v0-wise Parseval violated at L1={}, s0={}: {:.3e}", l1, s0, tab2.max_v0_parseval_err
            );

            let f4 = audit_four_sector_m2(&tab2, l1, r1, 1, p3, p2, p2_half, k0_max, inv2_shift, inv3_r1, &phi3_arc);
            if s0 == s0_25 { f4_m2_25 = f4; }
            if s0 == s0_33 { f4_m2_33 = f4; }

            let mut hh = Vec::new();
            for h in 1..=b011 {
                let t2 = tab2.clone();
                let p3a = phi3_arc.clone();
                hh.push(thread::spawn(move || {
                    let sm = eval_mech2_shift(&t2, h, p3, p2, p2_half, k0_max, inv2_shift, inv3_r1, &p3a);
                    (h, sm)
                }));
            }
            let mut vec_h = vec![ShiftMetrics::default(); b011 + 1];
            for hd in hh {
                let (h, sm) = hd.join().unwrap();
                let err = c_abs(c_sub((sm.recon_re, sm.recon_im), a_true_vec[h])) / e_diag;
                assert!(err < 1e-10, "M2 recon err at L1={}, s0={}, h={}: {:.3e}", l1, s0, h, err);
                vec_h[h] = sm;
            }
            m2_map.push((s0, vec_h));
        }

        let m1_25 = &m1_map.iter().find(|&&(a, _)| a == a0_25).unwrap().1;
        let m1_33 = &m1_map.iter().find(|&&(a, _)| a == a0_33).unwrap().1;
        let m2_25 = &m2_map.iter().find(|&&(s, _)| s == s0_25).unwrap().1;
        let m2_33 = &m2_map.iter().find(|&&(s, _)| s == s0_33).unwrap().1;

        let mut sr = ShellRow {
            l1, r1, b011, a0_25, a0_33, s0_25, s0_33,
            max_v0_parseval_err, max_phi3_top_parseval_err, max_kappa3_top,
            true_max: 0.0,
            m1_disp_25: 0.0, m1_punc_25: 0.0, m1_ps_25: 0.0, m1_hl_25: 0.0,
            m1_disp_33: 0.0, m1_punc_33: 0.0, m1_ps_33: 0.0, m1_hl_33: 0.0,
            m2_disp_25: 0.0, m2_punc_25: 0.0, m2_ps_25: 0.0, m2_hl_25: 0.0,
            m2_disp_33: 0.0, m2_punc_33: 0.0, m2_ps_33: 0.0, m2_hl_33: 0.0,
            hyb_punc_25: 0.0, hyb_punc_33: 0.0, hyb_ps_33: 0.0, hyb_hl_33: 0.0,
            m1_woff_25: 0.0, m1_woff_33: 0.0, m2_woff_25: 0.0, m2_woff_33: 0.0,
            f4_m2_25, f4_m2_33, f4_m1_25,
        };

        for h in 1..=b011 {
            sr.true_max = sr.true_max.max(c_abs(a_true_vec[h]) / e_diag);

            sr.m1_disp_25 = sr.m1_disp_25.max(m1_25[h].disp / e_diag);
            sr.m1_punc_25 = sr.m1_punc_25.max(m1_25[h].punc_disp / e_diag);
            sr.m1_ps_25 = sr.m1_ps_25.max(m1_25[h].punc_diag_pairsplit / e_diag);
            sr.m1_hl_25 = sr.m1_hl_25.max(m1_25[h].punc_diag_hl1d / e_diag);

            sr.m1_disp_33 = sr.m1_disp_33.max(m1_33[h].disp / e_diag);
            sr.m1_punc_33 = sr.m1_punc_33.max(m1_33[h].punc_disp / e_diag);
            sr.m1_ps_33 = sr.m1_ps_33.max(m1_33[h].punc_diag_pairsplit / e_diag);
            sr.m1_hl_33 = sr.m1_hl_33.max(m1_33[h].punc_diag_hl1d / e_diag);

            sr.m2_disp_25 = sr.m2_disp_25.max(m2_25[h].disp / e_diag);
            sr.m2_punc_25 = sr.m2_punc_25.max(m2_25[h].punc_disp / e_diag);
            sr.m2_ps_25 = sr.m2_ps_25.max(m2_25[h].punc_diag_pairsplit / e_diag);
            sr.m2_hl_25 = sr.m2_hl_25.max(m2_25[h].punc_diag_hl1d / e_diag);

            sr.m2_disp_33 = sr.m2_disp_33.max(m2_33[h].disp / e_diag);
            sr.m2_punc_33 = sr.m2_punc_33.max(m2_33[h].punc_disp / e_diag);
            sr.m2_ps_33 = sr.m2_ps_33.max(m2_33[h].punc_diag_pairsplit / e_diag);
            sr.m2_hl_33 = sr.m2_hl_33.max(m2_33[h].punc_diag_hl1d / e_diag);

            sr.hyb_punc_25 = sr.hyb_punc_25.max((m1_25[h].punc_disp / e_diag).min(m2_25[h].punc_disp / e_diag));
            sr.hyb_punc_33 = sr.hyb_punc_33.max((m1_33[h].punc_disp / e_diag).min(m2_33[h].punc_disp / e_diag));
            sr.hyb_ps_33 = sr.hyb_ps_33.max((m1_33[h].punc_diag_pairsplit / e_diag).min(m2_33[h].punc_diag_pairsplit / e_diag));
            sr.hyb_hl_33 = sr.hyb_hl_33.max((m1_33[h].punc_diag_hl1d / e_diag).min(m2_33[h].punc_diag_hl1d / e_diag));

            sr.m1_woff_25 = sr.m1_woff_25.max(m1_25[h].off_signed_over_diag);
            sr.m1_woff_33 = sr.m1_woff_33.max(m1_33[h].off_signed_over_diag);
            sr.m2_woff_25 = sr.m2_woff_25.max(m2_25[h].off_signed_over_diag);
            sr.m2_woff_33 = sr.m2_woff_33.max(m2_33[h].off_signed_over_diag);
        }

        println!(
            "  [L1={:2}, R1={:2}, B11={:2}, {:.2}s] v0Err={:.1e} | Punc33(M1/M2/Hyb)={:.4}/{:.4}/{:.4} | 1D-HL33(M1/M2/Hyb)={:.4}/{:.4}/{:.4} | Off/Diag33(M1/M2)={:.2e}/{:.2e}",
            l1, r1, b011, ts.elapsed().as_secs_f64(),
            sr.max_v0_parseval_err,
            sr.m1_punc_33, sr.m2_punc_33, sr.hyb_punc_33,
            sr.m1_hl_33, sr.m2_hl_33, sr.hyb_hl_33,
            sr.m1_woff_33, sr.m2_woff_33
        );
        rows.push(sr);
    }

    println!("\n=== TABLE T1.1: PARSEVAL AUDITS, PUNCTURED DISPERSION, & PURE 1D SINGLE-AXIS ZERO-BAKER DIAGONAL BOUNDS (1 <= h <= B_{{0.1102}}) ===");
    println!("L1 | R1 | B11 | a33/s33 | v0ParsErr | Phi3TopErr | kap3Top | M1_Disp33 -> Punc33 | M1_1D(HL / PairSp) | M2_Disp33 -> Punc33 | M2_1D(HL / PairSp) | Hyb33(Punc / 1D-HL / PairSp)");
    for r in &rows {
        println!(
            "{:2} | {:2} | {:3} | {:2} / {:2} | {:9.2e} | {:10.2e} | {:7.3} | {:9.4} -> {:6.4} | {:7.4} / {:8.4} | {:9.4} -> {:6.4} | {:7.4} / {:8.4} | {:6.4} / {:6.4} / {:6.4}",
            r.l1, r.r1, r.b011, r.a0_33, r.s0_33,
            r.max_v0_parseval_err, r.max_phi3_top_parseval_err, r.max_kappa3_top,
            r.m1_disp_33, r.m1_punc_33, r.m1_hl_33, r.m1_ps_33,
            r.m2_disp_33, r.m2_punc_33, r.m2_hl_33, r.m2_ps_33,
            r.hyb_punc_33, r.hyb_hl_33, r.hyb_ps_33
        );
    }

    println!("\n=== TABLE T1.2: STRICT LINNIK REGIME eta = 0.25 (PUNCDISP vs PURE 1D SINGLE-AXIS ZERO-BAKER DIAGONAL BOUNDS) ===");
    println!("L1 | a0 | s0 | TrueMax | M1_Disp25 -> Punc25 | M1_1D25(HL / PairSp) | M2_Disp25 -> Punc25 | M2_1D25(HL / PairSp) | HybPunc25");
    for r in &rows {
        println!(
            "{:2} | {:2} | {:2} | {:7.5} | {:9.4} -> {:6.4} | {:8.4} / {:9.4} | {:9.4} -> {:6.4} | {:8.4} / {:9.4} | {:9.4}",
            r.l1, r.a0_25, r.s0_25, r.true_max,
            r.m1_disp_25, r.m1_punc_25, r.m1_hl_25, r.m1_ps_25,
            r.m2_disp_25, r.m2_punc_25, r.m2_hl_25, r.m2_ps_25,
            r.hyb_punc_25
        );
    }

    println!("\n=== TABLE T1.3: EXACT 4-SECTOR Z/QZ DUAL-FREQUENCY COMPLETION OF OffDiag(D_2) & OffDiag(D_1) AT h = 1 ===");
    println!("L1 | M2(eta=1/3): |Off|/Diag = [m=0 / Pure-2 / Pure-3 / Mixed] | UnsigLag/Diag (MaxLag*Nl/Diag) | M2(eta=.25): |Off|/Diag (UnsigLag) | M1(eta=.25): |Off|/Diag [m=0 / Mixed] (UnsigLag)");
    for r in &rows {
        let d2_33 = r.f4_m2_33.diag_val.max(1e-35);
        let d2_25 = r.f4_m2_25.diag_val.max(1e-35);
        let d1_25 = r.f4_m1_25.diag_val.max(1e-35);
        let nl2_33 = (1usize << (r.s0_33 - 1)) as f64;
        println!(
            "{:2} | {:9.3e} = [{:8.2e} / {:8.2e} / {:8.2e} / {:8.2e}] | {:9.3e} ({:8.3e}) | {:9.3e} ({:9.3e}) | {:9.3e} [{:8.2e} / {:8.2e}] ({:9.3e})",
            r.l1,
            c_abs(r.f4_m2_33.off_true) / d2_33,
            c_abs(r.f4_m2_33.off_m0) / d2_33,
            c_abs(r.f4_m2_33.off_pure2) / d2_33,
            c_abs(r.f4_m2_33.off_pure3) / d2_33,
            c_abs(r.f4_m2_33.off_mixed) / d2_33,
            r.f4_m2_33.unsigned_lag_sum / d2_33,
            (r.f4_m2_33.max_single_lag * nl2_33) / d2_33,
            c_abs(r.f4_m2_25.off_true) / d2_25,
            r.f4_m2_25.unsigned_lag_sum / d2_25,
            c_abs(r.f4_m1_25.off_true) / d1_25,
            c_abs(r.f4_m1_25.off_m0) / d1_25,
            c_abs(r.f4_m1_25.off_mixed) / d1_25,
            r.f4_m1_25.unsigned_lag_sum / d1_25
        );
    }

    let xs_all: Vec<f64> = rows.iter().map(|r| r.l1 as f64).collect();
    let xs_14: Vec<f64> = rows.iter().filter(|r| r.l1 >= 14).map(|r| r.l1 as f64).collect();

    let series: Vec<(&str, Vec<f64>)> = vec![
        ("True max |A_{K0}(h)| / E_diag", rows.iter().map(|r| r.true_max).collect()),
        ("M1_Disp(eta=0.25) / E_diag", rows.iter().map(|r| r.m1_disp_25).collect()),
        ("M1_PuncDisp(eta=0.25) / E_diag", rows.iter().map(|r| r.m1_punc_25).collect()),
        ("M1_1D_HL_Diag(eta=0.25) / E_diag", rows.iter().map(|r| r.m1_hl_25).collect()),
        ("M1_PairSplit_Diag(eta=0.25) / E_diag", rows.iter().map(|r| r.m1_ps_25).collect()),
        ("M1_PuncDisp(eta=1/3) / E_diag", rows.iter().map(|r| r.m1_punc_33).collect()),
        ("M1_1D_HL_Diag(eta=1/3) / E_diag", rows.iter().map(|r| r.m1_hl_33).collect()),
        ("M1_PairSplit_Diag(eta=1/3) / E_diag", rows.iter().map(|r| r.m1_ps_33).collect()),
        ("M2_Disp(eta=0.25) / E_diag", rows.iter().map(|r| r.m2_disp_25).collect()),
        ("M2_PuncDisp(eta=0.25) / E_diag", rows.iter().map(|r| r.m2_punc_25).collect()),
        ("M2_1D_HL_Diag(eta=0.25) / E_diag", rows.iter().map(|r| r.m2_hl_25).collect()),
        ("M2_PairSplit_Diag(eta=0.25) / E_diag", rows.iter().map(|r| r.m2_ps_25).collect()),
        ("M2_Disp(eta=1/3) / E_diag", rows.iter().map(|r| r.m2_disp_33).collect()),
        ("M2_PuncDisp(eta=1/3) / E_diag", rows.iter().map(|r| r.m2_punc_33).collect()),
        ("M2_1D_HL_Diag(eta=1/3) / E_diag", rows.iter().map(|r| r.m2_hl_33).collect()),
        ("M2_PairSplit_Diag(eta=1/3) / E_diag", rows.iter().map(|r| r.m2_ps_33).collect()),
        ("HybPunc(eta=0.25) / E_diag", rows.iter().map(|r| r.hyb_punc_25).collect()),
        ("HybPunc(eta=1/3) / E_diag", rows.iter().map(|r| r.hyb_punc_33).collect()),
        ("Hyb_1D_HL_Diag(eta=1/3) / E_diag", rows.iter().map(|r| r.hyb_hl_33).collect()),
        ("Hyb_PairSplit_Diag(eta=1/3) / E_diag", rows.iter().map(|r| r.hyb_ps_33).collect()),
        ("Weighted |OffDiag(D1)|/Diag (.25)", rows.iter().map(|r| r.m1_woff_25).collect()),
        ("Weighted |OffDiag(D1)|/Diag (.33)", rows.iter().map(|r| r.m1_woff_33).collect()),
        ("Weighted |OffDiag(D2)|/Diag (.25)", rows.iter().map(|r| r.m2_woff_25).collect()),
        ("Weighted |OffDiag(D2)|/Diag (.33)", rows.iter().map(|r| r.m2_woff_33).collect()),
        ("Saddle |OffDiag(D2)|/Diag (.33, h=1)", rows.iter().map(|r| c_abs(r.f4_m2_33.off_true) / r.f4_m2_33.diag_val).collect()),
        ("Saddle UnsigLag(D2)/Diag (.33, h=1)", rows.iter().map(|r| r.f4_m2_33.unsigned_lag_sum / r.f4_m2_33.diag_val).collect()),
        ("Saddle UnsigLag(D2)/Diag (.25, h=1)", rows.iter().map(|r| r.f4_m2_25.unsigned_lag_sum / r.f4_m2_25.diag_val).collect()),
        ("Saddle |OffDiag(D1)|/Diag (.25, h=1)", rows.iter().map(|r| c_abs(r.f4_m1_25.off_true) / r.f4_m1_25.diag_val).collect()),
        ("Saddle UnsigLag(D1)/Diag (.25, h=1)", rows.iter().map(|r| r.f4_m1_25.unsigned_lag_sum / r.f4_m1_25.diag_val).collect()),
    ];

    println!("\n=== MEASURED LOG-LINEAR DECAY EXPONENTS: Quantity ~ A * 2^{{-c * L_1}} ===");
    println!("{:<38} | c (L1=10..23) [R^2]   | c (L1=14..23) [R^2]", "Quantity");
    for (name, vals) in &series {
        let (c_all, r2_all) = fit_exponent(&xs_all, vals);
        let vals_14: Vec<f64> = rows.iter().zip(vals.iter()).filter(|(r, _)| r.l1 >= 14).map(|(_, &v)| v).collect();
        let (c_14, r2_14) = fit_exponent(&xs_14, &vals_14);
        println!("{:<38} | {:+8.4} [{:5.3}]     | {:+8.4} [{:5.3}]", name, c_all, r2_all, c_14, r2_14);
    }

    println!("\nTotal elapsed time: {:.2}s", t0.elapsed().as_secs_f64());
}
