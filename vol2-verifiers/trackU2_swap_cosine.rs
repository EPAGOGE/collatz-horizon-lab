// trackU2_swap_cosine.rs
// High-speed multithreaded Rust verification of Cross-Radix Torus Uncertainty
// & Bidiagonal / Block-Bidiagonal Transfer-Matrix Contraction Bounds across L = 8..24!
// Compares:
//   1. Exact |Phi_3(u_3(k)) * Phi_2(v_2(k))|
//   2. Parity-Aligned 2-Column Swap-Block Cosine Bound: Tri* = min(Tri_even, Tri_odd)
//   3. 4-Column Pentadiagonal Block Transfer-Matrix Bound: Blk4* = min_{shift in 0..2} Blk4_shift
// across ALL mixed slit frequencies 1 <= k <= 2 * 3^{R_1} (up to 86,093,442 frequencies at L = 24).

use std::f64::consts::PI;
use std::thread;

fn binom_f64(n: usize, k: usize) -> f64 {
    if k > n {
        return 0.0;
    }
    let k = k.min(n - k);
    let mut res = 1.0_f64;
    for i in 0..k {
        res = res * ((n - i) as f64) / ((i + 1) as f64);
    }
    res
}

fn mod_pow(mut base: u64, mut exp: u64, m: u64) -> u64 {
    let mut res = 1_u64;
    base %= m;
    while exp > 0 {
        if exp & 1 == 1 {
            res = ((res as u128 * base as u128) % (m as u128)) as u64;
        }
        base = ((base as u128 * base as u128) % (m as u128)) as u64;
        exp >>= 1;
    }
    res
}

fn mod_inv(a: u64, m: u64) -> u64 {
    let (mut t, mut new_t) = (0_i128, 1_i128);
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
    if t < 0 {
        t += m as i128;
    }
    t as u64
}

fn decompose_len(mut length: usize, block_q: usize, out: &mut [usize], mut cnt: usize) -> usize {
    while length >= block_q {
        out[cnt] = block_q;
        cnt += 1;
        length -= block_q;
    }
    while length >= 2 {
        out[cnt] = 2;
        cnt += 1;
        length -= 2;
    }
    if length == 1 {
        out[cnt] = 1;
        cnt += 1;
    }
    cnt
}

// Evaluate general (q+2)-column block transfer-matrix modulus bound given precomputed W[m][j] = (cos, sin)
// columns m = 1 .. L-1, pairing leftover prefix/suffix columns into 2-blocks so Blk_{4+2}^* <= Tri^* <= 1 always.
fn eval_block_bound(
    l: usize,
    r: usize,
    q: usize,
    shift: usize,
    w_re: &[[f64; 20]; 26],
    w_im: &[[f64; 20]; 26],
    norm: f64,
) -> f64 {
    let mut vec_mod = [0.0_f64; 20];
    vec_mod[0] = 1.0;

    let total_cols = l - 1;
    let sh = shift.min(total_cols);
    let mut blocks = [0usize; 32];
    let mut nb = decompose_len(sh, 2, &mut blocks, 0);
    nb = decompose_len(total_cols - sh, q, &mut blocks, nb);

    let mut m = 1usize;
    for &bsize in &blocks[..nb] {
        if bsize == 1 {
            for j in (1..=m.min(r - 1)).rev() {
                vec_mod[j] += vec_mod[j - 1];
            }
            m += 1;
        } else {
            let mut next_mod = [0.0_f64; 20];
            let j0_max = (m - 1).min(r - 1);
            for j0 in 0..=j0_max {
                let base_val = vec_mod[j0];
                if base_val == 0.0 {
                    continue;
                }
                let mut loc_re = [0.0_f64; 5];
                let mut loc_im = [0.0_f64; 5];
                loc_re[0] = 1.0;
                for step in 0..bsize {
                    let col = m + step;
                    let b_max = (step + 1).min((r - 1) - j0);
                    for b in (1..=b_max).rev() {
                        let j = j0 + b;
                        let cr = w_re[col][j];
                        let ci = w_im[col][j];
                        let pr = loc_re[b - 1];
                        let pi = loc_im[b - 1];
                        loc_re[b] += cr * pr - ci * pi;
                        loc_im[b] += cr * pi + ci * pr;
                    }
                }
                let b_lim = bsize.min((r - 1) - j0);
                for b in 0..=b_lim {
                    let mag = loc_re[b].hypot(loc_im[b]);
                    next_mod[j0 + b] += base_val * mag;
                }
            }
            vec_mod = next_mod;
            m += bsize;
        }
    }

    vec_mod[r - 1] / norm
}

fn eval_all_phi2(l1: usize, r2: usize, v2: u64, inv3_pows: &[u64], norm: f64) -> (f32, f32, f32) {
    let p2 = 1_u64 << l1;
    let mask = p2 - 1;
    let inv_p2 = 1.0 / (p2 as f64);

    let mut w_re = [[0.0_f64; 20]; 26];
    let mut w_im = [[0.0_f64; 20]; 26];

    let mut dp_re = [0.0_f64; 20];
    let mut dp_im = [0.0_f64; 20];
    let raw0 = ((v2 as u128 * inv3_pows[0] as u128) as u64) & mask;
    let (s0, c0) = (2.0 * PI * (raw0 as f64) * inv_p2).sin_cos();
    dp_re[0] = c0;
    dp_im[0] = s0;

    for m in 1..l1 {
        let j_max = m.min(r2 - 1);
        for j in (1..=j_max).rev() {
            let raw = (((v2 as u128 * inv3_pows[j] as u128) as u64) << m) & mask;
            let (s, c) = (2.0 * PI * (raw as f64) * inv_p2).sin_cos();
            w_re[m][j] = c;
            w_im[m][j] = s;
            let pr = dp_re[j - 1];
            let pi = dp_im[j - 1];
            dp_re[j] += c * pr - s * pi;
            dp_im[j] += c * pi + s * pr;
        }
    }
    let phi2 = (dp_re[r2 - 1].hypot(dp_im[r2 - 1])) / norm;
    let tri_even = eval_block_bound(l1, r2, 2, 0, &w_re, &w_im, norm);
    let tri_odd = eval_block_bound(l1, r2, 2, 1, &w_re, &w_im, norm);
    let tri_star = tri_even.min(tri_odd);

    let mut blk4_star = eval_block_bound(l1, r2, 4, 0, &w_re, &w_im, norm);
    for sh in 1..4 {
        let b = eval_block_bound(l1, r2, 4, sh, &w_re, &w_im, norm);
        if b < blk4_star {
            blk4_star = b;
        }
    }

    (phi2 as f32, tri_star as f32, blk4_star as f32)
}

fn eval_all_phi3(l0: usize, r1: usize, u3: u64, pow3: &[u64; 20], norm: f64) -> (f32, f32, f32) {
    let mut w_re = [[0.0_f64; 20]; 26];
    let mut w_im = [[0.0_f64; 20]; 26];

    let mut dp_re = [0.0_f64; 20];
    let mut dp_im = [0.0_f64; 20];
    let (s0, c0) = (2.0 * PI * ((u3 % 3) as f64) / 3.0).sin_cos();
    dp_re[0] = c0;
    dp_im[0] = s0;

    for m in 1..l0 {
        let j_max = m.min(r1 - 1);
        let two_m = 1_u64 << m;
        for j in (1..=j_max).rev() {
            let p3_j = pow3[j + 1];
            let rem = ((u3 as u128 * two_m as u128) % (p3_j as u128)) as u64;
            let (s, c) = (2.0 * PI * (rem as f64) / (p3_j as f64)).sin_cos();
            w_re[m][j] = c;
            w_im[m][j] = s;
            let pr = dp_re[j - 1];
            let pi = dp_im[j - 1];
            dp_re[j] += c * pr - s * pi;
            dp_im[j] += c * pi + s * pr;
        }
    }
    let phi3 = (dp_re[r1 - 1].hypot(dp_im[r1 - 1])) / norm;
    let tri_even = eval_block_bound(l0, r1, 2, 0, &w_re, &w_im, norm);
    let tri_odd = eval_block_bound(l0, r1, 2, 1, &w_re, &w_im, norm);
    let tri_star = tri_even.min(tri_odd);

    let mut blk4_star = eval_block_bound(l0, r1, 4, 0, &w_re, &w_im, norm);
    for sh in 1..4 {
        let b = eval_block_bound(l0, r1, 4, sh, &w_re, &w_im, norm);
        if b < blk4_star {
            blk4_star = b;
        }
    }

    (phi3 as f32, tri_star as f32, blk4_star as f32)
}

fn run_shell(l: usize) {
    let r = ((l as f64) * 2.0_f64.ln() / 3.0_f64.ln()).ceil() as usize;
    let p2 = 1_u64 << l;
    let mut pow3 = [1_u64; 20];
    for i in 1..=r {
        pow3[i] = pow3[i - 1] * 3;
    }
    let p3 = pow3[r];
    let norm = binom_f64(l - 1, r - 1);
    let inv3 = mod_inv(3, p2);
    let mut inv3_pows = vec![0_u64; r];
    for j in 0..r {
        inv3_pows[j] = mod_pow(inv3, (j + 1) as u64, p2);
    }

    let n_threads = 8usize;
    let mut phi2_vec = vec![0.0_f32; p2 as usize];
    let mut tri2_vec = vec![0.0_f32; p2 as usize];
    let mut blk2_vec = vec![0.0_f32; p2 as usize];

    thread::scope(|sc| {
        let chunk = ((p2 as usize) + n_threads - 1) / n_threads;
        let inv3_ref = &inv3_pows;
        let mut p_sl = phi2_vec.chunks_mut(chunk);
        let mut t_sl = tri2_vec.chunks_mut(chunk);
        let mut b_sl = blk2_vec.chunks_mut(chunk);
        for tid in 0..n_threads {
            if let (Some(ps), Some(ts), Some(bs)) = (p_sl.next(), t_sl.next(), b_sl.next()) {
                let start = tid * chunk;
                sc.spawn(move || {
                    for idx in 0..ps.len() {
                        let v2 = (start + idx) as u64;
                        let (p, t, b) = eval_all_phi2(l, r, v2, inv3_ref, norm);
                        ps[idx] = p;
                        ts[idx] = t;
                        bs[idx] = b;
                    }
                });
            }
        }
    });

    let mut phi3_vec = vec![0.0_f32; p3 as usize];
    let mut tri3_vec = vec![0.0_f32; p3 as usize];
    let mut blk3_vec = vec![0.0_f32; p3 as usize];

    thread::scope(|sc| {
        let chunk = ((p3 as usize) + n_threads - 1) / n_threads;
        let mut p_sl = phi3_vec.chunks_mut(chunk);
        let mut t_sl = tri3_vec.chunks_mut(chunk);
        let mut b_sl = blk3_vec.chunks_mut(chunk);
        for tid in 0..n_threads {
            if let (Some(ps), Some(ts), Some(bs)) = (p_sl.next(), t_sl.next(), b_sl.next()) {
                let start = tid * chunk;
                let pow3_c = pow3;
                sc.spawn(move || {
                    for idx in 0..ps.len() {
                        let u3 = (start + idx) as u64;
                        let (p, t, b) = eval_all_phi3(l, r, u3, &pow3_c, norm);
                        ps[idx] = p;
                        ts[idx] = t;
                        bs[idx] = b;
                    }
                });
            }
        }
    });

    // Verify 0 violations of |Phi| <= Blk4* <= Tri* <= 1
    let mut violations = 0usize;
    for i in 1..(p2 as usize) {
        if phi2_vec[i] > blk2_vec[i] + 1e-5 || blk2_vec[i] > tri2_vec[i] + 1e-5 {
            violations += 1;
        }
    }
    for i in 1..(p3 as usize) {
        if phi3_vec[i] > blk3_vec[i] + 1e-5 || blk3_vec[i] > tri3_vec[i] + 1e-5 {
            violations += 1;
        }
    }

    // Parallel scan across ALL mixed slit frequencies 1 <= k <= 2 * P3
    let inv_2_2l = mod_inv(mod_pow(2, (2 * l) as u64, p3), p3);
    let inv_p3_mod_p2 = mod_inv(p3, p2);
    let k_max = 2 * p3;

    let results: Vec<(f32, f32, f32, f64)> = thread::scope(|sc| {
        let mut handles = Vec::new();
        let chunk = (k_max + (n_threads as u64) - 1) / (n_threads as u64);
        let p2_ref = &phi2_vec;
        let t2_ref = &tri2_vec;
        let b2_ref = &blk2_vec;
        let p3_ref = &phi3_vec;
        let t3_ref = &tri3_vec;
        let b3_ref = &blk3_vec;

        for tid in 0..(n_threads as u64) {
            let ks = tid * chunk + 1;
            let ke = ((tid + 1) * chunk).min(k_max);
            handles.push(sc.spawn(move || {
                let mut mp = 0.0_f32;
                let mut mt = 0.0_f32;
                let mut mb = 0.0_f32;
                let mut sp = 0.0_f64;
                let half_mask = (1_u64 << (l - 1)) - 1;
                let full_mask = p2 - 1;
                for k in ks..=ke {
                    if k % p3 == 0 || (k & half_mask) == 0 {
                        continue;
                    }
                    let u3 = ((k as u128 * inv_2_2l as u128) % (p3 as u128)) as usize;
                    let k2 = ((k as u128 * inv_p3_mod_p2 as u128) as u64) & full_mask;
                    let v2 = ((p2 - k2) & full_mask) as usize;

                    let pe = p3_ref[u3] * p2_ref[v2];
                    let pt = t3_ref[u3] * t2_ref[v2];
                    let pb = b3_ref[u3] * b2_ref[v2];
                    if pe > mp {
                        mp = pe;
                    }
                    if pt > mt {
                        mt = pt;
                    }
                    if pb > mb {
                        mb = pb;
                    }
                    sp += pe as f64;
                }
                (mp, mt, mb, sp)
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let mut max_p = 0.0_f32;
    let mut max_t = 0.0_f32;
    let mut max_b = 0.0_f32;
    let mut sum_p = 0.0_f64;
    for (mp, mt, mb, sp) in results {
        max_p = max_p.max(mp);
        max_t = max_t.max(mt);
        max_b = max_b.max(mb);
        sum_p += sp;
    }

    println!(
        "L={:2} (R={:2}, 2*3^R={:8}): viol={} | sup|Phi3*Phi2|={:.4e} (d_emp={:.4}) | sup(Tri*)={:.4e} (d_tri={:.4}) | sup(Blk4*)={:.4e} (d_blk4={:.4}) | sum|Phi3*Phi2|={:.3}",
        l,
        r,
        k_max,
        violations,
        max_p,
        -(max_p as f64).log2() / (l as f64),
        max_t,
        -(max_t as f64).log2() / (l as f64),
        max_b,
        -(max_b as f64).log2() / (l as f64),
        sum_p
    );
}

fn main() {
    let max_l: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(24);
    println!("=== EXHAUSTIVE CROSS-RADIX SLIT SPECTRUM & TRANSFER-MATRIX BOUNDS (L = 10..{}) ===", max_l);
    for l in [10, 12, 14, 16, 18, 20, 22, 24] {
        if l <= max_l {
            run_shell(l);
        }
    }
}
