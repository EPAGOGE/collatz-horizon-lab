// trackU2_exhaustive_census.rs
// Exhaustive first-principles census of Phi_2(v_2), Phi_3(u_3),
// Tridiagonal Swap-Block Cosine Bounds, and Joint Slit Cross-Radix Spectrum
// across L = 8..22 (and L = 24 multithreaded).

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

// Extended GCD for modular inverse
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

// Exact |Phi_2(v2)| and Tridiagonal Swap-Block Bound for given (L1, R2) and v2 in 0..2^L1
fn eval_phi2_and_tridiag(l1: usize, r2: usize, v2: u64, inv3_pows: &[u64]) -> (f64, f64) {
    let p2 = 1_u64 << l1;
    let mask = p2 - 1;
    let norm = binom_f64(l1 - 1, r2 - 1);

    // W_2(m, j) = exp(2*pi*i * ((v2 * inv3_pows[j]) << m mod 2^L1) / 2^L1)
    let mut dp_re = [0.0_f64; 32];
    let mut dp_im = [0.0_f64; 32];
    // m = 0, j = 0:
    let ph0 = (((v2 as u128 * inv3_pows[0] as u128) as u64) & mask) as f64 / (p2 as f64);
    let ang0 = 2.0 * PI * ph0;
    dp_re[0] = ang0.cos();
    dp_im[0] = ang0.sin();

    for m in 1..l1 {
        let j_max = m.min(r2 - 1);
        let j_min = if (r2 - 1) > (l1 - 1 - m) {
            (r2 - 1) - (l1 - 1 - m)
        } else {
            1
        };
        for j in (j_min..=j_max).rev() {
            let raw = (((v2 as u128 * inv3_pows[j] as u128) as u64) << m) & mask;
            let ang = 2.0 * PI * (raw as f64) / (p2 as f64);
            let (s, c) = ang.sin_cos();
            let prev_re = dp_re[j - 1];
            let prev_im = dp_im[j - 1];
            dp_re[j] += c * prev_re - s * prev_im;
            dp_im[j] += c * prev_im + s * prev_re;
        }
    }
    let phi2 = (dp_re[r2 - 1].hypot(dp_im[r2 - 1])) / norm;

    // Tridiagonal Swap-Block Bound pairing (2t-1, 2t) for t = 1 .. (l1-1)/2
    let mut tri = [0.0_f64; 32];
    tri[0] = 1.0;
    let t_pairs = (l1 - 1) / 2;
    for t in 1..=t_pairs {
        let m1 = 2 * t - 1;
        let mut next_tri = [0.0_f64; 32];
        let j_max = (2 * t).min(r2 - 1);
        for j in 0..=j_max {
            let mut val = tri[j]; // 0 ticks in {2t-1, 2t}
            if j >= 1 {
                // 1 tick in {2t-1, 2t}: 2 * |cos(pi * (v2 * 3^{-(j+1)} * 2^{2t-1} / 2^{L1}))|
                let raw = (((v2 as u128 * inv3_pows[j] as u128) as u64) << m1) & mask;
                let c_fac = 2.0 * (PI * (raw as f64) / (p2 as f64)).cos().abs();
                val += c_fac * tri[j - 1];
            }
            if j >= 2 {
                // 2 ticks in {2t-1, 2t}
                val += tri[j - 2];
            }
            next_tri[j] = val;
        }
        tri = next_tri;
    }
    if (l1 - 1) % 2 == 1 {
        for j in (1..r2).rev() {
            tri[j] += tri[j - 1];
        }
    }
    let tri_bound = tri[r2 - 1] / norm;
    (phi2, tri_bound)
}

// Exact |Phi_3(u3)| and Tridiagonal Swap-Block Bound for given (L0, R1) and u3 in 0..3^R1
fn eval_phi3_and_tridiag(l0: usize, r1: usize, u3: u64, pow3: &[u64]) -> (f64, f64) {
    let norm = binom_f64(l0 - 1, r1 - 1);
    let mut dp_re = [0.0_f64; 32];
    let mut dp_im = [0.0_f64; 32];
    // m = 0, j = 0: u3 * 2^0 / 3^1
    let ang0 = 2.0 * PI * ((u3 % 3) as f64) / 3.0;
    dp_re[0] = ang0.cos();
    dp_im[0] = ang0.sin();

    for m in 1..l0 {
        let j_max = m.min(r1 - 1);
        let j_min = if (r1 - 1) > (l0 - 1 - m) {
            (r1 - 1) - (l0 - 1 - m)
        } else {
            1
        };
        let two_m = 1_u64 << m;
        for j in (j_min..=j_max).rev() {
            let p3_j = pow3[j + 1];
            let rem = ((u3 as u128 * two_m as u128) % (p3_j as u128)) as u64;
            let ang = 2.0 * PI * (rem as f64) / (p3_j as f64);
            let (s, c) = ang.sin_cos();
            let prev_re = dp_re[j - 1];
            let prev_im = dp_im[j - 1];
            dp_re[j] += c * prev_re - s * prev_im;
            dp_im[j] += c * prev_im + s * prev_re;
        }
    }
    let phi3 = (dp_re[r1 - 1].hypot(dp_im[r1 - 1])) / norm;

    // Tridiagonal Swap-Block Bound pairing (2t-1, 2t)
    let mut tri = [0.0_f64; 32];
    tri[0] = 1.0;
    let t_pairs = (l0 - 1) / 2;
    for t in 1..=t_pairs {
        let two_m1 = 1_u64 << (2 * t - 1);
        let mut next_tri = [0.0_f64; 32];
        let j_max = (2 * t).min(r1 - 1);
        for j in 0..=j_max {
            let mut val = tri[j];
            if j >= 1 {
                let p3_j = pow3[j + 1];
                let rem = ((u3 as u128 * two_m1 as u128) % (p3_j as u128)) as u64;
                let c_fac = 2.0 * (PI * (rem as f64) / (p3_j as f64)).cos().abs();
                val += c_fac * tri[j - 1];
            }
            if j >= 2 {
                val += tri[j - 2];
            }
            next_tri[j] = val;
        }
        tri = next_tri;
    }
    if (l0 - 1) % 2 == 1 {
        for j in (1..r1).rev() {
            tri[j] += tri[j - 1];
        }
    }
    let tri_bound = tri[r1 - 1] / norm;
    (phi3, tri_bound)
}

fn v2_val(x: u64, l1: usize) -> usize {
    if x == 0 {
        l1
    } else {
        (x.trailing_zeros() as usize).min(l1)
    }
}

fn v3_val(mut x: u64, r1: usize) -> usize {
    if x == 0 {
        return r1;
    }
    let mut c = 0;
    while c < r1 && x % 3 == 0 {
        x /= 3;
        c += 1;
    }
    c
}

fn to_base3(mut x: u64, digits: usize) -> String {
    let mut s = Vec::with_capacity(digits);
    for _ in 0..digits {
        s.push(char::from_digit((x % 3) as u32, 10).unwrap());
        x /= 3;
    }
    s.reverse();
    s.into_iter().collect()
}

fn run_shell(l: usize) {
    let r = ((l as f64) * 2.0_f64.ln() / 3.0_f64.ln()).ceil() as usize;
    let p2 = 1_u64 << l;
    let mut pow3 = [1_u64; 32];
    for i in 1..=r {
        pow3[i] = pow3[i - 1] * 3;
    }
    let p3 = pow3[r];
    let inv3 = mod_inv(3, p2);
    let mut inv3_pows = vec![0_u64; r];
    for j in 0..r {
        inv3_pows[j] = mod_pow(inv3, (j + 1) as u64, p2);
    }

    // Parallel evaluation of Phi_2 across 0..P2
    let n_threads = 8usize;
    let mut phi2_vec = vec![0.0_f32; p2 as usize];
    let mut tri2_vec = vec![0.0_f32; p2 as usize];
    thread::scope(|s_scope| {
        let chunk = ((p2 as usize) + n_threads - 1) / n_threads;
        let inv3_ref = &inv3_pows;
        let mut p2_slices = phi2_vec.chunks_mut(chunk);
        let mut t2_slices = tri2_vec.chunks_mut(chunk);
        for tid in 0..n_threads {
            if let (Some(ps), Some(ts)) = (p2_slices.next(), t2_slices.next()) {
                let start = tid * chunk;
                s_scope.spawn(move || {
                    for (idx, (po, to)) in ps.iter_mut().zip(ts.iter_mut()).enumerate() {
                        let v2 = (start + idx) as u64;
                        let (p_val, t_val) = eval_phi2_and_tridiag(l, r, v2, inv3_ref);
                        *po = p_val as f32;
                        *to = t_val as f32;
                    }
                });
            }
        }
    });

    // Parallel evaluation of Phi_3 across 0..P3
    let mut phi3_vec = vec![0.0_f32; p3 as usize];
    let mut tri3_vec = vec![0.0_f32; p3 as usize];
    thread::scope(|s_scope| {
        let chunk = ((p3 as usize) + n_threads - 1) / n_threads;
        let mut p3_slices = phi3_vec.chunks_mut(chunk);
        let mut t3_slices = tri3_vec.chunks_mut(chunk);
        for tid in 0..n_threads {
            if let (Some(ps), Some(ts)) = (p3_slices.next(), t3_slices.next()) {
                let start = tid * chunk;
                let pow3_copy = pow3;
                s_scope.spawn(move || {
                    for (idx, (po, to)) in ps.iter_mut().zip(ts.iter_mut()).enumerate() {
                        let u3 = (start + idx) as u64;
                        let (p_val, t_val) = eval_phi3_and_tridiag(l, r, u3, &pow3_copy);
                        *po = p_val as f32;
                        *to = t_val as f32;
                    }
                });
            }
        }
    });

    // Summarize Phi_2 by s = L - v2(v2)
    let mut max_phi2_s = vec![(0.0_f32, 0_u64); l + 1];
    let mut max_tri2_s = vec![(0.0_f32, 0_u64); l + 1];
    let mut l2_phi2 = 0.0_f64;
    for v2 in 1..p2 {
        let s = l - v2_val(v2, l);
        let p = phi2_vec[v2 as usize];
        let t = tri2_vec[v2 as usize];
        l2_phi2 += (p as f64) * (p as f64);
        if p > max_phi2_s[s].0 {
            max_phi2_s[s] = (p, v2);
        }
        if t > max_tri2_s[s].0 {
            max_tri2_s[s] = (t, v2);
        }
    }

    // Summarize Phi_3 by r_depth = R - v3(u3)
    let mut max_phi3_r = vec![(0.0_f32, 0_u64); r + 1];
    let mut max_tri3_r = vec![(0.0_f32, 0_u64); r + 1];
    let mut l2_phi3 = 0.0_f64;
    for u3 in 1..p3 {
        let rd = r - v3_val(u3, r);
        let p = phi3_vec[u3 as usize];
        let t = tri3_vec[u3 as usize];
        l2_phi3 += (p as f64) * (p as f64);
        if p > max_phi3_r[rd].0 {
            max_phi3_r[rd] = (p, u3);
        }
        if t > max_tri3_r[rd].0 {
            max_tri3_r[rd] = (t, u3);
        }
    }

    println!("==================================================================");
    println!("SHELL L = {} (R = {}, P2 = {}, P3 = {})", l, r, p2, p3);
    println!(
        "  Parseval sum_{{v2!=0}} |Phi_2|^2 = {:.4} (2^L / binom = {:.4}), sum_{{u3!=0}} |Phi_3|^2 = {:.4}",
        l2_phi2,
        (p2 as f64) / binom_f64(l - 1, r - 1),
        l2_phi3
    );

    if l == 14 || l == 18 {
        println!("  --- Phi_2(v2) maxima by 2-adic depth s ---");
        for s in 1..=l {
            let (mp, cv) = max_phi2_s[s];
            let (mt, tv) = max_tri2_s[s];
            let odd_part = cv >> (l - s);
            println!(
                "    s={:2}: max|Phi_2|={:.6} (v2={}, odd={}) | max_Tridiag2={:.6} (odd={})",
                s,
                mp,
                cv,
                odd_part,
                mt,
                tv >> (l - s)
            );
        }
        println!("  --- Phi_3(u3) maxima by 3-adic depth r_d ---");
        for rd in 1..=r {
            let (mp, cu) = max_phi3_r[rd];
            let (mt, tu) = max_tri3_r[rd];
            println!(
                "    r={:2}: max|Phi_3|={:.6} (u3={} [{}]) | max_Tridiag3={:.6} ([{}])",
                rd,
                mp,
                cu,
                to_base3(cu, r),
                mt,
                to_base3(tu, r)
            );
        }
    } else {
        let (mp2, cv2) = max_phi2_s[l];
        let (mt2, _) = max_tri2_s[l];
        let (mp3, cu3) = max_phi3_r[r];
        let (mt3, _) = max_tri3_r[r];
        println!(
            "  Top depth s=L: max|Phi_2|={:.6} (v2={}), max_Tri2={:.6} | Top depth r=R: max|Phi_3|={:.6} (u3={} [{}]), max_Tri3={:.6}",
            mp2, cv2, mt2, mp3, cu3, to_base3(cu3, r), mt3
        );
    }

    // Joint Slit Scan: 1 <= k <= 2 * P3 (and also 1 <= k <= 8 * P3), mixed modes (P3 nmid k, 2^{L-1} nmid k)
    // Check ov1 = 0 (can check ov1 = 1 too; note multiplying u3 by 2^{-1} mod P3 just permutes u3 preserving v3)
    let inv_2_2l = mod_inv(mod_pow(2, (2 * l) as u64, p3), p3); // 2^{-(L0+L1+ov1)} mod P3 for L0=L1=L, ov1=0
    let inv_p3_mod_p2 = mod_inv(p3, p2);
    let k_max = 2 * p3;

    let mut max_prod_exact = 0.0_f32;
    let mut best_k_exact = 0_u64;
    let mut max_prod_tri = 0.0_f32;
    let mut best_k_tri = 0_u64;
    let mut sum_prod_exact = 0.0_f64;
    let mut sum_weighted_slit = 0.0_f64; // sum_{k=1}^{M/2} min(1, 2*P3 / (pi*k)) * |Phi3 * Phi2|? Wait, check exact slit kernel!

    // Also check ALL k up to 16 * P3 (capped at M/2) for weighted Weyl error!
    let m_tot = (p3 as u128) * (p2 as u128);
    let k_scan = (16 * p3).min((m_tot / 2) as u64);

    for k in 1..=k_scan {
        if k % p3 == 0 || (k & ((1_u64 << (l - 1)) - 1)) == 0 {
            continue; // pure horizontal, pure vertical, or odd-parity mode 2^{L-1} | k
        }
        let u3 = ((k as u128 * inv_2_2l as u128) % (p3 as u128)) as u64;
        let k2 = ((k as u128 * inv_p3_mod_p2 as u128) & ((p2 - 1) as u128)) as u64;
        let v2 = (p2 - k2) & (p2 - 1);

        let pe = phi3_vec[u3 as usize] * phi2_vec[v2 as usize];
        let pt = tri3_vec[u3 as usize] * tri2_vec[v2 as usize];

        if k <= k_max {
            if pe > max_prod_exact {
                max_prod_exact = pe;
                best_k_exact = k;
            }
            if pt > max_prod_tri {
                max_prod_tri = pt;
                best_k_tri = k;
            }
            sum_prod_exact += pe as f64;
        }
        // Slit length |I_slit| = 2^{L-1}, M = P3 * 2^L => |I_slit|/M = 1 / (2 * P3)
        // Normalized kernel |hat{1}_{I}(k)| / (|I|/M) = |sin(pi * k / (2 * P3))| / ((M / (2 * P3)) * |sin(pi * k / M)|) ... wait:
        // |hat{1}_I(k)| = |sin(pi * k * |I| / M)| / (M * sin(pi * k / M))
        // Divided by (|I|/M): |sin(pi * k / (2 * P3))| / (2^(L-1) * sin(pi * k / (P3 * 2^L)))
        let x_num = PI * (k as f64) / ((2 * p3) as f64);
        let x_den = PI * (k as f64) / (m_tot as f64);
        let kern_rel = x_num.sin().abs() / (((1_u64 << (l - 1)) as f64) * x_den.sin());
        sum_weighted_slit += 2.0 * kern_rel * (pe as f64); // factor 2 for +k and -k
    }

    let b_u3 = ((best_k_exact as u128 * inv_2_2l as u128) % (p3 as u128)) as u64;
    let b_k2 = ((best_k_exact as u128 * inv_p3_mod_p2 as u128) & ((p2 - 1) as u128)) as u64;
    let b_v2 = (p2 - b_k2) & (p2 - 1);
    let b_r = r - v3_val(b_u3, r);
    let b_s = l - v2_val(b_v2, l);

    let t_u3 = ((best_k_tri as u128 * inv_2_2l as u128) % (p3 as u128)) as u64;
    let t_k2 = ((best_k_tri as u128 * inv_p3_mod_p2 as u128) & ((p2 - 1) as u128)) as u64;
    let t_v2 = (p2 - t_k2) & (p2 - 1);
    let t_r = r - v3_val(t_u3, r);
    let t_s = l - v2_val(t_v2, l);

    println!(
        "  JOINT SLIT (1 <= k <= 2*3^R): sup|Phi3*Phi2| = {:.6e} (-log2/L = {:.4}) at k={} (r={}, s={}, |Phi3|={:.5}, |Phi2|={:.5})",
        max_prod_exact,
        -(max_prod_exact as f64).log2() / (l as f64),
        best_k_exact,
        b_r,
        b_s,
        phi3_vec[b_u3 as usize],
        phi2_vec[b_v2 as usize]
    );
    println!(
        "  JOINT TRIDIAG BOUND (1 <= k <= 2*3^R): sup(Tri3*Tri2) = {:.6e} (-log2/L = {:.4}) at k={} (r={}, s={}, Tri3={:.5}, Tri2={:.5})",
        max_prod_tri,
        -(max_prod_tri as f64).log2() / (l as f64),
        best_k_tri,
        t_r,
        t_s,
        tri3_vec[t_u3 as usize],
        tri2_vec[t_v2 as usize]
    );
    println!(
        "  SUMS: sum_{{k<=2*P3}} |Phi3*Phi2| = {:.5} | Rel Weyl Error (|k|<=16*P3) = {:.5}",
        sum_prod_exact,
        sum_weighted_slit
    );
}

fn main() {
    for l in [8, 10, 12, 14, 16, 18, 20, 22] {
        run_shell(l);
    }
}
