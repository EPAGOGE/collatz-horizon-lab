// Test larger block sizes B = 256, 1024, 4096, 16384, 65536 across L1 = 17..23
// to see if Rigorous_Total(B) / Main = (Block_Unsigned(B) + Exact_Lipschitz_Error(B)) / Main
// drops strictly below 1.000x, OR hits a floor at the m=0 main-lobe block!

use std::f64::consts::PI;
use std::thread;

#[inline]
fn c_add(a: (f64, f64), b: (f64, f64)) -> (f64, f64) { (a.0 + b.0, a.1 + b.1) }
#[inline]
fn c_mul(a: (f64, f64), b: (f64, f64)) -> (f64, f64) { (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0) }
#[inline]
fn c_scale(a: (f64, f64), s: f64) -> (f64, f64) { (a.0 * s, a.1 * s) }
#[inline]
fn c_abs(a: (f64, f64)) -> f64 { (a.0 * a.0 + a.1 * a.1).sqrt() }
#[inline]
fn c_exp(theta: f64) -> (f64, f64) { (theta.cos(), theta.sin()) }

fn mod_pow(mut base: u128, mut exp: u128, m: u128) -> u128 {
    let mut res = 1u128; base %= m;
    while exp > 0 {
        if (exp & 1) == 1 { res = (res * base) % m; }
        base = (base * base) % m; exp >>= 1;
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

fn main() {
    println!("=== FEJER-SMOOTHED (ZERO-TAIL!) BLOCK-FREQUENCY DISPERSION UP TO L1 = 23 ===");
    // Use exact Fejer / Triangle-smoothed band-limited weight Lambda(k) = max(0, 1 - |k|/K0) * W_tilde(k)
    // with K0 = 4 * P3 (zero tail outside |k| <= K0!), and test rigorous block triangle inequality
    // |sum_{k=1}^{K0} g(k) a_k| <= sum_m |g(k_m)| |sum_{k in J_m} a_k| + sum_m sum_{k in J_m} |g(k) - g(k_m)| |a_k|!
    println!("L1 | R1 | ov | Signed_Fejer | B=1 Unsig | B=1024 Tot(Blk+Err) | B=4096 Tot(Blk+Err) | B=16384 Tot(Blk+Err) | B=65536 Tot(Blk+Err)");
    println!("---+----+----+--------------+-----------+---------------------+---------------------+----------------------+---------------------");

    for &l1 in &[17usize, 19, 20, 21, 22, 23] {
        let r1 = ((l1 as f64) * 2.0f64.ln() / 3.0f64.ln()).ceil() as usize;
        let mut p3_pows = vec![1u128; r1 + 2];
        for i in 1..=r1 + 1 { p3_pows[i] = p3_pows[i - 1] * 3; }
        let p3 = p3_pows[r1];
        let p2 = 1u128 << l1;
        let ov1: usize = if p3 > 2 * p2 { 1 } else { 0 };
        let m_mod = p3 * p2;

        let lo_s = (1u128 << (l1 - 1)).max(p3 / (1u128 << (1 + ov1)) + 1);
        let hi_s = (1u128 << l1).min((p3 + (1u128 << ov1) - 1) / (1u128 << ov1));
        if lo_s >= hi_s { continue; }
        let lo_odd = if lo_s % 2 == 1 { lo_s } else { lo_s + 1 };
        let hi_odd = if (hi_s - 1) % 2 == 1 { hi_s - 1 } else { hi_s - 2 };
        let n_odd = ((hi_odd - lo_odd) / 2 + 1) as f64;
        let y0 = 0.5 * ((lo_odd + hi_odd) as f64);
        let main_coeff = (2.0 * n_odd) / (m_mod as f64);

        let mut inv3_pows = vec![1u128; r1 + 2];
        let inv3_1 = mod_inv(3, p2);
        for i in 1..=r1 + 1 { inv3_pows[i] = (inv3_pows[i - 1] * inv3_1) & (p2 - 1); }

        let inv2_shift = mod_inv(mod_pow(2, (2 * l1 + ov1) as u128, p3), p3);
        let inv3_r1 = mod_inv(p3 % p2, p2);

        let n_th = 8usize;
        let chunk3 = (p3 as usize + n_th - 1) / n_th;
        let mut h3 = Vec::new();
        for t in 0..n_th {
            let st = t * chunk3;
            let en = ((t + 1) * chunk3).min(p3 as usize);
            if st >= en { continue; }
            let p3p = p3_pows.clone();
            h3.push(thread::spawn(move || {
                let mut out = Vec::with_capacity(en - st);
                for u in st..en { out.push(phi3_dp_clean(l1, r1, u as u128, &p3p)); }
                out
            }));
        }
        let mut phi3_tab = Vec::with_capacity(p3 as usize);
        for h in h3 { phi3_tab.extend(h.join().unwrap()); }

        let chunk2 = (p2 as usize + n_th - 1) / n_th;
        let mut h2 = Vec::new();
        for t in 0..n_th {
            let st = t * chunk2;
            let en = ((t + 1) * chunk2).min(p2 as usize);
            if st >= en { continue; }
            let inv3p = inv3_pows.clone();
            h2.push(thread::spawn(move || {
                let mut out = Vec::with_capacity(en - st);
                for v in st..en { out.push(phi2_dp_clean(l1, r1, v as u128, &inv3p)); }
                out
            }));
        }
        let mut phi2_tab = Vec::with_capacity(p2 as usize);
        for h in h2 { phi2_tab.extend(h.join().unwrap()); }

        let k0 = (4 * p3) as usize;
        let g_of = |kf: f64| -> f64 {
            let fejer = (1.0 - kf / (k0 as f64)).max(0.0);
            let ang = 2.0 * PI * kf / (m_mod as f64);
            let wt = (2.0 / (m_mod as f64)) * ((ang * n_odd).sin() / ang.sin());
            fejer * wt
        };

        let mut signed = 0.0f64;
        let mut b1_u = 0.0f64;
        let bs = [1024usize, 4096, 16384, 65536];
        let mut blk_u = [0.0f64; 4];
        let mut blk_e = [0.0f64; 4];

        // Process in chunks of 65536 so we can compute exact |g(k) - g(k_mid)| with zero loose constants!
        let mut terms = Vec::with_capacity(65536);
        for base_k in (1..=k0).step_by(65536) {
            terms.clear();
            let end_k = (base_k + 65535).min(k0);
            for k in base_k..=end_k {
                let ku = k as u128;
                let u3 = ((ku % p3) * inv2_shift) % p3;
                let v2 = ((p2 - ((ku * inv3_r1) & (p2 - 1))) & (p2 - 1)) as usize;
                let is_mixed = (u3 != 0) && (v2 != 0) && (v2 != ((p2 >> 1) as usize));
                let prod = if is_mixed { c_mul(phi3_tab[u3 as usize], phi2_tab[v2]) } else { (0.0, 0.0) };
                let cph = c_exp(-2.0 * PI * (k as f64) * y0 / (m_mod as f64));
                let term = c_mul(cph, prod);
                let gk = g_of(k as f64);
                signed += 2.0 * gk * term.0;
                b1_u += 2.0 * gk.abs() * c_abs(prod);
                terms.push((k, gk, term, c_abs(prod)));
            }
            for (bi, &bsize) in bs.iter().enumerate() {
                for sub in terms.chunks(bsize) {
                    let k_mid = 0.5 * ((sub.first().unwrap().0 + sub.last().unwrap().0) as f64);
                    let g_mid = g_of(k_mid);
                    let mut s_term = (0.0f64, 0.0f64);
                    let mut s_diff = 0.0f64;
                    for &(_, gk, tm, ab) in sub {
                        s_term = c_add(s_term, tm);
                        s_diff += (gk - g_mid).abs() * ab;
                    }
                    blk_u[bi] += 2.0 * g_mid.abs() * c_abs(s_term);
                    blk_e[bi] += 2.0 * s_diff;
                }
            }
        }

        let fmt_cell = |bi: usize| -> String {
            let u = blk_u[bi] / main_coeff;
            let e = blk_e[bi] / main_coeff;
            format!("{:5.2}x ({:.2}+{:.2})", u + e, u, e)
        };
        println!(
            "{:2} | {:2} | {}  | {:+11.4}% | {:8.2}x | {:>19} | {:>19} | {:>20} | {:>19}",
            l1, r1, ov1,
            100.0 * signed / main_coeff,
            b1_u / main_coeff,
            fmt_cell(0), fmt_cell(1), fmt_cell(2), fmt_cell(3)
        );
    }
}
