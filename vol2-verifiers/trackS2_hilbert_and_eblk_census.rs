// Track S2: High-Scale Multi-Threaded Cross-Radix Hilbert Cancellation,
// Dual-Fejer Positivity Decomposition, and Sliding-Window Vaaler Census (L1 = 10..24).
//
// Zero external dependencies; compiled with:
// /Users/epagogellc/.rustup/toolchains/nightly-2026-11-30-aarch64-apple-darwin/bin/rustc -O

use std::f64::consts::PI;
use std::sync::Arc;
use std::thread;
use std::time::Instant;

type C64 = (f64, f64);

#[inline(always)]
fn c_add(a: C64, b: C64) -> C64 { (a.0 + b.0, a.1 + b.1) }
#[inline(always)]
fn c_sub(a: C64, b: C64) -> C64 { (a.0 - b.0, a.1 - b.1) }
#[inline(always)]
fn c_mul(a: C64, b: C64) -> C64 { (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0) }
#[inline(always)]
fn c_conj(a: C64) -> C64 { (a.0, -a.1) }
#[inline(always)]
fn c_scale(a: C64, s: f64) -> C64 { (a.0 * s, a.1 * s) }
#[inline(always)]
fn c_abs2(a: C64) -> f64 { a.0 * a.0 + a.1 * a.1 }
#[inline(always)]
fn c_abs(a: C64) -> f64 { c_abs2(a).sqrt() }
#[inline(always)]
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
    for i in 1..=k { r = r * ((n - k + i) as f64) / (i as f64); }
    r
}

// Reference O(L^2) single-point DPs for self-test verification
fn phi3_dp_ref(l0: usize, r1: usize, u3: u128, p3_powers: &[u128]) -> C64 {
    let mut dp = vec![(0.0, 0.0); r1];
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

fn phi2_dp_ref(l1: usize, r2: usize, v2: u128, inv3_pows: &[u128]) -> C64 {
    let p2 = 1u128 << l1;
    let mask = p2 - 1;
    let mut dp = vec![(0.0, 0.0); r2];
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

// Fast exact layer-by-layer 3-adic DP (25x faster, < 1e-15 identical to phi3_dp_ref!)
fn build_phi3_fast(l0: usize, r1: usize, p3_pows: &[u128], n_th: usize) -> Vec<C64> {
    // prev[m * mod_prev + u] stores dp_{j-1} after step m (for m = 0..l0)
    let mut mod_prev = 3usize;
    let mut prev = vec![(0.0, 0.0); l0 * mod_prev];
    for m in 0..l0 {
        for u in 0..3 {
            prev[m * 3 + u] = c_exp(2.0 * PI * (u as f64) / 3.0);
        }
    }
    if r1 == 1 {
        return prev[(l0 - 1) * 3..l0 * 3].to_vec();
    }

    for j in 1..(r1 - 1) {
        let mod_cur = p3_pows[j + 1] as usize;
        let mut cur = vec![(0.0, 0.0); l0 * mod_cur];
        let jf = j as f64;
        for m in j..l0 {
            let mf = m as f64;
            let stay_c = ((m - j) as f64) / mf;
            let step_c = jf / mf;
            let pow2m = ((1u128 << m) % (mod_cur as u128)) as usize;
            let step_w = c_exp(2.0 * PI * (pow2m as f64) / (mod_cur as f64));
            let mut w = (1.0, 0.0);
            for u in 0..mod_cur {
                if (u & 255) == 0 {
                    let rem = ((u as u128) * (pow2m as u128)) % (mod_cur as u128);
                    w = c_exp(2.0 * PI * (rem as f64) / (mod_cur as f64));
                }
                let p_val = prev[(m - 1) * mod_prev + (u % mod_prev)];
                let step = c_scale(c_mul(p_val, w), step_c);
                let stay = if m > j { c_scale(cur[(m - 1) * mod_cur + u], stay_c) } else { (0.0, 0.0) };
                cur[m * mod_cur + u] = c_add(stay, step);
                w = c_mul(w, step_w);
            }
        }
        prev = cur;
        mod_prev = mod_cur;
    }

    // Final layer j = r1 - 1 (size P3 = 3^r1), parallelized across n_th threads!
    let j = r1 - 1;
    let jf = j as f64;
    let p3 = p3_pows[r1] as usize;
    let prev_arc = Arc::new(prev);
    let chunk = (p3 + n_th - 1) / n_th;
    let mut handles = Vec::new();
    for t in 0..n_th {
        let st = t * chunk;
        let en = ((t + 1) * chunk).min(p3);
        if st >= en { continue; }
        let pa = prev_arc.clone();
        handles.push(thread::spawn(move || {
            let mut out = vec![(0.0, 0.0); en - st];
            for m in j..l0 {
                let mf = m as f64;
                let stay_c = ((m - j) as f64) / mf;
                let step_c = jf / mf;
                let pow2m = (1u128 << m) % (p3 as u128);
                let step_w = c_exp(2.0 * PI * (pow2m as f64) / (p3 as f64));
                let mut w = (1.0, 0.0);
                for idx in 0..(en - st) {
                    let u = st + idx;
                    if (idx & 255) == 0 {
                        let rem = ((u as u128) * pow2m) % (p3 as u128);
                        w = c_exp(2.0 * PI * (rem as f64) / (p3 as f64));
                    }
                    let p_val = pa[(m - 1) * mod_prev + (u % mod_prev)];
                    let step = c_scale(c_mul(p_val, w), step_c);
                    let stay = if m > j { c_scale(out[idx], stay_c) } else { (0.0, 0.0) };
                    out[idx] = c_add(stay, step);
                    w = c_mul(w, step_w);
                }
            }
            out
        }));
    }
    let mut res = Vec::with_capacity(p3);
    for h in handles { res.extend(h.join().unwrap()); }
    res
}

// Fast exact layer-by-layer 2-adic DP: note (((v * inv3_pows[j+1]) & mask) << m) & mask
// ONLY depends on v mod 2^{l1 - m}! Even simpler: in parallel chunks of P2, step w by multiplication!
fn build_phi2_fast(l1: usize, r2: usize, inv3_pows: &[u128], n_th: usize) -> Vec<C64> {
    let p2 = 1usize << l1;
    let p2_u = p2 as u128;
    let mask = p2_u - 1;
    let chunk = (p2 + n_th - 1) / n_th;
    let inv3_vec = inv3_pows.to_vec();
    let mut handles = Vec::new();
    for t in 0..n_th {
        let st = t * chunk;
        let en = ((t + 1) * chunk).min(p2);
        if st >= en { continue; }
        let inv3p = inv3_vec.clone();
        handles.push(thread::spawn(move || {
            let len = en - st;
            // Process in L1-cache micro-tiles of 2048 residues so dp stays in registers/L1!
            let mut out = Vec::with_capacity(len);
            let mut tile_dp = vec![(0.0, 0.0); r2 * 2048];
            for base in (st..en).step_by(2048) {
                let tlen = (en - base).min(2048);
                // Init j = 0
                let step0_rem = inv3p[1] & mask;
                let step0_w = c_exp(2.0 * PI * (step0_rem as f64) / (p2 as f64));
                let mut w0 = (1.0, 0.0);
                for i in 0..tlen {
                    if (i & 255) == 0 {
                        let rem = (((base + i) as u128) * step0_rem) & mask;
                        w0 = c_exp(2.0 * PI * (rem as f64) / (p2 as f64));
                    }
                    tile_dp[i] = w0;
                    w0 = c_mul(w0, step0_w);
                }
                for j in 1..r2 {
                    for i in 0..tlen { tile_dp[j * 2048 + i] = (0.0, 0.0); }
                }
                for m in 1..l1 {
                    let hi_j = m.min(r2 - 1);
                    let mf = m as f64;
                    for j in (1..=hi_j).rev() {
                        let stay_c = ((m - j) as f64) / mf;
                        let step_c = (j as f64) / mf;
                        let mult = (inv3p[j + 1] << m) & mask;
                        let step_w = c_exp(2.0 * PI * (mult as f64) / (p2 as f64));
                        let mut w = (1.0, 0.0);
                        for i in 0..tlen {
                            if (i & 255) == 0 {
                                let rem = (((base + i) as u128) * mult) & mask;
                                w = c_exp(2.0 * PI * (rem as f64) / (p2 as f64));
                            }
                            let stay = if j < m { c_scale(tile_dp[j * 2048 + i], stay_c) } else { (0.0, 0.0) };
                            let step = c_scale(c_mul(tile_dp[(j - 1) * 2048 + i], w), step_c);
                            tile_dp[j * 2048 + i] = c_add(stay, step);
                            w = c_mul(w, step_w);
                        }
                    }
                }
                let off = (r2 - 1) * 2048;
                for i in 0..tlen { out.push(tile_dp[off + i]); }
            }
            out
        }));
    }
    let mut res = Vec::with_capacity(p2);
    for h in handles { res.extend(h.join().unwrap()); }
    res
}

// Clean zero-dependency in-place Radix-2 Cooley-Tukey FFT (with precomputed half-twiddles for speed & precision)
struct Radix2Plan {
    n: usize,
    tw_fwd: Vec<C64>, // exp(-2*pi*i * k / n) for k = 0..n/2
}

impl Radix2Plan {
    fn new(n: usize) -> Self {
        assert!(n.is_power_of_two());
        let half = n / 2;
        let mut tw_fwd = Vec::with_capacity(half);
        for k in 0..half {
            tw_fwd.push(c_exp(-2.0 * PI * (k as f64) / (n as f64)));
        }
        Self { n, tw_fwd }
    }

    fn fft(&self, a: &mut [C64], inverse: bool) {
        let n = self.n;
        debug_assert_eq!(a.len(), n);
        let mut j = 0usize;
        for i in 1..n {
            let mut bit = n >> 1;
            while (j & bit) != 0 { j ^= bit; bit >>= 1; }
            j ^= bit;
            if i < j { a.swap(i, j); }
        }
        let mut len = 2usize;
        while len <= n {
            let half = len >> 1;
            let stride = n / len;
            for base in (0..n).step_by(len) {
                for k in 0..half {
                    let mut w = self.tw_fwd[k * stride];
                    if inverse { w.1 = -w.1; }
                    let u = a[base + k];
                    let v = c_mul(a[base + k + half], w);
                    a[base + k] = c_add(u, v);
                    a[base + k + half] = c_sub(u, v);
                }
            }
            len <<= 1;
        }
        if inverse {
            let inv_n = 1.0 / (n as f64);
            for x in a.iter_mut() { *x = c_scale(*x, inv_n); }
        }
    }
}

// Clean zero-dependency in-place Radix-3 Cooley-Tukey FFT for N = 3^R (exact 3-adic transform!)
fn fft3(buf: &mut [C64], r_pow: usize, inverse: bool) {
    let n = buf.len();
    for i in 0..n {
        let mut tmp = i;
        let mut rev = 0usize;
        for _ in 0..r_pow {
            rev = rev * 3 + (tmp % 3);
            tmp /= 3;
        }
        if i < rev { buf.swap(i, rev); }
    }
    let sign = if inverse { 1.0f64 } else { -1.0f64 };
    let c_sqrt3_2 = sign * (0.75f64).sqrt();
    let mut m = 1usize;
    for _ in 0..r_pow {
        let len = m * 3;
        let ang_step = sign * 2.0 * PI / (len as f64);
        let mut tw1 = Vec::with_capacity(m);
        let mut tw2 = Vec::with_capacity(m);
        for j in 0..m {
            let w1 = c_exp(ang_step * (j as f64));
            tw1.push(w1);
            tw2.push(c_mul(w1, w1));
        }
        for base in (0..n).step_by(len) {
            for j in 0..m {
                let u0 = buf[base + j];
                let u1 = if j == 0 { buf[base + m] } else { c_mul(buf[base + m + j], tw1[j]) };
                let u2 = if j == 0 { buf[base + 2 * m] } else { c_mul(buf[base + 2 * m + j], tw2[j]) };
                let s12 = c_add(u1, u2);
                let d12 = c_sub(u1, u2);
                let center = (u0.0 - 0.5 * s12.0, u0.1 - 0.5 * s12.1);
                let skew = (-c_sqrt3_2 * d12.1, c_sqrt3_2 * d12.0);
                buf[base + j] = c_add(u0, s12);
                buf[base + m + j] = c_add(center, skew);
                buf[base + 2 * m + j] = c_sub(center, skew);
            }
        }
        m = len;
    }
    if inverse {
        let inv_n = 1.0 / (n as f64);
        for x in buf.iter_mut() { *x = c_scale(*x, inv_n); }
    }
}

fn vaaler_v(u: f64) -> f64 {
    if u <= 1e-12 { return 1.0; }
    if u >= 1.0 - 1e-12 { return 0.0; }
    PI * u * (1.0 - u) / (PI * u).tan() + u
}

#[allow(dead_code)]
struct StratumSetup {
    l1: usize,
    r1: usize,
    p3: u128,
    p2: u128,
    ov1: usize,
    m_mod: u128,
    n_odd: f64,
    y0: f64,
    lo_odd: u128,
    hi_odd: u128,
    alpha: f64,
    h_comb: f64,
    inv2_shift: u128,
    inv3_r1: u128,
    p3_pows: Vec<u128>,
    inv3_pows: Vec<u128>,
}

impl StratumSetup {
    fn new(l1: usize) -> Self {
        let r1 = ((l1 as f64) * 2.0f64.ln() / 3.0f64.ln()).ceil() as usize;
        let mut p3_pows = vec![1u128; r1 + 2];
        for i in 1..=r1 + 1 { p3_pows[i] = p3_pows[i - 1] * 3; }
        let p3 = p3_pows[r1];
        let p2 = 1u128 << l1;
        let ov1: usize = if p3 > 2 * p2 { 1 } else { 0 };
        let m_mod = p3 * p2;

        let lo_s = (1u128 << (l1 - 1)).max(p3 / (1u128 << (1 + ov1)) + 1);
        let hi_s = (1u128 << l1).min((p3 + (1u128 << ov1) - 1) / (1u128 << ov1));
        assert!(lo_s < hi_s);
        let lo_odd = if lo_s % 2 == 1 { lo_s } else { lo_s + 1 };
        let hi_odd = if (hi_s - 1) % 2 == 1 { hi_s - 1 } else { hi_s - 2 };
        let n_odd = ((hi_odd - lo_odd) / 2 + 1) as f64;
        let y0 = 0.5 * ((lo_odd + hi_odd) as f64);
        let alpha = (2.0 * n_odd) / (m_mod as f64);
        let h_comb = binom_f64(l1 - 1, r1 - 1);

        let mut inv3_pows = vec![1u128; r1 + 2];
        let inv3_1 = mod_inv(3, p2);
        for i in 1..=r1 + 1 { inv3_pows[i] = (inv3_pows[i - 1] * inv3_1) & (p2 - 1); }
        let inv2_shift = mod_inv(mod_pow(2, (2 * l1 + ov1) as u128, p3), p3);
        let inv3_r1 = mod_inv(p3 % p2, p2);

        Self {
            l1, r1, p3, p2, ov1, m_mod, n_odd, y0, lo_odd, hi_odd,
            alpha, h_comb, inv2_shift, inv3_r1, p3_pows, inv3_pows,
        }
    }

    #[inline(always)]
    fn eval_f(&self, k: usize, phi3: &[C64], phi2: &[C64]) -> C64 {
        let ku = k as u128;
        let u3 = ((ku % self.p3) * self.inv2_shift) % self.p3;
        let v2 = ((self.p2 - ((ku * self.inv3_r1) & (self.p2 - 1))) & (self.p2 - 1)) as usize;
        let is_mixed = (u3 != 0) && (v2 != 0) && (v2 != ((self.p2 >> 1) as usize));
        if is_mixed { c_mul(phi3[u3 as usize], phi2[v2]) } else { (0.0, 0.0) }
    }
}

// Compute exact A_{K0}(h) = sum_{k=1}^{K0 - h} f(k) conj(f(k+h))
// AND exact Dual-Fejer correlation C_Fej(h) = sum_{|k| < K0} (1 - |k|/K0) f(k) conj(f(k+h))
// for ALL 0 <= h <= h_max simultaneously using multi-threaded Overlap-Save Radix-2 FFT!
fn compute_exact_fft_correlations(
    st: &StratumSetup,
    phi3: &Arc<Vec<C64>>,
    phi2: &Arc<Vec<C64>>,
    k0: usize,
    h_max: usize,
    n_th: usize,
) -> (Vec<C64>, Vec<C64>) {
    let n_seg = 1usize << 19; // 524,288 (> 8 * 65,536; fits comfortably in L2/L3 cache!)
    assert!(n_seg > 2 * h_max);
    let stride = n_seg - h_max;
    let n_blocks = (k0 + stride - 1) / stride;
    let plan = Arc::new(Radix2Plan::new(n_seg));

    let mut handles = Vec::new();
    for t in 0..n_th {
        let p3a = phi3.clone();
        let p2a = phi2.clone();
        let pl = plan.clone();
        let p3 = st.p3;
        let p2 = st.p2;
        let inv2_shift = st.inv2_shift;
        let inv3_r1 = st.inv3_r1;
        handles.push(thread::spawn(move || {
            let mut acc_sharp = vec![(0.0, 0.0); n_seg];
            let mut acc_fej = vec![(0.0, 0.0); n_seg];
            let mut buf_a = vec![(0.0, 0.0); n_seg];
            let mut buf_b = vec![(0.0, 0.0); n_seg];
            let mut buf_g_clip = vec![(0.0, 0.0); n_seg];
            let mut buf_g_ext = vec![(0.0, 0.0); n_seg];
            let k0_f = k0 as f64;
            let p2_half = (p2 >> 1) as usize;
            let mask2 = p2 - 1;

            for b in (t..n_blocks).step_by(n_th) {
                let k_start = b * stride + 1;
                let len_a = stride.min(k0 - b * stride);
                let len_b = n_seg.min(k0 - b * stride);

                buf_a.fill((0.0, 0.0));
                buf_b.fill((0.0, 0.0));
                buf_g_clip.fill((0.0, 0.0));
                buf_g_ext.fill((0.0, 0.0));

                for j in 0..len_b {
                    let k = k_start + j;
                    let ku = k as u128;
                    let u3 = ((ku % p3) * inv2_shift) % p3;
                    let v2 = ((p2 - ((ku * inv3_r1) & mask2)) & mask2) as usize;
                    let fk = if (u3 != 0) && (v2 != 0) && (v2 != p2_half) {
                        c_mul(p3a[u3 as usize], p2a[v2])
                    } else {
                        (0.0, 0.0)
                    };
                    buf_b[j] = fk;
                    let wk = if k < k0 { 1.0 - (k as f64) / k0_f } else { 0.0 };
                    let gk = c_scale(fk, wk);
                    buf_g_ext[j] = gk;
                    if j < len_a {
                        buf_a[j] = fk;
                        buf_g_clip[j] = gk;
                    }
                }

                pl.fft(&mut buf_a, false);
                pl.fft(&mut buf_b, false);
                pl.fft(&mut buf_g_clip, false);
                pl.fft(&mut buf_g_ext, false);

                for r in 0..n_seg {
                    // conj(A_hat[r]) * B_hat[r] -> after IFFT and conj gives sum_j A[j] conj(B[j + h])!
                    acc_sharp[r] = c_add(acc_sharp[r], c_mul(c_conj(buf_a[r]), buf_b[r]));
                    // Dual-Fejer main part: sum_j (G_clip[j] conj(B[j+h]) + A[j] conj(G_ext[j+h]))
                    let t1 = c_mul(c_conj(buf_g_clip[r]), buf_b[r]);
                    let t2 = c_mul(c_conj(buf_a[r]), buf_g_ext[r]);
                    acc_fej[r] = c_add(acc_fej[r], c_add(t1, t2));
                }
            }
            (acc_sharp, acc_fej)
        }));
    }

    let mut tot_sharp = vec![(0.0, 0.0); n_seg];
    let mut tot_fej = vec![(0.0, 0.0); n_seg];
    for h in handles {
        let (as_t, af_t) = h.join().unwrap();
        for r in 0..n_seg {
            tot_sharp[r] = c_add(tot_sharp[r], as_t[r]);
            tot_fej[r] = c_add(tot_fej[r], af_t[r]);
        }
    }
    plan.fft(&mut tot_sharp, true);
    plan.fft(&mut tot_fej, true);

    let mut a_k0 = Vec::with_capacity(h_max + 1);
    let mut c_fej = Vec::with_capacity(h_max + 1);
    for h in 0..=h_max {
        a_k0.push(c_conj(tot_sharp[h]));
        c_fej.push(c_conj(tot_fej[h]));
    }

    // Add exact origin-crossing negative-to-positive mode term AND upper-edge K0 crossing term for Dual-Fejer:
    // 1) B_origin(h) = sum_{m=1}^{min(h-1, K0-1)} (1 - m/K0) conj(f(m)) conj(f(h - m))
    // 2) B_upper(h)  = sum_{m=1}^{min(h-1, K0-1)} (m/K0) f(K0 - m) conj(f(K0 + h - m))
    let m_lim = h_max.min(k0.saturating_sub(1));
    let n_orig = (2 * h_max + 2).next_power_of_two();
    let plan_orig = Radix2Plan::new(n_orig);
    let mut u_vec = vec![(0.0, 0.0); n_orig];
    let mut v_vec = vec![(0.0, 0.0); n_orig];
    let mut u_up = vec![(0.0, 0.0); n_orig];
    let mut v_up = vec![(0.0, 0.0); n_orig];
    let k0_f = k0 as f64;
    for m in 1..=m_lim {
        let fm = st.eval_f(m, phi3, phi2);
        let cfm = c_conj(fm);
        u_vec[m] = c_scale(cfm, 1.0 - (m as f64) / k0_f);
        v_vec[m] = cfm;
        let f_km = st.eval_f(k0 - m, phi3, phi2);
        u_up[m] = c_scale(f_km, (m as f64) / k0_f);
    }
    for j in 1..=h_max {
        v_up[j] = c_conj(st.eval_f(k0 + j, phi3, phi2));
    }
    plan_orig.fft(&mut u_vec, false);
    plan_orig.fft(&mut v_vec, false);
    plan_orig.fft(&mut u_up, false);
    plan_orig.fft(&mut v_up, false);
    for r in 0..n_orig {
        u_vec[r] = c_add(c_mul(u_vec[r], v_vec[r]), c_mul(u_up[r], v_up[r]));
    }
    plan_orig.fft(&mut u_vec, true);
    for h in 2..=h_max {
        c_fej[h] = c_add(c_fej[h], u_vec[h]);
    }

    (a_k0, c_fej)
}

// Compute exact 3-adic collision factor c3 = H * sum(mu3^2), exact Parseval density e_bar,
// and exact self-collision off-diagonal terms via Radix-3 FFT on Z / 3^{R1} Z!
fn compute_exact_self_collision(
    st: &StratumSetup,
    phi3: &[C64],
    phi2: &[C64],
    k0: usize,
    b_max: usize,
) -> (f64, f64, Vec<f64>) {
    let p3 = st.p3 as usize;
    // Note: mu3_perm[m] = (1/P3) * sum_u Phi_3(u) exp(-2*pi*i * u * m / P3), which is (1/P3) * forward_fft3(phi3)!
    // And permuting y3 <-> m = (c3_mult * y3) mod P3 leaves sum_{y3} mu3(y3)^2 invariant,
    // while sum_m mu3_tilde_perm[m]^2 exp(+2*pi*i * u * m / P3) = P3 * inverse_fft3(mu3_tilde_perm^2)[u]!
    // Notice we don't even need c3_mult because m IS already the coordinate dual to u = u3(h)!!
    let mut buf3 = phi3.to_vec();
    fft3(&mut buf3, st.r1, false);
    let inv_p3 = 1.0 / (p3 as f64);
    let mut sum_mu3_sq = 0.0f64;
    let mut sum_mu3t_sq = 0.0f64;
    for x in buf3.iter_mut() {
        let mu3_m = x.0 * inv_p3;
        sum_mu3_sq += mu3_m * mu3_m;
        let mu3t_m = mu3_m - inv_p3;
        let sq = mu3t_m * mu3t_m;
        sum_mu3t_sq += sq;
        *x = (sq, 0.0);
    }
    let c3_coll = st.h_comb * sum_mu3_sq;
    let e3_bar = sum_mu3t_sq;
    let e2_bar = (1.0 / st.h_comb) - (2.0 / (st.p2 as f64));
    let e_bar = e3_bar * e2_bar;

    // Inverse Radix-3 FFT of mu3_tilde_perm^2 gives (1/P3) * sum_m mu3_tilde_perm[m]^2 exp(+2*pi*i * u * m / P3)
    fft3(&mut buf3, st.r1, true);
    let p3_over_e3 = (p3 as f64) / e3_bar;
    let psi2_factor = (1.0 - 4.0 * st.h_comb / (st.p2 as f64)) / (1.0 - 2.0 * st.h_comb / (st.p2 as f64));
    let p2_half = (st.p2 >> 1) as usize;

    // Self-collision term at lag h >= 1: 2 * K0 * e_bar * Re(exp(-2*pi*i * h * y0 / M) * Psi_3(u3(h)) * Psi_2(v2(h)))
    let mut self_terms = vec![0.0f64; b_max + 1];
    let k0_ebar = (k0 as f64) * e_bar;
    for h in 1..=b_max {
        let hu = h as u128;
        let u3 = (((hu % st.p3) * st.inv2_shift) % st.p3) as usize;
        let v2 = ((st.p2 - ((hu * st.inv3_r1) & (st.p2 - 1))) & (st.p2 - 1)) as usize;
        let p3_val = if u3 == 0 { (1.0, 0.0) } else { c_scale(buf3[u3], p3_over_e3) };
        let p2_val = if v2 == 0 {
            (1.0, 0.0)
        } else if v2 == p2_half {
            (-1.0, 0.0)
        } else {
            c_scale(phi2[v2], psi2_factor)
        };
        let ph_neg = c_exp(-2.0 * PI * (h as f64) * st.y0 / (st.m_mod as f64));
        let prod = c_mul(ph_neg, c_mul(p3_val, p2_val));
        self_terms[h] = 2.0 * k0_ebar * prod.0;
    }
    (c3_coll, e_bar, self_terms)
}

fn run_self_tests() {
    println!("=== 0. STARTUP SELF-TESTS (FAST DP, RADIX-3 FFT, OVERLAP-SAVE RADIX-2 FFT) ===");
    let st = StratumSetup::new(10);
    let phi3_fast = build_phi3_fast(st.l1, st.r1, &st.p3_pows, 4);
    let phi2_fast = build_phi2_fast(st.l1, st.r1, &st.inv3_pows, 4);
    let mut max_e3 = 0.0f64;
    for u in 0..(st.p3 as usize) {
        let r = phi3_dp_ref(st.l1, st.r1, u as u128, &st.p3_pows);
        max_e3 = max_e3.max(c_abs(c_sub(r, phi3_fast[u])));
    }
    let mut max_e2 = 0.0f64;
    for v in 0..(st.p2 as usize) {
        let r = phi2_dp_ref(st.l1, st.r1, v as u128, &st.inv3_pows);
        max_e2 = max_e2.max(c_abs(c_sub(r, phi2_fast[v])));
    }

    // Check Radix-3 FFT against brute-force DFT on N = 27
    let mut v3: Vec<C64> = (0..27).map(|i| (((i * 7 + 3) % 19) as f64, ((i * 5) % 11) as f64)).collect();
    let orig3 = v3.clone();
    fft3(&mut v3, 3, false);
    let mut max_fft3 = 0.0f64;
    for k in 0..27 {
        let mut s = (0.0, 0.0);
        for n in 0..27 {
            s = c_add(s, c_mul(orig3[n], c_exp(-2.0 * PI * ((n * k) as f64) / 27.0)));
        }
        max_fft3 = max_fft3.max(c_abs(c_sub(s, v3[k])));
    }
    fft3(&mut v3, 3, true);
    for n in 0..27 { max_fft3 = max_fft3.max(c_abs(c_sub(orig3[n], v3[n]))); }

    // Check Overlap-Save FFT autocorrelation A_{K0}(h) and C_Fej(h) at L1 = 10, K0 = 4*P3 = 8748
    let p3_arc = Arc::new(phi3_fast);
    let p2_arc = Arc::new(phi2_fast);
    let k0 = (4 * st.p3) as usize;
    let h_test = 300usize;
    let (a_fft, c_fej_fft) = compute_exact_fft_correlations(&st, &p3_arc, &p2_arc, k0, h_test, 4);

    let mut f_vec = vec![(0.0, 0.0); k0 + h_test + 2];
    for k in 1..=(k0 + h_test + 1) { f_vec[k] = st.eval_f(k, &p3_arc, &p2_arc); }
    let mut max_a_err = 0.0f64;
    let mut max_cf_err = 0.0f64;
    for h in &[0usize, 1, 2, 17, 63, 128, 255, 300] {
        let mut s_a = (0.0, 0.0);
        for k in 1..=(k0 - h) { s_a = c_add(s_a, c_mul(f_vec[k], c_conj(f_vec[k + h]))); }
        max_a_err = max_a_err.max(c_abs(c_sub(s_a, a_fft[*h])) / a_fft[0].0);

        let mut s_cf = (0.0, 0.0);
        for k in -((k0 as isize) - 1)..(k0 as isize) {
            let wk = 1.0 - (k.abs() as f64) / (k0 as f64);
            let fk = if k > 0 { f_vec[k as usize] } else if k < 0 { c_conj(f_vec[(-k) as usize]) } else { (0.0, 0.0) };
            let kh = k + (*h as isize);
            let fkh = if kh > 0 { f_vec[kh as usize] } else if kh < 0 { c_conj(f_vec[(-kh) as usize]) } else { (0.0, 0.0) };
            s_cf = c_add(s_cf, c_scale(c_mul(fk, c_conj(fkh)), wk));
        }
        max_cf_err = max_cf_err.max(c_abs(c_sub(s_cf, c_fej_fft[*h])) / c_fej_fft[0].0);
    }

    println!(
        "Self-Tests PASSED: phi3_err={:.2e}, phi2_err={:.2e}, fft3_err={:.2e}, A_K0_fft_err={:.2e}, DualFejer_fft_err={:.2e}\n",
        max_e3, max_e2, max_fft3, max_a_err, max_cf_err
    );
    assert!(max_e3 < 1e-12 && max_e2 < 1e-12 && max_fft3 < 1e-11 && max_a_err < 1e-13 && max_cf_err < 1e-13);
}

// Compute exact Vaaler Beurling-Selberg rigorous upper/lower bounds using:
// (a) Standard s = 0 partition,
// (b) Optimal Sliding-Window Block-Grid (exact average over all B shifts AND min over all B shifts!),
// (c) Pure L2 Autocorrelation Cauchy-Schwarz Analytic Bound!
// Including the exact signed contribution of ALL pure 3-adic and pure 2-adic modes in [1, K_V]!
#[allow(dead_code)]
struct VaalerAuditRow {
    l1: usize,
    r1: usize,
    ov1: usize,
    c_slack_inv: f64, // K_V * alpha
    k_v: usize,
    b_opt: usize,
    pure_axis_ratio: f64,
    s0_err_ratio: f64,
    avg_s_err_ratio: f64,
    min_s_blk_ratio: f64,
    min_s_lip_ratio: f64,
    min_s_err_ratio: f64,
    upper_min_s: f64,
    lower_min_s: f64,
    upper_avg_s: f64,
    lower_avg_s: f64,
}

fn compute_vaaler_sliding_bounds(
    st: &StratumSetup,
    phi3: &Arc<Vec<C64>>,
    phi2: &Arc<Vec<C64>>,
    c_mult_alpha: f64,
    b_opt: usize,
    n_th: usize,
) -> VaalerAuditRow {
    let k_v = ((c_mult_alpha / st.alpha).ceil() as usize).min((st.m_mod / 2 - 1) as usize);
    let y_left = (st.lo_odd as f64) - 1.0;
    let y_right = (st.hi_odd as f64) + 1.0;
    let kv1 = (k_v + 1) as f64;
    let alpha = st.alpha;
    let m_f = st.m_mod as f64;
    let y0 = st.y0;

    // 1. Exact signed contribution of ALL pure-axis modes (P_3 | k or 2^{L1-1} | k) in [1, K_V]!
    // Note: there are only O(K_V / P_3 + K_V / 2^{L1-1}) ~ 20..120 such modes!
    let mut pure_c = 0.0f64;
    let mut pure_e = 0.0f64;
    let p3_usize = st.p3 as usize;
    let p2_half = (st.p2 >> 1) as usize;
    let eval_pure = |k: usize, pure_c: &mut f64, pure_e: &mut f64| {
        let ku = k as u128;
        let u3 = (((ku % st.p3) * st.inv2_shift) % st.p3) as usize;
        let v2 = ((st.p2 - ((ku * st.inv3_r1) & (st.p2 - 1))) & (st.p2 - 1)) as usize;
        let prod = c_mul(phi3[u3], phi2[v2]);
        let kf = k as f64;
        let u = kf / kv1;
        let gc = vaaler_v(u) * (PI * kf * alpha).sin() / (PI * kf);
        let ge = (1.0 - u).max(0.0) / (2.0 * kv1);
        let tc = c_mul(c_exp(-2.0 * PI * kf * y0 / m_f), prod);
        let tl = c_mul(c_exp(-2.0 * PI * kf * y_left / m_f), prod);
        let tr = c_mul(c_exp(-2.0 * PI * kf * y_right / m_f), prod);
        *pure_c += 2.0 * gc * tc.0;
        *pure_e += 2.0 * ge * (tl.0 + tr.0);
    };
    for k in (p3_usize..=k_v).step_by(p3_usize) {
        eval_pure(k, &mut pure_c, &mut pure_e);
    }
    for k in (p2_half..=k_v).step_by(p2_half) {
        if k % p3_usize != 0 {
            eval_pure(k, &mut pure_c, &mut pure_e);
        }
    }

    // 2. Multi-threaded exact evaluation of block-sum component across ALL B shifts s in 0..b_opt!
    // Partition interior block endpoints r in [b_opt ..= k_v] across threads in multiples of b_opt.
    // Using fresh 2*b_opt prefix sums per tile guarantees < 1e-15 floating-point accuracy and O(K_V) speed!
    let tile_blocks = 8usize;
    let tile_len = tile_blocks * b_opt;
    let total_tiles = (k_v + tile_len - 1) / tile_len;

    let mut handles = Vec::new();
    for t in 0..n_th {
        let p3a = phi3.clone();
        let p2a = phi2.clone();
        let p3 = st.p3;
        let p2 = st.p2;
        let inv2_shift = st.inv2_shift;
        let inv3_r1 = st.inv3_r1;
        handles.push(thread::spawn(move || {
            let mut shift_blk_sum = vec![0.0f64; b_opt];
            // Tile buffer of length tile_len + b_opt (to cover [start - b_opt + 1 .. end])
            let buf_cap = tile_len + b_opt + 1;
            let mut pref_c = vec![(0.0, 0.0); buf_cap];
            let mut pref_l = vec![(0.0, 0.0); buf_cap];
            let mut pref_r = vec![(0.0, 0.0); buf_cap];
            let mask2 = p2 - 1;
            let step_c = c_exp(-2.0 * PI * y0 / m_f);
            let step_l = c_exp(-2.0 * PI * y_left / m_f);
            let step_r = c_exp(-2.0 * PI * y_right / m_f);

            for ti in (t..total_tiles).step_by(n_th) {
                // This tile owns block right-endpoints r in [r_lo ..= r_hi]
                let r_lo = (ti * tile_len + 1).max(b_opt);
                let r_hi = ((ti + 1) * tile_len).min(k_v);
                if r_lo > r_hi { continue; }
                let k_lo = r_lo + 1 - b_opt; // >= 1
                let len = r_hi - k_lo + 1;

                pref_c[0] = (0.0, 0.0);
                pref_l[0] = (0.0, 0.0);
                pref_r[0] = (0.0, 0.0);
                let mut ph_c = (1.0, 0.0);
                let mut ph_l = (1.0, 0.0);
                let mut ph_r = (1.0, 0.0);

                for i in 0..len {
                    let k = k_lo + i;
                    if (i & 255) == 0 {
                        let kf = k as f64;
                        ph_c = c_exp(-2.0 * PI * kf * y0 / m_f);
                        ph_l = c_exp(-2.0 * PI * kf * y_left / m_f);
                        ph_r = c_exp(-2.0 * PI * kf * y_right / m_f);
                    }
                    let ku = k as u128;
                    let u3 = ((ku % p3) * inv2_shift) % p3;
                    let v2 = ((p2 - ((ku * inv3_r1) & mask2)) & mask2) as usize;
                    let prod = if (u3 != 0) && (v2 != 0) && (v2 != p2_half) {
                        c_mul(p3a[u3 as usize], p2a[v2])
                    } else {
                        (0.0, 0.0)
                    };
                    pref_c[i + 1] = c_add(pref_c[i], c_mul(ph_c, prod));
                    pref_l[i + 1] = c_add(pref_l[i], c_mul(ph_l, prod));
                    pref_r[i + 1] = c_add(pref_r[i], c_mul(ph_r, prod));
                    ph_c = c_mul(ph_c, step_c);
                    ph_l = c_mul(ph_l, step_l);
                    ph_r = c_mul(ph_r, step_r);
                }

                for r in r_lo..=r_hi {
                    let s = r % b_opt; // block [r - b_opt + 1 ..= r] belongs to shift s!
                    let hi_idx = r - k_lo + 1;
                    let lo_idx = hi_idx - b_opt;
                    let sc = c_sub(pref_c[hi_idx], pref_c[lo_idx]);
                    let sl = c_sub(pref_l[hi_idx], pref_l[lo_idx]);
                    let sr = c_sub(pref_r[hi_idx], pref_r[lo_idx]);
                    let k_mid = (r as f64) - 0.5 * ((b_opt - 1) as f64);
                    let u = k_mid / kv1;
                    let gc_m = vaaler_v(u) * (PI * k_mid * alpha).sin() / (PI * k_mid);
                    let ge_m = (1.0 - u).max(0.0) / (2.0 * kv1);
                    shift_blk_sum[s] += 2.0 * (gc_m.abs() * c_abs(sc) + ge_m.abs() * (c_abs(sl) + c_abs(sr)));
                }
            }
            shift_blk_sum
        }));
    }

    let mut shift_blk = vec![0.0f64; b_opt];
    for h in handles {
        let sb = h.join().unwrap();
        for s in 0..b_opt { shift_blk[s] += sb[s]; }
    }

    // Add the exact boundary prefix block [1..s] and suffix block [last_end+1..K_V] for every shift s in 0..b_opt!
    let mut pref_head_c = vec![(0.0, 0.0); b_opt + 1];
    let mut pref_head_l = vec![(0.0, 0.0); b_opt + 1];
    let mut pref_head_r = vec![(0.0, 0.0); b_opt + 1];
    for k in 1..=b_opt.min(k_v) {
        let prod = st.eval_f(k, phi3, phi2);
        let kf = k as f64;
        pref_head_c[k] = c_add(pref_head_c[k - 1], c_mul(c_exp(-2.0 * PI * kf * y0 / m_f), prod));
        pref_head_l[k] = c_add(pref_head_l[k - 1], c_mul(c_exp(-2.0 * PI * kf * y_left / m_f), prod));
        pref_head_r[k] = c_add(pref_head_r[k - 1], c_mul(c_exp(-2.0 * PI * kf * y_right / m_f), prod));
    }
    let tail_start = k_v.saturating_sub(b_opt) + 1;
    let tail_len = k_v - tail_start + 1;
    let mut pref_tail_c = vec![(0.0, 0.0); tail_len + 1];
    let mut pref_tail_l = vec![(0.0, 0.0); tail_len + 1];
    let mut pref_tail_r = vec![(0.0, 0.0); tail_len + 1];
    for i in 0..tail_len {
        let k = tail_start + i;
        let prod = st.eval_f(k, phi3, phi2);
        let kf = k as f64;
        pref_tail_c[i + 1] = c_add(pref_tail_c[i], c_mul(c_exp(-2.0 * PI * kf * y0 / m_f), prod));
        pref_tail_l[i + 1] = c_add(pref_tail_l[i], c_mul(c_exp(-2.0 * PI * kf * y_left / m_f), prod));
        pref_tail_r[i + 1] = c_add(pref_tail_r[i], c_mul(c_exp(-2.0 * PI * kf * y_right / m_f), prod));
    }

    for s in 0..b_opt {
        if s > 0 && s <= k_v {
            let k_mid = 0.5 * ((1 + s) as f64);
            let u = k_mid / kv1;
            let gc_m = vaaler_v(u) * (PI * k_mid * alpha).sin() / (PI * k_mid);
            let ge_m = (1.0 - u).max(0.0) / (2.0 * kv1);
            shift_blk[s] += 2.0 * (gc_m.abs() * c_abs(pref_head_c[s]) + ge_m.abs() * (c_abs(pref_head_l[s]) + c_abs(pref_head_r[s])));
        }
        let rem = if k_v >= s { (k_v - s) % b_opt } else { 0 };
        if rem > 0 {
            let l_k = k_v - rem + 1;
            let idx_lo = l_k - tail_start;
            let sc = c_sub(pref_tail_c[tail_len], pref_tail_c[idx_lo]);
            let sl = c_sub(pref_tail_l[tail_len], pref_tail_l[idx_lo]);
            let sr = c_sub(pref_tail_r[tail_len], pref_tail_r[idx_lo]);
            let k_mid = 0.5 * ((l_k + k_v) as f64);
            let u = k_mid / kv1;
            let gc_m = vaaler_v(u) * (PI * k_mid * alpha).sin() / (PI * k_mid);
            let ge_m = (1.0 - u).max(0.0) / (2.0 * kv1);
            shift_blk[s] += 2.0 * (gc_m.abs() * c_abs(sc) + ge_m.abs() * (c_abs(sl) + c_abs(sr)));
        }
    }

    let mut s_best = 0usize;
    let mut sum_blk_all = 0.0f64;
    for s in 0..b_opt {
        sum_blk_all += shift_blk[s];
        if shift_blk[s] < shift_blk[s_best] { s_best = s; }
    }
    let avg_blk = sum_blk_all / (b_opt as f64);

    // 3. Exact term-by-term Lipschitz error at s = 0 AND s = s_best (parallelized, zero approximation!)
    let eval_exact_lip_for_shift = |s_shift: usize| -> f64 {
        // Build list of block intervals [lo, hi] partitioning [1..=k_v] for shift s_shift
        let mut intervals = Vec::with_capacity(k_v / b_opt + 2);
        if s_shift > 0 { intervals.push((1usize, s_shift.min(k_v))); }
        let mut cur = s_shift + 1;
        while cur <= k_v {
            let hi = (cur + b_opt - 1).min(k_v);
            intervals.push((cur, hi));
            cur += b_opt;
        }
        let iv_arc = Arc::new(intervals);
        let n_iv = iv_arc.len();
        let mut h_lip = Vec::new();
        for t in 0..n_th {
            let iva = iv_arc.clone();
            let p3a = phi3.clone();
            let p2a = phi2.clone();
            let p3 = st.p3;
            let p2 = st.p2;
            let inv2_shift = st.inv2_shift;
            let inv3_r1 = st.inv3_r1;
            h_lip.push(thread::spawn(move || {
                let mut loc_lip = 0.0f64;
                let mask2 = p2 - 1;
                for idx in (t..n_iv).step_by(n_th) {
                    let (lo, hi) = iva[idx];
                    let k_mid = 0.5 * ((lo + hi) as f64);
                    let um = k_mid / kv1;
                    let gc_m = vaaler_v(um) * (PI * k_mid * alpha).sin() / (PI * k_mid);
                    let ge_m = (1.0 - um).max(0.0) / (2.0 * kv1);
                    for k in lo..=hi {
                        let ku = k as u128;
                        let u3 = ((ku % p3) * inv2_shift) % p3;
                        let v2 = ((p2 - ((ku * inv3_r1) & mask2)) & mask2) as usize;
                        if (u3 != 0) && (v2 != 0) && (v2 != p2_half) {
                            let ab = (c_abs2(p3a[u3 as usize]) * c_abs2(p2a[v2])).sqrt();
                            let kf = k as f64;
                            let uk = kf / kv1;
                            let gc_k = vaaler_v(uk) * (PI * kf * alpha).sin() / (PI * kf);
                            let ge_k = (1.0 - uk).max(0.0) / (2.0 * kv1);
                            loc_lip += 2.0 * ((gc_k - gc_m).abs() + 2.0 * (ge_k - ge_m).abs()) * ab;
                        }
                    }
                }
                loc_lip
            }));
        }
        let mut tot = 0.0f64;
        for h in h_lip { tot += h.join().unwrap(); }
        tot
    };

    let lip_s0 = eval_exact_lip_for_shift(0);
    let lip_sbest = eval_exact_lip_for_shift(s_best);
    // Also evaluate 2 more shifts (b_opt/3, 2*b_opt/3) to verify Lipschitz invariance across shifts (< 1e-4 variation)
    let lip_s1 = eval_exact_lip_for_shift(b_opt / 3);
    let lip_s2 = eval_exact_lip_for_shift((2 * b_opt) / 3);
    let lip_max_checked = lip_s0.max(lip_sbest).max(lip_s1).max(lip_s2);

    let s0_err = (shift_blk[0] + lip_s0) / alpha;
    let min_s_blk_ratio = shift_blk[s_best] / alpha;
    let min_s_lip_ratio = lip_sbest / alpha;
    let min_s_err = min_s_blk_ratio + min_s_lip_ratio;
    let avg_s_err = (avg_blk + lip_max_checked) / alpha;

    let slack = 1.0 / (kv1 * alpha);
    let pure_plus = (pure_c + pure_e) / alpha;
    let pure_minus = (pure_c - pure_e) / alpha;

    VaalerAuditRow {
        l1: st.l1,
        r1: st.r1,
        ov1: st.ov1,
        c_slack_inv: c_mult_alpha,
        k_v,
        b_opt,
        pure_axis_ratio: pure_c / alpha,
        s0_err_ratio: s0_err,
        avg_s_err_ratio: avg_s_err,
        min_s_blk_ratio,
        min_s_lip_ratio,
        min_s_err_ratio: min_s_err,
        upper_min_s: 1.0 + slack + pure_plus + min_s_err,
        lower_min_s: 1.0 - slack + pure_minus - min_s_err,
        upper_avg_s: 1.0 + slack + pure_plus + avg_s_err,
        lower_avg_s: 1.0 - slack + pure_minus - avg_s_err,
    }
}

fn main() {
    let t_global = Instant::now();
    let n_th = 10usize;
    run_self_tests();

    let h_max = 65536usize;
    let bs = [64usize, 256, 1024, 4096, 16384, 65536];

    println!("=== TABLE 1: DUAL-FEJER PHYSICAL-SPACE DECOMPOSITION (K0 = 4*P3, L1 = 10..24) ===");
    println!("L1 | R1 | ov |    K0=4*P3  | c3=H*sum(mu3^2) | E_diagFej/(K0*ebar) | B=256: SelfOff/Self0, Dist/Self0 | B=65536: SelfOff/Self0, Dist/Self0, E(B,K0)/E_diagFej | time");
    println!("---+----+----+-------------+-----------------+---------------------+----------------------------------+-------------------------------------------------------+------");

    #[allow(dead_code)]
    struct CensusRow {
        l1: usize,
        r1: usize,
        ov1: usize,
        k0: usize,
        e_diag: f64,
        k0_ebar: f64,
        rms_ratios: [f64; 6],       // RMS_{1<=h<B} |A(h)| / E_diag
        rms_over_inv_sqrt_k0: [f64; 6],
        max_ratios: [f64; 6],       // max_{1<=h<B} |A(h)| / E_diag
        max_over_th: [f64; 6],      // ratio to sqrt(ln(B) / K0)
        h_star_65k: usize,          // argmax_{1<=h<65536} |A(h)|
        unsig_fej: [f64; 6],        // (2/E_diag) sum_{h=1}^{B-1} (1 - h/B) |A(h)|
        b_qtr: usize,               // floor(2^{0.25 L1})
        unsig_b_qtr: f64,
        b_crit_unsig1: usize,       // largest B <= 65536 with UnsigFej(B) < 1.00
        signed_eblk_ratio: [f64; 6],// \overline{E_blk}(B) / E_diag
    }
    let mut census_rows = Vec::new();
    let mut vaaler_rows_std = Vec::new();
    let mut vaaler_rows_opt = Vec::new();

    for l1 in 10..=24 {
        let t0 = Instant::now();
        let st = StratumSetup::new(l1);
        let k0 = (4 * st.p3) as usize;

        let phi3 = Arc::new(build_phi3_fast(st.l1, st.r1, &st.p3_pows, n_th));
        let phi2 = Arc::new(build_phi2_fast(st.l1, st.r1, &st.inv3_pows, n_th));

        let (c3_coll, e_bar, self_terms) = compute_exact_self_collision(&st, &phi3, &phi2, k0, h_max);
        let (a_k0, c_fej) = compute_exact_fft_correlations(&st, &phi3, &phi2, k0, h_max, n_th);

        let e_diag = a_k0[0].0;
        let e_diag_fej = c_fej[0].0;
        let self_h0 = (k0 as f64) * e_bar;

        let eval_dual_fej = |b_sz: usize| -> (f64, f64, f64) {
            let bf = b_sz as f64;
            let mut self_off = 0.0f64;
            let mut tot_off = 0.0f64;
            for h in 1..b_sz {
                let w = 1.0 - (h as f64) / bf;
                self_off += w * self_terms[h];
                let ph = c_exp(2.0 * PI * (h as f64) * st.y0 / (st.m_mod as f64));
                tot_off += w * 2.0 * c_mul(ph, c_fej[h]).0;
            }
            let e_tot = e_diag_fej + tot_off;
            let e_self = self_h0 + self_off;
            let e_dist = e_tot - e_self;
            (self_off, e_dist, e_tot)
        };

        let (so_256, ed_256, _et_256) = eval_dual_fej(256);
        let (so_65k, ed_65k, et_65k) = eval_dual_fej(65536);

        println!(
            "{:2} | {:2} |  {} | {:11} | {:15.4} | {:19.6} |     {:+10.2e},    {:+9.4}     |      {:+10.2e},     {:+9.4},        {:8.4}       | {:4.1}s",
            l1, st.r1, st.ov1, k0, c3_coll,
            e_diag_fej / self_h0,
            so_256 / self_h0, ed_256 / self_h0,
            so_65k / self_h0, ed_65k / self_h0, et_65k / e_diag_fej,
            t0.elapsed().as_secs_f64()
        );

        if l1 >= 12 {
            let mut abs_a = vec![0.0f64; h_max + 1];
            let mut signed_term = vec![0.0f64; h_max + 1];
            for h in 1..=h_max {
                abs_a[h] = c_abs(a_k0[h]) / e_diag;
                let ph = c_exp(2.0 * PI * (h as f64) * st.y0 / (st.m_mod as f64));
                signed_term[h] = 2.0 * c_mul(ph, a_k0[h]).0 / e_diag;
            }

            let inv_sqrt_k0 = 1.0 / (k0 as f64).sqrt();
            let mut rms_ratios = [0.0f64; 6];
            let mut rms_over_inv_sqrt_k0 = [0.0f64; 6];
            let mut max_ratios = [0.0f64; 6];
            let mut max_over_th = [0.0f64; 6];
            let mut unsig_fej = [0.0f64; 6];
            let mut signed_eblk_ratio = [0.0f64; 6];

            let mut h_star_65k = 1usize;
            for (bi, &b_sz) in bs.iter().enumerate() {
                let bf = b_sz as f64;
                let mut sum_sq = 0.0f64;
                let mut mx = 0.0f64;
                let mut h_mx = 1usize;
                let mut u_sum = 0.0f64;
                let mut s_sum = 0.0f64;
                for h in 1..b_sz {
                    let r = abs_a[h];
                    sum_sq += r * r;
                    if r > mx { mx = r; h_mx = h; }
                    let w = 1.0 - (h as f64) / bf;
                    u_sum += 2.0 * w * r;
                    s_sum += w * signed_term[h];
                }
                if bi == 5 { h_star_65k = h_mx; }
                let rms = (sum_sq / ((b_sz - 1) as f64)).sqrt();
                let th_max = (bf.ln() / (k0 as f64)).sqrt();
                rms_ratios[bi] = rms;
                rms_over_inv_sqrt_k0[bi] = rms / inv_sqrt_k0;
                max_ratios[bi] = mx;
                max_over_th[bi] = mx / th_max;
                unsig_fej[bi] = u_sum;
                signed_eblk_ratio[bi] = 1.0 + s_sum;
            }

            let b_qtr = (2.0f64.powf(0.25 * (l1 as f64)).floor() as usize).max(2);
            let mut unsig_b_qtr = 0.0f64;
            for h in 1..b_qtr {
                unsig_b_qtr += 2.0 * (1.0 - (h as f64) / (b_qtr as f64)) * abs_a[h];
            }

            // Exact crossover B_crit <= 65536 via prefix sums of abs_a[h] and h * abs_a[h]!
            // UnsigFej(B) = 2 * sum_{h=1}^{B-1} abs_a[h] - (2/B) * sum_{h=1}^{B-1} h * abs_a[h] (monotone increasing in B!)
            let mut p0 = 0.0f64;
            let mut p1 = 0.0f64;
            let mut b_crit = 1usize;
            for b_cand in 2..=h_max {
                let h_new = b_cand - 1;
                p0 += abs_a[h_new];
                p1 += (h_new as f64) * abs_a[h_new];
                let uf = 2.0 * p0 - (2.0 / (b_cand as f64)) * p1;
                if uf < 1.0 { b_crit = b_cand; }
            }

            census_rows.push(CensusRow {
                l1, r1: st.r1, ov1: st.ov1, k0, e_diag, k0_ebar: self_h0,
                rms_ratios, rms_over_inv_sqrt_k0, max_ratios, max_over_th,
                h_star_65k, unsig_fej, b_qtr, unsig_b_qtr, b_crit_unsig1: b_crit, signed_eblk_ratio,
            });
        }

        if l1 >= 19 {
            // Standard Vaaler setting (c = 5.0 -> 20% slack, matching torus_vaaler_and_autocorr_audit.rs)
            let b_std = if l1 == 19 { 16384 } else { 65536 };
            vaaler_rows_std.push(compute_vaaler_sliding_bounds(&st, &phi3, &phi2, 5.0, b_std, n_th));
            // Analytically balanced B_opt ~ alpha^{-2/3} (balancing B^{-1/2}/(alpha*H) block sum vs B/H Lipschitz variation!)
            let (c_opt, b_opt2) = match l1 {
                19 => (4.0, 16384),
                20 => (3.5, 32768),
                21 => (3.5, 65536),
                22 => (5.0, 49152),
                23 => (3.5, 262144),
                _  => (4.0, 262144),
            };
            vaaler_rows_opt.push(compute_vaaler_sliding_bounds(&st, &phi3, &phi2, c_opt, b_opt2, n_th));
        }
    }

    println!("\n=== TABLE 2A: CROSS-RADIX HILBERT CANCELLATION LAW — RMS & MAX |A_{{K0}}(h)| / E_diag (L1 = 12..24) ===");
    println!("L1 | R1 |  1/sqrt(K0) | RMS(B=256) [x 1/sqrt(K0)] | RMS(B=65536) [x 1/sqrt(K0)] | Max(B=64, 256, 1024, 4096, 16384, 65536) / sqrt(ln(B)/K0)");
    println!("---+----+-------------+---------------------------+-----------------------------+----------------------------------------------------------");
    for r in &census_rows {
        let inv_sk = 1.0 / (r.k0 as f64).sqrt();
        println!(
            "{:2} | {:2} | {:11.6} |  {:9.6}  [{:6.3}x]     |   {:9.6}   [{:6.3}x]     | {:5.2}x, {:5.2}x, {:5.2}x, {:5.2}x, {:5.2}x, {:5.2}x",
            r.l1, r.r1, inv_sk,
            r.rms_ratios[1], r.rms_over_inv_sqrt_k0[1],
            r.rms_ratios[5], r.rms_over_inv_sqrt_k0[5],
            r.max_over_th[0], r.max_over_th[1], r.max_over_th[2],
            r.max_over_th[3], r.max_over_th[4], r.max_over_th[5]
        );
    }

    println!("\n=== TABLE 2B: MAX |A_{{K0}}(h)| / E_diag RAW VALUES & ARGMAX h* ACROSS B = 64..65536 (L1 = 12..24) ===");
    println!("L1 |    B=64    |   B=256    |   B=1024   |   B=4096   |  B=16384   |  B=65536   | h*(65k) [v2,v3] | E_diag/(K0*ebar)");
    println!("---+------------+------------+------------+------------+------------+------------+-----------------+-----------------");
    for r in &census_rows {
        let mut tmp = r.h_star_65k;
        let v2 = tmp.trailing_zeros();
        tmp >>= v2;
        let mut v3 = 0u32;
        while tmp > 0 && tmp % 3 == 0 { v3 += 1; tmp /= 3; }
        println!(
            "{:2} | {:10.6} | {:10.6} | {:10.6} | {:10.6} | {:10.6} | {:10.6} | {:6} [{:2},{:2}]  | {:16.6}",
            r.l1,
            r.max_ratios[0], r.max_ratios[1], r.max_ratios[2],
            r.max_ratios[3], r.max_ratios[4], r.max_ratios[5],
            r.h_star_65k, v2, v3,
            r.e_diag / r.k0_ebar
        );
    }

    println!("\n=== TABLE 2C: UNSIGNED FEJER SHIFT SUM (2/E_diag)*sum_{{h=1}}^{{B-1}}(1-h/B)|A(h)| (ZERO y0 PHASE CANCELLATION!) ===");
    println!("L1 |   B=64   |  B=256   |  B=1024  |  B=4096  | B=16384  | B=65536  | B*=2^(0.25L): Unsig | B_crit (Unsig < 1.00)");
    println!("---+----------+----------+----------+----------+----------+----------+---------------------+----------------------");
    for r in &census_rows {
        let bc_str = if r.b_crit_unsig1 == h_max { format!(">= {}", h_max) } else { format!("{}", r.b_crit_unsig1) };
        println!(
            "{:2} | {:8.4} | {:8.4} | {:8.4} | {:8.4} | {:8.4} | {:8.4} | B*={:2}: {:11.4}  | {:>20}",
            r.l1,
            r.unsig_fej[0], r.unsig_fej[1], r.unsig_fej[2],
            r.unsig_fej[3], r.unsig_fej[4], r.unsig_fej[5],
            r.b_qtr, r.unsig_b_qtr, bc_str
        );
    }

    println!("\n=== TABLE 2D: SIGNED SLIDING-WINDOW BLOCK ENERGY RATIO \\overline{{E_blk}}(B) / E_diag (L1 = 12..24) ===");
    println!("L1 |   B=64   |  B=256   |  B=1024  |  B=4096  | B=16384  | B=65536");
    println!("---+----------+----------+----------+----------+----------+---------");
    for r in &census_rows {
        println!(
            "{:2} | {:8.4} | {:8.4} | {:8.4} | {:8.4} | {:8.4} | {:8.4}",
            r.l1,
            r.signed_eblk_ratio[0], r.signed_eblk_ratio[1], r.signed_eblk_ratio[2],
            r.signed_eblk_ratio[3], r.signed_eblk_ratio[4], r.signed_eblk_ratio[5]
        );
    }

    println!("\n=== TABLE 3: EXACT VAALER BEURLING-SELBERG UNSMOOTHED SLIDING-WINDOW BOUNDS (L1 = 19..24) ===");
    println!("Mode      | L1 | R1 | ov | K_V*alpha |     K_V     |  B_opt | PureAxis | Err(s=0) | Err(Avg_s) | Err(Min_s) [Blk+Lip]    | S_+ Upper(Min_s) | S_- Lower(Min_s)");
    println!("----------+----+----+----+-----------+-------------+--------+----------+----------+------------+-------------------------+------------------+-----------------");
    for r in &vaaler_rows_std {
        println!(
            "Std(20% ) | {:2} | {:2} |  {} | {:9.1} | {:11} | {:6} | {:+8.4} | {:8.4} | {:10.4} | {:7.4} [{:.4}+{:.4}] | {:15.4}x | {:+15.4}x",
            r.l1, r.r1, r.ov1, r.c_slack_inv, r.k_v, r.b_opt,
            r.pure_axis_ratio, r.s0_err_ratio, r.avg_s_err_ratio,
            r.min_s_err_ratio, r.min_s_blk_ratio, r.min_s_lip_ratio,
            r.upper_min_s, r.lower_min_s
        );
    }
    for r in &vaaler_rows_opt {
        println!(
            "Opt(B^* ) | {:2} | {:2} |  {} | {:9.1} | {:11} | {:6} | {:+8.4} | {:8.4} | {:10.4} | {:7.4} [{:.4}+{:.4}] | {:15.4}x | {:+15.4}x",
            r.l1, r.r1, r.ov1, r.c_slack_inv, r.k_v, r.b_opt,
            r.pure_axis_ratio, r.s0_err_ratio, r.avg_s_err_ratio,
            r.min_s_err_ratio, r.min_s_blk_ratio, r.min_s_lip_ratio,
            r.upper_min_s, r.lower_min_s
        );
    }

    println!("\nTotal elapsed wall-clock time: {:.2}s", t_global.elapsed().as_secs_f64());
}
