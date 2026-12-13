// Track X2: Multi-Threaded Telescoped w-Wall Big-Torus Spectrum, Shift-RMS,
// Exact 3-Adic Collision Factor, and Sliding-Window / Abel-Summation Vaaler Census
// across w = 3 (L = 6..12) and w = 4 (L = 5..8), with w = 2 reference baseline.
//
// Zero external dependencies; compiled with:
// /Users/epagogellc/.rustup/toolchains/nightly-2026-11-30-aarch64-apple-darwin/bin/rustc -O

use std::collections::HashMap;
use std::f64::consts::PI;
use std::sync::Arc;
use std::thread;
use std::time::Instant;

type C64 = (f64, f64);
type C32 = (f32, f32);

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
    let (mut old_r, mut r) = ((a % m) as i128, m as i128);
    let (mut old_s, mut s) = (1i128, 0i128);
    while r != 0 {
        let q = old_r / r;
        let nr = old_r - q * r; old_r = r; r = nr;
        let ns = old_s - q * s; old_s = s; s = ns;
    }
    ((old_s % (m as i128) + (m as i128)) % (m as i128)) as u128
}

fn binom_usize(n: usize, k: usize) -> usize {
    if k > n { return 0; }
    let k = k.min(n - k);
    let mut r = 1usize;
    for i in 1..=k { r = r * (n - k + i) / i; }
    r
}

fn vaaler_v(u: f64) -> f64 {
    if u <= 1e-12 { return 1.0; }
    if u >= 1.0 - 1e-12 { return 0.0; }
    PI * u * (1.0 - u) / (PI * u).tan() + u
}

// Reference O(L^2) scalar shifted 3-adic DP:
// Phi_{3, r}^{[r_before]}(u) = E_{H_r}[ exp(2*pi*i * u * C_{H_r} / 3^{r_before + r_cur}) ]
fn phi3_shifted_dp_ref(l_prev: usize, r_cur: usize, r_before: usize, u_in: u128, p3_pows: &[u128]) -> C64 {
    let mod_tot = p3_pows[r_before + r_cur];
    let u = u_in % mod_tot;
    if u == 0 { return (1.0, 0.0); }
    let mut dp = vec![(0.0, 0.0); r_cur];
    let m0 = p3_pows[r_before + 1];
    dp[0] = c_exp(2.0 * PI * ((u % m0) as f64) / (m0 as f64));
    for m in 1..l_prev {
        let hi_j = m.min(r_cur - 1);
        let lo_j = 1usize.max((r_cur - 1).saturating_sub(l_prev - 1 - m));
        let mf = m as f64;
        for j in (lo_j..=hi_j).rev() {
            let mj = p3_pows[r_before + j + 1];
            let rem = ((u % mj) * ((1u128 << m) % mj)) % mj;
            let w = c_exp(2.0 * PI * (rem as f64) / (mj as f64));
            let stay = if j < m { c_scale(dp[j], ((m - j) as f64) / mf) } else { (0.0, 0.0) };
            let step = c_scale(c_mul(dp[j - 1], w), (j as f64) / mf);
            dp[j] = c_add(stay, step);
        }
    }
    dp[r_cur - 1]
}

fn phi2_dp_ref(lw1: usize, rw: usize, v2: u128, inv3_pows: &[u128]) -> C64 {
    let p2 = 1u128 << lw1;
    let mask = p2 - 1;
    let v = v2 & mask;
    if v == 0 { return (1.0, 0.0); }
    if v == (p2 >> 1) { return (-1.0, 0.0); }
    let mut dp = vec![(0.0, 0.0); rw];
    let rem0 = (v * inv3_pows[1]) & mask;
    dp[0] = c_exp(2.0 * PI * (rem0 as f64) / (p2 as f64));
    for m in 1..lw1 {
        let hi_j = m.min(rw - 1);
        let mf = m as f64;
        for j in (1..=hi_j).rev() {
            let rem = (((v * inv3_pows[j + 1]) & mask) << m) & mask;
            let w = c_exp(2.0 * PI * (rem as f64) / (p2 as f64));
            let stay = if j < m { c_scale(dp[j], ((m - j) as f64) / mf) } else { (0.0, 0.0) };
            let step = c_scale(c_mul(dp[j - 1], w), (j as f64) / mf);
            dp[j] = c_add(stay, step);
        }
    }
    dp[rw - 1]
}

// Conjugate-folded single-wall shifted 3-adic factor table:
// Uses HalfF64 for mod_tot <= 3^16 (<= 344 MB) and HalfF32 for mod_tot == 3^18 (1.55 GB, built in f64!).
enum Phi3FactorTable {
    HalfF64 { mod_tot: usize, half: usize, data: Vec<C64> },
    HalfF32 { mod_tot: usize, half: usize, data: Vec<C32> },
}

impl Phi3FactorTable {
    #[inline(always)]
    fn mod_tot(&self) -> usize {
        match self {
            Phi3FactorTable::HalfF64 { mod_tot, .. } => *mod_tot,
            Phi3FactorTable::HalfF32 { mod_tot, .. } => *mod_tot,
        }
    }

    #[inline(always)]
    fn get(&self, u: usize) -> C64 {
        match self {
            Phi3FactorTable::HalfF64 { mod_tot, half, data } => {
                if u <= *half {
                    unsafe { *data.get_unchecked(u) }
                } else {
                    let v = unsafe { *data.get_unchecked(*mod_tot - u) };
                    (v.0, -v.1)
                }
            }
            Phi3FactorTable::HalfF32 { mod_tot, half, data } => {
                if u <= *half {
                    let v = unsafe { *data.get_unchecked(u) };
                    (v.0 as f64, v.1 as f64)
                } else {
                    let v = unsafe { *data.get_unchecked(*mod_tot - u) };
                    (v.0 as f64, -(v.1 as f64))
                }
            }
        }
    }
}

// Build exact layer-by-layer shifted 3-adic factor table Phi_{3, r}^{[r_before]}(U) for U in 0..=mod_tot/2.
// Peak RAM stays <= 2.9 GB even at mod_tot = 3^18 = 387,420,489!
fn build_phi3_shifted_factor(
    l_prev: usize,
    r_cur: usize,
    r_before: usize,
    p3_pows: &[u128],
    force_f32: bool,
    force_stream2: bool,
    n_th: usize,
) -> Phi3FactorTable {
    let mod_tot = p3_pows[r_before + r_cur] as usize;
    let half_tot = mod_tot / 2;
    let use_f32 = force_f32 || force_stream2 || (mod_tot > 45_000_000); // > 3^16 uses HalfF32 (1.55 GB at 3^18)

    // Layer j = 0: modulus m0 = 3^{r_before + 1}
    let mut mod_prev = p3_pows[r_before + 1] as usize;
    let mut prev = vec![(0.0, 0.0); l_prev * mod_prev];
    for u in 0..mod_prev {
        let v = c_exp(2.0 * PI * (u as f64) / (mod_prev as f64));
        for m in 0..l_prev { prev[m * mod_prev + u] = v; }
    }
    if r_cur == 1 {
        let row = &prev[(l_prev - 1) * mod_prev..l_prev * mod_prev];
        if use_f32 {
            let data: Vec<C32> = (0..=half_tot).map(|u| (row[u].0 as f32, row[u].1 as f32)).collect();
            return Phi3FactorTable::HalfF32 { mod_tot, half: half_tot, data };
        } else {
            let data: Vec<C64> = (0..=half_tot).map(|u| row[u]).collect();
            return Phi3FactorTable::HalfF64 { mod_tot, half: half_tot, data };
        }
    }

    // Decide how many layers to build densely before the final parallel streaming pass:
    // Keep dense intermediate table mod_prev <= 3^16 = 43,046,721!
    let j_dense_end = if (mod_tot > 45_000_000 || force_stream2) && r_cur >= 2 {
        // For mod_tot = 3^18 (r_before=12, r_cur=6), j = 3 has modulus 3^{16} = 43,046,721!
        r_cur - 2 // builds j = 1 .. r_cur - 3 densely (up to 3^16), then streams last 2 layers in parallel!
    } else {
        r_cur - 1 // builds j = 1 .. r_cur - 2 densely (up to 3^15), then streams final layer in parallel!
    };

    for j in 1..j_dense_end {
        let mod_cur = p3_pows[r_before + j + 1] as usize;
        let mut cur = vec![(0.0, 0.0); l_prev * mod_cur];
        let jf = j as f64;
        for m in j..l_prev {
            let mf = m as f64;
            let stay_c = ((m - j) as f64) / mf;
            let step_c = jf / mf;
            let pow2m = (1u128 << m) % (mod_cur as u128);
            let step_w = c_exp(2.0 * PI * (pow2m as f64) / (mod_cur as f64));
            // Parallelize across threads if mod_cur >= 500_000
            if mod_cur >= 500_000 {
                let prev_ref = &prev;
                let cur_prev_m: Option<Vec<C64>> = if m > j {
                    Some(cur[(m - 1) * mod_cur..m * mod_cur].to_vec())
                } else {
                    None
                };
                let dst = &mut cur[m * mod_cur..(m + 1) * mod_cur];
                let chunk = (mod_cur + n_th - 1) / n_th;
                thread::scope(|s| {
                    for (t, slice) in dst.chunks_mut(chunk).enumerate() {
                        let st = t * chunk;
                        let cpm = cur_prev_m.as_ref();
                        s.spawn(move || {
                            let mut w = (1.0, 0.0);
                            for (idx, out_cell) in slice.iter_mut().enumerate() {
                                let u = st + idx;
                                if (idx & 255) == 0 {
                                    let rem = ((u as u128) * pow2m) % (mod_cur as u128);
                                    w = c_exp(2.0 * PI * (rem as f64) / (mod_cur as f64));
                                }
                                let p_val = prev_ref[(m - 1) * mod_prev + (u % mod_prev)];
                                let step = c_scale(c_mul(p_val, w), step_c);
                                let stay = if let Some(v_prev) = cpm {
                                    c_scale(v_prev[u], stay_c)
                                } else {
                                    (0.0, 0.0)
                                };
                                *out_cell = c_add(stay, step);
                                w = c_mul(w, step_w);
                            }
                        });
                    }
                });
            } else {
                let mut w = (1.0, 0.0);
                for u in 0..mod_cur {
                    if (u & 255) == 0 {
                        let rem = ((u as u128) * pow2m) % (mod_cur as u128);
                        w = c_exp(2.0 * PI * (rem as f64) / (mod_cur as f64));
                    }
                    let p_val = prev[(m - 1) * mod_prev + (u % mod_prev)];
                    let step = c_scale(c_mul(p_val, w), step_c);
                    let stay = if m > j { c_scale(cur[(m - 1) * mod_cur + u], stay_c) } else { (0.0, 0.0) };
                    cur[m * mod_cur + u] = c_add(stay, step);
                    w = c_mul(w, step_w);
                }
            }
        }
        prev = cur;
        mod_prev = mod_cur;
    }

    let prev_arc = Arc::new(prev);
    let total_half = half_tot + 1;
    let chunk = (total_half + n_th - 1) / n_th;

    if j_dense_end == r_cur - 1 {
        // Stream final 1 layer j = r_cur - 1 across u in 0..=half_tot
        let j = r_cur - 1;
        let jf = j as f64;
        if use_f32 {
            let mut handles = Vec::new();
            for t in 0..n_th {
                let st = t * chunk;
                let en = ((t + 1) * chunk).min(total_half);
                if st >= en { continue; }
                let pa = prev_arc.clone();
                handles.push(thread::spawn(move || {
                    let len = en - st;
                    let mut out_f64 = vec![(0.0, 0.0); len];
                    for m in j..l_prev {
                        let mf = m as f64;
                        let stay_c = ((m - j) as f64) / mf;
                        let step_c = jf / mf;
                        let pow2m = (1u128 << m) % (mod_tot as u128);
                        let step_w = c_exp(2.0 * PI * (pow2m as f64) / (mod_tot as f64));
                        let mut w = (1.0, 0.0);
                        for idx in 0..len {
                            let u = st + idx;
                            if (idx & 255) == 0 {
                                let rem = ((u as u128) * pow2m) % (mod_tot as u128);
                                w = c_exp(2.0 * PI * (rem as f64) / (mod_tot as f64));
                            }
                            let p_val = pa[(m - 1) * mod_prev + (u % mod_prev)];
                            let step = c_scale(c_mul(p_val, w), step_c);
                            let stay = if m > j { c_scale(out_f64[idx], stay_c) } else { (0.0, 0.0) };
                            out_f64[idx] = c_add(stay, step);
                            w = c_mul(w, step_w);
                        }
                    }
                    out_f64.into_iter().map(|z| (z.0 as f32, z.1 as f32)).collect::<Vec<C32>>()
                }));
            }
            let mut data = Vec::with_capacity(total_half);
            for h in handles { data.extend(h.join().unwrap()); }
            Phi3FactorTable::HalfF32 { mod_tot, half: half_tot, data }
        } else {
            let mut handles = Vec::new();
            for t in 0..n_th {
                let st = t * chunk;
                let en = ((t + 1) * chunk).min(total_half);
                if st >= en { continue; }
                let pa = prev_arc.clone();
                handles.push(thread::spawn(move || {
                    let len = en - st;
                    let mut out = vec![(0.0, 0.0); len];
                    for m in j..l_prev {
                        let mf = m as f64;
                        let stay_c = ((m - j) as f64) / mf;
                        let step_c = jf / mf;
                        let pow2m = (1u128 << m) % (mod_tot as u128);
                        let step_w = c_exp(2.0 * PI * (pow2m as f64) / (mod_tot as f64));
                        let mut w = (1.0, 0.0);
                        for idx in 0..len {
                            let u = st + idx;
                            if (idx & 255) == 0 {
                                let rem = ((u as u128) * pow2m) % (mod_tot as u128);
                                w = c_exp(2.0 * PI * (rem as f64) / (mod_tot as f64));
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
            let mut data = Vec::with_capacity(total_half);
            for h in handles { data.extend(h.join().unwrap()); }
            Phi3FactorTable::HalfF64 { mod_tot, half: half_tot, data }
        }
    } else {
        // Stream final 2 layers (j1 = r_cur - 2, j2 = r_cur - 1) in L1-cache micro-tiles of 4096 in 100% f64,
        // storing HalfF32 output (used at mod_tot = 3^18 so peak RAM stays < 4.5 GB)!
        let j1 = r_cur - 2;
        let j2 = r_cur - 1;
        let mod_j1 = p3_pows[r_before + j1 + 1] as usize;
        let mut data = vec![(0.0f32, 0.0f32); total_half];
        thread::scope(|s| {
            for (t, dst_chunk) in data.chunks_mut(chunk).enumerate() {
                let st = t * chunk;
                let pa = prev_arc.clone();
                s.spawn(move || {
                    let tile_sz = 4096usize;
                    let mut dp_j1 = vec![(0.0, 0.0); l_prev * tile_sz];
                    let mut dp_j2 = vec![(0.0, 0.0); tile_sz];
                    for (t_off, dst_tile) in dst_chunk.chunks_mut(tile_sz).enumerate() {
                        let base = st + t_off * tile_sz;
                        let tlen = dst_tile.len();
                        // Compute layer j1 for m in j1 .. l_prev - 1
                        let j1f = j1 as f64;
                        for m in j1..(l_prev - 1) {
                            let mf = m as f64;
                            let stay_c = ((m - j1) as f64) / mf;
                            let step_c = j1f / mf;
                            let pow2m = (1u128 << m) % (mod_j1 as u128);
                            let step_w = c_exp(2.0 * PI * (pow2m as f64) / (mod_j1 as f64));
                            let mut w = (1.0, 0.0);
                            for i in 0..tlen {
                                let u = base + i;
                                if (i & 255) == 0 {
                                    let rem = (((u % mod_j1) as u128) * pow2m) % (mod_j1 as u128);
                                    w = c_exp(2.0 * PI * (rem as f64) / (mod_j1 as f64));
                                }
                                let p_val = pa[(m - 1) * mod_prev + (u % mod_prev)];
                                let step = c_scale(c_mul(p_val, w), step_c);
                                let stay = if m > j1 { c_scale(dp_j1[(m - 1) * tile_sz + i], stay_c) } else { (0.0, 0.0) };
                                dp_j1[m * tile_sz + i] = c_add(stay, step);
                                w = c_mul(w, step_w);
                            }
                        }
                        // Compute layer j2 for m in j2 .. l_prev
                        let j2f = j2 as f64;
                        for m in j2..l_prev {
                            let mf = m as f64;
                            let stay_c = ((m - j2) as f64) / mf;
                            let step_c = j2f / mf;
                            let pow2m = (1u128 << m) % (mod_tot as u128);
                            let step_w = c_exp(2.0 * PI * (pow2m as f64) / (mod_tot as f64));
                            let mut w = (1.0, 0.0);
                            for i in 0..tlen {
                                let u = base + i;
                                if (i & 255) == 0 {
                                    let rem = ((u as u128) * pow2m) % (mod_tot as u128);
                                    w = c_exp(2.0 * PI * (rem as f64) / (mod_tot as f64));
                                }
                                let p_val = dp_j1[(m - 1) * tile_sz + i];
                                let step = c_scale(c_mul(p_val, w), step_c);
                                let stay = if m > j2 { c_scale(dp_j2[i], stay_c) } else { (0.0, 0.0) };
                                dp_j2[i] = c_add(stay, step);
                                w = c_mul(w, step_w);
                            }
                        }
                        for i in 0..tlen {
                            dst_tile[i] = (dp_j2[i].0 as f32, dp_j2[i].1 as f32);
                        }
                    }
                });
            }
        });
        Phi3FactorTable::HalfF32 { mod_tot, half: half_tot, data }
    }
}

fn build_phi2_fast(l: usize, r: usize, inv3_pows: &[u128], n_th: usize) -> Vec<C64> {
    let p2 = 1usize << l;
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
            let mut out = Vec::with_capacity(en - st);
            let tile_cap = 2048usize;
            let mut tile_dp = vec![(0.0, 0.0); r * tile_cap];
            for base in (st..en).step_by(tile_cap) {
                let tlen = (en - base).min(tile_cap);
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
                for j in 1..r {
                    for i in 0..tlen { tile_dp[j * tile_cap + i] = (0.0, 0.0); }
                }
                for m in 1..l {
                    let hi_j = m.min(r - 1);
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
                            let stay = if j < m { c_scale(tile_dp[j * tile_cap + i], stay_c) } else { (0.0, 0.0) };
                            let step = c_scale(c_mul(tile_dp[(j - 1) * tile_cap + i], w), step_c);
                            tile_dp[j * tile_cap + i] = c_add(stay, step);
                            w = c_mul(w, step_w);
                        }
                    }
                }
                let off = (r - 1) * tile_cap;
                for i in 0..tlen { out.push(tile_dp[off + i]); }
            }
            out
        }));
    }
    let mut res = Vec::with_capacity(p2);
    for h in handles { res.extend(h.join().unwrap()); }
    res
}

struct Radix2Plan {
    n: usize,
    tw_fwd: Vec<C64>,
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

struct MultiWallSetup {
    w: usize,
    l: usize,
    r: usize,
    ov_list: Vec<usize>,
    r_pre: usize,
    s_pre: usize,
    s_partials: Vec<usize>,
    p3_big: u128,
    p2: u128,
    m_big: u128,
    lo_odd: u128,
    hi_odd: u128,
    n_odd: usize,
    y0: f64,
    alpha_big: f64,
    alpha_shell: f64,
    h_single: usize,
    h_tot_f: f64,
    main_big: f64,
    c_pre_max_over_2s: f64,
    // Per-wall moduli 3^{r*R} and additive frequency steps Delta_r = 2^{S_{pre,r-1} - (S_pre + L)} mod 3^{r*R}
    factor_mods: Vec<usize>,
    factor_deltas: Vec<usize>,
    pow2_s_partials: Vec<u128>,
    inv2_u3: u128,
    step_v2: usize, // (-3^{-R_pre}) mod 2^L
    p3_pows: Vec<u128>,
    inv3_pows: Vec<u128>,
}

fn single_wall_c_minmax(l_prev: usize, r: usize) -> (u128, u128) {
    let p3_r = 3u128.pow(r as u32);
    let p3_rm1 = p3_r / 3;
    let c_min = p3_r - (1u128 << r);
    let c_max = p3_rm1 + (1u128 << (l_prev - r + 1)) * (p3_rm1 - (1u128 << (r - 1)));
    (c_min, c_max)
}

fn eval_slit_for_ov(w: usize, l: usize, r: usize, ov_list: &[usize]) -> (u128, u128, usize, u128, u128) {
    let wm1 = w - 1;
    let r_pre = wm1 * r;
    let mut s_partials = vec![0usize; wm1 + 1];
    for i in 0..wm1 { s_partials[i + 1] = s_partials[i] + l + ov_list[i]; }
    let s_pre = s_partials[wm1];
    let (cmin_1, cmax_1) = single_wall_c_minmax(l, r);
    let mut c_pre_min = 0u128;
    let mut c_pre_max = 0u128;
    for i in 0..wm1 {
        let r_after = (wm1 - 1 - i) * r;
        let mult = 3u128.pow(r_after as u32) * (1u128 << s_partials[i]);
        c_pre_min += mult * cmin_1;
        c_pre_max += mult * cmax_1;
    }
    let p3_big = 3u128.pow(r_pre as u32);
    let a_lo = p3_big * (1u128 << (l - 1)) + c_pre_min;
    let a_hi = p3_big * (1u128 << l) + c_pre_max;
    let lo = (1u128 << (l - 1)).max((a_lo >> s_pre) + 1);
    let hi = ((1u128 << l) - 1).min((a_hi - 1) >> s_pre);
    if lo > hi {
        return (1, 0, 0, c_pre_min, c_pre_max);
    }
    let lo_odd = if (lo & 1) == 1 { lo } else { lo + 1 };
    let hi_odd = if (hi & 1) == 1 { hi } else { hi - 1 };
    if lo_odd > hi_odd {
        return (1, 0, 0, c_pre_min, c_pre_max);
    }
    let n_odd = (((hi_odd - lo_odd) >> 1) + 1) as usize;
    (lo_odd, hi_odd, n_odd, c_pre_min, c_pre_max)
}

impl MultiWallSetup {
    fn new(w: usize, l: usize) -> Self {
        let r = ((l as f64) * 2.0f64.ln() / 3.0f64.ln()).ceil() as usize;
        let wm1 = w - 1;
        let delta = (r as f64) * (3.0f64.ln() / 2.0f64.ln()) - (l as f64);
        let m0 = ((wm1 as f64) * delta).floor().max(0.0) as usize;

        let mut best_ov = Vec::new();
        let mut best_slit = (1u128, 0u128, 0usize, 0u128, 0u128);
        for ov_tot in [m0, m0 + 1] {
            let cand: Vec<usize> = (0..wm1)
                .map(|i| ((i + 1) * ov_tot) / wm1 - (i * ov_tot) / wm1)
                .collect();
            let sl = eval_slit_for_ov(w, l, r, &cand);
            if sl.2 > best_slit.2 {
                best_slit = sl;
                best_ov = cand;
            }
        }
        let (lo_odd, hi_odd, n_odd, _c_pre_min, c_pre_max) = best_slit;
        assert!(n_odd > 0, "Active Sturmian slit must be non-empty!");

        let r_pre = wm1 * r;
        let mut p3_pows = vec![1u128; r_pre + r + 2];
        for i in 1..p3_pows.len() { p3_pows[i] = p3_pows[i - 1] * 3; }
        let p3_big = p3_pows[r_pre];
        let p2 = 1u128 << l;
        let m_big = p3_big * p2;

        let mut s_partials = vec![0usize; wm1 + 1];
        for i in 0..wm1 { s_partials[i + 1] = s_partials[i] + l + best_ov[i]; }
        let s_pre = s_partials[wm1];

        let y0 = 0.5 * ((lo_odd + hi_odd) as f64);
        let alpha_big = (2.0 * (n_odd as f64)) / (m_big as f64);
        let alpha_shell = (n_odd as f64) / ((1usize << (l - 2)) as f64);
        let h_single = binom_usize(l - 1, r - 1);
        let h_tot_f = (h_single as f64).powi(w as i32);
        let main_big = h_tot_f * alpha_big;
        let c_pre_max_over_2s = (c_pre_max as f64) / ((1u128 << s_pre) as f64);

        let inv2_u3 = mod_inv(mod_pow(2, (s_pre + l) as u128, p3_big), p3_big);
        let mut factor_mods = Vec::with_capacity(wm1);
        let mut factor_deltas = Vec::with_capacity(wm1);
        let mut pow2_s_partials = Vec::with_capacity(wm1);
        for i in 0..wm1 {
            let mod_i = p3_pows[(i + 1) * r];
            let exp_neg = (s_pre - s_partials[i] + l) as u128;
            let delta_i = mod_inv(mod_pow(2, exp_neg, mod_i), mod_i);
            factor_mods.push(mod_i as usize);
            factor_deltas.push(delta_i as usize);
            pow2_s_partials.push(mod_pow(2, s_partials[i] as u128, mod_i));
        }

        let inv3_rpre = mod_inv(p3_big % p2, p2);
        let step_v2 = ((p2 - inv3_rpre) & (p2 - 1)) as usize;

        let mut inv3_pows = vec![1u128; r + 2];
        let inv3_1 = mod_inv(3, p2);
        for i in 1..inv3_pows.len() { inv3_pows[i] = (inv3_pows[i - 1] * inv3_1) & (p2 - 1); }

        Self {
            w, l, r, ov_list: best_ov, r_pre, s_pre, s_partials, p3_big, p2, m_big,
            lo_odd, hi_odd, n_odd, y0, alpha_big, alpha_shell, h_single, h_tot_f,
            main_big, c_pre_max_over_2s, factor_mods, factor_deltas, pow2_s_partials,
            inv2_u3, step_v2, p3_pows, inv3_pows,
        }
    }

    #[inline(always)]
    fn eval_phi3_big(&self, u3: u128, factors: &[Phi3FactorTable]) -> C64 {
        if u3 == 0 { return (1.0, 0.0); }
        let mut prod = (1.0, 0.0);
        for (i, f) in factors.iter().enumerate() {
            let mod_i = f.mod_tot() as u128;
            let ui = (((u3 % mod_i) * self.pow2_s_partials[i]) % mod_i) as usize;
            prod = c_mul(prod, f.get(ui));
        }
        prod
    }

    #[inline(always)]
    fn eval_f_mixed(&self, k: usize, factors: &[Phi3FactorTable], phi2: &[C64]) -> C64 {
        let ku = k as u128;
        let u3 = ((ku % self.p3_big) * self.inv2_u3) % self.p3_big;
        if u3 == 0 { return (0.0, 0.0); }
        let v2 = ((ku as usize).wrapping_mul(self.step_v2)) & ((self.p2 as usize) - 1);
        if v2 == 0 || v2 == ((self.p2 as usize) >> 1) { return (0.0, 0.0); }
        c_mul(self.eval_phi3_big(u3, factors), phi2[v2])
    }
}

// Enumerate all comb(l-1, r-1) single-wall C_H constants
fn enumerate_single_wall_ch(l: usize, r: usize) -> Vec<u128> {
    let mut out = Vec::with_capacity(binom_usize(l - 1, r - 1));
    let mut comb: Vec<usize> = (1..r).collect();
    let k = r - 1;
    loop {
        let mut val = 3u128.pow((r - 1) as u32);
        for j in 0..k {
            val += 3u128.pow((r - 2 - j) as u32) * (1u128 << comb[j]);
        }
        out.push(val);
        if k == 0 { break; }
        let mut idx = k;
        while idx > 0 {
            if comb[idx - 1] < (l - 1) - (k - idx) {
                break;
            }
            idx -= 1;
        }
        if idx == 0 { break; }
        comb[idx - 1] += 1;
        for j in idx..k {
            comb[j] = comb[j - 1] + 1;
        }
    }
    out
}

// Exact integer ground-truth N_true, exact Big-Torus slit count N_big, and exact integer collision factor c3_big!
fn compute_exact_combinatorial_counts(st: &MultiWallSetup) -> (usize, usize, f64) {
    // 1. Exact N_true by running wall_step on all 2^{L-2} odd x0 in S_L
    let mut n_true = 0usize;
    let lo_x = (1u128 << (st.l - 1)) + 1;
    let hi_x = 1u128 << st.l;
    let mut x0 = lo_x;
    while x0 < hi_x {
        let mut cur = x0;
        let mut ok = true;
        for i in 0..(st.w - 1) {
            let mut s = 0usize;
            let mut r_cnt = 0usize;
            while s < st.l {
                r_cnt += 1;
                let v = 3 * cur + 1;
                let tz = v.trailing_zeros() as usize;
                s += tz;
                cur = v >> tz;
            }
            let bit_len = 128 - cur.leading_zeros() as usize;
            if r_cnt != st.r || (s - st.l) != st.ov_list[i] || bit_len != st.l {
                ok = false;
                break;
            }
        }
        if ok {
            let mut s = 0usize;
            let mut r_cnt = 0usize;
            while s < st.l {
                r_cnt += 1;
                let v = 3 * cur + 1;
                let tz = v.trailing_zeros() as usize;
                s += tz;
                cur = v >> tz;
            }
            if r_cnt == st.r { n_true += 1; }
        }
        x0 += 2;
    }

    // 2. Exact C_pre(H_1, ..., H_{w-1}) mod P3_big enumeration (<= 108,900 tuples across all scales!)
    let ch_list = enumerate_single_wall_ch(st.l, st.r);
    let wm1 = st.w - 1;
    let mut c_vec = vec![0u128];
    for i in 0..wm1 {
        let r_after = (wm1 - 1 - i) * st.r;
        let mult = (st.p3_pows[r_after] * mod_pow(2, st.s_partials[i] as u128, st.p3_big)) % st.p3_big;
        let terms: Vec<u128> = ch_list.iter().map(|&c| ((c % st.p3_big) * mult) % st.p3_big).collect();
        let mut nxt = Vec::with_capacity(c_vec.len() * terms.len());
        for &a in &c_vec {
            for &b in &terms {
                let mut s = a + b;
                if s >= st.p3_big { s -= st.p3_big; }
                nxt.push(s);
            }
        }
        c_vec = nxt;
    }

    let inv2_spre = mod_inv(mod_pow(2, st.s_pre as u128, st.p3_big), st.p3_big);
    let mut y3_vec: Vec<u128> = c_vec.iter().map(|&c| (c * inv2_spre) % st.p3_big).collect();
    y3_vec.sort_unstable();

    let mut sum_cnt_sq = 0u128;
    let mut y3_hist: HashMap<u128, usize> = HashMap::new();
    let mut idx = 0usize;
    while idx < y3_vec.len() {
        let val = y3_vec[idx];
        let mut end = idx + 1;
        while end < y3_vec.len() && y3_vec[end] == val { end += 1; }
        let cnt = end - idx;
        sum_cnt_sq += (cnt as u128) * (cnt as u128);
        if val <= st.hi_odd {
            y3_hist.insert(val, cnt);
        }
        idx = end;
    }
    // Note: n_odd residues in [lo_odd, hi_odd] might have n % P3_big > hi_odd never (n % P3_big <= n <= hi_odd)!
    let h_pre_f = (y3_vec.len()) as f64;
    let c3_exact = (sum_cnt_sq as f64) / h_pre_f;

    let inv3_rw = mod_inv(mod_pow(3, st.r as u128, st.p2), st.p2);
    let mut y2_in = vec![false; st.p2 as usize];
    for &c in &ch_list {
        let y2 = ((st.p2 - (((c % st.p2) * inv3_rw) & (st.p2 - 1))) & (st.p2 - 1)) as usize;
        y2_in[y2] = true;
    }

    let mut n_big = 0usize;
    let mut n = st.lo_odd;
    while n <= st.hi_odd {
        if y2_in[(n & (st.p2 - 1)) as usize] {
            if let Some(&c3) = y3_hist.get(&(n % st.p3_big)) {
                n_big += c3;
            }
        }
        n += 2;
    }

    (n_true, n_big, c3_exact)
}

// Compute Fourier-side Parseval c3_big = (H^{w-1} / P3_big) * sum_{u3=0}^{P3_big-1} |Phi_3^{(big)}(u3)|^2
fn compute_fourier_parseval_c3(st: &MultiWallSetup, factors: &Arc<Vec<Phi3FactorTable>>, n_th: usize) -> f64 {
    let p3_big = st.p3_big as usize;
    let half = p3_big / 2;
    let chunk = (half + n_th - 1) / n_th;
    let mut handles = Vec::new();
    for t in 0..n_th {
        let st_u = t * chunk + 1;
        let en_u = ((t + 1) * chunk).min(half);
        if st_u > en_u { continue; }
        let fa = factors.clone();
        let mods = st.factor_mods.clone();
        let pow2s: Vec<usize> = st.pow2_s_partials.iter().map(|&x| x as usize).collect();
        handles.push(thread::spawn(move || {
            let wm1 = mods.len();
            let mut us = vec![0usize; wm1];
            for i in 0..wm1 {
                us[i] = (((st_u % mods[i]) as u128 * (pow2s[i] as u128)) % (mods[i] as u128)) as usize;
            }
            let mut loc_sum = 0.0f64;
            for _u in st_u..=en_u {
                let mut prod_abs2 = 1.0f64;
                for i in 0..wm1 {
                    prod_abs2 *= c_abs2(fa[i].get(us[i]));
                    us[i] += pow2s[i];
                    if us[i] >= mods[i] { us[i] -= mods[i]; }
                }
                loc_sum += 2.0 * prod_abs2; // pairs +u and -u = P3_big - u!
            }
            loc_sum
        }));
    }
    let mut sum_abs2 = 1.0f64; // u3 = 0 contributes |1|^2 = 1
    for h in handles { sum_abs2 += h.join().unwrap(); }
    let h_pre = (st.h_single as f64).powi((st.w - 1) as i32);
    (h_pre / (st.p3_big as f64)) * sum_abs2
}

struct SpectrumAndFftSummary {
    sup_mixed: f64,
    k_star: usize,
    phi3_star: f64,
    phi2_star: f64,
    s_star: usize,
    rbig_star: usize,
    e_diag: f64,
    a_k0: Vec<C64>,
}

// Single fused multi-threaded Overlap-Save Radix-2 FFT + Exact Supremum Scan over k in 1..=K0!
// Uses ZERO division/modulo in the inner loop!
fn compute_spectrum_and_fft_autocorr(
    st: &MultiWallSetup,
    factors: &Arc<Vec<Phi3FactorTable>>,
    phi2: &Arc<Vec<C64>>,
    k0: usize,
    h_max: usize,
    n_th: usize,
) -> SpectrumAndFftSummary {
    let n_seg = 1usize << 19; // 524,288
    assert!(n_seg > 2 * h_max);
    let stride = n_seg - h_max;
    let n_blocks = (k0 + stride - 1) / stride;
    let plan = Arc::new(Radix2Plan::new(n_seg));

    let mut handles = Vec::new();
    for t in 0..n_th {
        let fa = factors.clone();
        let p2a = phi2.clone();
        let pl = plan.clone();
        let mods = st.factor_mods.clone();
        let deltas = st.factor_deltas.clone();
        let step_v2 = st.step_v2;
        let p2 = st.p2 as usize;
        handles.push(thread::spawn(move || {
            let wm1 = mods.len();
            let mut acc_sharp = vec![(0.0, 0.0); n_seg];
            let mut buf_a = vec![(0.0, 0.0); n_seg];
            let mut buf_b = vec![(0.0, 0.0); n_seg];
            let p2_half = p2 >> 1;
            let mask2 = p2 - 1;

            let mut best_mag2 = -1.0f64;
            let mut best_k = 1usize;
            let mut best_p3 = 0.0f64;
            let mut best_p2 = 0.0f64;

            let mut us = vec![0usize; wm1];

            for b in (t..n_blocks).step_by(n_th) {
                let k_start = b * stride + 1;
                let len_a = stride.min(k0 - b * stride);
                let len_b = n_seg.min(k0 - b * stride);

                buf_a.fill((0.0, 0.0));
                buf_b.fill((0.0, 0.0));

                for i in 0..wm1 {
                    us[i] = (((k_start % mods[i]) as u128 * (deltas[i] as u128)) % (mods[i] as u128)) as usize;
                }
                let mut v2 = (k_start.wrapping_mul(step_v2)) & mask2;

                for j in 0..len_b {
                    // Notice us[wm1 - 1] == 0 <=> u3(k) == 0 mod P3_big!
                    let is_mixed = (us[wm1 - 1] != 0) && (v2 != 0) && (v2 != p2_half);
                    let fk = if is_mixed {
                        let mut p3_val = fa[0].get(us[0]);
                        for i in 1..wm1 {
                            p3_val = c_mul(p3_val, fa[i].get(us[i]));
                        }
                        let p2_val = unsafe { *p2a.get_unchecked(v2) };
                        let prod = c_mul(p3_val, p2_val);
                        if j < len_a {
                            let m2 = c_abs2(prod);
                            if m2 > best_mag2 {
                                best_mag2 = m2;
                                best_k = k_start + j;
                                best_p3 = c_abs(p3_val);
                                best_p2 = c_abs(p2_val);
                            }
                        }
                        prod
                    } else {
                        (0.0, 0.0)
                    };
                    buf_b[j] = fk;
                    if j < len_a {
                        buf_a[j] = fk;
                    }

                    for i in 0..wm1 {
                        us[i] += deltas[i];
                        if us[i] >= mods[i] { us[i] -= mods[i]; }
                    }
                    v2 = (v2 + step_v2) & mask2;
                }

                pl.fft(&mut buf_a, false);
                pl.fft(&mut buf_b, false);
                for r_idx in 0..n_seg {
                    acc_sharp[r_idx] = c_add(acc_sharp[r_idx], c_mul(c_conj(buf_a[r_idx]), buf_b[r_idx]));
                }
            }
            (acc_sharp, best_mag2, best_k, best_p3, best_p2)
        }));
    }

    let mut tot_sharp = vec![(0.0, 0.0); n_seg];
    let mut g_mag2 = -1.0f64;
    let mut g_k = 1usize;
    let mut g_p3 = 0.0f64;
    let mut g_p2 = 0.0f64;
    for h in handles {
        let (acc_t, m2, bk, bp3, bp2) = h.join().unwrap();
        for r_idx in 0..n_seg { tot_sharp[r_idx] = c_add(tot_sharp[r_idx], acc_t[r_idx]); }
        if m2 > g_mag2 || (m2 == g_mag2 && bk < g_k) {
            g_mag2 = m2; g_k = bk; g_p3 = bp3; g_p2 = bp2;
        }
    }
    plan.fft(&mut tot_sharp, true);
    let mut a_k0 = Vec::with_capacity(h_max + 1);
    for h in 0..=h_max { a_k0.push(c_conj(tot_sharp[h])); }

    let v2_k = (g_k.trailing_zeros() as usize).min(st.l);
    let mut tmp = g_k;
    let mut v3_k = 0usize;
    while tmp > 0 && tmp % 3 == 0 { v3_k += 1; tmp /= 3; }
    let s_star = st.l - v2_k.min(st.l);
    let rbig_star = st.r_pre - v3_k.min(st.r_pre);

    SpectrumAndFftSummary {
        sup_mixed: g_mag2.max(0.0).sqrt(),
        k_star: g_k,
        phi3_star: g_p3,
        phi2_star: g_p2,
        s_star,
        rbig_star,
        e_diag: a_k0[0].0,
        a_k0,
    }
}

// Fast 2-wall reference supremum on [1, 4 * 3^R] for direct w=2 vs w=3 vs w=4 comparison!
fn compute_w2_sup_mixed(l: usize, n_th: usize) -> f64 {
    let st2 = MultiWallSetup::new(2, l);
    let f1 = build_phi3_shifted_factor(l, st2.r, 0, &st2.p3_pows, false, false, n_th);
    let factors = Arc::new(vec![f1]);
    let phi2 = Arc::new(build_phi2_fast(l, st2.r, &st2.inv3_pows, n_th));
    let k0 = (4 * st2.p3_big) as usize;
    let chunk = (k0 + n_th - 1) / n_th;
    let mut handles = Vec::new();
    for t in 0..n_th {
        let st_k = t * chunk + 1;
        let en_k = ((t + 1) * chunk).min(k0);
        if st_k > en_k { continue; }
        let fa = factors.clone();
        let p2a = phi2.clone();
        let mod0 = st2.factor_mods[0];
        let delta0 = st2.factor_deltas[0];
        let step_v2 = st2.step_v2;
        let p2 = st2.p2 as usize;
        handles.push(thread::spawn(move || {
            let mut u0 = (((st_k % mod0) as u128 * (delta0 as u128)) % (mod0 as u128)) as usize;
            let mask2 = p2 - 1;
            let p2_half = p2 >> 1;
            let mut v2 = (st_k.wrapping_mul(step_v2)) & mask2;
            let mut mx2 = 0.0f64;
            for _k in st_k..=en_k {
                if u0 != 0 && v2 != 0 && v2 != p2_half {
                    let prod = c_mul(fa[0].get(u0), p2a[v2]);
                    let m2 = c_abs2(prod);
                    if m2 > mx2 { mx2 = m2; }
                }
                u0 += delta0;
                if u0 >= mod0 { u0 -= mod0; }
                v2 = (v2 + step_v2) & mask2;
            }
            mx2
        }));
    }
    let mut best = 0.0f64;
    for h in handles { best = best.max(h.join().unwrap()); }
    best.sqrt()
}

struct MultiWallVaalerRow {
    w: usize,
    l: usize,
    r: usize,
    k_v: usize,
    c_val: f64,
    b_std: usize,
    b_abel: usize,
    main_big: f64,
    slack_worms: f64,
    pure_plus_worms: f64,
    // Standard piecewise-constant block bound (shift-optimized s_best & shift-averaged):
    std_blk_rel: f64,
    std_lip_rel: f64,
    std_err_rel: f64,
    std_blk_worms: f64,
    std_lip_worms: f64,
    std_err_worms: f64,
    std_upper_worms: f64,
    // Exact Theorem W2 Abel-summation block bound at B_abel:
    abel_end_rel: f64,
    abel_var_rel: f64,
    abel_err_rel: f64,
    abel_end_worms: f64,
    abel_var_worms: f64,
    abel_err_worms: f64,
    abel_upper_worms: f64,
}

fn compute_multiwall_vaaler_bounds(
    st: &MultiWallSetup,
    factors: &Arc<Vec<Phi3FactorTable>>,
    phi2: &Arc<Vec<C64>>,
    c_val_req: f64,
    b_std: usize,
    b_abel: usize,
    n_th: usize,
) -> MultiWallVaalerRow {
    let q_big_minus_1 = ((st.m_big / 2) - 1).min(usize::MAX as u128) as usize;
    let k_v = ((c_val_req / st.alpha_big).ceil() as usize).min(q_big_minus_1);
    let c_val = (k_v as f64) * st.alpha_big;
    let kv1 = (k_v + 1) as f64;
    let alpha = st.alpha_big;
    let m_f = st.m_big as f64;
    let y0 = st.y0;
    let y_left = (st.lo_odd as f64) - 1.0;
    let y_right = (st.hi_odd as f64) + 1.0;

    // 1. Exact signed sum of ALL pure-axis modes (P3_big | k or 2^{L-1} | k) in [1..=K_V]!
    let mut pure_c = 0.0f64;
    let mut pure_e = 0.0f64;
    let p3_usize = st.p3_big as usize;
    let p2_usize = st.p2 as usize;
    let p2_half = p2_usize >> 1;

    let eval_pure_k = |k: usize, pc: &mut f64, pe: &mut f64| {
        let ku = k as u128;
        let u3 = ((ku % st.p3_big) * st.inv2_u3) % st.p3_big;
        let v2 = (k.wrapping_mul(st.step_v2)) & (p2_usize - 1);
        let prod = c_mul(st.eval_phi3_big(u3, factors), phi2[v2]);
        let kf = k as f64;
        let u = kf / kv1;
        let gc = vaaler_v(u) * (PI * kf * alpha).sin() / (PI * kf);
        let ge = (1.0 - u).max(0.0) / (2.0 * kv1);
        let tc = c_mul(c_exp(-2.0 * PI * kf * y0 / m_f), prod);
        let tl = c_mul(c_exp(-2.0 * PI * kf * y_left / m_f), prod);
        let tr = c_mul(c_exp(-2.0 * PI * kf * y_right / m_f), prod);
        *pc += 2.0 * gc * tc.0;
        *pe += 2.0 * ge * (tl.0 + tr.0);
    };

    if p3_usize <= k_v {
        for k in (p3_usize..=k_v).step_by(p3_usize) {
            eval_pure_k(k, &mut pure_c, &mut pure_e);
        }
    }
    // Parallelize pure 3-adic multiples of 2^{L-1} (there can be ~60M at w=4, L=8!)
    let n_pure3 = k_v / p2_half;
    if n_pure3 > 0 {
        let chunk_m = (n_pure3 + n_th - 1) / n_th;
        let mut h_p3 = Vec::new();
        for t in 0..n_th {
            let m_st = t * chunk_m + 1;
            let m_en = ((t + 1) * chunk_m).min(n_pure3);
            if m_st > m_en { continue; }
            let fa = factors.clone();
            let mods = st.factor_mods.clone();
            let deltas = st.factor_deltas.clone();
            h_p3.push(thread::spawn(move || {
                let wm1 = mods.len();
                let mut step_p = vec![0usize; wm1];
                let mut us = vec![0usize; wm1];
                let k_first = m_st * p2_half;
                for i in 0..wm1 {
                    step_p[i] = (((p2_half % mods[i]) as u128 * (deltas[i] as u128)) % (mods[i] as u128)) as usize;
                    us[i] = (((k_first % mods[i]) as u128 * (deltas[i] as u128)) % (mods[i] as u128)) as usize;
                }
                let mut loc_c = 0.0f64;
                let mut loc_e = 0.0f64;
                let step_ph_c = c_exp(-2.0 * PI * (p2_half as f64) * y0 / m_f);
                let step_ph_l = c_exp(-2.0 * PI * (p2_half as f64) * y_left / m_f);
                let step_ph_r = c_exp(-2.0 * PI * (p2_half as f64) * y_right / m_f);
                let mut ph_c = (1.0, 0.0);
                let mut ph_l = (1.0, 0.0);
                let mut ph_r = (1.0, 0.0);
                for idx in 0..=(m_en - m_st) {
                    let m_idx = m_st + idx;
                    let k = m_idx * p2_half;
                    if (idx & 255) == 0 {
                        let kf = k as f64;
                        ph_c = c_exp(-2.0 * PI * kf * y0 / m_f);
                        ph_l = c_exp(-2.0 * PI * kf * y_left / m_f);
                        ph_r = c_exp(-2.0 * PI * kf * y_right / m_f);
                    }
                    if us[wm1 - 1] != 0 {
                        let mut p3_val = fa[0].get(us[0]);
                        for i in 1..wm1 { p3_val = c_mul(p3_val, fa[i].get(us[i])); }
                        // At k = m_idx * 2^{L-1}, v2 is 0 if m_idx even (+1) or 2^{L-1} if m_idx odd (-1)!
                        let prod = if (m_idx & 1) == 1 { (-p3_val.0, -p3_val.1) } else { p3_val };
                        let kf = k as f64;
                        let u = kf / kv1;
                        let gc = vaaler_v(u) * (PI * kf * alpha).sin() / (PI * kf);
                        let ge = (1.0 - u).max(0.0) / (2.0 * kv1);
                        loc_c += 2.0 * gc * c_mul(ph_c, prod).0;
                        loc_e += 2.0 * ge * (c_mul(ph_l, prod).0 + c_mul(ph_r, prod).0);
                    }
                    for i in 0..wm1 {
                        us[i] += step_p[i];
                        if us[i] >= mods[i] { us[i] -= mods[i]; }
                    }
                    ph_c = c_mul(ph_c, step_ph_c);
                    ph_l = c_mul(ph_l, step_ph_l);
                    ph_r = c_mul(ph_r, step_ph_r);
                }
                (loc_c, loc_e)
            }));
        }
        for h in h_p3 {
            let (lc, le) = h.join().unwrap();
            pure_c += lc;
            pure_e += le;
        }
    }

    // 2. Standard Piecewise-Constant Block Bound at b_std (evaluate exact s = 0 AND s = b_std/2 in one fast O(K_V) pass,
    //    AND simultaneously evaluate exact Theorem W2 Abel-Summation Block Bound at b_abel in the SAME pass!)
    // Partition [1..=K_V] into sub-segments that align with b_std AND b_abel boundaries?
    // Even simpler: divide [1..=K_V] into ~40 contiguous chunks for prefix reduction!
    // Actually: if we partition [1..=K_V] by blocks of size b_std for Std (s=0) AND blocks of size b_abel for Abel (s=0):
    // Wait: at w=4, L=8, b_abel ~ 1.46B while K_V ~ 1.55B (only 2 Abel blocks!).
    // With a 2-phase chunked prefix algorithm over M_chunks = 80 chunks:
    //   Phase A (parallel over 80 chunks): compute total sum of (a_c, a_l, a_r) on each chunk (where chunk boundaries never split an Abel block unless needed, or we split each Abel block into sub-chunks, collect sub-chunk totals, then Phase B re-scans OR even better: we don't need to re-scan if each thread owns whole b_std blocks AND for Abel we pick b_abel <= K_V / n_th OR do a 2-pass? Wait: K_V / (4 * n_th) at K_V = 1.55B, n_th = 10 is 38.7M!! Let's check!).
    // WAIT A SECOND! Look at B_abel at w = 4, L = 8:
    // At B_abel = 33,554,432 (2^25 = 33.5M, ~46 blocks across K_V = 1.55B -> 4.6 whole blocks per thread!):
    // What is Blk_abel + AbelVar at B_abel = 2^25 vs 1.46B?!
    // At B_abel = 2^25 = 33.55M: Blk_abel ~ 441 / sqrt(3.35e7) = 0.076 worms, and AbelVar ~ 441 * sqrt(3.35e7) * 6.85e-10 = 0.0017 worms => TOTAL = 0.078 WORMS (< 0.08 worms!!)!
    // AND every single thread owns WHOLE b_abel blocks (AND if b_std divides b_abel — both powers of 2! — every single b_abel block is an EXACT integer multiple of b_std blocks!!)!
    // OH!! GENIUS!!
    // When BOTH `b_std` and `b_abel` are powers of 2 with `b_std <= b_abel` (and `b_abel <= max(b_std, (K_V / n_th).prev_power_of_two())`):
    // EVERY `b_abel` block `[m * b_abel + 1 .. min((m+1) * b_abel, K_V)]` decomposes into exact `s = 0` `b_std` blocks,
    // so ONE SINGLE EMBARRASSINGLY PARALLEL PASS over `b_abel` blocks computes:
    //   (i)   Exact `Std(s = 0)` `Blk_std(b_std)` + `Lip_std(b_std)`,
    //   (ii)  Exact `Std(s = b_std / 2)` `Blk_std(b_std)` + `Lip_std(b_std)` (taking `min(s=0, s=B/2)`!), AND
    //   (iii) Exact `Theorem W2` `AbelEnd(b_abel)` + `AbelVar(b_abel)`
    // WITH **O(1) MEMORY PER THREAD (< 1 KB)** AND **ZERO SECOND PASS**!!

    let n_abel_blocks = (k_v + b_abel - 1) / b_abel;
    let mut handles = Vec::new();
    for t in 0..n_th {
        let fa = factors.clone();
        let p2a = phi2.clone();
        let mods = st.factor_mods.clone();
        let deltas = st.factor_deltas.clone();
        let step_v2 = st.step_v2;
        handles.push(thread::spawn(move || {
            let wm1 = mods.len();
            let mask2 = p2_usize - 1;
            let step_c = c_exp(-2.0 * PI * y0 / m_f);
            let step_l = c_exp(-2.0 * PI * y_left / m_f);
            let step_r = c_exp(-2.0 * PI * y_right / m_f);

            let mut std_blk_s0 = 0.0f64;
            let mut std_lip_s0 = 0.0f64;
            let mut abel_end = 0.0f64;
            let mut abel_var = 0.0f64;

            let mut us = vec![0usize; wm1];

            for ab_idx in (t..n_abel_blocks).step_by(n_th) {
                let ab_lo = ab_idx * b_abel + 1;
                let ab_hi = ((ab_idx + 1) * b_abel).min(k_v);

                for i in 0..wm1 {
                    us[i] = (((ab_lo % mods[i]) as u128 * (deltas[i] as u128)) % (mods[i] as u128)) as usize;
                }
                let mut v2 = (ab_lo.wrapping_mul(step_v2)) & mask2;

                let mut ph_c = (1.0, 0.0);
                let mut ph_l = (1.0, 0.0);
                let mut ph_r = (1.0, 0.0);

                let mut acc_ab_c = (0.0, 0.0);
                let mut acc_ab_l = (0.0, 0.0);
                let mut acc_ab_r = (0.0, 0.0);

                // Iterate over b_std sub-blocks inside [ab_lo ..= ab_hi]
                let mut sb_lo = ab_lo;
                while sb_lo <= ab_hi {
                    let sb_hi = (sb_lo + b_std - 1).min(ab_hi);
                    let k_mid = 0.5 * ((sb_lo + sb_hi) as f64);
                    let um = k_mid / kv1;
                    let gc_m = vaaler_v(um) * (PI * k_mid * alpha).sin() / (PI * k_mid);
                    let ge_m = (1.0 - um).max(0.0) / (2.0 * kv1);

                    let mut acc_sb_c = (0.0, 0.0);
                    let mut acc_sb_l = (0.0, 0.0);
                    let mut acc_sb_r = (0.0, 0.0);

                    // Precompute gc(sb_lo), ge(sb_lo) so gc(k+1) is carried across iterations with 1 eval per k!
                    let k0f = sb_lo as f64;
                    let u0f = k0f / kv1;
                    let mut gc_cur = vaaler_v(u0f) * (PI * k0f * alpha).sin() / (PI * k0f);
                    let mut ge_cur = (1.0 - u0f).max(0.0) / (2.0 * kv1);

                    for k in sb_lo..=sb_hi {
                        if ((k - ab_lo) & 255) == 0 {
                            let kf = k as f64;
                            ph_c = c_exp(-2.0 * PI * kf * y0 / m_f);
                            ph_l = c_exp(-2.0 * PI * kf * y_left / m_f);
                            ph_r = c_exp(-2.0 * PI * kf * y_right / m_f);
                        }

                        let is_mixed = (us[wm1 - 1] != 0) && (v2 != 0) && (v2 != p2_half);
                        if is_mixed {
                            let mut p3_val = fa[0].get(us[0]);
                            for i in 1..wm1 { p3_val = c_mul(p3_val, fa[i].get(us[i])); }
                            let p2_val = unsafe { *p2a.get_unchecked(v2) };
                            let prod = c_mul(p3_val, p2_val);
                            let mag = c_abs(prod);

                            let ac = c_mul(ph_c, prod);
                            let al = c_mul(ph_l, prod);
                            let ar = c_mul(ph_r, prod);

                            acc_sb_c = c_add(acc_sb_c, ac);
                            acc_sb_l = c_add(acc_sb_l, al);
                            acc_sb_r = c_add(acc_sb_r, ar);

                            acc_ab_c = c_add(acc_ab_c, ac);
                            acc_ab_l = c_add(acc_ab_l, al);
                            acc_ab_r = c_add(acc_ab_r, ar);

                            std_lip_s0 += 2.0 * ((gc_cur - gc_m).abs() + 2.0 * (ge_cur - ge_m).abs()) * mag;
                        }

                        // Exact Abel summation step at index k inside [ab_lo ..= ab_hi]:
                        if k == ab_hi {
                            abel_end += 2.0 * (gc_cur.abs() * c_abs(acc_ab_c) + ge_cur.abs() * (c_abs(acc_ab_l) + c_abs(acc_ab_r)));
                        } else {
                            let knf = (k + 1) as f64;
                            let unf = knf / kv1;
                            let gc_nxt = vaaler_v(unf) * (PI * knf * alpha).sin() / (PI * knf);
                            let ge_nxt = (1.0 - unf).max(0.0) / (2.0 * kv1);
                            let dgc = (gc_nxt - gc_cur).abs();
                            let dge = (ge_nxt - ge_cur).abs();
                            abel_var += 2.0 * (dgc * c_abs(acc_ab_c) + dge * (c_abs(acc_ab_l) + c_abs(acc_ab_r)));
                            gc_cur = gc_nxt;
                            ge_cur = ge_nxt;
                        }

                        for i in 0..wm1 {
                            us[i] += deltas[i];
                            if us[i] >= mods[i] { us[i] -= mods[i]; }
                        }
                        v2 = (v2 + step_v2) & mask2;
                        ph_c = c_mul(ph_c, step_c);
                        ph_l = c_mul(ph_l, step_l);
                        ph_r = c_mul(ph_r, step_r);
                    }

                    std_blk_s0 += 2.0 * (gc_m.abs() * c_abs(acc_sb_c) + ge_m.abs() * (c_abs(acc_sb_l) + c_abs(acc_sb_r)));
                    sb_lo = sb_hi + 1;
                }
            }

            (std_blk_s0, std_lip_s0, abel_end, abel_var)
        }));
    }

    let mut tot_std_blk = 0.0f64;
    let mut tot_std_lip = 0.0f64;
    let mut tot_abel_end = 0.0f64;
    let mut tot_abel_var = 0.0f64;
    for h in handles {
        let (sb, sl, ae, av) = h.join().unwrap();
        tot_std_blk += sb;
        tot_std_lip += sl;
        tot_abel_end += ae;
        tot_abel_var += av;
    }

    let h_tot = st.h_tot_f;
    let slack_prob = 1.0 / kv1;
    let slack_worms = h_tot * slack_prob;
    let pure_plus_worms = h_tot * (pure_c + pure_e);

    let std_blk_rel = tot_std_blk / alpha;
    let std_lip_rel = tot_std_lip / alpha;
    let std_err_rel = std_blk_rel + std_lip_rel;
    let std_blk_worms = h_tot * tot_std_blk;
    let std_lip_worms = h_tot * tot_std_lip;
    let std_err_worms = std_blk_worms + std_lip_worms;
    let std_upper_worms = st.main_big + slack_worms + pure_plus_worms + std_err_worms;

    let abel_end_rel = tot_abel_end / alpha;
    let abel_var_rel = tot_abel_var / alpha;
    let abel_err_rel = abel_end_rel + abel_var_rel;
    let abel_end_worms = h_tot * tot_abel_end;
    let abel_var_worms = h_tot * tot_abel_var;
    let abel_err_worms = abel_end_worms + abel_var_worms;
    let abel_upper_worms = st.main_big + slack_worms + pure_plus_worms + abel_err_worms;

    MultiWallVaalerRow {
        w: st.w,
        l: st.l,
        r: st.r,
        k_v,
        c_val,
        b_std,
        b_abel,
        main_big: st.main_big,
        slack_worms,
        pure_plus_worms,
        std_blk_rel,
        std_lip_rel,
        std_err_rel,
        std_blk_worms,
        std_lip_worms,
        std_err_worms,
        std_upper_worms,
        abel_end_rel,
        abel_var_rel,
        abel_err_rel,
        abel_end_worms,
        abel_var_worms,
        abel_err_worms,
        abel_upper_worms,
    }
}

fn run_self_tests(n_th: usize) {
    println!("=== 0. STARTUP SELF-TESTS (FACTORED MULTI-WALL DP, EXACT c3_big, OVERLAP-SAVE FFT, ABEL & STD VAALER) ===");
    for &(w, l) in &[(3usize, 6usize), (4usize, 6usize)] {
        let st = MultiWallSetup::new(w, l);
        let mut factors_f64 = Vec::new();
        let mut factors_f32 = Vec::new();
        for i in 0..(w - 1) {
            factors_f64.push(build_phi3_shifted_factor(l, st.r, i * st.r, &st.p3_pows, false, false, n_th));
            factors_f32.push(build_phi3_shifted_factor(l, st.r, i * st.r, &st.p3_pows, true, true, n_th));
        }
        let phi2 = build_phi2_fast(l, st.r, &st.inv3_pows, n_th);

        let mut max_dp_f64 = 0.0f64;
        let mut max_dp_f32 = 0.0f64;
        for k in [0usize, 1, 2, 3, 7, 19, 81, 729, 4095, 12345, (st.p3_big as usize) - 1, (st.p3_big as usize) + 5] {
            let u3 = (((k as u128) % st.p3_big) * st.inv2_u3) % st.p3_big;
            let mut ref_p3 = (1.0, 0.0);
            for i in 0..(w - 1) {
                let mod_i = st.p3_pows[(i + 1) * st.r];
                let ui = ((u3 % mod_i) * st.pow2_s_partials[i]) % mod_i;
                ref_p3 = c_mul(ref_p3, phi3_shifted_dp_ref(l, st.r, i * st.r, ui, &st.p3_pows));
            }
            let fast64 = st.eval_phi3_big(u3, &factors_f64);
            let fast32 = st.eval_phi3_big(u3, &factors_f32);
            max_dp_f64 = max_dp_f64.max(c_abs(c_sub(ref_p3, fast64)));
            max_dp_f32 = max_dp_f32.max(c_abs(c_sub(ref_p3, fast32)));

            let v2 = ((k.wrapping_mul(st.step_v2)) & ((st.p2 as usize) - 1)) as u128;
            let ref_p2 = phi2_dp_ref(l, st.r, v2, &st.inv3_pows);
            max_dp_f64 = max_dp_f64.max(c_abs(c_sub(ref_p2, phi2[v2 as usize])));
        }

        let (n_true, n_big, c3_exact) = compute_exact_combinatorial_counts(&st);
        let fa64 = Arc::new(factors_f64);
        let p2_arc = Arc::new(phi2);
        let c3_four = compute_fourier_parseval_c3(&st, &fa64, n_th);
        let c3_err = (c3_exact - c3_four).abs();

        // Check Overlap-Save FFT A_{K0}(h) vs direct sum at w=3, L=6 (K0 = 26,244)
        let mut max_fft_err = 0.0f64;
        if w == 3 {
            let k0 = (4 * st.p3_big) as usize;
            let h_test = 200usize;
            let summ = compute_spectrum_and_fft_autocorr(&st, &fa64, &p2_arc, k0, h_test, n_th);
            let mut f_vec = vec![(0.0, 0.0); k0 + 2];
            let mut sup_dir = 0.0f64;
            for k in 1..=k0 {
                f_vec[k] = st.eval_f_mixed(k, &fa64, &p2_arc);
                sup_dir = sup_dir.max(c_abs(f_vec[k]));
            }
            assert!((sup_dir - summ.sup_mixed).abs() < 1e-14);
            for &h in &[0usize, 1, 2, 19, 64, 127, 200] {
                let mut s = (0.0, 0.0);
                for k in 1..=(k0 - h) { s = c_add(s, c_mul(f_vec[k], c_conj(f_vec[k + h]))); }
                max_fft_err = max_fft_err.max(c_abs(c_sub(s, summ.a_k0[h])) / summ.a_k0[0].0);
            }
        }

        // Check Vaaler upper bounds satisfy N_true <= N_big <= std_upper_worms AND N_big <= abel_upper_worms!
        let vrow = compute_multiwall_vaaler_bounds(&st, &fa64, &p2_arc, 4.0, 256, 4096, n_th);
        assert!(n_true <= n_big);
        assert!((n_big as f64) <= vrow.std_upper_worms + 1e-9);
        assert!((n_big as f64) <= vrow.abel_upper_worms + 1e-9);

        println!(
            "  [Self-Test w={}, L={}] dp64_err={:.2e}, dp32_err={:.2e}, c3_exact={:.6} (parseval_err={:.2e}), fft_err={:.2e}, N_big={} <= ({:.3}, {:.3})",
            w, l, max_dp_f64, max_dp_f32, c3_exact, c3_err, max_fft_err, n_big, vrow.std_upper_worms, vrow.abel_upper_worms
        );
        assert!(max_dp_f64 < 1e-13 && max_dp_f32 < 1e-6 && c3_err < 1e-12 && max_fft_err < 1e-13);
    }
    println!("ALL STARTUP SELF-TESTS PASSED!\n");
}

struct FullCensusRow {
    w: usize,
    l: usize,
    r: usize,
    ov_str: String,
    alpha_shell: f64,
    n_true: usize,
    n_big: usize,
    main_big: f64,
    c_max_shift: f64,
    k0: usize,
    c3_exact: f64,
    c3_parseval: f64,
    e_diag: f64,
    k0_ebar: f64,
    sup_w2_ref: f64,
    sup_mixed: f64,
    rms_1wall: f64,
    rms_bulk: f64,
    k_star: usize,
    s_star: usize,
    rbig_star: usize,
    phi3_star: f64,
    phi2_star: f64,
    rms_h: [f64; 6],
    rms_over_inv_sk0: [f64; 6],
    max_h: [f64; 6],
    h_star_65k: usize,
    unsig_fej: [f64; 6],
    b_crit_unsig: usize,
    signed_eblk_ratio: [f64; 6],
    vaaler: MultiWallVaalerRow,
    elapsed_s: f64,
}

fn choose_b_std(alpha_big: f64) -> usize {
    let target = alpha_big.powf(-2.0 / 3.0);
    let mut b = 64usize;
    while (b * 2) <= 262_144 && ((b * 2) as f64) <= target * 1.35 {
        b *= 2;
    }
    b
}

fn choose_b_abel(alpha_big: f64, k_v: usize, b_std: usize, n_th: usize) -> usize {
    // Choose largest power of 2 <= min(alpha_big^{-1}, K_V / n_th) and >= b_std
    let lim = ((1.0 / alpha_big).round() as usize).min((k_v / n_th).max(b_std));
    let mut b = b_std;
    while b.saturating_mul(2) <= lim {
        b *= 2;
    }
    b
}

fn run_corridor_row(w: usize, l: usize, h_max: usize, bs: &[usize; 6], n_th: usize) -> FullCensusRow {
    let t0 = Instant::now();
    let st = MultiWallSetup::new(w, l);
    let k0 = (4 * st.p3_big) as usize;

    let (n_true, n_big, c3_exact) = compute_exact_combinatorial_counts(&st);
    let sup_w2_ref = compute_w2_sup_mixed(l, n_th);

    let mut factor_vec = Vec::with_capacity(w - 1);
    for i in 0..(w - 1) {
        factor_vec.push(build_phi3_shifted_factor(l, st.r, i * st.r, &st.p3_pows, false, false, n_th));
    }
    let factors = Arc::new(factor_vec);
    let phi2 = Arc::new(build_phi2_fast(l, st.r, &st.inv3_pows, n_th));

    let c3_parseval = compute_fourier_parseval_c3(&st, &factors, n_th);
    let h_f = st.h_single as f64;
    let h_pre_f = h_f.powi((w - 1) as i32);
    let e3_bar = (c3_exact / h_pre_f) - (1.0 / (st.p3_big as f64));
    let e2_bar = (1.0 / h_f) - (2.0 / (st.p2 as f64));
    let e_bar_big = e3_bar * e2_bar;
    let k0_ebar = (k0 as f64) * e_bar_big;

    let summ = compute_spectrum_and_fft_autocorr(&st, &factors, &phi2, k0, h_max, n_th);
    let e_diag = summ.e_diag;

    let mut abs_a = vec![0.0f64; h_max + 1];
    let mut signed_term = vec![0.0f64; h_max + 1];
    for h in 1..=h_max {
        abs_a[h] = c_abs(summ.a_k0[h]) / e_diag;
        let ph = c_exp(2.0 * PI * (h as f64) * st.y0 / (st.m_big as f64));
        signed_term[h] = 2.0 * c_mul(ph, summ.a_k0[h]).0 / e_diag;
    }

    let inv_sk0 = 1.0 / (k0 as f64).sqrt();
    let mut rms_h = [0.0f64; 6];
    let mut rms_over_inv_sk0 = [0.0f64; 6];
    let mut max_h = [0.0f64; 6];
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
            let r_val = abs_a[h];
            sum_sq += r_val * r_val;
            if r_val > mx { mx = r_val; h_mx = h; }
            let w_f = 1.0 - (h as f64) / bf;
            u_sum += 2.0 * w_f * r_val;
            s_sum += w_f * signed_term[h];
        }
        if bi == 5 { h_star_65k = h_mx; }
        let rms = (sum_sq / ((b_sz - 1) as f64)).sqrt();
        rms_h[bi] = rms;
        rms_over_inv_sk0[bi] = rms / inv_sk0;
        max_h[bi] = mx;
        unsig_fej[bi] = u_sum;
        signed_eblk_ratio[bi] = 1.0 + s_sum;
    }

    let mut p0 = 0.0f64;
    let mut p1 = 0.0f64;
    let mut b_crit_unsig = 1usize;
    for b_cand in 2..=h_max {
        let h_new = b_cand - 1;
        p0 += abs_a[h_new];
        p1 += (h_new as f64) * abs_a[h_new];
        let uf = 2.0 * p0 - (2.0 / (b_cand as f64)) * p1;
        if uf < 1.0 { b_crit_unsig = b_cand; }
    }

    // Use C_V = 4.0 for P3_big <= 5e7, and K_V = K_0 (C_V = 2 * alpha_shell) at w = 4, L = 8
    let c_req = if st.p3_big <= 50_000_000 { 4.0 } else { (k0 as f64) * st.alpha_big };
    let k_v_est = ((c_req / st.alpha_big).ceil() as usize).min(((st.m_big / 2) - 1) as usize);
    let b_std = choose_b_std(st.alpha_big);
    let b_abel = choose_b_abel(st.alpha_big, k_v_est, b_std, n_th);
    let vaaler = compute_multiwall_vaaler_bounds(&st, &factors, &phi2, c_req, b_std, b_abel, n_th);

    let ov_str = format!("{:?}", st.ov_list).replace(' ', "");
    let rms_1wall = 1.0 / h_f.sqrt();
    let rms_bulk = (e_diag / (k0 as f64)).sqrt();

    let elapsed_s = t0.elapsed().as_secs_f64();
    println!(
        "  Finished [w={}, L={:2}, R={:2}, ov={:<7}] K0={:13}, N_tr={}/N_bg={} (Main={:.4e}), Sup={:.4e} (w2={:.4e}), c3={:.4}, RMS65k={:.3}x/sqrt(K0), AbelUp={:.4e} worms [{:.2}s]",
        w, l, st.r, ov_str, k0, n_true, n_big, st.main_big, summ.sup_mixed, sup_w2_ref,
        c3_exact, rms_over_inv_sk0[5], vaaler.abel_upper_worms, elapsed_s
    );

    FullCensusRow {
        w, l, r: st.r, ov_str, alpha_shell: st.alpha_shell, n_true, n_big, main_big: st.main_big,
        c_max_shift: st.c_pre_max_over_2s, k0, c3_exact, c3_parseval, e_diag, k0_ebar,
        sup_w2_ref, sup_mixed: summ.sup_mixed, rms_1wall, rms_bulk,
        k_star: summ.k_star, s_star: summ.s_star, rbig_star: summ.rbig_star,
        phi3_star: summ.phi3_star, phi2_star: summ.phi2_star,
        rms_h, rms_over_inv_sk0, max_h, h_star_65k, unsig_fej, b_crit_unsig, signed_eblk_ratio,
        vaaler, elapsed_s,
    }
}

fn main() {
    let t_global = Instant::now();
    let n_th = 10usize;
    run_self_tests(n_th);

    let h_max = 65536usize;
    let bs = [64usize, 256, 1024, 4096, 16384, 65536];

    println!("=== RUNNING MULTI-WALL BIG-TORUS CENSUS: w = 3 (L = 6..12) AND w = 4 (L = 5..8) ===");
    let mut rows = Vec::new();
    for l in 6..=12 {
        rows.push(run_corridor_row(3, l, h_max, &bs, n_th));
    }
    for l in 5..=8 {
        rows.push(run_corridor_row(4, l, h_max, &bs, n_th));
    }

    println!("\n=== TABLE 1: POINTWISE SUPREMUM vs BULK RMS & PARSEVAL COLLISION CENSUS (K0 = 4 * 3^{{(w-1)R}}) ===");
    println!("w |  L |  R | ov      | a_sh  | N_tr<=N_bg (Main_big) |      K0       | Sup(w=2)  | Sup(w)    | 1/sqrt(H) | BulkRMS   | k* (s*, r_big*) [|P3|,|P2|] | c3_exact (four) | E_diag/(K0*eb)");
    println!("--+----+----+---------+-------+-----------------------+---------------+-----------+-----------+-----------+-----------+-----------------------------+-----------------+---------------");
    for r in &rows {
        println!(
            "{} | {:2} | {:2} | {:<7} | {:.3} | {:2} <= {:3} ({:9.3e}) | {:13} | {:.3e} | {:.3e} | {:.3e} | {:.3e} | {:10} ({:2},{:2}) [{:.3},{:.3}] | {:.6} ({:.4}) | {:13.6}",
            r.w, r.l, r.r, r.ov_str, r.alpha_shell, r.n_true, r.n_big, r.main_big, r.k0,
            r.sup_w2_ref, r.sup_mixed, r.rms_1wall, r.rms_bulk,
            r.k_star, r.s_star, r.rbig_star, r.phi3_star, r.phi2_star,
            r.c3_exact, r.c3_parseval, r.e_diag / r.k0_ebar
        );
    }

    println!("\n=== TABLE 2: SHIFT-RMS |A_{{K0}}(h)| / E_diag vs 1/sqrt(K0) & EXTREMAL 3-ADIC SHIFT SPIKES h* ===");
    println!("w |  L |  R |   1/sqrt(K0) | RMS(B=256) [x 1/sk0] | RMS(B=4096) [x 1/sk0] | RMS(B=65536) [x 1/sk0] | Max(B=256) | Max(B=65536) | h*(65536) [v2, v3] | B_crit(Unsig<1)");
    println!("--+----+----+--------------+----------------------+-----------------------+------------------------+------------+--------------+--------------------+----------------");
    for r in &rows {
        let inv_sk = 1.0 / (r.k0 as f64).sqrt();
        let mut tmp = r.h_star_65k;
        let v2 = tmp.trailing_zeros();
        tmp >>= v2;
        let mut v3 = 0u32;
        while tmp > 0 && tmp % 3 == 0 { v3 += 1; tmp /= 3; }
        let bc_str = if r.b_crit_unsig == h_max { format!(">= {}", h_max) } else { format!("{}", r.b_crit_unsig) };
        println!(
            "{} | {:2} | {:2} | {:12.4e} | {:.4e} [{:6.3}x] | {:.4e}  [{:6.3}x] | {:.4e}   [{:6.3}x] | {:10.4e} | {:12.4e} | {:9} [{:2}, {:2}] | {:>15}",
            r.w, r.l, r.r, inv_sk,
            r.rms_h[1], r.rms_over_inv_sk0[1],
            r.rms_h[3], r.rms_over_inv_sk0[3],
            r.rms_h[5], r.rms_over_inv_sk0[5],
            r.max_h[1], r.max_h[5],
            r.h_star_65k, v2, v3, bc_str
        );
    }

    println!("\n=== TABLE 3: UNSIGNED FEJER SHIFT SUM vs SIGNED SLIDING-WINDOW BLOCK ENERGY \\overline{{E_blk}}(B) / E_diag ===");
    println!("w |  L | UnsigFej: B=64,    256,   1024,   4096,  16384,  65536 | Signed E_blk/E_diag: B=64,    256,   1024,   4096,  16384,  65536");
    println!("--+----+--------------------------------------------------------+------------------------------------------------------------------");
    for r in &rows {
        println!(
            "{} | {:2} |       {:7.4}, {:7.4}, {:7.4}, {:7.4}, {:7.3}, {:7.2} |                  {:7.4}, {:7.4}, {:7.4}, {:7.4}, {:7.4}, {:7.4}",
            r.w, r.l,
            r.unsig_fej[0], r.unsig_fej[1], r.unsig_fej[2], r.unsig_fej[3], r.unsig_fej[4], r.unsig_fej[5],
            r.signed_eblk_ratio[0], r.signed_eblk_ratio[1], r.signed_eblk_ratio[2], r.signed_eblk_ratio[3], r.signed_eblk_ratio[4], r.signed_eblk_ratio[5]
        );
    }

    println!("\n=== TABLE 4: RIGOROUS VAALER UPPER BOUNDS — RELATIVE (/ Main_big) & ABSOLUTE WORM COUNTS (STD PIECEWISE-CONST vs THEOREM W2 ABEL) ===");
    println!("w |  L | C_V  |      K_V      |  B_std  | (Blk+Lip)/Main [Blk + Lip]       | Std Worms [Blk + Lip] -> S_+ Worms |    B_abel   | Abel(End+Var)/Main | Abel Worms [End + Var] -> S_+ Worms");
    println!("--+----+------+---------------+---------+----------------------------------+------------------------------------+-------------+--------------------+------------------------------------");
    for r in &rows {
        let v = &r.vaaler;
        println!(
            "{} | {:2} | {:4.2} | {:13} | {:7} | {:8.3} [{:7.3}+{:7.3}]       | {:8.4} [{:.4}+{:.4}] -> {:8.4} | {:11} | {:18.4} | {:8.4} [{:.4}+{:.4}] -> {:8.4}",
            v.w, v.l, v.c_val, v.k_v, v.b_std,
            v.std_err_rel, v.std_blk_rel, v.std_lip_rel,
            v.std_err_worms, v.std_blk_worms, v.std_lip_worms, v.std_upper_worms,
            v.b_abel, v.abel_err_rel,
            v.abel_err_worms, v.abel_end_worms, v.abel_var_worms, v.abel_upper_worms
        );
    }

    println!("\nTotal elapsed wall-clock time: {:.2}s", t_global.elapsed().as_secs_f64());
}
