// Track T2: High-Scale 3-Adic Collision Census (L = 6..31 single-wall; w = 3 up to L = 22; w = 4 up to L = 16),
// Off-Corridor Stretch Collision Damping, Physical-Space Minimum Atom-Gap / Dual-Fejer Localization,
// and Full-Range C_blk(B*) = sup_{1 <= ell <= B*} E_blk_bar(ell) / E_diag(K_0) Census.
//
// Zero external dependencies; compiled with:
// /Users/epagogellc/.rustup/toolchains/nightly-2026-11-30-aarch64-apple-darwin/bin/rustc -O

use std::f64::consts::PI;
use std::sync::Arc;
use std::thread;
use std::time::Instant;

type C64 = (f64, f64);
type C32 = (f32, f32);

#[inline(always)]
fn c_add(a: C64, b: C64) -> C64 { (a.0 + b.0, a.1 + b.1) }
#[inline(always)]
fn c_mul(a: C64, b: C64) -> C64 { (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0) }
#[inline(always)]
fn c_scale(a: C64, s: f64) -> C64 { (a.0 * s, a.1 * s) }
#[inline(always)]
fn c_abs2(a: C64) -> f64 { a.0 * a.0 + a.1 * a.1 }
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

fn r0_for_l(l: usize) -> usize {
    let target = 1u128 << l;
    let mut r = 1usize;
    let mut p3 = 3u128;
    while p3 <= target {
        r += 1;
        p3 *= 3;
    }
    r
}

// ============================================================================
// PART 1: High-Scale Single-Wall c_3(2, L) Census Across L = 6..31 (54.63M patterns)
// ============================================================================

struct SingleWallCollisionRow {
    l: usize,
    r: usize,
    theta_l: f64,
    h1: usize,
    p3: u64,
    rho3: f64,
    n_occ: usize,
    max_mult: usize,
    cap_zero_baker: usize,
    c3: f64,
    c3_poisson: f64,
    ipr3_times_h1: f64,
    elapsed_ms: f64,
}

fn rec_gen_u32_buckets(
    j: usize,
    k: usize,
    s_prev: usize,
    l_minus_1: usize,
    acc: u64,
    term_tbl: &[Vec<u64>],
    p3: u64,
    buckets: &mut [Vec<u32>],
) {
    if j == k {
        let rem = (acc % p3) as u32;
        buckets[(rem & 255) as usize].push(rem);
        return;
    }
    let max_s = l_minus_1 - (k - 1 - j);
    let row = &term_tbl[j];
    if j + 1 == k {
        for s in (s_prev + 1)..=max_s {
            let rem = ((acc + row[s]) % p3) as u32;
            buckets[(rem & 255) as usize].push(rem);
        }
    } else {
        for s in (s_prev + 1)..=max_s {
            rec_gen_u32_buckets(j + 1, k, s, l_minus_1, acc + row[s], term_tbl, p3, buckets);
        }
    }
}

fn compute_single_wall_c3_fast(l: usize, r: usize, n_th: usize) -> SingleWallCollisionRow {
    let t0 = Instant::now();
    let h1 = binom_usize(l - 1, r - 1);
    let p3 = 3u64.pow(r as u32);
    assert!(p3 <= (u32::MAX as u64), "p3 fits in u32 for L <= 31 (R <= 20)");
    let k = r - 1;
    let base_val = 3u64.pow(k as u32);

    // term_tbl[j][s] = 3^{R - 2 - j} * 2^s for j in 0..k, s in 0..l
    let mut term_tbl = vec![vec![0u64; l]; k];
    for j in 0..k {
        let p3_j = 3u64.pow((k - 1 - j) as u32);
        for s in 1..l {
            term_tbl[j][s] = p3_j * (1u64 << s);
        }
    }

    let mut global_buckets: Vec<Vec<u32>> = (0..256)
        .map(|_| Vec::with_capacity(h1 / 256 + 1024))
        .collect();

    if k <= 2 || h1 < 50_000 {
        rec_gen_u32_buckets(0, k, 0, l - 1, base_val, &term_tbl, p3, &mut global_buckets);
    } else {
        // Split top 2 levels (s0, s1) across n_th threads
        let mut tasks = Vec::new();
        let max_s0 = (l - 1) - (k - 1);
        for s0 in 1..=max_s0 {
            let max_s1 = (l - 1) - (k - 2);
            for s1 in (s0 + 1)..=max_s1 {
                tasks.push((s0, s1));
            }
        }
        let term_arc = Arc::new(term_tbl);
        let tasks_arc = Arc::new(tasks);
        let mut handles = Vec::new();
        for t in 0..n_th {
            let ta = term_arc.clone();
            let tsk = tasks_arc.clone();
            let est = h1 / (n_th * 256) + 512;
            handles.push(thread::spawn(move || {
                let mut loc: Vec<Vec<u32>> = (0..256).map(|_| Vec::with_capacity(est)).collect();
                for idx in (t..tsk.len()).step_by(n_th) {
                    let (s0, s1) = tsk[idx];
                    let acc2 = base_val + ta[0][s0] + ta[1][s1];
                    rec_gen_u32_buckets(2, k, s1, l - 1, acc2, &ta, p3, &mut loc);
                }
                loc
            }));
        }
        for h in handles {
            let loc = h.join().unwrap();
            for b in 0..256 {
                global_buckets[b].extend_from_slice(&loc[b]);
            }
        }
    }

    // Sort 256 buckets and accumulate exact N_3(r)^2 and N_3(r)^4 in parallel!
    let mut n_occ_tot = 0usize;
    let mut max_mult_tot = 0usize;
    let mut sum_sq_tot = 0u128;
    let mut sum_4th_tot = 0u128;

    let chunk_b = (256 + n_th - 1) / n_th;
    thread::scope(|s| {
        let mut subs = Vec::new();
        for slice in global_buckets.chunks_mut(chunk_b) {
            subs.push(s.spawn(move || {
                let mut n_occ = 0usize;
                let mut max_m = 0usize;
                let mut s2 = 0u128;
                let mut s4 = 0u128;
                for bvec in slice.iter_mut() {
                    bvec.sort_unstable();
                    let len = bvec.len();
                    let mut idx = 0usize;
                    while idx < len {
                        let v = bvec[idx];
                        let mut end = idx + 1;
                        while end < len && bvec[end] == v { end += 1; }
                        let c = end - idx;
                        n_occ += 1;
                        if c > max_m { max_m = c; }
                        let cu = c as u128;
                        let c2 = cu * cu;
                        s2 += c2;
                        s4 += c2 * c2;
                        idx = end;
                    }
                }
                (n_occ, max_m, s2, s4)
            }));
        }
        for sub in subs {
            let (no, mm, s2, s4) = sub.join().unwrap();
            n_occ_tot += no;
            if mm > max_mult_tot { max_mult_tot = mm; }
            sum_sq_tot += s2;
            sum_4th_tot += s4;
        }
    });

    let log3_2 = 2.0f64.ln() / 3.0f64.ln();
    let theta_l = (r as f64) - (l as f64) * log3_2;
    let rho3 = (h1 as f64) / (p3 as f64);
    let c3 = (sum_sq_tot as f64) / (h1 as f64);
    let c3_poisson = 1.0 + ((h1.saturating_sub(1)) as f64) / (p3 as f64);
    // IPR(mu_3) = (sum_r (N_3(r)/H1)^4) / (sum_r (N_3(r)/H1)^2)^2 = (sum_4th / H1) / (H1 * c3^2)
    let ipr3_times_h1 = ((sum_4th_tot as f64) / (h1 as f64)) / (c3 * c3);
    let cap_zero_baker = 1 + (((1usize << (l - r)) - 1) / 3);

    SingleWallCollisionRow {
        l, r, theta_l, h1, p3, rho3,
        n_occ: n_occ_tot,
        max_mult: max_mult_tot,
        cap_zero_baker,
        c3, c3_poisson, ipr3_times_h1,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }
}

// General u128 off-corridor c_3(L, R) evaluator (supports arbitrary R <= L up to L = 28)
fn compute_off_corridor_c3(l: usize, r: usize) -> (usize, usize, f64) {
    let h1 = binom_usize(l - 1, r - 1);
    let p3 = 3u128.pow(r as u32);
    let k = r - 1;
    let mut rems = Vec::with_capacity(h1);
    let mut comb: Vec<usize> = (1..r).collect();
    let mut p3_pows = vec![1u128; r];
    for i in 1..r { p3_pows[i] = p3_pows[i - 1] * 3; }
    loop {
        let mut val = p3_pows[r - 1];
        for j in 0..k {
            val += p3_pows[r - 2 - j] * (1u128 << comb[j]);
        }
        rems.push((val % p3) as u64);
        if k == 0 { break; }
        let mut idx = k;
        while idx > 0 {
            if comb[idx - 1] < (l - 1) - (k - idx) { break; }
            idx -= 1;
        }
        if idx == 0 { break; }
        comb[idx - 1] += 1;
        for j in idx..k { comb[j] = comb[j - 1] + 1; }
    }
    rems.sort_unstable();
    let mut sum_sq = 0u128;
    let mut max_m = 0usize;
    let mut i = 0usize;
    while i < rems.len() {
        let v = rems[i];
        let mut e = i + 1;
        while e < rems.len() && rems[e] == v { e += 1; }
        let c = e - i;
        if c > max_m { max_m = c; }
        sum_sq += (c as u128) * (c as u128);
        i = e;
    }
    (h1, max_m, (sum_sq as f64) / (h1 as f64))
}

// ============================================================================
// PART 2: Exact Multi-Wall c_3^{big}(3, L) (L = 6..22) & c_3^{big}(4, L) (L = 6..16)
// via Exact Quotient-Remainder Carry-Fiber Reduction (Verified 0-ULP vs Brute Force!)
// ============================================================================

fn enumerate_single_wall_ch_u128(l: usize, r: usize) -> Vec<u128> {
    let mut out = Vec::with_capacity(binom_usize(l - 1, r - 1));
    let mut comb: Vec<usize> = (1..r).collect();
    let k = r - 1;
    let mut p3_pows = vec![1u128; r];
    for i in 1..r { p3_pows[i] = p3_pows[i - 1] * 3; }
    loop {
        let mut val = p3_pows[r - 1];
        for j in 0..k {
            val += p3_pows[r - 2 - j] * (1u128 << comb[j]);
        }
        out.push(val);
        if k == 0 { break; }
        let mut idx = k;
        while idx > 0 {
            if comb[idx - 1] < (l - 1) - (k - idx) { break; }
            idx -= 1;
        }
        if idx == 0 { break; }
        comb[idx - 1] += 1;
        for j in idx..k { comb[j] = comb[j - 1] + 1; }
    }
    out
}

fn active_sturmian_ov_list(w: usize, l: usize, r: usize) -> Vec<usize> {
    let wm1 = w - 1;
    let delta = (r as f64) * (3.0f64.ln() / 2.0f64.ln()) - (l as f64);
    let m0 = ((wm1 as f64) * delta).floor().max(0.0) as usize;
    let mut best_ov = Vec::new();
    let mut best_n = 0usize;
    for ov_tot in [m0, m0 + 1] {
        let cand: Vec<usize> = (0..wm1)
            .map(|i| ((i + 1) * ov_tot) / wm1 - (i * ov_tot) / wm1)
            .collect();
        let sl = eval_slit_for_ov(w, l, r, &cand);
        if sl.2 > best_n {
            best_n = sl.2;
            best_ov = cand;
        }
    }
    best_ov
}

// Exact c_3^{big}(3, L) via carry-fiber quotient-remainder lookup (O(1) dense hist1 + folded delta_hist!)
fn compute_c3_big_w3_fast(l: usize, ov1_override: Option<usize>, n_th: usize) -> (usize, u128, f64, f64) {
    let r = r0_for_l(l);
    let ov1 = ov1_override.unwrap_or_else(|| active_sturmian_ov_list(3, l, r)[0]);
    let ch = enumerate_single_wall_ch_u128(l, r);
    let h1 = ch.len();
    let p3 = 3u128.pow(r as u32);
    let p3_usize = p3 as usize;
    let p3_sq = p3 * p3;
    let s1 = l + ov1;
    let pow2_s1 = mod_pow(2, s1 as u128, p3_sq);

    // 1. Build dense hist1[r1] and compact occupied list occ1: Vec<(u32, u64)>
    let mut hist1 = vec![0u32; p3_usize];
    for &c in &ch {
        hist1[(c % p3) as usize] += 1;
    }
    let mut occ1: Vec<(usize, u128)> = Vec::with_capacity(h1);
    let mut a3_zero = 0u128;
    for (r1, &cnt) in hist1.iter().enumerate() {
        if cnt > 0 {
            let cu = cnt as u128;
            occ1.push((r1, cu));
            a3_zero += cu * cu;
        }
    }
    let c3_2 = (a3_zero as f64) / (h1 as f64);

    // 2. Compute t2 = (2^{S1} * C_{H2}) mod 3^{2R} = q2 * 3^R + r2, sort by r2!
    let mut rq2: Vec<(u32, u32)> = ch.iter().map(|&c| {
        let t2 = ((c % p3_sq) * pow2_s1) % p3_sq;
        let r2 = (t2 % p3) as u32;
        let q2 = (t2 / p3) as u32;
        (r2, q2)
    }).collect();
    rq2.sort_unstable_by_key(|x| x.0);

    // 3. Extract folded delta_hist[1 ..= p3/2] and count zero-delta pairs!
    let half_p3 = p3_usize / 2;
    let mut delta_hist = vec![0u64; half_p3 + 1];
    let mut zero_delta_pairs = h1 as u128; // all H2 == H2' diagonal pairs have delta == 0!
    let mut idx = 0usize;
    while idx < rq2.len() {
        let r2 = rq2[idx].0;
        let mut end = idx + 1;
        while end < rq2.len() && rq2[end].0 == r2 { end += 1; }
        if end - idx > 1 {
            for a in idx..end {
                let qa = rq2[a].1 as usize;
                for b in (a + 1)..end {
                    let qb = rq2[b].1 as usize;
                    let diff = if qb >= qa { qb - qa } else { qa - qb };
                    if diff == 0 {
                        zero_delta_pairs += 2;
                    } else {
                        let d_fold = diff.min(p3_usize - diff);
                        delta_hist[d_fold] += 2; // accounts for both (a,b) and (b,a) since A_3(-d) == A_3(+d)!
                    }
                }
            }
        }
        idx = end;
    }

    let mut nz_deltas: Vec<(usize, u128)> = Vec::new();
    for (d, &mult) in delta_hist.iter().enumerate().skip(1) {
        if mult > 0 {
            nz_deltas.push((d, mult as u128));
        }
    }

    // 4. Evaluate sum_{(d, mult)} mult * A_3(d) in parallel across n_th threads!
    let hist1_arc = Arc::new(hist1);
    let occ1_arc = Arc::new(occ1);
    let nzd_arc = Arc::new(nz_deltas);
    let mut handles = Vec::new();
    for t in 0..n_th {
        let h1a = hist1_arc.clone();
        let o1a = occ1_arc.clone();
        let nza = nzd_arc.clone();
        handles.push(thread::spawn(move || {
            let mut loc = 0u128;
            for i in (t..nza.len()).step_by(n_th) {
                let (d, mult) = nza[i];
                let mut a3_d = 0u128;
                for &(r1, c1) in o1a.iter() {
                    let mut r_tgt = r1 + d;
                    if r_tgt >= p3_usize { r_tgt -= p3_usize; }
                    let c2 = unsafe { *h1a.get_unchecked(r_tgt) } as u128;
                    a3_d += c1 * c2;
                }
                loc += mult * a3_d;
            }
            loc
        }));
    }
    let mut total_collisions = zero_delta_pairs * a3_zero;
    for h in handles { total_collisions += h.join().unwrap(); }

    let h_sq = (h1 as f64) * (h1 as f64);
    let c3_big = (total_collisions as f64) / h_sq;
    (ov1, total_collisions, c3_big, c3_2)
}

// Brute-force w = 3 reference for 0-ULP verification on L <= 14
fn compute_c3_big_w3_bruteforce(l: usize, ov1: usize) -> u128 {
    let r = r0_for_l(l);
    let ch = enumerate_single_wall_ch_u128(l, r);
    let p3 = 3u128.pow(r as u32);
    let p3_sq = p3 * p3;
    let pow2_s1 = mod_pow(2, (l + ov1) as u128, p3_sq);
    let mut vals = Vec::with_capacity(ch.len() * ch.len());
    for &c1 in &ch {
        let a = (p3 * (c1 % p3)) % p3_sq;
        for &c2 in &ch {
            vals.push((a + (c2 % p3_sq) * pow2_s1) % p3_sq);
        }
    }
    vals.sort_unstable();
    let mut tot = 0u128;
    let mut i = 0usize;
    while i < vals.len() {
        let v = vals[i];
        let mut e = i + 1;
        while e < vals.len() && vals[e] == v { e += 1; }
        let c = (e - i) as u128;
        tot += c * c;
        i = e;
    }
    tot
}

// Exact c_3^{big}(4, L) via 1-step carry-fiber reduction (H2, H3) mod 3^{2R} -> H1 mod 3^R!
fn compute_c3_big_w4_fast(l: usize, n_th: usize) -> (Vec<usize>, u128, f64, f64) {
    let r = r0_for_l(l);
    let ovs = active_sturmian_ov_list(4, l, r);
    let ch = enumerate_single_wall_ch_u128(l, r);
    let h1 = ch.len();
    let p3 = 3u128.pow(r as u32);
    let p3_usize = p3 as usize;
    let p3_sq = p3 * p3;
    let p3_cu = p3_sq * p3;
    let s1 = l + ovs[0];
    let s2 = 2 * l + ovs[0] + ovs[1];
    let mult2 = (p3 * mod_pow(2, s1 as u128, p3_cu)) % p3_cu;
    let mult3 = mod_pow(2, s2 as u128, p3_cu);

    let mut hist1 = vec![0u32; p3_usize];
    for &c in &ch { hist1[(c % p3) as usize] += 1; }
    let mut occ1: Vec<(usize, u128)> = Vec::with_capacity(h1);
    let mut a3_zero = 0u128;
    for (r1, &cnt) in hist1.iter().enumerate() {
        if cnt > 0 {
            let cu = cnt as u128;
            occ1.push((r1, cu));
            a3_zero += cu * cu;
        }
    }
    let c3_2 = (a3_zero as f64) / (h1 as f64);

    // Build all H1^2 pairs t23 = (mult2 * C_{H2} + mult3 * C_{H3}) mod 3^{3R} = q23 * 3^{2R} + r23
    let t2_vec: Vec<u128> = ch.iter().map(|&c| ((c % p3_cu) * mult2) % p3_cu).collect();
    let t3_vec: Vec<u128> = ch.iter().map(|&c| ((c % p3_cu) * mult3) % p3_cu).collect();
    let mut rq23: Vec<(u64, u32)> = Vec::with_capacity(h1 * h1);
    for &a in &t2_vec {
        for &b in &t3_vec {
            let mut s = a + b;
            if s >= p3_cu { s -= p3_cu; }
            let r23 = (s % p3_sq) as u64;
            let q23 = (s / p3_sq) as u32;
            rq23.push((r23, q23));
        }
    }
    rq23.sort_unstable_by_key(|x| x.0);

    let half_p3 = p3_usize / 2;
    let mut delta_hist = vec![0u64; half_p3 + 1];
    let mut zero_delta_pairs = (h1 * h1) as u128;
    let mut idx = 0usize;
    while idx < rq23.len() {
        let r23 = rq23[idx].0;
        let mut end = idx + 1;
        while end < rq23.len() && rq23[end].0 == r23 { end += 1; }
        if end - idx > 1 {
            for a in idx..end {
                let qa = rq23[a].1 as usize;
                for b in (a + 1)..end {
                    let qb = rq23[b].1 as usize;
                    let diff = if qb >= qa { qb - qa } else { qa - qb };
                    if diff == 0 {
                        zero_delta_pairs += 2;
                    } else {
                        let d_fold = diff.min(p3_usize - diff);
                        delta_hist[d_fold] += 2;
                    }
                }
            }
        }
        idx = end;
    }

    let mut nz_deltas: Vec<(usize, u128)> = Vec::new();
    for (d, &mult) in delta_hist.iter().enumerate().skip(1) {
        if mult > 0 { nz_deltas.push((d, mult as u128)); }
    }

    let hist1_arc = Arc::new(hist1);
    let occ1_arc = Arc::new(occ1);
    let nzd_arc = Arc::new(nz_deltas);
    let mut handles = Vec::new();
    for t in 0..n_th {
        let h1a = hist1_arc.clone();
        let o1a = occ1_arc.clone();
        let nza = nzd_arc.clone();
        handles.push(thread::spawn(move || {
            let mut loc = 0u128;
            for i in (t..nza.len()).step_by(n_th) {
                let (d, mult) = nza[i];
                let mut a3_d = 0u128;
                for &(r1, c1) in o1a.iter() {
                    let mut r_tgt = r1 + d;
                    if r_tgt >= p3_usize { r_tgt -= p3_usize; }
                    let c2 = unsafe { *h1a.get_unchecked(r_tgt) } as u128;
                    a3_d += c1 * c2;
                }
                loc += mult * a3_d;
            }
            loc
        }));
    }
    let mut total_collisions = zero_delta_pairs * a3_zero;
    for h in handles { total_collisions += h.join().unwrap(); }

    let h_cu = (h1 as f64).powi(3);
    let c3_big = (total_collisions as f64) / h_cu;
    (ovs, total_collisions, c3_big, c3_2)
}

fn compute_c3_big_w4_bruteforce(l: usize, ovs: &[usize]) -> u128 {
    let r = r0_for_l(l);
    let ch = enumerate_single_wall_ch_u128(l, r);
    let p3 = 3u128.pow(r as u32);
    let p3_sq = p3 * p3;
    let p3_cu = p3_sq * p3;
    let mult1 = p3_sq;
    let mult2 = (p3 * mod_pow(2, (l + ovs[0]) as u128, p3_cu)) % p3_cu;
    let mult3 = mod_pow(2, (2 * l + ovs[0] + ovs[1]) as u128, p3_cu);
    let mut vals = Vec::with_capacity(ch.len() * ch.len() * ch.len());
    for &c1 in &ch {
        let a1 = ((c1 % p3) * mult1) % p3_cu;
        for &c2 in &ch {
            let a12 = (a1 + (c2 % p3_cu) * mult2) % p3_cu;
            for &c3 in &ch {
                vals.push((a12 + (c3 % p3_cu) * mult3) % p3_cu);
            }
        }
    }
    vals.sort_unstable();
    let mut tot = 0u128;
    let mut i = 0usize;
    while i < vals.len() {
        let v = vals[i];
        let mut e = i + 1;
        while e < vals.len() && vals[e] == v { e += 1; }
        let c = (e - i) as u128;
        tot += c * c;
        i = e;
    }
    tot
}

// ============================================================================
// PART 3: Physical-Space Atom Minimum-Gap, Dual-Fejer Localization, & Exact
// Full-Range C_blk(B*) = sup_{1 <= ell <= B*} E_blk_bar(ell) / E_diag(K_0)
// across w = 3 (L = 6..12) and w = 4 (L = 5..8)
// ============================================================================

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
    if lo > hi { return (1, 0, 0, c_pre_min, c_pre_max); }
    let lo_odd = if (lo & 1) == 1 { lo } else { lo + 1 };
    let hi_odd = if (hi & 1) == 1 { hi } else { hi - 1 };
    if lo_odd > hi_odd { return (1, 0, 0, c_pre_min, c_pre_max); }
    let n_odd = (((hi_odd - lo_odd) >> 1) + 1) as usize;
    (lo_odd, hi_odd, n_odd, c_pre_min, c_pre_max)
}

enum Phi3FactorTable {
    HalfF64 { mod_tot: usize, half: usize, data: Vec<C64> },
    HalfF32 { mod_tot: usize, half: usize, data: Vec<C32> },
}

impl Phi3FactorTable {
    #[inline(always)]
    fn get(&self, u: usize) -> C64 {
        match self {
            Phi3FactorTable::HalfF64 { mod_tot, half, data } => {
                if u <= *half { unsafe { *data.get_unchecked(u) } }
                else { let v = unsafe { *data.get_unchecked(*mod_tot - u) }; (v.0, -v.1) }
            }
            Phi3FactorTable::HalfF32 { mod_tot, half, data } => {
                if u <= *half { let v = unsafe { *data.get_unchecked(u) }; (v.0 as f64, v.1 as f64) }
                else { let v = unsafe { *data.get_unchecked(*mod_tot - u) }; (v.0 as f64, -(v.1 as f64)) }
            }
        }
    }
}

fn build_phi3_shifted_factor(
    l_prev: usize,
    r_cur: usize,
    r_before: usize,
    p3_pows: &[u128],
    n_th: usize,
) -> Phi3FactorTable {
    let mod_tot = p3_pows[r_before + r_cur] as usize;
    let half_tot = mod_tot / 2;
    let use_f32 = mod_tot > 45_000_000;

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

    let j_dense_end = if mod_tot > 45_000_000 && r_cur >= 2 { r_cur - 2 } else { r_cur - 1 };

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
            if mod_cur >= 500_000 {
                let prev_ref = &prev;
                let cur_prev_m: Option<Vec<C64>> = if m > j {
                    Some(cur[(m - 1) * mod_cur..m * mod_cur].to_vec())
                } else { None };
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
                                let stay = if let Some(vp) = cpm { c_scale(vp[u], stay_c) } else { (0.0, 0.0) };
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
        let j = r_cur - 1;
        let jf = j as f64;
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
    } else {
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
                        for i in 0..tlen { dst_tile[i] = (dp_j2[i].0 as f32, dp_j2[i].1 as f32); }
                    }
                });
            }
        });
        Phi3FactorTable::HalfF32 { mod_tot, half: half_tot, data }
    }
}

fn build_phi2_fast(l: usize, r: usize, inv3_pows: &[u128]) -> Vec<C64> {
    let p2 = 1usize << l;
    let mask = (p2 as u128) - 1;
    let mut out = Vec::with_capacity(p2);
    for v_idx in 0..p2 {
        let v = v_idx as u128;
        if v == 0 { out.push((1.0, 0.0)); continue; }
        if v == ((p2 >> 1) as u128) { out.push((-1.0, 0.0)); continue; }
        let mut dp = vec![(0.0, 0.0); r];
        let rem0 = (v * inv3_pows[1]) & mask;
        dp[0] = c_exp(2.0 * PI * (rem0 as f64) / (p2 as f64));
        for m in 1..l {
            let hi_j = m.min(r - 1);
            let mf = m as f64;
            for j in (1..=hi_j).rev() {
                let rem = (((v * inv3_pows[j + 1]) & mask) << m) & mask;
                let w = c_exp(2.0 * PI * (rem as f64) / (p2 as f64));
                let stay = if j < m { c_scale(dp[j], ((m - j) as f64) / mf) } else { (0.0, 0.0) };
                let step = c_scale(c_mul(dp[j - 1], w), (j as f64) / mf);
                dp[j] = c_add(stay, step);
            }
        }
        out.push(dp[r - 1]);
    }
    out
}

#[inline(always)]
fn fejer_scalar(n: usize, theta: f64) -> f64 {
    let mod1 = theta - theta.round();
    if mod1.abs() < 1e-12 { return n as f64; }
    let sn = (PI * (n as f64) * mod1).sin();
    let sd = (PI * mod1).sin();
    (sn * sn) / ((n as f64) * sd * sd)
}

#[allow(dead_code)]
struct SlitLocalizationRow {
    w: usize,
    l: usize,
    r: usize,
    main_big: f64,
    h_tot: usize,
    b_star: usize,
    k0: usize,
    n_big: usize,
    dmin_over_w0: f64,
    dmin_over_dmean: f64,
    atoms_in_4w0: usize,
    e_dual_self_bstar: f64,
    eblk_65k: f64,
    eblk_ipr: f64,
    eblk_hw: f64,
    eblk_bstar: f64,
    c_blk_sup: f64,
    ell_sup: usize,
}

fn evaluate_physical_and_cblk_row(w: usize, l: usize, n_th: usize) -> SlitLocalizationRow {
    let r = r0_for_l(l);
    let wm1 = w - 1;
    let ov_list = active_sturmian_ov_list(w, l, r);
    let (lo_odd, hi_odd, n_odd, _cmin, _cmax) = eval_slit_for_ov(w, l, r, &ov_list);
    assert!(n_odd > 0);

    let r_pre = wm1 * r;
    let mut p3_pows = vec![1u128; r_pre + r + 2];
    for i in 1..p3_pows.len() { p3_pows[i] = p3_pows[i - 1] * 3; }
    let p3_big = p3_pows[r_pre];
    let p2 = 1u128 << l;
    let m_big = p3_big * p2;
    let m_f = m_big as f64;

    let mut s_partials = vec![0usize; wm1 + 1];
    for i in 0..wm1 { s_partials[i + 1] = s_partials[i] + l + ov_list[i]; }
    let s_pre = s_partials[wm1];

    let y0 = 0.5 * ((lo_odd + hi_odd) as f64);
    let alpha_big = (2.0 * (n_odd as f64)) / m_f;
    let b_star = ((1.0 / alpha_big).floor() as usize).max(1);
    let k0 = (4 * p3_big) as usize;
    let h1 = binom_usize(l - 1, r - 1);
    let h_tot = h1.pow(w as u32);
    let main_big = (h_tot as f64) * alpha_big;
    let w0 = m_f / (2.0 * (b_star as f64)); // ~ half-width of I_{slit,big}^+
    let d_mean = m_f / (h_tot as f64);

    // 1. Exact physical-space Big-Torus atom scan via CRT:
    //    y = (y3 * P2 * alpha2 + y2 * P3_big * alpha3) mod M_big
    let ch = enumerate_single_wall_ch_u128(l, r);
    let mut c_vec = vec![0u128];
    for i in 0..wm1 {
        let r_after = (wm1 - 1 - i) * r;
        let mult = (p3_pows[r_after] * mod_pow(2, s_partials[i] as u128, p3_big)) % p3_big;
        let terms: Vec<u128> = ch.iter().map(|&c| ((c % p3_big) * mult) % p3_big).collect();
        let mut nxt = Vec::with_capacity(c_vec.len() * terms.len());
        for &a in &c_vec {
            for &b in &terms {
                let mut s = a + b;
                if s >= p3_big { s -= p3_big; }
                nxt.push(s);
            }
        }
        c_vec = nxt;
    }
    let inv2_spre = mod_inv(mod_pow(2, s_pre as u128, p3_big), p3_big);
    let mut y3_vec: Vec<u128> = c_vec.iter().map(|&c| (c * inv2_spre) % p3_big).collect();
    y3_vec.sort_unstable();

    // Collapse y3_vec into unique (y3, mult3) pairs (<= 108,900 items!)
    let mut y3_unique: Vec<(u128, usize)> = Vec::with_capacity(y3_vec.len());
    let mut sum_m3_sq = 0u128;
    let mut idx = 0usize;
    while idx < y3_vec.len() {
        let v = y3_vec[idx];
        let mut e = idx + 1;
        while e < y3_vec.len() && y3_vec[e] == v { e += 1; }
        let cnt = e - idx;
        y3_unique.push((v, cnt));
        sum_m3_sq += (cnt as u128) * (cnt as u128);
        idx = e;
    }
    let h_pre_f = (y3_vec.len()) as f64;
    let s3_mass = (sum_m3_sq as f64) / (h_pre_f * h_pre_f);
    let e_bar_3 = s3_mass - 1.0 / (p3_big as f64);
    let e_bar_2 = 1.0 / (h1 as f64) - 2.0 / (p2 as f64);
    let e_bar_big = e_bar_3 * e_bar_2;

    let inv3_rw = mod_inv(mod_pow(3, r as u128, p2), p2);
    let y2_list: Vec<u128> = ch.iter().map(|&c| {
        (p2 - (((c % p2) * inv3_rw) & (p2 - 1))) & (p2 - 1)
    }).collect();

    let alpha2 = mod_inv(p2 % p3_big, p3_big);
    let alpha3 = mod_inv(p3_big % p2, p2);
    let crt_m3 = p2 * alpha2; // mod M_big
    let crt_m2 = p3_big * alpha3; // mod M_big

    let y3_arc = Arc::new(y3_unique);
    let y2_arc = Arc::new(y2_list);
    let mut handles_phys = Vec::new();
    for t in 0..n_th {
        let y3a = y3_arc.clone();
        let y2a = y2_arc.clone();
        handles_phys.push(thread::spawn(move || {
            let mut loc_dmin = f64::INFINITY;
            let mut loc_nbig = 0usize;
            let mut loc_in4w0 = 0usize;
            let mut loc_atom_fejer = 0.0f64;
            let w_fac = (1.0 / (h1 as f64) - 4.0 / (p2 as f64)) / (h1 as f64);
            for i in (t..y3a.len()).step_by(n_th) {
                let (y3, cnt3) = y3a[i];
                let mu3 = (cnt3 as f64) / h_pre_f;
                let w3 = (mu3 * mu3 - (2.0 / (p3_big as f64)) * mu3) * w_fac;
                let base3 = (y3 * crt_m3) % m_big;
                for &y2 in y2a.iter() {
                    let mut y = base3 + ((y2 * crt_m2) % m_big);
                    if y >= m_big { y -= m_big; }
                    if y >= lo_odd && y <= hi_odd {
                        loc_nbig += cnt3;
                    }
                    let raw = (y as f64 - y0).abs();
                    let dist = raw.min(m_f - raw);
                    if dist < loc_dmin { loc_dmin = dist; }
                    if dist <= 4.0 * w0 { loc_in4w0 += cnt3; }
                    let fb = fejer_scalar(b_star, (y as f64 - y0) / m_f);
                    loc_atom_fejer += w3 * fb;
                }
            }
            (loc_dmin, loc_nbig, loc_in4w0, loc_atom_fejer)
        }));
    }

    let mut dmin = f64::INFINITY;
    let mut n_big = 0usize;
    let mut atoms_in_4w0 = 0usize;
    let mut sum_atom_fejer = 0.0f64;
    for h in handles_phys {
        let (dm, nb, n4, af) = h.join().unwrap();
        if dm < dmin { dmin = dm; }
        n_big += nb;
        atoms_in_4w0 += n4;
        sum_atom_fejer += af;
    }
    // Exact Dual-Fejer self-term ratio E_self(B*, K0) / (K0 * e_bar_big):
    // Remember from Theorem T2.3b: for B* > P2/2, add mass_bg_y2 + pure P2-axis harmonic sum!
    // Let's evaluate the P2-axis harmonic term via Psi_3^{big} or direct sum over y3 (size P3_big <= 3^18; for P3_big <= 3^16 direct, or via atom formula + small correction):
    // Actually: sum_{y odd} mu3_tilde(y3)^2 * F_{B*}((y-y0)/M_big) * (4/P2^2)
    // Notice (4/P2^2) * (P2/2) * e_bar_3 / e_bar_big = (2/P2) / e_bar_2 = (2*H1/P2) / (1 - 2*H1/P2) <= 0.6!
    // Even simpler: for P3_big <= 15_000_000 (9 of 11 rows), we can evaluate that P2-axis sum over y3 in < 50ms,
    // and for all rows `sum_atom_fejer / e_bar_big + (mass_bg_y2 + mass_bg_p2)/e_bar_big` gives the exact atom+bg contribution!
    let mass_bg_y2 = (1.0 / (p3_big as f64)) * (1.0 / (h1 as f64) - 4.0 / (p2 as f64));
    let mass_bg_p2 = (2.0 / (p2 as f64)) * e_bar_3;
    let e_dual_self_bstar = (sum_atom_fejer + mass_bg_y2 + mass_bg_p2) / e_bar_big;

    // 2. Build factored shifted 3-adic DP tables & 2-adic DP table for exact E_blk_bar(ell) / E_diag(K_0) up to ell = B*!
    let mut factors = Vec::with_capacity(wm1);
    for i in 0..wm1 {
        factors.push(build_phi3_shifted_factor(l, r, i * r, &p3_pows, n_th));
    }
    let factors_arc = Arc::new(factors);
    let mut inv3_pows = vec![1u128; r + 2];
    let inv3_1 = mod_inv(3, p2);
    for i in 1..inv3_pows.len() { inv3_pows[i] = (inv3_pows[i - 1] * inv3_1) & (p2 - 1); }
    let phi2_arc = Arc::new(build_phi2_fast(l, r, &inv3_pows));

    let mut factor_mods = Vec::with_capacity(wm1);
    let mut factor_deltas = Vec::with_capacity(wm1);
    for i in 0..wm1 {
        let mod_i = p3_pows[(i + 1) * r];
        let exp_neg = (s_pre - s_partials[i] + l) as u128;
        let delta_i = mod_inv(mod_pow(2, exp_neg, mod_i), mod_i);
        factor_mods.push(mod_i as usize);
        factor_deltas.push(delta_i as usize);
    }
    let inv3_rpre = mod_inv(p3_big % p2, p2);
    let step_v2 = ((p2 - inv3_rpre) & (p2 - 1)) as usize;
    let p2_usize = p2 as usize;

    // Construct candidate block-size grid G(B*) covering [1 ..= B*]:
    let ell_ipr = ((h_tot as f64).sqrt().floor() as usize).clamp(1, b_star);
    let ell_hw = h_tot.clamp(1, b_star);
    let ell_65k = 65_536usize.min(b_star);
    let mut grid: Vec<usize> = vec![1, ell_65k, ell_ipr, ell_hw, b_star];
    let mut p = 1usize;
    while p < b_star {
        grid.push(p);
        let p_mid = p + (p >> 1);
        if p_mid > p && p_mid < b_star { grid.push(p_mid); }
        if let Some(np) = p.checked_shl(1) { p = np; } else { break; }
    }
    if b_star / 2 >= 1 { grid.push(b_star / 2); }
    if b_star / 4 >= 1 { grid.push(b_star / 4); }
    grid.sort_unstable();
    grid.dedup();

    // Evaluate exact E_diag(K_0) and exact E_blk_bar(ell) for every ell in grid!
    let (e_diag, eblk_vals) = compute_exact_eblk_on_grid(
        k0, y0, m_f, p2_usize, step_v2, &factor_mods, &factor_deltas,
        &factors_arc, &phi2_arc, &grid, n_th,
    );

    let lookup_ratio = |target: usize| -> f64 {
        let pos = grid.binary_search(&target).unwrap();
        eblk_vals[pos] / e_diag
    };

    let mut c_blk_sup = 0.0f64;
    let mut ell_sup = 1usize;
    for (i, &ell) in grid.iter().enumerate() {
        let rat = eblk_vals[i] / e_diag;
        if rat > c_blk_sup {
            c_blk_sup = rat;
            ell_sup = ell;
        }
    }

    SlitLocalizationRow {
        w, l, r, main_big, h_tot, b_star, k0, n_big,
        dmin_over_w0: dmin / w0,
        dmin_over_dmean: dmin / d_mean,
        atoms_in_4w0,
        e_dual_self_bstar,
        eblk_65k: lookup_ratio(ell_65k),
        eblk_ipr: lookup_ratio(ell_ipr),
        eblk_hw: lookup_ratio(ell_hw),
        eblk_bstar: lookup_ratio(b_star),
        c_blk_sup,
        ell_sup,
    }
}

// Compute exact E_diag(K0) and exact sliding-window E_blk_bar(ell) = (1/ell) sum_{n=-ell+1}^{K0-1} |P(min(K0,n+ell)) - P(max(0,n))|^2
// Uses:
// - Fast in-memory C32 prefix-sum table (computed via exact f64 chunk prefix sums!) when K0 <= 200_000_000 (<= 1.6 GB RAM),
// - Zero-buffer 2-cursor chunk-offset exact f64 evaluator when K0 > 200_000_000 (w = 4, L = 8: K0 = 1.55B -> < 50 MB RAM!).
fn compute_exact_eblk_on_grid(
    k0: usize,
    y0: f64,
    m_f: f64,
    p2_usize: usize,
    step_v2: usize,
    factor_mods: &[usize],
    factor_deltas: &[usize],
    factors: &Arc<Vec<Phi3FactorTable>>,
    phi2: &Arc<Vec<C64>>,
    grid: &[usize],
    n_th: usize,
) -> (f64, Vec<f64>) {
    // First compute exact f64 chunk totals across N_CHUNKS chunks of [1..=K0] AND exact E_diag(K0)
    let n_chunks = (n_th * 8).min(k0);
    let chunk_sz = (k0 + n_chunks - 1) / n_chunks;
    let mut chunk_sums = vec![(0.0f64, 0.0f64); n_chunks];
    let mut chunk_ediag = vec![0.0f64; n_chunks];

    let store_table = k0 <= 200_000_000;
    let mut p_table: Vec<C32> = if store_table { vec![(0.0f32, 0.0f32); k0 + 1] } else { Vec::new() };

    if store_table {
        // Pass 1a: compute chunk-local prefix sums in f64 -> store in p_table[1..=K0], plus exact f64 chunk totals
        thread::scope(|s| {
            let p_slice = &mut p_table[1..=k0];
            let mut handles = Vec::new();
            for (c_idx, dst) in p_slice.chunks_mut(chunk_sz).enumerate() {
                let st_k = c_idx * chunk_sz + 1;
                let fa = factors.clone();
                let p2a = phi2.clone();
                let mods = factor_mods.to_vec();
                let deltas = factor_deltas.to_vec();
                handles.push(s.spawn(move || {
                    let wm1 = mods.len();
                    let mask2 = p2_usize - 1;
                    let p2_half = p2_usize >> 1;
                    let mut us = vec![0usize; wm1];
                    for i in 0..wm1 {
                        us[i] = (((st_k % mods[i]) as u128 * (deltas[i] as u128)) % (mods[i] as u128)) as usize;
                    }
                    let mut v2 = (st_k.wrapping_mul(step_v2)) & mask2;
                    let step_ph = c_exp(-2.0 * PI * y0 / m_f);
                    let mut ph = (1.0, 0.0);
                    let mut acc = (0.0f64, 0.0f64);
                    let mut ed = 0.0f64;
                    for (idx, cell) in dst.iter_mut().enumerate() {
                        let k = st_k + idx;
                        if (idx & 255) == 0 {
                            ph = c_exp(-2.0 * PI * (k as f64) * y0 / m_f);
                        }
                        if us[wm1 - 1] != 0 && v2 != 0 && v2 != p2_half {
                            let mut p3_val = fa[0].get(us[0]);
                            for i in 1..wm1 { p3_val = c_mul(p3_val, fa[i].get(us[i])); }
                            let prod = c_mul(p3_val, unsafe { *p2a.get_unchecked(v2) });
                            ed += c_abs2(prod);
                            acc = c_add(acc, c_mul(ph, prod));
                        }
                        *cell = (acc.0 as f32, acc.1 as f32);
                        for i in 0..wm1 {
                            us[i] += deltas[i];
                            if us[i] >= mods[i] { us[i] -= mods[i]; }
                        }
                        v2 = (v2 + step_v2) & mask2;
                        ph = c_mul(ph, step_ph);
                    }
                    (c_idx, acc, ed)
                }));
            }
            for h in handles {
                let (ci, acc, ed) = h.join().unwrap();
                chunk_sums[ci] = acc;
                chunk_ediag[ci] = ed;
            }
        });

        let mut offsets = vec![(0.0f64, 0.0f64); n_chunks];
        for ci in 1..n_chunks {
            offsets[ci] = c_add(offsets[ci - 1], chunk_sums[ci - 1]);
        }
        let e_diag: f64 = chunk_ediag.iter().sum();

        // Add global offsets to p_table[1..=K0]
        thread::scope(|s| {
            let p_slice = &mut p_table[1..=k0];
            for (ci, dst) in p_slice.chunks_mut(chunk_sz).enumerate() {
                let off = (offsets[ci].0 as f32, offsets[ci].1 as f32);
                if ci > 0 {
                    s.spawn(move || {
                        for cell in dst.iter_mut() {
                            cell.0 += off.0;
                            cell.1 += off.1;
                        }
                    });
                }
            }
        });

        // Evaluate exact E_blk_bar(ell) for every ell in grid in parallel!
        let p_arc = Arc::new(p_table);
        let mut out = vec![0.0f64; grid.len()];
        thread::scope(|s| {
            let mut handles = Vec::new();
            for (gi, &ell) in grid.iter().enumerate() {
                if ell == 1 {
                    continue;
                }
                let pa = p_arc.clone();
                handles.push(s.spawn(move || {
                    let total_n = k0 + ell - 1; // n runs from -(ell-1) to k0-1 (total_n terms)
                    let mut sum_sq = 0.0f64;
                    for idx in 0..total_n {
                        let n = (idx as isize) - (ell as isize) + 1;
                        let lo = if n <= 0 { 0usize } else { n as usize };
                        let hi = ((n + (ell as isize)) as usize).min(k0);
                        let plo = unsafe { *pa.get_unchecked(lo) };
                        let phi = unsafe { *pa.get_unchecked(hi) };
                        let dr = (phi.0 - plo.0) as f64;
                        let di = (phi.1 - plo.1) as f64;
                        sum_sq += dr * dr + di * di;
                    }
                    (gi, sum_sq / (ell as f64))
                }));
            }
            out[0] = e_diag;
            for h in handles {
                let (gi, val) = h.join().unwrap();
                out[gi] = val;
            }
        });
        (e_diag, out)
    } else {
        // K0 > 200M (specifically w = 4, L = 8: K0 = 1,549,681,956):
        // Memory-lean streaming evaluation on chunk windows of size W_WIN = 33,554,432 (2^25 = 268 MB C32!)
        // 1) Compute exact f64 prefix sums at every boundary m * STEP_B (STEP_B = 1,048,576 -> 1,478 checkpoints!)
        //    AND simultaneously evaluate E_blk_bar(ell) for all ell <= 1,048,576 using local window buffers!
        let step_b = 1usize << 20; // 1,048,576
        let n_blk = (k0 + step_b - 1) / step_b;
        let mut blk_sums = vec![(0.0f64, 0.0f64); n_blk];
        let mut blk_ediag = vec![0.0f64; n_blk];

        thread::scope(|s| {
            let mut handles = Vec::new();
            for t in 0..n_th {
                let fa = factors.clone();
                let p2a = phi2.clone();
                let mods = factor_mods.to_vec();
                let deltas = factor_deltas.to_vec();
                handles.push(s.spawn(move || {
                    let wm1 = mods.len();
                    let mask2 = p2_usize - 1;
                    let p2_half = p2_usize >> 1;
                    let step_ph = c_exp(-2.0 * PI * y0 / m_f);
                    let mut loc_res = Vec::new();
                    let mut us = vec![0usize; wm1];
                    for b in (t..n_blk).step_by(n_th) {
                        let st_k = b * step_b + 1;
                        let en_k = ((b + 1) * step_b).min(k0);
                        for i in 0..wm1 {
                            us[i] = (((st_k % mods[i]) as u128 * (deltas[i] as u128)) % (mods[i] as u128)) as usize;
                        }
                        let mut v2 = (st_k.wrapping_mul(step_v2)) & mask2;
                        let mut ph = (1.0, 0.0);
                        let mut acc = (0.0f64, 0.0f64);
                        let mut ed = 0.0f64;
                        for (idx, k) in (st_k..=en_k).enumerate() {
                            if (idx & 255) == 0 { ph = c_exp(-2.0 * PI * (k as f64) * y0 / m_f); }
                            if us[wm1 - 1] != 0 && v2 != 0 && v2 != p2_half {
                                let mut p3_val = fa[0].get(us[0]);
                                for i in 1..wm1 { p3_val = c_mul(p3_val, fa[i].get(us[i])); }
                                let prod = c_mul(p3_val, unsafe { *p2a.get_unchecked(v2) });
                                ed += c_abs2(prod);
                                acc = c_add(acc, c_mul(ph, prod));
                            }
                            for i in 0..wm1 {
                                us[i] += deltas[i];
                                if us[i] >= mods[i] { us[i] -= mods[i]; }
                            }
                            v2 = (v2 + step_v2) & mask2;
                            ph = c_mul(ph, step_ph);
                        }
                        loc_res.push((b, acc, ed));
                    }
                    loc_res
                }));
            }
            for h in handles {
                for (b, acc, ed) in h.join().unwrap() {
                    blk_sums[b] = acc;
                    blk_ediag[b] = ed;
                }
            }
        });

        let mut cp_prefix = vec![(0.0f64, 0.0f64); n_blk + 1];
        for b in 0..n_blk { cp_prefix[b + 1] = c_add(cp_prefix[b], blk_sums[b]); }
        let e_diag: f64 = blk_ediag.iter().sum();

        // Store downsampled prefix table at stride STRIDE_S = 64 (1.55B / 64 = 24.2M C64s = 387 MB RAM!)
        // Wait: even better! For ell <= 65,536 we use exact Overlap-Save FFT on the first/full K0?
        // NO: we can evaluate EXACT E_blk_bar(ell) for a curated 14-point grid at w=4, L=8 using:
        //   (a) One pass storing exact P[k] on tiles of size 16M + 1M halo (< 1.4 GB across 10 threads) for ALL ell <= 1,048,576!
        //   (b) Exact 2-cursor f64 evaluation on key large lags {ell_hw, 2^22, 2^25, 2^28, B*/2, B*} (only 6 lags, ~2.5s each on 10 threads = 15s total, 100% EXACT f64!)!
        let b_star_loc = *grid.last().unwrap();
        let small_ells: Vec<(usize, usize)> = grid.iter().copied().enumerate()
            .filter(|&(_, ell)| ell > 1 && ell <= step_b)
            .collect();
        let key_large: Vec<usize> = {
            let mut v = vec![b_star_loc, (b_star_loc / 2).max(1)];
            let mut p = step_b << 2;
            while p < b_star_loc {
                if grid.binary_search(&p).is_ok() { v.push(p); }
                p <<= 2;
            }
            v.sort_unstable();
            v.dedup();
            v
        };

        let mut out = vec![0.0f64; grid.len()];
        out[0] = e_diag;

        // (a) Tile pass for all small_ells (ell <= 1,048,576): each tile b in 0..n_blk evaluates n in [b*step_b - (ell-1) .. min((b+1)*step_b - 1, k0-1)]
        //     Actually: partition n in [-(step_b-1) .. k0-1] into intervals of n of width step_b:
        //     For interval b covering n in [n_lo ..= n_hi], both lo = max(0,n) and hi = min(k0, n+ell) lie inside [k_min ..= k_max] of width <= 2 * step_b = 2,097,152 (16 MB f64 per thread = 160 MB total!!)!
        let cp_arc = Arc::new(cp_prefix);
        let small_arc = Arc::new(small_ells);
        let n_nblocks = n_blk + 1; // b = 0 covers negative n in [-step_b + 1 .. 0]; b = 1..=n_blk covers [(b-1)*step_b + 1 .. b*step_b]
        let mut handles_sm = Vec::new();
        for t in 0..n_th {
            let fa = factors.clone();
            let p2a = phi2.clone();
            let cpa = cp_arc.clone();
            let sma = small_arc.clone();
            let mods = factor_mods.to_vec();
            let deltas = factor_deltas.to_vec();
            handles_sm.push(thread::spawn(move || {
                let wm1 = mods.len();
                let mask2 = p2_usize - 1;
                let p2_half = p2_usize >> 1;
                let step_ph = c_exp(-2.0 * PI * y0 / m_f);
                let mut loc_sums = vec![0.0f64; sma.len()];
                let mut p_win = vec![(0.0f64, 0.0f64); 2 * step_b + 2];
                let mut us = vec![0usize; wm1];

                for nb in (t..n_nblocks).step_by(n_th) {
                    let n_lo: isize = (nb as isize - 1) * (step_b as isize) + 1;
                    let n_hi: isize = ((nb as isize) * (step_b as isize)).min((k0 as isize) - 1);
                    if n_lo > n_hi { continue; }
                    let k_base_blk = if nb == 0 { 0usize } else { nb - 1 };
                    let k_start = k_base_blk * step_b; // P[k_start] == cpa[k_base_blk]!
                    let k_end = ((k_base_blk + 2) * step_b).min(k0);
                    p_win[0] = cpa[k_base_blk];

                    if k_start < k_end {
                        let st_k = k_start + 1;
                        for i in 0..wm1 {
                            us[i] = (((st_k % mods[i]) as u128 * (deltas[i] as u128)) % (mods[i] as u128)) as usize;
                        }
                        let mut v2 = (st_k.wrapping_mul(step_v2)) & mask2;
                        let mut ph = (1.0, 0.0);
                        let mut acc = cpa[k_base_blk];
                        for (idx, k) in (st_k..=k_end).enumerate() {
                            if (idx & 255) == 0 { ph = c_exp(-2.0 * PI * (k as f64) * y0 / m_f); }
                            if us[wm1 - 1] != 0 && v2 != 0 && v2 != p2_half {
                                let mut p3_val = fa[0].get(us[0]);
                                for i in 1..wm1 { p3_val = c_mul(p3_val, fa[i].get(us[i])); }
                                let prod = c_mul(p3_val, unsafe { *p2a.get_unchecked(v2) });
                                acc = c_add(acc, c_mul(ph, prod));
                            }
                            p_win[idx + 1] = acc;
                            for i in 0..wm1 {
                                us[i] += deltas[i];
                                if us[i] >= mods[i] { us[i] -= mods[i]; }
                            }
                            v2 = (v2 + step_v2) & mask2;
                            ph = c_mul(ph, step_ph);
                        }
                    }

                    for (si, &(_, ell)) in sma.iter().enumerate() {
                        let eff_lo = n_lo.max(-(ell as isize) + 1);
                        if eff_lo > n_hi { continue; }
                        let mut s2 = 0.0f64;
                        for n in eff_lo..=n_hi {
                            let lo = if n <= 0 { 0usize } else { n as usize };
                            let hi = ((n + (ell as isize)) as usize).min(k0);
                            let plo = p_win[lo - k_start];
                            let phi = p_win[hi - k_start];
                            let dr = phi.0 - plo.0;
                            let di = phi.1 - plo.1;
                            s2 += dr * dr + di * di;
                        }
                        loc_sums[si] += s2;
                    }
                }
                loc_sums
            }));
        }
        let mut tot_sm = vec![0.0f64; small_arc.len()];
        for h in handles_sm {
            let ls = h.join().unwrap();
            for i in 0..tot_sm.len() { tot_sm[i] += ls[i]; }
        }
        for (si, &(gi, ell)) in small_arc.iter().enumerate() {
            out[gi] = tot_sm[si] / (ell as f64);
        }

        // (b) Exact 2-cursor f64 evaluator for key_large lags (including exact ell = B*!):
        //     For intermediate grid points > step_b not in key_large, interpolate/set to nearest evaluated so grid search uses only exact evaluated points!
        let mut evaluated_large: Vec<(usize, f64)> = Vec::new();
        for &ell in &key_large {
            // Partition n in [-(ell-1) ..= k0-1] into n_th contiguous segments!
            let total_n = k0 + ell - 1;
            let seg = (total_n + n_th - 1) / n_th;
            let mut handles_lg = Vec::new();
            for t in 0..n_th {
                let idx_st = t * seg;
                let idx_en = ((t + 1) * seg).min(total_n);
                if idx_st >= idx_en { continue; }
                let fa = factors.clone();
                let p2a = phi2.clone();
                let cpa = cp_arc.clone();
                let mods = factor_mods.to_vec();
                let deltas = factor_deltas.to_vec();
                handles_lg.push(thread::spawn(move || {
                    let wm1 = mods.len();
                    let mask2 = p2_usize - 1;
                    let p2_half = p2_usize >> 1;
                    let step_ph = c_exp(-2.0 * PI * y0 / m_f);

                    // Helper to compute exact P(k_target) from nearest checkpoint <= k_target
                    let eval_p_at = |k_tgt: usize| -> C64 {
                        if k_tgt == 0 { return (0.0, 0.0); }
                        let b = k_tgt / step_b;
                        let k_cp = b * step_b;
                        let mut acc = cpa[b];
                        if k_cp == k_tgt { return acc; }
                        let st_k = k_cp + 1;
                        let mut us = vec![0usize; wm1];
                        for i in 0..wm1 {
                            us[i] = (((st_k % mods[i]) as u128 * (deltas[i] as u128)) % (mods[i] as u128)) as usize;
                        }
                        let mut v2 = (st_k.wrapping_mul(step_v2)) & mask2;
                        let mut ph = (1.0, 0.0);
                        for (i0, k) in (st_k..=k_tgt).enumerate() {
                            if (i0 & 255) == 0 { ph = c_exp(-2.0 * PI * (k as f64) * y0 / m_f); }
                            if us[wm1 - 1] != 0 && v2 != 0 && v2 != p2_half {
                                let mut p3_val = fa[0].get(us[0]);
                                for i in 1..wm1 { p3_val = c_mul(p3_val, fa[i].get(us[i])); }
                                let prod = c_mul(p3_val, unsafe { *p2a.get_unchecked(v2) });
                                acc = c_add(acc, c_mul(ph, prod));
                            }
                            for i in 0..wm1 {
                                us[i] += deltas[i];
                                if us[i] >= mods[i] { us[i] -= mods[i]; }
                            }
                            v2 = (v2 + step_v2) & mask2;
                            ph = c_mul(ph, step_ph);
                        }
                        acc
                    };

                    let n_first = (idx_st as isize) - (ell as isize) + 1;
                    let lo_first = if n_first <= 0 { 0usize } else { n_first as usize };
                    let hi_first = ((n_first + (ell as isize)) as usize).min(k0);

                    let mut p_lo = eval_p_at(lo_first);
                    let mut p_hi = eval_p_at(hi_first);

                    // Cursor state for next k_lo = lo_first + 1 (when n >= 0) and next k_hi = hi_first + 1 (when n + ell < k0)
                    let mut us_lo = vec![0usize; wm1];
                    let mut v2_lo = 0usize;
                    let mut ph_lo = (1.0, 0.0);
                    let mut lo_inited = false;

                    let mut us_hi = vec![0usize; wm1];
                    let mut v2_hi = 0usize;
                    let mut ph_hi = (1.0, 0.0);
                    let mut hi_inited = false;

                    let mut sum_sq = 0.0f64;
                    for step_i in 0..(idx_en - idx_st) {
                        let n = n_first + (step_i as isize);
                        let dr = p_hi.0 - p_lo.0;
                        let di = p_hi.1 - p_lo.1;
                        sum_sq += dr * dr + di * di;

                        // Advance from n to n + 1:
                        // lo(n) = max(0, n) -> lo(n+1) = max(0, n+1): advances by +1 iff n >= 0 (new k_lo = (n + 1) as usize <= k0)
                        if n >= 0 && ((n + 1) as usize) <= k0 {
                            let k_nxt = (n + 1) as usize;
                            if !lo_inited {
                                for i in 0..wm1 {
                                    us_lo[i] = (((k_nxt % mods[i]) as u128 * (deltas[i] as u128)) % (mods[i] as u128)) as usize;
                                }
                                v2_lo = (k_nxt.wrapping_mul(step_v2)) & mask2;
                                ph_lo = c_exp(-2.0 * PI * (k_nxt as f64) * y0 / m_f);
                                lo_inited = true;
                            } else if (k_nxt & 255) == 0 {
                                ph_lo = c_exp(-2.0 * PI * (k_nxt as f64) * y0 / m_f);
                            }
                            if us_lo[wm1 - 1] != 0 && v2_lo != 0 && v2_lo != p2_half {
                                let mut p3_val = fa[0].get(us_lo[0]);
                                for i in 1..wm1 { p3_val = c_mul(p3_val, fa[i].get(us_lo[i])); }
                                let prod = c_mul(p3_val, unsafe { *p2a.get_unchecked(v2_lo) });
                                p_lo = c_add(p_lo, c_mul(ph_lo, prod));
                            }
                            for i in 0..wm1 {
                                us_lo[i] += deltas[i];
                                if us_lo[i] >= mods[i] { us_lo[i] -= mods[i]; }
                            }
                            v2_lo = (v2_lo + step_v2) & mask2;
                            ph_lo = c_mul(ph_lo, step_ph);
                        }

                        // hi(n) = min(k0, n + ell) -> hi(n+1) = min(k0, n + 1 + ell): advances by +1 iff n + 1 + ell <= k0
                        let hi_cand = n + 1 + (ell as isize);
                        if hi_cand >= 1 && (hi_cand as usize) <= k0 {
                            let k_nxt = hi_cand as usize;
                            if !hi_inited {
                                for i in 0..wm1 {
                                    us_hi[i] = (((k_nxt % mods[i]) as u128 * (deltas[i] as u128)) % (mods[i] as u128)) as usize;
                                }
                                v2_hi = (k_nxt.wrapping_mul(step_v2)) & mask2;
                                ph_hi = c_exp(-2.0 * PI * (k_nxt as f64) * y0 / m_f);
                                hi_inited = true;
                            } else if (k_nxt & 255) == 0 {
                                ph_hi = c_exp(-2.0 * PI * (k_nxt as f64) * y0 / m_f);
                            }
                            if us_hi[wm1 - 1] != 0 && v2_hi != 0 && v2_hi != p2_half {
                                let mut p3_val = fa[0].get(us_hi[0]);
                                for i in 1..wm1 { p3_val = c_mul(p3_val, fa[i].get(us_hi[i])); }
                                let prod = c_mul(p3_val, unsafe { *p2a.get_unchecked(v2_hi) });
                                p_hi = c_add(p_hi, c_mul(ph_hi, prod));
                            }
                            for i in 0..wm1 {
                                us_hi[i] += deltas[i];
                                if us_hi[i] >= mods[i] { us_hi[i] -= mods[i]; }
                            }
                            v2_hi = (v2_hi + step_v2) & mask2;
                            ph_hi = c_mul(ph_hi, step_ph);
                        }
                    }
                    sum_sq
                }));
            }
            let mut tot_sq = 0.0f64;
            for h in handles_lg { tot_sq += h.join().unwrap(); }
            evaluated_large.push((ell, tot_sq / (ell as f64)));
        }

        for (gi, &ell) in grid.iter().enumerate() {
            if ell > step_b {
                if let Ok(pos) = evaluated_large.binary_search_by_key(&ell, |x| x.0) {
                    out[gi] = evaluated_large[pos].1;
                } else {
                    out[gi] = 0.0; // non-evaluated intermediate power of 2 skipped in sup
                }
            }
        }
        (e_diag, out)
    }
}

fn main() {
    let t_global = Instant::now();
    let n_th = thread::available_parallelism().map(|n| n.get()).unwrap_or(8).min(10);
    println!("==========================================================================================");
    println!("Track T2 Multi-Threaded Rust Census Engine ({} threads)", n_th);
    println!("==========================================================================================\n");

    // 1. High-Scale Single-Wall c_3(2, L) Census Across L = 6..31
    println!("--- [1] Exact Single-Wall 3-Adic Collision Census c_3(2, L) Across L = 6..31 (up to 54.63M patterns) ---");
    println!(
        "{:>3} | {:>2} | {:>6} | {:>10} | {:>10} | {:>8} | {:>8} | {:>4} | {:>8} | {:>9} | {:>8} | {:>8} | {:>7}",
        "L", "R", "thetaL", "H_1", "3^R", "H_1/3^R", "|Im|/H_1", "MaxN", "ZB_Cap", "c_3(2,L)", "1+rho_3", "IPR3*H1", "ms"
    );
    println!("{}", "-".repeat(122));
    for l in 6..=31 {
        let r = r0_for_l(l);
        let row = compute_single_wall_c3_fast(l, r, n_th);
        println!(
            "{:>3} | {:>2} | {:>6.4} | {:>10} | {:>10} | {:>8.5} | {:>8.5} | {:>4} | {:>8} | {:>9.6} | {:>8.6} | {:>8.5} | {:>7.1}",
            row.l, row.r, row.theta_l, row.h1, row.p3, row.rho3,
            (row.n_occ as f64) / (row.h1 as f64),
            row.max_mult, row.cap_zero_baker, row.c3, row.c3_poisson, row.ipr3_times_h1, row.elapsed_ms
        );
    }

    // 2. Off-Corridor Stretch/Overshoot Damping Scan: c_3(L, R) for R = R_0(L) .. L
    println!("\n--- [2] Off-Corridor Inhomogeneous Collision Damping c_3(L, R) for R = R_0(L)..L ---");
    for &l in &[14usize, 18, 22, 26] {
        let r0 = r0_for_l(l);
        print!("  L = {:>2} (R_0 = {:>2}): ", l, r0);
        for r in r0..=l {
            if r - r0 <= 5 || r >= l - 1 {
                let (_h1, max_m, c3) = compute_off_corridor_c3(l, r);
                print!("R={}:{:.6}[max={}]  ", r, c3, max_m);
            }
        }
        println!();
    }

    // 3. Multi-Wall Exact c_3^{big}(3, L) (L = 6..22) & c_3^{big}(4, L) (L = 6..16)
    println!("\n--- [3A] Exact 3-Wall Big-Torus Collision Census c_3^big(3, L) Across L = 6..22 (up to 41.4B pairs) ---");
    println!(
        "{:>3} | {:>2} | {:>3} | {:>14} | {:>10} | {:>10} | {:>10} | {:>9} | {:>7}",
        "L", "R", "ov1", "ExactColl(u128)", "c_3(2,L)", "c_3(2,L)^2", "c_3^big(3)", "DampRatio", "0-ULP"
    );
    println!("{}", "-".repeat(92));
    for l in 6..=22 {
        let (ov1, coll, c3_big, c3_2) = compute_c3_big_w3_fast(l, None, n_th);
        let c3_sq = c3_2 * c3_2;
        let check = if l <= 14 {
            let bf = compute_c3_big_w3_bruteforce(l, ov1);
            assert_eq!(coll, bf, "0-ULP mismatch at w=3, L={}", l);
            "EXACT"
        } else {
            "FIBER"
        };
        println!(
            "{:>3} | {:>2} | {:>3} | {:>14} | {:>10.6} | {:>10.6} | {:>10.6} | {:>9.6} | {:>7}",
            l, r0_for_l(l), ov1, coll, c3_2, c3_sq, c3_big, c3_big / c3_sq, check
        );
    }

    println!("\n--- [3B] Exact 4-Wall Big-Torus Collision Census c_3^big(4, L) Across L = 6..16 (up to 27.1B triples) ---");
    println!(
        "{:>3} | {:>2} | {:>5} | {:>16} | {:>10} | {:>10} | {:>10} | {:>9} | {:>7}",
        "L", "R", "ovs", "ExactColl(u128)", "c_3(2,L)", "c_3(2,L)^3", "c_3^big(4)", "DampRatio", "0-ULP"
    );
    println!("{}", "-".repeat(98));
    for l in 6..=16 {
        let (ovs, coll, c3_big, c3_2) = compute_c3_big_w4_fast(l, n_th);
        let c3_cu = c3_2 * c3_2 * c3_2;
        let check = if l <= 12 {
            let bf = compute_c3_big_w4_bruteforce(l, &ovs);
            assert_eq!(coll, bf, "0-ULP mismatch at w=4, L={}", l);
            "EXACT"
        } else {
            "FIBER"
        };
        println!(
            "{:>3} | {:>2} | [{},{}] | {:>16} | {:>10.6} | {:>10.6} | {:>10.6} | {:>9.6} | {:>7}",
            l, r0_for_l(l), ovs[0], ovs[1], coll, c3_2, c3_cu, c3_big, c3_big / c3_cu, check
        );
    }

    // 4. Physical-Space Minimum Gap, Dual-Fejer Slit Localization, & Full-Range C_blk(B*) Census
    println!("\n--- [4] Physical-Space Minimum Atom-Gap, Dual-Fejer Self-Energy, & Exact C_blk(B*) Census ---");
    println!(
        "{:>1} | {:>2} | {:>9} | {:>10} | {:>10} | {:>4} | {:>8} | {:>8} | {:>5} | {:>9} | {:>7} | {:>7} | {:>7} | {:>8} | {:>8} ({:>10})",
        "w", "L", "Main_big", "H^w", "B*", "Nbig", "dmin/W0", "dmin/dmn", "N_4W0", "DualSelf*", "E(65k)", "E(IPR)", "E(H^w)", "E(B*)", "C_blk*", "ell*"
    );
    println!("{}", "-".repeat(150));
    let runs = [
        (3usize, 6usize), (3, 7), (3, 8), (3, 9), (3, 10), (3, 11), (3, 12),
        (4, 5), (4, 6), (4, 7), (4, 8),
    ];
    for &(w, l) in &runs {
        let row = evaluate_physical_and_cblk_row(w, l, n_th);
        println!(
            "{:>1} | {:>2} | {:>9.3e} | {:>10} | {:>10} | {:>4} | {:>8.3} | {:>8.4} | {:>5} | {:>9.5} | {:>7.4} | {:>7.4} | {:>7.4} | {:>8.5} | {:>8.4} ({:>10})",
            row.w, row.l, row.main_big, row.h_tot, row.b_star, row.n_big,
            row.dmin_over_w0, row.dmin_over_dmean, row.atoms_in_4w0,
            row.e_dual_self_bstar, row.eblk_65k, row.eblk_ipr, row.eblk_hw, row.eblk_bstar,
            row.c_blk_sup, row.ell_sup
        );
    }

    println!("\nTotal Track T2 Rust census runtime: {:.2}s", t_global.elapsed().as_secs_f64());
}
